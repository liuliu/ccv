#include "GatedResidualKernel.hpp"
#include "../ccv_nnc_mfa.hpp"
#include "../ccv_nnc_mfa_error.hpp"
#include "CodeWriter.hpp"
#include <algorithm>

GatedResidualKernel::GatedResidualKernel(GatedResidualKernelDescriptor descriptor, MTL::Device* const device) {
  blockPrecision = descriptor.blockPrecision;
  outputPrecision = descriptor.outputPrecision;
  downPrecision = descriptor.downPrecision;
  upPrecision = descriptor.upPrecision;
  writeGatePrecision = descriptor.writeGatePrecision;
  downQuantized = descriptor.downQuantized;
  upQuantized = descriptor.upQuantized;
  writeGateQuantized = descriptor.writeGateQuantized;
  hasWriteGate = descriptor.hasWriteGate;
  hasUpdate = descriptor.hasUpdate;
  rank = descriptor.rank;
  count = descriptor.count;
  // LanesPerChannel lanes share a channel and each takes VectorsPerLane vectors of 4 of its R up
  // weights: the largest power of two up to 8 that divides R / 4, as the lanes add their sums by xor
  // shuffles.
  lanesPerChannel = std::min(8u, (rank / 4) & (0u - rank / 4));
  threadgroupSize = MTL::Size(256, 1, 1);
  splitMix = descriptor.splitMix;
  // One projection row a threadgroup: the most threadgroups to spread one row's loads over (faster
  // than 8 rows sharing each stream load in Qwen4 decode).
  splitRows = 1;
  splitThreadgroupSize = MTL::Size(128, 1, 1);
  // One row's gate has little work per threadgroup, so smaller ones spread its loads wider.
  gateThreadgroupSize = splitMix ? MTL::Size(128, 1, 1) : threadgroupSize;
  channelsPerThreadgroup = gateThreadgroupSize.width / lanesPerChannel;
  // A lane of the gate keeps a sum for each stream of each of its rows: up to 32 / count rows, and no
  // more than there are, as each is a dot product of every up row.
  rowsPerThreadgroup = descriptor.gateRows;
  mixRows = descriptor.mixRows;
  source = createSource();

  NS::Error* error = nil;
  library = NS::TransferPtr(device->newLibrary(NS::String::string(source.c_str(), NS::UTF8StringEncoding), nil, &error));
  CCV_NNC_MFA_CHECK_ERROR(error);
}

std::string GatedResidualKernel::createSource() const noexcept {
  CodeWriter source;
  source += "#include <metal_stdlib>\nusing namespace metal;\n\n" + createConstants() + "\n";
  source += R"(
// A row's streams are Count runs of C channels. With an update, stream g first takes
// UpdateScale * prev_write_gate[g] * block. Each stream is RMS-normalized and scaled by its norm
// weights: n[g] = s[g] / rms(s[g]) * norm[g].

// The mix of a few rows: mix[t, r] = down[r] . n[t] for r < R, and with a write-gate projection,
// write_gate[t, r - R] = sigmoid(write_gate_weight[r - R] . n[t]). The normalizations fold into
// the dot products as sums over the streams of down[r, g] . (norm[g] s[g]) / rms(s[g]), and a
// quantized row's scale into the result. A threadgroup takes projection row r of MixRows rows, and
// its lanes split the channels. Each lane keeps MixValues = 2 Count MixRows sums, each stream's
// dot products, then the sums of squares; a SIMD group reduces them so that lane i holds sum i,
// and the first MixRows threads add the SIMD groups' sums. Projection row 0 also stores each
// stream's reciprocal RMS for the gate.
// Adds the dot products of the weight row, scaled by the norm weights, with each stream of MixRows
// rows, and the streams' sums of squares, to v.
template <typename T4>
inline void gated_residual_accumulate(device const T4* const weight_row, device const float* streams, device const float* norm, device const breal* block, device const float* prev_write_gate, const uint rows, const uint t0, const uint lid, thread float* v)
{
  #pragma clang loop unroll(full)
  for (uint g = 0; g < Count; g++) {
    for (uint k = lid; k < C / 4; k += ThreadsPerThreadgroup) {
      const uint index = g * (C / 4) + k;
      const float4 w = float4(weight_row[index]) * ((device const float4*)norm)[index];
      #pragma clang loop unroll(full)
      for (uint t = 0; t < MixRows; t++) {
        // Rows past the last read the last again; their sums are never stored.
        const uint row = min(t0 + t, rows - 1);
        float4 s = ((device const float4*)streams)[size_t(row) * (W / 4) + index];
        if (HasUpdate)
          s += (UpdateScale * prev_write_gate[size_t(row) * Count + g]) * float4(((device const breal4*)block)[size_t(row) * (C / 4) + k]);
        v[g * MixRows + t] += dot(w, s);
        v[(Count + g) * MixRows + t] += dot(s, s);
      }
    }
  }
}

kernel void gated_residual_mix(
  device const float* streams [[buffer(0)]],
  device const float* norm [[buffer(1)]],
  device const dtype* down [[buffer(2)]],
  device const wtype* write_gate_weight [[buffer(3)]],
  device const breal* block [[buffer(4)]],
  device const float* prev_write_gate [[buffer(5)]],
  device float* mix [[buffer(6)]],
  device float* write_gate [[buffer(7)]],
  device float* reciprocals [[buffer(8)]],
  device const dreal* down_scales [[buffer(9)]],
  device const wreal* write_gate_scales [[buffer(10)]],
  constant uint& row_count [[buffer(11)]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint lid [[thread_index_in_threadgroup]],
  ushort sidx [[simdgroup_index_in_threadgroup]],
  ushort lane [[thread_index_in_simdgroup]])
{
  const uniform<uint> rows = make_uniform(row_count);
  threadgroup float partials[(ThreadsPerThreadgroup / 32) * MixValues];
  const uint r = tgid.x;
  const bool is_write_gate = r >= R;
  const uint t0 = tgid.y * MixRows;
  float v[MixValues];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < MixValues; i++)
    v[i] = 0;
  if (is_write_gate)
    gated_residual_accumulate((device const wtype4*)(write_gate_weight + size_t(r - R) * W), streams, norm, block, prev_write_gate, rows, t0, lid, v);
  else
    gated_residual_accumulate((device const dtype4*)(down + size_t(r) * W), streams, norm, block, prev_write_gate, rows, t0, lid, v);
  #pragma clang loop unroll(full)
  for (uint offset = 16; offset >= MixValues; offset /= 2) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < MixValues; i++)
      v[i] += simd_shuffle_xor(v[i], ushort(offset));
  }
  #pragma clang loop unroll(full)
  for (uint half_count = MixValues / 2; half_count >= 1; half_count /= 2) {
    const bool upper = (lane & half_count) != 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < half_count; i++) {
      const float keep = upper ? v[i + half_count] : v[i];
      const float give = upper ? v[i] : v[i + half_count];
      v[i] = keep + simd_shuffle_xor(give, ushort(half_count));
    }
  }
  if (lane < MixValues)
    partials[sidx * MixValues + lane] = v[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid >= MixRows || t0 + lid >= rows)
    return;
  float sums[2 * Count];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 2 * Count; i++)
    sums[i] = 0;
  #pragma clang loop unroll(full)
  for (uint g = 0; g < ThreadsPerThreadgroup / 32; g++) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 2 * Count; i++)
      sums[i] += partials[g * MixValues + i * MixRows + lid];
  }
  const uint t = t0 + lid;
  float total = 0;
  #pragma clang loop unroll(full)
  for (uint g = 0; g < Count; g++) {
    const float reciprocal = precise::rsqrt(sums[Count + g] / C + Epsilon);
    total += sums[g] * reciprocal;
    if (r == 0)
      reciprocals[size_t(t) * Count + g] = reciprocal;
  }
  if (is_write_gate) {
    total *= WriteGateQuantized ? float(write_gate_scales[r - R]) : 1.0f;
    write_gate[size_t(t) * Count + (r - R)] = precise::divide(1.0f, 1.0f + precise::exp(-total));
  } else {
    total *= DownQuantized ? float(down_scales[r]) : 1.0f;
    mix[size_t(t) * R + r] = total;
  }
}

// A few rows' mix split by stream, so that each threadgroup reads the norm and projection weights of
// one stream once for SplitRows projection rows and all SplitT rows: threadgroup (b, g) takes
// projection rows [b SplitRows, (b + 1) SplitRows) of stream g, whose channels its threads split, 16
// each (wide loads of a lane's own bytes are faster here than lanes interleaving narrow ones). It
// writes each row's partials[t Projections Count + r Count + g] = scale[r] down[r, g] . (norm[g] s[t, g]),
// and with b = 0 the stream's reciprocal RMS; the gate sums sum_g partials[...] * reciprocal[t, g].
kernel void gated_residual_mix_split(
  device const float* streams [[buffer(0)]],
  device const float* norm [[buffer(1)]],
  device const dtype* down [[buffer(2)]],
  device const wtype* write_gate_weight [[buffer(3)]],
  device const breal* block [[buffer(4)]],
  device const float* prev_write_gate [[buffer(5)]],
  device float* partials_out [[buffer(6)]],
  device float* reciprocals [[buffer(8)]],
  device const dreal* down_scales [[buffer(9)]],
  device const wreal* write_gate_scales [[buffer(10)]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint lid [[thread_index_in_threadgroup]],
  ushort sidx [[simdgroup_index_in_threadgroup]],
  ushort lane [[thread_index_in_simdgroup]])
{
  threadgroup float partials[SplitThreads / 32][SplitT][SplitRows + 1];
  const uint g = tgid.y;
  const uint r0 = tgid.x * SplitRows;
  float v[SplitT][SplitRows + 1];
  #pragma clang loop unroll(full)
  for (uint t = 0; t < SplitT; t++) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < SplitRows + 1; i++)
      v[t][i] = 0;
  }
  for (uint k = lid; k < C / 16; k += SplitThreads) {
    const uint index = g * (C / 4) + k * 4;
    float4 n[4];
    float4 w[SplitRows][4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; j++)
      n[j] = ((device const float4*)norm)[index + j];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < SplitRows; i++) {
      const uint r = r0 + i;
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; j++)
        w[i][j] = r < R ? float4(((device const dtype4*)(down + size_t(r) * W))[index + j]) : (r < Projections ? float4(((device const wtype4*)(write_gate_weight + size_t(r - R) * W))[index + j]) : float4(0));
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < SplitT; t++) {
      const float weight = HasUpdate ? UpdateScale * prev_write_gate[t * Count + g] : 0;
      float4 u[4];
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; j++) {
        float4 s = ((device const float4*)streams)[t * (W / 4) + index + j];
        if (HasUpdate)
          s += weight * float4(((device const breal4*)block)[t * (C / 4) + k * 4 + j]);
        v[t][SplitRows] += dot(s, s);
        u[j] = s * n[j];
      }
      #pragma clang loop unroll(full)
      for (uint i = 0; i < SplitRows; i++)
        v[t][i] += dot(w[i][0], u[0]) + dot(w[i][1], u[1]) + dot(w[i][2], u[2]) + dot(w[i][3], u[3]);
    }
  }
  #pragma clang loop unroll(full)
  for (uint t = 0; t < SplitT; t++) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < SplitRows + 1; i++) {
      v[t][i] = simd_sum(v[t][i]);
      if (lane == 0)
        partials[sidx][t][i] = v[t][i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid >= SplitT * (SplitRows + 1))
    return;
  const uint t = lid / (SplitRows + 1);
  const uint i = lid % (SplitRows + 1);
  if ((i == SplitRows && tgid.x != 0) || (i < SplitRows && r0 + i >= Projections))
    return;
  float total = 0;
  #pragma clang loop unroll(full)
  for (uint j = 0; j < SplitThreads / 32; j++)
    total += partials[j][t][i];
  if (i == SplitRows) {
    reciprocals[t * Count + g] = precise::rsqrt(total / C + Epsilon);
    return;
  }
  const uint r = r0 + i;
  const float row_scale = r < R ? (DownQuantized ? float(down_scales[r]) : 1.0f) : (WriteGateQuantized ? float(write_gate_scales[r - R]) : 1.0f);
  partials_out[size_t(t) * (Projections * Count) + r * Count + g] = total * row_scale;
}

// Many rows: each threadgroup takes one row. It writes the row's normalized streams [W] in the down
// projection's type for the down GEMM and each stream's reciprocal RMS for the tail, with an update
// the updated streams, and with a write-gate projection sigmoid(write_gate_weight[k] . n[t]).
kernel void gated_residual_normalize(
  device const float* streams [[buffer(0)]],
  device const float* norm [[buffer(1)]],
  device const breal* block [[buffer(2)]],
  device const float* prev_write_gate [[buffer(3)]],
  device float* updated_streams [[buffer(4)]],
  device dreal* normalized [[buffer(5)]],
  device const wtype* write_gate_weight [[buffer(6)]],
  device const wreal* write_gate_scales [[buffer(7)]],
  device float* write_gate [[buffer(8)]],
  device float* reciprocals [[buffer(9)]],
  uint t [[threadgroup_position_in_grid]],
  uint lid [[thread_index_in_threadgroup]],
  ushort sidx [[simdgroup_index_in_threadgroup]],
  ushort lane [[thread_index_in_simdgroup]])
{
  threadgroup float partials[Count * (ThreadsPerThreadgroup / 32)];
  device const float4* const s4 = (device const float4*)(streams + size_t(t) * W);
  device const breal4* const b4 = (device const breal4*)(block + size_t(t) * C);
  float reciprocal[Count];
  #pragma clang loop unroll(full)
  for (uint g = 0; g < Count; g++) {
    const float weight = HasUpdate ? UpdateScale * prev_write_gate[size_t(t) * Count + g] : 0;
    float squares = 0;
    for (uint k = lid; k < C / 4; k += ThreadsPerThreadgroup) {
      float4 s = s4[g * (C / 4) + k];
      if (HasUpdate)
        s += weight * float4(b4[k]);
      squares += dot(s, s);
    }
    squares = simd_sum(squares);
    if (lane == 0)
      partials[g * (ThreadsPerThreadgroup / 32) + sidx] = squares;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint g = 0; g < Count; g++) {
    float total = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ThreadsPerThreadgroup / 32; i++)
      total += partials[g * (ThreadsPerThreadgroup / 32) + i];
    reciprocal[g] = precise::rsqrt(total / C + Epsilon);
  }
  if (lid == 0) {
    #pragma clang loop unroll(full)
    for (uint g = 0; g < Count; g++)
      reciprocals[size_t(t) * Count + g] = reciprocal[g];
  }
  device float4* const u4 = (device float4*)(updated_streams + size_t(t) * W);
  device dreal4* const n4 = (device dreal4*)(normalized + size_t(t) * W);
  float logits[Count];
  #pragma clang loop unroll(full)
  for (uint j = 0; j < Count; j++)
    logits[j] = 0;
  #pragma clang loop unroll(full)
  for (uint g = 0; g < Count; g++) {
    const float weight = HasUpdate ? UpdateScale * prev_write_gate[size_t(t) * Count + g] : 0;
    for (uint k = lid; k < C / 4; k += ThreadsPerThreadgroup) {
      const uint index = g * (C / 4) + k;
      float4 s = s4[index];
      if (HasUpdate) {
        s += weight * float4(b4[k]);
        u4[index] = s;
      }
      const float4 n = s * reciprocal[g] * ((device const float4*)norm)[index];
      n4[index] = dreal4(n);
      if (HasWriteGate) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < Count; j++)
          logits[j] += dot(n, float4(((device const wtype4*)write_gate_weight)[j * (W / 4) + index]));
      }
    }
  }
  if (!HasWriteGate)
    return;
  // The partials of the squares are all read: reuse them for the logits.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint j = 0; j < Count; j++) {
    const float sum = simd_sum(logits[j]);
    if (lane == 0)
      partials[j * (ThreadsPerThreadgroup / 32) + sidx] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < Count) {
    float total = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ThreadsPerThreadgroup / 32; i++)
      total += partials[lid * (ThreadsPerThreadgroup / 32) + i];
    const float logit = total * (WriteGateQuantized ? float(write_gate_scales[lid]) : 1.0f);
    write_gate[size_t(t) * Count + lid] = precise::divide(1.0f, 1.0f + precise::exp(-logit));
  }
}

// Many rows: x[t, c] = mean over g of sigmoid(gate[t, g C + c]) * n[t, g, c], with the gate logits
// the up GEMM wrote over the normalized streams. A thread takes 4 channels of a row, and normalizes
// their streams again from the streams (updated_streams, with an update) and their reciprocal RMS.
kernel void gated_residual_tail(
  device const float* source [[buffer(0)]],
  device const float* norm [[buffer(1)]],
  device const dreal* gate [[buffer(2)]],
  device const float* reciprocals [[buffer(3)]],
  device xreal* x [[buffer(4)]],
  uint2 gid [[thread_position_in_grid]])
{
  const uint k = gid.x;
  if (k >= C / 4)
    return;
  const uint t = gid.y;
  float4 sum = 0;
  #pragma clang loop unroll(full)
  for (uint g = 0; g < Count; g++) {
    const size_t index = size_t(t) * (W / 4) + g * (C / 4) + k;
    const float4 n = ((device const float4*)source)[index] * reciprocals[size_t(t) * Count + g] * ((device const float4*)norm)[g * (C / 4) + k];
    sum += precise::divide(n, 1.0f + precise::exp(-float4(((device const dreal4*)gate)[index])));
  }
  ((device vec<xreal, 4>*)x)[size_t(t) * (C / 4) + k] = vec<xreal, 4>(sum / Count);
}

// x[t, c] = mean over g of sigmoid(up[g C + c] . swish(mix[t])) * n[t, g, c]. A threadgroup takes
// RowsPerThreadgroup rows and ChannelsPerThreadgroup channels of them. LanesPerChannel lanes of a SIMD
// group share a channel: each reads its slice of the channel's Count up rows, so the group's loads
// are contiguous, and the lanes add their partial sums with shuffles. The rows' swished mixes are in
// threadgroup memory. The rows' streams and their reciprocal RMS come from the mix; with an update,
// it writes the updated streams.
kernel void gated_residual_gate(
  device const float* source [[buffer(0)]],
  device const float* norm [[buffer(1)]],
  device const float* mix [[buffer(2)]],
  device const utype* up [[buffer(3)]],
  device const breal* block [[buffer(4)]],
  device const float* prev_write_gate [[buffer(5)]],
  device const float* reciprocals [[buffer(6)]],
  device xreal* x [[buffer(7)]],
  device float* updated_streams [[buffer(8)]],
  device const ureal* up_scales [[buffer(9)]],
  device float* write_gate [[buffer(10)]],
  constant uint& row_count [[buffer(11)]],
  uint3 tgid [[threadgroup_position_in_grid]],
  uint lid [[thread_index_in_threadgroup]])
{
  const uniform<uint> rows = make_uniform(row_count);
  threadgroup float4 hidden[RowsPerThreadgroup * R / 4];
  const uint t0 = tgid.x * RowsPerThreadgroup;
  const uint count = min(RowsPerThreadgroup, rows - t0);
  const uint c = tgid.y * ChannelsPerThreadgroup + lid / LanesPerChannel;
  const uint slice = lid % LanesPerChannel;
  // This lane's VectorsPerLane vectors of 4 of each stream's up row for the channel, loaded before
  // the mix is read so that the loads overlap it.
  utype4 w[Count][VectorsPerLane];
  if (c < C) {
    #pragma clang loop unroll(full)
    for (uint g = 0; g < Count; g++) {
      device const utype4* const up_row = (device const utype4*)(up + size_t(g * C + c) * R) + slice * VectorsPerLane;
      #pragma clang loop unroll(full)
      for (uint v = 0; v < VectorsPerLane; v++)
        w[g][v] = up_row[v];
    }
  }
  // Rows past the last are zeros; their sums are never stored.
  for (uint i = lid; i < RowsPerThreadgroup * R; i += GateThreads) {
    float value = 0;
    if (i < count * R) {
      float m;
      if (SplitMix) {
        // A few rows: each row's mix by stream, and the streams' reciprocal RMS.
        const uint row = t0 + i / R;
        const uint r = i % R;
        m = 0;
        #pragma clang loop unroll(full)
        for (uint g = 0; g < Count; g++)
          m += mix[size_t(row) * (Projections * Count) + r * Count + g] * reciprocals[size_t(row) * Count + g];
      } else
        m = mix[size_t(t0) * R + i];
      value = precise::divide(m, 1.0f + precise::exp(-m));
    }
    ((threadgroup float*)hidden)[i] = value;
  }
  if (SplitMix && HasWriteGate && tgid.y == 0) {
    for (uint j = lid; j < count * Count; j += GateThreads) {
      const uint row = t0 + j / Count;
      const uint k = j % Count;
      float m = 0;
      #pragma clang loop unroll(full)
      for (uint g = 0; g < Count; g++)
        m += mix[size_t(row) * (Projections * Count) + (R + k) * Count + g] * reciprocals[size_t(row) * Count + g];
      write_gate[size_t(row) * Count + k] = precise::divide(1.0f, 1.0f + precise::exp(-m));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c >= C)
    return;
  float f[Count * RowsPerThreadgroup];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < Count * RowsPerThreadgroup; i++)
    f[i] = 0;
  #pragma clang loop unroll(full)
  for (uint g = 0; g < Count; g++) {
    #pragma clang loop unroll(full)
    for (uint v = 0; v < VectorsPerLane; v++) {
      const float4 wv = float4(w[g][v]);
      #pragma clang loop unroll(full)
      for (uint t = 0; t < RowsPerThreadgroup; t++)
        f[g * RowsPerThreadgroup + t] += dot(wv, hidden[t * (R / 4) + slice * VectorsPerLane + v]);
    }
  }
  // The channel's lanes are adjacent, so xor shuffles below LanesPerChannel stay within them.
  #pragma clang loop unroll(full)
  for (uint offset = 1; offset < LanesPerChannel; offset *= 2) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < Count * RowsPerThreadgroup; i++)
      f[i] += simd_shuffle_xor(f[i], ushort(offset));
  }
  // Each lane of the channel writes every LanesPerChannel-th row.
  #pragma clang loop unroll(full)
  for (uint t = 0; t < RowsPerThreadgroup; t++) {
    if (t % LanesPerChannel != slice || t >= count)
      continue;
    const uint row = t0 + t;
    float sum = 0;
    #pragma clang loop unroll(full)
    for (uint g = 0; g < Count; g++) {
      const size_t i = size_t(row) * W + g * C + c;
      float s = source[i];
      if (HasUpdate) {
        s += UpdateScale * prev_write_gate[size_t(row) * Count + g] * float(block[size_t(row) * C + c]);
        updated_streams[i] = s;
      }
      const float n = s * reciprocals[size_t(row) * Count + g] * norm[g * C + c];
      const float row_scale = UpQuantized ? float(up_scales[g * C + c]) : 1.0f;
      sum += precise::divide(n, 1.0f + precise::exp(-f[g * RowsPerThreadgroup + t] * row_scale));
    }
    x[size_t(row) * C + c] = xreal(sum / Count);
  }
}
)";
  return source.ToString();
}

static std::string _gated_residual_type(const GEMMOperandPrecision precision) {
  return precision == GEMMOperandPrecision::FP32 ? "float" : (precision == GEMMOperandPrecision::BF16 ? "bfloat" : "half");
}

std::string GatedResidualKernel::createConstants() const noexcept {
  std::string defines = "";
  defines += "typedef " + _gated_residual_type(blockPrecision) + " breal;\n";
  defines += "typedef vec<breal, 4> breal4;\n";
  defines += "typedef " + _gated_residual_type(outputPrecision) + " xreal;\n";
  defines += "typedef " + _gated_residual_type(downPrecision) + " dreal;\n";
  defines += "typedef vec<dreal, 4> dreal4;\n";
  defines += "typedef " + _gated_residual_type(upPrecision) + " ureal;\n";
  defines += "typedef " + _gated_residual_type(writeGatePrecision) + " wreal;\n";
  // A quantized projection is its signed bytes, and its row scales are in its base type.
  defines += downQuantized ? "typedef char dtype;\ntypedef char4 dtype4;\n" : "typedef dreal dtype;\ntypedef vec<dreal, 4> dtype4;\n";
  defines += upQuantized ? "typedef char utype;\ntypedef char4 utype4;\n" : "typedef ureal utype;\ntypedef vec<ureal, 4> utype4;\n";
  defines += writeGateQuantized ? "typedef char wtype;\ntypedef char4 wtype4;\n" : "typedef wreal wtype;\ntypedef vec<wreal, 4> wtype4;\n";
  defines += std::string("constant bool DownQuantized = ") + (downQuantized ? "true" : "false") + ";\n";
  defines += std::string("constant bool UpQuantized = ") + (upQuantized ? "true" : "false") + ";\n";
  defines += std::string("constant bool WriteGateQuantized = ") + (writeGateQuantized ? "true" : "false") + ";\n";
  defines += std::string("constant bool HasWriteGate = ") + (hasWriteGate ? "true" : "false") + ";\n";
  defines += std::string("constant bool HasUpdate = ") + (hasUpdate ? "true" : "false") + ";\n";
  defines += std::string("constant bool SplitMix = ") + (splitMix ? "true" : "false") + ";\n";
  defines += "constant uint SplitRows = " + std::to_string(splitRows) + ";\n";
  defines += "constant uint SplitT = " + std::to_string(mixRows) + ";\n";
  defines += "constant uint SplitThreads = " + std::to_string(splitThreadgroupSize.width) + ";\n";
  defines += "constant uint R = " + std::to_string(rank) + ";\n";
  defines += "constant uint Count = " + std::to_string(count) + ";\n";
  defines += "constant uint Projections = " + std::to_string(rank + (hasWriteGate ? count : 0)) + ";\n";
  defines += "constant uint RowsPerThreadgroup = " + std::to_string(rowsPerThreadgroup) + ";\n";
  defines += "constant uint ThreadsPerThreadgroup = " + std::to_string(threadgroupSize.width) + ";\n";
  defines += "constant uint GateThreads = " + std::to_string(gateThreadgroupSize.width) + ";\n";
  defines += "constant uint LanesPerChannel = " + std::to_string(lanesPerChannel) + ";\n";
  defines += "constant uint VectorsPerLane = " + std::to_string(rank / 4 / lanesPerChannel) + ";\n";
  defines += "constant uint ChannelsPerThreadgroup = " + std::to_string(channelsPerThreadgroup) + ";\n";
  const uint32_t tr = std::max(mixRows, 1u);
  defines += "constant uint MixRows = " + std::to_string(tr) + ";\n";
  defines += "constant uint MixValues = " + std::to_string(2 * count * tr) + ";\n";
  defines += "constant uint C [[function_constant(0)]];\n";
  defines += "constant float Epsilon [[function_constant(1)]];\n";
  defines += "constant float UpdateScale [[function_constant(2)]];\n";
  defines += "constant uint W = Count * C;\n";
  return defines;
}
