#include "SparseIndexedAttentionR1Kernel.hpp"

#include "../ccv_nnc_mfa.hpp"

SparseIndexedAttentionR1Kernel::SparseIndexedAttentionR1Kernel(
    SparseIndexedAttentionR1KernelDescriptor descriptor,
    MTL::Device* const device)
{
  memoryPrecision = descriptor.memoryPrecision;
  loadK = descriptor.loadK;
  attentionSinks = descriptor.attentionSinks;
  source = createSource();

  auto string = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
  NS::Error* error = nil;
  library = NS::TransferPtr(device->newLibrary(string, nil, &error));
  CCV_NNC_MFA_CHECK_ERROR(error);
}

static uint32_t alignUp(uint32_t value, uint32_t alignment) noexcept {
  return (value + alignment - 1) / alignment * alignment;
}

uint32_t SparseIndexedAttentionR1Kernel::threadgroupMemoryAllocation(
    const SparseIndexedAttentionR1Descriptor& descriptor) const noexcept
{
  // Every SIMD group publishes the first invalid sparse row it scanned.
  const uint32_t scanBytes = descriptor.simdgroups * sizeof(uint32_t);
  if (descriptor.mode == SparseIndexedAttentionR1Descriptor::Mode::splitReduce) {
    return alignUp(scanBytes, 16);
  }
  // Direct mode also merges every SIMD group's output, sum, and maximum.
  const uint32_t partialBytes =
      descriptor.simdgroups * (descriptor.valueDim + 2) * sizeof(float);
  return alignUp(partialBytes + scanBytes, 16);
}

uint32_t SparseIndexedAttentionR1Kernel::threadgroupSize(
    const SparseIndexedAttentionR1Descriptor& descriptor) const noexcept
{
  return 32 * descriptor.simdgroups;
}

uint32_t SparseIndexedAttentionR1Kernel::reduceThreadgroupSize(
    const SparseIndexedAttentionR1Descriptor& descriptor) const noexcept
{
  // One output component per thread.
  return (descriptor.valueDim + 31) / 32 * 32;
}

// Shared by both modes. The caller defines h, stream, streams, partial_invalid, and the query's
// query_q, query_indices, and query_dense_rows.
// All SIMD groups scan for the terminator together; each then visits rows stream,
// stream + streams, ... and leaves its softmax state in q, acc, row_m, and row_s.
// exitPastHeads retires SIMD groups past the last head after the scan barrier.
static std::string traversalSource(const bool attentionSinks, const char* sinkOwner, const bool exitPastHeads, const uint32_t rowsPerStep) {
  std::string source = R"(
  // All SIMD groups share the scan for the first invalid virtual sparse row.
  // Blocked indices expand to BlockSize rows each.
  const uint sparse_capacity = K * BlockSize;
  uint first_invalid = sparse_capacity;
  for (uint i = sgid * 32 + lane_id; i < sparse_capacity; i += SIMDGroups * 32) {
    const int index = sparse_row(query_indices, i);
    if (index < 0 || uint(index) >= SparseRows) {
      first_invalid = i;
      break;
    }
  }
  first_invalid = simd_min(first_invalid);
  if (lane_id == 0) {
    partial_invalid[sgid] = first_invalid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
)";
  if (exitPastHeads) {
    source += R"(
  if (h >= H) {
    return;
  }
)";
  }
  source += R"(
  const uint sparse_count = simd_min(lane_id < SIMDGroups ? partial_invalid[lane_id] : sparse_capacity);
  // Blocked attention sees only the query's incomplete block densely.
  const uint dense_count =
      BlockSize > 1 ? query_dense_rows % BlockSize :
      SlidingWindow > 0 && SlidingWindow < query_dense_rows ?
      SlidingWindow : query_dense_rows;
  const uint dense_start = query_dense_rows - dense_count;
  const uint total_rows = dense_count + sparse_count;

  // Cache contiguous query and accumulator components in registers. Lanes own contiguous key
  // components and contiguous value components; shared rows read both as one.
  const uint elements = (D + 31) / 32;
  const uint value_elements = (Dv + 31) / 32;
  float q[16], acc[16];
  for (uint i = 0; i < elements; ++i) {
    const uint d = lane_id * elements + i;
    q[i] = d < D ? (float)query_q[h * D + d] * ScaleLog2E : 0;
  }
  for (uint i = 0; i < value_elements; ++i) {
    acc[i] = 0;
  }
  float row_m = )";
  if (attentionSinks) {
    source += std::string("(") + sinkOwner + " ? (float)Sinks[h * sink_head_stride] * 1.442695041 : -INFINITY)";
  } else {
    source += "-INFINITY";
  }
  source += R"(;
  float row_s = )";
  source += attentionSinks ? std::string("(") + sinkOwner + " ? 1 : 0)" : std::string("0");
  source += R"(;

  // Lane j resolves the row of step j in a 32-step batch, which keeps the
  // index load off the serial softmax chain.
  for (uint batch = stream; batch < total_rows; batch += 32 * streams) {
    const uint lane_row = batch + lane_id * streams;
    uint code = 0;
    if (lane_row < dense_count) {
      code = (dense_start + lane_row) | 0x80000000u;
    } else if (lane_row < total_rows) {
      code = uint(sparse_row(query_indices, lane_row - dense_count));
    }
    const uint steps = min(32u, (total_rows - batch + streams - 1) / streams);
    uint j = 0;
)";
  if (rowsPerStep > 1) {
    const std::string rows = std::to_string(rowsPerStep);
    source += R"(
    // Several rows per step keep their key/value loads and reductions in flight.
    for (; j + )" + rows + R"( <= steps; j += )" + rows + R"() {
      float kv[)" + rows + R"(][16], vv[)" + rows + R"(][16], score[)" + rows + R"(];
      #pragma clang loop unroll(full)
      for (uint r = 0; r < )" + rows + R"(; ++r) {
        device const real* kv_row = row_pointer(dense_kv, sparse_kv, simd_shuffle(code, ushort(j + r)));
        score[r] = 0;
        for (uint i = 0; i < elements; ++i) {
          const uint d = lane_id * elements + i;
          if (d < D) {
            kv[r][i] = (float)kv_row[d];
            score[r] += q[i] * kv[r][i];
          }
        }
        if (!ValuesAreKeys) {
          for (uint i = 0; i < value_elements; ++i) {
            const uint d = lane_id * value_elements + i;
            vv[r][i] = d < Dv ? (float)kv_row[ValueOffset + d] : 0;
          }
        }
      }
      float new_m = row_m;
      #pragma clang loop unroll(full)
      for (uint r = 0; r < )" + rows + R"(; ++r) {
        score[r] = simd_sum(score[r]);
        new_m = max(new_m, score[r]);
      }
      const float old_scale = fast::exp2(row_m - new_m);
      row_s *= old_scale;
      for (uint i = 0; i < value_elements; ++i) {
        acc[i] *= old_scale;
      }
      #pragma clang loop unroll(full)
      for (uint r = 0; r < )" + rows + R"(; ++r) {
        const float row_scale = fast::exp2(score[r] - new_m);
        row_s += row_scale;
        for (uint i = 0; i < value_elements; ++i) {
          const uint d = lane_id * value_elements + i;
          if (d < Dv) {
            acc[i] += row_scale * (ValuesAreKeys ? kv[r][i] : vv[r][i]);
          }
        }
      }
      row_m = new_m;
    }
)";
  }
  source += R"(
    for (; j < steps; ++j) {
      device const real* kv_row = row_pointer(dense_kv, sparse_kv, simd_shuffle(code, ushort(j)));
      float kv[16], vv[16];
      float score = 0;
      for (uint i = 0; i < elements; ++i) {
        const uint d = lane_id * elements + i;
        if (d < D) {
          kv[i] = (float)kv_row[d];
          score += q[i] * kv[i];
        }
      }
      if (!ValuesAreKeys) {
        for (uint i = 0; i < value_elements; ++i) {
          const uint d = lane_id * value_elements + i;
          vv[i] = d < Dv ? (float)kv_row[ValueOffset + d] : 0;
        }
      }
      score = simd_sum(score);
      const float new_m = max(row_m, score);
      const float old_scale = fast::exp2(row_m - new_m);
      const float row_scale = fast::exp2(score - new_m);
      for (uint i = 0; i < value_elements; ++i) {
        const uint d = lane_id * value_elements + i;
        if (d < Dv) {
          acc[i] = acc[i] * old_scale + row_scale * (ValuesAreKeys ? kv[i] : vv[i]);
        }
      }
      row_s = row_s * old_scale + row_scale;
      row_m = new_m;
    }
  }
)";
  return source;
}

std::string SparseIndexedAttentionR1Kernel::createSource() const noexcept {
  std::string source = createConstants();
  source += R"(
#include <metal_stdlib>
using namespace metal;

// Dense rows carry the high bit; sparse rows index SparseKV directly.
inline device const real* row_pointer(device const real* dense, device const real* sparse, const uint code) {
  return (code & 0x80000000u) ? dense + (code & 0x7fffffffu) * RowStride : sparse + code * RowStride;
}
)";
  for (const bool partial : {false, true}) {
    source += partial ?
        "\nkernel void sparse_indexed_attention_r1_split_partials(\n" :
        "\nkernel void sparse_indexed_attention_r1_direct(\n";
    source += R"(    device const real* Q [[buffer(0)]],
    device const real* DenseKV [[buffer(1)]],
    device const real* SparseKV [[buffer(2)]],
    device const int* Indices [[buffer(3)]],
)";
    if (attentionSinks) {
      source += "    device const real* Sinks [[buffer(4)]],\n";
    }
    source += partial ?
        "    device float* Partial [[buffer(5)]],\n" :
        "    device real* O [[buffer(5)]],\n";
    if (loadK) {
      source += "    const device uint* shape [[buffer(6)]],\n";
    }
    if (attentionSinks) {
      source += "    constant uint& sink_head_stride [[buffer(7)]],\n";
    }
    source += R"(    threadgroup uchar* scratch [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort lane_id [[thread_index_in_simdgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]])
{
)";
    if (loadK) {
      source += R"(  const uniform<uint> DenseRows = make_uniform(shape[0]);
  const uniform<uint> SparseRows = make_uniform(shape[1]);
  const uniform<uint> K = make_uniform(shape[2]);
)";
    }
    // Grid y walks a few causal queries, as a speculative verify runs: query t of T sees the
    // dense rows up to its own position. One query folds every offset away.
    source += R"(  const uint query = QueryCount == 1 ? 0 : tgid.y;
  device const real* query_q = Q + query * H * D;
  device const int* query_indices = Indices + query * K;
  const uint query_dense_rows = DenseRows == 0 ? 0 : DenseRows - (QueryCount - 1 - query);
)";
    if (partial) {
      // SIMDGroups heads per workgroup walk the same rows, so their key/value loads
      // share cache lines. Each SIMD group owns one head of one partition.
      source += R"(  const uint h = tgid.x * SIMDGroups + sgid;
  const uint stream = tgid.z;
  const uint streams = Workgroups;
  threadgroup uint* partial_invalid = (threadgroup uint*)scratch;
  // SIMD groups past the last head read the last head's rows until they retire.
  device const real* dense_kv = DenseKV + (min(h, H - 1) / KVGroup) * KVHeadStride;
  device const real* sparse_kv = SparseKV + (min(h, H - 1) / KVGroup) * KVHeadStride;
)";
      source += traversalSource(attentionSinks, "stream == 0", true, 4);
      source += R"(
  device float* partial = Partial + ((query * H + h) * Workgroups + stream) * (Dv + 2);
  for (uint i = 0; i < value_elements; ++i) {
    const uint d = lane_id * value_elements + i;
    if (d < Dv) {
      partial[d] = acc[i];
    }
  }
  if (lane_id == 0) {
    partial[Dv] = row_s;
    partial[Dv + 1] = row_m;
  }
}
)";
    } else {
      // One workgroup per head; its SIMD groups split the rows and merge here.
      source += R"(  const uint h = tgid.x;
  const uint stream = sgid;
  const uint streams = SIMDGroups;
  device const real* dense_kv = DenseKV + (h / KVGroup) * KVHeadStride;
  device const real* sparse_kv = SparseKV + (h / KVGroup) * KVHeadStride;
  threadgroup float* partial_o = (threadgroup float*)scratch;
  threadgroup float* partial_s = partial_o + SIMDGroups * Dv;
  threadgroup float* partial_m = partial_s + SIMDGroups;
  threadgroup uint* partial_invalid = (threadgroup uint*)(partial_m + SIMDGroups);
)";
      source += traversalSource(attentionSinks, "sgid == 0", false, 2);
      source += R"(
  for (uint i = 0; i < value_elements; ++i) {
    const uint d = lane_id * value_elements + i;
    if (d < Dv) {
      partial_o[sgid * Dv + d] = acc[i];
    }
  }
  if (lane_id == 0) {
    partial_s[sgid] = row_s;
    partial_m[sgid] = row_m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool valid = lane_id < SIMDGroups && partial_s[lane_id] > 0;
  const float local_m = valid ? partial_m[lane_id] : -INFINITY;
  const float global_m = simd_max(local_m);
  const float factor = valid ? fast::exp2(local_m - global_m) : 0;
  const float global_s = simd_sum(valid ? partial_s[lane_id] * factor : 0);
  device real* o_row = O + (query * H + h) * Dv;
  // Keep all lanes active for the shuffles, including a partial output tile.
  for (uint base = sgid * 32; base < Dv; base += SIMDGroups * 32) {
    const uint d = base + lane_id;
    float numerator = 0;
    for (uint i = 0; i < SIMDGroups; ++i) {
      const float rescale = simd_shuffle(factor, i);
      if (d < Dv) numerator += partial_o[i * Dv + d] * rescale;
    }
    if (d < Dv) o_row[d] = global_s > 0 ? (real)(numerator / global_s) : (real)0;
  }
}
)";
    }
  }
  source += R"(
kernel void sparse_indexed_attention_r1_split_reduce(
    device const float* Partial [[buffer(0)]],
    device real* O [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort lane_id [[thread_index_in_simdgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort nsg [[simdgroups_per_threadgroup]])
{
  const uint h = tgid.x;
  const uint query = QueryCount == 1 ? 0 : tgid.y;
  // One lane per partition (Workgroups <= 32); shuffles broadcast each rescale.
  device const float* base = Partial + (query * H + h) * Workgroups * (Dv + 2);
  const bool valid = lane_id < Workgroups && base[lane_id * (Dv + 2) + Dv] > 0;
  const float local_m = valid ? base[lane_id * (Dv + 2) + Dv + 1] : -INFINITY;
  const float global_m = simd_max(local_m);
  const float factor = valid ? fast::exp2(local_m - global_m) : 0;
  const float global_s = simd_sum(valid ? base[lane_id * (Dv + 2) + Dv] * factor : 0);
  device real* o_row = O + (query * H + h) * Dv;
  for (uint tile = sgid * 32; tile < Dv; tile += nsg * 32) {
    const uint d = tile + lane_id;
    float numerator = 0;
    for (uint i = 0; i < Workgroups; ++i) {
      const float rescale = simd_shuffle(factor, i);
      if (d < Dv) numerator += base[i * (Dv + 2) + d] * rescale;
    }
    if (d < Dv) o_row[d] = global_s > 0 ? (real)(numerator / global_s) : (real)0;
  }
}
)";
  return source;
}

std::string SparseIndexedAttentionR1Kernel::createConstants() const noexcept {
  std::string defines;
  if (memoryPrecision == GEMMOperandPrecision::FP32) {
    defines += "typedef float real;\n";
  } else if (memoryPrecision == GEMMOperandPrecision::BF16) {
    defines += "typedef bfloat real;\n";
  } else {
    defines += "typedef half real;\n";
  }
  defines += "constant uint H [[function_constant(0)]];\n";
  defines += "constant uint D [[function_constant(1)]];\n";
  defines += "constant uint SIMDGroups [[function_constant(2)]];\n";
  defines += "constant uint Workgroups [[function_constant(3)]];\n";
  defines += "constant float DotProductScale [[function_constant(4)]];\n";
  defines += "constant uint SlidingWindow [[function_constant(5)]];\n";
  if (!loadK) {
    defines += "constant uint DenseRows [[function_constant(6)]];\n";
    defines += "constant uint SparseRows [[function_constant(7)]];\n";
    defines += "constant uint K [[function_constant(8)]];\n";
  }
  defines += "constant float ScaleLog2E = DotProductScale * 1.442695041;\n";
  defines += "constant uint BlockSize [[function_constant(9)]];\n";
  defines += "constant uint QueryCount [[function_constant(10)]];\n";
  // The values' width and where rows sit; see ccv_nnc_mfa_sparse_indexed_attention_params_t.
  defines += "constant uint Dv [[function_constant(11)]];\n";
  defines += "constant uint ValueOffset [[function_constant(12)]];\n";
  defines += "constant uint RowStride [[function_constant(13)]];\n";
  defines += "constant uint KVGroup [[function_constant(14)]];\n";
  defines += "constant uint KVHeadStride [[function_constant(15)]];\n";
  defines += "constant bool ValuesAreKeys = ValueOffset == 0 && Dv == D;\n";
  // Blocked sparse indices: virtual row i reads block Indices[i / BlockSize].
  defines +=
      "inline int sparse_row(device const int* row_indices, uint i) {\n"
      "  if (BlockSize <= 1) {\n"
      "    return row_indices[i];\n"
      "  }\n"
      "  const int base = row_indices[i / BlockSize];\n"
      "  return base < 0 ? base : base * int(BlockSize) + int(i % BlockSize);\n"
      "}\n";
  return defines;
}
