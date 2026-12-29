#include "GatedDeltaKernel.hpp"
#include "CodeWriter.hpp"
#include "../ccv_nnc_mfa.hpp"

GatedDeltaKernel::GatedDeltaKernel(GatedDeltaKernelDescriptor descriptor, MTL::Device* const device) {
  stateElementsPerLane = descriptor.stateElementsPerLane;
  stateCheckpointing = descriptor.stateCheckpointing;
  inputMemoryPrecision = descriptor.inputMemoryPrecision;
  betaMemoryPrecision = descriptor.betaMemoryPrecision;
  decayMemoryPrecision = descriptor.decayMemoryPrecision;
  loadM = descriptor.loadM;
  blocked = descriptor.blocked;
  channelDecay = descriptor.channelDecay;
  timeBlock = descriptor.timeBlock;
  simdGroups = descriptor.simdGroups;
  prefetch = descriptor.prefetch;
  columnsPerThreadgroup = blocked ? 4 * simdGroups : 4;

  source = blocked ? createBlockedSource() : createSource(descriptor.pairedColumns);

  threadgroupMemoryAllocation = createThreadgroupMemoryAllocation();
  threadgroupSize = blocked ? MTL::Size(32, simdGroups, 1) : MTL::Size(32, descriptor.pairedColumns ? 1 : 4, 1);

  {
    auto string = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
    NS::Error* error = nil;
    library = NS::TransferPtr(device->newLibrary(string, nil, &error));
    CCV_NNC_MFA_CHECK_ERROR(error);
  }
}

unsigned short GatedDeltaKernel::createThreadgroupMemoryAllocation() const noexcept {
  return 0;
}

std::string GatedDeltaKernel::createSource(bool pairedColumns) const noexcept {
  const std::string sequenceLengthConstant = loadM ? "" : R"(constant uint T [[function_constant(1)]];
)";
  const std::string loadMArgument = loadM ? R"(  const device uint* loadM [[buffer(8)]],
)" : "";
  const std::string loadMValue = loadM ? R"(  const uniform<uint> T = make_uniform(loadM[0]);
)" : "";
  const std::string checkpointConstants = stateCheckpointing ? R"(constant uint state_checkpoint_count [[function_constant(9)]];
)" : "";
  const std::string historyCountConstant = stateCheckpointing ? R"(constant uint state_history_count = state_checkpoint_count + 1;
)" : "";
  const std::string stateOffsetLine = stateCheckpointing
    ? "  const uint state_in_offset = ((b * Hv + hv) * Dv + dv) * Dk;\n"
    : "  const uint state_offset = ((b * Hv + hv) * Dv + dv) * Dk;\n";
  const std::string stateInputOffset = stateCheckpointing ? "state_in_offset" : "state_offset";
  const std::string checkpointStore = stateCheckpointing ? R"(    const uint history_index = T - 1 - t;
    if (history_index > 0 && history_index <= state_checkpoint_count) {
      const uint state_out_offset = ((b * state_history_count * Hv + history_index * Hv + hv) * Dv + dv) * Dk;
      for (uint i = 0; i < state_elements_per_lane; i++) {
        const uint dk = state_elements_per_lane * lane_id + i;
        if (key_dim_multiple_of_32 || dk < Dk) {
          state_out[state_out_offset + dk] = state[i];
        }
      }
    }
)" : "";
  const std::string finalStateStore = stateCheckpointing ? R"(
  const uint state_out_offset = ((b * state_history_count * Hv + hv) * Dv + dv) * Dk;
  for (uint i = 0; i < state_elements_per_lane; i++) {
    const uint dk = state_elements_per_lane * lane_id + i;
    if (key_dim_multiple_of_32 || dk < Dk) {
      state_out[state_out_offset + dk] = state[i];
    }
  }
)" : R"(
  for (uint i = 0; i < state_elements_per_lane; i++) {
    const uint dk = state_elements_per_lane * lane_id + i;
    if (key_dim_multiple_of_32 || dk < Dk) {
      state_out[state_offset + dk] = state[i];
    }
  }
)";
  std::string shader = R"(
#include <metal_stdlib>
using namespace metal;

typedef )" + inputMemoryPrecision.name() + R"( input_t;
typedef )" + betaMemoryPrecision.name() + R"( beta_t;
typedef )" + decayMemoryPrecision.name() + R"( decay_t;

constant uint B [[function_constant(0)]];
)" + sequenceLengthConstant + R"(constant uint Hk [[function_constant(2)]];
constant uint Hv [[function_constant(3)]];
constant uint Dk [[function_constant(4)]];
constant uint Dv [[function_constant(5)]];
constant bool log_decay_input [[function_constant(6)]];
constant bool key_dim_multiple_of_32 [[function_constant(7)]];
constant bool value_dim_multiple_of_4 [[function_constant(8)]];
constant bool channel_decay [[function_constant(10)]];
constant uint decay_stride = channel_decay ? Dk : 1;
constant uint q_row_stride [[function_constant(11)]];
constant uint k_row_stride [[function_constant(12)]];
constant uint v_row_stride [[function_constant(13)]];
constant uint decay_row_stride [[function_constant(14)]];
constant uint beta_row_stride [[function_constant(15)]];
constant bool qk_l2norm [[function_constant(16)]];
constant float l2norm_epsilon = 1e-6;
constant float q_scale [[function_constant(17)]];
constant bool sigmoid_gate [[function_constant(18)]];
constant float gate_lower_bound [[function_constant(19)]];
constant bool sigmoid_beta [[function_constant(20)]];
constant bool softplus_gate [[function_constant(21)]];
constant uint reflections [[function_constant(22)]];

inline float gated_delta_sigmoid(float x) {
  return precise::divide(1.0f, 1.0f + precise::exp(-x));
}

// EWSOFTPLUS's softplus: x + log1p(exp(-x)) for x > 0, log1p(exp(x)) otherwise; log1p(t) is t(1 - t/2)
// below 1e-4, where log(1 + t) would round t away.
inline float gated_delta_softplus(float x) {
  const float t = precise::exp(-fabs(x));
  return max(x, 0.0f) + (t < 1e-4f ? t * (1.0f - 0.5f * t) : precise::log(1.0f + t));
}

// q, k and v may be the raw outputs of a causal convolution.
)" + checkpointConstants + R"(constant uint hv_per_hk = Hv / Hk;
constant uint dv_per_threadgroup = 4;
)" + historyCountConstant + R"(
kernel void gated_delta(
  device const input_t* q [[buffer(0)]],
  device const input_t* k [[buffer(1)]],
  device const input_t* v [[buffer(2)]],
  device const decay_t* log_decay [[buffer(3)]],
  device const beta_t* beta [[buffer(4)]],
  device const float* state_in [[buffer(5)]],
  device input_t* y [[buffer(6)]],
  device float* state_out [[buffer(7)]],
)" + loadMArgument + R"(  device const float* gate_bias [[buffer(9)]],
  device const float* gate_scale [[buffer(10)]],
  uint3 group [[threadgroup_position_in_grid]],
  uint3 tid [[thread_position_in_threadgroup]],
  ushort lane_id [[thread_index_in_simdgroup]]
) {
)" + loadMValue;
  if (pairedColumns)
    return shader + R"(
  // One SIMD group owns four value columns. Each half works on a pair,
  // reusing the query, keys and their norms across both columns.
  const uint hv = group.z % Hv;
  const uint b = group.z / Hv;
  const uint hk = hv / hv_per_hk;
  const uint dv = group.y * 4 + (lane_id / 16) * 2;
  const uint lane = lane_id % 16;
  const uint state_offset = (group.z * Dv + dv) * Dk;
  constexpr uint chunks = )" + std::to_string(stateElementsPerLane / 2) + R"(;
  float4 state[2 * chunks];
  for (uint n = 0; n < 2; ++n)
    for (uint c = 0; c < chunks; ++c)
      state[n * chunks + c] = float4(((device const packed_float4*)(state_in + state_offset + n * Dk))[c * 16 + lane]);
  q += b * T * q_row_stride + hk * Dk;
  k += b * T * k_row_stride + hk * Dk;
  v += b * T * v_row_stride + hv * Dv + dv;
  log_decay += b * T * decay_row_stride + hv;
  beta += b * T * beta_row_stride + hv;
  y += (b * T * Hv + hv) * Dv + dv;
  const float scale = -gate_scale[hv];
  const float bias = gate_bias[hv];
  for (uint t = 0; t < T; ++t) {
    const float decay = precise::exp(scale * gated_delta_softplus(float(log_decay[t * decay_row_stride]) + bias));
    for (uint i = 0; i < 2 * chunks; ++i)
      state[i] *= decay;
    // Allow independent key and value loads to overlap across updates.
    #pragma clang loop unroll_count(4)
    for (uint r = 0; r < reflections; ++r) {
      const float beta_in = float(beta[t * beta_row_stride + r * Hv]);
      const float gain = sigmoid_beta ? gated_delta_sigmoid(beta_in) : beta_in;
      float4 keys[chunks];
      float key_squares = 0;
      float2 memory = 0;
      for (uint c = 0; c < chunks; ++c) {
        keys[c] = float4(((device const packed_half4*)(k + t * k_row_stride + r * Hk * Dk))[c * 16 + lane]);
        key_squares += dot(keys[c], keys[c]);
        for (uint n = 0; n < 2; ++n)
          memory[n] += dot(state[n * chunks + c], keys[c]);
      }
      for (ushort mask = 1; mask < 16; mask *= 2) {
        key_squares += simd_shuffle_xor(key_squares, mask);
        memory += simd_shuffle_xor(memory, mask);
      }
      const float norm = qk_l2norm ? rsqrt(key_squares + l2norm_epsilon) : 1.0f;
      for (uint n = 0; n < 2; ++n) {
        const float delta = (float(v[t * v_row_stride + r * Hv * Dv + n]) - memory[n] * norm) * gain * norm;
        for (uint c = 0; c < chunks; ++c)
          state[n * chunks + c] += delta * keys[c];
      }
    }
    float query_squares = 0;
    float2 out = 0;
    for (uint c = 0; c < chunks; ++c) {
      const float4 query = float4(((device const packed_half4*)(q + t * q_row_stride))[c * 16 + lane]);
      query_squares += dot(query, query);
      for (uint n = 0; n < 2; ++n)
        out[n] += dot(state[n * chunks + c], query);
    }
    for (ushort mask = 1; mask < 16; mask *= 2) {
      query_squares += simd_shuffle_xor(query_squares, mask);
      out += simd_shuffle_xor(out, mask);
    }
    if (qk_l2norm)
      out *= rsqrt(query_squares + l2norm_epsilon) * q_scale;
    if (lane == 0)
      for (uint n = 0; n < 2; ++n)
        y[t * Hv * Dv + n] = input_t(out[n]);
  }
  for (uint n = 0; n < 2; ++n)
    for (uint c = 0; c < chunks; ++c)
      ((device packed_float4*)(state_out + state_offset + n * Dk))[c * 16 + lane] = packed_float4(state[n * chunks + c]);
}
)";
  shader += R"(  const uint dv = group.y * dv_per_threadgroup + tid.y;
  if (!value_dim_multiple_of_4 && dv >= Dv) {
    return;
  }
  const uint n = group.z;
  const uint b = n / Hv;
  const uint hv = n - b * Hv;
  const uint hk = hv / hv_per_hk;
)" + stateOffsetLine + R"(  constexpr int state_elements_per_lane = )" + std::to_string(stateElementsPerLane) + R"(;

  float state[state_elements_per_lane];
  for (uint i = 0; i < state_elements_per_lane; i++) {
    const uint dk = state_elements_per_lane * lane_id + i;
    state[i] = (key_dim_multiple_of_32 || dk < Dk) ? state_in[)" + stateInputOffset + R"( + dk] : 0.0f;
  }

  device const input_t* q_ptr = q + b * T * q_row_stride + hk * Dk;
  device const input_t* k_ptr = k + b * T * k_row_stride + hk * Dk;
  device const input_t* v_ptr = v + b * T * v_row_stride + hv * Dv + dv;
  device const decay_t* decay_ptr = log_decay + b * T * decay_row_stride + hv * decay_stride;
  device const beta_t* beta_ptr = beta + b * T * beta_row_stride + hv;
  device input_t* y_ptr = y + (b * T * Hv + hv) * Dv + dv;
  // The sigmoid gate's bias for the keys this lane owns, and the head's scale.
  float gate_bias_lane[state_elements_per_lane];
  const float head_gate_scale = sigmoid_gate ? gate_scale[hv] : 0.0f;
  for (uint i = 0; i < state_elements_per_lane; i++) {
    const uint dk = state_elements_per_lane * lane_id + i;
    gate_bias_lane[i] = (sigmoid_gate && (key_dim_multiple_of_32 || dk < Dk)) ? gate_bias[hv * Dk + dk] : 0.0f;
  }

  for (uint t = 0; t < T; t++) {
    const float head_gate = softplus_gate ? -gate_scale[hv] * gated_delta_softplus(static_cast<float>(decay_ptr[0]) + gate_bias[hv]) : static_cast<float>(decay_ptr[0]);
    const float head_decay = channel_decay ? 0.0f : (log_decay_input ? simd_broadcast_first((lane_id == 0) ? precise::exp(head_gate) : 0.0f) : head_gate);
    // Decay once per token, then apply all rank-one updates before the readout.
    for (uint r = 0; r < reflections; ++r) {
      float keys[state_elements_per_lane];
      float key_squares = 0.0f;
      float memory = 0.0f;
      for (uint i = 0; i < state_elements_per_lane; i++) {
        const uint dk = state_elements_per_lane * lane_id + i;
        const bool valid = key_dim_multiple_of_32 || dk < Dk;
        keys[i] = valid ? static_cast<float>(k_ptr[r * Hk * Dk + dk]) : 0.0f;
        if (valid) {
          if (r == 0) {
            float gate = channel_decay ? static_cast<float>(decay_ptr[dk]) : 0.0f;
            if (sigmoid_gate)
              gate = gate_lower_bound * gated_delta_sigmoid(head_gate_scale * (gate + gate_bias_lane[i]));
            state[i] *= channel_decay ? (log_decay_input ? precise::exp(gate) : gate) : head_decay;
          }
          key_squares += keys[i] * keys[i];
          memory += state[i] * keys[i];
        }
      }
      const float key_norm = qk_l2norm ? rsqrt(simd_sum(key_squares) + l2norm_epsilon) : 1.0f;
      memory = simd_sum(memory) * key_norm;
      const float beta_in = static_cast<float>(beta_ptr[r * Hv]);
      const float beta_value = sigmoid_beta ? gated_delta_sigmoid(beta_in) : beta_in;
      const float delta = (static_cast<float>(v_ptr[r * Hv * Dv]) - memory) * beta_value * key_norm;
      for (uint i = 0; i < state_elements_per_lane; i++)
        state[i] += delta * keys[i];
    }
    float out = 0.0f;
    float query_squares = 0.0f;
    for (uint i = 0; i < state_elements_per_lane; i++) {
      const uint dk = state_elements_per_lane * lane_id + i;
      if (key_dim_multiple_of_32 || dk < Dk) {
        const float query = static_cast<float>(q_ptr[dk]);
        query_squares += query * query;
        out += state[i] * query;
      }
    }
    const float query_norm = qk_l2norm ? rsqrt(simd_sum(query_squares) + l2norm_epsilon) * q_scale : 1.0f;
    out = simd_sum(out) * query_norm;
    if (lane_id == 0) {
      y_ptr[0] = static_cast<input_t>(out);
    }
)" + checkpointStore + R"(    q_ptr += q_row_stride;
    k_ptr += k_row_stride;
    v_ptr += v_row_stride;
    y_ptr += Hv * Dv;
    decay_ptr += decay_row_stride;
    beta_ptr += beta_row_stride;
  }
)" + finalStateStore + R"(
}
  )";
  return shader;
}

// The recurrence is sequential in time, so the work per step is what matters. Each SIMD
// group runs four value columns with eight lanes per column, each lane owning keyDim / 8
// state elements (keyDim / 32 float4 chunks; chunk c of lane j covers keys c * 32 + j * 4
// ... + 3, so the eight lanes read 32 consecutive keys). Reductions are three xor-shuffle
// stages. The threadgroup stages a block of timesteps of q, k, the decay (exponentiated
// once here rather than once per value column), v and beta in threadgroup memory, and
// writes the block's outputs coalesced.
std::string GatedDeltaKernel::createBlockedSource() const noexcept {
  const unsigned keyDim = 8 * stateElementsPerLane;
  const unsigned chunks = stateElementsPerLane / 4;
  const unsigned decayWidth = channelDecay ? keyDim : 1;
  const unsigned columns = 4 * simdGroups;
  const unsigned threads = 32 * simdGroups;
  const std::string sequenceLengthConstant = loadM ? "" : R"(constant uint T [[function_constant(1)]];
)";
  const std::string loadMArgument = loadM ? R"(  const device uint* loadM [[buffer(8)]],
)" : "";
  const std::string loadMValue = loadM ? R"(  const uniform<uint> T = make_uniform(loadM[0]);
)" : "";
  const std::string checkpointConstants = stateCheckpointing ? R"(constant uint state_checkpoint_count [[function_constant(9)]];
constant uint state_history_count = state_checkpoint_count + 1;
)" : "";
  const std::string stateInOffset = "((b * Hv + hv) * Dv + dv) * DK";
  const std::string stateOutOffset = stateCheckpointing ? "((b * state_history_count * Hv + hv) * Dv + dv) * DK" : stateInOffset;
  const std::string checkpointStore = stateCheckpointing ? R"(      const uint history_index = T - 1 - (t0 + tt);
      if (active && history_index > 0 && history_index <= state_checkpoint_count) {
        const uint offset = ((b * state_history_count * Hv + history_index * Hv + hv) * Dv + dv) * DK;
        for (uint c = 0; c < CHUNKS; c++)
          for (uint e = 0; e < 4; e++)
            state_out[offset + c * 32 + j * 4 + e] = state[c][e];
      }
)" : "";
  const std::string decayRead = channelDecay ? "tdecay[tt * (DK / 4) + c * 8 + j]" : "float4(tdecay[tt])";
  // Loads each thread's share of the timestep block starting at t0 into registers.
  const auto fetchBlock = [](const std::string& t0) {
    CodeWriter source;
    source.SetValue("T0", t0);
    source += R"(    {
      const uint fetch_steps = min((uint)TB, T - ({{T0}}));
      for (uint e = 0; e < QK_PER_THREAD; e++) {
        const uint i = tid + e * THREADS;
        const uint tt = i / DK;
        const uint d = i - tt * DK;
        const uint row = b * T + ({{T0}}) + tt;
        next_q[e] = (i < TB * DK && tt < fetch_steps) ? q[row * q_row_stride + hk * DK + d] : input_t(0);
        next_k[e] = (i < TB * DK && tt < fetch_steps) ? k[row * k_row_stride + hk * DK + d] : input_t(0);
      }
      for (uint e = 0; e < DECAY_PER_THREAD; e++) {
        const uint i = tid + e * THREADS;
        const uint tt = i / DECAY_WIDTH;
        const uint d = i - tt * DECAY_WIDTH;
        next_decay[e] = (i < TB * DECAY_WIDTH && tt < fetch_steps) ? static_cast<float>(decay[(b * T + ({{T0}}) + tt) * decay_row_stride + hv * DECAY_WIDTH + d]) : 0.0f;
      }
      for (uint e = 0; e < V_PER_THREAD; e++) {
        const uint i = tid + e * THREADS;
        const uint tt = i / COLUMNS;
        const uint c = i - tt * COLUMNS;
        next_v[e] = (i < TB * COLUMNS && tt < fetch_steps && dv_base + c < Dv) ? v[(b * T + ({{T0}}) + tt) * v_row_stride + hv * Dv + dv_base + c] : input_t(0);
      }
      next_beta = tid < fetch_steps ? static_cast<float>(beta[(b * T + ({{T0}}) + tid) * beta_row_stride + hv]) : 0.0f;
    })";
    return source.ToString();
  };
  std::string shader = R"(
#include <metal_stdlib>
using namespace metal;

typedef )" + inputMemoryPrecision.name() + R"( input_t;
typedef vec<input_t, 4> input4_t;
typedef )" + betaMemoryPrecision.name() + R"( beta_t;
typedef )" + decayMemoryPrecision.name() + R"( decay_t;

constant uint B [[function_constant(0)]];
)" + sequenceLengthConstant + R"(constant uint Hk [[function_constant(2)]];
constant uint Hv [[function_constant(3)]];
constant uint Dv [[function_constant(5)]];
constant bool log_decay_input [[function_constant(6)]];
constant uint q_row_stride [[function_constant(11)]];
constant uint k_row_stride [[function_constant(12)]];
constant uint v_row_stride [[function_constant(13)]];
constant uint decay_row_stride [[function_constant(14)]];
constant uint beta_row_stride [[function_constant(15)]];
constant bool qk_l2norm [[function_constant(16)]];
constant float l2norm_epsilon = 1e-6;
constant float q_scale [[function_constant(17)]];
constant bool sigmoid_gate [[function_constant(18)]];
constant float gate_lower_bound [[function_constant(19)]];
constant bool sigmoid_beta [[function_constant(20)]];
constant bool softplus_gate [[function_constant(21)]];

inline float gated_delta_sigmoid(float x) {
  return precise::divide(1.0f, 1.0f + precise::exp(-x));
}

// EWSOFTPLUS's softplus: x + log1p(exp(-x)) for x > 0, log1p(exp(x)) otherwise; log1p(t) is t(1 - t/2)
// below 1e-4, where log(1 + t) would round t away.
inline float gated_delta_softplus(float x) {
  const float t = precise::exp(-fabs(x));
  return max(x, 0.0f) + (t < 1e-4f ? t * (1.0f - 0.5f * t) : precise::log(1.0f + t));
}

// q, k and v may be the raw outputs of a causal convolution.
)" + checkpointConstants + R"(constant uint hv_per_hk = Hv / Hk;

#define DK )" + std::to_string(keyDim) + R"(
#define CHUNKS )" + std::to_string(chunks) + R"(
#define TB )" + std::to_string((unsigned)timeBlock) + R"(
#define COLUMNS )" + std::to_string(columns) + R"(
#define THREADS )" + std::to_string(threads) + R"(
#define DECAY_WIDTH )" + std::to_string(decayWidth) + R"(
#define SIMD_GROUPS )" + std::to_string((unsigned)simdGroups) + R"(

kernel void gated_delta(
  device const input_t* q [[buffer(0)]],
  device const input_t* k [[buffer(1)]],
  device const input_t* v [[buffer(2)]],
  device const decay_t* decay [[buffer(3)]],
  device const beta_t* beta [[buffer(4)]],
  device const float* state_in [[buffer(5)]],
  device input_t* y [[buffer(6)]],
  device float* state_out [[buffer(7)]],
)" + loadMArgument + R"(  device const float* gate_bias [[buffer(9)]],
  device const float* gate_scale [[buffer(10)]],
  uint3 group [[threadgroup_position_in_grid]],
  ushort sg [[simdgroup_index_in_threadgroup]],
  ushort lane [[thread_index_in_simdgroup]],
  ushort tid [[thread_index_in_threadgroup]]
) {
)" + loadMValue + R"(  threadgroup input4_t tq[TB * DK / 4];
  threadgroup input4_t tk[TB * DK / 4];
  threadgroup )" + (channelDecay ? "float4 tdecay[TB * DK / 4]" : "float tdecay[TB]") + R"(;
  threadgroup input_t tv[TB * COLUMNS];
  threadgroup float tbeta[TB];
  threadgroup input_t ty[TB * COLUMNS];
  threadgroup float tquery_norm[TB];
  threadgroup float tkey_norm[TB];

  const uint n = group.z;
  const uint b = n / Hv;
  const uint hv = n - b * Hv;
  const uint hk = hv / hv_per_hk;
  const uint dv_base = group.y * COLUMNS;
  const uint column = sg * 4 + lane / 8;
  const uint j = lane % 8;
  const uint dv = dv_base + column;
  const bool active = dv < Dv;

  float4 state[CHUNKS];
  {
    const uint offset = )" + stateInOffset + R"(;
    for (uint c = 0; c < CHUNKS; c++)
      for (uint e = 0; e < 4; e++)
        state[c][e] = active ? state_in[offset + c * 32 + j * 4 + e] : 0.0f;
  }

  // Each thread loads its share of a block into registers, then stages it. With prefetch, it loads
  // the next block while the current one runs, so the device latency hides behind the recurrence.
  constexpr uint QK_PER_THREAD = (TB * DK + THREADS - 1) / THREADS;
  constexpr uint DECAY_PER_THREAD = (TB * DECAY_WIDTH + THREADS - 1) / THREADS;
  constexpr uint V_PER_THREAD = (TB * COLUMNS + THREADS - 1) / THREADS;
  input_t next_q[QK_PER_THREAD], next_k[QK_PER_THREAD], next_v[V_PER_THREAD];
  float next_decay[DECAY_PER_THREAD], next_beta = 0.0f;
)" + (prefetch ? fetchBlock("0") : "") + R"(  for (uint t0 = 0; t0 < T; t0 += TB) {
    const uint steps = min((uint)TB, T - t0);
)" + (prefetch ? "" : fetchBlock("t0")) + R"(    threadgroup input_t* const q_stage = (threadgroup input_t*)tq;
    threadgroup input_t* const k_stage = (threadgroup input_t*)tk;
    threadgroup float* const decay_stage = (threadgroup float*)tdecay;
    for (uint e = 0; e < QK_PER_THREAD; e++) {
      const uint i = tid + e * THREADS;
      if (i < TB * DK) {
        q_stage[i] = next_q[e];
        k_stage[i] = next_k[e];
      }
    }
    for (uint e = 0; e < DECAY_PER_THREAD; e++) {
      const uint i = tid + e * THREADS;
      if (i < TB * DECAY_WIDTH) {
        const uint tt = i / DECAY_WIDTH;
        const uint d = i - tt * DECAY_WIDTH;
        float g = next_decay[e];
        if (sigmoid_gate) {
          g = gate_lower_bound * gated_delta_sigmoid(gate_scale[hv] * (g + gate_bias[hv * DECAY_WIDTH + d]));
        }
        if (softplus_gate && tt < steps) {
          g = -gate_scale[hv] * gated_delta_softplus(g + gate_bias[hv]);
        }
        decay_stage[i] = log_decay_input ? precise::exp(g) : g;
      }
    }
    for (uint e = 0; e < V_PER_THREAD; e++) {
      const uint i = tid + e * THREADS;
      if (i < TB * COLUMNS)
        tv[i] = next_v[e];
    }
    if (tid < TB)
      tbeta[tid] = (sigmoid_beta && tid < steps) ? gated_delta_sigmoid(next_beta) : next_beta;
    threadgroup_barrier(mem_flags::mem_threadgroup);
)" + (prefetch ? "    if (t0 + TB < T)\n" + fetchBlock("t0 + TB") : "") + R"(    if (qk_l2norm) {
      // A SIMD group per staged step reduces the norms of its query and key.
      for (uint tt = sg; tt < TB; tt += SIMD_GROUPS) {
        float query_squares = 0.0f;
        float key_squares = 0.0f;
        for (uint d = lane; d < DK; d += 32) {
          const float q_value = static_cast<float>(q_stage[tt * DK + d]);
          const float k_value = static_cast<float>(k_stage[tt * DK + d]);
          query_squares += q_value * q_value;
          key_squares += k_value * k_value;
        }
        query_squares = simd_sum(query_squares);
        key_squares = simd_sum(key_squares);
        if (lane == 0) {
          tquery_norm[tt] = rsqrt(query_squares + l2norm_epsilon) * q_scale;
          tkey_norm[tt] = rsqrt(key_squares + l2norm_epsilon);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint tt = 0; tt < steps; tt++) {
      float4 keys[CHUNKS];
      float memory = 0.0f;
      for (uint c = 0; c < CHUNKS; c++) {
        keys[c] = float4(tk[tt * (DK / 4) + c * 8 + j]);
        state[c] *= )" + decayRead + R"(;
        memory += dot(state[c], keys[c]);
      }
      memory += simd_shuffle_xor(memory, 1);
      memory += simd_shuffle_xor(memory, 2);
      memory += simd_shuffle_xor(memory, 4);
      // The normalized key is the key norm times the staged key, so the reductions take it once.
      const float key_norm = qk_l2norm ? tkey_norm[tt] : 1.0f;
      memory *= key_norm;
      const float delta = (static_cast<float>(tv[tt * COLUMNS + column]) - memory) * tbeta[tt] * key_norm;
      float out = 0.0f;
      for (uint c = 0; c < CHUNKS; c++) {
        state[c] += delta * keys[c];
        out += dot(state[c], float4(tq[tt * (DK / 4) + c * 8 + j]));
      }
      out += simd_shuffle_xor(out, 1);
      out += simd_shuffle_xor(out, 2);
      out += simd_shuffle_xor(out, 4);
      if (qk_l2norm)
        out *= tquery_norm[tt];
      if (j == 0)
        ty[tt * COLUMNS + column] = static_cast<input_t>(out);
)" + checkpointStore + R"(    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < TB * COLUMNS; i += THREADS) {
      const uint tt = i / COLUMNS;
      const uint c = i - tt * COLUMNS;
      if (tt < steps && dv_base + c < Dv)
        y[((b * T + t0 + tt) * Hv + hv) * Dv + dv_base + c] = ty[i];
    }
  }

  if (active) {
    const uint offset = )" + stateOutOffset + R"(;
    for (uint c = 0; c < CHUNKS; c++)
      for (uint e = 0; e < 4; e++)
        state_out[offset + c * 32 + j * 4 + e] = state[c][e];
  }
}
)";
  return shader;
}
