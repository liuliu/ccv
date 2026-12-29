#include "NASparseIndexedAttentionKernel.hpp"
#include "CodeWriter.hpp"
#include "../ccv_nnc_mfa.hpp"

uint16_t NASparseIndexedAttentionKernel::sparseHeadGroup() const noexcept {
  switch (variant) {
    case NASparseIndexedAttentionVariant::Threadgroup24:
      return 24;
    case NASparseIndexedAttentionVariant::Threadgroup64:
      return 16;
    case NASparseIndexedAttentionVariant::Threadgroup64D128:
      return 16;
    case NASparseIndexedAttentionVariant::Threadgroup16:
    default:
      return 16;
  }
}

uint16_t NASparseIndexedAttentionKernel::sparseExecutionSIMDGroups() const noexcept {
  if (variant == NASparseIndexedAttentionVariant::Threadgroup64D128) {
    return 4;
  }
  return variant == NASparseIndexedAttentionVariant::Threadgroup64 ? 4 : 1;
}

uint32_t NASparseIndexedAttentionKernel::threadgroupMemoryAllocation() const noexcept {
  if (variant == NASparseIndexedAttentionVariant::GroupedD256) {
    // Two buffers of each SIMD group's partial scores, 16 a lane.
    return 2 * groupedD256SIMDGroups * simdGroupSize * 16 * sizeof(float);
  }
  if (variant == NASparseIndexedAttentionVariant::Threadgroup64TwoPass) {
    // One dimension slice of the rows at a time.
    return dimBlock * threadgroupRowBlock * memoryPrecision.size();
  }
  if (denseOnly) {
    return headGroup * denseBlockColumns * denseExecutionSIMDGroups * memoryPrecision.size();
  }
  if (variant == NASparseIndexedAttentionVariant::Threadgroup64D128) {
    return (threadgroupHeadDimensionD128 * threadgroupRowBlockD128 + sparseHeadGroup() * sparseExecutionSIMDGroups() * threadgroupRowBlockD128) * memoryPrecision.size() + threadgroupRowBlockD128 * sizeof(uint32_t);
  }
  return headDimension * threadgroupRowBlock * memoryPrecision.size();
}

MTL::Size NASparseIndexedAttentionKernel::threadgroupSize() const noexcept {
  if (variant == NASparseIndexedAttentionVariant::GroupedD256) {
    return MTL::Size(simdGroupSize * groupedD256SIMDGroups, 1, 1);
  }
  if (variant == NASparseIndexedAttentionVariant::Threadgroup64TwoPass) {
    return MTL::Size(simdGroupSize * twoPassSIMDGroups, 1, 1);
  }
  if (denseOnly) {
    return MTL::Size(simdGroupSize * denseExecutionSIMDGroups, 1, 1);
  }
  if (variant == NASparseIndexedAttentionVariant::Threadgroup64D128) {
    return MTL::Size(simdGroupSize * sparseExecutionSIMDGroups(), 1, 1);
  }
  return MTL::Size(simdGroupSize * sparseExecutionSIMDGroups(), 1, 1);
}

MTL::Size NASparseIndexedAttentionKernel::threadgroupsPerGrid(uint32_t T, uint32_t H, uint32_t kvGroup) const noexcept {
  if (variant == NASparseIndexedAttentionVariant::GroupedD256) {
    // A threadgroup takes one token's heads of one key-value head; the key-value heads of
    // a token, which share its rows, run next to each other.
    return MTL::Size(H / kvGroup, T, 1);
  }
  if (variant == NASparseIndexedAttentionVariant::Threadgroup64TwoPass) {
    return MTL::Size((H + twoPassHeadGroup - 1) / twoPassHeadGroup, T, 1);
  }
  if (denseOnly) {
    return MTL::Size((H + headGroup - 1) / headGroup, (T + denseExecutionSIMDGroups - 1) / denseExecutionSIMDGroups, 1);
  }
  const uint32_t heads_per_threadgroup = sparseHeadGroup() * sparseExecutionSIMDGroups();
  return MTL::Size((H + heads_per_threadgroup - 1) / heads_per_threadgroup, T, 1);
}

uint32_t NASparseIndexedAttentionKernel::valuesThreadgroupMemoryAllocation() const noexcept {
  // Probabilities of the head group and one slice of value rows.
  return (twoPassHeadGroup + dimBlock) * threadgroupRowBlock * memoryPrecision.size();
}

MTL::Size NASparseIndexedAttentionKernel::valuesThreadgroupSize() const noexcept {
  return MTL::Size(simdGroupSize * twoPassSIMDGroups, 1, 1);
}

MTL::Size NASparseIndexedAttentionKernel::valuesThreadgroupsPerGrid(uint32_t T, uint32_t H) const noexcept {
  return MTL::Size((H + twoPassHeadGroup - 1) / twoPassHeadGroup, T, headDimension / dimBlock);
}

NASparseIndexedAttentionKernel::NASparseIndexedAttentionKernel(NASparseIndexedAttentionKernelDescriptor descriptor, MTL::Device *const device) {
  memoryPrecision = descriptor.memoryPrecision;
  attentionSinks = descriptor.attentionSinks;
  denseOnly = descriptor.denseOnly;
  loadRows = descriptor.loadRows;
  loadM = descriptor.loadM;
  loadK = descriptor.loadK;
  variant = descriptor.variant;
  source = createSource();
  auto string = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
  NS::Error* error = nil;
  auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
  // MPP tensor operations require Metal 4, including when built with an older SDK.
  if (options->languageVersion() < MTL::LanguageVersion(0x40000))
    options->setLanguageVersion(MTL::LanguageVersion(0x40000));
  library = NS::TransferPtr(device->newLibrary(string, options.get(), &error));
  CCV_NNC_MFA_CHECK_ERROR(error);
}

// Shared by every kernel that casts unnormalized probabilities for its values
// multiply.
std::string NASparseIndexedAttentionKernel::probabilityPeak() noexcept {
  return R"(
// A head's largest probability is stored as 2^12 rather than 1, so probabilities
// down to 2^-26 of it (about e^-18) stay normal in FP16.
constant float log2_probability_peak = 12;
)";
}

// Includes, shape function constants, and the blocked sparse row lookup shared
// by the sparse threadgroup kernels.
std::string NASparseIndexedAttentionKernel::sparsePreamble() const noexcept {
  std::string text = R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>

using namespace metal;
using namespace mpp::tensor_ops;

typedef {{REAL}} real;
)" + probabilityPeak() + R"(
{{T_FUNCTION_CONSTANT}})";
  if (!loadRows) {
    text += R"(
constant uint dense_rows [[function_constant(1)]];
constant uint sparse_rows [[function_constant(2)]];)";
  }
  text += R"(
constant uint H [[function_constant(3)]];
{{K_FUNCTION_CONSTANT}}constant bool is_causal [[function_constant(5)]];)";
  if (attentionSinks) {
    text += R"(
constant uint sink_head_stride [[function_constant(6)]];)";
  }
  text += R"(
constant float scale [[function_constant(7)]];
constant uint sliding_window [[function_constant(8)]];
constant uint block_size [[function_constant(9)]];

// Blocked sparse indices: virtual entry i reads block indices[i / block_size].
inline int sparse_row(device const int* row_indices, uint i) {
  if (block_size <= 1) {
    return row_indices[i];
  }
  const int base = row_indices[i / block_size];
  return base < 0 ? base : base * int(block_size) + int(i % block_size);
}
)";
  return text;
}

// Visible dense rows [dense_start, dense_end) of query token `token`.
std::string NASparseIndexedAttentionKernel::causalDenseRange() noexcept {
  return R"(  uint dense_start = 0;
  uint dense_end = dense_rows;
  if (is_causal) {
    const int causal_end = int(dense_rows) - int(T) + int(token) + 1;
    dense_end = uint(clamp(causal_end, 0, int(dense_rows)));
    if (sliding_window > 0 && dense_end > sliding_window) {
      dense_start = dense_end - sliding_window;
    }
    if (block_size > 1) {
      dense_start = dense_end / block_size * block_size;
    }
  }
)";
}

void NASparseIndexedAttentionKernel::createThreadgroupAttendBlock(CodeWriter& source) const noexcept {
  source += R"(
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (ushort k = 0; k < K_edge; k += {{DIM_BLOCK}}u) {
    auto mQ_k = Q.slice<{{DIM_BLOCK}}, {{SPARSE_HEAD_GROUP}}>(k, token * H + head_base);
    auto mK_k = KV.slice<{{DIM_BLOCK}}, {{THREADGROUP_ROW_BLOCK}}>(k, 0);
    qk_op.run(mQ_k, mK_k, cS);
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cS.get_capacity(); ++i) {
    if (cS.is_valid_element(i)) {
      auto idx = cS.get_multidimensional_index(i);
      cS[i] = (idx[0] >= int(block_rows) || head_base + uint(idx[1]) >= H) ? -numeric_limits<float>::infinity() : cS[i];
    }
  }
  auto cM_new = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  reduce_rows(cS, cM_new, reduction_operation::max, -numeric_limits<float>::infinity());
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cM.get_capacity(); ++i) {
    if (cM.is_valid_element(i)) {
      correction[i] = 1;
      const float new_m = cM_new[i] * dot_scale - log2_probability_peak;
      if (new_m > cM[i]) {
        correction[i] = fast::exp2(cM[i] - new_m);
        cM[i] = new_m;
      }
    }
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cS.get_capacity(); ++i) {
    if (cS.is_valid_element(i)) {
      auto idx = cS.get_multidimensional_index(i);
      auto it = cS.get_iterator(i);
      auto dst_it = cM.map_iterator(it);
      // Sum the same rounded probabilities that the values multiply consumes.
      cS[i] = (idx[0] >= int(block_rows)) ? 0 : float(real(fast::exp2(cS[i] * dot_scale - *dst_it)));
    }
  }
  auto cL_new = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  reduce_rows(cS, cL_new, reduction_operation::sum, (float)0);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cL.get_capacity(); ++i) {
    if (cL.is_valid_element(i)) {
      cL[i] = cL[i] * correction[i] + cL_new[i];
    }
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cO0.get_capacity(); ++i) {
    if (cO0.is_valid_element(i)) {
      auto it = cO0.get_iterator(i);
      auto dst_it = correction.map_iterator(it);
      cO0[i] *= *dst_it;
      cO1[i] *= *dst_it;
      cO2[i] *= *dst_it;
      cO3[i] *= *dst_it;
    }
  }
  simdgroup_barrier(mem_flags::mem_none);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cS.get_capacity(); ++i) {
    if (cS.is_valid_element(i)) {
      cP[i] = (real)cS[i];
    }
  }
  {
    auto mV0 = KV.slice<{{DIM_BLOCK}}, {{THREADGROUP_ROW_BLOCK}}>(0, 0);
    pv_op.run(cP, mV0, cO0);
  }
  {
    auto mV1 = KV.slice<{{DIM_BLOCK}}, {{THREADGROUP_ROW_BLOCK}}>({{DIM_BLOCK}}, 0);
    pv_op.run(cP, mV1, cO1);
  }
  {
    auto mV2 = KV.slice<{{DIM_BLOCK}}, {{THREADGROUP_ROW_BLOCK}}>({{DIM_BLOCK_2}}, 0);
    pv_op.run(cP, mV2, cO2);
  }
  {
    auto mV3 = KV.slice<{{DIM_BLOCK}}, {{THREADGROUP_ROW_BLOCK}}>({{DIM_BLOCK_3}}, 0);
    pv_op.run(cP, mV3, cO3);
  }
)";
}

std::string NASparseIndexedAttentionKernel::createSource() const noexcept {
  if (variant == NASparseIndexedAttentionVariant::GroupedD256) {
    return createGroupedD256Source();
  }
  if (denseOnly) {
    return createDenseOnlySource();
  }
  if (variant == NASparseIndexedAttentionVariant::Threadgroup64D128) {
    return createThreadgroupD128Source();
  }
  if (variant == NASparseIndexedAttentionVariant::Threadgroup64TwoPass) {
    return createThreadgroupTwoPassSource();
  }
  return createThreadgroupSource();
}

std::string NASparseIndexedAttentionKernel::createDenseOnlySource() const noexcept {
  CodeWriter source;
  source.SetValue("T_FUNCTION_CONSTANT", loadM ? "" : "constant uint T [[function_constant(0)]];\n");
  source.SetValue("REAL", memoryPrecision.name());
  source.SetValue("HEAD_DIMENSION", std::to_string(headDimension));
  source.SetValue("HEAD_GROUP", std::to_string(headGroup));
  source.SetValue("DENSE_BLOCK_COLUMNS", std::to_string(denseBlockColumns));
  source.SetValue("DENSE_EXECUTION_SIMD_GROUPS", std::to_string(denseExecutionSIMDGroups));
  source.SetValue("DIM_BLOCK", std::to_string(dimBlock));
  source.SetValue("DIM_BLOCK_2", std::to_string(dimBlock * 2));
  source.SetValue("DIM_BLOCK_3", std::to_string(dimBlock * 3));
  source += R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>

using namespace metal;
using namespace mpp::tensor_ops;

typedef {{REAL}} real;
)";
  source += probabilityPeak();
  source += R"(
{{T_FUNCTION_CONSTANT}}\)";
  if (!loadRows) {
    source += R"(
constant uint dense_rows [[function_constant(1)]];\)";
  }
  source += R"(
constant uint H [[function_constant(3)]];
constant bool is_causal [[function_constant(5)]];\)";
  if (attentionSinks) {
    source += R"(
constant uint sink_head_stride [[function_constant(6)]];\)";
  }
  source += R"(
constant float scale [[function_constant(7)]];
constant uint sliding_window [[function_constant(8)]];
constant uint block_size [[function_constant(9)]];

constant uint K_edge = {{HEAD_DIMENSION}}u + 1u - {{DIM_BLOCK}}u;
constant float log2_e = 1.442695041f;

kernel void sparse_indexed_attention(
  device real* q [[buffer(0)]],
  device real* dense_k [[buffer(1)]],
)";
  if (attentionSinks) {
    source += R"(
  device const real* sinks [[buffer(4)]],
)";
  }
  source += R"(
  device real* out [[buffer(5)]],\)";
  if (loadRows || loadM) {
    source += R"(
  constant uint4& runtime_rows [[buffer(6)]],\)";
  }
  source += R"(
  threadgroup uchar* threadgroup_block [[threadgroup(0)]],
  ushort sgid [[simdgroup_index_in_threadgroup]],
  uint2 tgid [[threadgroup_position_in_grid]]
) {\)";
  if (loadM)
    source += "  const uniform<uint> T = make_uniform(runtime_rows.z);\n";
  if (loadRows) {
    source += R"(
  const uniform<uint> dense_rows = make_uniform(runtime_rows.x);\)";
  }
  source += R"(
  const uint head_base = tgid.x * {{HEAD_GROUP}}u;
  const uint token = tgid.y * {{DENSE_EXECUTION_SIMD_GROUPS}}u + uint(sgid);
  if (head_base >= H || token >= T) {
    return;
  }
  auto Q = tensor<device real, dextents<int32_t, 2>, tensor_inline>(q, dextents<int32_t, 2>({{HEAD_DIMENSION}}, int(T * H)));
  auto K = tensor<device real, dextents<int32_t, 2>, tensor_inline>(dense_k, dextents<int32_t, 2>({{HEAD_DIMENSION}}, int(dense_rows)));
  auto V = tensor<device real, dextents<int32_t, 2>, tensor_inline>(dense_k, dextents<int32_t, 2>({{HEAD_DIMENSION}}, int(dense_rows)));
  threadgroup real* P_buf = (threadgroup real*)threadgroup_block + {{DENSE_BLOCK_COLUMNS}}u * {{HEAD_GROUP}}u * uint(sgid);
  auto P = tensor<threadgroup real, dextents<int32_t, 2>, tensor_inline>(P_buf, extents<int32_t, {{DENSE_BLOCK_COLUMNS}}, {{HEAD_GROUP}}>());
  constexpr auto qk_desc = matmul2d_descriptor({{HEAD_GROUP}}, {{DENSE_BLOCK_COLUMNS}}, {{DIM_BLOCK}}, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<1>> qk_op;
  constexpr auto pv_desc = matmul2d_descriptor({{HEAD_GROUP}}, {{DIM_BLOCK}}, {{DENSE_BLOCK_COLUMNS}}, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroups<1>> pv_op;
  auto mQ = Q.slice<{{DIM_BLOCK}}, {{HEAD_GROUP}}>(0, token * H + head_base);
  auto mK = K.slice<{{DIM_BLOCK}}, {{DENSE_BLOCK_COLUMNS}}>(0, 0);
  auto cS = qk_op.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  auto cM = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  auto cL = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  auto correction = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  auto mV = V.slice<{{DIM_BLOCK}}, {{DENSE_BLOCK_COLUMNS}}>(0, 0);
  auto cO0 = pv_op.get_destination_cooperative_tensor<decltype(P), decltype(mV), float>();
  auto cO1 = pv_op.get_destination_cooperative_tensor<decltype(P), decltype(mV), float>();
  auto cO2 = pv_op.get_destination_cooperative_tensor<decltype(P), decltype(mV), float>();
  auto cO3 = pv_op.get_destination_cooperative_tensor<decltype(P), decltype(mV), float>();
)";
  if (attentionSinks) {
    source += R"(
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cM.get_capacity(); ++i) {
    if (cM.is_valid_element(i)) {
      auto idx = cM.get_multidimensional_index(i);
      const uint head = head_base + uint(idx[0]);
      // The sink starts as the maximum, so its probability is the peak.
      cM[i] = (head >= H) ? -numeric_limits<float>::infinity() : (float)sinks[head * sink_head_stride] * log2_e - log2_probability_peak;
      cL[i] = (head >= H) ? numeric_limits<float>::denorm_min() : fast::exp2(log2_probability_peak);
    }
  }
)";
  } else {
    source += R"(
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cM.get_capacity(); ++i) {
    if (cM.is_valid_element(i)) {
      cM[i] = -numeric_limits<float>::infinity();
      cL[i] = numeric_limits<float>::denorm_min();
    }
  }
)";
  }
  source += R"(
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cO0.get_capacity(); ++i) {
    if (cO0.is_valid_element(i)) {
      cO0[i] = 0;
      cO1[i] = 0;
      cO2[i] = 0;
      cO3[i] = 0;
    }
  }
\)";
  source += causalDenseRange() + "\\";
  source += R"(  const uint dense_count = dense_end - dense_start;
  const uint dense_full_count = (dense_count / {{DENSE_BLOCK_COLUMNS}}u) * {{DENSE_BLOCK_COLUMNS}}u;
  const uint dense_remainder = dense_count - dense_full_count;
  const float dot_scale = scale * log2_e;
  for (uint off = 0; off < dense_full_count; off += {{DENSE_BLOCK_COLUMNS}}u) {
    const uint c = dense_start + off;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        cS[i] = 0;
      }
    }
    #pragma clang loop unroll(full)
    for (ushort k = 0; k < K_edge; k += {{DIM_BLOCK}}u) {
      auto mQ_k = Q.slice<{{DIM_BLOCK}}, {{HEAD_GROUP}}>(k, token * H + head_base);
      auto mK_k = K.slice<{{DIM_BLOCK}}, {{DENSE_BLOCK_COLUMNS}}>(k, c);
      qk_op.run(mQ_k, mK_k, cS);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        const uint head = head_base + uint(idx[1]);
        cS[i] = (head >= H) ? -numeric_limits<float>::infinity() : cS[i];
      }
    }
    auto cM_new = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
    reduce_rows(cS, cM_new, reduction_operation::max, -numeric_limits<float>::infinity());
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cM.get_capacity(); ++i) {
      if (cM.is_valid_element(i)) {
        correction[i] = 1;
        const float new_m = cM_new[i] * dot_scale - log2_probability_peak;
        if (new_m > cM[i]) {
          correction[i] = fast::exp2(cM[i] - new_m);
          cM[i] = new_m;
        }
      }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        auto it = cS.get_iterator(i);
        auto dst_it = cM.map_iterator(it);
        // Sum the same rounded probabilities that the values multiply consumes.
        cS[i] = float(real(fast::exp2(cS[i] * dot_scale - *dst_it)));
      }
    }
    auto cL_new = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
    reduce_rows(cS, cL_new, reduction_operation::sum, (float)0);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cL.get_capacity(); ++i) {
      if (cL.is_valid_element(i)) {
        cL[i] = cL[i] * correction[i] + cL_new[i];
      }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO0.get_capacity(); ++i) {
      if (cO0.is_valid_element(i)) {
        auto it = cO0.get_iterator(i);
        auto dst_it = correction.map_iterator(it);
        cO0[i] *= *dst_it;
        cO1[i] *= *dst_it;
        cO2[i] *= *dst_it;
        cO3[i] *= *dst_it;
      }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        P_buf[idx[0] + idx[1] * {{DENSE_BLOCK_COLUMNS}}] = (real)cS[i];
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto mV0 = V.slice<{{DIM_BLOCK}}, {{DENSE_BLOCK_COLUMNS}}>(0, c);
      pv_op.run(P, mV0, cO0);
    }
    {
      auto mV1 = V.slice<{{DIM_BLOCK}}, {{DENSE_BLOCK_COLUMNS}}>({{DIM_BLOCK}}, c);
      pv_op.run(P, mV1, cO1);
    }
    {
      auto mV2 = V.slice<{{DIM_BLOCK}}, {{DENSE_BLOCK_COLUMNS}}>({{DIM_BLOCK_2}}, c);
      pv_op.run(P, mV2, cO2);
    }
    {
      auto mV3 = V.slice<{{DIM_BLOCK}}, {{DENSE_BLOCK_COLUMNS}}>({{DIM_BLOCK_3}}, c);
      pv_op.run(P, mV3, cO3);
    }
  }
  if (dense_remainder > 0) {
    const uint c = dense_start + dense_full_count;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        cS[i] = idx[0] >= int(dense_remainder) ? -numeric_limits<float>::infinity() : 0;
      }
    }
    #pragma clang loop unroll(full)
    for (ushort k = 0; k < K_edge; k += {{DIM_BLOCK}}u) {
      auto mQ_k = Q.slice<{{DIM_BLOCK}}, {{HEAD_GROUP}}>(k, token * H + head_base);
      auto mK_k = K.slice<{{DIM_BLOCK}}, {{DENSE_BLOCK_COLUMNS}}>(k, c);
      qk_op.run(mQ_k, mK_k, cS);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        const uint head = head_base + uint(idx[1]);
        if (idx[0] >= int(dense_remainder) || head >= H) {
          cS[i] = -numeric_limits<float>::infinity();
        }
      }
    }
    auto cM_new = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
    reduce_rows(cS, cM_new, reduction_operation::max, -numeric_limits<float>::infinity());
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cM.get_capacity(); ++i) {
      if (cM.is_valid_element(i)) {
        correction[i] = 1;
        const float new_m = cM_new[i] * dot_scale - log2_probability_peak;
        if (new_m > cM[i]) {
          correction[i] = fast::exp2(cM[i] - new_m);
          cM[i] = new_m;
        }
      }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        auto it = cS.get_iterator(i);
        auto dst_it = cM.map_iterator(it);
        auto idx = cS.get_multidimensional_index(i);
        const uint head = head_base + uint(idx[1]);
        if (idx[0] >= int(dense_remainder) || head >= H) {
          cS[i] = 0;
        } else {
          cS[i] = float(real(fast::exp2(cS[i] * dot_scale - *dst_it)));
        }
      }
    }
    auto cL_new = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
    reduce_rows(cS, cL_new, reduction_operation::sum, (float)0);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cL.get_capacity(); ++i) {
      if (cL.is_valid_element(i)) {
        cL[i] = cL[i] * correction[i] + cL_new[i];
      }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO0.get_capacity(); ++i) {
      if (cO0.is_valid_element(i)) {
        auto it = cO0.get_iterator(i);
        auto dst_it = correction.map_iterator(it);
        cO0[i] *= *dst_it;
        cO1[i] *= *dst_it;
        cO2[i] *= *dst_it;
        cO3[i] *= *dst_it;
      }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        if (idx[0] >= int(dense_remainder)) {
          P_buf[idx[0] - dense_remainder + idx[1] * {{DENSE_BLOCK_COLUMNS}}] = 0;
        } else {
          P_buf[{{DENSE_BLOCK_COLUMNS}}u - dense_remainder + uint(idx[0]) + uint(idx[1]) * {{DENSE_BLOCK_COLUMNS}}u] = (real)cS[i];
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto mP = P.slice<dynamic_extent, {{HEAD_GROUP}}>({{DENSE_BLOCK_COLUMNS}}u - dense_remainder, 0);
    constexpr auto pv_remainder_desc = matmul2d_descriptor({{HEAD_GROUP}}, {{DIM_BLOCK}}, dynamic_length_v<int>, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_remainder_desc, execution_simdgroups<1>> pv_remainder_op;
    {
      auto mV0 = V.slice<{{DIM_BLOCK}}, dynamic_extent>(0, c);
      pv_remainder_op.run(mP, mV0, cO0);
    }
    {
      auto mV1 = V.slice<{{DIM_BLOCK}}, dynamic_extent>({{DIM_BLOCK}}, c);
      pv_remainder_op.run(mP, mV1, cO1);
    }
    {
      auto mV2 = V.slice<{{DIM_BLOCK}}, dynamic_extent>({{DIM_BLOCK_2}}, c);
      pv_remainder_op.run(mP, mV2, cO2);
    }
    {
      auto mV3 = V.slice<{{DIM_BLOCK}}, dynamic_extent>({{DIM_BLOCK_3}}, c);
      pv_remainder_op.run(mP, mV3, cO3);
    }
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cO0.get_capacity(); ++i) {
    if (cO0.is_valid_element(i)) {
      auto idx = cO0.get_multidimensional_index(i);
      const uint head = head_base + uint(idx[1]);
      if (head < H) {
        auto it = cO0.get_iterator(i);
        auto dst_it = cL.map_iterator(it);
        const float inv_l = fast::divide(1, *dst_it);
        device real* out_head = out + (token * H + head) * {{HEAD_DIMENSION}}u;
        out_head[idx[0]] = (real)(cO0[i] * inv_l);
        out_head[idx[0] + {{DIM_BLOCK}}u] = (real)(cO1[i] * inv_l);
        out_head[idx[0] + {{DIM_BLOCK_2}}u] = (real)(cO2[i] * inv_l);
        out_head[idx[0] + {{DIM_BLOCK_3}}u] = (real)(cO3[i] * inv_l);
      }
    }
  }
}
)";
  return source.ToString();
}

std::string NASparseIndexedAttentionKernel::createThreadgroupSource() const noexcept {
  CodeWriter source;
  source.SetValue("T_FUNCTION_CONSTANT", loadM ? "" : "constant uint T [[function_constant(0)]];\n");
  source.SetValue("K_FUNCTION_CONSTANT", loadK ? "" : "constant uint K [[function_constant(4)]];\n");
  source.SetValue("REAL", memoryPrecision.name());
  source.SetValue("HEAD_DIMENSION", std::to_string(headDimension));
  source.SetValue("SPARSE_EXECUTION_SIMD_GROUPS", std::to_string(sparseExecutionSIMDGroups()));
  source.SetValue("SPARSE_HEAD_GROUP", std::to_string(sparseHeadGroup()));
  source.SetValue("SPARSE_THREADS", std::to_string(simdGroupSize * sparseExecutionSIMDGroups()));
  source.SetValue("THREADGROUP_ROW_BLOCK", std::to_string(threadgroupRowBlock));
  source.SetValue("DIM_BLOCK", std::to_string(dimBlock));
  source.SetValue("DIM_BLOCK_2", std::to_string(dimBlock * 2));
  source.SetValue("DIM_BLOCK_3", std::to_string(dimBlock * 3));
  source += sparsePreamble() + "\\";
  source += R"(
constant uint K_edge = {{HEAD_DIMENSION}}u + 1u - {{DIM_BLOCK}}u;
constant float log2_e = 1.442695041f;

kernel void sparse_indexed_attention(
  device real* q [[buffer(0)]],
  device real* dense_k [[buffer(1)]],
  device real* sparse_k [[buffer(2)]],
  device const int* indices [[buffer(3)]],
)";
  if (attentionSinks) {
    source += R"(
  device const real* sinks [[buffer(4)]],
)";
  }
  source += R"(
  device real* out [[buffer(5)]],\)";
  if (loadRows || loadM || loadK) {
    source += R"(
  constant uint4& runtime_rows [[buffer(6)]],\)";
  }
  source += R"(
  threadgroup uchar* threadgroup_block [[threadgroup(0)]],
  ushort sgid [[simdgroup_index_in_threadgroup]],
  ushort tid [[thread_index_in_threadgroup]],
  uint2 tgid [[threadgroup_position_in_grid]]
) {\)";
  if (loadM)
    source += "  const uniform<uint> T = make_uniform(runtime_rows.z);\n";
  if (loadK)
    source += "  const uniform<uint> K = make_uniform(runtime_rows.w);\n";
  if (loadRows) {
    source += R"(
  const uniform<uint> dense_rows = make_uniform(runtime_rows.x);
  const uniform<uint> sparse_rows = make_uniform(runtime_rows.y);\)";
  }
  source += R"(
  const uint head_base = (tgid.x * {{SPARSE_EXECUTION_SIMD_GROUPS}}u + uint(sgid)) * {{SPARSE_HEAD_GROUP}}u;
  const uint token = tgid.y;
  if (token >= T || head_base >= H) {
    return;
  }
  threadgroup real* KV_buf = (threadgroup real*)threadgroup_block;
  auto Q = tensor<device real, dextents<int32_t, 2>, tensor_inline>(q, dextents<int32_t, 2>({{HEAD_DIMENSION}}, int(T * H)));
  auto KV = tensor<threadgroup real, dextents<int32_t, 2>, tensor_inline>(KV_buf, extents<int32_t, {{HEAD_DIMENSION}}, {{THREADGROUP_ROW_BLOCK}}>());
  constexpr auto qk_desc = matmul2d_descriptor({{SPARSE_HEAD_GROUP}}, {{THREADGROUP_ROW_BLOCK}}, {{DIM_BLOCK}}, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<1>> qk_op;
  constexpr auto pv_desc = matmul2d_descriptor({{SPARSE_HEAD_GROUP}}, {{DIM_BLOCK}}, {{THREADGROUP_ROW_BLOCK}}, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroups<1>> pv_op;
  auto mQ = Q.slice<{{DIM_BLOCK}}, {{SPARSE_HEAD_GROUP}}>(0, token * H + head_base);
  auto mK = KV.slice<{{DIM_BLOCK}}, {{THREADGROUP_ROW_BLOCK}}>(0, 0);
  auto cS = qk_op.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  auto cM = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  auto cL = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  auto correction = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  auto mV = KV.slice<{{DIM_BLOCK}}, {{THREADGROUP_ROW_BLOCK}}>(0, 0);
  auto cP = pv_op.get_left_input_cooperative_tensor<real, real, float>();
  auto cO0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(cP)>, decltype(mV), float>();
  auto cO1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(cP)>, decltype(mV), float>();
  auto cO2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(cP)>, decltype(mV), float>();
  auto cO3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(cP)>, decltype(mV), float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cM.get_capacity(); ++i) {
    if (cM.is_valid_element(i)) {
      cM[i] = -numeric_limits<float>::infinity();
      cL[i] = 0;
    }
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cO0.get_capacity(); ++i) {
    if (cO0.is_valid_element(i)) {
      cO0[i] = 0;
      cO1[i] = 0;
      cO2[i] = 0;
      cO3[i] = 0;
    }
  }
  const float dot_scale = scale * log2_e;
\)";
  source += causalDenseRange() + "\\";
  source += R"(  for (uint dense_base = dense_start; dense_base < dense_end; dense_base += {{THREADGROUP_ROW_BLOCK}}u) {
    uint block_rows = min({{THREADGROUP_ROW_BLOCK}}u, dense_end - dense_base);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        cS[i] = 0;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint load_idx = uint(tid); load_idx < {{HEAD_DIMENSION}}u * {{THREADGROUP_ROW_BLOCK}}u; load_idx += {{SPARSE_THREADS}}u) {
      const uint d = load_idx % {{HEAD_DIMENSION}}u;
      const uint row = load_idx / {{HEAD_DIMENSION}}u;
      if (row < block_rows) {
        KV_buf[load_idx] = dense_k[(dense_base + row) * {{HEAD_DIMENSION}}u + d];
      } else {
        KV_buf[load_idx] = (real)0;
      }
    }
)";
  createThreadgroupAttendBlock(source);
  source += R"(
  }
  device const int* row_indices = indices + token * K;
  bool stop_sparse = false;
  const uint sparse_capacity = K * block_size;
  for (uint sparse_base = 0; sparse_base < sparse_capacity && !stop_sparse; sparse_base += {{THREADGROUP_ROW_BLOCK}}u) {
    uint block_rows = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < {{THREADGROUP_ROW_BLOCK}}u; j++) {
      if (sparse_base + j >= sparse_capacity) {
        stop_sparse = true;
        break;
      }
      const int idx = sparse_row(row_indices, sparse_base + j);
      if (idx < 0) {
        stop_sparse = true;
        break;
      }
      if (uint(idx) >= sparse_rows) {
        stop_sparse = true;
        break;
      }
      block_rows++;
    }
    if (block_rows == 0) {
      continue;
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        cS[i] = 0;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint load_idx = uint(tid); load_idx < {{HEAD_DIMENSION}}u * {{THREADGROUP_ROW_BLOCK}}u; load_idx += {{SPARSE_THREADS}}u) {
      const uint d = load_idx % {{HEAD_DIMENSION}}u;
      const uint row = load_idx / {{HEAD_DIMENSION}}u;
      if (row < block_rows) {
        KV_buf[load_idx] = sparse_k[uint(sparse_row(row_indices, sparse_base + row)) * {{HEAD_DIMENSION}}u + d];
      } else {
        KV_buf[load_idx] = (real)0;
      }
    }
)";
  createThreadgroupAttendBlock(source);
  source += R"(
  }
)";
  if (attentionSinks) {
    source += R"(
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cM.get_capacity(); ++i) {
    if (cM.is_valid_element(i)) {
      auto idx = cM.get_multidimensional_index(i);
      const uint head = head_base + uint(idx[0]);
      const float score = (head >= H) ? -numeric_limits<float>::infinity() : (float)sinks[head * sink_head_stride] * log2_e;
      const float old_m = cM[i];
      const float new_m = max(old_m, score);
      correction[i] = fast::exp2(old_m - new_m);
      cL[i] = cL[i] * correction[i] + fast::exp2(score - new_m);
    }
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cO0.get_capacity(); ++i) {
    if (cO0.is_valid_element(i)) {
      auto it = cO0.get_iterator(i);
      auto dst_it = correction.map_iterator(it);
      cO0[i] *= *dst_it;
      cO1[i] *= *dst_it;
      cO2[i] *= *dst_it;
      cO3[i] *= *dst_it;
    }
  }
)";
  }
  source += R"(
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cO0.get_capacity(); ++i) {
    if (cO0.is_valid_element(i)) {
      auto idx = cO0.get_multidimensional_index(i);
      const uint head = head_base + uint(idx[1]);
      if (head >= H) {
        continue;
      }
      auto it = cO0.get_iterator(i);
      auto dst_it = cL.map_iterator(it);
      const float inv_l = (*dst_it == 0) ? 0 : fast::divide(1, *dst_it);
      const real r0 = (real)(cO0[i] * inv_l);
      const real r1 = (real)(cO1[i] * inv_l);
      const real r2 = (real)(cO2[i] * inv_l);
      const real r3 = (real)(cO3[i] * inv_l);
      device real* out_head = out + (token * H + head) * {{HEAD_DIMENSION}}u;
      out_head[idx[0]] = r0;
      out_head[idx[0] + {{DIM_BLOCK}}u] = r1;
      out_head[idx[0] + {{DIM_BLOCK_2}}u] = r2;
      out_head[idx[0] + {{DIM_BLOCK_3}}u] = r3;
    }
  }
}
)";
  return source.ToString();
}

void NASparseIndexedAttentionKernel::createThreadgroupD128AttendBlock(CodeWriter& source) const noexcept {
  source += R"(
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cS.get_capacity(); ++i) {
    if (cS.is_valid_element(i)) {
      cS[i] = 0;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint load_idx = uint(tid); load_idx < {{HEAD_DIMENSION_D128}}u * {{THREADGROUP_ROW_BLOCK_D128}}u; load_idx += {{SPARSE_THREADS_D128}}u) {
    const uint d = load_idx % {{HEAD_DIMENSION_D128}}u;
    const uint row = load_idx / {{HEAD_DIMENSION_D128}}u;
    KV_buf[load_idx] = (row < block_rows) ? kv_source[row_ids[row] * {{HEAD_DIMENSION_D128}}u + d] : (real)0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  qk_op.run(mQ, mK, cS);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cS.get_capacity(); ++i) {
    if (cS.is_valid_element(i)) {
      auto idx = cS.get_multidimensional_index(i);
      cS[i] = (idx[0] >= int(block_rows) || head_base + uint(idx[1]) >= H) ? -numeric_limits<float>::infinity() : cS[i];
    }
  }
  auto cM_new = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  reduce_rows(cS, cM_new, reduction_operation::max, -numeric_limits<float>::infinity());
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cM.get_capacity(); ++i) {
    if (cM.is_valid_element(i)) {
      correction[i] = 1;
      const float new_m = cM_new[i] * dot_scale - log2_probability_peak;
      if (new_m > cM[i]) {
        correction[i] = fast::exp2(cM[i] - new_m);
        cM[i] = new_m;
      }
    }
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cS.get_capacity(); ++i) {
    if (cS.is_valid_element(i)) {
      auto idx = cS.get_multidimensional_index(i);
      auto it = cS.get_iterator(i);
      auto dst_it = cM.map_iterator(it);
      // Sum the same rounded probabilities that the values multiply consumes.
      cS[i] = (idx[0] >= int(block_rows)) ? 0 : float(real(fast::exp2(cS[i] * dot_scale - *dst_it)));
    }
  }
  auto cL_new = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  reduce_rows(cS, cL_new, reduction_operation::sum, (float)0);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cL.get_capacity(); ++i) {
    if (cL.is_valid_element(i)) {
      cL[i] = cL[i] * correction[i] + cL_new[i];
    }
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cO.get_capacity(); ++i) {
    if (cO.is_valid_element(i)) {
      auto it = cO.get_iterator(i);
      auto dst_it = correction.map_iterator(it);
      cO[i] *= *dst_it;
    }
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cS.get_capacity(); ++i) {
    if (cS.is_valid_element(i)) {
      auto idx = cS.get_multidimensional_index(i);
      P_buf[idx[0] + idx[1] * {{THREADGROUP_ROW_BLOCK_D128}}] = (real)cS[i];
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  pv_op.run(P, mV, cO);
)";
}

std::string NASparseIndexedAttentionKernel::createThreadgroupD128Source() const noexcept {
  CodeWriter source;
  source.SetValue("T_FUNCTION_CONSTANT", loadM ? "" : "constant uint T [[function_constant(0)]];\n");
  source.SetValue("K_FUNCTION_CONSTANT", loadK ? "" : "constant uint K [[function_constant(4)]];\n");
  source.SetValue("REAL", memoryPrecision.name());
  source.SetValue("HEAD_DIMENSION_D128", std::to_string(threadgroupHeadDimensionD128));
  source.SetValue("THREADGROUP_ROW_BLOCK_D128", std::to_string(threadgroupRowBlockD128));
  source.SetValue("SPARSE_EXECUTION_SIMD_GROUPS_D128", std::to_string(sparseExecutionSIMDGroups()));
  source.SetValue("SPARSE_HEAD_GROUP_D128", std::to_string(sparseHeadGroup()));
  source.SetValue("SPARSE_THREADS_D128", std::to_string(simdGroupSize * sparseExecutionSIMDGroups()));
  source += sparsePreamble() + "\\";
  source += R"(
constant float log2_e = 1.442695041f;

kernel void sparse_indexed_attention(
  device real* q [[buffer(0)]],
  device real* dense_k [[buffer(1)]],
  device real* sparse_k [[buffer(2)]],
  device const int* indices [[buffer(3)]],
)";
  if (attentionSinks) {
    source += R"(
  device const real* sinks [[buffer(4)]],
)";
  }
  source += R"(
  device real* out [[buffer(5)]],\)";
  if (loadRows || loadM || loadK) {
    source += R"(
  constant uint4& runtime_rows [[buffer(6)]],\)";
  }
  source += R"(
  threadgroup uchar* threadgroup_block [[threadgroup(0)]],
  ushort sgid [[simdgroup_index_in_threadgroup]],
  ushort tid [[thread_index_in_threadgroup]],
  uint2 tgid [[threadgroup_position_in_grid]]
) {\)";
  if (loadM)
    source += "  const uniform<uint> T = make_uniform(runtime_rows.z);\n";
  if (loadK)
    source += "  const uniform<uint> K = make_uniform(runtime_rows.w);\n";
  if (loadRows) {
    source += R"(
  const uniform<uint> dense_rows = make_uniform(runtime_rows.x);
  const uniform<uint> sparse_rows = make_uniform(runtime_rows.y);\)";
  }
  source += R"(
  const uint head_base = (tgid.x * {{SPARSE_EXECUTION_SIMD_GROUPS_D128}}u + uint(sgid)) * {{SPARSE_HEAD_GROUP_D128}}u;
  const uint token = tgid.y;
  if (token >= T || head_base >= H) {
    return;
  }
  threadgroup real* KV_buf = (threadgroup real*)threadgroup_block;
  threadgroup uint* row_ids = (threadgroup uint*)(threadgroup_block + {{HEAD_DIMENSION_D128}}u * {{THREADGROUP_ROW_BLOCK_D128}}u * sizeof(real));
  threadgroup real* P_buf = (threadgroup real*)(threadgroup_block + {{HEAD_DIMENSION_D128}}u * {{THREADGROUP_ROW_BLOCK_D128}}u * sizeof(real) + {{THREADGROUP_ROW_BLOCK_D128}}u * sizeof(uint)) + {{THREADGROUP_ROW_BLOCK_D128}}u * {{SPARSE_HEAD_GROUP_D128}}u * uint(sgid);
  auto Q = tensor<device real, dextents<int32_t, 2>, tensor_inline>(q, dextents<int32_t, 2>({{HEAD_DIMENSION_D128}}, int(T * H)));
  auto KV = tensor<threadgroup real, dextents<int32_t, 2>, tensor_inline>(KV_buf, extents<int32_t, {{HEAD_DIMENSION_D128}}, {{THREADGROUP_ROW_BLOCK_D128}}>());
  auto P = tensor<threadgroup real, dextents<int32_t, 2>, tensor_inline>(P_buf, extents<int32_t, {{THREADGROUP_ROW_BLOCK_D128}}, {{SPARSE_HEAD_GROUP_D128}}>());
  constexpr auto qk_desc = matmul2d_descriptor({{SPARSE_HEAD_GROUP_D128}}, {{THREADGROUP_ROW_BLOCK_D128}}, {{HEAD_DIMENSION_D128}}, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<1>> qk_op;
  constexpr auto pv_desc = matmul2d_descriptor({{SPARSE_HEAD_GROUP_D128}}, {{HEAD_DIMENSION_D128}}, {{THREADGROUP_ROW_BLOCK_D128}}, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroups<1>> pv_op;
  auto mQ = Q.slice<{{HEAD_DIMENSION_D128}}, {{SPARSE_HEAD_GROUP_D128}}>(0, token * H + head_base);
  auto mK = KV.slice<{{HEAD_DIMENSION_D128}}, {{THREADGROUP_ROW_BLOCK_D128}}>(0, 0);
  auto cS = qk_op.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  auto cM = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  auto cL = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  auto correction = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  auto mV = KV.slice<{{HEAD_DIMENSION_D128}}, {{THREADGROUP_ROW_BLOCK_D128}}>(0, 0);
  auto cO = pv_op.get_destination_cooperative_tensor<decltype(P), decltype(mV), float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cM.get_capacity(); ++i) {
    if (cM.is_valid_element(i)) {
      cM[i] = -numeric_limits<float>::infinity();
      cL[i] = 0;
    }
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cO.get_capacity(); ++i) {
    if (cO.is_valid_element(i)) {
      cO[i] = 0;
    }
  }
  const float dot_scale = scale * log2_e;
\)";
  source += causalDenseRange() + "\\";
  source += R"(  for (uint dense_base = dense_start; dense_base < dense_end; dense_base += {{THREADGROUP_ROW_BLOCK_D128}}u) {
    uint block_rows = min({{THREADGROUP_ROW_BLOCK_D128}}u, dense_end - dense_base);
    for (uint j = uint(tid); j < block_rows; j += {{SPARSE_THREADS_D128}}u) {
      row_ids[j] = dense_base + j;
    }
    device real* kv_source = dense_k;
)";
  createThreadgroupD128AttendBlock(source);
  source += R"(
  }
  device const int* row_indices = indices + token * K;
  bool stop_sparse = false;
  const uint sparse_capacity = K * block_size;
  for (uint sparse_base = 0; sparse_base < sparse_capacity && !stop_sparse; sparse_base += {{THREADGROUP_ROW_BLOCK_D128}}u) {
    uint block_rows = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < {{THREADGROUP_ROW_BLOCK_D128}}u; j++) {
      if (sparse_base + j >= sparse_capacity) {
        stop_sparse = true;
        break;
      }
      const int idx = sparse_row(row_indices, sparse_base + j);
      if (idx < 0) {
        stop_sparse = true;
        break;
      }
      if (uint(idx) >= sparse_rows) {
        stop_sparse = true;
        break;
      }
      block_rows++;
    }
    if (block_rows == 0) {
      continue;
    }
    for (uint j = uint(tid); j < block_rows; j += {{SPARSE_THREADS_D128}}u) {
      row_ids[j] = uint(sparse_row(row_indices, sparse_base + j));
    }
    device real* kv_source = sparse_k;
)";
  createThreadgroupD128AttendBlock(source);
  source += R"(
  }
)";
  if (attentionSinks) {
    source += R"(
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cM.get_capacity(); ++i) {
    if (cM.is_valid_element(i)) {
      auto idx = cM.get_multidimensional_index(i);
      const uint head = head_base + uint(idx[0]);
      const float score = (head >= H) ? -numeric_limits<float>::infinity() : (float)sinks[head * sink_head_stride] * log2_e;
      const float old_m = cM[i];
      const float new_m = max(old_m, score);
      correction[i] = fast::exp2(old_m - new_m);
      cL[i] = cL[i] * correction[i] + fast::exp2(score - new_m);
    }
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cO.get_capacity(); ++i) {
    if (cO.is_valid_element(i)) {
      auto it = cO.get_iterator(i);
      auto dst_it = correction.map_iterator(it);
      cO[i] *= *dst_it;
    }
  }
)";
  }
  source += R"(
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cO.get_capacity(); ++i) {
    if (cO.is_valid_element(i)) {
      auto idx = cO.get_multidimensional_index(i);
      const uint head = head_base + uint(idx[1]);
      if (head >= H) {
        continue;
      }
      auto it = cO.get_iterator(i);
      auto dst_it = cL.map_iterator(it);
      const float inv_l = (*dst_it == 0) ? 0 : fast::divide(1, *dst_it);
      device real* out_head = out + (token * H + head) * {{HEAD_DIMENSION_D128}}u;
      out_head[idx[0]] = (real)(cO[i] * inv_l);
    }
  }
}
)";
  return source.ToString();
}

// Scores of one block of rows for the head group, staged one dimension slice at
// a time; `row` is the address of staged row `row`. Each thread copies the same
// rows of every slice as 16-byte vectors, so a row's address (for sparse rows, an
// index lookup) is resolved once per block rather than once per element.
std::string NASparseIndexedAttentionKernel::twoPassScores(const char* row) noexcept {
  return std::string(R"(
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        cS[i] = 0;
      }
    }
    device const uint4* row_vectors[{{SLICE_VECTORS_PER_THREAD}}];
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < {{SLICE_VECTORS_PER_THREAD}}u; j++) {
      const uint row = (uint(tid) + {{THREADS}}u * j) / {{SLICE_ROW_VECTORS}}u;
      row_vectors[j] = row < block_rows ? (device const uint4*)()") + row + R"() : nullptr;
    }
    const uint vector_column = uint(tid) % {{SLICE_ROW_VECTORS}}u;
    #pragma clang loop unroll(full)
    for (ushort k = 0; k < {{HEAD_DIMENSION}}u; k += {{DIM_BLOCK}}u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (ushort j = 0; j < {{SLICE_VECTORS_PER_THREAD}}u; j++) {
        ((threadgroup uint4*)KV_buf)[uint(tid) + {{THREADS}}u * j] = row_vectors[j] ? row_vectors[j][k / 8u + vector_column] : uint4(0);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto mQ_k = Q.slice<{{DIM_BLOCK}}, {{HEAD_GROUP}}>(k, token * H + head_base);
      qk_op.run(mQ_k, mK, cS);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cS.get_capacity(); ++i) {
      if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        if (uint(idx[0]) < block_rows) {
          token_probabilities[(head_base + uint(idx[1])) * chunk.columns + column + uint(idx[0])] = cS[i] * dot_scale;
        }
      }
    }
)";
}

// D=512 prefill in two passes over a chunk of tokens. MPP keeps the row
// reductions of an in-register softmax on a single SIMD group, so the first pass
// stores every head's probabilities. The values pass then gives each workgroup
// one output slice, keeping a quarter of the accumulators of a fused kernel.
std::string NASparseIndexedAttentionKernel::createThreadgroupTwoPassSource() const noexcept {
  std::string runtimeShape;
  if (loadRows || loadM || loadK) {
    runtimeShape = "  constant uint4& runtime_rows [[buffer(6)]],\n";
  }
  std::string runtimeValues;
  if (loadM) {
    runtimeValues += "  const uniform<uint> T = make_uniform(runtime_rows.z);\n";
  }
  if (loadK) {
    runtimeValues += "  const uniform<uint> K = make_uniform(runtime_rows.w);\n";
  }
  if (loadRows) {
    runtimeValues += "  const uniform<uint> dense_rows = make_uniform(runtime_rows.x);\n";
  }
  std::string text = sparsePreamble() + R"(
constant float log2_e = 1.442695041f;

// One scratch chunk: its first token, its token count, and the probability
// columns kept per head (every visible dense row and K * block_size sparse rows).
struct two_pass_chunk {
  uint token_base;
  uint tokens;
  uint columns;
};

kernel void sparse_indexed_attention_probabilities(
  device real* q [[buffer(0)]],
  device real* dense_k [[buffer(1)]],
  device real* sparse_k [[buffer(2)]],
  device const int* indices [[buffer(3)]],
)";
  if (attentionSinks) {
    text += "  device const real* sinks [[buffer(4)]],\n";
  }
  text += "  device float* probabilities [[buffer(5)]],\n" + runtimeShape + R"(  constant two_pass_chunk& chunk [[buffer(7)]],
  device uint* column_counts [[buffer(8)]],
  device float* normalizers [[buffer(9)]],
  threadgroup uchar* threadgroup_block [[threadgroup(0)]],
  ushort sgid [[simdgroup_index_in_threadgroup]],
  ushort tid [[thread_index_in_threadgroup]],
  uint2 tgid [[threadgroup_position_in_grid]]
) {
)" + runtimeValues;
  if (loadRows) {
    text += "  const uniform<uint> sparse_rows = make_uniform(runtime_rows.y);\n";
  }
  text += R"(  const uint head_base = tgid.x * {{HEAD_GROUP}}u;
  const uint local_token = tgid.y;
  const uint token = chunk.token_base + local_token;
  if (local_token >= chunk.tokens || token >= T) {
    return;
  }
  threadgroup real* KV_buf = (threadgroup real*)threadgroup_block;
  auto Q = tensor<device real, dextents<int32_t, 2>, tensor_inline>(q, dextents<int32_t, 2>({{HEAD_DIMENSION}}, int(T * H)));
  auto KV = tensor<threadgroup real, dextents<int32_t, 2>, tensor_inline>(KV_buf, extents<int32_t, {{DIM_BLOCK}}, {{ROW_BLOCK}}>());
  constexpr auto qk_desc = matmul2d_descriptor({{HEAD_GROUP}}, {{ROW_BLOCK}}, {{DIM_BLOCK}}, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<{{SIMD_GROUPS}}>> qk_op;
  auto mQ = Q.slice<{{DIM_BLOCK}}, {{HEAD_GROUP}}>(0, token * H + head_base);
  auto mK = KV.slice<{{DIM_BLOCK}}, {{ROW_BLOCK}}>(0, 0);
  auto cS = qk_op.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
  const float dot_scale = scale * log2_e;
  device float* token_probabilities = probabilities + ulong(local_token) * H * chunk.columns;
)" + causalDenseRange() + R"(  const uint dense_count = dense_end - dense_start;
  for (uint dense_base = dense_start; dense_base < dense_end; dense_base += {{ROW_BLOCK}}u) {
    const uint block_rows = min({{ROW_BLOCK}}u, dense_end - dense_base);
    const uint column = dense_base - dense_start;)" + twoPassScores("dense_k + (ulong(dense_base) + row) * {{HEAD_DIMENSION}}u") + R"(  }
  device const int* row_indices = indices + token * K;
  const uint sparse_capacity = K * block_size;
  uint sparse_count = 0;
  bool stop_sparse = false;
  for (uint sparse_base = 0; sparse_base < sparse_capacity && !stop_sparse; sparse_base += {{ROW_BLOCK}}u) {
    uint block_rows = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < {{ROW_BLOCK}}u; j++) {
      if (sparse_base + j >= sparse_capacity) {
        stop_sparse = true;
        break;
      }
      const int idx = sparse_row(row_indices, sparse_base + j);
      if (idx < 0 || uint(idx) >= sparse_rows) {
        stop_sparse = true;
        break;
      }
      block_rows++;
    }
    if (block_rows == 0) {
      break;
    }
    const uint column = dense_count + sparse_base;
    sparse_count += block_rows;)" + twoPassScores("sparse_k + ulong(uint(sparse_row(row_indices, sparse_base + row))) * {{HEAD_DIMENSION}}u") + R"(  }
  // The cooperative matmul and the SIMD softmax map elements to lanes differently.
  threadgroup_barrier(mem_flags::mem_device);
  const uint columns = dense_count + sparse_count;
  if (tgid.x == 0 && tid == 0) {
    column_counts[local_token] = columns;
  }
  // Probabilities stay unnormalized, so small ones keep their precision in the
  // FP16 values multiply. Round before summing so its numerator and denominator
  // use the same probabilities. That pass also removes the peak scale.
  device float* token_normalizers = normalizers + ulong(local_token) * H;
  const uint lane = uint(tid) % 32u;
  for (uint head = head_base + uint(sgid); head < head_base + {{HEAD_GROUP}}u; head += {{SIMD_GROUPS}}u) {
    device float* head_probabilities = token_probabilities + head * chunk.columns;
    float maximum = -numeric_limits<float>::infinity();
    for (uint column = lane; column < columns; column += 32u) {
      maximum = max(maximum, head_probabilities[column]);
    }
    maximum = simd_max(maximum) - log2_probability_peak;
    float denominator = 0;
    // Store the rounded probabilities in place at memory precision for the values pass.
    // The element written for column c covers FP32 scores below c, which this SIMD group
    // has already loaded (earlier iterations, or this iteration's lockstep load).
    device real* head_rounded = (device real*)head_probabilities;
    for (uint column = lane; column < columns; column += 32u) {
      const real p = real(fast::exp2(head_probabilities[column] - maximum));
      denominator += float(p);
      head_rounded[column] = p;
    }
    denominator = simd_sum(denominator);
)";
  if (attentionSinks) {
    text += R"(    // The sink joins the denominator only.
    denominator += fast::exp2(float(sinks[head * sink_head_stride]) * log2_e - maximum);
)";
  }
  text += R"(    if (lane == 0) {
      token_normalizers[head] = columns > 0 ? 1.0f / denominator : 0;
    }
  }
}

kernel void sparse_indexed_attention_values(
  device const float* probabilities [[buffer(0)]],
  device const real* dense_k [[buffer(1)]],
  device const real* sparse_k [[buffer(2)]],
  device const int* indices [[buffer(3)]],
  device real* out [[buffer(5)]],
)" + runtimeShape + R"(  constant two_pass_chunk& chunk [[buffer(7)]],
  device const uint* column_counts [[buffer(8)]],
  device const float* normalizers [[buffer(9)]],
  threadgroup real* threadgroup_block [[threadgroup(0)]],
  ushort tid [[thread_index_in_threadgroup]],
  uint3 tgid [[threadgroup_position_in_grid]]
) {
)" + runtimeValues + R"(  const uint head_base = tgid.x * {{HEAD_GROUP}}u;
  const uint local_token = tgid.y;
  const uint token = chunk.token_base + local_token;
  const uint dimension_base = tgid.z * {{DIM_BLOCK}}u;
  if (local_token >= chunk.tokens || token >= T) {
    return;
  }
  const uint columns = column_counts[local_token];
)" + causalDenseRange() + R"(  const uint dense_count = dense_end - dense_start;
  device const int* row_indices = indices + token * K;
  device const float* token_probabilities = probabilities + ulong(local_token) * H * chunk.columns;
  threadgroup real* P_buf = threadgroup_block;
  threadgroup real* V_buf = threadgroup_block + {{HEAD_GROUP}}u * {{ROW_BLOCK}}u;
  auto P = tensor<threadgroup real, dextents<int32_t, 2>, tensor_inline>(P_buf, extents<int32_t, {{ROW_BLOCK}}, {{HEAD_GROUP}}>());
  auto V = tensor<threadgroup real, dextents<int32_t, 2>, tensor_inline>(V_buf, extents<int32_t, {{DIM_BLOCK}}, {{ROW_BLOCK}}>());
  constexpr auto pv_desc = matmul2d_descriptor({{HEAD_GROUP}}, {{DIM_BLOCK}}, {{ROW_BLOCK}}, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroups<{{SIMD_GROUPS}}>> pv_op;
  auto mP = P.slice<{{ROW_BLOCK}}, {{HEAD_GROUP}}>(0, 0);
  auto mV = V.slice<{{DIM_BLOCK}}, {{ROW_BLOCK}}>(0, 0);
  auto cO = pv_op.get_destination_cooperative_tensor<decltype(mP), decltype(mV), float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cO.get_capacity(); ++i) {
    if (cO.is_valid_element(i)) {
      cO[i] = 0;
    }
  }
  // Probability rows start on 32-byte boundaries (the column stride is a multiple of 8),
  // so whole blocks copy as 16-byte vectors; the partial last block copies elements.
  const uint vector_column = uint(tid) % {{SLICE_ROW_VECTORS}}u;
  for (uint column_base = 0; column_base < columns; column_base += {{ROW_BLOCK}}u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (column_base + {{ROW_BLOCK}}u <= columns) {
      #pragma clang loop unroll(full)
      for (ushort j = 0; j < {{P_VECTORS_PER_THREAD}}u; j++) {
        const uint v = uint(tid) + {{THREADS}}u * j;
        const uint head = head_base + v / {{P_ROW_VECTORS}}u;
        ((threadgroup uint4*)P_buf)[v] = ((device const uint4*)((device const real*)(token_probabilities + head * chunk.columns) + column_base))[v % {{P_ROW_VECTORS}}u];
      }
    } else {
      for (uint i = tid; i < {{HEAD_GROUP}}u * {{ROW_BLOCK}}u; i += {{THREADS}}u) {
        const uint head = head_base + i / {{ROW_BLOCK}}u;
        const uint column = column_base + i % {{ROW_BLOCK}}u;
        P_buf[i] = column < columns ? ((device const real*)(token_probabilities + head * chunk.columns))[column] : (real)0;
      }
    }
    // Each thread copies the same rows of this output slice, resolving each address once.
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < {{SLICE_VECTORS_PER_THREAD}}u; j++) {
      const uint column = column_base + (uint(tid) + {{THREADS}}u * j) / {{SLICE_ROW_VECTORS}}u;
      device const real* row = nullptr;
      if (column < dense_count) {
        row = dense_k + (ulong(dense_start) + column) * {{HEAD_DIMENSION}}u;
      } else if (column < columns) {
        row = sparse_k + ulong(uint(sparse_row(row_indices, column - dense_count))) * {{HEAD_DIMENSION}}u;
      }
      ((threadgroup uint4*)V_buf)[uint(tid) + {{THREADS}}u * j] = row ? ((device const uint4*)(row + dimension_base))[vector_column] : uint4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pv_op.run(mP, mV, cO);
  }
  // Head groups tile H exactly. A head guard here costs this pass about 45%.
  device const float* token_normalizers = normalizers + ulong(local_token) * H;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < cO.get_capacity(); ++i) {
    if (cO.is_valid_element(i)) {
      auto idx = cO.get_multidimensional_index(i);
      const uint head = head_base + uint(idx[1]);
      out[(ulong(token) * H + head) * {{HEAD_DIMENSION}}u + dimension_base + uint(idx[0])] = (real)(cO[i] * token_normalizers[head]);
    }
  }
}
)";
  CodeWriter source;
  source.SetValue("T_FUNCTION_CONSTANT", loadM ? "" : "constant uint T [[function_constant(0)]];\n");
  source.SetValue("K_FUNCTION_CONSTANT", loadK ? "" : "constant uint K [[function_constant(4)]];\n");
  source.SetValue("REAL", memoryPrecision.name());
  source.SetValue("HEAD_DIMENSION", std::to_string(headDimension));
  source.SetValue("HEAD_GROUP", std::to_string(twoPassHeadGroup));
  source.SetValue("SIMD_GROUPS", std::to_string(twoPassSIMDGroups));
  source.SetValue("THREADS", std::to_string(simdGroupSize * twoPassSIMDGroups));
  source.SetValue("ROW_BLOCK", std::to_string(threadgroupRowBlock));
  source.SetValue("DIM_BLOCK", std::to_string(dimBlock));
  // 16-byte vectors: per row of a dimension slice, per thread for one slice of a row
  // block, and the same for the head group's probability tile.
  source.SetValue("SLICE_ROW_VECTORS", std::to_string(dimBlock / 8));
  source.SetValue("SLICE_VECTORS_PER_THREAD", std::to_string(dimBlock * threadgroupRowBlock / 8 / (simdGroupSize * twoPassSIMDGroups)));
  source.SetValue("P_ROW_VECTORS", std::to_string(threadgroupRowBlock / 8));
  source.SetValue("P_VECTORS_PER_THREAD", std::to_string(twoPassHeadGroup * threadgroupRowBlock / 8 / (simdGroupSize * twoPassSIMDGroups)));
  source += text;
  return source.ToString();
}

// Grouped heads of 256-wide keys and values, in blocks of 4 or individual rows. A threadgroup takes
// one token and one key-value head: the head's query heads (up to 16) are the rows of 16x16
// fragments, and each of its two SIMD groups multiplies half of the 256 dimensions, adding
// the other's partial scores through threadgroup memory. A step takes 32 keys
// of the token's selection, then any causal tail of 0 to 3 dense rows, so it multiplies only
// the token's own keys. Keys, values and queries are read from device memory straight into
// the operands. The design follows oMLX's Qwen4 QSA kernel (qsa_nax.py); the fragment
// layout is MLX Steel's gemm_nax.h (Apple Inc., MIT), as NAInt8MatMul uses it.
std::string NASparseIndexedAttentionKernel::createGroupedD256Source() const noexcept {
  CodeWriter source;
  source.SetValue("T_FUNCTION_CONSTANT", loadM ? "" : "constant uint T [[function_constant(0)]];\n");
  source.SetValue("K_FUNCTION_CONSTANT", loadK ? "" : "constant uint K [[function_constant(4)]];\n");
  source.SetValue("REAL", memoryPrecision.name());
  source += R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>

using namespace metal;
using namespace mpp::tensor_ops;

typedef {{REAL}} real;

{{T_FUNCTION_CONSTANT}}\)";
  if (!loadRows) {
    source += R"(
constant uint DenseRows [[function_constant(1)]];
constant uint SparseRows [[function_constant(2)]];\)";
  }
  source += R"(
constant uint H [[function_constant(3)]];
{{K_FUNCTION_CONSTANT}}constant float Scale [[function_constant(7)]];
constant uint block_size [[function_constant(9)]];
constant uint ValueOffset [[function_constant(10)]];
constant uint RowStride [[function_constant(11)]];
constant uint KVGroup [[function_constant(12)]];
constant uint KVHeadStride [[function_constant(13)]];

constant float ScaleLog2E = Scale * 1.442695041f;
// A row's largest probability is 2^12 rather than 1, so probabilities down to 2^-26 of it
// stay normal in FP16.
constant float Log2ProbabilityPeak = 12;

kernel void sparse_indexed_attention(
  device const real* q [[buffer(0)]],
  device const real* dense_kv [[buffer(1)]],
  device const real* sparse_kv [[buffer(2)]],
  device const int* indices [[buffer(3)]],
  device real* out [[buffer(5)]],\)";
  if (loadRows || loadM || loadK) {
    source += R"(
  constant uint4& runtime_rows [[buffer(6)]],\)";
  }
  source += R"(
  threadgroup uchar* scratch [[threadgroup(0)]],
  ushort lane [[thread_index_in_simdgroup]],
  ushort sg [[simdgroup_index_in_threadgroup]],
  uint2 tgid [[threadgroup_position_in_grid]]
) {\)";
  if (loadM)
    source += "  const uniform<uint> T = make_uniform(runtime_rows.z);\n";
  if (loadK)
    source += "  const uniform<uint> K = make_uniform(runtime_rows.w);\n";
  if (loadRows) {
    source += R"(
  const uniform<uint> DenseRows = make_uniform(runtime_rows.x);
  const uniform<uint> SparseRows = make_uniform(runtime_rows.y);\)";
  }
  source += R"(
  const uint kv_head = tgid.x;
  const uint t = tgid.y;
  // A lane holds rows fm and fm + 8, columns fn to fn + 3, of every 16x16 fragment.
  const ushort quad = lane >> 2;
  const ushort fm = (quad & 4) | ((lane >> 1) & 3);
  const ushort fn = ((quad & 2) | (lane & 1)) * 4;
  // Rows are query heads; rows past the group read the first head and are not stored.
  const bool second_head = fm + 8 < KVGroup;
  const uint h0 = kv_head * KVGroup + (fm < KVGroup ? fm : 0);
  const uint h1 = kv_head * KVGroup + (second_head ? fm + 8 : 0);
  // Dimensions are permuted per lane: of every 32 of this SIMD group's 128, a lane loads the
  // 8 contiguous ones from 2 * fn, the first 4 into the first fragment and the next 4 into the
  // second. Queries and keys share the permutation; the output undoes the values'.
  const uint dims = uint(sg) * 128 + 2 * uint(fn);
  device const real* q0 = q + (t * H + h0) * 256 + dims;
  device const real* q1 = q + (t * H + h1) * 256 + dims;
  device const real* dense_keys = dense_kv + kv_head * KVHeadStride + dims;
  device const real* sparse_keys = sparse_kv + kv_head * KVHeadStride + dims;
  device const int* row_indices = indices + t * K;

  // The causal tail: the dense rows after the token's last whole block.
  const uint dense_end = uint(clamp(int(DenseRows) - int(T) + int(t) + 1, 0, int(DenseRows)));
  const uint dense_start = dense_end / block_size * block_size;
  const uint tail = dense_end - dense_start;
  // The selection ends where the generic kernel stops: at a negative block, one that starts
  // past the rows, or after one that runs past them.
  uint selected = K;
  for (uint u = lane; u < K; u += 32) {
    const int base = row_indices[u];
    if (base < 0 || base >= int((SparseRows + block_size - 1) / block_size) ||
        (block_size > 1 && u > 0 && row_indices[u - 1] >= int(SparseRows / block_size))) {
      selected = u;
      break;
    }
  }
  selected = simd_min(selected);
  const uint blocks = selected + (tail > 0 ? 1 : 0);
  // Slots past the list read the first block's rows, which are masked.
  device const real* const first_row = selected > 0 ? sparse_keys + uint(row_indices[0]) * block_size * RowStride : dense_keys + dense_start * RowStride;

  constexpr auto qk_descriptor = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroup> qk_op;
  constexpr auto pv_descriptor = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_descriptor, execution_simdgroup> pv_op;
  auto qT = qk_op.get_left_input_cooperative_tensor<real, real, float>();
  auto kT = qk_op.get_right_input_cooperative_tensor<real, real, float>();
  auto pT = pv_op.get_left_input_cooperative_tensor<real, real, float>();
  auto vT = pv_op.get_right_input_cooperative_tensor<real, real, float>();
  // The output's 128 dimensions as four 32-wide tiles.
  auto o0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pT)>, metal::remove_addrspace_t<decltype(vT)>, float>();
  auto o1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pT)>, metal::remove_addrspace_t<decltype(vT)>, float>();
  auto o2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pT)>, metal::remove_addrspace_t<decltype(vT)>, float>();
  auto o3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pT)>, metal::remove_addrspace_t<decltype(vT)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < 16; ++i) {
    o0[i] = 0;
    o1[i] = 0;
    o2[i] = 0;
    o3[i] = 0;
  }
  float row_max[2] = { -FLT_MAX, -FLT_MAX };
  float row_sum[2] = { 0, 0 };
  threadgroup float* exchange = (threadgroup float*)scratch;

  for (uint u0 = 0, step = 0; u0 < blocks; u0 += 32 / block_size, ++step) {
    // Key r of this lane is column 16 (r / 2) + fm + 8 (r % 2) of the step.
    // An individual index supplies one column; a block index supplies four.
    device const real* rows[4];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < 4; ++r) {
      const uint column = 16 * (r >> 1) + fm + 8 * (r & 1);
      const uint u = u0 + column / block_size;
      const uint token = column % block_size;
      rows[r] = u < selected ? sparse_keys + min(uint(row_indices[u]) * block_size + token, SparseRows - 1) * RowStride :
        u == selected && tail > 0 ? dense_keys + (dense_start + min(token, tail - 1)) * RowStride : first_row;
    }
    // Mask the partial set of up to four tokens in this lane of score fragment f.
    uint visible[2];
    #pragma clang loop unroll(full)
    for (ushort f = 0; f < 2; ++f) {
      const uint u = u0 + (16 * f + fn) / block_size;
      if (block_size == 1)
        visible[f] = u < selected ? min(selected - u, 4u) : 0;
      else
        visible[f] = u < selected ? min(SparseRows - uint(row_indices[u]) * block_size, 4u) : (u == selected ? tail : 0);
    }

    // Scores over this SIMD group's half of the dimensions, 32 at a time.
    auto sT = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qT)>, metal::remove_addrspace_t<decltype(kT)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; ++i) {
      sT[i] = 0;
    }
    #pragma clang loop unroll(full)
    for (ushort d = 0; d < 128; d += 32) {
      const vec<real, 8> qa = *(device const vec<real, 8>*)(q0 + d);
      const vec<real, 8> qb = second_head ? *(device const vec<real, 8>*)(q1 + d) : vec<real, 8>(0);
      vec<real, 8> k[4];
      #pragma clang loop unroll(full)
      for (ushort r = 0; r < 4; ++r) {
        k[r] = *(device const vec<real, 8>*)(rows[r] + d);
      }
      #pragma clang loop unroll(full)
      for (ushort j = 0; j < 4; ++j) {
        qT[j] = qa[j];
        qT[4 + j] = qb[j];
        qT[8 + j] = qa[4 + j];
        qT[12 + j] = qb[4 + j];
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < 4; ++r) {
          kT[4 * r + j] = k[r][j];
          kT[16 + 4 * r + j] = k[r][4 + j];
        }
      }
      qk_op.run(qT, kT, sT);
    }
    // Add the other SIMD group's half. The buffers alternate by step, so one barrier keeps
    // a write from overtaking the other group's read of the step before.
    threadgroup float* mine = exchange + ((step & 1) * 2 + uint(sg)) * 512 + uint(lane) * 16;
    threadgroup float* other = exchange + ((step & 1) * 2 + (1 - uint(sg))) * 512 + uint(lane) * 16;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; ++i) {
      mine[i] = sT[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s[16];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; ++i) {
      s[i] = (i & 3) < visible[i >> 3] ? (sT[i] + other[i]) * ScaleLog2E : -INFINITY;
    }
    // Element 8 f + 4 r + j is head row fm + 8 r of key column 16 f + fn + j.
    float correction[2];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < 2; ++r) {
      float m = -INFINITY;
      #pragma clang loop unroll(full)
      for (ushort f = 0; f < 2; ++f) {
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
          m = max(m, s[8 * f + 4 * r + j]);
        }
      }
      m = max(m, simd_shuffle_xor(m, ushort(1)));
      m = max(m, simd_shuffle_xor(m, ushort(8)));
      const float new_max = max(row_max[r], m);
      correction[r] = fast::exp2(row_max[r] - new_max);
      row_max[r] = new_max;
      // Sum the same rounded probabilities that the values multiply consumes.
      float sum = 0;
      #pragma clang loop unroll(full)
      for (ushort f = 0; f < 2; ++f) {
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
          const float p = float(real(fast::exp2(s[8 * f + 4 * r + j] - new_max + Log2ProbabilityPeak)));
          s[8 * f + 4 * r + j] = p;
          sum += p;
        }
      }
      sum += simd_shuffle_xor(sum, ushort(1));
      sum += simd_shuffle_xor(sum, ushort(8));
      row_sum[r] = row_sum[r] * correction[r] + sum;
    }
    if (simd_any(correction[0] != 1 || correction[1] != 1)) {
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < 16; ++i) {
        const float c = correction[(i >> 2) & 1];
        o0[i] *= c;
        o1[i] *= c;
        o2[i] *= c;
        o3[i] *= c;
      }
    }
    // Values of the 16 keys of score fragment f: rows 2 f (key fm) and 2 f + 1 (key fm + 8).
    #pragma clang loop unroll(full)
    for (ushort f = 0; f < 2; ++f) {
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < 8; ++i) {
        pT[i] = real(s[8 * f + i]);
      }
      #pragma clang loop unroll(full)
      for (ushort d = 0; d < 128; d += 32) {
        const vec<real, 8> va = *(device const vec<real, 8>*)(rows[2 * f] + ValueOffset + d);
        const vec<real, 8> vb = *(device const vec<real, 8>*)(rows[2 * f + 1] + ValueOffset + d);
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
          vT[j] = va[j];
          vT[4 + j] = vb[j];
          vT[8 + j] = va[4 + j];
          vT[12 + j] = vb[4 + j];
        }
        if (d == 0) {
          pv_op.run(pT, vT, o0);
        } else if (d == 32) {
          pv_op.run(pT, vT, o1);
        } else if (d == 64) {
          pv_op.run(pT, vT, o2);
        } else {
          pv_op.run(pT, vT, o3);
        }
      }
    }
  }

  // Row r of output tile c holds dimensions 32 c + 2 fn to 32 c + 2 fn + 7 of head fm + 8 r.
  #pragma clang loop unroll(full)
  for (ushort r = 0; r < 2; ++r) {
    if (r == 0 ? fm >= KVGroup : !second_head) {
      continue;
    }
    const float inverse = row_sum[r] == 0 ? 0 : fast::divide(1.0f, row_sum[r]);
    device real* o = out + (t * H + (r == 0 ? h0 : h1)) * 256 + dims;
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < 4; ++c) {
      vec<real, 8> w;
      #pragma clang loop unroll(full)
      for (ushort j = 0; j < 4; ++j) {
        const float e0 = c == 0 ? o0[4 * r + j] : c == 1 ? o1[4 * r + j] : c == 2 ? o2[4 * r + j] : o3[4 * r + j];
        const float e1 = c == 0 ? o0[8 + 4 * r + j] : c == 1 ? o1[8 + 4 * r + j] : c == 2 ? o2[8 + 4 * r + j] : o3[8 + 4 * r + j];
        w[j] = real(e0 * inverse);
        w[4 + j] = real(e1 * inverse);
      }
      *(device vec<real, 8>*)(o + 32 * c) = w;
    }
  }
}
)";
  return source.ToString();
}
