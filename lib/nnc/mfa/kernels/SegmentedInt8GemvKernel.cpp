#include "SegmentedInt8GemvKernel.hpp"
#include "TMCQDecodeSource.hpp"
#include "../ccv_nnc_mfa.hpp"

#include "../../ccv_nnc_8i_rowwise_packed_grids.inc"

// Keep the quantization and accumulation paths aligned with Int8GemvKernel.
// Segmented routing and expert-relative addressing are the only shader changes.
namespace {

static uint32_t compact_iq2_grid_entry(const uint64_t value)
{
  uint32_t packed = 0;
  for (uint32_t lane = 0; lane < 8; ++lane) {
    const uint32_t v = (uint32_t)((value >> (lane * 8)) & 0xff);
    const uint32_t code = v == 8 ? 0 : (v == 25 ? 1 : 2);
    packed |= code << (lane * 2);
  }
  return packed;
}

static uint32_t byte_iq3xxs_grid_entry(const uint32_t value)
{
  uint32_t packed = 0;
  for (uint32_t lane = 0; lane < 4; ++lane) {
    const uint32_t v = (uint32_t)((value >> (lane * 8)) & 0xff);
    packed |= (v >> 2) << (lane * 8);
  }
  return packed;
}

template<typename T, typename Transform>
static void append_compact_grid(std::string& shader, const char* const name, const T* const values, const size_t count, Transform transform)
{
  shader += "constant uint ";
  shader += name;
  shader += "[";
  shader += std::to_string(count);
  shader += "] = {";
  for (size_t i = 0; i < count; ++i) {
    if (i != 0)
      shader += ",";
    if ((i % 8) == 0)
      shader += "\n  ";
    shader += std::to_string(transform(values[i]));
    shader += "u";
  }
  shader += "\n};\n";
}

static void append_iq2xxs_scaled_grid(std::string& shader)
{
  static constexpr int q2_xxs_scales[16] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32};
  shader += "constant uint iq2xxs_scaled_grid[8192] = {";
  for (uint32_t scale_code = 0; scale_code < 16; ++scale_code) {
    const int scale = q2_xxs_scales[scale_code];
    for (uint32_t index = 0; index < 256; ++index) {
      const uint16_t entry = ccv_nnc_8i_rowwise_packed_iq2xxs_grid[index];
      for (uint32_t block = 0; block < 2; ++block) {
        if (scale_code != 0 || index != 0 || block != 0)
          shader += ",";
        if (((scale_code * 512 + index * 2 + block) % 8) == 0)
          shader += "\n  ";
        uint32_t packed = 0;
        for (uint32_t lane = 0; lane < 4; ++lane) {
          const uint32_t code = (entry >> ((block * 4 + lane) * 2)) & 3;
          const int raw = (1 + (int)code * 2) * scale;
          const uint32_t mag = (uint32_t)(raw < 127 ? raw : 127);
          packed |= mag << (lane * 8);
        }
        shader += std::to_string(packed);
        shader += "u";
      }
    }
  }
  shader += "\n};\n";
}

static void append_packed_m3_kernel(std::string& shader, const bool fusedBias)
{
  shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
  if (fusedBias) {
    shader += R"(
  device const real *bias [[buffer(4)]],
)";
  }
  shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
  shader += R"(;
  const uint threadgroups_per_route = (nrows + ROWS - 1u) / ROWS;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + ncols);
  device const real4* y2 = (device const real4*)(src1 + ncols * 2);
  threadgroup float partials[6][32];

  float sum00 = 0;
  float sum01 = 0;
  float sum10 = 0;
  float sum11 = 0;
  float sum20 = 0;
  float sum21 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
    const uint yv_base = (g * group_size) >> 2;
    const float3 dot0 = dot_group(src0, (ulong)(rb + 0) * groups_per_row + g, y0, y1, y2, yv_base);
    sum00 += dot0.x;
    sum10 += dot0.y;
    sum20 += dot0.z;
    if (active1) {
      const float3 dot1 = dot_group(src0, (ulong)(rb + 1) * groups_per_row + g, y0, y1, y2, yv_base);
      sum01 += dot1.x;
      sum11 += dot1.y;
      sum21 += dot1.z;
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
    partials[2][tiisg] = 0;
    partials[3][tiisg] = 0;
    partials[4][tiisg] = 0;
    partials[5][tiisg] = 0;
  }
  const float lane_sum00 = simd_sum(sum00);
  const float lane_sum01 = simd_sum(sum01);
  const float lane_sum10 = simd_sum(sum10);
  const float lane_sum11 = simd_sum(sum11);
  const float lane_sum20 = simd_sum(sum20);
  const float lane_sum21 = simd_sum(sum21);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum00;
    partials[1][sgitg] = lane_sum01;
    partials[2][sgitg] = lane_sum10;
    partials[3][sgitg] = lane_sum11;
    partials[4][sgitg] = lane_sum20;
    partials[5][sgitg] = lane_sum21;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum00 = simd_sum(partials[0][tiisg]);
    const float all_sum01 = simd_sum(partials[1][tiisg]);
    const float all_sum10 = simd_sum(partials[2][tiisg]);
    const float all_sum11 = simd_sum(partials[3][tiisg]);
    const float all_sum20 = simd_sum(partials[4][tiisg]);
    const float all_sum21 = simd_sum(partials[5][tiisg]);
    if (tiisg == 0) {
      const float scale = (float)scales[rb + 0];
      float value0 = all_sum00 * scale;
      float value1 = all_sum10 * scale;
      float value2 = all_sum20 * scale;
)";
  if (fusedBias) {
    shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 0];
      value0 += biasv;
      value1 += biasv;
      value2 += biasv;
)";
  }
  shader += R"(
      dst[rb + 0] = (real)value0;
      dst[nrows + rb + 0] = (real)value1;
      dst[nrows * 2 + rb + 0] = (real)value2;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
      float value2 = all_sum21 * scale;
)";
  if (fusedBias) {
    shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 1];
      value0 += biasv;
      value1 += biasv;
      value2 += biasv;
)";
  }
  shader += R"(
      dst[rb + 1] = (real)value0;
      dst[nrows + rb + 1] = (real)value1;
      dst[nrows * 2 + rb + 1] = (real)value2;
    }
  }
}
)";
}

static void append_q6_helpers(std::string& shader)
{
  shader += R"(
#include <metal_stdlib>
using namespace metal;

inline ulong q6_payload(device const uchar* data, const ulong group_index)
{
  const ulong bit_offset = (ulong)group_index * 52ul;
  const ulong byte_offset = bit_offset >> 3;
  const uint shift = (uint)(bit_offset & 7ul);
  const ulong value =
    (ulong)data[byte_offset] |
    ((ulong)data[byte_offset + 1] << 8) |
    ((ulong)data[byte_offset + 2] << 16) |
    ((ulong)data[byte_offset + 3] << 24) |
    ((ulong)data[byte_offset + 4] << 32) |
    ((ulong)data[byte_offset + 5] << 40) |
    ((ulong)data[byte_offset + 6] << 48);
  return value >> shift;
}

inline ulong q6_pair_payload0(device const uchar* p)
{
  return
    (ulong)p[0] |
    ((ulong)p[1] << 8) |
    ((ulong)p[2] << 16) |
    ((ulong)p[3] << 24) |
    ((ulong)p[4] << 32) |
    ((ulong)p[5] << 40) |
    ((ulong)p[6] << 48);
}

inline ulong q6_pair_payload1(device const uchar* p)
{
  const ulong value =
    (ulong)p[6] |
    ((ulong)p[7] << 8) |
    ((ulong)p[8] << 16) |
    ((ulong)p[9] << 24) |
    ((ulong)p[10] << 32) |
    ((ulong)p[11] << 40) |
    ((ulong)p[12] << 48);
  return value >> 4;
}

inline float4 q6_values(const ulong payload, const uint lane)
{
  const uint4 q = uint4(
    (uint)((payload >> ((lane + 0u) * 6u)) & 63ul),
    (uint)((payload >> ((lane + 1u) * 6u)) & 63ul),
    (uint)((payload >> ((lane + 2u) * 6u)) & 63ul),
    (uint)((payload >> ((lane + 3u) * 6u)) & 63ul));
  return float4(int4(q << 26u) >> 26);
}

inline float q2_signed_value(const uint q)
{
  return (q & 2u) ? (float)((int)q - 4) : (float)q;
}
)";
}

static void append_q6_m3_kernel(std::string& shader, const bool fusedBias)
{
  shader += R"(
inline float2 q6_dot2_payload(const ulong payload, const float4 y00, const float4 y01, const float4 y10, const float4 y11)
{
  const float m = (float)(((payload >> 48u) & 3ul) + 1ul);
  const float b = q2_signed_value((uint)((payload >> 50u) & 3ul));
  const float4 v0 = q6_values(payload, 0) * m + float4(b);
  const float4 v1 = q6_values(payload, 4) * m + float4(b);
  return float2(
    dot(v0, y00) + dot(v1, y01),
    dot(v0, y10) + dot(v1, y11));
}

inline float q6_dot_payload(const ulong payload, const float4 y0, const float4 y1)
{
  const float m = (float)(((payload >> 48u) & 3ul) + 1ul);
  const float b = q2_signed_value((uint)((payload >> 50u) & 3ul));
  const float4 v0 = q6_values(payload, 0) * m + float4(b);
  const float4 v1 = q6_values(payload, 4) * m + float4(b);
  return dot(v0, y0) + dot(v1, y1);
}

kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
  if (fusedBias) {
    shader += R"(
  device const real *bias [[buffer(4)]],
)";
  }
  shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
  shader += R"(;
  const uint threadgroups_per_route = (nrows + ROWS - 1u) / ROWS;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + ncols);
  device const real4* y2 = (device const real4*)(src1 + ncols * 2);
  threadgroup float partials[6][32];

  float sum00 = 0;
  float sum01 = 0;
  float sum10 = 0;
  float sum11 = 0;
  float sum20 = 0;
  float sum21 = 0;
  const uint group_stride = S * 32;
  if ((groups_per_row & 1u) == 0u) {
    const uint pairs_per_row = groups_per_row >> 1;
    for (uint g = sgitg * 32 + tiisg; g < pairs_per_row; g += group_stride) {
      const uint yv_base = g * 4;
      const float4 y00 = float4(y0[yv_base + 0]);
      const float4 y01 = float4(y0[yv_base + 1]);
      const float4 y02 = float4(y0[yv_base + 2]);
      const float4 y03 = float4(y0[yv_base + 3]);
      const float4 y10 = float4(y1[yv_base + 0]);
      const float4 y11 = float4(y1[yv_base + 1]);
      const float4 y12 = float4(y1[yv_base + 2]);
      const float4 y13 = float4(y1[yv_base + 3]);
      const float4 y20 = float4(y2[yv_base + 0]);
      const float4 y21 = float4(y2[yv_base + 1]);
      const float4 y22 = float4(y2[yv_base + 2]);
      const float4 y23 = float4(y2[yv_base + 3]);
      device const uchar* p0 = src0 + ((ulong)(rb + 0) * pairs_per_row + g) * 13ul;
      const ulong payload00 = q6_pair_payload0(p0);
      const ulong payload01 = q6_pair_payload1(p0);
      const float2 dot00 = q6_dot2_payload(payload00, y00, y01, y10, y11);
      const float2 dot01 = q6_dot2_payload(payload01, y02, y03, y12, y13);
      sum00 += dot00.x + dot01.x;
      sum10 += dot00.y + dot01.y;
      sum20 += q6_dot_payload(payload00, y20, y21) + q6_dot_payload(payload01, y22, y23);
      if (active1) {
        device const uchar* p1 = src0 + ((ulong)(rb + 1) * pairs_per_row + g) * 13ul;
        const ulong payload10 = q6_pair_payload0(p1);
        const ulong payload11 = q6_pair_payload1(p1);
        const float2 dot10 = q6_dot2_payload(payload10, y00, y01, y10, y11);
        const float2 dot11 = q6_dot2_payload(payload11, y02, y03, y12, y13);
        sum01 += dot10.x + dot11.x;
        sum11 += dot10.y + dot11.y;
        sum21 += q6_dot_payload(payload10, y20, y21) + q6_dot_payload(payload11, y22, y23);
      }
    }
  } else {
    for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
      const uint yv_base = g * 2;
      const float4 y00 = float4(y0[yv_base + 0]);
      const float4 y01 = float4(y0[yv_base + 1]);
      const float4 y10 = float4(y1[yv_base + 0]);
      const float4 y11 = float4(y1[yv_base + 1]);
      const float4 y20 = float4(y2[yv_base + 0]);
      const float4 y21 = float4(y2[yv_base + 1]);
      const ulong payload0 = q6_payload(src0, (ulong)(rb + 0) * groups_per_row + g);
      const float2 dot0 = q6_dot2_payload(payload0, y00, y01, y10, y11);
      sum00 += dot0.x;
      sum10 += dot0.y;
      sum20 += q6_dot_payload(payload0, y20, y21);
      if (active1) {
        const ulong payload1 = q6_payload(src0, (ulong)(rb + 1) * groups_per_row + g);
        const float2 dot1 = q6_dot2_payload(payload1, y00, y01, y10, y11);
        sum01 += dot1.x;
        sum11 += dot1.y;
        sum21 += q6_dot_payload(payload1, y20, y21);
      }
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
    partials[2][tiisg] = 0;
    partials[3][tiisg] = 0;
    partials[4][tiisg] = 0;
    partials[5][tiisg] = 0;
  }
  const float lane_sum00 = simd_sum(sum00);
  const float lane_sum01 = simd_sum(sum01);
  const float lane_sum10 = simd_sum(sum10);
  const float lane_sum11 = simd_sum(sum11);
  const float lane_sum20 = simd_sum(sum20);
  const float lane_sum21 = simd_sum(sum21);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum00;
    partials[1][sgitg] = lane_sum01;
    partials[2][sgitg] = lane_sum10;
    partials[3][sgitg] = lane_sum11;
    partials[4][sgitg] = lane_sum20;
    partials[5][sgitg] = lane_sum21;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum00 = simd_sum(partials[0][tiisg]);
    const float all_sum01 = simd_sum(partials[1][tiisg]);
    const float all_sum10 = simd_sum(partials[2][tiisg]);
    const float all_sum11 = simd_sum(partials[3][tiisg]);
    const float all_sum20 = simd_sum(partials[4][tiisg]);
    const float all_sum21 = simd_sum(partials[5][tiisg]);
    if (tiisg == 0) {
      const float scale = (float)scales[rb + 0];
      float value0 = all_sum00 * scale;
      float value1 = all_sum10 * scale;
      float value2 = all_sum20 * scale;
)";
  if (fusedBias) {
    shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 0];
      value0 += biasv;
      value1 += biasv;
      value2 += biasv;
)";
  }
  shader += R"(
      dst[rb + 0] = (real)value0;
      dst[nrows + rb + 0] = (real)value1;
      dst[nrows * 2 + rb + 0] = (real)value2;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
      float value2 = all_sum21 * scale;
)";
  if (fusedBias) {
    shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 1];
      value0 += biasv;
      value1 += biasv;
      value2 += biasv;
)";
  }
  shader += R"(
      dst[rb + 1] = (real)value0;
      dst[nrows + rb + 1] = (real)value1;
      dst[nrows * 2 + rb + 1] = (real)value2;
    }
  }
}
)";
}

static void append_q6_m2_kernel(std::string& shader, const bool fusedBias)
{
  shader += R"(
inline float2 q6_dot2_payload(const ulong payload, const float4 y00, const float4 y01, const float4 y10, const float4 y11)
{
  const float m = (float)(((payload >> 48u) & 3ul) + 1ul);
  const float b = q2_signed_value((uint)((payload >> 50u) & 3ul));
  const float4 v0 = q6_values(payload, 0) * m + float4(b);
  const float4 v1 = q6_values(payload, 4) * m + float4(b);
  return float2(
    dot(v0, y00) + dot(v1, y01),
    dot(v0, y10) + dot(v1, y11));
}

kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
  if (fusedBias) {
    shader += R"(
  device const real *bias [[buffer(4)]],
)";
  }
  shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
  shader += R"(;
  const uint threadgroups_per_route = (nrows + ROWS - 1u) / ROWS;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + ncols);
  threadgroup float partials[4][32];

  float sum00 = 0;
  float sum01 = 0;
  float sum10 = 0;
  float sum11 = 0;
  const uint group_stride = S * 32;
  if ((groups_per_row & 1u) == 0u) {
    const uint pairs_per_row = groups_per_row >> 1;
    for (uint g = sgitg * 32 + tiisg; g < pairs_per_row; g += group_stride) {
      const uint yv_base = g * 4;
      const float4 y00 = float4(y0[yv_base + 0]);
      const float4 y01 = float4(y0[yv_base + 1]);
      const float4 y02 = float4(y0[yv_base + 2]);
      const float4 y03 = float4(y0[yv_base + 3]);
      const float4 y10 = float4(y1[yv_base + 0]);
      const float4 y11 = float4(y1[yv_base + 1]);
      const float4 y12 = float4(y1[yv_base + 2]);
      const float4 y13 = float4(y1[yv_base + 3]);
      device const uchar* p0 = src0 + ((ulong)(rb + 0) * pairs_per_row + g) * 13ul;
      const ulong payload00 = q6_pair_payload0(p0);
      const ulong payload01 = q6_pair_payload1(p0);
      const float2 dot00 = q6_dot2_payload(payload00, y00, y01, y10, y11);
      const float2 dot01 = q6_dot2_payload(payload01, y02, y03, y12, y13);
      sum00 += dot00.x + dot01.x;
      sum10 += dot00.y + dot01.y;
      if (active1) {
        device const uchar* p1 = src0 + ((ulong)(rb + 1) * pairs_per_row + g) * 13ul;
        const ulong payload10 = q6_pair_payload0(p1);
        const ulong payload11 = q6_pair_payload1(p1);
        const float2 dot10 = q6_dot2_payload(payload10, y00, y01, y10, y11);
        const float2 dot11 = q6_dot2_payload(payload11, y02, y03, y12, y13);
        sum01 += dot10.x + dot11.x;
        sum11 += dot10.y + dot11.y;
      }
    }
  } else {
    for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
      const uint yv_base = g * 2;
      const float4 y00 = float4(y0[yv_base + 0]);
      const float4 y01 = float4(y0[yv_base + 1]);
      const float4 y10 = float4(y1[yv_base + 0]);
      const float4 y11 = float4(y1[yv_base + 1]);
      const ulong payload0 = q6_payload(src0, (ulong)(rb + 0) * groups_per_row + g);
      const float2 dot0 = q6_dot2_payload(payload0, y00, y01, y10, y11);
      sum00 += dot0.x;
      sum10 += dot0.y;
      if (active1) {
        const ulong payload1 = q6_payload(src0, (ulong)(rb + 1) * groups_per_row + g);
        const float2 dot1 = q6_dot2_payload(payload1, y00, y01, y10, y11);
        sum01 += dot1.x;
        sum11 += dot1.y;
      }
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
    partials[2][tiisg] = 0;
    partials[3][tiisg] = 0;
  }
  const float lane_sum00 = simd_sum(sum00);
  const float lane_sum01 = simd_sum(sum01);
  const float lane_sum10 = simd_sum(sum10);
  const float lane_sum11 = simd_sum(sum11);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum00;
    partials[1][sgitg] = lane_sum01;
    partials[2][sgitg] = lane_sum10;
    partials[3][sgitg] = lane_sum11;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum00 = simd_sum(partials[0][tiisg]);
    const float all_sum01 = simd_sum(partials[1][tiisg]);
    const float all_sum10 = simd_sum(partials[2][tiisg]);
    const float all_sum11 = simd_sum(partials[3][tiisg]);
    if (tiisg == 0) {
      const float scale = (float)scales[rb + 0];
      float value0 = all_sum00 * scale;
      float value1 = all_sum10 * scale;
)";
  if (fusedBias) {
    shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
  }
  shader += R"(
      dst[rb + 0] = (real)value0;
      dst[nrows + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
  if (fusedBias) {
    shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
  }
  shader += R"(
      dst[rb + 1] = (real)value0;
      dst[nrows + rb + 1] = (real)value1;
    }
  }
}
)";
}

static void append_q6_m1_kernel(std::string& shader, const bool fusedBias)
{
  shader += R"(
inline float q6_dot_payload(const ulong payload, const float4 y0, const float4 y1)
{
  const float m = (float)(((payload >> 48u) & 3ul) + 1ul);
  const float b = q2_signed_value((uint)((payload >> 50u) & 3ul));
  const float4 v0 = q6_values(payload, 0) * m + float4(b);
  const float4 v1 = q6_values(payload, 4) * m + float4(b);
  return dot(v0, y0) + dot(v1, y1);
}

kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
  if (fusedBias) {
    shader += R"(
  device const real *bias [[buffer(4)]],
)";
  }
  shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
  shader += R"(;
  const uint rows_per_threadgroup = ROWS * S;
  const uint threadgroups_per_route = (nrows + rows_per_threadgroup - 1u) / rows_per_threadgroup;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = (tgpig * S + sgitg) * ROWS;
  if (rb >= nrows)
    return;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;

  float sum0 = 0;
  float sum1 = 0;
  if ((groups_per_row & 1u) == 0u) {
    const uint pairs_per_row = groups_per_row >> 1;
    for (uint g = tiisg; g < pairs_per_row; g += 32) {
      const uint yv_base = g * 4;
      const float4 y0 = float4(y4[yv_base + 0]);
      const float4 y1 = float4(y4[yv_base + 1]);
      const float4 y2 = float4(y4[yv_base + 2]);
      const float4 y3 = float4(y4[yv_base + 3]);
      device const uchar* p0 = src0 + ((ulong)(rb + 0) * pairs_per_row + g) * 13ul;
      sum0 += q6_dot_payload(q6_pair_payload0(p0), y0, y1);
      sum0 += q6_dot_payload(q6_pair_payload1(p0), y2, y3);
      if (active1) {
        device const uchar* p1 = src0 + ((ulong)(rb + 1) * pairs_per_row + g) * 13ul;
        sum1 += q6_dot_payload(q6_pair_payload0(p1), y0, y1);
        sum1 += q6_dot_payload(q6_pair_payload1(p1), y2, y3);
      }
    }
  } else {
    for (uint g = tiisg; g < groups_per_row; g += 32) {
      const uint yv_base = g * 2;
      const float4 y0 = float4(y4[yv_base + 0]);
      const float4 y1 = float4(y4[yv_base + 1]);
      sum0 += q6_dot_payload(q6_payload(src0, (ulong)(rb + 0) * groups_per_row + g), y0, y1);
      if (active1)
        sum1 += q6_dot_payload(q6_payload(src0, (ulong)(rb + 1) * groups_per_row + g), y0, y1);
    }
  }

  const float row_sum0 = simd_sum(sum0);
  const float row_sum1 = simd_sum(sum1);
  if (tiisg == 0) {
    float value = row_sum0 * (float)scales[rb + 0];
)";
  if (fusedBias) {
    shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 0];
)";
  }
  shader += R"(
    dst[rb + 0] = (real)value;
  }
  if (tiisg == 1 && active1) {
    float value = row_sum1 * (float)scales[rb + 1];
)";
  if (fusedBias) {
    shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 1];
)";
  }
  shader += R"(
    dst[rb + 1] = (real)value;
  }
}
)";
}

// IQ1_S / IQ1_M helpers. Like the IQ2 helpers, every packed-format kernel keeps
// its own copy of what it uses. The next time these need a change, factor the
// IQ1 and IQ2 logic out into shared code instead of editing each copy.
// iq1_unit_dot(unit, y0, ..., y7): the dot of a unit's 32 int8 values with 32
// activations, for one IQ1_S group or two IQ1_M groups.
static std::string create_iq1_dot_source(const uint32_t format)
{
  std::string shader;
  shader += R"(
// The 64 bits starting `shift` (0...7) bits into p.
inline uint2 iq1_payload_bytes(device const uchar* p, const uint shift)
{
  const uint lo = (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
  const uint hi = (uint)p[4] | ((uint)p[5] << 8) | ((uint)p[6] << 16) | ((uint)p[7] << 24);
  // Shifting by 1 and then 31 - shift keeps every shift below 32, also for shift == 0.
  return uint2((lo >> shift) | ((hi << 1) << (31u - shift)), hi >> shift);
}

struct iq1_unit {
  uint4 index;
  uint shifts;
  uint2 m;
};
)";
  shader += (format & CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK) == CCV_NNC_QX_8I_ROWWISE_IQ1_S ? R"(
constant uint iq1s_multipliers[8] = {1, 2, 3, 5, 7, 9, 12, 16};

// Four 11-bit indices, three shift bits and a 3-bit multiplier code. The
// fourth shift is the parity of the first three (0x96 is the parity table).
inline iq1_unit iq1s_unit(const uint2 payload)
{
  const uint shifts = (payload.y >> 12) & 7u;
  iq1_unit unit;
  unit.index = uint4(payload.x & 2047u, (payload.x >> 11) & 2047u, (payload.x >> 22) | ((payload.y & 1u) << 10), (payload.y >> 1) & 2047u);
  unit.shifts = shifts | (((0x96u >> shifts) & 1u) << 3);
  unit.m = uint2(iq1s_multipliers[(payload.y >> 15) & 7u]);
  return unit;
}
)" : R"(
// Two 28-bit groups: per group two 12-bit (index, shift) codes and a 4-bit
// multiplier code m - 1.
inline iq1_unit iq1m_unit(const uint2 payload)
{
  iq1_unit unit;
  unit.index = uint4(payload.x & 2047u, (payload.x >> 12) & 2047u, (payload.x >> 28) | ((payload.y & 127u) << 4), (payload.y >> 8) & 2047u);
  unit.shifts = ((payload.x >> 11) & 1u) | ((payload.x >> 22) & 2u) | ((payload.y >> 5) & 4u) | ((payload.y >> 16) & 8u);
  unit.m = uint2(((payload.x >> 24) & 15u) + 1u, ((payload.y >> 20) & 15u) + 1u);
  return unit;
}
)";
  // Entry 2 * index + negative holds the eight half lanes v = 8 g + s, with
  // s = -1 for negative: v is one of -9, -7, -1, 1, 7, 9.
  shader += "constant uint4 iq1_grid_levels[4096] = {";
  for (uint32_t i = 0; i < 4096; ++i) {
    const uint16_t value = ccv_nnc_8i_rowwise_packed_iq1_grid[i >> 1];
    const int shift = (i & 1) ? -1 : 1;
    uint32_t words[4] = {0, 0, 0, 0};
    for (uint32_t j = 0; j < 8; ++j) {
      const int v = 8 * ((int)((value >> (j * 2)) & 3u) - 1) + shift;
      // Half bit patterns of the six levels.
      const uint32_t bits = v == -9 ? 0xc880u : v == -7 ? 0xc700u : v == -1 ? 0xbc00u : v == 1 ? 0x3c00u : v == 7 ? 0x4700u : 0x4880u;
      words[j / 2] |= bits << ((j % 2) * 16);
    }
    if (i != 0)
      shader += ",";
    if ((i % 4) == 0)
      shader += "\n  ";
    shader += "uint4(" + std::to_string(words[0]) + "u, " + std::to_string(words[1]) + "u, " + std::to_string(words[2]) + "u, " + std::to_string(words[3]) + "u)";
  }
  shader += "\n};\n";
  shader += R"(
inline float iq1_subgroup_dot(const uint index, const uint negative, const float4 y0, const float4 y1)
{
  const uint4 lanes = iq1_grid_levels[(index << 1) | negative];
  return dot(float4(as_type<half4>(lanes.xy)), y0) + dot(float4(as_type<half4>(lanes.zw)), y1);
}

// The sum of sign(v) * y over the lanes whose level is +/-9.
inline float iq1_subgroup_saturation_dot(const uint index, const uint negative, const float4 y0, const float4 y1)
{
  const uint4 lanes = iq1_grid_levels[(index << 1) | negative];
  const float4 v0 = float4(as_type<half4>(lanes.xy));
  const float4 v1 = float4(as_type<half4>(lanes.zw));
  return dot(select(float4(0.0f), sign(v0), abs(v0) > 8.0f), y0) + dot(select(float4(0.0f), sign(v1), abs(v1) > 8.0f), y1);
}
)";
  shader += R"(
// A codeword contributes m * sum(v * y) with v = 8 g + s. Where 9 m > 127
// the +/-9 levels saturate to +/-127, removing c = 9 m - 127 times
// sign(v) * y on those lanes. Saturating multipliers are rare.
inline float iq1_unit_dot(const iq1_unit unit,
  const float4 y0, const float4 y1, const float4 y2, const float4 y3,
  const float4 y4, const float4 y5, const float4 y6, const float4 y7)
{
  const uint4 negative = (uint4(unit.shifts) >> uint4(0, 1, 2, 3)) & 1u;
  const float4 d = float4(
    iq1_subgroup_dot(unit.index.x, negative.x, y0, y1),
    iq1_subgroup_dot(unit.index.y, negative.y, y2, y3),
    iq1_subgroup_dot(unit.index.z, negative.z, y4, y5),
    iq1_subgroup_dot(unit.index.w, negative.w, y6, y7));
  const float2 m = float2(unit.m);
  float result = m.x * (d.x + d.y) + m.y * (d.z + d.w);
  if (max(unit.m.x, unit.m.y) > 14u) {
    const float4 e = float4(
      iq1_subgroup_saturation_dot(unit.index.x, negative.x, y0, y1),
      iq1_subgroup_saturation_dot(unit.index.y, negative.y, y2, y3),
      iq1_subgroup_saturation_dot(unit.index.z, negative.z, y4, y5),
      iq1_subgroup_saturation_dot(unit.index.w, negative.w, y6, y7));
    const float2 c = max(9.0f * m - 127.0f, float2(0.0f));
    result -= c.x * (e.x + e.y) + c.y * (e.z + e.w);
  }
  return result;
}
)";
  return shader;
}

static void append_iq1_m1_kernel(std::string& shader, const uint32_t format, const bool fusedBias)
{
  shader += R"(
#include <metal_stdlib>
using namespace metal;
)";
  shader += create_iq1_dot_source(format);
  const bool iq1s = format == CCV_NNC_QX_8I_ROWWISE_IQ1_S;
  shader += iq1s ? "constant uint unit_bits = 50;\n#define IQ1_UNIT iq1s_unit\n" : "constant uint unit_bits = 56;\n#define IQ1_UNIT iq1m_unit\n";
  shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
  if (fusedBias) {
    shader += R"(
  device const real *bias [[buffer(4)]],
)";
  }
  shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
  shader += R"(;
  const uint rows_per_threadgroup = ROWS * S;
  const uint threadgroups_per_route = (nrows + rows_per_threadgroup - 1u) / rows_per_threadgroup;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = (tgpig * S + sgitg) * ROWS;
  if (rb >= nrows)
    return;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;

  // Each lane decodes 32 weights per step: one IQ1_S group or two IQ1_M groups.
  // K is a multiple of 256, so every packed row starts on a byte boundary.
  const uint units_per_row = ncols >> 5;
  const uint row_bytes = units_per_row * unit_bits / 8u;
  device const uchar* row0 = src0 + (ulong)rb * row_bytes;
  device const uchar* row1 = active1 ? row0 + row_bytes : row0;
  float sum0 = 0;
  float sum1 = 0;
  for (uint g = tiisg; g < units_per_row; g += 32) {
    const uint yv_base = g * 8u;
    const float4 y0 = float4(y4[yv_base + 0]);
    const float4 y1 = float4(y4[yv_base + 1]);
    const float4 y2 = float4(y4[yv_base + 2]);
    const float4 y3 = float4(y4[yv_base + 3]);
    const float4 y4v = float4(y4[yv_base + 4]);
    const float4 y5 = float4(y4[yv_base + 5]);
    const float4 y6 = float4(y4[yv_base + 6]);
    const float4 y7 = float4(y4[yv_base + 7]);
    const uint bit = g * unit_bits;
    sum0 += iq1_unit_dot(IQ1_UNIT(iq1_payload_bytes(row0 + (bit >> 3), bit & 7u)), y0, y1, y2, y3, y4v, y5, y6, y7);
    if (active1)
      sum1 += iq1_unit_dot(IQ1_UNIT(iq1_payload_bytes(row1 + (bit >> 3), bit & 7u)), y0, y1, y2, y3, y4v, y5, y6, y7);
  }

  const float row_sum0 = simd_sum(sum0);
  const float row_sum1 = simd_sum(sum1);
  if (tiisg == 0) {
    float value = row_sum0 * (float)scales[rb + 0];
)";
  if (fusedBias) {
    shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 0];
)";
  }
  shader += R"(
    dst[rb + 0] = (real)value;
  }
  if (tiisg == 1 && active1) {
    float value = row_sum1 * (float)scales[rb + 1];
)";
  if (fusedBias) {
    shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 1];
)";
  }
  shader += R"(
    dst[rb + 1] = (real)value;
  }
}
)";
}

// Tiles each lane of the TMCQ kernel decodes per loop iteration.
constexpr uint32_t TMCQ_W1_SEGMENTED_UNROLL = 2;

// TMCQ, one activation row per route. The weight is a grid of 16 x 16 tiles (row-major over the
// grid, n / 2 words each), and each threadgroup owns one 16-row tile row of the routed expert: its
// 2 S half SIMD groups are streams over the tile columns (tile columns stream, stream + 2 S, ...),
// and lane r = tiisg & 15 of a half takes row r of each tile. The 16 lanes of a half read the same
// 16 activations and the same tile words, so every activation load serves 16 rows. The pair table
// is a half2 threadgroup copy (see tmcq_w1_decode_words), which drops the int-to-float converts of
// the decoded weights. Row scales multiply the reduced integer-code sums, as for the other formats.
static void append_tmcq_m1_kernel(std::string& shader, const uint32_t rate, const bool fusedBias)
{
  shader += R"(
#include <metal_stdlib>
using namespace metal;
)";
  shader += ccv_nnc_mfa_tmcq_decode_source();
  shader += ccv_nnc_mfa_tmcq_w1_helpers;
  shader += "constant constexpr uint TMCQ_N = " + std::to_string(rate) + ";\n";
  shader += "constant constexpr uint TMCQ_TILE_WORDS = TMCQ_N / 2;\n";
  shader += "constant constexpr uint S = " + std::to_string(segmentedInt8GemvSIMDGroupsPerThreadgroup(CCV_NNC_QX_8I_ROWWISE_TMCQ_N16)) + ";\n";
  shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
  if (fusedBias) {
    shader += R"(
  device const real *bias [[buffer(4)]],
)";
  }
  shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  // One threadgroup per 16-row tile row; its S SIMD groups split K and add up in partials.
  constexpr uint M = 1;
  constexpr uint STREAMS = 2 * S;
  const uint tile_rows = nrows / 16u;
  const uint threadgroups_per_route = tile_rows;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  threadgroup float partials[S * 16];
  // The route lookup's barrier below also publishes the table copy.
  threadgroup half2 tmcq_tg[512];
  tmcq_w1_load_table(tmcq_tg, sgitg * 32u + tiisg, S * 32u);
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;
  const uint tile_row = tgpig_position - route * threadgroups_per_route;

  // An expert is nrows / 16 whole tile rows, so weight_expert_stride (bytes) is a multiple of the
  // 2n-byte tile and every tile starts on a word.
  const uint tiles_per_row = ncols / 16u;
  device const uint* tiles = (device const uint*)(src0 + (ulong)expert * weight_expert_stride) +
    (ulong)tile_row * tiles_per_row * TMCQ_TILE_WORDS;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  device const real4* y4 = (device const real4*)src1;
  const uint r = tiisg & 15u;
  const uint stream = sgitg * 2u + (tiisg >> 4);
  const tmcq_w1_row_words layout = tmcq_w1_row_layout(TMCQ_N, r);
  float sum[M];
  const uint tc_end = tiles_per_row;
)";
  shader += tmcq_w1_loop_source(TMCQ_W1_SEGMENTED_UNROLL, "(threadgroup const half2*)tmcq_tg",
    "    acc@[0] += dot(q@[0], float4(y4[tc@ * 4u + 0u])) + dot(q@[1], float4(y4[tc@ * 4u + 1u])) + dot(q@[2], float4(y4[tc@ * 4u + 2u])) + dot(q@[3], float4(y4[tc@ * 4u + 3u]));\n",
    "TMCQ_N");
  shader += R"(
  float total = sum[0] + simd_shuffle_xor(sum[0], 16);
  if (tiisg < 16)
    partials[sgitg * 16u + r] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0 && tiisg < 16) {
    total = 0;
    for (uint s = 0; s < S; s++)
      total += partials[s * 16u + r];
    const uint row = tile_row * 16u + r;
    float value = total * (float)scales[(ulong)expert * nrows + row];
)";
  if (fusedBias) {
    shader += R"(
    value += (float)bias[(ulong)expert * nrows + row];
)";
  }
  shader += R"(
    dst[(ulong)route * nrows + row] = (real)value;
  }
}
)";
}

}

// Static-rate FTQ, one activation row per route, as the TMCQ kernel above: one threadgroup per 16-row tile row of the
// routed expert, its 2 S half SIMD groups streaming over the tile columns and lane r = tiisg & 15 taking row r of
// each tile, with the same windows, half2 table copy and lookups as the dense FTQ GEMV (ccv_nnc_mfa_ftq_w1_source).
// The weight is one static-rate FTQ blob of expert_count experts: expert e's tiles start weight_expert_stride bytes
// apart from byte 0, and its FP16 row scales are e * nrows into the blob's scales (buffer 3), whatever the
// activation type. An external table (log2Entries / externalTable / fold) arrives half2 at buffer(11).
// window: the FTQ state window w (ftq_window); w = 0 generates the source as before.
static void append_ftq_m1_kernel(std::string& shader, const uint32_t rate, const uint32_t log2Entries, const bool externalTable, const bool fold, const uint32_t window, const bool coset64 = false)
{
  shader += R"(
#include <metal_stdlib>
using namespace metal;
)";
  shader += ccv_nnc_mfa_tmcq_decode_source();
  shader += ccv_nnc_mfa_tmcq_w1_helpers;
  {
    std::string lookup = ccv_nnc_mfa_ftq_w1_source(log2Entries, fold, window);
    // COSET64: the folded lookup rewritten.
    if (coset64)
      ftq_coset64_rewrite_w1(lookup, window);
    shader += lookup;
  }
  shader += "constant constexpr uint S = " + std::to_string(segmentedInt8GemvSIMDGroupsPerThreadgroup(CCV_NNC_QX_8I_ROWWISE_FTQ_N16)) + ";\n";
  if (coset64) {
    const std::string L = std::to_string(16 + 2 * window) + "u";
    shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const half *scales [[buffer(3)]],
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  device const uint4 *codebook [[buffer(11)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint STREAMS = 2u * S;
  const uint threadgroups_per_route = nrows / 16u;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  threadgroup float partials[S * 16];
  threadgroup uint4 tmcq_tg_u4[256];
  for (uint i = sgitg * 32u + tiisg; i < 256u; i += S * 32u)
    tmcq_tg_u4[i] = codebook[)";
    shader += std::to_string(CCV_NNC_MFA_COSET64_H4_512_OFFSET / 16u) + "u + i];\n";
    shader += R"(  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;
  threadgroup const half4* tmcq_h4 = reinterpret_cast<threadgroup const half4*>(tmcq_tg_u4);
  const uint tile_row = tgpig_position - route * threadgroups_per_route;
  const uint tiles_per_row = ncols / 16u;
  const uint r = tiisg & 15u;
  const uint stream = sgitg * 2u + (tiisg >> 4);
)";
    shader += "  constexpr uint N = " + std::to_string(rate) + "u;\n"
      "  constexpr uint W = N / 2u;\n"
      "  device const uint* row_code = (device const uint*)(src0 + (ulong)expert * weight_expert_stride) + (ulong)tile_row * tiles_per_row * W;\n"
      "  src1 += broadcast_input ? 0 : (ulong)route * ncols;\n"
      "  device const real4* y4 = (device const real4*)src1;\n";
    if (rate >= 16)
      shader += "  const uint lane_bit = (r == 0u ? 16u * N : r * N) + (N >> 3) - " + L + ";\n";
    else
      shader += "  const uint lane_raw = r * N + (N >> 3) + 16u * N - " + L + ";\n"
        "  const uint lane_bit = lane_raw >= 16u * N ? lane_raw - 16u * N : lane_raw;\n";
    shader += "  const uint o0 = lane_bit >> 5;\n"
      "  const uint o1 = o0 + 1u == W ? 0u : o0 + 1u;\n"
      "  const uint o2 = o1 + 1u == W ? 0u : o1 + 1u;\n";
    if (rate > 48)
      shader += "  const uint o3 = o2 + 1u == W ? 0u : o2 + 1u;\n";
    shader += "  const uint sh = lane_bit & 31u;\n"
      "  float acc = 0.0f;\n"
      "  for (uint tc = stream; tc < tiles_per_row; tc += STREAMS) {\n"
      "    device const uint* t = row_code + tc * W;\n";
    if (rate > 48)
      shader += "    const uint w0 = t[o0], w1 = t[o1], w2 = t[o2], w3 = t[o3];\n";
    else
      shader += "    const uint w0 = t[o0], w1 = t[o1], w2 = t[o2];\n";
    shader += "    const real4 yv0 = y4[tc * 4u + 0u];\n"
      "    const real4 yv1 = y4[tc * 4u + 1u];\n"
      "    const real4 yv2 = y4[tc * 4u + 2u];\n"
      "    const real4 yv3 = y4[tc * 4u + 3u];\n"
      "    const uint f0 = uint(as_type<ulong>(uint2(w0, w1)) >> sh);\n"
      "    const uint f1 = uint(as_type<ulong>(uint2(w1, w2)) >> sh);\n";
    if (rate > 48)
      shader += "    const uint f2 = uint(as_type<ulong>(uint2(w2, w3)) >> sh);\n";
    else
      shader += "    const uint f2 = 0u;\n";
    shader += "    acc += ftq_dot_lane_r<N>(f0, f1, f2, yv0, yv1, yv2, yv3, tmcq_h4);\n"
      "  }\n"
      "  float total = acc + simd_shuffle_xor(acc, 16);\n"
      "  if (tiisg < 16)\n"
      "    partials[sgitg * 16u + r] = total;\n"
      "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      "  if (sgitg == 0 && tiisg < 16) {\n"
      "    total = 0.0f;\n"
      "    for (uint s = 0; s < S; s++)\n"
      "      total += partials[s * 16u + r];\n"
      "    const uint row = tile_row * 16u + r;\n"
      "    dst[(ulong)route * nrows + row] = (real)(total * (float)scales[(ulong)expert * nrows + row]);\n"
      "  }\n"
      "}\n";
    return;
  }
  shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const half *scales [[buffer(3)]],
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
)";
  if (externalTable) {
    shader += R"(
  device const uint4 *codebook [[buffer(11)]],
)";
  }
  shader += R"(
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  // One threadgroup per 16-row tile row; its S SIMD groups split K and add up in partials.
  constexpr uint STREAMS = 2 * S;
  const uint threadgroups_per_route = nrows / 16u;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  threadgroup float partials[S * 16];
  // The route lookup's barrier below also publishes the table copy.
  threadgroup half2 tmcq_tg[ftq_entries];
)";
  if (externalTable) {
    shader += R"(
  for (uint i = sgitg * 32u + tiisg; i < ftq_entries / 4u; i += S * 32u)
    reinterpret_cast<threadgroup uint4*>(tmcq_tg)[i] = codebook[i];
)";
  } else {
    shader += R"(
  tmcq_w1_load_table(tmcq_tg, sgitg * 32u + tiisg, S * 32u);
)";
  }
  shader += R"(
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;
  const uint tile_row = tgpig_position - route * threadgroups_per_route;
  const uint tiles_per_row = ncols / 16u;
  const uint r = tiisg & 15u;
  const uint stream = sgitg * 2u + (tiisg >> 4);
  // An expert is nrows / 16 whole tile rows, so weight_expert_stride is a whole number of words.
)";
  shader += "  device const uint* row_code = (device const uint*)(src0 + (ulong)expert * weight_expert_stride) + (ulong)tile_row * tiles_per_row * " + std::to_string(rate / 2) + "u;\n";
  shader += R"(
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  device const real4* y4 = (device const real4*)src1;
  float acc0[1] = { 0 };
)";
  shader += ccv_nnc_mfa_ftq_w1_rate_source(rate,
    "    acc0[0] += dot(qa[0], float4(y4[tc * 4u + 0u])) + dot(qa[1], float4(y4[tc * 4u + 1u])) + dot(qa[2], float4(y4[tc * 4u + 2u])) + dot(qa[3], float4(y4[tc * 4u + 3u]));\n", window);
  shader += R"(
  float total = acc0[0] + simd_shuffle_xor(acc0[0], 16);
  if (tiisg < 16)
    partials[sgitg * 16u + r] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0 && tiisg < 16) {
    total = 0;
    for (uint s = 0; s < S; s++)
      total += partials[s * 16u + r];
    const uint row = tile_row * 16u + r;
    dst[(ulong)route * nrows + row] = (real)(total * (float)scales[(ulong)expert * nrows + row]);
  }
}
)";
}

SegmentedInt8GemvKernel::SegmentedInt8GemvKernel(SegmentedInt8GemvKernelDescriptor descriptor, MTL::Device* const device) {
  fusedBias = descriptor.fusedBias;
  mrows = descriptor.mrows;
  sharedFused = descriptor.sharedFused;
  format = descriptor.format;
  memoryPrecision = descriptor.memoryPrecision;
  CCV_NNC_MFA_PRECONDITION(mrows == 1);

  source = createSource();

  {
    auto string = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
    NS::Error* error = nil;
    library = NS::TransferPtr(device->newLibrary(string, nil, &error));
    CCV_NNC_MFA_CHECK_ERROR(error);
  }
}

std::string SegmentedInt8GemvKernel::createSource() const noexcept {
  std::string shader = createConstants() + "\n";
  if (format != 0) {
    if (const uint32_t rate = segmentedFTQRate(format)) {
      // No bias: SEGMENTED_GEMM_FORWARD rejects one with FTQ weights.
      CCV_NNC_MFA_PRECONDITION(!fusedBias);
      const uint32_t log2 = tmcq_codebook_log2(format);
      CCV_NNC_MFA_PRECONDITION(!tmcq_codebook_fold(format) || log2 == 9);
      append_ftq_m1_kernel(shader, rate, log2 ? log2 : 9, log2 != 0, tmcq_codebook_fold(format), ftq_window(format), tmcq_codebook_coset64(format));
      return shader;
    }
    if (const uint32_t rate = segmentedTMCQRate(format)) {
      append_tmcq_m1_kernel(shader, rate, fusedBias);
      if (const uint32_t log2 = tmcq_codebook_log2(format)) {
        // An external codebook (TMCQ with a codebook slot), already half2: `device const uint4* codebook [[buffer(11)]]` is copied into the
        // same threadgroup half2 array, sized for the table; the lookups only change their shift.
        tmcq_codebook_rewrite(shader, log2);
        CCV_NNC_MFA_PRECONDITION(tmcq_codebook_replace(shader,
          "  threadgroup half2 tmcq_tg[512];\n  tmcq_w1_load_table(tmcq_tg, sgitg * 32u + tiisg, S * 32u);\n",
          "  threadgroup half2 tmcq_tg[TMCQ_CODEBOOK_ENTRIES];\n  tmcq_codebook_load(tmcq_tg, codebook, sgitg * 32u + tiisg, S * 32u);\n") == 1);
        CCV_NNC_MFA_PRECONDITION(tmcq_codebook_replace(shader, "  uint tgpig_position [[threadgroup_position_in_grid]],",
          "  device const uint4* codebook [[buffer(11)]],\n  uint tgpig_position [[threadgroup_position_in_grid]],") == 1);
      }
      return shader;
    }
    if (format == CCV_NNC_QX_8I_ROWWISE_Q6_K) {
      append_q6_helpers(shader);
      if (mrows == 3)
        append_q6_m3_kernel(shader, fusedBias);
      else if (mrows == 2)
        append_q6_m2_kernel(shader, fusedBias);
      else
        append_q6_m1_kernel(shader, fusedBias);
      return shader;
    }
    if (format == CCV_NNC_QX_8I_ROWWISE_IQ1_S || format == CCV_NNC_QX_8I_ROWWISE_IQ1_M) {
      append_iq1_m1_kernel(shader, format, fusedBias);
      return shader;
    }
    if (mrows == 3) {
      if (format == CCV_NNC_QX_8I_ROWWISE_Q4_K) {
        shader += R"(
#include <metal_stdlib>
using namespace metal;

inline float4 q4_nibbles(device const uchar* p, const uint offset)
{
  const uint q0 = p[offset];
  const uint q1 = p[offset + 1];
  return float4(
    (float)(q0 & 15u),
    (float)(q0 >> 4),
    (float)(q1 & 15u),
    (float)(q1 >> 4));
}

inline float3 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, device const real4* y2, const uint yv_base)
{
  device const uchar* p = source + group_index * 9ul;
  const int m = (int)(p[8] & 15u) + 1;
  const int b = (int)(p[8] >> 4) - 8;
  const float mf = (float)m;
  const float offset = (float)b - 8.0f * mf;
  const float4 v0 = mf * q4_nibbles(p, 0) + float4(offset);
  const float4 v1 = mf * q4_nibbles(p, 2) + float4(offset);
  const float4 v2 = mf * q4_nibbles(p, 4) + float4(offset);
  const float4 v3 = mf * q4_nibbles(p, 6) + float4(offset);
  return float3(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])) + dot(v2, float4(y0[yv_base + 2])) + dot(v3, float4(y0[yv_base + 3])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])) + dot(v2, float4(y1[yv_base + 2])) + dot(v3, float4(y1[yv_base + 3])),
    dot(v0, float4(y2[yv_base + 0])) + dot(v1, float4(y2[yv_base + 1])) + dot(v2, float4(y2[yv_base + 2])) + dot(v3, float4(y2[yv_base + 3])));
}
)";
        append_packed_m3_kernel(shader, fusedBias);
        return shader;
      }
      if (format == CCV_NNC_QX_8I_ROWWISE_Q5_K) {
        shader += R"(
#include <metal_stdlib>
using namespace metal;

inline uint3 q5_words(device const uchar* p)
{
  return uint3(
    (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24),
    (uint)p[4] | ((uint)p[5] << 8) | ((uint)p[6] << 16) | ((uint)p[7] << 24),
    (uint)p[8] | ((uint)p[9] << 8) | ((uint)p[10] << 16));
}

inline float4 q5_values0(const uint q)
{
  return float4(
    (float)(q & 31u),
    (float)((q >> 5) & 31u),
    (float)((q >> 10) & 31u),
    (float)((q >> 15) & 31u));
}

inline float4 q5_values1(const uint q0, const uint q1)
{
  return float4(
    (float)((q0 >> 20) & 31u),
    (float)((q0 >> 25) & 31u),
    (float)(((q0 >> 30) | (q1 << 2)) & 31u),
    (float)((q1 >> 3) & 31u));
}

inline float4 q5_values2(const uint q)
{
  return float4(
    (float)((q >> 8) & 31u),
    (float)((q >> 13) & 31u),
    (float)((q >> 18) & 31u),
    (float)((q >> 23) & 31u));
}

inline float4 q5_values3(const uint q1, const uint q2)
{
  return float4(
    (float)(((q1 >> 28) | (q2 << 4)) & 31u),
    (float)((q2 >> 1) & 31u),
    (float)((q2 >> 6) & 31u),
    (float)((q2 >> 11) & 31u));
}

inline float3 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, device const real4* y2, const uint yv_base)
{
  device const uchar* p = source + group_index * 11ul;
  const uint3 q = q5_words(p);
  const int m = (int)((q.z >> 16) & 7u) + 1;
  const int b = (int)((q.z >> 19) & 31u) - 16;
  const float mf = (float)m;
  const float offset = (float)b - 16.0f * mf;
  const float4 v0 = mf * q5_values0(q.x) + float4(offset);
  const float4 v1 = mf * q5_values1(q.x, q.y) + float4(offset);
  const float4 v2 = mf * q5_values2(q.y) + float4(offset);
  const float4 v3 = mf * q5_values3(q.y, q.z) + float4(offset);
  return float3(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])) + dot(v2, float4(y0[yv_base + 2])) + dot(v3, float4(y0[yv_base + 3])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])) + dot(v2, float4(y1[yv_base + 2])) + dot(v3, float4(y1[yv_base + 3])),
    dot(v0, float4(y2[yv_base + 0])) + dot(v1, float4(y2[yv_base + 1])) + dot(v2, float4(y2[yv_base + 2])) + dot(v3, float4(y2[yv_base + 3])));
}
)";
        append_packed_m3_kernel(shader, fusedBias);
        return shader;
      }
      if (format == CCV_NNC_QX_8I_ROWWISE_Q3_K) {
        shader += R"(
#include <metal_stdlib>
using namespace metal;

inline uint2 q3_payload(device const uchar* p)
{
  return uint2(
    (uint)p[0] |
    ((uint)p[1] << 8) |
    ((uint)p[2] << 16) |
    ((uint)p[3] << 24),
    (uint)p[4] |
    ((uint)p[5] << 8) |
    ((uint)p[6] << 16));
}

inline float4 q3_values(const uint q)
{
  return float4(
    (float)(q & 7u),
    (float)((q >> 3) & 7u),
    (float)((q >> 6) & 7u),
    (float)((q >> 9) & 7u));
}

inline float3 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, device const real4* y2, const uint yv_base)
{
  device const uchar* p = source + group_index * 7ul;
  const uint2 payload = q3_payload(p);
  const int m = (int)((payload.y >> 16) & 31u) + 1;
  const int b = (((int)((payload.y >> 21) & 7u) - 4) << 1);
  const float mf = (float)m;
  const float offset = (float)b - 4.0f * mf;
  const float4 v0 = mf * q3_values(payload.x & 0xfffu) + float4(offset);
  const float4 v1 = mf * q3_values((payload.x >> 12) & 0xfffu) + float4(offset);
  const float4 v2 = mf * q3_values(((payload.x >> 24) | ((payload.y & 15u) << 8)) & 0xfffu) + float4(offset);
  const float4 v3 = mf * q3_values((payload.y >> 4) & 0xfffu) + float4(offset);
  return float3(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])) + dot(v2, float4(y0[yv_base + 2])) + dot(v3, float4(y0[yv_base + 3])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])) + dot(v2, float4(y1[yv_base + 2])) + dot(v3, float4(y1[yv_base + 3])),
    dot(v0, float4(y2[yv_base + 0])) + dot(v1, float4(y2[yv_base + 1])) + dot(v2, float4(y2[yv_base + 2])) + dot(v3, float4(y2[yv_base + 3])));
}
)";
        append_packed_m3_kernel(shader, fusedBias);
        return shader;
      }
      if (format == CCV_NNC_QX_8I_ROWWISE_Q2_K) {
        shader += R"(
#include <metal_stdlib>
using namespace metal;

inline ulong q2_payload(device const uchar* data, const ulong group_index)
{
  const ulong bit_offset = (ulong)group_index * 42ul;
  const ulong byte_offset = bit_offset >> 3;
  const uint shift = (uint)(bit_offset & 7ul);
  const ulong value =
    (ulong)data[byte_offset] |
    ((ulong)data[byte_offset + 1] << 8) |
    ((ulong)data[byte_offset + 2] << 16) |
    ((ulong)data[byte_offset + 3] << 24) |
    ((ulong)data[byte_offset + 4] << 32) |
    ((ulong)data[byte_offset + 5] << 40);
  return value >> shift;
}

inline float4 q2_values(const uint qbits, const uint offset)
{
  const uint q = (qbits >> offset) & 255u;
  return float4(
    (float)(q & 3u),
    (float)((q >> 2) & 3u),
    (float)((q >> 4) & 3u),
    (float)((q >> 6) & 3u));
}

inline float3 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, device const real4* y2, const uint yv_base)
{
  const ulong payload = q2_payload(source, group_index);
  const uint qbits = (uint)payload;
  const uint m = (uint)((payload >> 32) & 63u) + 1;
  const uint z = (uint)((payload >> 38) & 15u) << 3;
  const float mf = (float)m;
  const float zf = (float)z;
  const float4 v0 = mf * q2_values(qbits, 0) - float4(zf);
  const float4 v1 = mf * q2_values(qbits, 8) - float4(zf);
  const float4 v2 = mf * q2_values(qbits, 16) - float4(zf);
  const float4 v3 = mf * q2_values(qbits, 24) - float4(zf);
  return float3(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])) + dot(v2, float4(y0[yv_base + 2])) + dot(v3, float4(y0[yv_base + 3])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])) + dot(v2, float4(y1[yv_base + 2])) + dot(v3, float4(y1[yv_base + 3])),
    dot(v0, float4(y2[yv_base + 0])) + dot(v1, float4(y2[yv_base + 1])) + dot(v2, float4(y2[yv_base + 2])) + dot(v3, float4(y2[yv_base + 3])));
}
)";
        append_packed_m3_kernel(shader, fusedBias);
        return shader;
      }
      if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_XXS ||
          format == CCV_NNC_QX_8I_ROWWISE_IQ2_S ||
          format == CCV_NNC_QX_8I_ROWWISE_IQ2_XS ||
          format == CCV_NNC_QX_8I_ROWWISE_IQ3_S ||
          format == CCV_NNC_QX_8I_ROWWISE_IQ3_XXS) {
        if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_XXS) {
          append_iq2xxs_scaled_grid(shader);
          append_compact_grid(shader, "iq2xxs_ksigns", ccv_nnc_8i_rowwise_packed_iq2xxs_ksigns, 128, [](const uint8_t value) { return (uint32_t)value; });
        } else if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_S)
          append_compact_grid(shader, "iq2s_grid", ccv_nnc_8i_rowwise_packed_iq2s_grid, 1024, compact_iq2_grid_entry);
        else if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_XS)
          append_compact_grid(shader, "iq2xs_grid", ccv_nnc_8i_rowwise_packed_iq2xs_grid, 512, compact_iq2_grid_entry);
        else if (format == CCV_NNC_QX_8I_ROWWISE_IQ3_S)
          append_compact_grid(shader, "iq3s_grid", ccv_nnc_8i_rowwise_packed_iq3s_grid, 512, [](const uint32_t value) { return value; });
        else
          append_compact_grid(shader, "iq3xxs_grid", ccv_nnc_8i_rowwise_packed_iq3xxs_grid, 256, byte_iq3xxs_grid_entry);
        shader += R"(
#include <metal_stdlib>
using namespace metal;
)";
        if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_S) {
          shader += R"(
inline ulong iq2s_payload(device const uchar* data, const ulong group_index)
{
  const ulong bit_offset = (ulong)group_index * 42ul;
  const ulong byte_offset = bit_offset >> 3;
  const uint shift = (uint)(bit_offset & 7ul);
  const ulong value =
    (ulong)data[byte_offset] |
    ((ulong)data[byte_offset + 1] << 8) |
    ((ulong)data[byte_offset + 2] << 16) |
    ((ulong)data[byte_offset + 3] << 24) |
    ((ulong)data[byte_offset + 4] << 32) |
    ((ulong)data[byte_offset + 5] << 40);
  return value >> shift;
}
)";
        } else if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_XS) {
          shader += R"(
inline uint iq2xs_payload(device const uchar* data, const ulong group_index)
{
  const ulong bit_offset = (ulong)group_index * 21ul;
  const ulong byte_offset = bit_offset >> 3;
  const uint shift = (uint)(bit_offset & 7ul);
  const uint value =
    (uint)data[byte_offset] |
    ((uint)data[byte_offset + 1] << 8) |
    ((uint)data[byte_offset + 2] << 16) |
    ((uint)data[byte_offset + 3] << 24);
  return value >> shift;
}
)";
        } else if (format == CCV_NNC_QX_8I_ROWWISE_IQ3_XXS) {
          shader += R"(
inline uint iq3xxs_payload(device const uchar* data, const ulong group_index)
{
  const ulong bit_offset = (ulong)group_index * 28ul;
  const ulong byte_offset = bit_offset >> 3;
  const uint shift = (uint)(bit_offset & 7ul);
  const uint value =
    (uint)data[byte_offset] |
    ((uint)data[byte_offset + 1] << 8) |
    ((uint)data[byte_offset + 2] << 16) |
    ((uint)data[byte_offset + 3] << 24);
  return value >> shift;
}
)";
        }
        if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_XXS) {
          shader += R"(
inline float4 signed_iq2xxs_values(const uint packed, const uint signs, const uint sign_lane)
{
  const float4 mag = float4(
    (float)(packed & 255u),
    (float)((packed >> 8) & 255u),
    (float)((packed >> 16) & 255u),
    (float)((packed >> 24) & 255u));
  const uint sign_bits = signs >> sign_lane;
  return select(mag, -mag, bool4(
    (sign_bits & 1u) != 0u,
    (sign_bits & 2u) != 0u,
    (sign_bits & 4u) != 0u,
    (sign_bits & 8u) != 0u));
}
)";
        }
        if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_S || format == CCV_NNC_QX_8I_ROWWISE_IQ2_XS) {
          shader += R"(
inline float4 signed_iq2_values(constant uint* grid, const uint index, const uint code_lane, const uint signs, const uint sign_lane, const float scale)
{
  const uint packed = grid[index];
  const float4 mag = min(float4(
    (float)((((packed >> ((code_lane + 0u) * 2u)) & 3u) << 1u) + 1u),
    (float)((((packed >> ((code_lane + 1u) * 2u)) & 3u) << 1u) + 1u),
    (float)((((packed >> ((code_lane + 2u) * 2u)) & 3u) << 1u) + 1u),
    (float)((((packed >> ((code_lane + 3u) * 2u)) & 3u) << 1u) + 1u)) * scale, float4(127.0f));
  return float4(
    (signs & (1u << (sign_lane + 0u))) ? -mag.x : mag.x,
    (signs & (1u << (sign_lane + 1u))) ? -mag.y : mag.y,
    (signs & (1u << (sign_lane + 2u))) ? -mag.z : mag.z,
    (signs & (1u << (sign_lane + 3u))) ? -mag.w : mag.w);
}
)";
        }
        if (format == CCV_NNC_QX_8I_ROWWISE_IQ3_S) {
          shader += R"(
inline float4 signed_iq3s_values(const uint index, const uint signs, const uint sign_lane, const float scale)
{
  constant uchar* values = (constant uchar*)(iq3s_grid + index);
  const float4 mag = min(float4(
    (float)values[0],
    (float)values[1],
    (float)values[2],
    (float)values[3]) * scale, float4(127.0f));
  return float4(
    (signs & (1u << (sign_lane + 0u))) ? -mag.x : mag.x,
    (signs & (1u << (sign_lane + 1u))) ? -mag.y : mag.y,
    (signs & (1u << (sign_lane + 2u))) ? -mag.z : mag.z,
    (signs & (1u << (sign_lane + 3u))) ? -mag.w : mag.w);
}
)";
        }
        if (format == CCV_NNC_QX_8I_ROWWISE_IQ3_XXS) {
          shader += R"(
inline float4 signed_iq3xxs_values(const uint index, const uint signs, const uint sign_lane, const float scale)
{
  constant uchar* values = (constant uchar*)(iq3xxs_grid + index);
  const float4 mag = min(float4(
    (float)values[0],
    (float)values[1],
    (float)values[2],
    (float)values[3]) * scale, float4(127.0f));
  return float4(
    (signs & (1u << (sign_lane + 0u))) ? -mag.x : mag.x,
    (signs & (1u << (sign_lane + 1u))) ? -mag.y : mag.y,
    (signs & (1u << (sign_lane + 2u))) ? -mag.z : mag.z,
    (signs & (1u << (sign_lane + 3u))) ? -mag.w : mag.w);
}
)";
        }
        switch (format) {
          case CCV_NNC_QX_8I_ROWWISE_IQ2_XXS:
            shader += R"(
inline float3 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, device const real4* y2, const uint yv_base)
{
  device const uchar* p = source + group_index * 8ul;
  const uint sign_codes = (uint)p[4] | ((uint)p[5] << 8) | ((uint)p[6] << 16) | (((uint)p[7] & 15u) << 24);
  const uint scale_base = ((uint)p[7] >> 4) << 9;
  const uint signs0 = iq2xxs_ksigns[sign_codes & 127u];
  const uint signs1 = iq2xxs_ksigns[(sign_codes >> 7) & 127u];
  const uint signs2 = iq2xxs_ksigns[(sign_codes >> 14) & 127u];
  const uint signs3 = iq2xxs_ksigns[(sign_codes >> 21) & 127u];
  const uint grid0 = scale_base + ((uint)p[0] << 1);
  const uint grid1 = scale_base + ((uint)p[1] << 1);
  const uint grid2 = scale_base + ((uint)p[2] << 1);
  const uint grid3 = scale_base + ((uint)p[3] << 1);
  const float4 v0 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid0], signs0, 0);
  const float4 v1 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid0 + 1], signs0, 4);
  const float4 v2 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid1], signs1, 0);
  const float4 v3 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid1 + 1], signs1, 4);
  const float4 v4 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid2], signs2, 0);
  const float4 v5 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid2 + 1], signs2, 4);
  const float4 v6 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid3], signs3, 0);
  const float4 v7 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid3 + 1], signs3, 4);
  return float3(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])) + dot(v2, float4(y0[yv_base + 2])) + dot(v3, float4(y0[yv_base + 3])) + dot(v4, float4(y0[yv_base + 4])) + dot(v5, float4(y0[yv_base + 5])) + dot(v6, float4(y0[yv_base + 6])) + dot(v7, float4(y0[yv_base + 7])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])) + dot(v2, float4(y1[yv_base + 2])) + dot(v3, float4(y1[yv_base + 3])) + dot(v4, float4(y1[yv_base + 4])) + dot(v5, float4(y1[yv_base + 5])) + dot(v6, float4(y1[yv_base + 6])) + dot(v7, float4(y1[yv_base + 7])),
    dot(v0, float4(y2[yv_base + 0])) + dot(v1, float4(y2[yv_base + 1])) + dot(v2, float4(y2[yv_base + 2])) + dot(v3, float4(y2[yv_base + 3])) + dot(v4, float4(y2[yv_base + 4])) + dot(v5, float4(y2[yv_base + 5])) + dot(v6, float4(y2[yv_base + 6])) + dot(v7, float4(y2[yv_base + 7])));
}
)";
            break;
          case CCV_NNC_QX_8I_ROWWISE_IQ2_S:
            shader += R"(
inline float3 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, device const real4* y2, const uint yv_base)
{
  const ulong payload = iq2s_payload(source, group_index);
  const uint grid0 = (uint)(payload & 1023u);
  const uint grid1 = (uint)((payload >> 10) & 1023u);
  const uint signs = (uint)((payload >> 20) & 65535u);
  const float scale = (float)(((payload >> 36) & 63u) + 1u);
  const float4 v0 = signed_iq2_values(iq2s_grid, grid0, 0, signs, 0, scale);
  const float4 v1 = signed_iq2_values(iq2s_grid, grid0, 4, signs, 4, scale);
  const float4 v2 = signed_iq2_values(iq2s_grid, grid1, 0, signs, 8, scale);
  const float4 v3 = signed_iq2_values(iq2s_grid, grid1, 4, signs, 12, scale);
  return float3(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])) + dot(v2, float4(y0[yv_base + 2])) + dot(v3, float4(y0[yv_base + 3])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])) + dot(v2, float4(y1[yv_base + 2])) + dot(v3, float4(y1[yv_base + 3])),
    dot(v0, float4(y2[yv_base + 0])) + dot(v1, float4(y2[yv_base + 1])) + dot(v2, float4(y2[yv_base + 2])) + dot(v3, float4(y2[yv_base + 3])));
}
)";
            break;
          case CCV_NNC_QX_8I_ROWWISE_IQ2_XS:
            shader += R"(
constant int q2_xs_scales[16] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32};

inline float3 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, device const real4* y2, const uint yv_base)
{
  const uint payload = iq2xs_payload(source, group_index);
  const uint grid0 = payload & 511u;
  const uint signs = (payload >> 9) & 255u;
  const float scale = (float)q2_xs_scales[(payload >> 17) & 15u];
  const float4 v0 = signed_iq2_values(iq2xs_grid, grid0, 0, signs, 0, scale);
  const float4 v1 = signed_iq2_values(iq2xs_grid, grid0, 4, signs, 4, scale);
  return float3(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])),
    dot(v0, float4(y2[yv_base + 0])) + dot(v1, float4(y2[yv_base + 1])));
}
)";
            break;
          case CCV_NNC_QX_8I_ROWWISE_IQ3_S:
            shader += R"(
inline float3 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, device const real4* y2, const uint yv_base)
{
  device const uchar* p = source + group_index * 7ul;
  const uint grid0 = (uint)p[0] | (((uint)p[1] & 1u) << 8);
  const uint grid1 = ((uint)p[1] >> 1) | (((uint)p[2] & 3u) << 7);
  const uint grid2 = ((uint)p[2] >> 2) | (((uint)p[3] & 7u) << 6);
  const uint grid3 = ((uint)p[3] >> 3) | (((uint)p[4] & 15u) << 5);
  const uint signs = ((uint)p[4] >> 4) | ((uint)p[5] << 4) | (((uint)p[6] & 15u) << 12);
  const float scale = (float)((p[6] >> 4) + 1u);
  const float4 v0 = signed_iq3s_values(grid0, signs, 0, scale);
  const float4 v1 = signed_iq3s_values(grid1, signs, 4, scale);
  const float4 v2 = signed_iq3s_values(grid2, signs, 8, scale);
  const float4 v3 = signed_iq3s_values(grid3, signs, 12, scale);
  return float3(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])) + dot(v2, float4(y0[yv_base + 2])) + dot(v3, float4(y0[yv_base + 3])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])) + dot(v2, float4(y1[yv_base + 2])) + dot(v3, float4(y1[yv_base + 3])),
    dot(v0, float4(y2[yv_base + 0])) + dot(v1, float4(y2[yv_base + 1])) + dot(v2, float4(y2[yv_base + 2])) + dot(v3, float4(y2[yv_base + 3])));
}
)";
            break;
          case CCV_NNC_QX_8I_ROWWISE_IQ3_XXS:
            shader += R"(
inline float3 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, device const real4* y2, const uint yv_base)
{
  const uint payload = iq3xxs_payload(source, group_index);
  const uint grid0 = payload & 255u;
  const uint grid1 = (payload >> 8) & 255u;
  const uint signs = (payload >> 16) & 255u;
  const float scale = (float)(((payload >> 24) & 15u) + 1u);
  const float4 v0 = signed_iq3xxs_values(grid0, signs, 0, scale);
  const float4 v1 = signed_iq3xxs_values(grid1, signs, 4, scale);
  return float3(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])),
    dot(v0, float4(y2[yv_base + 0])) + dot(v1, float4(y2[yv_base + 1])));
}
)";
            break;
          default:
            break;
        }
        append_packed_m3_kernel(shader, fusedBias);
        return shader;
      }
      CCV_NNC_MFA_PRECONDITION(false);
      return shader;
    }
    if (format == CCV_NNC_QX_8I_ROWWISE_Q5_K) {
      shader += R"(
#include <metal_stdlib>
using namespace metal;

inline float vec_sum(const float4 v)
{
  return v.x + v.y + v.z + v.w;
}

inline uint3 q5_words(device const uchar* p)
{
  return uint3(
    (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24),
    (uint)p[4] | ((uint)p[5] << 8) | ((uint)p[6] << 16) | ((uint)p[7] << 24),
    (uint)p[8] | ((uint)p[9] << 8) | ((uint)p[10] << 16));
}

inline float4 q5_values0(const uint q)
{
  return float4(
    (float)(q & 31u),
    (float)((q >> 5) & 31u),
    (float)((q >> 10) & 31u),
    (float)((q >> 15) & 31u));
}

inline float4 q5_values1(const uint q0, const uint q1)
{
  return float4(
    (float)((q0 >> 20) & 31u),
    (float)((q0 >> 25) & 31u),
    (float)(((q0 >> 30) | (q1 << 2)) & 31u),
    (float)((q1 >> 3) & 31u));
}

inline float4 q5_values2(const uint q)
{
  return float4(
    (float)((q >> 8) & 31u),
    (float)((q >> 13) & 31u),
    (float)((q >> 18) & 31u),
    (float)((q >> 23) & 31u));
}

inline float4 q5_values3(const uint q1, const uint q2)
{
  return float4(
    (float)(((q1 >> 28) | (q2 << 4)) & 31u),
    (float)((q2 >> 1) & 31u),
    (float)((q2 >> 6) & 31u),
    (float)((q2 >> 11) & 31u));
}
)";
      if (mrows == 2) {
        shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
        if (fusedBias) {
          shader += R"(
  device const real *bias [[buffer(4)]],
)";
        }
        shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint threadgroups_per_route = (nrows + ROWS - 1u) / ROWS;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + ncols);
  threadgroup float partials[4][32];

  float sum00 = 0;
  float sum01 = 0;
  float sum10 = 0;
  float sum11 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
    const uint yv_base = g * 4;
    device const uchar* p0 = src0 + ((ulong)(rb + 0) * groups_per_row + g) * 11ul;
    const uint3 q0 = q5_words(p0);
    const int m0 = (int)((q0.z >> 16) & 7u) + 1;
    const int b0 = (int)((q0.z >> 19) & 31u) - 16;
    const float m0f = (float)m0;
    const float o0 = (float)b0 - 16.0f * m0f;
    const float4 q00 = q5_values0(q0.x);
    const float4 q01 = q5_values1(q0.x, q0.y);
    const float4 q02 = q5_values2(q0.y);
    const float4 q03 = q5_values3(q0.y, q0.z);
    const float4 y00 = float4(y0[yv_base + 0]);
    const float4 y01 = float4(y0[yv_base + 1]);
    const float4 y02 = float4(y0[yv_base + 2]);
    const float4 y03 = float4(y0[yv_base + 3]);
    const float4 y10 = float4(y1[yv_base + 0]);
    const float4 y11 = float4(y1[yv_base + 1]);
    const float4 y12 = float4(y1[yv_base + 2]);
    const float4 y13 = float4(y1[yv_base + 3]);
    const float ysum0 = vec_sum(y00) + vec_sum(y01) + vec_sum(y02) + vec_sum(y03);
    const float ysum1 = vec_sum(y10) + vec_sum(y11) + vec_sum(y12) + vec_sum(y13);
    sum00 += m0f * (dot(q00, y00) + dot(q01, y01) + dot(q02, y02) + dot(q03, y03)) + o0 * ysum0;
    sum10 += m0f * (dot(q00, y10) + dot(q01, y11) + dot(q02, y12) + dot(q03, y13)) + o0 * ysum1;
    if (active1) {
      device const uchar* p1 = src0 + ((ulong)(rb + 1) * groups_per_row + g) * 11ul;
      const uint3 q1 = q5_words(p1);
      const int m1 = (int)((q1.z >> 16) & 7u) + 1;
      const int b1 = (int)((q1.z >> 19) & 31u) - 16;
      const float m1f = (float)m1;
      const float o1 = (float)b1 - 16.0f * m1f;
      const float4 q10 = q5_values0(q1.x);
      const float4 q11 = q5_values1(q1.x, q1.y);
      const float4 q12 = q5_values2(q1.y);
      const float4 q13 = q5_values3(q1.y, q1.z);
      sum01 += m1f * (dot(q10, y00) + dot(q11, y01) + dot(q12, y02) + dot(q13, y03)) + o1 * ysum0;
      sum11 += m1f * (dot(q10, y10) + dot(q11, y11) + dot(q12, y12) + dot(q13, y13)) + o1 * ysum1;
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
    partials[2][tiisg] = 0;
    partials[3][tiisg] = 0;
  }
  const float lane_sum00 = simd_sum(sum00);
  const float lane_sum01 = simd_sum(sum01);
  const float lane_sum10 = simd_sum(sum10);
  const float lane_sum11 = simd_sum(sum11);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum00;
    partials[1][sgitg] = lane_sum01;
    partials[2][sgitg] = lane_sum10;
    partials[3][sgitg] = lane_sum11;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum00 = simd_sum(partials[0][tiisg]);
    const float all_sum01 = simd_sum(partials[1][tiisg]);
    const float all_sum10 = simd_sum(partials[2][tiisg]);
    const float all_sum11 = simd_sum(partials[3][tiisg]);
    if (tiisg == 0) {
      const float scale = (float)scales[rb + 0];
      float value0 = all_sum00 * scale;
      float value1 = all_sum10 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value0;
      dst[nrows + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value0;
      dst[nrows + rb + 1] = (real)value1;
    }
  }
}
)";
      } else {
        shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
        if (fusedBias) {
          shader += R"(
  device const real *bias [[buffer(4)]],
)";
        }
        shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rows_per_threadgroup = ROWS * S;
  const uint threadgroups_per_route = (nrows + rows_per_threadgroup - 1u) / rows_per_threadgroup;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = (tgpig * S + sgitg) * ROWS;
  if (rb >= nrows)
    return;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;

  float sum0 = 0;
  float sum1 = 0;
  for (uint g = tiisg; g < groups_per_row; g += 32) {
    const uint yv_base = g * 4;
    const float4 y0 = float4(y4[yv_base + 0]);
    const float4 y1 = float4(y4[yv_base + 1]);
    const float4 y2 = float4(y4[yv_base + 2]);
    const float4 y3 = float4(y4[yv_base + 3]);
    const float ysum = vec_sum(y0) + vec_sum(y1) + vec_sum(y2) + vec_sum(y3);
    device const uchar* p0 = src0 + ((ulong)(rb + 0) * groups_per_row + g) * 11ul;
    const uint3 q0 = q5_words(p0);
    const int m0 = (int)((q0.z >> 16) & 7u) + 1;
    const int b0 = (int)((q0.z >> 19) & 31u) - 16;
    const float m0f = (float)m0;
    const float offset0 = (float)b0 - 16.0f * m0f;
    sum0 += m0f * dot(q5_values0(q0.x), y0);
    sum0 += m0f * dot(q5_values1(q0.x, q0.y), y1);
    sum0 += m0f * dot(q5_values2(q0.y), y2);
    sum0 += m0f * dot(q5_values3(q0.y, q0.z), y3);
    sum0 += offset0 * ysum;
    if (active1) {
      device const uchar* p1 = src0 + ((ulong)(rb + 1) * groups_per_row + g) * 11ul;
      const uint3 q1 = q5_words(p1);
      const int m1 = (int)((q1.z >> 16) & 7u) + 1;
      const int b1 = (int)((q1.z >> 19) & 31u) - 16;
      const float m1f = (float)m1;
      const float offset1 = (float)b1 - 16.0f * m1f;
      sum1 += m1f * dot(q5_values0(q1.x), y0);
      sum1 += m1f * dot(q5_values1(q1.x, q1.y), y1);
      sum1 += m1f * dot(q5_values2(q1.y), y2);
      sum1 += m1f * dot(q5_values3(q1.y, q1.z), y3);
      sum1 += offset1 * ysum;
    }
  }

  const float row_sum0 = simd_sum(sum0);
  const float row_sum1 = simd_sum(sum1);
  if (tiisg == 0) {
    float value = row_sum0 * (float)scales[rb + 0];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 0];
)";
        }
        shader += R"(
    dst[rb + 0] = (real)value;
  }
  if (tiisg == 1 && active1) {
    float value = row_sum1 * (float)scales[rb + 1];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 1];
)";
        }
        shader += R"(
    dst[rb + 1] = (real)value;
  }
}
)";
      }
      return shader;
    }
    if (format == CCV_NNC_QX_8I_ROWWISE_Q4_K) {
      shader += R"(
#include <metal_stdlib>
using namespace metal;

inline float vec_sum(const float4 v)
{
  return v.x + v.y + v.z + v.w;
}

inline float4 q4_nibbles(device const uchar* p, const uint offset)
{
  const uint q0 = p[offset];
  const uint q1 = p[offset + 1];
  return float4(
    (float)(q0 & 15u),
    (float)(q0 >> 4),
    (float)(q1 & 15u),
    (float)(q1 >> 4));
}
)";
      if (mrows == 2) {
        shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
        if (fusedBias) {
          shader += R"(
  device const real *bias [[buffer(4)]],
)";
        }
        shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint threadgroups_per_route = (nrows + ROWS - 1u) / ROWS;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + ncols);
  threadgroup float partials[4][32];

  float sum00 = 0;
  float sum01 = 0;
  float sum10 = 0;
  float sum11 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
    const uint yv_base = g * 4;
    device const uchar* p0 = src0 + ((ulong)(rb + 0) * groups_per_row + g) * 9ul;
    const int m0 = (int)(p0[8] & 15u) + 1;
    const int b0 = (int)(p0[8] >> 4) - 8;
    const float m0f = (float)m0;
    const float o0 = (float)b0 - 8.0f * m0f;
    const float4 q00 = q4_nibbles(p0, 0);
    const float4 q01 = q4_nibbles(p0, 2);
    const float4 q02 = q4_nibbles(p0, 4);
    const float4 q03 = q4_nibbles(p0, 6);
    const float4 y00 = float4(y0[yv_base + 0]);
    const float4 y01 = float4(y0[yv_base + 1]);
    const float4 y02 = float4(y0[yv_base + 2]);
    const float4 y03 = float4(y0[yv_base + 3]);
    const float4 y10 = float4(y1[yv_base + 0]);
    const float4 y11 = float4(y1[yv_base + 1]);
    const float4 y12 = float4(y1[yv_base + 2]);
    const float4 y13 = float4(y1[yv_base + 3]);
    const float ysum0 = vec_sum(y00) + vec_sum(y01) + vec_sum(y02) + vec_sum(y03);
    const float ysum1 = vec_sum(y10) + vec_sum(y11) + vec_sum(y12) + vec_sum(y13);
    sum00 += m0f * (dot(q00, y00) + dot(q01, y01) + dot(q02, y02) + dot(q03, y03)) + o0 * ysum0;
    sum10 += m0f * (dot(q00, y10) + dot(q01, y11) + dot(q02, y12) + dot(q03, y13)) + o0 * ysum1;
    if (active1) {
      device const uchar* p1 = src0 + ((ulong)(rb + 1) * groups_per_row + g) * 9ul;
      const int m1 = (int)(p1[8] & 15u) + 1;
      const int b1 = (int)(p1[8] >> 4) - 8;
      const float m1f = (float)m1;
      const float o1 = (float)b1 - 8.0f * m1f;
      const float4 q10 = q4_nibbles(p1, 0);
      const float4 q11 = q4_nibbles(p1, 2);
      const float4 q12 = q4_nibbles(p1, 4);
      const float4 q13 = q4_nibbles(p1, 6);
      sum01 += m1f * (dot(q10, y00) + dot(q11, y01) + dot(q12, y02) + dot(q13, y03)) + o1 * ysum0;
      sum11 += m1f * (dot(q10, y10) + dot(q11, y11) + dot(q12, y12) + dot(q13, y13)) + o1 * ysum1;
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
    partials[2][tiisg] = 0;
    partials[3][tiisg] = 0;
  }
  const float lane_sum00 = simd_sum(sum00);
  const float lane_sum01 = simd_sum(sum01);
  const float lane_sum10 = simd_sum(sum10);
  const float lane_sum11 = simd_sum(sum11);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum00;
    partials[1][sgitg] = lane_sum01;
    partials[2][sgitg] = lane_sum10;
    partials[3][sgitg] = lane_sum11;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum00 = simd_sum(partials[0][tiisg]);
    const float all_sum01 = simd_sum(partials[1][tiisg]);
    const float all_sum10 = simd_sum(partials[2][tiisg]);
    const float all_sum11 = simd_sum(partials[3][tiisg]);
    if (tiisg == 0) {
      const float scale = (float)scales[rb + 0];
      float value0 = all_sum00 * scale;
      float value1 = all_sum10 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value0;
      dst[nrows + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value0;
      dst[nrows + rb + 1] = (real)value1;
    }
  }
}
)";
      } else {
        shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
        if (fusedBias) {
          shader += R"(
  device const real *bias [[buffer(4)]],
)";
        }
        shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rows_per_threadgroup = ROWS * S;
  const uint threadgroups_per_route = (nrows + rows_per_threadgroup - 1u) / rows_per_threadgroup;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = (tgpig * S + sgitg) * ROWS;
  if (rb >= nrows)
    return;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;

  float sum0 = 0;
  float sum1 = 0;
  for (uint g = tiisg; g < groups_per_row; g += 32) {
    const uint yv_base = g * 4;
    const float4 y0 = float4(y4[yv_base + 0]);
    const float4 y1 = float4(y4[yv_base + 1]);
    const float4 y2 = float4(y4[yv_base + 2]);
    const float4 y3 = float4(y4[yv_base + 3]);
    device const uchar* p0 = src0 + ((ulong)(rb + 0) * groups_per_row + g) * 9ul;
    const int m0 = (int)(p0[8] & 15u) + 1;
    const int b0 = (int)(p0[8] >> 4) - 8;
    const float m0f = (float)m0;
    const float offset0 = (float)b0 - 8.0f * m0f;
    const float ysum = vec_sum(y0) + vec_sum(y1) + vec_sum(y2) + vec_sum(y3);
    sum0 += m0f * dot(q4_nibbles(p0, 0), y0);
    sum0 += m0f * dot(q4_nibbles(p0, 2), y1);
    sum0 += m0f * dot(q4_nibbles(p0, 4), y2);
    sum0 += m0f * dot(q4_nibbles(p0, 6), y3);
    sum0 += offset0 * ysum;
    if (active1) {
      device const uchar* p1 = src0 + ((ulong)(rb + 1) * groups_per_row + g) * 9ul;
      const int m1 = (int)(p1[8] & 15u) + 1;
      const int b1 = (int)(p1[8] >> 4) - 8;
      const float m1f = (float)m1;
      const float offset1 = (float)b1 - 8.0f * m1f;
      sum1 += m1f * dot(q4_nibbles(p1, 0), y0);
      sum1 += m1f * dot(q4_nibbles(p1, 2), y1);
      sum1 += m1f * dot(q4_nibbles(p1, 4), y2);
      sum1 += m1f * dot(q4_nibbles(p1, 6), y3);
      sum1 += offset1 * ysum;
    }
  }

  const float row_sum0 = simd_sum(sum0);
  const float row_sum1 = simd_sum(sum1);
  if (tiisg == 0) {
    float value = row_sum0 * (float)scales[rb + 0];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 0];
)";
        }
        shader += R"(
    dst[rb + 0] = (real)value;
  }
  if (tiisg == 1 && active1) {
    float value = row_sum1 * (float)scales[rb + 1];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 1];
)";
        }
        shader += R"(
    dst[rb + 1] = (real)value;
  }
}
)";
      }
      return shader;
    }
    if (format == CCV_NNC_QX_8I_ROWWISE_Q3_K) {
      shader += R"(
#include <metal_stdlib>
using namespace metal;

inline float vec_sum(const float4 v)
{
  return v.x + v.y + v.z + v.w;
}

inline uint2 q3_payload(device const uchar* p)
{
  return uint2(
    (uint)p[0] |
    ((uint)p[1] << 8) |
    ((uint)p[2] << 16) |
    ((uint)p[3] << 24),
    (uint)p[4] |
    ((uint)p[5] << 8) |
    ((uint)p[6] << 16));
}

inline float4 q3_values(const uint q)
{
  return float4(
    (float)(q & 7u),
    (float)((q >> 3) & 7u),
    (float)((q >> 6) & 7u),
    (float)((q >> 9) & 7u));
}
)";
      if (mrows == 2) {
        shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
        if (fusedBias) {
          shader += R"(
  device const real *bias [[buffer(4)]],
)";
        }
        shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint threadgroups_per_route = (nrows + ROWS - 1u) / ROWS;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + ncols);
  threadgroup float partials[4][32];

  float sum00 = 0;
  float sum01 = 0;
  float sum10 = 0;
  float sum11 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
    const uint yv_base = g * 4;
    const float4 y00 = float4(y0[yv_base + 0]);
    const float4 y01 = float4(y0[yv_base + 1]);
    const float4 y02 = float4(y0[yv_base + 2]);
    const float4 y03 = float4(y0[yv_base + 3]);
    const float4 y10 = float4(y1[yv_base + 0]);
    const float4 y11 = float4(y1[yv_base + 1]);
    const float4 y12 = float4(y1[yv_base + 2]);
    const float4 y13 = float4(y1[yv_base + 3]);
    const float ysum0 = vec_sum(y00) + vec_sum(y01) + vec_sum(y02) + vec_sum(y03);
    const float ysum1 = vec_sum(y10) + vec_sum(y11) + vec_sum(y12) + vec_sum(y13);
    device const uchar* p0 = src0 + ((ulong)(rb + 0) * groups_per_row + g) * 7ul;
    const uint2 payload0 = q3_payload(p0);
    const int m0 = (int)((payload0.y >> 16) & 31u) + 1;
    const int b0 = (((int)((payload0.y >> 21) & 7u) - 4) << 1);
    const float m0f = (float)m0;
    const float o0 = (float)b0 - 4.0f * m0f;
    const float4 q00 = q3_values(payload0.x & 0xfffu);
    const float4 q01 = q3_values((payload0.x >> 12) & 0xfffu);
    const float4 q02 = q3_values(((payload0.x >> 24) | ((payload0.y & 15u) << 8)) & 0xfffu);
    const float4 q03 = q3_values((payload0.y >> 4) & 0xfffu);
    sum00 += m0f * (dot(q00, y00) + dot(q01, y01) + dot(q02, y02) + dot(q03, y03)) + o0 * ysum0;
    sum10 += m0f * (dot(q00, y10) + dot(q01, y11) + dot(q02, y12) + dot(q03, y13)) + o0 * ysum1;
    if (active1) {
      device const uchar* p1 = src0 + ((ulong)(rb + 1) * groups_per_row + g) * 7ul;
      const uint2 payload1 = q3_payload(p1);
      const int m1 = (int)((payload1.y >> 16) & 31u) + 1;
      const int b1 = (((int)((payload1.y >> 21) & 7u) - 4) << 1);
      const float m1f = (float)m1;
      const float o1 = (float)b1 - 4.0f * m1f;
      const float4 q10 = q3_values(payload1.x & 0xfffu);
      const float4 q11 = q3_values((payload1.x >> 12) & 0xfffu);
      const float4 q12 = q3_values(((payload1.x >> 24) | ((payload1.y & 15u) << 8)) & 0xfffu);
      const float4 q13 = q3_values((payload1.y >> 4) & 0xfffu);
      sum01 += m1f * (dot(q10, y00) + dot(q11, y01) + dot(q12, y02) + dot(q13, y03)) + o1 * ysum0;
      sum11 += m1f * (dot(q10, y10) + dot(q11, y11) + dot(q12, y12) + dot(q13, y13)) + o1 * ysum1;
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
    partials[2][tiisg] = 0;
    partials[3][tiisg] = 0;
  }
  const float lane_sum00 = simd_sum(sum00);
  const float lane_sum01 = simd_sum(sum01);
  const float lane_sum10 = simd_sum(sum10);
  const float lane_sum11 = simd_sum(sum11);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum00;
    partials[1][sgitg] = lane_sum01;
    partials[2][sgitg] = lane_sum10;
    partials[3][sgitg] = lane_sum11;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum00 = simd_sum(partials[0][tiisg]);
    const float all_sum01 = simd_sum(partials[1][tiisg]);
    const float all_sum10 = simd_sum(partials[2][tiisg]);
    const float all_sum11 = simd_sum(partials[3][tiisg]);
    if (tiisg == 0) {
      const float scale = (float)scales[rb + 0];
      float value0 = all_sum00 * scale;
      float value1 = all_sum10 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value0;
      dst[nrows + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value0;
      dst[nrows + rb + 1] = (real)value1;
    }
  }
}
)";
      } else {
        shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
        if (fusedBias) {
          shader += R"(
  device const real *bias [[buffer(4)]],
)";
        }
        shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rows_per_threadgroup = ROWS * S;
  const uint threadgroups_per_route = (nrows + rows_per_threadgroup - 1u) / rows_per_threadgroup;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = (tgpig * S + sgitg) * ROWS;
  if (rb >= nrows)
    return;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;

  float sum0 = 0;
  float sum1 = 0;
  for (uint g = tiisg; g < groups_per_row; g += 32) {
    const uint yv_base = g * 4;
    const float4 y0 = float4(y4[yv_base + 0]);
    const float4 y1 = float4(y4[yv_base + 1]);
    const float4 y2 = float4(y4[yv_base + 2]);
    const float4 y3 = float4(y4[yv_base + 3]);
    const float ysum = vec_sum(y0) + vec_sum(y1) + vec_sum(y2) + vec_sum(y3);
    device const uchar* p0 = src0 + ((ulong)(rb + 0) * groups_per_row + g) * 7ul;
    const uint2 payload0 = q3_payload(p0);
    const int m0 = (int)((payload0.y >> 16) & 31u) + 1;
    const int b0 = (((int)((payload0.y >> 21) & 7u) - 4) << 1);
    const float m0f = (float)m0;
    const float offset0 = (float)b0 - 4.0f * m0f;
    sum0 += m0f * dot(q3_values(payload0.x & 0xfffu), y0);
    sum0 += m0f * dot(q3_values((payload0.x >> 12) & 0xfffu), y1);
    sum0 += m0f * dot(q3_values(((payload0.x >> 24) | ((payload0.y & 15u) << 8)) & 0xfffu), y2);
    sum0 += m0f * dot(q3_values((payload0.y >> 4) & 0xfffu), y3);
    sum0 += offset0 * ysum;
    if (active1) {
      device const uchar* p1 = src0 + ((ulong)(rb + 1) * groups_per_row + g) * 7ul;
      const uint2 payload1 = q3_payload(p1);
      const int m1 = (int)((payload1.y >> 16) & 31u) + 1;
      const int b1 = (((int)((payload1.y >> 21) & 7u) - 4) << 1);
      const float m1f = (float)m1;
      const float offset1 = (float)b1 - 4.0f * m1f;
      sum1 += m1f * dot(q3_values(payload1.x & 0xfffu), y0);
      sum1 += m1f * dot(q3_values((payload1.x >> 12) & 0xfffu), y1);
      sum1 += m1f * dot(q3_values(((payload1.x >> 24) | ((payload1.y & 15u) << 8)) & 0xfffu), y2);
      sum1 += m1f * dot(q3_values((payload1.y >> 4) & 0xfffu), y3);
      sum1 += offset1 * ysum;
    }
  }

  const float row_sum0 = simd_sum(sum0);
  const float row_sum1 = simd_sum(sum1);
  if (tiisg == 0) {
    float value = row_sum0 * (float)scales[rb + 0];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 0];
)";
        }
        shader += R"(
    dst[rb + 0] = (real)value;
  }
  if (tiisg == 1 && active1) {
    float value = row_sum1 * (float)scales[rb + 1];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 1];
)";
        }
        shader += R"(
    dst[rb + 1] = (real)value;
  }
}
)";
      }
      return shader;
    }
    if (format == CCV_NNC_QX_8I_ROWWISE_Q2_K) {
      shader += R"(
#include <metal_stdlib>
using namespace metal;

inline float vec_sum(const float4 v)
{
  return v.x + v.y + v.z + v.w;
}

inline ulong q2_payload(device const uchar* data, const ulong group_index)
{
  const ulong bit_offset = (ulong)group_index * 42ul;
  const ulong byte_offset = bit_offset >> 3;
  const uint shift = (uint)(bit_offset & 7ul);
  const ulong value =
    (ulong)data[byte_offset] |
    ((ulong)data[byte_offset + 1] << 8) |
    ((ulong)data[byte_offset + 2] << 16) |
    ((ulong)data[byte_offset + 3] << 24) |
    ((ulong)data[byte_offset + 4] << 32) |
    ((ulong)data[byte_offset + 5] << 40);
  return value >> shift;
}

inline float4 q2_values(const uint qbits, const uint offset)
{
  const uint q = (qbits >> offset) & 255u;
  return float4(
    (float)(q & 3u),
    (float)((q >> 2) & 3u),
    (float)((q >> 4) & 3u),
    (float)((q >> 6) & 3u));
}
)";
      if (mrows == 2) {
        shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
        if (fusedBias) {
          shader += R"(
  device const real *bias [[buffer(4)]],
)";
        }
        shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint threadgroups_per_route = (nrows + ROWS - 1u) / ROWS;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + ncols);
  threadgroup float partials[4][32];

  float sum00 = 0;
  float sum01 = 0;
  float sum10 = 0;
  float sum11 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
    const uint yv_base = g * 4;
    const float4 y00 = float4(y0[yv_base + 0]);
    const float4 y01 = float4(y0[yv_base + 1]);
    const float4 y02 = float4(y0[yv_base + 2]);
    const float4 y03 = float4(y0[yv_base + 3]);
    const float4 y10 = float4(y1[yv_base + 0]);
    const float4 y11 = float4(y1[yv_base + 1]);
    const float4 y12 = float4(y1[yv_base + 2]);
    const float4 y13 = float4(y1[yv_base + 3]);
    const float ysum0 = vec_sum(y00) + vec_sum(y01) + vec_sum(y02) + vec_sum(y03);
    const float ysum1 = vec_sum(y10) + vec_sum(y11) + vec_sum(y12) + vec_sum(y13);
    const ulong payload0 = q2_payload(src0, (ulong)(rb + 0) * groups_per_row + g);
    const uint qbits0 = (uint)payload0;
    const uint m0 = (uint)((payload0 >> 32) & 63u) + 1;
    const uint z0 = (uint)((payload0 >> 38) & 15u) << 3;
    const float m0f = (float)m0;
    const float z0f = (float)z0;
    const float4 q00 = q2_values(qbits0, 0);
    const float4 q01 = q2_values(qbits0, 8);
    const float4 q02 = q2_values(qbits0, 16);
    const float4 q03 = q2_values(qbits0, 24);
    sum00 += m0f * (dot(q00, y00) + dot(q01, y01) + dot(q02, y02) + dot(q03, y03)) - z0f * ysum0;
    sum10 += m0f * (dot(q00, y10) + dot(q01, y11) + dot(q02, y12) + dot(q03, y13)) - z0f * ysum1;
    if (active1) {
      const ulong payload1 = q2_payload(src0, (ulong)(rb + 1) * groups_per_row + g);
      const uint qbits1 = (uint)payload1;
      const uint m1 = (uint)((payload1 >> 32) & 63u) + 1;
      const uint z1 = (uint)((payload1 >> 38) & 15u) << 3;
      const float m1f = (float)m1;
      const float z1f = (float)z1;
      const float4 q10 = q2_values(qbits1, 0);
      const float4 q11 = q2_values(qbits1, 8);
      const float4 q12 = q2_values(qbits1, 16);
      const float4 q13 = q2_values(qbits1, 24);
      sum01 += m1f * (dot(q10, y00) + dot(q11, y01) + dot(q12, y02) + dot(q13, y03)) - z1f * ysum0;
      sum11 += m1f * (dot(q10, y10) + dot(q11, y11) + dot(q12, y12) + dot(q13, y13)) - z1f * ysum1;
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
    partials[2][tiisg] = 0;
    partials[3][tiisg] = 0;
  }
  const float lane_sum00 = simd_sum(sum00);
  const float lane_sum01 = simd_sum(sum01);
  const float lane_sum10 = simd_sum(sum10);
  const float lane_sum11 = simd_sum(sum11);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum00;
    partials[1][sgitg] = lane_sum01;
    partials[2][sgitg] = lane_sum10;
    partials[3][sgitg] = lane_sum11;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum00 = simd_sum(partials[0][tiisg]);
    const float all_sum01 = simd_sum(partials[1][tiisg]);
    const float all_sum10 = simd_sum(partials[2][tiisg]);
    const float all_sum11 = simd_sum(partials[3][tiisg]);
    if (tiisg == 0) {
      const float scale = (float)scales[rb + 0];
      float value0 = all_sum00 * scale;
      float value1 = all_sum10 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value0;
      dst[nrows + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value0;
      dst[nrows + rb + 1] = (real)value1;
    }
  }
}
)";
      } else {
        // Q2_K, one activation row per route. ROWS and S name the threadgroup's shape at file
        // scope, so the routed rows can also run inside the kernel that interleaves a shared
        // expert's Q8_0 rows (bandwidth bound) with them (ALU bound).
        shader += "constant constexpr uint ROWS = " + std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup) + ";\n";
        shader += "constant constexpr uint S = " + std::to_string(segmentedInt8GemvSIMDGroupsPerThreadgroup(format)) + ";\n";
        shader += "constant constexpr uint TG_ROWS = ROWS * S;\n";
        shader += R"(
inline void segmented_q2k_routes(
  device const uchar *src0,
  device const real *src1,
  device real *dst,
  device const real *scales,
)";
        if (fusedBias) {
          shader += R"(
  device const real *bias,
)";
        }
        shader += R"(
  device const int *indices,
  device const int *counts,
  threadgroup int& route_expert,
  threadgroup float (&partials)[TG_ROWS][S],
  uint tgpig_position,
  uint sgitg,
  uint tiisg
) {
)";
        shader += R"(  const uint rows_per_threadgroup = ROWS * S;
  const uint threadgroups_per_route = (nrows + rows_per_threadgroup - 1u) / rows_per_threadgroup;
  const uint route = tgpig_position / threadgroups_per_route;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  // All S SIMD groups take all of the threadgroup's rows, each over 1 / S of the groups, so the
  // activation work below is shared by TG_ROWS rows instead of ROWS.
  const uint rb = tgpig * TG_ROWS;
  device const real4* y4 = (device const real4*)src1;

  float sums[TG_ROWS];
  for (uint r = 0; r < TG_ROWS; r++)
    sums[r] = 0;
  // Value i of a group sits at bits 2i of its 32-bit codes. Masking it in place leaves value * 4^i,
  // so the activations carry 4^-i instead (exact: both are powers of two) and no code shifts.
  const uint4 mask0 = uint4(0x3u, 0xcu, 0x30u, 0xc0u);
  const float4 scale0 = float4(1.0f, 0x1p-2f, 0x1p-4f, 0x1p-6f);
  for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += S * 32) {
    const uint yv_base = g * 4;
    const float4 y0 = float4(y4[yv_base + 0]);
    const float4 y1 = float4(y4[yv_base + 1]);
    const float4 y2 = float4(y4[yv_base + 2]);
    const float4 y3 = float4(y4[yv_base + 3]);
    const float ysum = vec_sum(y0) + vec_sum(y1) + vec_sum(y2) + vec_sum(y3);
    const float4 p0 = y0 * scale0;
    const float4 p1 = y1 * (scale0 * 0x1p-8f);
    const float4 p2 = y2 * (scale0 * 0x1p-16f);
    const float4 p3 = y3 * (scale0 * 0x1p-24f);
    for (uint r = 0; r < TG_ROWS; r++) {
      if (rb + r < nrows) {
        const ulong payload = q2_payload(src0, (ulong)(rb + r) * groups_per_row + g);
        const uint4 qbits = uint4((uint)payload);
        const uint m = (uint)((payload >> 32) & 63u) + 1;
        const uint z = (uint)((payload >> 38) & 15u) << 3;
        float4 d = float4(qbits & mask0) * p0;
        d = fma(float4(qbits & (mask0 << 8)), p1, d);
        d = fma(float4(qbits & (mask0 << 16)), p2, d);
        d = fma(float4(qbits & (mask0 << 24)), p3, d);
        sums[r] += (float)m * vec_sum(d) - (float)z * ysum;
      }
    }
  }

  for (uint r = 0; r < TG_ROWS; r++) {
    const float row_sum = simd_sum(sums[r]);
    if (tiisg == 0)
      partials[r][sgitg] = row_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0 && tiisg < TG_ROWS && rb + tiisg < nrows) {
    float value = 0;
    for (uint t = 0; t < S; t++)
      value += partials[tiisg][t];
    value *= (float)scales[rb + tiisg];
)";
        if (fusedBias) {
          shader += R"(
    value += (float)bias[(ulong)expert * nrows + rb + tiisg];
)";
        }
        shader += R"(
    dst[rb + tiisg] = (real)value;
  }
}
)";
        if (sharedFused) {
          shader += R"(
constant uint shared_nrows [[function_constant(9)]];
constant uint routed_threadgroups [[function_constant(10)]];

// Two Q8_0 rows of the shared expert, as Int8GemvKernel's one-row kernel computes them.
inline void segmented_q2k_shared_rows(
  device const char *weights,
  device const real *activation,
  device real *destination,
  device const real *row_scales,
  threadgroup float (&partials)[TG_ROWS][S],
  uint shared_threadgroup,
  uint sgitg,
  uint tiisg
) {
  const uint rb = shared_threadgroup * 2;
  const bool active1 = rb + 1 < shared_nrows;
  device const real4* y4 = (device const real4*)activation;
  device const char4* x0 = (device const char4*)(weights + (ulong)(rb + 0) * ncols);
  device const char4* x1 = (device const char4*)(weights + (ulong)(rb + 1) * ncols);
  float sum0 = 0;
  float sum1 = 0;
  const uint nvecs = ncols / 4;
  const uint stride = S * 64;
  uint i = sgitg * 64 + tiisg * 2;
  for (; i + 1 < nvecs; i += stride) {
    const float4 yv0 = float4(y4[i]);
    const float4 yv1 = float4(y4[i + 1]);
    sum0 += dot(float4(x0[i]), yv0) + dot(float4(x0[i + 1]), yv1);
    if (active1)
      sum1 += dot(float4(x1[i]), yv0) + dot(float4(x1[i + 1]), yv1);
  }
  if (i < nvecs) {
    const float4 yv = float4(y4[i]);
    sum0 += dot(float4(x0[i]), yv);
    if (active1)
      sum1 += dot(float4(x1[i]), yv);
  }
  const float lane_sum0 = simd_sum(sum0);
  const float lane_sum1 = simd_sum(sum1);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum0;
    partials[1][sgitg] = lane_sum1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0 && tiisg < 2 && rb + tiisg < shared_nrows) {
    float value = 0;
    for (uint t = 0; t < S; t++)
      value += partials[tiisg][t];
    destination[rb + tiisg] = (real)(value * (float)row_scales[rb + tiisg]);
  }
}

kernel void segmented_int8_gemv_shared(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  device const char *shared_weights [[buffer(7)]],
  device const real *shared_activation [[buffer(8)]],
  device real *shared_destination [[buffer(9)]],
  device const real *shared_scales [[buffer(10)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  threadgroup int route_expert;
  threadgroup float partials[TG_ROWS][S];
  // Spread the shared threadgroups evenly through the grid.
  const uint shared_threadgroups = (shared_nrows + 1u) / 2u;
  const uint total = routed_threadgroups + shared_threadgroups;
  const uint shared_before = (uint)((ulong)tgpig_position * shared_threadgroups / total);
  if ((uint)((ulong)(tgpig_position + 1) * shared_threadgroups / total) != shared_before)
    segmented_q2k_shared_rows(shared_weights, shared_activation, shared_destination, shared_scales, partials, shared_before, sgitg, tiisg);
  else
    segmented_q2k_routes(src0, src1, dst, scales, indices, counts, route_expert, partials, tgpig_position - shared_before, sgitg, tiisg);
}
)";
        } else {
          shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
          if (fusedBias) {
            shader += R"(
  device const real *bias [[buffer(4)]],
)";
          }
          shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  threadgroup int route_expert;
  threadgroup float partials[TG_ROWS][S];
  segmented_q2k_routes(src0, src1, dst, scales, )" + std::string(fusedBias ? "bias, " : "") + R"(indices, counts, route_expert, partials, tgpig_position, sgitg, tiisg);
}
)";
        }
      }
      return shader;
    }
    if (format == CCV_NNC_QX_8I_ROWWISE_IQ3_XXS) {
      append_compact_grid(shader, "iq3xxs_grid", ccv_nnc_8i_rowwise_packed_iq3xxs_grid, 256, byte_iq3xxs_grid_entry);
      shader += R"(
#include <metal_stdlib>
using namespace metal;

inline float4 signed_iq3xxs_values(const uint index, const uint signs, const uint sign_lane, const float scale)
{
  constant uchar* values = (constant uchar*)(iq3xxs_grid + index);
  const float4 mag = min(float4(
    (float)values[0],
    (float)values[1],
    (float)values[2],
    (float)values[3]) * scale, float4(127.0f));
  return float4(
    (signs & (1u << (sign_lane + 0u))) ? -mag.x : mag.x,
    (signs & (1u << (sign_lane + 1u))) ? -mag.y : mag.y,
    (signs & (1u << (sign_lane + 2u))) ? -mag.z : mag.z,
    (signs & (1u << (sign_lane + 3u))) ? -mag.w : mag.w);
}
)";
      if (mrows == 2) {
        shader += R"(
inline float2 dot_pair(device const uchar* source, const ulong pair_index, device const real4* y0, device const real4* y1, const uint yv_base)
{
  device const uchar* p = source + pair_index * 7ul;
  const float scale0 = (float)((p[3] & 15u) + 1u);
  const float4 v0 = signed_iq3xxs_values((uint)p[0], (uint)p[2], 0, scale0);
  const float4 v1 = signed_iq3xxs_values((uint)p[1], (uint)p[2], 4, scale0);
  const uint grid2 = ((uint)p[3] >> 4) | (((uint)p[4] & 15u) << 4);
  const uint grid3 = ((uint)p[4] >> 4) | (((uint)p[5] & 15u) << 4);
  const uint signs1 = ((uint)p[5] >> 4) | (((uint)p[6] & 15u) << 4);
  const float scale1 = (float)((p[6] >> 4) + 1u);
  const float4 v2 = signed_iq3xxs_values(grid2, signs1, 0, scale1);
  const float4 v3 = signed_iq3xxs_values(grid3, signs1, 4, scale1);
  return float2(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])) + dot(v2, float4(y0[yv_base + 2])) + dot(v3, float4(y0[yv_base + 3])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])) + dot(v2, float4(y1[yv_base + 2])) + dot(v3, float4(y1[yv_base + 3])));
}

kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
        if (fusedBias) {
          shader += R"(
  device const real *bias [[buffer(4)]],
)";
        }
        shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint threadgroups_per_route = (nrows + ROWS - 1u) / ROWS;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  const uint pairs_per_row = groups_per_row >> 1;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + ncols);
  threadgroup float partials[4][32];

  float sum00 = 0;
  float sum01 = 0;
  float sum10 = 0;
  float sum11 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < pairs_per_row; g += group_stride) {
    const uint yv_base = g * 4;
    const float2 dot0 = dot_pair(src0, (ulong)(rb + 0) * pairs_per_row + g, y0, y1, yv_base);
    sum00 += dot0.x;
    sum10 += dot0.y;
    if (active1) {
      const float2 dot1 = dot_pair(src0, (ulong)(rb + 1) * pairs_per_row + g, y0, y1, yv_base);
      sum01 += dot1.x;
      sum11 += dot1.y;
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
    partials[2][tiisg] = 0;
    partials[3][tiisg] = 0;
  }
  const float lane_sum00 = simd_sum(sum00);
  const float lane_sum01 = simd_sum(sum01);
  const float lane_sum10 = simd_sum(sum10);
  const float lane_sum11 = simd_sum(sum11);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum00;
    partials[1][sgitg] = lane_sum01;
    partials[2][sgitg] = lane_sum10;
    partials[3][sgitg] = lane_sum11;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum00 = simd_sum(partials[0][tiisg]);
    const float all_sum01 = simd_sum(partials[1][tiisg]);
    const float all_sum10 = simd_sum(partials[2][tiisg]);
    const float all_sum11 = simd_sum(partials[3][tiisg]);
    if (tiisg == 0) {
      const float scale = (float)scales[rb + 0];
      float value0 = all_sum00 * scale;
      float value1 = all_sum10 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value0;
      dst[nrows + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value0;
      dst[nrows + rb + 1] = (real)value1;
    }
  }
}
)";
      } else {
        shader += R"(
inline float dot_pair(device const uchar* source, const ulong pair_index, device const real4* y4, const uint yv_base)
{
  device const uchar* p = source + pair_index * 7ul;
  const float scale0 = (float)((p[3] & 15u) + 1u);
  const float4 v0 = signed_iq3xxs_values((uint)p[0], (uint)p[2], 0, scale0);
  const float4 v1 = signed_iq3xxs_values((uint)p[1], (uint)p[2], 4, scale0);
  const uint grid2 = ((uint)p[3] >> 4) | (((uint)p[4] & 15u) << 4);
  const uint grid3 = ((uint)p[4] >> 4) | (((uint)p[5] & 15u) << 4);
  const uint signs1 = ((uint)p[5] >> 4) | (((uint)p[6] & 15u) << 4);
  const float scale1 = (float)((p[6] >> 4) + 1u);
  const float4 v2 = signed_iq3xxs_values(grid2, signs1, 0, scale1);
  const float4 v3 = signed_iq3xxs_values(grid3, signs1, 4, scale1);
  return dot(v0, float4(y4[yv_base + 0])) + dot(v1, float4(y4[yv_base + 1])) + dot(v2, float4(y4[yv_base + 2])) + dot(v3, float4(y4[yv_base + 3]));
}

kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
        if (fusedBias) {
          shader += R"(
  device const real *bias [[buffer(4)]],
)";
        }
        shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rows_per_threadgroup = ROWS * S;
  const uint threadgroups_per_route = (nrows + rows_per_threadgroup - 1u) / rows_per_threadgroup;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = (tgpig * S + sgitg) * ROWS;
  if (rb >= nrows)
    return;
  const bool active1 = rb + 1 < nrows;
  const uint pairs_per_row = groups_per_row >> 1;
  device const real4* y4 = (device const real4*)src1;

  float sum0 = 0;
  float sum1 = 0;
  for (uint g = tiisg; g < pairs_per_row; g += 32) {
    const uint yv_base = g * 4;
    sum0 += dot_pair(src0, (ulong)(rb + 0) * pairs_per_row + g, y4, yv_base);
    if (active1)
      sum1 += dot_pair(src0, (ulong)(rb + 1) * pairs_per_row + g, y4, yv_base);
  }

  const float row_sum0 = simd_sum(sum0);
  const float row_sum1 = simd_sum(sum1);
  if (tiisg == 0) {
    float value = row_sum0 * (float)scales[rb + 0];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 0];
)";
        }
        shader += R"(
    dst[rb + 0] = (real)value;
  }
  if (tiisg == 1 && active1) {
    float value = row_sum1 * (float)scales[rb + 1];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 1];
)";
        }
        shader += R"(
    dst[rb + 1] = (real)value;
  }
}
)";
      }
      return shader;
    }
    if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_XXS ||
        format == CCV_NNC_QX_8I_ROWWISE_IQ2_S ||
        format == CCV_NNC_QX_8I_ROWWISE_IQ2_XS ||
        format == CCV_NNC_QX_8I_ROWWISE_IQ3_S ||
        format == CCV_NNC_QX_8I_ROWWISE_IQ3_XXS) {
      if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_XXS) {
        append_iq2xxs_scaled_grid(shader);
        append_compact_grid(shader, "iq2xxs_ksigns", ccv_nnc_8i_rowwise_packed_iq2xxs_ksigns, 128, [](const uint8_t value) { return (uint32_t)value; });
      } else if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_S)
        append_compact_grid(shader, "iq2s_grid", ccv_nnc_8i_rowwise_packed_iq2s_grid, 1024, compact_iq2_grid_entry);
      else if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_XS)
        append_compact_grid(shader, "iq2xs_grid", ccv_nnc_8i_rowwise_packed_iq2xs_grid, 512, compact_iq2_grid_entry);
      else if (format == CCV_NNC_QX_8I_ROWWISE_IQ3_S)
        append_compact_grid(shader, "iq3s_grid", ccv_nnc_8i_rowwise_packed_iq3s_grid, 512, [](const uint32_t value) { return value; });
      else if (format == CCV_NNC_QX_8I_ROWWISE_IQ3_XXS)
        append_compact_grid(shader, "iq3xxs_grid", ccv_nnc_8i_rowwise_packed_iq3xxs_grid, 256, byte_iq3xxs_grid_entry);
      shader += R"(
#include <metal_stdlib>
using namespace metal;
)";
      if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_S) {
        shader += R"(
inline ulong iq2s_payload(device const uchar* data, const ulong group_index)
{
  const ulong bit_offset = (ulong)group_index * 42ul;
  const ulong byte_offset = bit_offset >> 3;
  const uint shift = (uint)(bit_offset & 7ul);
  const ulong value =
    (ulong)data[byte_offset] |
    ((ulong)data[byte_offset + 1] << 8) |
    ((ulong)data[byte_offset + 2] << 16) |
    ((ulong)data[byte_offset + 3] << 24) |
    ((ulong)data[byte_offset + 4] << 32) |
    ((ulong)data[byte_offset + 5] << 40);
  return value >> shift;
}
)";
      } else if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_XS) {
        shader += R"(
inline uint iq2xs_payload(device const uchar* data, const ulong group_index)
{
  const ulong bit_offset = (ulong)group_index * 21ul;
  const ulong byte_offset = bit_offset >> 3;
  const uint shift = (uint)(bit_offset & 7ul);
  const uint value =
    (uint)data[byte_offset] |
    ((uint)data[byte_offset + 1] << 8) |
    ((uint)data[byte_offset + 2] << 16) |
    ((uint)data[byte_offset + 3] << 24);
  return value >> shift;
}
)";
      } else if (format == CCV_NNC_QX_8I_ROWWISE_IQ3_XXS) {
        shader += R"(
inline uint iq3xxs_payload(device const uchar* data, const ulong group_index)
{
  const ulong bit_offset = (ulong)group_index * 28ul;
  const ulong byte_offset = bit_offset >> 3;
  const uint shift = (uint)(bit_offset & 7ul);
  const uint value =
    (uint)data[byte_offset] |
    ((uint)data[byte_offset + 1] << 8) |
    ((uint)data[byte_offset + 2] << 16) |
    ((uint)data[byte_offset + 3] << 24);
  return value >> shift;
}
)";
      }
      if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_XXS) {
        shader += R"(
inline float4 signed_iq2xxs_values(const uint packed, const uint signs, const uint sign_lane)
{
  const float4 mag = float4(
    (float)(packed & 255u),
    (float)((packed >> 8) & 255u),
    (float)((packed >> 16) & 255u),
    (float)((packed >> 24) & 255u));
  const uint sign_bits = signs >> sign_lane;
  return select(mag, -mag, bool4(
    (sign_bits & 1u) != 0u,
    (sign_bits & 2u) != 0u,
    (sign_bits & 4u) != 0u,
    (sign_bits & 8u) != 0u));
}
)";
      }
      if (format == CCV_NNC_QX_8I_ROWWISE_IQ2_S || format == CCV_NNC_QX_8I_ROWWISE_IQ2_XS) {
        shader += R"(
inline float4 signed_iq2_values(constant uint* grid, const uint index, const uint code_lane, const uint signs, const uint sign_lane, const float scale)
{
  const uint packed = grid[index];
  const float4 mag = min(float4(
    (float)((((packed >> ((code_lane + 0u) * 2u)) & 3u) << 1u) + 1u),
    (float)((((packed >> ((code_lane + 1u) * 2u)) & 3u) << 1u) + 1u),
    (float)((((packed >> ((code_lane + 2u) * 2u)) & 3u) << 1u) + 1u),
    (float)((((packed >> ((code_lane + 3u) * 2u)) & 3u) << 1u) + 1u)) * scale, float4(127.0f));
  return float4(
    (signs & (1u << (sign_lane + 0u))) ? -mag.x : mag.x,
    (signs & (1u << (sign_lane + 1u))) ? -mag.y : mag.y,
    (signs & (1u << (sign_lane + 2u))) ? -mag.z : mag.z,
    (signs & (1u << (sign_lane + 3u))) ? -mag.w : mag.w);
}
)";
      }
      if (format == CCV_NNC_QX_8I_ROWWISE_IQ3_S) {
        shader += R"(
inline float4 signed_iq3s_values(const uint index, const uint signs, const uint sign_lane, const float scale)
{
  constant uchar* values = (constant uchar*)(iq3s_grid + index);
  const float4 mag = min(float4(
    (float)values[0],
    (float)values[1],
    (float)values[2],
    (float)values[3]) * scale, float4(127.0f));
  return float4(
    (signs & (1u << (sign_lane + 0u))) ? -mag.x : mag.x,
    (signs & (1u << (sign_lane + 1u))) ? -mag.y : mag.y,
    (signs & (1u << (sign_lane + 2u))) ? -mag.z : mag.z,
    (signs & (1u << (sign_lane + 3u))) ? -mag.w : mag.w);
}
)";
      }
      if (format == CCV_NNC_QX_8I_ROWWISE_IQ3_XXS) {
        shader += R"(
inline float4 signed_iq3xxs_values(const uint index, const uint signs, const uint sign_lane, const float scale)
{
  constant uchar* values = (constant uchar*)(iq3xxs_grid + index);
  const float4 mag = min(float4(
    (float)values[0],
    (float)values[1],
    (float)values[2],
    (float)values[3]) * scale, float4(127.0f));
  return float4(
    (signs & (1u << (sign_lane + 0u))) ? -mag.x : mag.x,
    (signs & (1u << (sign_lane + 1u))) ? -mag.y : mag.y,
    (signs & (1u << (sign_lane + 2u))) ? -mag.z : mag.z,
    (signs & (1u << (sign_lane + 3u))) ? -mag.w : mag.w);
}
)";
      }
      if (mrows == 2) {
        switch (format) {
          case CCV_NNC_QX_8I_ROWWISE_IQ2_XXS:
            shader += R"(
inline float2 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, const uint yv_base)
{
  device const uchar* p = source + group_index * 8ul;
  const uint sign_codes = (uint)p[4] | ((uint)p[5] << 8) | ((uint)p[6] << 16) | (((uint)p[7] & 15u) << 24);
  const uint scale_base = ((uint)p[7] >> 4) << 9;
  const uint signs0 = iq2xxs_ksigns[sign_codes & 127u];
  const uint signs1 = iq2xxs_ksigns[(sign_codes >> 7) & 127u];
  const uint signs2 = iq2xxs_ksigns[(sign_codes >> 14) & 127u];
  const uint signs3 = iq2xxs_ksigns[(sign_codes >> 21) & 127u];
  const uint grid0 = scale_base + ((uint)p[0] << 1);
  const uint grid1 = scale_base + ((uint)p[1] << 1);
  const uint grid2 = scale_base + ((uint)p[2] << 1);
  const uint grid3 = scale_base + ((uint)p[3] << 1);
  const float4 v0 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid0], signs0, 0);
  const float4 v1 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid0 + 1], signs0, 4);
  const float4 v2 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid1], signs1, 0);
  const float4 v3 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid1 + 1], signs1, 4);
  const float4 v4 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid2], signs2, 0);
  const float4 v5 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid2 + 1], signs2, 4);
  const float4 v6 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid3], signs3, 0);
  const float4 v7 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid3 + 1], signs3, 4);
  return float2(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])) + dot(v2, float4(y0[yv_base + 2])) + dot(v3, float4(y0[yv_base + 3])) + dot(v4, float4(y0[yv_base + 4])) + dot(v5, float4(y0[yv_base + 5])) + dot(v6, float4(y0[yv_base + 6])) + dot(v7, float4(y0[yv_base + 7])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])) + dot(v2, float4(y1[yv_base + 2])) + dot(v3, float4(y1[yv_base + 3])) + dot(v4, float4(y1[yv_base + 4])) + dot(v5, float4(y1[yv_base + 5])) + dot(v6, float4(y1[yv_base + 6])) + dot(v7, float4(y1[yv_base + 7])));
}
)";
            break;
          case CCV_NNC_QX_8I_ROWWISE_IQ2_S:
            shader += R"(
inline float2 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, const uint yv_base)
{
  const ulong payload = iq2s_payload(source, group_index);
  const uint grid0 = (uint)(payload & 1023u);
  const uint grid1 = (uint)((payload >> 10) & 1023u);
  const uint signs = (uint)((payload >> 20) & 65535u);
  const float scale = (float)(((payload >> 36) & 63u) + 1u);
  const float4 v0 = signed_iq2_values(iq2s_grid, grid0, 0, signs, 0, scale);
  const float4 v1 = signed_iq2_values(iq2s_grid, grid0, 4, signs, 4, scale);
  const float4 v2 = signed_iq2_values(iq2s_grid, grid1, 0, signs, 8, scale);
  const float4 v3 = signed_iq2_values(iq2s_grid, grid1, 4, signs, 12, scale);
  return float2(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])) + dot(v2, float4(y0[yv_base + 2])) + dot(v3, float4(y0[yv_base + 3])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])) + dot(v2, float4(y1[yv_base + 2])) + dot(v3, float4(y1[yv_base + 3])));
}
)";
            break;
          case CCV_NNC_QX_8I_ROWWISE_IQ2_XS:
            shader += R"(
constant int q2_xs_scales[16] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32};

inline float2 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, const uint yv_base)
{
  const uint payload = iq2xs_payload(source, group_index);
  const uint grid0 = payload & 511u;
  const uint signs = (payload >> 9) & 255u;
  const float scale = (float)q2_xs_scales[(payload >> 17) & 15u];
  const float4 v0 = signed_iq2_values(iq2xs_grid, grid0, 0, signs, 0, scale);
  const float4 v1 = signed_iq2_values(iq2xs_grid, grid0, 4, signs, 4, scale);
  return float2(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])));
}
)";
            break;
          case CCV_NNC_QX_8I_ROWWISE_IQ3_S:
            shader += R"(
inline float2 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, const uint yv_base)
{
  device const uchar* p = source + group_index * 7ul;
  const uint grid0 = (uint)p[0] | (((uint)p[1] & 1u) << 8);
  const uint grid1 = ((uint)p[1] >> 1) | (((uint)p[2] & 3u) << 7);
  const uint grid2 = ((uint)p[2] >> 2) | (((uint)p[3] & 7u) << 6);
  const uint grid3 = ((uint)p[3] >> 3) | (((uint)p[4] & 15u) << 5);
  const uint signs = ((uint)p[4] >> 4) | ((uint)p[5] << 4) | (((uint)p[6] & 15u) << 12);
  const float scale = (float)((p[6] >> 4) + 1u);
  const float4 v0 = signed_iq3s_values(grid0, signs, 0, scale);
  const float4 v1 = signed_iq3s_values(grid1, signs, 4, scale);
  const float4 v2 = signed_iq3s_values(grid2, signs, 8, scale);
  const float4 v3 = signed_iq3s_values(grid3, signs, 12, scale);
  return float2(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])) + dot(v2, float4(y0[yv_base + 2])) + dot(v3, float4(y0[yv_base + 3])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])) + dot(v2, float4(y1[yv_base + 2])) + dot(v3, float4(y1[yv_base + 3])));
}
)";
            break;
          case CCV_NNC_QX_8I_ROWWISE_IQ3_XXS:
            shader += R"(
inline float2 dot_group(device const uchar* source, const ulong group_index, device const real4* y0, device const real4* y1, const uint yv_base)
{
  const uint payload = iq3xxs_payload(source, group_index);
  const uint grid0 = payload & 255u;
  const uint grid1 = (payload >> 8) & 255u;
  const uint signs = (payload >> 16) & 255u;
  const float scale = (float)(((payload >> 24) & 15u) + 1u);
  const float4 v0 = signed_iq3xxs_values(grid0, signs, 0, scale);
  const float4 v1 = signed_iq3xxs_values(grid1, signs, 4, scale);
  return float2(
    dot(v0, float4(y0[yv_base + 0])) + dot(v1, float4(y0[yv_base + 1])),
    dot(v0, float4(y1[yv_base + 0])) + dot(v1, float4(y1[yv_base + 1])));
}
)";
            break;
          default:
            break;
        }
        shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
        if (fusedBias) {
          shader += R"(
  device const real *bias [[buffer(4)]],
)";
        }
        shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint threadgroups_per_route = (nrows + ROWS - 1u) / ROWS;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + ncols);
  threadgroup float partials[4][32];

  float sum00 = 0;
  float sum01 = 0;
  float sum10 = 0;
  float sum11 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
    const uint yv_base = (g * group_size) >> 2;
    const float2 dot0 = dot_group(src0, (ulong)(rb + 0) * groups_per_row + g, y0, y1, yv_base);
    sum00 += dot0.x;
    sum10 += dot0.y;
    if (active1) {
      const float2 dot1 = dot_group(src0, (ulong)(rb + 1) * groups_per_row + g, y0, y1, yv_base);
      sum01 += dot1.x;
      sum11 += dot1.y;
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
    partials[2][tiisg] = 0;
    partials[3][tiisg] = 0;
  }
  const float lane_sum00 = simd_sum(sum00);
  const float lane_sum01 = simd_sum(sum01);
  const float lane_sum10 = simd_sum(sum10);
  const float lane_sum11 = simd_sum(sum11);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum00;
    partials[1][sgitg] = lane_sum01;
    partials[2][sgitg] = lane_sum10;
    partials[3][sgitg] = lane_sum11;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum00 = simd_sum(partials[0][tiisg]);
    const float all_sum01 = simd_sum(partials[1][tiisg]);
    const float all_sum10 = simd_sum(partials[2][tiisg]);
    const float all_sum11 = simd_sum(partials[3][tiisg]);
    if (tiisg == 0) {
      const float scale = (float)scales[rb + 0];
      float value0 = all_sum00 * scale;
      float value1 = all_sum10 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value0;
      dst[nrows + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value0;
      dst[nrows + rb + 1] = (real)value1;
    }
  }
}
)";
      } else {
        switch (format) {
          case CCV_NNC_QX_8I_ROWWISE_IQ2_XXS:
            shader += R"(
inline float dot_group(device const uchar* source, const ulong group_index, device const real4* y4, const uint yv_base)
{
  device const uchar* p = source + group_index * 8ul;
  const uint sign_codes = (uint)p[4] | ((uint)p[5] << 8) | ((uint)p[6] << 16) | (((uint)p[7] & 15u) << 24);
  const uint scale_base = ((uint)p[7] >> 4) << 9;
  const uint signs0 = iq2xxs_ksigns[sign_codes & 127u];
  const uint signs1 = iq2xxs_ksigns[(sign_codes >> 7) & 127u];
  const uint signs2 = iq2xxs_ksigns[(sign_codes >> 14) & 127u];
  const uint signs3 = iq2xxs_ksigns[(sign_codes >> 21) & 127u];
  const uint grid0 = scale_base + ((uint)p[0] << 1);
  const uint grid1 = scale_base + ((uint)p[1] << 1);
  const uint grid2 = scale_base + ((uint)p[2] << 1);
  const uint grid3 = scale_base + ((uint)p[3] << 1);
  const float4 v0 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid0], signs0, 0);
  const float4 v1 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid0 + 1], signs0, 4);
  const float4 v2 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid1], signs1, 0);
  const float4 v3 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid1 + 1], signs1, 4);
  const float4 v4 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid2], signs2, 0);
  const float4 v5 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid2 + 1], signs2, 4);
  const float4 v6 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid3], signs3, 0);
  const float4 v7 = signed_iq2xxs_values(iq2xxs_scaled_grid[grid3 + 1], signs3, 4);
  return dot(v0, float4(y4[yv_base + 0])) + dot(v1, float4(y4[yv_base + 1])) + dot(v2, float4(y4[yv_base + 2])) + dot(v3, float4(y4[yv_base + 3])) + dot(v4, float4(y4[yv_base + 4])) + dot(v5, float4(y4[yv_base + 5])) + dot(v6, float4(y4[yv_base + 6])) + dot(v7, float4(y4[yv_base + 7]));
}
)";
            break;
          case CCV_NNC_QX_8I_ROWWISE_IQ2_S:
            shader += R"(
inline float dot_group(device const uchar* source, const ulong group_index, device const real4* y4, const uint yv_base)
{
  const ulong payload = iq2s_payload(source, group_index);
  const uint grid0 = (uint)(payload & 1023u);
  const uint grid1 = (uint)((payload >> 10) & 1023u);
  const uint signs = (uint)((payload >> 20) & 65535u);
  const float scale = (float)(((payload >> 36) & 63u) + 1u);
  const float4 v0 = signed_iq2_values(iq2s_grid, grid0, 0, signs, 0, scale);
  const float4 v1 = signed_iq2_values(iq2s_grid, grid0, 4, signs, 4, scale);
  const float4 v2 = signed_iq2_values(iq2s_grid, grid1, 0, signs, 8, scale);
  const float4 v3 = signed_iq2_values(iq2s_grid, grid1, 4, signs, 12, scale);
  return dot(v0, float4(y4[yv_base + 0])) + dot(v1, float4(y4[yv_base + 1])) + dot(v2, float4(y4[yv_base + 2])) + dot(v3, float4(y4[yv_base + 3]));
}
)";
            break;
          case CCV_NNC_QX_8I_ROWWISE_IQ2_XS:
            shader += R"(
constant int q2_xs_scales[16] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32};

inline float dot_group(device const uchar* source, const ulong group_index, device const real4* y4, const uint yv_base)
{
  const uint payload = iq2xs_payload(source, group_index);
  const uint grid0 = payload & 511u;
  const uint signs = (payload >> 9) & 255u;
  const float scale = (float)q2_xs_scales[(payload >> 17) & 15u];
  const float4 v0 = signed_iq2_values(iq2xs_grid, grid0, 0, signs, 0, scale);
  const float4 v1 = signed_iq2_values(iq2xs_grid, grid0, 4, signs, 4, scale);
  return dot(v0, float4(y4[yv_base + 0])) + dot(v1, float4(y4[yv_base + 1]));
}
)";
            break;
          case CCV_NNC_QX_8I_ROWWISE_IQ3_S:
            shader += R"(
inline float dot_group(device const uchar* source, const ulong group_index, device const real4* y4, const uint yv_base)
{
  device const uchar* p = source + group_index * 7ul;
  const uint grid0 = (uint)p[0] | (((uint)p[1] & 1u) << 8);
  const uint grid1 = ((uint)p[1] >> 1) | (((uint)p[2] & 3u) << 7);
  const uint grid2 = ((uint)p[2] >> 2) | (((uint)p[3] & 7u) << 6);
  const uint grid3 = ((uint)p[3] >> 3) | (((uint)p[4] & 15u) << 5);
  const uint signs = ((uint)p[4] >> 4) | ((uint)p[5] << 4) | (((uint)p[6] & 15u) << 12);
  const float scale = (float)((p[6] >> 4) + 1u);
  const float4 v0 = signed_iq3s_values(grid0, signs, 0, scale);
  const float4 v1 = signed_iq3s_values(grid1, signs, 4, scale);
  const float4 v2 = signed_iq3s_values(grid2, signs, 8, scale);
  const float4 v3 = signed_iq3s_values(grid3, signs, 12, scale);
  return dot(v0, float4(y4[yv_base + 0])) + dot(v1, float4(y4[yv_base + 1])) + dot(v2, float4(y4[yv_base + 2])) + dot(v3, float4(y4[yv_base + 3]));
}
)";
            break;
          case CCV_NNC_QX_8I_ROWWISE_IQ3_XXS:
            shader += R"(
inline float dot_group(device const uchar* source, const ulong group_index, device const real4* y4, const uint yv_base)
{
  const uint payload = iq3xxs_payload(source, group_index);
  const uint grid0 = payload & 255u;
  const uint grid1 = (payload >> 8) & 255u;
  const uint signs = (payload >> 16) & 255u;
  const float scale = (float)(((payload >> 24) & 15u) + 1u);
  const float4 v0 = signed_iq3xxs_values(grid0, signs, 0, scale);
  const float4 v1 = signed_iq3xxs_values(grid1, signs, 4, scale);
  return dot(v0, float4(y4[yv_base + 0])) + dot(v1, float4(y4[yv_base + 1]));
}
)";
            break;
          default:
            break;
        }
        shader += R"(
kernel void segmented_int8_gemv(
  device const uchar *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
        if (fusedBias) {
          shader += R"(
  device const real *bias [[buffer(4)]],
)";
        }
        shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rows_per_threadgroup = ROWS * S;
  const uint threadgroups_per_route = (nrows + rows_per_threadgroup - 1u) / rows_per_threadgroup;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = (tgpig * S + sgitg) * ROWS;
  if (rb >= nrows)
    return;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;

  float sum0 = 0;
  float sum1 = 0;
  for (uint g = tiisg; g < groups_per_row; g += 32) {
    const uint yv_base = (g * group_size) >> 2;
    sum0 += dot_group(src0, (ulong)(rb + 0) * groups_per_row + g, y4, yv_base);
    if (active1)
      sum1 += dot_group(src0, (ulong)(rb + 1) * groups_per_row + g, y4, yv_base);
  }

  const float row_sum0 = simd_sum(sum0);
  const float row_sum1 = simd_sum(sum1);
  if (tiisg == 0) {
    float value = row_sum0 * (float)scales[rb + 0];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 0];
)";
        }
        shader += R"(
    dst[rb + 0] = (real)value;
  }
  if (tiisg == 1 && active1) {
    float value = row_sum1 * (float)scales[rb + 1];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 1];
)";
        }
        shader += R"(
    dst[rb + 1] = (real)value;
  }
}
)";
      }
      return shader;
    }
    CCV_NNC_MFA_PRECONDITION(false);
    return shader;
  }
  if (mrows == 3) {
    shader += R"(
#include <metal_stdlib>
using namespace metal;

kernel void segmented_int8_gemv(
  device const char *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
    if (fusedBias) {
      shader += R"(
  device const real *bias [[buffer(4)]],
)";
    }
    shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
    shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
    shader += R"(;
  constexpr uint S = )";
    shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
    shader += R"(;
  const uint threadgroups_per_route = (nrows + ROWS - 1u) / ROWS;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + ncols);
  device const real4* y2 = (device const real4*)(src1 + ncols * 2);
  threadgroup float partials[6][32];
  device const char4* x0 = (device const char4*)((device const char*)src0 + (ulong)(rb + 0) * ncols);
  device const char4* x1 = (device const char4*)((device const char*)src0 + (ulong)(rb + 1) * ncols);

  float sum00 = 0;
  float sum01 = 0;
  float sum10 = 0;
  float sum11 = 0;
  float sum20 = 0;
  float sum21 = 0;
  const uint nvecs = ncols / 4;
  const uint stride = S * 64;
  uint i = sgitg * 64 + tiisg * 2;
  for (; i + 1 < nvecs; i += stride) {
    const float4 y0v0 = float4(y0[i]);
    const float4 y0v1 = float4(y0[i + 1]);
    const float4 y1v0 = float4(y1[i]);
    const float4 y1v1 = float4(y1[i + 1]);
    const float4 y2v0 = float4(y2[i]);
    const float4 y2v1 = float4(y2[i + 1]);
    const char4 q0 = x0[i];
    const char4 q0b = x0[i + 1];
    sum00 += dot(float4(q0), y0v0);
    sum00 += dot(float4(q0b), y0v1);
    sum10 += dot(float4(q0), y1v0);
    sum10 += dot(float4(q0b), y1v1);
    sum20 += dot(float4(q0), y2v0);
    sum20 += dot(float4(q0b), y2v1);
    if (active1) {
      const char4 q1 = x1[i];
      const char4 q1b = x1[i + 1];
      sum01 += dot(float4(q1), y0v0);
      sum01 += dot(float4(q1b), y0v1);
      sum11 += dot(float4(q1), y1v0);
      sum11 += dot(float4(q1b), y1v1);
      sum21 += dot(float4(q1), y2v0);
      sum21 += dot(float4(q1b), y2v1);
    }
  }
  if (i < nvecs) {
    const float4 y0v = float4(y0[i]);
    const float4 y1v = float4(y1[i]);
    const float4 y2v = float4(y2[i]);
    const char4 q0 = x0[i];
    sum00 += dot(float4(q0), y0v);
    sum10 += dot(float4(q0), y1v);
    sum20 += dot(float4(q0), y2v);
    if (active1) {
      const char4 q1 = x1[i];
      sum01 += dot(float4(q1), y0v);
      sum11 += dot(float4(q1), y1v);
      sum21 += dot(float4(q1), y2v);
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
    partials[2][tiisg] = 0;
    partials[3][tiisg] = 0;
    partials[4][tiisg] = 0;
    partials[5][tiisg] = 0;
  }
  const float lane_sum00 = simd_sum(sum00);
  const float lane_sum01 = simd_sum(sum01);
  const float lane_sum10 = simd_sum(sum10);
  const float lane_sum11 = simd_sum(sum11);
  const float lane_sum20 = simd_sum(sum20);
  const float lane_sum21 = simd_sum(sum21);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum00;
    partials[1][sgitg] = lane_sum01;
    partials[2][sgitg] = lane_sum10;
    partials[3][sgitg] = lane_sum11;
    partials[4][sgitg] = lane_sum20;
    partials[5][sgitg] = lane_sum21;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum00 = simd_sum(partials[0][tiisg]);
    const float all_sum01 = simd_sum(partials[1][tiisg]);
    const float all_sum10 = simd_sum(partials[2][tiisg]);
    const float all_sum11 = simd_sum(partials[3][tiisg]);
    const float all_sum20 = simd_sum(partials[4][tiisg]);
    const float all_sum21 = simd_sum(partials[5][tiisg]);
    if (tiisg == 0) {
      const float scale = (float)scales[rb + 0];
      float value0 = all_sum00 * scale;
      float value1 = all_sum10 * scale;
      float value2 = all_sum20 * scale;
)";
    if (fusedBias) {
      shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 0];
      value0 += biasv;
      value1 += biasv;
      value2 += biasv;
)";
    }
    shader += R"(
      dst[rb + 0] = (real)value0;
      dst[nrows + rb + 0] = (real)value1;
      dst[nrows * 2 + rb + 0] = (real)value2;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
      float value2 = all_sum21 * scale;
)";
    if (fusedBias) {
      shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 1];
      value0 += biasv;
      value1 += biasv;
      value2 += biasv;
)";
    }
    shader += R"(
      dst[rb + 1] = (real)value0;
      dst[nrows + rb + 1] = (real)value1;
      dst[nrows * 2 + rb + 1] = (real)value2;
    }
  }
}
  )";
  } else if (mrows == 2) {
    shader += R"(
#include <metal_stdlib>
using namespace metal;

kernel void segmented_int8_gemv(
  device const char *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
    if (fusedBias) {
      shader += R"(
  device const real *bias [[buffer(4)]],
)";
    }
    shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
    shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
    shader += R"(;
  constexpr uint S = )";
    shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
    shader += R"(;
  const uint threadgroups_per_route = (nrows + ROWS - 1u) / ROWS;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + ncols);
  threadgroup float partials[4][32];
  device const char4* x0 = (device const char4*)((device const char*)src0 + (ulong)(rb + 0) * ncols);
  device const char4* x1 = (device const char4*)((device const char*)src0 + (ulong)(rb + 1) * ncols);

  float sum00 = 0;
  float sum01 = 0;
  float sum10 = 0;
  float sum11 = 0;
  const uint nvecs = ncols / 4;
  const uint stride = S * 64;
  uint i = sgitg * 64 + tiisg * 2;
  for (; i + 1 < nvecs; i += stride) {
    const float4 y0v0 = float4(y0[i]);
    const float4 y0v1 = float4(y0[i + 1]);
    const float4 y1v0 = float4(y1[i]);
    const float4 y1v1 = float4(y1[i + 1]);
    const char4 q0 = x0[i];
    const char4 q0b = x0[i + 1];
    sum00 += dot(float4(q0), y0v0);
    sum00 += dot(float4(q0b), y0v1);
    sum10 += dot(float4(q0), y1v0);
    sum10 += dot(float4(q0b), y1v1);
    if (active1) {
      const char4 q1 = x1[i];
      const char4 q1b = x1[i + 1];
      sum01 += dot(float4(q1), y0v0);
      sum01 += dot(float4(q1b), y0v1);
      sum11 += dot(float4(q1), y1v0);
      sum11 += dot(float4(q1b), y1v1);
    }
  }
  if (i < nvecs) {
    const float4 y0v = float4(y0[i]);
    const float4 y1v = float4(y1[i]);
    const char4 q0 = x0[i];
    sum00 += dot(float4(q0), y0v);
    sum10 += dot(float4(q0), y1v);
    if (active1) {
      const char4 q1 = x1[i];
      sum01 += dot(float4(q1), y0v);
      sum11 += dot(float4(q1), y1v);
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
    partials[2][tiisg] = 0;
    partials[3][tiisg] = 0;
  }
  const float lane_sum00 = simd_sum(sum00);
  const float lane_sum01 = simd_sum(sum01);
  const float lane_sum10 = simd_sum(sum10);
  const float lane_sum11 = simd_sum(sum11);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum00;
    partials[1][sgitg] = lane_sum01;
    partials[2][sgitg] = lane_sum10;
    partials[3][sgitg] = lane_sum11;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum00 = simd_sum(partials[0][tiisg]);
    const float all_sum01 = simd_sum(partials[1][tiisg]);
    const float all_sum10 = simd_sum(partials[2][tiisg]);
    const float all_sum11 = simd_sum(partials[3][tiisg]);
    if (tiisg == 0) {
      const float scale = (float)scales[rb + 0];
      float value0 = all_sum00 * scale;
      float value1 = all_sum10 * scale;
)";
    if (fusedBias) {
      shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
    }
    shader += R"(
      dst[rb + 0] = (real)value0;
      dst[nrows + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
    if (fusedBias) {
      shader += R"(
      const float biasv = (float)bias[(ulong)expert * nrows + rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
    }
    shader += R"(
      dst[rb + 1] = (real)value0;
      dst[nrows + rb + 1] = (real)value1;
    }
  }
}
  )";
  } else {
    shader += R"(
#include <metal_stdlib>
using namespace metal;

kernel void segmented_int8_gemv(
  device const char *src0 [[buffer(0)]],
  device const real *src1 [[buffer(1)]],
  device real *dst [[buffer(2)]],
  device const real *scales [[buffer(3)]],
)";
  if (fusedBias) {
    shader += R"(
  device const real *bias [[buffer(4)]],
)";
  }
  shader += R"(
  device const int *indices [[buffer(5)]],
  device const int *counts [[buffer(6)]],
  uint tgpig_position [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kSegmentedInt8GemvRowsPerSIMDGroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(kSegmentedInt8GemvSIMDGroupsPerThreadgroup);
  shader += R"(;
  const uint rows_per_threadgroup = ROWS * S;
  const uint threadgroups_per_route = (nrows + rows_per_threadgroup - 1u) / rows_per_threadgroup;
  const uint route = tgpig_position / threadgroups_per_route;
  threadgroup int route_expert;
  if (sgitg == 0 && tiisg == 0) {
    route_expert = -1;
    uint row_offset = 0;
    for (uint bin = 0; bin < bin_count; bin++) {
      const int count = counts[bin];
      if (count <= 0)
        continue;
      const uint next_row_offset = row_offset + (uint)count;
      if (route < next_row_offset) {
        route_expert = indices[bin];
        break;
      }
      row_offset = next_row_offset;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int expert = route_expert;
  if (expert < 0 || expert >= (int)expert_count)
    return;

  src0 += (ulong)expert * weight_expert_stride;
  src1 += broadcast_input ? 0 : (ulong)route * ncols;
  dst += (ulong)route * nrows;
  scales += (ulong)expert * nrows;
  const uint tgpig = tgpig_position - route * threadgroups_per_route;
  const uint rb = (tgpig * S + sgitg) * ROWS;
  if (rb >= nrows)
    return;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;
  device const char4* x0 = (device const char4*)((device const char*)src0 + (ulong)(rb + 0) * ncols);
  device const char4* x1 = (device const char4*)((device const char*)src0 + (ulong)(rb + 1) * ncols);

  float sum0 = 0;
  float sum1 = 0;
  const uint nvecs = ncols / 4;
  const uint stride = 64;
  uint i = tiisg * 2;
  for (; i + 1 < nvecs; i += stride) {
    const float4 yv0 = float4(y4[i]);
    const float4 yv1 = float4(y4[i + 1]);
    const char4 q0 = x0[i];
    const char4 q0b = x0[i + 1];
    sum0 += dot(float4(q0), yv0);
    sum0 += dot(float4(q0b), yv1);
    if (active1) {
      const char4 q1 = x1[i];
      const char4 q1b = x1[i + 1];
      sum1 += dot(float4(q1), yv0);
      sum1 += dot(float4(q1b), yv1);
    }
  }
  if (i < nvecs) {
    const float4 yv = float4(y4[i]);
    const char4 q0 = x0[i];
    sum0 += dot(float4(q0), yv);
    if (active1) {
      const char4 q1 = x1[i];
      sum1 += dot(float4(q1), yv);
    }
  }

  const float row_sum0 = simd_sum(sum0);
  const float row_sum1 = simd_sum(sum1);
  if (tiisg == 0) {
    float value = row_sum0 * (float)scales[rb + 0];
)";
  if (fusedBias) {
    shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 0];
)";
  }
  shader += R"(
    dst[rb + 0] = (real)value;
  }
  if (tiisg == 1 && active1) {
    float value = row_sum1 * (float)scales[rb + 1];
)";
  if (fusedBias) {
    shader += R"(
      value += (float)bias[(ulong)expert * nrows + rb + 1];
)";
  }
  shader += R"(
    dst[rb + 1] = (real)value;
  }
}
)";
  }
  return shader;
}

std::string SegmentedInt8GemvKernel::createConstants() const noexcept {
  std::string defines = "";
  if (memoryPrecision == GEMMOperandPrecision::FP32) {
    defines += std::string("typedef float real;");
    defines += "\n";
    defines += std::string("typedef float4 real4;");
    defines += "\n";
  } else if (memoryPrecision == GEMMOperandPrecision::BF16) {
    defines += std::string("typedef bfloat real;");
    defines += "\n";
    defines += std::string("typedef bfloat4 real4;");
    defines += "\n";
  } else {
    defines += std::string("typedef half real;");
    defines += "\n";
    defines += std::string("typedef half4 real4;");
    defines += "\n";
  }
  defines += "constant uint ncols [[function_constant(0)]];";
  defines += "\n";
  defines += "constant uint nrows [[function_constant(1)]];";
  defines += "\n";
  if (format != 0) {
    defines += "constant uint group_size [[function_constant(3)]];";
    defines += "\n";
    defines += "constant uint groups_per_row [[function_constant(4)]];";
    defines += "\n";
  }
  defines += "constant uint expert_count [[function_constant(5)]];";
  defines += "\n";
  defines += "constant uint bin_count [[function_constant(6)]];";
  defines += "\n";
  defines += "constant ulong weight_expert_stride [[function_constant(7)]];";
  defines += "\n";
  defines += "constant uint broadcast_input [[function_constant(8)]];";
  defines += "\n";
  return defines;
}
