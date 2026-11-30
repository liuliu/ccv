#include "Int8GemvKernel.hpp"
#include "TMCQDecodeSource.hpp"
#include "../ccv_nnc_mfa.hpp"

#include "../../ccv_nnc_8i_rowwise_packed_grids.inc"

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
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kInt8GemvRowsPerThreadgroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
  shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + vector_row_stride);
  device const real4* y2 = (device const real4*)(src1 + vector_row_stride * 2);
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
      const float biasv = (float)bias[rb + 0];
      value0 += biasv;
      value1 += biasv;
      value2 += biasv;
)";
  }
  shader += R"(
      dst[rb + 0] = (real)value0;
      dst[output_row_stride + rb + 0] = (real)value1;
      dst[output_row_stride * 2 + rb + 0] = (real)value2;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
      float value2 = all_sum21 * scale;
)";
  if (fusedBias) {
    shader += R"(
      const float biasv = (float)bias[rb + 1];
      value0 += biasv;
      value1 += biasv;
      value2 += biasv;
)";
  }
  shader += R"(
      dst[rb + 1] = (real)value0;
      dst[output_row_stride + rb + 1] = (real)value1;
      dst[output_row_stride * 2 + rb + 1] = (real)value2;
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

kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kInt8GemvRowsPerThreadgroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
  shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + vector_row_stride);
  device const real4* y2 = (device const real4*)(src1 + vector_row_stride * 2);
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
      const float biasv = (float)bias[rb + 0];
      value0 += biasv;
      value1 += biasv;
      value2 += biasv;
)";
  }
  shader += R"(
      dst[rb + 0] = (real)value0;
      dst[output_row_stride + rb + 0] = (real)value1;
      dst[output_row_stride * 2 + rb + 0] = (real)value2;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
      float value2 = all_sum21 * scale;
)";
  if (fusedBias) {
    shader += R"(
      const float biasv = (float)bias[rb + 1];
      value0 += biasv;
      value1 += biasv;
      value2 += biasv;
)";
  }
  shader += R"(
      dst[rb + 1] = (real)value0;
      dst[output_row_stride + rb + 1] = (real)value1;
      dst[output_row_stride * 2 + rb + 1] = (real)value2;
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

kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kInt8GemvRowsPerThreadgroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
  shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + vector_row_stride);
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
      const float biasv = (float)bias[rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
  }
  shader += R"(
      dst[rb + 0] = (real)value0;
      dst[output_row_stride + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
  if (fusedBias) {
    shader += R"(
      const float biasv = (float)bias[rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
  }
  shader += R"(
      dst[rb + 1] = (real)value0;
      dst[output_row_stride + rb + 1] = (real)value1;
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

kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kInt8GemvRowsPerThreadgroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
  shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;
  threadgroup float partials[ROWS][32];

  float sum0 = 0;
  float sum1 = 0;
  const uint group_stride = S * 32;
  if ((groups_per_row & 1u) == 0u) {
    const uint pairs_per_row = groups_per_row >> 1;
    for (uint g = sgitg * 32 + tiisg; g < pairs_per_row; g += group_stride) {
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
    for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
      const uint yv_base = g * 2;
      const float4 y0 = float4(y4[yv_base + 0]);
      const float4 y1 = float4(y4[yv_base + 1]);
      sum0 += q6_dot_payload(q6_payload(src0, (ulong)(rb + 0) * groups_per_row + g), y0, y1);
      if (active1)
        sum1 += q6_dot_payload(q6_payload(src0, (ulong)(rb + 1) * groups_per_row + g), y0, y1);
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
  }
  const float lane_sum0 = simd_sum(sum0);
  const float lane_sum1 = simd_sum(sum1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum0;
    partials[1][sgitg] = lane_sum1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum0 = simd_sum(partials[0][tiisg]);
    const float all_sum1 = simd_sum(partials[1][tiisg]);
    if (tiisg == 0) {
      float value = all_sum0 * (float)scales[rb + 0];
)";
  if (fusedBias) {
    shader += R"(
      value += (float)bias[rb + 0];
)";
  }
  shader += R"(
      dst[rb + 0] = (real)value;
    }
    if (tiisg == 1 && active1) {
      float value = all_sum1 * (float)scales[rb + 1];
)";
  if (fusedBias) {
    shader += R"(
      value += (float)bias[rb + 1];
)";
  }
  shader += R"(
      dst[rb + 1] = (real)value;
    }
  }
}
)";
}

// IQ1_S / IQ1_M helpers. Like the IQ2 helpers, every packed-format kernel keeps
// its own copy of what it uses. The next time these need a change, factor the
// IQ1 and IQ2 logic out into shared code instead of editing each copy.
// iq1_unit_dot(unit, y0, ..., y7): the dot of a unit's 32 int8 values with 32
// activations, for one IQ1_S group or two IQ1_M groups.
// With `values`, also iq1_unit_values(unit, w) for reuse across activation rows.
static std::string create_iq1_dot_source(const uint32_t format, const bool values)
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
  if (values)
    shader += R"(
// A unit's 32 int8 values as floats, for kernels that reuse them across
// several activation rows.
inline void iq1_unit_values(const iq1_unit unit, thread float4* w)
{
  #pragma clang loop unroll(full)
  for (uint sg = 0; sg < 4; ++sg) {
    const uint4 lanes = iq1_grid_levels[(unit.index[sg] << 1) | ((unit.shifts >> sg) & 1u)];
    const float m = (float)unit.m[sg >> 1];
    w[sg * 2] = clamp(float4(as_type<half4>(lanes.xy)) * m, -127.0f, 127.0f);
    w[sg * 2 + 1] = clamp(float4(as_type<half4>(lanes.zw)) * m, -127.0f, 127.0f);
  }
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

// IQ1 kernels for one to three activation rows. Each lane decodes 32 weights per
// step (one IQ1_S group or two IQ1_M groups) for two weight rows.
static void append_iq1_kernel(std::string& shader, const uint32_t format, const uint32_t mrows, const bool fusedBias)
{
  shader += R"(
#include <metal_stdlib>
using namespace metal;
)";
  const bool iq1s = format == CCV_NNC_QX_8I_ROWWISE_IQ1_S;
  // IQ1_M expands each weight row once when several activation rows reuse it.
  shader += create_iq1_dot_source(format, !iq1s && mrows > 1);
  shader += iq1s ? "constant uint unit_bits = 50;\n#define IQ1_UNIT iq1s_unit\n" : "constant uint unit_bits = 56;\n#define IQ1_UNIT iq1m_unit\n";
  shader += R"(
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kInt8GemvRowsPerThreadgroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
  shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  // K is a multiple of 256, so every packed row starts on a byte boundary.
  const uint units_per_row = ncols >> 5;
  const uint row_bytes = units_per_row * unit_bits / 8u;
  device const uchar* row0 = src0 + (ulong)rb * row_bytes;
  device const uchar* row1 = active1 ? row0 + row_bytes : row0;
  threadgroup float partials[)";
  shader += std::to_string(mrows * 2);
  shader += "][32];\n";
  for (uint32_t m = 0; m < mrows; ++m) {
    const std::string i = std::to_string(m);
    shader += "  device const real4* y" + i + " = (device const real4*)(src1 + vector_row_stride * " + i + ");\n";
    shader += "  float sum" + i + "0 = 0;\n  float sum" + i + "1 = 0;\n";
  }
  shader += R"(
  const uint unit_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < units_per_row; g += unit_stride) {
    const uint bit = g * unit_bits;
    const uint yv_base = g * 8u;
)";
  // IQ1_M multipliers saturate often enough that a SIMD group usually takes
  // iq1_unit_dot's correction branch once per activation row. With several
  // activation rows, expanding each weight row once is faster for it; IQ1_S
  // rarely saturates and keeps the direct dot.
  if (mrows == 1 || iq1s) {
    shader += R"(
    const iq1_unit unit0 = IQ1_UNIT(iq1_payload_bytes(row0 + (bit >> 3), bit & 7u));
    const iq1_unit unit1 = IQ1_UNIT(iq1_payload_bytes(row1 + (bit >> 3), bit & 7u));
)";
    for (uint32_t m = 0; m < mrows; ++m) {
      const std::string i = std::to_string(m);
      shader += "    {\n";
      for (uint32_t j = 0; j < 8; ++j)
        shader += "      const float4 v" + std::to_string(j) + " = float4(y" + i + "[yv_base + " + std::to_string(j) + "]);\n";
      shader += R"(      sum)" + i + R"(0 += iq1_unit_dot(unit0, v0, v1, v2, v3, v4, v5, v6, v7);
      if (active1)
        sum)" + i + R"(1 += iq1_unit_dot(unit1, v0, v1, v2, v3, v4, v5, v6, v7);
    }
)";
    }
  } else {
    for (uint32_t r = 0; r < 2; ++r) {
      const std::string row = std::to_string(r);
      shader += r == 0 ? "    {\n" : "    if (active1) {\n";
      shader += "      float4 w[8];\n";
      shader += "      iq1_unit_values(IQ1_UNIT(iq1_payload_bytes(row" + row + " + (bit >> 3), bit & 7u)), w);\n";
      for (uint32_t m = 0; m < mrows; ++m) {
        const std::string i = std::to_string(m);
        shader += "      sum" + i + row + " +=";
        for (uint32_t j = 0; j < 8; ++j)
          shader += std::string(j ? " +" : "") + " dot(w[" + std::to_string(j) + "], float4(y" + i + "[yv_base + " + std::to_string(j) + "]))";
        shader += ";\n";
      }
      shader += "    }\n";
    }
  }
  shader += "  }\n\n  if (sgitg == 0) {\n";
  for (uint32_t i = 0; i < mrows * 2; ++i)
    shader += "    partials[" + std::to_string(i) + "][tiisg] = 0;\n";
  shader += "  }\n";
  for (uint32_t m = 0; m < mrows; ++m)
    for (uint32_t r = 0; r < 2; ++r) {
      const std::string i = std::to_string(m) + std::to_string(r);
      shader += "  const float lane_sum" + i + " = simd_sum(sum" + i + ");\n";
    }
  shader += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if (tiisg == 0) {\n";
  for (uint32_t m = 0; m < mrows; ++m)
    for (uint32_t r = 0; r < 2; ++r)
      shader += "    partials[" + std::to_string(m * 2 + r) + "][sgitg] = lane_sum" + std::to_string(m) + std::to_string(r) + ";\n";
  shader += "  }\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if (sgitg == 0) {\n";
  for (uint32_t m = 0; m < mrows; ++m)
    for (uint32_t r = 0; r < 2; ++r)
      shader += "    const float all_sum" + std::to_string(m) + std::to_string(r) + " = simd_sum(partials[" + std::to_string(m * 2 + r) + "][tiisg]);\n";
  for (uint32_t r = 0; r < 2; ++r) {
    const std::string row = std::to_string(r);
    shader += r == 0 ? "    if (tiisg == 0) {\n" : "    if (tiisg == 1 && active1) {\n";
    shader += "      const float scale = (float)scales[rb + " + row + "];\n";
    if (fusedBias)
      shader += "      const float biasv = (float)bias[rb + " + row + "];\n";
    for (uint32_t m = 0; m < mrows; ++m) {
      const std::string offset = m == 0 ? "" : (m == 1 ? "output_row_stride + " : "output_row_stride * 2 + ");
      shader += "      dst[" + offset + "rb + " + row + "] = (real)(all_sum" + std::to_string(m) + row + " * scale" + (fusedBias ? " + biasv" : "") + ");\n";
    }
    shader += "    }\n";
  }
  shader += "  }\n}\n";
}

}

namespace {

bool is_tmcq(const uint32_t format)
{
  const uint32_t codec = format & CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK;
  return codec >= CCV_NNC_QX_8I_ROWWISE_TMCQ_N16 && codec <= CCV_NNC_QX_8I_ROWWISE_TMCQ_N32;
}

// TMCQ GEMV for one to three activation rows. A TMCQ tile covers 16 weight rows x 16 columns,
// and the tiles of one tile row (16 output rows) are contiguous in memory, n / 2 words each.
//
// Thread mapping: one threadgroup per tile row (16 outputs) with S SIMD groups (S from
// int8GemvTMCQSIMDGroups). Each half SIMD group is one stream over the tile columns (the 2 S
// streams take tile columns stream, stream + 2 S, ...), and lane r = tiisg & 15 of a half takes row r
// of the tile, i.e. tile weights 16 r .. 16 r + 15, whose codeword windows span about n + 15
// consecutive bits of the tile. The 16 lanes of a half read the n / 2 words of one tile between them
// and the same 16 activations (a broadcast load), shared by the tile's 16 rows, and each lane keeps
// only M accumulators per unrolled tile.
//
// Why 16 SIMD groups per tile row (512 threads) rather than 4: the grid is only nrows / 16
// threadgroups, so at 5120 x 17408 (320 tile rows) 4 SIMD groups leave the GPU short of work and each
// lane walks 136 tiles; with 16 the same shape runs in 0.088 ms instead of 0.123 ms (half2 table,
// FP16, M = 1, M5 Ultra; IQ2_XXS 0.086 ms), and 17408 x 5120 in 0.090 instead of 0.097 ms. Several tile
// rows per threadgroup went the other way (2 tile rows: 0.24 ms at 5120 x 17408).
//
// The pair table is a threadgroup copy in half2 (values -128 .. 127 are exact), so each entry is one
// 32-bit bank word and the decoded weights reach the float dot products without int-to-float
// converts: with the char2 copy the same kernel takes 0.12 - 0.14 ms at both shapes.
//
// Each lane reads the words of TMCQ_W1_GEMV_UNROLL tiles before decoding any of them, with separate
// accumulators per tile. Reduction: add the two halves of a SIMD group (xor 16), stage the S SIMD
// groups' 16 x M partials in threadgroup memory, then SIMD group 0 adds them and applies the row scale
// (and bias) after the full sum.
// Tiles each lane decodes per loop iteration.
constexpr uint32_t TMCQ_W1_GEMV_UNROLL = 2;

static void append_tmcq_kernel(std::string& shader, const uint32_t format, const uint32_t mrows, const bool fusedBias)
{
  const uint32_t n = 16 + 2 * ((format & CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK) - CCV_NNC_QX_8I_ROWWISE_TMCQ_N16);
  const uint32_t S = int8GemvTMCQSIMDGroups(mrows);
  shader += R"(
#include <metal_stdlib>
using namespace metal;
)";
  shader += "constant uint tmcq_n = " + std::to_string(n) + ";\n";
  shader += "constant uint tmcq_tile_words = " + std::to_string(n / 2) + ";\n";
  shader += ccv_nnc_mfa_tmcq_decode_source();
  shader += ccv_nnc_mfa_tmcq_w1_helpers;
  shader += R"(
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kInt8GemvTMCQRowsPerThreadgroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(S);
  shader += R"(;
  constexpr uint M = )";
  shader += std::to_string(mrows);
  shader += R"(;
  constexpr uint STREAMS = 2 * S;
  const uint rb = tgpig * ROWS;
  const uint r = tiisg & 15u;
  const uint stream = sgitg * 2u + (tiisg >> 4);
  const uint tiles_per_row = ncols >> 4;
  // rb is a multiple of 16; tile row rb / 16 starts after rb / 16 * tiles_per_row whole tiles.
  device const uint* tiles = reinterpret_cast<device const uint*>(src0) + (ulong)(rb >> 4) * tiles_per_row * tmcq_tile_words;
  const tmcq_w1_row_words layout = tmcq_w1_row_layout(tmcq_n, r);
  threadgroup float partials[S * M * 16];
  threadgroup half2 tmcq_tg[512];
  tmcq_w1_load_table(tmcq_tg, sgitg * 32u + tiisg, S * 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float sum[M];
  const uint tc_end = tiles_per_row;
)";
  shader += tmcq_w1_loop_source(TMCQ_W1_GEMV_UNROLL, "(threadgroup const half2*)tmcq_tg",
    "    for (uint m = 0; m < M; m++) {\n"
    "      device const real4* y = (device const real4*)(src1 + (ulong)vector_row_stride * m) + tc@ * 4;\n"
    "      acc@[m] += dot(q@[0], float4(y[0])) + dot(q@[1], float4(y[1])) + dot(q@[2], float4(y[2])) + dot(q@[3], float4(y[3]));\n"
    "    }\n",
    "tmcq_n");
  shader += R"(
  for (uint m = 0; m < M; m++) {
    const float value = sum[m] + simd_shuffle_xor(sum[m], 16);
    if (tiisg < 16)
      partials[(sgitg * M + m) * 16 + r] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint row = rb + r;
  if (sgitg == 0 && tiisg < 16 && row < nrows) {
    const float scale = (float)scales[row];
)";
  if (fusedBias) {
    shader += R"(
    const float biasv = (float)bias[row];
)";
  }
  shader += R"(
    for (uint m = 0; m < M; m++) {
      float value = 0;
      for (uint s = 0; s < S; s++)
        value += partials[(s * M + m) * 16 + r];
      value *= scale;
)";
  if (fusedBias) {
    shader += R"(
      value += biasv;
)";
  }
  shader += R"(
      dst[output_row_stride * m + row] = (real)value;
    }
  }
}
)";
}


// FTQ (see CCV_NNC_QX_8I_ROWWISE_FTQ_N16).
bool is_ftq(const uint32_t format)
{
  const uint32_t codec = format & CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK;
  return codec >= CCV_NNC_QX_8I_ROWWISE_FTQ_N16 && codec <= CCV_NNC_QX_8I_ROWWISE_FTQ_N88;
}

// FTQ GEMV for one to three activation rows (codec: CCV_NNC_QX_8I_ROWWISE_FTQ_N16). Same thread mapping, table copy
// and reduction as the TMCQ GEMV above: one threadgroup per tile row, half SIMD groups stream over tile columns, lane
// r takes row r of the tile. Every tile has 16 n bits and starts on word t n / 2 of the code, which begins 32 bytes
// into the blob. A lane's 8 windows end at r n + floor((i + 1) n / 8): it reads the tile words from its first window's
// start (bit r n + floor(n / 8) - 16, taken mod the tile because the tile is a tail-biting loop, so row 0 wraps to the
// tile end and row 15's unused high bits to the tile start, as TMCQ indexes its words), funnels them once with a
// per-lane shift and finds every window at a compile-time offset: three words and 64 bits for n <= 48, four words and
// 96 bits above (the 8 windows span 7 n / 8 + 16 bits).
// log2Entries / externalTable: the pair table. The default is the built-in 512-pair table as a compile-time
// constant; an external table arrives as a pre-converted half2 buffer, `device const uint4* codebook [[buffer(5)]]`
// (P / 4 uint4), copied to the same threadgroup half2[P] with uint4 loads and looked up with shift 32 - log2Entries
// (ccv_nnc_mfa_codebook_buffer).
// fold: a quadrant-folded external table (CCV_NNC_MFA_CODEBOOK_FOLD, log2Entries 9): base pair (h >> 16) & 511 of
// h = state * 0x83DCD12D, signs from bits 15 / 31 of h xored straight into the half2's sign bits.
// Variable-rate FTQ (see CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N16).
static bool is_ftq_vr(const uint32_t format)
{
  const uint32_t codec = format & CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK;
  return codec >= CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N16 && codec <= CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N88;
}

// The FTQ GEMV's per-tile statement (ccv_nnc_mfa_ftq_w1_rate_source): tile column tc against every activation row.
static const char* const ftq_gemv_accumulate =
  "    for (uint m = 0; m < M; m++) {\n"
  "      device const real4* y0 = (device const real4*)(src1 + (ulong)vector_row_stride * m) + tc * 4;\n"
  "      acc0[m] += dot(qa[0], float4(y0[0])) + dot(qa[1], float4(y0[1])) + dot(qa[2], float4(y0[2])) + dot(qa[3], float4(y0[3]));\n"
  "    }\n";

// levelMask (variable-rate FTQ): tile row tr spans words prefix[tr] .. prefix[tr + 1] of the code after the R + 1 word
// prefix at the start of the blob (bound again as a constant buffer at buffer(6)); n_r = 2 (prefix[tr + 1] -
// prefix[tr]) / tiles_per_row is uniform in the threadgroup, which switches once to the static-rate loop at n_r for
// every level of the mask (bit i is n = 8 + 2 i, derived from the prefix on the host).
static void append_ftq_kernel(std::string& shader, const uint32_t format, const uint32_t mrows, const bool fusedBias, const uint32_t log2Entries = 9, const bool externalTable = false, const bool fold = false, const uint64_t levelMask = 0, const uint8_t tileConfig = 0)
{
  const bool vr = is_ftq_vr(format);
  const bool coset64 = tmcq_codebook_coset64(format);
  const uint32_t n = vr ? 0 : 8 + 2 * ((format & CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK) - CCV_NNC_QX_8I_ROWWISE_FTQ_BLOCK_FIRST);
  const uint32_t S = tileConfig == 1 ? 24 : (tileConfig == 2 ? 12 : int8GemvTMCQSIMDGroups(mrows));
  shader += R"(
#include <metal_stdlib>
using namespace metal;
)";
  // Table id 0 is the built-in table.
  shader += ccv_nnc_mfa_tmcq_decode_source();
  shader += ccv_nnc_mfa_tmcq_w1_helpers;
  // The state window (bits 26 - 27 of the format): w = 0 generates the source as before.
  const uint32_t window = ftq_window(format);
  {
    std::string lookup = ccv_nnc_mfa_ftq_w1_source(log2Entries, fold, window);
    // COSET64: the folded lookup rewritten.
    if (coset64)
      ftq_coset64_rewrite_w1(lookup, window);
    shader += lookup;
  }
  if (coset64 && !vr && mrows == 1) {
    shader += R"(
kernel void int8_gemv(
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
  device const uint4 *codebook [[buffer(5)]],
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
    shader += std::to_string(kInt8GemvTMCQRowsPerThreadgroup);
    shader += ";\n  constexpr uint S = " + std::to_string(S) + ";\n";
    shader += "  constexpr uint STREAMS = 2u * S;\n"
      "  constexpr uint N = " + std::to_string(n) + "u;\n"
      "  constexpr uint W = N / 2u;\n"
      "  const uint rb = tgpig * ROWS;\n"
      "  const uint r = tiisg & 15u;\n"
      "  const uint stream = sgitg * 2u + (tiisg >> 4);\n"
      "  const uint tiles_per_row = ncols >> 4;\n"
      "  device const uint* code = reinterpret_cast<device const uint*>(src0);\n"
      "  threadgroup float partials[S * 16];\n"
      "  threadgroup uint4 tmcq_tg_u4[256];\n"
      "  for (uint i = sgitg * 32u + tiisg; i < 256u; i += S * 32u)\n"
      "    tmcq_tg_u4[i] = codebook[" + std::to_string(CCV_NNC_MFA_COSET64_H4_512_OFFSET / 16u) + "u + i];\n"
      "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      "  threadgroup const half4* tmcq_h4 = reinterpret_cast<threadgroup const half4*>(tmcq_tg_u4);\n"
      "  device const uint* row_code = code + (ulong)(rb >> 4) * tiles_per_row * W;\n"
      "  device const real4* y4 = (device const real4*)src1;\n";
    const std::string L = std::to_string(16 + 2 * window) + "u";
    if (n >= 16)
      shader += "  const uint lane_bit = (r == 0u ? 16u * N : r * N) + (N >> 3) - " + L + ";\n";
    else
      shader += "  const uint lane_raw = r * N + (N >> 3) + 16u * N - " + L + ";\n"
        "  const uint lane_bit = lane_raw >= 16u * N ? lane_raw - 16u * N : lane_raw;\n";
    shader += "  const uint o0 = lane_bit >> 5;\n"
      "  const uint o1 = o0 + 1u == W ? 0u : o0 + 1u;\n"
      "  const uint o2 = o1 + 1u == W ? 0u : o1 + 1u;\n";
    if (n > 48)
      shader += "  const uint o3 = o2 + 1u == W ? 0u : o2 + 1u;\n";
    shader += "  const uint sh = lane_bit & 31u;\n"
      "  float acc = 0.0f;\n"
      "  for (uint tc = stream; tc < tiles_per_row; tc += STREAMS) {\n"
      "    device const uint* t = row_code + tc * W;\n";
    if (n > 48)
      shader += "    const uint w0 = t[o0], w1 = t[o1], w2 = t[o2], w3 = t[o3];\n";
    else
      shader += "    const uint w0 = t[o0], w1 = t[o1], w2 = t[o2];\n";
    shader += "    const real4 yv0 = y4[tc * 4u + 0u];\n"
      "    const real4 yv1 = y4[tc * 4u + 1u];\n"
      "    const real4 yv2 = y4[tc * 4u + 2u];\n"
      "    const real4 yv3 = y4[tc * 4u + 3u];\n"
      "    const uint f0 = uint(as_type<ulong>(uint2(w0, w1)) >> sh);\n"
      "    const uint f1 = uint(as_type<ulong>(uint2(w1, w2)) >> sh);\n";
    if (n > 48)
      shader += "    const uint f2 = uint(as_type<ulong>(uint2(w2, w3)) >> sh);\n";
    else
      shader += "    const uint f2 = 0u;\n";
    shader += "    acc += ftq_dot_lane_r<N>(f0, f1, f2, yv0, yv1, yv2, yv3, tmcq_h4);\n"
      "  }\n"
      "  const float value = acc + simd_shuffle_xor(acc, 16);\n"
      "  if (tiisg < 16)\n"
      "    partials[sgitg * 16u + r] = value;\n"
      "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      "  const uint row = rb + r;\n"
      "  if (sgitg == 0 && tiisg < 16 && row < nrows) {\n"
      "    float total = 0.0f;\n"
      "    for (uint s = 0; s < S; s++)\n"
      "      total += partials[s * 16u + r];\n"
      "    total *= (float)scales[row];\n";
    if (fusedBias)
      shader += "    total += (float)bias[row];\n";
    shader += "    dst[row] = (real)total;\n"
      "  }\n"
      "}\n";
    return;
  }
  shader += R"(
kernel void int8_gemv(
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
  if (externalTable) {
    shader += R"(
  device const uint4 *codebook [[buffer(5)]],
)";
  }
  if (vr) {
    shader += R"(
  constant uint *ftq_vr_prefix [[buffer(6)]],
)";
  }
  shader += R"(
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kInt8GemvTMCQRowsPerThreadgroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(S);
  shader += R"(;
  constexpr uint M = )";
  shader += std::to_string(mrows);
  shader += R"(;
  constexpr uint STREAMS = 2 * S;
  const uint rb = tgpig * ROWS;
  const uint r = tiisg & 15u;
  const uint stream = sgitg * 2u + (tiisg >> 4);
  const uint tiles_per_row = ncols >> 4;
  device const uint* code = reinterpret_cast<device const uint*>(src0);
  threadgroup float partials[S * M * 16];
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
  threadgroup_barrier(mem_flags::mem_threadgroup);

)";
  shader += R"(
  float acc0[M], acc1[M];
  for (uint m = 0; m < M; m++)
    acc0[m] = acc1[m] = 0;
)";
  if (vr) {
    shader += R"(
  const uint off0 = ftq_vr_prefix[rb >> 4];
  const uint VW = (ftq_vr_prefix[(rb >> 4) + 1u] - off0) / tiles_per_row;
  device const uint* row_code = code + ((nrows >> 4) + 1u) + off0;
  switch (VW) {
)";
    for (uint32_t i = 0; i <= 40; i++) // n = 8 ... 88.
      if ((levelMask >> i) & 1)
        shader += "  case " + std::to_string((8 + 2 * i) / 2) + "u:\n" + ccv_nnc_mfa_ftq_w1_rate_source(8 + 2 * i, ftq_gemv_accumulate, window) + "  break;\n";
    // A rate outside the level mask (rejected when the weights are loaded) adds nothing.
    shader += "  default:\n  break;\n  }\n";
  } else {
    shader += "  device const uint* row_code = code + (ulong)(rb >> 4) * tiles_per_row * " + std::to_string(n / 2) + "u;\n";
    shader += ccv_nnc_mfa_ftq_w1_rate_source(n, ftq_gemv_accumulate, window);
  }
  shader += R"(
  float acc[M];
  for (uint m = 0; m < M; m++)
    acc[m] = acc0[m] + acc1[m];
  for (uint m = 0; m < M; m++) {
    const float value = acc[m] + simd_shuffle_xor(acc[m], 16);
    if (tiisg < 16)
      partials[(sgitg * M + m) * 16 + r] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint row = rb + r;
  if (sgitg == 0 && tiisg < 16 && row < nrows) {
    const float scale = (float)scales[row];
)";
  if (fusedBias) {
    shader += R"(
    const float biasv = (float)bias[row];
)";
  }
  shader += R"(
    for (uint m = 0; m < M; m++) {
      float value = 0;
      for (uint s = 0; s < S; s++)
        value += partials[(s * M + m) * 16 + r];
      value *= scale;
)";
  if (fusedBias) {
    shader += R"(
      value += biasv;
)";
  }
  shader += R"(
      dst[output_row_stride * m + row] = (real)value;
    }
  }
}
)";
  if (coset64)
    ftq_coset64_rewrite_w1_body(shader);
}
}

Int8GemvKernel::Int8GemvKernel(Int8GemvKernelDescriptor descriptor, MTL::Device* const device) {
  fusedBias = descriptor.fusedBias;
  mrows = descriptor.mrows;
  batched = descriptor.batched;
  format = descriptor.format;
  levelMask = descriptor.levelMask;
  tileConfig = descriptor.tileConfig;
  memoryPrecision = descriptor.memoryPrecision;
  CCV_NNC_MFA_PRECONDITION(!batched || !fusedBias);
  CCV_NNC_MFA_PRECONDITION(mrows <= 3 || format == 0 || format == CCV_NNC_QX_8I_ROWWISE_Q5_K || format == CCV_NNC_QX_8I_ROWWISE_Q6_K || (is_ftq(format) && mrows <= 8));

  source = createSource();
  if (batched)
    specializeBatchedSource(source);

  {
    auto string = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
    NS::Error* error = nil;
    library = NS::TransferPtr(device->newLibrary(string, nil, &error));
    CCV_NNC_MFA_CHECK_ERROR(error);
  }
}

// An external codebook (tmcq_codebook_log2(format) != 0) for the TMCQ GEMV: the generated kernel takes the
// table, already half2, as `device const uint4* codebook [[buffer(5)]]` and copies it into the same threadgroup half2
// array the built-in kernel fills from the constant built-in table, sized for the table; the lookups only change their
// shift.
static void rewrite_w1_codebook(std::string& shader, const uint32_t log2)
{
  CCV_NNC_MFA_PRECONDITION(log2 >= 9 && log2 <= 11);
  tmcq_codebook_rewrite(shader, log2);
  CCV_NNC_MFA_PRECONDITION(tmcq_codebook_replace(shader,
    "  threadgroup half2 tmcq_tg[512];\n  tmcq_w1_load_table(tmcq_tg, sgitg * 32u + tiisg, S * 32u);\n",
    "  threadgroup half2 tmcq_tg[TMCQ_CODEBOOK_ENTRIES];\n  tmcq_codebook_load(tmcq_tg, codebook, sgitg * 32u + tiisg, S * 32u);\n") == 1);
  CCV_NNC_MFA_PRECONDITION(tmcq_codebook_replace(shader, "  uint tgpig [[threadgroup_position_in_grid]],", "  device const uint4* codebook [[buffer(5)]],\n  uint tgpig [[threadgroup_position_in_grid]],") == 1);
}

std::string Int8GemvKernel::createSource() const noexcept {
  std::string shader = createConstants() + "\n";
  if (is_tmcq(format)) {
    CCV_NNC_MFA_PRECONDITION(mrows >= 1 && mrows <= 3);
    append_tmcq_kernel(shader, format, mrows, fusedBias);
    if (tmcq_codebook_log2(format))
      rewrite_w1_codebook(shader, tmcq_codebook_log2(format));
    return shader;
  }
  if (is_ftq(format) || is_ftq_vr(format)) {
    // Static-rate FTQ takes 1 to 8 rows (one decode of the code for all of them); variable rate keeps 1 to 3.
    CCV_NNC_MFA_PRECONDITION(mrows >= 1 && mrows <= (is_ftq(format) ? 8 : 3));
    // The FTQ kernel takes an external codebook natively (log2Entries / externalTable).
    const uint32_t log2 = tmcq_codebook_log2(format);
    CCV_NNC_MFA_PRECONDITION(log2 == 0 || (log2 >= 9 && log2 <= 11));
    CCV_NNC_MFA_PRECONDITION(!tmcq_codebook_fold(format) || log2 == 9);
    append_ftq_kernel(shader, format, mrows, fusedBias, log2 ? log2 : 9, log2 != 0, tmcq_codebook_fold(format), levelMask, tileConfig);
    return shader;
  }
  if (format != 0) {
    if (mrows > 3) {
      // Q5_K and Q6_K weights against 4 to 8 activation rows. The multiplies outweigh the weight
      // reads, so each lane decodes 16 weights of its row once and takes them against every
      // activation row in compile-time loops. Half a SIMD group owns each weight row, so a short
      // row still keeps the lanes busy: a full SIMD group per row was 1.2x slower at K = 1280 and
      // 1.5x slower for FP32 activations at K = 2304 (M5 Max).
      CCV_NNC_MFA_PRECONDITION(format == CCV_NNC_QX_8I_ROWWISE_Q5_K || format == CCV_NNC_QX_8I_ROWWISE_Q6_K);
      shader += R"(
#include <metal_stdlib>
using namespace metal;
)";
      if (format == CCV_NNC_QX_8I_ROWWISE_Q5_K) {
        shader += R"(
// One 11-byte group: sixteen 5-bit values, a 3-bit multiplier and a 5-bit offset.
constant uint unit_bytes = 11;
constant uint units_per_row = groups_per_row;

inline void decode16(device const uchar* p, thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3)
{
  const uint x = (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
  const uint y = (uint)p[4] | ((uint)p[5] << 8) | ((uint)p[6] << 16) | ((uint)p[7] << 24);
  const uint z = (uint)p[8] | ((uint)p[9] << 8) | ((uint)p[10] << 16);
  const float m = (float)(((z >> 16) & 7u) + 1);
  const float4 o = float4((float)((int)((z >> 19) & 31u) - 16) - 16.0f * m);
  w0 = fma(float4(m), float4(uint4(x, x >> 5, x >> 10, x >> 15) & 31u), o);
  w1 = fma(float4(m), float4(uint4(x >> 20, x >> 25, (x >> 30) | (y << 2), y >> 3) & 31u), o);
  w2 = fma(float4(m), float4(uint4(y >> 8, y >> 13, y >> 18, y >> 23) & 31u), o);
  w3 = fma(float4(m), float4(uint4((y >> 28) | (z << 4), z >> 1, z >> 6, z >> 11) & 31u), o);
}
)";
      } else {
        shader += R"(
// Two 52-bit groups in 13 bytes: eight signed 6-bit values, a 2-bit multiplier and a 2-bit
// offset each. Groups per row are even as K is a multiple of 256.
constant uint unit_bytes = 13;
constant uint units_per_row = groups_per_row / 2;

inline float q6_offset(const uint meta)
{
  const uint q = (meta >> 2) & 3u;
  return (q & 2u) ? (float)((int)q - 4) : (float)q;
}

inline void decode16(device const uchar* p, thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3)
{
  const uint a0 = (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
  const uint b0 = (uint)p[4] | ((uint)p[5] << 8) | ((uint)p[6] << 16);
  const uint a1 = ((uint)p[6] >> 4) | ((uint)p[7] << 4) | ((uint)p[8] << 12) | ((uint)p[9] << 20) | ((uint)p[10] << 28);
  const uint b1 = ((uint)p[10] >> 4) | ((uint)p[11] << 4) | ((uint)p[12] << 12);
  const uint meta0 = (b0 >> 16) & 15u;
  const uint meta1 = (b1 >> 16) & 15u;
  const float4 m0 = float4((float)((meta0 & 3u) + 1));
  const float4 m1 = float4((float)((meta1 & 3u) + 1));
  const float4 o0 = float4(q6_offset(meta0));
  const float4 o1 = float4(q6_offset(meta1));
  w0 = fma(float4(int4(uint4(a0 << 26, a0 << 20, a0 << 14, a0 << 8)) >> 26), m0, o0);
  w1 = fma(float4(int4(uint4(a0 << 2, ((a0 >> 30) | (b0 << 2)) << 26, b0 << 22, b0 << 16)) >> 26), m0, o0);
  w2 = fma(float4(int4(uint4(a1 << 26, a1 << 20, a1 << 14, a1 << 8)) >> 26), m1, o1);
  w3 = fma(float4(int4(uint4(a1 << 2, ((a1 >> 30) | (b1 << 2)) << 26, b1 << 22, b1 << 16)) >> 26), m1, o1);
}
)";
      }
      shader += R"(
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
      shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup * 2);
      shader += R"(;
  constexpr uint M = )";
      shader += std::to_string(mrows);
      shader += R"(;
  const uint rb = tgpig * ROWS;
  const uint row = rb + sgitg * 2 + (tiisg >> 4);
  const uint lane = tiisg & 15u;
  // Rows start on byte boundaries. A row past the end reads the last row and writes nothing.
  device const uchar* weights = src0 + (ulong)min(row, nrows - 1) * (units_per_row * unit_bytes);

  float sum[M];
  for (uint m = 0; m < M; m++)
    sum[m] = 0;
  for (uint u = lane; u < units_per_row; u += 16) {
    float4 w0, w1, w2, w3;
    decode16(weights + u * unit_bytes, w0, w1, w2, w3);
    for (uint m = 0; m < M; m++) {
      device const real4* y = (device const real4*)(src1 + (ulong)vector_row_stride * m) + u * 4;
      sum[m] += dot(w0, float4(y[0])) + dot(w1, float4(y[1])) + dot(w2, float4(y[2])) + dot(w3, float4(y[3]));
    }
  }

  for (uint m = 0; m < M; m++) {
    float value = sum[m];
    value += simd_shuffle_xor(value, 8);
    value += simd_shuffle_xor(value, 4);
    value += simd_shuffle_xor(value, 2);
    value += simd_shuffle_xor(value, 1);
    sum[m] = value;
  }
  if (lane == 0 && row < nrows) {
    const float scale = (float)scales[row];
)";
      if (fusedBias) {
        shader += R"(
    const float biasv = (float)bias[row];
)";
      }
      shader += R"(
    for (uint m = 0; m < M; m++) {
      float value = sum[m] * scale;
)";
      if (fusedBias) {
        shader += R"(
      value += biasv;
)";
      }
      shader += R"(
      dst[output_row_stride * m + row] = (real)value;
    }
  }
}
)";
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
      append_iq1_kernel(shader, format, mrows, fusedBias);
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
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kInt8GemvRowsPerThreadgroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + vector_row_stride);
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
      const float biasv = (float)bias[rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value0;
      dst[output_row_stride + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value0;
      dst[output_row_stride + rb + 1] = (real)value1;
    }
  }
}
)";
      } else {
        shader += R"(
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kInt8GemvRowsPerThreadgroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;
  threadgroup float partials[ROWS][32];

  float sum0 = 0;
  float sum1 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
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

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
  }
  const float lane_sum0 = simd_sum(sum0);
  const float lane_sum1 = simd_sum(sum1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum0;
    partials[1][sgitg] = lane_sum1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum0 = simd_sum(partials[0][tiisg]);
    const float all_sum1 = simd_sum(partials[1][tiisg]);
    if (tiisg == 0) {
      float value = all_sum0 * (float)scales[rb + 0];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[rb + 0];
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value;
    }
    if (tiisg == 1 && active1) {
      float value = all_sum1 * (float)scales[rb + 1];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[rb + 1];
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value;
    }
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
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kInt8GemvRowsPerThreadgroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + vector_row_stride);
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
      const float biasv = (float)bias[rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value0;
      dst[output_row_stride + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value0;
      dst[output_row_stride + rb + 1] = (real)value1;
    }
  }
}
)";
      } else {
        shader += R"(
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kInt8GemvRowsPerThreadgroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;
  threadgroup float partials[ROWS][32];

  float sum0 = 0;
  float sum1 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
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

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
  }
  const float lane_sum0 = simd_sum(sum0);
  const float lane_sum1 = simd_sum(sum1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum0;
    partials[1][sgitg] = lane_sum1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum0 = simd_sum(partials[0][tiisg]);
    const float all_sum1 = simd_sum(partials[1][tiisg]);
    if (tiisg == 0) {
      float value = all_sum0 * (float)scales[rb + 0];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[rb + 0];
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value;
    }
    if (tiisg == 1 && active1) {
      float value = all_sum1 * (float)scales[rb + 1];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[rb + 1];
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value;
    }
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
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kInt8GemvRowsPerThreadgroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + vector_row_stride);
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
      const float biasv = (float)bias[rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value0;
      dst[output_row_stride + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value0;
      dst[output_row_stride + rb + 1] = (real)value1;
    }
  }
}
)";
      } else {
        shader += R"(
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kInt8GemvRowsPerThreadgroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;
  threadgroup float partials[ROWS][32];

  float sum0 = 0;
  float sum1 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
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

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
  }
  const float lane_sum0 = simd_sum(sum0);
  const float lane_sum1 = simd_sum(sum1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum0;
    partials[1][sgitg] = lane_sum1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum0 = simd_sum(partials[0][tiisg]);
    const float all_sum1 = simd_sum(partials[1][tiisg]);
    if (tiisg == 0) {
      float value = all_sum0 * (float)scales[rb + 0];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[rb + 0];
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value;
    }
    if (tiisg == 1 && active1) {
      float value = all_sum1 * (float)scales[rb + 1];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[rb + 1];
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value;
    }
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
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kInt8GemvRowsPerThreadgroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + vector_row_stride);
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
      const float biasv = (float)bias[rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value0;
      dst[output_row_stride + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value0;
      dst[output_row_stride + rb + 1] = (real)value1;
    }
  }
}
)";
      } else {
        shader += R"(
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kInt8GemvRowsPerThreadgroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;
  threadgroup float partials[ROWS][32];

  float sum0 = 0;
  float sum1 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
    const uint yv_base = g * 4;
    const float4 y0 = float4(y4[yv_base + 0]);
    const float4 y1 = float4(y4[yv_base + 1]);
    const float4 y2 = float4(y4[yv_base + 2]);
    const float4 y3 = float4(y4[yv_base + 3]);
    const float ysum = vec_sum(y0) + vec_sum(y1) + vec_sum(y2) + vec_sum(y3);
    const ulong payload0 = q2_payload(src0, (ulong)(rb + 0) * groups_per_row + g);
    const uint qbits0 = (uint)payload0;
    const uint m0 = (uint)((payload0 >> 32) & 63u) + 1;
    const uint z0 = (uint)((payload0 >> 38) & 15u) << 3;
    const float m0f = (float)m0;
    sum0 += m0f * dot(q2_values(qbits0, 0), y0);
    sum0 += m0f * dot(q2_values(qbits0, 8), y1);
    sum0 += m0f * dot(q2_values(qbits0, 16), y2);
    sum0 += m0f * dot(q2_values(qbits0, 24), y3);
    sum0 -= (float)z0 * ysum;
    if (active1) {
      const ulong payload1 = q2_payload(src0, (ulong)(rb + 1) * groups_per_row + g);
      const uint qbits1 = (uint)payload1;
      const uint m1 = (uint)((payload1 >> 32) & 63u) + 1;
      const uint z1 = (uint)((payload1 >> 38) & 15u) << 3;
      const float m1f = (float)m1;
      sum1 += m1f * dot(q2_values(qbits1, 0), y0);
      sum1 += m1f * dot(q2_values(qbits1, 8), y1);
      sum1 += m1f * dot(q2_values(qbits1, 16), y2);
      sum1 += m1f * dot(q2_values(qbits1, 24), y3);
      sum1 -= (float)z1 * ysum;
    }
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
  }
  const float lane_sum0 = simd_sum(sum0);
  const float lane_sum1 = simd_sum(sum1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum0;
    partials[1][sgitg] = lane_sum1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum0 = simd_sum(partials[0][tiisg]);
    const float all_sum1 = simd_sum(partials[1][tiisg]);
    if (tiisg == 0) {
      float value = all_sum0 * (float)scales[rb + 0];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[rb + 0];
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value;
    }
    if (tiisg == 1 && active1) {
      float value = all_sum1 * (float)scales[rb + 1];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[rb + 1];
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value;
    }
  }
}
)";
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

kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kInt8GemvRowsPerThreadgroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  const uint pairs_per_row = groups_per_row >> 1;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + vector_row_stride);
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
      const float biasv = (float)bias[rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value0;
      dst[output_row_stride + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value0;
      dst[output_row_stride + rb + 1] = (real)value1;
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

kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kInt8GemvRowsPerThreadgroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  const uint pairs_per_row = groups_per_row >> 1;
  device const real4* y4 = (device const real4*)src1;
  threadgroup float partials[ROWS][32];

  float sum0 = 0;
  float sum1 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < pairs_per_row; g += group_stride) {
    const uint yv_base = g * 4;
    sum0 += dot_pair(src0, (ulong)(rb + 0) * pairs_per_row + g, y4, yv_base);
    if (active1)
      sum1 += dot_pair(src0, (ulong)(rb + 1) * pairs_per_row + g, y4, yv_base);
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
  }
  const float lane_sum0 = simd_sum(sum0);
  const float lane_sum1 = simd_sum(sum1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum0;
    partials[1][sgitg] = lane_sum1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum0 = simd_sum(partials[0][tiisg]);
    const float all_sum1 = simd_sum(partials[1][tiisg]);
    if (tiisg == 0) {
      float value = all_sum0 * (float)scales[rb + 0];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[rb + 0];
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value;
    }
    if (tiisg == 1 && active1) {
      float value = all_sum1 * (float)scales[rb + 1];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[rb + 1];
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value;
    }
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
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kInt8GemvRowsPerThreadgroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + vector_row_stride);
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
      const float biasv = (float)bias[rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value0;
      dst[output_row_stride + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
        if (fusedBias) {
          shader += R"(
      const float biasv = (float)bias[rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value0;
      dst[output_row_stride + rb + 1] = (real)value1;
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
kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
        shader += std::to_string(kInt8GemvRowsPerThreadgroup);
        shader += R"(;
  constexpr uint S = )";
        shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
        shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;
  threadgroup float partials[ROWS][32];

  float sum0 = 0;
  float sum1 = 0;
  const uint group_stride = S * 32;
  for (uint g = sgitg * 32 + tiisg; g < groups_per_row; g += group_stride) {
    const uint yv_base = (g * group_size) >> 2;
    sum0 += dot_group(src0, (ulong)(rb + 0) * groups_per_row + g, y4, yv_base);
    if (active1)
      sum1 += dot_group(src0, (ulong)(rb + 1) * groups_per_row + g, y4, yv_base);
  }

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
  }
  const float lane_sum0 = simd_sum(sum0);
  const float lane_sum1 = simd_sum(sum1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum0;
    partials[1][sgitg] = lane_sum1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum0 = simd_sum(partials[0][tiisg]);
    const float all_sum1 = simd_sum(partials[1][tiisg]);
    if (tiisg == 0) {
      float value = all_sum0 * (float)scales[rb + 0];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[rb + 0];
)";
        }
        shader += R"(
      dst[rb + 0] = (real)value;
    }
    if (tiisg == 1 && active1) {
      float value = all_sum1 * (float)scales[rb + 1];
)";
        if (fusedBias) {
          shader += R"(
      value += (float)bias[rb + 1];
)";
        }
        shader += R"(
      dst[rb + 1] = (real)value;
    }
  }
}
)";
      }
      return shader;
    }
    CCV_NNC_MFA_PRECONDITION(false);
    return shader;
  }
  if (mrows > 3) {
    // Q8_0 rowwise weights against 4 to 8 activation rows: the 3-row kernel's layout, with the
    // activation rows in compile-time loops so the accumulators stay in registers.
    shader += R"(
#include <metal_stdlib>
using namespace metal;

kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
    shader += std::to_string(kInt8GemvRowsPerThreadgroup);
    shader += R"(;
  constexpr uint S = )";
    shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
    shader += R"(;
  constexpr uint M = )";
    shader += std::to_string(mrows);
    shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  threadgroup float partials[M * 2][32];
  device const char4* x0 = (device const char4*)((device const char*)src0 + (ulong)(rb + 0) * ncols);
  device const char4* x1 = (device const char4*)((device const char*)src0 + (ulong)(rb + (active1 ? 1 : 0)) * ncols);

  float sum0[M];
  float sum1[M];
  for (uint m = 0; m < M; m++) {
    sum0[m] = 0;
    sum1[m] = 0;
  }
  const uint nvecs = ncols / 4;
  const uint stride = S * 64;
  uint i = sgitg * 64 + tiisg * 2;
  for (; i + 1 < nvecs; i += stride) {
    const float4 q0 = float4(x0[i]);
    const float4 q0b = float4(x0[i + 1]);
    const float4 q1 = float4(x1[i]);
    const float4 q1b = float4(x1[i + 1]);
    for (uint m = 0; m < M; m++) {
      device const real4* y = (device const real4*)(src1 + (ulong)vector_row_stride * m);
      const float4 yv0 = float4(y[i]);
      const float4 yv1 = float4(y[i + 1]);
      sum0[m] += dot(q0, yv0);
      sum0[m] += dot(q0b, yv1);
      sum1[m] += dot(q1, yv0);
      sum1[m] += dot(q1b, yv1);
    }
  }
  if (i < nvecs) {
    const float4 q0 = float4(x0[i]);
    const float4 q1 = float4(x1[i]);
    for (uint m = 0; m < M; m++) {
      device const real4* y = (device const real4*)(src1 + (ulong)vector_row_stride * m);
      const float4 yv = float4(y[i]);
      sum0[m] += dot(q0, yv);
      sum1[m] += dot(q1, yv);
    }
  }

  if (sgitg == 0) {
    for (uint j = 0; j < M * 2; j++)
      partials[j][tiisg] = 0;
  }
  float lane0[M];
  float lane1[M];
  for (uint m = 0; m < M; m++) {
    lane0[m] = simd_sum(sum0[m]);
    lane1[m] = simd_sum(sum1[m]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    for (uint m = 0; m < M; m++) {
      partials[m * 2][sgitg] = lane0[m];
      partials[m * 2 + 1][sgitg] = lane1[m];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    float all0[M];
    float all1[M];
    for (uint m = 0; m < M; m++) {
      all0[m] = simd_sum(partials[m * 2][tiisg]);
      all1[m] = simd_sum(partials[m * 2 + 1][tiisg]);
    }
    if (tiisg == 0) {
      const float scale = (float)scales[rb + 0];
)";
    if (fusedBias) {
      shader += R"(
      const float biasv = (float)bias[rb + 0];
)";
    }
    shader += R"(
      for (uint m = 0; m < M; m++) {
        float value = all0[m] * scale;
)";
    if (fusedBias) {
      shader += R"(
        value += biasv;
)";
    }
    shader += R"(
        dst[output_row_stride * m + rb + 0] = (real)value;
      }
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
)";
    if (fusedBias) {
      shader += R"(
      const float biasv = (float)bias[rb + 1];
)";
    }
    shader += R"(
      for (uint m = 0; m < M; m++) {
        float value = all1[m] * scale;
)";
    if (fusedBias) {
      shader += R"(
        value += biasv;
)";
    }
    shader += R"(
        dst[output_row_stride * m + rb + 1] = (real)value;
      }
    }
  }
}
)";
  } else if (mrows == 3) {
    shader += R"(
#include <metal_stdlib>
using namespace metal;

kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
    shader += std::to_string(kInt8GemvRowsPerThreadgroup);
    shader += R"(;
  constexpr uint S = )";
    shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
    shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + vector_row_stride);
  device const real4* y2 = (device const real4*)(src1 + vector_row_stride * 2);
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
      const float biasv = (float)bias[rb + 0];
      value0 += biasv;
      value1 += biasv;
      value2 += biasv;
)";
    }
    shader += R"(
      dst[rb + 0] = (real)value0;
      dst[output_row_stride + rb + 0] = (real)value1;
      dst[output_row_stride * 2 + rb + 0] = (real)value2;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
      float value2 = all_sum21 * scale;
)";
    if (fusedBias) {
      shader += R"(
      const float biasv = (float)bias[rb + 1];
      value0 += biasv;
      value1 += biasv;
      value2 += biasv;
)";
    }
    shader += R"(
      dst[rb + 1] = (real)value0;
      dst[output_row_stride + rb + 1] = (real)value1;
      dst[output_row_stride * 2 + rb + 1] = (real)value2;
    }
  }
}
  )";
  } else if (mrows == 2) {
    shader += R"(
#include <metal_stdlib>
using namespace metal;

kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
    shader += std::to_string(kInt8GemvRowsPerThreadgroup);
    shader += R"(;
  constexpr uint S = )";
    shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
    shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y0 = (device const real4*)src1;
  device const real4* y1 = (device const real4*)(src1 + vector_row_stride);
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
      const float biasv = (float)bias[rb + 0];
      value0 += biasv;
      value1 += biasv;
)";
    }
    shader += R"(
      dst[rb + 0] = (real)value0;
      dst[output_row_stride + rb + 0] = (real)value1;
    }
    if (tiisg == 1 && active1) {
      const float scale = (float)scales[rb + 1];
      float value0 = all_sum01 * scale;
      float value1 = all_sum11 * scale;
)";
    if (fusedBias) {
      shader += R"(
      const float biasv = (float)bias[rb + 1];
      value0 += biasv;
      value1 += biasv;
)";
    }
    shader += R"(
      dst[rb + 1] = (real)value0;
      dst[output_row_stride + rb + 1] = (real)value1;
    }
  }
}
  )";
  } else {
    shader += R"(
#include <metal_stdlib>
using namespace metal;

kernel void int8_gemv(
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
  uint tgpig [[threadgroup_position_in_grid]],
  uint sgitg [[simdgroup_index_in_threadgroup]],
  uint tiisg [[thread_index_in_simdgroup]]
) {
  constexpr uint ROWS = )";
  shader += std::to_string(kInt8GemvRowsPerThreadgroup);
  shader += R"(;
  constexpr uint S = )";
  shader += std::to_string(kInt8GemvSIMDGroupsPerThreadgroup);
  shader += R"(;
  const uint rb = tgpig * ROWS;
  const bool active1 = rb + 1 < nrows;
  device const real4* y4 = (device const real4*)src1;
  threadgroup float partials[ROWS][32];
  device const char4* x0 = (device const char4*)((device const char*)src0 + (ulong)(rb + 0) * ncols);
  device const char4* x1 = (device const char4*)((device const char*)src0 + (ulong)(rb + 1) * ncols);

  float sum0 = 0;
  float sum1 = 0;
  const uint nvecs = ncols / 4;
  const uint stride = S * 64;
  uint i = sgitg * 64 + tiisg * 2;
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

  if (sgitg == 0) {
    partials[0][tiisg] = 0;
    partials[1][tiisg] = 0;
  }
  const float lane_sum0 = simd_sum(sum0);
  const float lane_sum1 = simd_sum(sum1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tiisg == 0) {
    partials[0][sgitg] = lane_sum0;
    partials[1][sgitg] = lane_sum1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    const float all_sum0 = simd_sum(partials[0][tiisg]);
    const float all_sum1 = simd_sum(partials[1][tiisg]);
    if (tiisg == 0) {
      float value = all_sum0 * (float)scales[rb + 0];
)";
  if (fusedBias) {
    shader += R"(
      value += (float)bias[rb + 0];
)";
  }
  shader += R"(
      dst[rb + 0] = (real)value;
    }
    if (tiisg == 1 && active1) {
      float value = all_sum1 * (float)scales[rb + 1];
)";
  if (fusedBias) {
    shader += R"(
      value += (float)bias[rb + 1];
)";
  }
  shader += R"(
      dst[rb + 1] = (real)value;
    }
  }
}
  )";
  }
  return shader;
}

void Int8GemvKernel::specializeBatchedSource(std::string& shader) const noexcept {
  static constexpr char threadgroupPosition[] = "  uint tgpig [[threadgroup_position_in_grid]],\n";
  const size_t threadgroupPositionOffset = shader.find(threadgroupPosition);
  CCV_NNC_MFA_PRECONDITION(threadgroupPositionOffset != std::string::npos);
  CCV_NNC_MFA_PRECONDITION(shader.find(threadgroupPosition, threadgroupPositionOffset + 1) == std::string::npos);
  shader.replace(threadgroupPositionOffset, sizeof(threadgroupPosition) - 1, "  uint3 tgpig [[threadgroup_position_in_grid]],\n");

  static constexpr char rowBase[] = "  const uint rb = tgpig * ROWS;\n";
  const size_t rowBaseOffset = shader.find(rowBase);
  CCV_NNC_MFA_PRECONDITION(rowBaseOffset != std::string::npos);
  CCV_NNC_MFA_PRECONDITION(shader.find(rowBase, rowBaseOffset + 1) == std::string::npos);
  shader.replace(rowBaseOffset, sizeof(rowBase) - 1, R"(  src0 += tgpig.z * weights_batch_stride;
  src1 += tgpig.z * vector_batch_stride;
  dst += tgpig.z * output_batch_stride;
  scales += tgpig.z * scale_batch_stride;
  const uint rb = tgpig.x * ROWS;
)");
}

std::string Int8GemvKernel::createConstants() const noexcept {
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
  defines += "constant uint vector_row_stride [[function_constant(9)]];";
  defines += "\n";
  defines += "constant uint output_row_stride [[function_constant(10)]];";
  defines += "\n";
  if (format != 0) {
    defines += "constant uint group_size [[function_constant(3)]];";
    defines += "\n";
    defines += "constant uint groups_per_row [[function_constant(4)]];";
    defines += "\n";
  }
  if (batched) {
    defines += "constant uint weights_batch_stride [[function_constant(5)]];";
    defines += "\n";
    defines += "constant uint vector_batch_stride [[function_constant(6)]];";
    defines += "\n";
    defines += "constant uint output_batch_stride [[function_constant(7)]];";
    defines += "\n";
    defines += "constant uint scale_batch_stride [[function_constant(8)]];";
    defines += "\n";
  }
  return defines;
}
