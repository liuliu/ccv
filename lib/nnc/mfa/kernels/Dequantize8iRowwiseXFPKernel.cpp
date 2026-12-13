#include "Dequantize8iRowwiseXKernel.hpp"
#include "Dequantize8iRowwiseXFPKernel.hpp"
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

static uint32_t compact_iq3s_grid_entry(const uint32_t value)
{
	uint32_t packed = 0;
	for (uint32_t lane = 0; lane < 4; ++lane) {
		const uint32_t v = (uint32_t)((value >> (lane * 8)) & 0xff);
		packed |= v << (lane * 4);
	}
	return packed;
}

static uint32_t compact_iq3xxs_grid_entry(const uint32_t value)
{
	uint32_t packed = 0;
	for (uint32_t lane = 0; lane < 4; ++lane) {
		const uint32_t v = (uint32_t)((value >> (lane * 8)) & 0xff);
		packed |= (v >> 2) << (lane * 4);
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


// IQ1_S / IQ1_M helpers. Like the IQ2 helpers, every packed-format kernel keeps
// its own copy of what it uses. The next time these need a change, factor the
// IQ1 and IQ2 logic out into shared code instead of editing each copy.
template<typename Transform>
static void append_iq1_grid(std::string& shader, const char* const type, const char* const name, Transform transform)
{
	shader += "constant ";
	shader += type;
	shader += " ";
	shader += name;
	shader += "[2048] = {";
	for (uint32_t i = 0; i < 2048; ++i) {
		if (i != 0)
			shader += ",";
		if ((i % 4) == 0)
			shader += "\n  ";
		shader += transform(ccv_nnc_8i_rowwise_packed_iq1_grid[i]);
	}
	shader += "\n};\n";
}

// decode_group(source, group_index, q8) writing the group's int8 values.
static std::string create_iq1_decode_group_source(const uint32_t format)
{
	std::string shader;
	append_iq1_grid(shader, "ushort", "iq1_grid", [](const uint16_t value) { return std::to_string(value); });
	shader += R"(
// The 64 bits starting `shift` (0...7) bits into p.
inline uint2 iq1_payload_bytes(device const uchar* p, const uint shift)
{
  const uint lo = (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
  const uint hi = (uint)p[4] | ((uint)p[5] << 8) | ((uint)p[6] << 16) | ((uint)p[7] << 24);
  // Shifting by 1 and then 31 - shift keeps every shift below 32, also for shift == 0.
  return uint2((lo >> shift) | ((hi << 1) << (31u - shift)), hi >> shift);
}

inline uint2 iq1_payload(device const uchar* data, const ulong bit)
{
  return iq1_payload_bytes(data + (bit >> 3), (uint)bit & 7u);
}
)";
	if ((format & CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK) == CCV_NNC_QX_8I_ROWWISE_IQ1_S)
		shader += R"(
struct iq1_unit {
  uint4 index;
  uint shifts;
  uint2 m;
};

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
)";
	shader += R"(
inline void iq1_decode_subgroup(const uint index, const bool negative, const int m, thread int* q8)
{
  const uint packed = iq1_grid[index];
  const int shift = negative ? -1 : 1;
  for (uint j = 0; j < 8; ++j)
    q8[j] = clamp(m * (8 * ((int)((packed >> (j * 2u)) & 3u) - 1) + shift), -127, 127);
}
)";
	shader += (format & CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK) == CCV_NNC_QX_8I_ROWWISE_IQ1_S ? R"(
inline void decode_group(device const uchar* source, const ulong group_index, thread int* q8)
{
  const iq1_unit unit = iq1s_unit(iq1_payload(source, group_index * 50ul));
  for (uint sg = 0; sg < 4; ++sg)
    iq1_decode_subgroup(unit.index[sg], (unit.shifts >> sg) & 1u, (int)unit.m.x, q8 + sg * 8);
}
)" : R"(
inline void decode_group(device const uchar* source, const ulong group_index, thread int* q8)
{
  const uint payload = iq1_payload(source, group_index * 28ul).x;
  const int m = (int)((payload >> 24) & 15u) + 1;
  iq1_decode_subgroup(payload & 2047u, (payload >> 11) & 1u, m, q8);
  iq1_decode_subgroup((payload >> 12) & 2047u, (payload >> 23) & 1u, m, q8 + 8);
}
)";
	return shader;
}
}

Dequantize8iRowwiseXFPKernel::Dequantize8iRowwiseXFPKernel(Dequantize8iRowwiseXFPKernelDescriptor descriptor, MTL::Device* const device)
{
	format = descriptor.format;
	memoryPrecision = descriptor.memoryPrecision;
	source = createSource();
	threadgroupSize = MTL::Size(256, 1, 1);

	auto string = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
	NS::Error* error = nil;
	library = NS::TransferPtr(device->newLibrary(string, nil, &error));
	CCV_NNC_MFA_CHECK_ERROR(error);
}

MTL::Size Dequantize8iRowwiseXFPKernel::gridSize(uint32_t groups, uint32_t groupSize) const noexcept
{
	// Each SIMD group recovers one H256 block; ordinary decode uses one
	// thread per packed group. Derive dispatch from the current descriptor.
	// TMCQ / FTQ uses 16 threads per tile (one per row segment), so 16 tiles per threadgroup.
	if (ccv_nnc_mfa_tiled_rate(format))
		return MTL::Size((groups + 15) / 16, 1, 1);
	const uint32_t groupsPerThreadgroup = (format & CCV_NNC_QX_8I_ROWWISE_HADAMARD_256) ? 8 * (256 / groupSize) : 256;
	return MTL::Size((groups + groupsPerThreadgroup - 1) / groupsPerThreadgroup, 1, 1);
}

std::string Dequantize8iRowwiseXFPKernel::createSource() const noexcept
{
	const uint32_t codec = format & CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK;
	std::string shader = createConstants() + "\n";
	if (const uint32_t rate = ccv_nnc_mfa_tiled_rate(format)) {
		const bool isFTQ = ccv_nnc_mfa_ftq_rate(format) != 0;
		// TMCQ / FTQ, the fallback for paths that take floating-point weights. Same thread mapping as the
		// int8 decode in Dequantize8iRowwiseXKernel.cpp: one thread per row segment (16 weights of one
		// row inside one tile), consecutive threads on consecutive tile columns of the same row.
		shader += R"(
#include <metal_stdlib>
using namespace metal;
)";
		shader += "constant constexpr uint Rate = " + std::to_string(rate) + ";\n";
		shader += "constant constexpr uint TileWords = Rate / 2;\n";
		shader += R"(
// The 32 bits of the little-endian pair (lo, hi) starting at bit o (0 <= o < 32).
// (hi << 1) << (31 - o) is hi << (32 - o) without an undefined 32-bit shift when o == 0.
inline uint tmcq_funnel(uint lo, uint hi, uint o)
{
  return (lo >> o) | ((hi << 1) << (31u - o));
}

// Lane index of count threads copies the weight's 512 int8 pairs into threadgroup half2 (int8
// values are exact in half), two pairs per 32-bit load. The caller adds the barrier.
inline void tmcq_codebook_load(threadgroup half2* table, device const uint* codebook, uint index, uint count)
{
  for (uint i = index; i < 256u; i += count)
  {
    const char4 pairs = as_type<char4>(codebook[i]);
    table[2u * i] = half2(pairs.xy);
    table[2u * i + 1u] = half2(pairs.zw);
  }
}
)";
		if (isFTQ) {
			shader += R"(
inline void tmcq_decode_row(device const uint* tile, uint r, thread int4* q, threadgroup const half2* table)
{
  const int words = int(TileWords);
  const int first = int(r * Rate + (Rate >> 3)) - 16;
  const int w = first >> 5; // -1 only for row 0
  const uint s0 = uint(first) & 31u;
  const int i0 = w < 0 ? w + words : w;
  const int i1 = w + 1 >= words ? w + 1 - words : w + 1;
  const int i2 = w + 2 >= words ? w + 2 - words : w + 2;
  const uint w0 = tile[i0];
  const uint w1 = tile[i1];
  const uint w2 = tile[i2];
  const uint a = tmcq_funnel(w0, w1, s0);
  const uint b = tmcq_funnel(w1, w2, s0);
  const ulong lo = ((ulong)b << 32) | a;
)";
			if (rate > 48) {
				shader += R"(  const int i3 = w + 3 >= words ? w + 3 - words : w + 3;
  const uint c3 = tmcq_funnel(w2, tile[i3], s0);
  const ulong hi = ((ulong)c3 << 32) | b;
)";
			} else {
				shader += "  const ulong hi = 0;\n";
			}
			shader += R"(  int c[16];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i)
  {
    const uint k = (((i + 1u) * Rate) >> 3) - (Rate >> 3);
    const uint state = (k <= 48u ? uint(lo >> k) : uint(hi >> (k - 32u))) & 0xffffu;
    const uint h = state * 0x83DCD12Du;
    uint packed = as_type<uint>(table[(h >> 16) & 511u]);
    packed ^= h & 0x80008000u;
    const char2 v = char2(as_type<half2>(packed));
    c[2u * i] = v.x;
    c[2u * i + 1u] = v.y;
  }
  q[0] = int4(c[0], c[1], c[2], c[3]);
  q[1] = int4(c[4], c[5], c[6], c[7]);
  q[2] = int4(c[8], c[9], c[10], c[11]);
  q[3] = int4(c[12], c[13], c[14], c[15]);
}
)";
		} else {
			shader += R"(
// int8 codes of row r (weights 16 r ... 16 r + 15) of a tile, as q[0 .. 3] = columns 0-3, ..., 12-15,
// the same as the int8 decode's tmcq_decode_row (see Dequantize8iRowwiseXKernel.cpp for the windows).
inline void tmcq_decode_row(device const uint* tile, uint r, thread int4* q, threadgroup const half2* table)
{
  const int words = int(TileWords);
  const int first = int(r * Rate + (Rate >> 4)) - 15;
  const int w = first >> 5; // -1 only for row 0
  const uint s0 = uint(first) & 31u;
  const int i0 = w < 0 ? w + words : w;
  const int i1 = w + 1 >= words ? w + 1 - words : w + 1;
  const int i2 = w + 2 >= words ? w + 2 - words : w + 2;
  const uint w0 = tile[i0];
  const uint w1 = tile[i1];
  const uint w2 = tile[i2];
  const uint a = tmcq_funnel(w0, w1, s0);
  const uint b = tmcq_funnel(w1, w2, s0);
  int c[16];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i)
  {
    const uint k = (((2u * i + 2u) * Rate) >> 4) - (Rate >> 4);
    const uint window = k + 15u <= 32u ? (a >> k) : ((a >> k) | (b << (32u - k)));
    const char2 v = char2(table[((window & 0x7fffu) * 0x83DCD12Du) >> 23]);
    c[2u * i] = v.x;
    c[2u * i + 1u] = v.y;
  }
  q[0] = int4(c[0], c[1], c[2], c[3]);
  q[1] = int4(c[4], c[5], c[6], c[7]);
  q[2] = int4(c[8], c[9], c[10], c[11]);
  q[3] = int4(c[12], c[13], c[14], c[15]);
}
)";
		}
		shader += R"(

kernel void dequantize_8i_rowwise_x_fp(
  device const uchar* source [[buffer(0)]],
  device uchar* destination [[buffer(1)]],
  device const real* scales [[buffer(2)]],
  device const uint* codebook [[buffer(3)]],

  uint3 tgid [[threadgroup_position_in_grid]],
  ushort lid [[thread_index_in_threadgroup]]
) {
  threadgroup half2 table[512];
  tmcq_codebook_load(table, codebook, lid, threadgroup_size);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint x = tgid.x * threadgroup_size + lid;
  // total_groups tiles of 16 segments each.
  if (x >= total_groups * 16u)
    return;
  const uint tiles_per_row = row_length >> 4;
  const uint row = x / tiles_per_row;
  const uint tc = x - row * tiles_per_row;
  const ulong tile_index = (ulong)(row >> 4) * tiles_per_row + tc;
  device const uint* tile = reinterpret_cast<device const uint*>(source) + tile_index * TileWords;
  int4 q[4];
  tmcq_decode_row(tile, row & 15u, q, table);
  const float scale = (float)scales[row];
  device vec<real, 4>* destination4 = reinterpret_cast<device vec<real, 4>*>(reinterpret_cast<device real*>(destination) + (ulong)row * row_length + (tc << 4));
  destination4[0] = vec<real, 4>(float4(q[0]) * scale);
  destination4[1] = vec<real, 4>(float4(q[1]) * scale);
  destination4[2] = vec<real, 4>(float4(q[2]) * scale);
  destination4[3] = vec<real, 4>(float4(q[3]) * scale);
}
)";
		return shader;
	}
	if (codec == CCV_NNC_QX_8I_ROWWISE_IQ2_XXS) {
		append_compact_grid(shader, "iq2xxs_grid", ccv_nnc_8i_rowwise_packed_iq2xxs_grid, 256, [](const uint16_t value) { return (uint32_t)value; });
		append_compact_grid(shader, "iq2xxs_ksigns", ccv_nnc_8i_rowwise_packed_iq2xxs_ksigns, 128, [](const uint8_t value) { return (uint32_t)value; });
	} else if (codec == CCV_NNC_QX_8I_ROWWISE_IQ2_S)
		append_compact_grid(shader, "iq2s_grid", ccv_nnc_8i_rowwise_packed_iq2s_grid, 1024, compact_iq2_grid_entry);
	else if (codec == CCV_NNC_QX_8I_ROWWISE_IQ2_XS)
		append_compact_grid(shader, "iq2xs_grid", ccv_nnc_8i_rowwise_packed_iq2xs_grid, 512, compact_iq2_grid_entry);
	else if (codec == CCV_NNC_QX_8I_ROWWISE_IQ3_S)
		append_compact_grid(shader, "iq3s_grid", ccv_nnc_8i_rowwise_packed_iq3s_grid, 512, compact_iq3s_grid_entry);
	else if (codec == CCV_NNC_QX_8I_ROWWISE_IQ3_XXS)
		append_compact_grid(shader, "iq3xxs_grid", ccv_nnc_8i_rowwise_packed_iq3xxs_grid, 256, compact_iq3xxs_grid_entry);

	shader += R"(
#include <metal_stdlib>
using namespace metal;
)";
	if (codec == CCV_NNC_QX_8I_ROWWISE_IQ1_S || codec == CCV_NNC_QX_8I_ROWWISE_IQ1_M)
		shader += create_iq1_decode_group_source(codec);

	if (codec == CCV_NNC_QX_8I_ROWWISE_Q6_K) {
		shader += R"(
inline ulong packed52_payload(device const uchar* data, const ulong group_index)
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
)";
	} else if (codec == CCV_NNC_QX_8I_ROWWISE_Q2_K || codec == CCV_NNC_QX_8I_ROWWISE_IQ2_S) {
			shader += R"(
inline ulong packed42_payload(device const uchar* data, const ulong group_index)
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
	} else if (codec == CCV_NNC_QX_8I_ROWWISE_IQ2_XS) {
		shader += R"(
inline uint packed21_payload(device const uchar* data, const ulong group_index)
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
	} else if (codec == CCV_NNC_QX_8I_ROWWISE_IQ3_XXS) {
		shader += R"(
inline uint packed28_payload(device const uchar* data, const ulong group_index)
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

	if (codec == CCV_NNC_QX_8I_ROWWISE_IQ2_XXS || codec == CCV_NNC_QX_8I_ROWWISE_IQ2_S || codec == CCV_NNC_QX_8I_ROWWISE_IQ2_XS) {
		shader += R"(
inline int iq2_value(constant uint* grid, const uint index, const uint lane)
{
  return (int)((((grid[index] >> (lane * 2)) & 3u) << 1) + 1u);
}
)";
	}
	if (codec == CCV_NNC_QX_8I_ROWWISE_IQ3_S) {
		shader += R"(
inline int iq3s_value(const uint index, const uint lane)
{
  return (int)((iq3s_grid[index] >> (lane * 4)) & 15u);
}
)";
	}
	if (codec == CCV_NNC_QX_8I_ROWWISE_IQ3_XXS) {
		shader += R"(
inline int iq3xxs_value(const uint index, const uint lane)
{
  return (int)((iq3xxs_grid[index] >> (lane * 4)) & 15u);
}
)";
	}

	switch (codec) {
			case CCV_NNC_QX_8I_ROWWISE_Q5_K:
				shader += R"(
inline void decode_group(device const uchar* source, const ulong group_index, thread int* q8)
{
  device const uchar* p = source + group_index * 11ul;
  const ulong lo =
    (ulong)p[0] |
    ((ulong)p[1] << 8) |
    ((ulong)p[2] << 16) |
    ((ulong)p[3] << 24) |
    ((ulong)p[4] << 32) |
    ((ulong)p[5] << 40) |
    ((ulong)p[6] << 48) |
    ((ulong)p[7] << 56);
  const uint hi =
    (uint)p[8] |
    ((uint)p[9] << 8) |
    ((uint)p[10] << 16);
  const int m = (int)((hi >> 16) & 7u) + 1;
  const int b = (int)((hi >> 19) & 31u) - 16;
  for (uint j = 0; j < 12; ++j)
    q8[j] = ((int)((lo >> (j * 5)) & 31ul) - 16) * m + b;
  q8[12] = ((int)(((lo >> 60) | ((ulong)hi << 4)) & 31ul) - 16) * m + b;
  q8[13] = ((int)((hi >> 1) & 31u) - 16) * m + b;
  q8[14] = ((int)((hi >> 6) & 31u) - 16) * m + b;
  q8[15] = ((int)((hi >> 11) & 31u) - 16) * m + b;
}
)";
				break;
			case CCV_NNC_QX_8I_ROWWISE_Q6_K:
				shader += R"(
inline int q6_signed_value(const uint q)
{
  return (q & 32u) ? (int)q - 64 : (int)q;
}

inline int q2_signed_value(const uint q)
{
  return (q & 2u) ? (int)q - 4 : (int)q;
}

inline void decode_group(device const uchar* source, const ulong group_index, thread int* q8)
{
  const ulong payload = packed52_payload(source, group_index);
  const int m = (int)((payload >> 48u) & 3ul) + 1;
  const int b = q2_signed_value((uint)((payload >> 50u) & 3ul));
  for (uint j = 0; j < 8; ++j)
    q8[j] = q6_signed_value((uint)((payload >> (j * 6u)) & 63ul)) * m + b;
}
)";
				break;
			case CCV_NNC_QX_8I_ROWWISE_MXFP4:
			case CCV_NNC_QX_8I_ROWWISE_NVFP4:
				shader += Dequantize8iRowwiseXKernel::createDecodeGroupSource(codec);
				break;
			case CCV_NNC_QX_8I_ROWWISE_Q4_K:
				shader += R"(
inline void decode_group(device const uchar* source, const ulong group_index, thread int* q8)
{
  device const uchar* p = source + group_index * 9ul;
  const int m = (int)(p[8] & 15u) + 1;
  const int b = (int)(p[8] >> 4) - 8;
  for (uint j = 0; j < 8; ++j) {
    const uint q = p[j];
    q8[j * 2] = ((int)(q & 15u) - 8) * m + b;
    q8[j * 2 + 1] = ((int)(q >> 4) - 8) * m + b;
  }
}
)";
			break;
		case CCV_NNC_QX_8I_ROWWISE_Q3_K:
			shader += R"(
inline void q3_values(const uint q, const uint base, const int m, const int b, thread int* q8)
{
  q8[base + 0] = ((int)(q & 7u) - 4) * m + b;
  q8[base + 1] = ((int)((q >> 3) & 7u) - 4) * m + b;
  q8[base + 2] = ((int)((q >> 6) & 7u) - 4) * m + b;
  q8[base + 3] = ((int)((q >> 9) & 7u) - 4) * m + b;
}

inline void decode_group(device const uchar* source, const ulong group_index, thread int* q8)
{
  device const uchar* p = source + group_index * 7ul;
  const uint lo =
    (uint)p[0] |
    ((uint)p[1] << 8) |
    ((uint)p[2] << 16) |
    ((uint)p[3] << 24);
  const uint hi =
    (uint)p[4] |
    ((uint)p[5] << 8) |
    ((uint)p[6] << 16);
  const int m = (int)((hi >> 16) & 31u) + 1;
  const int b = (((int)((hi >> 21) & 7u) - 4) << 1);
  q3_values(lo & 0xfffu, 0, m, b, q8);
  q3_values((lo >> 12) & 0xfffu, 4, m, b, q8);
  q3_values(((lo >> 24) | ((hi & 15u) << 8)) & 0xfffu, 8, m, b, q8);
  q3_values((hi >> 4) & 0xfffu, 12, m, b, q8);
}
)";
			break;
		case CCV_NNC_QX_8I_ROWWISE_Q2_K:
			shader += R"(
inline void decode_group(device const uchar* source, const ulong group_index, thread int* q8)
{
  const ulong payload = packed42_payload(source, group_index);
  const uint q = (uint)payload;
  const int m = (int)((payload >> 32) & 63u) + 1;
  const int z = (int)((payload >> 38) & 15u) << 3;
  for (uint j = 0; j < 16; ++j)
    q8[j] = (int)((q >> (j * 2)) & 3u) * m - z;
}
)";
			break;
		case CCV_NNC_QX_8I_ROWWISE_IQ2_S:
			shader += R"(
inline void decode_group(device const uchar* source, const ulong group_index, thread int* q8)
{
  const ulong payload = packed42_payload(source, group_index);
  const uint grid0 = (uint)(payload & 1023u);
  const uint grid1 = (uint)((payload >> 10) & 1023u);
  const uint signs = (uint)((payload >> 20) & 65535u);
  const int scale = (int)((payload >> 36) & 63u) + 1;
  for (uint j = 0; j < 8; ++j) {
    const int mag0 = min(iq2_value(iq2s_grid, grid0, j) * scale, 127);
    const int mag1 = min(iq2_value(iq2s_grid, grid1, j) * scale, 127);
    q8[j] = (signs & (1u << j)) ? -mag0 : mag0;
    q8[8 + j] = (signs & (1u << (8 + j))) ? -mag1 : mag1;
  }
}
)";
			break;
		case CCV_NNC_QX_8I_ROWWISE_IQ2_XS:
			shader += R"(
constant int q2_xs_scales[16] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32};

inline void decode_group(device const uchar* source, const ulong group_index, thread int* q8)
{
  const uint payload = packed21_payload(source, group_index);
  const uint grid0 = payload & 511u;
  const uint signs = (payload >> 9) & 255u;
  const int scale = q2_xs_scales[(payload >> 17) & 15u];
  for (uint j = 0; j < 8; ++j) {
    const int mag = min(iq2_value(iq2xs_grid, grid0, j) * scale, 127);
    q8[j] = (signs & (1u << j)) ? -mag : mag;
  }
}
)";
			break;
		case CCV_NNC_QX_8I_ROWWISE_IQ2_XXS:
			shader += R"(
constant int q2_xxs_scales[16] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32};

inline void decode_group(device const uchar* source, const ulong group_index, thread int* q8)
{
  device const uchar* p = source + group_index * 8ul;
  const uint sign_codes = (uint)p[4] | ((uint)p[5] << 8) | ((uint)p[6] << 16) | (((uint)p[7] & 15u) << 24);
  const int scale = q2_xxs_scales[p[7] >> 4];
  for (uint sg = 0; sg < 4; ++sg) {
    const uint grid = p[sg];
    const uint signs = iq2xxs_ksigns[(sign_codes >> (sg * 7u)) & 127u];
    for (uint j = 0; j < 8; ++j) {
      const uint lane = sg * 8u + j;
      const int mag = min(iq2_value(iq2xxs_grid, grid, j) * scale, 127);
      q8[lane] = (signs & (1u << j)) ? -mag : mag;
    }
  }
}
)";
			break;
		case CCV_NNC_QX_8I_ROWWISE_IQ3_S:
			shader += R"(
inline void decode_group(device const uchar* source, const ulong group_index, thread int* q8)
{
  device const uchar* p = source + group_index * 7ul;
  const uint grid0 = (uint)p[0] | (((uint)p[1] & 1u) << 8);
  const uint grid1 = ((uint)p[1] >> 1) | (((uint)p[2] & 3u) << 7);
  const uint grid2 = ((uint)p[2] >> 2) | (((uint)p[3] & 7u) << 6);
  const uint grid3 = ((uint)p[3] >> 3) | (((uint)p[4] & 15u) << 5);
  const uint signs = ((uint)p[4] >> 4) | ((uint)p[5] << 4) | (((uint)p[6] & 15u) << 12);
  const int scale = (int)(p[6] >> 4) + 1;
  for (uint sg = 0; sg < 4; ++sg) {
    const uint grid = sg == 0 ? grid0 : (sg == 1 ? grid1 : (sg == 2 ? grid2 : grid3));
    for (uint j = 0; j < 4; ++j) {
      const uint lane = sg * 4 + j;
      const int mag = min(iq3s_value(grid, j) * scale, 127);
      q8[lane] = (signs & (1u << lane)) ? -mag : mag;
    }
  }
}
)";
			break;
		case CCV_NNC_QX_8I_ROWWISE_IQ3_XXS:
			shader += R"(
inline void decode_group(device const uchar* source, const ulong group_index, thread int* q8)
{
  const uint payload = packed28_payload(source, group_index);
  const uint grid0 = payload & 255u;
  const uint grid1 = (payload >> 8) & 255u;
  const uint signs = (payload >> 16) & 255u;
  const int scale = (int)((payload >> 24) & 15u) + 1;
  for (uint j = 0; j < 4; ++j) {
    const int mag0 = min(iq3xxs_value(grid0, j) * scale, 127);
    const int mag1 = min(iq3xxs_value(grid1, j) * scale, 127);
    q8[j] = (signs & (1u << j)) ? -mag0 : mag0;
    q8[4 + j] = (signs & (1u << (4 + j))) ? -mag1 : mag1;
  }
}
)";
			break;
		default:
			break;
	}

	if (format & CCV_NNC_QX_8I_ROWWISE_HADAMARD_256) {
		shader += R"(
// H256 is symmetric and self-inverse. Recover logical weights directly
// from decoded integers, with one rounding after the transform and row scale.
// One SIMD group handles 256 values; no intermediate device buffer is needed.
kernel void dequantize_8i_rowwise_x_fp(
  device const uchar* source [[buffer(0)]],
  device real* destination [[buffer(1)]],
  device const real* scales [[buffer(2)]],
  uint tgid [[threadgroup_position_in_grid]],
  ushort sgid [[simdgroup_index_in_threadgroup]],
  ushort lane [[thread_index_in_simdgroup]])
{
  const uint block = tgid * 8 + sgid;
  const uint groups_per_block = 256 / group_size;
  if (block >= total_groups / groups_per_block)
    return;
  const uint row = block / (row_length / 256);
  float4 x[2];
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 2; ++j) {
    const uint col = j * 128 + lane * 4;
    int q8[32];
    decode_group(source, block * groups_per_block + col / group_size, q8);
    const uint offset = col % group_size;
    float4 v = float4(q8[offset], q8[offset + 1], q8[offset + 2], q8[offset + 3]);
    v = (v.x + v.y + v.z + v.w) - 2.0f * v.wzyx;
    #pragma clang loop unroll(full)
    for (ushort stride = 1; stride <= 4; stride *= 4) {
      const float4 peer = simd_shuffle_xor(v, stride);
      v = (v + peer) + simd_shuffle_xor(v - peer, ushort(stride * 2));
    }
    x[j] = v;
  }
  const float4 sum = x[0] + x[1];
  const float4 diff = simd_shuffle_xor(x[0] - x[1], 16);
  const float scale = float(scales[row]) * (1.0f / 16.0f);
  const ulong offset = (ulong)block * 256 + lane * 4;
  *reinterpret_cast<device vec<real, 4>*>(destination + offset) = vec<real, 4>((sum + diff) * scale);
  *reinterpret_cast<device vec<real, 4>*>(destination + offset + 128) = vec<real, 4>((sum - diff) * scale);
}
)";
	} else {
		shader += R"(
kernel void dequantize_8i_rowwise_x_fp(
  device const uchar* source [[buffer(0)]],
  device uchar* destination [[buffer(1)]],
  device const real* scales [[buffer(2)]],

  uint3 tgid [[threadgroup_position_in_grid]],
  ushort lid [[thread_index_in_threadgroup]]
) {
  const uint x = tgid.x * threadgroup_size + lid;
  if (x >= total_groups)
    return;
  const uint row = x / groups_per_row;
  const uint group = x - row * groups_per_row;
  const uint col_base = group * group_size;
  const ulong destination_offset = (ulong)row * row_length + col_base;
)";
		if (codec == CCV_NNC_QX_8I_ROWWISE_IQ2_XXS || codec == CCV_NNC_QX_8I_ROWWISE_IQ1_S || codec == CCV_NNC_QX_8I_ROWWISE_MXFP4)
			shader += "  int q8[32] = {0};\n";
		else
			shader += "  int q8[16] = {0};\n";
		shader += R"(
  decode_group(source, x, q8);
  device real* destination_d = reinterpret_cast<device real*>(destination);
  const real scale = scales[row];
  for (uint j = 0; j < group_size; ++j) {
    if (col_base + j < row_length)
      destination_d[destination_offset + j] = (real)q8[j] * scale;
  }
}
)";
	}
	return shader;
}

std::string Dequantize8iRowwiseXFPKernel::createConstants() const noexcept
{
	std::string defines = "";
	if (memoryPrecision == GEMMOperandPrecision::FP32)
		defines += "typedef float real;\n";
	else if (memoryPrecision == GEMMOperandPrecision::BF16)
		defines += "typedef bfloat real;\n";
	else
		defines += "typedef half real;\n";
	defines += "constant ushort threadgroup_size = 256;\n";
	defines += "constant uint row_length [[function_constant(0)]];\n";
	defines += "constant uint group_size [[function_constant(1)]];\n";
	defines += "constant uint groups_per_row [[function_constant(2)]];\n";
	defines += "constant uint total_groups [[function_constant(6)]];\n";
	return defines;
}
