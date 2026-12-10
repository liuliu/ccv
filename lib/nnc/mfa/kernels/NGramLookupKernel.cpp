#include "NGramLookupKernel.hpp"
#include "../ccv_nnc_mfa.hpp"
#include "CodeWriter.hpp"

NGramLookupKernel::NGramLookupKernel(NGramLookupKernelDescriptor descriptor, MTL::Device* const device) {
  outputFormat = descriptor.outputFormat;
  mode = descriptor.mode;

  threadgroupMemoryAllocation = 0;
  // The check runs as one threadgroup, so it decides for all the rows.
  threadgroupSize = MTL::Size(mode == NGramLookupMode::Check ? 256 : 128, 1, 1);
  source = mode == NGramLookupMode::Check ? createCheckSource() : createSource();

  auto string = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
  NS::Error* error = nil;
  library = NS::TransferPtr(device->newLibrary(string, nil, &error));
  CCV_NNC_MFA_CHECK_ERROR(error);
}

// One thread decodes 4 values of a row, as ccv_nnc_ngram_lookup_cpu_ref.c describes: a row is HeadDim E4M3FN
// bytes, then one E8M0 scale for each 32. Each value is encoded straight into the output's bits from its
// significand and exponent, so a scale of 0 (2^-127) does not depend on how fast math treats FP32 subnormals,
// and a product past the output's range is infinity and a NaN the one quiet NaN, as on the CPU. Indexed, row i
// reads the table at rows[i], and rows outside it decode to zeros; staged, the table holds row i at i.
std::string NGramLookupKernel::createSource() const noexcept {
  CodeWriter source;
  source += "#include <metal_stdlib>\nusing namespace metal;\n\n" + createConstants();
  source += R"(
// The bits of significand * 2^(power - 3), with a significand in [8, 15] or 0 for zero.
inline uint ngram_lookup_encode(uint sign, uint significand, int power) {
  const uint sign_bits = sign << SignShift;
  if (significand == 0)
    return sign_bits;
  if (power > ExponentBias)
    return sign_bits | InfinityBits;
  if (power >= 1 - ExponentBias)
    return sign_bits | (uint(power + ExponentBias) << MantissaBits) | ((significand & 7) << (MantissaBits - 3));
  // A subnormal counts 2^(1 - ExponentBias - MantissaBits), rounded to nearest even.
  const int shift = 1 - ExponentBias - power + 3 - int(MantissaBits);
  if (shift <= 0)
    return sign_bits | (significand << uint(-shift));
  if (shift > 4)
    return sign_bits;
  const uint quotient = significand >> uint(shift);
  const uint remainder = significand & ((1u << uint(shift)) - 1);
  const uint midpoint = 1u << uint(shift - 1);
  return sign_bits | (quotient + uint(remainder > midpoint || (remainder == midpoint && (quotient & 1) != 0)));
}

inline uint ngram_lookup_decode(uint value, uint scale) {
  if (scale == 255 || (value & 0x7f) == 0x7f)
    return NaNBits;
  const uint exponent = (value >> 3) & 15;
  const uint mantissa = value & 7;
  uint significand;
  int power;
  if (exponent != 0) {
    significand = 8 | mantissa;
    power = int(exponent) - 7;
  } else {
    // A subnormal, mantissa * 2^-9, normalized; a mantissa of 0 is zero.
    const uint top = 31 - clz(mantissa | 1);
    significand = mantissa << (3 - top);
    power = int(top) - 9;
  }
  return ngram_lookup_encode(value >> 7, significand, power + int(scale) - 127);
}

kernel void ngram_lookup(
  device const uchar *table [[buffer(0)]],)";
  const bool staged = mode == NGramLookupMode::Staged;
  if (!staged)
    source += "  device const int *rows [[buffer(1)]],";
  source += R"(  device output_t *embeddings [[buffer(2)]],
  constant uint &row_count [[buffer(3)]],
  uint index [[thread_position_in_grid]]
) {
  const uniform<uint> N = make_uniform(row_count);
  const uint i = index / ThreadsPerRow;
  if (i >= N)
    return;
  const uint column = (index - i * ThreadsPerRow) * 4;
  device vec<output_t, 4> *destination = (device vec<output_t, 4> *)(embeddings + i * HeadDim + column);)";
  if (staged) {
    source += "  device const uchar *source = table + ulong(i) * RowBytes;";
  } else {
    source += R"(  const uint row = uint(rows[i]);
  if (row >= TotalRows) {
    *destination = vec<output_t, 4>(0);
    return;
  }
  device const uchar *source = table + ulong(row) * RowBytes;)";
  }
  source += R"(  uchar4 values;
  if (RowBytes % 4 == 0)
    values = as_type<uchar4>(*(device const uint *)(source + column));
  else
    values = uchar4(source[column], source[column + 1], source[column + 2], source[column + 3]);
  const uint scale = source[HeadDim + column / 32];
  *destination = vec<output_t, 4>(
    output_t(ngram_lookup_decode(values.x, scale)), output_t(ngram_lookup_decode(values.y, scale)),
    output_t(ngram_lookup_decode(values.z, scale)), output_t(ngram_lookup_decode(values.w, scale)));
}
)";
  return source.ToString();
}

// One threadgroup compares the row IDs a FileBacked lookup staged early with the rows where the lookup runs:
// GPU work after the NGRAM_HASH may have written them. When the staged IDs are this generation's and every one
// matches, the GPU lets the decode go ahead itself and writes nothing. Otherwise it writes the rows it read after
// the staged IDs, through the system's coherence, and the worker stages those. The rows are only read, and the
// staged IDs stay as the worker wrote them.
std::string NGramLookupKernel::createCheckSource() const noexcept {
  CodeWriter source;
  source.SetValue("STAGED", std::to_string(CCV_NNC_MFA_NGRAM_LOOKUP_STAGED));
  source.SetValue("CHECKED", std::to_string(CCV_NNC_MFA_NGRAM_LOOKUP_CHECKED));
  source.SetValue("MISMATCH", std::to_string(CCV_NNC_MFA_NGRAM_LOOKUP_MISMATCH));
  source.SetValue("FINAL", std::to_string(CCV_NNC_MFA_NGRAM_LOOKUP_FINAL));
  source.SetValue("THREADS", std::to_string(threadgroupSize.width));
  // The system scope, as the fast fence spells it: the staged IDs, which the CPU wrote while the command buffer ran,
  // are read past any stale cache line, and the CPU sees the rows written for it and the words.
  source += R"(#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
#include <metal_stdlib>
#include <metal_atomic>
namespace metal {
constexpr constant metal::thread_scope thread_scope_system = static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
}
using namespace metal;

kernel void ngram_lookup_check(
  device const int *rows [[buffer(0)]],
  volatile coherent(system) device int *ids [[buffer(1)]],
  volatile coherent(system) device uint *words [[buffer(2)]],
  constant uint &row_count [[buffer(3)]],
  constant uint &generation [[buffer(4)]],
  uint thread_index [[thread_position_in_threadgroup]]
) {
  threadgroup atomic_uint differs;
  if (thread_index == 0)
    atomic_store_explicit(&differs, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bool differ = words[{{STAGED}}] != generation;
  for (uint i = thread_index; i < row_count && !differ; i += {{THREADS}})
    differ = rows[i] != ids[i];
  if (simd_any(differ) && simd_is_first())
    atomic_store_explicit(&differs, 1, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool mismatch = atomic_load_explicit(&differs, memory_order_relaxed) != 0;
  if (mismatch) {
    volatile coherent(system) device int *observed = ids + row_count;
    for (uint i = thread_index; i < row_count; i += {{THREADS}})
      observed[i] = rows[i];
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (thread_index != 0)
    return;
  if (mismatch)
    words[{{MISMATCH}}] = generation;
  else
    words[{{FINAL}}] = generation;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
  words[{{CHECKED}}] = generation;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
}
)";
  return source.ToString();
}

std::string NGramLookupKernel::createConstants() const noexcept {
  CodeWriter constants;
  switch (outputFormat) {
    case NGramLookupOutputFormat::FP32:
      constants.SetValue("OUTPUT_TYPE", "uint");
      constants.SetValue("SIGN_SHIFT", "31");
      constants.SetValue("MANTISSA_BITS", "23");
      constants.SetValue("EXPONENT_BIAS", "127");
      constants.SetValue("INFINITY_BITS", "0x7f800000");
      constants.SetValue("NAN_BITS", "0x7fc00000");
      break;
    case NGramLookupOutputFormat::FP16:
      constants.SetValue("OUTPUT_TYPE", "ushort");
      constants.SetValue("SIGN_SHIFT", "15");
      constants.SetValue("MANTISSA_BITS", "10");
      constants.SetValue("EXPONENT_BIAS", "15");
      constants.SetValue("INFINITY_BITS", "0x7c00");
      constants.SetValue("NAN_BITS", "0x7e00");
      break;
    case NGramLookupOutputFormat::BF16:
      constants.SetValue("OUTPUT_TYPE", "ushort");
      constants.SetValue("SIGN_SHIFT", "15");
      constants.SetValue("MANTISSA_BITS", "7");
      constants.SetValue("EXPONENT_BIAS", "127");
      constants.SetValue("INFINITY_BITS", "0x7f80");
      constants.SetValue("NAN_BITS", "0x7fc0");
      break;
  }
  constants += "typedef {{OUTPUT_TYPE}} output_t;";
  constants += "constant uint SignShift = {{SIGN_SHIFT}};";
  constants += "constant uint MantissaBits = {{MANTISSA_BITS}};";
  constants += "constant int ExponentBias = {{EXPONENT_BIAS}};";
  constants += "constant uint InfinityBits = {{INFINITY_BITS}};";
  constants += "constant uint NaNBits = {{NAN_BITS}};";
  constants += "constant uint HeadDim [[function_constant(0)]];";
  constants += "constant uint TotalRows [[function_constant(1)]];";
  constants += "constant uint RowBytes = HeadDim + HeadDim / 32;";
  constants += "constant uint ThreadsPerRow = HeadDim / 4;";
  return constants.ToString();
}
