#include "NGramLookupKernel.hpp"
#include "../ccv_nnc_mfa.hpp"
#include "CodeWriter.hpp"

NGramLookupKernel::NGramLookupKernel(NGramLookupKernelDescriptor descriptor, MTL::Device* const device) {
  outputFormat = descriptor.outputFormat;
  mode = descriptor.mode;

  threadgroupMemoryAllocation = 0;
  threadgroupSize = MTL::Size(128, 1, 1);
  source = mode == NGramLookupMode::Copy ? createCopySource() : createSource();

  auto string = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
  NS::Error* error = nil;
  library = NS::TransferPtr(device->newLibrary(string, nil, &error));
  CCV_NNC_MFA_CHECK_ERROR(error);
}

// One thread decodes 4 values of a row, as ccv_nnc_ngram_lookup_cpu_ref.c describes: a row is HeadDim E4M3FN
// bytes, then one E8M0 scale for each 32. Each value is encoded straight into the output's bits from its
// significand and exponent, so a scale of 0 (2^-127) does not depend on how fast math treats FP32 subnormals,
// and a product past the output's range is infinity and a NaN the one quiet NaN, as on the CPU. Indexed, row i
// reads the table at rows[i], and rows outside it decode to zeros.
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
  device const uchar *table [[buffer(0)]],
  device const int *rows [[buffer(1)]],
  device output_t *embeddings [[buffer(2)]],
  constant uint &row_count [[buffer(3)]],
  uint index [[thread_position_in_grid]]
) {
  const uniform<uint> N = make_uniform(row_count);
  const uint i = index / ThreadsPerRow;
  if (i >= N)
    return;
  const uint column = (index - i * ThreadsPerRow) * 4;
  device vec<output_t, 4> *destination = (device vec<output_t, 4> *)(embeddings + i * HeadDim + column);
  const uint row = uint(rows[i]);
  if (row >= TotalRows) {
    *destination = vec<output_t, 4>(0);
    return;
  }
  device const uchar *source = table + ulong(row) * RowBytes;
  uchar4 values;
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

std::string NGramLookupKernel::createCopySource() const noexcept {
  return R"(
#include <metal_stdlib>
using namespace metal;

kernel void ngram_lookup_copy(
  device const uint *source [[buffer(0)]],
  device uint *destination [[buffer(1)]],
  constant uint &word_count [[buffer(2)]],
  uint index [[thread_position_in_grid]]
) {
  if (index < word_count)
    destination[index] = source[index];
}
)";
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
