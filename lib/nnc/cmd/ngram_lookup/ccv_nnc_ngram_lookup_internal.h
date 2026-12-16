#ifndef GUARD_ccv_nnc_ngram_lookup_internal_h
#define GUARD_ccv_nnc_ngram_lookup_internal_h

#include "nnc/ccv_nnc.h"

// The FP32 bits of an E4M3FN value times its block's E8M0 scale, 2^(scale - 127). The product is exact: the
// value has at most 4 significant bits, so it only rounds past FP32's range, to infinity. 0x7f / 0xff and a
// scale of 255 are NaN, written as one quiet NaN. This library builds with -ffast-math, so the product is
// built from its bits rather than with a float multiply that may flush the subnormals of a scale of 0 (2^-127).
static inline uint32_t _ccv_nnc_ngram_lookup_f32(const uint8_t value, const uint8_t scale)
{
	if (scale == 255 || (value & 0x7f) == 0x7f)
		return 0x7fc00000u;
	const uint32_t sign = (uint32_t)(value >> 7) << 31;
	const int exponent = (value >> 3) & 15;
	const uint32_t mantissa = value & 7;
	// The value is significand * 2^power: (8 + m) * 2^(e - 10) when normal, m * 2^-9 when subnormal.
	const uint32_t significand = exponent ? 8 | mantissa : mantissa;
	if (!significand)
		return sign;
	const int power = (exponent ? exponent : 1) - 10 + (int)scale - 127;
	const int top = 31 - __builtin_clz(significand);
	const int unbiased = power + top;
	if (unbiased > 127)
		return sign | 0x7f800000u;
	if (unbiased >= -126)
		return sign | ((uint32_t)(unbiased + 127) << 23) | ((significand << (23 - top)) & 0x7fffffu);
	// A subnormal counts 2^-149; power is at least -136, so the shift keeps every bit.
	return sign | (significand << (power + 149));
}

// Round to nearest, ties to even, as Swift's and Metal's conversions do (ccv_float_to_half_precision truncates).
static inline uint16_t _ccv_nnc_ngram_lookup_f16(const uint32_t bits)
{
	const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
	const uint32_t magnitude = bits & 0x7fffffffu;
	if (magnitude > 0x7f800000u)
		return 0x7e00u;
	if (magnitude >= 0x477ff000u) // 65520 and above round to infinity.
		return sign | 0x7c00u;
	if (magnitude >= 0x38800000u) // 2^-14, the smallest normal.
		return sign | (uint16_t)((magnitude + 0xfffu + ((magnitude >> 13) & 1) - 0x38000000u) >> 13);
	const int exponent = (int)(magnitude >> 23);
	if (exponent < 102) // Below 2^-25, half the smallest subnormal.
		return sign;
	// In units of the smallest subnormal, 2^-24; rounding up from the largest subnormal gives the smallest normal.
	const uint32_t significand = (magnitude & 0x7fffffu) | 0x800000u;
	const int shift = 126 - exponent;
	const uint32_t quotient = significand >> shift;
	const uint32_t remainder = significand & ((1u << shift) - 1);
	const uint32_t half = 1u << (shift - 1);
	return sign | (uint16_t)(quotient + (remainder > half || (remainder == half && (quotient & 1))));
}

static inline uint16_t _ccv_nnc_ngram_lookup_bf16(const uint32_t bits)
{
	if ((bits & 0x7fffffffu) > 0x7f800000u)
		return 0x7fc0u;
	return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

static inline void _ccv_nnc_ngram_lookup_decode(const uint8_t* const values, const int head_dim, const int datatype, uint8_t* const destination)
{
	int j;
	const uint8_t* const scales = values + head_dim;
	if (datatype == CCV_32F)
	{
		uint32_t* const output = (uint32_t*)destination;
		for (j = 0; j < head_dim; j++)
			output[j] = _ccv_nnc_ngram_lookup_f32(values[j], scales[j / 32]);
	} else if (datatype == CCV_16F) {
		uint16_t* const output = (uint16_t*)destination;
		for (j = 0; j < head_dim; j++)
			output[j] = _ccv_nnc_ngram_lookup_f16(_ccv_nnc_ngram_lookup_f32(values[j], scales[j / 32]));
	} else {
		uint16_t* const output = (uint16_t*)destination;
		for (j = 0; j < head_dim; j++)
			output[j] = _ccv_nnc_ngram_lookup_bf16(_ccv_nnc_ngram_lookup_f32(values[j], scales[j / 32]));
	}
}

#endif
