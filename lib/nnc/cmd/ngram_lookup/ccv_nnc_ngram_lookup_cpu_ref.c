#include "ccv.h"
#include "ccv_internal.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "nnc/ccv_nnc_internal.h"

// The FP32 bits of an E4M3FN value times its block's E8M0 scale, 2^(scale - 127). The product is exact: the
// value has at most 4 significant bits, so it only rounds past FP32's range, to infinity. 0x7f / 0xff and a
// scale of 255 are NaN, written as one quiet NaN. This library builds with -ffast-math, so the product is
// built from its bits rather than with a float multiply that may flush the subnormals of a scale of 0 (2^-127).
static uint32_t _ccv_nnc_ngram_lookup_f32(const uint8_t value, const uint8_t scale)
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
static uint16_t _ccv_nnc_ngram_lookup_f16(const uint32_t bits)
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

static uint16_t _ccv_nnc_ngram_lookup_bf16(const uint32_t bits)
{
	if ((bits & 0x7fffffffu) > 0x7f800000u)
		return 0x7fc0u;
	return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

// Each row of the table is head_dim E4M3FN bytes followed by head_dim / 32 E8M0 scales, one for each 32 values,
// as DeepSeek 4.1's Engram stores it. Each of the rows decodes its row of the table into head_dim values; a row
// outside the table decodes to zeros.
static int _ccv_nnc_ngram_lookup_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (input_size != 2 || output_size != 1)
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_tensor_view_t* const table = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const rows = (const ccv_nnc_tensor_view_t*)inputs[1];
	ccv_nnc_tensor_view_t* const embeddings = (ccv_nnc_tensor_view_t*)outputs[0];
	const int head_dim = cmd.info.ngram_lookup.head_dim;
	if (head_dim < 32 || (head_dim % 32) != 0)
		return CCV_NNC_EXEC_INVALID;
	const int datatype = embeddings->info.datatype;
	if (table->info.datatype != CCV_8U || rows->info.datatype != CCV_32S ||
		(datatype != CCV_32F && datatype != CCV_16F && datatype != CCV_16BF))
		return CCV_NNC_EXEC_INVALID;
	if (!CCV_IS_TENSOR_CONTIGUOUS(table) || !CCV_IS_TENSOR_CONTIGUOUS(rows) || !CCV_IS_TENSOR_CONTIGUOUS(embeddings))
		return CCV_NNC_EXEC_INVALID;
	const int row_bytes = head_dim + head_dim / 32;
	const int table_nd = ccv_nnc_tensor_nd(table->info.dim);
	const size_t N = ccv_nnc_tensor_count(rows->info);
	if (table_nd < 1 || table->info.dim[table_nd - 1] != row_bytes || ccv_nnc_tensor_count(embeddings->info) != N * head_dim)
		return CCV_NNC_EXEC_INVALID;
	const size_t total_rows = ccv_nnc_tensor_count(table->info) / row_bytes;
	const uint8_t* const table_data = table->data.u8;
	const int32_t* const rows_data = rows->data.i32;
	size_t i;
	int j;
	for (i = 0; i < N; i++)
	{
		const int32_t row = rows_data[i];
		const int valid = row >= 0 && (size_t)row < total_rows;
		const uint8_t* const values = table_data + (valid ? (size_t)row * row_bytes : 0);
		const uint8_t* const scales = values + head_dim;
		if (datatype == CCV_32F)
		{
			uint32_t* const output = (uint32_t*)embeddings->data.f32 + i * head_dim;
			for (j = 0; j < head_dim; j++)
				output[j] = valid ? _ccv_nnc_ngram_lookup_f32(values[j], scales[j / 32]) : 0;
		} else if (datatype == CCV_16F) {
			uint16_t* const output = (uint16_t*)embeddings->data.f16 + i * head_dim;
			for (j = 0; j < head_dim; j++)
				output[j] = valid ? _ccv_nnc_ngram_lookup_f16(_ccv_nnc_ngram_lookup_f32(values[j], scales[j / 32])) : 0;
		} else {
			uint16_t* const output = (uint16_t*)embeddings->data.f16 + i * head_dim;
			for (j = 0; j < head_dim; j++)
				output[j] = valid ? _ccv_nnc_ngram_lookup_bf16(_ccv_nnc_ngram_lookup_f32(values[j], scales[j / 32])) : 0;
		}
	}
	return CCV_NNC_EXEC_SUCCESS;
}

static int _ccv_nnc_ngram_lookup_back(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	return CCV_NNC_EXEC_INVALID;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_NGRAM_LOOKUP_FORWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_8U | CCV_32S | CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_ngram_lookup_forw;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_NGRAM_LOOKUP_BACKWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_8U | CCV_32S | CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_ngram_lookup_back;
}
