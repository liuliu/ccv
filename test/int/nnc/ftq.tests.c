#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include "3rdparty/dsfmt/dSFMT.h"
#include "3rdparty/sqlite3/sqlite3.h"
#include "nnc/ccv_nnc_trellis_builtin_table.inc"
#include <float.h>
#include <math.h>
#include <string.h>

TEST_SETUP()
{
	ccv_nnc_init();
}

static int _test_ftq_format_at(const int index)
{
	return CCV_NNC_QX_8I_ROWWISE_FTQ_N16 + index;
}

static int _test_ftq_bit(const uint8_t* const data, const size_t bit)
{
	return (data[bit / 8] >> (bit % 8)) & 1;
}

// Independent reference from the static-rate FTQ (L = 16, FOLD and COSET64) definition:
// Pair j (weights 2j, 2j + 1) reads the 16-bit LSB-first window ending at E_j = ((j + 1) * n) / 8,
// wrapping inside the tile's T = 16 * n bits; h = state * 0x83DCD12D; k = (h >> 16) & 511;
// bit 15 flips q0, bit 31 flips q1.
static int _test_ftq_q8(const int8_t* const base_table, const uint32_t state, const int parity, const int coset64)
{
	const uint32_t h = (uint32_t)((uint64_t)(state & 0xffffu) * 0x83DCD12Dull);
	const uint32_t k = (h >> 16) & 511u;
	const int base = base_table[2 * k + parity];
	const int neg = parity ? (int)(h >> 31) : (int)((h >> 15) & 1u);
	if (!coset64)
		return neg ? -base : base;
	const int offsets[] = { -3, -1, 1, 3 };
	const int delta = base / 8;
	const int magnitude = (h & (1u << (29 + parity))) ? base + delta : base - delta;
	const int offset = offsets[(h >> (25 + 2 * parity)) & 3u];
	return ccv_clamp((neg ? -magnitude : magnitude) + offset, -127, 127);
}

static void _test_ftq_decode_table(const uint8_t* const payload, const int rows, const int cols, const int n, const int coset64, const int8_t* const base_table, int* const q8)
{
	const int T = 16 * n;
	const int tile_cols = cols / 16;
	int g, j, b;
	for (g = 0; g < (rows / 16) * tile_cols; g++)
	{
		const int tr = g / tile_cols, tc = g % tile_cols;
		for (j = 0; j < 128; j++)
		{
			const int end = ((j + 1) * n) / 8;
			uint32_t state = 0;
			for (b = 0; b < 16; b++)
			{
				const int p = ((end - 16 + b) % T + T) % T;
				state |= (uint32_t)_test_ftq_bit(payload, (size_t)g * T + p) << b;
			}
			const int t0 = 2 * j;
			const int row = tr * 16 + t0 / 16;
			const int col = tc * 16 + t0 % 16;
			q8[row * cols + col] = _test_ftq_q8(base_table, state, 0, coset64);
			q8[row * cols + col + 1] = _test_ftq_q8(base_table, state, 1, coset64);
		}
	}
}

static void _test_ftq_decode(const uint8_t* const data, const int rows, const int cols, const int n, const int coset64, int* const q8)
{
	_test_ftq_decode_table(data + 1024, rows, cols, n, coset64, (const int8_t*)data, q8);
}

static size_t _test_ftq_scale_offset(const int rows, const int cols, const int n)
{
	const size_t payload = ((size_t)(rows / 16) * (cols / 16) * 16 * n + 7) / 8;
	return 1024 + ((payload + 127) & ~(size_t)127);
}

static void _test_ftq_builtin_base(int8_t base[1024])
{
	int i;
	for (i = 0; i < 1024; i++)
	{
		const int v = ccv_nnc_trellis_builtin_table[i];
		base[i] = (int8_t)(v < 0 ? -v : v);
	}
}

static double _test_ftq_load_scale(const uint8_t* const scales, const int datatype, const int i)
{
	float v;
	if (datatype == CCV_16F)
	{
		ccv_half_precision_to_float((const uint16_t*)scales + i, &v, 1);
		return v;
	} else if (datatype == CCV_16BF) {
		ccv_bfloat_to_float((const uint16_t*)scales + i, &v, 1);
		return v;
	} else if (datatype == CCV_32F)
		return ((const float*)scales)[i];
	return ((const double*)scales)[i];
}

static void _test_ftq_to_double(const void* const data, const int datatype, const int count, double* const out)
{
	int i;
	for (i = 0; i < count; i++)
	{
		float v;
		if (datatype == CCV_16F)
			ccv_half_precision_to_float((const uint16_t*)data + i, &v, 1), out[i] = v;
		else if (datatype == CCV_16BF)
			ccv_bfloat_to_float((const uint16_t*)data + i, &v, 1), out[i] = v;
		else if (datatype == CCV_32F)
			out[i] = ((const float*)data)[i];
		else
			out[i] = ((const double*)data)[i];
	}
}

static void _test_ftq_from_float(const float* const values, const int datatype, const int count, void* const out)
{
	int i;
	if (datatype == CCV_16F)
		ccv_float_to_half_precision(values, (uint16_t*)out, count);
	else if (datatype == CCV_16BF)
		ccv_float_to_bfloat(values, (uint16_t*)out, count);
	else if (datatype == CCV_32F)
		memcpy(out, values, sizeof(float) * count);
	else
		for (i = 0; i < count; i++)
			((double*)out)[i] = values[i];
}

static void _test_ftq_values(dsfmt_t* const dsfmt, float* const values, const int rows, const int cols)
{
	int i, j;
	for (i = 0; i < rows; i++)
	{
		const double row_scale = 0.02 * (1 + i % 5);
		for (j = 0; j < cols; j++)
		{
			double v = 0;
			int k;
			for (k = 0; k < 4; k++)
				v += dsfmt_genrand_open_close(dsfmt) - 0.5;
			if ((i * 131 + j * 17) % 251 == 0)
				v *= 6;
			values[i * cols + j] = (float)(v * row_scale);
		}
	}
}

static double _test_ftq_sse(const float* const x, const float* const xhat, const int count)
{
	double sse = 0;
	int i;
	for (i = 0; i < count; i++)
	{
		const double d = (double)x[i] - xhat[i];
		sse += d * d;
	}
	return sse;
}

TEST_CASE("FTQ codec enum layout and helpers")
{
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_N16, CCV_NNC_QX_8I_ROWWISE_TMCQ_N32 + 1, "FTQ_N16 follows TMCQ_N32");
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_N88, CCV_NNC_QX_8I_ROWWISE_FTQ_N16 + 36, "FTQ covers 37 rates n = 16..88");
	int f;
	for (f = 0; f < 37; f++)
	{
		const int format = _test_ftq_format_at(f);
		const int rate = 16 + 2 * f;
		REQUIRE(ccv_nnc_8i_rowwise_x_is_ftq(format), "format %d is FTQ", format);
		REQUIRE(ccv_nnc_8i_rowwise_x_is_tiled(format), "format %d is tiled", format);
		REQUIRE(!ccv_nnc_8i_rowwise_x_is_tmcq(format), "format %d is not TMCQ", format);
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_rate(format), rate, "rate matches for format %d", format);
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_codebook_size(format), 1024, "codebook is 1024 bytes");
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_group_size(format), 256, "tile holds 256 weights");
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_group_bits(format), 16 * rate, "tile bits equal 16 * rate");
	}
	REQUIRE(!ccv_nnc_8i_rowwise_x_is_ftq(CCV_NNC_QX_8I_ROWWISE_TMCQ_N32), "TMCQ_N32 is not FTQ");
	REQUIRE(!ccv_nnc_8i_rowwise_x_is_ftq(CCV_NNC_QX_8I_ROWWISE_FTQ_N88 + 1), "code past FTQ_N88 is not FTQ");
}

TEST_CASE("FTQ CPU decode matches independent reference across all 37 rates n = 16..88")
{
	const int shapes[][2] = { { 16, 16 }, { 32, 48 }, { 32, 272 } };
	int8_t builtin_base[1024];
	_test_ftq_builtin_base(builtin_base);
	int s, f, i;
	for (s = 0; s < 3; s++)
	{
		const int rows = shapes[s][0];
		const int cols = shapes[s][1];
		const int count = rows * cols;
		int* const q8 = ccmalloc(sizeof(int) * count);
		float* const expected = ccmalloc(sizeof(float) * count);
		float* const actual = ccmalloc(sizeof(float) * count);
		for (f = 0; f < 37; f++)
		{
			const int format = _test_ftq_format_at(f);
			const int n = ccv_nnc_8i_rowwise_x_ftq_rate(format);
			const size_t scale_offset = _test_ftq_scale_offset(rows, cols, n);
			const size_t size = scale_offset + rows * sizeof(float);
			REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(format, CCV_32F, count, cols), size, "size matches for n = %d (%dx%d)", n, rows, cols);
			REQUIRE_EQ(ccv_nnc_tensor_data_size_without_padding(ccv_nnc_tensor_8i_rowwise_x(CPU_TENSOR_NHWC(32F, rows, cols), format)), size, "tensor size matches for n = %d (%dx%d)", n, rows, cols);
			uint8_t* const packed = cccalloc(size, 1);
			memcpy(packed, builtin_base, 1024);
			const size_t tile_bytes = 2 * n;
			const size_t payload_bytes = (size_t)(rows / 16) * (cols / 16) * tile_bytes;
			for (i = 0; i < (int)payload_bytes; i++)
				packed[1024 + i] = (uint8_t)(((i / tile_bytes) * 37 + (i % tile_bytes) * 11) ^ 0x5a);
			for (i = 0; i < rows; i++)
				((float*)(packed + scale_offset))[i] = (i % 2 ? -1 : 1) * (i + 1) / 64.f;
			_test_ftq_decode(packed, rows, cols, n, 0, q8);
			for (i = 0; i < count; i++)
				expected[i] = (float)((double)((float*)(packed + scale_offset))[i / cols] * q8[i]);
			ccv_nnc_dequantize_8i_rowwise_x(packed, CCV_32F, CCV_TENSOR_CPU_MEMORY, size, cols, format, actual, count);
			REQUIRE_ARRAY_EQ(float, expected, actual, count, "FTQ decode matches for n = %d (%dx%d)", n, rows, cols);
			// Zero payload selects state 0 -> h = 0 -> pair 0 with positive signs (+base[0], +base[1]).
			memset(packed + 1024, 0, payload_bytes);
			ccv_nnc_dequantize_8i_rowwise_x(packed, CCV_32F, CCV_TENSOR_CPU_MEMORY, size, cols, format, actual, count);
			for (i = 0; i < count; i++)
				expected[i] = (float)((double)((float*)(packed + scale_offset))[i / cols] * builtin_base[i % 2]);
			REQUIRE_ARRAY_EQ(float, expected, actual, count, "zero payload decodes to pair 0 with positive signs for n = %d", n);
			ccfree(packed);
		}
		ccfree(actual);
		ccfree(expected);
		ccfree(q8);
	}
}

static void _test_ftq_random_decode(const int coset64, int* const __case_result__)
{
	enum { rows = 48, cols = 272, count = rows * cols };
	const int datatypes[4] = { CCV_16F, CCV_16BF, CCV_32F, CCV_64F };
	const int first_format = coset64 ? CCV_NNC_QX_8I_ROWWISE_FTQ_COSET64_N16 : CCV_NNC_QX_8I_ROWWISE_FTQ_N16;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 7331);
	int* const q8 = ccmalloc(sizeof(int) * count);
	uint8_t* const decoded = ccmalloc(sizeof(double) * count);
	uint8_t* const expected = ccmalloc(sizeof(double) * count);
	int n, d, i;
	for (n = 16; n <= 88; n += 2)
	{
		const int format = first_format + (n - 16) / 2;
		const size_t scale_offset = _test_ftq_scale_offset(rows, cols, n);
		for (d = 0; d < 4; d++)
		{
			const size_t size = ccv_nnc_8i_rowwise_x_data_size(format, datatypes[d], count, cols);
			REQUIRE_EQ(size, scale_offset + rows * CCV_GET_DATA_TYPE_SIZE(datatypes[d]), "size matches");
			uint8_t* const packed = ccmalloc(size);
			// Non-negative fold base pairs in 0..127 with frequent 0s to exercise sign negation of zero.
			for (i = 0; i < 1024; i++)
				packed[i] = (i % 7 == 0) ? 0 : (uint8_t)(dsfmt_genrand_uint32(&dsfmt) & 0x7f);
			for (i = 1024; i < (int)scale_offset; i++)
				packed[i] = (uint8_t)(dsfmt_genrand_uint32(&dsfmt) & 0xff);
			float scale_f[rows];
			for (i = 0; i < rows; i++)
				scale_f[i] = (float)(dsfmt_genrand_open_close(&dsfmt) - 0.5) / 8;
			_test_ftq_from_float(scale_f, datatypes[d], rows, packed + scale_offset);
			_test_ftq_decode(packed, rows, cols, n, coset64, q8);
			for (i = 0; i < count; i++)
			{
				const double v = _test_ftq_load_scale(packed + scale_offset, datatypes[d], i / cols) * q8[i];
				const float vf = (float)v;
				if (datatypes[d] == CCV_64F)
					((double*)expected)[i] = v;
				else
					_test_ftq_from_float(&vf, datatypes[d], 1, expected + i * CCV_GET_DATA_TYPE_SIZE(datatypes[d]));
			}
			ccv_nnc_dequantize_8i_rowwise_x(packed, datatypes[d], CCV_TENSOR_CPU_MEMORY, size, cols, format, decoded, count);
			REQUIRE_ARRAY_EQ(uint8_t, expected, decoded, count * CCV_GET_DATA_TYPE_SIZE(datatypes[d]), "FTQ random table decodes bit-for-bit for n = %d, datatype %d", n, d);
			ccfree(packed);
		}
	}
	ccfree(expected);
	ccfree(decoded);
	ccfree(q8);
}

TEST_CASE("FTQ CPU decode with random fold tables and zero entries matches bit for bit in all precisions")
{
	_test_ftq_random_decode(0, __case_result__);
}

TEST_CASE("FTQ COSET64 CPU decode matches the reference at all 37 rates in all precisions")
{
	_test_ftq_random_decode(1, __case_result__);
}

TEST_CASE("FTQ COSET64 applies the offset after the sign and clamps both components")
{
	// At n = 64 each pair advances one byte. The odd pairs below read states 0, 9, 17 and 18.
	const int format = CCV_NNC_QX_8I_ROWWISE_FTQ_COSET64_N64;
	ccv_nnc_tensor_t* const packed = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(CPU_TENSOR_NHWC(32F, 16, 16), format), 0);
	memset(packed->data.u8, 127, 1024);
	packed->data.u8[0] = 0;
	packed->data.u8[1] = 15;
	const uint8_t payload[128] = { 0, 0, 9, 0, 17, 0, 18, 0 };
	memcpy(packed->data.u8 + 1024, payload, sizeof(payload));
	int i;
	for (i = 0; i < 16; i++)
		packed->data.f32[(1024 + sizeof(payload)) / sizeof(float) + i] = 1;
	float decoded[256];
	ccv_nnc_dequantize_8i_rowwise_x(packed->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, ccv_nnc_tensor_data_size_without_padding(packed->info), 16, format, decoded, 256);
	const float expected[] = { -3, 11, 127, -115, -115, -127, -111, 127 };
	for (i = 0; i < 4; i++)
		REQUIRE_ARRAY_EQ(float, expected + 2 * i, decoded + 4 * i + 2, 2, "COSET64 pair %d", 2 * i + 1);
	ccv_nnc_tensor_free(packed);
}

TEST_CASE("FTQ COSET64 uses the FTQ layout and rejects quantization without modifying output")
{
	enum { rows = 16, cols = 256, count = rows * cols };
	const float values[count] = {0};
	uint8_t output[count];
	memset(output, 0xa5, sizeof(output));
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_COSET64_N88, CCV_NNC_QX_8I_ROWWISE_FTQ_COSET64_N16 + 36, "COSET64 has 37 rates");
	REQUIRE(!ccv_nnc_8i_rowwise_x_is_ftq(CCV_NNC_QX_8I_ROWWISE_MXFP4), "MXFP4 is outside both FTQ ranges");
	int i;
	for (i = 0; i < 37; i++)
	{
		const int format = CCV_NNC_QX_8I_ROWWISE_FTQ_COSET64_N16 + i;
		const int fold = _test_ftq_format_at(i);
		REQUIRE(ccv_nnc_8i_rowwise_x_is_ftq_coset64(format), "COSET64 format %d recognized", format);
		REQUIRE(!ccv_nnc_8i_rowwise_x_is_ftq_coset64(fold), "ordinary FTQ must retain its original mapping");
		REQUIRE(ccv_nnc_8i_rowwise_x_is_tiled(format), "COSET64 is tiled");
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_rate(format), 16 + 2 * i, "COSET64 rate matches");
		const size_t size = ccv_nnc_8i_rowwise_x_data_size(fold, CCV_32F, count, cols);
		REQUIRE_EQ(ccv_nnc_tensor_data_size_without_padding(ccv_nnc_tensor_8i_rowwise_x(CPU_TENSOR_NHWC(32F, rows, cols), format)), size, "same storage as FTQ");
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(format | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, CCV_32F, count, cols), 0, "H256 rejected");
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(format, CCV_32F, 15 * cols, cols), 0, "partial tile rejected");
		REQUIRE(size <= sizeof(output), "buffer must be large enough for a valid encoding");
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(values, CCV_32F, CCV_TENSOR_CPU_MEMORY, count, cols, format, 0, 0, 0, 0, output, size), 0, "COSET64 is decode only");
	}
	for (i = 0; i < (int)sizeof(output); i++)
		REQUIRE_EQ(output[i], 0xa5, "rejected quantization leaves output untouched");
}

TEST_CASE("FTQ quantize then dequantize improves monotonically across n = 16..88")
{
	enum { rows = 16, cols = 256, count = rows * cols };
	const int rates[] = { 16, 24, 30, 48, 50, 58, 64, 66, 76, 88 };
	const double bounds[] = { 0.30, 0.19, 0.14, 0.06, 0.055, 0.04, 0.03, 0.028, 0.02, 0.015 };
	int8_t builtin_base[1024];
	_test_ftq_builtin_base(builtin_base);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 2029);
	float* const values = ccmalloc(sizeof(float) * count);
	float* const decoded = ccmalloc(sizeof(float) * count);
	_test_ftq_values(&dsfmt, values, rows, cols);
	double energy = 0;
	int i, r;
	for (i = 0; i < count; i++)
		energy += (double)values[i] * values[i];
	double previous = DBL_MAX;
	for (r = 0; r < (int)(sizeof(rates) / sizeof(rates[0])); r++)
	{
		const int n = rates[r];
		const int format = CCV_NNC_QX_8I_ROWWISE_FTQ_N16 + (n - 16) / 2;
		const size_t size = ccv_nnc_8i_rowwise_x_data_size(format, CCV_32F, count, cols);
		uint8_t* const packed = ccmalloc(size + 16);
		memset(packed, 0xa5, size + 16);
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(values, CCV_32F, CCV_TENSOR_CPU_MEMORY, count, cols, format, 0, 0, 0, 0, packed, size - 1), 0, "short buffer rejected");
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(values, CCV_32F, CCV_TENSOR_CPU_MEMORY, count, cols, format, 0, 0, 0, 0, packed, size), size, "quantize succeeds for n = %d", n);
		REQUIRE_EQ(memcmp(packed, builtin_base, 1024), 0, "quantizer writes non-negative base table at byte 0");
		for (i = 0; i < 16; i++)
			REQUIRE_EQ(packed[size + i], 0xa5, "guard bytes intact");
		ccv_nnc_dequantize_8i_rowwise_x(packed, CCV_32F, CCV_TENSOR_CPU_MEMORY, size, cols, format, decoded, count);
		const double relative = _test_ftq_sse(values, decoded, count) / energy;
		printf("\n\tFTQ n = %d relative error %.6f", n, relative);
		REQUIRE(relative < bounds[r], "FTQ n = %d relative error %g within %g", n, relative, bounds[r]);
		REQUIRE(relative <= previous, "FTQ error does not increase as rate rises (%g vs %g at n = %d)", relative, previous, n);
		previous = relative;
		ccfree(packed);
	}
	ccfree(decoded);
	ccfree(values);
}

TEST_CASE("FTQ quantizes every precision identically and handles zero rows and persistence")
{
	enum { rows = 16, cols = 256, count = rows * cols };
	const int datatypes[4] = { CCV_16F, CCV_16BF, CCV_32F, CCV_64F };
	float values[count];
	int i, d;
	for (i = 0; i < count; i++)
		values[i] = i < cols ? 0 : (float)(((i * 7919) % 255) - 127) / 64;
	const int format = CCV_NNC_QX_8I_ROWWISE_FTQ_N58;
	const int n = ccv_nnc_8i_rowwise_x_ftq_rate(format);
	const size_t scale_offset = _test_ftq_scale_offset(rows, cols, n);
	uint8_t* const reference = ccmalloc(scale_offset);
	for (d = 0; d < 4; d++)
	{
		const size_t element_size = CCV_GET_DATA_TYPE_SIZE(datatypes[d]);
		uint8_t* const source = ccmalloc(element_size * count);
		uint8_t* const decoded = ccmalloc(element_size * count);
		_test_ftq_from_float(values, datatypes[d], count, source);
		const size_t size = ccv_nnc_8i_rowwise_x_data_size(format, datatypes[d], count, cols);
		uint8_t* const packed = ccmalloc(size);
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(source, datatypes[d], CCV_TENSOR_CPU_MEMORY, count, cols, format, 0, 0, 0, 0, packed, size), size, "quantizes datatype %d", d);
		if (d == 0)
			memcpy(reference, packed, scale_offset);
		else
			REQUIRE_ARRAY_EQ(uint8_t, reference, packed, scale_offset, "payload matches across precisions");
		ccv_nnc_dequantize_8i_rowwise_x(packed, datatypes[d], CCV_TENSOR_CPU_MEMORY, size, cols, format, decoded, count);
		double* const out = ccmalloc(sizeof(double) * count);
		_test_ftq_to_double(decoded, datatypes[d], count, out);
		for (i = 0; i < cols; i++)
			REQUIRE_EQ(out[i], 0, "zero row decodes to exact zero");
		ccfree(out);
		ccfree(packed);
		ccfree(decoded);
		ccfree(source);
	}
	ccfree(reference);

	// SQLite persistence check.
	ccv_nnc_tensor_t* const source = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, cols), 0);
	memcpy(source->data.f32, values, sizeof(values));
	ccv_nnc_tensor_t* const packed = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(source->info, format), 0);
	const size_t size = ccv_nnc_tensor_data_size_without_padding(packed->info);
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(source->data.f32, CCV_32F, CCV_TENSOR_CPU_MEMORY, count, cols, format, 0, 0, 0, 0, packed->data.u8, size), size, "tensor quantizes");
	sqlite3* db = 0;
	REQUIRE_EQ(sqlite3_open(":memory:", &db), SQLITE_OK, "in-memory db opens");
	REQUIRE_EQ(ccv_nnc_tensor_write(packed, db, "ftq_n58", 0), CCV_IO_FINAL, "FTQ tensor writes");
	ccv_nnc_tensor_t* restored = 0;
	REQUIRE_EQ(ccv_nnc_tensor_read(db, "ftq_n58", 0, 0, 0, &restored), CCV_IO_FINAL, "FTQ tensor reads");
	REQUIRE_EQ(restored->info.datatype, packed->info.datatype, "datatype persists");
	REQUIRE_EQ(restored->info.reserved, format, "FTQ format persists");
	REQUIRE_EQ(ccv_nnc_tensor_data_size_without_padding(restored->info), size, "size persists");
	REQUIRE_EQ(memcmp(restored->data.u8, packed->data.u8, size), 0, "bytes persist");
	ccv_nnc_tensor_free(restored);
	sqlite3_close(db);
	ccv_nnc_tensor_free(packed);
	ccv_nnc_tensor_free(source);
}

TEST_CASE("FTQ rejects invalid shapes, H256, imatrix, and Hessian")
{
	enum { rows = 16, cols = 256, count = rows * cols };
	static float values[count];
	static float hessian[cols * cols];
	static uint8_t output[count * 4];
	float imatrix[cols];
	int i;
	for (i = 0; i < count; i++)
		values[i] = sinf(i * 0.1f) * 0.05f;
	for (i = 0; i < cols; i++)
		imatrix[i] = 1, hessian[i * cols + i] = 1;
	const int format = CCV_NNC_QX_8I_ROWWISE_FTQ_N30;
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(format, CCV_32F, 0, cols), 0, "0 rows rejected");
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(format, CCV_32F, 15 * cols, cols), 0, "rows %% 16 != 0 rejected");
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(format, CCV_32F, 16 * 8, 8), 0, "cols %% 16 != 0 rejected");
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(format | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, CCV_32F, count, cols), 0, "H256 rejected");
	const size_t size = ccv_nnc_8i_rowwise_x_data_size(format, CCV_32F, count, cols);
	memset(output, 0xa5, sizeof(output));
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(values, CCV_32F, CCV_TENSOR_CPU_MEMORY, 15 * cols, cols, format, 0, 0, 0, 0, output, sizeof(output)), 0, "15 rows rejected");
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(values, CCV_32F, CCV_TENSOR_CPU_MEMORY, 16 * 8, 8, format, 0, 0, 0, 0, output, sizeof(output)), 0, "cols = 8 rejected");
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(values, CCV_32F, CCV_TENSOR_CPU_MEMORY, count, cols, format | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, 0, 0, 0, 0, output, sizeof(output)), 0, "H256 rejected");
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(values, CCV_32F, CCV_TENSOR_CPU_MEMORY, count, cols, format, imatrix, cols, 0, 0, output, size), 0, "imatrix rejected");
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(values, CCV_32F, CCV_TENSOR_CPU_MEMORY, count, cols, format, 0, 0, hessian, cols * cols, output, size), 0, "Hessian rejected");
	for (i = 0; i < (int)sizeof(output); i++)
		REQUIRE_EQ(output[i], 0xa5, "rejected quantize calls leave output untouched");
}

#include "case_main.h"
