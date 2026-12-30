#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
#include <nnc/mps/ccv_nnc_mps.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <nnc/ccv_nnc_trellis_builtin_table.inc>

TEST_SETUP()
{
	ccv_nnc_init();
}

// Independent reference of static-rate FTQ (L = 16, FOLD and COSET64):
// Pair j (weights 2j, 2j + 1) reads the 16-bit LSB-first window ending at E_j = ((j + 1) * n) >> 3,
// wrapping inside the tile's T = 16 * n bits; h = state * 0x83DCD12D; k = (h >> 16) & 511;
// bit 15 flips q0, bit 31 flips q1.
static int ftq_ref_q8(const int8_t* const base_table, const uint32_t state, const int half, const int coset64)
{
	const uint32_t h = (state & 0xffffu) * 0x83DCD12Du;
	const uint32_t k = (h >> 16) & 511u;
	const int base = base_table[2 * k + half];
	const int neg = half ? (int)(h >> 31) : (int)((h >> 15) & 1u);
	if (!coset64)
		return neg ? -base : base;
	const int magnitude = base + ((int)((h >> (29 + half)) & 1u) * 2 - 1) * (base / 8);
	const int delta = (int)((h >> (25 + 2 * half)) & 3u) * 2 - 3;
	const int result = (neg ? -magnitude : magnitude) + delta;
	return result < -127 ? -127 : (result > 127 ? 127 : result);
}

static int ftq_ref_decode(const uint8_t* const data, const size_t tile, const int n, const int t, const int coset64)
{
	const uint8_t* const payload = data + 1024;
	const size_t T = (size_t)16 * n;
	const size_t base = tile * T;
	const size_t j = (size_t)(t >> 1);
	const size_t end = ((j + 1) * n) >> 3;
	uint32_t state = 0;
	int b;
	for (b = 0; b < 16; b++)
	{
		const size_t p = base + (end + T - 16 + b) % T;
		state |= (uint32_t)((payload[p >> 3] >> (p & 7)) & 1) << b;
	}
	return ftq_ref_q8((const int8_t*)data, state, t & 1, coset64);
}

TEST_CASE("ftq reference decode fixed vectors")
{
	// Portable CPU-only check of the FTQ reference itself (also keeps the test section non-empty when HAVE_MPS is off).
	uint8_t data[1024 + 128];
	int i;
	for (i = 0; i < 1024; i++)
	{
		const int v = ccv_nnc_trellis_builtin_table[i];
		data[i] = (uint8_t)(v < 0 ? -v : v);
	}
	const int8_t* const base = (const int8_t*)data;
	uint8_t* const payload = data + 1024;
	// Zero payload: state = 0 -> h = 0 -> pair 0 with no sign flips.
	memset(payload, 0, 128);
	REQUIRE_EQ(ftq_ref_decode(data, 0, 16, 0, 0), base[0], "zero payload decodes even weight to +base[0]");
	REQUIRE_EQ(ftq_ref_decode(data, 1, 32, 255, 0), base[1], "zero payload decodes odd weight to +base[1]");
	// All-ones payload: state = 0xffff -> folded lookup with bits 15 and 31 as signs.
	const uint32_t h_ones = 0xffffu * 0x83DCD12Du;
	const uint32_t k_ones = (h_ones >> 16) & 511u;
	memset(payload, 0xff, 64);
	REQUIRE_EQ(ftq_ref_decode(data, 0, 22, 16, 0), ((h_ones >> 15) & 1u) ? -base[2 * k_ones] : base[2 * k_ones], "all-ones payload decodes folded even weight");
	REQUIRE_EQ(ftq_ref_decode(data, 0, 22, 17, 0), (h_ones >> 31) ? -base[2 * k_ones + 1] : base[2 * k_ones + 1], "all-ones payload decodes folded odd weight");
	// Pair 0 at n = 16 ends at E_0 = 2, reading bits 242..255, 0, 1 (16-bit window, tail-biting wrap).
	memset(payload, 0, 32);
	payload[0] = 2;
	REQUIRE_EQ(ftq_ref_decode(data, 0, 16, 0, 0), ftq_ref_q8(base, 1u << 15, 0, 0), "newest bit is the 16-bit window MSB");
	REQUIRE_EQ(ftq_ref_decode(data, 0, 16, 1, 0), ftq_ref_q8(base, 1u << 15, 1, 0), "odd weight shares pair 0 window");
	payload[0] = 1;
	REQUIRE_EQ(ftq_ref_decode(data, 0, 16, 0, 0), ftq_ref_q8(base, 1u << 14, 0, 0), "bit 0 lands at window bit 14");
	payload[0] = 0;
	payload[31] = 0x80;
	REQUIRE_EQ(ftq_ref_decode(data, 0, 16, 0, 0), ftq_ref_q8(base, 1u << 13, 0, 0), "bit 255 wraps inside the tile");
	REQUIRE_EQ(ftq_ref_decode(data, 0, 16, 1, 0), ftq_ref_q8(base, 1u << 13, 1, 0), "wrapped window is shared by the pair");
	// Explicit quadrant sign flips: state = 1 -> h = 0x83DCD12D (bit 15 = 1, bit 31 = 1, k = 476),
	// state = 2 -> bit 15 = 1, bit 31 = 0; state = 3 -> bit 15 = 0, bit 31 = 1.
	const uint32_t k1 = (0x83DCD12Du >> 16) & 511u;
	REQUIRE_EQ(ftq_ref_q8(base, 1u, 0, 0), -base[2 * k1], "bit 15 flips even half");
	REQUIRE_EQ(ftq_ref_q8(base, 1u, 1, 0), -base[2 * k1 + 1], "bit 31 flips odd half");
	const uint32_t k2 = ((2u * 0x83DCD12Du) >> 16) & 511u;
	REQUIRE_EQ(ftq_ref_q8(base, 2u, 0, 0), -base[2 * k2], "state 2 flips even half only");
	REQUIRE_EQ(ftq_ref_q8(base, 2u, 1, 0), base[2 * k2 + 1], "state 2 leaves odd half positive");
	const uint32_t k3 = ((3u * 0x83DCD12Du) >> 16) & 511u;
	REQUIRE_EQ(ftq_ref_q8(base, 3u, 0, 0), base[2 * k3], "state 3 leaves even half positive");
	REQUIRE_EQ(ftq_ref_q8(base, 3u, 1, 0), -base[2 * k3 + 1], "state 3 flips odd half only");
	// Zero base entry with sign bit set stays zero.
	data[2 * k1] = 0;
	REQUIRE_EQ(ftq_ref_q8(base, 1u, 0, 0), 0, "sign flip on zero base entry stays zero");
}

#ifdef HAVE_MPS

static uint32_t ftq_rng_next(uint32_t* const state)
{
	uint32_t x = *state;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*state = x;
	return x;
}

static int ftq_format_of(const int rate, const int coset64)
{
	return (coset64 ? CCV_NNC_QX_8I_ROWWISE_FTQ_COSET64_N16 : CCV_NNC_QX_8I_ROWWISE_FTQ_N16) + (rate - 16) / 2;
}

static void ftq_ref_decode_matrix(const uint8_t* const data, const int rows, const int cols, const int n, const int coset64, int8_t* const q8)
{
	const int tiles_per_row = cols / 16;
	int tr, tc, t;
	for (tr = 0; tr < rows / 16; tr++)
		for (tc = 0; tc < tiles_per_row; tc++)
			for (t = 0; t < 256; t++)
				q8[(size_t)(tr * 16 + t / 16) * cols + tc * 16 + t % 16] = (int8_t)ftq_ref_decode(data, (size_t)tr * tiles_per_row + tc, n, t, coset64);
}

static size_t ftq_payload_bytes(const int rows, const int cols, const int n)
{
	return (size_t)(rows / 16) * (cols / 16) * 2 * n;
}

static size_t ftq_scale_offset(const int rows, const int cols, const int n)
{
	return 1024 + ((ftq_payload_bytes(rows, cols, n) + 127) & ~(size_t)127);
}

static uint16_t ftq_float_to_half_rne(const float value)
{
	uint32_t x;
	memcpy(&x, &value, sizeof(x));
	const uint32_t sign = (x >> 16) & 0x8000;
	uint32_t ax = x & 0x7fffffffu;
	if (ax >= 0x7f800000u)
		return (uint16_t)(sign | 0x7c00 | (ax > 0x7f800000u ? 0x200 : 0));
	if (ax >= 0x477ff000u)
		return (uint16_t)(sign | 0x7c00);
	if (ax < 0x38800000u)
	{
		float af;
		memcpy(&af, &ax, sizeof(af));
		return (uint16_t)(sign | (uint32_t)lrintf(af * 16777216.0f));
	}
	ax += 0xfffu + ((ax >> 13) & 1);
	ax -= 0x38000000u;
	return (uint16_t)(sign | (ax >> 13));
}

static uint16_t ftq_float_to_bfloat_rne(const float value)
{
	uint32_t x;
	memcpy(&x, &value, sizeof(x));
	return (uint16_t)((x + 0x7fffu + ((x >> 16) & 1)) >> 16);
}

static float ftq_half_to_float(const uint16_t h)
{
	float f;
	ccv_half_precision_to_float(&h, &f, 1);
	return f;
}

static float ftq_bfloat_to_float(const uint16_t h)
{
	const uint32_t u = (uint32_t)h << 16;
	float f;
	memcpy(&f, &u, sizeof(f));
	return f;
}

static float ftq_load_value(const int datatype, const void* const data, const size_t i)
{
	if (datatype == CCV_16F)
		return ftq_half_to_float(((const uint16_t*)data)[i]);
	if (datatype == CCV_16BF)
		return ftq_bfloat_to_float(((const uint16_t*)data)[i]);
	return ((const float*)data)[i];
}

static void ftq_store_value(const int datatype, void* const data, const size_t i, const float value)
{
	if (datatype == CCV_16F)
		((uint16_t*)data)[i] = ftq_float_to_half_rne(value);
	else if (datatype == CCV_16BF)
		((uint16_t*)data)[i] = ftq_float_to_bfloat_rne(value);
	else
		((float*)data)[i] = value;
}

static float ftq_random_scale(const int datatype, uint32_t* const state)
{
	const uint32_t r = ftq_rng_next(state);
	const int exponent = -10 + (int)(r % 11);
	const float mantissa = 1.0f + (float)((r >> 8) & 0xffff) / 65536.0f;
	const float value = ldexpf(mantissa, exponent);
	if (datatype == CCV_16F)
		return ftq_half_to_float(ftq_float_to_half_rne(value));
	if (datatype == CCV_16BF)
		return ftq_bfloat_to_float(ftq_float_to_bfloat_rne(value));
	return value;
}

static float ftq_exact_scale(uint32_t* const state)
{
	return (float)(1 + ftq_rng_next(state) % 5) / 4096.0f;
}

// Fills a host FTQ tensor with a per-tensor non-negative 512-pair base table (including explicit zeros
// so sign-bit handling on zero weights is always tested), random payload bytes, and row scales.
static void ftq_fill_weights(ccv_nnc_tensor_t* const q, const int datatype, const int rows, const int cols, const int n, const int exact_scales, uint32_t seed, float* const scales)
{
	const size_t payload = 1024 + ftq_payload_bytes(rows, cols, n);
	const size_t scale_offset = ftq_scale_offset(rows, cols, n);
	uint8_t* const data = q->data.u8;
	size_t i;
	for (i = 0; i < 1024; i++)
	{
		const int v = ccv_nnc_trellis_builtin_table[i];
		data[i] = (i % 13 == 0) ? 0 : (uint8_t)(v < 0 ? -v : v);
	}
	for (i = 511; i > 0; i--)
	{
		const size_t j = ftq_rng_next(&seed) % (i + 1);
		uint16_t pair;
		memcpy(&pair, data + 2 * i, 2);
		memcpy(data + 2 * i, data + 2 * j, 2);
		memcpy(data + 2 * j, &pair, 2);
	}
	for (i = 1024; i < payload; i++)
		data[i] = (uint8_t)(ftq_rng_next(&seed) >> 24);
	for (; i < scale_offset; i++)
		data[i] = 0;
	int r;
	for (r = 0; r < rows; r++)
	{
		scales[r] = exact_scales ? ftq_exact_scale(&seed) : ftq_random_scale(datatype, &seed);
		ftq_store_value(datatype, data + scale_offset, r, scales[r]);
	}
}

static ccv_nnc_tensor_param_t ftq_2d_params(const int type, const int datatype, const int rows, const int cols)
{
	return (ccv_nnc_tensor_param_t){
		.type = type,
		.format = CCV_TENSOR_FORMAT_NHWC,
		.datatype = datatype,
		.dim = { rows, cols, 0 },
	};
}

static ccv_nnc_tensor_param_t ftq_3d_params(const int type, const int datatype, const int d0, const int d1, const int d2)
{
	return (ccv_nnc_tensor_param_t){
		.type = type,
		.format = CCV_TENSOR_FORMAT_NHWC,
		.datatype = datatype,
		.dim = { d0, d1, d2, 0 },
	};
}

static double ftq_swiglu_ref(float gate, float up, const float clamp_limit, const float gate_soft_cap, const float up_soft_cap)
{
	if (clamp_limit > 0)
	{
		if (gate > clamp_limit)
			gate = clamp_limit;
		if (up > clamp_limit)
			up = clamp_limit;
		else if (up < -clamp_limit)
			up = -clamp_limit;
	}
	const double sig = 1.0 / (1.0 + exp(-(double)gate));
	const double g_lin = gate_soft_cap > 0 ? (double)gate_soft_cap * tanh((double)gate / gate_soft_cap) : (double)gate;
	const double u_lin = up_soft_cap > 0 ? (double)up_soft_cap * tanh((double)up / up_soft_cap) : (double)up;
	return u_lin * g_lin * sig;
}

static void ftq_fill_activations(ccv_nnc_tensor_t* const a, const int datatype, const size_t count, uint32_t seed)
{
	size_t i;
	for (i = 0; i < count; i++)
	{
		const float v = (float)((int)(ftq_rng_next(&seed) % 65) - 32) / 32.0f;
		ftq_store_value(datatype, a->data.u8, i, v);
	}
}

static void ftq_mps_decode_8i(const ccv_nnc_tensor_t* const weights, const int datatype, const int cols, const int format, ccv_nnc_tensor_t* const output, const size_t length)
{
	const ccv_nnc_mfa_dequantize_8i_rowwise_x_params_t params = {
		.data_type = datatype == CCV_16F ? 16 : datatype == CCV_16BF ? 121 : 3,
		.format = (uint32_t)format,
		.row_length = cols,
		.length = length,
	};
	ccv_nnc_mfa_context_t* const context = ccv_nnc_default_mfa_context();
	ccv_nnc_mfa_prepare_dequantize_8i_rowwise_x(context, params);
	mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(0);
	mtl_buffer_t* tensors[3] = { (mtl_buffer_t*)weights->data.u8, (mtl_buffer_t*)output->data.u8, NULL };
	size_t tensor_offsets[2] = { (size_t)weights->dataof, (size_t)output->dataof };
	ccv_nnc_mfa_encode_dequantize_8i_rowwise_x(context, params, command_batch, tensors, tensor_offsets);
	ccv_nnc_stream_context_finish_command_batch(0, command_batch);
}

static void ftq_mps_decode_8i_selected(const ccv_nnc_tensor_t* const weights, const ccv_nnc_tensor_t* const indices, const ccv_nnc_tensor_t* const counts, const int datatype, const int expert_count, const int rows_per_expert, const int cols, const int bincount, const int format, ccv_nnc_tensor_t* const output)
{
	const ccv_nnc_mfa_dequantize_8i_rowwise_x_selected_params_t params = {
		.data_type = datatype == CCV_16F ? 16 : datatype == CCV_16BF ? 121 : 3,
		.format = (uint32_t)format,
		.row_length = (uint32_t)cols,
		.rows_per_expert = (uint32_t)rows_per_expert,
		.expert_count = (uint32_t)expert_count,
		.bincount = (uint32_t)bincount,
	};
	ccv_nnc_mfa_context_t* const context = ccv_nnc_default_mfa_context();
	const size_t scratch_size = ccv_nnc_mfa_dequantize_8i_rowwise_x_selected_reserved_scratch_size(params);
	mtl_buffer_t* const scratch = ccv_nnc_mfa_request_scratch(context, scratch_size);
	mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(0);
	mtl_buffer_t* tensors[6] = {
		(mtl_buffer_t*)weights->data.u8,
		(mtl_buffer_t*)indices->data.u8,
		(mtl_buffer_t*)counts->data.u8,
		(mtl_buffer_t*)output->data.u8,
		scratch,
		NULL,
	};
	size_t tensor_offsets[5] = {
		(size_t)weights->dataof,
		(size_t)indices->dataof,
		(size_t)counts->dataof,
		(size_t)output->dataof,
		0,
	};
	ccv_nnc_mfa_encode_dequantize_8i_rowwise_x_selected(context, params, command_batch, tensors, tensor_offsets);
	ccv_nnc_stream_context_finish_command_batch(0, command_batch);
}

static const int ftq_test_rates[] = { 16, 22, 30, 48, 50, 58, 64, 66, 72, 74, 76, 78, 80, 82, 84, 88 };
static const int ftq_test_datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };

static void ftq_test_int8_decode(const int coset64, int* const __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	const int shapes[][2] = { { 16, 16 }, { 48, 48 }, { 32, 272 }, { 48, 512 } };
	int s, r, d;
	for (s = 0; s < 4; s++)
	{
		const int rows = shapes[s][0];
		const int cols = shapes[s][1];
		for (r = 0; r < (int)(sizeof(ftq_test_rates) / sizeof(ftq_test_rates[0])); r++)
			for (d = 0; d < 3; d++)
			{
				const int n = ftq_test_rates[r];
				const int format = ftq_format_of(n, coset64);
				const int datatype = ftq_test_datatypes[d];
				const size_t scale_size = CCV_GET_DATA_TYPE_SIZE(datatype);
				ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, rows, cols), format), 0);
				ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, rows, cols), format), 0);
				float* const scales = (float*)ccmalloc(sizeof(float) * rows);
				ftq_fill_weights(hq, datatype, rows, cols, n, 0, 0x1001u + s * 97 + r * 31 + d, scales);
				const size_t out_scale_offset = ((size_t)rows * cols + 127) & ~(size_t)127;
				const size_t out_bytes = out_scale_offset + rows * scale_size;
				ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, (int)((out_bytes + 3) / 4)), 0);
				ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, (int)((out_bytes + 3) / 4)), 0);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq), TENSOR_LIST(gq), 0);
				ftq_mps_decode_8i(gq, datatype, cols, format, gout, (size_t)rows * cols);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
				int8_t* const expected = (int8_t*)ccmalloc((size_t)rows * cols);
				ftq_ref_decode_matrix(hq->data.u8, rows, cols, n, coset64, expected);
				size_t mismatches = 0, first = (size_t)-1, i;
				for (i = 0; i < (size_t)rows * cols; i++)
					if ((int8_t)hout->data.u8[i] != expected[i])
					{
						if (first == (size_t)-1)
							first = i;
						mismatches++;
					}
				REQUIRE_EQ(mismatches, 0, "FTQ n=%d %dx%d dt=%x int8 decode: %zu mismatches (first at %zu,%zu)", n, rows, cols, datatype, mismatches, first == (size_t)-1 ? 0 : first / cols, first == (size_t)-1 ? 0 : first % cols);
				REQUIRE_EQ(memcmp(hout->data.u8 + out_scale_offset, hq->data.u8 + ftq_scale_offset(rows, cols, n), rows * scale_size), 0, "FTQ n=%d scales copied", n);
				ccfree(expected);
				ccfree(scales);
				ccv_nnc_tensor_free(hout);
				ccv_nnc_tensor_free(gout);
				ccv_nnc_tensor_free(gq);
				ccv_nnc_tensor_free(hq);
			}
	}
}

TEST_CASE("mps ftq int8 decode matches independent reference bit for bit")
{
	ftq_test_int8_decode(0, __case_result__);
}

TEST_CASE("mps ftq coset64 int8 decode matches independent reference bit for bit")
{
	ftq_test_int8_decode(1, __case_result__);
}

static void ftq_test_selected_decode(const int coset64, int* const __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	const int experts = 8;
	const int rows_per_expert = 48;
	const int cols = 272;
	const int total_rows = experts * rows_per_expert;
	const int bincount = 4;
	const int h_indices[4] = { 1, 5, 2, 7 };
	const int h_counts[4] = { 2, 0, 3, 1 };
	const int rates[] = { 16, 30, 48, 50, 58, 66, 72, 78, 84, 88 };
	ccv_nnc_tensor_t* const hidx = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, bincount), 0);
	ccv_nnc_tensor_t* const gidx = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, bincount), 0);
	ccv_nnc_tensor_t* const hcnt = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, bincount), 0);
	ccv_nnc_tensor_t* const gcnt = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, bincount), 0);
	memcpy(hidx->data.i32, h_indices, sizeof(h_indices));
	memcpy(hcnt->data.i32, h_counts, sizeof(h_counts));
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hidx, hcnt), TENSOR_LIST(gidx, gcnt), 0);
	int r;
	for (r = 0; r < (int)(sizeof(rates) / sizeof(rates[0])); r++)
	{
		const int n = rates[r];
		const int format = ftq_format_of(n, coset64);
		const int datatype = CCV_16F;
		const size_t scale_size = CCV_GET_DATA_TYPE_SIZE(datatype);
		ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_3d_params(CCV_TENSOR_CPU_MEMORY, datatype, experts, rows_per_expert, cols), format), 0);
		ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_3d_params(CCV_TENSOR_GPU_MEMORY, datatype, experts, rows_per_expert, cols), format), 0);
		float* const scales = (float*)ccmalloc(sizeof(float) * total_rows);
		ftq_fill_weights(hq, datatype, total_rows, cols, n, 0, 0x2001u + r * 41, scales);
		const size_t out_scale_offset = ((size_t)total_rows * cols + 127) & ~(size_t)127;
		const size_t out_bytes = out_scale_offset + total_rows * scale_size;
		ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, (int)((out_bytes + 3) / 4)), 0);
		ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, (int)((out_bytes + 3) / 4)), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq), TENSOR_LIST(gq), 0);
		ftq_mps_decode_8i_selected(gq, gidx, gcnt, datatype, experts, rows_per_expert, cols, bincount, format, gout);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
		int8_t* const expected = (int8_t*)ccmalloc((size_t)total_rows * cols);
		ftq_ref_decode_matrix(hq->data.u8, total_rows, cols, n, coset64, expected);
		const size_t in_scale_offset = ftq_scale_offset(total_rows, cols, n);
		int b;
		for (b = 0; b < bincount; b++)
		{
			if (h_counts[b] <= 0)
				continue;
			const int e = h_indices[b];
			const size_t elem_off = (size_t)e * rows_per_expert * cols;
			const size_t elem_cnt = (size_t)rows_per_expert * cols;
			REQUIRE_EQ(memcmp(hout->data.u8 + elem_off, expected + elem_off, elem_cnt), 0, "FTQ selected expert %d n=%d int8 matches", e, n);
			REQUIRE_EQ(memcmp(hout->data.u8 + out_scale_offset + (size_t)e * rows_per_expert * scale_size,
				hq->data.u8 + in_scale_offset + (size_t)e * rows_per_expert * scale_size, rows_per_expert * scale_size), 0,
				"FTQ selected expert %d n=%d scales match", e, n);
		}
		ccfree(expected);
		ccfree(scales);
		ccv_nnc_tensor_free(hout);
		ccv_nnc_tensor_free(gout);
		ccv_nnc_tensor_free(gq);
		ccv_nnc_tensor_free(hq);
	}
	ccv_nnc_tensor_free(gcnt);
	ccv_nnc_tensor_free(hcnt);
	ccv_nnc_tensor_free(gidx);
	ccv_nnc_tensor_free(hidx);
}

TEST_CASE("mps ftq selected expert int8 decode matches independent reference bit for bit")
{
	ftq_test_selected_decode(0, __case_result__);
}

TEST_CASE("mps ftq coset64 selected expert int8 decode matches independent reference bit for bit")
{
	ftq_test_selected_decode(1, __case_result__);
}

static void ftq_test_fp_decode(const int coset64, int* const __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	const int rows = 32;
	const int cols = 272;
	const int rates[] = { 16, 30, 48, 50, 58, 66, 72, 78, 84, 88 };
	int r, d;
	for (r = 0; r < (int)(sizeof(rates) / sizeof(rates[0])); r++)
		for (d = 0; d < 3; d++)
		{
			const int n = rates[r];
			const int format = ftq_format_of(n, coset64);
			const int datatype = ftq_test_datatypes[d];
			const size_t element_size = CCV_GET_DATA_TYPE_SIZE(datatype);
			ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, rows, cols), format), 0);
			ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, rows, cols), format), 0);
			ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, rows, cols), 0);
			ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, rows, cols), 0);
			float* const scales = (float*)ccmalloc(sizeof(float) * rows);
			ftq_fill_weights(hq, datatype, rows, cols, n, 0, 0x3001u + r * 131 + d, scales);
			const size_t qsize = ccv_nnc_tensor_data_size_without_padding(hq->info);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq), TENSOR_LIST(gq), 0);
			ccv_nnc_dequantize_8i_rowwise_x(gq->data.u8, datatype, CCV_TENSOR_GPU_MEMORY, qsize, cols, format, gout->data.u8, (size_t)rows * cols);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
			int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
			ftq_ref_decode_matrix(hq->data.u8, rows, cols, n, coset64, q8);
			size_t mismatches = 0, first = (size_t)-1, i;
			for (i = 0; i < (size_t)rows * cols; i++)
			{
				const float value = (float)((double)scales[i / cols] * q8[i]);
				uint8_t expected[4];
				ftq_store_value(datatype, expected, 0, value);
				if (memcmp(expected, hout->data.u8 + i * element_size, element_size) != 0)
				{
					if (first == (size_t)-1)
						first = i;
					mismatches++;
				}
			}
			REQUIRE_EQ(mismatches, 0, "FTQ n=%d dt=%x fp decode: %zu mismatches (first at %zu,%zu)", n, datatype, mismatches, first == (size_t)-1 ? 0 : first / cols, first == (size_t)-1 ? 0 : first % cols);
			if (datatype == CCV_32F)
			{
				ccv_nnc_tensor_t* const href = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, rows, cols), 0);
				ccv_nnc_dequantize_8i_rowwise_x(hq->data.u8, datatype, CCV_TENSOR_CPU_MEMORY, qsize, cols, format, href->data.u8, (size_t)rows * cols);
				REQUIRE_EQ(memcmp(href->data.u8, hout->data.u8, (size_t)rows * cols * element_size), 0, "FTQ n=%d 32F GPU fp decode matches CPU bit for bit", n);
				ccv_nnc_tensor_free(href);
			}
			ccfree(q8);
			ccfree(scales);
			ccv_nnc_tensor_free(hout);
			ccv_nnc_tensor_free(gout);
			ccv_nnc_tensor_free(gq);
			ccv_nnc_tensor_free(hq);
		}
}

TEST_CASE("mps ftq fp decode matches reference bit for bit including zero weights")
{
	ftq_test_fp_decode(0, __case_result__);
}

TEST_CASE("mps ftq coset64 fp decode matches reference bit for bit including zero weights")
{
	ftq_test_fp_decode(1, __case_result__);
}

static void ftq_check_dense_gemm_case(const int coset64, const int n, const int datatype, const int M, const int N, const int K, const int use_bias, const int disable_na, const uint32_t seed, int* const __case_result__)
{
	const int format = ftq_format_of(n, coset64);
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, M, K), 0);
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, M, K), 0);
	ccv_nnc_tensor_t* const hw = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, N, K), format), 0);
	ccv_nnc_tensor_t* const gw = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, N, K), format), 0);
	ccv_nnc_tensor_t* const hb = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, M, N), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, M, N), 0);
	ccv_nnc_tensor_t* hbias = 0;
	ccv_nnc_tensor_t* gbias = 0;
	if (use_bias)
	{
		hbias = ccv_nnc_tensor_new(0, (ccv_nnc_tensor_param_t){ .type = CCV_TENSOR_CPU_MEMORY, .format = CCV_TENSOR_FORMAT_NHWC, .datatype = datatype, .dim = { N, 0 } }, 0);
		gbias = ccv_nnc_tensor_new(0, (ccv_nnc_tensor_param_t){ .type = CCV_TENSOR_GPU_MEMORY, .format = CCV_TENSOR_FORMAT_NHWC, .datatype = datatype, .dim = { N, 0 } }, 0);
		ftq_fill_activations(hbias, datatype, N, seed ^ 0x5555u);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hbias), TENSOR_LIST(gbias), 0);
	}
	float* const scales = (float*)ccmalloc(sizeof(float) * N);
	ftq_fill_activations(ha, datatype, (size_t)M * K, seed);
	ftq_fill_weights(hw, datatype, N, K, n, 1, seed ^ 0x9e3779b9u, scales);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hw), TENSOR_LIST(ga, gw), 0);
	const uint64_t old_flags = ccv_nnc_flags();
	if (disable_na)
		ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
	ccv_nnc_cmd_t cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1));
	cmd.backend = CCV_NNC_BACKEND_MPS;
	const int status = use_bias ?
		ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gw, gbias), TENSOR_LIST(gb), 0) :
		ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gw), TENSOR_LIST(gb), 0);
	if (!(old_flags & CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS))
		ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
	REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "FTQ dense GEMM succeeds (n=%d dt=%x M=%d N=%d K=%d bias=%d no_na=%d)", n, datatype, M, N, K, use_bias, disable_na);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(hb), 0);
	int8_t* const q8 = (int8_t*)ccmalloc((size_t)N * K);
	ftq_ref_decode_matrix(hw->data.u8, N, K, n, coset64, q8);
	double max_err = 0;
	int m, j, k;
	for (m = 0; m < M; m++)
		for (j = 0; j < N; j++)
		{
			double sum = 0;
			for (k = 0; k < K; k++)
				sum += (double)ftq_load_value(datatype, ha->data.u8, (size_t)m * K + k) * q8[(size_t)j * K + k];
			double expected = sum * scales[j];
			if (use_bias)
				expected += ftq_load_value(datatype, hbias->data.u8, j);
			const double actual = ftq_load_value(datatype, hb->data.u8, (size_t)m * N + j);
			const double err = fabs(actual - expected);
			if (!isfinite(err) || err > max_err)
				max_err = err;
		}
	const double tol = datatype == CCV_16BF ? 0.15 : (datatype == CCV_16F ? 0.05 : 0.02);
	REQUIRE(isfinite(max_err) && max_err < tol, "FTQ dense GEMM max_err=%g < %g (n=%d dt=%x M=%d N=%d K=%d bias=%d no_na=%d)", max_err, tol, n, datatype, M, N, K, use_bias, disable_na);
	ccfree(q8);
	ccfree(scales);
	if (hbias)
		ccv_nnc_tensor_free(hbias);
	if (gbias)
		ccv_nnc_tensor_free(gbias);
	ccv_nnc_tensor_free(gb);
	ccv_nnc_tensor_free(hb);
	ccv_nnc_tensor_free(gw);
	ccv_nnc_tensor_free(hw);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(ha);
}

static void ftq_test_dense_gemv(const int coset64, int* const __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	const int rates[] = { 16, 30, 48, 50, 58, 66, 72, 78, 84, 88 };
	int r, d, m;
	// M = 1..3 across all precisions (with and without bias, non-256 K % 16).
	for (r = 0; r < (int)(sizeof(rates) / sizeof(rates[0])); r++)
		for (d = 0; d < 3; d++)
			for (m = 1; m <= 3; m++)
				ftq_check_dense_gemm_case(coset64, rates[r], ftq_test_datatypes[d], m, 48, 272, (r + m) & 1, 0, 0x4001u + r * 53 + d * 17 + m, __case_result__);
	// M = 4..8 fused FP16 GEMV across rates <= 48 and > 48, with and without bias.
	for (r = 0; r < (int)(sizeof(rates) / sizeof(rates[0])); r++)
		for (m = 4; m <= 8; m++)
		{
			ftq_check_dense_gemm_case(coset64, rates[r], CCV_16F, m, 64, 272, m & 1, 0, 0x5001u + r * 71 + m, __case_result__);
			if (r == 2 || r == 5 || r == 6)
				ftq_check_dense_gemm_case(coset64, rates[r], CCV_16F, m, 128, 512, !(m & 1), 0, 0x5501u + r * 71 + m, __case_result__);
		}
}

TEST_CASE("mps ftq dense gemv M = 1..3 and fused FP16 gemv M = 4..8 match reference")
{
	ftq_test_dense_gemv(0, __case_result__);
}

TEST_CASE("mps ftq coset64 dense gemv M = 1..3 and fused FP16 gemv M = 4..8 match reference")
{
	ftq_test_dense_gemv(1, __case_result__);
}

static void ftq_test_dense_gemm(const int coset64, int* const __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	const int rates[] = { 16, 30, 50, 58, 88 };
	int r;
	for (r = 0; r < (int)(sizeof(rates) / sizeof(rates[0])); r++)
	{
		ftq_check_dense_gemm_case(coset64, rates[r], CCV_16F, 12, 64, 256, r & 1, 0, 0x6001u + r * 19, __case_result__);
		ftq_check_dense_gemm_case(coset64, rates[r], CCV_32F, 6, 48, 272, !(r & 1), 0, 0x6101u + r * 19, __case_result__);
		ftq_check_dense_gemm_case(coset64, rates[r], CCV_16BF, 5, 64, 256, 0, 0, 0x6201u + r * 19, __case_result__);
		// Non-NA fallback (decodes to FP / Int8MatMul).
		ftq_check_dense_gemm_case(coset64, rates[r], CCV_16F, 12, 64, 256, 1, 1, 0x6301u + r * 19, __case_result__);
		ftq_check_dense_gemm_case(coset64, rates[r], CCV_32F, 6, 64, 256, 0, 1, 0x6401u + r * 19, __case_result__);
	}
}

TEST_CASE("mps ftq dense gemm prefill and non-NA fallback match reference")
{
	ftq_test_dense_gemm(0, __case_result__);
}

TEST_CASE("mps ftq coset64 dense gemm prefill and non-NA fallback match reference")
{
	ftq_test_dense_gemm(1, __case_result__);
}

static void ftq_test_batched_gemv(const int coset64, int* const __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	const int T_list[2] = { 1, 3 };
	const int rates[3] = { 16, 48, 66 };
	const int G = 4, N = 48, K = 272;
	int ti, r;
	for (ti = 0; ti < 2; ti++)
		for (r = 0; r < 3; r++)
		{
			const int T = T_list[ti];
			const int n = rates[r];
			const int format = ftq_format_of(n, coset64);
			const int datatype = CCV_16F;
			ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, T, G, 1, K), 0);
			ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, T, G, 1, K), 0);
			ccv_nnc_tensor_t* const hw = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_3d_params(CCV_TENSOR_CPU_MEMORY, datatype, G, N, K), format), 0);
			ccv_nnc_tensor_t* const gw = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_3d_params(CCV_TENSOR_GPU_MEMORY, datatype, G, N, K), format), 0);
			ccv_nnc_tensor_t* const hb = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, T, G, 1, N), 0);
			ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, T, G, 1, N), 0);
			float* const scales = (float*)ccmalloc(sizeof(float) * G * N);
			ftq_fill_activations(ha, datatype, (size_t)T * G * K, 0x6701u + ti * 23 + r);
			ftq_fill_weights(hw, datatype, G * N, K, n, 1, 0x6801u + ti * 23 + r, scales);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hw), TENSOR_LIST(ga, gw), 0);
			ccv_nnc_cmd_t cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2));
			cmd.backend = CCV_NNC_BACKEND_MPS;
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gw), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_SUCCESS, "interleaved batched FTQ GEMV succeeds");
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(hb), 0);
			int8_t* const q8 = (int8_t*)ccmalloc((size_t)G * N * K);
			ftq_ref_decode_matrix(hw->data.u8, G * N, K, n, coset64, q8);
			double max_err = 0;
			int t, g, j, k;
			for (t = 0; t < T; t++)
				for (g = 0; g < G; g++)
					for (j = 0; j < N; j++)
					{
						double sum = 0;
						for (k = 0; k < K; k++)
							sum += (double)ftq_load_value(datatype, ha->data.u8, ((size_t)t * G + g) * K + k) * q8[((size_t)g * N + j) * K + k];
						const double expected = sum * scales[g * N + j];
						const double actual = ftq_load_value(datatype, hb->data.u8, ((size_t)t * G + g) * N + j);
						const double err = fabs(actual - expected);
						if (!isfinite(err) || err > max_err)
							max_err = err;
					}
			REQUIRE(isfinite(max_err) && max_err < 0.05, "interleaved batched FTQ GEMV max_err=%g (T=%d n=%d)", max_err, T, n);
			ccfree(q8);
			ccfree(scales);
			ccv_nnc_tensor_free(gb);
			ccv_nnc_tensor_free(hb);
			ccv_nnc_tensor_free(gw);
			ccv_nnc_tensor_free(hw);
			ccv_nnc_tensor_free(ga);
			ccv_nnc_tensor_free(ha);
		}
}

TEST_CASE("mps ftq interleaved batched gemv matches reference")
{
	ftq_test_batched_gemv(0, __case_result__);
}

TEST_CASE("mps ftq coset64 interleaved batched gemv matches reference")
{
	ftq_test_batched_gemv(1, __case_result__);
}

static void ftq_test_dense_swiglu(const int coset64, int* const __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	const int rates[] = { 16, 30, 58, 88 };
	const int m_list[] = { 1, 16 };
	const int N = 48, K = 272;
	int r, mi;
	for (r = 0; r < 4; r++)
		for (mi = 0; mi < 2; mi++)
		{
			const int n = rates[r];
			const int format = ftq_format_of(n, coset64);
			const int M = m_list[mi];
			const int datatype = CCV_16F;
			const float clamp_limit = r == 1 ? 3.5f : 0.0f;
			const float gate_cap = r == 2 ? 4.0f : 0.0f;
			const float up_cap = r == 3 ? 5.0f : 0.0f;
			ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, M, K), 0);
			ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, M, K), 0);
			ccv_nnc_tensor_t* const hgate = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, N, K), format), 0);
			ccv_nnc_tensor_t* const ggate = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, N, K), format), 0);
			ccv_nnc_tensor_t* const hup = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, N, K), format), 0);
			ccv_nnc_tensor_t* const gup = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, N, K), format), 0);
			ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, M, N), 0);
			ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, M, N), 0);
			float* const gscales = (float*)ccmalloc(sizeof(float) * N);
			float* const uscales = (float*)ccmalloc(sizeof(float) * N);
			ftq_fill_activations(ha, datatype, (size_t)M * K, 0x7001u + r * 31 + mi);
			ftq_fill_weights(hgate, datatype, N, K, n, 1, 0x7101u + r * 31 + mi, gscales);
			ftq_fill_weights(hup, datatype, N, K, n, 1, 0x7201u + r * 31 + mi, uscales);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hgate, hup), TENSOR_LIST(ga, ggate, gup), 0);
			ccv_nnc_cmd_t cmd = CMD_SWIGLU_FORWARD(clamp_limit);
			cmd.info.swiglu.gate_soft_cap = gate_cap;
			cmd.info.swiglu.up_soft_cap = up_cap;
			cmd.backend = CCV_NNC_BACKEND_MPS;
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, ggate, gup), TENSOR_LIST(gout), 0), CCV_NNC_EXEC_SUCCESS, "FTQ dense SwiGLU succeeds (n=%d M=%d)", n, M);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
			int8_t* const qgate = (int8_t*)ccmalloc((size_t)N * K);
			int8_t* const qup = (int8_t*)ccmalloc((size_t)N * K);
			ftq_ref_decode_matrix(hgate->data.u8, N, K, n, coset64, qgate);
			ftq_ref_decode_matrix(hup->data.u8, N, K, n, coset64, qup);
			double max_err = 0;
			int m, j, k;
			for (m = 0; m < M; m++)
				for (j = 0; j < N; j++)
				{
					double gs = 0, us = 0;
					for (k = 0; k < K; k++)
					{
						const double av = ftq_load_value(datatype, ha->data.u8, (size_t)m * K + k);
						gs += av * qgate[(size_t)j * K + k];
						us += av * qup[(size_t)j * K + k];
					}
					const double expected = ftq_swiglu_ref((float)(gs * gscales[j]), (float)(us * uscales[j]), clamp_limit, gate_cap, up_cap);
					const double actual = ftq_load_value(datatype, hout->data.u8, (size_t)m * N + j);
					const double err = fabs(actual - expected);
					if (!isfinite(err) || err > max_err)
						max_err = err;
				}
			REQUIRE(isfinite(max_err) && max_err < 0.05, "FTQ dense SwiGLU max_err=%g (n=%d M=%d)", max_err, n, M);
			ccfree(qup);
			ccfree(qgate);
			ccfree(uscales);
			ccfree(gscales);
			ccv_nnc_tensor_free(gout);
			ccv_nnc_tensor_free(hout);
			ccv_nnc_tensor_free(gup);
			ccv_nnc_tensor_free(hup);
			ccv_nnc_tensor_free(ggate);
			ccv_nnc_tensor_free(hgate);
			ccv_nnc_tensor_free(ga);
			ccv_nnc_tensor_free(ha);
		}
}

TEST_CASE("mps ftq dense swiglu matches reference with distinct gate and up tables")
{
	ftq_test_dense_swiglu(0, __case_result__);
}

TEST_CASE("mps ftq coset64 dense swiglu matches reference with distinct gate and up tables")
{
	ftq_test_dense_swiglu(1, __case_result__);
}

static void ftq_check_segmented_gemm_case(const int coset64, const int n, const int datatype, const int experts, const int N, const int K, const int bincount, const int* const h_indices, const int* const h_counts, const int use_bias, const int disable_na, const int load_m, const uint32_t seed, int* const __case_result__)
{
	int M = 0, b;
	for (b = 0; b < bincount; b++)
		M += h_counts[b];
	const int format = ftq_format_of(n, coset64);
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, M, K), 0);
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, M, K), 0);
	ccv_nnc_tensor_t* const hidx = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, bincount), 0);
	ccv_nnc_tensor_t* const gidx = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, bincount), 0);
	ccv_nnc_tensor_t* const hcnt = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, bincount), 0);
	ccv_nnc_tensor_t* const gcnt = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, bincount), 0);
	ccv_nnc_tensor_t* const hw = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_3d_params(CCV_TENSOR_CPU_MEMORY, datatype, experts, N, K), format), 0);
	ccv_nnc_tensor_t* const gw = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_3d_params(CCV_TENSOR_GPU_MEMORY, datatype, experts, N, K), format), 0);
	ccv_nnc_tensor_t* const hb = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, M, N), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, M, N), 0);
	ccv_nnc_tensor_t* hbias = 0;
	ccv_nnc_tensor_t* gbias = 0;
	if (use_bias)
	{
		hbias = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, experts, N), 0);
		gbias = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, experts, N), 0);
		ftq_fill_activations(hbias, datatype, (size_t)experts * N, seed ^ 0x4444u);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hbias), TENSOR_LIST(gbias), 0);
	}
	float* const scales = (float*)ccmalloc(sizeof(float) * experts * N);
	memcpy(hidx->data.i32, h_indices, sizeof(int) * bincount);
	memcpy(hcnt->data.i32, h_counts, sizeof(int) * bincount);
	ftq_fill_activations(ha, datatype, (size_t)M * K, seed);
	ftq_fill_weights(hw, datatype, experts * N, K, n, 1, seed ^ 0x1234567u, scales);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hidx, hcnt, hw), TENSOR_LIST(ga, gidx, gcnt, gw), 0);
	const uint64_t old_flags = ccv_nnc_flags();
	if (disable_na)
		ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
	if (load_m)
		ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M);
	ccv_nnc_cmd_t cmd = CMD_SEGMENTED_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2));
	cmd.backend = CCV_NNC_BACKEND_MPS;
	const int status = use_bias ?
		ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gidx, gcnt, gw, gbias), TENSOR_LIST(gb), 0) :
		ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gidx, gcnt, gw), TENSOR_LIST(gb), 0);
	if (!(old_flags & CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS))
		ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
	if (!(old_flags & CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M))
		ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M);
	REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "FTQ segmented GEMM succeeds (n=%d dt=%x M=%d N=%d K=%d bias=%d no_na=%d loadM=%d)", n, datatype, M, N, K, use_bias, disable_na, load_m);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(hb), 0);
	int8_t* const q8 = (int8_t*)ccmalloc((size_t)experts * N * K);
	ftq_ref_decode_matrix(hw->data.u8, experts * N, K, n, coset64, q8);
	double max_err = 0;
	int row = 0;
	for (b = 0; b < bincount; b++)
	{
		const int e = h_indices[b];
		const int c = h_counts[b];
		int r, j, k;
		for (r = 0; r < c; r++, row++)
			for (j = 0; j < N; j++)
			{
				double sum = 0;
				for (k = 0; k < K; k++)
					sum += (double)ftq_load_value(datatype, ha->data.u8, (size_t)row * K + k) * q8[((size_t)e * N + j) * K + k];
				double expected = sum * scales[e * N + j];
				if (use_bias)
					expected += ftq_load_value(datatype, hbias->data.u8, (size_t)e * N + j);
				const double actual = ftq_load_value(datatype, hb->data.u8, (size_t)row * N + j);
				const double err = fabs(actual - expected);
				if (!isfinite(err) || err > max_err)
					max_err = err;
			}
	}
	const double tol = datatype == CCV_16BF ? 0.15 : (datatype == CCV_16F ? 0.05 : 0.02);
	REQUIRE(isfinite(max_err) && max_err < tol, "FTQ segmented GEMM max_err=%g < %g (n=%d dt=%x M=%d N=%d K=%d bias=%d no_na=%d loadM=%d)", max_err, tol, n, datatype, M, N, K, use_bias, disable_na, load_m);
	ccfree(q8);
	ccfree(scales);
	if (hbias)
		ccv_nnc_tensor_free(hbias);
	if (gbias)
		ccv_nnc_tensor_free(gbias);
	ccv_nnc_tensor_free(gb);
	ccv_nnc_tensor_free(hb);
	ccv_nnc_tensor_free(gw);
	ccv_nnc_tensor_free(hw);
	ccv_nnc_tensor_free(gcnt);
	ccv_nnc_tensor_free(hcnt);
	ccv_nnc_tensor_free(gidx);
	ccv_nnc_tensor_free(hidx);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(ha);
}

static void ftq_test_segmented_gemm(const int coset64, int* const __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	const int gemv_rates[] = { 16, 30, 48, 50, 58, 66, 72, 78, 84, 88 };
	const int gemv_idx[4] = { 0, 3, 1, 5 };
	const int gemv_cnt[4] = { 1, 1, 1, 1 };
	int r, d;
	// Segmented GEMV (M == bincount), non-256 K % 16, all precisions, with/without bias.
	for (r = 0; r < (int)(sizeof(gemv_rates) / sizeof(gemv_rates[0])); r++)
		for (d = 0; d < 3; d++)
			ftq_check_segmented_gemm_case(coset64, gemv_rates[r], ftq_test_datatypes[d], 6, 48, 272, 4, gemv_idx, gemv_cnt, (r + d) & 1, 0, 0, 0x8001u + r * 37 + d, __case_result__);

	// Fused 32-row register tiles: rate < 32 (always 32-row) and rate >= 32 with M < 32 * bincount.
	const int idx3[3] = { 2, 0, 4 };
	const int cnt_small[3] = { 10, 19, 32 }; // M = 61 < 96 -> 32-row tile even for rate >= 32
	ftq_check_segmented_gemm_case(coset64, 16, CCV_16F, 6, 64, 128, 3, idx3, cnt_small, 0, 0, 0, 0x8101u, __case_result__);
	ftq_check_segmented_gemm_case(coset64, 30, CCV_32F, 6, 128, 192, 3, idx3, cnt_small, 0, 0, 0, 0x8102u, __case_result__);
	ftq_check_segmented_gemm_case(coset64, 58, CCV_16F, 6, 64, 128, 3, idx3, cnt_small, 0, 0, 0, 0x8103u, __case_result__);
	ftq_check_segmented_gemm_case(coset64, 88, CCV_16BF, 6, 64, 128, 3, idx3, cnt_small, 0, 0, 0, 0x8104u, __case_result__);

	// Fused 64-row register tiles: rate >= 32 and M >= 32 * bincount, hitting all 4 m_count branches
	// (m < 32, m == 32, 32 < m < 64, m == 64) + K > 512 (exercises the K/512 outer loop and tail).
	const int idx4[4] = { 1, 4, 0, 5 };
	const int cnt_64[4] = { 10, 32, 45, 64 }; // M = 151 >= 128 -> 64-row register tiles!
	const int rates_64[] = { 32, 48, 50, 58, 72, 78, 84, 88 };
	for (r = 0; r < (int)(sizeof(rates_64) / sizeof(rates_64[0])); r++)
	{
		ftq_check_segmented_gemm_case(coset64, rates_64[r], CCV_16F, 6, 128, 576, 4, idx4, cnt_64, 0, 0, 0, 0x8201u + r * 17, __case_result__);
		ftq_check_segmented_gemm_case(coset64, rates_64[r], CCV_32F, 6, 64, 128, 4, idx4, cnt_64, 0, 0, 1, 0x8301u + r * 17, __case_result__);
	}
	// With loadM = 1, test switching M from 32-row to 64-row on the same format/N/K.
	ftq_check_segmented_gemm_case(coset64, 58, CCV_16F, 6, 64, 128, 3, idx3, cnt_small, 0, 0, 1, 0x8401u, __case_result__);

	// Non-fused expanded fallback: N/K not divisible by 64, fused_bias, and non-NA FP32.
	ftq_check_segmented_gemm_case(coset64, 30, CCV_16F, 6, 48, 80, 3, idx3, cnt_small, 0, 0, 0, 0x8501u, __case_result__);
	ftq_check_segmented_gemm_case(coset64, 58, CCV_32F, 6, 64, 128, 3, idx3, cnt_small, 1, 0, 0, 0x8502u, __case_result__);
	ftq_check_segmented_gemm_case(coset64, 58, CCV_32F, 6, 64, 128, 3, idx3, cnt_small, 0, 1, 0, 0x8503u, __case_result__);
	ftq_check_segmented_gemm_case(coset64, 58, CCV_16F, 6, 64, 128, 3, idx3, cnt_small, 0, 1, 0, 0x8504u, __case_result__);

	// Whole-bank FP decode fallback when per-expert rows % 16 != 0 but total rows (experts * N) % 16 == 0.
	const int idx2[2] = { 0, 1 };
	const int cnt2_gemv[2] = { 1, 1 };
	const int cnt2_gemm[2] = { 2, 2 };
	ftq_check_segmented_gemm_case(coset64, 30, CCV_16F, 2, 8, 64, 2, idx2, cnt2_gemv, 0, 0, 0, 0x8601u, __case_result__);
	ftq_check_segmented_gemm_case(coset64, 58, CCV_16F, 2, 8, 64, 2, idx2, cnt2_gemm, 1, 0, 0, 0x8602u, __case_result__);
}

TEST_CASE("mps ftq segmented gemv and segmented scaled gemm (32-row, 64-row, fallback) match reference")
{
	ftq_test_segmented_gemm(0, __case_result__);
}

TEST_CASE("mps ftq coset64 segmented gemv and segmented scaled gemm (32-row, 64-row, fallback) match reference")
{
	ftq_test_segmented_gemm(1, __case_result__);
}

static void ftq_check_segmented_swiglu_case(const int coset64, const int n, const int datatype, const int experts, const int N, const int K, const int bincount, const int* const h_indices, const int* const h_counts, const int broadcast_input, const float clamp_limit, const float gate_cap, const float up_cap, const int disable_na, const uint32_t seed, int* const __case_result__)
{
	int M = 0, b;
	for (b = 0; b < bincount; b++)
		M += h_counts[b];
	const int input_rows = broadcast_input ? 1 : M;
	const int format = ftq_format_of(n, coset64);
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, input_rows, K), 0);
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, input_rows, K), 0);
	ccv_nnc_tensor_t* const hidx = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, bincount), 0);
	ccv_nnc_tensor_t* const gidx = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, bincount), 0);
	ccv_nnc_tensor_t* const hcnt = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, bincount), 0);
	ccv_nnc_tensor_t* const gcnt = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, bincount), 0);
	ccv_nnc_tensor_t* const hgate = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_3d_params(CCV_TENSOR_CPU_MEMORY, datatype, experts, N, K), format), 0);
	ccv_nnc_tensor_t* const ggate = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_3d_params(CCV_TENSOR_GPU_MEMORY, datatype, experts, N, K), format), 0);
	ccv_nnc_tensor_t* const hup = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_3d_params(CCV_TENSOR_CPU_MEMORY, datatype, experts, N, K), format), 0);
	ccv_nnc_tensor_t* const gup = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_3d_params(CCV_TENSOR_GPU_MEMORY, datatype, experts, N, K), format), 0);
	ccv_nnc_tensor_t* const hrw = ccv_nnc_tensor_new(0, (ccv_nnc_tensor_param_t){ .type = CCV_TENSOR_CPU_MEMORY, .format = CCV_TENSOR_FORMAT_NHWC, .datatype = datatype, .dim = { M, 0 } }, 0);
	ccv_nnc_tensor_t* const grw = ccv_nnc_tensor_new(0, (ccv_nnc_tensor_param_t){ .type = CCV_TENSOR_GPU_MEMORY, .format = CCV_TENSOR_FORMAT_NHWC, .datatype = datatype, .dim = { M, 0 } }, 0);
	ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_CPU_MEMORY, datatype, M, N), 0);
	ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, ftq_2d_params(CCV_TENSOR_GPU_MEMORY, datatype, M, N), 0);
	float* const gscales = (float*)ccmalloc(sizeof(float) * experts * N);
	float* const uscales = (float*)ccmalloc(sizeof(float) * experts * N);
	memcpy(hidx->data.i32, h_indices, sizeof(int) * bincount);
	memcpy(hcnt->data.i32, h_counts, sizeof(int) * bincount);
	ftq_fill_activations(ha, datatype, (size_t)input_rows * K, seed);
	ftq_fill_activations(hrw, datatype, M, seed ^ 0x3333u);
	// Distinct fold tables for gate and up!
	ftq_fill_weights(hgate, datatype, experts * N, K, n, 1, seed ^ 0x111111u, gscales);
	ftq_fill_weights(hup, datatype, experts * N, K, n, 1, seed ^ 0x777777u, uscales);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hidx, hcnt, hgate, hup, hrw), TENSOR_LIST(ga, gidx, gcnt, ggate, gup, grw), 0);
	const uint64_t old_flags = ccv_nnc_flags();
	if (disable_na)
		ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
	ccv_nnc_cmd_t cmd = CMD_SEGMENTED_SWIGLU_FORWARD(clamp_limit);
	cmd.info.segmented_swiglu.gate_soft_cap = gate_cap;
	cmd.info.segmented_swiglu.up_soft_cap = up_cap;
	cmd.backend = CCV_NNC_BACKEND_MPS;
	const int status = ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gidx, gcnt, ggate, gup, grw), TENSOR_LIST(gout), 0);
	if (!(old_flags & CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS))
		ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
	REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "FTQ segmented SwiGLU succeeds (n=%d dt=%x M=%d N=%d K=%d bcast=%d no_na=%d)", n, datatype, M, N, K, broadcast_input, disable_na);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
	int8_t* const qgate = (int8_t*)ccmalloc((size_t)experts * N * K);
	int8_t* const qup = (int8_t*)ccmalloc((size_t)experts * N * K);
	ftq_ref_decode_matrix(hgate->data.u8, experts * N, K, n, coset64, qgate);
	ftq_ref_decode_matrix(hup->data.u8, experts * N, K, n, coset64, qup);
	double max_err = 0;
	int row = 0;
	for (b = 0; b < bincount; b++)
	{
		const int e = h_indices[b];
		const int c = h_counts[b];
		int r, j, k;
		for (r = 0; r < c; r++, row++)
		{
			const int a_row = broadcast_input ? 0 : row;
			const double rw = ftq_load_value(datatype, hrw->data.u8, row);
			for (j = 0; j < N; j++)
			{
				double gs = 0, us = 0;
				for (k = 0; k < K; k++)
				{
					const double av = ftq_load_value(datatype, ha->data.u8, (size_t)a_row * K + k);
					gs += av * qgate[((size_t)e * N + j) * K + k];
					us += av * qup[((size_t)e * N + j) * K + k];
				}
				const double expected = rw * ftq_swiglu_ref((float)(gs * gscales[e * N + j]), (float)(us * uscales[e * N + j]), clamp_limit, gate_cap, up_cap);
				const double actual = ftq_load_value(datatype, hout->data.u8, (size_t)row * N + j);
				const double err = fabs(actual - expected);
				if (!isfinite(err) || err > max_err)
					max_err = err;
			}
		}
	}
	const double tol = datatype == CCV_16BF ? 0.15 : (datatype == CCV_16F ? 0.05 : 0.02);
	REQUIRE(isfinite(max_err) && max_err < tol, "FTQ segmented SwiGLU max_err=%g < %g (n=%d dt=%x M=%d N=%d K=%d bcast=%d no_na=%d)", max_err, tol, n, datatype, M, N, K, broadcast_input, disable_na);
	ccfree(qup);
	ccfree(qgate);
	ccfree(uscales);
	ccfree(gscales);
	ccv_nnc_tensor_free(gout);
	ccv_nnc_tensor_free(hout);
	ccv_nnc_tensor_free(grw);
	ccv_nnc_tensor_free(hrw);
	ccv_nnc_tensor_free(gup);
	ccv_nnc_tensor_free(hup);
	ccv_nnc_tensor_free(ggate);
	ccv_nnc_tensor_free(hgate);
	ccv_nnc_tensor_free(gcnt);
	ccv_nnc_tensor_free(hcnt);
	ccv_nnc_tensor_free(gidx);
	ccv_nnc_tensor_free(hidx);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(ha);
}

static void ftq_test_segmented_swiglu(const int coset64, int* const __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	const int small_rates[] = { 16, 30, 48, 50, 58, 72, 78, 84, 88 };
	const int idx4[4] = { 1, 3, 0, 5 };
	const int cnt_1[4] = { 1, 1, 1, 1 };
	int r;
	// Small batch packed decode (broadcast and non-broadcast, clamp, soft caps).
	for (r = 0; r < (int)(sizeof(small_rates) / sizeof(small_rates[0])); r++)
	{
		ftq_check_segmented_swiglu_case(coset64, small_rates[r], CCV_16F, 6, 48, 272, 4, idx4, cnt_1, 1, 0, 0, 0, 0, 0x9001u + r * 29, __case_result__);
		ftq_check_segmented_swiglu_case(coset64, small_rates[r], CCV_32F, 6, 48, 272, 4, idx4, cnt_1, 0, r == 1 ? 3.0f : 0, r == 2 ? 4.0f : 0, r == 3 ? 5.0f : 0, 0, 0x9101u + r * 29, __case_result__);
	}
	// FP32 M = 48 (between TMCQ 36 and FTQ 64 threshold, packed small-batch path).
	int idx24[24], cnt24[24], i;
	for (i = 0; i < 24; i++)
		idx24[i] = i % 6, cnt24[i] = 2; // M = 48 <= 64 and <= 24 * 3
	ftq_check_segmented_swiglu_case(coset64, 30, CCV_32F, 6, 64, 128, 24, idx24, cnt24, 0, 0, 0, 0, 0, 0x9201u, __case_result__);
	ftq_check_segmented_swiglu_case(coset64, 58, CCV_32F, 6, 64, 128, 24, idx24, cnt24, 0, 0, 0, 0, 0, 0x9202u, __case_result__);

	// Prefill fused path: 32-row (n = 16, 30) and 64-row (n = 32, 58, 88) register tiles, distinct gate/up tables!
	const int cnt_prefill[4] = { 12, 32, 44, 64 }; // M = 152 >= 128 -> 64-row register tiles for n >= 32
	ftq_check_segmented_swiglu_case(coset64, 16, CCV_16F, 6, 64, 128, 4, idx4, cnt_prefill, 0, 0, 0, 0, 0, 0x9301u, __case_result__);
	ftq_check_segmented_swiglu_case(coset64, 30, CCV_32F, 6, 64, 128, 4, idx4, cnt_prefill, 0, 2.5f, 0, 0, 0, 0x9302u, __case_result__);
	ftq_check_segmented_swiglu_case(coset64, 32, CCV_16F, 6, 128, 192, 4, idx4, cnt_prefill, 0, 0, 4.0f, 5.0f, 0, 0x9303u, __case_result__);
	ftq_check_segmented_swiglu_case(coset64, 58, CCV_16F, 6, 64, 128, 4, idx4, cnt_prefill, 0, 0, 0, 0, 0, 0x9304u, __case_result__);
	ftq_check_segmented_swiglu_case(coset64, 88, CCV_32F, 6, 64, 128, 4, idx4, cnt_prefill, 0, 0, 0, 0, 0, 0x9305u, __case_result__);

	// Non-64 expanded fallback and non-NA fallback.
	const int cnt_med[4] = { 6, 5, 4, 5 }; // M = 20 > 12 -> segmented_scaled_swiglu
	ftq_check_segmented_swiglu_case(coset64, 58, CCV_16F, 6, 48, 80, 4, idx4, cnt_med, 0, 0, 0, 0, 0, 0x9401u, __case_result__);
	ftq_check_segmented_swiglu_case(coset64, 58, CCV_32F, 6, 64, 128, 4, idx4, cnt_med, 0, 0, 0, 0, 1, 0x9402u, __case_result__);
	ftq_check_segmented_swiglu_case(coset64, 58, CCV_16F, 6, 64, 128, 4, idx4, cnt_med, 0, 0, 0, 0, 1, 0x9403u, __case_result__);

	// Fused shared expert (Q8_0) with FTQ routed experts (both n <= 48 and n > 48).
	const int shared_rates[2] = { 30, 58 };
	for (r = 0; r < 2; r++)
	{
		const int n = shared_rates[r];
		const int format = ftq_format_of(n, coset64);
		const int experts = 4, N = 48, K = 256, shared_N = 32;
		const int M = 4;
		ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, K), 0);
		ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, K), 0);
		ccv_nnc_tensor_t* const hidx = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 4), 0);
		ccv_nnc_tensor_t* const gidx = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 4), 0);
		ccv_nnc_tensor_t* const hcnt = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 4), 0);
		ccv_nnc_tensor_t* const gcnt = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 4), 0);
		ccv_nnc_tensor_t* const hgate = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(CPU_TENSOR_NHWC(32F, experts, N, K), format), 0);
		ccv_nnc_tensor_t* const ggate = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(GPU_TENSOR_NHWC(000, 32F, experts, N, K), format), 0);
		ccv_nnc_tensor_t* const hup = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(CPU_TENSOR_NHWC(32F, experts, N, K), format), 0);
		ccv_nnc_tensor_t* const gup = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(GPU_TENSOR_NHWC(000, 32F, experts, N, K), format), 0);
		ccv_nnc_tensor_t* const hrw = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, M), 0);
		ccv_nnc_tensor_t* const grw = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, M), 0);
		ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, M, N), 0);
		ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, M, N), 0);
		// Shared expert (Q8_0).
		ccv_nnc_tensor_t* const hsa = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, K), 0);
		ccv_nnc_tensor_t* const gsa = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, K), 0);
		ccv_nnc_tensor_t* const hsg_f = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, shared_N, K), 0);
		ccv_nnc_tensor_t* const hsu_f = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, shared_N, K), 0);
		ccv_nnc_tensor_t* const hsg = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(CPU_TENSOR_NHWC(32F, shared_N, K)), 0);
		ccv_nnc_tensor_t* const gsg = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(GPU_TENSOR_NHWC(000, 32F, shared_N, K)), 0);
		ccv_nnc_tensor_t* const hsu = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(CPU_TENSOR_NHWC(32F, shared_N, K)), 0);
		ccv_nnc_tensor_t* const gsu = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(GPU_TENSOR_NHWC(000, 32F, shared_N, K)), 0);
		ccv_nnc_tensor_t* const hsout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, shared_N), 0);
		ccv_nnc_tensor_t* const gsout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, shared_N), 0);
		ccv_nnc_tensor_t* const hsout_ref = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, shared_N), 0);
		ccv_nnc_tensor_t* const gsout_ref = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, shared_N), 0);
		ccv_nnc_tensor_t* const hout_ref = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, M, N), 0);
		ccv_nnc_tensor_t* const gout_ref = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, M, N), 0);
		const int idx[4] = { 0, 2, 1, 3 };
		const int cnt[4] = { 1, 1, 1, 1 };
		memcpy(hidx->data.i32, idx, sizeof(idx));
		memcpy(hcnt->data.i32, cnt, sizeof(cnt));
		float* const gs = (float*)ccmalloc(sizeof(float) * experts * N);
		float* const us = (float*)ccmalloc(sizeof(float) * experts * N);
		ftq_fill_activations(ha, CCV_32F, K, 0x9501u + r);
		ftq_fill_activations(hsa, CCV_32F, K, 0x9601u + r);
		ftq_fill_activations(hrw, CCV_32F, M, 0x9701u + r);
		ftq_fill_activations(hsg_f, CCV_32F, (size_t)shared_N * K, 0x9801u + r);
		ftq_fill_activations(hsu_f, CCV_32F, (size_t)shared_N * K, 0x9901u + r);
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise(hsg_f->data.f32, CCV_32F, CCV_TENSOR_CPU_MEMORY, (size_t)shared_N * K, K, 0, 0, hsg->data.u8, ccv_nnc_tensor_data_size_without_padding(hsg->info)), ccv_nnc_tensor_data_size_without_padding(hsg->info), "shared gate quantizes");
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise(hsu_f->data.f32, CCV_32F, CCV_TENSOR_CPU_MEMORY, (size_t)shared_N * K, K, 0, 0, hsu->data.u8, ccv_nnc_tensor_data_size_without_padding(hsu->info)), ccv_nnc_tensor_data_size_without_padding(hsu->info), "shared up quantizes");
		ftq_fill_weights(hgate, CCV_32F, experts * N, K, n, 1, 0x9a01u + r, gs);
		ftq_fill_weights(hup, CCV_32F, experts * N, K, n, 1, 0x9b01u + r, us);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
			TENSOR_LIST(ha, hidx, hcnt, hgate, hup, hrw, hsa, hsg, hsu),
			TENSOR_LIST(ga, gidx, gcnt, ggate, gup, grw, gsa, gsg, gsu), 0);
		ccv_nnc_cmd_t seg_cmd = CMD_SEGMENTED_SWIGLU_FORWARD(0);
		seg_cmd.backend = CCV_NNC_BACKEND_MPS;
		REQUIRE_EQ(ccv_nnc_cmd_exec(seg_cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gidx, gcnt, ggate, gup, grw, gsa, gsg, gsu), TENSOR_LIST(gout, gsout), 0), CCV_NNC_EXEC_SUCCESS, "fused FTQ + shared Q8_0 SwiGLU succeeds (n=%d)", n);
		REQUIRE_EQ(ccv_nnc_cmd_exec(seg_cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gidx, gcnt, ggate, gup, grw), TENSOR_LIST(gout_ref), 0), CCV_NNC_EXEC_SUCCESS, "routed-only FTQ SwiGLU succeeds (n=%d)", n);
		ccv_nnc_cmd_t dense_cmd = CMD_SWIGLU_FORWARD(0);
		dense_cmd.backend = CCV_NNC_BACKEND_MPS;
		REQUIRE_EQ(ccv_nnc_cmd_exec(dense_cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(gsa, gsg, gsu), TENSOR_LIST(gsout_ref), 0), CCV_NNC_EXEC_SUCCESS, "standalone shared SwiGLU succeeds");
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout, gout_ref, gsout, gsout_ref), TENSOR_LIST(hout, hout_ref, hsout, hsout_ref), 0);
		REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, hout_ref->data.f32, hout->data.f32, M * N, 1e-5f, "routed FTQ output matches standalone with fused shared expert (n=%d)", n);
		REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, hsout_ref->data.f32, hsout->data.f32, shared_N, 1e-5f, "shared expert output matches standalone when fused with FTQ (n=%d)", n);
		ccfree(us);
		ccfree(gs);
		ccv_nnc_tensor_free(gout_ref);
		ccv_nnc_tensor_free(hout_ref);
		ccv_nnc_tensor_free(gsout_ref);
		ccv_nnc_tensor_free(hsout_ref);
		ccv_nnc_tensor_free(gsout);
		ccv_nnc_tensor_free(hsout);
		ccv_nnc_tensor_free(gsu);
		ccv_nnc_tensor_free(hsu);
		ccv_nnc_tensor_free(gsg);
		ccv_nnc_tensor_free(hsg);
		ccv_nnc_tensor_free(hsu_f);
		ccv_nnc_tensor_free(hsg_f);
		ccv_nnc_tensor_free(gsa);
		ccv_nnc_tensor_free(hsa);
		ccv_nnc_tensor_free(gout);
		ccv_nnc_tensor_free(hout);
		ccv_nnc_tensor_free(grw);
		ccv_nnc_tensor_free(hrw);
		ccv_nnc_tensor_free(gup);
		ccv_nnc_tensor_free(hup);
		ccv_nnc_tensor_free(ggate);
		ccv_nnc_tensor_free(hgate);
		ccv_nnc_tensor_free(gcnt);
		ccv_nnc_tensor_free(hcnt);
		ccv_nnc_tensor_free(gidx);
		ccv_nnc_tensor_free(hidx);
		ccv_nnc_tensor_free(ga);
		ccv_nnc_tensor_free(ha);
	}
}

TEST_CASE("mps ftq segmented swiglu small-batch, prefill (32/64-row), soft caps, and shared expert fusion")
{
	ftq_test_segmented_swiglu(0, __case_result__);
}

TEST_CASE("mps ftq coset64 segmented swiglu small-batch, prefill (32/64-row), soft caps, and shared expert fusion")
{
	ftq_test_segmented_swiglu(1, __case_result__);
}

static void ftq_test_invalid_inputs(const int coset64, int* const __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	// index_select must return CCV_NNC_EXEC_INVALID on FTQ.
	{
		ccv_nnc_tensor_t* const gw = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(GPU_TENSOR_NHWC(000, 16F, 32, 64), ftq_format_of(30, coset64)), 0);
		ccv_nnc_tensor_t* const gidx = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2), 0);
		ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 2, 64), 0);
		ccv_nnc_cmd_t cmd = CMD_INDEX_SELECT_FORWARD();
		cmd.backend = CCV_NNC_BACKEND_MPS;
		REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(gw, gidx), TENSOR_LIST(gout), 0), CCV_NNC_EXEC_INVALID, "index_select rejects FTQ");
		ccv_nnc_tensor_free(gout);
		ccv_nnc_tensor_free(gidx);
		ccv_nnc_tensor_free(gw);
	}
	// GEMM rejects H256 and non-16 shapes without asserting.
	{
		ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 2, 64), 0);
		ccv_nnc_tensor_t* const gw = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(GPU_TENSOR_NHWC(000, 16F, 32, 64), ftq_format_of(30, coset64)), 0);
		ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 2, 32), 0);
		ccv_nnc_cmd_t cmd = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1));
		cmd.backend = CCV_NNC_BACKEND_MPS;
		gw->info.reserved = ftq_format_of(30, coset64) | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256;
		REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gw), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_INVALID, "GEMM rejects FTQ + H256");
		ccv_nnc_tensor_free(gb);
		ccv_nnc_tensor_free(gw);
		ccv_nnc_tensor_free(ga);
	}
	// Non-16 N or K rejected cleanly on GEMM and SwiGLU.
	{
		ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 1, 24), 0);
		ccv_nnc_tensor_t* const gw = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(GPU_TENSOR_NHWC(000, 16F, 32, 64), ftq_format_of(30, coset64)), 0);
		gw->info.dim[0] = 24;
		gw->info.dim[1] = 24;
		ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 1, 24), 0);
		ccv_nnc_cmd_t gemm = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1));
		gemm.backend = CCV_NNC_BACKEND_MPS;
		REQUIRE_EQ(ccv_nnc_cmd_exec(gemm, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gw), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_INVALID, "GEMM rejects FTQ with non-16 dims");
		ccv_nnc_cmd_t swiglu = CMD_SWIGLU_FORWARD(0);
		swiglu.backend = CCV_NNC_BACKEND_MPS;
		REQUIRE_EQ(ccv_nnc_cmd_exec(swiglu, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gw, gw), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_INVALID, "SwiGLU rejects FTQ with non-16 dims");
		ccv_nnc_tensor_free(gb);
		ccv_nnc_tensor_free(gw);
		ccv_nnc_tensor_free(ga);
	}
	// Segmented GEMM rejects banks whose total rows (experts * N) are not a multiple of 16.
	{
		ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 1, 64), 0);
		ccv_nnc_tensor_t* const hidx = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 1), 0);
		ccv_nnc_tensor_t* const gidx = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 1), 0);
		ccv_nnc_tensor_t* const hcnt = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 1), 0);
		ccv_nnc_tensor_t* const gcnt = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 1), 0);
		hidx->data.i32[0] = 0;
		hcnt->data.i32[0] = 1;
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hidx, hcnt), TENSOR_LIST(gidx, gcnt), 0);
		ccv_nnc_tensor_t* const gw = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(GPU_TENSOR_NHWC(000, 16F, 2, 8, 64), ftq_format_of(30, coset64)), 0);
		const ccv_nnc_tensor_param_t saved = gw->info;
		gw->info.dim[0] = 1;
		ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 1, 8), 0);
		ccv_nnc_cmd_t sgemm = CMD_SEGMENTED_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2));
		sgemm.backend = CCV_NNC_BACKEND_MPS;
		REQUIRE_EQ(ccv_nnc_cmd_exec(sgemm, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gidx, gcnt, gw), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_INVALID, "segmented GEMM rejects FTQ [1, 8, 64] (total rows %% 16 != 0)");
		gw->info = saved;
		ccv_nnc_tensor_free(gb);
		ccv_nnc_tensor_free(gw);
		ccv_nnc_tensor_free(gcnt);
		ccv_nnc_tensor_free(hcnt);
		ccv_nnc_tensor_free(gidx);
		ccv_nnc_tensor_free(hidx);
		ccv_nnc_tensor_free(ga);
	}
}

TEST_CASE("mps ftq rejects index_select, H256, and invalid tile shapes")
{
	ftq_test_invalid_inputs(0, __case_result__);
}

TEST_CASE("mps ftq coset64 rejects index_select, H256, and invalid tile shapes")
{
	ftq_test_invalid_inputs(1, __case_result__);
}

#endif

#include "case_main.h"
