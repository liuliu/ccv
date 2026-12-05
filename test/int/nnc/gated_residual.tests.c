#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <math.h>
#include <3rdparty/dsfmt/dSFMT.h>
#include <nnc/mps/ccv_nnc_mps.h>

TEST_SETUP()
{
	ccv_nnc_init();
}

// A projection [N, K] as the GPU reads it: dense FP16, or 8-bit rowwise with FP16 row scales, its
// values up to magnitude / 2. values holds the weights the references use, decoded from what the GPU
// reads.
static ccv_nnc_tensor_t* _gated_residual_weight(dsfmt_t* const dsfmt, const int n, const int k, const float magnitude, const int quantized, float* const values)
{
	const size_t count = (size_t)n * k;
	size_t i;
	// Rows of different magnitudes, as the row scales are per row.
	for (i = 0; i < count; i++)
		values[i] = (float)(dsfmt_genrand_open_close(dsfmt) - 0.5) * magnitude * (0.2f + 0.8f * (i / k % 7) / 6);
	uint16_t* const half = (uint16_t*)ccmalloc(sizeof(uint16_t) * count);
	ccv_float_to_half_precision(values, half, count);
	ccv_nnc_tensor_t* weight;
	if (quantized)
	{
		weight = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(CPU_TENSOR_NHWC(16F, n, k)), 0);
		const size_t size = ccv_nnc_quantize_8i_rowwise(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, k, 0, 0, weight->data.u8, ccv_nnc_tensor_data_size_without_padding(weight->info));
		assert(size == ccv_nnc_tensor_data_size_without_padding(weight->info));
		const int8_t* const q = (const int8_t*)weight->data.u8;
		const uint16_t* const scales = (const uint16_t*)(weight->data.u8 + ((count + 127) & ~(size_t)127));
		for (i = 0; i < count; i++)
		{
			float scale;
			ccv_half_precision_to_float((uint16_t*)scales + i / k, &scale, 1);
			values[i] = q[i] * scale;
		}
	} else {
		weight = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, n, k), 0);
		memcpy(weight->data.f16, half, sizeof(uint16_t) * count);
		ccv_half_precision_to_float(half, values, count);
	}
	ccfree(half);
	return weight;
}

static int _gated_residual_is_finite(const float* const values, const size_t count)
{
	size_t i;
	for (i = 0; i < count; i++)
		if (!isfinite(values[i]))
			return 0;
	return 1;
}

static ccv_nnc_tensor_t* _gated_residual_to_gpu(const ccv_nnc_tensor_t* const tensor)
{
	ccv_nnc_tensor_param_t params = tensor->info;
	params.type = CCV_TENSOR_GPU_MEMORY;
	ccv_nnc_tensor_t* const gpu = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)tensor), TENSOR_LIST(gpu), 0);
	return gpu;
}

// A GPU tensor read back in FP32.
static ccv_nnc_tensor_t* _gated_residual_to_cpu(ccv_nnc_tensor_t* const tensor)
{
	ccv_nnc_tensor_param_t params = tensor->info;
	params.type = CCV_TENSOR_CPU_MEMORY;
	ccv_nnc_tensor_t* const cpu = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(tensor), TENSOR_LIST(cpu), 0);
	if (params.datatype == CCV_32F)
		return cpu;
	params.datatype = CCV_32F;
	ccv_nnc_tensor_t* const f = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(cpu), TENSOR_LIST(f), 0);
	ccv_nnc_tensor_free(cpu);
	return f;
}

// The CPU reference against a direct loop, then the GPU against it. write_gate_mode: 0 none,
// 1 dense FP16, 2 8-bit rowwise. A previous block output (FP16) updates the streams first with
// has_update; in_place writes the updated streams over the streams on the GPU.
static void _gated_residual_case(char* __case_name__, int* __case_result__, const int rows, const int count, const int channels, const int rank, const int quantized, const int write_gate_mode, const int has_update, const int output_datatype, const int in_place)
{
	const float epsilon = 1e-6;
	const float scale = 2;
	const int width = count * channels;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 3 + rows + 5 * channels + 7 * rank + 11 * quantized + 13 * write_gate_mode + 17 * has_update);
	int i, t, g, c, r;
	ccv_nnc_tensor_t* const hstreams = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, width), 0);
	// Streams of different scales, which the normalizations take out.
	for (i = 0; i < rows * width; i++)
		hstreams->data.f32[i] = (float)(dsfmt_genrand_open_close(&dsfmt) - 0.5) * (1 + i / channels % 5) * (1 + i / width % 3);
	ccv_nnc_tensor_t* const hnorm = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, count, channels), 0);
	for (i = 0; i < width; i++)
		hnorm->data.f32[i] = 0.5 + dsfmt_genrand_open_close(&dsfmt);
	ccv_nnc_tensor_t* hblock = 0;
	ccv_nnc_tensor_t* hprev_write_gate = 0;
	float* const block_values = (float*)ccmalloc(sizeof(float) * rows * channels);
	if (has_update)
	{
		hblock = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, rows, channels), 0);
		for (i = 0; i < rows * channels; i++)
			block_values[i] = (float)(dsfmt_genrand_open_close(&dsfmt) - 0.5) * 4;
		ccv_float_to_half_precision(block_values, (uint16_t*)hblock->data.f16, rows * channels);
		ccv_half_precision_to_float((uint16_t*)hblock->data.f16, block_values, rows * channels);
		hprev_write_gate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, count), 0);
		for (i = 0; i < rows * count; i++)
			hprev_write_gate->data.f32[i] = dsfmt_genrand_open_close(&dsfmt);
	}
	// Mixes and gates that span most of the sigmoid's range.
	float* const down_values = (float*)ccmalloc(sizeof(float) * rank * width);
	float* const up_values = (float*)ccmalloc(sizeof(float) * width * rank);
	float* const write_gate_values = (float*)ccmalloc(sizeof(float) * count * width);
	ccv_nnc_tensor_t* const hdown = _gated_residual_weight(&dsfmt, rank, width, sqrtf(48.0 / width), quantized, down_values);
	ccv_nnc_tensor_t* const hup = _gated_residual_weight(&dsfmt, width, rank, sqrtf(48.0 / rank), quantized, up_values);
	ccv_nnc_tensor_t* const hwrite_gate_weight = write_gate_mode ? _gated_residual_weight(&dsfmt, count, width, sqrtf(48.0 / width), write_gate_mode == 2, write_gate_values) : 0;
	float* const expected = (float*)ccmalloc(sizeof(float) * rows * channels);
	float* const expected_write_gate = (float*)ccmalloc(sizeof(float) * rows * count);
	float* const expected_updated = (float*)ccmalloc(sizeof(float) * rows * width);
	double* const s = (double*)ccmalloc(sizeof(double) * (width * 2 + rank));
	double* const n = s + width;
	double* const hidden = n + width;
	for (t = 0; t < rows; t++)
	{
		for (i = 0; i < width; i++)
			s[i] = hstreams->data.f32[t * width + i];
		if (has_update)
			for (g = 0; g < count; g++)
				for (c = 0; c < channels; c++)
					s[g * channels + c] += scale * hprev_write_gate->data.f32[t * count + g] * block_values[t * channels + c];
		for (i = 0; i < width; i++)
			expected_updated[t * width + i] = s[i];
		for (g = 0; g < count; g++)
		{
			double ss = 0;
			for (c = 0; c < channels; c++)
				ss += s[g * channels + c] * s[g * channels + c];
			const double reciprocal = 1 / sqrt(ss / channels + epsilon);
			for (c = 0; c < channels; c++)
				n[g * channels + c] = s[g * channels + c] * reciprocal * hnorm->data.f32[g * channels + c];
		}
		for (r = 0; r < rank; r++)
		{
			double mix = 0;
			for (i = 0; i < width; i++)
				mix += down_values[(size_t)r * width + i] * n[i];
			hidden[r] = mix / (1 + exp(-mix));
		}
		for (c = 0; c < channels; c++)
		{
			double sum = 0;
			for (g = 0; g < count; g++)
			{
				double logit = 0;
				for (r = 0; r < rank; r++)
					logit += up_values[(size_t)(g * channels + c) * rank + r] * hidden[r];
				sum += n[g * channels + c] / (1 + exp(-logit));
			}
			expected[t * channels + c] = sum / count;
		}
		for (g = 0; write_gate_mode && g < count; g++)
		{
			double logit = 0;
			for (i = 0; i < width; i++)
				logit += write_gate_values[(size_t)g * width + i] * n[i];
			expected_write_gate[t * count + g] = 1 / (1 + exp(-logit));
		}
	}
	ccfree(s);
	// The CPU reference reads the same projections.
	ccv_nnc_tensor_t* const hx = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, channels), 0);
	ccv_nnc_tensor_t* const hwrite_gate = write_gate_mode ? ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, count), 0) : 0;
	ccv_nnc_tensor_t* const hupdated = has_update ? ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, width), 0) : 0;
	const int in_size = has_update ? 7 : (write_gate_mode ? 5 : 4);
	const int out_size = has_update ? 3 : (write_gate_mode ? 2 : 1);
	ccv_nnc_tensor_t* const hinputs[7] = { hstreams, hnorm, hdown, hup, hwrite_gate_weight, hblock, hprev_write_gate };
	ccv_nnc_tensor_t* const houtputs[3] = { hx, hwrite_gate, hupdated };
	REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_GATED_RESIDUAL_FORWARD(count, epsilon, scale), ccv_nnc_no_hint, 0, hinputs, in_size, houtputs, out_size, 0), "CPU reference should run");
	REQUIRE(_gated_residual_is_finite(hx->data.f32, rows * channels), "CPU reference should be finite");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, hx->data.f32, expected, rows * channels, 1e-4, "CPU reference should match the direct loop");
	if (write_gate_mode)
		REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, hwrite_gate->data.f32, expected_write_gate, rows * count, 1e-4, "CPU reference write gate should match the direct loop");
	if (has_update)
		REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, hupdated->data.f32, expected_updated, rows * width, 1e-4, "CPU reference updated streams should match the direct loop");
	if (ccv_nnc_cmd_ok(CCV_NNC_GATED_RESIDUAL_FORWARD, CCV_NNC_BACKEND_MPS))
	{
		ccv_nnc_tensor_t* const streams = _gated_residual_to_gpu(hstreams);
		ccv_nnc_tensor_t* const norm = _gated_residual_to_gpu(hnorm);
		ccv_nnc_tensor_t* const down = _gated_residual_to_gpu(hdown);
		ccv_nnc_tensor_t* const up = _gated_residual_to_gpu(hup);
		ccv_nnc_tensor_t* const write_gate_weight = hwrite_gate_weight ? _gated_residual_to_gpu(hwrite_gate_weight) : 0;
		ccv_nnc_tensor_t* const block = hblock ? _gated_residual_to_gpu(hblock) : 0;
		ccv_nnc_tensor_t* const prev_write_gate = hprev_write_gate ? _gated_residual_to_gpu(hprev_write_gate) : 0;
		ccv_nnc_tensor_param_t x_params = GPU_TENSOR_NHWC(000, 32F, rows, channels);
		x_params.datatype = output_datatype;
		ccv_nnc_tensor_t* const x = ccv_nnc_tensor_new(0, x_params, 0);
		ccv_nnc_tensor_t* const write_gate = write_gate_mode ? ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, count), 0) : 0;
		ccv_nnc_tensor_t* const updated = has_update ? (in_place ? streams : ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, width), 0)) : 0;
		ccv_nnc_tensor_t* const ginputs[7] = { streams, norm, down, up, write_gate_weight, block, prev_write_gate };
		ccv_nnc_tensor_t* const goutputs[3] = { x, write_gate, updated };
		REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_GATED_RESIDUAL_FORWARD(count, epsilon, scale), ccv_nnc_no_hint, 0, ginputs, in_size, goutputs, out_size, 0), "GPU should run");
		// Past the few rows, the down and up projections go through the GEMM, which with 8-bit rowwise
		// weights quantizes its activations to 8 bits a row too, and an FP16 output rounds.
		const float tolerance = quantized && rows > CCV_NNC_MFA_GATED_RESIDUAL_FEW_ROWS ? 5e-2 : (output_datatype != CCV_32F ? 2e-2 : (rows > CCV_NNC_MFA_GATED_RESIDUAL_FEW_ROWS ? 1e-3 : 1e-4));
		ccv_nnc_tensor_t* const gx = _gated_residual_to_cpu(x);
		REQUIRE(_gated_residual_is_finite(gx->data.f32, rows * channels), "GPU output should be finite");
		REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, gx->data.f32, hx->data.f32, rows * channels, tolerance, "GPU should match the CPU reference");
		ccv_nnc_tensor_free(gx);
		if (write_gate_mode)
		{
			ccv_nnc_tensor_t* const gwrite_gate = _gated_residual_to_cpu(write_gate);
			REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, gwrite_gate->data.f32, hwrite_gate->data.f32, rows * count, 1e-4, "GPU write gate should match the CPU reference");
			ccv_nnc_tensor_free(gwrite_gate);
			ccv_nnc_tensor_free(write_gate);
		}
		if (has_update)
		{
			ccv_nnc_tensor_t* const gupdated = _gated_residual_to_cpu(updated);
			REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, gupdated->data.f32, hupdated->data.f32, rows * width, 1e-4, "GPU updated streams should match the CPU reference");
			ccv_nnc_tensor_free(gupdated);
			if (updated != streams)
				ccv_nnc_tensor_free(updated);
		}
		ccv_nnc_tensor_free(x);
		ccv_nnc_tensor_free(streams);
		ccv_nnc_tensor_free(norm);
		ccv_nnc_tensor_free(down);
		ccv_nnc_tensor_free(up);
		if (write_gate_weight)
			ccv_nnc_tensor_free(write_gate_weight);
		if (block)
			ccv_nnc_tensor_free(block);
		if (prev_write_gate)
			ccv_nnc_tensor_free(prev_write_gate);
	}
	ccv_nnc_tensor_free(hx);
	if (hwrite_gate)
		ccv_nnc_tensor_free(hwrite_gate);
	if (hupdated)
		ccv_nnc_tensor_free(hupdated);
	ccfree(expected);
	ccfree(expected_write_gate);
	ccfree(expected_updated);
	ccv_nnc_tensor_free(hdown);
	ccv_nnc_tensor_free(hup);
	if (hwrite_gate_weight)
		ccv_nnc_tensor_free(hwrite_gate_weight);
	ccfree(down_values);
	ccfree(up_values);
	ccfree(write_gate_values);
	ccfree(block_values);
	if (hblock)
		ccv_nnc_tensor_free(hblock);
	if (hprev_write_gate)
		ccv_nnc_tensor_free(hprev_write_gate);
	ccv_nnc_tensor_free(hnorm);
	ccv_nnc_tensor_free(hstreams);
}

TEST_CASE("gated residual, one row as in decode: 8-bit rowwise, FP16 write gate, updated, FP16 out")
{
	_gated_residual_case(__case_name__, __case_result__, 1, 4, 2048, 256, 1, 1, 1, CCV_16F, 0);
}

TEST_CASE("gated residual, one row, FP32 out, in place")
{
	_gated_residual_case(__case_name__, __case_result__, 1, 4, 2048, 256, 1, 1, 1, CCV_32F, 1);
}

TEST_CASE("gated residual, partial mode without write gate (standalone and final mixer)")
{
	_gated_residual_case(__case_name__, __case_result__, 3, 4, 2048, 256, 1, 0, 0, CCV_32F, 0);
	_gated_residual_case(__case_name__, __case_result__, 3, 4, 2048, 256, 1, 0, 1, CCV_16F, 1);
	_gated_residual_case(__case_name__, __case_result__, 17, 4, 512, 64, 1, 0, 1, CCV_16F, 0);
}

TEST_CASE("gated residual, a few rows split by stream as a speculative verify: 8-bit rowwise, updated")
{
	_gated_residual_case(__case_name__, __case_result__, 2, 4, 2048, 256, 1, 1, 1, CCV_16F, 0);
	_gated_residual_case(__case_name__, __case_result__, 3, 4, 2048, 256, 1, 1, 1, CCV_16F, 1);
	_gated_residual_case(__case_name__, __case_result__, 4, 4, 2048, 256, 1, 2, 1, CCV_32F, 0);
	_gated_residual_case(__case_name__, __case_result__, 8, 4, 2048, 256, 1, 1, 1, CCV_16F, 0);
	// Split mix when rank + count exceeds channels, and rank exceeds width.
	_gated_residual_case(__case_name__, __case_result__, 3, 4, 16, 32, 0, 1, 1, CCV_32F, 0);
	_gated_residual_case(__case_name__, __case_result__, 3, 1, 16, 32, 0, 1, 1, CCV_32F, 0);
	// The first row count through the GEMMs.
	_gated_residual_case(__case_name__, __case_result__, 9, 4, 2048, 256, 1, 1, 1, CCV_16F, 0);
}

TEST_CASE("gated residual, a few rows whose channels do not split by stream")
{
	// 520 channels are not a multiple of 16, so the mix takes up to 4 rows a threadgroup instead.
	_gated_residual_case(__case_name__, __case_result__, 7, 4, 520, 64, 0, 2, 1, CCV_32F, 0);
	_gated_residual_case(__case_name__, __case_result__, 5, 4, 520, 64, 1, 1, 1, CCV_16F, 0);
}

TEST_CASE("gated residual, 17 rows through the GEMMs, dense projections")
{
	_gated_residual_case(__case_name__, __case_result__, 17, 4, 512, 64, 0, 1, 1, CCV_32F, 0);
}

TEST_CASE("gated residual, many rows through the GEMMs in place, 8-bit rowwise, FP16 out")
{
	_gated_residual_case(__case_name__, __case_result__, 67, 4, 2048, 256, 1, 1, 1, CCV_16F, 1);
}

TEST_CASE("gated residual, many rows with an 8-bit rowwise write-gate projection")
{
	_gated_residual_case(__case_name__, __case_result__, 67, 4, 2048, 256, 1, 2, 1, CCV_16F, 0);
	_gated_residual_case(__case_name__, __case_result__, 2048, 4, 2048, 256, 1, 2, 1, CCV_32F, 0);
}

TEST_CASE("gated residual, two streams, a rank whose quarter is not a power of two")
{
	_gated_residual_case(__case_name__, __case_result__, 5, 2, 256, 48, 0, 1, 0, CCV_32F, 0);
	_gated_residual_case(__case_name__, __case_result__, 33, 2, 256, 48, 0, 1, 0, CCV_32F, 0);
}

TEST_CASE("gated residual, one stream many rows at max rank and bfloat16 output")
{
	// Previously gateRows reached 32 on normalize/tail for count == 1, rows >= 17.
	_gated_residual_case(__case_name__, __case_result__, 17, 1, 272, 256, 0, 1, 1, CCV_16BF, 0);
	_gated_residual_case(__case_name__, __case_result__, 3, 2, 64, 16, 0, 1, 1, CCV_16BF, 1);
}

TEST_CASE("gated residual model matches command on CPU")
{
	const int rows = 3, count = 2, channels = 16, rank = 8, width = count * channels;
	const float epsilon = 1e-6f, scale = 2.0f;
	ccv_nnc_tensor_t* const streams = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, width), 0);
	ccv_nnc_tensor_t* const block = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16BF, rows, channels), 0);
	ccv_nnc_tensor_t* const prev_write_gate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, count), 0);
	ccv_nnc_tensor_t* const norm = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, count, channels), 0);
	ccv_nnc_tensor_t* const down = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16BF, rank, width), 0);
	ccv_nnc_tensor_t* const up = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16BF, width, rank), 0);
	ccv_nnc_tensor_t* const write_gate_weight = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16BF, count, width), 0);
	int i;
	for (i = 0; i < rows * width; i++)
		streams->data.f32[i] = (i % 7 - 3) * 0.5f;
	for (i = 0; i < rows * channels; i++)
	{
		const float v = (i % 5 - 2) * 0.25f;
		ccv_float_to_bfloat(&v, (uint16_t*)block->data.u8 + i, 1);
	}
	for (i = 0; i < rows * count; i++)
		prev_write_gate->data.f32[i] = 0.25f * (i % 4);
	for (i = 0; i < width; i++)
		norm->data.f32[i] = 0.5f + 0.05f * (i % 9);
	for (i = 0; i < rank * width; i++)
	{
		const float vd = (i % 11 - 5) * 0.05f;
		const float vu = (i % 13 - 6) * 0.05f;
		ccv_float_to_bfloat(&vd, (uint16_t*)down->data.u8 + i, 1);
		ccv_float_to_bfloat(&vu, (uint16_t*)up->data.u8 + i, 1);
	}
	for (i = 0; i < count * width; i++)
	{
		const float vi = (i % 9 - 4) * 0.05f;
		ccv_float_to_bfloat(&vi, (uint16_t*)write_gate_weight->data.u8 + i, 1);
	}
	ccv_nnc_tensor_t* const ex = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16BF, rows, channels), 0);
	ccv_nnc_tensor_t* const ewrite_gate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, count), 0);
	ccv_nnc_tensor_t* const eupdated = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, width), 0);
	REQUIRE_EQ(CCV_NNC_EXEC_SUCCESS, ccv_nnc_cmd_exec(CMD_GATED_RESIDUAL_FORWARD(count, epsilon, scale), ccv_nnc_no_hint, 0, TENSOR_LIST(streams, norm, down, up, write_gate_weight, block, prev_write_gate), TENSOR_LIST(ex, ewrite_gate, eupdated), 0), "BF16 CPU ref should succeed");
	ccv_cnnp_model_t* const model = ccv_cnnp_gated_residual(count, rank, epsilon, scale, 1, 1, CCV_16BF, CCV_16BF, 0, "gated_residual");
	ccv_nnc_tensor_param_t params[3] = { streams->info, block->info, prev_write_gate->info };
	ccv_cnnp_model_compile(model, params, 3, CMD_NOOP(), CMD_NOOP());
	ccv_cnnp_model_set_parameter(model, ccv_cnnp_model_parameters(model, ALL_PARAMETERS, 0), norm);
	ccv_cnnp_model_set_parameter(model, ccv_cnnp_model_parameters(model, ALL_PARAMETERS, 1), down);
	ccv_cnnp_model_set_parameter(model, ccv_cnnp_model_parameters(model, ALL_PARAMETERS, 2), up);
	ccv_cnnp_model_set_parameter(model, ccv_cnnp_model_parameters(model, ALL_PARAMETERS, 3), write_gate_weight);
	ccv_nnc_tensor_t* const mx = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16BF, rows, channels), 0);
	ccv_nnc_tensor_t* const mwrite_gate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, count), 0);
	ccv_nnc_tensor_t* const mupdated = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, width), 0);
	ccv_cnnp_model_evaluate(model, (ccv_cnnp_evaluate_param_t){
		.requires_grad = 0,
		.is_test = 1,
	}, TENSOR_LIST(streams, block, prev_write_gate), TENSOR_LIST(mx, mwrite_gate, mupdated), 0, 0);
	REQUIRE_EQ(0, memcmp(mx->data.u8, ex->data.u8, sizeof(uint16_t) * rows * channels), "model BF16 output should match command");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, mwrite_gate->data.f32, ewrite_gate->data.f32, rows * count, 1e-6, "model write gate should match command");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, mupdated->data.f32, eupdated->data.f32, rows * width, 1e-6, "model updated streams should match command");
	// Partial mode with has_update = 1 (final collapse).
	ccv_cnnp_model_t* const partial = ccv_cnnp_gated_residual(count, rank, epsilon, scale, 0, 1, CCV_16BF, CCV_16BF, 0, "gated_residual_final");
	ccv_cnnp_model_compile(partial, params, 3, CMD_NOOP(), CMD_NOOP());
	ccv_cnnp_model_set_parameter(partial, ccv_cnnp_model_parameters(partial, ALL_PARAMETERS, 0), norm);
	ccv_cnnp_model_set_parameter(partial, ccv_cnnp_model_parameters(partial, ALL_PARAMETERS, 1), down);
	ccv_cnnp_model_set_parameter(partial, ccv_cnnp_model_parameters(partial, ALL_PARAMETERS, 2), up);
	ccv_nnc_tensor_t* const px = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16BF, rows, channels), 0);
	ccv_nnc_tensor_t* const pupdated = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, width), 0);
	ccv_cnnp_model_evaluate(partial, (ccv_cnnp_evaluate_param_t){
		.requires_grad = 0,
		.is_test = 1,
	}, TENSOR_LIST(streams, block, prev_write_gate), TENSOR_LIST(px, pupdated), 0, 0);
	REQUIRE_EQ(0, memcmp(px->data.u8, ex->data.u8, sizeof(uint16_t) * rows * channels), "partial model BF16 output should match command");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, pupdated->data.f32, eupdated->data.f32, rows * width, 1e-6, "partial model updated streams should match command");
	ccv_cnnp_model_free(partial);
	ccv_nnc_tensor_free(pupdated);
	ccv_nnc_tensor_free(px);
	ccv_cnnp_model_free(model);
	ccv_nnc_tensor_free(mupdated);
	ccv_nnc_tensor_free(mwrite_gate);
	ccv_nnc_tensor_free(mx);
	ccv_nnc_tensor_free(eupdated);
	ccv_nnc_tensor_free(ewrite_gate);
	ccv_nnc_tensor_free(ex);
	ccv_nnc_tensor_free(write_gate_weight);
	ccv_nnc_tensor_free(up);
	ccv_nnc_tensor_free(down);
	ccv_nnc_tensor_free(norm);
	ccv_nnc_tensor_free(prev_write_gate);
	ccv_nnc_tensor_free(block);
	ccv_nnc_tensor_free(streams);
}

#ifdef HAVE_MPS
TEST_CASE("gated residual rejects misaligned contiguous Metal view and handles wide K=65536 projection")
{
	if (!ccv_nnc_cmd_ok(CCV_NNC_GATED_RESIDUAL_FORWARD, CCV_NNC_BACKEND_MPS))
		return;
	// Verify GEMM scratch sizing skips NA when K >= 65536 and returns 0 when splitK == 1.
	const ccv_nnc_mfa_gemm_params_t wide_params = {
		.data_type = 16,
		.M = 9,
		.N = 32,
		.K = 65536,
		.A_trans = 0,
		.B_trans = 1,
		.D_trans = 0,
		.fused_bias = 0,
		.register_float = 1,
		.use_neural_accelerators = 1,
		.batch_dimension = 1,
		.loadM = 0,
	};
	REQUIRE_EQ(0, ccv_nnc_mfa_gemm_reserved_scratch_size(wide_params), "K >= 65536 GEMM should use generic path with 0 scratch");
	const ccv_nnc_mfa_gemm_params_t up_params = {
		.data_type = 16,
		.M = 4096,
		.N = 8192,
		.K = 256,
		.A_trans = 0,
		.B_trans = 1,
		.D_trans = 0,
		.fused_bias = 0,
		.register_float = 1,
		.use_neural_accelerators = 1,
		.batch_dimension = 1,
		.loadM = 0,
	};
	REQUIRE_EQ(0, ccv_nnc_mfa_gemm_reserved_scratch_size(up_params), "splitK == 1 NA GEMM should reserve 0 scratch");
	// Wide K=65536 dense FP16 down/up through the many-row path.
	_gated_residual_case(__case_name__, __case_result__, 9, 16, 4096, 32, 0, 0, 0, CCV_16F, 0);
	// Misaligned contiguous FP32 streams view (4-byte offset violates float4 alignment).
	ccv_nnc_tensor_t* const backing = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, 17), 0);
	ccv_nnc_tensor_view_t* const misaligned = ccv_nnc_tensor_view_new(backing, GPU_TENSOR_NHWC(000, 32F, 1, 16), DIM_ALLOC(0, 1), DIM_ALLOC(17, 1));
	REQUIRE(CCV_IS_TENSOR_CONTIGUOUS(misaligned), "test view should be contiguous");
	REQUIRE_EQ(4, misaligned->dataof, "test view should have a 4-byte offset");
	ccv_nnc_tensor_t* const norm = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, 1, 16), 0);
	ccv_nnc_tensor_t* const down = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 16, 16), 0);
	ccv_nnc_tensor_t* const up = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 16, 16), 0);
	ccv_nnc_tensor_t* const x = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 1, 16), 0);
	REQUIRE_EQ(CCV_NNC_EXEC_INVALID, ccv_nnc_cmd_exec(CMD_GATED_RESIDUAL_FORWARD(1, 1e-6f, 1.0f), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)misaligned, norm, down, up), TENSOR_LIST(x), 0), "misaligned FP32 view should be rejected");
	ccv_nnc_tensor_free(x);
	ccv_nnc_tensor_free(up);
	ccv_nnc_tensor_free(down);
	ccv_nnc_tensor_free(norm);
	ccv_nnc_tensor_view_free(misaligned);
	ccv_nnc_tensor_free(backing);
}
#endif

#include "case_main.h"
