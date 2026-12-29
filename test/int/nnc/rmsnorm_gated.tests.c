#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <3rdparty/dsfmt/dSFMT.h>
#include <math.h>

TEST_SETUP()
{
	ccv_nnc_init();
}

TEST_CASE("gpu rmsnorm gated matches CPU across precision, axes, views and in-place execution")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_RMSNORM_GATED_FORWARD, CCV_NNC_BACKEND_GPU_REF) || ccv_nnc_cmd_ok(CCV_NNC_RMSNORM_GATED_FORWARD, CCV_NNC_BACKEND_MPS));
	const int datatypes[] = {CCV_32F, CCV_16F, CCV_16BF};
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 42);
	int dtype, variant, format;
	for (dtype = 0; dtype < 3; dtype++)
		for (variant = 0; variant < 4; variant++)
			for (format = 0; format < 2; format++)
			{
				const int columns = variant == 3 ? 258 : 129;
				ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(32F, 3, 11, columns);
				params.format = format ? CCV_TENSOR_FORMAT_NCHW : CCV_TENSOR_FORMAT_NHWC;
				ccv_nnc_tensor_t* const source = ccv_nnc_tensor_new(0, params, 0);
				ccv_nnc_tensor_t* const rounded = ccv_nnc_tensor_new(0, params, 0);
				ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, params, 0);
				ccv_nnc_tensor_t* const expected_storage = ccv_nnc_tensor_new(0, params, 0);
				ccv_nnc_tensor_t* const actual_storage = ccv_nnc_tensor_new(0, params, 0);
				ccv_nnc_tensor_param_t gpu_params = params;
				gpu_params.type = CCV_TENSOR_GPU_MEMORY;
				ccv_nnc_tensor_t* const gpu_source = ccv_nnc_tensor_new(0, gpu_params, 0);
				ccv_nnc_tensor_t* const gpu_gate_storage = ccv_nnc_tensor_new(0, gpu_params, 0);
				gpu_params.datatype = datatypes[dtype];
				ccv_nnc_tensor_t* const gpu_input = ccv_nnc_tensor_new(0, gpu_params, 0);
				ccv_nnc_tensor_t* const gpu_output = ccv_nnc_tensor_new(0, gpu_params, 0);
				int i;
				for (i = 0; i < 3 * 11 * columns; i++)
				{
					source->data.f32[i] = (dsfmt_genrand_open_close(&dsfmt) - 0.5) * 4;
					gate->data.f32[i] = (dsfmt_genrand_open_close(&dsfmt) - 0.5) * 12;
				}
				gate->data.f32[0] = -100;
				gate->data.f32[1] = 100;
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(source, gate), TENSOR_LIST(gpu_source, gpu_gate_storage), 0);
				ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_source), TENSOR_LIST(gpu_input), 0);
				ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_input), TENSOR_LIST(gpu_source), 0);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_source), TENSOR_LIST(rounded), 0);
				ccv_nnc_tensor_param_t view_params = params;
				view_params.dim[2] = 129;
				ccv_nnc_tensor_view_t* const a = ccv_nnc_tensor_view_new(rounded, view_params, DIM_ALLOC(0, 0, 0), DIM_ALLOC(11 * columns, columns, 1));
				ccv_nnc_tensor_view_t* const g = ccv_nnc_tensor_view_new(gate, view_params, DIM_ALLOC(0, 0, 0), DIM_ALLOC(11 * columns, columns, 1));
				ccv_nnc_tensor_view_t* const expected = ccv_nnc_tensor_view_new(expected_storage, view_params, DIM_ALLOC(0, 0, 0), DIM_ALLOC(11 * columns, columns, 1));
				view_params.type = CCV_TENSOR_GPU_MEMORY;
				ccv_nnc_tensor_view_t* const gg = ccv_nnc_tensor_view_new(gpu_gate_storage, view_params, DIM_ALLOC(0, 0, 0), DIM_ALLOC(11 * columns, columns, 1));
				view_params.datatype = datatypes[dtype];
				ccv_nnc_tensor_view_t* const ga = ccv_nnc_tensor_view_new(gpu_input, view_params, DIM_ALLOC(0, 0, 0), DIM_ALLOC(11 * columns, columns, 1));
				ccv_nnc_tensor_view_t* const gb = ccv_nnc_tensor_view_new(gpu_output, view_params, DIM_ALLOC(0, 0, 0), DIM_ALLOC(11 * columns, columns, 1));
				ccv_nnc_tensor_param_t scale_params = variant == 1 ? CPU_TENSOR_NHWC(32F, 1, 11, 1) : CPU_TENSOR_NHWC(32F, 1, 1, 129);
				ccv_nnc_tensor_t* const scale = ccv_nnc_tensor_new(0, scale_params, 0);
				scale_params.type = CCV_TENSOR_GPU_MEMORY;
				ccv_nnc_tensor_t* const gpu_scale = ccv_nnc_tensor_new(0, scale_params, 0);
				for (i = 0; i < ccv_nnc_tensor_count(scale->info); i++)
					scale->data.f32[i] = 0.5 + dsfmt_genrand_open_close(&dsfmt);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(scale), TENSOR_LIST(gpu_scale), 0);
				const int affine = variant != 1;
				ccv_nnc_cmd_t cmd = variant == 2 ? CMD_RMSNORM_GATED_FORWARD(1e-6, affine, 1, 2) : CMD_RMSNORM_GATED_FORWARD(1e-6, affine, variant == 1 ? 1 : 2);
				ccv_nnc_tensor_t* cpu_inputs[] = {(ccv_nnc_tensor_t*)a, (ccv_nnc_tensor_t*)g, scale};
				ccv_nnc_tensor_t* gpu_inputs[] = {(ccv_nnc_tensor_t*)ga, (ccv_nnc_tensor_t*)gg, gpu_scale};
				// Keep the last run for the in-place variant, which overwrites the source.
				int norm_after_gate;
				for (norm_after_gate = 1; norm_after_gate >= 0; norm_after_gate--)
				{
					cmd.info.rmsnorm_gated.norm_after_gate = norm_after_gate;
					REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, cpu_inputs, affine ? 3 : 2, TENSOR_LIST((ccv_nnc_tensor_t*)expected), 0), CCV_NNC_EXEC_SUCCESS, "CPU gated norm should execute");
					REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, gpu_inputs, affine ? 3 : 2, TENSOR_LIST((ccv_nnc_tensor_t*)(variant == 3 && !norm_after_gate ? ga : gb)), 0), CCV_NNC_EXEC_SUCCESS, "GPU gated norm should execute");
					ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(variant == 3 && !norm_after_gate ? gpu_input : gpu_output), TENSOR_LIST(gpu_source), 0);
					ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_source), TENSOR_LIST(actual_storage), 0);
					const float tolerance = datatypes[dtype] == CCV_32F ? 2e-5 : datatypes[dtype] == CCV_16F ? 1e-3 : 5e-3;
					for (i = 0; i < 3 * 11 * 129; i++)
					{
						const int offset = (i / 129) * columns + i % 129;
						const float expected_value = expected_storage->data.f32[offset];
						REQUIRE_EQ_WITH_TOLERANCE(actual_storage->data.f32[offset], expected_value, tolerance * fmaxf(1, fabsf(expected_value)), "GPU gated norm must match CPU for datatype=%d variant=%d format=%d", datatypes[dtype], variant, format);
					}
				}
				ccv_nnc_tensor_view_free(a);
				ccv_nnc_tensor_view_free(g);
				ccv_nnc_tensor_view_free(expected);
				ccv_nnc_tensor_view_free(ga);
				ccv_nnc_tensor_view_free(gg);
				ccv_nnc_tensor_view_free(gb);
				ccv_nnc_tensor_free(source);
				ccv_nnc_tensor_free(rounded);
				ccv_nnc_tensor_free(gate);
				ccv_nnc_tensor_free(expected_storage);
				ccv_nnc_tensor_free(actual_storage);
				ccv_nnc_tensor_free(gpu_source);
				ccv_nnc_tensor_free(gpu_gate_storage);
				ccv_nnc_tensor_free(gpu_input);
				ccv_nnc_tensor_free(gpu_output);
				ccv_nnc_tensor_free(scale);
				ccv_nnc_tensor_free(gpu_scale);
			}
}

TEST_CASE("rmsnorm after gating normalizes channels and learns a separate scale for each head")
{
	const int T = 11, H = 5, D = 65;
	const ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(32F, T, H, D);
	ccv_cnnp_model_t* const original = ccv_cnnp_rmsnorm_after_gate(1e-5f, DIM_ALLOC(2), 1, DIM_ALLOC(1, 2), 2, 1, 0);
	ccv_cnnp_model_t* const model = ccv_cnnp_model_copy(original, 0);
	ccv_cnnp_model_free(original);
	ccv_cnnp_model_compile(model, TENSOR_PARAM_LIST(params, params), CMD_NOOP(), CMD_NOOP());
	ccv_nnc_tensor_t* const x = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_tensor_t* const scale = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, H, D), 0);
	ccv_nnc_tensor_t* const y = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, params, 0);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 111);
	int i, j;
	for (i = 0; i < H * D; i++)
		scale->data.f32[i] = 0.5f + dsfmt_genrand_open_close(&dsfmt);
	for (i = 0; i < T * H; i++)
	{
		float sum = 0;
		for (j = 0; j < D; j++)
		{
			const int k = i * D + j;
			x->data.f32[k] = dsfmt_genrand_open_close(&dsfmt) - 0.5;
			const float z = gate->data.f32[k] = (dsfmt_genrand_open_close(&dsfmt) - 0.5) * 8;
			const float v = expected->data.f32[k] = x->data.f32[k] * z / (1 + expf(-z));
			sum += v * v;
		}
		for (j = 0; j < D; j++)
			expected->data.f32[i * D + j] *= scale->data.f32[i % H * D + j] / sqrtf(sum / D + 1e-5f);
	}
	ccv_cnnp_model_set_parameter(model, ccv_cnnp_model_parameters(model, ALL_PARAMETERS, 0), scale);
	ccv_cnnp_model_evaluate(model, (ccv_cnnp_evaluate_param_t){.is_test = 1}, TENSOR_LIST(x, gate), TENSOR_LIST(y), 0, 0);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, y->data.f32, expected->data.f32, T * H * D, 2e-5, "the model normalizes the gated product per head");
	ccv_cnnp_model_free(model);
	if (ccv_nnc_cmd_ok(CCV_NNC_RMSNORM_GATED_FORWARD, CCV_NNC_BACKEND_MPS) || ccv_nnc_cmd_ok(CCV_NNC_RMSNORM_GATED_FORWARD, CCV_NNC_BACKEND_GPU_REF))
	{
		ccv_nnc_tensor_t* const gx = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, T, H, D), 0);
		ccv_nnc_tensor_t* const gg = ccv_nnc_tensor_new(0, gx->info, 0);
		ccv_nnc_tensor_t* const gs = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, H, D), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(x, gate, scale), TENSOR_LIST(gx, gg, gs), 0);
		ccv_nnc_cmd_t cmd = CMD_RMSNORM_GATED_FORWARD(1e-5f, 1, 2);
		cmd.info.rmsnorm_gated.norm_after_gate = 1;
		REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(gx, gg, gs), TENSOR_LIST(gx), 0), CCV_NNC_EXEC_SUCCESS, "normalize the gated product in place");
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gx), TENSOR_LIST(y), 0);
		REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, y->data.f32, expected->data.f32, T * H * D, 2e-5, "a contiguous gate still uses per-head scales");
		ccv_nnc_tensor_free(gx);
		ccv_nnc_tensor_free(gg);
		ccv_nnc_tensor_free(gs);
	}
	ccv_nnc_tensor_free(x);
	ccv_nnc_tensor_free(gate);
	ccv_nnc_tensor_free(scale);
	ccv_nnc_tensor_free(y);
	ccv_nnc_tensor_free(expected);
}

// The gate as heads of each row of a [T, W] tensor, columns [offset, offset + heads * D), whose
// other columns would change the result, against the gate packed; heads == 0 reads it as [T, D].
static void _rmsnorm_gated_strided_gate_case(char* __case_name__, int* __case_result__, const int T, const int heads, const int D, const int W, const int offset)
{
	const int rows = T * (heads ? heads : 1);
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, rows, D), 0);
	ccv_nnc_tensor_t* const hgate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, rows, D), 0);
	ccv_nnc_tensor_t* const hwide = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, T, W), 0);
	ccv_nnc_tensor_t* const hscale = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, D), 0);
	int i, j;
	for (i = 0; i < rows * D; i++)
	{
		const float a = (float)((i * 13) % 29 - 14) * 0.1f;
		const float gate = (float)((i * 7) % 23 - 11) * 0.3f;
		ccv_float_to_half_precision(&a, (uint16_t*)ha->data.f16 + i, 1);
		ccv_float_to_half_precision(&gate, (uint16_t*)hgate->data.f16 + i, 1);
	}
	const int width = rows / T * D;
	for (i = 0; i < T; i++)
		for (j = 0; j < W; j++)
		{
			if (j >= offset && j < offset + width)
				((uint16_t*)hwide->data.f16)[i * W + j] = ((uint16_t*)hgate->data.f16)[i * width + j - offset];
			else {
				const float junk = 9;
				ccv_float_to_half_precision(&junk, (uint16_t*)hwide->data.f16 + i * W + j, 1);
			}
		}
	for (i = 0; i < D; i++)
	{
		const float scale = 0.5f + (float)(i % 7) * 0.1f;
		ccv_float_to_half_precision(&scale, (uint16_t*)hscale->data.f16 + i, 1);
	}
	ccv_nnc_tensor_param_t params = heads ? GPU_TENSOR_NHWC(000, 16F, T, heads, D) : GPU_TENSOR_NHWC(000, 16F, T, D);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_tensor_t* const wide = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, T, W), 0);
	ccv_nnc_tensor_t* const scale = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, D), 0);
	ccv_nnc_tensor_t* const b[2] = { ccv_nnc_tensor_new(0, params, 0), ccv_nnc_tensor_new(0, params, 0) };
	ccv_nnc_tensor_t* const hb[2] = { ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, rows, D), 0), ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, rows, D), 0) };
	ccv_nnc_tensor_view_t* const strided_gate = heads ?
		ccv_nnc_tensor_view_new(wide, params, DIM_ALLOC(0, offset / D, 0), DIM_ALLOC(W, D, 1)) :
		ccv_nnc_tensor_view_new(wide, params, DIM_ALLOC(0, offset), DIM_ALLOC(W, 1));
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hgate, hwide, hscale), TENSOR_LIST(a, gate, wide, scale), 0);
	ccv_nnc_cmd_t cmd = CMD_RMSNORM_GATED_FORWARD(1e-6, 1, heads ? 2 : 1);
	cmd.info.rmsnorm_gated.sigmoid_gate = 1;
	for (i = 0; i < 2; i++)
	{
		REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a, i ? (ccv_nnc_tensor_t*)strided_gate : gate, scale), TENSOR_LIST(b[i]), 0), CCV_NNC_EXEC_SUCCESS, "GPU gated norm should execute (strided %d)", i);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b[i]), TENSOR_LIST(hb[i]), 0);
	}
	REQUIRE(memcmp(hb[0]->data.u8, hb[1]->data.u8, sizeof(uint16_t) * rows * D) == 0, "a strided gate should give the same output (T %d, heads %d)", T, heads);
	for (i = 0; i < 2; i++)
	{
		ccv_nnc_tensor_free(b[i]);
		ccv_nnc_tensor_free(hb[i]);
	}
	ccv_nnc_tensor_view_free(strided_gate);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(gate);
	ccv_nnc_tensor_free(wide);
	ccv_nnc_tensor_free(scale);
	ccv_nnc_tensor_free(ha);
	ccv_nnc_tensor_free(hgate);
	ccv_nnc_tensor_free(hwide);
	ccv_nnc_tensor_free(hscale);
}

TEST_CASE("gpu rmsnorm gated reads the gate as heads of wider rows")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_RMSNORM_GATED_FORWARD, CCV_NNC_BACKEND_MPS));
	// Qwen4's DeltaNet: z follows qkv in each row of the merged projection.
	_rmsnorm_gated_strided_gate_case(__case_name__, __case_result__, 1, 32, 128, 12352, 8192);
	_rmsnorm_gated_strided_gate_case(__case_name__, __case_result__, 5, 32, 128, 12352, 8192);
	_rmsnorm_gated_strided_gate_case(__case_name__, __case_result__, 5, 0, 128, 300, 64);
}

TEST_CASE("gpu rmsnorm gated contiguous rows match CPU")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_RMSNORM_GATED_FORWARD, CCV_NNC_BACKEND_GPU_REF) || ccv_nnc_cmd_ok(CCV_NNC_RMSNORM_GATED_FORWARD, CCV_NNC_BACKEND_MPS));
	const int datatypes[] = {CCV_32F, CCV_16F, CCV_16BF};
	// Row widths for each register tile of the contiguous kernel, and one past the widest tile.
	const int columns[] = {64, 128, 200, 512, 1000, 1500};
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 7);
	int dtype, c, i;
	for (dtype = 0; dtype < 3; dtype++)
		for (c = 0; c < sizeof(columns) / sizeof(columns[0]); c++)
		{
			const int n = columns[c];
			const int inplace = c % 2;
			const ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(32F, 7, 5, n);
			ccv_nnc_tensor_t* const source = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_t* const rounded = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_t* const scale = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, n), 0);
			ccv_nnc_tensor_param_t gpu_params = params;
			gpu_params.type = CCV_TENSOR_GPU_MEMORY;
			ccv_nnc_tensor_t* const gpu_source = ccv_nnc_tensor_new(0, gpu_params, 0);
			ccv_nnc_tensor_t* const gpu_gate = ccv_nnc_tensor_new(0, gpu_params, 0);
			ccv_nnc_tensor_t* const gpu_scale = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, n), 0);
			gpu_params.datatype = datatypes[dtype];
			ccv_nnc_tensor_t* const gpu_input = ccv_nnc_tensor_new(0, gpu_params, 0);
			ccv_nnc_tensor_t* const gpu_output = ccv_nnc_tensor_new(0, gpu_params, 0);
			for (i = 0; i < 7 * 5 * n; i++)
			{
				source->data.f32[i] = (dsfmt_genrand_open_close(&dsfmt) - 0.5) * 4;
				gate->data.f32[i] = (dsfmt_genrand_open_close(&dsfmt) - 0.5) * 12;
			}
			for (i = 0; i < n; i++)
				scale->data.f32[i] = 0.5 + dsfmt_genrand_open_close(&dsfmt);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(source, gate, scale), TENSOR_LIST(gpu_source, gpu_gate, gpu_scale), 0);
			ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_source), TENSOR_LIST(gpu_input), 0);
			ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_input), TENSOR_LIST(gpu_source), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_source), TENSOR_LIST(rounded), 0);
			const ccv_nnc_cmd_t cmd = CMD_RMSNORM_GATED_FORWARD(1e-6, 1, 2);
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(rounded, gate, scale), TENSOR_LIST(expected), 0), CCV_NNC_EXEC_SUCCESS, "CPU gated norm should execute");
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_input, gpu_gate, gpu_scale), TENSOR_LIST(inplace ? gpu_input : gpu_output), 0), CCV_NNC_EXEC_SUCCESS, "GPU gated norm should execute");
			ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(inplace ? gpu_input : gpu_output), TENSOR_LIST(gpu_source), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_source), TENSOR_LIST(actual), 0);
			const float tolerance = datatypes[dtype] == CCV_32F ? 2e-5 : datatypes[dtype] == CCV_16F ? 1e-3 : 5e-3;
			for (i = 0; i < 7 * 5 * n; i++)
				REQUIRE_EQ_WITH_TOLERANCE(actual->data.f32[i], expected->data.f32[i], tolerance * fmaxf(1, fabsf(expected->data.f32[i])), "GPU gated norm must match CPU for datatype=%d n=%d inplace=%d", datatypes[dtype], n, inplace);
			ccv_nnc_tensor_free(source);
			ccv_nnc_tensor_free(rounded);
			ccv_nnc_tensor_free(gate);
			ccv_nnc_tensor_free(expected);
			ccv_nnc_tensor_free(actual);
			ccv_nnc_tensor_free(scale);
			ccv_nnc_tensor_free(gpu_source);
			ccv_nnc_tensor_free(gpu_gate);
			ccv_nnc_tensor_free(gpu_scale);
			ccv_nnc_tensor_free(gpu_input);
			ccv_nnc_tensor_free(gpu_output);
		}
}

TEST_CASE("gpu rmsnorm sigmoid gated matches CPU across precision and axes")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_RMSNORM_GATED_FORWARD, CCV_NNC_BACKEND_GPU_REF) || ccv_nnc_cmd_ok(CCV_NNC_RMSNORM_GATED_FORWARD, CCV_NNC_BACKEND_MPS));
	const int datatypes[] = {CCV_32F, CCV_16F, CCV_16BF};
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 11);
	int dtype, last_axis, i;
	for (dtype = 0; dtype < 3; dtype++)
		for (last_axis = 0; last_axis < 2; last_axis++)
		{
			// The last axis (GLM-5.3's 128-wide KDA heads) takes the MFA / contiguous CUDA kernel; a middle axis takes MPSGraph / the strided CUDA kernel.
			const ccv_nnc_tensor_param_t params = last_axis ? CPU_TENSOR_NHWC(32F, 7, 5, 128) : CPU_TENSOR_NHWC(32F, 7, 33, 6);
			const int axis = last_axis ? 2 : 1;
			const int count = ccv_nnc_tensor_count(params);
			ccv_nnc_tensor_param_t scale_params = params;
			scale_params.dim[0] = 1;
			scale_params.dim[last_axis ? 1 : 2] = 1;
			ccv_nnc_tensor_t* const source = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_t* const scale = ccv_nnc_tensor_new(0, scale_params, 0);
			ccv_nnc_tensor_param_t gpu_params = params;
			gpu_params.type = CCV_TENSOR_GPU_MEMORY;
			ccv_nnc_tensor_param_t gpu_scale_params = scale_params;
			gpu_scale_params.type = CCV_TENSOR_GPU_MEMORY;
			ccv_nnc_tensor_t* const gpu_f32 = ccv_nnc_tensor_new(0, gpu_params, 0);
			ccv_nnc_tensor_t* const gpu_gate_f32 = ccv_nnc_tensor_new(0, gpu_params, 0);
			ccv_nnc_tensor_t* const gpu_scale_f32 = ccv_nnc_tensor_new(0, gpu_scale_params, 0);
			gpu_params.datatype = datatypes[dtype];
			gpu_scale_params.datatype = datatypes[dtype];
			ccv_nnc_tensor_t* const gpu_source = ccv_nnc_tensor_new(0, gpu_params, 0);
			ccv_nnc_tensor_t* const gpu_gate = ccv_nnc_tensor_new(0, gpu_params, 0);
			ccv_nnc_tensor_t* const gpu_scale = ccv_nnc_tensor_new(0, gpu_scale_params, 0);
			ccv_nnc_tensor_t* const gpu_output = ccv_nnc_tensor_new(0, gpu_params, 0);
			for (i = 0; i < count; i++)
			{
				source->data.f32[i] = (dsfmt_genrand_open_close(&dsfmt) - 0.5) * 4;
				gate->data.f32[i] = (dsfmt_genrand_open_close(&dsfmt) - 0.5) * 12;
			}
			for (i = 0; i < ccv_nnc_tensor_count(scale_params); i++)
				scale->data.f32[i] = 0.5 + dsfmt_genrand_open_close(&dsfmt);
			// Round the inputs to the GPU datatype so the CPU reference sees the same values.
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(source, gate, scale), TENSOR_LIST(gpu_f32, gpu_gate_f32, gpu_scale_f32), 0);
			ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_f32, gpu_gate_f32, gpu_scale_f32), TENSOR_LIST(gpu_source, gpu_gate, gpu_scale), 0);
			ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_source, gpu_gate, gpu_scale), TENSOR_LIST(gpu_f32, gpu_gate_f32, gpu_scale_f32), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_f32, gpu_gate_f32, gpu_scale_f32), TENSOR_LIST(source, gate, scale), 0);
			const ccv_nnc_cmd_t cmd = CMD_RMSNORM_SIGMOID_GATED_FORWARD(1e-5, 1, axis);
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(source, gate, scale), TENSOR_LIST(expected), 0), CCV_NNC_EXEC_SUCCESS, "CPU sigmoid gated norm should execute");
			if (last_axis)
			{
				// The reference itself: x * rsqrt(mean(x^2) + epsilon) * scale * sigmoid(gate).
				int row;
				for (row = 0; row < 7 * 5; row++)
				{
					double sum = 0;
					for (i = 0; i < 128; i++)
						sum += (double)source->data.f32[row * 128 + i] * source->data.f32[row * 128 + i];
					const double inv_std = 1 / sqrt(sum / 128 + 1e-5);
					for (i = 0; i < 128; i++)
					{
						const double z = gate->data.f32[row * 128 + i];
						const double value = source->data.f32[row * 128 + i] * inv_std * scale->data.f32[i] / (1 + exp(-z));
						REQUIRE_EQ_WITH_TOLERANCE(expected->data.f32[row * 128 + i], value, 1e-5 * fmax(1, fabs(value)), "CPU sigmoid gated norm must gate with sigmoid(gate)");
					}
				}
			}
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_source, gpu_gate, gpu_scale), TENSOR_LIST(gpu_output), 0), CCV_NNC_EXEC_SUCCESS, "GPU sigmoid gated norm should execute");
			ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_output), TENSOR_LIST(gpu_f32), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_f32), TENSOR_LIST(actual), 0);
			const float tolerance = datatypes[dtype] == CCV_32F ? 2e-5 : datatypes[dtype] == CCV_16F ? 1e-3 : 5e-3;
			for (i = 0; i < count; i++)
				REQUIRE_EQ_WITH_TOLERANCE(actual->data.f32[i], expected->data.f32[i], tolerance * fmaxf(1, fabsf(expected->data.f32[i])), "GPU sigmoid gated norm must match CPU for datatype=%d last_axis=%d", datatypes[dtype], last_axis);
			ccv_nnc_tensor_free(source);
			ccv_nnc_tensor_free(gate);
			ccv_nnc_tensor_free(expected);
			ccv_nnc_tensor_free(actual);
			ccv_nnc_tensor_free(scale);
			ccv_nnc_tensor_free(gpu_f32);
			ccv_nnc_tensor_free(gpu_gate_f32);
			ccv_nnc_tensor_free(gpu_scale_f32);
			ccv_nnc_tensor_free(gpu_source);
			ccv_nnc_tensor_free(gpu_gate);
			ccv_nnc_tensor_free(gpu_scale);
			ccv_nnc_tensor_free(gpu_output);
		}
}

TEST_CASE("cuda rmsnorm preserves output scaling used by Qwen query and key normalization")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_RMSNORM_FORWARD, CCV_NNC_BACKEND_GPU_CUDNN));
	const int datatypes[] = {CCV_32F, CCV_16F, CCV_16BF};
	const float scales[] = {1.f / 128, 1.f / sqrtf(128), 2.f};
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 42);
	int dtype, affine, i, j;
	for (dtype = 0; dtype < 3; dtype++)
		for (affine = 0; affine < 2; affine++)
		{
			ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 2, 31, 4, 128), 0);
			ccv_nnc_tensor_t* const scale = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, 1, 1, 128), 0);
			ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, a->info, 0);
			ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, a->info, 0);
			ccv_nnc_tensor_t* const saved = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 2, 31, 4, 1), 0);
			ccv_nnc_tensor_t* const ga32 = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 2, 31, 4, 128), 0);
			ccv_nnc_tensor_t* const gscale32 = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, 1, 1, 128), 0);
			ccv_nnc_tensor_param_t params = ga32->info;
			params.datatype = datatypes[dtype];
			ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, params, 0);
			params = gscale32->info;
			params.datatype = datatypes[dtype];
			ccv_nnc_tensor_t* const gscale = ccv_nnc_tensor_new(0, params, 0);
			ccv_nnc_tensor_t* const gsave = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 2, 31, 4, 1), 0);
			for (i = 0; i < ccv_nnc_tensor_count(a->info); i++)
				a->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) - 0.5;
			for (i = 0; i < 128; i++)
				scale->data.f32[i] = 0.5 + dsfmt_genrand_open_close(&dsfmt);
			// Round the inputs through the GPU datatype, so CPU and GPU see the same values.
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a, scale), TENSOR_LIST(ga32, gscale32), 0);
			ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ga32, gscale32), TENSOR_LIST(ga, gscale), 0);
			ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gscale), TENSOR_LIST(ga32, gscale32), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ga32, gscale32), TENSOR_LIST(a, scale), 0);
			const float tolerance = datatypes[dtype] == CCV_32F ? 1e-5 : datatypes[dtype] == CCV_16F ? 1e-3 : 5e-3;
			for (j = 0; j < 3; j++)
			{
				ccv_nnc_cmd_t cmd = CMD_RMSNORM_FORWARD(1e-6 / 128, affine, 3);
				cmd.info.rmsnorm.scale = scales[j];
				ccv_nnc_tensor_t* cpu_inputs[] = {a, scale};
				ccv_nnc_tensor_t* gpu_inputs[] = {ga, gscale};
				REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, cpu_inputs, affine ? 2 : 1, TENSOR_LIST(expected, saved), 0), CCV_NNC_EXEC_SUCCESS, "CPU scaled RMSNorm should execute");
				REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, gpu_inputs, affine ? 2 : 1, TENSOR_LIST(gb, gsave), 0), CCV_NNC_EXEC_SUCCESS, "CUDA scaled RMSNorm should execute");
				ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(ga32), 0);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ga32), TENSOR_LIST(actual), 0);
				for (i = 0; i < ccv_nnc_tensor_count(a->info); i++)
					REQUIRE_EQ_WITH_TOLERANCE(actual->data.f32[i], expected->data.f32[i], tolerance * fmaxf(1, fabsf(expected->data.f32[i])), "scaled RMSNorm should match CPU reference for datatype=%d affine=%d scale=%g", datatypes[dtype], affine, scales[j]);
			}
			ccv_nnc_tensor_free(a);
			ccv_nnc_tensor_free(scale);
			ccv_nnc_tensor_free(expected);
			ccv_nnc_tensor_free(actual);
			ccv_nnc_tensor_free(saved);
			ccv_nnc_tensor_free(ga32);
			ccv_nnc_tensor_free(gscale32);
			ccv_nnc_tensor_free(ga);
			ccv_nnc_tensor_free(gb);
			ccv_nnc_tensor_free(gscale);
			ccv_nnc_tensor_free(gsave);
		}
}

#include "case_main.h"
