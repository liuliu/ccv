#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
#include <3rdparty/dsfmt/dSFMT.h>
#include <math.h>

TEST_SETUP()
{
	ccv_nnc_init();
}

TEST_CASE("tanh squared ReLU model copies the soft cap and differentiates from the output")
{
	ccv_cnnp_model_t* const original = ccv_cnnp_tanh_squared_relu(7, "activation");
	ccv_cnnp_model_t* const model = ccv_cnnp_model_copy(original, 1);
	ccv_cnnp_model_free(original);
	const ccv_nnc_tensor_param_t params = CPU_TENSOR_NHWC(32F, 1025);
	ccv_cnnp_model_compile(model, &params, 1, CMD_NOOP(), CMD_NOOP());
	ccv_nnc_tensor_t* const x = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_tensor_t* const y = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_tensor_t* const g = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_tensor_t* const dx = ccv_nnc_tensor_new(0, params, 0);
	int i;
	for (i = 0; i < 1025; i++)
	{
		x->data.f32[i] = (i - 512) * 0.125f;
		g->data.f32[i] = (i % 17 - 8) * 0.125f;
		dx->data.f32[i] = 0;
	}
	ccv_cnnp_model_evaluate(model, (ccv_cnnp_evaluate_param_t){.requires_grad = 1}, TENSOR_LIST(x), TENSOR_LIST(y), 0, 0);
	ccv_cnnp_model_backward(model, TENSOR_LIST(g), TENSOR_LIST(dx), 0, 0);
	for (i = 0; i < 1025; i++)
	{
		const float a = ccv_max(0, 7 * tanhf((i - 512) / 56.f));
		const float expected_dx = (i % 17 - 8) * 0.125f * 2 * a * (1 - a * a / 49);
		REQUIRE(fabsf(y->data.f32[i] - a * a) < 2e-5f, "squared ReLU at %d", i);
		REQUIRE(fabsf(dx->data.f32[i] - expected_dx) < 1e-5f, "squared ReLU gradient at %d", i);
	}
	ccv_cnnp_model_free(model);
	ccv_nnc_tensor_free(x);
	ccv_nnc_tensor_free(y);
	ccv_nnc_tensor_free(g);
	ccv_nnc_tensor_free(dx);
}

TEST_CASE("tanh squared ReLU and its gradient match the CPU reference on GPU")
{
	GUARD_ELSE_RETURN((ccv_nnc_cmd_ok(CCV_NNC_TANH_SQUARED_RELU_FORWARD, CCV_NNC_BACKEND_MPS) && ccv_nnc_cmd_ok(CCV_NNC_TANH_SQUARED_RELU_BACKWARD, CCV_NNC_BACKEND_MPS)) ||
		(ccv_nnc_cmd_ok(CCV_NNC_TANH_SQUARED_RELU_FORWARD, CCV_NNC_BACKEND_GPU_REF) && ccv_nnc_cmd_ok(CCV_NNC_TANH_SQUARED_RELU_BACKWARD, CCV_NNC_BACKEND_GPU_REF)));
	const ccv_nnc_cmd_t forward = CMD_TANH_SQUARED_RELU_FORWARD(16);
	const ccv_nnc_cmd_t backward = CMD_TANH_SQUARED_RELU_BACKWARD(16);
	const uint64_t old_flags = ccv_nnc_flags();
	const struct {
		int count;
		uint64_t flags;
		int unit_gradient;
	} cases[] = {
		{4096, 0, 0},
		{2049, 0, 0},
		{2049, CCV_NNC_DISABLE_MFA, 0},
		{2049, 0, 1},
		// Reuse the same vectorized pipeline for a larger runtime length.
		{4100, CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M, 0},
		{8196, CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M, 0},
	};
	int mode, i;
	for (mode = 0; mode < sizeof(cases) / sizeof(cases[0]); mode++)
	{
		const int count = cases[mode].count;
		const int unit_gradient = cases[mode].unit_gradient;
		const ccv_nnc_tensor_param_t params = mode % 2 ? CPU_TENSOR_NCHW(32F, 1, count, 1, 1) : CPU_TENSOR_NHWC(32F, 1, 1, 1, count);
		ccv_nnc_tensor_t* const x = ccv_nnc_tensor_new(0, params, 0);
		ccv_nnc_tensor_t* const g = ccv_nnc_tensor_new(0, x->info, 0);
		ccv_nnc_tensor_t* const y = ccv_nnc_tensor_new(0, x->info, 0);
		ccv_nnc_tensor_t* const dx = ccv_nnc_tensor_new(0, x->info, 0);
		for (i = 0; i < count; i++)
		{
			x->data.f32[i] = (i % 257 - 128) * 0.25f;
			g->data.f32[i] = (i % 17 - 8) * 0.125f;
		}
		ccv_nnc_tensor_param_t gpu_params = params;
		gpu_params.type = CCV_TENSOR_GPU_MEMORY;
		ccv_nnc_tensor_t* const gx = ccv_nnc_tensor_new(0, gpu_params, 0);
		ccv_nnc_tensor_t* const gg = ccv_nnc_tensor_new(0, gx->info, 0);
		ccv_nnc_tensor_t* const gy = ccv_nnc_tensor_new(0, gx->info, 0);
		ccv_nnc_tensor_t* const gdx = ccv_nnc_tensor_new(0, gx->info, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(x, g), TENSOR_LIST(gx, gg), 0);
		ccv_nnc_enable_flag(cases[mode].flags);
		const int f = ccv_nnc_cmd_exec(forward, ccv_nnc_no_hint, 0, TENSOR_LIST(gx), TENSOR_LIST(gy), 0);
		const int b = ccv_nnc_cmd_exec(backward, ccv_nnc_no_hint, 0, TENSOR_LIST(unit_gradient ? 0 : gg, 0, gy), TENSOR_LIST(gdx), 0);
		ccv_nnc_disable_flag(cases[mode].flags & ~old_flags);
		REQUIRE_EQ(f, CCV_NNC_EXEC_SUCCESS, "forward should run");
		REQUIRE_EQ(b, CCV_NNC_EXEC_SUCCESS, "backward should run");
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gy, gdx), TENSOR_LIST(y, dx), 0);
		// Compute the CPU reference in place after the GPU inputs are consumed.
		REQUIRE_EQ(ccv_nnc_cmd_exec(forward, ccv_nnc_no_hint, 0, TENSOR_LIST(x), TENSOR_LIST(x), 0), CCV_NNC_EXEC_SUCCESS, "CPU forward should run");
		REQUIRE_EQ(ccv_nnc_cmd_exec(backward, ccv_nnc_no_hint, 0, TENSOR_LIST(unit_gradient ? 0 : g, 0, x), TENSOR_LIST(g), 0), CCV_NNC_EXEC_SUCCESS, "CPU backward should run");
		REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, x->data.f32, y->data.f32, count, 2e-4, "forward should match CPU (mode %d)", mode);
		REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, g->data.f32, dx->data.f32, count, 3e-5, "backward should match CPU (mode %d)", mode);
		ccv_nnc_tensor_free(x);
		ccv_nnc_tensor_free(g);
		ccv_nnc_tensor_free(y);
		ccv_nnc_tensor_free(dx);
		ccv_nnc_tensor_free(gx);
		ccv_nnc_tensor_free(gg);
		ccv_nnc_tensor_free(gy);
		ccv_nnc_tensor_free(gdx);
	}
}

TEST_CASE("tanh squared ReLU preserves half precision rounding on MPS")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_TANH_SQUARED_RELU_FORWARD, CCV_NNC_BACKEND_MPS));
	const int count = 4100;
	ccv_nnc_tensor_t* const x = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, count), 0);
	ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, count), 0);
	ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, expected->info, 0);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 0);
	int i, mode;
	for (i = 0; i < count; i++)
		x->data.f32[i] = (dsfmt_genrand_open_close(&dsfmt) * 2 - 1) * 32;
	ccv_nnc_tensor_t* const gx = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, count), 0);
	ccv_nnc_tensor_t* const gy = ccv_nnc_tensor_new(0, gx->info, 0);
	ccv_nnc_tensor_t* const gz = ccv_nnc_tensor_new(0, gx->info, 0);
	const uint64_t old_flags = ccv_nnc_flags();
	for (mode = 0; mode < 2; mode++)
	{
		ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(x), TENSOR_LIST(expected), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(expected), TENSOR_LIST(gx), 0);
		if (mode == 1)
			ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA);
		ccv_nnc_cmd_exec(CMD_TANH_FORWARD(16), ccv_nnc_no_hint, 0, TENSOR_LIST(gx), TENSOR_LIST(gy), 0);
		ccv_nnc_cmd_exec(CMD_CLAMP_FORWARD(0, NAN), ccv_nnc_no_hint, 0, TENSOR_LIST(gy), TENSOR_LIST(gz), 0);
		ccv_nnc_cmd_exec(CMD_MUL_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(gz, gz), TENSOR_LIST(gy), 0);
		const int status = ccv_nnc_cmd_exec(CMD_TANH_SQUARED_RELU_FORWARD(16), ccv_nnc_no_hint, 0, TENSOR_LIST(gx), TENSOR_LIST(gx), 0);
		if (!(old_flags & CCV_NNC_DISABLE_MFA))
			ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA);
		REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "fused tanh should run in place");
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gy, gx), TENSOR_LIST(expected, actual), 0);
		REQUIRE_ARRAY_EQ(uint16_t, (uint16_t*)expected->data.f16, (uint16_t*)actual->data.f16, count, "round to FP16 before squaring (mode %d)", mode);
	}
	ccv_nnc_tensor_free(gz);
	ccv_nnc_tensor_free(gy);
	ccv_nnc_tensor_free(gx);
	ccv_nnc_tensor_free(actual);
	ccv_nnc_tensor_free(expected);
	ccv_nnc_tensor_free(x);
}

#include "case_main.h"
