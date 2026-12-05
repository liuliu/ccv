#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>

TEST_SETUP()
{
	ccv_nnc_init();
}

TEST_CASE("scatter add a tensor")
{
	float bp[] = {
		1, 2,
		2, 3,
	};
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 3, 2), 0);
	int ip[] = {1, 1};
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 2), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(bp, CPU_TENSOR_NHWC(32F, 2, 2), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(3, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(b, indices), TENSOR_LIST(a), 0);
	float atp[] = {
		0, 0,
		3, 5,
		0, 0,
	};
	ccv_nnc_tensor_t const at = ccv_nnc_tensor(atp, CPU_TENSOR_NHWC(32F, 3, 2), 0);
	REQUIRE_TENSOR_EQ(a, &at, "should be equal");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(b);
}

TEST_CASE("scatter add a 1d tensor")
{
	float bp[] = {
		4, 3, 5,
	};
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 5), 0);
	int ip[] = {3, 2, 4};
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 3), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(bp, CPU_TENSOR_NHWC(32F, 3), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(5, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(b, indices), TENSOR_LIST(a), 0);
	float atp[] = {
		0, 0, 3, 4, 5
	};
	ccv_nnc_tensor_t const at = ccv_nnc_tensor(atp, CPU_TENSOR_NHWC(32F, 5), 0);
	REQUIRE_TENSOR_EQ(a, &at, "should be equal");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(b);
}

TEST_CASE("scatter add a tensor view")
{
	float bp[] = {
		0, 3, 4, 0,
		0, 1, 5, 0,
	};
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 3, 4), 0);
	int i;
	for (i = 0; i < 3 * 4; i++)
		a->data.f32[i] = i;
	ccv_nnc_tensor_view_t* const av = ccv_nnc_tensor_view_new(a, CPU_TENSOR_NHWC(32F, 3, 2), DIM_ALLOC(0, 1), DIM_ALLOC(4, 1));
	int ip[] = {1, 1};
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 2), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(bp, CPU_TENSOR_NHWC(32F, 2, 4), 0);
	ccv_nnc_tensor_view_t* const bv = ccv_nnc_tensor_view_new(b, CPU_TENSOR_NHWC(32F, 2, 2), DIM_ALLOC(0, 1), DIM_ALLOC(4, 1));
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(3, 0), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)bv, indices), TENSOR_LIST((ccv_nnc_tensor_t*)av), 0);
	float atp[] = {
		0, 0, 0, 3,
		4, 4, 9, 7,
		8, 0, 0, 11,
	};
	ccv_nnc_tensor_t const at = ccv_nnc_tensor(atp, CPU_TENSOR_NHWC(32F, 3, 4), 0);
	REQUIRE_TENSOR_EQ(a, &at, "should be equal");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_view_free(av);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_view_free(bv);
}

TEST_CASE("backward scatter add a tensor")
{
	float ap[] = {
		1, 2,
		2, 3,
		3, 4,
	};
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(ap, CPU_TENSOR_NHWC(32F, 3, 2), 0);
	int ip[] = {1, 1};
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 2), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 2, 2), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_BACKWARD(3), ccv_nnc_no_hint, 0, TENSOR_LIST(a, 0, indices), TENSOR_LIST(b), 0);
	float btp[] = {
		2, 3,
		2, 3,
	};
	ccv_nnc_tensor_t const bt = ccv_nnc_tensor(btp, CPU_TENSOR_NHWC(32F, 2, 2), 0);
	REQUIRE_TENSOR_EQ(b, &bt, "should be equal");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(b);
}

TEST_CASE("backward scatter add a 1d tensor")
{
	float ap[] = {
		1, 2, 3, 4, 5
	};
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(ap, CPU_TENSOR_NHWC(32F, 5), 0);
	int ip[] = {3, 2, 4};
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 3), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 3), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_BACKWARD(5), ccv_nnc_no_hint, 0, TENSOR_LIST(a, 0, indices), TENSOR_LIST(b), 0);
	float btp[] = {
		4, 3, 5
	};
	ccv_nnc_tensor_t const bt = ccv_nnc_tensor(btp, CPU_TENSOR_NHWC(32F, 3), 0);
	REQUIRE_TENSOR_EQ(b, &bt, "should be equal");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(b);
}

TEST_CASE("backward scatter add a tensor view")
{
	float ap[] = {
		1, 2, 3, 4,
		2, 3, 4, 5,
		3, 4, 5, 6,
	};
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(ap, CPU_TENSOR_NHWC(32F, 3, 4), 0);
	ccv_nnc_tensor_view_t* const av = ccv_nnc_tensor_view_new(a, CPU_TENSOR_NHWC(32F, 3, 2), DIM_ALLOC(0, 1), DIM_ALLOC(4, 1));
	int ip[] = {1, 1};
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 2), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 2, 4), 0);
	memset(b->data.f32, 0, 2 * 4 * sizeof(float));
	ccv_nnc_tensor_view_t* const bv = ccv_nnc_tensor_view_new(b, CPU_TENSOR_NHWC(32F, 2, 2), DIM_ALLOC(0, 1), DIM_ALLOC(4, 1));
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_BACKWARD(3), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)av, 0, indices), TENSOR_LIST((ccv_nnc_tensor_t*)bv), 0);
	float btp[] = {
		0, 3, 4, 0,
		0, 3, 4, 0,
	};
	ccv_nnc_tensor_t const bt = ccv_nnc_tensor(btp, CPU_TENSOR_NHWC(32F, 2, 4), 0);
	REQUIRE_TENSOR_EQ(b, &bt, "should be equal");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_view_free(av);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_view_free(bv);
}

TEST_CASE("scatter add a tensor with model")
{
	float bp[] = {
		1, 2,
		2, 3,
	};
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 3, 2), 0);
	int ip[] = {1, 1};
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 2), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(bp, CPU_TENSOR_NHWC(32F, 2, 2), 0);
	ccv_cnnp_model_t* const scatter_add = ccv_cnnp_scatter_add(3, 0, "scatter_add");
	ccv_cnnp_model_compile(scatter_add, TENSOR_PARAM_LIST(b->info, indices->info), CMD_NOOP(), CMD_NOOP());
	ccv_cnnp_model_evaluate(scatter_add, (ccv_cnnp_evaluate_param_t){
		.requires_grad = 0,
	}, TENSOR_LIST(b, indices), TENSOR_LIST(a), 0, 0);
	float atp[] = {
		0, 0,
		3, 5,
		0, 0,
	};
	ccv_nnc_tensor_t const at = ccv_nnc_tensor(atp, CPU_TENSOR_NHWC(32F, 3, 2), 0);
	REQUIRE_TENSOR_EQ(a, &at, "should be equal");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(b);
	ccv_cnnp_model_free(scatter_add);
}

TEST_CASE("scatter add with an addend and its gate")
{
	float ap[] = {
		1, 2, 3,
		4, 5, 6,
		7, 8, 9,
		10, 11, 12,
	};
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(ap, CPU_TENSOR_NHWC(32F, 4, 3), 0);
	int ip[] = {1, 0, 1, 0};
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 4), 0);
	float cp[] = {
		0.5, -1, 2,
		4, 0, -8,
	};
	ccv_nnc_tensor_t* const addend = ccv_nnc_tensor_new(cp, CPU_TENSOR_NHWC(32F, 2, 3), 0);
	float gp[] = {0, 1.5};
	ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(gp, CPU_TENSOR_NHWC(32F, 2, 1), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 2, 3), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(2, 2), ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, addend, gate), TENSOR_LIST(b), 0);
	const float s0 = 0.5, s1 = 1 / (1 + expf(-1.5));
	float btp[] = {
		14 + s0 * 0.5, 16 - s0, 18 + s0 * 2,
		8 + s1 * 4, 10, 12 - s1 * 8,
	};
	ccv_nnc_tensor_t bt = ccv_nnc_tensor(btp, CPU_TENSOR_NHWC(32F, 2, 3), 0);
	REQUIRE_TENSOR_EQ(b, &bt, "the scattered sum should add the addend scaled by the sigmoid of its gate");
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(2, 2), ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, addend), TENSOR_LIST(b), 0);
	float bup[] = {
		14.5, 15, 20,
		12, 10, 4,
	};
	ccv_nnc_tensor_t bu = ccv_nnc_tensor(bup, CPU_TENSOR_NHWC(32F, 2, 3), 0);
	REQUIRE_TENSOR_EQ(b, &bu, "without a gate the scattered sum should add the addend");
	const ccv_nnc_cmd_t cmd = CMD_SCATTER_ADD_FORWARD(2, 2);
	REQUIRE(!ccv_nnc_cmd_allow_inplace(cmd, 0, 4, 0, 1), "scattered input rows cannot alias output");
	REQUIRE(ccv_nnc_cmd_allow_inplace(cmd, 2, 4, 0, 1), "addend can alias output");
	REQUIRE(!ccv_nnc_cmd_allow_inplace(cmd, 3, 4, 0, 1), "gate cannot alias output");
	uint64_t in_mask = 11u, out_mask = 1u;
	REQUIRE(!ccv_nnc_cmd_bitmask(cmd, 4, 1, &in_mask, 1, &out_mask, 1), "gate without addend should be rejected by bitmask");
	memcpy(b->data.f32, cp, sizeof(cp));
	ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, b, gate), TENSOR_LIST(b), 0);
	REQUIRE_TENSOR_EQ(b, &bt, "in-place gated addend should match out-of-place");
	memcpy(b->data.f32, cp, sizeof(cp));
	ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, b), TENSOR_LIST(b), 0);
	REQUIRE_TENSOR_EQ(b, &bu, "in-place ungated addend should match out-of-place");
	// Strided 1-D view in-place must preserve interleaved backing elements.
	float z1d[] = {0, 0, 0};
	int i1d[] = {0, 1, 2};
	float backing[] = {10, 100, 20, 100, 30, 100};
	float g1d[] = {0, 0, 0};
	ccv_nnc_tensor_t* const a1d = ccv_nnc_tensor_new(z1d, CPU_TENSOR_NHWC(32F, 3), 0);
	ccv_nnc_tensor_t* const idx1d = ccv_nnc_tensor_new(i1d, CPU_TENSOR_NHWC(32S, 3), 0);
	ccv_nnc_tensor_t* const buf1d = ccv_nnc_tensor_new(backing, CPU_TENSOR_NHWC(32F, 6), 0);
	ccv_nnc_tensor_view_t* const v1d = ccv_nnc_tensor_view_new(buf1d, CPU_TENSOR_NHWC(32F, 3), DIM_ALLOC(0), DIM_ALLOC(2));
	ccv_nnc_tensor_t* const gate1d = ccv_nnc_tensor_new(g1d, CPU_TENSOR_NHWC(32F, 3), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(3, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(a1d, idx1d, (ccv_nnc_tensor_t*)v1d, gate1d), TENSOR_LIST((ccv_nnc_tensor_t*)v1d), 0);
	float expected_backing[] = {5, 100, 10, 100, 15, 100};
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, buf1d->data.f32, expected_backing, 6, 1e-5, "strided 1-D in-place scatter add should respect stride");
	ccv_nnc_tensor_view_free(v1d);
	ccv_nnc_tensor_free(buf1d);
	ccv_nnc_tensor_free(gate1d);
	ccv_nnc_tensor_free(idx1d);
	ccv_nnc_tensor_free(a1d);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(addend);
	ccv_nnc_tensor_free(gate);
	ccv_nnc_tensor_free(b);
}

#include "case_main.h"
