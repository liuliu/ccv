#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <3rdparty/dsfmt/dSFMT.h>

TEST_SETUP()
{
	ccv_nnc_init();
}

TEST_TEARDOWN()
{
}

TEST_CASE("scatter add a tensor")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_GPU_REF) || ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
	float bp[] = {
		1, 2,
		2, 3,
	};
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 3, 2), 0);
	int ip[] = {1, 1};
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 2), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(bp, CPU_TENSOR_NHWC(32F, 2, 2), 0);
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 3, 2), 0);
	ccv_nnc_tensor_t* const gindices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 2, 2), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b, indices), TENSOR_LIST(gb, gindices), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(3, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(gb, gindices), TENSOR_LIST(ga), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ga), TENSOR_LIST(a), 0);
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
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(gindices);
	ccv_nnc_tensor_free(gb);
}

TEST_CASE("scatter add a 1d tensor")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_GPU_REF) || ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
	float bp[] = {
		4, 3, 5,
	};
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 5), 0);
	int ip[] = {3, 2, 4};
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 3), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(bp, CPU_TENSOR_NHWC(32F, 3), 0);
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 5), 0);
	ccv_nnc_tensor_t* const gindices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 3), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 3), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b, indices), TENSOR_LIST(gb, gindices), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(5, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(gb, gindices), TENSOR_LIST(ga), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ga), TENSOR_LIST(a), 0);
	float atp[] = {
		0, 0, 3, 4, 5
	};
	ccv_nnc_tensor_t const at = ccv_nnc_tensor(atp, CPU_TENSOR_NHWC(32F, 5), 0);
	REQUIRE_TENSOR_EQ(a, &at, "should be equal");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(gindices);
	ccv_nnc_tensor_free(gb);
}

TEST_CASE("scatter add a tensor view")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_GPU_REF) || ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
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
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 3, 4), 0);
	ccv_nnc_tensor_view_t* const gav = ccv_nnc_tensor_view_new(ga, GPU_TENSOR_NHWC(000, 32F, 3, 2), DIM_ALLOC(0, 1), DIM_ALLOC(4, 1));
	ccv_nnc_tensor_t* const gindices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 2, 4), 0);
	ccv_nnc_tensor_view_t* const gbv = ccv_nnc_tensor_view_new(gb, GPU_TENSOR_NHWC(000, 32F, 2, 2), DIM_ALLOC(0, 1), DIM_ALLOC(4, 1));
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, b), TENSOR_LIST(ga, gindices, gb), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(3, 0), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)gbv, gindices), TENSOR_LIST((ccv_nnc_tensor_t*)gav), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ga), TENSOR_LIST(a), 0);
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
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_view_free(gav);
	ccv_nnc_tensor_free(gindices);
	ccv_nnc_tensor_free(gb);
	ccv_nnc_tensor_view_free(gbv);
}

TEST_CASE("backward scatter add a tensor")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_BACKWARD, CCV_NNC_BACKEND_GPU_REF) || ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_BACKWARD, CCV_NNC_BACKEND_MPS));
	float ap[] = {
		1, 2,
		2, 3,
		3, 4,
	};
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(ap, CPU_TENSOR_NHWC(32F, 3, 2), 0);
	int ip[] = {1, 1};
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 2), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 2, 2), 0);
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 3, 2), 0);
	ccv_nnc_tensor_t* const gindices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 2, 2), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices), TENSOR_LIST(ga, gindices), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_BACKWARD(3), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, 0, gindices), TENSOR_LIST(gb), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(b), 0);
	float btp[] = {
		2, 3,
		2, 3,
	};
	ccv_nnc_tensor_t const bt = ccv_nnc_tensor(btp, CPU_TENSOR_NHWC(32F, 2, 2), 0);
	REQUIRE_TENSOR_EQ(b, &bt, "should be equal");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(gindices);
	ccv_nnc_tensor_free(gb);
}

TEST_CASE("backward scatter add a 1d tensor")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_BACKWARD, CCV_NNC_BACKEND_GPU_REF) || ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_BACKWARD, CCV_NNC_BACKEND_MPS));
	float ap[] = {
		1, 2, 3, 4, 5
	};
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(ap, CPU_TENSOR_NHWC(32F, 5), 0);
	int ip[] = {3, 2, 4};
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 3), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 3), 0);
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 5), 0);
	ccv_nnc_tensor_t* const gindices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 3), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 3), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices), TENSOR_LIST(ga, gindices), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_BACKWARD(5), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, 0, gindices), TENSOR_LIST(gb), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(b), 0);
	float btp[] = {
		4, 3, 5
	};
	ccv_nnc_tensor_t const bt = ccv_nnc_tensor(btp, CPU_TENSOR_NHWC(32F, 3), 0);
	REQUIRE_TENSOR_EQ(b, &bt, "should be equal");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(gindices);
	ccv_nnc_tensor_free(gb);
}

TEST_CASE("backward scatter add a tensor view")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_BACKWARD, CCV_NNC_BACKEND_GPU_REF) || ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_BACKWARD, CCV_NNC_BACKEND_MPS));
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
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 3, 4), 0);
	ccv_nnc_tensor_view_t* const gav = ccv_nnc_tensor_view_new(ga, GPU_TENSOR_NHWC(000, 32F, 3, 2), DIM_ALLOC(0, 1), DIM_ALLOC(4, 1));
	ccv_nnc_tensor_t* const gindices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 2, 4), 0);
	ccv_nnc_tensor_view_t* const gbv = ccv_nnc_tensor_view_new(gb, GPU_TENSOR_NHWC(000, 32F, 2, 2), DIM_ALLOC(0, 1), DIM_ALLOC(4, 1));
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, b), TENSOR_LIST(ga, gindices, gb), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_BACKWARD(3), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)gav, 0, gindices), TENSOR_LIST((ccv_nnc_tensor_t*)gbv), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(b), 0);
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
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_view_free(gav);
	ccv_nnc_tensor_free(gindices);
	ccv_nnc_tensor_free(gb);
	ccv_nnc_tensor_view_free(gbv);
}

TEST_CASE("scatter add with half precision")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_GPU_REF) || ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 0);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 10), 0);
	int i;
	for (i = 0; i < 10 * 10; i++)
		a->data.f32[i] = dsfmt_genrand_open_close(&dsfmt);
	ccv_nnc_tensor_t* const a16 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10, 10), 0);
	ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(a16), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 10), 0);
	for (i = 0; i < 10; i++)
		indices->data.i32[i] = i * 9 + 1;
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 100, 10), 0);
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 10, 10), 0);
	ccv_nnc_tensor_t* const gindices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 10), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 100, 10), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a16, indices), TENSOR_LIST(ga, gindices), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(100, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gindices), TENSOR_LIST(gb), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(b), 0);
	ccv_nnc_tensor_t* const bt = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 100, 10), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(100, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(a16, indices), TENSOR_LIST(bt), 0);
	ccv_nnc_tensor_t* const b32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 100, 10), 0);
	ccv_nnc_tensor_t* const bt32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 100, 10), 0);
	ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b, bt), TENSOR_LIST(b32, bt32), 0);
	REQUIRE_TENSOR_EQ(b32, bt32, "should be equal");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(gindices);
	ccv_nnc_tensor_free(gb);
	ccv_nnc_tensor_free(a16);
	ccv_nnc_tensor_free(bt);
	ccv_nnc_tensor_free(b32);
	ccv_nnc_tensor_free(bt32);
}

TEST_CASE("backward scatter add with half precision")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_BACKWARD, CCV_NNC_BACKEND_GPU_REF) || ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_BACKWARD, CCV_NNC_BACKEND_MPS));
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 0);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 100, 10), 0);
	int i;
	for (i = 0; i < 100 * 10; i++)
		a->data.f32[i] = dsfmt_genrand_open_close(&dsfmt);
	ccv_nnc_tensor_t* const a16 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 100, 10), 0);
	ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(a16), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 10), 0);
	for (i = 0; i < 10; i++)
		indices->data.i32[i] = i * 9 + 1;
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10, 10), 0);
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 100, 10), 0);
	ccv_nnc_tensor_t* const gindices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 10), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 10, 10), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a16, indices), TENSOR_LIST(ga, gindices), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_BACKWARD(100), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, 0, gindices), TENSOR_LIST(gb), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(b), 0);
	ccv_nnc_tensor_t* const bt = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10, 10), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_BACKWARD(100), ccv_nnc_no_hint, 0, TENSOR_LIST(a16, 0, indices), TENSOR_LIST(bt), 0);
	ccv_nnc_tensor_t* const b32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 10), 0);
	ccv_nnc_tensor_t* const bt32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 10), 0);
	ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(b, bt), TENSOR_LIST(b32, bt32), 0);
	REQUIRE_TENSOR_EQ(b32, bt32, "should be equal");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(b);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(gindices);
	ccv_nnc_tensor_free(gb);
	ccv_nnc_tensor_free(a16);
	ccv_nnc_tensor_free(bt);
	ccv_nnc_tensor_free(b32);
	ccv_nnc_tensor_free(bt32);
}

TEST_CASE("scatter add sums rows directly for one output with MFA")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
	const int input_rows = 6;
	const int columns = 64;
	ccv_nnc_tensor_t* const input = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, input_rows, columns), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, input_rows), 0);
	int i;
	for (i = 0; i < input_rows * columns; i++)
		input->data.f32[i] = (float)((i % 17) - 8) * 0.125f;
	for (i = 0; i < input_rows; i++)
		indices->data.i32[i] = 0;
	ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, columns), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(input, indices), TENSOR_LIST(expected), 0);
	ccv_nnc_tensor_t* const gpu_input = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, input_rows, columns), 0);
	ccv_nnc_tensor_t* const gpu_indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, input_rows), 0);
	ccv_nnc_tensor_t* const gpu_output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, columns), 0);
	ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, columns), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(input, indices), TENSOR_LIST(gpu_input, gpu_indices), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_input, gpu_indices), TENSOR_LIST(gpu_output), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_output), TENSOR_LIST(output), 0);
	REQUIRE_TENSOR_EQ(output, expected, "single-output MFA scatter should match the CPU reference");
	ccv_nnc_tensor_free(input);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(expected);
	ccv_nnc_tensor_free(gpu_input);
	ccv_nnc_tensor_free(gpu_indices);
	ccv_nnc_tensor_free(gpu_output);
	ccv_nnc_tensor_free(output);
}

TEST_CASE("scatter add reduces six float rows per output at 4096 outputs with MFA")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
	const int output_rows = 4096;
	const int count_per_output = 6;
	const int input_rows = output_rows * count_per_output;
	const int columns = 64;
	ccv_nnc_tensor_t* const input = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, input_rows, columns), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, input_rows), 0);
	int i;
	for (i = 0; i < input_rows * columns; i++)
		input->data.f32[i] = (float)((i % 13) - 6) * 0.125f;
	for (i = 0; i < input_rows; i++)
		indices->data.i32[i] = (i * 5) % output_rows;
	ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, output_rows, columns), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(output_rows, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(input, indices), TENSOR_LIST(expected), 0);
	ccv_nnc_tensor_t* const gpu_input = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, input_rows, columns), 0);
	ccv_nnc_tensor_t* const gpu_indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, input_rows), 0);
	ccv_nnc_tensor_t* const gpu_output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, output_rows, columns), 0);
	ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, output_rows, columns), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(input, indices), TENSOR_LIST(gpu_input, gpu_indices), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(output_rows, count_per_output), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_input, gpu_indices), TENSOR_LIST(gpu_output), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_output), TENSOR_LIST(output), 0);
	REQUIRE_TENSOR_EQ(output, expected, "fixed-count MFA scatter should match the CPU reference");
	ccv_nnc_tensor_free(input);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(expected);
	ccv_nnc_tensor_free(gpu_input);
	ccv_nnc_tensor_free(gpu_indices);
	ccv_nnc_tensor_free(gpu_output);
	ccv_nnc_tensor_free(output);
}

TEST_CASE("scatter add deterministically reduces a non-power-of-two fixed count with MFA")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
	const int output_rows = 5;
	const int count_per_output = 17;
	const int input_rows = output_rows * count_per_output;
	const int columns = 64;
	ccv_nnc_tensor_t* const input = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, input_rows, columns), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, input_rows), 0);
	int i;
	for (i = 0; i < input_rows; i++)
		indices->data.i32[i] = i % output_rows;
	uint32_t random = 1;
	for (i = input_rows - 1; i > 0; i--)
	{
		random = random * 1664525u + 1013904223u;
		const int j = random % (i + 1);
		const int swap = indices->data.i32[i];
		indices->data.i32[i] = indices->data.i32[j];
		indices->data.i32[j] = swap;
	}
	int seen[5] = {0};
	for (i = 0; i < input_rows; i++)
	{
		const int slot = seen[indices->data.i32[i]]++;
		const float value = slot == 0 ? 1e20f : (slot == 2 ? -1e20f : 1);
		int j;
		for (j = 0; j < columns; j++)
			input->data.f32[i * columns + j] = value;
	}
	ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, output_rows, columns), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(output_rows, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(input, indices), TENSOR_LIST(expected), 0);
	ccv_nnc_tensor_t* const gpu_input = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, input_rows, columns), 0);
	ccv_nnc_tensor_t* const gpu_indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, input_rows), 0);
	ccv_nnc_tensor_t* const gpu_output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, output_rows, columns), 0);
	ccv_nnc_tensor_t* const first_output = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, output_rows, columns), 0);
	ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, output_rows, columns), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(input, indices), TENSOR_LIST(gpu_input, gpu_indices), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(output_rows, count_per_output), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_input, gpu_indices), TENSOR_LIST(gpu_output), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_output), TENSOR_LIST(first_output), 0);
	REQUIRE_TENSOR_EQ(first_output, expected, "fixed-count MFA scatter should reduce in input-row order");
	for (i = 0; i < 10; i++)
	{
		ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(output_rows, count_per_output), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_input, gpu_indices), TENSOR_LIST(gpu_output), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_output), TENSOR_LIST(output), 0);
		REQUIRE_TENSOR_EQ(output, first_output, "fixed-count MFA scatter should be deterministic");
	}
	ccv_nnc_tensor_free(input);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(expected);
	ccv_nnc_tensor_free(gpu_input);
	ccv_nnc_tensor_free(gpu_indices);
	ccv_nnc_tensor_free(gpu_output);
	ccv_nnc_tensor_free(first_output);
	ccv_nnc_tensor_free(output);
}

// Scatters input_rows rows of columns into output_rows on MPS with an addend and, if gated, its gate
// logits, against the CPU reference; returns the largest difference. With gated == 2, MPS reads
// the gate logits as the middle column of a [output_rows, 3] tensor.
static float _scatter_add_addend_case_impl(const int datatype, const int input_rows, const int output_rows, const int count_per_output, const int columns, const int gated, const int inplace)
{
	ccv_nnc_tensor_t* const input = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, input_rows, columns), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, input_rows), 0);
	ccv_nnc_tensor_t* const addend = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, output_rows, columns), 0);
	ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, output_rows, 1), 0);
	int i;
	for (i = 0; i < input_rows * columns; i++)
		input->data.f32[i] = (float)((i % 13) - 6) * 0.125f;
	for (i = 0; i < input_rows; i++)
		indices->data.i32[i] = (i * 5) % output_rows;
	for (i = 0; i < output_rows * columns; i++)
		addend->data.f32[i] = (float)((i % 7) - 3) * 0.25f;
	for (i = 0; i < output_rows; i++)
		gate->data.f32[i] = (float)((i % 5) - 2) * 0.75f;
	ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, output_rows, columns), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(output_rows, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(input, indices, addend, gated ? gate : 0), TENSOR_LIST(expected), 0);
	ccv_nnc_tensor_t* const cast[3] = {
		ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, input_rows, columns), 0),
		ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, output_rows, columns), 0),
		ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, output_rows, 1), 0),
	};
	if (datatype == CCV_16F)
		ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(input, addend, gate), TENSOR_LIST(cast[0], cast[1], cast[2]), 0);
	ccv_nnc_tensor_param_t input_params = GPU_TENSOR_NHWC(000, 32F, input_rows, columns);
	ccv_nnc_tensor_param_t output_params = GPU_TENSOR_NHWC(000, 32F, output_rows, columns);
	ccv_nnc_tensor_param_t gate_params = GPU_TENSOR_NHWC(000, 32F, output_rows, 1);
	ccv_nnc_tensor_param_t wide_gate_params = GPU_TENSOR_NHWC(000, 32F, output_rows, 3);
	input_params.datatype = output_params.datatype = gate_params.datatype = wide_gate_params.datatype = datatype;
	ccv_nnc_tensor_t* const gpu_wide_gate = ccv_nnc_tensor_new(0, wide_gate_params, 0);
	int gate_ofs[CCV_NNC_MAX_DIM_ALLOC] = {0, 1};
	int gate_stride[CCV_NNC_MAX_DIM_ALLOC] = {3, 1};
	ccv_nnc_tensor_view_t* const gpu_gate_column = ccv_nnc_tensor_view_new(gpu_wide_gate, gate_params, gate_ofs, gate_stride);
	ccv_nnc_tensor_t* const gpu_input = ccv_nnc_tensor_new(0, input_params, 0);
	ccv_nnc_tensor_t* const gpu_indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, input_rows), 0);
	ccv_nnc_tensor_t* const gpu_addend = ccv_nnc_tensor_new(0, output_params, 0);
	ccv_nnc_tensor_t* const gpu_gate = ccv_nnc_tensor_new(0, gate_params, 0);
	ccv_nnc_tensor_t* const gpu_output = ccv_nnc_tensor_new(0, output_params, 0);
	if (datatype == CCV_16F)
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(cast[0], indices, cast[1], cast[2]), TENSOR_LIST(gpu_input, gpu_indices, gpu_addend, gpu_gate), 0);
	else
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(input, indices, addend, gate), TENSOR_LIST(gpu_input, gpu_indices, gpu_addend, gpu_gate), 0);
	if (gated == 2)
	{
		// The other columns hold logits that would change the result.
		ccv_nnc_tensor_t* const wide_gate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, output_rows, 3), 0);
		ccv_nnc_tensor_t* const half_wide_gate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, output_rows, 3), 0);
		for (i = 0; i < output_rows; i++)
		{
			wide_gate->data.f32[i * 3] = 5;
			wide_gate->data.f32[i * 3 + 1] = gate->data.f32[i];
			wide_gate->data.f32[i * 3 + 2] = -5;
		}
		if (datatype == CCV_16F)
		{
			ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(wide_gate), TENSOR_LIST(half_wide_gate), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(half_wide_gate), TENSOR_LIST(gpu_wide_gate), 0);
		} else
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(wide_gate), TENSOR_LIST(gpu_wide_gate), 0);
		ccv_nnc_tensor_free(wide_gate);
		ccv_nnc_tensor_free(half_wide_gate);
	}
	ccv_nnc_tensor_t* const gpu_gate_input = gated == 2 ? (ccv_nnc_tensor_t*)gpu_gate_column : (gated ? gpu_gate : 0);
	ccv_nnc_tensor_t* const gpu_dest = inplace ? gpu_addend : gpu_output;
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(output_rows, count_per_output), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_input, gpu_indices, gpu_addend, gpu_gate_input), TENSOR_LIST(gpu_dest), 0);
	ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, output_rows, columns), 0);
	ccv_nnc_tensor_t* const half_output = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, output_rows, columns), 0);
	if (datatype == CCV_16F)
	{
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_dest), TENSOR_LIST(half_output), 0);
		ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(half_output), TENSOR_LIST(output), 0);
	} else
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu_dest), TENSOR_LIST(output), 0);
	float difference = 0;
	for (i = 0; i < output_rows * columns; i++)
		difference = ccv_max(difference, fabsf(output->data.f32[i] - expected->data.f32[i]));
	ccv_nnc_tensor_free(input);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(addend);
	ccv_nnc_tensor_free(gate);
	ccv_nnc_tensor_free(expected);
	for (i = 0; i < 3; i++)
		ccv_nnc_tensor_free(cast[i]);
	ccv_nnc_tensor_free(gpu_input);
	ccv_nnc_tensor_free(gpu_indices);
	ccv_nnc_tensor_free(gpu_addend);
	ccv_nnc_tensor_free(gpu_gate);
	ccv_nnc_tensor_view_free(gpu_gate_column);
	ccv_nnc_tensor_free(gpu_wide_gate);
	ccv_nnc_tensor_free(gpu_output);
	ccv_nnc_tensor_free(output);
	ccv_nnc_tensor_free(half_output);
	return difference;
}

static float _scatter_add_addend_case(const int datatype, const int input_rows, const int output_rows, const int count_per_output, const int columns, const int gated)
{
	return _scatter_add_addend_case_impl(datatype, input_rows, output_rows, count_per_output, columns, gated, 0);
}

TEST_CASE("scatter add adds a gated addend on MPS")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
	// A mixture of experts' decode: eight routed rows into one, then the shared expert's row.
	REQUIRE(_scatter_add_addend_case(CCV_32F, 8, 1, 8, 2048, 1) <= 1e-5, "one output with a gated addend should match the CPU reference");
	REQUIRE(_scatter_add_addend_case(CCV_32F, 8, 1, 8, 2048, 0) <= 1e-5, "one output with an addend should match the CPU reference");
	// Many outputs take the inverse row kernels: by scan, then by atomics.
	REQUIRE(_scatter_add_addend_case(CCV_32F, 24, 3, 8, 64, 1) <= 1e-5, "a few outputs with a gated addend should match the CPU reference");
	REQUIRE(_scatter_add_addend_case(CCV_32F, 33 * 8, 33, 8, 2048, 1) <= 1e-5, "many outputs with a gated addend should match the CPU reference");
	REQUIRE(_scatter_add_addend_case(CCV_32F, 33 * 8, 33, 8, 64, 0) <= 1e-5, "many outputs with an addend should match the CPU reference");
	REQUIRE(_scatter_add_addend_case(CCV_16F, 8, 1, 8, 2048, 1) <= 1e-2, "half precision with a gated addend should match the CPU reference");
	// Columns that are not a multiple of 4 take MPSGraph.
	REQUIRE(_scatter_add_addend_case(CCV_32F, 12, 3, 4, 6, 1) <= 1e-5, "the MPSGraph path with a gated addend should match the CPU reference");
	REQUIRE(_scatter_add_addend_case(CCV_32F, 12, 3, 4, 6, 0) <= 1e-5, "the MPSGraph path with an addend should match the CPU reference");
	// The gate logits as a column of a wider tensor, as the router's GEMM gives them.
	REQUIRE(_scatter_add_addend_case(CCV_32F, 8, 1, 8, 2048, 2) <= 1e-5, "one output with a strided gate should match the CPU reference");
	REQUIRE(_scatter_add_addend_case(CCV_32F, 33 * 8, 33, 8, 2048, 2) <= 1e-5, "many outputs with a strided gate should match the CPU reference");
	REQUIRE(_scatter_add_addend_case(CCV_16F, 33 * 8, 33, 8, 64, 2) <= 1e-2, "half precision with a strided gate should match the CPU reference");
	REQUIRE(_scatter_add_addend_case(CCV_32F, 12, 3, 4, 6, 2) <= 1e-5, "the MPSGraph path with a strided gate should match the CPU reference");
	// In-place addend (input 2 == output 0) across single-output MFA, multi-output MFA and MPSGraph.
	REQUIRE(_scatter_add_addend_case_impl(CCV_32F, 8, 1, 8, 2048, 1, 1) <= 1e-5, "in-place one output with a gated addend should match the CPU reference");
	REQUIRE(_scatter_add_addend_case_impl(CCV_32F, 33 * 8, 33, 8, 2048, 2, 1) <= 1e-5, "in-place many outputs with a strided gate should match the CPU reference");
	REQUIRE(_scatter_add_addend_case_impl(CCV_16F, 33 * 8, 33, 8, 64, 0, 1) <= 1e-2, "in-place half precision with an ungated addend should match the CPU reference");
	REQUIRE(_scatter_add_addend_case_impl(CCV_32F, 12, 3, 4, 6, 1, 1) <= 1e-5, "in-place MPSGraph path with a gated addend should match the CPU reference");
}

TEST_CASE("scatter add handles misaligned addend view and rank-1 strided inputs on MPS")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_MPS));
	// Contiguous [1, 4] FP32 view at a 4-byte offset cannot bind as float4* and must fall back to MPSGraph.
	float ap[] = {1, 2, 3, 4, 5, 6, 7, 8};
	int ip[] = {0, 0};
	float add_backing[] = {99, 10, 20, 30, 40};
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(ap, CPU_TENSOR_NHWC(32F, 2, 4), 0);
	ccv_nnc_tensor_t* const hi = ccv_nnc_tensor_new(ip, CPU_TENSOR_NHWC(32S, 2), 0);
	ccv_nnc_tensor_t* const hadd_buf = ccv_nnc_tensor_new(add_backing, CPU_TENSOR_NHWC(32F, 1, 5), 0);
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 2, 4), 0);
	ccv_nnc_tensor_t* const gi = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2), 0);
	ccv_nnc_tensor_t* const gadd_buf = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, 5), 0);
	ccv_nnc_tensor_view_t* const gadd = ccv_nnc_tensor_view_new(gadd_buf, GPU_TENSOR_NHWC(000, 32F, 1, 4), DIM_ALLOC(0, 1), DIM_ALLOC(5, 1));
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, 4), 0);
	ccv_nnc_tensor_t* const hb = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, 4), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hi, hadd_buf), TENSOR_LIST(ga, gi, gadd_buf), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(1, 2), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gi, (ccv_nnc_tensor_t*)gadd), TENSOR_LIST(gb), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(hb), 0);
	float expected_aligned[] = {16, 28, 40, 52};
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, hb->data.f32, expected_aligned, 4, 1e-5, "misaligned addend view should produce exact output via MPSGraph");
	ccv_nnc_tensor_view_free(gadd);
	ccv_nnc_tensor_free(hb);
	ccv_nnc_tensor_free(gb);
	ccv_nnc_tensor_free(gadd_buf);
	ccv_nnc_tensor_free(gi);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(hadd_buf);
	ccv_nnc_tensor_free(hi);
	ccv_nnc_tensor_free(ha);
	// Rank-1 output with strided addend and strided column gate.
	float z1[] = {0, 0, 0};
	int i1[] = {0, 1, 2};
	float add_wide[] = {1, 99, 99, 2, 99, 99, 3, 99, 99};
	float gate_wide[] = {0, -9, -9, 1, -9, -9, 2, -9, -9};
	ccv_nnc_tensor_t* const ha1 = ccv_nnc_tensor_new(z1, CPU_TENSOR_NHWC(32F, 3), 0);
	ccv_nnc_tensor_t* const hi1 = ccv_nnc_tensor_new(i1, CPU_TENSOR_NHWC(32S, 3), 0);
	ccv_nnc_tensor_t* const hadd1 = ccv_nnc_tensor_new(add_wide, CPU_TENSOR_NHWC(32F, 9), 0);
	ccv_nnc_tensor_t* const hgate1 = ccv_nnc_tensor_new(gate_wide, CPU_TENSOR_NHWC(32F, 3, 3), 0);
	ccv_nnc_tensor_t* const ga1 = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 3), 0);
	ccv_nnc_tensor_t* const gi1 = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 3), 0);
	ccv_nnc_tensor_t* const gadd1_buf = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 9), 0);
	ccv_nnc_tensor_t* const ggate1_buf = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 3, 3), 0);
	ccv_nnc_tensor_view_t* const gadd1 = ccv_nnc_tensor_view_new(gadd1_buf, GPU_TENSOR_NHWC(000, 32F, 3), DIM_ALLOC(0), DIM_ALLOC(3));
	ccv_nnc_tensor_view_t* const ggate1 = ccv_nnc_tensor_view_new(ggate1_buf, GPU_TENSOR_NHWC(000, 32F, 3, 1), DIM_ALLOC(0, 0), DIM_ALLOC(3, 1));
	ccv_nnc_tensor_t* const gb1 = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 3), 0);
	ccv_nnc_tensor_t* const hb1 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 3), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha1, hi1, hadd1, hgate1), TENSOR_LIST(ga1, gi1, gadd1_buf, ggate1_buf), 0);
	ccv_nnc_cmd_exec(CMD_SCATTER_ADD_FORWARD(3, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(ga1, gi1, (ccv_nnc_tensor_t*)gadd1, (ccv_nnc_tensor_t*)ggate1), TENSOR_LIST(gb1), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb1), TENSOR_LIST(hb1), 0);
	float expected_1d[] = {1.0f / (1.0f + expf(0)), 2.0f / (1.0f + expf(-1)), 3.0f / (1.0f + expf(-2))};
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, hb1->data.f32, expected_1d, 3, 1e-5, "rank-1 strided addend and gate should preserve stride in MPSGraph");
	ccv_nnc_tensor_view_free(ggate1);
	ccv_nnc_tensor_view_free(gadd1);
	ccv_nnc_tensor_free(hb1);
	ccv_nnc_tensor_free(gb1);
	ccv_nnc_tensor_free(ggate1_buf);
	ccv_nnc_tensor_free(gadd1_buf);
	ccv_nnc_tensor_free(gi1);
	ccv_nnc_tensor_free(ga1);
	ccv_nnc_tensor_free(hgate1);
	ccv_nnc_tensor_free(hadd1);
	ccv_nnc_tensor_free(hi1);
	ccv_nnc_tensor_free(ha1);
}

#include "case_main.h"
