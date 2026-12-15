#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/mps/ccv_nnc_mps.h>
#include <3rdparty/dsfmt/dSFMT.h>
#include <math.h>
#include <string.h>
#include <nnc/ccv_nnc_trellis_builtin_table.inc>

TEST_SETUP()
{
	ccv_nnc_init();
}

static void _segmented_swiglu_fill(float* const data, const size_t count, const int multiplier, const int modulus, const float scale)
{
	size_t i;
	for (i = 0; i < count; i++)
		data[i] = (float)((int)((i * multiplier) % modulus) - modulus / 2) * scale;
}

static void _segmented_swiglu_reference(const float* const a, const int* const indices, const int* const counts,
	const float* const gate_w, const float* const up_w, const float* const route_weight,
	const int rows, const int segments, const int n, const int k, const float clamp, float* const output)
{
	int row = 0;
	int segment;
	for (segment = 0; segment < segments; segment++)
	{
		const int expert = indices[segment];
		int segment_row;
		for (segment_row = 0; segment_row < counts[segment]; segment_row++, row++)
		{
			int col;
			for (col = 0; col < n; col++)
			{
				float gate = 0;
				float up = 0;
				int inner;
				for (inner = 0; inner < k; inner++)
				{
					const size_t weight_index = ((size_t)expert * n + col) * k + inner;
					gate += a[(size_t)row * k + inner] * gate_w[weight_index];
					up += a[(size_t)row * k + inner] * up_w[weight_index];
				}
				if (clamp > 0)
				{
					gate = ccv_min(gate, clamp);
					up = ccv_min(ccv_max(up, -clamp), clamp);
				}
				output[(size_t)row * n + col] = route_weight[row] * up * gate / (1 + expf(-gate));
			}
		}
	}
	assert(row == rows);
}

TEST_CASE("segmented SwiGLU composes routed gate and up projections on CPU")
{
	const int rows = 17;
	const int segments = 5;
	const int experts = 8;
	const int n = 29;
	const int k = 31;
	const float clamp = 2.5f;
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const gate_w = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const up_w = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const route_weight = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, 1), 0);
	ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	float* const expected = (float*)ccmalloc(sizeof(float) * rows * n);
	const int selected[] = { 6, 2, 1, 7, 4 };
	const int rows_per_segment[] = { 4, 0, 6, 3, 4 };
	memcpy(indices->data.i32, selected, sizeof(selected));
	memcpy(counts->data.i32, rows_per_segment, sizeof(rows_per_segment));
	_segmented_swiglu_fill(a->data.f32, (size_t)rows * k, 17, 101, 1.0f / 64);
	_segmented_swiglu_fill(gate_w->data.f32, (size_t)experts * n * k, 29, 113, 1.0f / 512);
	_segmented_swiglu_fill(up_w->data.f32, (size_t)experts * n * k, 37, 127, 1.0f / 512);
	int i;
	for (i = 0; i < rows; i++)
		route_weight->data.f32[i] = (float)(i + 1) / rows;
	_segmented_swiglu_reference(a->data.f32, indices->data.i32, counts->data.i32,
		gate_w->data.f32, up_w->data.f32, route_weight->data.f32,
		rows, segments, n, k, clamp, expected);
	ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_FORWARD(clamp);
	command.backend = CCV_NNC_BACKEND_CPU_REF;
	REQUIRE_EQ(ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0,
		TENSOR_LIST(a, indices, counts, gate_w, up_w, route_weight), TENSOR_LIST(output), 0),
		CCV_NNC_EXEC_SUCCESS, "segmented SwiGLU should execute on CPU");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, expected, output->data.f32, rows * n, 1e-5,
		"segmented SwiGLU should match the high-level routed reference, including an empty segment");
	const float tiny_clamp = 1.0e-7f;
	_segmented_swiglu_reference(a->data.f32, indices->data.i32, counts->data.i32,
		gate_w->data.f32, up_w->data.f32, route_weight->data.f32,
		rows, segments, n, k, tiny_clamp, expected);
	command = CMD_SEGMENTED_SWIGLU_FORWARD(tiny_clamp);
	command.backend = CCV_NNC_BACKEND_CPU_REF;
	REQUIRE_EQ(ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0,
		TENSOR_LIST(a, indices, counts, gate_w, up_w, route_weight), TENSOR_LIST(output), 0),
		CCV_NNC_EXEC_SUCCESS, "segmented SwiGLU should apply every positive clamp");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, expected, output->data.f32, rows * n, 1e-9,
		"segmented SwiGLU should not use an epsilon threshold for clamp");
	ccv_nnc_tensor_param_t inferred = {};
	ccv_nnc_hint_tensor_auto(command, TENSOR_PARAM_LIST(a->info, indices->info, counts->info, gate_w->info, up_w->info, route_weight->info), ccv_nnc_no_hint, &inferred, 1);
	REQUIRE_EQ(inferred.dim[0], rows, "segmented SwiGLU should preserve the input row count");
	REQUIRE_EQ(inferred.dim[1], n, "segmented SwiGLU should infer the projection width");
	ccfree(expected);
	ccv_nnc_tensor_free(output);
	ccv_nnc_tensor_free(route_weight);
	ccv_nnc_tensor_free(up_w);
	ccv_nnc_tensor_free(gate_w);
	ccv_nnc_tensor_free(counts);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(a);
}

TEST_CASE("segmented SwiGLU soft caps the gate's linear factor and up on CPU")
{
	const int rows = 17;
	const int segments = 5;
	const int experts = 8;
	const int n = 29;
	const int k = 31;
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const gate_w = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const up_w = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const route_weight = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, 1), 0);
	ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	float* const uncapped = (float*)ccmalloc(sizeof(float) * rows * n);
	const int selected[] = { 6, 2, 1, 7, 4 };
	const int rows_per_segment[] = { 4, 0, 6, 3, 4 };
	memcpy(indices->data.i32, selected, sizeof(selected));
	memcpy(counts->data.i32, rows_per_segment, sizeof(rows_per_segment));
	_segmented_swiglu_fill(a->data.f32, (size_t)rows * k, 17, 101, 1.0f / 64);
	_segmented_swiglu_fill(gate_w->data.f32, (size_t)experts * n * k, 29, 113, 1.0f / 512);
	_segmented_swiglu_fill(up_w->data.f32, (size_t)experts * n * k, 37, 127, 1.0f / 512);
	int i;
	for (i = 0; i < rows; i++)
		route_weight->data.f32[i] = (float)(i + 1) / rows;
	_segmented_swiglu_reference(a->data.f32, indices->data.i32, counts->data.i32,
		gate_w->data.f32, up_w->data.f32, route_weight->data.f32,
		rows, segments, n, k, 0, uncapped);
	const float caps[3][2] = { { 0.1f, 0.15f }, { 0.1f, 0 }, { 0, 0.15f } };
	int c;
	for (c = 0; c < 3; c++)
	{
		const float gate_soft_cap = caps[c][0];
		const float up_soft_cap = caps[c][1];
		ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_SOFT_CAP_FORWARD(gate_soft_cap, up_soft_cap);
		command.backend = CCV_NNC_BACKEND_CPU_REF;
		REQUIRE_EQ(ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0,
			TENSOR_LIST(a, indices, counts, gate_w, up_w, route_weight), TENSOR_LIST(output), 0),
			CCV_NNC_EXEC_SUCCESS, "segmented SwiGLU with soft caps should execute on CPU");
		// The sigmoid reads the gate itself, and the soft caps bound its linear factor and up.
		int row = 0;
		int segment;
		double capped_difference = 0;
		double uncapped_norm = 0;
		for (segment = 0; segment < segments; segment++)
		{
			int segment_row;
			for (segment_row = 0; segment_row < rows_per_segment[segment]; segment_row++, row++)
			{
				int col;
				for (col = 0; col < n; col++)
				{
					float gate = 0;
					float up = 0;
					int inner;
					for (inner = 0; inner < k; inner++)
					{
						const size_t weight_index = ((size_t)selected[segment] * n + col) * k + inner;
						gate += a->data.f32[(size_t)row * k + inner] * gate_w->data.f32[weight_index];
						up += a->data.f32[(size_t)row * k + inner] * up_w->data.f32[weight_index];
					}
					const float gate_linear = gate_soft_cap > 0 ? gate_soft_cap * tanhf(gate / gate_soft_cap) : gate;
					const float up_capped = up_soft_cap > 0 ? up_soft_cap * tanhf(up / up_soft_cap) : up;
					const float expected = route_weight->data.f32[row] * up_capped * gate_linear / (1 + expf(-gate));
					REQUIRE_EQ_WITH_TOLERANCE(output->data.f32[(size_t)row * n + col], expected, 1e-5, "segmented SwiGLU should apply its soft caps at row %d, column %d", row, col);
					capped_difference += fabs((double)expected - uncapped[(size_t)row * n + col]);
					uncapped_norm += fabs((double)uncapped[(size_t)row * n + col]);
				}
			}
		}
		REQUIRE(capped_difference > 0.05 * uncapped_norm, "the soft caps should change these outputs");
	}
	ccfree(uncapped);
	ccv_nnc_tensor_free(output);
	ccv_nnc_tensor_free(route_weight);
	ccv_nnc_tensor_free(up_w);
	ccv_nnc_tensor_free(gate_w);
	ccv_nnc_tensor_free(counts);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(a);
}

TEST_CASE("segmented SwiGLU broadcasts one activation row across routed experts on CPU")
{
	const int rows = 6;
	const int segments = 4;
	const int experts = 7;
	const int n = 23;
	const int k = 31;
	const float clamp = 3;
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, k), 0);
	ccv_nnc_tensor_t* const grouped_a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const gate_w = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const up_w = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const route_weight = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
	ccv_nnc_tensor_t* const broadcast_output = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	ccv_nnc_tensor_t* const grouped_output = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	const int selected[] = { 6, 1, 4, 2 };
	const int rows_per_segment[] = { 1, 2, 0, 3 };
	memcpy(indices->data.i32, selected, sizeof(selected));
	memcpy(counts->data.i32, rows_per_segment, sizeof(rows_per_segment));
	_segmented_swiglu_fill(a->data.f32, k, 17, 101, 1.0f / 64);
	int i;
	for (i = 0; i < rows; i++)
		memcpy(grouped_a->data.f32 + (size_t)i * k, a->data.f32, sizeof(float) * k);
	_segmented_swiglu_fill(gate_w->data.f32, (size_t)experts * n * k, 29, 113, 1.0f / 512);
	_segmented_swiglu_fill(up_w->data.f32, (size_t)experts * n * k, 37, 127, 1.0f / 512);
	for (i = 0; i < rows; i++)
		route_weight->data.f32[i] = (float)(i + 1) / rows;
	ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_FORWARD(clamp);
	command.backend = CCV_NNC_BACKEND_CPU_REF;
	REQUIRE_EQ(ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0,
		TENSOR_LIST(grouped_a, indices, counts, gate_w, up_w, route_weight), TENSOR_LIST(grouped_output), 0),
		CCV_NNC_EXEC_SUCCESS, "grouped segmented SwiGLU reference should execute");
	REQUIRE_EQ(ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0,
		TENSOR_LIST(a, indices, counts, gate_w, up_w, route_weight), TENSOR_LIST(broadcast_output), 0),
		CCV_NNC_EXEC_SUCCESS, "broadcast segmented SwiGLU should execute");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, grouped_output->data.f32, broadcast_output->data.f32, rows * n, 1e-6,
		"a single activation row should produce the same result as explicitly grouped copies");
	ccv_nnc_tensor_param_t inferred = {};
	ccv_nnc_hint_tensor_auto(command, TENSOR_PARAM_LIST(a->info, indices->info, counts->info, gate_w->info, up_w->info, route_weight->info), ccv_nnc_no_hint, &inferred, 1);
	REQUIRE_EQ(inferred.dim[0], rows, "broadcast segmented SwiGLU should infer routed rows from route weights");
	REQUIRE_EQ(inferred.dim[1], n, "broadcast segmented SwiGLU should infer the projection width");
	ccv_nnc_tensor_free(grouped_output);
	ccv_nnc_tensor_free(broadcast_output);
	ccv_nnc_tensor_free(route_weight);
	ccv_nnc_tensor_free(up_w);
	ccv_nnc_tensor_free(gate_w);
	ccv_nnc_tensor_free(counts);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(grouped_a);
	ccv_nnc_tensor_free(a);
}

static void _segmented_swiglu_compare_half(const ccv_float16_t* const actual_half, const float* const expected,
	const int count, const double relative_l2_tolerance, const char* const message, int* const __case_result__)
{
	float* const actual = (float*)ccmalloc(sizeof(float) * count);
	ccv_half_precision_to_float((const uint16_t*)actual_half, actual, count);
	double difference_norm = 0;
	double expected_norm = 0;
	double dot = 0;
	double actual_norm = 0;
	double max_abs = 0;
	int i;
	for (i = 0; i < count; i++)
	{
		const double difference = (double)actual[i] - expected[i];
		difference_norm += difference * difference;
		expected_norm += (double)expected[i] * expected[i];
		actual_norm += (double)actual[i] * actual[i];
		dot += (double)actual[i] * expected[i];
		max_abs = ccv_max(max_abs, fabs(difference));
	}
	const double relative_l2 = sqrt(difference_norm / ccv_max(expected_norm, 1e-20));
	const double cosine = dot / sqrt(ccv_max(actual_norm * expected_norm, 1e-20));
	REQUIRE(relative_l2 < relative_l2_tolerance,
		"%s (relative L2 %.8g, cosine %.8g, max abs %.8g)", message, relative_l2, cosine, max_abs);
	REQUIRE(cosine > 0.999, "%s should preserve direction (cosine %.8g)", message, cosine);
	ccfree(actual);
}

static void _segmented_swiglu_dense_case(const ccv_nnc_cmd_t swiglu, int* const __case_result__)
{
	const int rows = 17;
	const int segments = 5;
	const int experts = 8;
	const int n = 29;
	const int k = 31;
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
	ccv_nnc_tensor_t* const hgate_w = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hup_w = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hroute_weight = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
	ccv_nnc_tensor_t* const hindices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const hcounts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	const int selected[] = { 6, 2, 1, 7, 4 };
	const int rows_per_segment[] = { 4, 0, 6, 3, 4 };
	memcpy(hindices->data.i32, selected, sizeof(selected));
	memcpy(hcounts->data.i32, rows_per_segment, sizeof(rows_per_segment));
	_segmented_swiglu_fill(ha->data.f32, (size_t)rows * k, 17, 101, 1.0f / 64);
	_segmented_swiglu_fill(hgate_w->data.f32, (size_t)experts * n * k, 29, 113, 1.0f / 512);
	_segmented_swiglu_fill(hup_w->data.f32, (size_t)experts * n * k, 37, 127, 1.0f / 512);
	int i;
	for (i = 0; i < rows; i++)
		hroute_weight->data.f32[i] = (float)(i + 1) / rows;
	ccv_nnc_cmd_t cpu_command = swiglu;
	cpu_command.backend = CCV_NNC_BACKEND_CPU_REF;
	REQUIRE_EQ(ccv_nnc_cmd_exec(cpu_command, ccv_nnc_no_hint, 0,
		TENSOR_LIST(ha, hindices, hcounts, hgate_w, hup_w, hroute_weight), TENSOR_LIST(expected), 0),
		CCV_NNC_EXEC_SUCCESS, "CPU segmented SwiGLU reference should execute");
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, k), 0);
	ccv_nnc_tensor_t* const gate_w = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const up_w = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const route_weight = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
	ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
	ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, n), 0);
	ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
		TENSOR_LIST(ha, hindices, hcounts, hgate_w, hup_w, hroute_weight),
		TENSOR_LIST(a, indices, counts, gate_w, up_w, route_weight), stream), CCV_NNC_EXEC_SUCCESS,
		"dense segmented SwiGLU inputs should transfer");
	ccv_nnc_cmd_t mps_command = swiglu;
	mps_command.backend = CCV_NNC_BACKEND_MPS;
	REQUIRE_EQ(ccv_nnc_cmd_exec(mps_command, ccv_nnc_no_hint, 0,
		TENSOR_LIST(a, indices, counts, gate_w, up_w, route_weight), TENSOR_LIST(output), stream),
		CCV_NNC_EXEC_SUCCESS, "dense segmented SwiGLU should execute through its composed MPS path");
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(output), TENSOR_LIST(actual), stream);
	ccv_nnc_stream_context_wait(stream);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, expected->data.f32, actual->data.f32, rows * n, 1e-4,
		"dense MPS segmented SwiGLU should match CPU");
	ccv_nnc_stream_context_free(stream);
	ccv_nnc_tensor_free(actual);
	ccv_nnc_tensor_free(output);
	ccv_nnc_tensor_free(counts);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(route_weight);
	ccv_nnc_tensor_free(up_w);
	ccv_nnc_tensor_free(gate_w);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(expected);
	ccv_nnc_tensor_free(hcounts);
	ccv_nnc_tensor_free(hindices);
	ccv_nnc_tensor_free(hroute_weight);
	ccv_nnc_tensor_free(hup_w);
	ccv_nnc_tensor_free(hgate_w);
	ccv_nnc_tensor_free(ha);
}

TEST_CASE("MPS segmented SwiGLU supports general dense routed groups")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_dense_case(CMD_SEGMENTED_SWIGLU_FORWARD(2.5f), __case_result__);
	_segmented_swiglu_dense_case(CMD_SEGMENTED_SWIGLU_SOFT_CAP_FORWARD(0.1, 0.15), __case_result__);
}

static void _segmented_swiglu_mps_rowwise_shape_case(const int format, const int n, const int k, const int broadcast_input, const int grouped_prefill, const ccv_nnc_cmd_t swiglu, const char* const format_name, int* const __case_result__)
{
	const int rows = grouped_prefill ? 17 : 6;
	const int segments = 6;
	const int experts = 8;
	const int activation_rows = broadcast_input ? 1 : rows;
	const size_t activation_count = (size_t)activation_rows * k;
	const size_t weight_count = (size_t)experts * n * k;
	ccv_nnc_tensor_t* const ha_f32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, activation_rows, k), 0);
	ccv_nnc_tensor_t* const hgate_f32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hup_f32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hroute_f32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, activation_rows, k), 0);
	ccv_nnc_tensor_t* const hgate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hup = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hroute = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, rows), 0);
	ccv_nnc_tensor_t* const hindices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const hcounts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	_segmented_swiglu_fill(ha_f32->data.f32, activation_count, 17, 101, 1.0f / 64);
	_segmented_swiglu_fill(hgate_f32->data.f32, weight_count, 29, 113, 1.0f / 1024);
	_segmented_swiglu_fill(hup_f32->data.f32, weight_count, 37, 127, 1.0f / 1024);
	const int selected[] = { 7, 1, 5, 2, 6, 3 };
	const int decode_rows_per_segment[] = { 0, 2, 1, 1, 1, 1 };
	const int prefill_rows_per_segment[] = { 0, 2, 4, 3, 5, 3 };
	memcpy(hindices->data.i32, selected, sizeof(selected));
	memcpy(hcounts->data.i32, grouped_prefill ? prefill_rows_per_segment : decode_rows_per_segment,
		sizeof(decode_rows_per_segment));
	int i;
	for (i = 0; i < rows; i++)
	{
		hroute_f32->data.f32[i] = (float)(i + 1) / (rows + 1);
	}
	ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0,
		TENSOR_LIST(ha_f32, hgate_f32, hup_f32, hroute_f32), TENSOR_LIST(ha, hgate, hup, hroute), 0);
	const ccv_nnc_tensor_param_t q_params = format ?
		ccv_nnc_tensor_8i_rowwise_x(hgate->info, format) : ccv_nnc_tensor_8i_rowwise(hgate->info);
	ccv_nnc_tensor_t* const hgate_q = ccv_nnc_tensor_new(0, q_params, 0);
	ccv_nnc_tensor_t* const hup_q = ccv_nnc_tensor_new(0, q_params, 0);
	const size_t gate_qsize = format ?
		ccv_nnc_quantize_8i_rowwise_x(hgate->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, weight_count, k, format, 0, 0,
			0,
			0,
			hgate_q->data.u8, ccv_nnc_tensor_data_size_without_padding(hgate_q->info)) :
		ccv_nnc_quantize_8i_rowwise(hgate->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, weight_count, k, 0, 0,
			hgate_q->data.u8, ccv_nnc_tensor_data_size_without_padding(hgate_q->info));
	const size_t up_qsize = format ?
		ccv_nnc_quantize_8i_rowwise_x(hup->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, weight_count, k, format, 0, 0,
			0,
			0,
			hup_q->data.u8, ccv_nnc_tensor_data_size_without_padding(hup_q->info)) :
		ccv_nnc_quantize_8i_rowwise(hup->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, weight_count, k, 0, 0,
			hup_q->data.u8, ccv_nnc_tensor_data_size_without_padding(hup_q->info));
	REQUIRE_EQ(gate_qsize, ccv_nnc_tensor_data_size_without_padding(hgate_q->info),
		"%s gate weights should quantize to the declared size", format_name);
	REQUIRE_EQ(up_qsize, ccv_nnc_tensor_data_size_without_padding(hup_q->info),
		"%s up weights should quantize to the declared size", format_name);
	ccv_nnc_tensor_t* const hgate_dequant = ccv_nnc_tensor_new(0, hgate->info, 0);
	ccv_nnc_tensor_t* const hup_dequant = ccv_nnc_tensor_new(0, hup->info, 0);
	if (format)
	{
		ccv_nnc_dequantize_8i_rowwise_x(hgate_q->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, gate_qsize, k, format, hgate_dequant->data.u8, weight_count);
		ccv_nnc_dequantize_8i_rowwise_x(hup_q->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, up_qsize, k, format, hup_dequant->data.u8, weight_count);
	} else {
		ccv_nnc_dequantize_8i_rowwise(hgate_q->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, gate_qsize, k, hgate_dequant->data.u8, weight_count);
		ccv_nnc_dequantize_8i_rowwise(hup_q->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, up_qsize, k, hup_dequant->data.u8, weight_count);
	}
	ccv_nnc_tensor_t* const ha_ref = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, activation_rows, k), 0);
	ccv_nnc_tensor_t* const hgate_ref = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hup_ref = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hroute_ref = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
	ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0,
		TENSOR_LIST(ha, hgate_dequant, hup_dequant, hroute),
		TENSOR_LIST(ha_ref, hgate_ref, hup_ref, hroute_ref), 0);
	ccv_nnc_cmd_t cpu_command = swiglu;
	cpu_command.backend = CCV_NNC_BACKEND_CPU_REF;
	REQUIRE_EQ(ccv_nnc_cmd_exec(cpu_command, ccv_nnc_no_hint, 0,
		TENSOR_LIST(ha_ref, hindices, hcounts, hgate_ref, hup_ref, hroute_ref), TENSOR_LIST(expected), 0),
		CCV_NNC_EXEC_SUCCESS, "%s CPU dequantized reference should execute", format_name);
	ccv_nnc_tensor_param_t gpu_q_params = q_params;
	gpu_q_params.type = CCV_TENSOR_GPU_MEMORY | 000;
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, activation_rows, k), 0);
	ccv_nnc_tensor_t* const gate_q = ccv_nnc_tensor_new(0, gpu_q_params, 0);
	ccv_nnc_tensor_t* const up_q = ccv_nnc_tensor_new(0, gpu_q_params, 0);
	ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, rows), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
	ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
	ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, rows, n), 0);
	ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, rows, n), 0);
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
		TENSOR_LIST(ha, hindices, hcounts, hgate_q, hup_q, hroute),
		TENSOR_LIST(a, indices, counts, gate_q, up_q, route), stream);
	ccv_nnc_cmd_t mps_command = swiglu;
	mps_command.backend = CCV_NNC_BACKEND_MPS;
	const uint64_t old_flags = ccv_nnc_flags();
	ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA);
	const int old_watermark = ccv_nnc_queue_watermark();
	ccv_nnc_set_queue_watermark(3);
	for (i = 0; i < 3; i++)
		REQUIRE_EQ(ccv_nnc_cmd_exec(mps_command, ccv_nnc_no_hint, 0,
			TENSOR_LIST(a, indices, counts, gate_q, up_q, route), TENSOR_LIST(output), stream),
			CCV_NNC_EXEC_SUCCESS, "%s path should queue", format_name);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
		TENSOR_LIST(output), TENSOR_LIST(actual), stream);
	ccv_nnc_stream_context_wait(stream);
	ccv_nnc_set_queue_watermark(old_watermark);
	if (old_flags & CCV_NNC_DISABLE_MFA)
		ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA);
	else
		ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA);
	_segmented_swiglu_compare_half(actual->data.f16, expected->data.f32, rows * n,
		grouped_prefill ? 0.04 : 0.02,
		"rowwise segmented SwiGLU should match its dequantized CPU reference", __case_result__);
	ccv_nnc_stream_context_free(stream);
	ccv_nnc_tensor_free(actual);
	ccv_nnc_tensor_free(output);
	ccv_nnc_tensor_free(counts);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(route);
	ccv_nnc_tensor_free(up_q);
	ccv_nnc_tensor_free(gate_q);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(expected);
	ccv_nnc_tensor_free(hroute_ref);
	ccv_nnc_tensor_free(hup_ref);
	ccv_nnc_tensor_free(hgate_ref);
	ccv_nnc_tensor_free(ha_ref);
	ccv_nnc_tensor_free(hup_dequant);
	ccv_nnc_tensor_free(hgate_dequant);
	ccv_nnc_tensor_free(hup_q);
	ccv_nnc_tensor_free(hgate_q);
	ccv_nnc_tensor_free(hcounts);
	ccv_nnc_tensor_free(hindices);
	ccv_nnc_tensor_free(hroute);
	ccv_nnc_tensor_free(hup);
	ccv_nnc_tensor_free(hgate);
	ccv_nnc_tensor_free(ha);
	ccv_nnc_tensor_free(hroute_f32);
	ccv_nnc_tensor_free(hup_f32);
	ccv_nnc_tensor_free(hgate_f32);
	ccv_nnc_tensor_free(ha_f32);
}

static void _segmented_swiglu_mps_rowwise_case(const int format, const int broadcast_input, const int grouped_prefill, const ccv_nnc_cmd_t swiglu, const char* const format_name, int* const __case_result__)
{
	// Broadcast decode also covers three 32-weight units and a partial threadgroup.
	_segmented_swiglu_mps_rowwise_shape_case(format, broadcast_input ? 36 : 256, broadcast_input ? 96 : 256, broadcast_input, grouped_prefill, swiglu, format_name, __case_result__);
}

TEST_CASE("MPS segmented SwiGLU fuses rowwise int8 decode")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_rowwise_case(0, 0, 0, CMD_SEGMENTED_SWIGLU_FORWARD(10), "Q8_0 decode", __case_result__);
}

TEST_CASE("MPS segmented SwiGLU fuses IQ2_XXS decode")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 0, 0, CMD_SEGMENTED_SWIGLU_FORWARD(10), "IQ2_XXS decode", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 0, 0, CMD_SEGMENTED_SWIGLU_FORWARD(0.25f), "IQ2_XXS decode with specialized clamp", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 0, 0, CMD_SEGMENTED_SWIGLU_FORWARD(0), "IQ2_XXS decode without clamp", __case_result__);
}

TEST_CASE("MPS segmented SwiGLU fuses IQ2_XS, IQ3_XXS, and Q2_K decode")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XS, 0, 0, CMD_SEGMENTED_SWIGLU_FORWARD(10), "IQ2_XS decode", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ3_XXS, 0, 0, CMD_SEGMENTED_SWIGLU_FORWARD(10), "IQ3_XXS decode", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_Q2_K, 0, 0, CMD_SEGMENTED_SWIGLU_FORWARD(10), "Q2_K decode", __case_result__);
}

TEST_CASE("MPS segmented SwiGLU fuses NVFP4 decode")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_NVFP4, 0, 0, CMD_SEGMENTED_SWIGLU_FORWARD(10), "NVFP4 decode", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_NVFP4, 1, 0, CMD_SEGMENTED_SWIGLU_FORWARD(0), "broadcast NVFP4 decode without clamp", __case_result__);
	_segmented_swiglu_mps_rowwise_shape_case(CCV_NNC_QX_8I_ROWWISE_NVFP4, 37, 84, 0, 0, CMD_SEGMENTED_SWIGLU_SOFT_CAP_FORWARD(4, 25), "NVFP4 decode with partial groups and soft caps", __case_result__);
}

TEST_CASE("MPS segmented SwiGLU fuses MXFP4 decode")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_MXFP4, 0, 0, CMD_SEGMENTED_SWIGLU_FORWARD(10), "MXFP4 decode", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_MXFP4, 1, 0, CMD_SEGMENTED_SWIGLU_FORWARD(0), "broadcast MXFP4 decode without clamp", __case_result__);
	_segmented_swiglu_mps_rowwise_shape_case(CCV_NNC_QX_8I_ROWWISE_MXFP4, 37, 84, 0, 0, CMD_SEGMENTED_SWIGLU_SOFT_CAP_FORWARD(4, 25), "MXFP4 decode with partial groups and soft caps", __case_result__);
}

TEST_CASE("MPS segmented SwiGLU fuses Q4_K decode")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_Q4_K, 0, 0, CMD_SEGMENTED_SWIGLU_FORWARD(10), "Q4_K decode", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_Q4_K, 1, 0, CMD_SEGMENTED_SWIGLU_FORWARD(0), "broadcast Q4_K decode without clamp", __case_result__);
}

TEST_CASE("MPS segmented SwiGLU fuses IQ1_S and IQ1_M decode")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ1_S, 0, 0, CMD_SEGMENTED_SWIGLU_FORWARD(10), "IQ1_S decode", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ1_M, 0, 0, CMD_SEGMENTED_SWIGLU_FORWARD(10), "IQ1_M decode", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ1_S, 1, 0, CMD_SEGMENTED_SWIGLU_FORWARD(0), "broadcast IQ1_S decode without clamp", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ1_M, 1, 0, CMD_SEGMENTED_SWIGLU_FORWARD(0), "broadcast IQ1_M decode without clamp", __case_result__);
}

TEST_CASE("MPS segmented SwiGLU broadcasts one activation row for rowwise int8 decode")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_rowwise_case(0, 1, 0, CMD_SEGMENTED_SWIGLU_FORWARD(10), "broadcast Q8_0 decode", __case_result__);
}

TEST_CASE("MPS segmented SwiGLU broadcasts one activation row for IQ2_XXS decode")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 1, 0, CMD_SEGMENTED_SWIGLU_FORWARD(10), "broadcast IQ2_XXS decode", __case_result__);
}

TEST_CASE("MPS segmented SwiGLU executes grouped rowwise int8 prefill")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_rowwise_case(0, 0, 1, CMD_SEGMENTED_SWIGLU_FORWARD(10), "Q8_0 grouped prefill", __case_result__);
}

TEST_CASE("MPS segmented SwiGLU soft caps rowwise decode and grouped prefill")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	const ccv_nnc_cmd_t swiglu = CMD_SEGMENTED_SWIGLU_SOFT_CAP_FORWARD(0.1, 0.15);
	_segmented_swiglu_mps_rowwise_case(0, 0, 0, swiglu, "Q8_0 decode with soft caps", __case_result__);
	// One cap at a time.
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 0, 0, CMD_SEGMENTED_SWIGLU_SOFT_CAP_FORWARD(0.1, 0), "IQ2_XXS decode with a gate soft cap", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 0, 0, CMD_SEGMENTED_SWIGLU_SOFT_CAP_FORWARD(0, 0.15), "IQ2_XXS decode with an up soft cap", __case_result__);
	_segmented_swiglu_mps_rowwise_case(0, 0, 1, CMD_SEGMENTED_SWIGLU_SOFT_CAP_FORWARD(0.1, 0), "Q8_0 grouped prefill with a gate soft cap", __case_result__);
	_segmented_swiglu_mps_rowwise_case(0, 0, 1, CMD_SEGMENTED_SWIGLU_SOFT_CAP_FORWARD(0, 0.15), "Q8_0 grouped prefill with an up soft cap", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 0, 0, swiglu, "IQ2_XXS decode with soft caps", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_Q2_K, 0, 0, swiglu, "Q2_K decode with soft caps", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 1, 0, swiglu, "broadcast IQ2_XXS decode with soft caps", __case_result__);
	_segmented_swiglu_mps_rowwise_case(0, 0, 1, swiglu, "Q8_0 grouped prefill with soft caps", __case_result__);
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 0, 1, swiglu, "IQ2_XXS grouped prefill with soft caps", __case_result__);
}

// TMCQ reference decode, written from the codec definition (CCV_NNC_QX_8I_ROWWISE_TMCQ_N16)
// rather than the library's CPU codec: weight t of a 16 x 16 tile reads the 15-bit LSB-first window of
// weight t | 1, ending at bit E_{t|1} = (((t | 1) + 1) * n) >> 4 of the tile's 16n bits and wrapping
// inside the tile, and takes half t & 1 of pair (cw * 0x83DCD12D) >> 23 of the weights' own table, the first 1024
// bytes of the data.
static void _segmented_swiglu_tmcq_decode(const uint8_t* const data, const int rows, const int cols, const int n, int8_t* const codes)
{
	const int8_t* const table = (const int8_t*)data;
	const uint8_t* const payload = data + 1024;
	const size_t tile_bits = 16 * (size_t)n;
	const int tiles_per_row = cols / 16;
	int tr, tc, t, j;
	for (tr = 0; tr < rows / 16; tr++)
		for (tc = 0; tc < tiles_per_row; tc++)
		{
			const size_t base = ((size_t)tr * tiles_per_row + tc) * tile_bits;
			for (t = 0; t < 256; t++)
			{
				const size_t end = ((size_t)((t | 1) + 1) * n) >> 4;
				uint32_t cw = 0;
				for (j = 0; j < 15; j++)
				{
					const size_t bit = base + (end + tile_bits - 15 + j) % tile_bits;
					cw |= (uint32_t)((payload[bit >> 3] >> (bit & 7)) & 1) << j;
				}
				codes[(size_t)(16 * tr + t / 16) * cols + 16 * tc + t % 16] = table[2 * ((cw * 0x83DCD12Du) >> 23) + (t & 1)];
			}
		}
}

// Random TMCQ weights: their own table (the built-in pairs in a random order, so the codes keep their statistics), then
// a random payload (any bit string is valid). Row scales are stored as `datatype`, and dense gets row scale x code in
// FP32 from the stored (rounded) scale.
static void _segmented_swiglu_tmcq_weights(dsfmt_t* const dsfmt, const int format, const int datatype, const int rows, const int k, uint8_t* const packed, float* const dense)
{
	const int n = ccv_nnc_8i_rowwise_x_tmcq_rate(format);
	const size_t payload_size = (size_t)rows * k * n / 128;
	const size_t scale_offset = 1024 + ((payload_size + 127) & ~(size_t)127);
	memcpy(packed, ccv_nnc_trellis_builtin_table, 1024);
	size_t i;
	for (i = 511; i > 0; i--)
	{
		const size_t j = dsfmt_genrand_uint32(dsfmt) % (i + 1);
		uint16_t pair;
		memcpy(&pair, packed + 2 * i, 2);
		memcpy(packed + 2 * i, packed + 2 * j, 2);
		memcpy(packed + 2 * j, &pair, 2);
	}
	for (i = 1024; i < scale_offset; i++)
		packed[i] = dsfmt_genrand_uint32(dsfmt) & 255;
	float* const scales = (float*)ccmalloc(sizeof(float) * rows);
	for (i = 0; i < rows; i++)
		scales[i] = (1 + dsfmt_genrand_open_close(dsfmt)) / 2048;
	if (datatype == CCV_16F)
	{
		ccv_float_to_half_precision(scales, (uint16_t*)(packed + scale_offset), rows);
		ccv_half_precision_to_float((uint16_t*)(packed + scale_offset), scales, rows);
	} else
		memcpy(packed + scale_offset, scales, sizeof(float) * rows);
	int8_t* const codes = (int8_t*)ccmalloc((size_t)rows * k);
	_segmented_swiglu_tmcq_decode(packed, rows, k, n, codes);
	for (i = 0; i < (size_t)rows * k; i++)
		dense[i] = scales[i / k] * codes[i];
	ccfree(codes);
	ccfree(scales);
}

// Builds packed 8i row-wise X weights directly instead of fitting them with the quantizer, which
// is slow in debug builds. Every IQ bit pattern decodes within INT8. K-quants scale each code by a
// per-group multiplier, which is capped here so the decoded codes stay within INT8 as well.
static void _segmented_swiglu_packed_weights(dsfmt_t* const dsfmt, const int format, const size_t count, const int k, uint8_t* const packed, const size_t packed_size, float* const dense)
{
	if (ccv_nnc_8i_rowwise_x_is_tmcq(format))
	{
		// The reference decodes TMCQ itself (see _segmented_swiglu_tmcq_decode).
		_segmented_swiglu_tmcq_weights(dsfmt, format, CCV_32F, (int)(count / k), k, packed, dense);
		return;
	}
	const size_t payload_bits = ccv_nnc_8i_rowwise_x_payload_bits(format, count / k, k);
	const size_t group_bits = ccv_nnc_8i_rowwise_x_group_bits(format);
	const size_t scale_offset = ((payload_bits + 7) / 8 + 127) & ~(size_t)127;
	int multiplier_bit = 0, multiplier_width = 0, multiplier_limit = 0;
	switch (format)
	{
		case CCV_NNC_QX_8I_ROWWISE_Q5_K: // (q - 16) * m + b, b in [-16, 15]
			multiplier_bit = 80, multiplier_width = 3, multiplier_limit = 6;
			break;
		case CCV_NNC_QX_8I_ROWWISE_Q6_K: // q * m + b, q in [-32, 31], b in [-2, 1]
			multiplier_bit = 48, multiplier_width = 2, multiplier_limit = 3;
			break;
		case CCV_NNC_QX_8I_ROWWISE_Q4_K: // (q - 8) * m + b, b in [-8, 7]
			multiplier_bit = 64, multiplier_width = 4, multiplier_limit = 14;
			break;
		case CCV_NNC_QX_8I_ROWWISE_Q3_K: // (q - 4) * m + b, b in [-8, 6]
			multiplier_bit = 48, multiplier_width = 5, multiplier_limit = 29;
			break;
		case CCV_NNC_QX_8I_ROWWISE_Q2_K: // q * m - z, q in [0, 3], z in [0, 120]
			multiplier_bit = 32, multiplier_width = 6, multiplier_limit = 42;
			break;
	}
	size_t i;
	for (i = 0; i < scale_offset; i++)
		packed[i] = dsfmt_genrand_uint32(dsfmt) & 255;
	for (i = 0; multiplier_width > 0 && i < payload_bits / group_bits; i++)
	{
		// The field stores m - 1.
		const uint32_t field = dsfmt_genrand_uint32(dsfmt) % multiplier_limit;
		const size_t bit = i * group_bits + multiplier_bit;
		int j;
		for (j = 0; j < multiplier_width; j++)
			packed[(bit + j) / 8] = (packed[(bit + j) / 8] & ~(1 << ((bit + j) % 8))) | (((field >> j) & 1) << ((bit + j) % 8));
	}
	for (i = 0; i < count / k; i++)
		((float*)(packed + scale_offset))[i] = (1 + dsfmt_genrand_open_close(dsfmt)) / 256;
	ccv_nnc_dequantize_8i_rowwise_x(packed, CCV_32F, CCV_TENSOR_CPU_MEMORY, packed_size, k, format, dense, count);
}

// rows_override > 0 replaces the default 97 / 389 rows: two rows on one expert and the rest split
// over four more.
static void _segmented_swiglu_mps_float_rowwise_rows_case(const int format, const int n, const int k, const int large_groups, const int use_neural_accelerators, const int rows_override, int* const __case_result__)
{
	const int rows = rows_override > 0 ? rows_override : large_groups ? 389 : 97;
	const int segments = 6;
	const int experts = 8;
	const float clamp = 10;
	const size_t weight_count = (size_t)experts * n * k;
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
	ccv_nnc_tensor_t* const hgate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hup = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hroute = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
	ccv_nnc_tensor_t* const hindices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const hcounts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 0);
	int i;
	for (i = 0; i < rows * k; i++)
		ha->data.f32[i] = (float)(dsfmt_genrand_open_close(&dsfmt) - 0.5);
	if (large_groups)
	{
		// Keep the expanded fixture off half-integer rounding boundaries: the
		// CPU and Metal reciprocal can otherwise choose adjacent int8 values.
		// Quarter-step offsets still require real activation quantization.
		for (i = 0; i < rows * k; i++)
			ha->data.f32[i] = (floorf(ha->data.f32[i] * 252) + 0.25f) / 128;
		for (i = 0; i < rows; i++)
			ha->data.f32[i * k] = 127.0f / 128;
	}
	// These values cannot be represented by FP16 directly. The fallback must first
	// quantize them to bounded q / 128 FP16 values and keep the row scale in FP32.
	ha->data.f32[0] = 1e8f;
	ha->data.f32[k] = -1e8f;
	for (i = 0; i < weight_count; i++)
	{
		hgate->data.f32[i] = (float)(dsfmt_genrand_open_close(&dsfmt) - 0.5) / 8;
		hup->data.f32[i] = (float)(dsfmt_genrand_open_close(&dsfmt) - 0.5) / 8;
	}
	const int selected[] = { 7, 1, 5, 2, 6, 3 };
	int rows_per_segment[] = { 0, 2, large_groups ? 65 : 17, large_groups ? 111 : 31, large_groups ? 99 : 19, large_groups ? 112 : 28 };
	if (rows_override > 0)
	{
		assert(rows_override >= 6);
		const int rest = rows_override - 2;
		rows_per_segment[2] = rest / 4;
		rows_per_segment[3] = rest / 4;
		rows_per_segment[4] = rest / 4;
		rows_per_segment[5] = rest - 3 * (rest / 4);
	}
	memcpy(hindices->data.i32, selected, sizeof(selected));
	memcpy(hcounts->data.i32, rows_per_segment, sizeof(rows_per_segment));
	for (i = 0; i < rows; i++)
		hroute->data.f32[i] = (float)(i + 1) / (rows + 1);
	const ccv_nnc_tensor_param_t q_params = format ?
		ccv_nnc_tensor_8i_rowwise_x(hgate->info, format) : ccv_nnc_tensor_8i_rowwise(hgate->info);
	ccv_nnc_tensor_t* const hgate_q = ccv_nnc_tensor_new(0, q_params, 0);
	ccv_nnc_tensor_t* const hup_q = ccv_nnc_tensor_new(0, q_params, 0);
	ccv_nnc_tensor_t* const hgate_dequant = ccv_nnc_tensor_new(0, hgate->info, 0);
	ccv_nnc_tensor_t* const hup_dequant = ccv_nnc_tensor_new(0, hup->info, 0);
	if (format)
	{
		_segmented_swiglu_packed_weights(&dsfmt, format, weight_count, k, hgate_q->data.u8,
			ccv_nnc_tensor_data_size_without_padding(hgate_q->info), hgate_dequant->data.f32);
		_segmented_swiglu_packed_weights(&dsfmt, format, weight_count, k, hup_q->data.u8,
			ccv_nnc_tensor_data_size_without_padding(hup_q->info), hup_dequant->data.f32);
	} else {
		const size_t gate_qsize = ccv_nnc_quantize_8i_rowwise(
			hgate->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, weight_count, k, 0, 0,
			hgate_q->data.u8, ccv_nnc_tensor_data_size_without_padding(hgate_q->info));
		const size_t up_qsize = ccv_nnc_quantize_8i_rowwise(
			hup->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, weight_count, k, 0, 0,
			hup_q->data.u8, ccv_nnc_tensor_data_size_without_padding(hup_q->info));
		REQUIRE_EQ(gate_qsize, ccv_nnc_tensor_data_size_without_padding(hgate_q->info),
			"float gate weights should quantize to the declared rowwise size");
		REQUIRE_EQ(up_qsize, ccv_nnc_tensor_data_size_without_padding(hup_q->info),
			"float up weights should quantize to the declared rowwise size");
		ccv_nnc_dequantize_8i_rowwise(
			hgate_q->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, gate_qsize, k,
			hgate_dequant->data.u8, weight_count);
		ccv_nnc_dequantize_8i_rowwise(
			hup_q->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, up_qsize, k,
			hup_dequant->data.u8, weight_count);
	}
	ccv_nnc_tensor_t* const ha_dequant = ccv_nnc_tensor_new(0, ha->info, 0);
	// Runtime activation quantization uses absmax, not the offline weight
	// quantizer's iteratively fitted scale.
	for (i = 0; i < rows; i++)
	{
		float max_abs = 0;
		int j;
		for (j = 0; j < k; j++)
			max_abs = ccv_max(max_abs, fabsf(ha->data.f32[i * k + j]));
		const float scale = max_abs > 0 ? max_abs / 127.0f : 1.0f / 127.0f;
		const float inv_scale = max_abs > 0 ? 127.0f / max_abs : 127.0f;
		for (j = 0; j < k; j++)
			ha_dequant->data.f32[i * k + j] = scale *
				ccv_clamp((int)lrintf(ha->data.f32[i * k + j] * inv_scale), -127, 127);
	}
	ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	_segmented_swiglu_reference(
		ha_dequant->data.f32, hindices->data.i32, hcounts->data.i32,
		hgate_dequant->data.f32, hup_dequant->data.f32, hroute->data.f32,
		rows, segments, n, k, clamp, expected->data.f32);
	ccv_nnc_tensor_param_t gpu_q_params = q_params;
	gpu_q_params.type = CCV_TENSOR_GPU_MEMORY | 000;
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, k), 0);
	ccv_nnc_tensor_t* const gate_q = ccv_nnc_tensor_new(0, gpu_q_params, 0);
	ccv_nnc_tensor_t* const up_q = ccv_nnc_tensor_new(0, gpu_q_params, 0);
	ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
	ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
	ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, n), 0);
	ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
		TENSOR_LIST(ha, hindices, hcounts, hgate_q, hup_q, hroute),
		TENSOR_LIST(a, indices, counts, gate_q, up_q, route), stream);
	ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_FORWARD(clamp);
	command.backend = CCV_NNC_BACKEND_MPS;
	const uint64_t old_flags = ccv_nnc_flags();
	if (use_neural_accelerators)
		ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
	else
		ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
	const int exec_status = ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0,
		TENSOR_LIST(a, indices, counts, gate_q, up_q, route), TENSOR_LIST(output), stream);
	if (exec_status == CCV_NNC_EXEC_SUCCESS)
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
			TENSOR_LIST(output), TENSOR_LIST(actual), stream);
	ccv_nnc_stream_context_wait(stream);
	if (old_flags & CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS)
		ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
	else
		ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
	REQUIRE_EQ(exec_status, CCV_NNC_EXEC_SUCCESS, "float rowwise segmented SwiGLU should execute");
	double difference_norm = 0;
	double expected_norm = 0;
	double max_abs = 0;
	for (i = 0; i < rows * n; i++)
	{
		const double difference = (double)actual->data.f32[i] - expected->data.f32[i];
		difference_norm += difference * difference;
		expected_norm += (double)expected->data.f32[i] * expected->data.f32[i];
		max_abs = ccv_max(max_abs, fabs(difference));
	}
	const double relative_l2 = sqrt(difference_norm / ccv_max(expected_norm, 1e-20));
	REQUIRE(relative_l2 < 5e-3,
		"float rowwise segmented SwiGLU with Int8MatMul should match the quantized float reference (relative L2 %.8g, max abs %.8g)",
		relative_l2, max_abs);
	// Check each row too, so the large-scale rows cannot mask a broken tail or
	// silently selecting the unquantized-activation FP32 fallback.
	for (i = 0; i < rows; i++)
	{
		double row_difference_norm = 0;
		double row_expected_norm = 0;
		int j;
		for (j = 0; j < n; j++)
		{
			const double value = expected->data.f32[i * n + j];
			const double difference = (double)actual->data.f32[i * n + j] - value;
			row_difference_norm += difference * difference;
			row_expected_norm += value * value;
		}
		const double row_relative_l2 = sqrt(row_difference_norm / ccv_max(row_expected_norm, 1e-20));
		REQUIRE(row_relative_l2 < 1e-4,
			"Int8MatMul row should match quantized reference: format=%d N=%d K=%d row=%d relative L2=%g",
			format, n, k, i, row_relative_l2);
	}
	ccv_nnc_stream_context_free(stream);
	ccv_nnc_tensor_free(actual);
	ccv_nnc_tensor_free(output);
	ccv_nnc_tensor_free(counts);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(route);
	ccv_nnc_tensor_free(up_q);
	ccv_nnc_tensor_free(gate_q);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(expected);
	ccv_nnc_tensor_free(ha_dequant);
	ccv_nnc_tensor_free(hup_dequant);
	ccv_nnc_tensor_free(hgate_dequant);
	ccv_nnc_tensor_free(hup_q);
	ccv_nnc_tensor_free(hgate_q);
	ccv_nnc_tensor_free(hcounts);
	ccv_nnc_tensor_free(hindices);
	ccv_nnc_tensor_free(hroute);
	ccv_nnc_tensor_free(hup);
	ccv_nnc_tensor_free(hgate);
	ccv_nnc_tensor_free(ha);
}

static void _segmented_swiglu_mps_float_rowwise_case(const int format, const int n, const int k, const int large_groups, const int use_neural_accelerators, int* const __case_result__)
{
	_segmented_swiglu_mps_float_rowwise_rows_case(format, n, k, large_groups, use_neural_accelerators, 0, __case_result__);
}

TEST_CASE("MPS segmented SwiGLU emulates int8 with normalized half values and float scales")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_float_rowwise_case(0, 64, 128, 0, 0, __case_result__);
}

static const int _swiglu_prefill_formats[] = {
	CCV_NNC_QX_8I_ROWWISE_Q4_K, CCV_NNC_QX_8I_ROWWISE_Q3_K,
	CCV_NNC_QX_8I_ROWWISE_Q2_K, CCV_NNC_QX_8I_ROWWISE_IQ2_S,
	CCV_NNC_QX_8I_ROWWISE_IQ2_XS, CCV_NNC_QX_8I_ROWWISE_IQ3_S,
	CCV_NNC_QX_8I_ROWWISE_IQ3_XXS, CCV_NNC_QX_8I_ROWWISE_IQ2_XXS,
	CCV_NNC_QX_8I_ROWWISE_IQ1_S, CCV_NNC_QX_8I_ROWWISE_IQ1_M,
	CCV_NNC_QX_8I_ROWWISE_Q5_K, CCV_NNC_QX_8I_ROWWISE_Q6_K,
	CCV_NNC_QX_8I_ROWWISE_NVFP4, CCV_NNC_QX_8I_ROWWISE_MXFP4,
};

TEST_CASE("MPS segmented SwiGLU uses Int8MatMul for packed weights and float scales")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	int i;
	for (i = 0; i < sizeof(_swiglu_prefill_formats) / sizeof(_swiglu_prefill_formats[0]); i++)
		_segmented_swiglu_mps_float_rowwise_case(_swiglu_prefill_formats[i], 256, 256, 0, 0, __case_result__);
	// The non-NA matrix kernel expands complete rows, even with a partial Q5_K group.
	_segmented_swiglu_mps_float_rowwise_case(CCV_NNC_QX_8I_ROWWISE_Q5_K, 128, 120, 0, 0, __case_result__);
	_segmented_swiglu_mps_float_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 512, 256, 0, 0, __case_result__);
	_segmented_swiglu_mps_float_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 256, 512, 0, 0, __case_result__);
	_segmented_swiglu_mps_float_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 256, 4096, 0, 0, __case_result__);
	_segmented_swiglu_mps_float_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 256, 4096, 1, 0, __case_result__);
}

TEST_CASE("MPS segmented SwiGLU handles partial groups and rotated FP4 weights in grouped multiplication")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_rowwise_shape_case(CCV_NNC_QX_8I_ROWWISE_NVFP4, 37, 83, 0, 1, CMD_SEGMENTED_SWIGLU_FORWARD(10), "NVFP4 partial group", __case_result__);
	_segmented_swiglu_mps_rowwise_shape_case(CCV_NNC_QX_8I_ROWWISE_MXFP4, 37, 83, 0, 1, CMD_SEGMENTED_SWIGLU_FORWARD(10), "MXFP4 partial group", __case_result__);
	_segmented_swiglu_mps_rowwise_shape_case(CCV_NNC_QX_8I_ROWWISE_MXFP4 | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, 37, 256, 0, 1, CMD_SEGMENTED_SWIGLU_FORWARD(10), "MXFP4 H256 grouped prefill", __case_result__);
}

TEST_CASE("MPS segmented SwiGLU executes grouped IQ2_XXS prefill")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_mps_rowwise_case(CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, 0, 1, CMD_SEGMENTED_SWIGLU_FORWARD(10), "IQ2_XXS grouped prefill", __case_result__);
}

static void _segmented_swiglu_small_batches_case(const ccv_nnc_cmd_t swiglu, int* const __case_result__)
{
	const int formats[] = {
		0, CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, CCV_NNC_QX_8I_ROWWISE_IQ2_XS,
		CCV_NNC_QX_8I_ROWWISE_IQ3_XXS, CCV_NNC_QX_8I_ROWWISE_Q2_K,
		CCV_NNC_QX_8I_ROWWISE_Q3_K, CCV_NNC_QX_8I_ROWWISE_Q4_K,
		CCV_NNC_QX_8I_ROWWISE_Q5_K, CCV_NNC_QX_8I_ROWWISE_Q6_K,
		CCV_NNC_QX_8I_ROWWISE_IQ2_S, CCV_NNC_QX_8I_ROWWISE_IQ3_S,
		CCV_NNC_QX_8I_ROWWISE_IQ1_S, CCV_NNC_QX_8I_ROWWISE_IQ1_M,
		CCV_NNC_QX_8I_ROWWISE_NVFP4, CCV_NNC_QX_8I_ROWWISE_MXFP4,
	};
	const int row_counts[] = { 3, 8, 17, 18, 19 };
	const int segments = 6, experts = 8, n = 256, k = 256;
	const size_t weight_count = (size_t)experts * n * k;
	for (int f = 0; f < sizeof(formats) / sizeof(formats[0]); f++)
	{
		const int format = formats[f];
		ccv_nnc_tensor_t* const hgate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
		ccv_nnc_tensor_t* const hup = ccv_nnc_tensor_new(0, hgate->info, 0);
		dsfmt_t dsfmt;
		dsfmt_init_gen_rand(&dsfmt, 42);
		for (size_t i = 0; i < weight_count; i++)
		{
			hgate->data.f32[i] = (float)(dsfmt_genrand_open_close(&dsfmt) - 0.5) / 8;
			hup->data.f32[i] = (float)(dsfmt_genrand_open_close(&dsfmt) - 0.5) / 8;
		}
		const ccv_nnc_tensor_param_t packed_info = format ?
			ccv_nnc_tensor_8i_rowwise_x(hgate->info, format) : ccv_nnc_tensor_8i_rowwise(hgate->info);
		const size_t packed_size = ccv_nnc_tensor_data_size_without_padding(packed_info);
		ccv_nnc_tensor_t* const hgate_q = ccv_nnc_tensor_new(0, packed_info, 0);
		ccv_nnc_tensor_t* const hup_q = ccv_nnc_tensor_new(0, packed_info, 0);
		ccv_nnc_tensor_t* const weights[] = { hgate, hup };
		ccv_nnc_tensor_t* const packed[] = { hgate_q, hup_q };
		for (int projection = 0; projection < 2; projection++)
		{
			const size_t size = format ?
				ccv_nnc_quantize_8i_rowwise_x(weights[projection]->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY,
					weight_count, k, format, 0, 0, 0, 0, packed[projection]->data.u8, packed_size) :
				ccv_nnc_quantize_8i_rowwise(weights[projection]->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY,
					weight_count, k, 0, 0, packed[projection]->data.u8, packed_size);
			REQUIRE_EQ(size, packed_size, "weights should quantize to the declared size");
			if (format)
				ccv_nnc_dequantize_8i_rowwise_x(packed[projection]->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY,
					packed_size, k, format, weights[projection]->data.u8, weight_count);
			else
				ccv_nnc_dequantize_8i_rowwise(packed[projection]->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY,
					packed_size, k, weights[projection]->data.u8, weight_count);
		}
		ccv_nnc_tensor_param_t gpu_info = packed_info;
		gpu_info.type = CCV_TENSOR_GPU_MEMORY;
		ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, gpu_info, 0);
		ccv_nnc_tensor_t* const up = ccv_nnc_tensor_new(0, gpu_info, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hgate_q, hup_q), TENSOR_LIST(gate, up), 0);
		for (int step = 0; step < sizeof(row_counts) / sizeof(row_counts[0]); step++)
		{
			const int rows = row_counts[step];
			ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
			ccv_nnc_tensor_t* const ha_ref = ccv_nnc_tensor_new(0, ha->info, 0);
			ccv_nnc_tensor_t* const hi = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
			ccv_nnc_tensor_t* const hc = ccv_nnc_tensor_new(0, hi->info, 0);
			ccv_nnc_tensor_t* const hr = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
			ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
			ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, expected->info, 0);
			const int selected[] = { 7, 1, 5, 2, 6, 3 };
			const int counts[] = { 0, 2, 0, rows - 2, 0, 0 };
			memcpy(hi->data.i32, selected, sizeof(selected));
			memcpy(hc->data.i32, counts, sizeof(counts));
			for (int i = 0; i < rows * k; i++)
				ha->data.f32[i] = (float)(dsfmt_genrand_open_close(&dsfmt) - 0.5);
			// Both direct projections and the matrix fallback must handle FP32 magnitudes.
			ha->data.f32[0] = 1e8f;
			ha->data.f32[k] = -1e8f;
			memcpy(ha_ref->data.f32, ha->data.f32, (size_t)rows * k * sizeof(float));
			for (int row = 0; row < rows; row++)
			{
				hr->data.f32[row] = (float)(row + 1) / (rows + 1);
				// At 19 rows, the existing matrix path still quantizes activations.
				if (rows == 19)
				{
					float max_abs = 0;
					for (int j = 0; j < k; j++)
						max_abs = ccv_max(max_abs, fabsf(ha->data.f32[row * k + j]));
					const float scale = max_abs > 0 ? max_abs / 127.f : 1.f / 127;
					const float inv_scale = max_abs > 0 ? 127.f / max_abs : 127;
					for (int j = 0; j < k; j++)
						ha_ref->data.f32[row * k + j] = scale * ccv_clamp((int)lrintf(ha->data.f32[row * k + j] * inv_scale), -127, 127);
				}
			}
			ccv_nnc_cmd_t command = swiglu;
			command.backend = CCV_NNC_BACKEND_CPU_REF;
			REQUIRE_EQ(ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0,
				TENSOR_LIST(ha_ref, hi, hc, hgate, hup, hr), TENSOR_LIST(expected), 0), CCV_NNC_EXEC_SUCCESS, "CPU reference should execute");
			ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, k), 0);
			ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
			ccv_nnc_tensor_t* const counts_gpu = ccv_nnc_tensor_new(0, indices->info, 0);
			ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows), 0);
			ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, n), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
				TENSOR_LIST(ha, hi, hc, hr), TENSOR_LIST(a, indices, counts_gpu, route), 0);
			command.backend = CCV_NNC_BACKEND_MPS;
			const uint64_t old_flags = ccv_nnc_flags();
			ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA);
			ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
			const int status = ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0,
				TENSOR_LIST(a, indices, counts_gpu, gate, up, route), TENSOR_LIST(output), 0);
			if (old_flags & CCV_NNC_DISABLE_MFA) ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA);
			if (!(old_flags & CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS)) ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
			REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "small rowwise batch should execute: format=%d rows=%d", format, rows);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(output), TENSOR_LIST(actual), 0);
			for (int row = 0; row < rows; row++)
			{
				double squared_error = 0, squared_reference = 0;
				for (int j = 0; j < n; j++)
				{
					const float value = actual->data.f32[row * n + j];
					const float reference = expected->data.f32[row * n + j];
					REQUIRE(isfinite(value), "output should be finite: format=%d rows=%d row=%d", format, rows, row);
					const double difference = value - reference;
					squared_error += difference * difference;
					squared_reference += (double)reference * reference;
				}
				const double relative_l2 = sqrt(squared_error / ccv_max(squared_reference, 1e-20));
				// Affine packed decoders subtract large FP32 sums on the two outlier
				// rows. Keep the tighter bound for ordinary activations.
				const double tolerance = row < 2 ? 5e-3 : 1e-4;
				REQUIRE(relative_l2 < tolerance, "row should match CPU reference: format=%d rows=%d row=%d relative L2=%g", format, rows, row, relative_l2);
			}
			ccv_nnc_tensor_t* const tensors[] = { ha, ha_ref, hi, hc, hr, expected, actual, a, indices, counts_gpu, route, output };
			for (int i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++)
				ccv_nnc_tensor_free(tensors[i]);
		}
		ccv_nnc_tensor_free(gate);
		ccv_nnc_tensor_free(up);
		ccv_nnc_tensor_free(hgate_q);
		ccv_nnc_tensor_free(hup_q);
		ccv_nnc_tensor_free(hgate);
		ccv_nnc_tensor_free(hup);
	}
}

TEST_CASE("MPS segmented SwiGLU handles small rowwise batches across formats")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	_segmented_swiglu_small_batches_case(CMD_SEGMENTED_SWIGLU_FORWARD(10), __case_result__);
}

TEST_CASE("MPS segmented SwiGLU soft caps small rowwise batches across formats")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	// Both caps: two activations of 1e8 make the uncapped projections of their rows too large to compare.
	_segmented_swiglu_small_batches_case(CMD_SEGMENTED_SWIGLU_SOFT_CAP_FORWARD(4, 25), __case_result__);
}

TEST_CASE("MPS segmented SwiGLU preserves route weights with 257 experts")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	// This shape exposed intermittent zero outputs with Metal shader validation.
	// 256 experts passed; 257 failed even though all selected IDs are below 228.
	const int rows = 228, experts = 257, n = 2304, k = 5120;
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
	ccv_nnc_tensor_t* const hi = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, rows), 0);
	ccv_nnc_tensor_t* const hc = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, rows), 0);
	ccv_nnc_tensor_t* const hr = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
	ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	for (int i = 0; i < rows * k; i++)
		ha->data.f32[i] = 1.f / k;
	for (int i = 0; i < rows; i++)
	{
		hi->data.i32[i] = i;
		hc->data.i32[i] = 1;
		hr->data.f32[i] = 0.25f;
	}
	ccv_nnc_tensor_param_t q = ccv_nnc_tensor_8i_rowwise_x(CPU_TENSOR_NHWC(32F, experts, n, k), CCV_NNC_QX_8I_ROWWISE_IQ2_XXS);
	ccv_nnc_tensor_t* const hg = ccv_nnc_tensor_new(0, q, 0);
	ccv_nnc_tensor_t* const hu = ccv_nnc_tensor_new(0, q, 0);
	const size_t payload = (size_t)experts * n * (k / 32) * 8;
	// Construct valid packed blocks directly to avoid quantizing a dense bank.
	// Each expert repeats the same rows: one expert's payload is a multiple of
	// this 256-code pattern. CPU-dequantizing one expert therefore covers them all.
	for (size_t i = 0; i < payload; i += 8)
	{
		for (int j = 0; j < 4; j++)
		{
			hg->data.u8[i + j] = (i / 8 + j * 17) % 256;
			hu->data.u8[i + j] = (i / 8 + j * 23 + 9) % 256;
		}
		for (int j = 4; j < 7; j++)
			hg->data.u8[i + j] = hu->data.u8[i + j] = 0;
		hg->data.u8[i + 7] = 0x20;
		hu->data.u8[i + 7] = 0x30;
	}
	float* const gs = (float*)(hg->data.u8 + payload);
	float* const us = (float*)(hu->data.u8 + payload);
	for (int i = 0; i < experts * n; i++)
	{
		gs[i] = 1.f / 16;
		us[i] = 1.f / 32;
	}
	ccv_nnc_tensor_t* const gd = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, n, k), 0);
	ccv_nnc_tensor_t* const ud = ccv_nnc_tensor_new(0, gd->info, 0);
	const ccv_nnc_tensor_param_t one_q = ccv_nnc_tensor_8i_rowwise_x(CPU_TENSOR_NHWC(32F, 1, n, k), CCV_NNC_QX_8I_ROWWISE_IQ2_XXS);
	ccv_nnc_tensor_t* const one = ccv_nnc_tensor_new(0, one_q, 0);
	const size_t one_payload = (size_t)n * (k / 32) * 8;
	const size_t one_size = ccv_nnc_tensor_data_size_without_padding(one_q);
	memcpy(one->data.u8, hg->data.u8, one_payload);
	memcpy(one->data.u8 + one_payload, gs, n * sizeof(float));
	ccv_nnc_dequantize_8i_rowwise_x(one->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, one_size, k, CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, gd->data.u8, (size_t)n * k);
	memcpy(one->data.u8, hu->data.u8, one_payload);
	memcpy(one->data.u8 + one_payload, us, n * sizeof(float));
	ccv_nnc_dequantize_8i_rowwise_x(one->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, one_size, k, CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, ud->data.u8, (size_t)n * k);
	float* const expected = (float*)ccmalloc(n * sizeof(float));
	for (int col = 0; col < n; col++)
	{
		double gate = 0, up = 0;
		for (int inner = 0; inner < k; inner++)
		{
			gate += gd->data.f32[col * k + inner] / k;
			up += ud->data.f32[col * k + inner] / k;
		}
		gate = ccv_min(gate, 10);
		up = ccv_min(ccv_max(up, -10), 10);
		expected[col] = 0.25 * up * gate / (1 + exp(-gate));
	}
	ccv_nnc_tensor_free(one);
	ccv_nnc_tensor_free(gd);
	ccv_nnc_tensor_free(ud);
	q.type = CCV_TENSOR_GPU_MEMORY;
	ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, q, 0);
	ccv_nnc_tensor_t* const up = ccv_nnc_tensor_new(0, q, 0);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, k), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, rows), 0);
	ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, rows), 0);
	ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows), 0);
	ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, n), 0);
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
		TENSOR_LIST(ha, hi, hc, hr, hg, hu), TENSOR_LIST(a, indices, counts, route, gate, up), stream), CCV_NNC_EXEC_SUCCESS, "copy test inputs");
	ccv_nnc_stream_context_wait(stream);
	ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_FORWARD(10);
	command.backend = CCV_NNC_BACKEND_MPS;
	for (int run = 0; run < 16; run++)
	{
		// Distinguish zeroed results from skipped stores or stale output storage.
		for (int i = 0; i < rows * n; i++)
			actual->data.f32[i] = run % 2 ? 123.f : NAN;
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
			TENSOR_LIST(actual), TENSOR_LIST(output), stream), CCV_NNC_EXEC_SUCCESS, "poison output");
		const uint64_t old_flags = ccv_nnc_flags();
		ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA);
		const int status = ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0,
			TENSOR_LIST(a, indices, counts, gate, up, route), TENSOR_LIST(output), stream);
		if (old_flags & CCV_NNC_DISABLE_MFA)
			ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA);
		REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "execute packed SwiGLU");
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
			TENSOR_LIST(output), TENSOR_LIST(actual), stream), CCV_NNC_EXEC_SUCCESS, "read completed output");
		ccv_nnc_stream_context_wait(stream);
		for (int i = 0; i < rows * n; i++)
		{
			REQUIRE(isfinite(actual->data.f32[i]), "finite result at run=%d index=%d", run, i);
			REQUIRE_EQ_WITH_TOLERANCE(actual->data.f32[i], expected[i % n], 1e-5, "route weight preserved at run=%d index=%d", run, i);
		}
	}
	ccv_nnc_stream_context_free(stream);
	ccv_nnc_tensor_t* const tensors[] = { ha, hi, hc, hr, hg, hu, actual, a, indices, counts, gate, up, route, output };
	for (int i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++)
		ccv_nnc_tensor_free(tensors[i]);
	ccfree(expected);
}

TEST_CASE("MPS segmented SwiGLU packed prefill with neural accelerators")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	int i;
	for (i = 0; i < sizeof(_swiglu_prefill_formats) / sizeof(_swiglu_prefill_formats[0]); i++)
	{
		_segmented_swiglu_mps_float_rowwise_case(_swiglu_prefill_formats[i], 256, 256, 0, 1, __case_result__);
		_segmented_swiglu_mps_float_rowwise_case(_swiglu_prefill_formats[i], 256, 512, 1, 1, __case_result__);
	}
}


// TMCQ decode (one input row per routed row, or one broadcast row): the vector path decodes the
// 16 x 16 tiles in place, one SIMD group per 16-row tile row.
static void _segmented_swiglu_mps_tmcq_decode_shape_case(const int format, const int datatype, const int rows, const int broadcast_input, const float clamp, const int experts, const int k, int* const __case_result__)
{
	// One expert: a single bin holds every row. Otherwise 6 bins over 6 distinct experts.
	const int segments = experts == 1 ? 1 : 6, n = 256;
	const int activation_rows = broadcast_input ? 1 : rows;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, format * 31 + rows);
	const ccv_nnc_tensor_param_t dense_params = { .type = CCV_TENSOR_CPU_MEMORY, .format = CCV_TENSOR_FORMAT_NHWC, .datatype = datatype, .dim = { experts, n, k } };
	const ccv_nnc_tensor_param_t q_params = ccv_nnc_tensor_8i_rowwise_x(dense_params, format);
	ccv_nnc_tensor_t* const hgate_q = ccv_nnc_tensor_new(0, q_params, 0);
	ccv_nnc_tensor_t* const hup_q = ccv_nnc_tensor_new(0, q_params, 0);
	ccv_nnc_tensor_t* const hgate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hup = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	_segmented_swiglu_tmcq_weights(&dsfmt, format, datatype, experts * n, k, hgate_q->data.u8, hgate->data.f32);
	_segmented_swiglu_tmcq_weights(&dsfmt, format, datatype, experts * n, k, hup_q->data.u8, hup->data.f32);
	ccv_nnc_tensor_t* const ha_ref = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
	ccv_nnc_tensor_t* const hroute_ref = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
	int i, j;
	for (i = 0; i < activation_rows * k; i++)
		ha_ref->data.f32[i] = (float)(dsfmt_genrand_open_close(&dsfmt) - 0.5);
	for (i = 0; i < rows; i++)
		hroute_ref->data.f32[i] = (float)(i + 1) / (rows + 1);
	ccv_nnc_tensor_param_t a_params = CPU_TENSOR_NHWC(32F, activation_rows, k);
	ccv_nnc_tensor_param_t route_params = CPU_TENSOR_NHWC(32F, rows);
	ccv_nnc_tensor_param_t output_params = CPU_TENSOR_NHWC(32F, rows, n);
	a_params.datatype = route_params.datatype = output_params.datatype = datatype;
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, a_params, 0);
	ccv_nnc_tensor_t* const hroute = ccv_nnc_tensor_new(0, route_params, 0);
	if (datatype == CCV_16F)
	{
		// The reference takes the rounded half inputs.
		ccv_float_to_half_precision(ha_ref->data.f32, (uint16_t*)ha->data.f16, activation_rows * k);
		ccv_half_precision_to_float((uint16_t*)ha->data.f16, ha_ref->data.f32, activation_rows * k);
		ccv_float_to_half_precision(hroute_ref->data.f32, (uint16_t*)hroute->data.f16, rows);
		ccv_half_precision_to_float((uint16_t*)hroute->data.f16, hroute_ref->data.f32, rows);
	} else {
		memcpy(ha->data.f32, ha_ref->data.f32, sizeof(float) * activation_rows * k);
		memcpy(hroute->data.f32, hroute_ref->data.f32, sizeof(float) * rows);
	}
	// The CPU reference takes one input row per routed row.
	for (i = 1; broadcast_input && i < rows; i++)
		memcpy(ha_ref->data.f32 + (size_t)i * k, ha_ref->data.f32, sizeof(float) * k);
	ccv_nnc_tensor_t* const hindices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const hcounts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	// experts = 8 gives { 7, 1, 5, 2, 6, 3 }.
	const int selected[] = { experts == 1 ? 0 : experts - 1, 1, experts / 2 + 1, 2, experts - 2, 3 };
	int counts[] = { 0, 0, 0, 0, 0, 0 };
	if (experts == 1)
		counts[0] = rows;
	else if (rows == 1)
		counts[2] = 1;
	else {
		assert(rows >= 6);
		counts[1] = 2;
		for (i = 2; i < 6; i++)
			counts[i] = (rows - 2) / 4 + (i == 5 ? (rows - 2) % 4 : 0);
	}
	memcpy(hindices->data.i32, selected, sizeof(int) * segments);
	memcpy(hcounts->data.i32, counts, sizeof(int) * segments);
	ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	_segmented_swiglu_reference(ha_ref->data.f32, hindices->data.i32, hcounts->data.i32, hgate->data.f32, hup->data.f32,
		hroute_ref->data.f32, rows, segments, n, k, clamp, expected->data.f32);
	ccv_nnc_tensor_param_t gpu_q_params = q_params;
	gpu_q_params.type = CCV_TENSOR_GPU_MEMORY | 000;
	a_params.type = route_params.type = output_params.type = CCV_TENSOR_GPU_MEMORY | 000;
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, a_params, 0);
	ccv_nnc_tensor_t* const gate_q = ccv_nnc_tensor_new(0, gpu_q_params, 0);
	ccv_nnc_tensor_t* const up_q = ccv_nnc_tensor_new(0, gpu_q_params, 0);
	ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, route_params, 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
	ccv_nnc_tensor_t* const counts_gpu = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
	ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, output_params, 0);
	output_params.type = CCV_TENSOR_CPU_MEMORY;
	ccv_nnc_tensor_t* const actual_raw = ccv_nnc_tensor_new(0, output_params, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
		TENSOR_LIST(ha, hindices, hcounts, hgate_q, hup_q, hroute),
		TENSOR_LIST(a, indices, counts_gpu, gate_q, up_q, route), 0);
	ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_FORWARD(clamp);
	command.backend = CCV_NNC_BACKEND_MPS;
	const uint64_t old_flags = ccv_nnc_flags();
	ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA);
	const int status = ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0,
		TENSOR_LIST(a, indices, counts_gpu, gate_q, up_q, route), TENSOR_LIST(output), 0);
	if (old_flags & CCV_NNC_DISABLE_MFA)
		ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA);
	REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "TMCQ segmented SwiGLU decode should execute: format=%d datatype=%d rows=%d broadcast=%d experts=%d K=%d", format, datatype, rows, broadcast_input, experts, k);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(output), TENSOR_LIST(actual_raw), 0);
	float* const actual = (float*)ccmalloc(sizeof(float) * rows * n);
	if (datatype == CCV_16F)
		ccv_half_precision_to_float((uint16_t*)actual_raw->data.f16, actual, rows * n);
	else
		memcpy(actual, actual_raw->data.f32, sizeof(float) * rows * n);
	for (i = 0; i < rows; i++)
	{
		double squared_error = 0, squared_reference = 0;
		for (j = 0; j < n; j++)
		{
			const double value = actual[i * n + j];
			const double reference = expected->data.f32[i * n + j];
			REQUIRE(isfinite(value), "TMCQ output should be finite: format=%d row=%d col=%d", format, i, j);
			squared_error += (value - reference) * (value - reference);
			squared_reference += reference * reference;
		}
		const double relative_l2 = sqrt(squared_error / ccv_max(squared_reference, 1e-20));
		REQUIRE(relative_l2 < (datatype == CCV_16F ? 5e-3 : 1e-4),
			"TMCQ decode row should match the spec reference: format=%d datatype=%d rows=%d broadcast=%d clamp=%g experts=%d K=%d row=%d relative L2=%g",
			format, datatype, rows, broadcast_input, clamp, experts, k, i, relative_l2);
	}
	ccfree(actual);
	ccv_nnc_tensor_t* const tensors[] = {
		hgate_q, hup_q, hgate, hup, ha_ref, hroute_ref, ha, hroute, hindices, hcounts, expected,
		a, gate_q, up_q, route, indices, counts_gpu, output, actual_raw,
	};
	for (i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++)
		ccv_nnc_tensor_free(tensors[i]);
}

static void _segmented_swiglu_mps_tmcq_decode_case(const int format, const int datatype, const int rows, const int broadcast_input, const float clamp, int* const __case_result__)
{
	_segmented_swiglu_mps_tmcq_decode_shape_case(format, datatype, rows, broadcast_input, clamp, 8, 512, __case_result__);
}

TEST_CASE("MPS segmented SwiGLU decodes TMCQ tiles for one row and short routed batches")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	int format;
	// Every rate in FP32: odd n / 2 (n = 18, 22, ...) puts tile starts off 8-byte boundaries.
	for (format = CCV_NNC_QX_8I_ROWWISE_TMCQ_N16; format <= CCV_NNC_QX_8I_ROWWISE_TMCQ_N32; format++)
	{
		_segmented_swiglu_mps_tmcq_decode_case(format, CCV_32F, 1, 0, 10, __case_result__);
		_segmented_swiglu_mps_tmcq_decode_case(format, CCV_32F, 6, 0, 10, __case_result__);
	}
	const int formats[] = { CCV_NNC_QX_8I_ROWWISE_TMCQ_N16, CCV_NNC_QX_8I_ROWWISE_TMCQ_N18, CCV_NNC_QX_8I_ROWWISE_TMCQ_N32 };
	int i;
	for (i = 0; i < sizeof(formats) / sizeof(formats[0]); i++)
	{
		_segmented_swiglu_mps_tmcq_decode_case(formats[i], CCV_16F, 1, 0, 10, __case_result__);
		_segmented_swiglu_mps_tmcq_decode_case(formats[i], CCV_16F, 6, 0, 0, __case_result__);
		_segmented_swiglu_mps_tmcq_decode_case(formats[i], CCV_32F, 6, 1, 0.25f, __case_result__);
		_segmented_swiglu_mps_tmcq_decode_case(formats[i], CCV_16F, 18, 0, 10, __case_result__);
	}
}

TEST_CASE("MPS segmented SwiGLU soft caps TMCQ decode")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	// The packed decode of 6 rows over 6 experts against the CPU command on the decoded weights. The projections are
	// about 0.16 in magnitude, so caps of 0.1 and 0.15 change most outputs.
	const int rows = 6, segments = 6, experts = 8, n = 256, k = 512;
	const int formats[] = { CCV_NNC_QX_8I_ROWWISE_TMCQ_N16, CCV_NNC_QX_8I_ROWWISE_TMCQ_N22 };
	const float caps[3][2] = { { 0.1f, 0.15f }, { 0.1f, 0 }, { 0, 0.15f } };
	const int selected[] = { 7, 1, 5, 2, 6, 3 };
	const int rows_per_segment[] = { 1, 1, 1, 1, 1, 1 };
	int f, c, i;
	for (f = 0; f < sizeof(formats) / sizeof(formats[0]); f++)
	{
		dsfmt_t dsfmt;
		dsfmt_init_gen_rand(&dsfmt, 71 + f);
		const ccv_nnc_tensor_param_t q_params = ccv_nnc_tensor_8i_rowwise_x(CPU_TENSOR_NHWC(32F, experts, n, k), formats[f]);
		ccv_nnc_tensor_t* const hgate_q = ccv_nnc_tensor_new(0, q_params, 0);
		ccv_nnc_tensor_t* const hup_q = ccv_nnc_tensor_new(0, q_params, 0);
		ccv_nnc_tensor_t* const hgate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
		ccv_nnc_tensor_t* const hup = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
		_segmented_swiglu_tmcq_weights(&dsfmt, formats[f], CCV_32F, experts * n, k, hgate_q->data.u8, hgate->data.f32);
		_segmented_swiglu_tmcq_weights(&dsfmt, formats[f], CCV_32F, experts * n, k, hup_q->data.u8, hup->data.f32);
		ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
		ccv_nnc_tensor_t* const hroute = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
		ccv_nnc_tensor_t* const hindices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
		ccv_nnc_tensor_t* const hcounts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
		for (i = 0; i < rows * k; i++)
			ha->data.f32[i] = (float)(dsfmt_genrand_open_close(&dsfmt) - 0.5);
		for (i = 0; i < rows; i++)
			hroute->data.f32[i] = (float)(i + 1) / (rows + 1);
		memcpy(hindices->data.i32, selected, sizeof(selected));
		memcpy(hcounts->data.i32, rows_per_segment, sizeof(rows_per_segment));
		ccv_nnc_tensor_param_t gpu_q_params = q_params;
		gpu_q_params.type = CCV_TENSOR_GPU_MEMORY | 000;
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, k), 0);
		ccv_nnc_tensor_t* const gate_q = ccv_nnc_tensor_new(0, gpu_q_params, 0);
		ccv_nnc_tensor_t* const up_q = ccv_nnc_tensor_new(0, gpu_q_params, 0);
		ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows), 0);
		ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
		ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
		ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, n), 0);
		ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
		ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
		ccv_nnc_tensor_t* const uncapped = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hgate_q, hup_q, hroute, hindices, hcounts), TENSOR_LIST(a, gate_q, up_q, route, indices, counts), 0);
		ccv_nnc_cmd_t reference = CMD_SEGMENTED_SWIGLU_FORWARD(0);
		reference.backend = CCV_NNC_BACKEND_CPU_REF;
		ccv_nnc_cmd_exec(reference, ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hindices, hcounts, hgate, hup, hroute), TENSOR_LIST(uncapped), 0);
		for (c = 0; c < 3; c++)
		{
			ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_SOFT_CAP_FORWARD(caps[c][0], caps[c][1]);
			command.backend = CCV_NNC_BACKEND_MPS;
			REQUIRE_EQ(ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, counts, gate_q, up_q, route), TENSOR_LIST(output), 0),
				CCV_NNC_EXEC_SUCCESS, "TMCQ segmented SwiGLU with soft caps should execute: format=%d", formats[f]);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(output), TENSOR_LIST(actual), 0);
			command.backend = CCV_NNC_BACKEND_CPU_REF;
			ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hindices, hcounts, hgate, hup, hroute), TENSOR_LIST(expected), 0);
			double squared_error = 0, squared_reference = 0, capped_difference = 0, uncapped_norm = 0;
			for (i = 0; i < rows * n; i++)
			{
				REQUIRE(isfinite(actual->data.f32[i]), "TMCQ output should be finite: format=%d", formats[f]);
				squared_error += (actual->data.f32[i] - expected->data.f32[i]) * (actual->data.f32[i] - expected->data.f32[i]);
				squared_reference += expected->data.f32[i] * expected->data.f32[i];
				capped_difference += fabs((double)expected->data.f32[i] - uncapped->data.f32[i]);
				uncapped_norm += fabs((double)uncapped->data.f32[i]);
			}
			REQUIRE(sqrt(squared_error / squared_reference) < 1e-5, "TMCQ decode should apply the soft caps (%g, %g): format=%d relative L2=%g", caps[c][0], caps[c][1], formats[f], sqrt(squared_error / squared_reference));
			REQUIRE(capped_difference > 0.05 * uncapped_norm, "the soft caps should change these outputs");
		}
		ccv_nnc_tensor_t* const tensors[] = {
			hgate_q, hup_q, hgate, hup, ha, hroute, hindices, hcounts,
			a, gate_q, up_q, route, indices, counts, output, actual, expected, uncapped,
		};
		for (i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++)
			ccv_nnc_tensor_free(tensors[i]);
	}
}

TEST_CASE("MPS segmented SwiGLU TMCQ decode covers K 256 and 7168 over 1 and 64 experts")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	// K = 256 is the shortest K split over the 4 SIMD groups (two steps per stream); K = 7168 the
	// DeepSeek hidden width. One route (1 row) and several: 6 rows over 6 of 64 experts, or 3 rows on
	// the only expert (the decode path takes at most 3 rows per bin; more go to prefill).
	const int formats[] = { CCV_NNC_QX_8I_ROWWISE_TMCQ_N16, CCV_NNC_QX_8I_ROWWISE_TMCQ_N22, CCV_NNC_QX_8I_ROWWISE_TMCQ_N32 };
	const int ks[] = { 256, 7168 };
	const int experts[] = { 1, 64 };
	int f, ki, e;
	for (f = 0; f < sizeof(formats) / sizeof(formats[0]); f++)
		for (ki = 0; ki < 2; ki++)
			for (e = 0; e < 2; e++)
			{
				_segmented_swiglu_mps_tmcq_decode_shape_case(formats[f], CCV_32F, 1, 0, 10, experts[e], ks[ki], __case_result__);
				const int rows = experts[e] == 1 ? 3 : 6;
				_segmented_swiglu_mps_tmcq_decode_shape_case(formats[f], CCV_16F, rows, 0, 10, experts[e], ks[ki], __case_result__);
				_segmented_swiglu_mps_tmcq_decode_shape_case(formats[f], CCV_32F, rows, 1, 0.25f, experts[e], ks[ki], __case_result__);
			}
}

TEST_CASE("MPS segmented SwiGLU TMCQ prefill matches the spec reference at 64 and 512 rows")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	// With neural accelerators, 64 rows decode TMCQ tiles inside the segmented scaled GEMM and 512
	// rows (past 64 per bin) expand the selected experts to int8 first; without them both take
	// Int8MatMul on the expanded experts.
	const int formats[] = { CCV_NNC_QX_8I_ROWWISE_TMCQ_N16, CCV_NNC_QX_8I_ROWWISE_TMCQ_N18, CCV_NNC_QX_8I_ROWWISE_TMCQ_N32 };
	int i, use_neural_accelerators;
	for (i = 0; i < sizeof(formats) / sizeof(formats[0]); i++)
		for (use_neural_accelerators = 0; use_neural_accelerators < 2; use_neural_accelerators++)
		{
			_segmented_swiglu_mps_float_rowwise_rows_case(formats[i], 256, 512, 1, use_neural_accelerators, 64, __case_result__);
			_segmented_swiglu_mps_float_rowwise_rows_case(formats[i], 256, 512, 1, use_neural_accelerators, 512, __case_result__);
		}
}

TEST_CASE("MPS segmented SwiGLU packed matrix selection preserves small batch boundaries")
{
#ifdef HAVE_MPS
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	extern uint8_t ccv_nnc_mfa_has_neural_accelerators(ccv_nnc_mfa_context_t* context);
	GUARD_ELSE_RETURN(ccv_nnc_mfa_has_neural_accelerators(ccv_nnc_default_mfa_context()));
	const int segments = 6, experts = 8, n = 256, k = 256;
	const int row_counts[] = { 23, 24, 25, 5, 6, 7, 12, 18, 19, 24, 25, 6 };
	const int layouts[] = { CCV_TENSOR_FORMAT_NHWC, CCV_TENSOR_FORMAT_NCHW };
	const int formats[] = {
		CCV_NNC_QX_8I_ROWWISE_Q4_K, CCV_NNC_QX_8I_ROWWISE_Q3_K,
		CCV_NNC_QX_8I_ROWWISE_Q2_K, CCV_NNC_QX_8I_ROWWISE_IQ2_S,
		CCV_NNC_QX_8I_ROWWISE_IQ2_XS, CCV_NNC_QX_8I_ROWWISE_IQ3_S,
		CCV_NNC_QX_8I_ROWWISE_IQ3_XXS, CCV_NNC_QX_8I_ROWWISE_IQ2_XXS,
		CCV_NNC_QX_8I_ROWWISE_IQ1_S, CCV_NNC_QX_8I_ROWWISE_IQ1_M,
		CCV_NNC_QX_8I_ROWWISE_Q5_K, CCV_NNC_QX_8I_ROWWISE_Q6_K,
	};
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 987);
	for (int f = 0; f < sizeof(formats) / sizeof(formats[0]); f++)
	{
		const int format = formats[f];
		for (int layout = 0; layout < 2; layout++)
		{
			ccv_nnc_tensor_param_t dense_info = CPU_TENSOR_NHWC(32F, experts, n, k);
			dense_info.format = layouts[layout];
			const ccv_nnc_tensor_param_t packed_info = ccv_nnc_tensor_8i_rowwise_x(dense_info, format);
			const size_t packed_size = ccv_nnc_tensor_data_size_without_padding(packed_info);
			ccv_nnc_tensor_t* const hg = ccv_nnc_tensor_new(0, packed_info, 0);
			ccv_nnc_tensor_t* const hu = ccv_nnc_tensor_new(0, packed_info, 0);
			ccv_nnc_tensor_t* const gd = ccv_nnc_tensor_new(0, dense_info, 0);
			ccv_nnc_tensor_t* const ud = ccv_nnc_tensor_new(0, dense_info, 0);
			_segmented_swiglu_packed_weights(&dsfmt, format, (size_t)experts * n * k, k, hg->data.u8, packed_size, gd->data.f32);
			_segmented_swiglu_packed_weights(&dsfmt, format, (size_t)experts * n * k, k, hu->data.u8, packed_size, ud->data.f32);
			ccv_nnc_tensor_param_t gpu_info = packed_info;
			gpu_info.type = CCV_TENSOR_GPU_MEMORY;
			ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, gpu_info, 0);
			ccv_nnc_tensor_t* const up = ccv_nnc_tensor_new(0, gpu_info, 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hg, hu), TENSOR_LIST(gate, up), 0);
			for (int accelerated = 0; accelerated < 2; accelerated++)
				for (int step = 0; step < sizeof(row_counts) / sizeof(row_counts[0]); step++)
				{
					const int rows = row_counts[step];
					ccv_nnc_tensor_param_t a_info = CPU_TENSOR_NHWC(32F, rows, k);
					a_info.format = layouts[layout];
					ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, a_info, 0);
					ccv_nnc_tensor_t* const reference_a = ccv_nnc_tensor_new(0, a_info, 0);
					ccv_nnc_tensor_t* const hi = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
					ccv_nnc_tensor_t* const hc = ccv_nnc_tensor_new(0, hi->info, 0);
					ccv_nnc_tensor_t* const hr = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
					ccv_nnc_tensor_param_t out_info = CPU_TENSOR_NHWC(32F, rows, n);
					out_info.format = layouts[layout];
					ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, out_info, 0);
					ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, out_info, 0);
					const int selected[] = { 7, 1, 5, 2, 1, 3 };
					int counts[] = { 0, 2, 0, rows - 3, 1, 0 };
					if (rows == segments)
						for (int bin = 0; bin < segments; bin++)
							counts[bin] = 1;
					memcpy(hi->data.i32, selected, sizeof(selected));
					memcpy(hc->data.i32, counts, sizeof(counts));
					// The vector path keeps float activations for at most three rows per bin, and
					// with neural accelerators at most 36 rows; the matrix paths quantize them.
					const int vector_rows = accelerated ? ccv_min(36, segments * 3) : segments * 3;
					for (int row = 0; row < rows; row++)
					{
						hr->data.f32[row] = dsfmt_genrand_open_close(&dsfmt);
						// Quarter-step inputs exercise quantization without tie rounding.
						for (int j = 0; j < k; j++)
							ha->data.f32[row * k + j] = ((int)(dsfmt_genrand_uint32(&dsfmt) % 253) - 126 + 0.25f) / 128;
						ha->data.f32[row * k] = 127.f / 128;
						for (int j = 0; j < k; j++)
							reference_a->data.f32[row * k + j] = rows > vector_rows ?
								lrintf(ha->data.f32[row * k + j] * 128) / 128.f : ha->data.f32[row * k + j];
					}
					_segmented_swiglu_reference(reference_a->data.f32, hi->data.i32, hc->data.i32,
						gd->data.f32, ud->data.f32, hr->data.f32, rows, segments, n, k, 10, expected->data.f32);
					a_info.type = out_info.type = CCV_TENSOR_GPU_MEMORY;
					ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, a_info, 0);
					ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, out_info, 0);
					ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
					ccv_nnc_tensor_t* const counts_gpu = ccv_nnc_tensor_new(0, indices->info, 0);
					ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows), 0);
					ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hi, hc, hr), TENSOR_LIST(a, indices, counts_gpu, route), 0);
					ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_FORWARD(10);
					command.backend = CCV_NNC_BACKEND_MPS;
					const uint64_t old_flags = ccv_nnc_flags();
					ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA);
					if (step >= 3)
						ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M);
					else
						ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M);
					if (accelerated)
						ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
					else
						ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
					const int status = ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, counts_gpu, gate, up, route), TENSOR_LIST(output), 0);
					if (old_flags & CCV_NNC_DISABLE_MFA) ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA);
					if (old_flags & CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M)
						ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M);
					else
						ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M);
					if (old_flags & CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS)
						ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
					else
						ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
					REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "small packed batch should execute for format=%d", format);
					ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(output), TENSOR_LIST(actual), 0);
					for (int row = 0; row < rows; row++)
					{
						double error = 0, norm = 0;
						for (int j = 0; j < n; j++)
						{
							const double value = actual->data.f32[row * n + j];
							const double reference = expected->data.f32[row * n + j];
							REQUIRE(isfinite(value), "finite output at format=%d layout=%d accelerated=%d rows=%d", format, layout, accelerated, rows);
							error += (value - reference) * (value - reference);
							norm += reference * reference;
						}
						REQUIRE(sqrt(error / ccv_max(norm, 1e-20)) < 1e-4,
							"CPU reference parity at format=%d layout=%d accelerated=%d rows=%d row=%d", format, layout, accelerated, rows, row);
					}
					ccv_nnc_tensor_t* const tensors[] = { ha, reference_a, hi, hc, hr, expected, actual, a, output, indices, counts_gpu, route };
					for (int i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++)
						ccv_nnc_tensor_free(tensors[i]);
				}
			ccv_nnc_tensor_t* const weights[] = { hg, hu, gd, ud, gate, up };
			for (int i = 0; i < sizeof(weights) / sizeof(weights[0]); i++)
				ccv_nnc_tensor_free(weights[i]);
		}
	}
#endif
}

TEST_CASE("MPS segmented SwiGLU packed 16-row tiles reserve records for many partial bins")
{
#ifdef HAVE_MPS
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	extern uint8_t ccv_nnc_mfa_has_neural_accelerators(ccv_nnc_mfa_context_t* context);
	GUARD_ELSE_RETURN(ccv_nnc_mfa_has_neural_accelerators(ccv_nnc_default_mfa_context()));
	// 40 rows over 16 bins, past the vector path's 36, selects 16-row tiles. One bin needs
	// two tiles and every other bin one, so there are more tile records than bins. The
	// encode checks its record reservation against the kernel's bound, so reserving only
	// bins * ceil(rows / 32) records (32 here, against 48) fails before any tile runs.
	const int segments = 16, experts = 16, rows = 40, n = 256, k = 256;
	const int formats[] = {
		CCV_NNC_QX_8I_ROWWISE_Q4_K, CCV_NNC_QX_8I_ROWWISE_Q3_K,
		CCV_NNC_QX_8I_ROWWISE_Q2_K, CCV_NNC_QX_8I_ROWWISE_IQ2_S,
		CCV_NNC_QX_8I_ROWWISE_IQ2_XS, CCV_NNC_QX_8I_ROWWISE_IQ3_S,
		CCV_NNC_QX_8I_ROWWISE_IQ3_XXS, CCV_NNC_QX_8I_ROWWISE_IQ2_XXS,
		CCV_NNC_QX_8I_ROWWISE_IQ1_S, CCV_NNC_QX_8I_ROWWISE_IQ1_M,
		CCV_NNC_QX_8I_ROWWISE_Q5_K, CCV_NNC_QX_8I_ROWWISE_Q6_K,
	};
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1607);
	int f;
	for (f = 0; f < sizeof(formats) / sizeof(formats[0]); f++)
	{
		const int format = formats[f];
		const ccv_nnc_tensor_param_t dense_info = CPU_TENSOR_NHWC(32F, experts, n, k);
		const ccv_nnc_tensor_param_t packed_info = ccv_nnc_tensor_8i_rowwise_x(dense_info, format);
		const size_t packed_size = ccv_nnc_tensor_data_size_without_padding(packed_info);
		ccv_nnc_tensor_t* const hg = ccv_nnc_tensor_new(0, packed_info, 0);
		ccv_nnc_tensor_t* const hu = ccv_nnc_tensor_new(0, packed_info, 0);
		ccv_nnc_tensor_t* const gd = ccv_nnc_tensor_new(0, dense_info, 0);
		ccv_nnc_tensor_t* const ud = ccv_nnc_tensor_new(0, dense_info, 0);
		int i, j;
		_segmented_swiglu_packed_weights(&dsfmt, format, (size_t)experts * n * k, k, hg->data.u8, packed_size, gd->data.f32);
		_segmented_swiglu_packed_weights(&dsfmt, format, (size_t)experts * n * k, k, hu->data.u8, packed_size, ud->data.f32);
		ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
		ccv_nnc_tensor_t* const reference_a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
		ccv_nnc_tensor_t* const hi = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
		ccv_nnc_tensor_t* const hc = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
		ccv_nnc_tensor_t* const hr = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
		ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
		ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
		for (i = 0; i < segments; i++)
		{
			hi->data.i32[i] = (i * 7 + 3) % experts;
			hc->data.i32[i] = i == 0 ? rows - (segments - 1) : 1;
		}
		for (i = 0; i < rows; i++)
		{
			hr->data.f32[i] = dsfmt_genrand_open_close(&dsfmt);
			// Quarter-step inputs make the per-row INT8 activation quantization exact.
			for (j = 0; j < k; j++)
				ha->data.f32[i * k + j] = ((int)(dsfmt_genrand_uint32(&dsfmt) % 253) - 126 + 0.25f) / 128;
			ha->data.f32[i * k] = 127.f / 128;
			for (j = 0; j < k; j++)
				reference_a->data.f32[i * k + j] = lrintf(ha->data.f32[i * k + j] * 128) / 128.f;
		}
		_segmented_swiglu_reference(reference_a->data.f32, hi->data.i32, hc->data.i32,
			gd->data.f32, ud->data.f32, hr->data.f32, rows, segments, n, k, 10, expected->data.f32);
		ccv_nnc_tensor_param_t gpu_info = packed_info;
		gpu_info.type = CCV_TENSOR_GPU_MEMORY;
		ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, gpu_info, 0);
		ccv_nnc_tensor_t* const up = ccv_nnc_tensor_new(0, gpu_info, 0);
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, k), 0);
		ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, n), 0);
		ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
		ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
		ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hg, hu, ha, hi, hc, hr), TENSOR_LIST(gate, up, a, indices, counts, route), 0);
		ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_FORWARD(10);
		command.backend = CCV_NNC_BACKEND_MPS;
		const uint64_t old_flags = ccv_nnc_flags();
		ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA | CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
		int runtime;
		for (runtime = 0; runtime < 2; runtime++)
		{
			if (runtime)
				ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M);
			else
				ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M);
			REQUIRE_EQ(ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, counts, gate, up, route), TENSOR_LIST(output), 0), CCV_NNC_EXEC_SUCCESS, "packed 16-row tiles should execute for format=%d", format);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(output), TENSOR_LIST(actual), 0);
			for (i = 0; i < rows; i++)
			{
				double error = 0, norm = 0;
				for (j = 0; j < n; j++)
				{
					const double value = actual->data.f32[i * n + j];
					const double reference = expected->data.f32[i * n + j];
					REQUIRE(isfinite(value), "finite output at format=%d runtime=%d row=%d", format, runtime, i);
					error += (value - reference) * (value - reference);
					norm += reference * reference;
				}
				REQUIRE(sqrt(error / ccv_max(norm, 1e-20)) < 1e-4, "every tile record should be computed: format=%d runtime=%d row=%d", format, runtime, i);
			}
		}
		const uint64_t flags[] = { CCV_NNC_DISABLE_MFA, CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS, CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M };
		for (i = 0; i < 3; i++)
			if (old_flags & flags[i])
				ccv_nnc_enable_flag(flags[i]);
			else
				ccv_nnc_disable_flag(flags[i]);
		ccv_nnc_tensor_t* const tensors[] = { hg, hu, gd, ud, ha, reference_a, hi, hc, hr, expected, actual, gate, up, a, output, indices, counts, route };
		for (i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++)
			ccv_nnc_tensor_free(tensors[i]);
	}
#endif
}

TEST_CASE("MPS segmented SwiGLU packed weights keep the vector path up to 36 routed rows")
{
#ifdef HAVE_MPS
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	extern uint8_t ccv_nnc_mfa_has_neural_accelerators(ccv_nnc_mfa_context_t* context);
	GUARD_ELSE_RETURN(ccv_nnc_mfa_has_neural_accelerators(ccv_nnc_default_mfa_context()));
	// 16 bins leave room for three rows per bin, so 36 routed rows keep the vector path's float
	// activations and 37 take the tiles, which quantize them. One format decodes packed weights
	// in the fused vector kernel, the other goes through the segmented int8 GEMV.
	const int segments = 16, experts = 16, n = 256, k = 256;
	const int row_counts[] = { 36, 37 };
	const int formats[] = { CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, CCV_NNC_QX_8I_ROWWISE_Q4_K };
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 3637);
	const uint64_t old_flags = ccv_nnc_flags();
	ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA | CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
	int f, step, i, j;
	for (f = 0; f < sizeof(formats) / sizeof(formats[0]); f++)
	{
		const int format = formats[f];
		const ccv_nnc_tensor_param_t dense_info = CPU_TENSOR_NHWC(32F, experts, n, k);
		const ccv_nnc_tensor_param_t packed_info = ccv_nnc_tensor_8i_rowwise_x(dense_info, format);
		const size_t packed_size = ccv_nnc_tensor_data_size_without_padding(packed_info);
		ccv_nnc_tensor_t* const hg = ccv_nnc_tensor_new(0, packed_info, 0);
		ccv_nnc_tensor_t* const hu = ccv_nnc_tensor_new(0, packed_info, 0);
		ccv_nnc_tensor_t* const gd = ccv_nnc_tensor_new(0, dense_info, 0);
		ccv_nnc_tensor_t* const ud = ccv_nnc_tensor_new(0, dense_info, 0);
		_segmented_swiglu_packed_weights(&dsfmt, format, (size_t)experts * n * k, k, hg->data.u8, packed_size, gd->data.f32);
		_segmented_swiglu_packed_weights(&dsfmt, format, (size_t)experts * n * k, k, hu->data.u8, packed_size, ud->data.f32);
		ccv_nnc_tensor_param_t gpu_info = packed_info;
		gpu_info.type = CCV_TENSOR_GPU_MEMORY;
		ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, gpu_info, 0);
		ccv_nnc_tensor_t* const up = ccv_nnc_tensor_new(0, gpu_info, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hg, hu), TENSOR_LIST(gate, up), 0);
		for (step = 0; step < sizeof(row_counts) / sizeof(row_counts[0]); step++)
		{
			const int rows = row_counts[step];
			ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
			ccv_nnc_tensor_t* const reference_a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
			ccv_nnc_tensor_t* const hi = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
			ccv_nnc_tensor_t* const hc = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
			ccv_nnc_tensor_t* const hr = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
			ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
			ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
			for (i = 0; i < segments; i++)
			{
				hi->data.i32[i] = (i * 7 + 3) % experts;
				hc->data.i32[i] = rows / segments + (i < rows % segments ? 1 : 0);
			}
			for (i = 0; i < rows; i++)
			{
				hr->data.f32[i] = dsfmt_genrand_open_close(&dsfmt);
				// Quarter-step inputs make the tiles' INT8 activations exact and a quarter step off
				// the float activations of the vector path.
				for (j = 0; j < k; j++)
					ha->data.f32[i * k + j] = ((int)(dsfmt_genrand_uint32(&dsfmt) % 253) - 126 + 0.25f) / 128;
				ha->data.f32[i * k] = 127.f / 128;
				for (j = 0; j < k; j++)
					reference_a->data.f32[i * k + j] = rows > 36 ?
						lrintf(ha->data.f32[i * k + j] * 128) / 128.f : ha->data.f32[i * k + j];
			}
			_segmented_swiglu_reference(reference_a->data.f32, hi->data.i32, hc->data.i32,
				gd->data.f32, ud->data.f32, hr->data.f32, rows, segments, n, k, 10, expected->data.f32);
			ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, k), 0);
			ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, n), 0);
			ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
			ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
			ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hi, hc, hr), TENSOR_LIST(a, indices, counts, route), 0);
			ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_FORWARD(10);
			command.backend = CCV_NNC_BACKEND_MPS;
			REQUIRE_EQ(ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, counts, gate, up, route), TENSOR_LIST(output), 0), CCV_NNC_EXEC_SUCCESS, "%d routed rows should execute for format=%d", rows, format);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(output), TENSOR_LIST(actual), 0);
			for (i = 0; i < rows; i++)
			{
				double error = 0, norm = 0;
				for (j = 0; j < n; j++)
				{
					const double value = actual->data.f32[i * n + j];
					const double reference = expected->data.f32[i * n + j];
					error += (value - reference) * (value - reference);
					norm += reference * reference;
				}
				REQUIRE(sqrt(error / ccv_max(norm, 1e-20)) < 1e-4, "%d routed rows should take the %s path: format=%d row=%d", rows, rows > 36 ? "tile" : "vector", format, i);
			}
			ccv_nnc_tensor_t* const tensors[] = { ha, reference_a, hi, hc, hr, expected, actual, a, output, indices, counts, route };
			for (i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++)
				ccv_nnc_tensor_free(tensors[i]);
		}
		ccv_nnc_tensor_t* const tensors[] = { hg, hu, gd, ud, gate, up };
		for (i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++)
			ccv_nnc_tensor_free(tensors[i]);
	}
	if (old_flags & CCV_NNC_DISABLE_MFA)
		ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA);
	if (old_flags & CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS)
		ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
#endif
}

TEST_CASE("MPS segmented SwiGLU packed broadcast input keeps the vector path")
{
#ifdef HAVE_MPS
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	// One activation row routed to more rows than bins cannot use the grouped matrix path,
	// which needs one input row per output row, so packed weights must keep the vector path.
	const int segments = 6, experts = 8, n = 256, k = 256;
	const int row_counts[] = { 7, 12, 18 };
	const int formats[] = {
		CCV_NNC_QX_8I_ROWWISE_Q4_K, CCV_NNC_QX_8I_ROWWISE_Q3_K,
		CCV_NNC_QX_8I_ROWWISE_Q2_K, CCV_NNC_QX_8I_ROWWISE_IQ2_S,
		CCV_NNC_QX_8I_ROWWISE_IQ2_XS, CCV_NNC_QX_8I_ROWWISE_IQ3_S,
		CCV_NNC_QX_8I_ROWWISE_IQ3_XXS, CCV_NNC_QX_8I_ROWWISE_IQ2_XXS,
		CCV_NNC_QX_8I_ROWWISE_IQ1_S, CCV_NNC_QX_8I_ROWWISE_IQ1_M,
		CCV_NNC_QX_8I_ROWWISE_Q5_K, CCV_NNC_QX_8I_ROWWISE_Q6_K,
	};
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 2027);
	const uint64_t old_flags = ccv_nnc_flags();
	ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA | CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS);
	int f, step, i, j;
	for (f = 0; f < sizeof(formats) / sizeof(formats[0]); f++)
	{
		const int format = formats[f];
		const ccv_nnc_tensor_param_t dense_info = CPU_TENSOR_NHWC(32F, experts, n, k);
		const ccv_nnc_tensor_param_t packed_info = ccv_nnc_tensor_8i_rowwise_x(dense_info, format);
		const size_t packed_size = ccv_nnc_tensor_data_size_without_padding(packed_info);
		ccv_nnc_tensor_t* const hg = ccv_nnc_tensor_new(0, packed_info, 0);
		ccv_nnc_tensor_t* const hu = ccv_nnc_tensor_new(0, packed_info, 0);
		ccv_nnc_tensor_t* const gd = ccv_nnc_tensor_new(0, dense_info, 0);
		ccv_nnc_tensor_t* const ud = ccv_nnc_tensor_new(0, dense_info, 0);
		_segmented_swiglu_packed_weights(&dsfmt, format, (size_t)experts * n * k, k, hg->data.u8, packed_size, gd->data.f32);
		_segmented_swiglu_packed_weights(&dsfmt, format, (size_t)experts * n * k, k, hu->data.u8, packed_size, ud->data.f32);
		ccv_nnc_tensor_param_t gpu_info = packed_info;
		gpu_info.type = CCV_TENSOR_GPU_MEMORY;
		ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, gpu_info, 0);
		ccv_nnc_tensor_t* const up = ccv_nnc_tensor_new(0, gpu_info, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hg, hu), TENSOR_LIST(gate, up), 0);
		for (step = 0; step < sizeof(row_counts) / sizeof(row_counts[0]); step++)
		{
			const int rows = row_counts[step];
			ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, k), 0);
			ccv_nnc_tensor_t* const reference_a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
			ccv_nnc_tensor_t* const hi = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
			ccv_nnc_tensor_t* const hc = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
			ccv_nnc_tensor_t* const hr = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
			ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
			ccv_nnc_tensor_t* const actual = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
			const int selected[] = { 7, 1, 5, 2, 6, 3 };
			for (i = 0; i < segments; i++)
			{
				hi->data.i32[i] = selected[i];
				hc->data.i32[i] = i == 0 ? rows - (segments - 1) : 1;
			}
			for (j = 0; j < k; j++)
				ha->data.f32[j] = ((int)(dsfmt_genrand_uint32(&dsfmt) % 253) - 126 + 0.25f) / 128;
			for (i = 0; i < rows; i++)
			{
				hr->data.f32[i] = dsfmt_genrand_open_close(&dsfmt);
				memcpy(reference_a->data.f32 + i * k, ha->data.f32, sizeof(float) * k);
			}
			_segmented_swiglu_reference(reference_a->data.f32, hi->data.i32, hc->data.i32,
				gd->data.f32, ud->data.f32, hr->data.f32, rows, segments, n, k, 10, expected->data.f32);
			ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, k), 0);
			ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
			ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
			ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows), 0);
			ccv_nnc_tensor_t* const output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, n), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hi, hc, hr), TENSOR_LIST(a, indices, counts, route), 0);
			ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_FORWARD(10);
			command.backend = CCV_NNC_BACKEND_MPS;
			REQUIRE_EQ(ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, counts, gate, up, route), TENSOR_LIST(output), 0), CCV_NNC_EXEC_SUCCESS,
				"broadcast packed batch should execute: format=%d rows=%d", format, rows);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(output), TENSOR_LIST(actual), 0);
			for (i = 0; i < rows; i++)
			{
				double error = 0, norm = 0;
				for (j = 0; j < n; j++)
				{
					const double value = actual->data.f32[i * n + j];
					const double reference = expected->data.f32[i * n + j];
					REQUIRE(isfinite(value), "finite output at format=%d rows=%d row=%d", format, rows, i);
					error += (value - reference) * (value - reference);
					norm += reference * reference;
				}
				REQUIRE(sqrt(error / ccv_max(norm, 1e-20)) < 1e-4,
					"broadcast CPU reference parity at format=%d rows=%d row=%d", format, rows, i);
			}
			ccv_nnc_tensor_t* const tensors[] = { ha, reference_a, hi, hc, hr, expected, actual, a, indices, counts, route, output };
			for (i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++)
				ccv_nnc_tensor_free(tensors[i]);
		}
		ccv_nnc_tensor_t* const weights[] = { hg, hu, gd, ud, gate, up };
		for (i = 0; i < sizeof(weights) / sizeof(weights[0]); i++)
			ccv_nnc_tensor_free(weights[i]);
	}
	const uint64_t flags[] = { CCV_NNC_DISABLE_MFA, CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS };
	for (i = 0; i < 2; i++)
		if (old_flags & flags[i])
			ccv_nnc_enable_flag(flags[i]);
		else
			ccv_nnc_disable_flag(flags[i]);
#endif
}

static void _segmented_swiglu_shared_case(const int format, const int shared_format, const int disable_mfa, int* const __case_result__)
{
	// Packed routed experts with a broadcast FP32 row and an int8 rowwise (Q8_0 for shared_format
	// 0, else Q5_K or Q6_K) shared expert, as in DeepSeek V4 decode (IQ2_XXS). The one-dispatch
	// decode must match the routed and shared commands run separately bit for bit. A clamp of 4
	// cuts 24 shared gates and 46 shared ups, so the shared rows must also match an FP32 reference
	// with that clamp. Packed shared rows come in multiples of 256.
	const int rows = 6, segments = 6, experts = 8, n = 256, k = 256, shared_n = shared_format ? 512 : 301;
	const size_t weight_count = (size_t)experts * n * k;
	const size_t shared_count = (size_t)shared_n * k;
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, k), 0);
	ccv_nnc_tensor_t* const hgate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hup = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hshared_gate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, shared_n, k), 0);
	ccv_nnc_tensor_t* const hshared_up = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, shared_n, k), 0);
	ccv_nnc_tensor_t* const hroute = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
	ccv_nnc_tensor_t* const hindices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const hcounts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	_segmented_swiglu_fill(ha->data.f32, k, 17, 101, 1.0f / 16);
	_segmented_swiglu_fill(hgate->data.f32, weight_count, 29, 113, 1.0f / 256);
	_segmented_swiglu_fill(hup->data.f32, weight_count, 37, 127, 1.0f / 256);
	_segmented_swiglu_fill(hshared_gate->data.f32, shared_count, 41, 109, 1.0f / 256);
	_segmented_swiglu_fill(hshared_up->data.f32, shared_count, 43, 103, 1.0f / 256);
	const int selected[] = { 7, 1, 5, 2, 6, 3 };
	const int rows_per_segment[] = { 1, 1, 1, 1, 1, 1 };
	memcpy(hindices->data.i32, selected, sizeof(selected));
	memcpy(hcounts->data.i32, rows_per_segment, sizeof(rows_per_segment));
	int i;
	for (i = 0; i < rows; i++)
		hroute->data.f32[i] = (float)(i + 1) / (rows + 1);
	const ccv_nnc_tensor_param_t q_params = ccv_nnc_tensor_8i_rowwise_x(hgate->info, format);
	const ccv_nnc_tensor_param_t shared_q_params = shared_format ? ccv_nnc_tensor_8i_rowwise_x(hshared_gate->info, shared_format) : ccv_nnc_tensor_8i_rowwise(hshared_gate->info);
	ccv_nnc_tensor_t* const hq[4] = {
		ccv_nnc_tensor_new(0, q_params, 0), ccv_nnc_tensor_new(0, q_params, 0),
		ccv_nnc_tensor_new(0, shared_q_params, 0), ccv_nnc_tensor_new(0, shared_q_params, 0),
	};
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(hgate->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, weight_count, k, format, 0, 0, 0, 0, hq[0]->data.u8, ccv_nnc_tensor_data_size_without_padding(hq[0]->info)), ccv_nnc_tensor_data_size_without_padding(hq[0]->info), "weights should quantize to the declared size");
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(hup->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, weight_count, k, format, 0, 0, 0, 0, hq[1]->data.u8, ccv_nnc_tensor_data_size_without_padding(hq[1]->info)), ccv_nnc_tensor_data_size_without_padding(hq[1]->info), "weights should quantize to the declared size");
	if (shared_format)
	{
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(hshared_gate->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, shared_count, k, shared_format, 0, 0, 0, 0, hq[2]->data.u8, ccv_nnc_tensor_data_size_without_padding(hq[2]->info)), ccv_nnc_tensor_data_size_without_padding(hq[2]->info), "weights should quantize to the declared size");
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(hshared_up->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, shared_count, k, shared_format, 0, 0, 0, 0, hq[3]->data.u8, ccv_nnc_tensor_data_size_without_padding(hq[3]->info)), ccv_nnc_tensor_data_size_without_padding(hq[3]->info), "weights should quantize to the declared size");
		// Q5_K and Q6_K lose more than int8 on this fill (0.29 or more off the FP32 weights), so the
		// clamp reference takes the dequantized shared weights.
		ccv_nnc_dequantize_8i_rowwise_x(hq[2]->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, ccv_nnc_tensor_data_size_without_padding(hq[2]->info), k, shared_format, hshared_gate->data.u8, shared_count);
		ccv_nnc_dequantize_8i_rowwise_x(hq[3]->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, ccv_nnc_tensor_data_size_without_padding(hq[3]->info), k, shared_format, hshared_up->data.u8, shared_count);
	} else {
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise(hshared_gate->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, shared_count, k, 0, 0, hq[2]->data.u8, ccv_nnc_tensor_data_size_without_padding(hq[2]->info)), ccv_nnc_tensor_data_size_without_padding(hq[2]->info), "weights should quantize to the declared size");
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise(hshared_up->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, shared_count, k, 0, 0, hq[3]->data.u8, ccv_nnc_tensor_data_size_without_padding(hq[3]->info)), ccv_nnc_tensor_data_size_without_padding(hq[3]->info), "weights should quantize to the declared size");
	}
	ccv_nnc_tensor_t* q[4];
	for (i = 0; i < 4; i++)
	{
		ccv_nnc_tensor_param_t params = hq[i]->info;
		params.type = CCV_TENSOR_GPU_MEMORY | 000;
		q[i] = ccv_nnc_tensor_new(0, params, 0);
	}
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, k), 0);
	ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
	ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
	ccv_nnc_tensor_t* const outputs[4] = {
		ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, n), 0), ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, shared_n), 0),
		ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, n), 0), ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, shared_n), 0),
	};
	ccv_nnc_tensor_t* const actual[4] = {
		ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0), ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, shared_n), 0),
		ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0), ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, shared_n), 0),
	};
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hroute, hindices, hcounts, hq[0], hq[1], hq[2], hq[3]), TENSOR_LIST(a, route, indices, counts, q[0], q[1], q[2], q[3]), 0);
	const uint64_t old_flags = ccv_nnc_flags();
	if (disable_mfa)
		ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA);
	ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_FORWARD(4);
	command.backend = CCV_NNC_BACKEND_MPS;
	const int fused_status = ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, counts, q[0], q[1], route, a, q[2], q[3]), TENSOR_LIST(outputs[0], outputs[1]), 0);
	const int routed_status = ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, counts, q[0], q[1], route), TENSOR_LIST(outputs[2]), 0);
	ccv_nnc_cmd_t shared_command = CMD_SWIGLU_FORWARD(4);
	shared_command.backend = CCV_NNC_BACKEND_MPS;
	const int shared_status = ccv_nnc_cmd_exec(shared_command, ccv_nnc_no_hint, 0, TENSOR_LIST(a, q[2], q[3]), TENSOR_LIST(outputs[3]), 0);
	if (!(old_flags & CCV_NNC_DISABLE_MFA))
		ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA);
	if (disable_mfa)
	{
		REQUIRE_EQ(fused_status, CCV_NNC_EXEC_INVALID, "without MFA the segmented SwiGLU should decline");
	} else {
		REQUIRE_EQ(fused_status, CCV_NNC_EXEC_SUCCESS, "segmented SwiGLU with a shared expert should execute for format=%d shared_format=%d", format, shared_format);
		REQUIRE_EQ(routed_status, CCV_NNC_EXEC_SUCCESS, "segmented SwiGLU should execute");
		REQUIRE_EQ(shared_status, CCV_NNC_EXEC_SUCCESS, "shared SwiGLU should execute");
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, outputs, 4, actual, 4, 0);
		REQUIRE(memcmp(actual[0]->data.f32, actual[2]->data.f32, sizeof(float) * rows * n) == 0, "routed rows should match the routed command for format=%d", format);
		REQUIRE(memcmp(actual[1]->data.f32, actual[3]->data.f32, sizeof(float) * shared_n) == 0, "shared rows should match the shared command for format=%d shared_format=%d", format, shared_format);
		float largest = 0;
		for (i = 0; i < shared_n; i++)
			largest = ccv_max(largest, fabsf(actual[1]->data.f32[i]));
		REQUIRE(largest > 1e-3, "shared rows should not be zero for format=%d", format);
		ccv_nnc_tensor_t* const hexpected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, shared_n), 0);
		ccv_nnc_cmd_exec(CMD_SWIGLU_FORWARD(4), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hshared_gate, hshared_up), TENSOR_LIST(hexpected), 0);
		double max_rel = 0;
		for (i = 0; i < shared_n; i++)
			max_rel = ccv_max(max_rel, fabs((double)actual[1]->data.f32[i] - hexpected->data.f32[i]) / ccv_max(1.0, fabs((double)hexpected->data.f32[i])));
		// int8 weights (and int8 activations on the NA scaled path) stay within 0.08; without
		// the clamp the shared rows are 0.29 or more off.
		REQUIRE(max_rel < 0.15, "clamped shared rows should match the FP32 reference for format=%d shared_format=%d, max_rel=%g", format, shared_format, max_rel);
		ccv_nnc_tensor_free(hexpected);
	}
	for (i = 0; i < 4; i++)
	{
		ccv_nnc_tensor_free(actual[i]);
		ccv_nnc_tensor_free(outputs[i]);
		ccv_nnc_tensor_free(q[i]);
		ccv_nnc_tensor_free(hq[i]);
	}
	ccv_nnc_tensor_free(counts);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(route);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(hcounts);
	ccv_nnc_tensor_free(hindices);
	ccv_nnc_tensor_free(hroute);
	ccv_nnc_tensor_free(hshared_up);
	ccv_nnc_tensor_free(hshared_gate);
	ccv_nnc_tensor_free(hup);
	ccv_nnc_tensor_free(hgate);
	ccv_nnc_tensor_free(ha);
}

TEST_CASE("MPS segmented SwiGLU evaluates a shared expert in the packed decode dispatch")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	const int formats[] = {
		CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, CCV_NNC_QX_8I_ROWWISE_IQ2_XS, CCV_NNC_QX_8I_ROWWISE_IQ3_XXS,
		CCV_NNC_QX_8I_ROWWISE_Q2_K, CCV_NNC_QX_8I_ROWWISE_Q4_K, CCV_NNC_QX_8I_ROWWISE_IQ1_S, CCV_NNC_QX_8I_ROWWISE_IQ1_M,
		CCV_NNC_QX_8I_ROWWISE_NVFP4, CCV_NNC_QX_8I_ROWWISE_MXFP4,
		CCV_NNC_QX_8I_ROWWISE_TMCQ_N16, CCV_NNC_QX_8I_ROWWISE_TMCQ_N22, CCV_NNC_QX_8I_ROWWISE_TMCQ_N32,
	};
	int i;
	for (i = 0; i < sizeof(formats) / sizeof(formats[0]); i++)
		_segmented_swiglu_shared_case(formats[i], 0, 0, __case_result__);
}

TEST_CASE("MPS segmented SwiGLU evaluates a Q5_K or Q6_K shared expert in the packed decode dispatch")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	const int formats[] = {
		CCV_NNC_QX_8I_ROWWISE_IQ2_XXS, CCV_NNC_QX_8I_ROWWISE_Q2_K, CCV_NNC_QX_8I_ROWWISE_IQ1_M,
	};
	const int shared_formats[] = { CCV_NNC_QX_8I_ROWWISE_Q5_K, CCV_NNC_QX_8I_ROWWISE_Q6_K };
	int i, j;
	for (i = 0; i < sizeof(formats) / sizeof(formats[0]); i++)
		for (j = 0; j < sizeof(shared_formats) / sizeof(shared_formats[0]); j++)
			_segmented_swiglu_shared_case(formats[i], shared_formats[j], 0, __case_result__);
}

static void _segmented_swiglu_unfused_shared_case(const int shared_rows, const int shared_format, const int k, int* const __case_result__)
{
	// Plain int8 rowwise routed experts never take the shared expert into their dispatch, so the
	// shared expert runs its own MFA kernels, which must match SWIGLU_FORWARD bit for bit. A clamp
	// of 3 cuts shared gates and ups, so the shared rows must also match an FP32 reference.
	const int rows = 6, segments = 6, experts = 8, n = 256, shared_n = 96;
	const size_t weight_count = (size_t)experts * n * k;
	const size_t shared_count = (size_t)shared_n * k;
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, k), 0);
	ccv_nnc_tensor_t* const hshared_a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, shared_rows, k), 0);
	ccv_nnc_tensor_t* const hgate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hup = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const hshared_gate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, shared_n, k), 0);
	ccv_nnc_tensor_t* const hshared_up = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, shared_n, k), 0);
	ccv_nnc_tensor_t* const hroute = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
	ccv_nnc_tensor_t* const hindices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const hcounts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	_segmented_swiglu_fill(ha->data.f32, k, 17, 101, 1.0f / 16);
	_segmented_swiglu_fill(hshared_a->data.f32, (size_t)shared_rows * k, 19, 97, 1.0f / 16);
	_segmented_swiglu_fill(hgate->data.f32, weight_count, 29, 113, 1.0f / 256);
	_segmented_swiglu_fill(hup->data.f32, weight_count, 37, 127, 1.0f / 256);
	_segmented_swiglu_fill(hshared_gate->data.f32, shared_count, 41, 109, 1.0f / 256);
	_segmented_swiglu_fill(hshared_up->data.f32, shared_count, 43, 103, 1.0f / 256);
	const int selected[] = { 7, 1, 5, 2, 6, 3 };
	const int rows_per_segment[] = { 1, 1, 1, 1, 1, 1 };
	memcpy(hindices->data.i32, selected, sizeof(selected));
	memcpy(hcounts->data.i32, rows_per_segment, sizeof(rows_per_segment));
	int i;
	for (i = 0; i < rows; i++)
		hroute->data.f32[i] = (float)(i + 1) / (rows + 1);
	const ccv_nnc_tensor_param_t q_params = ccv_nnc_tensor_8i_rowwise(hgate->info);
	const ccv_nnc_tensor_param_t shared_params = shared_format > 0 ? ccv_nnc_tensor_8i_rowwise_x(hshared_gate->info, shared_format) :
		shared_format == 0 ? ccv_nnc_tensor_8i_rowwise(hshared_gate->info) : hshared_gate->info;
	ccv_nnc_tensor_t* const hq[4] = {
		ccv_nnc_tensor_new(0, q_params, 0), ccv_nnc_tensor_new(0, q_params, 0),
		ccv_nnc_tensor_new(0, shared_params, 0), ccv_nnc_tensor_new(0, shared_params, 0),
	};
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise(hgate->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, weight_count, k, 0, 0, hq[0]->data.u8, ccv_nnc_tensor_data_size_without_padding(hq[0]->info)), ccv_nnc_tensor_data_size_without_padding(hq[0]->info), "weights should quantize to the declared size");
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise(hup->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, weight_count, k, 0, 0, hq[1]->data.u8, ccv_nnc_tensor_data_size_without_padding(hq[1]->info)), ccv_nnc_tensor_data_size_without_padding(hq[1]->info), "weights should quantize to the declared size");
	if (shared_format > 0)
	{
		for (i = 2; i < 4; i++)
		{
			ccv_nnc_tensor_t* const dense = i == 2 ? hshared_gate : hshared_up;
			const size_t size = ccv_nnc_tensor_data_size_without_padding(hq[i]->info);
			REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(dense->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, shared_count, k, shared_format, 0, 0, 0, 0, hq[i]->data.u8, size), size, "shared weights should quantize to the declared size");
			ccv_nnc_dequantize_8i_rowwise_x(hq[i]->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, size, k, shared_format, dense->data.f32, shared_count);
		}
	} else if (shared_format == 0) {
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise(hshared_gate->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, shared_count, k, 0, 0, hq[2]->data.u8, ccv_nnc_tensor_data_size_without_padding(hq[2]->info)), ccv_nnc_tensor_data_size_without_padding(hq[2]->info), "weights should quantize to the declared size");
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise(hshared_up->data.u8, CCV_32F, CCV_TENSOR_CPU_MEMORY, shared_count, k, 0, 0, hq[3]->data.u8, ccv_nnc_tensor_data_size_without_padding(hq[3]->info)), ccv_nnc_tensor_data_size_without_padding(hq[3]->info), "weights should quantize to the declared size");
	} else {
		memcpy(hq[2]->data.f32, hshared_gate->data.f32, sizeof(float) * shared_count);
		memcpy(hq[3]->data.f32, hshared_up->data.f32, sizeof(float) * shared_count);
	}
	ccv_nnc_tensor_t* q[4];
	for (i = 0; i < 4; i++)
	{
		ccv_nnc_tensor_param_t params = hq[i]->info;
		params.type = CCV_TENSOR_GPU_MEMORY | 000;
		q[i] = ccv_nnc_tensor_new(0, params, 0);
	}
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 1, k), 0);
	ccv_nnc_tensor_t* const shared_a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, shared_rows, k), 0);
	ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
	ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segments), 0);
	ccv_nnc_tensor_t* const outputs[4] = {
		ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, n), 0), ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, shared_rows, shared_n), 0),
		ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, rows, n), 0), ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, shared_rows, shared_n), 0),
	};
	ccv_nnc_tensor_t* const actual[4] = {
		ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0), ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, shared_rows, shared_n), 0),
		ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0), ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, shared_rows, shared_n), 0),
	};
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, hshared_a, hroute, hindices, hcounts, hq[0], hq[1], hq[2], hq[3]), TENSOR_LIST(a, shared_a, route, indices, counts, q[0], q[1], q[2], q[3]), 0);
	ccv_nnc_cmd_t command = CMD_SEGMENTED_SWIGLU_FORWARD(3);
	command.backend = CCV_NNC_BACKEND_MPS;
	ccv_nnc_cmd_t shared_command = CMD_SWIGLU_FORWARD(3);
	shared_command.backend = CCV_NNC_BACKEND_MPS;
	REQUIRE_EQ(ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, counts, q[0], q[1], route, shared_a, q[2], q[3]), TENSOR_LIST(outputs[0], outputs[1]), 0), CCV_NNC_EXEC_SUCCESS, "segmented SwiGLU with %d shared rows (format=%d) should execute", shared_rows, shared_format);
	REQUIRE_EQ(ccv_nnc_cmd_exec(command, ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, counts, q[0], q[1], route), TENSOR_LIST(outputs[2]), 0), CCV_NNC_EXEC_SUCCESS, "segmented SwiGLU should execute");
	REQUIRE_EQ(ccv_nnc_cmd_exec(shared_command, ccv_nnc_no_hint, 0, TENSOR_LIST(shared_a, q[2], q[3]), TENSOR_LIST(outputs[3]), 0), CCV_NNC_EXEC_SUCCESS, "shared SwiGLU should execute");
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, outputs, 4, actual, 4, 0);
	REQUIRE(memcmp(actual[0]->data.f32, actual[2]->data.f32, sizeof(float) * rows * n) == 0, "routed rows should match the routed command with %d shared rows (format=%d)", shared_rows, shared_format);
	REQUIRE(memcmp(actual[1]->data.f32, actual[3]->data.f32, sizeof(float) * shared_rows * shared_n) == 0, "shared rows should match SWIGLU_FORWARD with %d shared rows (format=%d)", shared_rows, shared_format);
	float largest = 0;
	for (i = 0; i < shared_rows * shared_n; i++)
		largest = ccv_max(largest, fabsf(actual[1]->data.f32[i]));
	REQUIRE(largest > 1e-3, "shared rows should not be zero with %d shared rows (format=%d)", shared_rows, shared_format);
	ccv_nnc_tensor_t* const hexpected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, shared_rows, shared_n), 0);
	ccv_nnc_cmd_exec(CMD_SWIGLU_FORWARD(3), ccv_nnc_no_hint, 0, TENSOR_LIST(hshared_a, hshared_gate, hshared_up), TENSOR_LIST(hexpected), 0);
	double max_rel = 0;
	for (i = 0; i < shared_rows * shared_n; i++)
		max_rel = ccv_max(max_rel, fabs((double)actual[1]->data.f32[i] - hexpected->data.f32[i]) / ccv_max(1.0, fabs((double)hexpected->data.f32[i])));
	// int8 weights (and int8 activations on the NA scaled path) stay within 0.08; without
	// the clamp the shared rows are 0.29 or more off.
	REQUIRE(max_rel < 0.15, "clamped shared rows should match the FP32 reference with %d shared rows (format=%d), max_rel=%g", shared_rows, shared_format, max_rel);
	ccv_nnc_tensor_free(hexpected);
	for (i = 0; i < 4; i++)
	{
		ccv_nnc_tensor_free(actual[i]);
		ccv_nnc_tensor_free(outputs[i]);
		ccv_nnc_tensor_free(q[i]);
		ccv_nnc_tensor_free(hq[i]);
	}
	ccv_nnc_tensor_free(counts);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(route);
	ccv_nnc_tensor_free(shared_a);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(hcounts);
	ccv_nnc_tensor_free(hindices);
	ccv_nnc_tensor_free(hroute);
	ccv_nnc_tensor_free(hshared_up);
	ccv_nnc_tensor_free(hshared_gate);
	ccv_nnc_tensor_free(hup);
	ccv_nnc_tensor_free(hgate);
	ccv_nnc_tensor_free(hshared_a);
	ccv_nnc_tensor_free(ha);
}

TEST_CASE("MPS segmented SwiGLU encodes an unfused shared expert as SWIGLU_FORWARD does")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS));
	// 0 denotes plain int8 rowwise weights and -1 denotes dense weights.
	_segmented_swiglu_unfused_shared_case(1, 0, 256, __case_result__);
	_segmented_swiglu_unfused_shared_case(5, 0, 256, __case_result__);
	_segmented_swiglu_unfused_shared_case(5, -1, 256, __case_result__);
	// K=248 can use the routed Q8 vector kernel, but the shared Q5_K group ends early.
	_segmented_swiglu_unfused_shared_case(1, CCV_NNC_QX_8I_ROWWISE_Q5_K, 248, __case_result__);
	_segmented_swiglu_unfused_shared_case(7, CCV_NNC_QX_8I_ROWWISE_Q5_K, 248, __case_result__);
	_segmented_swiglu_unfused_shared_case(1, CCV_NNC_QX_8I_ROWWISE_MXFP4 | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, 256, __case_result__);
}

TEST_CASE("segmented SwiGLU with a shared expert matches separate commands on CPU")
{
	// A clamp of 1 cuts 4 of the 10 shared gates and 6 of the 10 shared ups.
	const int rows = 3, segments = 2, experts = 3, n = 4, k = 8, shared_n = 5;
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, k), 0);
	ccv_nnc_tensor_t* const shared_a = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 2, k), 0);
	ccv_nnc_tensor_t* const gate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const up = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, experts, n, k), 0);
	ccv_nnc_tensor_t* const shared_gate = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, shared_n, k), 0);
	ccv_nnc_tensor_t* const shared_up = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, shared_n, k), 0);
	ccv_nnc_tensor_t* const route = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segments), 0);
	_segmented_swiglu_fill(a->data.f32, rows * k, 17, 31, 1.0f / 8);
	_segmented_swiglu_fill(shared_a->data.f32, 2 * k, 19, 29, 1.0f / 8);
	_segmented_swiglu_fill(gate->data.f32, experts * n * k, 29, 37, 1.0f / 16);
	_segmented_swiglu_fill(up->data.f32, experts * n * k, 31, 41, 1.0f / 16);
	_segmented_swiglu_fill(shared_gate->data.f32, shared_n * k, 37, 43, 1.0f / 16);
	_segmented_swiglu_fill(shared_up->data.f32, shared_n * k, 41, 47, 1.0f / 16);
	indices->data.i32[0] = 2;
	indices->data.i32[1] = 0;
	counts->data.i32[0] = 2;
	counts->data.i32[1] = 1;
	route->data.f32[0] = 0.25;
	route->data.f32[1] = 0.5;
	route->data.f32[2] = 0.75;
	ccv_nnc_tensor_t* const routed = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	ccv_nnc_tensor_t* const shared = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 2, shared_n), 0);
	ccv_nnc_tensor_t* const expected_routed = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, rows, n), 0);
	ccv_nnc_tensor_t* const expected_shared = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 2, shared_n), 0);
	ccv_nnc_tensor_param_t inputs[9] = {
		a->info, indices->info, counts->info, gate->info, up->info, route->info, shared_a->info, shared_gate->info, shared_up->info,
	};
	ccv_nnc_tensor_param_t output_params[2];
	ccv_nnc_hint_tensor_auto(CMD_SEGMENTED_SWIGLU_FORWARD(1), inputs, 9, ccv_nnc_no_hint, output_params, 2);
	REQUIRE_EQ(output_params[1].dim[0], 2, "the shared output should keep the shared activation rows");
	REQUIRE_EQ(output_params[1].dim[1], shared_n, "the shared output should take the shared gate width");
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_SEGMENTED_SWIGLU_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, counts, gate, up, route, shared_a, shared_gate, shared_up), TENSOR_LIST(routed, shared), 0), CCV_NNC_EXEC_SUCCESS, "segmented SwiGLU with a shared expert should execute");
	ccv_nnc_cmd_exec(CMD_SEGMENTED_SWIGLU_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(a, indices, counts, gate, up, route), TENSOR_LIST(expected_routed), 0);
	ccv_nnc_cmd_exec(CMD_SWIGLU_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(shared_a, shared_gate, shared_up), TENSOR_LIST(expected_shared), 0);
	REQUIRE_ARRAY_EQ(float, routed->data.f32, expected_routed->data.f32, rows * n, "routed rows should match the routed command");
	REQUIRE_ARRAY_EQ(float, shared->data.f32, expected_shared->data.f32, 2 * shared_n, "shared rows should match the shared command");
	ccv_nnc_tensor_free(expected_shared);
	ccv_nnc_tensor_free(expected_routed);
	ccv_nnc_tensor_free(shared);
	ccv_nnc_tensor_free(routed);
	ccv_nnc_tensor_free(counts);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(route);
	ccv_nnc_tensor_free(shared_up);
	ccv_nnc_tensor_free(shared_gate);
	ccv_nnc_tensor_free(up);
	ccv_nnc_tensor_free(gate);
	ccv_nnc_tensor_free(shared_a);
	ccv_nnc_tensor_free(a);
}

#include "case_main.h"
