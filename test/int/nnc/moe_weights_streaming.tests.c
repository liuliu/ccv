#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_trellis_builtin_table.inc>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

TEST_SETUP()
{
	ccv_nnc_init();
}

TEST_TEARDOWN() {}

static void _moe_weights_streaming_fill_half(ccv_float16_t* const data, const size_t count, const int seed)
{
	float* const values = (float*)ccmalloc(sizeof(float) * count);
	size_t i;
	for (i = 0; i < count; i++)
		values[i] = (float)((int)((i * (size_t)(seed * 2 + 1) + seed * 11) % 127) - 63) / 512;
	ccv_float_to_half_precision(values, (uint16_t*)data, count);
	ccfree(values);
}

static int _moe_weights_streaming_write_file(const ccv_nnc_tensor_t* const tensor, char path[64])
{
	const int fd = mkstemp(path);
	if (fd < 0)
		return 0;
	const size_t data_size = ccv_nnc_tensor_data_size_without_padding(tensor->info);
	size_t written = 0;
	while (written < data_size)
	{
		const ssize_t result = write(fd, tensor->data.u8 + written, data_size - written);
		if (result <= 0)
		{
			close(fd);
			return 0;
		}
		written += (size_t)result;
	}
	const size_t mapped_size = ccv_nnc_tensor_data_size((ccv_nnc_tensor_param_t){
		.type = CCV_TENSOR_GPU_MEMORY | 000,
		.format = tensor->info.format,
		.datatype = tensor->info.datatype,
		.reserved = tensor->info.reserved,
		.dim = {
			tensor->info.dim[0], tensor->info.dim[1], tensor->info.dim[2],
		},
	});
	const int success = ftruncate(fd, (off_t)mapped_size) == 0;
	close(fd);
	return success;
}

// How a case's output indices should come back: compacted staging positions, logical expert IDs
// from a full load, or resident slots.
enum { STAGED_INDICES, FULL_INDICES, RESIDENT_INDICES };

static int _moe_weights_streaming_run_case(
	ccv_nnc_tensor_t* const gate_source, ccv_nnc_tensor_t* const up_source,
	ccv_nnc_tensor_t* const down_source, ccv_nnc_tensor_t* const gate_reference,
	ccv_nnc_tensor_t* const up_reference, ccv_nnc_tensor_t* const down_reference,
	const int* const selected, const int* const segment_counts, const int segment_count,
	const int row_count, const int case_seed, const int resident_slots,
	const int expected_indices, const int with_shared, double* const max_difference)
{
	const int n = gate_source->info.dim[1];
	const int k = gate_source->info.dim[2];
	int status = CCV_NNC_EXEC_SUCCESS;
	ccv_nnc_tensor_t* const host_activation = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, row_count, k), 0);
	ccv_nnc_tensor_t* const host_indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segment_count), 0);
	ccv_nnc_tensor_t* const host_counts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, segment_count), 0);
	ccv_nnc_tensor_t* const host_route_weights = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, row_count), 0);
	ccv_nnc_tensor_t* const activation = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, row_count, k), 0);
	ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segment_count), 0);
	ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, segment_count), 0);
	ccv_nnc_tensor_t* const route_weights = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, row_count), 0);
	ccv_nnc_tensor_t* const reference_hidden = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, row_count, n), 0);
	ccv_nnc_tensor_t* const reference_output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, row_count, k), 0);
	ccv_nnc_tensor_t* const streamed_hidden = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, row_count, n), 0);
	ccv_nnc_tensor_t* const streamed_output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, row_count, k), 0);
	ccv_nnc_tensor_t* const host_reference = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, row_count, k), 0);
	ccv_nnc_tensor_t* const host_streamed = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, row_count, k), 0);
	_moe_weights_streaming_fill_half(host_activation->data.f16, (size_t)row_count * k, case_seed);
	memcpy(host_indices->data.i32, selected, sizeof(int) * segment_count);
	memcpy(host_counts->data.i32, segment_counts, sizeof(int) * segment_count);
	float* const route_values = (float*)ccmalloc(sizeof(float) * row_count);
	int i;
	for (i = 0; i < row_count; i++)
		route_values[i] = (float)(i + 1) / (row_count + 1);
	ccv_float_to_half_precision(route_values, (uint16_t*)host_route_weights->data.f16, row_count);
	ccfree(route_values);
	// With a shared expert, the streamed commands also evaluate one on the same activation, encoded
	// ahead of the routed experts' readiness wait. It must match SWIGLU_FORWARD and GEMM_FORWARD exactly.
	ccv_nnc_tensor_t* shared_weights[3] = {};
	ccv_nnc_tensor_t* const reference_shared = with_shared ? ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, row_count, n), 0) : 0;
	ccv_nnc_tensor_t* const streamed_shared = with_shared ? ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, row_count, n), 0) : 0;
	ccv_nnc_tensor_t* const host_shared = with_shared ? ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 2, row_count, n), 0) : 0;
	ccv_nnc_tensor_t* const reference_shared_down = with_shared ? ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, row_count, k), 0) : 0;
	ccv_nnc_tensor_t* const streamed_shared_down = with_shared ? ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, row_count, k), 0) : 0;
	ccv_nnc_tensor_t* const host_shared_down = with_shared ? ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 2, row_count, k), 0) : 0;
	if (with_shared)
	{
		ccv_nnc_tensor_t* const host_shared_weights = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, n, k), 0);
		for (i = 0; i < 3; i++)
		{
			// Gate and up are n rows of k, down is k rows of n.
			const ccv_nnc_tensor_param_t shared_params = ccv_nnc_tensor_8i_rowwise(i < 2 ? CPU_TENSOR_NHWC(16F, n, k) : CPU_TENSOR_NHWC(16F, k, n));
			ccv_nnc_tensor_t* const host_quantized = ccv_nnc_tensor_new(0, shared_params, 0);
			ccv_nnc_tensor_param_t gpu_shared_params = shared_params;
			gpu_shared_params.type = CCV_TENSOR_GPU_MEMORY | 000;
			_moe_weights_streaming_fill_half(host_shared_weights->data.f16, (size_t)n * k, case_seed + 41 + i);
			if (ccv_nnc_quantize_8i_rowwise(host_shared_weights->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, (size_t)n * k, i < 2 ? k : n, 0, 0,
				host_quantized->data.u8, ccv_nnc_tensor_data_size_without_padding(shared_params)) != ccv_nnc_tensor_data_size_without_padding(shared_params))
				status = CCV_NNC_EXEC_INVALID;
			shared_weights[i] = ccv_nnc_tensor_new(0, gpu_shared_params, 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(host_quantized), TENSOR_LIST(shared_weights[i]), 0);
			ccv_nnc_tensor_free(host_quantized);
		}
		ccv_nnc_tensor_free(host_shared_weights);
	}
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	status = ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
		TENSOR_LIST(host_activation, host_indices, host_counts, host_route_weights),
		TENSOR_LIST(activation, indices, counts, route_weights), stream);
	ccv_nnc_cmd_t swiglu = CMD_SEGMENTED_SWIGLU_FORWARD(10);
	swiglu.backend = CCV_NNC_BACKEND_MPS;
	ccv_nnc_cmd_t gemm = CMD_SEGMENTED_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2));
	gemm.backend = CCV_NNC_BACKEND_MPS;
	if (status == CCV_NNC_EXEC_SUCCESS)
		status = ccv_nnc_cmd_exec(swiglu, ccv_nnc_no_hint, 0,
			TENSOR_LIST(activation, indices, counts, gate_reference, up_reference, route_weights),
			TENSOR_LIST(reference_hidden), stream);
	if (status == CCV_NNC_EXEC_SUCCESS)
		status = ccv_nnc_cmd_exec(gemm, ccv_nnc_no_hint, 0,
			TENSOR_LIST(reference_hidden, indices, counts, down_reference),
			TENSOR_LIST(reference_output), stream);
	if (status == CCV_NNC_EXEC_SUCCESS && with_shared)
	{
		ccv_nnc_cmd_t shared_swiglu = CMD_SWIGLU_FORWARD(10);
		shared_swiglu.backend = CCV_NNC_BACKEND_MPS;
		status = ccv_nnc_cmd_exec(shared_swiglu, ccv_nnc_no_hint, 0,
			TENSOR_LIST(activation, shared_weights[0], shared_weights[1]), TENSOR_LIST(reference_shared), stream);
		ccv_nnc_cmd_t shared_down = CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1));
		shared_down.backend = CCV_NNC_BACKEND_MPS;
		if (status == CCV_NNC_EXEC_SUCCESS)
			status = ccv_nnc_cmd_exec(shared_down, ccv_nnc_no_hint, 0,
				TENSOR_LIST(reference_shared, shared_weights[2]), TENSOR_LIST(reference_shared_down), stream);
	}
	ccv_nnc_cmd_t streaming = CMD_MOE_WEIGHTS_STREAMING_FORWARD(resident_slots, 1);
	streaming.backend = CCV_NNC_BACKEND_MPS;
	ccv_nnc_tensor_param_t streamed_params[6] = {};
	ccv_nnc_hint_tensor_auto(streaming,
		TENSOR_PARAM_LIST(indices->info, counts->info, route_weights->info,
			gate_source->info, up_source->info, down_source->info),
		ccv_nnc_no_hint, streamed_params, 6);
	ccv_nnc_tensor_t* streamed[6];
	for (i = 0; i < 6; i++)
	{
		// Model graphs infer this handle before the checkpoint decoder replaces a
		// dense parameter with its quantized file-backed source.
		if (i >= 3)
			streamed_params[i].reserved = 0;
		streamed[i] = ccv_nnc_tensor_new(0, streamed_params[i], 0);
	}
	for (i = 3; i < 6 && status == CCV_NNC_EXEC_SUCCESS; i++)
		if ((streamed_params[i].datatype & 0xf00) != CCV_NNC_QX_EPHERMAL_STAGING ||
			ccv_nnc_tensor_data_size_without_padding(streamed_params[i]) != 1)
			status = CCV_NNC_EXEC_INVALID;
	if (status == CCV_NNC_EXEC_SUCCESS)
		status = ccv_nnc_cmd_exec(streaming, ccv_nnc_no_hint, 0,
			TENSOR_LIST(indices, counts, route_weights, gate_source, up_source, down_source),
			TENSOR_LIST(streamed[0], streamed[1], streamed[2], streamed[3], streamed[4], streamed[5]), stream);
	if (status == CCV_NNC_EXEC_SUCCESS)
		status = with_shared ?
			ccv_nnc_cmd_exec(swiglu, ccv_nnc_no_hint, 0,
				TENSOR_LIST(activation, streamed[0], streamed[1], streamed[3], streamed[4], streamed[2], activation, shared_weights[0], shared_weights[1]),
				TENSOR_LIST(streamed_hidden, streamed_shared), stream) :
			ccv_nnc_cmd_exec(swiglu, ccv_nnc_no_hint, 0,
				TENSOR_LIST(activation, streamed[0], streamed[1], streamed[3], streamed[4], streamed[2]),
				TENSOR_LIST(streamed_hidden), stream);
	if (status == CCV_NNC_EXEC_SUCCESS)
		status = with_shared ?
			ccv_nnc_cmd_exec(gemm, ccv_nnc_no_hint, 0,
				TENSOR_LIST(streamed_hidden, streamed[0], streamed[1], streamed[5], 0, streamed_shared, shared_weights[2]),
				TENSOR_LIST(streamed_output, streamed_shared_down), stream) :
			ccv_nnc_cmd_exec(gemm, ccv_nnc_no_hint, 0,
				TENSOR_LIST(streamed_hidden, streamed[0], streamed[1], streamed[5]),
				TENSOR_LIST(streamed_output), stream);
	if (status == CCV_NNC_EXEC_SUCCESS)
		status = ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
			TENSOR_LIST(reference_output, streamed_output, streamed[0]),
			TENSOR_LIST(host_reference, host_streamed, host_indices), stream);
	if (status == CCV_NNC_EXEC_SUCCESS && with_shared)
	{
		ccv_nnc_tensor_t reference_view = ccv_nnc_tensor(host_shared->data.f16, CPU_TENSOR_NHWC(16F, row_count, n), 0);
		ccv_nnc_tensor_t streamed_view = ccv_nnc_tensor(host_shared->data.f16 + (size_t)row_count * n, CPU_TENSOR_NHWC(16F, row_count, n), 0);
		status = ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
			TENSOR_LIST(reference_shared, streamed_shared), TENSOR_LIST(&reference_view, &streamed_view), stream);
		ccv_nnc_tensor_t reference_down_view = ccv_nnc_tensor(host_shared_down->data.f16, CPU_TENSOR_NHWC(16F, row_count, k), 0);
		ccv_nnc_tensor_t streamed_down_view = ccv_nnc_tensor(host_shared_down->data.f16 + (size_t)row_count * k, CPU_TENSOR_NHWC(16F, row_count, k), 0);
		if (status == CCV_NNC_EXEC_SUCCESS)
			status = ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
				TENSOR_LIST(reference_shared_down, streamed_shared_down), TENSOR_LIST(&reference_down_view, &streamed_down_view), stream);
	}
	ccv_nnc_stream_context_wait(stream);
	if (status == CCV_NNC_EXEC_SUCCESS && with_shared &&
		(memcmp(host_shared->data.f16, host_shared->data.f16 + (size_t)row_count * n, sizeof(ccv_float16_t) * row_count * n) != 0 ||
		 memcmp(host_shared_down->data.f16, host_shared_down->data.f16 + (size_t)row_count * k, sizeof(ccv_float16_t) * row_count * k) != 0))
		status = CCV_NNC_EXEC_INVALID;
	if (status == CCV_NNC_EXEC_SUCCESS && row_count > 1)
	{
		// Full load keeps logical expert IDs; selective staging compacts them.
		if (expected_indices == FULL_INDICES ? memcmp(host_indices->data.i32, selected, sizeof(int) * segment_count) != 0 :
			expected_indices == STAGED_INDICES && host_indices->data.i32[0] != 0)
			status = CCV_NNC_EXEC_INVALID;
		// Resident calls rewrite each used expert to a distinct slot of the pool.
		for (i = 0; expected_indices == RESIDENT_INDICES && i < segment_count; i++)
		{
			if (!segment_counts[i])
				continue;
			if (host_indices->data.i32[i] < 0 || host_indices->data.i32[i] >= resident_slots)
				status = CCV_NNC_EXEC_INVALID;
			for (int j = 0; j < i; j++)
				if (segment_counts[j] && host_indices->data.i32[j] == host_indices->data.i32[i])
					status = CCV_NNC_EXEC_INVALID;
		}
	}
	if (status == CCV_NNC_EXEC_SUCCESS)
	{
		float* const reference_values = (float*)ccmalloc(sizeof(float) * row_count * k);
		float* const streamed_values = (float*)ccmalloc(sizeof(float) * row_count * k);
		ccv_half_precision_to_float((const uint16_t*)host_reference->data.f16, reference_values, row_count * k);
		ccv_half_precision_to_float((const uint16_t*)host_streamed->data.f16, streamed_values, row_count * k);
		*max_difference = 0;
		for (i = 0; i < row_count * k; i++)
			if (!isfinite(reference_values[i]) || !isfinite(streamed_values[i]))
				*max_difference = INFINITY;
			else
				*max_difference = ccv_max(*max_difference, fabs((double)reference_values[i] - streamed_values[i]));
		ccfree(streamed_values);
		ccfree(reference_values);
	}
	for (i = 0; i < 6; i++)
		ccv_nnc_tensor_free(streamed[i]);
	ccv_nnc_stream_context_free(stream);
	if (with_shared)
	{
		ccv_nnc_tensor_free(shared_weights[0]);
		ccv_nnc_tensor_free(shared_weights[1]);
		ccv_nnc_tensor_free(shared_weights[2]);
		ccv_nnc_tensor_free(reference_shared);
		ccv_nnc_tensor_free(streamed_shared);
		ccv_nnc_tensor_free(host_shared);
		ccv_nnc_tensor_free(reference_shared_down);
		ccv_nnc_tensor_free(streamed_shared_down);
		ccv_nnc_tensor_free(host_shared_down);
	}
	ccv_nnc_tensor_free(host_streamed);
	ccv_nnc_tensor_free(host_reference);
	ccv_nnc_tensor_free(streamed_output);
	ccv_nnc_tensor_free(streamed_hidden);
	ccv_nnc_tensor_free(reference_output);
	ccv_nnc_tensor_free(reference_hidden);
	ccv_nnc_tensor_free(route_weights);
	ccv_nnc_tensor_free(counts);
	ccv_nnc_tensor_free(indices);
	ccv_nnc_tensor_free(activation);
	ccv_nnc_tensor_free(host_route_weights);
	ccv_nnc_tensor_free(host_counts);
	ccv_nnc_tensor_free(host_indices);
	ccv_nnc_tensor_free(host_activation);
	return status;
}

TEST_CASE("MoE weights streaming infers lightweight shape-compatible handles")
{
	const ccv_nnc_tensor_param_t indices = GPU_TENSOR_NHWC(000, 32S, 4);
	const ccv_nnc_tensor_param_t counts = GPU_TENSOR_NHWC(000, 32S, 4);
	const ccv_nnc_tensor_param_t route_weights = GPU_TENSOR_NHWC(000, 16F, 1);
	const ccv_nnc_tensor_param_t gate = ccv_nnc_tensor_8i_rowwise(GPU_TENSOR_NHWC(000, 16F, 4, 256, 256));
	const ccv_nnc_tensor_param_t up = gate;
	const ccv_nnc_tensor_param_t down = gate;
	ccv_nnc_tensor_param_t outputs[6] = {};
	ccv_nnc_hint_tensor_auto(CMD_MOE_WEIGHTS_STREAMING_FORWARD(2, 1),
		TENSOR_PARAM_LIST(indices, counts, route_weights, gate, up, down),
		ccv_nnc_no_hint, outputs, 6);
	REQUIRE(memcmp(&outputs[0], &indices, sizeof(indices)) == 0,
		"streaming should preserve the indices metadata");
	REQUIRE(memcmp(&outputs[1], &counts, sizeof(counts)) == 0,
		"streaming should preserve the counts metadata");
	REQUIRE(memcmp(&outputs[2], &route_weights, sizeof(route_weights)) == 0,
		"streaming should preserve the route-weight metadata");
	int i;
	const ccv_nnc_tensor_param_t weights[] = { gate, up, down };
	for (i = 0; i < 3; i++)
	{
		REQUIRE_EQ(outputs[i + 3].datatype & 0xf00, CCV_NNC_QX_EPHERMAL_STAGING,
			"streaming handles should carry the ephemeral-staging subtype");
		REQUIRE_EQ(outputs[i + 3].datatype & 0xff, weights[i].datatype & 0xff,
			"streaming handles should preserve the source base datatype");
		REQUIRE(memcmp(outputs[i + 3].dim, weights[i].dim, sizeof(weights[i].dim)) == 0,
			"streaming handles should preserve the source logical shape");
		REQUIRE_EQ(ccv_nnc_tensor_data_size_without_padding(outputs[i + 3]), 1,
			"an ephemeral staging handle should occupy one physical byte before padding");
	}
}

TEST_CASE("MPS MoE weights streaming covers resident decode, eviction, and prefill")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_MOE_WEIGHTS_STREAMING_FORWARD, CCV_NNC_BACKEND_MPS));
	// Use a different expert count from DS4 to check the resident ratio, not 64 slots.
	const int experts = 128;
	const int n = 256;
	const int k = 512;
	const size_t weight_count = (size_t)experts * n * k;
	ccv_nnc_tensor_t* host_weights[3];
	ccv_nnc_tensor_t* quantized_weights[3];
	ccv_nnc_tensor_t* reference_weights[3];
	ccv_nnc_tensor_t* streamed_weights[3];
	char paths[3][64] = {
		"/tmp/ccv-moe-gate-XXXXXX",
		"/tmp/ccv-moe-up-XXXXXX",
		"/tmp/ccv-moe-down-XXXXXX",
	};
	const int formats[3] = {
		CCV_NNC_QX_8I_ROWWISE_IQ2_XS,
		CCV_NNC_QX_8I_ROWWISE_IQ2_XS,
		CCV_NNC_QX_8I_ROWWISE_Q2_K,
	};
	int i;
	for (i = 0; i < 3; i++)
	{
		const ccv_nnc_tensor_param_t host_params = i < 2 ?
			CPU_TENSOR_NHWC(16F, experts, n, k) : CPU_TENSOR_NHWC(16F, experts, k, n);
		host_weights[i] = ccv_nnc_tensor_new(0, host_params, 0);
		_moe_weights_streaming_fill_half(host_weights[i]->data.f16, weight_count, 17 + i * 7);
		const int format = formats[i];
		const ccv_nnc_tensor_param_t quantized_params = ccv_nnc_tensor_8i_rowwise_x(host_weights[i]->info, format);
		quantized_weights[i] = ccv_nnc_tensor_new(0, quantized_params, 0);
		const size_t quantized_size = ccv_nnc_quantize_8i_rowwise_x(
			host_weights[i]->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY,
			weight_count, host_weights[i]->info.dim[2], format, 0, 0, 0, 0, quantized_weights[i]->data.u8,
			ccv_nnc_tensor_data_size_without_padding(quantized_params));
		REQUIRE_EQ(quantized_size, ccv_nnc_tensor_data_size_without_padding(quantized_params),
			"each source projection should quantize to its declared size");
		REQUIRE(_moe_weights_streaming_write_file(quantized_weights[i], paths[i]),
			"each source projection should be written to a page-sized temporary file");
		ccv_nnc_tensor_param_t gpu_params = quantized_params;
		gpu_params.type = CCV_TENSOR_GPU_MEMORY | 000;
		reference_weights[i] = ccv_nnc_tensor_new(0, gpu_params, 0);
		streamed_weights[i] = ccv_nnc_tensor_new_from_file(
			gpu_params, paths[i], 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
	}
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
		TENSOR_LIST(quantized_weights[0], quantized_weights[1], quantized_weights[2]),
		TENSOR_LIST(reference_weights[0], reference_weights[1], reference_weights[2]), 0);
	ccv_nnc_tensor_t* const disabled_indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 4), 0);
	ccv_nnc_tensor_t* const disabled_counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 4), 0);
	ccv_nnc_tensor_t* const disabled_route_weights = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 1), 0);
	ccv_nnc_cmd_t disabled_command = CMD_MOE_WEIGHTS_STREAMING_FORWARD(2, 1);
	disabled_command.backend = CCV_NNC_BACKEND_MPS;
	ccv_nnc_tensor_param_t disabled_output_params[6] = {};
	ccv_nnc_hint_tensor_auto(disabled_command,
		TENSOR_PARAM_LIST(disabled_indices->info, disabled_counts->info, disabled_route_weights->info,
			reference_weights[0]->info, reference_weights[1]->info, reference_weights[2]->info),
		ccv_nnc_no_hint, disabled_output_params, 6);
	ccv_nnc_tensor_t* disabled_outputs[6];
	for (i = 0; i < 6; i++)
		disabled_outputs[i] = ccv_nnc_tensor_new(0, disabled_output_params[i], 0);
	const uint64_t old_flags = ccv_nnc_flags();
	ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA);
	const int disabled_status = ccv_nnc_cmd_exec(disabled_command, ccv_nnc_no_hint, 0,
		TENSOR_LIST(disabled_indices, disabled_counts, disabled_route_weights,
			reference_weights[0], reference_weights[1], reference_weights[2]),
		TENSOR_LIST(disabled_outputs[0], disabled_outputs[1], disabled_outputs[2],
			disabled_outputs[3], disabled_outputs[4], disabled_outputs[5]), 0);
	if (!(old_flags & CCV_NNC_DISABLE_MFA))
		ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA);
	REQUIRE_EQ(disabled_status, CCV_NNC_EXEC_INVALID,
		"MoE weights streaming should fail when MFA is disabled");
	for (i = 0; i < 6; i++)
		ccv_nnc_tensor_free(disabled_outputs[i]);
	ccv_nnc_tensor_free(disabled_route_weights);
	ccv_nnc_tensor_free(disabled_counts);
	ccv_nnc_tensor_free(disabled_indices);
	const int decode_indices[] = { 0, 1, 2, 3 };
	const int decode_experts[] = { 0, 1, 0, 2, 1 };
	double max_difference = 0;
	const int cold_indices[] = { 3, 0, 2, 1 };
	const int cold_counts[] = { 1024, 0, 1024, 1024 };
	for (int repeat = 0; repeat < 2; repeat++)
	{
		REQUIRE_EQ(_moe_weights_streaming_run_case(
			streamed_weights[0], streamed_weights[1], streamed_weights[2],
			reference_weights[0], reference_weights[1], reference_weights[2],
			cold_indices, cold_counts, 4, 3072, 23 + repeat, 2, 1, repeat, &max_difference), CCV_NNC_EXEC_SUCCESS,
			"full prefill should work before the GPU slot map is initialized");
		REQUIRE(max_difference < 1e-3, "cold full prefill should preserve original expert IDs and scales");
	}
	for (i = 0; i < 5; i++)
	{
		int decode_counts[] = { 0, 0, 0, 0 };
		decode_counts[decode_experts[i]] = 1;
		REQUIRE_EQ(_moe_weights_streaming_run_case(
			streamed_weights[0], streamed_weights[1], streamed_weights[2],
			reference_weights[0], reference_weights[1], reference_weights[2],
			decode_indices, decode_counts, 4, 1, 31 + i, 2, 0, i % 2, &max_difference),
			CCV_NNC_EXEC_SUCCESS,
			"decode should execute across cold misses, a resident hit, and eviction");
		REQUIRE(max_difference < 1e-3,
			"streamed decode should match the same rowwise weights without streaming (max difference %.8g)",
			max_difference);
	}
	const int prefill_indices[] = { 1, 3, 0, 2 };
	const int prefill_lengths[] = { 4, 3072, 4, 4096 };
	for (int step = 0; step < 4; step++)
	{
		const int m = prefill_lengths[step];
		const int prefill_counts[] = { m / 2, m - m / 2, 0, 0 };
		REQUIRE_EQ(_moe_weights_streaming_run_case(
			streamed_weights[0], streamed_weights[1], streamed_weights[2],
			reference_weights[0], reference_weights[1], reference_weights[2],
			prefill_indices, prefill_counts, 4, m, 47 + step, 2, step % 2, 1, &max_difference),
			CCV_NNC_EXEC_SUCCESS,
			"prefill should switch between selective staging and full loading");
		REQUIRE(max_difference < 1e-3,
			"partially resident prefill should match the same rowwise weights without streaming (max difference %.8g)",
			max_difference);
		const int resident_counts[] = { 0, 1, 0, 0 };
		REQUIRE_EQ(_moe_weights_streaming_run_case(
			streamed_weights[0], streamed_weights[1], streamed_weights[2],
			reference_weights[0], reference_weights[1], reference_weights[2],
			decode_indices, resident_counts, 4, 1, 55 + step, 2, 0, 0, &max_difference), CCV_NNC_EXEC_SUCCESS,
			"decode should retain resident weights after switching prefill paths");
		REQUIRE(max_difference < 1e-3, "post-prefill resident decode should match reference");
	}
	const int boundary_lengths[] = { 3071, 3072, 3073 };
	for (int boundary = 0; boundary < 3; boundary++)
	{
		const int m = boundary_lengths[boundary];
		const int boundary_counts[] = { m / 2, m - m / 2, 0, 0 };
		REQUIRE_EQ(_moe_weights_streaming_run_case(
			streamed_weights[0], streamed_weights[1], streamed_weights[2],
			reference_weights[0], reference_weights[1], reference_weights[2],
			prefill_indices, boundary_counts, 4, m, 71 + boundary, 2, boundary > 0, 0, &max_difference), CCV_NNC_EXEC_SUCCESS,
			"the default policy should switch metadata layout at the M threshold");
		REQUIRE(max_difference < 1e-3, "adaptive prefill boundary should match reference");
		const int resident_counts[] = { 0, 1, 0, 0 };
		REQUIRE_EQ(_moe_weights_streaming_run_case(
			streamed_weights[0], streamed_weights[1], streamed_weights[2],
			reference_weights[0], reference_weights[1], reference_weights[2],
			decode_indices, resident_counts, 4, 1, 77 + boundary, 2, 0, 0, &max_difference), CCV_NNC_EXEC_SUCCESS,
			"default decode should retain the resident cache across adaptive prefill");
		REQUIRE(max_difference < 1e-3, "post-adaptive decode should match reference");
	}
	// Up to six rows that fit the pool decode through resident slots: cold misses, hits, and
	// evictions that spare the call's own experts. Seven rows stage even though they fit.
	const int verify_indices[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
	const int verify_counts[][10] = {
		{ 1, 1, 1, 1, 1, 1, 0, 0, 0, 0 },
		{ 0, 0, 0, 0, 1, 1, 1, 1, 1, 1 },
		{ 2, 0, 3, 0, 0, 0, 0, 0, 0, 1 },
		{ 0, 1, 0, 1, 0, 0, 2, 0, 0, 0 },
		{ 1, 1, 1, 1, 1, 1, 1, 0, 0, 0 },
	};
	const int verify_rows[] = { 6, 6, 6, 4, 7 };
	for (i = 0; i < 5; i++)
	{
		REQUIRE_EQ(_moe_weights_streaming_run_case(
			streamed_weights[0], streamed_weights[1], streamed_weights[2],
			reference_weights[0], reference_weights[1], reference_weights[2],
			verify_indices, verify_counts[i], 10, verify_rows[i], 121 + i, 8,
			i < 4 ? RESIDENT_INDICES : STAGED_INDICES, i % 2, &max_difference), CCV_NNC_EXEC_SUCCESS,
			"a short multi-row call should decode through the resident pool");
		REQUIRE(max_difference < 1e-3,
			"resident multi-row decode should match the same rowwise weights without streaming (max difference %.8g)",
			max_difference);
	}
	// Six tokens whose routed pairs outnumber the slots stage: the resident pool could not give
	// every pair a slot of its own.
	REQUIRE_EQ(_moe_weights_streaming_run_case(
		streamed_weights[0], streamed_weights[1], streamed_weights[2],
		reference_weights[0], reference_weights[1], reference_weights[2],
		verify_indices, verify_counts[0], 10, 6, 126, 4, STAGED_INDICES, 0, &max_difference), CCV_NNC_EXEC_SUCCESS,
		"a short call with more routed pairs than resident slots should stage");
	REQUIRE(max_difference < 1e-3,
		"staged short call should match the same rowwise weights without streaming (max difference %.8g)",
		max_difference);
	// Each capacity change creates fresh state on the same source weights.
	// Check cold and warm dispatch at the 25% resident cutoff, with both high
	// expert IDs and a zero-count entry.
	const int slot_boundaries[] = { experts / 4 - 1, experts / 4, experts / 4 + 1 };
	const int high_indices[] = { experts - 1, experts / 2, 1, 0 };
	const int high_decode_counts[] = { 1, 0, 0, 0 };
	for (int boundary = 0; boundary < 3; boundary++)
	{
		const int slots = slot_boundaries[boundary];
		const int cold_counts[] = { 1024, 2048, 0, 0 };
		for (int cold = 0; cold < 2; cold++)
		{
			REQUIRE_EQ(_moe_weights_streaming_run_case(
				streamed_weights[0], streamed_weights[1], streamed_weights[2],
				reference_weights[0], reference_weights[1], reference_weights[2],
				high_indices, cold_counts, 4, 3072, 91 + cold, slots, boundary < 2, 0, &max_difference), CCV_NNC_EXEC_SUCCESS,
				"repeated cold prefill should use the configured resident-capacity cutoff");
			REQUIRE(max_difference < 1e-3, "cold combo prefill should match reference");
		}
		const int warm_lengths[] = { 3071, 3072, 3584, 4095, 4096, 4097 };
		for (int step = 0; step < 6; step++)
		{
			REQUIRE_EQ(_moe_weights_streaming_run_case(
				streamed_weights[0], streamed_weights[1], streamed_weights[2],
				reference_weights[0], reference_weights[1], reference_weights[2],
				high_indices, high_decode_counts, 4, 1, 95 + step, slots, 0, 0, &max_difference), CCV_NNC_EXEC_SUCCESS,
				"resident decode should survive a combo prefill transition");
			REQUIRE(max_difference < 1e-3, "combo decode should match reference");
			const int m = warm_lengths[step];
			const int counts[] = { 1024, m - 1024, 0, 0 };
			REQUIRE_EQ(_moe_weights_streaming_run_case(
				streamed_weights[0], streamed_weights[1], streamed_weights[2],
				reference_weights[0], reference_weights[1], reference_weights[2],
				high_indices, counts, 4, m, 101 + step, slots, step >= 4 || (step > 0 && boundary < 2), 0, &max_difference), CCV_NNC_EXEC_SUCCESS,
				"warm prefill should honor both slot and M boundaries");
			REQUIRE(max_difference < 1e-3, "warm combo prefill should match reference");
		}
	}
	// A source can be shared by gate and up; neither alias may retain the owner.
	REQUIRE_EQ(_moe_weights_streaming_run_case(
		streamed_weights[0], streamed_weights[0], streamed_weights[2],
		reference_weights[0], reference_weights[0], reference_weights[2],
		high_indices, high_decode_counts, 4, 1, 113, experts / 2, 0, 0, &max_difference), CCV_NNC_EXEC_SUCCESS,
		"streaming should support shared gate and up sources");
	REQUIRE(max_difference < 1e-3, "shared-source decode should match reference");
	for (i = 0; i < 3; i++)
	{
		ccv_nnc_tensor_free(streamed_weights[i]);
		ccv_nnc_tensor_free(reference_weights[i]);
		ccv_nnc_tensor_free(quantized_weights[i]);
		ccv_nnc_tensor_free(host_weights[i]);
		// Streaming state owns file descriptors as well as the resident Metal buffers.
		// After its source tensors and output handles are gone, neither may stay alive.
		struct stat source_stat;
		REQUIRE_EQ(stat(paths[i], &source_stat), 0, "the source file should still exist before cleanup");
		int retained_source_fds = 0;
		for (int fd = 0; fd < getdtablesize(); fd++)
		{
			struct stat fd_stat;
			if (fstat(fd, &fd_stat) == 0 && fd_stat.st_dev == source_stat.st_dev && fd_stat.st_ino == source_stat.st_ino)
				++retained_source_fds;
		}
		REQUIRE_EQ(retained_source_fds, 0, "unloading source weights must release the streaming state and its file descriptors");
		unlink(paths[i]);
	}
}

TEST_CASE("MPS MoE weights streaming waits at the weights streaming watermark for the prompt chunks ahead")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_MOE_WEIGHTS_STREAMING_FORWARD, CCV_NNC_BACKEND_MPS));
	const int experts = 16;
	const int n = 256;
	const int k = 512;
	const size_t weight_count = (size_t)experts * n * k;
	ccv_nnc_tensor_t* reference_weights[3];
	ccv_nnc_tensor_t* streamed_weights[3];
	char paths[3][64] = {
		"/tmp/ccv-moe-gate-XXXXXX",
		"/tmp/ccv-moe-up-XXXXXX",
		"/tmp/ccv-moe-down-XXXXXX",
	};
	const int formats[3] = {
		CCV_NNC_QX_8I_ROWWISE_IQ2_XS,
		CCV_NNC_QX_8I_ROWWISE_IQ2_XS,
		CCV_NNC_QX_8I_ROWWISE_Q2_K,
	};
	int i, j;
	for (i = 0; i < 3; i++)
	{
		ccv_nnc_tensor_t* const host_weights = ccv_nnc_tensor_new(0, i < 2 ?
			CPU_TENSOR_NHWC(16F, experts, n, k) : CPU_TENSOR_NHWC(16F, experts, k, n), 0);
		_moe_weights_streaming_fill_half(host_weights->data.f16, weight_count, 17 + i * 7);
		const ccv_nnc_tensor_param_t quantized_params = ccv_nnc_tensor_8i_rowwise_x(host_weights->info, formats[i]);
		ccv_nnc_tensor_t* const quantized_weights = ccv_nnc_tensor_new(0, quantized_params, 0);
		const size_t quantized_size = ccv_nnc_quantize_8i_rowwise_x(
			host_weights->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY,
			weight_count, host_weights->info.dim[2], formats[i], 0, 0, 0, 0, quantized_weights->data.u8,
			ccv_nnc_tensor_data_size_without_padding(quantized_params));
		REQUIRE_EQ(quantized_size, ccv_nnc_tensor_data_size_without_padding(quantized_params),
			"each source projection should quantize to its declared size");
		REQUIRE(_moe_weights_streaming_write_file(quantized_weights, paths[i]),
			"each source projection should be written to a page-sized temporary file");
		ccv_nnc_tensor_param_t gpu_params = quantized_params;
		gpu_params.type = CCV_TENSOR_GPU_MEMORY | 000;
		reference_weights[i] = ccv_nnc_tensor_new(0, gpu_params, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
			TENSOR_LIST(quantized_weights), TENSOR_LIST(reference_weights[i]), 0);
		streamed_weights[i] = ccv_nnc_tensor_new_from_file(
			gpu_params, paths[i], 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
		ccv_nnc_tensor_free(quantized_weights);
		ccv_nnc_tensor_free(host_weights);
	}
	ccv_nnc_cmd_t swiglu = CMD_SEGMENTED_SWIGLU_FORWARD(10);
	swiglu.backend = CCV_NNC_BACKEND_MPS;
	ccv_nnc_cmd_t gemm = CMD_SEGMENTED_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(1, 2));
	gemm.backend = CCV_NNC_BACKEND_MPS;
	ccv_nnc_cmd_t streaming = CMD_MOE_WEIGHTS_STREAMING_FORWARD(2, 1);
	streaming.backend = CCV_NNC_BACKEND_MPS;
	// A prompt chunk stages its bank, 512 rows the experts they use and 4,096 all of them. Chunks
	// encoded back to back leave banks in flight, as a model's layers do.
	enum { ROUNDS = 6 };
	const int chunk_rows[] = { 512, 4096 };
	const int selected[] = { experts - 1, experts / 2, 1, 0 };
	int statuses[2][2];
	double max_differences[2][2];
	size_t watermarks[2][2];
	for (i = 0; i < 2; i++)
	{
		const int rows = chunk_rows[i];
		const int segment_counts[] = { rows / 2, rows - rows / 2, 0, 0 };
		ccv_nnc_tensor_t* const host_activation = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, rows, k), 0);
		ccv_nnc_tensor_t* const host_indices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 4), 0);
		ccv_nnc_tensor_t* const host_counts = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 4), 0);
		ccv_nnc_tensor_t* const host_route_weights = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, rows), 0);
		ccv_nnc_tensor_t* const activation = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, rows, k), 0);
		ccv_nnc_tensor_t* const indices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 4), 0);
		ccv_nnc_tensor_t* const counts = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 4), 0);
		ccv_nnc_tensor_t* const route_weights = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, rows), 0);
		ccv_nnc_tensor_t* const hidden = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, rows, n), 0);
		ccv_nnc_tensor_t* const reference_output = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, rows, k), 0);
		ccv_nnc_tensor_t* const host_reference = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, rows, k), 0);
		ccv_nnc_tensor_t* streamed_outputs[ROUNDS];
		ccv_nnc_tensor_t* host_streamed[ROUNDS];
		int round;
		for (round = 0; round < ROUNDS; round++)
		{
			streamed_outputs[round] = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, rows, k), 0);
			host_streamed[round] = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, rows, k), 0);
		}
		_moe_weights_streaming_fill_half(host_activation->data.f16, (size_t)rows * k, 131 + i);
		memcpy(host_indices->data.i32, selected, sizeof(selected));
		memcpy(host_counts->data.i32, segment_counts, sizeof(segment_counts));
		float* const route_values = (float*)ccmalloc(sizeof(float) * rows);
		for (j = 0; j < rows; j++)
			route_values[j] = (float)(j + 1) / (rows + 1);
		ccv_float_to_half_precision(route_values, (uint16_t*)host_route_weights->data.f16, rows);
		ccfree(route_values);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
			TENSOR_LIST(host_activation, host_indices, host_counts, host_route_weights),
			TENSOR_LIST(activation, indices, counts, route_weights), 0);
		// The same rowwise weights without streaming.
		ccv_nnc_cmd_exec(swiglu, ccv_nnc_no_hint, 0,
			TENSOR_LIST(activation, indices, counts, reference_weights[0], reference_weights[1], route_weights),
			TENSOR_LIST(hidden), 0);
		ccv_nnc_cmd_exec(gemm, ccv_nnc_no_hint, 0,
			TENSOR_LIST(hidden, indices, counts, reference_weights[2]), TENSOR_LIST(reference_output), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
			TENSOR_LIST(reference_output), TENSOR_LIST(host_reference), 0);
		ccv_nnc_tensor_param_t streamed_params[6] = {};
		ccv_nnc_hint_tensor_auto(streaming,
			TENSOR_PARAM_LIST(indices->info, counts->info, route_weights->info,
				streamed_weights[0]->info, streamed_weights[1]->info, streamed_weights[2]->info),
			ccv_nnc_no_hint, streamed_params, 6);
		ccv_nnc_tensor_t* streamed[6];
		for (j = 0; j < 6; j++)
		{
			if (j >= 3)
				streamed_params[j].reserved = 0;
			streamed[j] = ccv_nnc_tensor_new(0, streamed_params[j], 0);
		}
		float* const reference_values = (float*)ccmalloc(sizeof(float) * rows * k);
		float* const streamed_values = (float*)ccmalloc(sizeof(float) * rows * k);
		ccv_half_precision_to_float((const uint16_t*)host_reference->data.f16, reference_values, rows * k);
		// Without a watermark, then with one any bank passes, where a chunk waits for those in flight.
		int bounded;
		for (bounded = 0; bounded < 2; bounded++)
		{
			ccv_nnc_set_weights_streaming_watermark_bytes(bounded);
			watermarks[i][bounded] = ccv_nnc_weights_streaming_watermark_bytes();
			ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
			int status = CCV_NNC_EXEC_SUCCESS;
			for (round = 0; round < ROUNDS && status == CCV_NNC_EXEC_SUCCESS; round++)
			{
				status = ccv_nnc_cmd_exec(streaming, ccv_nnc_no_hint, 0,
					TENSOR_LIST(indices, counts, route_weights, streamed_weights[0], streamed_weights[1], streamed_weights[2]),
					TENSOR_LIST(streamed[0], streamed[1], streamed[2], streamed[3], streamed[4], streamed[5]), stream);
				if (status == CCV_NNC_EXEC_SUCCESS)
					status = ccv_nnc_cmd_exec(swiglu, ccv_nnc_no_hint, 0,
						TENSOR_LIST(activation, streamed[0], streamed[1], streamed[3], streamed[4], streamed[2]),
						TENSOR_LIST(hidden), stream);
				if (status == CCV_NNC_EXEC_SUCCESS)
					status = ccv_nnc_cmd_exec(gemm, ccv_nnc_no_hint, 0,
						TENSOR_LIST(hidden, streamed[0], streamed[1], streamed[5]),
						TENSOR_LIST(streamed_outputs[round]), stream);
			}
			for (round = 0; round < ROUNDS && status == CCV_NNC_EXEC_SUCCESS; round++)
				status = ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
					TENSOR_LIST(streamed_outputs[round]), TENSOR_LIST(host_streamed[round]), stream);
			ccv_nnc_stream_context_wait(stream);
			ccv_nnc_stream_context_free(stream);
			statuses[i][bounded] = status;
			max_differences[i][bounded] = 0;
			for (round = 0; round < ROUNDS && status == CCV_NNC_EXEC_SUCCESS; round++)
			{
				ccv_half_precision_to_float((const uint16_t*)host_streamed[round]->data.f16, streamed_values, rows * k);
				for (j = 0; j < rows * k; j++)
					if (!isfinite(reference_values[j]) || !isfinite(streamed_values[j]))
						max_differences[i][bounded] = INFINITY;
					else
						max_differences[i][bounded] = ccv_max(max_differences[i][bounded], fabs((double)reference_values[j] - streamed_values[j]));
			}
		}
		ccfree(streamed_values);
		ccfree(reference_values);
		for (j = 0; j < 6; j++)
			ccv_nnc_tensor_free(streamed[j]);
		for (round = 0; round < ROUNDS; round++)
		{
			ccv_nnc_tensor_free(host_streamed[round]);
			ccv_nnc_tensor_free(streamed_outputs[round]);
		}
		ccv_nnc_tensor_free(host_reference);
		ccv_nnc_tensor_free(reference_output);
		ccv_nnc_tensor_free(hidden);
		ccv_nnc_tensor_free(route_weights);
		ccv_nnc_tensor_free(counts);
		ccv_nnc_tensor_free(indices);
		ccv_nnc_tensor_free(activation);
		ccv_nnc_tensor_free(host_route_weights);
		ccv_nnc_tensor_free(host_counts);
		ccv_nnc_tensor_free(host_indices);
		ccv_nnc_tensor_free(host_activation);
	}
	// None again before any check can leave the test, as the watermark is the process's.
	ccv_nnc_set_weights_streaming_watermark_bytes(0);
	for (i = 0; i < 3; i++)
	{
		ccv_nnc_tensor_free(streamed_weights[i]);
		ccv_nnc_tensor_free(reference_weights[i]);
		unlink(paths[i]);
	}
	REQUIRE_EQ(ccv_nnc_weights_streaming_watermark_bytes(), 0, "the watermark should be none again");
	for (i = 0; i < 2; i++)
		for (j = 0; j < 2; j++)
		{
			REQUIRE_EQ(watermarks[i][j], j, "the watermark should read back as set");
			REQUIRE_EQ(statuses[i][j], CCV_NNC_EXEC_SUCCESS,
				"prompt chunks of %d rows back to back should execute (watermark %d)", chunk_rows[i], j);
			REQUIRE(max_differences[i][j] < 1e-3,
				"prompt chunks of %d rows back to back should match the same rowwise weights without streaming (watermark %d, max difference %.8g)",
				chunk_rows[i], j, max_differences[i][j]);
		}
}

// own_tables: every projection carries a random table of its own instead of the built-in one; the streamed weights read
// it from the file in front of the experts.
static void _moe_weights_streaming_tmcq_case(const int own_tables, int* const __case_result__)
{
	// TMCQ experts are whole 16-row tile rows, so a slot copy moves one expert's tiles exactly. The
	// streamed outputs must match the same weights without streaming, through decode (in-place
	// tile decode) and prefill. The payload is random bits, all of which are valid TMCQ codes.
	const int experts = 32;
	const int n = 256;
	const int k = 512;
	ccv_nnc_tensor_t* quantized_weights[3];
	ccv_nnc_tensor_t* reference_weights[3];
	ccv_nnc_tensor_t* streamed_weights[3];
	char paths[3][64] = {
		"/tmp/ccv-moe-tmcq-gate-XXXXXX",
		"/tmp/ccv-moe-tmcq-up-XXXXXX",
		"/tmp/ccv-moe-tmcq-down-XXXXXX",
	};
	const int formats[3] = {
		CCV_NNC_QX_8I_ROWWISE_TMCQ_N18,
		CCV_NNC_QX_8I_ROWWISE_TMCQ_N18,
		CCV_NNC_QX_8I_ROWWISE_TMCQ_N24,
	};
	int i;
	for (i = 0; i < 3; i++)
	{
		const ccv_nnc_tensor_param_t host_params = i < 2 ?
			CPU_TENSOR_NHWC(16F, experts, n, k) : CPU_TENSOR_NHWC(16F, experts, k, n);
		const ccv_nnc_tensor_param_t quantized_params = ccv_nnc_tensor_8i_rowwise_x(host_params, formats[i]);
		quantized_weights[i] = ccv_nnc_tensor_new(0, quantized_params, 0);
		const int rows = experts * host_params.dim[1];
		const int row_length = host_params.dim[2];
		const size_t payload_size = (size_t)rows * row_length * ccv_nnc_8i_rowwise_x_tmcq_rate(formats[i]) / 128;
		const size_t scale_offset = 1024 + ((payload_size + 127) & ~(size_t)127);
		REQUIRE_EQ(scale_offset + sizeof(ccv_float16_t) * rows, ccv_nnc_tensor_data_size_without_padding(quantized_params),
			"TMCQ data should be the pair table, a payload of rows x K x n / 16 bits, then 128-byte aligned row scales");
		size_t j;
		uint32_t state = 0x9e3779b9u * (i + 1);
		for (j = 0; j < scale_offset; j++)
		{
			state = state * 1664525u + 1013904223u;
			quantized_weights[i]->data.u8[j] = state >> 24;
		}
		if (!own_tables)
			memcpy(quantized_weights[i]->data.u8, ccv_nnc_trellis_builtin_table, 1024);
		float* const scales = (float*)ccmalloc(sizeof(float) * rows);
		for (j = 0; j < (size_t)rows; j++)
			scales[j] = (float)(1 + (j * 37) % 61) / 32768;
		ccv_float_to_half_precision(scales, (uint16_t*)(quantized_weights[i]->data.u8 + scale_offset), rows);
		ccfree(scales);
		REQUIRE(_moe_weights_streaming_write_file(quantized_weights[i], paths[i]),
			"each TMCQ projection should be written to a page-sized temporary file");
		ccv_nnc_tensor_param_t gpu_params = quantized_params;
		gpu_params.type = CCV_TENSOR_GPU_MEMORY | 000;
		reference_weights[i] = ccv_nnc_tensor_new(0, gpu_params, 0);
		streamed_weights[i] = ccv_nnc_tensor_new_from_file(
			gpu_params, paths[i], 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
	}
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
		TENSOR_LIST(quantized_weights[0], quantized_weights[1], quantized_weights[2]),
		TENSOR_LIST(reference_weights[0], reference_weights[1], reference_weights[2]), 0);
	double max_difference = 0;
	// Decode across cold misses, a resident hit and an eviction.
	const int decode_indices[] = { 3, 17, 30, 0 };
	const int decode_experts[] = { 0, 1, 0, 2, 3 };
	for (i = 0; i < 5; i++)
	{
		int decode_counts[] = { 0, 0, 0, 0 };
		decode_counts[decode_experts[i]] = 1;
		REQUIRE_EQ(_moe_weights_streaming_run_case(
			streamed_weights[0], streamed_weights[1], streamed_weights[2],
			reference_weights[0], reference_weights[1], reference_weights[2],
			decode_indices, decode_counts, 4, 1, 31 + i, 2, 0, 0, &max_difference),
			CCV_NNC_EXEC_SUCCESS, "TMCQ decode should execute across cold misses, a resident hit, and eviction: own tables=%d", own_tables);
		REQUIRE(max_difference < 1e-3,
			"streamed TMCQ decode should match the same weights without streaming: own tables=%d (max difference %.8g)", own_tables, max_difference);
	}
	// Short multi-row calls through resident slots, then prefill that stages or loads fully.
	const int verify_counts[] = { 1, 1, 2, 2 };
	REQUIRE_EQ(_moe_weights_streaming_run_case(
		streamed_weights[0], streamed_weights[1], streamed_weights[2],
		reference_weights[0], reference_weights[1], reference_weights[2],
		decode_indices, verify_counts, 4, 6, 41, 8, RESIDENT_INDICES, 0, &max_difference), CCV_NNC_EXEC_SUCCESS,
		"a short TMCQ multi-row call should decode through the resident pool: own tables=%d", own_tables);
	REQUIRE(max_difference < 1e-3, "resident TMCQ multi-row decode should match: own tables=%d (max difference %.8g)", own_tables, max_difference);
	const int prefill_lengths[] = { 64, 512, 3072 };
	for (i = 0; i < 3; i++)
	{
		const int m = prefill_lengths[i];
		const int prefill_counts[] = { m / 2, m - m / 2, 0, 0 };
		REQUIRE_EQ(_moe_weights_streaming_run_case(
			streamed_weights[0], streamed_weights[1], streamed_weights[2],
			reference_weights[0], reference_weights[1], reference_weights[2],
			decode_indices, prefill_counts, 4, m, 47 + i, 2, i == 2 ? FULL_INDICES : STAGED_INDICES, i % 2, &max_difference),
			CCV_NNC_EXEC_SUCCESS, "TMCQ prefill should execute: own tables=%d m=%d", own_tables, m);
		REQUIRE(max_difference < 1e-3,
			"streamed TMCQ prefill should match the same weights without streaming: own tables=%d m=%d (max difference %.8g)", own_tables, m, max_difference);
	}
	for (i = 0; i < 3; i++)
	{
		ccv_nnc_tensor_free(streamed_weights[i]);
		ccv_nnc_tensor_free(reference_weights[i]);
		ccv_nnc_tensor_free(quantized_weights[i]);
		unlink(paths[i]);
	}
}

TEST_CASE("MPS MoE weights streaming stages TMCQ experts by whole tile rows")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_MOE_WEIGHTS_STREAMING_FORWARD, CCV_NNC_BACKEND_MPS));
	_moe_weights_streaming_tmcq_case(0, __case_result__);
}

TEST_CASE("MPS MoE weights streaming stages TMCQ experts with their own tables from the file")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_MOE_WEIGHTS_STREAMING_FORWARD, CCV_NNC_BACKEND_MPS));
	_moe_weights_streaming_tmcq_case(1, __case_result__);
}

static void _moe_weights_streaming_ftq_case(const int own_tables, const int coset64, int* const __case_result__)
{
	// Static-rate FTQ experts are whole 16-row tile rows with a 1024-byte non-negative fold base table at byte 0.
	const int experts = 32;
	const int n = 256;
	const int k = 512;
	ccv_nnc_tensor_t* quantized_weights[3];
	ccv_nnc_tensor_t* reference_weights[3];
	ccv_nnc_tensor_t* streamed_weights[3];
	char paths[3][64] = {
		"/tmp/ccv-moe-ftq-gate-XXXXXX",
		"/tmp/ccv-moe-ftq-up-XXXXXX",
		"/tmp/ccv-moe-ftq-down-XXXXXX",
	};
	const int gate_up = coset64 ? CCV_NNC_QX_8I_ROWWISE_FTQ_COSET64_N30 : CCV_NNC_QX_8I_ROWWISE_FTQ_N30;
	const int down = coset64 ? CCV_NNC_QX_8I_ROWWISE_FTQ_COSET64_N58 : CCV_NNC_QX_8I_ROWWISE_FTQ_N58;
	const int formats[3] = { gate_up, gate_up, down };
	int i;
	for (i = 0; i < 3; i++)
	{
		const ccv_nnc_tensor_param_t host_params = i < 2 ?
			CPU_TENSOR_NHWC(16F, experts, n, k) : CPU_TENSOR_NHWC(16F, experts, k, n);
		const ccv_nnc_tensor_param_t quantized_params = ccv_nnc_tensor_8i_rowwise_x(host_params, formats[i]);
		quantized_weights[i] = ccv_nnc_tensor_new(0, quantized_params, 0);
		const int rows = experts * host_params.dim[1];
		const int row_length = host_params.dim[2];
		const size_t payload_size = (size_t)rows * row_length * ccv_nnc_8i_rowwise_x_ftq_rate(formats[i]) / 128;
		const size_t scale_offset = 1024 + ((payload_size + 127) & ~(size_t)127);
		REQUIRE_EQ(scale_offset + sizeof(ccv_float16_t) * rows, ccv_nnc_tensor_data_size_without_padding(quantized_params),
			"FTQ data should be the 1024-byte base table, tile payload, then 128-byte aligned row scales");
		size_t j;
		uint32_t state = 0x517cc1b7u * (i + 1);
		for (j = 0; j < 1024; j++)
		{
			if (own_tables)
			{
				state = state * 1664525u + 1013904223u;
				quantized_weights[i]->data.u8[j] = (state >> 24) & 0x7f;
			} else {
				const int v = ccv_nnc_trellis_builtin_table[j];
				quantized_weights[i]->data.u8[j] = (uint8_t)(v < 0 ? -v : v);
			}
		}
		for (j = 1024; j < scale_offset; j++)
		{
			state = state * 1664525u + 1013904223u;
			quantized_weights[i]->data.u8[j] = state >> 24;
		}
		float* const scales = (float*)ccmalloc(sizeof(float) * rows);
		for (j = 0; j < (size_t)rows; j++)
			scales[j] = (float)(1 + (j * 37) % 61) / 32768;
		ccv_float_to_half_precision(scales, (uint16_t*)(quantized_weights[i]->data.u8 + scale_offset), rows);
		ccfree(scales);
		REQUIRE(_moe_weights_streaming_write_file(quantized_weights[i], paths[i]),
			"each FTQ projection should be written to a page-sized temporary file");
		ccv_nnc_tensor_param_t gpu_params = quantized_params;
		gpu_params.type = CCV_TENSOR_GPU_MEMORY | 000;
		reference_weights[i] = ccv_nnc_tensor_new(0, gpu_params, 0);
		streamed_weights[i] = ccv_nnc_tensor_new_from_file(
			gpu_params, paths[i], 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
	}
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0,
		TENSOR_LIST(quantized_weights[0], quantized_weights[1], quantized_weights[2]),
		TENSOR_LIST(reference_weights[0], reference_weights[1], reference_weights[2]), 0);
	double max_difference = 0;
	const int decode_indices[] = { 3, 17, 30, 0 };
	const int decode_experts[] = { 0, 1, 0, 2, 3 };
	for (i = 0; i < 5; i++)
	{
		int decode_counts[] = { 0, 0, 0, 0 };
		decode_counts[decode_experts[i]] = 1;
		REQUIRE_EQ(_moe_weights_streaming_run_case(
			streamed_weights[0], streamed_weights[1], streamed_weights[2],
			reference_weights[0], reference_weights[1], reference_weights[2],
			decode_indices, decode_counts, 4, 1, 51 + i, 2, 0, 0, &max_difference),
			CCV_NNC_EXEC_SUCCESS, "FTQ decode should execute across cold misses, hit, and eviction: own tables=%d", own_tables);
		REQUIRE(max_difference < 1e-3,
			"streamed FTQ decode should match non-streaming: own tables=%d (max difference %.8g)", own_tables, max_difference);
	}
	const int verify_counts[] = { 1, 1, 2, 2 };
	REQUIRE_EQ(_moe_weights_streaming_run_case(
		streamed_weights[0], streamed_weights[1], streamed_weights[2],
		reference_weights[0], reference_weights[1], reference_weights[2],
		decode_indices, verify_counts, 4, 6, 61, 8, RESIDENT_INDICES, 0, &max_difference), CCV_NNC_EXEC_SUCCESS,
		"FTQ multi-row verify should decode through resident pool: own tables=%d", own_tables);
	REQUIRE(max_difference < 1e-3, "resident FTQ multi-row decode should match: own tables=%d (max difference %.8g)", own_tables, max_difference);
	const int prefill_lengths[] = { 64, 512, 3072 };
	for (i = 0; i < 3; i++)
	{
		const int m = prefill_lengths[i];
		const int prefill_counts[] = { m / 2, m - m / 2, 0, 0 };
		REQUIRE_EQ(_moe_weights_streaming_run_case(
			streamed_weights[0], streamed_weights[1], streamed_weights[2],
			reference_weights[0], reference_weights[1], reference_weights[2],
			decode_indices, prefill_counts, 4, m, 67 + i, 2, i == 2 ? FULL_INDICES : STAGED_INDICES, i % 2, &max_difference),
			CCV_NNC_EXEC_SUCCESS, "FTQ prefill should execute: own tables=%d m=%d", own_tables, m);
		REQUIRE(max_difference < 1e-3,
			"streamed FTQ prefill should match non-streaming: own tables=%d m=%d (max difference %.8g)", own_tables, m, max_difference);
	}
	for (i = 0; i < 3; i++)
	{
		ccv_nnc_tensor_free(streamed_weights[i]);
		ccv_nnc_tensor_free(reference_weights[i]);
		ccv_nnc_tensor_free(quantized_weights[i]);
		unlink(paths[i]);
	}
}

TEST_CASE("MPS MoE weights streaming stages FTQ experts with built-in base table")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_MOE_WEIGHTS_STREAMING_FORWARD, CCV_NNC_BACKEND_MPS));
	_moe_weights_streaming_ftq_case(0, 0, __case_result__);
}

TEST_CASE("MPS MoE weights streaming stages FTQ experts with per-projection fold tables")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_MOE_WEIGHTS_STREAMING_FORWARD, CCV_NNC_BACKEND_MPS));
	_moe_weights_streaming_ftq_case(1, 0, __case_result__);
}

TEST_CASE("MPS MoE weights streaming stages FTQ COSET64 experts with per-projection tables")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_MOE_WEIGHTS_STREAMING_FORWARD, CCV_NNC_BACKEND_MPS));
	_moe_weights_streaming_ftq_case(1, 1, __case_result__);
}

#include "case_main.h"
