#include "ccv_nnc.h"
#include "ccv_nnc_easy.h"
#include "ccv_nnc_internal.h"
#include "ccv_internal.h"
#include "_ccv_cnnp_model.h"

// MARK - Add-on Functions

static int _ccv_cnnp_model_clip_grad_norm_reduce_norm2(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	const int device_id = CCV_TENSOR_GET_DEVICE_ID(inputs[0]->info.type);
	ccv_nnc_tensor_t* const old_norm2 = outputs[1 + device_id * 2];
	ccv_nnc_tensor_t* const norm2 = outputs[1 + device_id * 2 + 1];
	const int tensor_count = ccv_nnc_tensor_count(inputs[0]->info);
	if (tensor_count == 1)
		ccv_nnc_cmd_exec(CMD_MUL_FORWARD(1), hint, flags, TENSOR_LIST(inputs[0], inputs[0]), TENSOR_LIST(norm2), stream_context);
	else {
		ccv_nnc_cmd_exec(CMD_REDUCE_NORM2_FORWARD(), hint, flags, TENSOR_LIST(inputs[0]), TENSOR_LIST(norm2), stream_context);
		ccv_nnc_cmd_exec(CMD_MUL_FORWARD(1), hint, flags, TENSOR_LIST(norm2, norm2), TENSOR_LIST(norm2), stream_context);
	}
	ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), hint, flags, TENSOR_LIST(old_norm2, norm2), TENSOR_LIST(old_norm2), stream_context);
	return CCV_NNC_EXEC_SUCCESS;
}

static ccv_nnc_cmd_vtab_t clip_grad_norm_reduce_norm2_vtab = {
	.exec = _ccv_cnnp_model_clip_grad_norm_reduce_norm2
};

static int _ccv_cnnp_model_clip_grad_norm_scatter_norm2(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	const int device_id = CCV_TENSOR_GET_DEVICE_ID(inputs[0]->info.type);
	ccv_nnc_tensor_t* const norm2 = inputs[1 + device_id * 2];
	ccv_nnc_cmd_exec(CMD_MUL_FORWARD(1), hint, flags, TENSOR_LIST(inputs[0], norm2), TENSOR_LIST(outputs[0]), stream_context);
	return CCV_NNC_EXEC_SUCCESS;
}

static ccv_nnc_cmd_vtab_t clip_grad_norm_scatter_norm2_vtab = {
	.exec = _ccv_cnnp_model_clip_grad_norm_scatter_norm2
};

void ccv_cnnp_model_parameters_clip_grad_norm(ccv_cnnp_model_t* const model, const ccv_cnnp_model_io_t parameters, int norm_type, float max_norm, ccv_nnc_stream_context_t* const stream_context)
{
	assert(norm_type == 2);
	ccv_cnnp_compiled_data_t* const compiled_data = model->compiled_data;
	assert(compiled_data);
	const int parallel_count = ccv_max(model->parallel_count, 1);
	ccv_nnc_tensor_t* norm2[parallel_count * 2];
	ccv_nnc_tensor_t* max_normt[parallel_count];
	const int stream_type = model->compiled_data->stream_type;
	int i;
	if (stream_type == CCV_STREAM_CONTEXT_GPU)
	{
		for (i = 0; i < parallel_count; i++)
		{
			ccv_nnc_tensor_param_t info = {
				.type = CCV_TENSOR_GPU_MEMORY,
				.format = CCV_TENSOR_FORMAT_NHWC,
				.datatype = CCV_32F,
				.dim = {1},
			};
			CCV_TENSOR_SET_DEVICE_ID(info.type, i);
			norm2[i * 2] = ccv_nnc_tensor_new(ccv_nnc_xpu_alloc(&compiled_data->xpu_alloc, i, stream_context, ccv_nnc_tensor_data_size(info)), info, 0);
			norm2[i * 2 + 1] = ccv_nnc_tensor_new(ccv_nnc_xpu_alloc(&compiled_data->xpu_alloc, i, stream_context, ccv_nnc_tensor_data_size(info)), info, 0);
			max_normt[i] = ccv_nnc_tensor_new(ccv_nnc_xpu_alloc(&compiled_data->xpu_alloc, i, stream_context, ccv_nnc_tensor_data_size(info)), info, 0);
		}
	} else {
		for (i = 0; i < parallel_count; i++)
		{
			ccv_nnc_tensor_param_t info = {
				.type = CCV_TENSOR_CPU_MEMORY,
				.format = CCV_TENSOR_FORMAT_NHWC,
				.datatype = CCV_32F,
				.dim = {1},
			};
			norm2[i * 2] = ccv_nnc_tensor_new(0, info, 0);
			norm2[i * 2 + 1] = ccv_nnc_tensor_new(0, info, 0);
			max_normt[i] = ccv_nnc_tensor_new(0, info, 0);
		}
	}
	// zero out old norm2.
	if (parallel_count > 1)
	{
		ccv_nnc_stream_context_t* streams[parallel_count];
		ccv_nnc_stream_signal_t* signal;
		if (stream_context)
			signal = ccv_nnc_stream_context_emit_signal_new(stream_context);
		for (i = 0; i < parallel_count; i++)
		{
			const int stream_type = CCV_TENSOR_GET_MEMORY(norm2[i * 2]->info.type) == CCV_TENSOR_GPU_MEMORY ? CCV_STREAM_CONTEXT_GPU : CCV_STREAM_CONTEXT_CPU;
			const int device_id = CCV_TENSOR_GET_DEVICE_ID(norm2[i * 2]->info.type);
			int type = stream_type;
			CCV_STREAM_SET_DEVICE_ID(type, device_id);
			ccv_nnc_stream_context_t* const stream_0 = ccv_cnnp_compiled_data_get_stream(compiled_data, type);
			// Wait signal to finish.
			if (stream_context)
				ccv_nnc_stream_context_wait_signal(stream_0, signal);
			ccv_nnc_cmd_exec(CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(norm2[i * 2]), stream_0);
			if (stream_context)
			{
				ccv_nnc_stream_signal_t* const signal = ccv_nnc_stream_context_emit_signal_new(stream_0);
				ccv_nnc_stream_context_wait_signal(stream_context, signal);
			}
			streams[i] = stream_0;
		}
		// If this should be blocking, blocking it.
		if (!stream_context)
			for (i = 0; i < parallel_count; i++)
				if (streams[i])
					ccv_nnc_stream_context_wait(streams[i]);
	} else {
		ccv_nnc_cmd_exec(CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(norm2[0]), stream_context);
	}
	// Gather norm2.
	ccv_nnc_cmd_t reduce_cmd = {
		.cmd = CCV_NNC_CUSTOM_FORWARD,
		.isa = &clip_grad_norm_reduce_norm2_vtab,
	};
	ccv_cnnp_model_parameter_gradients_map(model, parameters, reduce_cmd, ccv_nnc_no_hint, 0, 0, 0, norm2, parallel_count * 2, stream_context);
	// Now compute max(max_norm / norm2, 1.0).
	if (parallel_count > 1)
	{
		ccv_nnc_stream_context_t* streams[parallel_count];
		ccv_nnc_stream_signal_t* signal;
		if (stream_context)
			signal = ccv_nnc_stream_context_emit_signal_new(stream_context);
		for (i = 0; i < parallel_count; i++)
		{
			const int stream_type = CCV_TENSOR_GET_MEMORY(norm2[i * 2]->info.type) == CCV_TENSOR_GPU_MEMORY ? CCV_STREAM_CONTEXT_GPU : CCV_STREAM_CONTEXT_CPU;
			const int device_id = CCV_TENSOR_GET_DEVICE_ID(norm2[i * 2]->info.type);
			int type = stream_type;
			CCV_STREAM_SET_DEVICE_ID(type, device_id);
			ccv_nnc_stream_context_t* const stream_0 = ccv_cnnp_compiled_data_get_stream(compiled_data, type);
			// Wait signal to finish.
			if (stream_context)
				ccv_nnc_stream_context_wait_signal(stream_0, signal);
			ccv_nnc_cmd_exec(CMD_EWSQRT_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(norm2[i * 2]), TENSOR_LIST(norm2[i * 2]), stream_0);
			ccv_nnc_cmd_exec(CMD_SET_FORWARD(max_norm), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(max_normt[i]), stream_0);
			ccv_nnc_cmd_exec(CMD_EWDIV_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(max_normt[i], norm2[i * 2]), TENSOR_LIST(norm2[i * 2]), stream_0);
			ccv_nnc_cmd_exec(CMD_CLAMP_FORWARD(NAN, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(norm2[i * 2]), TENSOR_LIST(norm2[i * 2]), stream_0);
			if (stream_context)
			{
				ccv_nnc_stream_signal_t* const signal = ccv_nnc_stream_context_emit_signal_new(stream_0);
				ccv_nnc_stream_context_wait_signal(stream_context, signal);
			}
			streams[i] = stream_0;
		}
		// If this should be blocking, blocking it.
		if (!stream_context)
			for (i = 0; i < parallel_count; i++)
				if (streams[i])
					ccv_nnc_stream_context_wait(streams[i]);
	} else {
		ccv_nnc_cmd_exec(CMD_EWSQRT_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(norm2[0]), TENSOR_LIST(norm2[0]), stream_context);
		ccv_nnc_cmd_exec(CMD_SET_FORWARD(max_norm), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(max_normt[0]), stream_context);
		ccv_nnc_cmd_exec(CMD_EWDIV_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(max_normt[0], norm2[0]), TENSOR_LIST(norm2[0]), stream_context);
		ccv_nnc_cmd_exec(CMD_CLAMP_FORWARD(NAN, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(norm2[0]), TENSOR_LIST(norm2[0]), stream_context);
	}
	ccv_nnc_cmd_t scatter_cmd = {
		.cmd = CCV_NNC_CUSTOM_FORWARD,
		.isa = &clip_grad_norm_scatter_norm2_vtab,
	};
	ccv_cnnp_model_parameter_gradients_map(model, parameters, scatter_cmd, ccv_nnc_no_hint, 0, norm2, parallel_count * 2, 0, 0, stream_context);
	if (stream_type == CCV_STREAM_CONTEXT_GPU)
		for (i = 0; i < parallel_count; i++)
		{
			ccv_nnc_xpu_free(&compiled_data->xpu_alloc, norm2[i * 2]->data.u8);
			ccv_nnc_xpu_free(&compiled_data->xpu_alloc, norm2[i * 2 + 1]->data.u8);
			ccv_nnc_xpu_free(&compiled_data->xpu_alloc, max_normt[i]->data.u8);
		}
	for (i = 0; i < parallel_count; i++)
	{
		ccv_nnc_tensor_free(norm2[i * 2]);
		ccv_nnc_tensor_free(norm2[i * 2 + 1]);
		ccv_nnc_tensor_free(max_normt[i]);
	}
}

// MARK - Add-on Functions

static int _ccv_cnnp_model_isnan(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	const int device_id = CCV_TENSOR_GET_DEVICE_ID(inputs[0]->info.type);
	ccv_nnc_tensor_t* const old_isnanr = outputs[1 + device_id * 2];
	ccv_nnc_tensor_t* const isnanr = outputs[1 + device_id * 2 + 1];
	ccv_nnc_cmd_t reduce_cmd = CMD_REDUCE_ISNAN_FORWARD();
	reduce_cmd.info.reduce.count = ccv_nnc_tensor_nd(inputs[0]->info.dim);
	int i;
	for (i = 0; i < cmd.info.reduce.count; i++)
		reduce_cmd.info.reduce.axis[i] = i;
	ccv_nnc_cmd_exec(reduce_cmd, hint, flags, TENSOR_LIST(inputs[0]), TENSOR_LIST(isnanr), stream_context);
	ccv_nnc_cmd_exec(CMD_EWSUM_FORWARD(), hint, flags, TENSOR_LIST(old_isnanr, isnanr), TENSOR_LIST(old_isnanr), stream_context);
	return CCV_NNC_EXEC_SUCCESS;
}

static ccv_nnc_cmd_vtab_t reduce_isnan_vtab = {
	.exec = _ccv_cnnp_model_isnan
};

int ccv_cnnp_model_parameter_gradients_isnan(ccv_cnnp_model_t* const model, const ccv_cnnp_model_io_t parameters, ccv_nnc_stream_context_t* const stream_context)
{
	ccv_cnnp_compiled_data_t* const compiled_data = model->compiled_data;
	assert(compiled_data);
	const int parallel_count = ccv_max(model->parallel_count, 1);
	ccv_nnc_tensor_t* isnanr[parallel_count * 2];
	const int stream_type = model->compiled_data->stream_type;
	int i;
	if (stream_type == CCV_STREAM_CONTEXT_GPU)
	{
		for (i = 0; i < parallel_count; i++)
		{
			ccv_nnc_tensor_param_t info = {
				.type = CCV_TENSOR_GPU_MEMORY,
				.format = CCV_TENSOR_FORMAT_NHWC,
				.datatype = CCV_32S,
				.dim = {1},
			};
			CCV_TENSOR_SET_DEVICE_ID(info.type, i);
			isnanr[i * 2] = ccv_nnc_tensor_new(ccv_nnc_xpu_alloc(&compiled_data->xpu_alloc, i, stream_context, ccv_nnc_tensor_data_size(info)), info, 0);
			isnanr[i * 2 + 1] = ccv_nnc_tensor_new(ccv_nnc_xpu_alloc(&compiled_data->xpu_alloc, i, stream_context, ccv_nnc_tensor_data_size(info)), info, 0);
		}
	} else {
		for (i = 0; i < parallel_count; i++)
		{
			ccv_nnc_tensor_param_t info = {
				.type = CCV_TENSOR_CPU_MEMORY,
				.format = CCV_TENSOR_FORMAT_NHWC,
				.datatype = CCV_32S,
				.dim = {1},
			};
			isnanr[i * 2] = ccv_nnc_tensor_new(0, info, 0);
			isnanr[i * 2 + 1] = ccv_nnc_tensor_new(0, info, 0);
		}
	}
	// zero out old isnanr.
	if (parallel_count > 1)
	{
		ccv_nnc_stream_context_t* streams[parallel_count];
		ccv_nnc_stream_signal_t* signal;
		if (stream_context)
			signal = ccv_nnc_stream_context_emit_signal_new(stream_context);
		for (i = 0; i < parallel_count; i++)
		{
			const int stream_type = CCV_TENSOR_GET_MEMORY(isnanr[i * 2]->info.type) == CCV_TENSOR_GPU_MEMORY ? CCV_STREAM_CONTEXT_GPU : CCV_STREAM_CONTEXT_CPU;
			const int device_id = CCV_TENSOR_GET_DEVICE_ID(isnanr[i * 2]->info.type);
			int type = stream_type;
			CCV_STREAM_SET_DEVICE_ID(type, device_id);
			ccv_nnc_stream_context_t* const stream_0 = ccv_cnnp_compiled_data_get_stream(compiled_data, type);
			// Wait signal to finish.
			if (stream_context)
				ccv_nnc_stream_context_wait_signal(stream_0, signal);
			ccv_nnc_cmd_exec(CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(isnanr[i * 2]), stream_0);
			if (stream_context)
			{
				ccv_nnc_stream_signal_t* const signal = ccv_nnc_stream_context_emit_signal_new(stream_0);
				ccv_nnc_stream_context_wait_signal(stream_context, signal);
			}
			streams[i] = stream_0;
		}
		// If this should be blocking, blocking it.
		if (!stream_context)
			for (i = 0; i < parallel_count; i++)
				if (streams[i])
					ccv_nnc_stream_context_wait(streams[i]);
	} else
		ccv_nnc_cmd_exec(CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(isnanr[0]), stream_context);
	// Gather isnanr.
	ccv_nnc_cmd_t reduce_cmd = {
		.cmd = CCV_NNC_CUSTOM_FORWARD,
		.isa = &reduce_isnan_vtab,
	};
	ccv_cnnp_model_parameter_gradients_map(model, parameters, reduce_cmd, ccv_nnc_no_hint, 0, 0, 0, isnanr, parallel_count * 2, stream_context);
	for (i = 0; i < parallel_count; i++)
		ccv_nnc_tensor_free(isnanr[i * 2 + 1]);
	int retval = 0;
	if (stream_type == CCV_TENSOR_GPU_MEMORY)
	{
		ccv_nnc_tensor_param_t info = {
			.type = CCV_TENSOR_CPU_MEMORY,
			.format = CCV_TENSOR_FORMAT_NHWC,
			.datatype = CCV_32S,
			.dim = {1},
		};
		ccv_nnc_tensor_t* checknan = ccv_nnc_tensor_new(0, info, 0);
		for (i = 0; i < parallel_count; i++)
		{
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(isnanr[i * 2]), TENSOR_LIST(checknan), 0);
			if (checknan->data.i32[0] > 0)
			{
				retval = 1;
				break;
			}
		}
		ccv_nnc_tensor_free(checknan);
	} else {
		for (i = 0; i < parallel_count; i++)
			if (isnanr[i * 2]->data.i32[0] > 0)
			{
				retval = 1;
				break;
			}
	}
	for (i = 0; i < parallel_count; i++)
		ccv_nnc_tensor_free(isnanr[i * 2]);
	return retval;
}

// MARK - Core Layers

static void _ccv_cnnp_sum_build(ccv_cnnp_model_t* const self, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_sum_build] -\n");
	assert(output_size == 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, ccv_nnc_tensor_symbol_params(graph, inputs[0]), 0);
	ccv_nnc_graph_exec_symbol_new(graph, CMD_EWSUM_FORWARD(), inputs, input_size, outputs, output_size, 0);
}

static ccv_cnnp_model_t* _ccv_cnnp_sum_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_sum_isa = {
	.build = _ccv_cnnp_sum_build,
	.copy = _ccv_cnnp_sum_copy,
};

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_sum_t;

ccv_cnnp_model_t* ccv_cnnp_sum(const char* const name)
{
	ccv_cnnp_model_sum_t* const model_sum = (ccv_cnnp_model_sum_t*)cccalloc(1, sizeof(ccv_cnnp_model_sum_t));
	model_sum->super.isa = &ccv_cnnp_sum_isa;
	model_sum->super.input_size = 0;
	model_sum->super.outputs = &model_sum->output;
	model_sum->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_sum->super, name);
	return (ccv_cnnp_model_t*)model_sum;
}

static ccv_cnnp_model_t* _ccv_cnnp_sum_copy(const ccv_cnnp_model_t* const self, void* const context)
{
	return ccv_cnnp_sum(self->name);
}

typedef struct {
	ccv_cnnp_model_t super;
	int axis;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_concat_t;

static void _ccv_cnnp_concat_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	const ccv_cnnp_model_concat_t* const self = (const ccv_cnnp_model_concat_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_concat_build] 1. -\n");
	assert(output_size == 1);
	ccv_nnc_tensor_param_t output_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	int i, j;
	if (output_params.dim[0] == 0)
		for (i = 1; i < input_size; i++)
		{
			output_params = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
			if (output_params.dim[0] != 0)
				break;
		}
	const int nd = ccv_nnc_tensor_nd(output_params.dim);
	const int axis = self->axis;
	if (nd > 0)
	{
		assert(axis < nd);
		output_params.dim[axis] = 0;
	} else
		for (i = 0; i < CCV_NNC_MAX_DIM_ALLOC; i++)
			output_params.dim[i] = 0;
	int input_is_contiguous = 1;
	for (i = 0; i < input_size; i++)
	{
		const ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
		const int input_nd = ccv_nnc_tensor_nd(input_params.dim);
		if (input_nd == 0)
		{
			PRINT(CCV_CLI_VERBOSE, "[cnnp_concat_build] %d. input[%d]: -\n", i + 2, i);
			input_is_contiguous = 0;
			continue;
		}
		if (CCV_CLI_OUTPUT_LEVEL_IS(CCV_CLI_VERBOSE))
		{
			PRINT(CCV_CLI_VERBOSE, "[cnnp_concat_build] %d. input[%d]: (%d", i + 2, i, input_params.dim[0]);
			int i;
			for (i = 1; i < CCV_NNC_MAX_DIM_ALLOC && input_params.dim[i] > 0; i++)
				PRINT(CCV_CLI_VERBOSE, ", %d", input_params.dim[i]);
			PRINT(CCV_CLI_VERBOSE, ")\n");
		}
		assert(input_nd == nd);
		for (j = 0; j < nd; j++)
			if (j != axis)
				{ assert(input_params.dim[j] == output_params.dim[j]); }
		output_params.dim[axis] += input_params.dim[axis];
	}
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	int ofs[CCV_NNC_MAX_DIM_ALLOC] = {};
	int stride[CCV_NNC_MAX_DIM_ALLOC] = {};
	ccv_nnc_tensor_get_stride(output_params.dim, stride);
	if (input_is_contiguous)
	{
		ccv_nnc_tensor_symbol_t aliases[input_size];
		for (i = 0; i < input_size; i++)
		{
			const ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
			aliases[i] = ccv_nnc_tensor_symbol_alias_new(graph, outputs[0], ofs, stride, input_params, 0);
			ofs[axis] += input_params.dim[axis];
		}
		// Format transform is more flexible.
		ccv_nnc_graph_exec_symbol_new(graph, CMD_FORMAT_TRANSFORM_FORWARD(), inputs, input_size, aliases, input_size, "concat");
	} else {
		ccv_nnc_tensor_symbol_t aliases[input_size];
		for (i = 0; i < input_size; i++)
		{
			const ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
			if (input_params.dim[0] == 0)
			{
				// Create a new alias anyway, but not going to use it, in this way, the alias count will match during absorb.
				aliases[i] = ccv_nnc_tensor_symbol_alias_new(graph, outputs[0], ofs, stride, input_params, 0);
				continue;
			}
			aliases[i] = ccv_nnc_tensor_symbol_alias_new(graph, outputs[0], ofs, stride, input_params, 0);
			ofs[axis] += input_params.dim[axis];
		}
		// Format transform is more flexible.
		ccv_nnc_graph_exec_symbol_new(graph, CMD_FORMAT_TRANSFORM_FORWARD(), inputs, input_size, aliases, input_size, "concat");
	}
}

static ccv_cnnp_model_t* _ccv_cnnp_concat_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_concat_isa = {
	.build = _ccv_cnnp_concat_build,
	.copy = _ccv_cnnp_concat_copy,
};

ccv_cnnp_model_t* ccv_cnnp_concat(const int axis, const char* const name)
{
	ccv_cnnp_model_concat_t* const model_concat = (ccv_cnnp_model_concat_t*)cccalloc(1, sizeof(ccv_cnnp_model_concat_t));
	model_concat->super.isa = &ccv_cnnp_concat_isa;
	model_concat->super.input_size = 0;
	model_concat->super.outputs = &model_concat->output;
	model_concat->super.output_size = 1;
	model_concat->axis = axis;
	ccv_cnnp_model_copy_name(&model_concat->super, name);
	return (ccv_cnnp_model_t*)model_concat;
}

static ccv_cnnp_model_t* _ccv_cnnp_concat_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_concat_t* const self = (const ccv_cnnp_model_concat_t*)super;
	return ccv_cnnp_concat(self->axis, self->super.name);
}

typedef struct {
	ccv_cnnp_model_t super;
	int axis;
	ccv_nnc_tensor_symbol_t outputs[1];
} ccv_cnnp_model_chunk_t;

static void _ccv_cnnp_chunk_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	const ccv_cnnp_model_concat_t* const self = (const ccv_cnnp_model_concat_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_chunk_build] 1. axis: %d\n", self->axis);
	assert(input_size == 1);
	const ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	if (CCV_CLI_OUTPUT_LEVEL_IS(CCV_CLI_VERBOSE))
	{
		PRINT(CCV_CLI_VERBOSE, "[cnnp_chunk_build] 2. input: (%d", input_params.dim[0]);
		int i;
		for (i = 1; i < CCV_NNC_MAX_DIM_ALLOC && input_params.dim[i] > 0; i++)
			PRINT(CCV_CLI_VERBOSE, ", %d", input_params.dim[i]);
		PRINT(CCV_CLI_VERBOSE, ")\n");
	}
	ccv_nnc_tensor_param_t output_params = input_params;
	int i;
	const int nd = ccv_nnc_tensor_nd(output_params.dim);
	const int axis = self->axis;
	assert(axis < nd);
	const int n = self->super.output_size;
	assert(n == output_size);
	assert(output_params.dim[axis] % n == 0);
	output_params.dim[axis] = output_params.dim[axis] / n;
	int ofs[CCV_NNC_MAX_DIM_ALLOC] = {};
	int stride[CCV_NNC_MAX_DIM_ALLOC] = {};
	ccv_nnc_tensor_get_stride(input_params.dim, stride);
	ccv_nnc_tensor_symbol_t to = ccv_nnc_tensor_symbol_alias_to(graph, inputs[0]);
	if (to.d == CCV_NNC_NO_TENSOR_SYMBOL) // If we are not reshape an alias, it is straightforward.
	{
		for (i = 0; i < output_size; i++)
		{
			outputs[i] = ccv_nnc_tensor_symbol_alias_new(graph, inputs[0], ofs, stride, output_params, 0);
			ofs[axis] += output_params.dim[axis];
		}
	} else {
		// Otherwise, we need to check if it is permute. For permute, we cannot do alias directly.
		// We need to first materialize the permute and then run reshape on top of it, otherwise it will be wrong.
		int old_stride[CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_tensor_symbol_alias_params(graph, inputs[0], 0, old_stride);
		// We identify permute by checking if the stride is not in descending order.
		// This also covered "permute" through reshape, rather than using ccv_cnnp_permute directly.
		int i, no_permute = 1;
		for (i = 1; no_permute && i < nd; i++)
			if (old_stride[i - 1] < old_stride[i])
				no_permute = 0;
		if (no_permute)
		{ // Just straightforward reshape if there is no no permute.
			for (i = 0; i < output_size; i++)
			{
				outputs[i] = ccv_nnc_tensor_symbol_alias_new(graph, inputs[0], ofs, old_stride, output_params, 0);
				ofs[axis] += output_params.dim[axis];
			}
		} else {
			// Otherwise, we first do format transform to plain tensor and then do reshape.
			ccv_nnc_tensor_symbol_t permuted = ccv_nnc_tensor_symbol_new(graph, input_params, 0);
			ccv_nnc_graph_exec_symbol_new(graph, CMD_FORMAT_TRANSFORM_FORWARD(), TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(permuted), "reshape");
			for (i = 0; i < output_size; i++)
			{
				outputs[i] = ccv_nnc_tensor_symbol_alias_new(graph, permuted, ofs, stride, output_params, 0);
				ofs[axis] += output_params.dim[axis];
			}
		}
	}
}

static ccv_cnnp_model_t* _ccv_cnnp_chunk_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_chunk_isa = {
	.build = _ccv_cnnp_chunk_build,
	.copy = _ccv_cnnp_chunk_copy,
};

ccv_cnnp_model_t* ccv_cnnp_chunk(const int n, const int axis, const char* const name)
{
	assert(n >= 1);
	ccv_cnnp_model_chunk_t* const model_chunk = (ccv_cnnp_model_chunk_t*)cccalloc(1, sizeof(ccv_cnnp_model_chunk_t) + sizeof(ccv_nnc_tensor_symbol_t) * (n - 1));
	model_chunk->super.isa = &ccv_cnnp_chunk_isa;
	model_chunk->super.input_size = 1;
	model_chunk->super.outputs = model_chunk->outputs;
	model_chunk->super.output_size = n;
	model_chunk->axis = axis;
	ccv_cnnp_model_copy_name(&model_chunk->super, name);
	return (ccv_cnnp_model_t*)model_chunk;
}

static ccv_cnnp_model_t* _ccv_cnnp_chunk_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_chunk_t* const self = (const ccv_cnnp_model_chunk_t*)super;
	return ccv_cnnp_chunk(self->super.output_size, self->axis, self->super.name);
}

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int format;
	int dim[CCV_NNC_MAX_DIM_ALLOC];
	int ofs[CCV_NNC_MAX_DIM_ALLOC];
	int stride[CCV_NNC_MAX_DIM_ALLOC];
} ccv_cnnp_model_reshape_t;

static void _ccv_cnnp_reshape_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_reshape_t* const self = (ccv_cnnp_model_reshape_t*)super;
	if (CCV_CLI_OUTPUT_LEVEL_IS(CCV_CLI_VERBOSE))
	{
		PRINT(CCV_CLI_VERBOSE, "[cnnp_reshape_build] 1. dim: (%d", self->dim[0]);
		int i;
		for (i = 1; i < CCV_NNC_MAX_DIM_ALLOC && self->dim[i] > 0; i++)
			PRINT(CCV_CLI_VERBOSE, ", %d", self->dim[i]);
		const int count = i;
		PRINT(CCV_CLI_VERBOSE, "), ofs: (%d", self->ofs[0]);
		for (i = 1; i < count; i++)
			PRINT(CCV_CLI_VERBOSE, ", %d", self->ofs[i]);
		PRINT(CCV_CLI_VERBOSE, "), stride: (%d", self->stride[0]);
		for (i = 1; i < count; i++)
			PRINT(CCV_CLI_VERBOSE, ", %d", self->stride[i]);
		PRINT(CCV_CLI_VERBOSE, ")\n");
	}
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	if (params.dim[0] == 0)
	{
		int ofs[CCV_NNC_MAX_DIM_ALLOC] = {};
		int stride[CCV_NNC_MAX_DIM_ALLOC] = {};
		if (ccv_nnc_tensor_symbol_alias_params(graph, inputs[0], ofs, stride) < 0)
			ccv_nnc_tensor_get_stride(params.dim, stride);
		outputs[0] = ccv_nnc_tensor_symbol_alias_new(graph, inputs[0], ofs, stride, params, 0);
		return;
	}
	int dim[CCV_NNC_MAX_DIM_ALLOC];
	memcpy(dim, self->dim, sizeof(dim));
	int i, auto_idx = -1;
	size_t known = 1;
	const size_t tensor_count = ccv_nnc_tensor_count(params);
	for (i = 0; i < CCV_NNC_MAX_DIM_ALLOC && dim[i]; i++)
		if (dim[i] == -1)
			auto_idx = i;
		else
			known *= dim[i];
	if (auto_idx >= 0)
	{
		assert(known > 0 && tensor_count % known == 0);
		dim[auto_idx] = tensor_count / known;
	}
	if (CCV_CLI_OUTPUT_LEVEL_IS(CCV_CLI_VERBOSE))
	{
		PRINT(CCV_CLI_VERBOSE, "[cnnp_reshape_build] 2. input: (%d", params.dim[0]);
		int i;
		for (i = 1; i < CCV_NNC_MAX_DIM_ALLOC && params.dim[i] > 0; i++)
			PRINT(CCV_CLI_VERBOSE, ", %d", params.dim[i]);
		PRINT(CCV_CLI_VERBOSE, ")\n");
	}
	assert(ccv_nnc_dimension_count(dim) <= ccv_nnc_tensor_count(params));
	ccv_nnc_tensor_symbol_t to = ccv_nnc_tensor_symbol_alias_to(graph, inputs[0]);
	int stride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
	if (to.d == CCV_NNC_NO_TENSOR_SYMBOL) // If we are not reshape an alias, it is straightforward.
	{
		memcpy(params.dim, dim, sizeof(params.dim));
		int* stride;
		if (self->stride[0] == 0)
		{
			ccv_nnc_tensor_get_stride(dim, stride_from_dim);
			stride = stride_from_dim;
		} else
			stride = self->stride;
		if (self->format > 0)
			params.format = self->format;
		outputs[0] = ccv_nnc_tensor_symbol_alias_new(graph, inputs[0], self->ofs, stride, params, 0);
	} else {
		// Otherwise, we need to check if it is permute. For permute, we cannot do alias directly.
		// We need to first materialize the permute and then run reshape on top of it, otherwise it will be wrong.
		int old_ofs[CCV_NNC_MAX_DIM_ALLOC];
		int old_stride[CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_tensor_symbol_alias_params(graph, inputs[0], old_ofs, old_stride);
		// We identify permute by checking if the stride is not in descending order.
		// This also covered "permute" through reshape, rather than using ccv_cnnp_permute directly.
		const int nd = ccv_nnc_tensor_nd(params.dim);
		const int new_nd = ccv_nnc_tensor_nd(dim);
		int i, no_permute = 1;
		// If the new dim has different nd, or we actually have a stride, we need to check if it is no permute or not.
		if (new_nd != nd || (self->stride[0] != 0 && memcmp(self->stride, old_stride, sizeof(self->stride))))
			for (i = 1; no_permute && i < nd; i++)
				if (old_stride[i - 1] < old_stride[i])
					no_permute = 0;
		if (no_permute)
		{ // Just straightforward reshape if there is no no permute.
			memcpy(params.dim, dim, sizeof(params.dim));
			int* stride;
			if (self->stride[0] == 0)
			{
				if (new_nd != nd) // Cannot use old stride.
				{
					ccv_nnc_tensor_get_stride(dim, stride_from_dim);
					stride = stride_from_dim;
				} else
					stride = old_stride;
			} else
				stride = self->stride;
			if (self->format > 0)
				params.format = self->format;
			// tensor_symbol_alias_new flattens an alias to its root tensor. Preserve the
			// parent view's starting position, expressing it in the new strides if needed.
			const int* ofs = self->ofs;
			int new_ofs[CCV_NNC_MAX_DIM_ALLOC];
			if (new_nd == nd && memcmp(stride, old_stride, sizeof(old_stride)) == 0)
			{
				for (i = 0; i < CCV_NNC_MAX_DIM_ALLOC; i++)
					new_ofs[i] = old_ofs[i] + self->ofs[i];
				ofs = new_ofs;
			} else {
				size_t offset = 0;
				for (i = 0; i < nd; i++)
					offset += (size_t)old_ofs[i] * old_stride[i];
				memcpy(new_ofs, self->ofs, sizeof(new_ofs));
				for (i = 0; i < new_nd; i++)
				{
					assert(stride[i] > 0);
					assert(offset / stride[i] <= INT_MAX - self->ofs[i]);
					new_ofs[i] += (int)(offset / stride[i]);
					offset %= stride[i];
				}
				// The caller must copy explicitly if the new strides cannot represent the offset.
				assert(offset == 0);
				ofs = new_ofs;
			}
			outputs[0] = ccv_nnc_tensor_symbol_alias_new(graph, inputs[0], ofs, stride, params, 0);
		} else {
			// Otherwise, we first do format transform to plain tensor and then do reshape.
			ccv_nnc_tensor_symbol_t permuted = ccv_nnc_tensor_symbol_new(graph, params, 0);
			ccv_nnc_graph_exec_symbol_new(graph, CMD_FORMAT_TRANSFORM_FORWARD(), TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(permuted), "reshape");
			memcpy(params.dim, dim, sizeof(params.dim));
			int* stride;
			if (self->stride[0] == 0)
			{
				ccv_nnc_tensor_get_stride(dim, stride_from_dim);
				stride = stride_from_dim;
			} else
				stride = self->stride;
			if (self->format > 0)
				params.format = self->format;
			// And then we create alias against the permuted one.
			outputs[0] = ccv_nnc_tensor_symbol_alias_new(graph, permuted, self->ofs, stride, params, 0);
		}
	}
}

static ccv_cnnp_model_t* _ccv_cnnp_reshape_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_reshape_isa = {
	.build = _ccv_cnnp_reshape_build,
	.copy = _ccv_cnnp_reshape_copy,
};

ccv_cnnp_model_t* ccv_cnnp_reshape(const int format, const int dim[CCV_NNC_MAX_DIM_ALLOC], const int ofs[CCV_NNC_MAX_DIM_ALLOC], const int stride[CCV_NNC_MAX_DIM_ALLOC], const char* const name)
{
	ccv_cnnp_model_reshape_t* const model_reshape = (ccv_cnnp_model_reshape_t*)cccalloc(1, sizeof(ccv_cnnp_model_reshape_t));
	model_reshape->super.isa = &ccv_cnnp_reshape_isa;
	model_reshape->super.input_size = 1;
	model_reshape->super.outputs = &model_reshape->output;
	model_reshape->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_reshape->super, name);
	model_reshape->format = format;
	memcpy(model_reshape->dim, dim, sizeof(model_reshape->dim));
	memcpy(model_reshape->ofs, ofs, sizeof(model_reshape->ofs));
	if (stride[0] != 0)
		memcpy(model_reshape->stride, stride, sizeof(model_reshape->stride));
	return (ccv_cnnp_model_t*)model_reshape;
}

static ccv_cnnp_model_t* _ccv_cnnp_reshape_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_reshape_t* const self = (const ccv_cnnp_model_reshape_t*)super;
	return ccv_cnnp_reshape(self->format, self->dim, self->ofs, self->stride, self->super.name);
}

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int type;
	int begin[CCV_NNC_MAX_DIM_ALLOC];
	int end[CCV_NNC_MAX_DIM_ALLOC];
} ccv_cnnp_model_pad_t;

static void _ccv_cnnp_pad_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_pad_t* const self = (ccv_cnnp_model_pad_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_pad_build] -\n");
	const ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const int nd = ccv_nnc_tensor_nd(input_params.dim);
	ccv_nnc_tensor_param_t params = input_params;
	int i;
	for (i = 0 ; i < nd; i++)
		params.dim[i] += self->begin[i] + self->end[i];
	const ccv_nnc_tensor_symbol_t padded = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_cmd_t pad = CMD_PAD_FORWARD(self->type, (), ());
	memcpy(pad.info.size.dim, self->begin, sizeof(pad.info.size.dim));
	memcpy(pad.info.pad.end, self->end, sizeof(pad.info.pad.end));
	ccv_nnc_graph_exec_symbol_new(graph, pad, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(padded), "pad");
	outputs[0] = padded;
}

static ccv_cnnp_model_t* _ccv_cnnp_pad_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_pad_isa = {
	.build = _ccv_cnnp_pad_build,
	.copy = _ccv_cnnp_pad_copy,
};

ccv_cnnp_model_t* ccv_cnnp_pad(const int type, const int begin[CCV_NNC_MAX_DIM_ALLOC], const int end[CCV_NNC_MAX_DIM_ALLOC], const char* const name)
{
	ccv_cnnp_model_pad_t* const model_pad = (ccv_cnnp_model_pad_t*)cccalloc(1, sizeof(ccv_cnnp_model_pad_t));
	model_pad->super.isa = &ccv_cnnp_pad_isa;
	model_pad->super.input_size = 1;
	model_pad->super.outputs = &model_pad->output;
	model_pad->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_pad->super, name);
	model_pad->type = type;
	memcpy(model_pad->begin, begin, sizeof(model_pad->begin));
	memcpy(model_pad->end, end, sizeof(model_pad->end));
	return (ccv_cnnp_model_t*)model_pad;
}

static ccv_cnnp_model_t* _ccv_cnnp_pad_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_pad_t* const self = (const ccv_cnnp_model_pad_t*)super;
	return ccv_cnnp_pad(self->type, self->begin, self->end, self->super.name);
}

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_identity_t;

static void _ccv_cnnp_identity_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	assert(input_size == 1);
	assert(output_size == 1);
	PRINT(CCV_CLI_VERBOSE, "[cnnp_identity_build] -\n");
	outputs[0] = inputs[0];
}

static ccv_cnnp_model_t* _ccv_cnnp_identity_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_identity_isa = {
	.build = _ccv_cnnp_identity_build,
	.copy = _ccv_cnnp_identity_copy,
};

ccv_cnnp_model_t* ccv_cnnp_identity(const char* const name)
{
	ccv_cnnp_model_identity_t* const model_identity = (ccv_cnnp_model_identity_t*)cccalloc(1, sizeof(ccv_cnnp_model_identity_t));
	model_identity->super.isa = &ccv_cnnp_identity_isa;
	model_identity->super.input_size = 1;
	model_identity->super.outputs = &model_identity->output;
	model_identity->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_identity->super, name);
	return (ccv_cnnp_model_t*)model_identity;
}

static ccv_cnnp_model_t* _ccv_cnnp_identity_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_identity_t* const self = (const ccv_cnnp_model_identity_t*)super;
	return ccv_cnnp_identity(self->super.name);
}

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int index[CCV_NNC_MAX_DIM_ALLOC];
} ccv_cnnp_model_permute_t;

static void _ccv_cnnp_permute_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_permute_t* const self = (ccv_cnnp_model_permute_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_permute_build] -\n");
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_symbol_t to = ccv_nnc_tensor_symbol_alias_to(graph, inputs[0]);
	const int nd = ccv_nnc_tensor_nd(params.dim);
	int input_dim[CCV_NNC_MAX_DIM_ALLOC];
	memcpy(input_dim, params.dim, sizeof(params.dim));
	int input_stride[CCV_NNC_MAX_DIM_ALLOC] = {};
	int output_stride[CCV_NNC_MAX_DIM_ALLOC] = {};
	if (to.d == CCV_NNC_NO_TENSOR_SYMBOL) // If it is not an alias. Find stride and permute.
	{
		ccv_nnc_tensor_get_stride(input_dim, input_stride);
		int i;
		for (i = 0; i < nd; i++)
		{
			const int idx = self->index[i];
			assert(idx >= 0 && idx < nd);
			params.dim[i] = input_dim[idx];
			output_stride[i] = input_stride[idx];
		}
		outputs[0] = ccv_nnc_tensor_symbol_alias_new(graph, inputs[0], ccv_nnc_no_ofs, output_stride, params, 0);
	} else {
		// if it is an alias, we can get the stride from it and use that.
		int input_ofs[CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_tensor_symbol_alias_params(graph, inputs[0], input_ofs, input_stride);
		assert(input_stride[0] != 0);
		int output_ofs[CCV_NNC_MAX_DIM_ALLOC] = {};
		int i;
		for (i = 0; i < nd; i++)
		{
			const int idx = self->index[i];
			assert(idx >= 0 && idx < nd);
			params.dim[i] = input_dim[idx];
			output_stride[i] = input_stride[idx];
			output_ofs[i] = input_ofs[idx];
		}
		outputs[0] = ccv_nnc_tensor_symbol_alias_new(graph, inputs[0], output_ofs, output_stride, params, 0);
	}
}

static ccv_cnnp_model_t* _ccv_cnnp_permute_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_permute_isa = {
	.build = _ccv_cnnp_permute_build,
	.copy = _ccv_cnnp_permute_copy,
};

ccv_cnnp_model_t* ccv_cnnp_permute(const int index[CCV_NNC_MAX_DIM_ALLOC], const char* const name)
{
	ccv_cnnp_model_permute_t* const model_permute = (ccv_cnnp_model_permute_t*)cccalloc(1, sizeof(ccv_cnnp_model_permute_t));
	model_permute->super.isa = &ccv_cnnp_permute_isa;
	model_permute->super.input_size = 1;
	model_permute->super.outputs = &model_permute->output;
	model_permute->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_permute->super, name);
	memcpy(model_permute->index, index, sizeof(model_permute->index));
	return (ccv_cnnp_model_t*)model_permute;
}

static ccv_cnnp_model_t* _ccv_cnnp_permute_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_permute_t* const self = (const ccv_cnnp_model_permute_t*)super;
	return ccv_cnnp_permute(self->index, self->super.name);
}

typedef struct {
	ccv_cnnp_model_t super;
	int index;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_extract_t;

static void _ccv_cnnp_extract_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	assert(output_size == 1);
	ccv_cnnp_model_extract_t* const self = (ccv_cnnp_model_extract_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_extract_build] index: %d\n", self->index);
	outputs[0] = inputs[self->index];
}

static ccv_cnnp_model_t* _ccv_cnnp_extract_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_extract_isa = {
	.build = _ccv_cnnp_extract_build,
	.copy = _ccv_cnnp_extract_copy,
};

ccv_cnnp_model_t* ccv_cnnp_extract(const int index, const char* const name)
{
	ccv_cnnp_model_extract_t* const model_extract = (ccv_cnnp_model_extract_t*)cccalloc(1, sizeof(ccv_cnnp_model_extract_t));
	model_extract->index = index;
	model_extract->super.isa = &ccv_cnnp_extract_isa;
	model_extract->super.input_size = 0;
	model_extract->super.outputs = &model_extract->output;
	model_extract->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_extract->super, name);
	return (ccv_cnnp_model_t*)model_extract;
}

static ccv_cnnp_model_t* _ccv_cnnp_extract_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_extract_t* const self = (ccv_cnnp_model_extract_t*)super;
	return ccv_cnnp_extract(self->index, self->super.name);
}

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_flatten_t;

static void _ccv_cnnp_flatten_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_flatten_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params = params;
	memset(output_params.dim, 0, sizeof(output_params.dim));
	output_params.dim[0] = ccv_nnc_tensor_get_n(params);
	assert(output_params.dim[0] > 0);
	output_params.dim[1] = ccv_nnc_tensor_count(params) / output_params.dim[0];
	int stride[CCV_NNC_MAX_DIM_ALLOC] = {};
	ccv_nnc_tensor_get_stride(output_params.dim, stride);
	outputs[0] = ccv_nnc_tensor_symbol_alias_new(graph, inputs[0], DIM_ALLOC(), stride, output_params, 0);
}

static ccv_cnnp_model_t* _ccv_cnnp_flatten_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_flatten_isa = {
	.build = _ccv_cnnp_flatten_build,
	.copy = _ccv_cnnp_flatten_copy,
};

ccv_cnnp_model_t* ccv_cnnp_flatten(const char* const name)
{
	ccv_cnnp_model_flatten_t* const model_flatten = (ccv_cnnp_model_flatten_t*)cccalloc(1, sizeof(ccv_cnnp_model_flatten_t));
	model_flatten->super.isa = &ccv_cnnp_flatten_isa;
	model_flatten->super.input_size = 1;
	model_flatten->super.outputs = &model_flatten->output;
	model_flatten->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_flatten->super, name);
	return (ccv_cnnp_model_t*)model_flatten;
}

static ccv_cnnp_model_t* _ccv_cnnp_flatten_copy(const ccv_cnnp_model_t* const self, void* const context)
{
	return ccv_cnnp_flatten(self->name);
}

// MARK - Batch Norm Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t bias;
	ccv_nnc_tensor_symbol_t scale;
	ccv_nnc_graph_exec_symbol_t batch_norm;
	ccv_nnc_cmd_param_t params;
	ccv_array_t* zero_inits;
	ccv_array_t* retainables;
} ccv_cnnp_model_batch_norm_t;

static void _ccv_cnnp_batch_norm_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_batch_norm_t* const self = (ccv_cnnp_model_batch_norm_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_batch_norm_build] -\n");
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const int nd = ccv_nnc_tensor_nd(params.dim);
	ccv_nnc_tensor_param_t bias_params = params;
	memset(bias_params.dim, 0, sizeof(bias_params.dim));
	// If the accuracy is not enough, bump it to 32-bit floating point.
	if (bias_params.datatype != CCV_32F && bias_params.datatype != CCV_64F)
		bias_params.datatype = CCV_32F;
	bias_params.dim[0] = nd > 1 ? ccv_nnc_tensor_get_c(params) : params.dim[0];
	const ccv_nnc_tensor_symbol_t output = ccv_nnc_tensor_symbol_new(graph, params, 0);
	// Both scale and bias are shared between if this model is reused.
	if (!self->scale.graph)
		self->scale = ccv_nnc_tensor_symbol_new(graph, bias_params, "scale");
	if (!self->bias.graph)
		self->bias = ccv_nnc_tensor_symbol_new(graph, bias_params, "bias");
	const ccv_nnc_tensor_symbol_t scale = ccv_cnnp_model_get_symbol(super, self->scale);
	const ccv_nnc_tensor_symbol_t bias = ccv_cnnp_model_get_symbol(super, self->bias);
	const ccv_nnc_tensor_symbol_t mean = ccv_nnc_tensor_symbol_new(graph, bias_params, "mean");
	const ccv_nnc_tensor_symbol_t var = ccv_nnc_tensor_symbol_new(graph, bias_params, "var");
	// Otherwise, notice mean, var, saved_mean, saved_inv_std are not reused.
	if (!self->zero_inits)
		self->zero_inits = ccv_array_new(sizeof(ccv_nnc_tensor_symbol_t), 0, 0);
	ccv_array_push(self->zero_inits, &mean);
	ccv_array_push(self->zero_inits, &var);
	const ccv_nnc_tensor_symbol_t out_mean = ccv_nnc_tensor_symbol_new(graph, bias_params, "out_mean");
	const ccv_nnc_tensor_symbol_t out_var = ccv_nnc_tensor_symbol_new(graph, bias_params, "out_var");
	if (!self->retainables)
		self->retainables = ccv_array_new(sizeof(ccv_nnc_tensor_symbol_t), 0, 0);
	ccv_array_push(self->retainables, &out_mean);
	ccv_array_push(self->retainables, &out_var);
	const ccv_nnc_tensor_symbol_t saved_mean = ccv_nnc_tensor_symbol_new(graph, bias_params, "saved_mean");
	const ccv_nnc_tensor_symbol_t saved_inv_std = ccv_nnc_tensor_symbol_new(graph, bias_params, "saved_inv_std");
	const int hw = ccv_nnc_tensor_hw(params, ccv_nnc_tensor_nd(params.dim), CCV_NNC_MAX_DIM);
	ccv_nnc_cmd_param_t batch_norm = self->params;
	batch_norm.bnorm.count = hw >= 0 ? CCV_NNC_MAX_DIM + 1 : 1;
	int i;
	batch_norm.bnorm.axis[0] = (params.format == CCV_TENSOR_FORMAT_CHWN) ? 3 : 0;
	if (hw >= 0)
		for (i = 0; i < CCV_NNC_MAX_DIM; i++)
			batch_norm.bnorm.axis[i + 1] = i + hw;
	self->params = batch_norm;
	self->batch_norm = ccv_nnc_graph_exec_symbol_new(graph, ccv_nnc_cmd(CCV_NNC_BATCH_NORM_FORWARD, 0, batch_norm, 0), TENSOR_SYMBOL_LIST(inputs[0], scale, bias, mean, var), TENSOR_SYMBOL_LIST(output, out_mean, out_var, saved_mean, saved_inv_std), "batch_norm");
	outputs[0] = output;
}

static void _ccv_cnnp_batch_norm_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_batch_norm_t* const self = (ccv_cnnp_model_batch_norm_t*)super;
	if (self->scale.graph)
		initializer(context, CMD_RANDOM_UNIFORM_FORWARD(0, 1), ccv_nnc_no_hint, 0, 0, self->scale);
	if (self->bias.graph)
		initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->bias);
	int i;
	if (self->zero_inits)
		for (i = 0; i < self->zero_inits->rnum; i++)
			initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, *(ccv_nnc_tensor_symbol_t*)ccv_array_get(self->zero_inits, i));
}

static void _ccv_cnnp_batch_norm_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_batch_norm_t* const self = (ccv_cnnp_model_batch_norm_t*)super;
	if (self->scale.graph)
		add_to_array(parameters, self->scale, is_trainable);
	if (self->bias.graph)
		add_to_array(parameters, self->bias, is_trainable);
}

static void _ccv_cnnp_batch_norm_add_to_output(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const outputs)
{
	ccv_cnnp_model_batch_norm_t* const self = (ccv_cnnp_model_batch_norm_t*)super;
	int i;
	if (self->retainables)
		for (i = 0; i < self->retainables->rnum; i++)
		{
			const ccv_nnc_tensor_symbol_t symbol = *(ccv_nnc_tensor_symbol_t*)ccv_array_get(self->retainables, i);
			add_to_array(outputs, symbol, 0);
		}
}

static void _ccv_cnnp_batch_norm_set_is_test(ccv_cnnp_model_t* const super, const int is_test, const ccv_cnnp_cmd_updater_f updater, void* const context)
{
	ccv_cnnp_model_batch_norm_t* const self = (ccv_cnnp_model_batch_norm_t*)super;
	if (self->batch_norm.graph)
	{
		self->params.bnorm.is_test = is_test;
		updater(context, self->batch_norm, ccv_nnc_cmd(CCV_NNC_BATCH_NORM_FORWARD, 0, self->params, 0), ccv_nnc_no_hint);
	}
}

static void _ccv_cnnp_batch_norm_deinit(ccv_cnnp_model_t* const super)
{
	ccv_cnnp_model_batch_norm_t* const self = (ccv_cnnp_model_batch_norm_t*)super;
	if (self->zero_inits)
		ccv_array_free(self->zero_inits);
	if (self->retainables)
		ccv_array_free(self->retainables);
}

static ccv_cnnp_model_t* _ccv_cnnp_batch_norm_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_batch_norm_isa = {
	.build = _ccv_cnnp_batch_norm_build,
	.init_states = _ccv_cnnp_batch_norm_init_states,
	.add_to_parameter = _ccv_cnnp_batch_norm_add_to_parameter,
	.add_to_output = _ccv_cnnp_batch_norm_add_to_output,
	.copy = _ccv_cnnp_batch_norm_copy,
	.set_is_test = _ccv_cnnp_batch_norm_set_is_test,
	.deinit = _ccv_cnnp_batch_norm_deinit,
};

ccv_cnnp_model_t* ccv_cnnp_batch_norm(const float momentum, const float epsilon, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_batch_norm_t* const model_batch_norm = (ccv_cnnp_model_batch_norm_t*)cccalloc(1, sizeof(ccv_cnnp_model_batch_norm_t));
	model_batch_norm->super.isa = &ccv_cnnp_batch_norm_isa;
	model_batch_norm->super.input_size = 1;
	model_batch_norm->super.outputs = &model_batch_norm->output;
	model_batch_norm->super.output_size = 1;
	model_batch_norm->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_batch_norm->super, name);
	model_batch_norm->scale.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_batch_norm->scale.graph = 0;
	model_batch_norm->bias.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_batch_norm->bias.graph = 0;
	model_batch_norm->params.bnorm.momentum = momentum;
	model_batch_norm->params.bnorm.epsilon = epsilon;
	return (ccv_cnnp_model_t*)model_batch_norm;
}

static ccv_cnnp_model_t* _ccv_cnnp_batch_norm_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_batch_norm_t* const self = (const ccv_cnnp_model_batch_norm_t*)super;
	return ccv_cnnp_batch_norm(self->params.bnorm.momentum, self->params.bnorm.epsilon, self->super.is_trainable, self->super.name);
}

// MARK - Convolution Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t weights;
	ccv_nnc_tensor_symbol_t bias;
	int groups;
	int filters;
	int kdim[CCV_NNC_MAX_DIM_ALLOC];
	int dilation[CCV_NNC_MAX_DIM_ALLOC];
	int no_bias;
	int format;
	ccv_nnc_hint_t hint;
} ccv_cnnp_model_convolution_t;

static void _ccv_cnnp_convolution_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_convolution_t* const self = (ccv_cnnp_model_convolution_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_convolution_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	int i;
	const int k_nd = ccv_nnc_tensor_nd(self->kdim);
	const int nd = k_nd + 2;
	ccv_nnc_tensor_param_t weights_params = params;
	if (self->format)
		weights_params.format = self->format;
	ccv_nnc_tensor_set_n(&weights_params, self->filters);
	const int a_nd = ccv_nnc_tensor_nd(params.dim);
	int c;
	switch (params.format)
	{
		case CCV_TENSOR_FORMAT_NHWC:
			c = params.dim[a_nd - 1];
			break;
		case CCV_TENSOR_FORMAT_NCHW:
			if (a_nd == k_nd + 1)
				c = params.dim[0];
			else
				c = params.dim[a_nd <= 1 ? 0 : 1];
			break;
		case CCV_TENSOR_FORMAT_CHWN:
			c = params.dim[0];
			break;
	}
	assert(c % self->groups == 0);
	ccv_nnc_tensor_set_c(&weights_params, nd, c / self->groups);
	int hw = -1;
	if (weights_params.format == CCV_TENSOR_FORMAT_NHWC || weights_params.format == CCV_TENSOR_FORMAT_CHWN)
		hw = 1;
	else if (weights_params.format == CCV_TENSOR_FORMAT_NCHW)
		hw = 2;
	assert(hw >= 0);
	for (i = 0; i < k_nd; i++)
		weights_params.dim[i + hw] = self->kdim[i];
	if (!self->weights.graph)
		self->weights = ccv_nnc_tensor_symbol_new(graph, weights_params, "weights");
	assert(self->weights.graph == graph);
	const ccv_nnc_tensor_symbol_t weights = ccv_cnnp_model_get_symbol(super, self->weights);
	ccv_nnc_tensor_param_t bias_params = params;
	if (self->format)
		bias_params.format = self->format;
	memset(bias_params.dim, 0, sizeof(bias_params.dim));
	bias_params.dim[0] = self->filters;
	ccv_nnc_cmd_t cmd = CMD_CONVOLUTION_FORWARD(self->groups, self->filters);
	for (i = 0; i < k_nd; i++)
		cmd.info.size.dim[i] = self->kdim[i];
	cmd.info.size.dim[k_nd] = c;
	memcpy(cmd.info.convolution.dilation, self->dilation, sizeof(self->dilation));
	ccv_nnc_tensor_param_t output_params;
	// Dilate weight size based on the dilation factor.
	for (i = 0; i < k_nd; i++)
		weights_params.dim[i + hw] = (self->kdim[i] - 1) * ccv_max(self->dilation[i], 1) + 1;
	ccv_nnc_hint_tensor_auto(cmd, (ccv_nnc_tensor_param_t []){
			params,
			weights_params,
			bias_params,
		}, 3, self->hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_t convolution;
	if (self->no_bias)
		convolution = ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], weights), TENSOR_SYMBOL_LIST(output), "convolution");
	else {
		if (!self->bias.graph)
			self->bias = ccv_nnc_tensor_symbol_new(graph, bias_params, "bias");
		const ccv_nnc_tensor_symbol_t bias = ccv_cnnp_model_get_symbol(super, self->bias);
		convolution = ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], weights, bias), TENSOR_SYMBOL_LIST(output), "convolution");
	}
	ccv_nnc_graph_exec_symbol_set_hint(graph, convolution, self->hint);
	outputs[0] = output;
}

static void _ccv_cnnp_convolution_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_convolution_t* const self = (ccv_cnnp_model_convolution_t*)super;
	const ccv_nnc_tensor_param_t weight_params = ccv_nnc_tensor_symbol_params(graph, self->weights);
	const int n = ccv_max(ccv_nnc_tensor_get_n(weight_params), 1);
	const int count = ccv_nnc_tensor_count(weight_params);
	const float std = sqrtf(2) / sqrtf(count / n);
	const float bound = sqrtf(3) * std;
	initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-bound, bound), ccv_nnc_no_hint, 0, 0, self->weights);
	if (self->bias.graph)
		initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->bias);
}

static void _ccv_cnnp_convolution_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_convolution_t* const self = (ccv_cnnp_model_convolution_t*)super;
	add_to_array(parameters, self->weights, is_trainable);
	if (self->bias.graph)
		add_to_array(parameters, self->bias, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_convolution_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_convolution_isa = {
	.build = _ccv_cnnp_convolution_build,
	.init_states = _ccv_cnnp_convolution_init_states,
	.add_to_parameter = _ccv_cnnp_convolution_add_to_parameter,
	.copy = _ccv_cnnp_convolution_copy,
};

ccv_cnnp_model_t* ccv_cnnp_convolution(const int groups, const int filters, const int kdim[CCV_NNC_MAX_DIM_ALLOC], const int dilation[CCV_NNC_MAX_DIM_ALLOC], const int no_bias, ccv_nnc_hint_t hint, const int format, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_convolution_t* const model_convolution = (ccv_cnnp_model_convolution_t*)cccalloc(1, sizeof(ccv_cnnp_model_convolution_t));
	model_convolution->super.isa = &ccv_cnnp_convolution_isa;
	model_convolution->super.input_size = 1;
	model_convolution->super.outputs = &model_convolution->output;
	model_convolution->super.output_size = 1;
	model_convolution->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_convolution->super, name);
	model_convolution->weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_convolution->weights.graph = 0;
	model_convolution->bias.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_convolution->bias.graph = 0;
	model_convolution->groups = groups;
	model_convolution->filters = filters;
	memcpy(model_convolution->kdim, kdim, sizeof(model_convolution->kdim));
	memcpy(model_convolution->dilation, dilation, sizeof(model_convolution->dilation));
	model_convolution->no_bias = no_bias;
	model_convolution->hint = hint;
	model_convolution->format = format;
	return (ccv_cnnp_model_t*)model_convolution;
}

static ccv_cnnp_model_t* _ccv_cnnp_convolution_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_convolution_t* const self = (ccv_cnnp_model_convolution_t*)super;
	return ccv_cnnp_convolution(self->groups, self->filters, self->kdim, self->dilation, self->no_bias, self->hint, self->format, self->super.is_trainable, self->super.name);
}

// MARK - Convolution Transpose Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t weights;
	ccv_nnc_tensor_symbol_t bias;
	int groups;
	int filters;
	int kdim[CCV_NNC_MAX_DIM_ALLOC];
	int dilation[CCV_NNC_MAX_DIM_ALLOC];
	int output_padding;
	int no_bias;
	int format;
	ccv_nnc_hint_t hint;
} ccv_cnnp_model_convolution_transpose_t;

static void _ccv_cnnp_convolution_transpose_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_convolution_transpose_t* const self = (ccv_cnnp_model_convolution_transpose_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_convolution_transpose_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	int i;
	const int nd = CCV_NNC_MAX_DIM + 2;
	ccv_nnc_tensor_param_t weights_params = params;
	if (self->format)
		weights_params.format = self->format;
	const int c = ccv_nnc_tensor_get_c(params);
	ccv_nnc_tensor_set_n(&weights_params, c);
	assert(c % self->groups == 0);
	ccv_nnc_tensor_set_c(&weights_params, nd, self->filters / self->groups);
	const int hw = ccv_nnc_tensor_hw(weights_params, nd, CCV_NNC_MAX_DIM);
	assert(hw >= 0);
	for (i = 0; i < CCV_NNC_MAX_DIM; i++)
		weights_params.dim[i + hw] = self->kdim[i];
	if (!self->weights.graph)
		self->weights = ccv_nnc_tensor_symbol_new(graph, weights_params, "weights");
	assert(self->weights.graph == graph);
	const ccv_nnc_tensor_symbol_t weights = ccv_cnnp_model_get_symbol(super, self->weights);
	ccv_nnc_tensor_param_t bias_params = params;
	if (self->format)
		bias_params.format = self->format;
	memset(bias_params.dim, 0, sizeof(bias_params.dim));
	bias_params.dim[0] = self->filters;
	ccv_nnc_cmd_t cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(self->groups, self->filters, self->output_padding);
	for (i = 0; i < CCV_NNC_MAX_DIM; i++)
		cmd.info.size.dim[i] = self->kdim[i];
	cmd.info.size.dim[CCV_NNC_MAX_DIM] = c;
	memcpy(cmd.info.convolution_transpose.dilation, self->dilation, sizeof(self->dilation));
	ccv_nnc_tensor_param_t output_params;
	// Dilate weight size based on the dilation factor.
	for (i = 0; i < CCV_NNC_MAX_DIM; i++)
		weights_params.dim[i + hw] = (self->kdim[i] - 1) * ccv_max(self->dilation[i], 1) + 1;
	ccv_nnc_hint_tensor_auto(cmd, (ccv_nnc_tensor_param_t []){
			params,
			weights_params,
			bias_params,
		}, 3, self->hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_t convolution_transpose;
	if (self->no_bias)
		convolution_transpose = ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], weights), TENSOR_SYMBOL_LIST(output), "convolution_transpose");
	else {
		if (!self->bias.graph)
			self->bias = ccv_nnc_tensor_symbol_new(graph, bias_params, "bias");
		const ccv_nnc_tensor_symbol_t bias = ccv_cnnp_model_get_symbol(super, self->bias);
		convolution_transpose = ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], weights, bias), TENSOR_SYMBOL_LIST(output), "convolution_transpose");
	}
	ccv_nnc_graph_exec_symbol_set_hint(graph, convolution_transpose, self->hint);
	outputs[0] = output;
}

static void _ccv_cnnp_convolution_transpose_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_convolution_transpose_t* const self = (ccv_cnnp_model_convolution_transpose_t*)super;
	const ccv_nnc_tensor_param_t weight_params = ccv_nnc_tensor_symbol_params(graph, self->weights);
	const int n = ccv_max(ccv_nnc_tensor_get_n(weight_params), 1);
	const int count = ccv_nnc_tensor_count(weight_params);
	const float std = sqrtf(2) / sqrtf(count / n);
	const float bound = sqrtf(3) * std;
	initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-bound, bound), ccv_nnc_no_hint, 0, 0, self->weights);
	if (self->bias.graph)
		initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->bias);
}

static void _ccv_cnnp_convolution_transpose_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_convolution_transpose_t* const self = (ccv_cnnp_model_convolution_transpose_t*)super;
	add_to_array(parameters, self->weights, is_trainable);
	if (self->bias.graph)
		add_to_array(parameters, self->bias, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_convolution_transpose_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_convolution_transpose_isa = {
	.build = _ccv_cnnp_convolution_transpose_build,
	.init_states = _ccv_cnnp_convolution_transpose_init_states,
	.add_to_parameter = _ccv_cnnp_convolution_transpose_add_to_parameter,
	.copy = _ccv_cnnp_convolution_transpose_copy,
};

ccv_cnnp_model_t* ccv_cnnp_convolution_transpose(const int groups, const int filters, const int kdim[CCV_NNC_MAX_DIM_ALLOC], const int dilation[CCV_NNC_MAX_DIM_ALLOC], const int output_padding, const int no_bias, ccv_nnc_hint_t hint, const int format, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_convolution_transpose_t* const model_convolution_transpose = (ccv_cnnp_model_convolution_transpose_t*)cccalloc(1, sizeof(ccv_cnnp_model_convolution_transpose_t));
	model_convolution_transpose->super.isa = &ccv_cnnp_convolution_transpose_isa;
	model_convolution_transpose->super.input_size = 1;
	model_convolution_transpose->super.outputs = &model_convolution_transpose->output;
	model_convolution_transpose->super.output_size = 1;
	model_convolution_transpose->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_convolution_transpose->super, name);
	model_convolution_transpose->weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_convolution_transpose->weights.graph = 0;
	model_convolution_transpose->bias.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_convolution_transpose->bias.graph = 0;
	model_convolution_transpose->groups = groups;
	model_convolution_transpose->filters = filters;
	memcpy(model_convolution_transpose->kdim, kdim, sizeof(model_convolution_transpose->kdim));
	memcpy(model_convolution_transpose->dilation, dilation, sizeof(model_convolution_transpose->dilation));
	model_convolution_transpose->output_padding = output_padding;
	model_convolution_transpose->no_bias = no_bias;
	model_convolution_transpose->hint = hint;
	model_convolution_transpose->format = format;
	return (ccv_cnnp_model_t*)model_convolution_transpose;
}

static ccv_cnnp_model_t* _ccv_cnnp_convolution_transpose_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_convolution_transpose_t* const self = (ccv_cnnp_model_convolution_transpose_t*)super;
	return ccv_cnnp_convolution_transpose(self->groups, self->filters, self->kdim, self->dilation, self->output_padding, self->no_bias, self->hint, self->format, self->super.is_trainable, self->super.name);
}

// MARK - Dense Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t weights;
	ccv_nnc_tensor_symbol_t bias;
	int count;
	int no_bias;
	int flags;
} ccv_cnnp_model_dense_t;

static void _ccv_cnnp_dense_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_dense_t* const self = (ccv_cnnp_model_dense_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_dense_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t weights_params = params;
	memset(weights_params.dim, 0, sizeof(weights_params.dim));
	if (params.dim[0] != 0)
	{
		weights_params.dim[0] = self->count;
		weights_params.dim[1] = params.dim[ccv_nnc_tensor_nd(params.dim) - 1];
	}
	if (!self->weights.graph)
		self->weights = ccv_nnc_tensor_symbol_new(graph, weights_params, "weights");
	assert(self->weights.graph == graph);
	const ccv_nnc_tensor_symbol_t weights = ccv_cnnp_model_get_symbol(super, self->weights);
	ccv_nnc_tensor_param_t bias_params = params;
	memset(bias_params.dim, 0, sizeof(bias_params.dim));
	bias_params.dim[0] = self->count;
	ccv_nnc_cmd_t cmd = {0};
	cmd.cmd = CCV_NNC_GEMM_FORWARD;
	cmd.info.blas.a[0] = 1;
	cmd.info.blas.a[1] = 1;
	cmd.info.blas.transpose_b[0] = 0;
	cmd.info.blas.transpose_b[1] = 1;
	cmd.info.blas.flags = self->flags;
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_hint_tensor_auto(cmd, (ccv_nnc_tensor_param_t []){
			params,
			weights_params,
			bias_params,
		}, 3, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	if (self->no_bias)
		ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], weights), TENSOR_SYMBOL_LIST(output), "dense");
	else {
		if (!self->bias.graph)
			self->bias = ccv_nnc_tensor_symbol_new(graph, bias_params, "bias");
		const ccv_nnc_tensor_symbol_t bias = ccv_cnnp_model_get_symbol(super, self->bias);
		ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], weights, bias), TENSOR_SYMBOL_LIST(output), "dense");
	}
	outputs[0] = output;
}

static void _ccv_cnnp_dense_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_dense_t* const self = (ccv_cnnp_model_dense_t*)super;
	const ccv_nnc_tensor_param_t weight_params = ccv_nnc_tensor_symbol_params(graph, self->weights);
	const int c = weight_params.dim[1];
	const float std = sqrtf(2) / sqrtf(c);
	const float bound = sqrtf(3) * std;
	initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-bound, bound), ccv_nnc_no_hint, 0, 0, self->weights);
	if (self->bias.graph)
		initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->bias);
}

static void _ccv_cnnp_dense_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_dense_t* const self = (ccv_cnnp_model_dense_t*)super;
	add_to_array(parameters, self->weights, is_trainable);
	if (self->bias.graph)
		add_to_array(parameters, self->bias, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_dense_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_dense_isa = {
	.build = _ccv_cnnp_dense_build,
	.init_states = _ccv_cnnp_dense_init_states,
	.add_to_parameter = _ccv_cnnp_dense_add_to_parameter,
	.copy = _ccv_cnnp_dense_copy,
};

ccv_cnnp_model_t* ccv_cnnp_dense(const int count, const int no_bias, const int flags, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_dense_t* const model_dense = (ccv_cnnp_model_dense_t*)cccalloc(1, sizeof(ccv_cnnp_model_dense_t));
	model_dense->super.isa = &ccv_cnnp_dense_isa;
	model_dense->super.input_size = 1;
	model_dense->super.outputs = &model_dense->output;
	model_dense->super.output_size = 1;
	model_dense->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_dense->super, name);
	model_dense->weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_dense->weights.graph = 0;
	model_dense->bias.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_dense->bias.graph = 0;
	model_dense->count = count;
	model_dense->no_bias = no_bias;
	model_dense->flags = flags;
	return (ccv_cnnp_model_t*)model_dense;
}

static ccv_cnnp_model_t* _ccv_cnnp_dense_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_dense_t* const self = (const ccv_cnnp_model_dense_t*)super;
	return ccv_cnnp_dense(self->count, self->no_bias, self->flags, self->super.is_trainable, self->super.name);
}

// MARK - Pool Layers

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int kdim[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_hint_t hint;
} ccv_cnnp_model_pool_t;

static void _ccv_cnnp_max_pool_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_pool_t* const self = (ccv_cnnp_model_pool_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_max_pool_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const int hw = ccv_nnc_tensor_hw(params, ccv_nnc_tensor_nd(params.dim), CCV_NNC_MAX_DIM);
	ccv_nnc_cmd_t cmd;
	if (hw >= 0 && self->kdim[0] == 0 && self->kdim[1] == 0)
		cmd = CMD_MAX_POOL_FORWARD(params.dim[hw], params.dim[hw + 1]);
	else
		cmd = CMD_MAX_POOL_FORWARD(self->kdim[0], self->kdim[1]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_hint_tensor_auto(cmd, &params, 1, self->hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t pool_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	const ccv_nnc_graph_exec_symbol_t exec = ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(pool_output), "max_pool");
	ccv_nnc_graph_exec_symbol_set_hint(graph, exec, self->hint);
	outputs[0] = pool_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_max_pool_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_max_pool_isa = {
	.build = _ccv_cnnp_max_pool_build,
	.copy = _ccv_cnnp_max_pool_copy,
};

ccv_cnnp_model_t* ccv_cnnp_max_pool(const int kdim[CCV_NNC_MAX_DIM_ALLOC], const ccv_nnc_hint_t hint, const char* const name)
{
	ccv_cnnp_model_pool_t* const model_pool = (ccv_cnnp_model_pool_t*)cccalloc(1, sizeof(ccv_cnnp_model_pool_t));
	model_pool->super.isa = &ccv_cnnp_max_pool_isa;
	model_pool->super.input_size = 1;
	model_pool->super.outputs = &model_pool->output;
	model_pool->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_pool->super, name);
	memcpy(model_pool->kdim, kdim, sizeof(model_pool->kdim));
	model_pool->hint = hint;
	return (ccv_cnnp_model_t*)model_pool;
}

static ccv_cnnp_model_t* _ccv_cnnp_max_pool_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_pool_t* const self = (const ccv_cnnp_model_pool_t*)super;
	return ccv_cnnp_max_pool(self->kdim, self->hint, self->super.name);
}

static void _ccv_cnnp_average_pool_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_pool_t* const self = (ccv_cnnp_model_pool_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_average_pool_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const int hw = ccv_nnc_tensor_hw(params, ccv_nnc_tensor_nd(params.dim), CCV_NNC_MAX_DIM);
	ccv_nnc_cmd_t cmd;
	if (hw >= 0 && self->kdim[0] == 0 && self->kdim[1] == 0)
		cmd = CMD_AVERAGE_POOL_FORWARD(params.dim[hw], params.dim[hw + 1]);
	else
		cmd = CMD_AVERAGE_POOL_FORWARD(self->kdim[0], self->kdim[1]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_hint_tensor_auto(cmd, &params, 1, self->hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t pool_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	const ccv_nnc_graph_exec_symbol_t exec = ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(pool_output), "average_pool");
	ccv_nnc_graph_exec_symbol_set_hint(graph, exec, self->hint);
	outputs[0] = pool_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_average_pool_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_average_pool_isa = {
	.build = _ccv_cnnp_average_pool_build,
	.copy = _ccv_cnnp_average_pool_copy,
};

ccv_cnnp_model_t* ccv_cnnp_average_pool(const int kdim[CCV_NNC_MAX_DIM_ALLOC], const ccv_nnc_hint_t hint, const char* const name)
{
	ccv_cnnp_model_pool_t* const model_pool = (ccv_cnnp_model_pool_t*)cccalloc(1, sizeof(ccv_cnnp_model_pool_t));
	model_pool->super.isa = &ccv_cnnp_average_pool_isa;
	model_pool->super.input_size = 1;
	model_pool->super.outputs = &model_pool->output;
	model_pool->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_pool->super, name);
	memcpy(model_pool->kdim, kdim, sizeof(model_pool->kdim));
	model_pool->hint = hint;
	return (ccv_cnnp_model_t*)model_pool;
}

static ccv_cnnp_model_t* _ccv_cnnp_average_pool_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_pool_t* const self = (const ccv_cnnp_model_pool_t*)super;
	return ccv_cnnp_average_pool(self->kdim, self->hint, self->super.name);
}

// MARK - RELU Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_relu_t;

static void _ccv_cnnp_relu_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_relu_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t relu = CMD_RELU_FORWARD();
	ccv_nnc_hint_tensor_auto(relu, (ccv_nnc_tensor_param_t []){
			params,
		}, 1, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t relu_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, relu, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(relu_output), "relu");
	outputs[0] = relu_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_relu_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_relu_isa = {
	.build = _ccv_cnnp_relu_build,
	.copy = _ccv_cnnp_relu_copy,
};

ccv_cnnp_model_t* ccv_cnnp_relu(const char* const name)
{
	ccv_cnnp_model_relu_t* const model_relu = (ccv_cnnp_model_relu_t*)cccalloc(1, sizeof(ccv_cnnp_model_relu_t));
	model_relu->super.isa = &ccv_cnnp_relu_isa;
	model_relu->super.input_size = 1;
	model_relu->super.outputs = &model_relu->output;
	model_relu->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_relu->super, name);
	return (ccv_cnnp_model_t*)model_relu;
}

static ccv_cnnp_model_t* _ccv_cnnp_relu_copy(const ccv_cnnp_model_t* const self, void* const context)
{
	return ccv_cnnp_relu(self->name);
}

// MARK - Sigmoid Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_sigmoid_t;

static void _ccv_cnnp_sigmoid_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_sigmoid_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t sigmoid = CMD_SIGMOID_FORWARD();
	ccv_nnc_hint_tensor_auto(sigmoid, (ccv_nnc_tensor_param_t []){
			params,
		}, 1, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t sigmoid_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, sigmoid, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(sigmoid_output), "sigmoid");
	outputs[0] = sigmoid_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_sigmoid_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_sigmoid_isa = {
	.build = _ccv_cnnp_sigmoid_build,
	.copy = _ccv_cnnp_sigmoid_copy,
};

ccv_cnnp_model_t* ccv_cnnp_sigmoid(const char* const name)
{
	ccv_cnnp_model_sigmoid_t* const model_sigmoid = (ccv_cnnp_model_sigmoid_t*)cccalloc(1, sizeof(ccv_cnnp_model_sigmoid_t));
	model_sigmoid->super.isa = &ccv_cnnp_sigmoid_isa;
	model_sigmoid->super.input_size = 1;
	model_sigmoid->super.outputs = &model_sigmoid->output;
	model_sigmoid->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_sigmoid->super, name);
	return (ccv_cnnp_model_t*)model_sigmoid;
}

static ccv_cnnp_model_t* _ccv_cnnp_sigmoid_copy(const ccv_cnnp_model_t* const self, void* const context)
{
	return ccv_cnnp_sigmoid(self->name);
}

// MARK - Tanh Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	float soft_cap;
} ccv_cnnp_model_tanh_t;

static void _ccv_cnnp_tanh_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_tanh_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_tanh_t* const self = (ccv_cnnp_model_tanh_t*)super;
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t tanh = CMD_TANH_FORWARD(self->soft_cap);
	ccv_nnc_hint_tensor_auto(tanh, (ccv_nnc_tensor_param_t []){
			params,
		}, 1, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t tanh_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, tanh, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(tanh_output), "tanh");
	outputs[0] = tanh_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_tanh_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_tanh_isa = {
	.build = _ccv_cnnp_tanh_build,
	.copy = _ccv_cnnp_tanh_copy,
};

ccv_cnnp_model_t* ccv_cnnp_tanh(const float soft_cap, const char* const name)
{
	ccv_cnnp_model_tanh_t* const model_tanh = (ccv_cnnp_model_tanh_t*)cccalloc(1, sizeof(ccv_cnnp_model_tanh_t));
	model_tanh->super.isa = &ccv_cnnp_tanh_isa;
	model_tanh->super.input_size = 1;
	model_tanh->super.outputs = &model_tanh->output;
	model_tanh->super.output_size = 1;
	model_tanh->soft_cap = soft_cap;
	ccv_cnnp_model_copy_name(&model_tanh->super, name);
	return (ccv_cnnp_model_t*)model_tanh;
}

static ccv_cnnp_model_t* _ccv_cnnp_tanh_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_tanh_t* const self = (const ccv_cnnp_model_tanh_t*)super;
	return ccv_cnnp_tanh(self->soft_cap, self->super.name);
}

// MARK - Tanh Squared ReLU Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	float soft_cap;
} ccv_cnnp_model_tanh_squared_relu_t;

static void _ccv_cnnp_tanh_squared_relu_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_tanh_squared_relu_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_cnnp_model_tanh_squared_relu_t* const self = (const ccv_cnnp_model_tanh_squared_relu_t*)super;
	const ccv_nnc_cmd_t cmd = CMD_TANH_SQUARED_RELU_FORWARD(self->soft_cap);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_hint_tensor_auto(cmd, &params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, cmd, inputs, input_size, outputs, output_size, "tanh_squared_relu");
}

static ccv_cnnp_model_t* _ccv_cnnp_tanh_squared_relu_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_tanh_squared_relu_isa = {
	.build = _ccv_cnnp_tanh_squared_relu_build,
	.copy = _ccv_cnnp_tanh_squared_relu_copy,
};

ccv_cnnp_model_t* ccv_cnnp_tanh_squared_relu(const float soft_cap, const char* const name)
{
	ccv_cnnp_model_tanh_squared_relu_t* const model = (ccv_cnnp_model_tanh_squared_relu_t*)cccalloc(1, sizeof(ccv_cnnp_model_tanh_squared_relu_t));
	model->super.isa = &ccv_cnnp_tanh_squared_relu_isa;
	model->super.input_size = 1;
	model->super.outputs = &model->output;
	model->super.output_size = 1;
	model->soft_cap = soft_cap;
	ccv_cnnp_model_copy_name(&model->super, name);
	return (ccv_cnnp_model_t*)model;
}

static ccv_cnnp_model_t* _ccv_cnnp_tanh_squared_relu_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_tanh_squared_relu_t* const self = (const ccv_cnnp_model_tanh_squared_relu_t*)super;
	return ccv_cnnp_tanh_squared_relu(self->soft_cap, self->super.name);
}

// MARK - Exp Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_exp_t;

static void _ccv_cnnp_exp_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_exp_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t exp = CMD_EWEXP_FORWARD();
	ccv_nnc_hint_tensor_auto(exp, (ccv_nnc_tensor_param_t []){
			params,
		}, 1, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t exp_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, exp, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(exp_output), "exp");
	outputs[0] = exp_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_exp_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_exp_isa = {
	.build = _ccv_cnnp_exp_build,
	.copy = _ccv_cnnp_exp_copy,
};

ccv_cnnp_model_t* ccv_cnnp_exp(const char* const name)
{
	ccv_cnnp_model_exp_t* const model_exp = (ccv_cnnp_model_exp_t*)cccalloc(1, sizeof(ccv_cnnp_model_exp_t));
	model_exp->super.isa = &ccv_cnnp_exp_isa;
	model_exp->super.input_size = 1;
	model_exp->super.outputs = &model_exp->output;
	model_exp->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_exp->super, name);
	return (ccv_cnnp_model_t*)model_exp;
}

static ccv_cnnp_model_t* _ccv_cnnp_exp_copy(const ccv_cnnp_model_t* const self, void* const context)
{
	return ccv_cnnp_exp(self->name);
}

// MARK - Softplus Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_softplus_t;

static void _ccv_cnnp_softplus_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_softplus_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t softplus = CMD_EWSOFTPLUS_FORWARD();
	ccv_nnc_hint_tensor_auto(softplus, (ccv_nnc_tensor_param_t []){
			params,
		}, 1, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t softplus_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, softplus, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(softplus_output), "softplus");
	outputs[0] = softplus_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_softplus_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_softplus_isa = {
	.build = _ccv_cnnp_softplus_build,
	.copy = _ccv_cnnp_softplus_copy,
};

ccv_cnnp_model_t* ccv_cnnp_softplus(const char* const name)
{
	ccv_cnnp_model_softplus_t* const model_softplus = (ccv_cnnp_model_softplus_t*)cccalloc(1, sizeof(ccv_cnnp_model_softplus_t));
	model_softplus->super.isa = &ccv_cnnp_softplus_isa;
	model_softplus->super.input_size = 1;
	model_softplus->super.outputs = &model_softplus->output;
	model_softplus->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_softplus->super, name);
	return (ccv_cnnp_model_t*)model_softplus;
}

static ccv_cnnp_model_t* _ccv_cnnp_softplus_copy(const ccv_cnnp_model_t* const self, void* const context)
{
	return ccv_cnnp_softplus(self->name);
}

// MARK - Swish Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	float beta;
} ccv_cnnp_model_swish_t;

static void _ccv_cnnp_swish_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_swish_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_swish_t* const self = (ccv_cnnp_model_swish_t*)super;
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t swish = CMD_SWISH_FORWARD(self->beta);
	ccv_nnc_hint_tensor_auto(swish, (ccv_nnc_tensor_param_t []){
			params,
		}, 1, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t swish_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, swish, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(swish_output), "swish");
	outputs[0] = swish_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_swish_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_swish_isa = {
	.build = _ccv_cnnp_swish_build,
	.copy = _ccv_cnnp_swish_copy,
};

ccv_cnnp_model_t* ccv_cnnp_swish(const float beta, const char* const name)
{
	ccv_cnnp_model_swish_t* const model_swish = (ccv_cnnp_model_swish_t*)cccalloc(1, sizeof(ccv_cnnp_model_swish_t));
	model_swish->super.isa = &ccv_cnnp_swish_isa;
	model_swish->super.input_size = 1;
	model_swish->super.outputs = &model_swish->output;
	model_swish->super.output_size = 1;
	model_swish->beta = beta;
	ccv_cnnp_model_copy_name(&model_swish->super, name);
	return (ccv_cnnp_model_t*)model_swish;
}

static ccv_cnnp_model_t* _ccv_cnnp_swish_copy(const ccv_cnnp_model_t* const self, void* const context)
{
	const ccv_cnnp_model_swish_t* const swish = (const ccv_cnnp_model_swish_t*)self;
	return ccv_cnnp_swish(swish->beta, self->name);
}

// MARK - Swish Mul Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	float beta;
	float scale;
} ccv_cnnp_model_swish_mul_t;

static void _ccv_cnnp_swish_mul_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_swish_mul_build] -\n");
	assert(input_size == 2);
	assert(output_size == 1);
	const ccv_cnnp_model_swish_mul_t* const self = (const ccv_cnnp_model_swish_mul_t*)super;
	ccv_nnc_tensor_param_t input_params[2];
	int i;
	for (i = 0; i < 2; i++)
		input_params[i] = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t swish_mul = CMD_SWISH_MUL_FORWARD(self->beta, self->scale);
	ccv_nnc_hint_tensor_auto(swish_mul, input_params, 2, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, swish_mul, inputs, input_size, outputs, output_size, "swish_mul");
}

static ccv_cnnp_model_t* _ccv_cnnp_swish_mul_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_swish_mul_isa = {
	.build = _ccv_cnnp_swish_mul_build,
	.copy = _ccv_cnnp_swish_mul_copy,
};

ccv_cnnp_model_t* ccv_cnnp_swish_mul(const float beta, const float scale, const char* const name)
{
	ccv_cnnp_model_swish_mul_t* const model_swish_mul = (ccv_cnnp_model_swish_mul_t*)cccalloc(1, sizeof(ccv_cnnp_model_swish_mul_t));
	model_swish_mul->super.isa = &ccv_cnnp_swish_mul_isa;
	model_swish_mul->super.input_size = 2;
	model_swish_mul->super.outputs = &model_swish_mul->output;
	model_swish_mul->super.output_size = 1;
	model_swish_mul->beta = beta;
	model_swish_mul->scale = scale;
	ccv_cnnp_model_copy_name(&model_swish_mul->super, name);
	return (ccv_cnnp_model_t*)model_swish_mul;
}

static ccv_cnnp_model_t* _ccv_cnnp_swish_mul_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_swish_mul_t* const self = (const ccv_cnnp_model_swish_mul_t*)super;
	return ccv_cnnp_swish_mul(self->beta, self->scale, self->super.name);
}

// MARK - GELU Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int tanh;
} ccv_cnnp_model_gelu_t;

static void _ccv_cnnp_gelu_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_gelu_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_gelu_t* const self = (ccv_cnnp_model_gelu_t*)super;
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t gelu = CMD_GELU_FORWARD(self->tanh);
	ccv_nnc_hint_tensor_auto(gelu, (ccv_nnc_tensor_param_t []){
			params,
		}, 1, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t gelu_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, gelu, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(gelu_output), "gelu");
	outputs[0] = gelu_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_gelu_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_gelu_isa = {
	.build = _ccv_cnnp_gelu_build,
	.copy = _ccv_cnnp_gelu_copy,
};

ccv_cnnp_model_t* ccv_cnnp_gelu(const int tanh, const char* const name)
{
	ccv_cnnp_model_gelu_t* const model_gelu = (ccv_cnnp_model_gelu_t*)cccalloc(1, sizeof(ccv_cnnp_model_gelu_t));
	model_gelu->super.isa = &ccv_cnnp_gelu_isa;
	model_gelu->super.input_size = 1;
	model_gelu->super.outputs = &model_gelu->output;
	model_gelu->super.output_size = 1;
	model_gelu->tanh = tanh;
	ccv_cnnp_model_copy_name(&model_gelu->super, name);
	return (ccv_cnnp_model_t*)model_gelu;
}

static ccv_cnnp_model_t* _ccv_cnnp_gelu_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_gelu_t* const self = (ccv_cnnp_model_gelu_t*)super;
	return ccv_cnnp_gelu(self->tanh, self->super.name);
}

// MARK - Leaky ReLU Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	float negative_slope;
} ccv_cnnp_model_leaky_relu_t;

static void _ccv_cnnp_leaky_relu_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_leaky_relu_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_leaky_relu_t* const self = (ccv_cnnp_model_leaky_relu_t*)super;
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t leaky_relu = CMD_LEAKY_RELU_FORWARD(self->negative_slope);
	ccv_nnc_hint_tensor_auto(leaky_relu, (ccv_nnc_tensor_param_t []){
			params,
		}, 1, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t leaky_relu_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, leaky_relu, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(leaky_relu_output), "leaky_relu");
	outputs[0] = leaky_relu_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_leaky_relu_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_leaky_relu_isa = {
	.build = _ccv_cnnp_leaky_relu_build,
	.copy = _ccv_cnnp_leaky_relu_copy,
};

ccv_cnnp_model_t* ccv_cnnp_leaky_relu(const float negative_slope, const char* const name)
{
	ccv_cnnp_model_leaky_relu_t* const model_leaky_relu = (ccv_cnnp_model_leaky_relu_t*)cccalloc(1, sizeof(ccv_cnnp_model_leaky_relu_t));
	model_leaky_relu->super.isa = &ccv_cnnp_leaky_relu_isa;
	model_leaky_relu->super.input_size = 1;
	model_leaky_relu->super.outputs = &model_leaky_relu->output;
	model_leaky_relu->super.output_size = 1;
	model_leaky_relu->negative_slope = negative_slope;
	ccv_cnnp_model_copy_name(&model_leaky_relu->super, name);
	return (ccv_cnnp_model_t*)model_leaky_relu;
}

static ccv_cnnp_model_t* _ccv_cnnp_leaky_relu_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_leaky_relu_t* const self = (ccv_cnnp_model_leaky_relu_t*)super;
	return ccv_cnnp_leaky_relu(self->negative_slope, self->super.name);
}

// MARK - Softmax Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_softmax_t;

static void _ccv_cnnp_softmax_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_softmax_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t softmax = CMD_SOFTMAX_FORWARD();
	ccv_nnc_hint_tensor_auto(softmax, (ccv_nnc_tensor_param_t []){
			params,
		}, 1, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t softmax_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, softmax, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(softmax_output), "softmax");
	outputs[0] = softmax_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_softmax_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_softmax_isa = {
	.build = _ccv_cnnp_softmax_build,
	.copy = _ccv_cnnp_softmax_copy,
};

ccv_cnnp_model_t* ccv_cnnp_softmax(const char* const name)
{
	ccv_cnnp_model_softmax_t* const model_softmax = (ccv_cnnp_model_softmax_t*)cccalloc(1, sizeof(ccv_cnnp_model_softmax_t));
	model_softmax->super.isa = &ccv_cnnp_softmax_isa;
	model_softmax->super.input_size = 1;
	model_softmax->super.outputs = &model_softmax->output;
	model_softmax->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_softmax->super, name);
	return (ccv_cnnp_model_t*)model_softmax;
}

static ccv_cnnp_model_t* _ccv_cnnp_softmax_copy(const ccv_cnnp_model_t* const self, void* const context)
{
	return ccv_cnnp_softmax(self->name);
}

// MARK - Add Layer

typedef struct {
	ccv_cnnp_model_t super;
	float p;
	float q;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_add_t;

static void _ccv_cnnp_add_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_add_build] -\n");
	const ccv_cnnp_model_add_t* const self = (const ccv_cnnp_model_add_t*)super;
	assert(input_size == 2);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params[2];
	int i;
	for (i = 0; i < 2; i++)
		input_params[i] = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t add = CMD_ADD_FORWARD(self->p, self->q);
	ccv_nnc_hint_tensor_auto(add, input_params, 2, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, add, inputs, input_size, outputs, output_size, "add");
}

static ccv_cnnp_model_t* _ccv_cnnp_add_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_add_isa = {
	.build = _ccv_cnnp_add_build,
	.copy = _ccv_cnnp_add_copy,
};

ccv_cnnp_model_t* ccv_cnnp_add(const float p, const float q, const char* const name)
{
	ccv_cnnp_model_add_t* const model_add = (ccv_cnnp_model_add_t*)cccalloc(1, sizeof(ccv_cnnp_model_add_t));
	model_add->super.isa = &ccv_cnnp_add_isa;
	model_add->super.input_size = 2;
	model_add->super.outputs = &model_add->output;
	model_add->super.output_size = 1;
	model_add->p = p;
	model_add->q = q;
	ccv_cnnp_model_copy_name(&model_add->super, name);
	return (ccv_cnnp_model_t*)model_add;
}

static ccv_cnnp_model_t* _ccv_cnnp_add_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_add_t* const self = (const ccv_cnnp_model_add_t*)super;
	return ccv_cnnp_add(self->p, self->q, self->super.name);
}

// MARK - Mul Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	float p;
} ccv_cnnp_model_mul_t;

static void _ccv_cnnp_mul_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_mul_build] -\n");
	const ccv_cnnp_model_mul_t* const self = (const ccv_cnnp_model_mul_t*)super;
	assert(input_size == 2);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params[2];
	int i;
	for (i = 0; i < 2; i++)
		input_params[i] = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t mul = CMD_MUL_FORWARD(self->p);
	ccv_nnc_hint_tensor_auto(mul, input_params, 2, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, mul, inputs, input_size, outputs, output_size, "mul");
}

static ccv_cnnp_model_t* _ccv_cnnp_mul_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_mul_isa = {
	.build = _ccv_cnnp_mul_build,
	.copy = _ccv_cnnp_mul_copy,
};

ccv_cnnp_model_t* ccv_cnnp_mul(const float p, const char* const name)
{
	ccv_cnnp_model_mul_t* const model_mul = (ccv_cnnp_model_mul_t*)cccalloc(1, sizeof(ccv_cnnp_model_mul_t));
	model_mul->super.isa = &ccv_cnnp_mul_isa;
	model_mul->super.input_size = 2;
	model_mul->super.outputs = &model_mul->output;
	model_mul->super.output_size = 1;
	model_mul->p = p;
	ccv_cnnp_model_copy_name(&model_mul->super, name);
	return (ccv_cnnp_model_t*)model_mul;
}

static ccv_cnnp_model_t* _ccv_cnnp_mul_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_mul_t* const self = (const ccv_cnnp_model_mul_t*)super;
	return ccv_cnnp_mul(self->p, self->super.name);
}

// MARK - Scalar Mul Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	float a;
} ccv_cnnp_model_scalar_mul_t;

static void _ccv_cnnp_scalar_mul_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_scalar_mul_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	ccv_cnnp_model_scalar_mul_t* const self = (ccv_cnnp_model_scalar_mul_t*)super;
	const ccv_nnc_cmd_t scalar_mul = CMD_SCALAR_MUL_FORWARD(self->a);
	ccv_nnc_hint_tensor_auto(scalar_mul, (ccv_nnc_tensor_param_t []){
			params,
		}, 1, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t scalar_mul_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, scalar_mul, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(scalar_mul_output), "scalar_mul");
	outputs[0] = scalar_mul_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_scalar_mul_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_scalar_mul_isa = {
	.build = _ccv_cnnp_scalar_mul_build,
	.copy = _ccv_cnnp_scalar_mul_copy,
};

ccv_cnnp_model_t* ccv_cnnp_scalar_mul(const float a, const char* const name)
{
	ccv_cnnp_model_scalar_mul_t* const model_scalar_mul = (ccv_cnnp_model_scalar_mul_t*)cccalloc(1, sizeof(ccv_cnnp_model_scalar_mul_t));
	model_scalar_mul->super.isa = &ccv_cnnp_scalar_mul_isa;
	model_scalar_mul->super.input_size = 1;
	model_scalar_mul->super.outputs = &model_scalar_mul->output;
	model_scalar_mul->super.output_size = 1;
	model_scalar_mul->a = a;
	ccv_cnnp_model_copy_name(&model_scalar_mul->super, name);
	return (ccv_cnnp_model_t*)model_scalar_mul;
}

static ccv_cnnp_model_t* _ccv_cnnp_scalar_mul_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_scalar_mul_t* const self = (const ccv_cnnp_model_scalar_mul_t*)super;
	return ccv_cnnp_scalar_mul(self->a, self->super.name);
}

// MARK - Div Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int reciprocal;
} ccv_cnnp_model_div_t;

static void _ccv_cnnp_div_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	const ccv_cnnp_model_div_t* const self = (const ccv_cnnp_model_div_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_div_build] -\n");
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params[2];
	int i;
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t div = CMD_EWDIV_FORWARD();
	if (self->reciprocal)
	{
		assert(input_size == 1);
		input_params[0] = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
		input_params[1] = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
		ccv_nnc_hint_tensor_auto(div, input_params, 2, ccv_nnc_no_hint, &output_params, 1);
		outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
		ccv_nnc_graph_exec_symbol_new(graph, div, TENSOR_SYMBOL_LIST(NO_TENSOR_SYMBOL, inputs[0]), outputs, output_size, "div");
	} else {
		assert(input_size == 2);
		for (i = 0; i < 2; i++)
			input_params[i] = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
		ccv_nnc_hint_tensor_auto(div, input_params, input_size, ccv_nnc_no_hint, &output_params, 1);
		outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
		ccv_nnc_graph_exec_symbol_new(graph, div, inputs, input_size, outputs, output_size, "div");
	}
}

static ccv_cnnp_model_t* _ccv_cnnp_div_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_div_isa = {
	.build = _ccv_cnnp_div_build,
	.copy = _ccv_cnnp_div_copy,
};

ccv_cnnp_model_t* ccv_cnnp_div(const int reciprocal, const char* const name)
{
	ccv_cnnp_model_div_t* const model_div = (ccv_cnnp_model_div_t*)cccalloc(1, sizeof(ccv_cnnp_model_div_t));
	model_div->super.isa = &ccv_cnnp_div_isa;
	model_div->super.input_size = reciprocal ? 1 : 2;
	model_div->super.outputs = &model_div->output;
	model_div->super.output_size = 1;
	model_div->reciprocal = reciprocal;
	ccv_cnnp_model_copy_name(&model_div->super, name);
	return (ccv_cnnp_model_t*)model_div;
}

static ccv_cnnp_model_t* _ccv_cnnp_div_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_div_t* const self = (const ccv_cnnp_model_div_t*)super;
	return ccv_cnnp_div(self->reciprocal, self->super.name);
}

// MARK - Sqrt Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_sqrt_t;

static void _ccv_cnnp_sqrt_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_sqrt_build] -\n");
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params[1];
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t sqrt = CMD_EWSQRT_FORWARD();
	assert(input_size == 1);
	input_params[0] = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_hint_tensor_auto(sqrt, input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, sqrt, inputs, 1, outputs, output_size, "sqrt");
}

static ccv_cnnp_model_t* _ccv_cnnp_sqrt_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_sqrt_isa = {
	.build = _ccv_cnnp_sqrt_build,
	.copy = _ccv_cnnp_sqrt_copy,
};

ccv_cnnp_model_t* ccv_cnnp_sqrt(const char* const name)
{
	ccv_cnnp_model_sqrt_t* const model_sqrt = (ccv_cnnp_model_sqrt_t*)cccalloc(1, sizeof(ccv_cnnp_model_sqrt_t));
	model_sqrt->super.isa = &ccv_cnnp_sqrt_isa;
	model_sqrt->super.input_size = 1;
	model_sqrt->super.outputs = &model_sqrt->output;
	model_sqrt->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_sqrt->super, name);
	return (ccv_cnnp_model_t*)model_sqrt;
}

static ccv_cnnp_model_t* _ccv_cnnp_sqrt_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_sqrt_t* const self = (const ccv_cnnp_model_sqrt_t*)super;
	return ccv_cnnp_sqrt(self->super.name);
}

// MARK - Signed Sqrt Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	float minimum_magnitude;
} ccv_cnnp_model_signed_sqrt_t;

static void _ccv_cnnp_signed_sqrt_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_signed_sqrt_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_cnnp_model_signed_sqrt_t* const self = (const ccv_cnnp_model_signed_sqrt_t*)super;
	const ccv_nnc_cmd_t cmd = CMD_SIGNED_SQRT_FORWARD(self->minimum_magnitude);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_hint_tensor_auto(cmd, &params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, cmd, inputs, input_size, outputs, output_size, "signed_sqrt");
}

static ccv_cnnp_model_t* _ccv_cnnp_signed_sqrt_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_signed_sqrt_isa = {
	.build = _ccv_cnnp_signed_sqrt_build,
	.copy = _ccv_cnnp_signed_sqrt_copy,
};

ccv_cnnp_model_t* ccv_cnnp_signed_sqrt(const float minimum_magnitude, const char* const name)
{
	assert(minimum_magnitude > 0 && isfinite(minimum_magnitude));
	ccv_cnnp_model_signed_sqrt_t* const model = (ccv_cnnp_model_signed_sqrt_t*)cccalloc(1, sizeof(ccv_cnnp_model_signed_sqrt_t));
	model->super.isa = &ccv_cnnp_signed_sqrt_isa;
	model->super.input_size = 1;
	model->super.outputs = &model->output;
	model->super.output_size = 1;
	model->minimum_magnitude = minimum_magnitude;
	ccv_cnnp_model_copy_name(&model->super, name);
	return (ccv_cnnp_model_t*)model;
}

static ccv_cnnp_model_t* _ccv_cnnp_signed_sqrt_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_signed_sqrt_t* const self = (const ccv_cnnp_model_signed_sqrt_t*)super;
	return ccv_cnnp_signed_sqrt(self->minimum_magnitude, self->super.name);
}

// MARK - Log Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_log_t;

static void _ccv_cnnp_log_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_log_build] -\n");
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params[1];
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t log = CMD_EWLOG_FORWARD();
	assert(input_size == 1);
	input_params[0] = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_hint_tensor_auto(log, input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, log, inputs, 1, outputs, output_size, "log");
}

static ccv_cnnp_model_t* _ccv_cnnp_log_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_log_isa = {
	.build = _ccv_cnnp_log_build,
	.copy = _ccv_cnnp_log_copy,
};

ccv_cnnp_model_t* ccv_cnnp_log(const char* const name)
{
	ccv_cnnp_model_log_t* const model_log = (ccv_cnnp_model_log_t*)cccalloc(1, sizeof(ccv_cnnp_model_log_t));
	model_log->super.isa = &ccv_cnnp_log_isa;
	model_log->super.input_size = 1;
	model_log->super.outputs = &model_log->output;
	model_log->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_log->super, name);
	return (ccv_cnnp_model_t*)model_log;
}

static ccv_cnnp_model_t* _ccv_cnnp_log_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	return ccv_cnnp_log(super->name);
}

// MARK - Pow Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_cmd_param_t params;
} ccv_cnnp_model_pow_t;

static void _ccv_cnnp_pow_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_pow_t* const self = (ccv_cnnp_model_pow_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_pow_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params[1];
	input_params[0] = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t pow = ccv_nnc_cmd(CCV_NNC_EWPOW_FORWARD, 0, self->params, 0);
	ccv_nnc_hint_tensor_auto(pow, input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, pow, inputs, input_size, outputs, output_size, "pow");
}

static ccv_cnnp_model_t* _ccv_cnnp_pow_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_pow_isa = {
	.build = _ccv_cnnp_pow_build,
	.copy = _ccv_cnnp_pow_copy,
};

ccv_cnnp_model_t* ccv_cnnp_pow(const float exponent, const char* const name)
{
	ccv_cnnp_model_pow_t* const model_pow = (ccv_cnnp_model_pow_t*)cccalloc(1, sizeof(ccv_cnnp_model_pow_t));
	model_pow->super.isa = &ccv_cnnp_pow_isa;
	model_pow->super.input_size = 1;
	model_pow->super.outputs = &model_pow->output;
	model_pow->super.output_size = 1;
	model_pow->params = (ccv_nnc_cmd_param_t){
		.size = {
			.dim = { 1, 1, 1 }
		},
		.pow = {
			.exponent = exponent,
		},
	};
	ccv_cnnp_model_copy_name(&model_pow->super, name);
	return (ccv_cnnp_model_t*)model_pow;
}

static ccv_cnnp_model_t* _ccv_cnnp_pow_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_pow_t* const self = (const ccv_cnnp_model_pow_t*)super;
	return ccv_cnnp_pow(self->params.pow.exponent, super->name);
}

// MARK - Sin Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_sin_t;

static void _ccv_cnnp_sin_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_sin_build] -\n");
	assert(output_size == 1);
	assert(input_size == 1);
	ccv_nnc_tensor_param_t input_params[1];
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t sin = CMD_EWSIN_FORWARD();
	input_params[0] = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_hint_tensor_auto(sin, input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, sin, inputs, 1, outputs, output_size, "sin");
}

static ccv_cnnp_model_t* _ccv_cnnp_sin_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_sin_isa = {
	.build = _ccv_cnnp_sin_build,
	.copy = _ccv_cnnp_sin_copy,
};

ccv_cnnp_model_t* ccv_cnnp_sin(const char* const name)
{
	ccv_cnnp_model_sin_t* const model_sin = (ccv_cnnp_model_sin_t*)cccalloc(1, sizeof(ccv_cnnp_model_sin_t));
	model_sin->super.isa = &ccv_cnnp_sin_isa;
	model_sin->super.input_size = 1;
	model_sin->super.outputs = &model_sin->output;
	model_sin->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_sin->super, name);
	return (ccv_cnnp_model_t*)model_sin;
}

static ccv_cnnp_model_t* _ccv_cnnp_sin_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	return ccv_cnnp_sin(super->name);
}

// MARK - Cos Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_cos_t;

static void _ccv_cnnp_cos_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_cos_build] -\n");
	assert(output_size == 1);
	assert(input_size == 1);
	ccv_nnc_tensor_param_t input_params[1];
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t cos = CMD_EWCOS_FORWARD();
	input_params[0] = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_hint_tensor_auto(cos, input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, cos, inputs, 1, outputs, output_size, "cos");
}

static ccv_cnnp_model_t* _ccv_cnnp_cos_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_cos_isa = {
	.build = _ccv_cnnp_cos_build,
	.copy = _ccv_cnnp_cos_copy,
};

ccv_cnnp_model_t* ccv_cnnp_cos(const char* const name)
{
	ccv_cnnp_model_cos_t* const model_cos = (ccv_cnnp_model_cos_t*)cccalloc(1, sizeof(ccv_cnnp_model_cos_t));
	model_cos->super.isa = &ccv_cnnp_cos_isa;
	model_cos->super.input_size = 1;
	model_cos->super.outputs = &model_cos->output;
	model_cos->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_cos->super, name);
	return (ccv_cnnp_model_t*)model_cos;
}

static ccv_cnnp_model_t* _ccv_cnnp_cos_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	return ccv_cnnp_cos(super->name);
}

// MARK - Rotate Half Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_rotate_half_t;

static void _ccv_cnnp_rotate_half_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_rotate_half_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params[1];
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t rotate_half = CMD_ROTATE_HALF_FORWARD();
	input_params[0] = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_hint_tensor_auto(rotate_half, input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, rotate_half, inputs, 1, outputs, output_size, "rotate_half");
}

static ccv_cnnp_model_t* _ccv_cnnp_rotate_half_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_rotate_half_isa = {
	.build = _ccv_cnnp_rotate_half_build,
	.copy = _ccv_cnnp_rotate_half_copy,
};

ccv_cnnp_model_t* ccv_cnnp_rotate_half(const char* const name)
{
	ccv_cnnp_model_rotate_half_t* const model_rotate_half = (ccv_cnnp_model_rotate_half_t*)cccalloc(1, sizeof(ccv_cnnp_model_rotate_half_t));
	model_rotate_half->super.isa = &ccv_cnnp_rotate_half_isa;
	model_rotate_half->super.input_size = 1;
	model_rotate_half->super.outputs = &model_rotate_half->output;
	model_rotate_half->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_rotate_half->super, name);
	return (ccv_cnnp_model_t*)model_rotate_half;
}

static ccv_cnnp_model_t* _ccv_cnnp_rotate_half_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	return ccv_cnnp_rotate_half(super->name);
}

// MARK - Message Gate Layer

typedef struct {
	ccv_cnnp_model_t super;
	int rank;
	float epsilon;
	ccv_nnc_tensor_symbol_t down;
	ccv_nnc_tensor_symbol_t forget;
	ccv_nnc_tensor_symbol_t gain;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_message_gate_t;

static void _ccv_cnnp_message_gate_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_message_gate_build] -\n");
	ccv_cnnp_model_message_gate_t* const self = (ccv_cnnp_model_message_gate_t*)super;
	assert(input_size == 2);
	assert(output_size == 1);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	// The projections take the state's type: down [R, 2C], forget and gain [C, R], with C the
	// state's last axis.
	const int channels = params.dim[ccv_nnc_tensor_nd(params.dim) - 1];
	ccv_nnc_tensor_param_t weights_params = params;
	memset(weights_params.dim, 0, sizeof(weights_params.dim));
	weights_params.dim[0] = self->rank;
	weights_params.dim[1] = channels * 2;
	if (!self->down.graph)
		self->down = ccv_nnc_tensor_symbol_new(graph, weights_params, "down");
	weights_params.dim[0] = channels;
	weights_params.dim[1] = self->rank;
	if (!self->forget.graph)
		self->forget = ccv_nnc_tensor_symbol_new(graph, weights_params, "forget");
	if (!self->gain.graph)
		self->gain = ccv_nnc_tensor_symbol_new(graph, weights_params, "gain");
	const ccv_nnc_tensor_symbol_t down = ccv_cnnp_model_get_symbol(super, self->down);
	const ccv_nnc_tensor_symbol_t forget = ccv_cnnp_model_get_symbol(super, self->forget);
	const ccv_nnc_tensor_symbol_t gain = ccv_cnnp_model_get_symbol(super, self->gain);
	// The output has the state's shape; the command's scratch, the normalized rows and the mix, are
	// FP32 with the last axis 2C and R.
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_tensor_param_t scratch_params = params;
	scratch_params.datatype = CCV_32F;
	scratch_params.dim[ccv_nnc_tensor_nd(params.dim) - 1] = channels * 2;
	const ccv_nnc_tensor_symbol_t normalized = ccv_nnc_tensor_symbol_new(graph, scratch_params, "normalized");
	scratch_params.dim[ccv_nnc_tensor_nd(params.dim) - 1] = self->rank;
	const ccv_nnc_tensor_symbol_t mix = ccv_nnc_tensor_symbol_new(graph, scratch_params, "mix");
	ccv_nnc_graph_exec_symbol_new(graph, CMD_MESSAGE_GATE_FORWARD(self->epsilon), TENSOR_SYMBOL_LIST(inputs[0], inputs[1], down, forget, gain), TENSOR_SYMBOL_LIST(outputs[0], normalized, mix), "message_gate");
}

static void _ccv_cnnp_message_gate_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_message_gate_t* const self = (ccv_cnnp_model_message_gate_t*)super;
	// Zero projections keep the state as it is.
	initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->down);
	initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->forget);
	initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->gain);
}

static void _ccv_cnnp_message_gate_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_message_gate_t* const self = (ccv_cnnp_model_message_gate_t*)super;
	add_to_array(parameters, self->down, is_trainable);
	add_to_array(parameters, self->forget, is_trainable);
	add_to_array(parameters, self->gain, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_message_gate_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_message_gate_isa = {
	.build = _ccv_cnnp_message_gate_build,
	.init_states = _ccv_cnnp_message_gate_init_states,
	.add_to_parameter = _ccv_cnnp_message_gate_add_to_parameter,
	.copy = _ccv_cnnp_message_gate_copy,
};

ccv_cnnp_model_t* ccv_cnnp_message_gate(const int rank, const float epsilon, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_message_gate_t* const model_message_gate = (ccv_cnnp_model_message_gate_t*)cccalloc(1, sizeof(ccv_cnnp_model_message_gate_t));
	model_message_gate->super.isa = &ccv_cnnp_message_gate_isa;
	model_message_gate->super.input_size = 2;
	model_message_gate->super.outputs = &model_message_gate->output;
	model_message_gate->super.output_size = 1;
	model_message_gate->super.is_trainable = is_trainable;
	model_message_gate->rank = rank;
	model_message_gate->epsilon = epsilon;
	model_message_gate->down.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_message_gate->down.graph = 0;
	model_message_gate->forget.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_message_gate->forget.graph = 0;
	model_message_gate->gain.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_message_gate->gain.graph = 0;
	ccv_cnnp_model_copy_name(&model_message_gate->super, name);
	return (ccv_cnnp_model_t*)model_message_gate;
}

static ccv_cnnp_model_t* _ccv_cnnp_message_gate_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_message_gate_t* const self = (const ccv_cnnp_model_message_gate_t*)super;
	return ccv_cnnp_message_gate(self->rank, self->epsilon, super->is_trainable, super->name);
}

// MARK - Gated Residual Layer

typedef struct {
	ccv_cnnp_model_t super;
	int count;
	int rank;
	float epsilon;
	float scale;
	int has_write_gate;
	int has_update;
	int datatype;
	int output_datatype;
	ccv_nnc_tensor_symbol_t norm;
	ccv_nnc_tensor_symbol_t down;
	ccv_nnc_tensor_symbol_t up;
	ccv_nnc_tensor_symbol_t write_gate_weight;
	ccv_nnc_tensor_symbol_t outputs[3];
} ccv_cnnp_model_gated_residual_t;

static void _ccv_cnnp_gated_residual_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_gated_residual_build] -\n");
	ccv_cnnp_model_gated_residual_t* const self = (ccv_cnnp_model_gated_residual_t*)super;
	assert(input_size == (self->has_update ? 3 : 1));
	assert(output_size == 1 + self->has_write_gate + self->has_update);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const int streams_nd = ccv_nnc_tensor_nd(params.dim);
	assert(streams_nd >= 1);
	const int width = params.dim[streams_nd - 1];
	assert(width % self->count == 0);
	const int channels = width / self->count;
	const int datatype = self->datatype ? self->datatype : params.datatype;
	const int output_datatype = self->output_datatype ? self->output_datatype : datatype;
	// The norm weights [1, count, C] in FP32, and the projections in the given type: down
	// [rank, count * C], up [count * C, rank] and write_gate [count, count * C].
	ccv_nnc_tensor_param_t weights_params = params;
	weights_params.datatype = CCV_32F;
	memset(weights_params.dim, 0, sizeof(weights_params.dim));
	weights_params.dim[0] = 1;
	weights_params.dim[1] = self->count;
	weights_params.dim[2] = channels;
	if (!self->norm.graph)
		self->norm = ccv_nnc_tensor_symbol_new(graph, weights_params, "norm");
	weights_params.datatype = datatype;
	memset(weights_params.dim, 0, sizeof(weights_params.dim));
	weights_params.dim[0] = self->rank;
	weights_params.dim[1] = width;
	if (!self->down.graph)
		self->down = ccv_nnc_tensor_symbol_new(graph, weights_params, "down");
	weights_params.dim[0] = width;
	weights_params.dim[1] = self->rank;
	if (!self->up.graph)
		self->up = ccv_nnc_tensor_symbol_new(graph, weights_params, "up");
	if (self->has_write_gate)
	{
		weights_params.dim[0] = self->count;
		weights_params.dim[1] = width;
		if (!self->write_gate_weight.graph)
			self->write_gate_weight = ccv_nnc_tensor_symbol_new(graph, weights_params, "write_gate");
	}
	const ccv_nnc_tensor_symbol_t norm = ccv_cnnp_model_get_symbol(super, self->norm);
	const ccv_nnc_tensor_symbol_t down = ccv_cnnp_model_get_symbol(super, self->down);
	const ccv_nnc_tensor_symbol_t up = ccv_cnnp_model_get_symbol(super, self->up);
	const ccv_nnc_tensor_symbol_t write_gate_weight = self->has_write_gate ? ccv_cnnp_model_get_symbol(super, self->write_gate_weight) : NO_TENSOR_SYMBOL;
	// The mixed input [..., C] in the output type, write_gate [..., count] and updated_streams
	// [..., count * C] in FP32.
	ccv_nnc_tensor_param_t x_params = params;
	x_params.datatype = output_datatype;
	x_params.dim[streams_nd - 1] = channels;
	ccv_nnc_tensor_param_t out_params = params;
	out_params.datatype = CCV_32F;
	int i = 0;
	outputs[i++] = ccv_nnc_tensor_symbol_new(graph, x_params, 0);
	ccv_nnc_tensor_symbol_t write_gate = NO_TENSOR_SYMBOL;
	if (self->has_write_gate)
	{
		out_params.dim[streams_nd - 1] = self->count;
		write_gate = outputs[i++] = ccv_nnc_tensor_symbol_new(graph, out_params, 0);
	}
	ccv_nnc_tensor_symbol_t updated_streams = NO_TENSOR_SYMBOL;
	if (self->has_update)
	{
		out_params.dim[streams_nd - 1] = width;
		updated_streams = outputs[i++] = ccv_nnc_tensor_symbol_new(graph, out_params, 0);
	}
	const ccv_nnc_tensor_symbol_t block = self->has_update ? inputs[1] : NO_TENSOR_SYMBOL;
	const ccv_nnc_tensor_symbol_t prev_write_gate = self->has_update ? inputs[2] : NO_TENSOR_SYMBOL;
	ccv_nnc_graph_exec_symbol_new(graph, CMD_GATED_RESIDUAL_FORWARD(self->count, self->epsilon, self->scale), TENSOR_SYMBOL_LIST(inputs[0], norm, down, up, write_gate_weight, block, prev_write_gate), TENSOR_SYMBOL_LIST(outputs[0], write_gate, updated_streams), "gated_residual");
}

static void _ccv_cnnp_gated_residual_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_gated_residual_t* const self = (ccv_cnnp_model_gated_residual_t*)super;
	initializer(context, CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, 0, self->norm);
	initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->down);
	initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->up);
	if (self->has_write_gate)
		initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->write_gate_weight);
}

static void _ccv_cnnp_gated_residual_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_gated_residual_t* const self = (ccv_cnnp_model_gated_residual_t*)super;
	add_to_array(parameters, self->norm, is_trainable);
	add_to_array(parameters, self->down, is_trainable);
	add_to_array(parameters, self->up, is_trainable);
	if (self->has_write_gate)
		add_to_array(parameters, self->write_gate_weight, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_gated_residual_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_gated_residual_isa = {
	.build = _ccv_cnnp_gated_residual_build,
	.init_states = _ccv_cnnp_gated_residual_init_states,
	.add_to_parameter = _ccv_cnnp_gated_residual_add_to_parameter,
	.copy = _ccv_cnnp_gated_residual_copy,
};

ccv_cnnp_model_t* ccv_cnnp_gated_residual(const int count, const int rank, const float epsilon, const float scale, const int has_write_gate, const int has_update, const int datatype, const int output_datatype, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_gated_residual_t* const model_gated_residual = (ccv_cnnp_model_gated_residual_t*)cccalloc(1, sizeof(ccv_cnnp_model_gated_residual_t));
	model_gated_residual->super.isa = &ccv_cnnp_gated_residual_isa;
	model_gated_residual->super.input_size = has_update ? 3 : 1;
	model_gated_residual->super.outputs = model_gated_residual->outputs;
	model_gated_residual->super.output_size = 1 + !!has_write_gate + !!has_update;
	model_gated_residual->super.is_trainable = is_trainable;
	model_gated_residual->count = count;
	model_gated_residual->rank = rank;
	model_gated_residual->epsilon = epsilon;
	model_gated_residual->scale = scale;
	model_gated_residual->has_write_gate = !!has_write_gate;
	model_gated_residual->has_update = !!has_update;
	model_gated_residual->datatype = datatype;
	model_gated_residual->output_datatype = output_datatype;
	model_gated_residual->norm.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_gated_residual->norm.graph = 0;
	model_gated_residual->down.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_gated_residual->down.graph = 0;
	model_gated_residual->up.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_gated_residual->up.graph = 0;
	model_gated_residual->write_gate_weight.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_gated_residual->write_gate_weight.graph = 0;
	ccv_cnnp_model_copy_name(&model_gated_residual->super, name);
	return (ccv_cnnp_model_t*)model_gated_residual;
}

static ccv_cnnp_model_t* _ccv_cnnp_gated_residual_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_gated_residual_t* const self = (const ccv_cnnp_model_gated_residual_t*)super;
	return ccv_cnnp_gated_residual(self->count, self->rank, self->epsilon, self->scale, self->has_write_gate, self->has_update, self->datatype, self->output_datatype, super->is_trainable, super->name);
}

// MARK - Walsh-Hadamard Transform Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	float scale;
} ccv_cnnp_model_walsh_hadamard_transform_t;

static void _ccv_cnnp_walsh_hadamard_transform_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_walsh_hadamard_transform_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_cnnp_model_walsh_hadamard_transform_t* const self = (const ccv_cnnp_model_walsh_hadamard_transform_t*)super;
	ccv_nnc_tensor_param_t input_params[1];
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t walsh_hadamard_transform = CMD_WALSH_HADAMARD_TRANSFORM_FORWARD(self->scale);
	input_params[0] = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_hint_tensor_auto(walsh_hadamard_transform, input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, walsh_hadamard_transform, inputs, 1, outputs, output_size, "walsh_hadamard_transform");
}

static ccv_cnnp_model_t* _ccv_cnnp_walsh_hadamard_transform_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_walsh_hadamard_transform_isa = {
	.build = _ccv_cnnp_walsh_hadamard_transform_build,
	.copy = _ccv_cnnp_walsh_hadamard_transform_copy,
};

ccv_cnnp_model_t* ccv_cnnp_walsh_hadamard_transform(const float scale, const char* const name)
{
	ccv_cnnp_model_walsh_hadamard_transform_t* const model_walsh_hadamard_transform = (ccv_cnnp_model_walsh_hadamard_transform_t*)cccalloc(1, sizeof(ccv_cnnp_model_walsh_hadamard_transform_t));
	model_walsh_hadamard_transform->super.isa = &ccv_cnnp_walsh_hadamard_transform_isa;
	model_walsh_hadamard_transform->super.input_size = 1;
	model_walsh_hadamard_transform->super.outputs = &model_walsh_hadamard_transform->output;
	model_walsh_hadamard_transform->super.output_size = 1;
	model_walsh_hadamard_transform->scale = scale;
	ccv_cnnp_model_copy_name(&model_walsh_hadamard_transform->super, name);
	return (ccv_cnnp_model_t*)model_walsh_hadamard_transform;
}

static ccv_cnnp_model_t* _ccv_cnnp_walsh_hadamard_transform_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_walsh_hadamard_transform_t* const self = (const ccv_cnnp_model_walsh_hadamard_transform_t*)super;
	return ccv_cnnp_walsh_hadamard_transform(self->scale, self->super.name);
}

// MARK - Hyper Connection Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t outputs[4];
	int count;
	int sinkhorn_iterations;
	float epsilon;
	float norm_epsilon;
	int operation;
} ccv_cnnp_model_hyper_connection_t;

static void _ccv_cnnp_hyper_connection_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_hyper_connection_build] -\n");
	const ccv_cnnp_model_hyper_connection_t* const self = (const ccv_cnnp_model_hyper_connection_t*)super;
	assert(input_size == (self->operation == 0 ? 3 : self->operation == 3 ? 6 : self->operation == 4 || self->operation == 5 ? 5 : 4));
	assert(output_size == (self->operation == 2 || self->operation == 4 ? 1 : self->operation == 3 || self->operation == 5 ? 4 : 3));
	ccv_nnc_tensor_param_t input_params[6];
	int i;
	for (i = 0; i < input_size; i++)
		input_params[i] = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
	ccv_nnc_tensor_param_t output_params[4];
	ccv_nnc_cmd_t hyper_connection = CMD_HYPER_CONNECTION_FORWARD(self->count, self->sinkhorn_iterations, self->epsilon);
	hyper_connection.info.hyper_connection.norm_epsilon = self->norm_epsilon;
	ccv_nnc_hint_tensor_auto(hyper_connection, input_params, input_size, ccv_nnc_no_hint, output_params, output_size);
	for (i = 0; i < output_size; i++)
		outputs[i] = ccv_nnc_tensor_symbol_new(graph, output_params[i], 0);
	ccv_nnc_graph_exec_symbol_new(graph, hyper_connection, inputs, input_size, outputs, output_size, "hyper_connection");
}

static ccv_cnnp_model_t* _ccv_cnnp_hyper_connection_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_hyper_connection_isa = {
	.build = _ccv_cnnp_hyper_connection_build,
	.copy = _ccv_cnnp_hyper_connection_copy,
};

ccv_cnnp_model_t* ccv_cnnp_hyper_connection(const int count, const int sinkhorn_iterations, const float epsilon, const float norm_epsilon, const int operation, const char* const name)
{
	assert(count > 0 && count <= 16);
	assert(sinkhorn_iterations > 0);
	assert(epsilon >= 0);
	assert(operation >= 0 && operation <= 5);
	assert((operation != 3 && operation != 5) || norm_epsilon > 0);
	ccv_cnnp_model_hyper_connection_t* const model_hyper_connection = (ccv_cnnp_model_hyper_connection_t*)cccalloc(1, sizeof(ccv_cnnp_model_hyper_connection_t));
	model_hyper_connection->super.isa = &ccv_cnnp_hyper_connection_isa;
	model_hyper_connection->super.input_size = operation == 0 ? 3 : operation == 3 ? 6 : operation == 4 || operation == 5 ? 5 : 4;
	model_hyper_connection->super.outputs = model_hyper_connection->outputs;
	model_hyper_connection->super.output_size = operation == 2 || operation == 4 ? 1 : operation == 3 || operation == 5 ? 4 : 3;
	model_hyper_connection->count = count;
	model_hyper_connection->sinkhorn_iterations = sinkhorn_iterations;
	model_hyper_connection->epsilon = epsilon;
	model_hyper_connection->norm_epsilon = norm_epsilon;
	model_hyper_connection->operation = operation;
	ccv_cnnp_model_copy_name(&model_hyper_connection->super, name);
	return (ccv_cnnp_model_t*)model_hyper_connection;
}

static ccv_cnnp_model_t* _ccv_cnnp_hyper_connection_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_hyper_connection_t* const self = (const ccv_cnnp_model_hyper_connection_t*)super;
	return ccv_cnnp_hyper_connection(self->count, self->sinkhorn_iterations, self->epsilon, self->norm_epsilon, self->operation, self->super.name);
}

// MARK - Causal Convolution Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t outputs[2];
	ccv_nnc_tensor_symbol_t weights;
	int kernel_size;
	int silu;
	int state_checkpoint_count;
	int has_dynamic_weights;
} ccv_cnnp_model_causal_convolution_t;

static void _ccv_cnnp_causal_convolution_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_causal_convolution_build] -\n");
	ccv_cnnp_model_causal_convolution_t* const self = (ccv_cnnp_model_causal_convolution_t*)super;
	assert(input_size == (self->has_dynamic_weights ? 3 : 2));
	assert(output_size == 2);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const int channels = params.dim[ccv_nnc_tensor_nd(params.dim) - 1];
	// The depthwise convolution's weight layout, so its checkpoints load as they are.
	ccv_nnc_tensor_param_t weights_params = params;
	memset(weights_params.dim, 0, sizeof(weights_params.dim));
	weights_params.format = CCV_TENSOR_FORMAT_NCHW;
	weights_params.dim[0] = channels;
	weights_params.dim[1] = 1;
	weights_params.dim[2] = self->kernel_size;
	weights_params.dim[3] = 1;
	if (!self->weights.graph)
		self->weights = ccv_nnc_tensor_symbol_new(graph, weights_params, "weights");
	const ccv_nnc_tensor_symbol_t weights = ccv_cnnp_model_get_symbol(super, self->weights);
	const ccv_nnc_cmd_t cmd = CMD_CAUSAL_CONVOLUTION_FORWARD(self->silu, self->state_checkpoint_count);
	ccv_nnc_tensor_param_t output_params[2];
	ccv_nnc_hint_tensor_auto(cmd, (ccv_nnc_tensor_param_t []){
			params,
			ccv_nnc_tensor_symbol_params(graph, inputs[1]),
			weights_params,
		}, 3, ccv_nnc_no_hint, output_params, 2);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params[0], 0);
	outputs[1] = ccv_nnc_tensor_symbol_new(graph, output_params[1], 0);
	if (self->has_dynamic_weights)
		ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], weights, inputs[2]), outputs, output_size, "causal_convolution");
	else
		ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], weights), outputs, output_size, "causal_convolution");
}

static void _ccv_cnnp_causal_convolution_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_causal_convolution_t* const self = (ccv_cnnp_model_causal_convolution_t*)super;
	// Each channel's fan-in is its taps.
	const float bound = sqrtf(3) * sqrtf(2) / sqrtf(self->kernel_size);
	initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-bound, bound), ccv_nnc_no_hint, 0, 0, self->weights);
}

static void _ccv_cnnp_causal_convolution_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_causal_convolution_t* const self = (ccv_cnnp_model_causal_convolution_t*)super;
	add_to_array(parameters, self->weights, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_causal_convolution_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_causal_convolution_isa = {
	.build = _ccv_cnnp_causal_convolution_build,
	.init_states = _ccv_cnnp_causal_convolution_init_states,
	.add_to_parameter = _ccv_cnnp_causal_convolution_add_to_parameter,
	.copy = _ccv_cnnp_causal_convolution_copy,
};

ccv_cnnp_model_t* ccv_cnnp_causal_convolution(const int kernel_size, const int silu, const int state_checkpoint_count, const int has_dynamic_weights, const int is_trainable, const char* const name)
{
	// One tap has no previous rows to carry.
	assert(kernel_size >= 2);
	ccv_cnnp_model_causal_convolution_t* const model_causal_convolution = (ccv_cnnp_model_causal_convolution_t*)cccalloc(1, sizeof(ccv_cnnp_model_causal_convolution_t));
	model_causal_convolution->super.isa = &ccv_cnnp_causal_convolution_isa;
	model_causal_convolution->super.input_size = has_dynamic_weights ? 3 : 2;
	model_causal_convolution->super.outputs = model_causal_convolution->outputs;
	model_causal_convolution->super.output_size = 2;
	model_causal_convolution->super.is_trainable = is_trainable;
	model_causal_convolution->weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_causal_convolution->weights.graph = 0;
	model_causal_convolution->kernel_size = kernel_size;
	model_causal_convolution->silu = silu;
	model_causal_convolution->state_checkpoint_count = state_checkpoint_count;
	model_causal_convolution->has_dynamic_weights = has_dynamic_weights;
	ccv_cnnp_model_copy_name(&model_causal_convolution->super, name);
	return (ccv_cnnp_model_t*)model_causal_convolution;
}

static ccv_cnnp_model_t* _ccv_cnnp_causal_convolution_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_causal_convolution_t* const self = (const ccv_cnnp_model_causal_convolution_t*)super;
	return ccv_cnnp_causal_convolution(self->kernel_size, self->silu, self->state_checkpoint_count, self->has_dynamic_weights, self->super.is_trainable, super->name);
}

// MARK - Attention Residual Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t weights;
	int queries;
	float epsilon;
	float scale;
	ccv_nnc_tensor_symbol_t outputs[1];
} ccv_cnnp_model_attention_residual_t;

static void _ccv_cnnp_attention_residual_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_attention_residual_build] -\n");
	ccv_cnnp_model_attention_residual_t* const self = (ccv_cnnp_model_attention_residual_t*)super;
	assert(input_size == 2);
	assert(output_size == self->queries);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[1]);
	const int channels = params.dim[ccv_nnc_tensor_nd(params.dim) - 1];
	ccv_nnc_tensor_param_t weights_params = params;
	memset(weights_params.dim, 0, sizeof(weights_params.dim));
	weights_params.dim[0] = self->queries;
	weights_params.dim[1] = channels;
	if (!self->weights.graph)
		self->weights = ccv_nnc_tensor_symbol_new(graph, weights_params, "weights");
	const ccv_nnc_tensor_symbol_t weights = ccv_cnnp_model_get_symbol(super, self->weights);
	const ccv_nnc_cmd_t cmd = CMD_ATTENTION_RESIDUAL_FORWARD(self->epsilon, self->scale);
	int i;
	// Every output has the partial state's shape.
	for (i = 0; i < output_size; i++)
		outputs[i] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], weights), outputs, output_size, "attention_residual");
}

static void _ccv_cnnp_attention_residual_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_attention_residual_t* const self = (ccv_cnnp_model_attention_residual_t*)super;
	// Zero queries weigh every state the same.
	initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->weights);
}

static void _ccv_cnnp_attention_residual_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_attention_residual_t* const self = (ccv_cnnp_model_attention_residual_t*)super;
	add_to_array(parameters, self->weights, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_attention_residual_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_attention_residual_isa = {
	.build = _ccv_cnnp_attention_residual_build,
	.init_states = _ccv_cnnp_attention_residual_init_states,
	.add_to_parameter = _ccv_cnnp_attention_residual_add_to_parameter,
	.copy = _ccv_cnnp_attention_residual_copy,
};

ccv_cnnp_model_t* ccv_cnnp_attention_residual(const int queries, const float epsilon, const float scale, const int is_trainable, const char* const name)
{
	assert(queries >= 1);
	ccv_cnnp_model_attention_residual_t* const model_attention_residual = (ccv_cnnp_model_attention_residual_t*)cccalloc(1, sizeof(ccv_cnnp_model_attention_residual_t) + sizeof(ccv_nnc_tensor_symbol_t) * (queries - 1));
	model_attention_residual->super.isa = &ccv_cnnp_attention_residual_isa;
	model_attention_residual->super.input_size = 2;
	model_attention_residual->super.outputs = model_attention_residual->outputs;
	model_attention_residual->super.output_size = queries;
	model_attention_residual->super.is_trainable = is_trainable;
	model_attention_residual->weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_attention_residual->weights.graph = 0;
	model_attention_residual->queries = queries;
	model_attention_residual->epsilon = epsilon;
	model_attention_residual->scale = scale;
	ccv_cnnp_model_copy_name(&model_attention_residual->super, name);
	return (ccv_cnnp_model_t*)model_attention_residual;
}

static ccv_cnnp_model_t* _ccv_cnnp_attention_residual_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_attention_residual_t* const self = (const ccv_cnnp_model_attention_residual_t*)super;
	return ccv_cnnp_attention_residual(self->queries, self->epsilon, self->scale, self->super.is_trainable, super->name);
}

// MARK - Gated Delta Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t outputs[2];
	int log_decay;
	int state_checkpoint_count;
	int qk_l2norm;
	float q_scale;
	int sigmoid_gate;
	float gate_lower_bound;
	int sigmoid_beta;
	int softplus_gate;
} ccv_cnnp_model_gated_delta_t;

static void _ccv_cnnp_gated_delta_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_gated_delta_build] -\n");
	ccv_cnnp_model_gated_delta_t* const self = (ccv_cnnp_model_gated_delta_t*)super;
	assert(input_size == ((self->sigmoid_gate || self->softplus_gate) ? 8 : 6) || (self->softplus_gate && self->log_decay && input_size == 7));
	assert(output_size == 2);
	ccv_nnc_tensor_param_t input_params[8];
	int i;
	for (i = 0; i < input_size; i++)
		input_params[i] = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
	ccv_nnc_tensor_param_t output_params[2];
	ccv_nnc_cmd_t gated_delta = CMD_GATED_DELTA_FORWARD(self->log_decay, self->state_checkpoint_count);
	gated_delta.info.gated_delta.qk_l2norm = self->qk_l2norm;
	gated_delta.info.gated_delta.q_scale = self->q_scale;
	gated_delta.info.gated_delta.sigmoid_gate = self->sigmoid_gate;
	gated_delta.info.gated_delta.gate_lower_bound = self->gate_lower_bound;
	gated_delta.info.gated_delta.sigmoid_beta = self->sigmoid_beta;
	gated_delta.info.gated_delta.softplus_gate = self->softplus_gate;
	ccv_nnc_hint_tensor_auto(gated_delta, input_params, input_size, ccv_nnc_no_hint, output_params, 2);
	for (i = 0; i < 2; i++)
		outputs[i] = ccv_nnc_tensor_symbol_new(graph, output_params[i], 0);
	ccv_nnc_graph_exec_symbol_new(graph, gated_delta, inputs, input_size, outputs, output_size, "gated_delta");
}

static ccv_cnnp_model_t* _ccv_cnnp_gated_delta_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_gated_delta_isa = {
	.build = _ccv_cnnp_gated_delta_build,
	.copy = _ccv_cnnp_gated_delta_copy,
};

ccv_cnnp_model_t* ccv_cnnp_gated_delta(const int log_decay, const int state_checkpoint_count, const int qk_l2norm, const float q_scale, const int sigmoid_gate, const float gate_lower_bound, const int sigmoid_beta, const int softplus_gate, const char* const name)
{
	assert(!(sigmoid_gate && softplus_gate));
	ccv_cnnp_model_gated_delta_t* const model_gated_delta = (ccv_cnnp_model_gated_delta_t*)cccalloc(1, sizeof(ccv_cnnp_model_gated_delta_t));
	model_gated_delta->super.isa = &ccv_cnnp_gated_delta_isa;
	// Softplus accepts separate decay and beta or a single packed tensor.
	model_gated_delta->super.input_size = softplus_gate ? 0 : (sigmoid_gate ? 8 : 6);
	model_gated_delta->super.outputs = model_gated_delta->outputs;
	model_gated_delta->super.output_size = 2;
	model_gated_delta->log_decay = log_decay;
	model_gated_delta->state_checkpoint_count = state_checkpoint_count;
	model_gated_delta->qk_l2norm = qk_l2norm;
	model_gated_delta->q_scale = q_scale;
	model_gated_delta->sigmoid_gate = sigmoid_gate;
	model_gated_delta->gate_lower_bound = gate_lower_bound;
	model_gated_delta->sigmoid_beta = sigmoid_beta;
	model_gated_delta->softplus_gate = softplus_gate;
	ccv_cnnp_model_copy_name(&model_gated_delta->super, name);
	return (ccv_cnnp_model_t*)model_gated_delta;
}

static ccv_cnnp_model_t* _ccv_cnnp_gated_delta_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_gated_delta_t* const self = (const ccv_cnnp_model_gated_delta_t*)super;
	ccv_cnnp_model_t* const copy = ccv_cnnp_gated_delta(self->log_decay, self->state_checkpoint_count, self->qk_l2norm, self->q_scale, self->sigmoid_gate, self->gate_lower_bound, self->sigmoid_beta, self->softplus_gate, super->name);
	copy->input_size = super->input_size;
	return copy;
}

// MARK - Cmul Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int conjugate;
} ccv_cnnp_model_cmul_t;

static void _ccv_cnnp_cmul_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_cmul_build] -\n");
	assert(input_size == 2);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params[2];
	int i;
	for (i = 0; i < 2; i++)
		input_params[i] = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_cmd_t mul = CMD_CMUL_FORWARD();
	mul.info.cmul.conjugate = ((ccv_cnnp_model_cmul_t*)super)->conjugate;
	ccv_nnc_hint_tensor_auto(mul, input_params, 2, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, mul, inputs, input_size, outputs, output_size, "cmul");
}

static ccv_cnnp_model_t* _ccv_cnnp_cmul_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_cmul_isa = {
	.build = _ccv_cnnp_cmul_build,
	.copy = _ccv_cnnp_cmul_copy,
};

ccv_cnnp_model_t* ccv_cnnp_cmul(const int conjugate, const char* const name)
{
	assert(conjugate == 0 || conjugate == 1);
	ccv_cnnp_model_cmul_t* const model_cmul = (ccv_cnnp_model_cmul_t*)cccalloc(1, sizeof(ccv_cnnp_model_cmul_t));
	model_cmul->super.isa = &ccv_cnnp_cmul_isa;
	model_cmul->super.input_size = 2;
	model_cmul->super.outputs = &model_cmul->output;
	model_cmul->super.output_size = 1;
	model_cmul->conjugate = conjugate;
	ccv_cnnp_model_copy_name(&model_cmul->super, name);
	return (ccv_cnnp_model_t*)model_cmul;
}

static ccv_cnnp_model_t* _ccv_cnnp_cmul_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_cmul_t* const self = (const ccv_cnnp_model_cmul_t*)super;
	return ccv_cnnp_cmul(self->conjugate, super->name);
}

// MARK - Transpose Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int transpose[2];
} ccv_cnnp_model_transpose_t;

static void _ccv_cnnp_transpose_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_transpose_t* const self = (ccv_cnnp_model_transpose_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_transpose_build] (%d, %d)\n", self->transpose[0], self->transpose[1]);
	assert(input_size == 1);
	assert(output_size == 1);
	if (self->transpose[0] == self->transpose[1])
	{
		outputs[0] = inputs[0];
		return;
	}
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t transpose = CMD_TRANSPOSE_FORWARD(self->transpose[0], self->transpose[1]);
	ccv_nnc_hint_tensor_auto(transpose, (ccv_nnc_tensor_param_t []){
			params,
		}, 1, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t transpose_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, transpose, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(transpose_output), "transpose");
	outputs[0] = transpose_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_transpose_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_transpose_isa = {
	.build = _ccv_cnnp_transpose_build,
	.copy = _ccv_cnnp_transpose_copy,
};

ccv_cnnp_model_t* ccv_cnnp_transpose(const int axis_a, const int axis_b, const char* const name)
{
	ccv_cnnp_model_transpose_t* const model_transpose = (ccv_cnnp_model_transpose_t*)cccalloc(1, sizeof(ccv_cnnp_model_transpose_t));
	model_transpose->super.isa = &ccv_cnnp_transpose_isa;
	model_transpose->super.input_size = 1;
	model_transpose->super.outputs = &model_transpose->output;
	model_transpose->super.output_size = 1;
	model_transpose->transpose[0] = axis_a;
	model_transpose->transpose[1] = axis_b;
	ccv_cnnp_model_copy_name(&model_transpose->super, name);
	return (ccv_cnnp_model_t*)model_transpose;
}

static ccv_cnnp_model_t* _ccv_cnnp_transpose_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_transpose_t* const self = (const ccv_cnnp_model_transpose_t*)super;
	return ccv_cnnp_transpose(self->transpose[0], self->transpose[1], self->super.name);
}

// MARK - Layer Norm Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t bias;
	ccv_nnc_tensor_symbol_t scale;
	ccv_nnc_cmd_param_t params;
} ccv_cnnp_model_layer_norm_t;

static void _ccv_cnnp_layer_norm_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_layer_norm_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_layer_norm_t* const self = (ccv_cnnp_model_layer_norm_t*)super;
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t bias_params = params;
	const int nd = ccv_nnc_tensor_nd(params.dim);
	int i;
	for (i = 0; i < nd; i++)
		bias_params.dim[i] = 1;
	for (i = 0; i < self->params.lnorm.count; i++)
		bias_params.dim[self->params.lnorm.axis[i]] = params.dim[self->params.lnorm.axis[i]];
	if (self->params.lnorm.elementwise_affine)
	{
		// Both scale and bias are shared between if this model is reused.
		if (!self->scale.graph)
			self->scale = ccv_nnc_tensor_symbol_new(graph, bias_params, "scale");
		if (!self->bias.graph)
			self->bias = ccv_nnc_tensor_symbol_new(graph, bias_params, "bias");
	}
	const ccv_nnc_tensor_symbol_t scale = self->params.lnorm.elementwise_affine ? ccv_cnnp_model_get_symbol(super, self->scale) : NO_TENSOR_SYMBOL;
	const ccv_nnc_tensor_symbol_t bias = self->params.lnorm.elementwise_affine ? ccv_cnnp_model_get_symbol(super, self->bias) : NO_TENSOR_SYMBOL;
	const ccv_nnc_cmd_t layer_norm = ccv_nnc_cmd(CCV_NNC_LAYER_NORM_FORWARD, 0, self->params, 0);
	ccv_nnc_tensor_param_t output_params[3];
	if (self->params.lnorm.elementwise_affine)
		ccv_nnc_hint_tensor_auto(layer_norm, (ccv_nnc_tensor_param_t []){
				params,
				bias_params,
				bias_params,
			}, 3, ccv_nnc_no_hint, output_params, 3);
	else
		ccv_nnc_hint_tensor_auto(layer_norm, (ccv_nnc_tensor_param_t []){
				params,
			}, 1, ccv_nnc_no_hint, output_params, 3);
	const ccv_nnc_tensor_symbol_t output = ccv_nnc_tensor_symbol_new(graph, output_params[0], 0);
	const ccv_nnc_tensor_symbol_t saved_mean = ccv_nnc_tensor_symbol_new(graph, output_params[1], "saved_mean");
	const ccv_nnc_tensor_symbol_t saved_inv_std = ccv_nnc_tensor_symbol_new(graph, output_params[2], "saved_inv_std");
	if (self->params.lnorm.elementwise_affine)
		ccv_nnc_graph_exec_symbol_new(graph, layer_norm, TENSOR_SYMBOL_LIST(inputs[0], scale, bias), TENSOR_SYMBOL_LIST(output, saved_mean, saved_inv_std), "layer_norm");
	else
		ccv_nnc_graph_exec_symbol_new(graph, layer_norm, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(output, saved_mean, saved_inv_std), "layer_norm");
	outputs[0] = output;
}

static void _ccv_cnnp_layer_norm_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_layer_norm_t* const self = (ccv_cnnp_model_layer_norm_t*)super;
	if (self->scale.graph)
		initializer(context, CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, 0, self->scale);
	if (self->bias.graph)
		initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->bias);
}

static void _ccv_cnnp_layer_norm_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_layer_norm_t* const self = (ccv_cnnp_model_layer_norm_t*)super;
	if (self->scale.graph)
		add_to_array(parameters, self->scale, is_trainable);
	if (self->bias.graph)
		add_to_array(parameters, self->bias, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_layer_norm_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_layer_norm_isa = {
	.build = _ccv_cnnp_layer_norm_build,
	.init_states = _ccv_cnnp_layer_norm_init_states,
	.add_to_parameter = _ccv_cnnp_layer_norm_add_to_parameter,
	.copy = _ccv_cnnp_layer_norm_copy,
};

ccv_cnnp_model_t* ccv_cnnp_layer_norm(const float epsilon, const int axis[CCV_NNC_MAX_DIM_ALLOC], const int axis_count, const int elementwise_affine, const float scale, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_layer_norm_t* const model_layer_norm = (ccv_cnnp_model_layer_norm_t*)cccalloc(1, sizeof(ccv_cnnp_model_layer_norm_t));
	model_layer_norm->super.isa = &ccv_cnnp_layer_norm_isa;
	model_layer_norm->super.input_size = 1;
	model_layer_norm->super.outputs = &model_layer_norm->output;
	model_layer_norm->super.output_size = 1;
	model_layer_norm->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_layer_norm->super, name);
	model_layer_norm->scale.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_layer_norm->scale.graph = 0;
	model_layer_norm->bias.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_layer_norm->bias.graph = 0;
	model_layer_norm->params.lnorm.epsilon = epsilon;
	model_layer_norm->params.lnorm.scale = scale;
	model_layer_norm->params.lnorm.count = axis_count;
	model_layer_norm->params.lnorm.elementwise_affine = elementwise_affine;
	memcpy(model_layer_norm->params.lnorm.axis, axis, sizeof(int) * axis_count);
	return (ccv_cnnp_model_t*)model_layer_norm;
}

static ccv_cnnp_model_t* _ccv_cnnp_layer_norm_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_layer_norm_t* const self = (const ccv_cnnp_model_layer_norm_t*)super;
	return ccv_cnnp_layer_norm(self->params.lnorm.epsilon, self->params.lnorm.axis, self->params.lnorm.count, self->params.lnorm.elementwise_affine, self->params.lnorm.scale, self->super.is_trainable, self->super.name);
}

// MARK - Group Norm Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t bias;
	ccv_nnc_tensor_symbol_t scale;
	ccv_nnc_cmd_param_t params;
} ccv_cnnp_model_group_norm_t;

static void _ccv_cnnp_group_norm_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_group_norm_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_group_norm_t* const self = (ccv_cnnp_model_group_norm_t*)super;
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t bias_params = params;
	const int nd = ccv_nnc_tensor_nd(params.dim);
	int i;
	for (i = 0; i < nd; i++)
		bias_params.dim[i] = 1;
	bias_params.dim[self->params.gnorm.group_axis] = params.dim[self->params.gnorm.group_axis];
	if (self->params.gnorm.elementwise_affine)
	{
		// Both scale and bias are shared between if this model is reused.
		if (!self->scale.graph)
			self->scale = ccv_nnc_tensor_symbol_new(graph, bias_params, "scale");
		if (!self->bias.graph)
			self->bias = ccv_nnc_tensor_symbol_new(graph, bias_params, "bias");
	}
	const ccv_nnc_tensor_symbol_t scale = self->params.gnorm.elementwise_affine ? ccv_cnnp_model_get_symbol(super, self->scale) : NO_TENSOR_SYMBOL;
	const ccv_nnc_tensor_symbol_t bias = self->params.gnorm.elementwise_affine ? ccv_cnnp_model_get_symbol(super, self->bias) : NO_TENSOR_SYMBOL;
	const ccv_nnc_cmd_t group_norm = ccv_nnc_cmd(CCV_NNC_GROUP_NORM_FORWARD, 0, self->params, 0);
	ccv_nnc_tensor_param_t output_params[3];
	if (self->params.gnorm.elementwise_affine)
		ccv_nnc_hint_tensor_auto(group_norm, (ccv_nnc_tensor_param_t []){
				params,
				bias_params,
				bias_params,
			}, 3, ccv_nnc_no_hint, output_params, 3);
	else
		ccv_nnc_hint_tensor_auto(group_norm, (ccv_nnc_tensor_param_t []){
				params,
			}, 1, ccv_nnc_no_hint, output_params, 3);
	const ccv_nnc_tensor_symbol_t output = ccv_nnc_tensor_symbol_new(graph, output_params[0], 0);
	const ccv_nnc_tensor_symbol_t saved_mean = ccv_nnc_tensor_symbol_new(graph, output_params[1], "saved_mean");
	const ccv_nnc_tensor_symbol_t saved_inv_std = ccv_nnc_tensor_symbol_new(graph, output_params[2], "saved_inv_std");
	if (self->params.gnorm.elementwise_affine)
		ccv_nnc_graph_exec_symbol_new(graph, group_norm, TENSOR_SYMBOL_LIST(inputs[0], scale, bias), TENSOR_SYMBOL_LIST(output, saved_mean, saved_inv_std), "group_norm");
	else
		ccv_nnc_graph_exec_symbol_new(graph, group_norm, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(output, saved_mean, saved_inv_std), "group_norm");
	outputs[0] = output;
}

static void _ccv_cnnp_group_norm_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_group_norm_t* const self = (ccv_cnnp_model_group_norm_t*)super;
	if (self->scale.graph)
		initializer(context, CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, 0, self->scale);
	if (self->bias.graph)
		initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->bias);
}

static void _ccv_cnnp_group_norm_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_group_norm_t* const self = (ccv_cnnp_model_group_norm_t*)super;
	if (self->scale.graph)
		add_to_array(parameters, self->scale, is_trainable);
	if (self->bias.graph)
		add_to_array(parameters, self->bias, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_group_norm_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_group_norm_isa = {
	.build = _ccv_cnnp_group_norm_build,
	.init_states = _ccv_cnnp_group_norm_init_states,
	.add_to_parameter = _ccv_cnnp_group_norm_add_to_parameter,
	.copy = _ccv_cnnp_group_norm_copy,
};

ccv_cnnp_model_t* ccv_cnnp_group_norm(const int group_axis, const int groups, const float epsilon, const int reduce_axis[CCV_NNC_MAX_DIM_ALLOC], const int axis_count, const int elementwise_affine, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_group_norm_t* const model_group_norm = (ccv_cnnp_model_group_norm_t*)cccalloc(1, sizeof(ccv_cnnp_model_group_norm_t));
	model_group_norm->super.isa = &ccv_cnnp_group_norm_isa;
	model_group_norm->super.input_size = 1;
	model_group_norm->super.outputs = &model_group_norm->output;
	model_group_norm->super.output_size = 1;
	model_group_norm->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_group_norm->super, name);
	model_group_norm->scale.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_group_norm->scale.graph = 0;
	model_group_norm->bias.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_group_norm->bias.graph = 0;
	model_group_norm->params.gnorm.group_axis = group_axis;
	model_group_norm->params.gnorm.groups = groups;
	model_group_norm->params.gnorm.epsilon = epsilon;
	model_group_norm->params.gnorm.reduce_count = axis_count;
	model_group_norm->params.gnorm.elementwise_affine = elementwise_affine;
	memcpy(model_group_norm->params.gnorm.reduce_axis, reduce_axis, sizeof(int) * axis_count);
	return (ccv_cnnp_model_t*)model_group_norm;
}

static ccv_cnnp_model_t* _ccv_cnnp_group_norm_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_group_norm_t* const self = (const ccv_cnnp_model_group_norm_t*)super;
	return ccv_cnnp_group_norm(self->params.gnorm.group_axis, self->params.gnorm.groups, self->params.gnorm.epsilon, self->params.gnorm.reduce_axis, self->params.gnorm.reduce_count, self->params.gnorm.elementwise_affine, self->super.is_trainable, self->super.name);
}

// MARK - RMSNorm Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t scale;
	ccv_nnc_cmd_param_t params;
} ccv_cnnp_model_rmsnorm_t;

static void _ccv_cnnp_rmsnorm_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_rmsnorm_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_rmsnorm_t* const self = (ccv_cnnp_model_rmsnorm_t*)super;
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t scale_params = params;
	const int nd = ccv_nnc_tensor_nd(params.dim);
	int i;
	for (i = 0; i < nd; i++)
		scale_params.dim[i] = 1;
	for (i = 0; i < self->params.rmsnorm.count; i++)
		scale_params.dim[self->params.rmsnorm.axis[i]] = params.dim[self->params.rmsnorm.axis[i]];
	// Both scale and bias are shared between if this model is reused.
	if (self->params.rmsnorm.elementwise_affine)
	{
		if (!self->scale.graph)
			self->scale = ccv_nnc_tensor_symbol_new(graph, scale_params, "scale");
	}
	const ccv_nnc_tensor_symbol_t scale = self->params.rmsnorm.elementwise_affine ? ccv_cnnp_model_get_symbol(super, self->scale) : NO_TENSOR_SYMBOL;
	const ccv_nnc_cmd_t rmsnorm = ccv_nnc_cmd(CCV_NNC_RMSNORM_FORWARD, 0, self->params, 0);
	ccv_nnc_tensor_param_t output_params[2];
	if (self->params.rmsnorm.elementwise_affine)
		ccv_nnc_hint_tensor_auto(rmsnorm, (ccv_nnc_tensor_param_t []){
				params,
				scale_params,
			}, 2, ccv_nnc_no_hint, output_params, 2);
	else
		ccv_nnc_hint_tensor_auto(rmsnorm, (ccv_nnc_tensor_param_t []){
				params,
			}, 1, ccv_nnc_no_hint, output_params, 2);
	const ccv_nnc_tensor_symbol_t output = ccv_nnc_tensor_symbol_new(graph, output_params[0], 0);
	const ccv_nnc_tensor_symbol_t saved_inv_std = ccv_nnc_tensor_symbol_new(graph, output_params[1], "saved_inv_std");
	if (self->params.rmsnorm.elementwise_affine)
		ccv_nnc_graph_exec_symbol_new(graph, rmsnorm, TENSOR_SYMBOL_LIST(inputs[0], scale), TENSOR_SYMBOL_LIST(output, saved_inv_std), "rmsnorm");
	else
		ccv_nnc_graph_exec_symbol_new(graph, rmsnorm, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(output, saved_inv_std), "rmsnorm");
	outputs[0] = output;
}

static void _ccv_cnnp_rmsnorm_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_rmsnorm_t* const self = (ccv_cnnp_model_rmsnorm_t*)super;
	if (self->scale.graph)
		initializer(context, CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, 0, self->scale);
}

static void _ccv_cnnp_rmsnorm_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_rmsnorm_t* const self = (ccv_cnnp_model_rmsnorm_t*)super;
	if (self->scale.graph)
		add_to_array(parameters, self->scale, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_rmsnorm_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_rmsnorm_isa = {
	.build = _ccv_cnnp_rmsnorm_build,
	.init_states = _ccv_cnnp_rmsnorm_init_states,
	.add_to_parameter = _ccv_cnnp_rmsnorm_add_to_parameter,
	.copy = _ccv_cnnp_rmsnorm_copy,
};

ccv_cnnp_model_t* ccv_cnnp_rmsnorm(const float epsilon, const int axis[CCV_NNC_MAX_DIM_ALLOC], const int axis_count, const int elementwise_affine, const float scale, const int clip, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_rmsnorm_t* const model_rmsnorm = (ccv_cnnp_model_rmsnorm_t*)cccalloc(1, sizeof(ccv_cnnp_model_rmsnorm_t));
	model_rmsnorm->super.isa = &ccv_cnnp_rmsnorm_isa;
	model_rmsnorm->super.input_size = 1;
	model_rmsnorm->super.outputs = &model_rmsnorm->output;
	model_rmsnorm->super.output_size = 1;
	model_rmsnorm->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_rmsnorm->super, name);
	model_rmsnorm->scale.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_rmsnorm->scale.graph = 0;
	model_rmsnorm->params.rmsnorm.epsilon = epsilon;
	model_rmsnorm->params.rmsnorm.scale = scale;
	model_rmsnorm->params.rmsnorm.clip = clip;
	model_rmsnorm->params.rmsnorm.count = axis_count;
	model_rmsnorm->params.rmsnorm.elementwise_affine = elementwise_affine;
	memcpy(model_rmsnorm->params.lnorm.axis, axis, sizeof(int) * axis_count);
	return (ccv_cnnp_model_t*)model_rmsnorm;
}

static ccv_cnnp_model_t* _ccv_cnnp_rmsnorm_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_rmsnorm_t* const self = (const ccv_cnnp_model_rmsnorm_t*)super;
	return ccv_cnnp_rmsnorm(self->params.rmsnorm.epsilon, self->params.rmsnorm.axis, self->params.rmsnorm.count, self->params.rmsnorm.elementwise_affine, self->params.rmsnorm.scale, self->params.rmsnorm.clip, self->super.is_trainable, self->super.name);
}

// MARK - Hyper Connection Normalized Read Layer

// The normalized read owns a single RMSNorm scale initialized to one.
static void _ccv_cnnp_hyper_connection_read_normed_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_hyper_connection_read_normed_build] -\n");
	assert(input_size == 2);
	assert(output_size == 1);
	ccv_cnnp_model_rmsnorm_t* const self = (ccv_cnnp_model_rmsnorm_t*)super;
	const ccv_nnc_tensor_param_t residual = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const ccv_nnc_tensor_param_t pre = ccv_nnc_tensor_symbol_params(graph, inputs[1]);
	const int nd = ccv_nnc_tensor_nd(residual.dim);
	assert(nd >= 2);
	assert(residual.datatype == CCV_32F && pre.datatype == CCV_32F);
	if (!self->scale.graph)
	{
		ccv_nnc_tensor_param_t scale_params = residual;
		int i;
		for (i = 0; i < nd - 2; i++)
			scale_params.dim[i] = 1;
		scale_params.dim[nd - 2] = residual.dim[nd - 1];
		scale_params.dim[nd - 1] = 0;
		self->scale = ccv_nnc_tensor_symbol_new(graph, scale_params, "scale");
	}
	const ccv_nnc_tensor_symbol_t scale = ccv_cnnp_model_get_symbol(super, self->scale);
	ccv_nnc_cmd_param_t params = self->params;
	params.hyper_connection.count = residual.dim[nd - 2];
	const ccv_nnc_cmd_t cmd = ccv_nnc_cmd(CCV_NNC_HYPER_CONNECTION_FORWARD, 0, params, 0);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_hint_tensor_auto(cmd, TENSOR_PARAM_LIST(residual, pre, ccv_nnc_tensor_symbol_params(scale.graph, scale)), ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], scale), outputs, 1, "hyper_connection_read_normed");
}

static ccv_cnnp_model_t* _ccv_cnnp_hyper_connection_read_normed_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_rmsnorm_t* const self = (const ccv_cnnp_model_rmsnorm_t*)super;
	return ccv_cnnp_hyper_connection_read_normed(self->params.hyper_connection.norm_epsilon, self->params.hyper_connection.output_datatype, self->super.name);
}

static const ccv_cnnp_model_vtab_t ccv_cnnp_hyper_connection_read_normed_isa = {
	.build = _ccv_cnnp_hyper_connection_read_normed_build,
	.init_states = _ccv_cnnp_rmsnorm_init_states,
	.add_to_parameter = _ccv_cnnp_rmsnorm_add_to_parameter,
	.copy = _ccv_cnnp_hyper_connection_read_normed_copy,
};

ccv_cnnp_model_t* ccv_cnnp_hyper_connection_read_normed(const float norm_epsilon, const int output_datatype, const char* const name)
{
	assert(norm_epsilon > 0);
	assert(output_datatype == CCV_32F || output_datatype == CCV_16F);
	ccv_cnnp_model_rmsnorm_t* const model = (ccv_cnnp_model_rmsnorm_t*)cccalloc(1, sizeof(ccv_cnnp_model_rmsnorm_t));
	model->super.isa = &ccv_cnnp_hyper_connection_read_normed_isa;
	model->super.input_size = 2;
	model->super.outputs = &model->output;
	model->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model->super, name);
	model->scale.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model->params.hyper_connection.norm_epsilon = norm_epsilon;
	model->params.hyper_connection.output_datatype = output_datatype;
	return (ccv_cnnp_model_t*)model;
}

// MARK - RMSNorm CMul Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t scale;
	ccv_nnc_cmd_param_t params;
} ccv_cnnp_model_rmsnorm_cmul_t;

static void _ccv_cnnp_rmsnorm_cmul_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_rmsnorm_cmul_build] -\n");
	assert(input_size == 2);
	assert(output_size == 1);
	ccv_cnnp_model_rmsnorm_cmul_t* const self = (ccv_cnnp_model_rmsnorm_cmul_t*)super;
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const ccv_nnc_tensor_param_t rotation_params = ccv_nnc_tensor_symbol_params(graph, inputs[1]);
	ccv_nnc_tensor_param_t scale_params = params;
	const int nd = ccv_nnc_tensor_nd(params.dim);
	int i;
	for (i = 0; i < nd; i++)
		scale_params.dim[i] = 1;
	for (i = 0; i < self->params.rmsnorm_cmul.count; i++)
		scale_params.dim[self->params.rmsnorm_cmul.axis[i]] = params.dim[self->params.rmsnorm_cmul.axis[i]];
	if (self->params.rmsnorm_cmul.elementwise_affine)
	{
		if (!self->scale.graph)
			self->scale = ccv_nnc_tensor_symbol_new(graph, scale_params, "scale");
	}
	const ccv_nnc_tensor_symbol_t scale = self->params.rmsnorm_cmul.elementwise_affine ? ccv_cnnp_model_get_symbol(super, self->scale) : NO_TENSOR_SYMBOL;
	const ccv_nnc_cmd_t rmsnorm_cmul = ccv_nnc_cmd(CCV_NNC_RMSNORM_CMUL_FORWARD, 0, self->params, 0);
	ccv_nnc_tensor_param_t output_params;
	if (self->params.rmsnorm_cmul.elementwise_affine)
		ccv_nnc_hint_tensor_auto(rmsnorm_cmul, (ccv_nnc_tensor_param_t []){
				params,
				rotation_params,
				scale_params,
			}, 3, ccv_nnc_no_hint, &output_params, 1);
	else
		ccv_nnc_hint_tensor_auto(rmsnorm_cmul, (ccv_nnc_tensor_param_t []){
				params,
				rotation_params,
			}, 2, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	if (self->params.rmsnorm_cmul.elementwise_affine)
		ccv_nnc_graph_exec_symbol_new(graph, rmsnorm_cmul, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], scale), outputs, output_size, "rmsnorm_cmul");
	else
		ccv_nnc_graph_exec_symbol_new(graph, rmsnorm_cmul, inputs, input_size, outputs, output_size, "rmsnorm_cmul");
}

static void _ccv_cnnp_rmsnorm_cmul_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_rmsnorm_cmul_t* const self = (ccv_cnnp_model_rmsnorm_cmul_t*)super;
	if (self->scale.graph)
		initializer(context, CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, 0, self->scale);
}

static void _ccv_cnnp_rmsnorm_cmul_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_rmsnorm_cmul_t* const self = (ccv_cnnp_model_rmsnorm_cmul_t*)super;
	if (self->scale.graph)
		add_to_array(parameters, self->scale, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_rmsnorm_cmul_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_rmsnorm_cmul_isa = {
	.build = _ccv_cnnp_rmsnorm_cmul_build,
	.init_states = _ccv_cnnp_rmsnorm_cmul_init_states,
	.add_to_parameter = _ccv_cnnp_rmsnorm_cmul_add_to_parameter,
	.copy = _ccv_cnnp_rmsnorm_cmul_copy,
};

ccv_cnnp_model_t* ccv_cnnp_rmsnorm_cmul(const float epsilon, const int axis[CCV_NNC_MAX_DIM_ALLOC], const int axis_count, const int elementwise_affine, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_rmsnorm_cmul_t* const model_rmsnorm_cmul = (ccv_cnnp_model_rmsnorm_cmul_t*)cccalloc(1, sizeof(ccv_cnnp_model_rmsnorm_cmul_t));
	model_rmsnorm_cmul->super.isa = &ccv_cnnp_rmsnorm_cmul_isa;
	model_rmsnorm_cmul->super.input_size = 2;
	model_rmsnorm_cmul->super.outputs = &model_rmsnorm_cmul->output;
	model_rmsnorm_cmul->super.output_size = 1;
	model_rmsnorm_cmul->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_rmsnorm_cmul->super, name);
	model_rmsnorm_cmul->scale.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_rmsnorm_cmul->scale.graph = 0;
	model_rmsnorm_cmul->params.rmsnorm_cmul.epsilon = epsilon;
	model_rmsnorm_cmul->params.rmsnorm_cmul.count = axis_count;
	model_rmsnorm_cmul->params.rmsnorm_cmul.elementwise_affine = elementwise_affine;
	memcpy(model_rmsnorm_cmul->params.rmsnorm_cmul.axis, axis, sizeof(int) * axis_count);
	return (ccv_cnnp_model_t*)model_rmsnorm_cmul;
}

static ccv_cnnp_model_t* _ccv_cnnp_rmsnorm_cmul_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_rmsnorm_cmul_t* const self = (const ccv_cnnp_model_rmsnorm_cmul_t*)super;
	return ccv_cnnp_rmsnorm_cmul(self->params.rmsnorm_cmul.epsilon, self->params.rmsnorm_cmul.axis, self->params.rmsnorm_cmul.count, self->params.rmsnorm_cmul.elementwise_affine, self->super.is_trainable, self->super.name);
}

// MARK - RMSNorm Gated Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t scale;
	ccv_nnc_cmd_param_t params;
	int scale_axis[CCV_NNC_MAX_DIM_ALLOC];
	int scale_axis_count;
} ccv_cnnp_model_rmsnorm_gated_t;

static void _ccv_cnnp_rmsnorm_gated_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_rmsnorm_gated_build] -\n");
	assert(input_size == 2);
	assert(output_size == 1);
	ccv_cnnp_model_rmsnorm_gated_t* const self = (ccv_cnnp_model_rmsnorm_gated_t*)super;
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const ccv_nnc_tensor_param_t gate_params = ccv_nnc_tensor_symbol_params(graph, inputs[1]);
	ccv_nnc_tensor_param_t scale_params = params;
	const int nd = ccv_nnc_tensor_nd(params.dim);
	int i;
	for (i = 0; i < nd; i++)
		scale_params.dim[i] = 1;
	for (i = 0; i < self->scale_axis_count; i++)
	{
		const int axis = self->scale_axis[i];
		assert(axis >= 0 && axis < nd);
		scale_params.dim[axis] = params.dim[axis];
	}
	if (self->params.rmsnorm_gated.norm_after_gate)
		scale_params.datatype = CCV_32F;
	if (self->params.rmsnorm_gated.elementwise_affine)
	{
		if (!self->scale.graph)
			self->scale = ccv_nnc_tensor_symbol_new(graph, scale_params, "scale");
	}
	const ccv_nnc_tensor_symbol_t scale = self->params.rmsnorm_gated.elementwise_affine ? ccv_cnnp_model_get_symbol(super, self->scale) : NO_TENSOR_SYMBOL;
	const ccv_nnc_cmd_t rmsnorm_gated = ccv_nnc_cmd(CCV_NNC_RMSNORM_GATED_FORWARD, 0, self->params, 0);
	ccv_nnc_tensor_param_t output_params;
	if (self->params.rmsnorm_gated.elementwise_affine)
		ccv_nnc_hint_tensor_auto(rmsnorm_gated, (ccv_nnc_tensor_param_t []){
				params,
				gate_params,
				scale_params,
			}, 3, ccv_nnc_no_hint, &output_params, 1);
	else
		ccv_nnc_hint_tensor_auto(rmsnorm_gated, (ccv_nnc_tensor_param_t []){
				params,
				gate_params,
			}, 2, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	if (self->params.rmsnorm_gated.elementwise_affine)
		ccv_nnc_graph_exec_symbol_new(graph, rmsnorm_gated, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], scale), outputs, output_size, "rmsnorm_gated");
	else
		ccv_nnc_graph_exec_symbol_new(graph, rmsnorm_gated, inputs, input_size, outputs, output_size, "rmsnorm_gated");
}

static void _ccv_cnnp_rmsnorm_gated_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_rmsnorm_gated_t* const self = (ccv_cnnp_model_rmsnorm_gated_t*)super;
	if (self->scale.graph)
		initializer(context, CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, 0, self->scale);
}

static void _ccv_cnnp_rmsnorm_gated_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_rmsnorm_gated_t* const self = (ccv_cnnp_model_rmsnorm_gated_t*)super;
	if (self->scale.graph)
		add_to_array(parameters, self->scale, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_rmsnorm_gated_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_rmsnorm_gated_isa = {
	.build = _ccv_cnnp_rmsnorm_gated_build,
	.init_states = _ccv_cnnp_rmsnorm_gated_init_states,
	.add_to_parameter = _ccv_cnnp_rmsnorm_gated_add_to_parameter,
	.copy = _ccv_cnnp_rmsnorm_gated_copy,
};

static ccv_cnnp_model_t* _ccv_cnnp_rmsnorm_gated_new(const float epsilon, const int* const axis, const int axis_count, const int* const scale_axis, const int scale_axis_count, const int sigmoid_gate, const int norm_after_gate, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_rmsnorm_gated_t* const model_rmsnorm_gated = (ccv_cnnp_model_rmsnorm_gated_t*)cccalloc(1, sizeof(ccv_cnnp_model_rmsnorm_gated_t));
	model_rmsnorm_gated->super.isa = &ccv_cnnp_rmsnorm_gated_isa;
	model_rmsnorm_gated->super.input_size = 2;
	model_rmsnorm_gated->super.outputs = &model_rmsnorm_gated->output;
	model_rmsnorm_gated->super.output_size = 1;
	model_rmsnorm_gated->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_rmsnorm_gated->super, name);
	model_rmsnorm_gated->scale.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_rmsnorm_gated->scale.graph = 0;
	model_rmsnorm_gated->params.rmsnorm_gated.epsilon = epsilon;
	model_rmsnorm_gated->params.rmsnorm_gated.count = axis_count;
	model_rmsnorm_gated->params.rmsnorm_gated.elementwise_affine = scale_axis_count > 0;
	model_rmsnorm_gated->params.rmsnorm_gated.norm_after_gate = norm_after_gate;
	model_rmsnorm_gated->scale_axis_count = scale_axis_count;
	if (scale_axis_count > 0)
		memcpy(model_rmsnorm_gated->scale_axis, scale_axis, sizeof(int) * scale_axis_count);
	model_rmsnorm_gated->params.rmsnorm_gated.sigmoid_gate = sigmoid_gate;
	memcpy(model_rmsnorm_gated->params.rmsnorm_gated.axis, axis, sizeof(int) * axis_count);
	return (ccv_cnnp_model_t*)model_rmsnorm_gated;
}

ccv_cnnp_model_t* ccv_cnnp_rmsnorm_gated(const float epsilon, const int axis[CCV_NNC_MAX_DIM_ALLOC], const int axis_count, const int elementwise_affine, const int sigmoid_gate, const int is_trainable, const char* const name)
{
	return _ccv_cnnp_rmsnorm_gated_new(epsilon, axis, axis_count, axis, elementwise_affine ? axis_count : 0, sigmoid_gate, 0, is_trainable, name);
}

ccv_cnnp_model_t* ccv_cnnp_rmsnorm_after_gate(const float epsilon, const int axis[CCV_NNC_MAX_DIM_ALLOC], const int axis_count, const int scale_axis[CCV_NNC_MAX_DIM_ALLOC], const int scale_axis_count, const int is_trainable, const char* const name)
{
	return _ccv_cnnp_rmsnorm_gated_new(epsilon, axis, axis_count, scale_axis, scale_axis_count, 0, 1, is_trainable, name);
}

static ccv_cnnp_model_t* _ccv_cnnp_rmsnorm_gated_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_rmsnorm_gated_t* const self = (const ccv_cnnp_model_rmsnorm_gated_t*)super;
	return _ccv_cnnp_rmsnorm_gated_new(self->params.rmsnorm_gated.epsilon, self->params.rmsnorm_gated.axis, self->params.rmsnorm_gated.count, self->scale_axis, self->scale_axis_count, self->params.rmsnorm_gated.sigmoid_gate, self->params.rmsnorm_gated.norm_after_gate, self->super.is_trainable, self->super.name);
}

// MARK - Batched Matrix Mul Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int transpose_a[2];
	int transpose_b[2];
	int flags;
} ccv_cnnp_model_matmul_t;

static void _ccv_cnnp_matmul_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_matmul_build] -\n");
	assert(input_size == 2);
	assert(output_size == 1);
	ccv_cnnp_model_matmul_t* const self = (ccv_cnnp_model_matmul_t*)super;
	ccv_nnc_tensor_param_t a_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t b_params = ccv_nnc_tensor_symbol_params(graph, inputs[1]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_cmd_t matmul = CMD_GEMM_FORWARD(self->transpose_a, self->transpose_b);
	matmul.info.blas.flags = self->flags;
	ccv_nnc_hint_tensor_auto(matmul, (ccv_nnc_tensor_param_t []){
			a_params,
			b_params,
		}, 2, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t matmul_output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, matmul, inputs, input_size, TENSOR_SYMBOL_LIST(matmul_output), "matmul");
	outputs[0] = matmul_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_matmul_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_matmul_isa = {
	.build = _ccv_cnnp_matmul_build,
	.copy = _ccv_cnnp_matmul_copy,
};

ccv_cnnp_model_t* ccv_cnnp_matmul(const int transpose_a[2], const int transpose_b[2], const int flags, const char* const name)
{
	ccv_cnnp_model_matmul_t* const model_matmul = (ccv_cnnp_model_matmul_t*)cccalloc(1, sizeof(ccv_cnnp_model_matmul_t));
	model_matmul->super.isa = &ccv_cnnp_matmul_isa;
	model_matmul->super.input_size = 2;
	model_matmul->super.outputs = &model_matmul->output;
	model_matmul->super.output_size = 1;
	model_matmul->transpose_a[0] = transpose_a[0];
	model_matmul->transpose_a[1] = transpose_a[1];
	model_matmul->transpose_b[0] = transpose_b[0];
	model_matmul->transpose_b[1] = transpose_b[1];
	model_matmul->flags = flags;
	ccv_cnnp_model_copy_name(&model_matmul->super, name);
	return (ccv_cnnp_model_t*)model_matmul;
}

static ccv_cnnp_model_t* _ccv_cnnp_matmul_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_matmul_t* const self = (const ccv_cnnp_model_matmul_t*)super;
	return ccv_cnnp_matmul(self->transpose_a, self->transpose_b, self->flags, self->super.name);
}

// MARK - Dropout Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_graph_exec_symbol_t dropout;
	float p;
	int entirety;
} ccv_cnnp_model_dropout_t;

static void _ccv_cnnp_dropout_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_dropout_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params[2];
	ccv_cnnp_model_dropout_t* const self = (ccv_cnnp_model_dropout_t*)super;
	const ccv_nnc_cmd_t dropout = CMD_DROPOUT_FORWARD(self->p, self->entirety);
	ccv_nnc_hint_tensor_auto(dropout, (ccv_nnc_tensor_param_t []){
			params,
		}, 1, ccv_nnc_no_hint, output_params, 2);
	const ccv_nnc_tensor_symbol_t dropout_output = ccv_nnc_tensor_symbol_new(graph, output_params[0], 0);
	const ccv_nnc_tensor_symbol_t mask = ccv_nnc_tensor_symbol_new(graph, output_params[1], "mask");
	self->dropout = ccv_nnc_graph_exec_symbol_new(graph, dropout, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(dropout_output, mask), "dropout");
	outputs[0] = dropout_output;
}

static void _ccv_cnnp_dropout_set_is_test(ccv_cnnp_model_t* const super, const int is_test, const ccv_cnnp_cmd_updater_f updater, void* const context)
{
	ccv_cnnp_model_dropout_t* const self = (ccv_cnnp_model_dropout_t*)super;
	if (self->dropout.graph)
	{
		if (is_test)
			// During test, the dropout is not applied. Data transfer is perfect because if these are the same tensor, it will skip.
			updater(context, self->dropout, CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint);
		else
			updater(context, self->dropout, CMD_DROPOUT_FORWARD(self->p, self->entirety), ccv_nnc_no_hint);
	}
}

static ccv_cnnp_model_t* _ccv_cnnp_dropout_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_dropout_isa = {
	.build = _ccv_cnnp_dropout_build,
	.set_is_test = _ccv_cnnp_dropout_set_is_test,
	.copy = _ccv_cnnp_dropout_copy,
};

ccv_cnnp_model_t* ccv_cnnp_dropout(const float p, const int entirety, const char* const name)
{
	ccv_cnnp_model_dropout_t* const model_dropout = (ccv_cnnp_model_dropout_t*)cccalloc(1, sizeof(ccv_cnnp_model_dropout_t));
	model_dropout->super.isa = &ccv_cnnp_dropout_isa;
	model_dropout->super.input_size = 1;
	model_dropout->super.outputs = &model_dropout->output;
	model_dropout->super.output_size = 1;
	model_dropout->p = p;
	model_dropout->entirety = entirety;
	ccv_cnnp_model_copy_name(&model_dropout->super, name);
	return (ccv_cnnp_model_t*)model_dropout;
}

static ccv_cnnp_model_t* _ccv_cnnp_dropout_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_dropout_t* const self = (const ccv_cnnp_model_dropout_t*)super;
	return ccv_cnnp_dropout(self->p, self->entirety, self->super.name);
}

// MARK - Masked Fill Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	float eq;
	float fill;
} ccv_cnnp_model_masked_fill_t;

static void _ccv_cnnp_masked_fill_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_masked_fill_build] -\n");
	assert(input_size == 2);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_cnnp_model_masked_fill_t* const self = (ccv_cnnp_model_masked_fill_t*)super;
	const ccv_nnc_tensor_symbol_t masked_fill_output = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, CMD_MASKED_FILL_FORWARD(self->eq, self->fill), TENSOR_SYMBOL_LIST(inputs[0], inputs[1]), TENSOR_SYMBOL_LIST(masked_fill_output), "masked_fill");
	outputs[0] = masked_fill_output;
}

static ccv_cnnp_model_t* _ccv_cnnp_masked_fill_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_masked_fill_isa = {
	.build = _ccv_cnnp_masked_fill_build,
	.copy = _ccv_cnnp_masked_fill_copy,
};

ccv_cnnp_model_t* ccv_cnnp_masked_fill(const float eq, const float fill, const char* const name)
{
	ccv_cnnp_model_masked_fill_t* const model_masked_fill = (ccv_cnnp_model_masked_fill_t*)cccalloc(1, sizeof(ccv_cnnp_model_masked_fill_t));
	model_masked_fill->super.isa = &ccv_cnnp_masked_fill_isa;
	model_masked_fill->super.input_size = 2;
	model_masked_fill->super.outputs = &model_masked_fill->output;
	model_masked_fill->super.output_size = 1;
	model_masked_fill->eq = eq;
	model_masked_fill->fill = fill;
	ccv_cnnp_model_copy_name(&model_masked_fill->super, name);
	return (ccv_cnnp_model_t*)model_masked_fill;
}

static ccv_cnnp_model_t* _ccv_cnnp_masked_fill_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_masked_fill_t* const self = (const ccv_cnnp_model_masked_fill_t*)super;
	return ccv_cnnp_masked_fill(self->eq, self->fill, self->super.name);
}

// MARK - Index Select Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_index_select_t;

static void _ccv_cnnp_index_select_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_index_select_build] -\n");
	assert(input_size == 2);
	assert(output_size == 1);
	const ccv_nnc_tensor_param_t vocab_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const ccv_nnc_tensor_param_t index_params = ccv_nnc_tensor_symbol_params(graph, inputs[1]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t index_select = CMD_INDEX_SELECT_FORWARD();
	ccv_nnc_hint_tensor_auto(index_select, (ccv_nnc_tensor_param_t []){
			vocab_params,
			index_params,
		}, 2, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, index_select, TENSOR_SYMBOL_LIST(inputs[0], inputs[1]), TENSOR_SYMBOL_LIST(output), "index_select");
	outputs[0] = output;
}

static ccv_cnnp_model_t* _ccv_cnnp_index_select_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_index_select_isa = {
	.build = _ccv_cnnp_index_select_build,
	.copy = _ccv_cnnp_index_select_copy,
};

ccv_cnnp_model_t* ccv_cnnp_index_select(const char* const name)
{
	ccv_cnnp_model_index_select_t* const model_index_select = (ccv_cnnp_model_index_select_t*)cccalloc(1, sizeof(ccv_cnnp_model_index_select_t));
	model_index_select->super.isa = &ccv_cnnp_index_select_isa;
	model_index_select->super.input_size = 2;
	model_index_select->super.outputs = &model_index_select->output;
	model_index_select->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_index_select->super, name);
	return (ccv_cnnp_model_t*)model_index_select;
}

static ccv_cnnp_model_t* _ccv_cnnp_index_select_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_index_select_t* const self = (ccv_cnnp_model_index_select_t*)super;
	return ccv_cnnp_index_select(self->super.name);
}

// MARK - Embedding Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t vocab;
	int datatype;
	int vocab_size;
	int embed_size;
} ccv_cnnp_model_embedding_t;

static void _ccv_cnnp_embedding_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_embedding_t* const self = (ccv_cnnp_model_embedding_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_embedding_build] vocab_size: %d, embed_size: %d\n", self->vocab_size, self->embed_size);
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t vocab_params = params;
	memset(vocab_params.dim, 0, sizeof(vocab_params.dim));
	vocab_params.datatype = self->datatype;
	vocab_params.dim[0] = self->vocab_size;
	vocab_params.dim[1] = self->embed_size;
	if (!self->vocab.graph)
		self->vocab = ccv_nnc_tensor_symbol_new(graph, vocab_params, "vocab");
	assert(self->vocab.graph == graph);
	const ccv_nnc_tensor_symbol_t vocab = ccv_cnnp_model_get_symbol(super, self->vocab);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t embedding = CMD_INDEX_SELECT_FORWARD();
	ccv_nnc_hint_tensor_auto(embedding, (ccv_nnc_tensor_param_t []){
			vocab_params,
			params,
		}, 2, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, embedding, TENSOR_SYMBOL_LIST(vocab, inputs[0]), TENSOR_SYMBOL_LIST(output), "embedding");
	outputs[0] = output;
}

static void _ccv_cnnp_embedding_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_embedding_t* const self = (ccv_cnnp_model_embedding_t*)super;
	const float std = sqrtf(2) / sqrtf(self->vocab_size + self->embed_size);
	const float bound = sqrtf(3) * std;
	initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-bound, bound), ccv_nnc_no_hint, 0, 0, self->vocab);
}

static void _ccv_cnnp_embedding_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_embedding_t* const self = (ccv_cnnp_model_embedding_t*)super;
	add_to_array(parameters, self->vocab, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_embedding_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_embedding_isa = {
	.build = _ccv_cnnp_embedding_build,
	.init_states = _ccv_cnnp_embedding_init_states,
	.add_to_parameter = _ccv_cnnp_embedding_add_to_parameter,
	.copy = _ccv_cnnp_embedding_copy,
};

ccv_cnnp_model_t* ccv_cnnp_embedding(const int datatype, const int vocab_size, const int embed_size, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_embedding_t* const model_embedding = (ccv_cnnp_model_embedding_t*)cccalloc(1, sizeof(ccv_cnnp_model_embedding_t));
	model_embedding->super.isa = &ccv_cnnp_embedding_isa;
	model_embedding->super.input_size = 1;
	model_embedding->super.outputs = &model_embedding->output;
	model_embedding->super.output_size = 1;
	model_embedding->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_embedding->super, name);
	model_embedding->vocab.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_embedding->vocab.graph = 0;
	assert(datatype == CCV_32F || datatype == CCV_16F || datatype == CCV_16BF || datatype == CCV_32S);
	model_embedding->datatype = datatype;
	assert(vocab_size > 0);
	model_embedding->vocab_size = vocab_size;
	assert(embed_size > 0);
	model_embedding->embed_size = embed_size;
	return (ccv_cnnp_model_t*)model_embedding;
}

static ccv_cnnp_model_t* _ccv_cnnp_embedding_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_embedding_t* const self = (ccv_cnnp_model_embedding_t*)super;
	return ccv_cnnp_embedding(self->datatype, self->vocab_size, self->embed_size, self->super.is_trainable, self->super.name);
}

// MARK - Pool Layers

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int type;
	float width_scale;
	float height_scale;
	int align_corners;
} ccv_cnnp_model_upsample_t;

static void _ccv_cnnp_upsample_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_upsample_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_upsample_t* const self = (ccv_cnnp_model_upsample_t*)super;
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_cmd_t cmd = CMD_UPSAMPLE_FORWARD(self->type, self->width_scale, self->height_scale, self->align_corners);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_hint_tensor_auto(cmd, &params, 1, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0]), TENSOR_SYMBOL_LIST(output), "upsample");
	outputs[0] = output;
}

static ccv_cnnp_model_t* _ccv_cnnp_upsample_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_upsample_isa = {
	.build = _ccv_cnnp_upsample_build,
	.copy = _ccv_cnnp_upsample_copy,
};

ccv_cnnp_model_t* ccv_cnnp_upsample(const int type, const float width_scale, const float height_scale, const int align_corners, const char* const name)
{
	ccv_cnnp_model_upsample_t* const model_upsample = (ccv_cnnp_model_upsample_t*)cccalloc(1, sizeof(ccv_cnnp_model_upsample_t));
	model_upsample->super.isa = &ccv_cnnp_upsample_isa;
	model_upsample->super.input_size = 1;
	model_upsample->super.outputs = &model_upsample->output;
	model_upsample->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_upsample->super, name);
	assert(type == CCV_NNC_UPSAMPLE_NEAREST || type == CCV_NNC_UPSAMPLE_BILINEAR);
	model_upsample->type = type;
	model_upsample->width_scale = width_scale;
	model_upsample->height_scale = height_scale;
	model_upsample->align_corners = align_corners;
	return (ccv_cnnp_model_t*)model_upsample;
}

static ccv_cnnp_model_t* _ccv_cnnp_upsample_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_upsample_t* const self = (const ccv_cnnp_model_upsample_t*)super;
	return ccv_cnnp_upsample(self->type, self->width_scale, self->height_scale, self->align_corners, self->super.name);
}

// MARK - Reduce Sum Layer

typedef struct {
	ccv_cnnp_model_t super;
	int axis[CCV_NNC_MAX_DIM_ALLOC];
	int count;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_reduce_sum_t;

static void _ccv_cnnp_reduce_sum_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_reduce_sum_build] -\n");
	const ccv_cnnp_model_reduce_sum_t* const self = (const ccv_cnnp_model_reduce_sum_t*)super;
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_cmd_t reduce_sum = CMD_REDUCE_SUM_FORWARD();
	int i;
	for (i = 0; i < self->count; i++)
		reduce_sum.info.reduce.axis[i] = self->axis[i];
	reduce_sum.info.reduce.count = self->count;
	ccv_nnc_hint_tensor_auto(reduce_sum, &input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, reduce_sum, inputs, input_size, outputs, output_size, "reduce_sum");
}

static ccv_cnnp_model_t* _ccv_cnnp_reduce_sum_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_reduce_sum_isa = {
	.build = _ccv_cnnp_reduce_sum_build,
	.copy = _ccv_cnnp_reduce_sum_copy,
};

ccv_cnnp_model_t* ccv_cnnp_reduce_sum(const int* const axis, const int axis_count, const char* const name)
{
	ccv_cnnp_model_reduce_sum_t* const model_reduce_sum = (ccv_cnnp_model_reduce_sum_t*)cccalloc(1, sizeof(ccv_cnnp_model_reduce_sum_t));
	model_reduce_sum->super.isa = &ccv_cnnp_reduce_sum_isa;
	model_reduce_sum->super.input_size = 1;
	model_reduce_sum->super.outputs = &model_reduce_sum->output;
	model_reduce_sum->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_reduce_sum->super, name);
	assert(axis_count <= CCV_NNC_MAX_DIM_ALLOC);
	int i;
	for (i = 0; i < axis_count; i++)
		model_reduce_sum->axis[i] = axis[i];
	model_reduce_sum->count = axis_count;
	return (ccv_cnnp_model_t*)model_reduce_sum;
}

static ccv_cnnp_model_t* _ccv_cnnp_reduce_sum_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_reduce_sum_t* const self = (const ccv_cnnp_model_reduce_sum_t*)super;
	return ccv_cnnp_reduce_sum(self->axis, self->count, self->super.name);
}

// MARK - Reduce Mean Layer

typedef struct {
	ccv_cnnp_model_t super;
	int axis[CCV_NNC_MAX_DIM_ALLOC];
	int count;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_reduce_mean_t;

static void _ccv_cnnp_reduce_mean_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_reduce_mean_build] -\n");
	const ccv_cnnp_model_reduce_mean_t* const self = (const ccv_cnnp_model_reduce_mean_t*)super;
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_cmd_t reduce_mean = CMD_REDUCE_MEAN_FORWARD();
	int i;
	for (i = 0; i < self->count; i++)
		reduce_mean.info.reduce.axis[i] = self->axis[i];
	reduce_mean.info.reduce.count = self->count;
	ccv_nnc_hint_tensor_auto(reduce_mean, &input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, reduce_mean, inputs, input_size, outputs, output_size, "reduce_mean");
}

static ccv_cnnp_model_t* _ccv_cnnp_reduce_mean_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_reduce_mean_isa = {
	.build = _ccv_cnnp_reduce_mean_build,
	.copy = _ccv_cnnp_reduce_mean_copy,
};

ccv_cnnp_model_t* ccv_cnnp_reduce_mean(const int* const axis, const int axis_count, const char* const name)
{
	ccv_cnnp_model_reduce_mean_t* const model_reduce_mean = (ccv_cnnp_model_reduce_mean_t*)cccalloc(1, sizeof(ccv_cnnp_model_reduce_mean_t));
	model_reduce_mean->super.isa = &ccv_cnnp_reduce_mean_isa;
	model_reduce_mean->super.input_size = 1;
	model_reduce_mean->super.outputs = &model_reduce_mean->output;
	model_reduce_mean->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_reduce_mean->super, name);
	assert(axis_count <= CCV_NNC_MAX_DIM_ALLOC);
	int i;
	for (i = 0; i < axis_count; i++)
		model_reduce_mean->axis[i] = axis[i];
	model_reduce_mean->count = axis_count;
	return (ccv_cnnp_model_t*)model_reduce_mean;
}

static ccv_cnnp_model_t* _ccv_cnnp_reduce_mean_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_reduce_mean_t* const self = (const ccv_cnnp_model_reduce_mean_t*)super;
	return ccv_cnnp_reduce_mean(self->axis, self->count, self->super.name);
}

// MARK - Reduce Max Layer

typedef struct {
	ccv_cnnp_model_t super;
	int axis[CCV_NNC_MAX_DIM_ALLOC];
	int count;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_reduce_max_t;

static void _ccv_cnnp_reduce_max_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_reduce_max_build] -\n");
	const ccv_cnnp_model_reduce_max_t* const self = (const ccv_cnnp_model_reduce_max_t*)super;
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_cmd_t reduce_max = CMD_REDUCE_MAX_FORWARD();
	int i;
	for (i = 0; i < self->count; i++)
		reduce_max.info.reduce.axis[i] = self->axis[i];
	reduce_max.info.reduce.count = self->count;
	ccv_nnc_hint_tensor_auto(reduce_max, &input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, reduce_max, inputs, input_size, outputs, output_size, "reduce_max");
}

static ccv_cnnp_model_t* _ccv_cnnp_reduce_max_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_reduce_max_isa = {
	.build = _ccv_cnnp_reduce_max_build,
	.copy = _ccv_cnnp_reduce_max_copy,
};

ccv_cnnp_model_t* ccv_cnnp_reduce_max(const int* const axis, const int axis_count, const char* const name)
{
	ccv_cnnp_model_reduce_max_t* const model_reduce_max = (ccv_cnnp_model_reduce_max_t*)cccalloc(1, sizeof(ccv_cnnp_model_reduce_max_t));
	model_reduce_max->super.isa = &ccv_cnnp_reduce_max_isa;
	model_reduce_max->super.input_size = 1;
	model_reduce_max->super.outputs = &model_reduce_max->output;
	model_reduce_max->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_reduce_max->super, name);
	assert(axis_count <= CCV_NNC_MAX_DIM_ALLOC);
	int i;
	for (i = 0; i < axis_count; i++)
		model_reduce_max->axis[i] = axis[i];
	model_reduce_max->count = axis_count;
	return (ccv_cnnp_model_t*)model_reduce_max;
}

static ccv_cnnp_model_t* _ccv_cnnp_reduce_max_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_reduce_max_t* const self = (const ccv_cnnp_model_reduce_max_t*)super;
	return ccv_cnnp_reduce_max(self->axis, self->count, self->super.name);
}

// MARK - Reduce Min Layer

typedef struct {
	ccv_cnnp_model_t super;
	int axis[CCV_NNC_MAX_DIM_ALLOC];
	int count;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_reduce_min_t;

static void _ccv_cnnp_reduce_min_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_reduce_min_build] -\n");
	const ccv_cnnp_model_reduce_min_t* const self = (const ccv_cnnp_model_reduce_min_t*)super;
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_cmd_t reduce_min = CMD_REDUCE_MIN_FORWARD();
	int i;
	for (i = 0; i < self->count; i++)
		reduce_min.info.reduce.axis[i] = self->axis[i];
	reduce_min.info.reduce.count = self->count;
	ccv_nnc_hint_tensor_auto(reduce_min, &input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, reduce_min, inputs, input_size, outputs, output_size, "reduce_min");
}

static ccv_cnnp_model_t* _ccv_cnnp_reduce_min_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_reduce_min_isa = {
	.build = _ccv_cnnp_reduce_min_build,
	.copy = _ccv_cnnp_reduce_min_copy,
};

ccv_cnnp_model_t* ccv_cnnp_reduce_min(const int* const axis, const int axis_count, const char* const name)
{
	ccv_cnnp_model_reduce_min_t* const model_reduce_min = (ccv_cnnp_model_reduce_min_t*)cccalloc(1, sizeof(ccv_cnnp_model_reduce_min_t));
	model_reduce_min->super.isa = &ccv_cnnp_reduce_min_isa;
	model_reduce_min->super.input_size = 1;
	model_reduce_min->super.outputs = &model_reduce_min->output;
	model_reduce_min->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_reduce_min->super, name);
	assert(axis_count <= CCV_NNC_MAX_DIM_ALLOC);
	int i;
	for (i = 0; i < axis_count; i++)
		model_reduce_min->axis[i] = axis[i];
	model_reduce_min->count = axis_count;
	return (ccv_cnnp_model_t*)model_reduce_min;
}

static ccv_cnnp_model_t* _ccv_cnnp_reduce_min_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_reduce_min_t* const self = (const ccv_cnnp_model_reduce_min_t*)super;
	return ccv_cnnp_reduce_min(self->axis, self->count, self->super.name);
}

// MARK - Reduce Norm2 Layer

typedef struct {
	ccv_cnnp_model_t super;
	int axis[CCV_NNC_MAX_DIM_ALLOC];
	int count;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_reduce_norm2_t;

static void _ccv_cnnp_reduce_norm2_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	const ccv_cnnp_model_reduce_norm2_t* const self = (const ccv_cnnp_model_reduce_norm2_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_reduce_norm2_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_cmd_t reduce_norm2 = CMD_REDUCE_NORM2_FORWARD();
	int i;
	for (i = 0; i < self->count; i++)
		reduce_norm2.info.reduce.axis[i] = self->axis[i];
	reduce_norm2.info.reduce.count = self->count;
	ccv_nnc_hint_tensor_auto(reduce_norm2, &input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, reduce_norm2, inputs, input_size, outputs, output_size, "reduce_norm2");
}

static ccv_cnnp_model_t* _ccv_cnnp_reduce_norm2_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_reduce_norm2_isa = {
	.build = _ccv_cnnp_reduce_norm2_build,
	.copy = _ccv_cnnp_reduce_norm2_copy,
};

ccv_cnnp_model_t* ccv_cnnp_reduce_norm2(const int* const axis, const int axis_count, const char* const name)
{
	ccv_cnnp_model_reduce_norm2_t* const model_reduce_norm2 = (ccv_cnnp_model_reduce_norm2_t*)cccalloc(1, sizeof(ccv_cnnp_model_reduce_norm2_t));
	model_reduce_norm2->super.isa = &ccv_cnnp_reduce_norm2_isa;
	model_reduce_norm2->super.input_size = 1;
	model_reduce_norm2->super.outputs = &model_reduce_norm2->output;
	model_reduce_norm2->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_reduce_norm2->super, name);
	assert(axis_count <= CCV_NNC_MAX_DIM_ALLOC);
	int i;
	for (i = 0; i < axis_count; i++)
		model_reduce_norm2->axis[i] = axis[i];
	model_reduce_norm2->count = axis_count;
	return (ccv_cnnp_model_t*)model_reduce_norm2;
}

static ccv_cnnp_model_t* _ccv_cnnp_reduce_norm2_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_reduce_norm2_t* const self = (const ccv_cnnp_model_reduce_norm2_t*)super;
	return ccv_cnnp_reduce_norm2(self->axis, self->count, self->super.name);
}

// MARK - Argmax Layer

typedef struct {
	ccv_cnnp_model_t super;
	int axis;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_argmax_t;

static void _ccv_cnnp_argmax_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	const ccv_cnnp_model_argmax_t* const self = (const ccv_cnnp_model_argmax_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_argmax_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_cmd_t argmax = CMD_ARGMAX_FORWARD();
	argmax.info.reduce.axis[0] = self->axis;
	argmax.info.reduce.count = 1;
	ccv_nnc_hint_tensor_auto(argmax, &input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, argmax, inputs, input_size, outputs, output_size, "argmax");
}

static ccv_cnnp_model_t* _ccv_cnnp_argmax_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_argmax_isa = {
	.build = _ccv_cnnp_argmax_build,
	.copy = _ccv_cnnp_argmax_copy,
};

ccv_cnnp_model_t* ccv_cnnp_argmax(const int axis, const char* const name)
{
	ccv_cnnp_model_argmax_t* const model_argmax = (ccv_cnnp_model_argmax_t*)cccalloc(1, sizeof(ccv_cnnp_model_argmax_t));
	model_argmax->super.isa = &ccv_cnnp_argmax_isa;
	model_argmax->super.input_size = 1;
	model_argmax->super.outputs = &model_argmax->output;
	model_argmax->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_argmax->super, name);
	model_argmax->axis = axis;
	return (ccv_cnnp_model_t*)model_argmax;
}

static ccv_cnnp_model_t* _ccv_cnnp_argmax_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_argmax_t* const self = (const ccv_cnnp_model_argmax_t*)super;
	return ccv_cnnp_argmax(self->axis, self->super.name);
}

// MARK - Gumbel Argmax Layer

typedef struct {
	ccv_cnnp_model_t super;
	int axis;
	float scale;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_gumbel_argmax_t;

static void _ccv_cnnp_gumbel_argmax_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	const ccv_cnnp_model_gumbel_argmax_t* const self = (const ccv_cnnp_model_gumbel_argmax_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_gumbel_argmax_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_cmd_t gumbel_argmax = CMD_GUMBEL_ARGMAX_FORWARD(self->scale, self->axis);
	ccv_nnc_hint_tensor_auto(gumbel_argmax, &input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, gumbel_argmax, inputs, input_size, outputs, output_size, "gumbel_argmax");
}

static ccv_cnnp_model_t* _ccv_cnnp_gumbel_argmax_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_gumbel_argmax_isa = {
	.build = _ccv_cnnp_gumbel_argmax_build,
	.copy = _ccv_cnnp_gumbel_argmax_copy,
};

ccv_cnnp_model_t* ccv_cnnp_gumbel_argmax(const int axis, const float scale, const char* const name)
{
	ccv_cnnp_model_gumbel_argmax_t* const model_gumbel_argmax = (ccv_cnnp_model_gumbel_argmax_t*)cccalloc(1, sizeof(ccv_cnnp_model_gumbel_argmax_t));
	model_gumbel_argmax->super.isa = &ccv_cnnp_gumbel_argmax_isa;
	model_gumbel_argmax->super.input_size = 1;
	model_gumbel_argmax->super.outputs = &model_gumbel_argmax->output;
	model_gumbel_argmax->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_gumbel_argmax->super, name);
	model_gumbel_argmax->axis = axis;
	model_gumbel_argmax->scale = scale;
	return (ccv_cnnp_model_t*)model_gumbel_argmax;
}

static ccv_cnnp_model_t* _ccv_cnnp_gumbel_argmax_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_gumbel_argmax_t* const self = (const ccv_cnnp_model_gumbel_argmax_t*)super;
	return ccv_cnnp_gumbel_argmax(self->axis, self->scale, self->super.name);
}

// MARK - Argmin Layer

typedef struct {
	ccv_cnnp_model_t super;
	int axis;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_argmin_t;

static void _ccv_cnnp_argmin_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	const ccv_cnnp_model_argmin_t* const self = (const ccv_cnnp_model_argmin_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_argmin_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_cmd_t argmin = CMD_ARGMIN_FORWARD();
	argmin.info.reduce.axis[0] = self->axis;
	argmin.info.reduce.count = 1;
	ccv_nnc_hint_tensor_auto(argmin, &input_params, 1, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, argmin, inputs, input_size, outputs, output_size, "argmin");
}

static ccv_cnnp_model_t* _ccv_cnnp_argmin_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_argmin_isa = {
	.build = _ccv_cnnp_argmin_build,
	.copy = _ccv_cnnp_argmin_copy,
};

ccv_cnnp_model_t* ccv_cnnp_argmin(const int axis, const char* const name)
{
	ccv_cnnp_model_argmin_t* const model_argmin = (ccv_cnnp_model_argmin_t*)cccalloc(1, sizeof(ccv_cnnp_model_argmin_t));
	model_argmin->super.isa = &ccv_cnnp_argmin_isa;
	model_argmin->super.input_size = 1;
	model_argmin->super.outputs = &model_argmin->output;
	model_argmin->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_argmin->super, name);
	model_argmin->axis = axis;
	return (ccv_cnnp_model_t*)model_argmin;
}

static ccv_cnnp_model_t* _ccv_cnnp_argmin_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_argmin_t* const self = (const ccv_cnnp_model_argmin_t*)super;
	return ccv_cnnp_argmin(self->axis, self->super.name);
}

// MARK - Min Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_min_t;

static void _ccv_cnnp_min_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_min_build] -\n");
	assert(input_size == 2);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params[2];
	int i;
	for (i = 0; i < 2; i++)
		input_params[i] = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t min = CMD_MIN_FORWARD();
	ccv_nnc_hint_tensor_auto(min, input_params, 2, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, min, inputs, input_size, outputs, output_size, "min");
}

static ccv_cnnp_model_t* _ccv_cnnp_min_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_min_isa = {
	.build = _ccv_cnnp_min_build,
	.copy = _ccv_cnnp_min_copy,
};

ccv_cnnp_model_t* ccv_cnnp_min(const char* const name)
{
	ccv_cnnp_model_min_t* const model_min = (ccv_cnnp_model_min_t*)cccalloc(1, sizeof(ccv_cnnp_model_min_t));
	model_min->super.isa = &ccv_cnnp_min_isa;
	model_min->super.input_size = 2;
	model_min->super.outputs = &model_min->output;
	model_min->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_min->super, name);
	return (ccv_cnnp_model_t*)model_min;
}

static ccv_cnnp_model_t* _ccv_cnnp_min_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_min_t* const self = (const ccv_cnnp_model_min_t*)super;
	return ccv_cnnp_min(self->super.name);
}

// MARK - Max Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_max_t;

static void _ccv_cnnp_max_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_max_build] -\n");
	assert(input_size == 2);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t input_params[2];
	int i;
	for (i = 0; i < 2; i++)
		input_params[i] = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
	ccv_nnc_tensor_param_t output_params;
	const ccv_nnc_cmd_t max = CMD_MAX_FORWARD();
	ccv_nnc_hint_tensor_auto(max, input_params, 2, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, max, inputs, input_size, outputs, output_size, "max");
}

static ccv_cnnp_model_t* _ccv_cnnp_max_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_max_isa = {
	.build = _ccv_cnnp_max_build,
	.copy = _ccv_cnnp_max_copy,
};

ccv_cnnp_model_t* ccv_cnnp_max(const char* const name)
{
	ccv_cnnp_model_max_t* const model_max = (ccv_cnnp_model_max_t*)cccalloc(1, sizeof(ccv_cnnp_model_max_t));
	model_max->super.isa = &ccv_cnnp_max_isa;
	model_max->super.input_size = 2;
	model_max->super.outputs = &model_max->output;
	model_max->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_max->super, name);
	return (ccv_cnnp_model_t*)model_max;
}

static ccv_cnnp_model_t* _ccv_cnnp_max_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_max_t* const self = (const ccv_cnnp_model_max_t*)super;
	return ccv_cnnp_max(self->super.name);
}

// MARK - LSTM Layer

typedef struct {
	ccv_cnnp_model_t super;
	int masked;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t weights;
	ccv_nnc_tensor_symbol_t reserves;
	ccv_nnc_cmd_param_t params;
	ccv_nnc_graph_exec_symbol_t lstm;
} ccv_cnnp_model_lstm_t;

static int _ccv_cnnp_lstm_weight_dim(int bidirectional, int num_layers, int input_size, int hidden_size, int proj_size, int bias)
{
	const int D = !!bidirectional + 1;
	if (hidden_size == proj_size)
		return (num_layers * (bias ? 8 : 0) + (num_layers - 1) * (hidden_size * 4 * D + hidden_size * 4) + input_size * 4 + hidden_size * 4) * D;
	else
		return (num_layers * (bias ? 8 : 0) + (num_layers - 1) * (proj_size * 4 * D + proj_size * 4) + (proj_size * 4 + input_size * 4) + num_layers * proj_size) * D;
}

static void _ccv_cnnp_lstm_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_lstm_t* const self = (ccv_cnnp_model_lstm_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_lstm_build] -\n");
	assert(input_size == self->super.input_size);
	assert(output_size == 1);
	const int proj_size = self->params.rnn.proj_size == 0 ? self->params.rnn.hidden_size : self->params.rnn.proj_size;
	ccv_nnc_tensor_param_t input_params[5];
	input_params[0]= ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	if (input_size == 2)
		input_params[1] = ccv_nnc_tensor_symbol_params(graph, inputs[1]);
	input_params[4] = input_params[0];
	memset(input_params[4].dim, 0, sizeof(input_params[4].dim));
	const int x_nd = ccv_nnc_tensor_nd(input_params[0].dim);
	const int feature_count = input_params[0].dim[x_nd - 1];
	input_params[4].dim[0] = _ccv_cnnp_lstm_weight_dim(self->params.rnn.bidirectional, self->params.rnn.num_layers, feature_count, self->params.rnn.hidden_size, proj_size, self->params.rnn.bias);
	input_params[4].dim[1] = self->params.rnn.hidden_size;
	const ccv_nnc_cmd_t lstm = ccv_nnc_cmd(CCV_NNC_LSTM_FORWARD, 0, self->params, 0);
	ccv_nnc_tensor_param_t output_params[4];
	ccv_nnc_hint_tensor_auto(lstm, input_params, 5, ccv_nnc_no_hint, output_params, 4);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params[0], 0);
	if (!self->weights.graph)
		self->weights = ccv_nnc_tensor_symbol_new(graph, input_params[4], "weights");
	assert(self->weights.graph == graph);
	const ccv_nnc_tensor_symbol_t weights = ccv_cnnp_model_get_symbol(super, self->weights);
	if (!self->reserves.graph)
		self->reserves = ccv_nnc_tensor_symbol_new(graph, output_params[3], "reserves");
	assert(self->reserves.graph == graph);
	const ccv_nnc_tensor_symbol_t reserves = ccv_cnnp_model_get_symbol(super, self->reserves);
	const ccv_nnc_tensor_symbol_t mask = input_size == 2 ? inputs[1] : NO_TENSOR_SYMBOL;
	self->lstm = ccv_nnc_graph_exec_symbol_new(graph, lstm, TENSOR_SYMBOL_LIST(inputs[0], mask, NO_TENSOR_SYMBOL, NO_TENSOR_SYMBOL, weights), TENSOR_SYMBOL_LIST(outputs[0], NO_TENSOR_SYMBOL, NO_TENSOR_SYMBOL, reserves), "lstm");
}

static void _ccv_cnnp_lstm_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_lstm_t* const self = (ccv_cnnp_model_lstm_t*)super;
	if (self->weights.graph)
	{
		const float stdv = 1.0 / sqrt(self->params.rnn.hidden_size);
		initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-stdv, stdv), ccv_nnc_no_hint, 0, 0, self->weights);
	}
}

static void _ccv_cnnp_lstm_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_lstm_t* const self = (ccv_cnnp_model_lstm_t*)super;
	if (self->weights.graph)
		add_to_array(parameters, self->weights, is_trainable);
}

static void _ccv_cnnp_lstm_set_is_test(ccv_cnnp_model_t* const super, const int is_test, const ccv_cnnp_cmd_updater_f updater, void* const context)
{
	ccv_cnnp_model_lstm_t* const self = (ccv_cnnp_model_lstm_t*)super;
	if (self->lstm.graph)
	{
		self->params.rnn.is_test = is_test;
		updater(context, self->lstm, ccv_nnc_cmd(CCV_NNC_LSTM_FORWARD, 0, self->params, 0), ccv_nnc_no_hint);
	}
}

static ccv_cnnp_model_t* _ccv_cnnp_lstm_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_lstm_isa = {
	.build = _ccv_cnnp_lstm_build,
	.init_states = _ccv_cnnp_lstm_init_states,
	.add_to_parameter = _ccv_cnnp_lstm_add_to_parameter,
	.copy = _ccv_cnnp_lstm_copy,
	.set_is_test = _ccv_cnnp_lstm_set_is_test,
};

ccv_cnnp_model_t* ccv_cnnp_lstm(const int masked, const int hidden_size, const int proj_size, const int num_layers, const int bias, const int batch_first, const int bidirectional, const float dropout, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_lstm_t* const model_lstm = (ccv_cnnp_model_lstm_t*)cccalloc(1, sizeof(ccv_cnnp_model_lstm_t));
	model_lstm->super.isa = &ccv_cnnp_lstm_isa;
	model_lstm->super.input_size = masked ? 2 : 1;
	model_lstm->super.outputs = &model_lstm->output;
	model_lstm->super.output_size = 1;
	model_lstm->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_lstm->super, name);
	model_lstm->masked = masked;
	model_lstm->weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_lstm->weights.graph = 0;
	model_lstm->params.rnn.hidden_size = hidden_size;
	model_lstm->params.rnn.proj_size = proj_size;
	model_lstm->params.rnn.num_layers = num_layers;
	model_lstm->params.rnn.bias = bias;
	model_lstm->params.rnn.batch_first = batch_first;
	model_lstm->params.rnn.bidirectional = bidirectional;
	model_lstm->params.rnn.dropout = dropout;
	return (ccv_cnnp_model_t*)model_lstm;
}

static ccv_cnnp_model_t* _ccv_cnnp_lstm_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_lstm_t* const self = (const ccv_cnnp_model_lstm_t*)super;
	return ccv_cnnp_lstm(self->masked, self->params.rnn.hidden_size, self->params.rnn.proj_size, self->params.rnn.num_layers, self->params.rnn.bias, self->params.rnn.batch_first, self->params.rnn.bidirectional, self->params.rnn.dropout, self->super.is_trainable, self->super.name);
}

/// MARK - Datatype conversion layer.

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int datatype;
	int ref_to_last;
} ccv_cnnp_model_datatype_conversion_t;

static void _ccv_cnnp_datatype_conversion_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_datatype_conversion_t* const self = (ccv_cnnp_model_datatype_conversion_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_datatype_conversion_build] -\n");
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	if (self->ref_to_last)
	{
		assert(input_size > 1);
		const ccv_nnc_tensor_param_t last_params = ccv_nnc_tensor_symbol_params(graph, inputs[input_size - 1]);
		params.datatype = last_params.datatype;
	} else
		params.datatype = self->datatype;
	assert(output_size == 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, CMD_DATATYPE_CONVERSION_FORWARD(), inputs, output_size /* intentional */, outputs, output_size, 0);
}

static ccv_cnnp_model_t* _ccv_cnnp_datatype_conversion_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_datatype_conversion_isa = {
	.build = _ccv_cnnp_datatype_conversion_build,
	.copy = _ccv_cnnp_datatype_conversion_copy,
};

ccv_cnnp_model_t* ccv_cnnp_datatype_conversion(const int datatype, const int ref_to_last, const char* const name)
{
	ccv_cnnp_model_datatype_conversion_t* const model_datatype_conversion = (ccv_cnnp_model_datatype_conversion_t*)cccalloc(1, sizeof(ccv_cnnp_model_datatype_conversion_t));
	model_datatype_conversion->super.isa = &ccv_cnnp_datatype_conversion_isa;
	model_datatype_conversion->super.input_size = 0;
	model_datatype_conversion->super.outputs = &model_datatype_conversion->output;
	model_datatype_conversion->super.output_size = 1;
	model_datatype_conversion->datatype = datatype;
	model_datatype_conversion->ref_to_last = ref_to_last;
	ccv_cnnp_model_copy_name(&model_datatype_conversion->super, name);
	return (ccv_cnnp_model_t*)model_datatype_conversion;
}

static ccv_cnnp_model_t* _ccv_cnnp_datatype_conversion_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_datatype_conversion_t* const self = (ccv_cnnp_model_datatype_conversion_t*)super;
	return ccv_cnnp_datatype_conversion(self->datatype, self->ref_to_last, self->super.name);
}

/// MARK - Clamp layer.

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	float min;
	float max;
} ccv_cnnp_model_clamp_t;

static void _ccv_cnnp_clamp_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_clamp_t* const self = (ccv_cnnp_model_clamp_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_clamp_build] -\n");
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	assert(output_size == 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, CMD_CLAMP_FORWARD(self->min, self->max), inputs, output_size /* intentional */, outputs, output_size, 0);
}

static ccv_cnnp_model_t* _ccv_cnnp_clamp_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_clamp_isa = {
	.build = _ccv_cnnp_clamp_build,
	.copy = _ccv_cnnp_clamp_copy,
};

ccv_cnnp_model_t* ccv_cnnp_clamp(const float min, const float max, const char* const name)
{
	ccv_cnnp_model_clamp_t* const model_clamp = (ccv_cnnp_model_clamp_t*)cccalloc(1, sizeof(ccv_cnnp_model_clamp_t));
	model_clamp->super.isa = &ccv_cnnp_clamp_isa;
	model_clamp->super.input_size = 0;
	model_clamp->super.outputs = &model_clamp->output;
	model_clamp->super.output_size = 1;
	model_clamp->min = min;
	model_clamp->max = max;
	ccv_cnnp_model_copy_name(&model_clamp->super, name);
	return (ccv_cnnp_model_t*)model_clamp;
}

static ccv_cnnp_model_t* _ccv_cnnp_clamp_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_clamp_t* const self = (ccv_cnnp_model_clamp_t*)super;
	return ccv_cnnp_clamp(self->min, self->max, self->super.name);
}

// MARK - Parameter Layer

typedef struct {
	ccv_cnnp_model_t super;
	float init_bound;
	ccv_nnc_tensor_symbol_t weights;
	ccv_nnc_tensor_param_t weights_params;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_parameter_t;

static void _ccv_cnnp_parameter_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_parameter_build] -\n");
	assert(output_size == 1);
	ccv_cnnp_model_parameter_t* const self = (ccv_cnnp_model_parameter_t*)super;
	if (!self->weights.graph)
		self->weights = ccv_nnc_tensor_symbol_new(graph, self->weights_params, "weights");
	assert(self->weights.graph == graph);
	outputs[0] = ccv_cnnp_model_get_symbol(super, self->weights);
}

static void _ccv_cnnp_parameter_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_parameter_t* const self = (ccv_cnnp_model_parameter_t*)super;
	if (self->init_bound > 0)
		initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-self->init_bound, self->init_bound), ccv_nnc_no_hint, 0, 0, self->weights);
	else
		initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->weights);
}

static void _ccv_cnnp_parameter_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_parameter_t* const self = (ccv_cnnp_model_parameter_t*)super;
	add_to_array(parameters, self->weights, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_parameter_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_parameter_isa = {
	.build = _ccv_cnnp_parameter_build,
	.init_states = _ccv_cnnp_parameter_init_states,
	.add_to_parameter = _ccv_cnnp_parameter_add_to_parameter,
	.copy = _ccv_cnnp_parameter_copy,
};

ccv_cnnp_model_t* ccv_cnnp_parameter(const ccv_nnc_tensor_param_t params, const float init_bound, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_parameter_t* const model_parameter = (ccv_cnnp_model_parameter_t*)cccalloc(1, sizeof(ccv_cnnp_model_parameter_t));
	model_parameter->super.isa = &ccv_cnnp_parameter_isa;
	model_parameter->super.input_size = 0;
	model_parameter->super.outputs = &model_parameter->output;
	model_parameter->super.output_size = 1;
	model_parameter->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_parameter->super, name);
	model_parameter->weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_parameter->weights.graph = 0;
	model_parameter->weights_params = params;
	return (ccv_cnnp_model_t*)model_parameter;
}

static ccv_cnnp_model_t* _ccv_cnnp_parameter_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_parameter_t* const self = (const ccv_cnnp_model_parameter_t*)super;
	return ccv_cnnp_parameter(self->weights_params, self->init_bound, self->super.is_trainable, self->super.name);
}

// MARK - Scalar Layer

typedef struct {
	ccv_cnnp_model_t super;
	int type;
	int format;
	int datatype;
	float value;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_scalar_t;

static void _ccv_cnnp_scalar_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_scalar_build] -\n");
	assert(output_size == 1);
	ccv_cnnp_model_scalar_t* const self = (ccv_cnnp_model_scalar_t*)super;
	ccv_nnc_tensor_param_t params = {
		.type = self->type,
		.format = self->format,
		.datatype = self->datatype,
		.dim = {
			1
		}
	};
	if (input_size > 0)
	{
		ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
		params.type = input_params.type;
		params.format = input_params.format;
		params.datatype = input_params.datatype;
	}
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, CMD_SET_FORWARD(self->value), 0, 0, outputs, 1, 0);
}

static ccv_cnnp_model_t* _ccv_cnnp_scalar_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_scalar_isa = {
	.build = _ccv_cnnp_scalar_build,
	.copy = _ccv_cnnp_scalar_copy,
};

ccv_cnnp_model_t* ccv_cnnp_scalar(const int type, const int format, const int datatype, const float value, const char* const name)
{
	ccv_cnnp_model_scalar_t* const model_scalar = (ccv_cnnp_model_scalar_t*)cccalloc(1, sizeof(ccv_cnnp_model_scalar_t));
	model_scalar->super.isa = &ccv_cnnp_scalar_isa;
	model_scalar->super.input_size = 0;
	model_scalar->super.outputs = &model_scalar->output;
	model_scalar->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_scalar->super, name);
	model_scalar->type = type;
	model_scalar->format = format;
	model_scalar->datatype = datatype;
	model_scalar->value = value;
	return (ccv_cnnp_model_t*)model_scalar;
}

static ccv_cnnp_model_t* _ccv_cnnp_scalar_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_scalar_t* const self = (const ccv_cnnp_model_scalar_t*)super;
	return ccv_cnnp_scalar(self->type, self->format, self->datatype, self->value, self->super.name);
}

// MARK - Variable Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_param_t params;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_variable_t;

static void _ccv_cnnp_variable_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_variable_build] -\n");
	assert(input_size == 0);
	assert(output_size == 1);
	ccv_cnnp_model_variable_t* const self = (ccv_cnnp_model_variable_t*)super;
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, self->params, 0);
}

static ccv_cnnp_model_t* _ccv_cnnp_variable_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_variable_isa = {
	.build = _ccv_cnnp_variable_build,
	.copy = _ccv_cnnp_variable_copy,
};

ccv_cnnp_model_t* ccv_cnnp_variable(const ccv_nnc_tensor_param_t params, const char* const name)
{
	ccv_cnnp_model_variable_t* const model_variable = (ccv_cnnp_model_variable_t*)cccalloc(1, sizeof(ccv_cnnp_model_variable_t));
	model_variable->super.isa = &ccv_cnnp_variable_isa;
	model_variable->super.input_size = 0;
	model_variable->super.outputs = &model_variable->output;
	model_variable->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_variable->super, name);
	model_variable->params = params;
	return (ccv_cnnp_model_t*)model_variable;
}

static ccv_cnnp_model_t* _ccv_cnnp_variable_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_variable_t* const self = (const ccv_cnnp_model_variable_t*)super;
	return ccv_cnnp_variable(self->params, self->super.name);
}

// MARK - Set Layer

typedef struct {
	ccv_cnnp_model_t super;
	float value;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_set_t;

static void _ccv_cnnp_set_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_set_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_cnnp_model_set_t* const self = (ccv_cnnp_model_set_t*)super;
	outputs[0] = inputs[0];
	ccv_nnc_graph_exec_symbol_new(graph, CMD_SET_FORWARD(self->value), 0, 0, outputs, 1, "set");
}

static ccv_cnnp_model_t* _ccv_cnnp_set_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_set_isa = {
	.build = _ccv_cnnp_set_build,
	.copy = _ccv_cnnp_set_copy,
};

ccv_cnnp_model_t* ccv_cnnp_set(const float value, const char* const name)
{
	ccv_cnnp_model_set_t* const model_set = (ccv_cnnp_model_set_t*)cccalloc(1, sizeof(ccv_cnnp_model_set_t));
	model_set->super.isa = &ccv_cnnp_set_isa;
	model_set->super.input_size = 1;
	model_set->super.outputs = &model_set->output;
	model_set->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_set->super, name);
	model_set->value = value;
	return (ccv_cnnp_model_t*)model_set;
}

static ccv_cnnp_model_t* _ccv_cnnp_set_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_set_t* const self = (const ccv_cnnp_model_set_t*)super;
	return ccv_cnnp_set(self->value, self->super.name);
}

// MARK - Send Layer

typedef struct {
	ccv_cnnp_model_t super;
	int device_id;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_send_t;

static void _ccv_cnnp_send_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_send_t* const self = (ccv_cnnp_model_send_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_send_build] - device_id: %d\n", self->device_id);
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	params.type = (params.type & ~0x3) | CCV_TENSOR_GPU_MEMORY;
	CCV_TENSOR_SET_DEVICE_ID(params.type, self->device_id);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, CMD_DATA_TRANSFER_FORWARD(), inputs, 1, outputs, 1, "send");
}

static ccv_cnnp_model_t* _ccv_cnnp_send_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_send_isa = {
	.build = _ccv_cnnp_send_build,
	.copy = _ccv_cnnp_send_copy,
};

ccv_cnnp_model_t* ccv_cnnp_send(const int device_id, const char* const name)
{
	assert(device_id >= 0);
	ccv_cnnp_model_send_t* const model_send = (ccv_cnnp_model_send_t*)cccalloc(1, sizeof(ccv_cnnp_model_send_t));
	model_send->super.isa = &ccv_cnnp_send_isa;
	model_send->super.input_size = 1;
	model_send->super.outputs = &model_send->output;
	model_send->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_send->super, name);
	model_send->device_id = device_id;
	return (ccv_cnnp_model_t*)model_send;
}

static ccv_cnnp_model_t* _ccv_cnnp_send_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_send_t* const self = (const ccv_cnnp_model_send_t*)super;
	return ccv_cnnp_send(self->device_id, self->super.name);
}

// MARK - Move Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_move_t;

static void _ccv_cnnp_move_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_move_build] -\n");
	assert(input_size == 2);
	assert(output_size == 1);
	outputs[0] = inputs[1];
	ccv_nnc_graph_exec_symbol_new(graph, CMD_FORMAT_TRANSFORM_FORWARD(), inputs, 1, outputs, 1, "move");
}

static ccv_cnnp_model_t* _ccv_cnnp_move_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_move_isa = {
	.build = _ccv_cnnp_move_build,
	.copy = _ccv_cnnp_move_copy,
};

ccv_cnnp_model_t* ccv_cnnp_move(const char* const name)
{
	ccv_cnnp_model_move_t* const model_move = (ccv_cnnp_model_move_t*)cccalloc(1, sizeof(ccv_cnnp_model_move_t));
	model_move->super.isa = &ccv_cnnp_move_isa;
	model_move->super.input_size = 2;
	model_move->super.outputs = &model_move->output;
	model_move->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_move->super, name);
	return (ccv_cnnp_model_t*)model_move;
}

static ccv_cnnp_model_t* _ccv_cnnp_move_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_move_t* const self = (const ccv_cnnp_model_move_t*)super;
	return ccv_cnnp_move(self->super.name);
}

// MARK - "Making" Contiguous Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_contiguous_t;

static void _ccv_cnnp_contiguous_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_contiguous_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_symbol_t to = ccv_nnc_tensor_symbol_alias_to(graph, inputs[0]);
	if (to.d == CCV_NNC_NO_TENSOR_SYMBOL) // If we are not reshape an alias, it is straightforward.
	{
		outputs[0] = inputs[0];
		return;
	}
	// Otherwise, we need to check its stride to know if it is contiguous.
	int old_stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_tensor_symbol_alias_params(graph, inputs[0], 0, old_stride);
	// We identify permute by checking if the stride is not in descending order.
	// This also covered "permute" through reshape, rather than using ccv_cnnp_permute directly.
	if (ccv_nnc_is_tensor_stride_packed(old_stride, params.dim))
	{
		outputs[0] = inputs[0];
		return;
	}
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_graph_exec_symbol_t make_contiguous = ccv_nnc_graph_exec_symbol_new(graph, CMD_FORMAT_TRANSFORM_FORWARD(), inputs, 1, outputs, 1, "contiguous");
	ccv_nnc_graph_exec_symbol_set_flags(graph, make_contiguous, CCV_NNC_GRAPH_EXEC_DISABLE_OPT);
}

static ccv_cnnp_model_t* _ccv_cnnp_contiguous_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_contiguous_isa = {
	.build = _ccv_cnnp_contiguous_build,
	.copy = _ccv_cnnp_contiguous_copy,
};

ccv_cnnp_model_t* ccv_cnnp_contiguous(const char* const name)
{
	ccv_cnnp_model_contiguous_t* const model_contiguous = (ccv_cnnp_model_contiguous_t*)cccalloc(1, sizeof(ccv_cnnp_model_contiguous_t));
	model_contiguous->super.isa = &ccv_cnnp_contiguous_isa;
	model_contiguous->super.input_size = 1;
	model_contiguous->super.outputs = &model_contiguous->output;
	model_contiguous->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_contiguous->super, name);
	return (ccv_cnnp_model_t*)model_contiguous;
}

static ccv_cnnp_model_t* _ccv_cnnp_contiguous_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_contiguous_t* const self = (const ccv_cnnp_model_contiguous_t*)super;
	return ccv_cnnp_contiguous(self->super.name);
}

// MARK - "Making" Copy Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
} ccv_cnnp_model_copy_t;

static void _ccv_cnnp_copy_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_copy_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_symbol_t to = ccv_nnc_tensor_symbol_alias_to(graph, inputs[0]);
	if (to.d == CCV_NNC_NO_TENSOR_SYMBOL) // If we are not reshape an alias, it is straightforward.
	{
		outputs[0] = inputs[0];
		return;
	}
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_graph_exec_symbol_t make_contiguous = ccv_nnc_graph_exec_symbol_new(graph, CMD_FORMAT_TRANSFORM_FORWARD(), inputs, 1, outputs, 1, "contiguous");
	ccv_nnc_graph_exec_symbol_set_flags(graph, make_contiguous, CCV_NNC_GRAPH_EXEC_DISABLE_OPT);
}

static ccv_cnnp_model_t* _ccv_cnnp_copy_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_copy_isa = {
	.build = _ccv_cnnp_copy_build,
	.copy = _ccv_cnnp_copy_copy,
};

ccv_cnnp_model_t* ccv_cnnp_copy(const char* const name)
{
	ccv_cnnp_model_copy_t* const model_copy = (ccv_cnnp_model_copy_t*)cccalloc(1, sizeof(ccv_cnnp_model_copy_t));
	model_copy->super.isa = &ccv_cnnp_copy_isa;
	model_copy->super.input_size = 1;
	model_copy->super.outputs = &model_copy->output;
	model_copy->super.output_size = 1;
	ccv_cnnp_model_copy_name(&model_copy->super, name);
	return (ccv_cnnp_model_t*)model_copy;
}

static ccv_cnnp_model_t* _ccv_cnnp_copy_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_copy_t* const self = (const ccv_cnnp_model_copy_t*)super;
	return ccv_cnnp_copy(self->super.name);
}

// MARK - All-To-All Layer

typedef struct {
	ccv_cnnp_model_t super;
	int axis;
	ccv_nnc_tensor_symbol_t outputs[1];
} ccv_cnnp_model_all_to_all_t;

static void _ccv_cnnp_all_to_all_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_all_to_all_t* const self = (ccv_cnnp_model_all_to_all_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_all_to_all_build] - axis: %d\n", self->axis);
	assert(input_size == self->super.input_size);
	assert(output_size == self->super.output_size);
	assert(input_size == output_size);
	assert(input_size > 0);
	const ccv_nnc_tensor_param_t input_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const int nd = ccv_nnc_tensor_nd(input_params.dim);
	assert(self->axis >= 0 && self->axis < nd);
	assert(input_params.dim[self->axis] % input_size == 0);
	int i;
	for (i = 0; i < input_size; i++)
	{
		const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
		assert(params.format == input_params.format);
		assert(params.datatype == input_params.datatype);
		assert(CCV_TENSOR_GET_MEMORY(params.type) == CCV_TENSOR_GET_MEMORY(input_params.type));
		assert(memcmp(params.dim, input_params.dim, sizeof(input_params.dim)) == 0);
		outputs[i] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	}
	ccv_nnc_graph_exec_symbol_new(graph, CMD_COMM_ALL_TO_ALL_FORWARD(self->axis), inputs, input_size, outputs, output_size, "all_to_all");
}

static ccv_cnnp_model_t* _ccv_cnnp_all_to_all_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_all_to_all_isa = {
	.build = _ccv_cnnp_all_to_all_build,
	.copy = _ccv_cnnp_all_to_all_copy,
};

ccv_cnnp_model_t* ccv_cnnp_all_to_all(const int count, const int axis, const char* const name)
{
	assert(count > 0);
	assert(axis >= 0);
	ccv_cnnp_model_all_to_all_t* const model_all_to_all = (ccv_cnnp_model_all_to_all_t*)cccalloc(1, sizeof(ccv_cnnp_model_all_to_all_t) + sizeof(ccv_nnc_tensor_symbol_t) * (count - 1));
	model_all_to_all->super.isa = &ccv_cnnp_all_to_all_isa;
	model_all_to_all->super.input_size = count;
	model_all_to_all->super.outputs = model_all_to_all->outputs;
	model_all_to_all->super.output_size = count;
	model_all_to_all->axis = axis;
	ccv_cnnp_model_copy_name(&model_all_to_all->super, name);
	return (ccv_cnnp_model_t*)model_all_to_all;
}

static ccv_cnnp_model_t* _ccv_cnnp_all_to_all_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_all_to_all_t* const self = (const ccv_cnnp_model_all_to_all_t*)super;
	return ccv_cnnp_all_to_all(self->super.output_size, self->axis, self->super.name);
}

// MARK - Scaled-Dot Product Attention Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t weights;
	ccv_nnc_tensor_symbol_t bias;
	float scale;
	int is_causal;
	int has_attn_mask;
	int is_varlen;
	int max_seqlen_q;
	int max_seqlen_kv;
	int flags;
	int use_hadamard;
	int attention_sinks;
	int sliding_window;
	int relative_bias;
	int fused_unify_head_weights;
	int no_bias;
} ccv_cnnp_model_scaled_dot_product_attention_t;

static void _ccv_cnnp_scaled_dot_product_attention_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_scaled_dot_product_attention_build] -\n");
	assert(output_size == 1);
	ccv_cnnp_model_scaled_dot_product_attention_t* const self = (ccv_cnnp_model_scaled_dot_product_attention_t*)super;
	assert(input_size == (self->is_varlen ? 5 : (self->has_attn_mask ? 4 : 3)) + self->attention_sinks + self->relative_bias);
	assert(!self->is_varlen || !self->relative_bias);
	assert(!self->is_varlen || !self->has_attn_mask);
	assert(!self->is_varlen || !self->fused_unify_head_weights);
	const ccv_nnc_tensor_param_t q_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const ccv_nnc_tensor_param_t k_params = ccv_nnc_tensor_symbol_params(graph, inputs[1]);
	const ccv_nnc_tensor_param_t v_params = ccv_nnc_tensor_symbol_params(graph, inputs[2]);
	const int sink_idx = self->is_varlen ? 5 : (3 + self->has_attn_mask);
	const ccv_nnc_tensor_param_t sinks_params = self->attention_sinks ? ccv_nnc_tensor_symbol_params(graph, inputs[sink_idx]) : (ccv_nnc_tensor_param_t){};
	// The relative-position bias follows the sinks.
	const int relative_bias_idx = sink_idx + self->attention_sinks;
	const ccv_nnc_tensor_param_t relative_bias_params = self->relative_bias ? ccv_nnc_tensor_symbol_params(graph, inputs[relative_bias_idx]) : (ccv_nnc_tensor_param_t){};
	const ccv_nnc_tensor_param_t attn_mask_params = self->has_attn_mask ? ccv_nnc_tensor_symbol_params(graph, inputs[3]) : (ccv_nnc_tensor_param_t){};
	const ccv_nnc_tensor_param_t q_seq_offsets_params = self->is_varlen ? ccv_nnc_tensor_symbol_params(graph, inputs[3]) : (ccv_nnc_tensor_param_t){};
	const ccv_nnc_tensor_param_t kv_seq_offsets_params = self->is_varlen ? ccv_nnc_tensor_symbol_params(graph, inputs[4]) : (ccv_nnc_tensor_param_t){};
	const int v_nd = ccv_nnc_tensor_nd(v_params.dim);
	// 0-length values have no rank, the command infers 0-length outputs from them.
	assert(v_nd == 3 || v_nd == 4 || v_params.dim[0] == 0);
	const int hEv = v_nd == 0 ? 0 : (v_nd == 3 ? 1 : v_params.dim[2]) * v_params.dim[v_nd - 1];
	ccv_nnc_tensor_param_t weights_params = q_params;
	memset(weights_params.dim, 0, sizeof(weights_params.dim));
	weights_params.dim[0] = hEv;
	weights_params.dim[1] = hEv;
	ccv_nnc_tensor_param_t bias_params = q_params;
	memset(bias_params.dim, 0, sizeof(bias_params.dim));
	bias_params.dim[0] = hEv;
	ccv_nnc_cmd_t cmd = {0};
	cmd.cmd = CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD;
	cmd.info.scaled_dot_product_attention.scale = self->scale;
	cmd.info.scaled_dot_product_attention.is_causal = self->is_causal;
	cmd.info.scaled_dot_product_attention.is_varlen = self->is_varlen;
	cmd.info.scaled_dot_product_attention.max_seqlen_q = self->max_seqlen_q;
	cmd.info.scaled_dot_product_attention.max_seqlen_kv = self->max_seqlen_kv;
	cmd.info.scaled_dot_product_attention.flags = self->flags;
	cmd.info.scaled_dot_product_attention.use_hadamard = self->use_hadamard;
	cmd.info.scaled_dot_product_attention.attention_sinks = self->attention_sinks;
	cmd.info.scaled_dot_product_attention.sliding_window = self->sliding_window;
	cmd.info.scaled_dot_product_attention.relative_bias = self->relative_bias;
	ccv_nnc_tensor_param_t output_params[3];
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t saved_softmax_lse;
	ccv_nnc_tensor_symbol_t saved_v_proj = NO_TENSOR_SYMBOL;
	ccv_nnc_tensor_symbol_t attn_mask = NO_TENSOR_SYMBOL;
	ccv_nnc_tensor_symbol_t weights = NO_TENSOR_SYMBOL;
	ccv_nnc_tensor_symbol_t bias = NO_TENSOR_SYMBOL;
	ccv_nnc_tensor_symbol_t sinks = self->attention_sinks ? inputs[sink_idx] : NO_TENSOR_SYMBOL;
	const ccv_nnc_tensor_symbol_t relative_bias = self->relative_bias ? inputs[relative_bias_idx] : NO_TENSOR_SYMBOL;
	if (self->has_attn_mask)
		attn_mask = inputs[3];
	if (self->is_varlen)
	{
		ccv_nnc_tensor_param_t input_params[9] = {
				q_params,
				k_params,
				v_params,
				(ccv_nnc_tensor_param_t){},
				(ccv_nnc_tensor_param_t){},
				(ccv_nnc_tensor_param_t){},
				q_seq_offsets_params,
				kv_seq_offsets_params,
				sinks_params,
			};
		ccv_nnc_hint_tensor_auto(cmd, input_params, self->attention_sinks ? 9 : 8, ccv_nnc_no_hint, output_params, 2);
		output = ccv_nnc_tensor_symbol_new(graph, output_params[0], 0);
		saved_softmax_lse = ccv_nnc_tensor_symbol_new(graph, output_params[1], 0);
		if (self->attention_sinks)
			ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], inputs[2], NO_TENSOR_SYMBOL, NO_TENSOR_SYMBOL, NO_TENSOR_SYMBOL, inputs[3], inputs[4], sinks), TENSOR_SYMBOL_LIST(output, saved_softmax_lse, saved_v_proj), "scaled_dot_product_attention");
		else
			ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], inputs[2], NO_TENSOR_SYMBOL, NO_TENSOR_SYMBOL, NO_TENSOR_SYMBOL, inputs[3], inputs[4]), TENSOR_SYMBOL_LIST(output, saved_softmax_lse, saved_v_proj), "scaled_dot_product_attention");
	} else if (self->fused_unify_head_weights)
	{
		if (!self->weights.graph)
			self->weights = ccv_nnc_tensor_symbol_new(graph, weights_params, "weights");
		assert(self->weights.graph == graph);
		weights = ccv_cnnp_model_get_symbol(super, self->weights);
		if (!self->no_bias)
		{
			if (!self->bias.graph)
				self->bias = ccv_nnc_tensor_symbol_new(graph, bias_params, "bias");
			assert(self->bias.graph == graph);
			bias = ccv_cnnp_model_get_symbol(super, self->bias);
		}
		ccv_nnc_tensor_param_t input_params[10] = {
				q_params,
				k_params,
				v_params,
				attn_mask_params,
				weights_params,
				bias_params,
				(ccv_nnc_tensor_param_t){},
				(ccv_nnc_tensor_param_t){},
				sinks_params,
				relative_bias_params,
			};
		ccv_nnc_hint_tensor_auto(cmd, input_params, self->relative_bias ? 10 : (self->attention_sinks ? 9 : 6), ccv_nnc_no_hint, output_params, 3);
		output = ccv_nnc_tensor_symbol_new(graph, output_params[0], 0);
		saved_softmax_lse = ccv_nnc_tensor_symbol_new(graph, output_params[1], 0);
		saved_v_proj = ccv_nnc_tensor_symbol_new(graph, output_params[2], 0);
		if (self->relative_bias)
			ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], inputs[2], attn_mask, weights, bias, NO_TENSOR_SYMBOL, NO_TENSOR_SYMBOL, sinks, relative_bias), TENSOR_SYMBOL_LIST(output, saved_softmax_lse, saved_v_proj), "scaled_dot_product_attention");
		else if (self->attention_sinks)
			ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], inputs[2], attn_mask, weights, bias, NO_TENSOR_SYMBOL, NO_TENSOR_SYMBOL, sinks), TENSOR_SYMBOL_LIST(output, saved_softmax_lse, saved_v_proj), "scaled_dot_product_attention");
		else
			ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], inputs[2], attn_mask, weights, bias), TENSOR_SYMBOL_LIST(output, saved_softmax_lse, saved_v_proj), "scaled_dot_product_attention");
	} else {
		ccv_nnc_tensor_param_t input_params[10] = {
				q_params,
				k_params,
				v_params,
				attn_mask_params,
				(ccv_nnc_tensor_param_t){},
				(ccv_nnc_tensor_param_t){},
				(ccv_nnc_tensor_param_t){},
				(ccv_nnc_tensor_param_t){},
				sinks_params,
				relative_bias_params,
			};
		ccv_nnc_hint_tensor_auto(cmd, input_params, self->relative_bias ? 10 : (self->attention_sinks ? 9 : 3), ccv_nnc_no_hint, output_params, 2);
		output = ccv_nnc_tensor_symbol_new(graph, output_params[0], 0);
		saved_softmax_lse = ccv_nnc_tensor_symbol_new(graph, output_params[1], 0);
		if (self->relative_bias)
			ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], inputs[2], attn_mask, weights, bias, NO_TENSOR_SYMBOL, NO_TENSOR_SYMBOL, sinks, relative_bias), TENSOR_SYMBOL_LIST(output, saved_softmax_lse, saved_v_proj), "scaled_dot_product_attention");
		else if (self->attention_sinks)
			ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], inputs[2], attn_mask, weights, bias, NO_TENSOR_SYMBOL, NO_TENSOR_SYMBOL, sinks), TENSOR_SYMBOL_LIST(output, saved_softmax_lse, saved_v_proj), "scaled_dot_product_attention");
		else
			ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], inputs[2], attn_mask, weights, bias), TENSOR_SYMBOL_LIST(output, saved_softmax_lse, saved_v_proj), "scaled_dot_product_attention");
	}
	outputs[0] = output;
}

static void _ccv_cnnp_scaled_dot_product_attention_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_scaled_dot_product_attention_t* const self = (ccv_cnnp_model_scaled_dot_product_attention_t*)super;
	if (self->weights.graph)
	{
		assert(self->fused_unify_head_weights);
		const ccv_nnc_tensor_param_t weight_params = ccv_nnc_tensor_symbol_params(graph, self->weights);
		const int c = weight_params.dim[1];
		const float std = sqrtf(2) / sqrtf(c);
		const float bound = sqrtf(3) * std;
		initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-bound, bound), ccv_nnc_no_hint, 0, 0, self->weights);
		if (self->bias.graph)
			initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->bias);
	}
}

static void _ccv_cnnp_scaled_dot_product_attention_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_scaled_dot_product_attention_t* const self = (ccv_cnnp_model_scaled_dot_product_attention_t*)super;
	if (self->weights.graph)
	{
		assert(self->fused_unify_head_weights);
		add_to_array(parameters, self->weights, is_trainable);
		if (self->bias.graph)
			add_to_array(parameters, self->bias, is_trainable);
	}
}

static ccv_cnnp_model_t* _ccv_cnnp_scaled_dot_product_attention_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_scaled_dot_product_attention_isa = {
	.build = _ccv_cnnp_scaled_dot_product_attention_build,
	.copy = _ccv_cnnp_scaled_dot_product_attention_copy,
};

static const ccv_cnnp_model_vtab_t ccv_cnnp_scaled_dot_product_attention_fused_isa = {
	.build = _ccv_cnnp_scaled_dot_product_attention_build,
	.init_states = _ccv_cnnp_scaled_dot_product_attention_init_states,
	.add_to_parameter = _ccv_cnnp_scaled_dot_product_attention_add_to_parameter,
	.copy = _ccv_cnnp_scaled_dot_product_attention_copy,
};

ccv_cnnp_model_t* ccv_cnnp_scaled_dot_product_attention(const float scale, const int is_causal, const int has_attn_mask, const int is_varlen, const int max_seqlen_q, const int max_seqlen_kv, const int flags, const int use_hadamard, const int attention_sinks, const int sliding_window, const int relative_bias, const int fused_unify_head_weights, const int no_bias, const int is_trainable, const char* const name)
{
	assert(!is_varlen || !has_attn_mask);
	assert(!is_varlen || !fused_unify_head_weights);
	assert(sliding_window == 0 || is_causal);
	assert(sliding_window == 0 || !is_varlen);
	assert(!relative_bias || !is_varlen);
	ccv_cnnp_model_scaled_dot_product_attention_t* const model_scaled_dot_product_attention = (ccv_cnnp_model_scaled_dot_product_attention_t*)cccalloc(1, sizeof(ccv_cnnp_model_scaled_dot_product_attention_t));
	model_scaled_dot_product_attention->super.isa = fused_unify_head_weights ? &ccv_cnnp_scaled_dot_product_attention_fused_isa : &ccv_cnnp_scaled_dot_product_attention_isa;
	const int has_attention_sinks = attention_sinks ? 1 : 0;
	const int has_relative_bias = relative_bias ? 1 : 0;
	model_scaled_dot_product_attention->super.input_size = (is_varlen ? 5 : (has_attn_mask ? 4 : 3)) + has_attention_sinks + has_relative_bias;
	model_scaled_dot_product_attention->super.outputs = &model_scaled_dot_product_attention->output;
	model_scaled_dot_product_attention->super.output_size = 1;
	model_scaled_dot_product_attention->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_scaled_dot_product_attention->super, name);
	model_scaled_dot_product_attention->weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_scaled_dot_product_attention->weights.graph = 0;
	model_scaled_dot_product_attention->bias.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_scaled_dot_product_attention->bias.graph = 0;
	model_scaled_dot_product_attention->scale = scale;
	model_scaled_dot_product_attention->is_causal = is_causal;
	model_scaled_dot_product_attention->has_attn_mask = has_attn_mask;
	model_scaled_dot_product_attention->is_varlen = is_varlen;
	model_scaled_dot_product_attention->max_seqlen_q = max_seqlen_q;
	model_scaled_dot_product_attention->max_seqlen_kv = max_seqlen_kv;
	model_scaled_dot_product_attention->flags = flags;
	model_scaled_dot_product_attention->use_hadamard = use_hadamard;
	model_scaled_dot_product_attention->attention_sinks = has_attention_sinks;
	model_scaled_dot_product_attention->sliding_window = sliding_window;
	model_scaled_dot_product_attention->relative_bias = has_relative_bias;
	model_scaled_dot_product_attention->fused_unify_head_weights = fused_unify_head_weights;
	model_scaled_dot_product_attention->no_bias = no_bias;
	return (ccv_cnnp_model_t*)model_scaled_dot_product_attention;
}

static ccv_cnnp_model_t* _ccv_cnnp_scaled_dot_product_attention_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_scaled_dot_product_attention_t* const self = (const ccv_cnnp_model_scaled_dot_product_attention_t*)super;
	return ccv_cnnp_scaled_dot_product_attention(self->scale, self->is_causal, self->has_attn_mask, self->is_varlen, self->max_seqlen_q, self->max_seqlen_kv, self->flags, self->use_hadamard, self->attention_sinks, self->sliding_window, self->relative_bias, self->fused_unify_head_weights, self->no_bias, self->super.is_trainable, self->super.name);
}

// MARK - Debug Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_cnnp_model_debug_f debugger;
	ccv_cnnp_model_debug_context_deinit_f debug_deinit;
	ccv_cnnp_model_debug_context_copy_f debug_copy;
	void* debug_context;
} ccv_cnnp_model_debug_t;

static int _ccv_cnnp_debug_exec(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (cmd.cmd == CCV_NNC_CUSTOM_BACKWARD)
	{
		assert(0 && "don't support debug backward pass yet");
	}
	ccv_cnnp_model_debug_t* const self = (ccv_cnnp_model_debug_t*)cmd.data;
	self->debugger(inputs, input_size, stream_context, self->debug_context);
	return CCV_NNC_EXEC_SUCCESS;
}

static ccv_nnc_cmd_vtab_t ccv_cnnp_debug_exec_isa = {
	.exec = _ccv_cnnp_debug_exec
};

static void _ccv_cnnp_debug_build(ccv_cnnp_model_t* const self, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	PRINT(CCV_CLI_VERBOSE, "[cnnp_debug_build] -\n");
	assert(input_size >= 1);
	assert(output_size == 1);
	ccv_nnc_tensor_symbol_t to = ccv_nnc_tensor_symbol_alias_to(graph, inputs[0]);
	ccv_nnc_tensor_param_t output_params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	if (to.d == CCV_NNC_NO_TENSOR_SYMBOL) // If we are not reshape an alias, it is straightforward.
	{
		int ofs[CCV_NNC_MAX_DIM_ALLOC] = {0};
		int stride[CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_tensor_get_stride(output_params.dim, stride);
		outputs[0] = ccv_nnc_tensor_symbol_alias_new(graph, inputs[0], ofs, stride, output_params, 0);
	} else {
		int old_ofs[CCV_NNC_MAX_DIM_ALLOC];
		int old_stride[CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_tensor_symbol_alias_params(graph, inputs[0], old_ofs, old_stride);
		outputs[0] = ccv_nnc_tensor_symbol_alias_new(graph, to, old_ofs, old_stride, output_params, 0);
	}
	ccv_nnc_cmd_t cmd = ccv_nnc_cmd(CCV_NNC_CUSTOM_FORWARD, (ccv_nnc_cmd_vtab_t*)&ccv_cnnp_debug_exec_isa, (ccv_nnc_cmd_param_t){}, 0);
	cmd.data = self;
	ccv_nnc_graph_exec_symbol_t make_debug = ccv_nnc_graph_exec_symbol_new(graph, cmd, inputs, input_size, outputs, 1, "debug");
	// Disable any optimizations.
	ccv_nnc_graph_exec_symbol_set_flags(graph, make_debug, CCV_NNC_GRAPH_EXEC_DISABLE_OPT);
}

static void _ccv_cnnp_debug_deinit(ccv_cnnp_model_t* const super)
{
	const ccv_cnnp_model_debug_t* const self = (const ccv_cnnp_model_debug_t*)super;
	if (self->debug_deinit && self->debug_context)
		self->debug_deinit(self->debug_context);
}

static ccv_cnnp_model_t* _ccv_cnnp_debug_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_debug_isa = {
	.build = _ccv_cnnp_debug_build,
	.deinit = _ccv_cnnp_debug_deinit,
	.copy = _ccv_cnnp_debug_copy,
};

ccv_cnnp_model_t* ccv_cnnp_debug(ccv_cnnp_model_debug_f func, void* const context, ccv_cnnp_model_debug_context_deinit_f deinit, ccv_cnnp_model_debug_context_copy_f copy, const char* const name)
{
	ccv_cnnp_model_debug_t* const model_debug = (ccv_cnnp_model_debug_t*)cccalloc(1, sizeof(ccv_cnnp_model_debug_t));
	model_debug->super.isa = &ccv_cnnp_debug_isa;
	model_debug->super.input_size = 0;
	model_debug->super.outputs = &model_debug->output;
	model_debug->super.output_size = 1;
	model_debug->debugger = func;
	model_debug->debug_context = context;
	model_debug->debug_deinit = deinit;
	model_debug->debug_copy = copy;
	ccv_cnnp_model_copy_name(&model_debug->super, name);
	return (ccv_cnnp_model_t*)model_debug;
}

static ccv_cnnp_model_t* _ccv_cnnp_debug_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_debug_t* const self = (const ccv_cnnp_model_debug_t*)super;
	void* debug_context = self->debug_context;
	if (self->debug_copy && self->debug_context)
		debug_context = self->debug_copy(self->debug_context);
	return ccv_cnnp_debug(self->debugger, debug_context, self->debug_deinit, self->debug_copy, self->super.name);
}

/// MARK - Sort layer.

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t outputs[2];
	int along_axis;
	int descending;
} ccv_cnnp_model_sort_t;

static void _ccv_cnnp_sort_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_sort_t* const self = (ccv_cnnp_model_sort_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_sort_build] - along_axis: %d, descending: %d\n", self->along_axis, self->descending);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	assert(output_size == 2);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	params.datatype = CCV_32S;
	outputs[1] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, CMD_SORT_FORWARD(self->along_axis, self->descending), inputs, input_size, outputs, output_size, "sort");
}

static ccv_cnnp_model_t* _ccv_cnnp_sort_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_sort_isa = {
	.build = _ccv_cnnp_sort_build,
	.copy = _ccv_cnnp_sort_copy,
};

ccv_cnnp_model_t* ccv_cnnp_sort(const int along_axis, const int descending, const char* const name)
{
	ccv_cnnp_model_sort_t* const model_sort = (ccv_cnnp_model_sort_t*)cccalloc(1, sizeof(ccv_cnnp_model_sort_t));
	model_sort->super.isa = &ccv_cnnp_sort_isa;
	model_sort->super.input_size = 0;
	model_sort->super.outputs = model_sort->outputs;
	model_sort->super.output_size = 2;
	model_sort->along_axis = along_axis;
	model_sort->descending = descending;
	ccv_cnnp_model_copy_name(&model_sort->super, name);
	return (ccv_cnnp_model_t*)model_sort;
}

static ccv_cnnp_model_t* _ccv_cnnp_sort_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_sort_t* const self = (ccv_cnnp_model_sort_t*)super;
	return ccv_cnnp_sort(self->along_axis, self->descending, self->super.name);
}

/// MARK - Partition layer.

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t outputs[2];
	int kth;
	int along_axis;
	int descending;
} ccv_cnnp_model_partition_t;

static void _ccv_cnnp_partition_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_partition_t* const self = (ccv_cnnp_model_partition_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_partition_build] - kth: %d, along_axis: %d, descending: %d\n", self->kth, self->along_axis, self->descending);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	assert(output_size == 2);
	if (self->kth > 0)
		params.dim[self->along_axis] = self->kth;
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	params.datatype = CCV_32S;
	outputs[1] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, CMD_PARTITION_FORWARD(self->kth, self->along_axis, self->descending), inputs, input_size, outputs, output_size, "partition");
}

static ccv_cnnp_model_t* _ccv_cnnp_partition_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_partition_isa = {
	.build = _ccv_cnnp_partition_build,
	.copy = _ccv_cnnp_partition_copy,
};

ccv_cnnp_model_t* ccv_cnnp_partition(const int kth, const int along_axis, const int descending, const char* const name)
{
	ccv_cnnp_model_partition_t* const model_partition = (ccv_cnnp_model_partition_t*)cccalloc(1, sizeof(ccv_cnnp_model_partition_t));
	model_partition->super.isa = &ccv_cnnp_partition_isa;
	model_partition->super.input_size = 0;
	model_partition->super.outputs = model_partition->outputs;
	model_partition->super.output_size = 2;
	model_partition->kth = kth;
	model_partition->along_axis = along_axis;
	model_partition->descending = descending;
	ccv_cnnp_model_copy_name(&model_partition->super, name);
	return (ccv_cnnp_model_t*)model_partition;
}

static ccv_cnnp_model_t* _ccv_cnnp_partition_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_partition_t* const self = (ccv_cnnp_model_partition_t*)super;
	return ccv_cnnp_partition(self->kth, self->along_axis, self->descending, self->super.name);
}

/// MARK - Unique consecutive layer.

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t outputs[2];
	int bincount;
} ccv_cnnp_model_unique_consecutive_t;

static void _ccv_cnnp_unique_consecutive_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_unique_consecutive_t* const self = (ccv_cnnp_model_unique_consecutive_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_unique_consecutive_build] - bincount: %d\n", self->bincount);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	assert(output_size == 2);
	if (self->bincount > 0)
		params.dim[0] = ccv_min(params.dim[0], self->bincount);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	params.datatype = CCV_32S;
	outputs[1] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, CMD_UNIQUE_CONSECUTIVE_FORWARD(self->bincount), inputs, input_size, outputs, output_size, "unique_consecutive");
}

static ccv_cnnp_model_t* _ccv_cnnp_unique_consecutive_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_unique_consecutive_isa = {
	.build = _ccv_cnnp_unique_consecutive_build,
	.copy = _ccv_cnnp_unique_consecutive_copy,
};

ccv_cnnp_model_t* ccv_cnnp_unique_consecutive(const int bincount, const char* const name)
{
	ccv_cnnp_model_unique_consecutive_t* const model_unique_consecutive = (ccv_cnnp_model_unique_consecutive_t*)cccalloc(1, sizeof(ccv_cnnp_model_unique_consecutive_t));
	model_unique_consecutive->super.isa = &ccv_cnnp_unique_consecutive_isa;
	model_unique_consecutive->super.input_size = 0;
	model_unique_consecutive->super.outputs = model_unique_consecutive->outputs;
	model_unique_consecutive->super.output_size = 2;
	model_unique_consecutive->bincount = bincount;
	ccv_cnnp_model_copy_name(&model_unique_consecutive->super, name);
	return (ccv_cnnp_model_t*)model_unique_consecutive;
}

static ccv_cnnp_model_t* _ccv_cnnp_unique_consecutive_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_unique_consecutive_t* const self = (ccv_cnnp_model_unique_consecutive_t*)super;
	return ccv_cnnp_unique_consecutive(self->bincount, self->super.name);
}

/// MARK - Scatter add layer.

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int bincount;
	int count_per_output;
} ccv_cnnp_model_scatter_add_t;

static void _ccv_cnnp_scatter_add_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_scatter_add_t* const self = (ccv_cnnp_model_scatter_add_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_scatter_add_build] - bincount: %d, count_per_output: %d\n", self->bincount, self->count_per_output);
	ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	assert(output_size == 1);
	assert(self->bincount >= 0 && (self->bincount > 0 || params.dim[0] == 0));
	if (params.dim[0] != 0)
		params.dim[0] = self->bincount;
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, CMD_SCATTER_ADD_FORWARD(self->bincount, self->count_per_output), inputs, input_size, outputs, output_size, "scatter_add");
}

static ccv_cnnp_model_t* _ccv_cnnp_scatter_add_copy(const ccv_cnnp_model_t* const self, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_scatter_add_isa = {
	.build = _ccv_cnnp_scatter_add_build,
	.copy = _ccv_cnnp_scatter_add_copy,
};

ccv_cnnp_model_t* ccv_cnnp_scatter_add(const int bincount, const int count_per_output, const char* const name)
{
	assert(bincount >= 0);
	assert(count_per_output >= 0);
	ccv_cnnp_model_scatter_add_t* const model_scatter_add = (ccv_cnnp_model_scatter_add_t*)cccalloc(1, sizeof(ccv_cnnp_model_scatter_add_t));
	model_scatter_add->super.isa = &ccv_cnnp_scatter_add_isa;
	model_scatter_add->super.input_size = 0;
	model_scatter_add->super.outputs = &model_scatter_add->output;
	model_scatter_add->super.output_size = 1;
	model_scatter_add->bincount = bincount;
	model_scatter_add->count_per_output = count_per_output;
	ccv_cnnp_model_copy_name(&model_scatter_add->super, name);
	return (ccv_cnnp_model_t*)model_scatter_add;
}

static ccv_cnnp_model_t* _ccv_cnnp_scatter_add_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	ccv_cnnp_model_scatter_add_t* const self = (ccv_cnnp_model_scatter_add_t*)super;
	return ccv_cnnp_scatter_add(self->bincount, self->count_per_output, self->super.name);
}

// MARK - Segmented Dense Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t outputs[2];
	ccv_nnc_tensor_symbol_t weights;
	ccv_nnc_tensor_symbol_t bias;
	ccv_nnc_tensor_symbol_t shared_weights;
	int segments;
	int count;
	int no_bias;
	int flags;
	int functional;
	int shared_expert;
} ccv_cnnp_model_segmented_dense_t;

static void _ccv_cnnp_segmented_dense_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_segmented_dense_t* const self = (ccv_cnnp_model_segmented_dense_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_segmented_dense_build] -\n");
	assert(input_size == (self->functional ? 4 + !self->no_bias : 3 + !!self->shared_expert));
	assert(output_size == 1 + !!self->shared_expert);
	assert(!self->shared_expert || !self->functional);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const ccv_nnc_tensor_param_t indices_params = ccv_nnc_tensor_symbol_params(graph, inputs[1]);
	const ccv_nnc_tensor_param_t counts_params = ccv_nnc_tensor_symbol_params(graph, inputs[2]);
	ccv_nnc_tensor_param_t weights_params;
	ccv_nnc_tensor_symbol_t weights;
	if (self->functional)
	{
		weights = inputs[3];
		weights_params = ccv_nnc_tensor_symbol_params(graph, weights);
	} else {
		weights_params = params;
		memset(weights_params.dim, 0, sizeof(weights_params.dim));
		if (params.dim[0] != 0)
		{
			weights_params.dim[0] = self->segments;
			weights_params.dim[1] = self->count;
			weights_params.dim[2] = params.dim[ccv_nnc_tensor_nd(params.dim) - 1];
		}
		if (!self->weights.graph)
			self->weights = ccv_nnc_tensor_symbol_new(graph, weights_params, "weights");
		assert(self->weights.graph == graph);
		weights = ccv_cnnp_model_get_symbol(super, self->weights);
	}
	ccv_nnc_tensor_param_t bias_params = {};
	ccv_nnc_tensor_symbol_t bias = {};
	if (!self->no_bias)
	{
		if (self->functional)
		{
			bias = inputs[4];
			bias_params = ccv_nnc_tensor_symbol_params(graph, bias);
		} else {
			bias_params = params;
			memset(bias_params.dim, 0, sizeof(bias_params.dim));
			bias_params.dim[0] = self->segments;
			bias_params.dim[1] = self->count;
			if (!self->bias.graph)
				self->bias = ccv_nnc_tensor_symbol_new(graph, bias_params, "bias");
			bias = ccv_cnnp_model_get_symbol(super, self->bias);
		}
	}
	ccv_nnc_cmd_t cmd = {0};
	cmd.cmd = CCV_NNC_SEGMENTED_GEMM_FORWARD;
	cmd.info.blas.a[0] = 1;
	cmd.info.blas.a[1] = 1;
	cmd.info.blas.transpose_b[0] = 1;
	cmd.info.blas.transpose_b[1] = 2;
	cmd.info.blas.flags = self->flags;
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_hint_tensor_auto(cmd, (ccv_nnc_tensor_param_t []){
			params, indices_params, counts_params,
			weights_params,
			bias_params,
		}, 4 + !self->no_bias, ccv_nnc_no_hint, &output_params, 1);
	const ccv_nnc_tensor_symbol_t output = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	if (self->shared_expert)
	{
		// The shared expert is count rows over its own activation's width.
		const ccv_nnc_tensor_param_t shared_params = ccv_nnc_tensor_symbol_params(graph, inputs[3]);
		const int shared_params_nd = ccv_nnc_tensor_nd(shared_params.dim);
		ccv_nnc_tensor_param_t shared_weights_params = shared_params;
		memset(shared_weights_params.dim, 0, sizeof(shared_weights_params.dim));
		if (shared_params_nd > 0)
		{
			shared_weights_params.dim[0] = self->count;
			shared_weights_params.dim[1] = shared_params.dim[shared_params_nd - 1];
		}
		if (!self->shared_weights.graph)
			self->shared_weights = ccv_nnc_tensor_symbol_new(graph, shared_weights_params, "shared.weight");
		assert(self->shared_weights.graph == graph);
		const ccv_nnc_tensor_symbol_t shared_weights = ccv_cnnp_model_get_symbol(super, self->shared_weights);
		ccv_nnc_tensor_param_t shared_output_params[2];
		ccv_nnc_hint_tensor_auto(cmd, (ccv_nnc_tensor_param_t []){
				params, indices_params, counts_params,
				weights_params,
				bias_params,
				shared_params,
				shared_weights_params,
			}, 7, ccv_nnc_no_hint, shared_output_params, 2);
		const ccv_nnc_tensor_symbol_t shared_output = ccv_nnc_tensor_symbol_new(graph, shared_output_params[1], 0);
		ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], inputs[2], weights, self->no_bias ? NO_TENSOR_SYMBOL : bias, inputs[3], shared_weights), TENSOR_SYMBOL_LIST(output, shared_output), "segmented_dense");
		outputs[0] = output;
		outputs[1] = shared_output;
		return;
	}
	if (self->no_bias)
		ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], inputs[2], weights), TENSOR_SYMBOL_LIST(output), "segmented_dense");
	else
		ccv_nnc_graph_exec_symbol_new(graph, cmd, TENSOR_SYMBOL_LIST(inputs[0], inputs[1], inputs[2], weights, bias), TENSOR_SYMBOL_LIST(output), "segmented_dense");
	outputs[0] = output;
}

static void _ccv_cnnp_segmented_dense_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_segmented_dense_t* const self = (ccv_cnnp_model_segmented_dense_t*)super;
	if (self->functional)
		return;
	const ccv_nnc_tensor_param_t weight_params = ccv_nnc_tensor_symbol_params(graph, self->weights);
	const int c = weight_params.dim[1];
	const float std = sqrtf(2) / sqrtf(c);
	const float bound = sqrtf(3) * std;
	initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-bound, bound), ccv_nnc_no_hint, 0, 0, self->weights);
	if (self->bias.graph)
		initializer(context, CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, 0, self->bias);
	if (self->shared_weights.graph)
	{
		const ccv_nnc_tensor_param_t shared_params = ccv_nnc_tensor_symbol_params(graph, self->shared_weights);
		const float shared_bound = sqrtf(3) * sqrtf(2) / sqrtf(shared_params.dim[1]);
		initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-shared_bound, shared_bound), ccv_nnc_no_hint, 0, 0, self->shared_weights);
	}
}

static void _ccv_cnnp_segmented_dense_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_segmented_dense_t* const self = (ccv_cnnp_model_segmented_dense_t*)super;
	if (self->functional)
		return;
	add_to_array(parameters, self->weights, is_trainable);
	if (self->bias.graph)
		add_to_array(parameters, self->bias, is_trainable);
	if (self->shared_weights.graph)
		add_to_array(parameters, self->shared_weights, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_segmented_dense_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_segmented_dense_isa = {
	.build = _ccv_cnnp_segmented_dense_build,
	.init_states = _ccv_cnnp_segmented_dense_init_states,
	.add_to_parameter = _ccv_cnnp_segmented_dense_add_to_parameter,
	.copy = _ccv_cnnp_segmented_dense_copy,
};

ccv_cnnp_model_t* ccv_cnnp_segmented_dense(const int segments, const int count, const int no_bias, const int flags, const int functional, const int shared_expert, const int is_trainable, const char* const name)
{
	assert(!shared_expert || !functional);
	ccv_cnnp_model_segmented_dense_t* const model_segmented_dense = (ccv_cnnp_model_segmented_dense_t*)cccalloc(1, sizeof(ccv_cnnp_model_segmented_dense_t));
	model_segmented_dense->super.isa = &ccv_cnnp_segmented_dense_isa;
	model_segmented_dense->super.input_size = functional ? 4 + !no_bias : 3 + !!shared_expert;
	model_segmented_dense->super.outputs = model_segmented_dense->outputs;
	model_segmented_dense->super.output_size = 1 + !!shared_expert;
	model_segmented_dense->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model_segmented_dense->super, name);
	model_segmented_dense->weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_segmented_dense->weights.graph = 0;
	model_segmented_dense->bias.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_segmented_dense->bias.graph = 0;
	model_segmented_dense->shared_weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model_segmented_dense->shared_weights.graph = 0;
	model_segmented_dense->shared_expert = shared_expert;
	model_segmented_dense->segments = segments;
	model_segmented_dense->count = count;
	model_segmented_dense->no_bias = no_bias;
	model_segmented_dense->flags = flags;
	model_segmented_dense->functional = functional;
	return (ccv_cnnp_model_t*)model_segmented_dense;
}

static ccv_cnnp_model_t* _ccv_cnnp_segmented_dense_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_segmented_dense_t* const self = (const ccv_cnnp_model_segmented_dense_t*)super;
	return ccv_cnnp_segmented_dense(self->segments, self->count, self->no_bias, self->flags, self->functional, self->shared_expert, self->super.is_trainable, self->super.name);
}

// MARK - SwiGLU Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	ccv_nnc_tensor_symbol_t gate_weights;
	ccv_nnc_tensor_symbol_t up_weights;
	int count;
	float clamp;
	float gate_soft_cap;
	float up_soft_cap;
} ccv_cnnp_model_swiglu_t;

static void _ccv_cnnp_swiglu_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_swiglu_t* const self = (ccv_cnnp_model_swiglu_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_swiglu_build] -\n");
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	const int params_nd = ccv_nnc_tensor_nd(params.dim);
	ccv_nnc_tensor_param_t weights_params = params;
	memset(weights_params.dim, 0, sizeof(weights_params.dim));
	if (params_nd > 0)
	{
		weights_params.dim[0] = self->count;
		weights_params.dim[1] = params.dim[params_nd - 1];
	}
	if (!self->gate_weights.graph)
		self->gate_weights = ccv_nnc_tensor_symbol_new(graph, weights_params, "gate.weight");
	if (!self->up_weights.graph)
		self->up_weights = ccv_nnc_tensor_symbol_new(graph, weights_params, "up.weight");
	assert(self->gate_weights.graph == graph);
	assert(self->up_weights.graph == graph);
	const ccv_nnc_tensor_symbol_t gate_weights = ccv_cnnp_model_get_symbol(super, self->gate_weights);
	const ccv_nnc_tensor_symbol_t up_weights = ccv_cnnp_model_get_symbol(super, self->up_weights);
	ccv_nnc_cmd_t cmd = CMD_SWIGLU_FORWARD(self->clamp);
	cmd.info.swiglu.gate_soft_cap = self->gate_soft_cap;
	cmd.info.swiglu.up_soft_cap = self->up_soft_cap;
	const ccv_nnc_tensor_symbol_t command_inputs[] = {
		inputs[0], gate_weights, up_weights,
	};
	ccv_nnc_tensor_param_t command_input_params[3];
	int i;
	for (i = 0; i < 3; i++)
		command_input_params[i] = ccv_nnc_tensor_symbol_params(graph, command_inputs[i]);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_hint_tensor_auto(cmd, command_input_params, 3, ccv_nnc_no_hint, &output_params, 1);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, cmd, command_inputs, 3, outputs, 1, "swiglu");
}

static void _ccv_cnnp_swiglu_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_swiglu_t* const self = (ccv_cnnp_model_swiglu_t*)super;
	const ccv_nnc_tensor_param_t weight_params = ccv_nnc_tensor_symbol_params(graph, self->gate_weights);
	const float bound = sqrtf(6.f / weight_params.dim[1]);
	initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-bound, bound), ccv_nnc_no_hint, 0, 0, self->gate_weights);
	initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-bound, bound), ccv_nnc_no_hint, 0, 0, self->up_weights);
}

static void _ccv_cnnp_swiglu_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_swiglu_t* const self = (ccv_cnnp_model_swiglu_t*)super;
	add_to_array(parameters, self->gate_weights, is_trainable);
	add_to_array(parameters, self->up_weights, is_trainable);
}

static ccv_cnnp_model_t* _ccv_cnnp_swiglu_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_swiglu_isa = {
	.build = _ccv_cnnp_swiglu_build,
	.init_states = _ccv_cnnp_swiglu_init_states,
	.add_to_parameter = _ccv_cnnp_swiglu_add_to_parameter,
	.copy = _ccv_cnnp_swiglu_copy,
};

ccv_cnnp_model_t* ccv_cnnp_swiglu(const int count, const float clamp, const float gate_soft_cap, const float up_soft_cap, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_swiglu_t* const model = (ccv_cnnp_model_swiglu_t*)cccalloc(1, sizeof(ccv_cnnp_model_swiglu_t));
	model->super.isa = &ccv_cnnp_swiglu_isa;
	model->super.input_size = 1;
	model->super.outputs = &model->output;
	model->super.output_size = 1;
	model->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model->super, name);
	model->gate_weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model->up_weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model->count = count;
	model->clamp = clamp;
	model->gate_soft_cap = gate_soft_cap;
	model->up_soft_cap = up_soft_cap;
	return (ccv_cnnp_model_t*)model;
}

static ccv_cnnp_model_t* _ccv_cnnp_swiglu_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_swiglu_t* const self = (const ccv_cnnp_model_swiglu_t*)super;
	return ccv_cnnp_swiglu(self->count, self->clamp, self->gate_soft_cap, self->up_soft_cap, self->super.is_trainable, self->super.name);
}

// MARK - Segmented SwiGLU Layer

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t outputs[2]; // The routed SwiGLU, and the shared expert's SwiGLU.
	ccv_nnc_tensor_symbol_t gate_weights;
	ccv_nnc_tensor_symbol_t up_weights;
	ccv_nnc_tensor_symbol_t shared_gate_weights;
	ccv_nnc_tensor_symbol_t shared_up_weights;
	int segments;
	int count;
	float clamp;
	float gate_soft_cap;
	float up_soft_cap;
	int functional;
	int shared_expert;
} ccv_cnnp_model_segmented_swiglu_t;

static void _ccv_cnnp_segmented_swiglu_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_segmented_swiglu_t* const self = (ccv_cnnp_model_segmented_swiglu_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_segmented_swiglu_build] -\n");
	assert(input_size == (self->functional ? (self->shared_expert ? 9 : 6) : (self->shared_expert ? 5 : 4)));
	assert(output_size == (self->shared_expert ? 2 : 1));
	const ccv_nnc_tensor_param_t params = ccv_nnc_tensor_symbol_params(graph, inputs[0]);
	ccv_nnc_tensor_symbol_t gate_weights;
	ccv_nnc_tensor_symbol_t up_weights;
	ccv_nnc_tensor_symbol_t shared_gate_weights = NO_TENSOR_SYMBOL;
	ccv_nnc_tensor_symbol_t shared_up_weights = NO_TENSOR_SYMBOL;
	if (self->functional)
	{
		gate_weights = inputs[3];
		up_weights = inputs[4];
		if (self->shared_expert)
		{
			shared_gate_weights = inputs[7];
			shared_up_weights = inputs[8];
		}
	} else {
		const int params_nd = ccv_nnc_tensor_nd(params.dim);
		ccv_nnc_tensor_param_t weights_params = params;
		memset(weights_params.dim, 0, sizeof(weights_params.dim));
		if (params_nd > 0)
		{
			weights_params.dim[0] = self->segments;
			weights_params.dim[1] = self->count;
			weights_params.dim[2] = params.dim[params_nd - 1];
		}
		if (!self->gate_weights.graph)
			self->gate_weights = ccv_nnc_tensor_symbol_new(graph, weights_params, "gate.weight");
		if (!self->up_weights.graph)
			self->up_weights = ccv_nnc_tensor_symbol_new(graph, weights_params, "up.weight");
		assert(self->gate_weights.graph == graph);
		assert(self->up_weights.graph == graph);
		gate_weights = ccv_cnnp_model_get_symbol(super, self->gate_weights);
		up_weights = ccv_cnnp_model_get_symbol(super, self->up_weights);
		if (self->shared_expert)
		{
			// The shared expert is as wide as each routed expert, over its own activation's width.
			const ccv_nnc_tensor_param_t shared_params = ccv_nnc_tensor_symbol_params(graph, inputs[4]);
			const int shared_params_nd = ccv_nnc_tensor_nd(shared_params.dim);
			ccv_nnc_tensor_param_t shared_weights_params = shared_params;
			memset(shared_weights_params.dim, 0, sizeof(shared_weights_params.dim));
			if (shared_params_nd > 0)
			{
				shared_weights_params.dim[0] = self->count;
				shared_weights_params.dim[1] = shared_params.dim[shared_params_nd - 1];
			}
			if (!self->shared_gate_weights.graph)
				self->shared_gate_weights = ccv_nnc_tensor_symbol_new(graph, shared_weights_params, "shared_gate.weight");
			if (!self->shared_up_weights.graph)
				self->shared_up_weights = ccv_nnc_tensor_symbol_new(graph, shared_weights_params, "shared_up.weight");
			assert(self->shared_gate_weights.graph == graph);
			assert(self->shared_up_weights.graph == graph);
			shared_gate_weights = ccv_cnnp_model_get_symbol(super, self->shared_gate_weights);
			shared_up_weights = ccv_cnnp_model_get_symbol(super, self->shared_up_weights);
		}
	}
	ccv_nnc_cmd_t cmd = CMD_SEGMENTED_SWIGLU_FORWARD(self->clamp);
	cmd.info.segmented_swiglu.gate_soft_cap = self->gate_soft_cap;
	cmd.info.segmented_swiglu.up_soft_cap = self->up_soft_cap;
	const ccv_nnc_tensor_symbol_t command_inputs[] = {
		inputs[0], inputs[1], inputs[2], gate_weights, up_weights, inputs[self->functional ? 5 : 3],
		self->shared_expert ? inputs[self->functional ? 6 : 4] : NO_TENSOR_SYMBOL, shared_gate_weights, shared_up_weights,
	};
	const int command_input_size = self->shared_expert ? 9 : 6;
	ccv_nnc_tensor_param_t command_input_params[9];
	int i;
	for (i = 0; i < command_input_size; i++)
		command_input_params[i] = ccv_nnc_tensor_symbol_params(graph, command_inputs[i]);
	ccv_nnc_tensor_param_t output_params[2];
	ccv_nnc_hint_tensor_auto(cmd, command_input_params, command_input_size, ccv_nnc_no_hint, output_params, output_size);
	for (i = 0; i < output_size; i++)
		outputs[i] = ccv_nnc_tensor_symbol_new(graph, output_params[i], 0);
	ccv_nnc_graph_exec_symbol_new(graph, cmd, command_inputs, command_input_size, outputs, output_size, "segmented_swiglu");
}

static void _ccv_cnnp_segmented_swiglu_init_states(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_cnnp_state_initializer_f initializer, void* const context)
{
	ccv_cnnp_model_segmented_swiglu_t* const self = (ccv_cnnp_model_segmented_swiglu_t*)super;
	if (self->functional)
		return;
	const ccv_nnc_tensor_param_t weight_params = ccv_nnc_tensor_symbol_params(graph, self->gate_weights);
	const float bound = sqrtf(6.f / weight_params.dim[2]);
	initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-bound, bound), ccv_nnc_no_hint, 0, 0, self->gate_weights);
	initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-bound, bound), ccv_nnc_no_hint, 0, 0, self->up_weights);
	if (!self->shared_expert)
		return;
	const ccv_nnc_tensor_param_t shared_weight_params = ccv_nnc_tensor_symbol_params(graph, self->shared_gate_weights);
	const float shared_bound = sqrtf(6.f / shared_weight_params.dim[1]);
	initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-shared_bound, shared_bound), ccv_nnc_no_hint, 0, 0, self->shared_gate_weights);
	initializer(context, CMD_RANDOM_UNIFORM_FORWARD(-shared_bound, shared_bound), ccv_nnc_no_hint, 0, 0, self->shared_up_weights);
}

static void _ccv_cnnp_segmented_swiglu_add_to_parameter(ccv_cnnp_model_t* const super, const ccv_cnnp_add_to_array_f add_to_array, void* const parameters, const int is_trainable)
{
	ccv_cnnp_model_segmented_swiglu_t* const self = (ccv_cnnp_model_segmented_swiglu_t*)super;
	if (self->functional)
		return;
	add_to_array(parameters, self->gate_weights, is_trainable);
	add_to_array(parameters, self->up_weights, is_trainable);
	if (self->shared_expert)
	{
		add_to_array(parameters, self->shared_gate_weights, is_trainable);
		add_to_array(parameters, self->shared_up_weights, is_trainable);
	}
}

static ccv_cnnp_model_t* _ccv_cnnp_segmented_swiglu_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_segmented_swiglu_isa = {
	.build = _ccv_cnnp_segmented_swiglu_build,
	.init_states = _ccv_cnnp_segmented_swiglu_init_states,
	.add_to_parameter = _ccv_cnnp_segmented_swiglu_add_to_parameter,
	.copy = _ccv_cnnp_segmented_swiglu_copy,
};

ccv_cnnp_model_t* ccv_cnnp_segmented_swiglu(const int segments, const int count, const float clamp, const float gate_soft_cap, const float up_soft_cap, const int functional, const int shared_expert, const int is_trainable, const char* const name)
{
	ccv_cnnp_model_segmented_swiglu_t* const model = (ccv_cnnp_model_segmented_swiglu_t*)cccalloc(1, sizeof(ccv_cnnp_model_segmented_swiglu_t));
	model->super.isa = &ccv_cnnp_segmented_swiglu_isa;
	model->super.input_size = functional ? (shared_expert ? 9 : 6) : (shared_expert ? 5 : 4);
	model->super.outputs = model->outputs;
	model->super.output_size = shared_expert ? 2 : 1;
	model->super.is_trainable = is_trainable;
	ccv_cnnp_model_copy_name(&model->super, name);
	model->gate_weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model->up_weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model->shared_gate_weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model->shared_up_weights.d = CCV_NNC_NO_TENSOR_SYMBOL;
	model->segments = segments;
	model->count = count;
	model->clamp = clamp;
	model->gate_soft_cap = gate_soft_cap;
	model->up_soft_cap = up_soft_cap;
	model->functional = functional;
	model->shared_expert = shared_expert;
	return (ccv_cnnp_model_t*)model;
}

static ccv_cnnp_model_t* _ccv_cnnp_segmented_swiglu_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_segmented_swiglu_t* const self = (const ccv_cnnp_model_segmented_swiglu_t*)super;
	return ccv_cnnp_segmented_swiglu(self->segments, self->count, self->clamp, self->gate_soft_cap, self->up_soft_cap, self->functional, self->shared_expert, self->super.is_trainable, self->super.name);
}

// MARK - MoE Weights Streaming

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t outputs[6];
	int resident_slots;
	int routing_width;
} ccv_cnnp_model_moe_weights_streaming_t;

static void _ccv_cnnp_moe_weights_streaming_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_moe_weights_streaming_t* const self = (ccv_cnnp_model_moe_weights_streaming_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_moe_weights_streaming_build] - resident_slots: %d, routing_width: %d\n", self->resident_slots, self->routing_width);
	assert(input_size == 6);
	assert(output_size == 6);
	const ccv_nnc_cmd_t cmd = CMD_MOE_WEIGHTS_STREAMING_FORWARD(self->resident_slots, self->routing_width);
	ccv_nnc_tensor_param_t input_params[6];
	ccv_nnc_tensor_param_t output_params[6];
	int i;
	for (i = 0; i < 6; i++)
		input_params[i] = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
	ccv_nnc_hint_tensor_auto(cmd, input_params, 6, ccv_nnc_no_hint, output_params, 6);
	for (i = 0; i < 6; i++)
		outputs[i] = ccv_nnc_tensor_symbol_new(graph, output_params[i], 0);
	ccv_nnc_graph_exec_symbol_new(graph, cmd, inputs, 6, outputs, 6, "moe_weights_streaming");
}

static ccv_cnnp_model_t* _ccv_cnnp_moe_weights_streaming_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_moe_weights_streaming_isa = {
	.build = _ccv_cnnp_moe_weights_streaming_build,
	.copy = _ccv_cnnp_moe_weights_streaming_copy,
};

ccv_cnnp_model_t* ccv_cnnp_moe_weights_streaming(const int resident_slots, const int routing_width, const char* const name)
{
	assert(resident_slots > 0);
	assert(routing_width > 0);
	ccv_cnnp_model_moe_weights_streaming_t* const model = (ccv_cnnp_model_moe_weights_streaming_t*)cccalloc(1, sizeof(ccv_cnnp_model_moe_weights_streaming_t));
	model->super.isa = &ccv_cnnp_moe_weights_streaming_isa;
	model->super.input_size = 6;
	model->super.outputs = model->outputs;
	model->super.output_size = 6;
	model->resident_slots = resident_slots;
	model->routing_width = routing_width;
	ccv_cnnp_model_copy_name(&model->super, name);
	return (ccv_cnnp_model_t*)model;
}

static ccv_cnnp_model_t* _ccv_cnnp_moe_weights_streaming_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_moe_weights_streaming_t* const self = (const ccv_cnnp_model_moe_weights_streaming_t*)super;
	return ccv_cnnp_moe_weights_streaming(self->resident_slots, self->routing_width, self->super.name);
}

// MARK - N-Gram Hash

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t outputs[2];
	int ngram;
	int heads_per_ngram;
	int eos;
	int state_checkpoint_count;
} ccv_cnnp_model_ngram_hash_t;

static void _ccv_cnnp_ngram_hash_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_ngram_hash_t* const self = (ccv_cnnp_model_ngram_hash_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_ngram_hash_build] - ngram: %d, heads_per_ngram: %d, eos: %d, state_checkpoint_count: %d\n", self->ngram, self->heads_per_ngram, self->eos, self->state_checkpoint_count);
	// The token map is the optional sixth input.
	assert(input_size == 5 || input_size == 6);
	assert(output_size == 2);
	const ccv_nnc_cmd_t cmd = CMD_NGRAM_HASH_FORWARD(self->ngram, self->heads_per_ngram, self->eos, self->state_checkpoint_count);
	ccv_nnc_tensor_param_t input_params[6];
	ccv_nnc_tensor_param_t output_params[2];
	int i;
	for (i = 0; i < input_size; i++)
		input_params[i] = ccv_nnc_tensor_symbol_params(graph, inputs[i]);
	ccv_nnc_hint_tensor_auto(cmd, input_params, input_size, ccv_nnc_no_hint, output_params, 2);
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params[0], 0);
	outputs[1] = ccv_nnc_tensor_symbol_new(graph, output_params[1], 0);
	ccv_nnc_graph_exec_symbol_new(graph, cmd, inputs, input_size, outputs, 2, "ngram_hash");
}

static ccv_cnnp_model_t* _ccv_cnnp_ngram_hash_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_ngram_hash_isa = {
	.build = _ccv_cnnp_ngram_hash_build,
	.copy = _ccv_cnnp_ngram_hash_copy,
};

ccv_cnnp_model_t* ccv_cnnp_ngram_hash(const int ngram, const int heads_per_ngram, const int eos, const int state_checkpoint_count, const char* const name)
{
	assert(ngram >= 2);
	assert(heads_per_ngram >= 1);
	assert(state_checkpoint_count >= 0);
	ccv_cnnp_model_ngram_hash_t* const model = (ccv_cnnp_model_ngram_hash_t*)cccalloc(1, sizeof(ccv_cnnp_model_ngram_hash_t));
	model->super.isa = &ccv_cnnp_ngram_hash_isa;
	// Five or six inputs: the size is set when the model is applied.
	model->super.input_size = 0;
	model->super.outputs = model->outputs;
	model->super.output_size = 2;
	model->ngram = ngram;
	model->heads_per_ngram = heads_per_ngram;
	model->eos = eos;
	model->state_checkpoint_count = state_checkpoint_count;
	ccv_cnnp_model_copy_name(&model->super, name);
	return (ccv_cnnp_model_t*)model;
}

static ccv_cnnp_model_t* _ccv_cnnp_ngram_hash_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_ngram_hash_t* const self = (const ccv_cnnp_model_ngram_hash_t*)super;
	return ccv_cnnp_ngram_hash(self->ngram, self->heads_per_ngram, self->eos, self->state_checkpoint_count, self->super.name);
}

// MARK - N-Gram Lookup

typedef struct {
	ccv_cnnp_model_t super;
	ccv_nnc_tensor_symbol_t output;
	int head_dim;
	int cache_rows;
	int datatype;
} ccv_cnnp_model_ngram_lookup_t;

static void _ccv_cnnp_ngram_lookup_build(ccv_cnnp_model_t* const super, ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t* const inputs, const int input_size, ccv_nnc_tensor_symbol_t* const outputs, const int output_size)
{
	ccv_cnnp_model_ngram_lookup_t* const self = (ccv_cnnp_model_ngram_lookup_t*)super;
	PRINT(CCV_CLI_VERBOSE, "[cnnp_ngram_lookup_build] - head_dim: %d, cache_rows: %d\n", self->head_dim, self->cache_rows);
	assert(input_size == 2);
	assert(output_size == 1);
	const ccv_nnc_cmd_t cmd = CMD_NGRAM_LOOKUP_FORWARD(self->head_dim, self->cache_rows);
	ccv_nnc_tensor_param_t output_params;
	ccv_nnc_hint_tensor_auto(cmd, (ccv_nnc_tensor_param_t []){
			ccv_nnc_tensor_symbol_params(graph, inputs[0]),
			ccv_nnc_tensor_symbol_params(graph, inputs[1]),
		}, 2, ccv_nnc_no_hint, &output_params, 1);
	output_params.datatype = self->datatype;
	outputs[0] = ccv_nnc_tensor_symbol_new(graph, output_params, 0);
	ccv_nnc_graph_exec_symbol_new(graph, cmd, inputs, 2, outputs, 1, "ngram_lookup");
}

static ccv_cnnp_model_t* _ccv_cnnp_ngram_lookup_copy(const ccv_cnnp_model_t* const super, void* const context);

static const ccv_cnnp_model_vtab_t ccv_cnnp_ngram_lookup_isa = {
	.build = _ccv_cnnp_ngram_lookup_build,
	.copy = _ccv_cnnp_ngram_lookup_copy,
};

ccv_cnnp_model_t* ccv_cnnp_ngram_lookup(const int head_dim, const int cache_rows, const int datatype, const char* const name)
{
	assert(head_dim >= 32 && head_dim % 32 == 0);
	assert(cache_rows >= 0);
	assert(datatype == CCV_32F || datatype == CCV_16F || datatype == CCV_16BF);
	ccv_cnnp_model_ngram_lookup_t* const model = (ccv_cnnp_model_ngram_lookup_t*)cccalloc(1, sizeof(ccv_cnnp_model_ngram_lookup_t));
	model->super.isa = &ccv_cnnp_ngram_lookup_isa;
	model->super.input_size = 2;
	model->super.outputs = &model->output;
	model->super.output_size = 1;
	model->head_dim = head_dim;
	model->cache_rows = cache_rows;
	model->datatype = datatype;
	ccv_cnnp_model_copy_name(&model->super, name);
	return (ccv_cnnp_model_t*)model;
}

static ccv_cnnp_model_t* _ccv_cnnp_ngram_lookup_copy(const ccv_cnnp_model_t* const super, void* const context)
{
	const ccv_cnnp_model_ngram_lookup_t* const self = (const ccv_cnnp_model_ngram_lookup_t*)super;
	return ccv_cnnp_ngram_lookup(self->head_dim, self->cache_rows, self->datatype, self->super.name);
}
