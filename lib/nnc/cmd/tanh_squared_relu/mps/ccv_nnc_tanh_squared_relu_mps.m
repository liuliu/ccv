#include <ccv.h>
#include <ccv_internal.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
#include <nnc/mps/ccv_nnc_mps.h>

static int _ccv_nnc_tanh_squared_relu_exec(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	const int backward = cmd.cmd == CCV_NNC_TANH_SQUARED_RELU_BACKWARD;
	assert(input_size == (backward ? 3 : 1));
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[backward ? 2 : 0];
	const ccv_nnc_tensor_view_t* const g = backward ? (const ccv_nnc_tensor_view_t*)inputs[0] : 0;
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	const size_t count = ccv_nnc_tensor_count(a->info);
	if (count != ccv_nnc_tensor_count(b->info) || (g && count != ccv_nnc_tensor_count(g->info)))
		return CCV_NNC_EXEC_INVALID;
	if (count == 0)
		return CCV_NNC_EXEC_SUCCESS;
	const float soft_cap = cmd.info.tanh_squared_relu.soft_cap > 0 ? cmd.info.tanh_squared_relu.soft_cap : 1;
	@autoreleasepool {
		ccv_nnc_mfa_context_t* const context = ccv_nnc_default_mfa_context();
		if (CCV_IS_TENSOR_CONTIGUOUS(a) && CCV_IS_TENSOR_CONTIGUOUS(b) && a->info.datatype == b->info.datatype &&
			(!backward || (g && CCV_IS_TENSOR_CONTIGUOUS(g) && g->info.datatype == b->info.datatype)) &&
			count <= UINT32_MAX && ccv_nnc_mfa_context_supported(context) && !(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA))
		{
			const ccv_nnc_mfa_tanh_squared_relu_params_t params = {
				.gradient = backward,
				.soft_cap = soft_cap,
				.data_type = b->info.datatype == CCV_32F ? 3 : 16,
				.length = (uint32_t)count,
				.loadM = !!(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M),
			};
			ccv_nnc_mfa_prepare_tanh_squared_relu(context, params);
			mtl_buffer_t* tensors[4] = { mpgetbuffer(inputs[0]), 0, 0, 0 };
			size_t offsets[3] = { inputs[0]->dataof };
			if (backward)
			{
				tensors[1] = mpgetbuffer(inputs[2]);
				offsets[1] = a->dataof;
			}
			tensors[backward ? 2 : 1] = mpgetbuffer(outputs[0]);
			offsets[backward ? 2 : 1] = b->dataof;
			mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
			ccv_nnc_mfa_encode_tanh_squared_relu(context, params, command_batch, tensors, offsets);
			ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
			return CCV_NNC_EXEC_SUCCESS;
		}
		// MPSGraph can fold the half cast into the square. Store the rounded FP16 result first.
		const int separate_square = !backward && b->info.datatype == CCV_16F;
		MPSCommandBuffer* command_buffer = ccv_nnc_stream_context_start_mps_command_buffer(stream_context);
		ccv_nnc_mps_graph_key_t key = ccv_nnc_mps_graph_key_new(cmd, 0, hint, flags, inputs, input_size, outputs, output_size);
		int indices[2];
		MPSGraphExecutable* executable = ccv_nnc_mps_graph_executable_cache(key, indices, ^void (MPSGraph* graph, NSMutableArray<MPSGraphTensor*>* inputTensors, NSMutableArray<MPSGraphShapedType*>* inputShapedTypes, NSMutableArray<MPSGraphTensor*>* resultTensors) {
			MPSGraphTensor* input;
			MPSGraphTensor* x = ccv_nnc_mps_graph_tensor_input(graph, a, a->info.dim, a->stride, &input);
			[inputTensors addObject:input];
			[inputShapedTypes addObject:ccv_nnc_mps_graph_tensor_input_shape(a, a->info.dim, a->stride)];
			if (a->info.datatype != CCV_32F)
				x = [graph castTensor:x toType:MPSDataTypeFloat32 name:nil];
			MPSGraphTensor* const cap = [graph constantWithScalar:soft_cap dataType:MPSDataTypeFloat32];
			MPSGraphTensor* result;
			if (backward)
			{
				MPSGraphTensor* const z = [graph squareRootWithTensor:x name:nil];
				MPSGraphTensor* const y = [graph divisionWithPrimaryTensor:z secondaryTensor:cap name:nil];
				MPSGraphTensor* const slope = [graph subtractionWithPrimaryTensor:[graph constantWithScalar:1 dataType:MPSDataTypeFloat32] secondaryTensor:[graph squareWithTensor:y name:nil] name:nil];
				result = [graph multiplicationWithPrimaryTensor:[graph additionWithPrimaryTensor:z secondaryTensor:z name:nil] secondaryTensor:slope name:nil];
				if (g)
				{
					MPSGraphTensor* grad = ccv_nnc_mps_graph_tensor_input(graph, g, g->info.dim, g->stride, &input);
					[inputTensors addObject:input];
					[inputShapedTypes addObject:ccv_nnc_mps_graph_tensor_input_shape(g, g->info.dim, g->stride)];
					if (g->info.datatype != CCV_32F)
						grad = [graph castTensor:grad toType:MPSDataTypeFloat32 name:nil];
					result = [graph multiplicationWithPrimaryTensor:grad secondaryTensor:result name:nil];
				}
			} else {
				MPSGraphTensor* const scaled = [graph divisionWithPrimaryTensor:x secondaryTensor:cap name:nil];
				MPSGraphTensor* const y = [graph multiplicationWithPrimaryTensor:[graph tanhWithTensor:scaled name:nil] secondaryTensor:cap name:nil];
				result = [graph reLUWithTensor:y name:nil];
				if (!separate_square)
					result = [graph squareWithTensor:result name:nil];
			}
			if (b->info.datatype != CCV_32F)
				result = [graph castTensor:result toType:ccv_nnc_mps_datatype(b->info.datatype) name:nil];
			[resultTensors addObject:result];
		});
		MPSGraphTensorData* data[] = {
			ccv_nnc_mps_graph_tensor_data(a, a->info.dim, a->stride),
			g ? ccv_nnc_mps_graph_tensor_data(g, g->info.dim, g->stride) : nil,
		};
		ccv_nnc_mps_graph_executable_result(executable, command_buffer, g ? @[data[indices[0]], data[indices[1]]] : @[data[0]], &b, (int*[]){ b->info.dim }, (int*[]){ b->stride }, 1, 0);
		ccv_nnc_stream_context_finish_mps_command_buffer(stream_context, command_buffer);
		if (separate_square)
			return ccv_nnc_cmd_exec(CMD_MUL_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(outputs[0], outputs[0]), outputs, 1, stream_context);
	}
	return CCV_NNC_EXEC_SUCCESS;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_TANH_SQUARED_RELU_FORWARD, CCV_NNC_BACKEND_MPS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_tanh_squared_relu_exec;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_TANH_SQUARED_RELU_BACKWARD, CCV_NNC_BACKEND_MPS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_tanh_squared_relu_exec;
}
