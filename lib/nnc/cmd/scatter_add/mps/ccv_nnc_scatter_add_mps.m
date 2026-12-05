#include "ccv.h"
#include "ccv_internal.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "nnc/ccv_nnc_internal.h"
#ifdef HAVE_MPS
#include "nnc/mps/ccv_nnc_mps.h"
#endif
#ifdef USE_OPENMP
#include <omp.h>
#endif
#ifdef USE_DISPATCH
#include <dispatch/dispatch.h>
#endif

static int _ccv_nnc_scatter_add_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	assert(input_size >= 2 && input_size <= 4);
	assert(output_size == 1);
	if (outputs[0]->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	// The addend of the output's shape, and its gate logits, one per output row.
	const ccv_nnc_tensor_view_t* const addend = input_size > 2 ? (ccv_nnc_tensor_view_t*)inputs[2] : 0;
	const ccv_nnc_tensor_view_t* const gate = input_size > 3 ? (ccv_nnc_tensor_view_t*)inputs[3] : 0;
	const ccv_nnc_tensor_view_t* const a = (ccv_nnc_tensor_view_t*)inputs[0];
	const int a_nd = ccv_nnc_tensor_nd(a->info.dim);
	assert(a_nd <= 2);
	const ccv_nnc_tensor_view_t* const indices = (ccv_nnc_tensor_view_t*)inputs[1];
	assert(ccv_nnc_tensor_nd(indices->info.dim) == 1);
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	const int b_nd = ccv_nnc_tensor_nd(b->info.dim);
	assert(b_nd <= 2);
	const int a_cols = a_nd < 2 ? 1 : a->info.dim[1];
	const int a_rows = a->info.dim[0];
	const int b_cols = b_nd < 2 ? 1 : b->info.dim[1];
	const int b_rows = b->info.dim[0];
	assert(a_rows == indices->info.dim[0]);
	assert(indices->info.datatype == CCV_32S);
	assert(a_cols == b_cols);
	assert(a->info.datatype == b->info.datatype);
	const int count_per_output = cmd.info.scatter_add.count_per_output;
	if (count_per_output < 0 || (count_per_output > 0 && (int64_t)b_rows * count_per_output != a_rows))
		return CCV_NNC_EXEC_INVALID;
	if (gate && !addend)
		return CCV_NNC_EXEC_INVALID;
	if (addend && (addend->info.datatype != b->info.datatype || ccv_nnc_tensor_nd(addend->info.dim) != b_nd ||
		addend->info.dim[0] != b_rows || (b_nd == 2 && addend->info.dim[1] != b_cols)))
		return CCV_NNC_EXEC_INVALID;
	// The gate logits may be a column of a wider tensor.
	const int gate_nd = gate ? ccv_nnc_tensor_nd(gate->info.dim) : 0;
	if (gate && (gate->info.datatype != b->info.datatype || ccv_nnc_tensor_count(gate->info) != b_rows ||
		(!CCV_IS_TENSOR_CONTIGUOUS(gate) && (gate_nd > 2 || (gate_nd == 2 && gate->info.dim[1] != 1)))))
		return CCV_NNC_EXEC_INVALID;
	const int gate_row_stride = !gate || CCV_IS_TENSOR_CONTIGUOUS(gate) ? 1 : gate->stride[0];
	@autoreleasepool {
		ccv_nnc_mfa_context_t* const context = ccv_nnc_default_mfa_context();
		const int mfa_shape = a_rows > 0 && b_rows > 0 && a_nd == 2 && b_nd == 2 && a_cols % 4 == 0 &&
			(b_rows == 1 || count_per_output > 0);
		const int mfa_data_type = a->info.datatype == CCV_16F ? 16 :
			(a->info.datatype == CCV_32F ? 3 : 0);
		const size_t mfa_align = a->info.datatype == CCV_16F ? 8 : 16;
		if (mfa_shape && mfa_data_type && CCV_IS_TENSOR_CONTIGUOUS(a) &&
			CCV_IS_TENSOR_CONTIGUOUS(indices) && CCV_IS_TENSOR_CONTIGUOUS(b) && (!addend || CCV_IS_TENSOR_CONTIGUOUS(addend)) &&
			(size_t)mpgetoffset(inputs[0]) % mfa_align == 0 && (size_t)mpgetoffset(outputs[0]) % mfa_align == 0 &&
			(!addend || (size_t)mpgetoffset((ccv_nnc_tensor_t*)addend) % mfa_align == 0) &&
			ccv_nnc_mfa_context_supported(context) && !(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA))
		{
			const ccv_nnc_mfa_scatter_add_params_t params = {
				.data_type = (uint64_t)mfa_data_type,
				.input_rows = (uint32_t)a_rows,
				.output_rows = (uint32_t)b_rows,
				.columns = (uint32_t)a_cols,
				.count_per_output = (uint32_t)count_per_output,
				.addend = addend ? 1 : 0,
				.gated = gate ? 1 : 0,
				.gate_stride = (uint32_t)gate_row_stride,
			};
			ccv_nnc_mfa_prepare_scatter_add(context, params);
			mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
			mtl_buffer_t* tensors[5] = {
				mpgetbuffer(inputs[0]), mpgetbuffer(inputs[1]), mpgetbuffer(outputs[0]),
				addend ? mpgetbuffer((ccv_nnc_tensor_t*)addend) : NULL, gate ? mpgetbuffer((ccv_nnc_tensor_t*)gate) : NULL,
			};
			size_t tensor_offsets[5] = {
				(size_t)mpgetoffset(inputs[0]), (size_t)mpgetoffset(inputs[1]), (size_t)mpgetoffset(outputs[0]),
				addend ? (size_t)mpgetoffset((ccv_nnc_tensor_t*)addend) : 0, gate ? (size_t)mpgetoffset((ccv_nnc_tensor_t*)gate) : 0,
			};
			ccv_nnc_mfa_encode_scatter_add(context, params, command_batch, tensors, tensor_offsets);
			ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
			return CCV_NNC_EXEC_SUCCESS;
		}
		MPSCommandBuffer* command_buffer = ccv_nnc_stream_context_start_mps_command_buffer(stream_context);
		ccv_nnc_mps_graph_key_t key = ccv_nnc_mps_graph_key_new(cmd, 0, hint, flags, inputs, input_size, outputs, output_size);
		int idx[4];
		// Keep a singleton column so 1-D strided views preserve their row stride in MPSGraph.
		const int addend_1d_strided = addend && b_nd == 1 && !CCV_IS_TENSOR_CONTIGUOUS(addend);
		int addend_dim[CCV_NNC_MAX_DIM_ALLOC] = {0};
		int addend_stride[CCV_NNC_MAX_DIM_ALLOC] = {0};
		if (addend_1d_strided)
		{
			addend_dim[0] = b_rows;
			addend_dim[1] = 1;
			addend_stride[0] = addend->stride[0];
			addend_stride[1] = 1;
		}
		const int* addend_dim_r = addend_1d_strided ? addend_dim : (addend ? addend->info.dim : 0);
		const int* addend_stride_r = addend_1d_strided ? addend_stride : (addend ? addend->stride : 0);
		int gate_dim[CCV_NNC_MAX_DIM_ALLOC] = {0};
		int gate_stride[CCV_NNC_MAX_DIM_ALLOC] = {0};
		gate_dim[0] = b_rows;
		gate_dim[1] = 1;
		gate_stride[0] = gate_row_stride;
		gate_stride[1] = 1;
		int* gate_dim_r = gate_dim;
		int* gate_stride_r = gate_stride;
		int indices_dim[CCV_NNC_MAX_DIM_ALLOC] = {0};
		int indices_stride[CCV_NNC_MAX_DIM_ALLOC] = {0};
		if (a_nd == 2)
		{
			indices_dim[0] = indices->info.dim[0];
			indices_dim[1] = 1;
			indices_stride[0] = CCV_IS_TENSOR_VIEW(indices) ? indices->stride[0] : 1;
			indices_stride[1] = indices_stride[0];
		} else {
			indices_dim[0] = indices->info.dim[0];
			indices_stride[0] = CCV_IS_TENSOR_VIEW(indices) ? indices->stride[0] : 1;
		}
		int* indices_dim_r = indices_dim;
		int* indices_stride_r = indices_stride;
		MPSGraphExecutable* executable = ccv_nnc_mps_graph_executable_cache(key, idx, ^void (MPSGraph* graph, NSMutableArray<MPSGraphTensor*>* inputTensors, NSMutableArray<MPSGraphShapedType*>* inputShapedTypes, NSMutableArray<MPSGraphTensor*>* resultTensors) {
			MPSGraphTensor* mps_input_a;
			MPSGraphTensor* mps_a = ccv_nnc_mps_graph_tensor_input(graph, a, a->info.dim, a->stride, &mps_input_a);
			[inputTensors addObject:mps_input_a];
			MPSGraphShapedType* mps_a_shape = ccv_nnc_mps_graph_tensor_input_shape(a, a->info.dim, a->stride);
			[inputShapedTypes addObject:mps_a_shape];
			MPSGraphTensor* mps_input_indices;
			MPSGraphTensor* mps_indices = ccv_nnc_mps_graph_tensor_input(graph, indices, indices_dim_r, indices_stride_r, &mps_input_indices);
			[inputTensors addObject:mps_input_indices];
			MPSGraphShapedType* mps_indices_shape = ccv_nnc_mps_graph_tensor_input_shape(indices, indices_dim_r, indices_stride_r);
			[inputShapedTypes addObject:mps_indices_shape];
			if (a_nd == 2) // Only need to broadcast when we have 2-d vector.
				mps_indices = [graph broadcastTensor:mps_indices toShape:@[@(a_rows), @(a_cols)] name:nil];
			MPSGraphTensor* mps_b = [graph scatterAlongAxis:0 withUpdatesTensor:mps_a indicesTensor:mps_indices shape:(a_nd == 2 ? @[@(b_rows), @(b_cols)] : @[@(b_rows)]) mode:MPSGraphScatterModeAdd name:nil];
			if (addend)
			{
				MPSGraphTensor* mps_input_addend;
				MPSGraphTensor* mps_addend = ccv_nnc_mps_graph_tensor_input(graph, addend, addend_dim_r, addend_stride_r, &mps_input_addend);
				[inputTensors addObject:mps_input_addend];
				[inputShapedTypes addObject:ccv_nnc_mps_graph_tensor_input_shape(addend, addend_dim_r, addend_stride_r)];
				if (addend_1d_strided)
					mps_addend = [graph reshapeTensor:mps_addend withShape:@[@(b_rows)] name:nil];
				if (gate)
				{
					MPSGraphTensor* mps_input_gate;
					MPSGraphTensor* mps_gate = ccv_nnc_mps_graph_tensor_input(graph, gate, gate_dim_r, gate_stride_r, &mps_input_gate);
					[inputTensors addObject:mps_input_gate];
					[inputShapedTypes addObject:ccv_nnc_mps_graph_tensor_input_shape(gate, gate_dim_r, gate_stride_r)];
					if (b_nd == 1)
						mps_gate = [graph reshapeTensor:mps_gate withShape:@[@(b_rows)] name:nil];
					mps_addend = [graph multiplicationWithPrimaryTensor:mps_addend secondaryTensor:[graph sigmoidWithTensor:mps_gate name:nil] name:nil];
				}
				mps_b = [graph additionWithPrimaryTensor:mps_b secondaryTensor:mps_addend name:nil];
			}
			[resultTensors addObject:mps_b];
		});
		MPSGraphTensorData* data_a = ccv_nnc_mps_graph_tensor_data(a, a->info.dim, a->stride);
		MPSGraphTensorData* data_indices = ccv_nnc_mps_graph_tensor_data(indices, indices_dim, indices_stride);
		MPSGraphTensorData* data_addend = addend ? ccv_nnc_mps_graph_tensor_data(addend, addend_dim_r, addend_stride_r) : nil;
		MPSGraphTensorData* data_gate = gate ? ccv_nnc_mps_graph_tensor_data(gate, gate_dim, gate_stride) : nil;
		MPSGraphTensorData* data[] = {data_a, data_indices, data_addend, data_gate};
		NSArray<MPSGraphTensorData*>* feeds = gate ? @[data[idx[0]], data[idx[1]], data[idx[2]], data[idx[3]]] :
			(addend ? @[data[idx[0]], data[idx[1]], data[idx[2]]] : @[data[idx[0]], data[idx[1]]]);
		const int alias_addend = addend && mpgetbuffer((ccv_nnc_tensor_t*)addend) == mpgetbuffer((ccv_nnc_tensor_t*)b);
		ccv_nnc_mps_graph_executable_result(executable, command_buffer, feeds, &b, (int*[]){ b->info.dim }, (int*[]){ b->stride }, 1, alias_addend);
		ccv_nnc_stream_context_finish_mps_command_buffer(stream_context, command_buffer);
	}
	return CCV_NNC_EXEC_SUCCESS;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_MPS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_32S | CCV_16F;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_scatter_add_forw;
}
