#include "ccv_nnc_mfa.hpp"
#include "kernels/HyperConnectionDescriptor.hpp"
#include "kernels/HyperConnectionKernel.hpp"
using namespace ccv::nnc;

void ccv_nnc_mfa_prepare_hyper_connection(ccv_nnc_mfa_context_t*, ccv_nnc_mfa_hyper_connection_params_t)
{
}

static void _ccv_nnc_mfa_encode_hyper_connection_mix_stage(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_hyper_connection_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets)
{
	auto encoder = command_batch->startCommand();
	int num_tensors = 0;
	while (tensors[num_tensors] != nullptr)
	{
		encoder->setBuffer(tensors[num_tensors], tensor_offsets[num_tensors], NS::UInteger(num_tensors));
		encoder->useResource(tensors[num_tensors], MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
		num_tensors++;
	}
	const uint32_t mix_dim = 2 * params.count + params.count * params.count;
	int stage_tensors = 0;
	uint32_t threads = 0;
	MTL::Size grid;
	switch (params.operation)
	{
		case 3:
			stage_tensors = 7;
			threads = CCV_NNC_MFA_HYPER_CONNECTION_MIX_THREADS;
			grid = MTL::Size((mix_dim + 1) / 2 * params.dot_splits + params.collapse_splits, params.row_count, 1);
			break;
		case 4:
			stage_tensors = 7;
			threads = 32;
			grid = MTL::Size(params.row_count, 1, 1);
			break;
		case 5:
			// The split's threadgroup, then the normalization's.
			stage_tensors = 11;
			threads = CCV_NNC_MFA_HYPER_CONNECTION_MIX_THREADS;
			grid = MTL::Size(1 + params.collapse_splits, params.row_count, 1);
			break;
		case 9:
			stage_tensors = 4;
			threads = CCV_NNC_MFA_HYPER_CONNECTION_MIX_THREADS;
			grid = MTL::Size((mix_dim + 1) / 2 * params.dot_splits, params.row_count, 1);
			break;
		case 10:
			// The split's threadgroup, then a threadgroup per MIX_THREADS hidden columns.
			stage_tensors = 10;
			threads = CCV_NNC_MFA_HYPER_CONNECTION_MIX_THREADS;
			grid = MTL::Size(1 + params.dot_splits, params.row_count, 1);
			break;
		case 6:
		case 7:
		case 8:
		case 11:
			// A row per threadgroup, reduced over all of its SIMD groups.
			stage_tensors = params.operation == 11 ? 4 : params.operation == 6 ? 5 : params.operation == 7 ? 10 : 2;
			threads = CCV_NNC_MFA_HYPER_CONNECTION_ROW_THREADS;
			grid = MTL::Size(params.row_count, 1, 1);
			break;
		default:
			CCV_NNC_MFA_PRECONDITION(false);
			break;
	}
	CCV_NNC_MFA_PRECONDITION(num_tensors == stage_tensors);
	HyperConnectionDescriptor descriptor {
		params.count, params.hidden, params.sinkhorn_iterations,
		params.epsilon, params.operation, params.operation == 11 && params.block_fp16
	};
	descriptor.normEpsilon = params.norm_epsilon;
	descriptor.dotSplits = params.dot_splits;
	descriptor.collapseSplits = params.collapse_splits;
	auto pool = NS::AutoreleasePool::alloc()->init();
	auto pipelineValue = context->kernel_cache.findKernel<HyperConnectionKernel, HyperConnectionDescriptor, HyperConnectionKernelDescriptor>(descriptor, context->device.get(), DeviceProperties());
	pool->drain();
	encoder->setComputePipelineState(pipelineValue->pipeline.get());
	// The kernels size their reductions for exactly this many threads.
	CCV_NNC_MFA_PRECONDITION(threads <= pipelineValue->pipeline->maxTotalThreadsPerThreadgroup());
	encoder->dispatchThreadgroups(grid, MTL::Size(threads, 1, 1));
	command_batch->finishCommand(encoder);
}

void ccv_nnc_mfa_encode_hyper_connection(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_hyper_connection_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets)
{
	if (params.operation >= 3)
	{
		_ccv_nnc_mfa_encode_hyper_connection_mix_stage(context, params, command_batch, tensors, tensor_offsets);
		return;
	}
	auto encoder = command_batch->startCommand();
	int num_tensors = 0;
	while (tensors[num_tensors] != nullptr)
	{
		encoder->setBuffer(tensors[num_tensors], tensor_offsets[num_tensors], NS::UInteger(num_tensors));
		num_tensors++;
	}
	CCV_NNC_MFA_PRECONDITION(num_tensors == 8);
	HyperConnectionDescriptor descriptor {
		params.count, params.hidden, params.sinkhorn_iterations,
		params.epsilon, params.operation, params.block_fp16 != 0
	};
	descriptor.expandAddend = params.expand_addend != 0;
	descriptor.sharedDiagonal = params.shared_diagonal != 0;
	auto pool = NS::AutoreleasePool::alloc()->init();
	auto pipelineValue = context->kernel_cache.findKernel<HyperConnectionKernel, HyperConnectionDescriptor, HyperConnectionKernelDescriptor>(descriptor, context->device.get(), DeviceProperties());
	pool->drain();
	encoder->setComputePipelineState(pipelineValue->pipeline.get());
	encoder->useResource(tensors[0], MTL::ResourceUsageRead);
	encoder->useResource(tensors[1], MTL::ResourceUsageRead);
	encoder->useResource(tensors[2], MTL::ResourceUsageRead);
	if (params.operation == 2)
	{
		encoder->useResource(tensors[3], MTL::ResourceUsageRead);
		encoder->useResource(tensors[4], MTL::ResourceUsageWrite);
		if (params.expand_addend)
			encoder->useResource(tensors[5], MTL::ResourceUsageRead);
	} else {
		if (params.operation == 0)
			encoder->useResource(tensors[4], MTL::ResourceUsageWrite);
		encoder->useResource(tensors[5], MTL::ResourceUsageWrite);
		encoder->useResource(tensors[6], MTL::ResourceUsageWrite);
	}
	if (params.operation == 1)
	{
		encoder->useResource(tensors[3], MTL::ResourceUsageRead);
		encoder->useResource(tensors[7], MTL::ResourceUsageWrite);
	}
	uint32_t threads = params.operation == 0 ? 32 : 256;
	if (params.row_count == 1 && params.operation == 1)
		threads = (uint32_t)pipelineValue->pipeline->maxTotalThreadsPerThreadgroup();
	// Expansion has one independent thread per output element, for any number of rows.
	const uint32_t groups = params.operation == 2 ? (params.count * params.hidden + threads - 1) / threads : 1;
	encoder->dispatchThreadgroups(MTL::Size(params.row_count, groups, 1), MTL::Size(threads, 1, 1));
	command_batch->finishCommand(encoder);
}
