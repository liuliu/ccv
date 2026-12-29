#include "ccv_nnc_mfa.hpp"
#include "kernels/MoERoutingDescriptor.hpp"
#include "kernels/MoERoutingKernel.hpp"
using namespace ccv::nnc;

void ccv_nnc_mfa_prepare_moe_routing(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_moe_routing_params_t params)
{
	const MoERoutingDescriptor descriptor {
		params.activation_data_type,
		params.routing_data_type,
		params.bias_data_type,
		params.expert_count,
		params.kth,
		params.hidden,
		params.weight_scale,
		params.preselected != 0,
		params.single_input_token != 0,
		params.normalization_epsilon,
		params.sigmoid != 0,
		params.token_count > CCV_NNC_MFA_MOE_ROUTING_FEW_TOKENS ? 0 : params.token_count,
		params.softmax != 0,
		params.logits_stride,
	};
	auto pool = NS::AutoreleasePool::alloc()->init();
	context->kernel_cache.findKernel<MoERoutingKernel, MoERoutingDescriptor, MoERoutingKernelDescriptor>(descriptor, context->device.get(), DeviceProperties());
	pool->drain();
}

void ccv_nnc_mfa_encode_moe_routing(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_moe_routing_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets)
{
	CCV_NNC_MFA_PRECONDITION(params.expert_count > 0 && params.expert_count <= 512);
	CCV_NNC_MFA_PRECONDITION(params.kth > 0 && params.kth <= 32 && params.kth <= params.expert_count);
	CCV_NNC_MFA_PRECONDITION(params.token_count == 1 || (params.token_count > 1 && params.kth <= CCV_NNC_MFA_MOE_ROUTING_MULTI_TOKEN_MAX_K));
	CCV_NNC_MFA_PRECONDITION(params.hidden > 0);
	int num_tensors = 0;
	while (tensors[num_tensors] != nullptr)
		++num_tensors;
	CCV_NNC_MFA_PRECONDITION(num_tensors == 8);
	const bool many_tokens = params.token_count > CCV_NNC_MFA_MOE_ROUTING_FEW_TOKENS;
	const MoERoutingDescriptor descriptor {
		params.activation_data_type,
		params.routing_data_type,
		params.bias_data_type,
		params.expert_count,
		params.kth,
		params.hidden,
		params.weight_scale,
		params.preselected != 0,
		params.single_input_token != 0,
		params.normalization_epsilon,
		params.sigmoid != 0,
		many_tokens ? 0 : params.token_count,
		params.softmax != 0,
		params.logits_stride,
	};
	auto pool = NS::AutoreleasePool::alloc()->init();
	auto pipeline_value = context->kernel_cache.findKernel<MoERoutingKernel, MoERoutingDescriptor, MoERoutingKernelDescriptor>(descriptor, context->device.get(), DeviceProperties());
	pool->drain();
	if (many_tokens)
	{
		CCV_NNC_MFA_PRECONDITION(pipeline_value->pipeline->maxTotalThreadsPerThreadgroup() >= 8 * 32);
		CCV_NNC_MFA_PRECONDITION(pipeline_value->second->maxTotalThreadsPerThreadgroup() >= 512);
		CCV_NNC_MFA_PRECONDITION(pipeline_value->third->maxTotalThreadsPerThreadgroup() >= 256);
		// Each pair's expert and weight go to scratch, then sort by expert, then the gather.
		const uint32_t tokens = params.token_count;
		const uint64_t pair_count = (uint64_t)params.token_count * params.kth;
		auto scratch = context->request_scratch(pair_count * (sizeof(uint32_t) + sizeof(float)));
		auto select = command_batch->startCommand();
		select->setComputePipelineState(pipeline_value->pipeline.get());
		select->setBuffer(tensors[0], tensor_offsets[0], 0);
		select->setBuffer(tensors[1], tensor_offsets[1], 1);
		select->setBuffer(scratch, 0, 2);
		select->setBuffer(scratch, pair_count * sizeof(uint32_t), 3);
		select->setBytes(&tokens, sizeof(tokens), 4);
		select->useResource(tensors[0], MTL::ResourceUsageRead);
		select->useResource(tensors[1], MTL::ResourceUsageRead);
		select->useResource(scratch, MTL::ResourceUsageWrite);
		select->dispatchThreadgroups(MTL::Size((tokens + 7) / 8, 1, 1), MTL::Size(8 * 32, 1, 1));
		command_batch->finishCommand(select);
		auto sort = command_batch->startCommand();
		sort->setComputePipelineState(pipeline_value->second.get());
		sort->setBuffer(scratch, 0, 0);
		sort->setBuffer(scratch, pair_count * sizeof(uint32_t), 1);
		for (int i = 4; i < 8; i++)
		{
			sort->setBuffer(tensors[i], tensor_offsets[i], NS::UInteger(i));
			sort->useResource(tensors[i], MTL::ResourceUsageWrite);
		}
		sort->setBytes(&tokens, sizeof(tokens), 8);
		sort->useResource(scratch, MTL::ResourceUsageRead);
		sort->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(512, 1, 1));
		command_batch->finishCommand(sort);
		auto gather = command_batch->startCommand();
		gather->setComputePipelineState(pipeline_value->third.get());
		gather->setBuffer(tensors[2], tensor_offsets[2], 2);
		gather->setBuffer(tensors[3], tensor_offsets[3], 3);
		gather->setBuffer(tensors[5], tensor_offsets[5], 5);
		gather->useResource(tensors[2], MTL::ResourceUsageRead);
		gather->useResource(tensors[3], MTL::ResourceUsageWrite);
		gather->useResource(tensors[5], MTL::ResourceUsageRead);
		gather->dispatchThreadgroups(MTL::Size((params.hidden + 1023) / 1024, pair_count, 1), MTL::Size(256, 1, 1));
		command_batch->finishCommand(gather);
		return;
	}
	auto encoder = command_batch->startCommand();
	for (int i = 0; i < num_tensors; i++)
		encoder->setBuffer(tensors[i], tensor_offsets[i], NS::UInteger(i));
	encoder->setComputePipelineState(pipeline_value->pipeline.get());
	encoder->setThreadgroupMemoryLength((NS::UInteger(params.expert_count * sizeof(float)) + 15) & ~NS::UInteger(15), 0);
	encoder->useResource(tensors[0], MTL::ResourceUsageRead);
	encoder->useResource(tensors[1], MTL::ResourceUsageRead);
	encoder->useResource(tensors[2], MTL::ResourceUsageRead);
	int i;
	for (i = 3; i < 8; i++)
		encoder->useResource(tensors[i], MTL::ResourceUsageWrite);
	// The few-token kernel needs a SIMD group per token; the threads past those only gather.
	const NS::UInteger threads = std::min<NS::UInteger>(descriptor.executionSIMDGroups() * 32, pipeline_value->pipeline->maxTotalThreadsPerThreadgroup() / 32 * 32);
	CCV_NNC_MFA_PRECONDITION(threads >= params.token_count * 32);
	encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(threads, 1, 1));
	command_batch->finishCommand(encoder);
}
