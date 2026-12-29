#include "ccv_nnc_mfa.hpp"
#include "kernels/GatedDeltaDescriptor.hpp"
#include "kernels/GatedDeltaKernel.hpp"
using namespace ccv::nnc;

void ccv_nnc_mfa_prepare_gated_delta(mfa::context* context, ccv_nnc_mfa_gated_delta_params_t params)
{
  // Do nothing now.
}

void ccv_nnc_mfa_encode_gated_delta(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_gated_delta_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets)
{
  auto encoder = command_batch->startCommand();

  int num_tensors = 0;
  while (tensors[num_tensors] != nullptr) {
    encoder->setBuffer(tensors[num_tensors], tensor_offsets[num_tensors], NS::UInteger(num_tensors));
    num_tensors += 1;
  }
  CCV_NNC_MFA_PRECONDITION(num_tensors == 8);

  GatedDeltaDescriptor descriptor;
  descriptor.batchSize = params.batch_size;
  descriptor.sequenceLength = params.sequence_length;
  descriptor.keyHeadCount = params.key_head_count;
  descriptor.valueHeadCount = params.value_head_count;
  descriptor.keyDim = params.key_dim;
  descriptor.valueDim = params.value_dim;
  descriptor.stateCheckpointCount = params.state_checkpoint_count;
  descriptor.qRowStride = params.q_row_stride;
  descriptor.kRowStride = params.k_row_stride;
  descriptor.vRowStride = params.v_row_stride;
  descriptor.decayRowStride = params.decay_row_stride;
  descriptor.betaRowStride = params.beta_row_stride;
  descriptor.qkL2Norm = params.qk_l2norm != 0;
  descriptor.qScale = params.qk_l2norm ? params.q_scale : 1;
  descriptor.sigmoidGate = params.sigmoid_gate != 0;
  descriptor.gateLowerBound = params.sigmoid_gate ? params.gate_lower_bound : 0;
  descriptor.sigmoidBeta = params.sigmoid_beta != 0;
  descriptor.softplusGate = params.softplus_gate != 0;
  descriptor.reflections = params.reflections ? params.reflections : 1;
  CCV_NNC_MFA_PRECONDITION(params.data_type == MTL::DataTypeFloat || params.data_type == MTL::DataTypeHalf || params.data_type == MTL::DataTypeBFloat);
  CCV_NNC_MFA_PRECONDITION(params.beta_data_type == MTL::DataTypeFloat || params.beta_data_type == MTL::DataTypeHalf || params.beta_data_type == MTL::DataTypeBFloat);
  CCV_NNC_MFA_PRECONDITION(params.state_checkpoint_count < params.sequence_length);
  descriptor.inputMemoryPrecision = params.data_type == MTL::DataTypeHalf ? GEMMOperandPrecision::FP16 : (params.data_type == MTL::DataTypeBFloat ? GEMMOperandPrecision::BF16 : GEMMOperandPrecision::FP32);
  descriptor.betaMemoryPrecision = params.beta_data_type == MTL::DataTypeHalf ? GEMMOperandPrecision::FP16 : (params.beta_data_type == MTL::DataTypeBFloat ? GEMMOperandPrecision::BF16 : GEMMOperandPrecision::FP32);
  CCV_NNC_MFA_PRECONDITION(params.decay_data_type == MTL::DataTypeFloat || params.decay_data_type == MTL::DataTypeHalf || params.decay_data_type == MTL::DataTypeBFloat);
  descriptor.decayMemoryPrecision = params.decay_data_type == MTL::DataTypeHalf ? GEMMOperandPrecision::FP16 : (params.decay_data_type == MTL::DataTypeBFloat ? GEMMOperandPrecision::BF16 : GEMMOperandPrecision::FP32);
  descriptor.logDecay = params.log_decay != 0;
  descriptor.channelDecay = params.channel_decay != 0;
  descriptor.loadM = params.loadM != 0;
  // The blocked kernel stages one update per token. For single-update sequences it
  // is about twice as fast from 256 steps, while shorter runs favor a lighter launch.
  descriptor.blocked = descriptor.reflections == 1 && params.key_dim % 32 == 0 && params.key_dim <= 256 && params.sequence_length >= 256;

  auto pool = NS::AutoreleasePool::alloc()->init();
  auto& shaderCache = context->kernel_cache;
  auto pipelineValue = shaderCache.findKernel<GatedDeltaKernel, GatedDeltaDescriptor, GatedDeltaKernelDescriptor>(descriptor, context->device.get(), context->device_properties);
  pool->drain();
  auto kernel = pipelineValue->kernel;
  auto pipeline = pipelineValue->pipeline;

  encoder->setComputePipelineState(pipeline.get());
  if (params.loadM) {
    encoder->setBytes(&params.sequence_length, sizeof(params.sequence_length), 8);
  }
  encoder->setThreadgroupMemoryLength(kernel->threadgroupMemoryAllocation, 0);
  // The sigmoid or softplus gate's bias and per head scale; the caller binds the decay there without one.
  encoder->setBuffer(tensors[9], tensor_offsets[9], NS::UInteger(9));
  encoder->setBuffer(tensors[10], tensor_offsets[10], NS::UInteger(10));
  encoder->useResource(tensors[9], MTL::ResourceUsageRead);
  encoder->useResource(tensors[10], MTL::ResourceUsageRead);
  int i;
  for (i = 0; i < 6; i++) {
    encoder->useResource(tensors[i], MTL::ResourceUsageRead);
  }
  encoder->useResource(tensors[6], MTL::ResourceUsageWrite);
  if (tensors[5] == tensors[7]) {
    encoder->useResource(tensors[7], MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
  } else {
    encoder->useResource(tensors[7], MTL::ResourceUsageWrite);
  }

  const uint32_t value_dim_threadgroups = (params.value_dim + kernel->columnsPerThreadgroup - 1) / kernel->columnsPerThreadgroup;
  MTL::Size gridSize = MTL::Size(1, value_dim_threadgroups, params.batch_size * params.value_head_count);
  CCV_NNC_MFA_PRECONDITION(gridSize.width > 0);
  encoder->dispatchThreadgroups(gridSize, kernel->threadgroupSize);
  command_batch->finishCommand(encoder);
}
