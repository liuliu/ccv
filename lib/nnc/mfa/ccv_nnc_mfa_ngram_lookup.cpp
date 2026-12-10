#include "ccv_nnc_mfa.hpp"
#include "kernels/NGramLookupDescriptor.hpp"
#include "kernels/NGramLookupKernel.hpp"
using namespace ccv::nnc;

void ccv_nnc_mfa_encode_ngram_lookup(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_ngram_lookup_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets)
{
  CCV_NNC_MFA_PRECONDITION(tensors[0] && tensors[2]);
  CCV_NNC_MFA_PRECONDITION((params.staged != 0) == (tensors[1] == nullptr));
  CCV_NNC_MFA_PRECONDITION(params.head_dim >= 32 && (params.head_dim % 32) == 0);
  NGramLookupDescriptor descriptor;
  switch (params.data_type) {
    case MTL::DataTypeFloat:
      descriptor.outputFormat = NGramLookupOutputFormat::FP32;
      break;
    case MTL::DataTypeHalf:
      descriptor.outputFormat = NGramLookupOutputFormat::FP16;
      break;
    case MTL::DataTypeBFloat:
      descriptor.outputFormat = NGramLookupOutputFormat::BF16;
      break;
    default:
      CCV_NNC_MFA_PRECONDITION(false);
      break;
  }
  descriptor.mode = params.staged ? NGramLookupMode::Staged : NGramLookupMode::Indexed;
  descriptor.headDim = params.head_dim;
  descriptor.totalRows = params.staged ? 0 : params.total_rows;
  // Each thread decodes 4 values; the output is indexed in 32 bits.
  const uint64_t count = (uint64_t)params.row_count * (params.head_dim / 4);
  CCV_NNC_MFA_PRECONDITION((uint64_t)params.row_count * params.head_dim <= UINT32_MAX);
  if (count == 0)
    return;

  auto pool = NS::AutoreleasePool::alloc()->init();
  auto pipelineValue = context->kernel_cache.findKernel<NGramLookupKernel, NGramLookupDescriptor, NGramLookupKernelDescriptor>(descriptor, context->device.get(), DeviceProperties());
  pool->drain();
  auto kernel = pipelineValue->kernel;

  auto encoder = command_batch->startCommand();
  encoder->setComputePipelineState(pipelineValue->pipeline.get());
  encoder->setBuffer(tensors[0], tensor_offsets[0], NS::UInteger(0));
  encoder->useResource(tensors[0], MTL::ResourceUsageRead);
  if (tensors[1]) {
    encoder->setBuffer(tensors[1], tensor_offsets[1], NS::UInteger(1));
    encoder->useResource(tensors[1], MTL::ResourceUsageRead);
  }
  encoder->setBuffer(tensors[2], tensor_offsets[2], NS::UInteger(2));
  encoder->useResource(tensors[2], MTL::ResourceUsageWrite);
  // The row count is read at run time, so one pipeline serves every chunk.
  encoder->setBytes(&params.row_count, sizeof(params.row_count), NS::UInteger(3));
  const MTL::Size gridSize = MTL::Size((count + kernel->threadgroupSize.width - 1) / kernel->threadgroupSize.width, 1, 1);
  encoder->dispatchThreadgroups(gridSize, kernel->threadgroupSize);
  command_batch->finishCommand(encoder);
}

void ccv_nnc_mfa_encode_ngram_lookup_check(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_ngram_lookup_check_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets)
{
  CCV_NNC_MFA_PRECONDITION(tensors[0] && tensors[1] && tensors[2]);
  CCV_NNC_MFA_PRECONDITION(params.generation > 0);
  NGramLookupDescriptor descriptor;
  descriptor.outputFormat = NGramLookupOutputFormat::FP32;
  descriptor.mode = NGramLookupMode::Check;
  descriptor.headDim = 0;
  descriptor.totalRows = 0;

  auto pool = NS::AutoreleasePool::alloc()->init();
  auto pipelineValue = context->kernel_cache.findKernel<NGramLookupKernel, NGramLookupDescriptor, NGramLookupKernelDescriptor>(descriptor, context->device.get(), DeviceProperties());
  pool->drain();
  auto kernel = pipelineValue->kernel;

  auto encoder = command_batch->startCommand();
  encoder->setComputePipelineState(pipelineValue->pipeline.get());
  encoder->setBuffer(tensors[0], tensor_offsets[0], NS::UInteger(0));
  encoder->setBuffer(tensors[1], tensor_offsets[1], NS::UInteger(1));
  encoder->setBuffer(tensors[2], tensor_offsets[2], NS::UInteger(2));
  // The row count and the generation change with every call, so one pipeline serves them all.
  encoder->setBytes(&params.row_count, sizeof(params.row_count), NS::UInteger(3));
  encoder->setBytes(&params.generation, sizeof(params.generation), NS::UInteger(4));
  encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), kernel->threadgroupSize);
  encoder->memoryBarrier(MTL::BarrierScopeBuffers);
  command_batch->finishCommand(encoder);
}
