#include "ccv_nnc_mfa.hpp"
#include "kernels/NGramHashDescriptor.hpp"
#include "kernels/NGramHashKernel.hpp"
using namespace ccv::nnc;

void ccv_nnc_mfa_encode_ngram_hash(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_ngram_hash_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets)
{
  CCV_NNC_MFA_PRECONDITION(tensors[0] && tensors[1] && tensors[2] && tensors[3] && tensors[4] && tensors[5]);
  CCV_NNC_MFA_PRECONDITION((params.vocabulary > 0) == (tensors[6] != nullptr));
  CCV_NNC_MFA_PRECONDITION((params.has_context_out != 0) == (tensors[7] != nullptr));
  CCV_NNC_MFA_PRECONDITION(params.ngram >= 2 && params.heads_per_ngram > 0 && params.layers > 0);
  CCV_NNC_MFA_PRECONDITION(params.state_checkpoint_count <= params.token_count);
  const uint64_t heads = (uint64_t)(params.ngram - 1) * params.heads_per_ngram;
  const uint64_t row_count = (uint64_t)params.layers * params.token_count * heads;
  // The first threads also write the next context, so a chunk without tokens still takes them.
  const uint64_t context_length = params.has_context_out ? params.ngram - 1 + params.state_checkpoint_count : 0;
  const uint64_t count = std::max(row_count, context_length);
  CCV_NNC_MFA_PRECONDITION(count <= UINT32_MAX);
  if (count == 0)
    return;
  NGramHashDescriptor descriptor;
  descriptor.ngram = params.ngram;
  descriptor.headsPerNGram = params.heads_per_ngram;
  descriptor.endOfSequence = params.eos < 0 ? -1 : params.eos;
  descriptor.layers = params.layers;
  descriptor.stateCheckpointCount = params.has_context_out ? params.state_checkpoint_count : 0;
  descriptor.vocabulary = params.vocabulary;
  descriptor.hasContextOut = params.has_context_out != 0;

  auto pool = NS::AutoreleasePool::alloc()->init();
  auto pipelineValue = context->kernel_cache.findKernel<NGramHashKernel, NGramHashDescriptor, NGramHashKernelDescriptor>(descriptor, context->device.get(), DeviceProperties());
  pool->drain();
  auto kernel = pipelineValue->kernel;

  auto encoder = command_batch->startCommand();
  encoder->setComputePipelineState(pipelineValue->pipeline.get());
  for (int i = 0; i < 6; i++)
    encoder->setBuffer(tensors[i], tensor_offsets[i], NS::UInteger(i));
  // The token count is read at run time, so one pipeline serves every chunk.
  encoder->setBytes(&params.token_count, sizeof(params.token_count), NS::UInteger(6));
  for (int i = 0; i < 5; i++)
    encoder->useResource(tensors[i], MTL::ResourceUsageRead);
  encoder->useResource(tensors[5], MTL::ResourceUsageWrite);
  if (tensors[6]) {
    encoder->setBuffer(tensors[6], tensor_offsets[6], NS::UInteger(7));
    encoder->useResource(tensors[6], MTL::ResourceUsageRead);
  }
  if (tensors[7]) {
    encoder->setBuffer(tensors[7], tensor_offsets[7], NS::UInteger(8));
    encoder->useResource(tensors[7], MTL::ResourceUsageWrite);
  }
  const MTL::Size gridSize = MTL::Size((count + kernel->threadgroupSize.width - 1) / kernel->threadgroupSize.width, 1, 1);
  encoder->dispatchThreadgroups(gridSize, kernel->threadgroupSize);
  command_batch->finishCommand(encoder);
}
