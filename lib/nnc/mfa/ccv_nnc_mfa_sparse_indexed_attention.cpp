#include "ccv_nnc_mfa.hpp"
#include "kernels/NASparseIndexedAttentionDescriptor.hpp"
#include "kernels/NASparseIndexedAttentionKernel.hpp"
#include "kernels/NASparseIndexedAttentionKernelDescriptor.hpp"
#include "kernels/SparseIndexedAttentionDescriptor.hpp"
#include "kernels/SparseIndexedAttentionKernel.hpp"
#include "kernels/SparseIndexedAttentionKernelDescriptor.hpp"
#include "kernels/SparseIndexedAttentionR1Descriptor.hpp"
#include "kernels/SparseIndexedAttentionR1Kernel.hpp"
using namespace ccv::nnc;

// Two-pass prefill keeps a probability column for every visible dense row and
// virtual sparse row, for every head of a chunk of tokens.
// The per-head probability stride. It is a multiple of 8 so the values pass can copy each
// head's probabilities as 16-byte vectors; only the first columns of a token are valid.
static uint64_t two_pass_columns(const ccv_nnc_mfa_sparse_indexed_attention_params_t& params)
{
  const uint32_t block_size = std::max(params.block_size, 1u);
  const uint32_t dense_columns = !params.is_causal ? params.dense_rows :
    block_size > 1 ? std::min(params.dense_rows, block_size - 1) :
    params.sliding_window > 0 ? std::min(params.dense_rows, params.sliding_window) : params.dense_rows;
  return (uint64_t(dense_columns) + uint64_t(params.K) * block_size + 7) / 8 * 8;
}

// Every head's probabilities and normalizer, then the token's valid column count.
static uint64_t two_pass_token_bytes(const ccv_nnc_mfa_sparse_indexed_attention_params_t& params)
{
  return uint64_t(params.H) * (two_pass_columns(params) + 1) * sizeof(float) + sizeof(uint32_t);
}

// Every chunk serializes its probabilities pass before its values pass, so fewer, larger
// chunks keep the GPU busier: the scratch budget scales with the device's working set.
static uint64_t two_pass_scratch_bytes(mfa::context* context)
{
  const uint64_t budget = context->device->recommendedMaxWorkingSetSize() / NASparseIndexedAttentionKernel::twoPassScratchWorkingSetFraction;
  return std::min(std::max(budget, NASparseIndexedAttentionKernel::twoPassMinimumScratchBytes), NASparseIndexedAttentionKernel::twoPassMaximumScratchBytes);
}

// The budget's tokens, rounded to the nearest whole step of tokens per core, and at
// least one step.
static uint32_t two_pass_chunk_tokens(mfa::context* context, const ccv_nnc_mfa_sparse_indexed_attention_params_t& params)
{
  const uint64_t tokens = two_pass_scratch_bytes(context) / two_pass_token_bytes(params);
  const uint64_t step = uint64_t(context->device_properties.coreCount) * NASparseIndexedAttentionKernel::twoPassChunkTokensPerCore;
  return (uint32_t)std::min<uint64_t>(params.T, std::max<uint64_t>((tokens + step / 2) / step, 1) * step);
}

// Matches two_pass_chunk in the two-pass kernels.
struct two_pass_chunk {
  uint32_t token_base;
  uint32_t tokens;
  uint32_t columns;
};

void ccv_nnc_mfa_prepare_sparse_indexed_attention(mfa::context*, ccv_nnc_mfa_sparse_indexed_attention_params_t)
{
}

void ccv_nnc_mfa_encode_sparse_indexed_attention(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_sparse_indexed_attention_params_t params, MTL::CommandBatch* command_batch, MTL::Buffer** tensors, size_t* tensor_offsets)
{
  if (params.use_r1) {
    // Each grid row handles a separate query, with or without a dense window.
    CCV_NNC_MFA_PRECONDITION(params.T == 1 || (params.T <= 8 &&
        (params.dense_rows == 0 || (params.is_causal && params.dense_rows + 1 >= params.T))));
    CCV_NNC_MFA_PRECONDITION(params.H > 0);
    CCV_NNC_MFA_PRECONDITION(params.D > 0);
    CCV_NNC_MFA_PRECONDITION(params.D <= SparseIndexedAttentionR1Kernel::maxHeadDimension);
    CCV_NNC_MFA_PRECONDITION(params.value_dim > 0 && params.value_dim <= SparseIndexedAttentionR1Kernel::maxHeadDimension);
  } else if (params.use_neural_accelerators && params.variant == static_cast<uint32_t>(NASparseIndexedAttentionVariant::GroupedD256)) {
    // Grouped heads of 256-wide keys and values, read as 16-byte vectors.
    CCV_NNC_MFA_PRECONDITION(params.D == NASparseIndexedAttentionKernel::groupedD256HeadDimension && params.value_dim == NASparseIndexedAttentionKernel::groupedD256HeadDimension);
    CCV_NNC_MFA_PRECONDITION(params.K > 0 && !params.attention_sinks &&
      ((params.dense_rows == 0 && params.block_size == 1) || (params.is_causal && params.block_size == 4)));
    CCV_NNC_MFA_PRECONDITION(params.kv_group > 0 && params.kv_group <= 16 && params.H % params.kv_group == 0);
    CCV_NNC_MFA_PRECONDITION(params.data_type != MTL::DataTypeFloat);
    CCV_NNC_MFA_PRECONDITION(tensor_offsets[0] % 16 == 0 && tensor_offsets[1] % 16 == 0 && tensor_offsets[3] % 16 == 0 && tensor_offsets[7] % 16 == 0);
    CCV_NNC_MFA_PRECONDITION(params.row_stride % 8 == 0 && params.kv_head_stride % 8 == 0 && params.value_offset % 8 == 0);
  } else if (params.use_neural_accelerators) {
    CCV_NNC_MFA_PRECONDITION(params.H == 64);
    CCV_NNC_MFA_PRECONDITION((params.D == NASparseIndexedAttentionKernel::headDimension && params.variant <= 3) || (params.D == 128 && params.K > 0 && params.variant == 4));
    CCV_NNC_MFA_PRECONDITION(params.variant != 2 && params.variant <= 4);
    // The D=512 two-pass kernels copy K/V rows as 16-byte vectors.
    CCV_NNC_MFA_PRECONDITION(params.D != NASparseIndexedAttentionKernel::headDimension || (tensor_offsets[1] % 16 == 0 && tensor_offsets[3] % 16 == 0));
  } else {
    CCV_NNC_MFA_PRECONDITION(std::max(params.D, params.value_offset + params.value_dim) <= SparseIndexedAttentionKernel::maxHeadDimension);
  }
  CCV_NNC_MFA_PRECONDITION(tensors[0] != nullptr);
  CCV_NNC_MFA_PRECONDITION(tensors[1] != nullptr);
  CCV_NNC_MFA_PRECONDITION(tensors[3] != nullptr);
  CCV_NNC_MFA_PRECONDITION(tensors[5] != nullptr);
  CCV_NNC_MFA_PRECONDITION(tensors[7] != nullptr);
  if (params.attention_sinks) {
    CCV_NNC_MFA_PRECONDITION(tensors[6] != nullptr);
  }

  GEMMOperandPrecision memoryPrecision = GEMMOperandPrecision::FP16;
  switch (params.data_type) {
    case MTL::DataTypeFloat:
      memoryPrecision = GEMMOperandPrecision::FP32;
      break;
    case MTL::DataTypeHalf:
      memoryPrecision = GEMMOperandPrecision::FP16;
      break;
    case MTL::DataTypeBFloat:
      memoryPrecision = GEMMOperandPrecision::BF16;
      break;
    default:
      CCV_NNC_MFA_PRECONDITION(false);
  }

  auto setDescriptor =
  [&](auto& descriptor) {
    descriptor.memoryPrecision = memoryPrecision;
    descriptor.attentionSinks = params.attention_sinks != 0;
    descriptor.T = params.T;
    descriptor.loadM = params.loadM;
    descriptor.loadK = params.loadC;
    descriptor.denseRows = params.dense_rows;
    descriptor.sparseRows = params.sparse_rows;
    descriptor.H = params.H;
    descriptor.K = params.K;
    descriptor.isCausal = params.is_causal != 0;
    descriptor.slidingWindow = params.sliding_window;
    descriptor.blockSize = std::max(params.block_size, 1u);
    descriptor.sinkHeadStride = params.sink_head_stride;
    descriptor.scale = params.scale;
  };

  auto encodeNAPipeline =
  [&](auto pipelineValue, const auto& descriptor) {
    auto kernel = pipelineValue->kernel;
    auto pipeline = pipelineValue->pipeline;
    auto encoder = command_batch->startCommand();
    encoder->setComputePipelineState(pipeline.get());
    const NS::UInteger threadgroupMemoryAllocation = kernel->threadgroupMemoryAllocation();
    CCV_NNC_MFA_PRECONDITION(threadgroupMemoryAllocation + pipeline->staticThreadgroupMemoryLength() <= context->device->maxThreadgroupMemoryLength());
    encoder->setThreadgroupMemoryLength(threadgroupMemoryAllocation, 0);
    encoder->useResource(tensors[0], MTL::ResourceUsageRead);
    encoder->useResource(tensors[1], MTL::ResourceUsageRead);
    encoder->useResource(tensors[3], MTL::ResourceUsageRead);
    encoder->useResource(tensors[5], MTL::ResourceUsageRead);
    encoder->useResource(tensors[7], MTL::ResourceUsageWrite);
    encoder->setBuffer(tensors[0], tensor_offsets[0], 0);
    encoder->setBuffer(tensors[1], tensor_offsets[1], 1);
    encoder->setBuffer(tensors[3], tensor_offsets[3], 2);
    encoder->setBuffer(tensors[5], tensor_offsets[5], 3);
    if (params.attention_sinks) {
      encoder->useResource(tensors[6], MTL::ResourceUsageRead);
      encoder->setBuffer(tensors[6], tensor_offsets[6], 4);
    }
    encoder->setBuffer(tensors[7], tensor_offsets[7], 5);
    if (descriptor.loadRows || descriptor.loadM || descriptor.loadK) {
      const uint32_t runtimeRows[4] = { params.dense_rows, params.sparse_rows, params.T, params.K };
      encoder->setBytes(runtimeRows, sizeof(runtimeRows), 6);
    }
    encoder->dispatchThreadgroups(kernel->threadgroupsPerGrid(params.T, params.H, params.kv_group), kernel->threadgroupSize());
    command_batch->finishCommand(encoder);
  };

  // Probabilities for a chunk of tokens, then their values, until every token is done.
  auto encodeNATwoPassPipeline =
  [&](auto pipelineValue, const auto& descriptor) {
    auto kernel = pipelineValue->kernel;
    const uint64_t columns = two_pass_columns(params);
    CCV_NNC_MFA_PRECONDITION(columns <= UINT32_MAX);
    const uint32_t chunkTokens = two_pass_chunk_tokens(context, params);
    CCV_NNC_MFA_PRECONDITION(chunkTokens > 0);
    // Scratch holds the chunk's probabilities, its normalizers, then its column counts.
    const uint64_t normalizersOffset = uint64_t(chunkTokens) * params.H * columns * sizeof(float);
    const uint64_t countsOffset = normalizersOffset + uint64_t(chunkTokens) * params.H * sizeof(float);
    auto scratch = context->request_scratch(countsOffset + uint64_t(chunkTokens) * sizeof(uint32_t));
    const uint32_t runtimeRows[4] = { params.dense_rows, params.sparse_rows, params.T, params.K };
    const bool loadRuntimeRows = descriptor.loadRows || descriptor.loadM || descriptor.loadK;
    const NS::UInteger threadgroupMemoryAllocation = kernel->threadgroupMemoryAllocation();
    CCV_NNC_MFA_PRECONDITION(threadgroupMemoryAllocation + pipelineValue->pipeline->staticThreadgroupMemoryLength() <= context->device->maxThreadgroupMemoryLength());
    for (uint32_t tokenBase = 0; tokenBase < params.T; tokenBase += chunkTokens) {
      const two_pass_chunk chunk = { tokenBase, std::min(chunkTokens, params.T - tokenBase), (uint32_t)columns };
      auto encoder = command_batch->startCommand();
      encoder->setComputePipelineState(pipelineValue->pipeline.get());
      encoder->setThreadgroupMemoryLength(threadgroupMemoryAllocation, 0);
      encoder->useResource(tensors[0], MTL::ResourceUsageRead);
      encoder->useResource(tensors[1], MTL::ResourceUsageRead);
      encoder->useResource(tensors[3], MTL::ResourceUsageRead);
      encoder->useResource(tensors[5], MTL::ResourceUsageRead);
      encoder->useResource(scratch, MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
      encoder->setBuffer(tensors[0], tensor_offsets[0], 0);
      encoder->setBuffer(tensors[1], tensor_offsets[1], 1);
      encoder->setBuffer(tensors[3], tensor_offsets[3], 2);
      encoder->setBuffer(tensors[5], tensor_offsets[5], 3);
      if (params.attention_sinks) {
        encoder->useResource(tensors[6], MTL::ResourceUsageRead);
        encoder->setBuffer(tensors[6], tensor_offsets[6], 4);
      }
      encoder->setBuffer(scratch, 0, 5);
      if (loadRuntimeRows) {
        encoder->setBytes(runtimeRows, sizeof(runtimeRows), 6);
      }
      encoder->setBytes(&chunk, sizeof(chunk), 7);
      encoder->setBuffer(scratch, countsOffset, 8);
      encoder->setBuffer(scratch, normalizersOffset, 9);
      encoder->dispatchThreadgroups(kernel->threadgroupsPerGrid(chunk.tokens, params.H), kernel->threadgroupSize());
      command_batch->finishCommand(encoder);

      auto valuesEncoder = command_batch->startCommand();
      valuesEncoder->setComputePipelineState(pipelineValue->second.get());
      valuesEncoder->setThreadgroupMemoryLength(kernel->valuesThreadgroupMemoryAllocation(), 0);
      valuesEncoder->useResource(scratch, MTL::ResourceUsageRead);
      valuesEncoder->useResource(tensors[1], MTL::ResourceUsageRead);
      valuesEncoder->useResource(tensors[3], MTL::ResourceUsageRead);
      valuesEncoder->useResource(tensors[5], MTL::ResourceUsageRead);
      valuesEncoder->useResource(tensors[7], MTL::ResourceUsageWrite);
      valuesEncoder->setBuffer(scratch, 0, 0);
      valuesEncoder->setBuffer(tensors[1], tensor_offsets[1], 1);
      valuesEncoder->setBuffer(tensors[3], tensor_offsets[3], 2);
      valuesEncoder->setBuffer(tensors[5], tensor_offsets[5], 3);
      valuesEncoder->setBuffer(tensors[7], tensor_offsets[7], 5);
      if (loadRuntimeRows) {
        valuesEncoder->setBytes(runtimeRows, sizeof(runtimeRows), 6);
      }
      valuesEncoder->setBytes(&chunk, sizeof(chunk), 7);
      valuesEncoder->setBuffer(scratch, countsOffset, 8);
      valuesEncoder->setBuffer(scratch, normalizersOffset, 9);
      valuesEncoder->dispatchThreadgroups(kernel->valuesThreadgroupsPerGrid(chunk.tokens, params.H), kernel->valuesThreadgroupSize());
      command_batch->finishCommand(valuesEncoder);
    }
  };

  auto encodeGenericPipeline =
  [&](auto pipelineValue, const auto& descriptor) {
    auto kernel = pipelineValue->kernel;
    auto pipeline = pipelineValue->pipeline;
    auto encoder = command_batch->startCommand();
    encoder->setComputePipelineState(pipeline.get());
    encoder->setThreadgroupMemoryLength(kernel->threadgroupMemoryAllocation(), 0);
    encoder->useResource(tensors[0], MTL::ResourceUsageRead);
    encoder->useResource(tensors[1], MTL::ResourceUsageRead);
    encoder->useResource(tensors[3], MTL::ResourceUsageRead);
    encoder->useResource(tensors[5], MTL::ResourceUsageRead);
    encoder->useResource(tensors[7], MTL::ResourceUsageWrite);
    encoder->setBuffer(tensors[0], tensor_offsets[0], 0);
    encoder->setBuffer(tensors[1], tensor_offsets[1], 1);
    encoder->setBuffer(tensors[3], tensor_offsets[3], 2);
    encoder->setBuffer(tensors[5], tensor_offsets[5], 3);
    if (params.attention_sinks) {
      encoder->useResource(tensors[6], MTL::ResourceUsageRead);
      encoder->setBuffer(tensors[6], tensor_offsets[6], 4);
    }
    encoder->setBuffer(tensors[7], tensor_offsets[7], 5);
    if (descriptor.loadRows || descriptor.loadM || descriptor.loadK) {
      const uint32_t runtimeRows[4] = { params.dense_rows, params.sparse_rows, params.T, params.K };
      encoder->setBytes(runtimeRows, sizeof(runtimeRows), 6);
    }
    encoder->dispatchThreadgroups(kernel->threadgroupsPerGrid(params.T, params.H, params.kv_group), kernel->threadgroupSize());
    command_batch->finishCommand(encoder);
  };

  auto pool = NS::AutoreleasePool::alloc()->init();
  auto &shaderCache = context->kernel_cache;
  DeviceProperties dprops = DeviceProperties();
  if (params.use_r1) {
    SparseIndexedAttentionR1Descriptor descriptor =
        SparseIndexedAttentionR1Descriptor::select(
            memoryPrecision,
            params.dense_rows,
            params.sparse_rows,
            params.K,
            params.H,
            params.D,
            params.value_dim,
            params.value_offset,
            params.row_stride,
            params.kv_group,
            params.kv_head_stride,
            params.scale,
            true,
            params.attention_sinks != 0,
            params.sliding_window,
            std::max(params.block_size, 1u),
            params.T);
    auto pipelineValue = shaderCache.findKernel<
        SparseIndexedAttentionR1Kernel,
        SparseIndexedAttentionR1Descriptor,
        SparseIndexedAttentionR1KernelDescriptor>(
            descriptor, context->device.get(), dprops);
    pool->drain();
    auto kernel = pipelineValue->kernel;
    auto pipeline = pipelineValue->pipeline;
    const uint32_t threadgroupSize = kernel->threadgroupSize(descriptor);
    CCV_NNC_MFA_PRECONDITION(
        threadgroupSize <= pipeline->maxTotalThreadsPerThreadgroup());
    const uint32_t runtimeShape[3] = {
      params.dense_rows,
      params.sparse_rows,
      params.K,
    };
    if (descriptor.mode == SparseIndexedAttentionR1Descriptor::Mode::direct) {
      auto encoder = command_batch->startCommand();
      encoder->setComputePipelineState(pipeline.get());
      encoder->setThreadgroupMemoryLength(
          kernel->threadgroupMemoryAllocation(descriptor), 0);
      encoder->useResource(tensors[0], MTL::ResourceUsageRead);
      encoder->useResource(tensors[1], MTL::ResourceUsageRead);
      encoder->useResource(tensors[3], MTL::ResourceUsageRead);
      encoder->useResource(tensors[5], MTL::ResourceUsageRead);
      encoder->useResource(tensors[7], MTL::ResourceUsageWrite);
      encoder->setBuffer(tensors[0], tensor_offsets[0], 0);
      encoder->setBuffer(tensors[1], tensor_offsets[1], 1);
      encoder->setBuffer(tensors[3], tensor_offsets[3], 2);
      encoder->setBuffer(tensors[5], tensor_offsets[5], 3);
      if (params.attention_sinks) {
        encoder->useResource(tensors[6], MTL::ResourceUsageRead);
        encoder->setBuffer(tensors[6], tensor_offsets[6], 4);
      }
      encoder->setBuffer(tensors[7], tensor_offsets[7], 5);
      if (descriptor.loadK) {
        encoder->setBytes(runtimeShape, sizeof(runtimeShape), 6);
      }
      if (params.attention_sinks) {
        encoder->setBytes(
            &params.sink_head_stride, sizeof(params.sink_head_stride), 7);
      }
      encoder->dispatchThreadgroups(
          MTL::Size(params.H, params.T, 1),
          MTL::Size(threadgroupSize, 1, 1));
      command_batch->finishCommand(encoder);
      return;
    }

    const size_t partialBytes =
        (size_t)params.T * params.H * descriptor.workgroups *
        (params.value_dim + 2) * sizeof(float);
    auto scratch = context->request_scratch(partialBytes);
    auto encoder = command_batch->startCommand();
    encoder->setComputePipelineState(pipeline.get());
    encoder->setThreadgroupMemoryLength(
        kernel->threadgroupMemoryAllocation(descriptor), 0);
    encoder->useResource(tensors[0], MTL::ResourceUsageRead);
    encoder->useResource(tensors[1], MTL::ResourceUsageRead);
    encoder->useResource(tensors[3], MTL::ResourceUsageRead);
    encoder->useResource(tensors[5], MTL::ResourceUsageRead);
    encoder->useResource(scratch, MTL::ResourceUsageWrite);
    encoder->setBuffer(tensors[0], tensor_offsets[0], 0);
    encoder->setBuffer(tensors[1], tensor_offsets[1], 1);
    encoder->setBuffer(tensors[3], tensor_offsets[3], 2);
    encoder->setBuffer(tensors[5], tensor_offsets[5], 3);
    if (params.attention_sinks) {
      encoder->useResource(tensors[6], MTL::ResourceUsageRead);
      encoder->setBuffer(tensors[6], tensor_offsets[6], 4);
    }
    encoder->setBuffer(scratch, 0, 5);
    if (descriptor.loadK) {
      encoder->setBytes(runtimeShape, sizeof(runtimeShape), 6);
    }
    if (params.attention_sinks) {
      encoder->setBytes(
          &params.sink_head_stride, sizeof(params.sink_head_stride), 7);
    }
    encoder->dispatchThreadgroups(
        MTL::Size((params.H + descriptor.simdgroups - 1) / descriptor.simdgroups, params.T, descriptor.workgroups),
        MTL::Size(threadgroupSize, 1, 1));
    command_batch->finishCommand(encoder);

    auto reduceEncoder = command_batch->startCommand();
    reduceEncoder->setComputePipelineState(pipelineValue->second.get());
    reduceEncoder->useResource(scratch, MTL::ResourceUsageRead);
    reduceEncoder->useResource(tensors[7], MTL::ResourceUsageWrite);
    reduceEncoder->setBuffer(scratch, 0, 0);
    reduceEncoder->setBuffer(tensors[7], tensor_offsets[7], 1);
    reduceEncoder->dispatchThreadgroups(
        MTL::Size(params.H, params.T, 1),
        MTL::Size(kernel->reduceThreadgroupSize(descriptor), 1, 1));
    command_batch->finishCommand(reduceEncoder);
    return;
  } else if (params.use_neural_accelerators) {
    NASparseIndexedAttentionDescriptor descriptor;
    setDescriptor(descriptor);
    descriptor.loadRows = true;
    descriptor.variant = static_cast<NASparseIndexedAttentionVariant>(params.variant);
    if (descriptor.variant == NASparseIndexedAttentionVariant::GroupedD256) {
      descriptor.valueOffset = params.value_offset;
      descriptor.rowStride = params.row_stride;
      descriptor.kvGroup = params.kv_group;
      descriptor.kvHeadStride = params.kv_head_stride;
    }
    // D=512 prefill stores probabilities while a bounded scratch chunk still
    // gives every core enough workgroups; wider rows stay in one pass.
    const uint64_t twoPassMinimumTokens = uint64_t(context->device_properties.coreCount) * NASparseIndexedAttentionKernel::twoPassMinimumTokensPerCore;
    if (descriptor.variant == NASparseIndexedAttentionVariant::Threadgroup64 && params.K > 0 &&
        params.H % NASparseIndexedAttentionKernel::twoPassHeadGroup == 0 &&
        two_pass_chunk_tokens(context, params) >= std::min<uint64_t>(params.T, twoPassMinimumTokens))
      descriptor.variant = NASparseIndexedAttentionVariant::Threadgroup64TwoPass;
    auto pipelineValue = shaderCache.findKernel<NASparseIndexedAttentionKernel, NASparseIndexedAttentionDescriptor, NASparseIndexedAttentionKernelDescriptor>(descriptor, context->device.get(), dprops);
    pool->drain();
    if (descriptor.variant == NASparseIndexedAttentionVariant::Threadgroup64TwoPass)
      encodeNATwoPassPipeline(pipelineValue, descriptor);
    else
      encodeNAPipeline(pipelineValue, descriptor);
  } else {
    SparseIndexedAttentionDescriptor descriptor;
    setDescriptor(descriptor);
    descriptor.D = params.D;
    descriptor.valueDim = params.value_dim;
    descriptor.valueOffset = params.value_offset;
    descriptor.rowStride = params.row_stride;
    descriptor.kvGroup = params.kv_group;
    descriptor.kvHeadStride = params.kv_head_stride;
    descriptor.loadRows = true;
    auto pipelineValue = shaderCache.findKernel<SparseIndexedAttentionKernel, SparseIndexedAttentionDescriptor, SparseIndexedAttentionKernelDescriptor>(descriptor, context->device.get(), dprops);
    pool->drain();
    encodeGenericPipeline(pipelineValue, descriptor);
  }
}
