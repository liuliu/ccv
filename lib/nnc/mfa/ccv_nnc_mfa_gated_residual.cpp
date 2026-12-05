#include "ccv_nnc_mfa.hpp"
#include "kernels/GatedResidualDescriptor.hpp"
#include "kernels/GatedResidualKernel.hpp"

static GEMMOperandPrecision _ccv_nnc_mfa_gated_residual_precision(const uint64_t data_type)
{
  return data_type == MTL::DataTypeFloat ? GEMMOperandPrecision::FP32 :
    (data_type == MTL::DataTypeBFloat ? GEMMOperandPrecision::BF16 : GEMMOperandPrecision::FP16);
}

// The buffers' indices. Few rows use the first 10 entries; many rows append reciprocals and normalized.
enum {
  STREAMS, NORM, DOWN, UP, WRITE_GATE_WEIGHT, BLOCK, PREV_WRITE_GATE, X, WRITE_GATE, UPDATED_STREAMS, USER_BUFFER_COUNT,
  RECIPROCALS = USER_BUFFER_COUNT, NORMALIZED, MANY_BUFFER_COUNT
};

static GatedResidualDescriptor _ccv_nnc_mfa_gated_residual_descriptor(const ccv_nnc_mfa_gated_residual_params_t params, const GatedResidualDescriptor::Kind kind)
{
  GatedResidualDescriptor descriptor;
  descriptor.blockPrecision = _ccv_nnc_mfa_gated_residual_precision(params.block_data_type);
  descriptor.outputPrecision = _ccv_nnc_mfa_gated_residual_precision(params.output_data_type);
  descriptor.downPrecision = _ccv_nnc_mfa_gated_residual_precision(params.down_data_type);
  descriptor.upPrecision = _ccv_nnc_mfa_gated_residual_precision(params.up_data_type);
  descriptor.writeGatePrecision = _ccv_nnc_mfa_gated_residual_precision(params.write_gate_data_type);
  descriptor.downQuantized = params.down_quantized != 0;
  descriptor.upQuantized = params.up_quantized != 0;
  descriptor.writeGateQuantized = params.write_gate_quantized != 0;
  descriptor.hasWriteGate = params.has_write_gate != 0;
  descriptor.hasUpdate = params.has_update != 0;
  descriptor.rank = params.rank;
  descriptor.count = params.count;
  // A few rows' mix splits by stream when its threads' 16 channels tile a stream.
  const bool fewRowsKind = (kind == GatedResidualDescriptor::mix || kind == GatedResidualDescriptor::gate);
  descriptor.splitMix = fewRowsKind && params.rows <= CCV_NNC_MFA_GATED_RESIDUAL_SPLIT_ROWS && params.channels % 16 == 0;
  // A threadgroup of the split mix takes every row; of the other few-rows mix, up to 16 / count rows,
  // as its lanes keep 2 count sums for each and a SIMD group reduces up to 32. The other kernels take
  // the one-row library.
  uint32_t mixRows = 1;
  if (kind == GatedResidualDescriptor::mix) {
    if (descriptor.splitMix)
      mixRows = params.rows;
    else
      while (mixRows * 2 <= 16 / params.count && mixRows < params.rows)
        mixRows *= 2;
  }
  descriptor.mixRows = mixRows;
  uint32_t gateRows = 1;
  if (kind == GatedResidualDescriptor::gate)
    while (gateRows < params.rows && gateRows * 2 <= std::max(1u, 32u / params.count))
      gateRows *= 2;
  descriptor.gateRows = gateRows;
  descriptor.channels = params.channels;
  descriptor.epsilon = params.epsilon;
  descriptor.scale = params.scale;
  descriptor.kind = kind;
  return descriptor;
}

void ccv_nnc_mfa_encode_gated_residual(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_gated_residual_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets)
{
  CCV_NNC_MFA_PRECONDITION(params.rank >= 4 && params.rank % 4 == 0 && params.rank <= CCV_NNC_MFA_GATED_RESIDUAL_MAX_RANK);
  CCV_NNC_MFA_PRECONDITION(params.count >= 1 && params.count <= CCV_NNC_MFA_GATED_RESIDUAL_MAX_COUNT && (params.count & (params.count - 1)) == 0);
  CCV_NNC_MFA_PRECONDITION(params.channels % 4 == 0);
  CCV_NNC_MFA_PRECONDITION(params.rows <= CCV_NNC_MFA_GATED_RESIDUAL_FEW_ROWS);
  if (params.rows == 0 || params.channels == 0)
    return;
  auto pool = NS::AutoreleasePool::alloc()->init();
  auto mixPipelineValue = context->kernel_cache.findKernel<GatedResidualKernel, GatedResidualDescriptor, GatedResidualKernelDescriptor>(_ccv_nnc_mfa_gated_residual_descriptor(params, GatedResidualDescriptor::mix), context->device.get(), DeviceProperties());
  const NS::UInteger mixWidth = mixPipelineValue->kernel->splitMix ? mixPipelineValue->kernel->splitThreadgroupSize.width : mixPipelineValue->kernel->threadgroupSize.width;
  CCV_NNC_MFA_PRECONDITION(mixWidth <= mixPipelineValue->pipeline->maxTotalThreadsPerThreadgroup());
  auto pipelineValue = context->kernel_cache.findKernel<GatedResidualKernel, GatedResidualDescriptor, GatedResidualKernelDescriptor>(_ccv_nnc_mfa_gated_residual_descriptor(params, GatedResidualDescriptor::gate), context->device.get(), DeviceProperties());
  pool->drain();
  CCV_NNC_MFA_PRECONDITION(pipelineValue->kernel->gateThreadgroupSize.width <= pipelineValue->pipeline->maxTotalThreadsPerThreadgroup());

  const bool splitMix = pipelineValue->kernel->splitMix;
  const uint32_t projections = params.rank + (params.has_write_gate ? params.count : 0);
  const size_t reciprocalsBytes = (size_t)params.rows * params.count * sizeof(float);
  const size_t mixOffset = (reciprocalsBytes + 255) & ~(size_t)255;
  const size_t mixBytes = (splitMix ? (size_t)params.rows * projections * params.count : (size_t)params.rows * params.rank) * sizeof(float);
  MTL::Buffer* const scratch = context->request_scratch(mixOffset + mixBytes);

  // An absent buffer binds the streams again, unread.
  mtl_buffer_t* buffers[USER_BUFFER_COUNT];
  size_t offsets[USER_BUFFER_COUNT];
  for (int i = 0; i < USER_BUFFER_COUNT; i++) {
    buffers[i] = tensors[i] ? tensors[i] : tensors[STREAMS];
    offsets[i] = tensors[i] ? tensor_offsets[i] : tensor_offsets[STREAMS];
  }
  const uint32_t rows = params.rows;
  auto encoder = command_batch->startCommand();
  encoder->setComputePipelineState(mixPipelineValue->pipeline.get());
  encoder->setBuffer(buffers[STREAMS], offsets[STREAMS], NS::UInteger(0));
  encoder->setBuffer(buffers[NORM], offsets[NORM], NS::UInteger(1));
  encoder->setBuffer(buffers[DOWN], offsets[DOWN], NS::UInteger(2));
  encoder->setBuffer(buffers[WRITE_GATE_WEIGHT], offsets[WRITE_GATE_WEIGHT], NS::UInteger(3));
  encoder->setBuffer(buffers[BLOCK], offsets[BLOCK], NS::UInteger(4));
  encoder->setBuffer(buffers[PREV_WRITE_GATE], offsets[PREV_WRITE_GATE], NS::UInteger(5));
  encoder->setBuffer(scratch, mixOffset, NS::UInteger(6));
  encoder->setBuffer(buffers[WRITE_GATE], offsets[WRITE_GATE], NS::UInteger(7));
  encoder->setBuffer(scratch, 0, NS::UInteger(8));
  // A quantized projection's row scales follow its bytes in the same buffer.
  encoder->setBuffer(buffers[DOWN], offsets[DOWN] + (params.down_quantized ? params.down_scale_offset : 0), NS::UInteger(9));
  encoder->setBuffer(buffers[WRITE_GATE_WEIGHT], offsets[WRITE_GATE_WEIGHT] + (params.write_gate_quantized ? params.write_gate_scale_offset : 0), NS::UInteger(10));
  for (int i = STREAMS; i <= PREV_WRITE_GATE; i++)
    if (tensors[i])
      encoder->useResource(tensors[i], MTL::ResourceUsageRead);
  encoder->useResource(scratch, MTL::ResourceUsageWrite);
  encoder->setBytes(&rows, sizeof(rows), NS::UInteger(11));
  if (splitMix) {
    // A threadgroup takes splitRows projection rows of one stream, of every row.
    const uint32_t splitRows = mixPipelineValue->kernel->splitRows;
    encoder->dispatchThreadgroups(MTL::Size((projections + splitRows - 1) / splitRows, params.count, 1), mixPipelineValue->kernel->splitThreadgroupSize);
  } else {
    // A threadgroup takes one down or write-gate row of mixRows rows.
    const uint32_t mixRows = mixPipelineValue->kernel->mixRows;
    if (tensors[WRITE_GATE])
      encoder->useResource(tensors[WRITE_GATE], MTL::ResourceUsageWrite);
    encoder->dispatchThreadgroups(MTL::Size(projections, (params.rows + mixRows - 1) / mixRows, 1), mixPipelineValue->kernel->threadgroupSize);
  }

  // The gate reads the mix the serial encoder has finished writing.
  encoder->setComputePipelineState(pipelineValue->pipeline.get());
  encoder->setBuffer(buffers[STREAMS], offsets[STREAMS], NS::UInteger(0));
  encoder->setBuffer(buffers[NORM], offsets[NORM], NS::UInteger(1));
  encoder->setBuffer(scratch, mixOffset, NS::UInteger(2));
  encoder->setBuffer(buffers[UP], offsets[UP], NS::UInteger(3));
  encoder->setBuffer(buffers[BLOCK], offsets[BLOCK], NS::UInteger(4));
  encoder->setBuffer(buffers[PREV_WRITE_GATE], offsets[PREV_WRITE_GATE], NS::UInteger(5));
  encoder->setBuffer(scratch, 0, NS::UInteger(6));
  encoder->setBuffer(buffers[X], offsets[X], NS::UInteger(7));
  encoder->setBuffer(buffers[UPDATED_STREAMS], offsets[UPDATED_STREAMS], NS::UInteger(8));
  encoder->setBuffer(buffers[UP], offsets[UP] + (params.up_quantized ? params.up_scale_offset : 0), NS::UInteger(9));
  encoder->setBuffer(buffers[WRITE_GATE], offsets[WRITE_GATE], NS::UInteger(10));
  const int reads[5] = { STREAMS, NORM, UP, BLOCK, PREV_WRITE_GATE };
  for (int i = 0; i < 5; i++)
    if (tensors[reads[i]])
      encoder->useResource(tensors[reads[i]], tensors[reads[i]] == tensors[UPDATED_STREAMS] ? (MTL::ResourceUsageRead | MTL::ResourceUsageWrite) : MTL::ResourceUsageRead);
  encoder->useResource(scratch, MTL::ResourceUsageRead);
  encoder->useResource(buffers[X], MTL::ResourceUsageWrite);
  if (tensors[UPDATED_STREAMS] && tensors[UPDATED_STREAMS] != tensors[STREAMS])
    encoder->useResource(tensors[UPDATED_STREAMS], MTL::ResourceUsageWrite);
  if (splitMix && tensors[WRITE_GATE])
    encoder->useResource(tensors[WRITE_GATE], MTL::ResourceUsageWrite);
  encoder->setBytes(&rows, sizeof(rows), NS::UInteger(11));
  // A threadgroup takes a tile of rows and of channels.
  const uint32_t rowsPerThreadgroup = pipelineValue->kernel->rowsPerThreadgroup;
  const uint32_t channelsPerThreadgroup = pipelineValue->kernel->channelsPerThreadgroup;
  encoder->dispatchThreadgroups(MTL::Size((params.rows + rowsPerThreadgroup - 1) / rowsPerThreadgroup, (params.channels + channelsPerThreadgroup - 1) / channelsPerThreadgroup, 1), pipelineValue->kernel->gateThreadgroupSize);
  command_batch->finishCommand(encoder);
}

void ccv_nnc_mfa_encode_gated_residual_normalize(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_gated_residual_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets)
{
  CCV_NNC_MFA_PRECONDITION(params.count >= 1 && params.count <= CCV_NNC_MFA_GATED_RESIDUAL_MAX_COUNT);
  CCV_NNC_MFA_PRECONDITION(params.channels % 4 == 0);
  CCV_NNC_MFA_PRECONDITION(tensors[RECIPROCALS] && tensors[NORMALIZED]);
  if (params.rows == 0 || params.channels == 0)
    return;
  auto pool = NS::AutoreleasePool::alloc()->init();
  auto pipelineValue = context->kernel_cache.findKernel<GatedResidualKernel, GatedResidualDescriptor, GatedResidualKernelDescriptor>(_ccv_nnc_mfa_gated_residual_descriptor(params, GatedResidualDescriptor::normalize), context->device.get(), DeviceProperties());
  pool->drain();
  CCV_NNC_MFA_PRECONDITION(pipelineValue->kernel->threadgroupSize.width <= pipelineValue->pipeline->maxTotalThreadsPerThreadgroup());
  mtl_buffer_t* buffers[MANY_BUFFER_COUNT];
  size_t offsets[MANY_BUFFER_COUNT];
  for (int i = 0; i < MANY_BUFFER_COUNT; i++) {
    buffers[i] = tensors[i] ? tensors[i] : tensors[STREAMS];
    offsets[i] = tensors[i] ? tensor_offsets[i] : tensor_offsets[STREAMS];
  }
  auto encoder = command_batch->startCommand();
  encoder->setComputePipelineState(pipelineValue->pipeline.get());
  const int bindings[10] = { STREAMS, NORM, BLOCK, PREV_WRITE_GATE, UPDATED_STREAMS, NORMALIZED, WRITE_GATE_WEIGHT, WRITE_GATE_WEIGHT, WRITE_GATE, RECIPROCALS };
  for (int i = 0; i < 10; i++)
    encoder->setBuffer(buffers[bindings[i]], offsets[bindings[i]], NS::UInteger(i));
  // A quantized projection's row scales follow its bytes in the same buffer.
  encoder->setBuffer(buffers[WRITE_GATE_WEIGHT], offsets[WRITE_GATE_WEIGHT] + (params.write_gate_quantized ? params.write_gate_scale_offset : 0), NS::UInteger(7));
  const int reads[5] = { STREAMS, NORM, BLOCK, PREV_WRITE_GATE, WRITE_GATE_WEIGHT };
  for (int i = 0; i < 5; i++)
    if (tensors[reads[i]])
      encoder->useResource(tensors[reads[i]], tensors[reads[i]] == tensors[UPDATED_STREAMS] ? (MTL::ResourceUsageRead | MTL::ResourceUsageWrite) : MTL::ResourceUsageRead);
  if (tensors[UPDATED_STREAMS] && tensors[UPDATED_STREAMS] != tensors[STREAMS])
    encoder->useResource(tensors[UPDATED_STREAMS], MTL::ResourceUsageWrite);
  encoder->useResource(buffers[NORMALIZED], MTL::ResourceUsageWrite);
  if (buffers[RECIPROCALS] != buffers[NORMALIZED])
    encoder->useResource(buffers[RECIPROCALS], MTL::ResourceUsageWrite);
  if (tensors[WRITE_GATE])
    encoder->useResource(tensors[WRITE_GATE], MTL::ResourceUsageWrite);
  // A threadgroup to a row.
  encoder->dispatchThreadgroups(MTL::Size(params.rows, 1, 1), pipelineValue->kernel->threadgroupSize);
  command_batch->finishCommand(encoder);
}

void ccv_nnc_mfa_encode_gated_residual_tail(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_gated_residual_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets)
{
  CCV_NNC_MFA_PRECONDITION(params.count >= 1 && params.count <= CCV_NNC_MFA_GATED_RESIDUAL_MAX_COUNT);
  CCV_NNC_MFA_PRECONDITION(params.channels % 4 == 0);
  CCV_NNC_MFA_PRECONDITION(tensors[RECIPROCALS] && tensors[NORMALIZED]);
  if (params.rows == 0 || params.channels == 0)
    return;
  auto pool = NS::AutoreleasePool::alloc()->init();
  auto pipelineValue = context->kernel_cache.findKernel<GatedResidualKernel, GatedResidualDescriptor, GatedResidualKernelDescriptor>(_ccv_nnc_mfa_gated_residual_descriptor(params, GatedResidualDescriptor::tail), context->device.get(), DeviceProperties());
  pool->drain();
  CCV_NNC_MFA_PRECONDITION(pipelineValue->kernel->threadgroupSize.width <= pipelineValue->pipeline->maxTotalThreadsPerThreadgroup());
  // With an update, the normalization wrote the updated streams it normalized.
  const int source = params.has_update ? UPDATED_STREAMS : STREAMS;
  const int bindings[5] = { source, NORM, NORMALIZED, RECIPROCALS, X };
  auto encoder = command_batch->startCommand();
  encoder->setComputePipelineState(pipelineValue->pipeline.get());
  for (int i = 0; i < 5; i++)
    encoder->setBuffer(tensors[bindings[i]], tensor_offsets[bindings[i]], NS::UInteger(i));
  encoder->useResource(tensors[source], MTL::ResourceUsageRead);
  encoder->useResource(tensors[NORM], MTL::ResourceUsageRead);
  encoder->useResource(tensors[NORMALIZED], MTL::ResourceUsageRead);
  if (tensors[RECIPROCALS] != tensors[NORMALIZED])
    encoder->useResource(tensors[RECIPROCALS], MTL::ResourceUsageRead);
  encoder->useResource(tensors[X], MTL::ResourceUsageWrite);
  // A thread to 4 channels of a row.
  const uint32_t threads = pipelineValue->kernel->threadgroupSize.width;
  encoder->dispatchThreadgroups(MTL::Size((params.channels / 4 + threads - 1) / threads, params.rows, 1), pipelineValue->kernel->threadgroupSize);
  command_batch->finishCommand(encoder);
}
