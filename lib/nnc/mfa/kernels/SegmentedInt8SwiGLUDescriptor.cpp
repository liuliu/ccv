#include "SegmentedInt8SwiGLUDescriptor.hpp"
#include "../ccv_nnc_mfa.hpp"
#include "../ccv_nnc_mfa_error.hpp"
#include "../ccv_nnc_mfa_hash.hpp"

bool SegmentedInt8SwiGLUDescriptor::operator==(const SegmentedInt8SwiGLUDescriptor& rhs) const
{
  return simd_all(matrixDimensions == rhs.matrixDimensions) &&
    expertCount == rhs.expertCount && routeCount == rhs.routeCount &&
    format == rhs.format && broadcastInput == rhs.broadcastInput &&
    clamp == rhs.clamp && gateSoftCap == rhs.gateSoftCap && upSoftCap == rhs.upSoftCap &&
    memoryPrecision == rhs.memoryPrecision &&
    sharedRows == rhs.sharedRows && routedThreadgroups == rhs.routedThreadgroups &&
    sharedFormat == rhs.sharedFormat;
}

std::size_t std::hash<SegmentedInt8SwiGLUDescriptor>::operator()(
  const SegmentedInt8SwiGLUDescriptor& value) const noexcept
{
  using namespace ccv::nnc::mfa::hash;
  std::size_t seed = 0;
  seed = combine_64(seed, pack_64(value.matrixDimensions));
  seed = combine_32(seed, value.expertCount);
  seed = combine_32(seed, value.routeCount);
  seed = combine_32(seed, value.format);
  seed = combine_32(seed, value.broadcastInput);
  seed = combine_32(seed, uint32_t(std::hash<float>{}(value.clamp)));
  seed = combine_64(seed, pack_64(simd::uint2 { uint32_t(std::hash<float>{}(value.gateSoftCap)), uint32_t(std::hash<float>{}(value.upSoftCap)) }));
  seed = combine_32(seed, (uint32_t)value.memoryPrecision.value);
  seed = combine_64(seed, pack_64(simd::uint2 { value.sharedRows, value.routedThreadgroups }));
  seed = combine_32(seed, value.sharedFormat);
  return seed;
}

uint32_t SegmentedInt8SwiGLUDescriptor::groupSize() const noexcept
{
  // One 16 x 16 TMCQ / FTQ tile is a 256-weight group; see CCV_NNC_QX_8I_ROWWISE_TMCQ_N16.
  if (ccv_nnc_mfa_tiled_rate(format))
    return 256;
  switch (format) {
    case CCV_NNC_QX_8I_ROWWISE_NVFP4:
    case CCV_NNC_QX_8I_ROWWISE_Q4_K:
    case CCV_NNC_QX_8I_ROWWISE_Q2_K:
    case CCV_NNC_QX_8I_ROWWISE_IQ1_M:
      return 16;
    case CCV_NNC_QX_8I_ROWWISE_IQ2_XXS:
    case CCV_NNC_QX_8I_ROWWISE_IQ1_S:
    case CCV_NNC_QX_8I_ROWWISE_MXFP4:
      return 32;
    case CCV_NNC_QX_8I_ROWWISE_IQ2_XS:
    case CCV_NNC_QX_8I_ROWWISE_IQ3_XXS:
      return 8;
    default:
      CCV_NNC_MFA_PRECONDITION(false);
      return 0;
  }
}

uint32_t SegmentedInt8SwiGLUDescriptor::groupsPerRow() const noexcept
{
  return (matrixDimensions[1] + groupSize() - 1) / groupSize();
}

uint64_t SegmentedInt8SwiGLUDescriptor::inputScaleOffset() const noexcept
{
  // TMCQ / FTQ: (rows / 16) (K / 16) tiles of 16n bits (ccv_nnc_mfa_tmcq_tile_count), for N % 16 == 0 and K % 16 == 0.
  if (const uint32_t rate = ccv_nnc_mfa_tiled_rate(format)) {
    const uint64_t payloadBits =
      ccv_nnc_mfa_tmcq_tile_count((uint64_t)expertCount * matrixDimensions[0], matrixDimensions[1]) * 16 * rate;
    const uint64_t payloadBytes = (payloadBits + 7) / 8;
    return (payloadBytes + 127) & ~UINT64_C(127);
  }
  switch (format) {
    case CCV_NNC_QX_8I_ROWWISE_MXFP4: {
      const uint64_t payloadBits =
        (uint64_t)expertCount * matrixDimensions[0] * groupsPerRow() * 130;
      const uint64_t payloadBytes = (payloadBits + 7) / 8;
      return (payloadBytes + 127) & ~UINT64_C(127);
    }
    case CCV_NNC_QX_8I_ROWWISE_IQ2_XXS: {
      const uint64_t payloadBytes =
        (uint64_t)expertCount * matrixDimensions[0] * groupsPerRow() * 8;
      return (payloadBytes + 127) & ~UINT64_C(127);
    }
    case CCV_NNC_QX_8I_ROWWISE_IQ2_XS: {
      const uint64_t payloadBits =
        (uint64_t)expertCount * matrixDimensions[0] * groupsPerRow() * 21;
      const uint64_t payloadBytes = (payloadBits + 7) / 8;
      return (payloadBytes + 127) & ~UINT64_C(127);
    }
    case CCV_NNC_QX_8I_ROWWISE_IQ1_S: {
      const uint64_t payloadBits =
        (uint64_t)expertCount * matrixDimensions[0] * groupsPerRow() * 50;
      const uint64_t payloadBytes = (payloadBits + 7) / 8;
      return (payloadBytes + 127) & ~UINT64_C(127);
    }
    case CCV_NNC_QX_8I_ROWWISE_IQ3_XXS:
    case CCV_NNC_QX_8I_ROWWISE_IQ1_M: {
      const uint64_t payloadBits =
        (uint64_t)expertCount * matrixDimensions[0] * groupsPerRow() * 28;
      const uint64_t payloadBytes = (payloadBits + 7) / 8;
      return (payloadBytes + 127) & ~UINT64_C(127);
    }
    case CCV_NNC_QX_8I_ROWWISE_Q2_K: {
      const uint64_t payloadBits =
        (uint64_t)expertCount * matrixDimensions[0] * groupsPerRow() * 42;
      const uint64_t payloadBytes = (payloadBits + 7) / 8;
      return (payloadBytes + 127) & ~UINT64_C(127);
    }
    case CCV_NNC_QX_8I_ROWWISE_NVFP4:
    case CCV_NNC_QX_8I_ROWWISE_Q4_K: {
      const uint64_t payloadBytes =
        (uint64_t)expertCount * matrixDimensions[0] * groupsPerRow() * 9;
      return (payloadBytes + 127) & ~UINT64_C(127);
    }
    default:
      CCV_NNC_MFA_PRECONDITION(false);
      return 0;
  }
}

uint64_t SegmentedInt8SwiGLUDescriptor::weightExpertStride() const noexcept
{
  if (const uint32_t rate = ccv_nnc_mfa_tiled_rate(format)) {
    CCV_NNC_MFA_PRECONDITION((matrixDimensions[0] % 16) == 0 && (matrixDimensions[1] % 16) == 0);
    const uint64_t expertBits =
      ccv_nnc_mfa_tmcq_tile_count(matrixDimensions[0], matrixDimensions[1]) * 16 * rate;
    // Tiles are read as 32-bit words.
    CCV_NNC_MFA_PRECONDITION((expertBits % 32) == 0);
    return expertBits / 8;
  }
  switch (format) {
    case CCV_NNC_QX_8I_ROWWISE_IQ2_XXS:
      return (uint64_t)matrixDimensions[0] * groupsPerRow() * 8;
    case CCV_NNC_QX_8I_ROWWISE_IQ2_XS: {
      const uint64_t expertBits =
        (uint64_t)matrixDimensions[0] * groupsPerRow() * 21;
      CCV_NNC_MFA_PRECONDITION((expertBits % 8) == 0);
      return expertBits / 8;
    }
    case CCV_NNC_QX_8I_ROWWISE_IQ1_S: {
      const uint64_t expertBits =
        (uint64_t)matrixDimensions[0] * groupsPerRow() * 50;
      CCV_NNC_MFA_PRECONDITION((expertBits % 8) == 0);
      return expertBits / 8;
    }
    case CCV_NNC_QX_8I_ROWWISE_IQ3_XXS:
    case CCV_NNC_QX_8I_ROWWISE_IQ1_M: {
      const uint64_t expertBits =
        (uint64_t)matrixDimensions[0] * groupsPerRow() * 28;
      CCV_NNC_MFA_PRECONDITION((expertBits % 8) == 0);
      return expertBits / 8;
    }
    case CCV_NNC_QX_8I_ROWWISE_Q2_K: {
      const uint64_t expertBits =
        (uint64_t)matrixDimensions[0] * groupsPerRow() * 42;
      CCV_NNC_MFA_PRECONDITION((expertBits % 8) == 0);
      return expertBits / 8;
    }
    case CCV_NNC_QX_8I_ROWWISE_MXFP4:
    case CCV_NNC_QX_8I_ROWWISE_NVFP4:
      // FP4 uses global group indices because MXFP4 experts need not start on a byte.
      return 0;
    case CCV_NNC_QX_8I_ROWWISE_Q4_K:
      return (uint64_t)matrixDimensions[0] * groupsPerRow() * 9;
    default:
      CCV_NNC_MFA_PRECONDITION(false);
      return 0;
  }
}

std::pair<
  SegmentedInt8SwiGLUKernelDescriptor,
  PipelineValue<SegmentedInt8SwiGLUKernel>*> SegmentedInt8SwiGLUDescriptor::findKernel(
    MTL::Device* const device,
    const DeviceProperties& dprops,
    NS::Array* const binaryArchivesToRead,
    MTL::BinaryArchive* const binaryArchiveToWrite,
    const std::string& pathToWrite,
    std::unordered_map<
      SegmentedInt8SwiGLUKernelDescriptor,
      std::unique_ptr<SegmentedInt8SwiGLUKernel>>* const libraryCache) const noexcept
{
  (void)dprops;
  (void)binaryArchivesToRead;
  (void)binaryArchiveToWrite;
  (void)pathToWrite;

  SegmentedInt8SwiGLUKernelDescriptor kernelDesc;
  kernelDesc.format = format;
  kernelDesc.clamp = clamp > 0;
  kernelDesc.gateSoftCap = gateSoftCap > 0;
  kernelDesc.upSoftCap = upSoftCap > 0;
  kernelDesc.memoryPrecision = memoryPrecision;
  kernelDesc.sharedFused = sharedRows > 0;
  kernelDesc.sharedFormat = sharedRows > 0 ? sharedFormat : 0;
  SegmentedInt8SwiGLUKernel* kernel;
  auto iterator = libraryCache->find(kernelDesc);
  if (iterator != libraryCache->end()) {
    kernel = iterator->second.get();
  } else {
    kernel = new SegmentedInt8SwiGLUKernel(kernelDesc, device);
    (*libraryCache)[kernelDesc] =
      std::unique_ptr<SegmentedInt8SwiGLUKernel>(kernel);
  }

  const uint32_t K = matrixDimensions[1];
  const uint32_t N = matrixDimensions[0];
  const uint32_t groupSizeValue = groupSize();
  const uint32_t groupsPerRowValue = groupsPerRow();
  const uint64_t weightStride = weightExpertStride();
  auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
  constants->setConstantValue(&K, MTL::DataTypeUInt, NS::UInteger(0));
  constants->setConstantValue(&N, MTL::DataTypeUInt, NS::UInteger(1));
  constants->setConstantValue(&routeCount, MTL::DataTypeUInt, NS::UInteger(2));
  constants->setConstantValue(&groupSizeValue, MTL::DataTypeUInt, NS::UInteger(3));
  constants->setConstantValue(&groupsPerRowValue, MTL::DataTypeUInt, NS::UInteger(4));
  constants->setConstantValue(&expertCount, MTL::DataTypeUInt, NS::UInteger(5));
  constants->setConstantValue(&broadcastInput, MTL::DataTypeUInt, NS::UInteger(6));
  constants->setConstantValue(&weightStride, MTL::DataTypeULong, NS::UInteger(7));
  if (clamp > 0)
    constants->setConstantValue(&clamp, MTL::DataTypeFloat, NS::UInteger(8));
  if (gateSoftCap > 0)
    constants->setConstantValue(&gateSoftCap, MTL::DataTypeFloat, NS::UInteger(11));
  if (upSoftCap > 0)
    constants->setConstantValue(&upSoftCap, MTL::DataTypeFloat, NS::UInteger(12));
  if (sharedRows > 0) {
    constants->setConstantValue(&sharedRows, MTL::DataTypeUInt, NS::UInteger(9));
    constants->setConstantValue(&routedThreadgroups, MTL::DataTypeUInt, NS::UInteger(10));
  }

  NS::String* functionName = NS::String::string(
    sharedRows > 0 ? "segmented_int8_swiglu_shared" : "segmented_int8_swiglu",
    NS::UTF8StringEncoding);
  NS::Error* error = nil;
  auto function = NS::TransferPtr(
    kernel->library->newFunction(functionName, constants.get(), &error));
  CCV_NNC_MFA_CHECK_ERROR(error);
  auto pipeline = NS::TransferPtr(
    device->newComputePipelineState(function.get(), &error));
  CCV_NNC_MFA_CHECK_ERROR(error);
  auto* output = new PipelineValue<SegmentedInt8SwiGLUKernel> { kernel, pipeline };
  return std::make_pair(kernelDesc, output);
}
