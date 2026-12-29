#include "GatedDeltaDescriptor.hpp"
#include "GatedDeltaKernel.hpp"
#include "../ccv_nnc_mfa_hash.hpp"
#include "../ccv_nnc_mfa_error.hpp"

bool GatedDeltaDescriptor::operator==(const GatedDeltaDescriptor& rhs) const {
  return
  batchSize == rhs.batchSize &&
  loadM == rhs.loadM &&
  (loadM || sequenceLength == rhs.sequenceLength) &&
  keyHeadCount == rhs.keyHeadCount &&
  valueHeadCount == rhs.valueHeadCount &&
  keyDim == rhs.keyDim &&
  valueDim == rhs.valueDim &&
  stateCheckpointCount == rhs.stateCheckpointCount &&
  inputMemoryPrecision == rhs.inputMemoryPrecision &&
  betaMemoryPrecision == rhs.betaMemoryPrecision &&
  decayMemoryPrecision == rhs.decayMemoryPrecision &&
  qRowStride == rhs.qRowStride &&
  kRowStride == rhs.kRowStride &&
  vRowStride == rhs.vRowStride &&
  decayRowStride == rhs.decayRowStride &&
  betaRowStride == rhs.betaRowStride &&
  qkL2Norm == rhs.qkL2Norm &&
  qScale == rhs.qScale &&
  sigmoidGate == rhs.sigmoidGate &&
  gateLowerBound == rhs.gateLowerBound &&
  sigmoidBeta == rhs.sigmoidBeta &&
  softplusGate == rhs.softplusGate &&
  reflections == rhs.reflections &&
  logDecay == rhs.logDecay &&
  channelDecay == rhs.channelDecay &&
  blocked == rhs.blocked;
}

std::size_t std::hash<GatedDeltaDescriptor>::operator()(const GatedDeltaDescriptor& hash) const noexcept {
  using namespace ccv::nnc::mfa::hash;
  std::size_t seed = 0;
  seed = combine_64(seed, pack_64(simd::uint2 { hash.batchSize, hash.loadM ? 0 : hash.sequenceLength }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.keyHeadCount, hash.valueHeadCount }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.keyDim, hash.valueDim }));
  seed = combine_64(seed, hash.stateCheckpointCount);
  seed = combine_64(seed, hash.inputMemoryPrecision.value);
  seed = combine_64(seed, hash.betaMemoryPrecision.value);
  seed = combine_64(seed, hash.decayMemoryPrecision.value);
  seed = combine_64(seed, hash.reflections);
  seed = combine_64(seed, pack_64(simd::uint2 { hash.qRowStride, hash.kRowStride }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.vRowStride, hash.decayRowStride }));
  seed = combine_64(seed, hash.betaRowStride);
  seed = combine_64(seed, *(const uint32_t*)&hash.qScale);
  seed = combine_64(seed, *(const uint32_t*)&hash.gateLowerBound);
  seed = combine_64(seed, (hash.qkL2Norm ? 2 : 0) | (hash.sigmoidGate ? 4 : 0) | (hash.sigmoidBeta ? 8 : 0) | (hash.softplusGate ? 16 : 0));
  seed = combine_64(seed, hash.logDecay ? 1 : 0);
  seed = combine_64(seed, hash.channelDecay ? 1 : 0);
  seed = combine_64(seed, hash.loadM ? 1 : 0);
  seed = combine_64(seed, hash.blocked ? 1 : 0);
  return seed;
}

std::pair<GatedDeltaKernelDescriptor, PipelineValue<GatedDeltaKernel> *> GatedDeltaDescriptor::findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<GatedDeltaKernelDescriptor, std::unique_ptr<GatedDeltaKernel>>* const libraryCache) const noexcept {
  auto createKernel =
  [=](GatedDeltaKernelDescriptor descriptor) -> GatedDeltaKernel* {
    auto iterator = libraryCache->find(descriptor);
    if (iterator != libraryCache->end()) {
      return iterator->second.get();
    } else {
      GatedDeltaKernel* kernel = new GatedDeltaKernel(descriptor, device);
      (*libraryCache)[descriptor] = std::unique_ptr<GatedDeltaKernel>(kernel);
      return kernel;
    }
  };

  GatedDeltaKernelDescriptor kernelDesc;
  kernelDesc.blocked = blocked;
  // Each half SIMD group loads 16 packed_half4 keys and updates two value columns.
  kernelDesc.pairedColumns = reflections > 1 && softplusGate && !stateCheckpointCount &&
    keyDim % 64 == 0 && keyDim <= 256 && valueDim % 4 == 0 && inputMemoryPrecision == GEMMOperandPrecision::FP16;
  kernelDesc.stateElementsPerLane = (uint8_t)(blocked ? keyDim / 8 : (keyDim + 31) / 32);
  kernelDesc.stateCheckpointing = stateCheckpointCount > 0;
  kernelDesc.inputMemoryPrecision = inputMemoryPrecision;
  kernelDesc.betaMemoryPrecision = betaMemoryPrecision;
  kernelDesc.decayMemoryPrecision = decayMemoryPrecision;
  kernelDesc.loadM = loadM;
  kernelDesc.channelDecay = blocked && channelDecay;
  // Four value columns per SIMD group. Wider threadgroups share each staged timestep with
  // more columns, and enough of them hide the loads of one behind the others (GLM-5.3's 64
  // heads, Dv = 128: 16 SIMD groups and 16-step blocks were fastest on M5 Ultra and M5 Max).
  // With fewer such threadgroups than cores (Qwen4's 32 value heads give 64, against M5
  // Ultra's 80), 8 SIMD groups give twice as many, and each loads its next block into
  // registers while the current one runs: on M5 Ultra 1.44 -> 0.75 ms over 2,048 steps,
  // against 0.89 ms without the prefetch. Where they fill the cores, the prefetch is slower:
  // on M5 Max (40 cores) Qwen4 takes 1.43 ms with it and 1.32 ms with 16 SIMD groups.
  // Narrower groups keep partial threadgroups small for other value dims.
  const uint8_t baseSIMDGroups = valueDim % 64 == 0 ? 16 : (valueDim % 32 == 0 ? 8 : 4);
  const uint32_t baseColumns = 4 * baseSIMDGroups;
  const uint64_t baseThreadgroups = (uint64_t)batchSize * valueHeadCount * ((valueDim + baseColumns - 1) / baseColumns);
  const bool fewThreadgroups = baseThreadgroups < dprops.coreCount;
  kernelDesc.simdGroups = blocked ? (baseSIMDGroups == 16 && fewThreadgroups ? 8 : baseSIMDGroups) : 0;
  kernelDesc.prefetch = blocked && fewThreadgroups;
  kernelDesc.timeBlock = blocked ? (kernelDesc.simdGroups >= 8 ? 16 : 8) : 0;
  if (blocked) {
    // Each staged step holds q, k, the decay, v, y and beta (see createBlockedSource). FP32
    // inputs, or 256-wide keys with per key channel decay, exceed 32 KB at 16 steps.
    const unsigned inputBytes = (unsigned)inputMemoryPrecision.size();
    // Plus the step's q and k norms.
    const unsigned stepBytes = 2 * keyDim * inputBytes + (channelDecay ? keyDim : 1) * 4 + 2 * 4 * kernelDesc.simdGroups * inputBytes + 4 + 8;
    while (kernelDesc.timeBlock > 4 && kernelDesc.timeBlock * stepBytes > device->maxThreadgroupMemoryLength())
      kernelDesc.timeBlock /= 2;
  }

  auto createPipeline =
  [=](MTL::Library* library) -> MTL::ComputePipelineState* {
    auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
    constants->setConstantValue(&batchSize, MTL::DataTypeUInt, NS::UInteger(0));
    if (!loadM)
      constants->setConstantValue(&sequenceLength, MTL::DataTypeUInt, NS::UInteger(1));
    constants->setConstantValue(&keyHeadCount, MTL::DataTypeUInt, NS::UInteger(2));
    constants->setConstantValue(&valueHeadCount, MTL::DataTypeUInt, NS::UInteger(3));
    constants->setConstantValue(&keyDim, MTL::DataTypeUInt, NS::UInteger(4));
    constants->setConstantValue(&valueDim, MTL::DataTypeUInt, NS::UInteger(5));
    constants->setConstantValue(&logDecay, MTL::DataTypeBool, NS::UInteger(6));
    const bool keyDimMultipleOf32 = (keyDim % 32) == 0;
    const bool valueDimMultipleOf4 = (valueDim % 4) == 0;
    constants->setConstantValue(&keyDimMultipleOf32, MTL::DataTypeBool, NS::UInteger(7));
    constants->setConstantValue(&valueDimMultipleOf4, MTL::DataTypeBool, NS::UInteger(8));
    if (stateCheckpointCount > 0)
      constants->setConstantValue(&stateCheckpointCount, MTL::DataTypeUInt, NS::UInteger(9));
    constants->setConstantValue(&channelDecay, MTL::DataTypeBool, NS::UInteger(10));
    constants->setConstantValue(&qRowStride, MTL::DataTypeUInt, NS::UInteger(11));
    constants->setConstantValue(&kRowStride, MTL::DataTypeUInt, NS::UInteger(12));
    constants->setConstantValue(&vRowStride, MTL::DataTypeUInt, NS::UInteger(13));
    constants->setConstantValue(&decayRowStride, MTL::DataTypeUInt, NS::UInteger(14));
    constants->setConstantValue(&betaRowStride, MTL::DataTypeUInt, NS::UInteger(15));
    constants->setConstantValue(&qkL2Norm, MTL::DataTypeBool, NS::UInteger(16));
    constants->setConstantValue(&qScale, MTL::DataTypeFloat, NS::UInteger(17));
    constants->setConstantValue(&sigmoidGate, MTL::DataTypeBool, NS::UInteger(18));
    constants->setConstantValue(&gateLowerBound, MTL::DataTypeFloat, NS::UInteger(19));
    constants->setConstantValue(&sigmoidBeta, MTL::DataTypeBool, NS::UInteger(20));
    constants->setConstantValue(&softplusGate, MTL::DataTypeBool, NS::UInteger(21));
    if (!blocked)
      constants->setConstantValue(&reflections, MTL::DataTypeUInt, NS::UInteger(22));

    NS::String* swiftName = NS::String::string("gated_delta", NS::UTF8StringEncoding);
    NS::Error* error = nil;

    auto function = NS::TransferPtr(library->newFunction(swiftName, constants.get(), &error));
    CCV_NNC_MFA_CHECK_ERROR(error);

    auto pipeline = device->newComputePipelineState(function.get(), &error);
    CCV_NNC_MFA_CHECK_ERROR(error);
    return pipeline;
  };
  GatedDeltaKernel* kernel = createKernel(kernelDesc);
  auto pipeline = NS::TransferPtr(createPipeline(kernel->library.get()));

  PipelineValue<GatedDeltaKernel>* output = new PipelineValue<GatedDeltaKernel> { kernel, pipeline };
  return std::make_pair(kernelDesc, output);
}
