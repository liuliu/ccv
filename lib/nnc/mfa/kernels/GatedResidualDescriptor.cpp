#include "GatedResidualDescriptor.hpp"
#include "GatedResidualKernel.hpp"
#include "../ccv_nnc_mfa_hash.hpp"
#include "../ccv_nnc_mfa_error.hpp"

bool GatedResidualDescriptor::operator==(const GatedResidualDescriptor& rhs) const {
  return blockPrecision == rhs.blockPrecision &&
    outputPrecision == rhs.outputPrecision &&
    downPrecision == rhs.downPrecision &&
    upPrecision == rhs.upPrecision &&
    writeGatePrecision == rhs.writeGatePrecision &&
    downQuantized == rhs.downQuantized &&
    upQuantized == rhs.upQuantized &&
    writeGateQuantized == rhs.writeGateQuantized &&
    hasWriteGate == rhs.hasWriteGate &&
    hasUpdate == rhs.hasUpdate &&
    rank == rhs.rank &&
    count == rhs.count &&
    mixRows == rhs.mixRows &&
    gateRows == rhs.gateRows &&
    splitMix == rhs.splitMix &&
    channels == rhs.channels &&
    epsilon == rhs.epsilon &&
    scale == rhs.scale &&
    kind == rhs.kind;
}

std::size_t std::hash<GatedResidualDescriptor>::operator()(const GatedResidualDescriptor& hash) const noexcept {
  using namespace ccv::nnc::mfa::hash;
  std::size_t seed = 0;
  seed = combine_64(seed, pack_64(simd::uint2 { (unsigned int)hash.blockPrecision.value | ((unsigned int)hash.outputPrecision.value << 8) | ((unsigned int)hash.downPrecision.value << 16) | ((unsigned int)hash.upPrecision.value << 24), (unsigned int)hash.downQuantized | ((unsigned int)hash.upQuantized << 1) | ((unsigned int)hash.hasWriteGate << 2) | ((unsigned int)hash.hasUpdate << 3) | ((unsigned int)hash.kind << 5) | ((unsigned int)hash.splitMix << 8) }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.rank, hash.channels }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.count | ((unsigned int)hash.writeGatePrecision.value << 16) | ((unsigned int)hash.writeGateQuantized << 24), hash.mixRows | (hash.gateRows << 16) }));
  seed = combine_64(seed, pack_64(simd::uint2 { uint32_t(std::hash<float>{}(hash.epsilon)), uint32_t(std::hash<float>{}(hash.scale)) }));
  return seed;
}

std::pair<GatedResidualKernelDescriptor, PipelineValue<GatedResidualKernel>*> GatedResidualDescriptor::findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<GatedResidualKernelDescriptor, std::unique_ptr<GatedResidualKernel>>* const libraryCache) const noexcept {
  auto createKernel =
  [=](GatedResidualKernelDescriptor descriptor) -> GatedResidualKernel* {
    auto iterator = libraryCache->find(descriptor);
    if (iterator != libraryCache->end()) {
      return iterator->second.get();
    } else {
      GatedResidualKernel* kernel = new GatedResidualKernel(descriptor, device);
      (*libraryCache)[descriptor] = std::unique_ptr<GatedResidualKernel>(kernel);
      return kernel;
    }
  };

  const GatedResidualKernelDescriptor kernelDesc = { blockPrecision, outputPrecision, downPrecision, upPrecision, writeGatePrecision, downQuantized, upQuantized, writeGateQuantized, hasWriteGate, hasUpdate, rank, count, mixRows, gateRows, splitMix };

  auto createPipeline =
  [=](MTL::Library* library) -> MTL::ComputePipelineState* {
    auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
    constants->setConstantValue(&channels, MTL::DataTypeUInt, NS::UInteger(0));
    constants->setConstantValue(&epsilon, MTL::DataTypeFloat, NS::UInteger(1));
    constants->setConstantValue(&scale, MTL::DataTypeFloat, NS::UInteger(2));

    NS::String* swiftName = NS::String::string(kind == mix ? (splitMix ? "gated_residual_mix_split" : "gated_residual_mix") : (kind == normalize ? "gated_residual_normalize" : (kind == tail ? "gated_residual_tail" : "gated_residual_gate")), NS::UTF8StringEncoding);
    NS::Error* error = nil;
    auto function = NS::TransferPtr(library->newFunction(swiftName, constants.get(), &error));
    CCV_NNC_MFA_CHECK_ERROR(error);

    auto pipeline = device->newComputePipelineState(function.get(), &error);
    CCV_NNC_MFA_CHECK_ERROR(error);
    return pipeline;
  };
  GatedResidualKernel* kernel = createKernel(kernelDesc);
  auto pipeline = NS::TransferPtr(createPipeline(kernel->library.get()));

  PipelineValue<GatedResidualKernel>* output = new PipelineValue<GatedResidualKernel> { kernel, pipeline };
  return std::make_pair(kernelDesc, output);
}
