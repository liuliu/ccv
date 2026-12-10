#include "NGramHashDescriptor.hpp"
#include "NGramHashKernel.hpp"
#include "../ccv_nnc_mfa_error.hpp"
#include "../ccv_nnc_mfa_hash.hpp"

bool NGramHashDescriptor::operator==(const NGramHashDescriptor& rhs) const {
  return ngram == rhs.ngram && headsPerNGram == rhs.headsPerNGram && endOfSequence == rhs.endOfSequence &&
    layers == rhs.layers && stateCheckpointCount == rhs.stateCheckpointCount && vocabulary == rhs.vocabulary &&
    hasContextOut == rhs.hasContextOut;
}

std::size_t std::hash<NGramHashDescriptor>::operator()(const NGramHashDescriptor& hash) const noexcept {
  using namespace ccv::nnc::mfa::hash;
  std::size_t seed = 0;
  seed = combine_64(seed, pack_64(simd::uint2 { hash.ngram, hash.headsPerNGram }));
  seed = combine_64(seed, pack_64(simd::uint2 { (uint32_t)hash.endOfSequence, hash.layers }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.stateCheckpointCount, hash.vocabulary }));
  seed = combine_32(seed, (uint32_t)hash.hasContextOut);
  return seed;
}

std::pair<NGramHashKernelDescriptor, PipelineValue<NGramHashKernel>*> NGramHashDescriptor::findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<NGramHashKernelDescriptor, std::unique_ptr<NGramHashKernel>>* const libraryCache) const noexcept {
  auto createKernel =
  [=](NGramHashKernelDescriptor descriptor) -> NGramHashKernel* {
    auto iterator = libraryCache->find(descriptor);
    if (iterator != libraryCache->end()) {
      return iterator->second.get();
    }
    NGramHashKernel* kernel = new NGramHashKernel(descriptor, device);
    (*libraryCache)[descriptor] = std::unique_ptr<NGramHashKernel>(kernel);
    return kernel;
  };

  NGramHashKernelDescriptor kernelDesc;
  kernelDesc.ngram = ngram;

  auto createPipeline =
  [=](MTL::Library* library) -> MTL::ComputePipelineState* {
    const bool hasTokenMap = vocabulary > 0;
    auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
    constants->setConstantValue(&headsPerNGram, MTL::DataTypeUInt, NS::UInteger(0));
    constants->setConstantValue(&endOfSequence, MTL::DataTypeInt, NS::UInteger(1));
    constants->setConstantValue(&layers, MTL::DataTypeUInt, NS::UInteger(2));
    constants->setConstantValue(&stateCheckpointCount, MTL::DataTypeUInt, NS::UInteger(3));
    constants->setConstantValue(&hasTokenMap, MTL::DataTypeBool, NS::UInteger(4));
    constants->setConstantValue(&vocabulary, MTL::DataTypeUInt, NS::UInteger(5));
    constants->setConstantValue(&hasContextOut, MTL::DataTypeBool, NS::UInteger(6));
    NS::String* swiftName = NS::String::string("ngram_hash", NS::UTF8StringEncoding);
    NS::Error* error = nil;
    auto function = NS::TransferPtr(library->newFunction(swiftName, constants.get(), &error));
    CCV_NNC_MFA_CHECK_ERROR(error);
    auto pipeline = device->newComputePipelineState(function.get(), &error);
    CCV_NNC_MFA_CHECK_ERROR(error);
    return pipeline;
  };
  NGramHashKernel* kernel = createKernel(kernelDesc);
  auto pipeline = NS::TransferPtr(createPipeline(kernel->library.get()));

  PipelineValue<NGramHashKernel>* output = new PipelineValue<NGramHashKernel> { kernel, pipeline };
  return std::make_pair(kernelDesc, output);
}
