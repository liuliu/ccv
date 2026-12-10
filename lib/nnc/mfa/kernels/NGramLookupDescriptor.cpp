#include "NGramLookupDescriptor.hpp"
#include "NGramLookupKernel.hpp"
#include "../ccv_nnc_mfa_error.hpp"
#include "../ccv_nnc_mfa_hash.hpp"

bool NGramLookupDescriptor::operator==(const NGramLookupDescriptor& rhs) const {
  return outputFormat == rhs.outputFormat && mode == rhs.mode && headDim == rhs.headDim && totalRows == rhs.totalRows;
}

std::size_t std::hash<NGramLookupDescriptor>::operator()(const NGramLookupDescriptor& hash) const noexcept {
  using namespace ccv::nnc::mfa::hash;
  std::size_t seed = 0;
  seed = combine_64(seed, pack_64(simd::uint2 { (uint32_t)hash.outputFormat, (uint32_t)hash.mode }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.headDim, hash.totalRows }));
  return seed;
}

std::pair<NGramLookupKernelDescriptor, PipelineValue<NGramLookupKernel>*> NGramLookupDescriptor::findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<NGramLookupKernelDescriptor, std::unique_ptr<NGramLookupKernel>>* const libraryCache) const noexcept {
  auto createKernel =
  [=](NGramLookupKernelDescriptor descriptor) -> NGramLookupKernel* {
    auto iterator = libraryCache->find(descriptor);
    if (iterator != libraryCache->end()) {
      return iterator->second.get();
    }
    NGramLookupKernel* kernel = new NGramLookupKernel(descriptor, device);
    (*libraryCache)[descriptor] = std::unique_ptr<NGramLookupKernel>(kernel);
    return kernel;
  };

  NGramLookupKernelDescriptor kernelDesc;
  kernelDesc.outputFormat = outputFormat;
  kernelDesc.mode = mode;

  auto createPipeline =
  [=](MTL::Library* library) -> MTL::ComputePipelineState* {
    auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
    if (mode != NGramLookupMode::Check) {
      constants->setConstantValue(&headDim, MTL::DataTypeUInt, NS::UInteger(0));
      constants->setConstantValue(&totalRows, MTL::DataTypeUInt, NS::UInteger(1));
    }
    NS::String* swiftName = NS::String::string(mode == NGramLookupMode::Check ? "ngram_lookup_check" : "ngram_lookup", NS::UTF8StringEncoding);
    NS::Error* error = nil;
    auto function = NS::TransferPtr(library->newFunction(swiftName, constants.get(), &error));
    CCV_NNC_MFA_CHECK_ERROR(error);
    auto pipeline = device->newComputePipelineState(function.get(), &error);
    CCV_NNC_MFA_CHECK_ERROR(error);
    return pipeline;
  };
  NGramLookupKernel* kernel = createKernel(kernelDesc);
  auto pipeline = NS::TransferPtr(createPipeline(kernel->library.get()));

  PipelineValue<NGramLookupKernel>* output = new PipelineValue<NGramLookupKernel> { kernel, pipeline };
  return std::make_pair(kernelDesc, output);
}
