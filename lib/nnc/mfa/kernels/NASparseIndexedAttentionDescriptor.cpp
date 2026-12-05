#include "NASparseIndexedAttentionDescriptor.hpp"
#include "NASparseIndexedAttentionKernel.hpp"
#include "NASparseIndexedAttentionKernelDescriptor.hpp"
#include "../ccv_nnc_mfa_error.hpp"
#include "../ccv_nnc_mfa_hash.hpp"
#include <simd/simd.h>

bool NASparseIndexedAttentionDescriptor::operator==(const NASparseIndexedAttentionDescriptor& rhs) const {
  return
  memoryPrecision == rhs.memoryPrecision &&
  attentionSinks == rhs.attentionSinks &&
  (loadM || T == rhs.T) &&
  (loadRows ||
    (denseRows == rhs.denseRows &&
     sparseRows == rhs.sparseRows)) &&
  loadM == rhs.loadM &&
  loadK == rhs.loadK &&
  loadRows == rhs.loadRows &&
  H == rhs.H &&
  (loadK ? (K == 0) == (rhs.K == 0) : K == rhs.K) &&
  valueOffset == rhs.valueOffset &&
  rowStride == rhs.rowStride &&
  kvGroup == rhs.kvGroup &&
  kvHeadStride == rhs.kvHeadStride &&
  isCausal == rhs.isCausal &&
  slidingWindow == rhs.slidingWindow &&
  blockSize == rhs.blockSize &&
  sinkHeadStride == rhs.sinkHeadStride &&
  scale == rhs.scale &&
  variant == rhs.variant;
}

std::size_t std::hash<NASparseIndexedAttentionDescriptor>::operator()(const NASparseIndexedAttentionDescriptor& hash) const noexcept {
  using namespace ccv::nnc::mfa::hash;
  std::size_t seed = 0;
  seed = combine_32(seed, (hash.loadM ? 1 : 0) | (hash.loadK ? 2 : 0));
  seed = combine_64(seed, pack_64(simd::uint2 { (unsigned int)hash.memoryPrecision.value, hash.loadM ? 0 : hash.T }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.loadRows ? 0 : hash.denseRows, hash.loadRows ? 0 : hash.sparseRows }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.H, hash.loadK ? (hash.K == 0 ? 1u : 0u) : hash.K }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.valueOffset, hash.rowStride }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.kvGroup, hash.kvHeadStride }));
  seed = combine_64(seed, pack_64(simd::uint2 { hash.sinkHeadStride, hash.isCausal ? 1u : 0u }));
  seed = combine_32(seed, hash.slidingWindow);
  seed = combine_32(seed, hash.blockSize);
  seed = combine_32(seed, pack_32(simd::ushort2 { (unsigned short)((hash.attentionSinks ? 1 : 0) | (hash.loadRows ? 2 : 0)), (unsigned short)hash.variant }));
  seed = combine_32(seed, uint32_t(std::hash<float>{}(hash.scale)));
  return seed;
}

std::pair<NASparseIndexedAttentionKernelDescriptor, PipelineValue<NASparseIndexedAttentionKernel> *> NASparseIndexedAttentionDescriptor::findKernel(MTL::Device *const device, const DeviceProperties &dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<NASparseIndexedAttentionKernelDescriptor, std::unique_ptr<NASparseIndexedAttentionKernel>> *const libraryCache) const noexcept {
  auto createKernel =
  [=](NASparseIndexedAttentionKernelDescriptor descriptor) -> NASparseIndexedAttentionKernel* {
    auto iterator = libraryCache->find(descriptor);
    if (iterator != libraryCache->end()) {
      return iterator->second.get();
    } else {
      NASparseIndexedAttentionKernel* kernel = new NASparseIndexedAttentionKernel(descriptor, device);
      (*libraryCache)[descriptor] = std::unique_ptr<NASparseIndexedAttentionKernel>(kernel);
      return kernel;
    }
  };

  NASparseIndexedAttentionKernelDescriptor kernelDesc;
  kernelDesc.memoryPrecision = memoryPrecision;
  kernelDesc.attentionSinks = attentionSinks;
  kernelDesc.denseOnly = K == 0;
  kernelDesc.loadRows = loadRows;
  kernelDesc.loadM = loadM;
  kernelDesc.loadK = loadK;
  kernelDesc.variant = variant;

  auto createPipeline =
  [=](MTL::Library* library, const char* functionName) -> MTL::ComputePipelineState* {
    auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
    if (!loadM)
      constants->setConstantValue(&T, MTL::DataTypeUInt, NS::UInteger(0));
    if (!loadRows) {
      constants->setConstantValue(&denseRows, MTL::DataTypeUInt, NS::UInteger(1));
      constants->setConstantValue(&sparseRows, MTL::DataTypeUInt, NS::UInteger(2));
    }
    constants->setConstantValue(&H, MTL::DataTypeUInt, NS::UInteger(3));
    if (!loadK)
      constants->setConstantValue(&K, MTL::DataTypeUInt, NS::UInteger(4));
    constants->setConstantValue(&isCausal, MTL::DataTypeBool, NS::UInteger(5));
    constants->setConstantValue(&sinkHeadStride, MTL::DataTypeUInt, NS::UInteger(6));
    constants->setConstantValue(&scale, MTL::DataTypeFloat, NS::UInteger(7));
    constants->setConstantValue(&slidingWindow, MTL::DataTypeUInt, NS::UInteger(8));
    constants->setConstantValue(&blockSize, MTL::DataTypeUInt, NS::UInteger(9));
    if (variant == NASparseIndexedAttentionVariant::GroupedD256) {
      constants->setConstantValue(&valueOffset, MTL::DataTypeUInt, NS::UInteger(10));
      constants->setConstantValue(&rowStride, MTL::DataTypeUInt, NS::UInteger(11));
      constants->setConstantValue(&kvGroup, MTL::DataTypeUInt, NS::UInteger(12));
      constants->setConstantValue(&kvHeadStride, MTL::DataTypeUInt, NS::UInteger(13));
    }
    NS::String* swiftName = NS::String::string(functionName, NS::UTF8StringEncoding);
    NS::Error* error = nil;
    auto function = NS::TransferPtr(library->newFunction(swiftName, constants.get(), &error));
    CCV_NNC_MFA_CHECK_ERROR(error);
    auto descriptor = NS::TransferPtr(MTL::ComputePipelineDescriptor::alloc()->init());
    descriptor->setComputeFunction(function.get());
    auto pipeline = device->newComputePipelineState(descriptor.get(), MTL::PipelineOptionNone, nullptr, &error);
    CCV_NNC_MFA_CHECK_ERROR(error);
    return pipeline;
  };

  NASparseIndexedAttentionKernel* kernel = createKernel(kernelDesc);
  const bool twoPass = variant == NASparseIndexedAttentionVariant::Threadgroup64TwoPass;
  auto pipeline = NS::TransferPtr(createPipeline(kernel->library.get(), twoPass ? "sparse_indexed_attention_probabilities" : "sparse_indexed_attention"));

  PipelineValue<NASparseIndexedAttentionKernel>* output = new PipelineValue<NASparseIndexedAttentionKernel> { kernel, pipeline };
  if (twoPass)
    output->second = NS::TransferPtr(createPipeline(kernel->library.get(), "sparse_indexed_attention_values"));
  return std::make_pair(kernelDesc, output);
}
