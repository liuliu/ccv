#include "RMSNormGatedDescriptor.hpp"
#include "RMSNormGatedKernel.hpp"
#include "../ccv_nnc_mfa_error.hpp"
#include "../ccv_nnc_mfa_hash.hpp"

static bool _rmsnorm_gated_descriptor_equals(const float epsilon, const GEMMOperandPrecision a_precision, const GEMMOperandPrecision gate_precision, const GEMMOperandPrecision scale_precision, const uint32_t column_count, const bool sigmoid_gate, const uint32_t gate_group_rows, const uint32_t gate_group_stride, const float rhs_epsilon, const GEMMOperandPrecision rhs_a_precision, const GEMMOperandPrecision rhs_gate_precision, const GEMMOperandPrecision rhs_scale_precision, const uint32_t rhs_column_count, const bool rhs_sigmoid_gate, const uint32_t rhs_gate_group_rows, const uint32_t rhs_gate_group_stride)
{
  return epsilon == rhs_epsilon &&
    a_precision == rhs_a_precision &&
    gate_precision == rhs_gate_precision &&
    scale_precision == rhs_scale_precision &&
    column_count == rhs_column_count &&
    sigmoid_gate == rhs_sigmoid_gate &&
    gate_group_rows == rhs_gate_group_rows &&
    gate_group_stride == rhs_gate_group_stride;
}

bool RMSNormGatedKernelDescriptor::operator==(const RMSNormGatedKernelDescriptor& rhs) const {
  return _rmsnorm_gated_descriptor_equals(epsilon, aPrecision, gatePrecision, scalePrecision, columnCount, sigmoidGate, gateGroupRows, gateGroupStride, rhs.epsilon, rhs.aPrecision, rhs.gatePrecision, rhs.scalePrecision, rhs.columnCount, rhs.sigmoidGate, rhs.gateGroupRows, rhs.gateGroupStride);
}

bool RMSNormGatedDescriptor::operator==(const RMSNormGatedDescriptor& rhs) const {
  return scaleRows == rhs.scaleRows && normAfterGate == rhs.normAfterGate && _rmsnorm_gated_descriptor_equals(epsilon, aPrecision, gatePrecision, scalePrecision, columnCount, sigmoidGate, gateGroupRows, gateGroupStride, rhs.epsilon, rhs.aPrecision, rhs.gatePrecision, rhs.scalePrecision, rhs.columnCount, rhs.sigmoidGate, rhs.gateGroupRows, rhs.gateGroupStride);
}

static std::size_t _rmsnorm_gated_descriptor_hash(const float epsilon, const GEMMOperandPrecision a_precision, const GEMMOperandPrecision gate_precision, const GEMMOperandPrecision scale_precision, const uint32_t column_count, const bool sigmoid_gate, const uint32_t gate_group_rows, const uint32_t gate_group_stride) noexcept {
  using namespace ccv::nnc::mfa::hash;
  std::size_t seed = 0;
  seed = combine_64(seed, pack_64(simd::uint2 { (unsigned int)a_precision.value, (unsigned int)gate_precision.value }));
  seed = combine_64(seed, pack_64(simd::uint2 { (unsigned int)scale_precision.value, column_count }));
  seed = combine_32(seed, *reinterpret_cast<const uint32_t*>(&epsilon));
  seed = combine_32(seed, sigmoid_gate ? 1 : 0);
  seed = combine_64(seed, pack_64(simd::uint2 { gate_group_rows, gate_group_stride }));
  return seed;
}

std::size_t std::hash<RMSNormGatedKernelDescriptor>::operator()(const RMSNormGatedKernelDescriptor& hash) const noexcept {
  return _rmsnorm_gated_descriptor_hash(hash.epsilon, hash.aPrecision, hash.gatePrecision, hash.scalePrecision, hash.columnCount, hash.sigmoidGate, hash.gateGroupRows, hash.gateGroupStride);
}

std::size_t std::hash<RMSNormGatedDescriptor>::operator()(const RMSNormGatedDescriptor& hash) const noexcept {
  using namespace ccv::nnc::mfa::hash;
  const auto seed = _rmsnorm_gated_descriptor_hash(hash.epsilon, hash.aPrecision, hash.gatePrecision, hash.scalePrecision, hash.columnCount, hash.sigmoidGate, hash.gateGroupRows, hash.gateGroupStride);
  return combine_32(combine_32(seed, hash.scaleRows), hash.normAfterGate);
}

std::pair<RMSNormGatedKernelDescriptor, PipelineValue<RMSNormGatedKernel>*> RMSNormGatedDescriptor::findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<RMSNormGatedKernelDescriptor, std::unique_ptr<RMSNormGatedKernel>>* const libraryCache) const noexcept {
  (void)dprops;
  (void)binaryArchivesToRead;
  (void)binaryArchiveToWrite;
  (void)pathToWrite;

  RMSNormGatedKernelDescriptor kernelDesc = {
    .epsilon = epsilon,
    .aPrecision = aPrecision,
    .gatePrecision = gatePrecision,
    .scalePrecision = scalePrecision,
    .columnCount = columnCount,
    .sigmoidGate = sigmoidGate,
    .gateGroupRows = gateGroupRows,
    .gateGroupStride = gateGroupStride,
  };

  auto createKernel =
  [=](RMSNormGatedKernelDescriptor descriptor) -> RMSNormGatedKernel* {
    auto iterator = libraryCache->find(descriptor);
    if (iterator != libraryCache->end()) {
      return iterator->second.get();
    } else {
      RMSNormGatedKernel* kernel = new RMSNormGatedKernel(descriptor, device);
      (*libraryCache)[descriptor] = std::unique_ptr<RMSNormGatedKernel>(kernel);
      return kernel;
    }
  };

  auto createPipeline =
  [=](MTL::Library* library) -> MTL::ComputePipelineState* {
    NS::String* swiftName = NS::String::string("rmsnorm_gated", NS::UTF8StringEncoding);
    auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
    constants->setConstantValue(&normAfterGate, MTL::DataTypeBool, NS::UInteger(0));
    constants->setConstantValue(&scaleRows, MTL::DataTypeUInt, NS::UInteger(1));
    NS::Error* error = nil;
    auto function = NS::TransferPtr(library->newFunction(swiftName, constants.get(), &error));
    CCV_NNC_MFA_CHECK_ERROR(error);

    auto pipeline = device->newComputePipelineState(function.get(), &error);
    CCV_NNC_MFA_CHECK_ERROR(error);
    return pipeline;
  };

  RMSNormGatedKernel* kernel = createKernel(kernelDesc);
  auto pipeline = NS::TransferPtr(createPipeline(kernel->library.get()));

  PipelineValue<RMSNormGatedKernel>* output = new PipelineValue<RMSNormGatedKernel> { kernel, pipeline };
  return std::make_pair(kernelDesc, output);
}
