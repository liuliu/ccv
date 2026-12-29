#ifndef MFA_TANHSQUAREDRELUDESCRIPTOR_HPP_
#define MFA_TANHSQUAREDRELUDESCRIPTOR_HPP_

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include "DeviceProperties.hpp"
#include "GEMMOperandPrecision.hpp"
#include "PipelineValue.hpp"

struct TanhSquaredReLUKernelDescriptor {
  bool gradient;
  uint8_t value;
  bool loadM;
  GEMMOperandPrecision memoryPrecision;
  bool operator==(const TanhSquaredReLUKernelDescriptor& rhs) const { return gradient == rhs.gradient && value == rhs.value && loadM == rhs.loadM && memoryPrecision == rhs.memoryPrecision; }
};

template<>
struct std::hash<TanhSquaredReLUKernelDescriptor> {
  std::size_t operator()(const TanhSquaredReLUKernelDescriptor& descriptor) const noexcept {
    return std::hash<int>()((int)descriptor.value | ((int)descriptor.gradient << 8) | ((int)descriptor.memoryPrecision.value << 16) | ((int)descriptor.loadM << 24));
  }
};

struct TanhSquaredReLUKernel;

// Length and the soft cap specialize the pipeline, not the kernel source.
struct TanhSquaredReLUDescriptor {
  bool gradient;
  uint8_t value;
  bool loadM;
  GEMMOperandPrecision memoryPrecision;
  uint32_t length;
  float soft_cap;

  bool operator==(const TanhSquaredReLUDescriptor& rhs) const;
  std::pair<TanhSquaredReLUKernelDescriptor, PipelineValue<TanhSquaredReLUKernel>*> findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<TanhSquaredReLUKernelDescriptor, std::unique_ptr<TanhSquaredReLUKernel>>* const libraryCache) const noexcept;
};

template<>
struct std::hash<TanhSquaredReLUDescriptor> {
  std::size_t operator()(const TanhSquaredReLUDescriptor& descriptor) const noexcept;
};

#endif
