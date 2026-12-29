#ifndef GatedDeltaKernel_hpp
#define GatedDeltaKernel_hpp

#include "nnc/mfa/3rdparty/metal-cpp/Metal.hpp"
#include "GatedDeltaDescriptor.hpp"
#include <simd/simd.h>

struct GatedDeltaKernel {
  NS::SharedPtr<MTL::Library> library;

  std::string source;

  unsigned short threadgroupMemoryAllocation;

  MTL::Size threadgroupSize;

  uint8_t stateElementsPerLane;

  bool stateCheckpointing;

  GEMMOperandPrecision inputMemoryPrecision;

  GEMMOperandPrecision betaMemoryPrecision;

  GEMMOperandPrecision decayMemoryPrecision;

  bool loadM;

  bool blocked;

  bool channelDecay;

  uint8_t timeBlock;

  uint8_t simdGroups;

  bool prefetch;

  /// Value columns per threadgroup; the grid's y dimension covers the value dim with these.
  unsigned short columnsPerThreadgroup;

  GatedDeltaKernel(GatedDeltaKernelDescriptor descriptor, MTL::Device* const device);

private:
  unsigned short createThreadgroupMemoryAllocation() const noexcept;
  std::string createSource(bool pairedColumns) const noexcept;
  std::string createBlockedSource() const noexcept;
};

#endif
