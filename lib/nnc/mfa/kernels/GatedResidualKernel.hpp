#ifndef MFA_GATEDRESIDUALKERNEL_HPP_
#define MFA_GATEDRESIDUALKERNEL_HPP_

#include "GatedResidualDescriptor.hpp"
#include "nnc/mfa/3rdparty/metal-cpp/Metal.hpp"
#include <string>

struct GatedResidualKernel {
  NS::SharedPtr<MTL::Library> library;
  std::string source;
  // Every kernel's threadgroups.
  MTL::Size threadgroupSize;
  // The gate's tiles.
  MTL::Size gateThreadgroupSize;
  uint32_t rowsPerThreadgroup;
  uint32_t lanesPerChannel;
  uint32_t channelsPerThreadgroup;
  // The few-rows mix: a threadgroup takes one projection row of mixRows rows.
  uint32_t mixRows;
  // One row's mix split by stream: a threadgroup takes splitRows projection rows of one stream.
  bool splitMix;
  uint32_t splitRows;
  MTL::Size splitThreadgroupSize;

  GEMMOperandPrecision blockPrecision;
  GEMMOperandPrecision outputPrecision;
  GEMMOperandPrecision downPrecision;
  GEMMOperandPrecision upPrecision;
  GEMMOperandPrecision writeGatePrecision;
  bool downQuantized;
  bool upQuantized;
  bool writeGateQuantized;
  bool hasWriteGate;
  bool hasUpdate;
  uint32_t rank;
  uint32_t count;

  GatedResidualKernel(GatedResidualKernelDescriptor descriptor, MTL::Device* const device);

private:
  std::string createSource() const noexcept;
  std::string createConstants() const noexcept;
};

#endif
