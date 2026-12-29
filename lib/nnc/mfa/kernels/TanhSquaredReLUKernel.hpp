#ifndef MFA_TANHSQUAREDRELUKERNEL_HPP_
#define MFA_TANHSQUAREDRELUKERNEL_HPP_

#include "TanhSquaredReLUDescriptor.hpp"
#include "nnc/mfa/3rdparty/metal-cpp/Metal.hpp"
#include <string>

struct TanhSquaredReLUKernel {
  NS::SharedPtr<MTL::Library> library;
  std::string source;
  MTL::Size threadgroupSize;

  bool gradient;
  uint8_t value;
  bool loadM;
  GEMMOperandPrecision memoryPrecision;

  TanhSquaredReLUKernel(TanhSquaredReLUKernelDescriptor descriptor, MTL::Device* const device);

private:
  std::string createSource() const noexcept;
  std::string createConstants() const noexcept;
};

#endif
