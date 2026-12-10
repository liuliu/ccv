#ifndef NGramHashKernel_hpp
#define NGramHashKernel_hpp

#include "nnc/mfa/3rdparty/metal-cpp/Metal.hpp"
#include "NGramHashDescriptor.hpp"

struct NGramHashKernel {
  NS::SharedPtr<MTL::Library> library;

  std::string source;

  unsigned short threadgroupMemoryAllocation;

  MTL::Size threadgroupSize;

  uint32_t ngram;

  NGramHashKernel(NGramHashKernelDescriptor descriptor, MTL::Device* const device);

private:
  std::string createSource() const noexcept;
  std::string createConstants() const noexcept;
};

#endif
