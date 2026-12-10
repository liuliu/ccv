#ifndef NGramLookupKernel_hpp
#define NGramLookupKernel_hpp

#include "nnc/mfa/3rdparty/metal-cpp/Metal.hpp"
#include "NGramLookupDescriptor.hpp"

struct NGramLookupKernel {
  NS::SharedPtr<MTL::Library> library;

  std::string source;

  unsigned short threadgroupMemoryAllocation;

  MTL::Size threadgroupSize;

  NGramLookupOutputFormat outputFormat;

  NGramLookupMode mode;

  NGramLookupKernel(NGramLookupKernelDescriptor descriptor, MTL::Device* const device);

private:
  std::string createSource() const noexcept;
  std::string createCheckSource() const noexcept;
  std::string createConstants() const noexcept;
};

#endif
