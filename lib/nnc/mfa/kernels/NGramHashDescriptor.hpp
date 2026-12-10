#ifndef MFA_NGRAMHASHDESCRIPTOR_HPP_
#define MFA_NGRAMHASHDESCRIPTOR_HPP_

#include <functional>
#include <simd/simd.h>
#include <utility>
#include "DeviceProperties.hpp"
#include "PipelineValue.hpp"

struct NGramHashKernelDescriptor {
  uint32_t ngram;
  constexpr bool operator==(const NGramHashKernelDescriptor& rhs) const { return ngram == rhs.ngram; }
};

template<>
struct std::hash<NGramHashKernelDescriptor>
{
  std::size_t operator()(const NGramHashKernelDescriptor& hash) const noexcept { return (size_t)hash.ngram; }
};

struct NGramHashKernel;

struct NGramHashDescriptor {
  // The longest n-gram: the kernel unrolls over the tokens before each one.
  uint32_t ngram;
  // Function constants of the pipeline.
  uint32_t headsPerNGram;
  int32_t endOfSequence;
  uint32_t layers;
  uint32_t stateCheckpointCount;
  // The token map's size, 0 without one.
  uint32_t vocabulary;
  bool hasContextOut;

  bool operator==(const NGramHashDescriptor& rhs) const;

  std::pair<NGramHashKernelDescriptor, PipelineValue<NGramHashKernel>*> findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<NGramHashKernelDescriptor, std::unique_ptr<NGramHashKernel>>* const libraryCache) const noexcept;
};

template<>
struct std::hash<NGramHashDescriptor>
{
  std::size_t operator()(const NGramHashDescriptor& hash) const noexcept;
};

#endif
