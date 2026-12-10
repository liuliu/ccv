#ifndef MFA_NGRAMLOOKUPDESCRIPTOR_HPP_
#define MFA_NGRAMLOOKUPDESCRIPTOR_HPP_

#include <functional>
#include <simd/simd.h>
#include <utility>
#include "DeviceProperties.hpp"
#include "PipelineValue.hpp"

enum class NGramLookupOutputFormat : uint8_t {
  FP32 = 0,
  FP16 = 1,
  BF16 = 2,
};

enum class NGramLookupMode : uint8_t {
  // Decodes the table's rows at the row indices.
  Indexed = 0,
  // Decodes the table's rows in order: they were staged.
  Staged = 1,
  // Compares the staged row IDs with the rows; it decodes nothing, so its output format is FP32.
  Check = 2,
};

struct NGramLookupKernelDescriptor {
  NGramLookupOutputFormat outputFormat;
  NGramLookupMode mode;
  constexpr bool operator==(const NGramLookupKernelDescriptor& rhs) const { return outputFormat == rhs.outputFormat && mode == rhs.mode; }
};

template<>
struct std::hash<NGramLookupKernelDescriptor>
{
  std::size_t operator()(const NGramLookupKernelDescriptor& hash) const noexcept { return (size_t)hash.outputFormat * 4 + (size_t)hash.mode; }
};

struct NGramLookupKernel;

struct NGramLookupDescriptor {
  NGramLookupOutputFormat outputFormat;
  NGramLookupMode mode;
  // Function constants of the pipeline.
  uint32_t headDim;
  uint32_t totalRows;

  bool operator==(const NGramLookupDescriptor& rhs) const;

  std::pair<NGramLookupKernelDescriptor, PipelineValue<NGramLookupKernel>*> findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<NGramLookupKernelDescriptor, std::unique_ptr<NGramLookupKernel>>* const libraryCache) const noexcept;
};

template<>
struct std::hash<NGramLookupDescriptor>
{
  std::size_t operator()(const NGramLookupDescriptor& hash) const noexcept;
};

#endif
