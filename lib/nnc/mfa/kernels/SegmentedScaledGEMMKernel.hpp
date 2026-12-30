#ifndef SEGMENTEDSCALEDGEMMKERNEL_HPP
#define SEGMENTEDSCALEDGEMMKERNEL_HPP

#include <string>
#include "GEMMOperandPrecision.hpp"
#include "nnc/mfa/3rdparty/metal-cpp/Metal.hpp"
#include <simd/simd.h>

struct SegmentedScaledGEMMKernelDescriptor;

struct SegmentedScaledGEMMKernel {
  simd::ushort3 blockDimensions;
  uint16_t executionSIMDGroups;
  GEMMOperandPrecision ioPrecision;
  bool useBias;
  bool loadM;
  uint32_t format = 0;

  NS::SharedPtr<MTL::Library> library;
  NS::SharedPtr<MTL::ComputePipelineState> foldTablePipeline;
  std::string source;

  // FTQ addresses two 1024-entry ranges at 0 and 0x10000. COSET64 indexes the first 65536 entries by state.
  static constexpr size_t kFTQFoldTableBytes = 0x10400 * sizeof(uint16_t);

  SegmentedScaledGEMMKernel(SegmentedScaledGEMMKernelDescriptor descriptor, MTL::Device* const device);

  uint16_t threadgroupSize(MTL::ComputePipelineState* const pipelineState) const noexcept;
  MTL::Size foldTableGridSize() const noexcept;
  uint32_t maxTileRecords(uint32_t originalM, uint32_t bincount) const noexcept;

  static bool usesRegisterTiles(uint32_t format) noexcept;
  static bool supportsPackedShape(uint32_t format, uint32_t N, uint32_t K) noexcept;
  // Other shapes expand the selected experts to int8 rows.
  static bool fusesPackedFormat(uint32_t format, uint64_t M, uint32_t binCount, uint32_t N, uint32_t K) noexcept;
  static uint16_t registerTileRows(uint32_t format, uint64_t M, uint32_t binCount) noexcept;

  std::string createSource() const noexcept;
};

#endif
