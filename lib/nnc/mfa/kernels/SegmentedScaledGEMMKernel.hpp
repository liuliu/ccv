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

  // Expanded quadrant-folded FTQ pair table size (0x10400 ushorts; only the 2048 entries at 0 and 0x10000 are read).
  static constexpr size_t kFTQFoldTableBytes = 0x10400 * sizeof(uint16_t);

  SegmentedScaledGEMMKernel(SegmentedScaledGEMMKernelDescriptor descriptor, MTL::Device* const device);

  uint16_t threadgroupSize(MTL::ComputePipelineState* const pipelineState) const noexcept;
  uint32_t maxTileRecords(uint32_t originalM, uint32_t bincount) const noexcept;

  // Whether packed weights in this format should be decoded per tile rather than expanded into scratch, for N x K
  // weights per expert: TMCQ and static-rate FTQ register tiles need N % 64 and K % 64, every other packed format
  // N % 256 and K % 256. Other shapes expand the selected experts to int8 rows instead.
  static bool fusesPackedFormat(uint32_t format, uint64_t M, uint32_t binCount, uint32_t N, uint32_t K) noexcept;
  static uint16_t registerTileRows(uint32_t format, uint64_t M, uint32_t binCount) noexcept;

  std::string createSource() const noexcept;
};

#endif
