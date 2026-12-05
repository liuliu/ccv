#ifndef MFA_GATEDRESIDUALDESCRIPTOR_HPP_
#define MFA_GATEDRESIDUALDESCRIPTOR_HPP_

#include <functional>
#include <memory>
#include <simd/simd.h>
#include <string>
#include <unordered_map>
#include <utility>
#include "DeviceProperties.hpp"
#include "GEMMOperandPrecision.hpp"
#include "PipelineValue.hpp"

// The library holds the few-rows mix (the normalizations, the write gate and the down and
// write-gate projections) and gate (the up projection and the mean over streams), and for many rows
// the normalization the down GEMM reads and the tail, the mean over streams the up GEMM's logits
// gate.
struct GatedResidualKernelDescriptor {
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
  // The rows a threadgroup of the few-rows mix takes, 1, 2 or 4; of the split mix, every row.
  uint32_t mixRows;
  // The rows a threadgroup of the gate takes: a power of two up to 32 / count, no more than the rows.
  uint32_t gateRows;
  // A few rows' mix split by stream (gated_residual_mix_split), which the gate sums.
  bool splitMix;
  bool operator==(const GatedResidualKernelDescriptor& rhs) const {
    return blockPrecision == rhs.blockPrecision && outputPrecision == rhs.outputPrecision &&
      downPrecision == rhs.downPrecision && upPrecision == rhs.upPrecision &&
      writeGatePrecision == rhs.writeGatePrecision && downQuantized == rhs.downQuantized &&
      upQuantized == rhs.upQuantized && writeGateQuantized == rhs.writeGateQuantized &&
      hasWriteGate == rhs.hasWriteGate && hasUpdate == rhs.hasUpdate &&
      rank == rhs.rank && count == rhs.count && mixRows == rhs.mixRows && gateRows == rhs.gateRows &&
      splitMix == rhs.splitMix;
  }
};

template<>
struct std::hash<GatedResidualKernelDescriptor> {
  std::size_t operator()(const GatedResidualKernelDescriptor& descriptor) const noexcept {
    return std::hash<uint64_t>()((uint64_t)descriptor.blockPrecision.value |
      ((uint64_t)descriptor.outputPrecision.value << 4) | ((uint64_t)descriptor.downPrecision.value << 8) |
      ((uint64_t)descriptor.upPrecision.value << 12) | ((uint64_t)descriptor.downQuantized << 16) |
      ((uint64_t)descriptor.upQuantized << 17) | ((uint64_t)descriptor.hasWriteGate << 18) |
      ((uint64_t)descriptor.hasUpdate << 19) |
      ((uint64_t)descriptor.mixRows << 20) | ((uint64_t)descriptor.count << 24) |
      ((uint64_t)descriptor.writeGatePrecision.value << 29) | ((uint64_t)descriptor.writeGateQuantized << 33) |
      ((uint64_t)descriptor.gateRows << 34) | ((uint64_t)descriptor.rank << 40) |
      ((uint64_t)descriptor.splitMix << 52));
  }
};

struct GatedResidualKernel;

struct GatedResidualDescriptor {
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
  uint32_t mixRows;
  uint32_t gateRows;
  bool splitMix;
  // Function constants of the pipeline. The rows are bound at encode time.
  uint32_t channels;
  float epsilon;
  float scale;
  // The pipeline's kernel.
  enum Kind : uint8_t { gate, mix, normalize, tail } kind;

  bool operator==(const GatedResidualDescriptor& rhs) const;
  std::pair<GatedResidualKernelDescriptor, PipelineValue<GatedResidualKernel>*> findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<GatedResidualKernelDescriptor, std::unique_ptr<GatedResidualKernel>>* const libraryCache) const noexcept;
};

template<>
struct std::hash<GatedResidualDescriptor> {
  std::size_t operator()(const GatedResidualDescriptor& descriptor) const noexcept;
};

#endif
