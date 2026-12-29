#ifndef MFA_GATEDDELTADESCRIPTOR_HPP_
#define MFA_GATEDDELTADESCRIPTOR_HPP_

#include <simd/simd.h>
#include <utility>
#include "PipelineValue.hpp"
#include "DeviceProperties.hpp"
#include "GEMMOperandPrecision.hpp"

struct GatedDeltaKernelDescriptor {
  uint8_t stateElementsPerLane;
  bool stateCheckpointing;
  GEMMOperandPrecision inputMemoryPrecision;
  GEMMOperandPrecision betaMemoryPrecision;
  GEMMOperandPrecision decayMemoryPrecision;
  bool loadM;
  // Blocked kernel: SIMD groups of four value columns (eight lanes each) over timestep
  // blocks staged in threadgroup memory. stateElementsPerLane is then keyDim / 8.
  bool blocked;
  bool channelDecay;
  uint8_t timeBlock;
  uint8_t simdGroups;
  // The blocked kernel loads the next timestep block into registers while the current one runs.
  bool prefetch;
  // For multiple updates, a 16-lane group keeps a pair of value columns in registers.
  bool pairedColumns;
  constexpr bool operator==(const GatedDeltaKernelDescriptor& rhs) const { return stateElementsPerLane == rhs.stateElementsPerLane && stateCheckpointing == rhs.stateCheckpointing && inputMemoryPrecision == rhs.inputMemoryPrecision && betaMemoryPrecision == rhs.betaMemoryPrecision && decayMemoryPrecision == rhs.decayMemoryPrecision && loadM == rhs.loadM && blocked == rhs.blocked && channelDecay == rhs.channelDecay && timeBlock == rhs.timeBlock && simdGroups == rhs.simdGroups && prefetch == rhs.prefetch && pairedColumns == rhs.pairedColumns; }
};

template<>
struct std::hash<GatedDeltaKernelDescriptor>
{
  std::size_t operator()(const GatedDeltaKernelDescriptor& hash) const noexcept { return (size_t)hash.stateElementsPerLane | ((size_t)hash.inputMemoryPrecision.value << 8) | ((size_t)hash.betaMemoryPrecision.value << 16) | ((size_t)hash.stateCheckpointing << 24) | ((size_t)hash.loadM << 25) | ((size_t)hash.blocked << 26) | ((size_t)hash.channelDecay << 27) | ((size_t)hash.timeBlock << 32) | ((size_t)hash.simdGroups << 40) | ((size_t)hash.decayMemoryPrecision.value << 48) | ((size_t)hash.prefetch << 56) | ((size_t)hash.pairedColumns << 57); }
};

struct GatedDeltaKernel;

struct GatedDeltaDescriptor {
  uint32_t batchSize;

  uint32_t sequenceLength;

  uint32_t keyHeadCount;

  uint32_t valueHeadCount;

  uint32_t keyDim;

  uint32_t valueDim;

  uint32_t stateCheckpointCount;

  GEMMOperandPrecision inputMemoryPrecision;

  GEMMOperandPrecision betaMemoryPrecision;

  GEMMOperandPrecision decayMemoryPrecision;

  // Elements between consecutive tokens of each input.
  uint32_t qRowStride;

  uint32_t kRowStride;

  uint32_t vRowStride;

  uint32_t decayRowStride;

  uint32_t betaRowStride;

  // q and k are L2-normalized per head, then q scaled by qScale.
  bool qkL2Norm;

  float qScale;

  // Log decay gateLowerBound * sigmoid(scale[head] * (gate + bias)) from a raw gate.
  bool sigmoidGate;

  float gateLowerBound;

  bool sigmoidBeta;

  // Per head log decay -scale[head] * softplus(gate + bias[head]) from a raw gate (Qwen3-Next).
  bool softplusGate;
  uint32_t reflections = 1;

  bool logDecay;

  bool channelDecay;

  bool loadM;

  // Chosen at encode time from the actual sequence length, which loadM leaves out of the
  // pipeline key: the blocked kernel for prefill, the per-column kernel for short sequences.
  bool blocked;

  bool operator==(const GatedDeltaDescriptor& rhs) const;

  std::pair<GatedDeltaKernelDescriptor, PipelineValue<GatedDeltaKernel> *> findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<GatedDeltaKernelDescriptor, std::unique_ptr<GatedDeltaKernel>>* const libraryCache) const noexcept;
};

template<>
struct std::hash<GatedDeltaDescriptor>
{
  std::size_t operator()(const GatedDeltaDescriptor& hash) const noexcept;
};

#endif
