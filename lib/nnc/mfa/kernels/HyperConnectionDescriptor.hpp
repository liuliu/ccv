#ifndef MFA_HYPERCONNECTIONDESCRIPTOR_HPP_
#define MFA_HYPERCONNECTIONDESCRIPTOR_HPP_

#include <simd/simd.h>
#include <utility>
#include "PipelineValue.hpp"
#include "DeviceProperties.hpp"

struct HyperConnectionKernelDescriptor {
	bool blockFP16;
	constexpr bool operator==(const HyperConnectionKernelDescriptor& rhs) const { return blockFP16 == rhs.blockFP16; }
};

template<>
struct std::hash<HyperConnectionKernelDescriptor>
{
	std::size_t operator()(const HyperConnectionKernelDescriptor& hash) const noexcept { return hash.blockFP16; }
};

struct HyperConnectionKernel;

struct HyperConnectionDescriptor {
	uint32_t count;
	uint32_t hidden;
	uint32_t sinkhornIterations;
	float epsilon;
	uint32_t operation;
	bool blockFP16;
	// Mix and normalized read.
	float normEpsilon = 0;
	// Expansion only: an addend of the same type as the block and/or shared diagonal weights.
	bool expandAddend = false;
	bool sharedDiagonal = false;
	uint32_t dotSplits = 0;
	uint32_t collapseSplits = 0;

	bool operator==(const HyperConnectionDescriptor& rhs) const;

	std::pair<HyperConnectionKernelDescriptor, PipelineValue<HyperConnectionKernel>*> findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<HyperConnectionKernelDescriptor, std::unique_ptr<HyperConnectionKernel>>* const libraryCache) const noexcept;
};

template<>
struct std::hash<HyperConnectionDescriptor>
{
	std::size_t operator()(const HyperConnectionDescriptor& hash) const noexcept;
};

#endif
