#ifndef MFA_DEQUANTIZE8IROWWISEXDESCRIPTOR_HPP_
#define MFA_DEQUANTIZE8IROWWISEXDESCRIPTOR_HPP_

#include <utility>
#include "PipelineValue.hpp"
#include "DeviceProperties.hpp"

struct Dequantize8iRowwiseXKernelDescriptor {
	uint32_t format;
	// Variable-rate FTQ: the blob's level mask (bit i is rate 8 + 2 i, i <= 40), which picks the per-rate bodies; 0
	// otherwise.
	uint64_t levelMask = 0;
	// TMCQ / FTQ thread map for tile rows the original 2-tile blocks do not tile (0 otherwise, which generates the
	// original source): bit 0 is an odd tiles_per_row (TMCQ, static-rate FTQ), bit 1 tiles_per_row % (2 T) != 0 for
	// variable-rate FTQ (ftq_vr_generic_blocks).
	uint32_t tileTail = 0;
	constexpr bool operator==(const Dequantize8iRowwiseXKernelDescriptor& rhs) const { return format == rhs.format && levelMask == rhs.levelMask && tileTail == rhs.tileTail; }
};

template<>
struct std::hash<Dequantize8iRowwiseXKernelDescriptor>
{
	std::size_t operator()(const Dequantize8iRowwiseXKernelDescriptor& hash) const noexcept {
		return std::hash<uint64_t>()((uint64_t)hash.format | ((uint64_t)hash.levelMask << 32)) ^ std::hash<uint64_t>()(hash.levelMask >> 32) ^ ((std::size_t)hash.tileTail * 0x9E3779B97F4A7C15ull);
	}
};

struct Dequantize8iRowwiseXKernel;

struct Dequantize8iRowwiseXDescriptor {
	uint32_t format;
	uint32_t scaleSize;
	uint32_t rowLength;
	uint32_t length;
	// Variable-rate FTQ: the level mask derived from the blob's tile row offsets; 0 for every other format.
	uint64_t levelMask = 0;

	bool operator==(const Dequantize8iRowwiseXDescriptor& rhs) const;

	uint32_t rowCount() const noexcept;
	uint32_t groupSize() const noexcept;
	uint32_t groupsPerRow() const noexcept;
	uint32_t groupBits() const noexcept;
	uint32_t totalGroups() const noexcept;
	uint32_t tileTail() const noexcept;
		uint64_t inputScaleOffset() const noexcept;
		uint64_t outputScaleOffset() const noexcept;
	uint32_t scaleBytes() const noexcept;
	uint32_t dispatchItems() const noexcept;

	std::pair<Dequantize8iRowwiseXKernelDescriptor, PipelineValue<Dequantize8iRowwiseXKernel>*> findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<Dequantize8iRowwiseXKernelDescriptor, std::unique_ptr<Dequantize8iRowwiseXKernel>> *const libraryCache) const noexcept;
};

struct Dequantize8iRowwiseXSelectedDescriptor {
	uint32_t format;
	uint32_t scaleSize;
	uint32_t rowLength;
	uint32_t rowsPerExpert;
	uint32_t expertCount;
	uint32_t binCount;

	bool operator==(const Dequantize8iRowwiseXSelectedDescriptor& rhs) const;

	uint32_t groupSize() const noexcept;
	uint32_t groupsPerRow() const noexcept;
	uint32_t groupBits() const noexcept;
	uint32_t groupsPerExpert() const noexcept;
		uint64_t inputScaleOffset() const noexcept;
		uint64_t outputScaleOffset() const noexcept;
	uint32_t scaleBytesPerExpert() const noexcept;
	uint32_t dispatchItemsPerExpert() const noexcept;

	std::pair<Dequantize8iRowwiseXKernelDescriptor, PipelineValue<Dequantize8iRowwiseXKernel>*> findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<Dequantize8iRowwiseXKernelDescriptor, std::unique_ptr<Dequantize8iRowwiseXKernel>> *const libraryCache) const noexcept;
};

template<>
struct std::hash<Dequantize8iRowwiseXDescriptor>
{
	std::size_t operator()(const Dequantize8iRowwiseXDescriptor& hash) const noexcept;
};

template<>
struct std::hash<Dequantize8iRowwiseXSelectedDescriptor>
{
	std::size_t operator()(const Dequantize8iRowwiseXSelectedDescriptor& hash) const noexcept;
};

#endif
