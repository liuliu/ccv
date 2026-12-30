#ifndef MFA_DEQUANTIZE8IROWWISEXKERNEL_HPP_
#define MFA_DEQUANTIZE8IROWWISEXKERNEL_HPP_

#include "nnc/mfa/3rdparty/metal-cpp/Metal.hpp"
#include "Dequantize8iRowwiseXDescriptor.hpp"

struct Dequantize8iRowwiseXKernel {
	NS::SharedPtr<MTL::Library> library;

	std::string source;

	MTL::Size threadgroupSize;

	uint32_t format;

	Dequantize8iRowwiseXKernel(Dequantize8iRowwiseXKernelDescriptor descriptor, MTL::Device* const device);

	MTL::Size gridSize(uint32_t dispatchItems) const noexcept;

	// Metal source defining decode_group(source, group_index, q8) for one packed format, shared with fused kernels.
	static std::string createDecodeGroupSource(uint32_t format) noexcept;

	// Decode a quadrant-folded or COSET64 pair from the FTQ base table and the state hash.
	static std::string createFTQPairSource(uint32_t format) noexcept;

	// FP4 pair lookup and MXFP4 word extraction. Register tiles use two packed signed bytes per pair.
	static std::string createFP4PairSource(uint32_t format, bool packed) noexcept;

	// Decode one group at a time for GEMV and segmented SwiGLU.
	static std::string createFP4UnitSource(uint32_t format) noexcept;

private:
	std::string createSource() const noexcept;
	std::string createConstants() const noexcept;
};

#endif
