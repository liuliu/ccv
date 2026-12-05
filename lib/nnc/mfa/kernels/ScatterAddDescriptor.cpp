#include "ScatterAddDescriptor.hpp"
#include "../ccv_nnc_mfa_hash.hpp"
#include "../ccv_nnc_mfa_error.hpp"

bool ScatterAddDescriptor::operator==(const ScatterAddDescriptor& rhs) const
{
	return memoryPrecision == rhs.memoryPrecision && hasAddend == rhs.hasAddend && hasGate == rhs.hasGate && gateStride == rhs.gateStride;
}

std::size_t std::hash<ScatterAddDescriptor>::operator()(const ScatterAddDescriptor& value) const noexcept
{
	using namespace ccv::nnc::mfa::hash;
	std::size_t seed = 0;
	seed = combine_64(seed, pack_64(simd::uint2 { (uint32_t)value.memoryPrecision.value, value.gateStride }));
	seed = combine_32(seed, pack_32(simd::uchar4 { value.hasAddend, value.hasGate, 0, 0 }));
	return seed;
}

std::pair<ScatterAddKernelDescriptor, PipelineValue<ScatterAddKernel>*> ScatterAddDescriptor::findKernel(MTL::Device* const device, const DeviceProperties& dprops, NS::Array* const binaryArchivesToRead, MTL::BinaryArchive* const binaryArchiveToWrite, const std::string& pathToWrite, std::unordered_map<ScatterAddKernelDescriptor, std::unique_ptr<ScatterAddKernel>>* const libraryCache) const noexcept
{
	(void)dprops;
	(void)binaryArchivesToRead;
	(void)binaryArchiveToWrite;
	(void)pathToWrite;
	const ScatterAddKernelDescriptor kernel_desc = {
		.memoryPrecision = memoryPrecision,
	};
	ScatterAddKernel* kernel;
	const auto iterator = libraryCache->find(kernel_desc);
	if (iterator != libraryCache->end())
		kernel = iterator->second.get();
	else {
		kernel = new ScatterAddKernel(kernel_desc, device);
		(*libraryCache)[kernel_desc] = std::unique_ptr<ScatterAddKernel>(kernel);
	}
	// Only the kernels that write the output read the addend and its gate.
	auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
	constants->setConstantValue(&hasAddend, MTL::DataTypeBool, NS::UInteger(0));
	constants->setConstantValue(&hasGate, MTL::DataTypeBool, NS::UInteger(1));
	constants->setConstantValue(&gateStride, MTL::DataTypeUInt, NS::UInteger(2));
	auto pipeline = [&](const char* const name, const bool specialized) {
		NS::Error* error = nil;
		auto string = NS::String::string(name, NS::UTF8StringEncoding);
		auto function = specialized ? NS::TransferPtr(kernel->library->newFunction(string, constants.get(), &error)) : NS::TransferPtr(kernel->library->newFunction(string));
		CCV_NNC_MFA_CHECK_ERROR(error);
		auto state = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
		CCV_NNC_MFA_CHECK_ERROR(error);
		return state;
	};
	PipelineValue<ScatterAddKernel>* const output = new PipelineValue<ScatterAddKernel> {
		kernel, pipeline("scatter_add_single_output", true)
	};
	output->second = pipeline("scatter_add_clear", false);
	output->third = pipeline("scatter_add_build_inverse", false);
	output->fourth = pipeline("scatter_add_sort_inverse", false);
	output->fifth = pipeline("scatter_add_reduce", true);
	return std::make_pair(kernel_desc, output);
}
