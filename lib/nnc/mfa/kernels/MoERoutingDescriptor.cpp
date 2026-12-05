#include "MoERoutingDescriptor.hpp"
#include "MoERoutingKernel.hpp"
#include "../ccv_nnc_mfa_error.hpp"
#include "../ccv_nnc_mfa_hash.hpp"

bool MoERoutingDescriptor::operator==(const MoERoutingDescriptor& rhs) const
{
	return activationDataType == rhs.activationDataType &&
		routingDataType == rhs.routingDataType &&
		biasDataType == rhs.biasDataType &&
		expertCount == rhs.expertCount &&
		kth == rhs.kth &&
		hidden == rhs.hidden &&
		weightScale == rhs.weightScale &&
		preselected == rhs.preselected &&
		singleInputToken == rhs.singleInputToken &&
		normalizationEpsilon == rhs.normalizationEpsilon &&
		sigmoid == rhs.sigmoid &&
		tokenCount == rhs.tokenCount &&
		softmax == rhs.softmax &&
		logitsStride == rhs.logitsStride;
}

std::size_t std::hash<MoERoutingDescriptor>::operator()(const MoERoutingDescriptor& hash) const noexcept
{
	using namespace ccv::nnc::mfa::hash;
	std::size_t seed = 0;
	seed = combine_32(seed, hash.activationDataType);
	seed = combine_32(seed, hash.routingDataType);
	seed = combine_32(seed, hash.biasDataType);
	seed = combine_32(seed, hash.expertCount);
	seed = combine_32(seed, hash.kth);
	seed = combine_32(seed, hash.hidden);
	seed = combine_32(seed, uint32_t(std::hash<float>{}(hash.weightScale)));
	seed = combine_32(seed, hash.preselected ? 1 : 0);
	seed = combine_32(seed, hash.singleInputToken ? 1 : 0);
	seed = combine_64(seed, std::hash<float>()(hash.normalizationEpsilon));
	seed = combine_32(seed, hash.sigmoid ? 1 : 0);
	seed = combine_32(seed, hash.tokenCount);
	seed = combine_32(seed, hash.softmax ? 1 : 0);
	seed = combine_32(seed, hash.logitsStride);
	return seed;
}

uint32_t MoERoutingDescriptor::executionSIMDGroups() const noexcept
{
	// Several tokens take a SIMD group each, and every thread gathers their rows. Many tokens
	// (a token count of 0) share the library.
	if (tokenCount != 1)
		return 32u;
	// Extra threads also gather activations: at E=384, H=5120, 512 threads
	// outperform 384 on M5 Max. See bin/mfa/moe_routing_bench.cpp.
	return expertCount <= 256 ? 8u : 16u;
}

std::pair<MoERoutingKernelDescriptor, PipelineValue<MoERoutingKernel>*> MoERoutingDescriptor::findKernel(MTL::Device* const device, const DeviceProperties&, NS::Array* const, MTL::BinaryArchive* const, const std::string&, std::unordered_map<MoERoutingKernelDescriptor, std::unique_ptr<MoERoutingKernel>>* const libraryCache) const noexcept
{
	const MoERoutingKernelDescriptor kernel_descriptor { activationDataType, routingDataType, biasDataType, executionSIMDGroups() };
	auto iterator = libraryCache->find(kernel_descriptor);
	if (iterator == libraryCache->end())
		iterator = libraryCache->try_emplace(kernel_descriptor, std::make_unique<MoERoutingKernel>(kernel_descriptor, device)).first;
	auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
	constants->setConstantValue(&expertCount, MTL::DataTypeUInt, NS::UInteger(0));
	constants->setConstantValue(&kth, MTL::DataTypeUInt, NS::UInteger(1));
	constants->setConstantValue(&hidden, MTL::DataTypeUInt, NS::UInteger(2));
	constants->setConstantValue(&weightScale, MTL::DataTypeFloat, NS::UInteger(3));
	constants->setConstantValue(&preselected, MTL::DataTypeBool, NS::UInteger(4));
	constants->setConstantValue(&singleInputToken, MTL::DataTypeBool, NS::UInteger(5));
	constants->setConstantValue(&normalizationEpsilon, MTL::DataTypeFloat, NS::UInteger(6));
	constants->setConstantValue(&sigmoid, MTL::DataTypeBool, NS::UInteger(7));
	constants->setConstantValue(&tokenCount, MTL::DataTypeUInt, NS::UInteger(8));
	constants->setConstantValue(&softmax, MTL::DataTypeBool, NS::UInteger(9));
	constants->setConstantValue(&logitsStride, MTL::DataTypeUInt, NS::UInteger(10));
	auto make_pipeline = [&](const char* const name) {
		NS::Error* error = nil;
		auto function = NS::TransferPtr(iterator->second->library->newFunction(NS::String::string(name, NS::UTF8StringEncoding), constants.get(), &error));
		CCV_NNC_MFA_CHECK_ERROR(error);
		auto pipeline = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
		CCV_NNC_MFA_CHECK_ERROR(error);
		return pipeline;
	};
	auto output = new PipelineValue<MoERoutingKernel> { iterator->second.get(), make_pipeline(tokenCount == 0 ? "moe_routing_select" : tokenCount > 1 ? "moe_routing_tn" : "moe_routing_t1") };
	// Many tokens select, sort, then gather.
	if (tokenCount == 0)
	{
		output->second = make_pipeline("moe_routing_sort");
		output->third = make_pipeline("moe_routing_gather");
	}
	return std::make_pair(kernel_descriptor, output);
}
