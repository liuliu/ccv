#include "MoERoutingKernel.hpp"
#include "../ccv_nnc_mfa.hpp"
#include "CodeWriter.hpp"

static const char* _ccv_nnc_moe_routing_type_name(const uint32_t data_type)
{
	switch (data_type)
	{
		case 3:
			return "float";
		case 16:
			return "half";
		case 121:
			return "bfloat";
		default:
			CCV_NNC_MFA_PRECONDITION(false);
			return nullptr;
	}
}

MoERoutingKernel::MoERoutingKernel(MoERoutingKernelDescriptor descriptor, MTL::Device* const device)
{
	const char* const activation_type = _ccv_nnc_moe_routing_type_name(descriptor.activationDataType);
	const char* const routing_type = _ccv_nnc_moe_routing_type_name(descriptor.routingDataType);
	const char* const bias_type = _ccv_nnc_moe_routing_type_name(descriptor.biasDataType);
	CodeWriter source;
	source.SetValue("ACTIVATION_TYPE", activation_type);
	source.SetValue("ROUTING_TYPE", routing_type);
	source.SetValue("BIAS_TYPE", bias_type);
	source.SetValue("SIMD_GROUPS", std::to_string(descriptor.executionSIMDGroups));
	source.SetValue("MAX_K", std::to_string(CCV_NNC_MFA_MOE_ROUTING_MULTI_TOKEN_MAX_K));
	source.SetValue("MAX_PAIRS", std::to_string(CCV_NNC_MFA_MOE_ROUTING_FEW_TOKENS * CCV_NNC_MFA_MOE_ROUTING_MULTI_TOKEN_MAX_K));
	source += R"(
#include <metal_stdlib>
using namespace metal;

typedef {{ACTIVATION_TYPE}} activation_t;
typedef {{ROUTING_TYPE}} routing_t;
typedef {{BIAS_TYPE}} bias_t;

constant uint ExpertCount [[function_constant(0)]];
constant uint Kth [[function_constant(1)]];
constant uint Hidden [[function_constant(2)]];
constant float WeightScale [[function_constant(3)]];
constant bool Preselected [[function_constant(4)]];
constant bool SingleInputToken [[function_constant(5)]];
constant float NormalizationEpsilon [[function_constant(6)]];
constant bool SigmoidScoring [[function_constant(7)]];
constant uint TokenCount [[function_constant(8)]];
constant bool SoftmaxScoring [[function_constant(9)]];
// Elements between tokens' logits.
constant uint LogitsStride [[function_constant(10)]];

inline float stable_log1p(float x)
{
	// Fast math folds (1 + x) - 1 back to x, which drops the compensation.
	#pragma METAL fp math_mode(safe)
	const float xp1 = 1.0f + x;
	if (xp1 == 1.0f)
		return x;
	return x * (precise::log(xp1) / (xp1 - 1.0f));
}

inline float routing_probability(float x)
{
	if (SigmoidScoring)
		return precise::divide(1.0f, 1.0f + precise::exp(-x));
	const float positive = x > 0.0f ? x : 0.0f;
	return sqrt(positive + stable_log1p(precise::exp(-abs(x))));
}

kernel void moe_routing_t1(
	device const routing_t* logits [[buffer(0)]],
	device const char* route [[buffer(1)]],
	device const activation_t* activation [[buffer(2)]],
	device activation_t* gathered [[buffer(3)]],
	device float* route_weights [[buffer(4)]],
	device int* token_indices [[buffer(5)]],
	device int* expert_indices [[buffer(6)]],
	device int* expert_counts [[buffer(7)]],
	threadgroup float* probabilities [[threadgroup(0)]],
	uint tid [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]],
	uint simd_group [[simdgroup_index_in_threadgroup]],
	uint ntg [[threads_per_threadgroup]])
{
	threadgroup float group_scores[{{SIMD_GROUPS}}];
	threadgroup uint group_experts[{{SIMD_GROUPS}}];
	threadgroup uint top_experts[32];
	threadgroup float softmax_partials[{{SIMD_GROUPS}}];
	if (SoftmaxScoring && !Preselected && ExpertCount <= 32 * 16)
	{
		// One SIMD group routes in registers, with no threadgroup barriers: lane l holds experts l,
		// l + 32, ... It selects as the search below does (ties to the lowest expert index, -INFINITY
		// and NaN scores still selectable). Meanwhile the other SIMD groups gather the activation.
		if (simd_group == 0)
		{
			const uint per_lane = (ExpertCount + 31) / 32;
			float values[16];
			float row_max = -INFINITY;
			for (uint i = 0; i < 16; i++)
			{
				const uint expert = i * 32 + lane;
				values[i] = i < per_lane && expert < ExpertCount ? (float)logits[expert] : -INFINITY;
				row_max = max(row_max, values[i]);
			}
			row_max = simd_max(row_max);
			float row_sum = 0;
			for (uint i = 0; i < 16; i++)
			{
				const uint expert = i * 32 + lane;
				values[i] = i < per_lane && expert < ExpertCount ? precise::exp(values[i] - row_max) : 0.0f;
				row_sum += values[i];
			}
			row_sum = simd_sum(row_sum);
			const float inverse = precise::divide(1.0f, row_sum);
			float scores[16];
			uint taken = 0;
			for (uint i = 0; i < 16; i++)
			{
				const uint expert = i * 32 + lane;
				values[i] *= inverse;
				const float score = i < per_lane && expert < ExpertCount ? values[i] + (float)((device const bias_t*)route)[expert] : -INFINITY;
				scores[i] = isnan(score) ? -INFINITY : score;
				if (i >= per_lane || expert >= ExpertCount)
					taken |= 1u << i;
			}
			// Lane s keeps slot s's expert and probability.
			uint slot_expert = 0;
			float slot_probability = 0;
			for (uint slot = 0; slot < Kth; slot++)
			{
				float best_score = -INFINITY;
				float best_probability = 0;
				uint best_expert = 0xffffffffu;
				for (uint i = 0; i < 16; i++)
					if (!(taken & (1u << i)) && (best_expert == 0xffffffffu || scores[i] > best_score))
					{
						best_score = scores[i];
						best_probability = values[i];
						best_expert = i * 32 + lane;
					}
				const float simd_score = simd_max(best_score);
				const uint selected = simd_min(best_score == simd_score ? best_expert : 0xffffffffu);
				const float probability = simd_shuffle(best_probability, (ushort)(selected % 32));
				if (lane == slot)
				{
					slot_expert = selected;
					slot_probability = probability;
				}
				if (selected % 32 == lane)
					taken |= 1u << (selected / 32);
			}
			// The sum stays serial, in slot order.
			float selected_sum = 0.0f;
			for (uint slot = 0; slot < Kth; slot++)
				selected_sum += simd_shuffle(slot_probability, (ushort)slot);
			const float denominator = NormalizationEpsilon > 0 ? selected_sum + NormalizationEpsilon : max(selected_sum, 6.103515625e-5f);
			const float selected_scale = WeightScale / denominator;
			if (lane < Kth)
			{
				route_weights[lane] = slot_probability * selected_scale;
				token_indices[lane] = 0;
				expert_indices[lane] = (int)slot_expert;
				expert_counts[lane] = 1;
			}
			if (ntg > 32)
				return;
		}
		const uint first = ntg > 32 ? tid - 32 : tid;
		const uint threads = ntg > 32 ? ntg - 32 : ntg;
		if (SingleInputToken)
		{
			for (uint index = first; index < Hidden; index += threads)
				gathered[index] = activation[index];
		} else {
			const uint gathered_count = Kth * Hidden;
			for (uint index = first; index < gathered_count; index += threads)
				gathered[index] = activation[index % Hidden];
		}
		return;
	}
	if (SoftmaxScoring)
	{
		// Softmax over the experts: the row's maximum and sum reduce across the SIMD groups.
		const uint simd_groups = (ntg + 31) / 32;
		float row_max = -INFINITY;
		for (uint expert = tid; expert < ExpertCount; expert += ntg)
			row_max = max(row_max, (float)logits[expert]);
		row_max = simd_max(row_max);
		if (lane == 0)
			softmax_partials[simd_group] = row_max;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		row_max = softmax_partials[0];
		for (uint group = 1; group < simd_groups; group++)
			row_max = max(row_max, softmax_partials[group]);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		float row_sum = 0;
		for (uint expert = tid; expert < ExpertCount; expert += ntg)
		{
			const float value = precise::exp((float)logits[expert] - row_max);
			probabilities[expert] = value;
			row_sum += value;
		}
		row_sum = simd_sum(row_sum);
		if (lane == 0)
			softmax_partials[simd_group] = row_sum;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		row_sum = 0;
		for (uint group = 0; group < simd_groups; group++)
			row_sum += softmax_partials[group];
		const float inverse = precise::divide(1.0f, row_sum);
		for (uint expert = tid; expert < ExpertCount; expert += ntg)
			probabilities[expert] *= inverse;
	} else {
		for (uint expert = tid; expert < ExpertCount; expert += ntg)
			probabilities[expert] = routing_probability((float)logits[expert]);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (Preselected)
	{
		if (tid == 0)
		{
			device const int* selected = (device const int*)route;
			for (uint slot = 0; slot < Kth; slot++)
				top_experts[slot] = (uint)selected[slot];
		}
	} else if (ExpertCount <= 32 * 16) {
		// One SIMD group selects without threadgroup barriers: lane l holds experts l, l + 32, ...
		// Ties go to the lowest expert index, as in the threadgroup-wide search below. Experts out
		// of range or already selected are masked rather than scored -INFINITY, so experts whose
		// score is -INFINITY (or NaN, scored as -INFINITY) stay selectable, as on the CPU.
		// Meanwhile the other SIMD groups gather a single token's activation.
		if (simd_group != 0 && SingleInputToken)
		{
			for (uint index = tid - 32; index < Hidden; index += ntg - 32)
				gathered[index] = activation[index];
		}
		if (simd_group == 0)
		{
			float scores[16];
			uint taken = 0;
			for (uint i = 0; i < 16; i++)
			{
				const uint expert = i * 32 + lane;
				const float score = expert < ExpertCount ? probabilities[expert] + (float)((device const bias_t*)route)[expert] : -INFINITY;
				scores[i] = isnan(score) ? -INFINITY : score;
				if (expert >= ExpertCount)
					taken |= 1u << i;
			}
			for (uint slot = 0; slot < Kth; slot++)
			{
				float best_score = -INFINITY;
				uint best_expert = 0xffffffffu;
				for (uint i = 0; i < 16; i++)
					if (!(taken & (1u << i)) && (best_expert == 0xffffffffu || scores[i] > best_score))
					{
						best_score = scores[i];
						best_expert = i * 32 + lane;
					}
				const float simd_score = simd_max(best_score);
				const uint selected = simd_min(best_score == simd_score ? best_expert : 0xffffffffu);
				if (lane == 0)
					top_experts[slot] = selected;
				if (selected % 32 == lane)
					taken |= 1u << (selected / 32);
			}
		}
	} else {
		float candidate_score = tid < ExpertCount ? probabilities[tid] + (float)((device const bias_t*)route)[tid] : -INFINITY;
		for (uint slot = 0; slot < Kth; slot++)
		{
			const float simd_score = simd_max(candidate_score);
			const uint candidate_expert = candidate_score == simd_score ? tid : 0xffffffffu;
			const uint simd_expert = simd_min(candidate_expert);
			if (lane == 0)
			{
				group_scores[simd_group] = simd_score;
				group_experts[simd_group] = simd_expert;
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			if (simd_group == 0)
			{
				const uint simd_groups = (ntg + 31) / 32;
				const float group_score = lane < simd_groups ? group_scores[lane] : -INFINITY;
				const float best_score = simd_max(group_score);
				const uint group_expert = group_score == best_score ? group_experts[lane] : 0xffffffffu;
				const uint best_expert = simd_min(group_expert);
				if (lane == 0)
					top_experts[slot] = best_expert;
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			if (tid == top_experts[slot])
				candidate_score = -INFINITY;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (simd_group == 0)
	{
		// The sum stays serial, in slot order; the slots' lanes write them.
		float selected_sum = 0.0f;
		if (lane == 0)
			for (uint slot = 0; slot < Kth; slot++)
				selected_sum += probabilities[top_experts[slot]];
		selected_sum = simd_broadcast_first(selected_sum);
		const float denominator = NormalizationEpsilon > 0 ? selected_sum + NormalizationEpsilon : max(selected_sum, 6.103515625e-5f);
		const float selected_scale = WeightScale / denominator;
		for (uint slot = lane; slot < Kth; slot += 32)
		{
			const uint expert = top_experts[slot];
			route_weights[slot] = probabilities[expert] * selected_scale;
			token_indices[slot] = 0;
			expert_indices[slot] = (int)expert;
			expert_counts[slot] = 1;
		}
	}

	// The single SIMD group search gathered a single token's activation above.
	if (SingleInputToken && !Preselected && ExpertCount <= 32 * 16 && ntg > 32)
		return;
	if (SingleInputToken)
	{
		for (uint index = tid; index < Hidden; index += ntg)
			gathered[index] = activation[index];
	} else {
		const uint gathered_count = Kth * Hidden;
		for (uint index = tid; index < gathered_count; index += ntg)
			gathered[index] = activation[index % Hidden];
	}
}

// Selects the token's experts within its SIMD group, as moe_routing_t1's single SIMD group does,
// and their weights; every lane gets them.
inline void select_experts(device const routing_t* logits, device const char* route, const uint token, const uint lane, thread uint* selected_experts, thread float* selected_weights)
{
	float probabilities[16];
	float scores[16];
	uint taken = 0;
	if (SoftmaxScoring)
	{
		// Softmax over the token's experts within its SIMD group.
		float row_max = -INFINITY;
		for (uint i = 0; i < 16; i++)
		{
			const uint expert = i * 32 + lane;
			if (expert < ExpertCount)
				row_max = max(row_max, (float)logits[token * LogitsStride + expert]);
		}
		row_max = simd_max(row_max);
		float row_sum = 0;
		for (uint i = 0; i < 16; i++)
		{
			const uint expert = i * 32 + lane;
			probabilities[i] = expert < ExpertCount ? precise::exp((float)logits[token * LogitsStride + expert] - row_max) : 0.0f;
			row_sum += probabilities[i];
		}
		const float inverse = precise::divide(1.0f, simd_sum(row_sum));
		for (uint i = 0; i < 16; i++)
			probabilities[i] *= inverse;
	} else {
		for (uint i = 0; i < 16; i++)
		{
			const uint expert = i * 32 + lane;
			probabilities[i] = expert < ExpertCount ? routing_probability((float)logits[token * LogitsStride + expert]) : 0.0f;
		}
	}
	for (uint i = 0; i < 16; i++)
	{
		const uint expert = i * 32 + lane;
		const float score = expert < ExpertCount ? probabilities[i] + (Preselected ? 0.0f : (float)((device const bias_t*)route)[expert]) : -INFINITY;
		scores[i] = isnan(score) ? -INFINITY : score;
		if (expert >= ExpertCount)
			taken |= 1u << i;
	}
	float selected_sum = 0.0f;
	for (uint slot = 0; slot < Kth; slot++)
	{
		uint selected;
		if (Preselected)
			selected = (uint)((device const int*)route)[token * Kth + slot];
		else {
			float best_score = -INFINITY;
			uint best_expert = 0xffffffffu;
			for (uint i = 0; i < 16; i++)
				if (!(taken & (1u << i)) && (best_expert == 0xffffffffu || scores[i] > best_score))
				{
					best_score = scores[i];
					best_expert = i * 32 + lane;
				}
			const float simd_score = simd_max(best_score);
			selected = simd_min(best_score == simd_score ? best_expert : 0xffffffffu);
			if (selected % 32 == lane)
				taken |= 1u << (selected / 32);
		}
		const float probability = simd_shuffle(probabilities[selected / 32], (ushort)(selected % 32));
		selected_experts[slot] = selected;
		selected_weights[slot] = probability;
		selected_sum += probability;
	}
	const float denominator = NormalizationEpsilon > 0 ? selected_sum + NormalizationEpsilon : max(selected_sum, 6.103515625e-5f);
	const float selected_scale = WeightScale / denominator;
	for (uint slot = 0; slot < Kth; slot++)
		selected_weights[slot] *= selected_scale;
}

// For a few tokens, SIMD group t selects token t's experts. The pairs sort by
// (expert, token, slot) and group by expert, as the CPU reference orders them.
kernel void moe_routing_tn(
	device const routing_t* logits [[buffer(0)]],
	device const char* route [[buffer(1)]],
	device const activation_t* activation [[buffer(2)]],
	device activation_t* gathered [[buffer(3)]],
	device float* route_weights [[buffer(4)]],
	device int* token_indices [[buffer(5)]],
	device int* expert_indices [[buffer(6)]],
	device int* expert_counts [[buffer(7)]],
	uint tid [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]],
	uint simd_group [[simdgroup_index_in_threadgroup]],
	uint ntg [[threads_per_threadgroup]])
{
	threadgroup uint pair_keys[{{MAX_PAIRS}}];
	threadgroup float pair_weights[{{MAX_PAIRS}}];
	threadgroup uint sorted_keys[{{MAX_PAIRS}}];
	threadgroup float sorted_weights[{{MAX_PAIRS}}];
	const uint pair_count = TokenCount * Kth;
	if (simd_group < TokenCount)
	{
		const uint token = simd_group;
		uint selected_experts[{{MAX_K}}];
		float selected_weights[{{MAX_K}}];
		select_experts(logits, route, token, lane, selected_experts, selected_weights);
		if (lane == 0)
			for (uint slot = 0; slot < Kth; slot++)
			{
				pair_keys[token * Kth + slot] = (selected_experts[slot] << 16) | (token << 8) | slot;
				pair_weights[token * Kth + slot] = selected_weights[slot];
			}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	// The keys are distinct, so a key's rank is its sorted position.
	if (tid < pair_count)
	{
		const uint key = pair_keys[tid];
		uint rank = 0;
		for (uint j = 0; j < pair_count; j++)
			rank += pair_keys[j] < key ? 1 : 0;
		sorted_keys[rank] = key;
		sorted_weights[rank] = pair_weights[tid];
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const uint group_count = min(pair_count, ExpertCount);
	if (tid < group_count)
	{
		uint groups = 1;
		for (uint j = 1; j < pair_count; j++)
			groups += (sorted_keys[j] >> 16) != (sorted_keys[j - 1] >> 16) ? 1 : 0;
		if (tid >= groups)
		{
			expert_indices[tid] = -1;
			expert_counts[tid] = 0;
		}
	}
	if (tid < pair_count)
	{
		const uint key = sorted_keys[tid];
		const uint expert = key >> 16;
		route_weights[tid] = sorted_weights[tid];
		token_indices[tid] = (int)((key >> 8) & 0xffu);
		if (tid == 0 || (sorted_keys[tid - 1] >> 16) != expert)
		{
			uint group = 0;
			for (uint j = 1; j <= tid; j++)
				group += (sorted_keys[j] >> 16) != (sorted_keys[j - 1] >> 16) ? 1 : 0;
			uint count = 1;
			for (uint j = tid + 1; j < pair_count && (sorted_keys[j] >> 16) == expert; j++)
				count++;
			expert_indices[group] = (int)expert;
			expert_counts[group] = (int)count;
		}
	}
	const uint gathered_count = pair_count * Hidden;
	for (uint index = tid; index < gathered_count; index += ntg)
	{
		const uint row = index / Hidden;
		const uint token = (sorted_keys[row] >> 8) & 0xffu;
		gathered[index] = activation[token * Hidden + (index - row * Hidden)];
	}
}

// Many tokens take three dispatches. moe_routing_select: SIMD group t of a threadgroup selects
// the experts of token 8 g + t, as moe_routing_tn does, into scratch.
kernel void moe_routing_select(
	device const routing_t* logits [[buffer(0)]],
	device const char* route [[buffer(1)]],
	device uint* pair_experts [[buffer(2)]],
	device float* pair_weights [[buffer(3)]],
	constant uint& tokens [[buffer(4)]],
	uint lane [[thread_index_in_simdgroup]],
	uint simd_group [[simdgroup_index_in_threadgroup]],
	uint threadgroup_index [[threadgroup_position_in_grid]])
{
	const uint token = threadgroup_index * 8 + simd_group;
	if (token >= tokens)
		return;
	uint selected_experts[{{MAX_K}}];
	float selected_weights[{{MAX_K}}];
	select_experts(logits, route, token, lane, selected_experts, selected_weights);
	if (lane == 0)
		for (uint slot = 0; slot < Kth; slot++)
		{
			pair_experts[token * Kth + slot] = selected_experts[slot];
			pair_weights[token * Kth + slot] = selected_weights[slot];
		}
}

// moe_routing_sort, one threadgroup: a stable counting sort of the pairs by expert, so they order
// by (expert, token, slot) as the CPU reference does. Each of the first 8 SIMD groups counts the
// experts of a contiguous range of pairs, 32 at a time. A pair's position is then its expert's
// offset, plus the pairs of that expert in earlier ranges, plus those earlier in its own range.
[[kernel, max_total_threads_per_threadgroup(512)]] void moe_routing_sort(
	device const uint* pair_experts [[buffer(0)]],
	device const float* pair_weights [[buffer(1)]],
	device float* route_weights [[buffer(4)]],
	device int* token_indices [[buffer(5)]],
	device int* expert_indices [[buffer(6)]],
	device int* expert_counts [[buffer(7)]],
	constant uint& tokens [[buffer(8)]],
	uint tid [[thread_index_in_threadgroup]],
	uint lane [[thread_index_in_simdgroup]],
	uint simd_group [[simdgroup_index_in_threadgroup]])
{
	threadgroup uint range_counts[8 * 512];
	threadgroup uint expert_offsets[512];
	threadgroup uint simd_totals[16];
	threadgroup uint simd_groups[16];
	const uint pair_count = tokens * Kth;
	const uint range_size = (pair_count + 7) / 8;
	const uint begin = min(simd_group * range_size, pair_count);
	const uint end = min(begin + range_size, pair_count);
	for (uint i = tid; i < 8 * ExpertCount; i += 512)
		range_counts[(i / ExpertCount) * 512 + i % ExpertCount] = 0;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	// Of the batch's lanes with this lane's expert, how many come before it, and whether it is
	// the last, which alone updates the expert's count.
	if (simd_group < 8)
		for (uint base = begin; base < end; base += 32)
		{
			const uint pair = base + lane;
			const uint expert = pair < end ? pair_experts[pair] : 0xffffffffu;
			uint before = 0;
			bool last = true;
			for (ushort j = 0; j < 32; j++)
			{
				const uint other = simd_shuffle(expert, j);
				before += other == expert && j < lane ? 1 : 0;
				last = last && !(other == expert && j > lane);
			}
			if (pair < end && last)
				range_counts[simd_group * 512 + expert] += before + 1;
			simdgroup_barrier(mem_flags::mem_threadgroup);
		}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	// Thread e turns its expert's counts into the earlier ranges' totals, then the experts'
	// totals scan into offsets, and those present into groups.
	uint total = 0;
	if (tid < ExpertCount)
		for (uint range = 0; range < 8; range++)
		{
			const uint count = range_counts[range * 512 + tid];
			range_counts[range * 512 + tid] = total;
			total += count;
		}
	const uint offset = simd_prefix_exclusive_sum(total);
	const uint group = simd_prefix_exclusive_sum(total > 0 ? 1u : 0u);
	if (lane == 31)
	{
		simd_totals[simd_group] = offset + total;
		simd_groups[simd_group] = group + (total > 0 ? 1 : 0);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	uint earlier_pairs = 0;
	uint earlier_groups = 0;
	for (uint i = 0; i < simd_group; i++)
	{
		earlier_pairs += simd_totals[i];
		earlier_groups += simd_groups[i];
	}
	if (tid < ExpertCount)
	{
		expert_offsets[tid] = earlier_pairs + offset;
		if (total > 0)
		{
			expert_indices[earlier_groups + group] = (int)tid;
			expert_counts[earlier_groups + group] = (int)total;
		}
	}
	// Groups past the experts present stay empty.
	uint groups = 0;
	for (uint i = 0; i < 16; i++)
		groups += simd_groups[i];
	for (uint i = groups + tid; i < min(pair_count, ExpertCount); i += 512)
	{
		expert_indices[i] = -1;
		expert_counts[i] = 0;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (simd_group < 8)
		for (uint base = begin; base < end; base += 32)
		{
			const uint pair = base + lane;
			const uint expert = pair < end ? pair_experts[pair] : 0xffffffffu;
			uint before = 0;
			bool last = true;
			for (ushort j = 0; j < 32; j++)
			{
				const uint other = simd_shuffle(expert, j);
				before += other == expert && j < lane ? 1 : 0;
				last = last && !(other == expert && j > lane);
			}
			if (pair < end)
			{
				const uint position = expert_offsets[expert] + range_counts[simd_group * 512 + expert] + before;
				route_weights[position] = pair_weights[pair];
				token_indices[position] = (int)(pair / Kth);
			}
			simdgroup_barrier(mem_flags::mem_threadgroup);
			if (pair < end && last)
				range_counts[simd_group * 512 + expert] += before + 1;
			simdgroup_barrier(mem_flags::mem_threadgroup);
		}
}

// moe_routing_gather: each sorted pair's activation row, 4 elements a thread.
kernel void moe_routing_gather(
	device const activation_t* activation [[buffer(2)]],
	device activation_t* gathered [[buffer(3)]],
	device const int* token_indices [[buffer(5)]],
	uint tid [[thread_index_in_threadgroup]],
	uint2 threadgroup_index [[threadgroup_position_in_grid]])
{
	const uint row = threadgroup_index.y;
	const uint column = (threadgroup_index.x * 256 + tid) * 4;
	device const activation_t* const source = activation + (uint)token_indices[row] * Hidden;
	for (uint j = 0; j < 4; j++)
		if (column + j < Hidden)
			gathered[row * Hidden + column + j] = source[column + j];
}
)";
	const std::string shader = source.ToString();
	NS::Error* error = nil;
	library = NS::TransferPtr(device->newLibrary(NS::String::string(shader.c_str(), NS::UTF8StringEncoding), nil, &error));
	CCV_NNC_MFA_CHECK_ERROR(error);
}
