#include "ccv.h"
#include "ccv_internal.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "nnc/ccv_nnc_internal.h"
#include <math.h>

typedef struct {
	int expert;
	int token;
	int slot;
	float weight;
} ccv_nnc_moe_routing_pair_t;

#define less_than(a, b, aux) (((a).expert < (b).expert) || ((a).expert == (b).expert && ((a).token < (b).token || ((a).token == (b).token && (a).slot < (b).slot))))
static CCV_IMPLEMENT_QSORT(_ccv_nnc_moe_routing_pair_sort, ccv_nnc_moe_routing_pair_t, less_than)
#undef less_than

static float _ccv_nnc_moe_routing_probability(const float logit, const int sigmoid)
{
	if (sigmoid)
		return 1.0f / (1.0f + expf(-logit));
	return sqrtf(ccv_max(logit, 0) + log1pf(expf(-fabsf(logit))));
}

// Softmax over the token's experts, in place.
static void _ccv_nnc_moe_routing_softmax(float* const probabilities, const int expert_count)
{
	float max_logit = probabilities[0];
	int expert;
	for (expert = 1; expert < expert_count; expert++)
		max_logit = ccv_max(max_logit, probabilities[expert]);
	double sum = 0;
	for (expert = 0; expert < expert_count; expert++)
		sum += (probabilities[expert] = expf(probabilities[expert] - max_logit));
	const float inverse = (float)(1.0 / sum);
	for (expert = 0; expert < expert_count; expert++)
		probabilities[expert] *= inverse;
}

static int _ccv_nnc_moe_routing_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (input_size != 3 || output_size != 5)
		return CCV_NNC_EXEC_INVALID;
	if (outputs[0]->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	const ccv_nnc_tensor_view_t* const logits = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const route = (const ccv_nnc_tensor_view_t*)inputs[1];
	const ccv_nnc_tensor_view_t* const activation = (const ccv_nnc_tensor_view_t*)inputs[2];
	ccv_nnc_tensor_view_t* const gathered = (ccv_nnc_tensor_view_t*)outputs[0];
	ccv_nnc_tensor_view_t* const route_weights = (ccv_nnc_tensor_view_t*)outputs[1];
	ccv_nnc_tensor_view_t* const token_indices = (ccv_nnc_tensor_view_t*)outputs[2];
	ccv_nnc_tensor_view_t* const expert_indices = (ccv_nnc_tensor_view_t*)outputs[3];
	ccv_nnc_tensor_view_t* const expert_counts = (ccv_nnc_tensor_view_t*)outputs[4];
	const int kth = cmd.info.moe_routing.kth;
	const int token_count = logits->info.dim[0];
	const int expert_count = logits->info.dim[1];
	// Logits may be rows of a wider tensor.
	const int logits_stride = CCV_IS_TENSOR_CONTIGUOUS(logits) ? expert_count : logits->stride[0];
	const int hidden = activation->info.dim[1];
	const int pair_count = token_count * kth;
	const int group_count = ccv_min(pair_count, expert_count);
	const int single_input_token = token_count == 1 && (cmd.info.moe_routing.flags & CCV_NNC_MOE_ROUTING_SINGLE_INPUT_TOKEN);
	const int sigmoid = !!(cmd.info.moe_routing.flags & CCV_NNC_MOE_ROUTING_SIGMOID);
	const int softmax = !!(cmd.info.moe_routing.flags & CCV_NNC_MOE_ROUTING_SOFTMAX);
	if (sigmoid && softmax)
		return CCV_NNC_EXEC_INVALID;
	const int gathered_rows = single_input_token ? 1 : pair_count;
	if (kth <= 0 || expert_count < kth || token_count <= 0 || hidden <= 0 || cmd.info.moe_routing.weight_scale <= 0 ||
		!isfinite(cmd.info.moe_routing.normalization_epsilon) || cmd.info.moe_routing.normalization_epsilon < 0 ||
		(cmd.info.moe_routing.preselected != 0 && cmd.info.moe_routing.preselected != 1) ||
		ccv_nnc_tensor_nd(logits->info.dim) != 2 || ccv_nnc_tensor_nd(activation->info.dim) != 2 || activation->info.dim[0] != token_count ||
		(logits->info.datatype != CCV_32F && logits->info.datatype != CCV_16F) || route_weights->info.datatype != CCV_32F ||
		token_indices->info.datatype != CCV_32S || expert_indices->info.datatype != CCV_32S ||
		expert_counts->info.datatype != CCV_32S || activation->info.datatype != gathered->info.datatype ||
		(activation->info.datatype != CCV_32F && activation->info.datatype != CCV_16F && activation->info.datatype != CCV_16BF) ||
		gathered->info.dim[0] != gathered_rows || gathered->info.dim[1] != hidden ||
		ccv_nnc_tensor_count(route_weights->info) != pair_count || ccv_nnc_tensor_count(token_indices->info) != pair_count ||
		ccv_nnc_tensor_count(expert_indices->info) != group_count || ccv_nnc_tensor_count(expert_counts->info) != group_count ||
		(!CCV_IS_TENSOR_CONTIGUOUS(logits) && logits->stride[1] != 1) || !CCV_IS_TENSOR_CONTIGUOUS(route) ||
		!CCV_IS_TENSOR_CONTIGUOUS(activation) || !CCV_IS_TENSOR_CONTIGUOUS(gathered) ||
		!CCV_IS_TENSOR_CONTIGUOUS(route_weights) || !CCV_IS_TENSOR_CONTIGUOUS(token_indices) ||
		!CCV_IS_TENSOR_CONTIGUOUS(expert_indices) || !CCV_IS_TENSOR_CONTIGUOUS(expert_counts))
		return CCV_NNC_EXEC_INVALID;
	if (cmd.info.moe_routing.preselected)
	{
		if (route->info.datatype != CCV_32S || ccv_nnc_tensor_nd(route->info.dim) != 2 || route->info.dim[0] != token_count || route->info.dim[1] != kth)
			return CCV_NNC_EXEC_INVALID;
	} else if ((route->info.datatype != CCV_32F && route->info.datatype != CCV_16F) ||
		ccv_nnc_tensor_nd(route->info.dim) != 1 ||
		route->info.dim[0] != expert_count) {
		return CCV_NNC_EXEC_INVALID;
	}
	const int bias_f16 = !cmd.info.moe_routing.preselected && route->info.datatype == CCV_16F;
	const size_t workspace_size = sizeof(float) * expert_count * (bias_f16 ? 2 : 1) +
		sizeof(ccv_nnc_moe_routing_pair_t) * pair_count + sizeof(int) * kth;
	float* const probabilities = (float*)ccv_nnc_stream_context_get_workspace(stream_context, workspace_size, CCV_TENSOR_CPU_MEMORY);
	float* const converted_bias = probabilities + expert_count;
	ccv_nnc_moe_routing_pair_t* const pairs = (ccv_nnc_moe_routing_pair_t*)(converted_bias + (bias_f16 ? expert_count : 0));
	int* const selected = (int*)(pairs + pair_count);
	const float* bias = 0;
	if (!cmd.info.moe_routing.preselected)
	{
		if (bias_f16)
		{
			ccv_half_precision_to_float((const uint16_t*)route->data.f16, converted_bias, expert_count);
			bias = converted_bias;
		} else
			bias = route->data.f32;
	}
	int token;
	for (token = 0; token < token_count; token++)
	{
		int expert;
		if (logits->info.datatype == CCV_16F)
		{
			ccv_half_precision_to_float((const uint16_t*)logits->data.f16 + (size_t)token * logits_stride, probabilities, expert_count);
			if (!softmax)
				for (expert = 0; expert < expert_count; expert++)
					probabilities[expert] = _ccv_nnc_moe_routing_probability(probabilities[expert], sigmoid);
		} else {
			const float* const token_logits = logits->data.f32 + (size_t)token * logits_stride;
			for (expert = 0; expert < expert_count; expert++)
				probabilities[expert] = softmax ? token_logits[expert] : _ccv_nnc_moe_routing_probability(token_logits[expert], sigmoid);
		}
		if (softmax)
			_ccv_nnc_moe_routing_softmax(probabilities, expert_count);
		int slot;
		if (cmd.info.moe_routing.preselected)
		{
			for (slot = 0; slot < kth; slot++)
				selected[slot] = route->data.i32[token * kth + slot];
		} else {
			for (slot = 0; slot < kth; slot++)
				selected[slot] = -1;
			for (expert = 0; expert < expert_count; expert++)
			{
				const float score = probabilities[expert] + bias[expert];
				for (slot = 0; slot < kth; slot++)
					if (selected[slot] < 0 || score > probabilities[selected[slot]] + bias[selected[slot]])
					{
						int j;
						for (j = kth - 1; j > slot; j--)
							selected[j] = selected[j - 1];
						selected[slot] = expert;
						break;
					}
			}
		}
		float sum = 0;
		for (slot = 0; slot < kth; slot++)
		{
			if (selected[slot] < 0 || selected[slot] >= expert_count)
				return CCV_NNC_EXEC_INVALID;
			sum += probabilities[selected[slot]];
		}
		sum = cmd.info.moe_routing.normalization_epsilon > 0 ? sum + cmd.info.moe_routing.normalization_epsilon : ccv_max(sum, 6.103515625e-5f);
		for (slot = 0; slot < kth; slot++)
			pairs[token * kth + slot] = (ccv_nnc_moe_routing_pair_t){
				.expert = selected[slot],
				.token = token,
				.slot = slot,
				.weight = probabilities[selected[slot]] / sum * cmd.info.moe_routing.weight_scale,
			};
	}
	if (token_count > 1)
		_ccv_nnc_moe_routing_pair_sort(pairs, pair_count, 0);
	const size_t element_size = CCV_GET_DATA_TYPE_SIZE(activation->info.datatype);
	if (single_input_token)
		memcpy(gathered->data.u8, activation->data.u8, (size_t)hidden * element_size);
	int i;
	for (i = 0; i < pair_count; i++)
	{
		route_weights->data.f32[i] = pairs[i].weight;
		token_indices->data.i32[i] = pairs[i].token;
		if (!single_input_token)
			memcpy(gathered->data.u8 + (size_t)i * hidden * element_size,
				activation->data.u8 + (size_t)pairs[i].token * hidden * element_size,
				(size_t)hidden * element_size);
	}
	if (token_count == 1)
	{
		for (i = 0; i < kth; i++)
		{
			expert_indices->data.i32[i] = pairs[i].expert;
			expert_counts->data.i32[i] = 1;
		}
	} else {
		for (i = 0; i < group_count; i++)
		{
			expert_indices->data.i32[i] = -1;
			expert_counts->data.i32[i] = 0;
		}
		int group = -1;
		int last_expert = -1;
		for (i = 0; i < pair_count; i++)
		{
			if (pairs[i].expert != last_expert)
			{
				++group;
				assert(group < group_count);
				last_expert = pairs[i].expert;
				expert_indices->data.i32[group] = last_expert;
			}
			++expert_counts->data.i32[group];
		}
	}
	return CCV_NNC_EXEC_SUCCESS;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_MOE_ROUTING_FORWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_moe_routing_forw;
}
