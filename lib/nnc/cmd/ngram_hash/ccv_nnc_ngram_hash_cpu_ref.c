#include "ccv.h"
#include "ccv_internal.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "nnc/ccv_nnc_internal.h"

// Rows of hashed n-gram tables, as Qwen4's per-layer embedding and DeepSeek 4.1's Engram read them. A token
// position p reads context[p] for p < ngram - 1 and tokens[p - (ngram - 1)] after. Each of the T tokens has
// (ngram - 1) * heads_per_ngram rows in each of L tables; head h hashes the token with the g = h / heads_per_ngram + 1
// tokens before it: hash = map(token) * m[l, 0] ^ map(previous_1) * m[l, 1] ^ ... ^ map(previous_g) * m[l, g], in
// wrapping uint64, where a token older than an end of sequence reads as it and map is the token map, or none.
// The row is hash % size[l, h] + offset[l, h]. The next context is the last ngram - 1 + state_checkpoint_count
// positions, so the ngram - 1 positions before each of the last state_checkpoint_count + 1 tokens are its slices.
static int _ccv_nnc_ngram_hash_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (input_size < 5 || input_size > 6 || output_size < 1 || output_size > 2)
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_tensor_view_t* const context = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const tokens = (const ccv_nnc_tensor_view_t*)inputs[1];
	const ccv_nnc_tensor_view_t* const multipliers = (const ccv_nnc_tensor_view_t*)inputs[2];
	const ccv_nnc_tensor_view_t* const sizes = (const ccv_nnc_tensor_view_t*)inputs[3];
	const ccv_nnc_tensor_view_t* const offsets = (const ccv_nnc_tensor_view_t*)inputs[4];
	const ccv_nnc_tensor_view_t* const token_map = input_size > 5 ? (const ccv_nnc_tensor_view_t*)inputs[5] : 0;
	ccv_nnc_tensor_view_t* const rows = (ccv_nnc_tensor_view_t*)outputs[0];
	ccv_nnc_tensor_view_t* const context_out = output_size > 1 ? (ccv_nnc_tensor_view_t*)outputs[1] : 0;
	const int ngram = cmd.info.ngram_hash.ngram;
	const int heads_per_ngram = cmd.info.ngram_hash.heads_per_ngram;
	const int32_t eos = cmd.info.ngram_hash.eos;
	const int state_checkpoint_count = cmd.info.ngram_hash.state_checkpoint_count;
	if (ngram < 2 || heads_per_ngram < 1 || state_checkpoint_count < 0)
		return CCV_NNC_EXEC_INVALID;
	const int heads = (ngram - 1) * heads_per_ngram;
	const int T = ccv_nnc_tensor_count(tokens->info);
	const int multipliers_nd = ccv_nnc_tensor_nd(multipliers->info.dim);
	const int L = multipliers_nd >= 2 ? multipliers->info.dim[0] : 1;
	if (context->info.datatype != CCV_32S || tokens->info.datatype != CCV_32S || multipliers->info.datatype != CCV_64S ||
		sizes->info.datatype != CCV_32S || offsets->info.datatype != CCV_32S || rows->info.datatype != CCV_32S ||
		(token_map && token_map->info.datatype != CCV_32S) || (context_out && context_out->info.datatype != CCV_32S))
		return CCV_NNC_EXEC_INVALID;
	if (!CCV_IS_TENSOR_CONTIGUOUS(context) || !CCV_IS_TENSOR_CONTIGUOUS(tokens) || !CCV_IS_TENSOR_CONTIGUOUS(multipliers) ||
		!CCV_IS_TENSOR_CONTIGUOUS(sizes) || !CCV_IS_TENSOR_CONTIGUOUS(offsets) || !CCV_IS_TENSOR_CONTIGUOUS(rows) ||
		(token_map && !CCV_IS_TENSOR_CONTIGUOUS(token_map)) || (context_out && !CCV_IS_TENSOR_CONTIGUOUS(context_out)))
		return CCV_NNC_EXEC_INVALID;
	const int context_length = ngram - 1 + state_checkpoint_count;
	if (ccv_nnc_tensor_count(context->info) != ngram - 1 || L < 1 || ccv_nnc_tensor_count(multipliers->info) != (size_t)L * ngram ||
		ccv_nnc_tensor_count(sizes->info) != (size_t)L * heads || ccv_nnc_tensor_count(offsets->info) != (size_t)L * heads ||
		ccv_nnc_tensor_count(rows->info) != (size_t)L * T * heads || state_checkpoint_count > T ||
		(context_out && ccv_nnc_tensor_count(context_out->info) != context_length))
		return CCV_NNC_EXEC_INVALID;
	const int32_t* const context_data = context->data.i32;
	const int32_t* const tokens_data = tokens->data.i32;
	const uint64_t* const multipliers_data = (const uint64_t*)multipliers->data.i64;
	const int32_t* const sizes_data = sizes->data.i32;
	const int32_t* const offsets_data = offsets->data.i32;
	int i, l, t, g, h;
	for (i = 0; i < L * heads; i++)
		if (sizes_data[i] <= 0 || offsets_data[i] < 0)
			return CCV_NNC_EXEC_INVALID;
	const int vocabulary = token_map ? (int)ccv_nnc_tensor_count(token_map->info) : 0;
	const int32_t* const map = token_map ? token_map->data.i32 : 0;
	if (map)
	{
		for (i = 0; i < ngram - 1; i++)
			if (context_data[i] < 0 || context_data[i] >= vocabulary)
				return CCV_NNC_EXEC_INVALID;
		for (i = 0; i < T; i++)
			if (tokens_data[i] < 0 || tokens_data[i] >= vocabulary)
				return CCV_NNC_EXEC_INVALID;
		if (eos >= vocabulary)
			return CCV_NNC_EXEC_INVALID;
	}
	// The next context is a separate buffer: the rows read the context after it is written.
	if (context_out)
	{
		const uint8_t* const begin = (const uint8_t*)context_out->data.i32;
		const uint8_t* const end = begin + sizeof(int32_t) * context_length;
		const uint8_t* const context_begin = (const uint8_t*)context_data;
		const uint8_t* const tokens_begin = (const uint8_t*)tokens_data;
		if ((begin < context_begin + sizeof(int32_t) * (ngram - 1) && context_begin < end) ||
			(begin < tokens_begin + sizeof(int32_t) * T && tokens_begin < end))
			return CCV_NNC_EXEC_INVALID;
	}
	if (map)
	{
		for (l = 0; l < L; l++)
		{
			const uint64_t* const m = multipliers_data + l * ngram;
			const uint32_t* const layer_sizes = (const uint32_t*)sizes_data + l * heads;
			const uint32_t* const layer_offsets = (const uint32_t*)offsets_data + l * heads;
			int32_t* const layer_rows = rows->data.i32 + (size_t)l * T * heads;
			for (t = 0; t < T; t++)
			{
				const int position = ngram - 1 + t;
				uint64_t hash = (uint64_t)(uint32_t)map[tokens_data[t]] * m[0];
				int ended = 0;
				for (g = 1; g < ngram; g++)
				{
					const int p = position - g;
					const int32_t previous = eos >= 0 && ended ? eos : (p < ngram - 1 ? context_data[p] : tokens_data[p - (ngram - 1)]);
					hash ^= (uint64_t)(uint32_t)map[previous] * m[g];
					if (eos >= 0 && previous == eos)
						ended = 1;
					for (h = (g - 1) * heads_per_ngram; h < g * heads_per_ngram; h++)
						layer_rows[(size_t)t * heads + h] = (int32_t)(hash % layer_sizes[h] + layer_offsets[h]);
				}
			}
		}
	} else {
		for (l = 0; l < L; l++)
		{
			const uint64_t* const m = multipliers_data + l * ngram;
			const uint32_t* const layer_sizes = (const uint32_t*)sizes_data + l * heads;
			const uint32_t* const layer_offsets = (const uint32_t*)offsets_data + l * heads;
			int32_t* const layer_rows = rows->data.i32 + (size_t)l * T * heads;
			for (t = 0; t < T; t++)
			{
				const int position = ngram - 1 + t;
				uint64_t hash = (uint64_t)(uint32_t)tokens_data[t] * m[0];
				int ended = 0;
				for (g = 1; g < ngram; g++)
				{
					const int p = position - g;
					const int32_t previous = eos >= 0 && ended ? eos : (p < ngram - 1 ? context_data[p] : tokens_data[p - (ngram - 1)]);
					hash ^= (uint64_t)(uint32_t)previous * m[g];
					if (eos >= 0 && previous == eos)
						ended = 1;
					for (h = (g - 1) * heads_per_ngram; h < g * heads_per_ngram; h++)
						layer_rows[(size_t)t * heads + h] = (int32_t)(hash % layer_sizes[h] + layer_offsets[h]);
				}
			}
		}
	}
	if (context_out)
		for (i = 0; i < context_length; i++)
		{
			const int p = T - state_checkpoint_count + i;
			context_out->data.i32[i] = p < ngram - 1 ? context_data[p] : tokens_data[p - (ngram - 1)];
		}
	return CCV_NNC_EXEC_SUCCESS;
}

static int _ccv_nnc_ngram_hash_back(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	return CCV_NNC_EXEC_INVALID;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32S | CCV_64S;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_ngram_hash_forw;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_NGRAM_HASH_BACKWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32S | CCV_64S;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_ngram_hash_back;
}
