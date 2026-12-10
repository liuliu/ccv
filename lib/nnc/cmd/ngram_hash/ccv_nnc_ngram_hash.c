#include "ccv.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_internal.h"
#include "nnc/ccv_nnc_easy.h"

static int _ccv_nnc_ngram_hash_forw_bitmask(const ccv_nnc_cmd_param_t cmd, const int input_size, const int output_size, const uint64_t* const input_bitmasks, const int input_bitmask_size, const uint64_t* const output_bitmasks, const int output_bitmask_size)
{
	// Inputs: the ngram - 1 tokens before [ngram - 1], the tokens [T], the multipliers [L, ngram], each head's
	// table size [L, heads] and first row [L, heads], then optionally the token map [vocabulary].
	// Outputs: the rows [L, T, heads], then optionally the next context [ngram - 1 + state_checkpoint_count].
	if (input_size < 5 || input_size > 6 || output_size < 1 || output_size > 2)
		return 0;
	if ((input_bitmasks[0] & 31u) != 31u || (output_bitmasks[0] & 1u) != 1u)
		return 0;
	return 1;
}

static int _ccv_nnc_ngram_hash_back_bitmask(const ccv_nnc_cmd_param_t cmd, const int input_size, const int output_size, const uint64_t* const input_bitmasks, const int input_bitmask_size, const uint64_t* const output_bitmasks, const int output_bitmask_size)
{
	return 0;
}

static void _ccv_nnc_ngram_hash_tensor_auto_forw(const ccv_nnc_cmd_param_t cmd, const ccv_nnc_tensor_param_t* const inputs, const int input_size, const ccv_nnc_hint_t hint, ccv_nnc_tensor_param_t* const outputs, const int output_size)
{
	assert(input_size >= 5 && input_size <= 6);
	assert(output_size >= 1 && output_size <= 2);
	const int heads = (cmd.ngram_hash.ngram - 1) * cmd.ngram_hash.heads_per_ngram;
	// With multipliers [L, ngram], the rows are [L, T, heads], so each layer's rows are contiguous.
	const int multipliers_nd = ccv_nnc_tensor_nd(inputs[2].dim);
	const int T = ccv_nnc_tensor_count(inputs[1]);
	outputs[0] = inputs[1];
	memset(outputs[0].dim, 0, sizeof(outputs[0].dim));
	// Without tokens there are no rows: a 0 would end the dimensions early, so they stay empty.
	if (T > 0 && multipliers_nd >= 2)
	{
		outputs[0].dim[0] = inputs[2].dim[0];
		outputs[0].dim[1] = T;
		outputs[0].dim[2] = heads;
	} else if (T > 0) {
		outputs[0].dim[0] = T;
		outputs[0].dim[1] = heads;
	}
	outputs[0].datatype = CCV_32S;
	if (output_size > 1)
	{
		outputs[1] = inputs[0];
		memset(outputs[1].dim, 0, sizeof(outputs[1].dim));
		outputs[1].dim[0] = cmd.ngram_hash.ngram - 1 + cmd.ngram_hash.state_checkpoint_count;
		outputs[1].datatype = CCV_32S;
	}
}

REGISTER_COMMAND(CCV_NNC_NGRAM_HASH_FORWARD)(ccv_nnc_cmd_registry_t* const registry)
	FIND_BACKEND(ccv_nnc_ngram_hash_cpu_ref.c, mps/ccv_nnc_ngram_hash_mps.m)
{
	registry->bitmask = _ccv_nnc_ngram_hash_forw_bitmask;
	registry->tensor_auto = _ccv_nnc_ngram_hash_tensor_auto_forw;
}

REGISTER_COMMAND(CCV_NNC_NGRAM_HASH_BACKWARD)(ccv_nnc_cmd_registry_t* const registry)
	FIND_BACKEND(ccv_nnc_ngram_hash_cpu_ref.c)
{
	registry->bitmask = _ccv_nnc_ngram_hash_back_bitmask;
	registry->tensor_auto = ccv_nnc_hint_tensor_auto_backward_from_inputs;
}

//@REGISTER_EASY_COMMAND_MACRO(CCV_NNC_NGRAM_HASH_FORWARD)
#define CMD_NGRAM_HASH_FORWARD(_ngram, _heads_per_ngram, _eos, _state_checkpoint_count) ccv_nnc_cmd(CCV_NNC_NGRAM_HASH_FORWARD, 0, ((ccv_nnc_cmd_param_t){.size={.dim={1,1,1}},.ngram_hash={.ngram=(_ngram),.heads_per_ngram=(_heads_per_ngram),.eos=(_eos),.state_checkpoint_count=(_state_checkpoint_count)}}), 0)
