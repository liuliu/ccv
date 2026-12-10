#include "ccv.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_internal.h"
#include "nnc/ccv_nnc_easy.h"

static int _ccv_nnc_ngram_lookup_forw_bitmask(const ccv_nnc_cmd_param_t cmd, const int input_size, const int output_size, const uint64_t* const input_bitmasks, const int input_bitmask_size, const uint64_t* const output_bitmasks, const int output_bitmask_size)
{
	// Inputs: the table [total_rows, head_dim + head_dim / 32] and the rows [T, heads] or [N].
	// Output: the decoded rows [T, heads * head_dim] or [N, head_dim].
	if (input_size != 2 || output_size != 1)
		return 0;
	if ((input_bitmasks[0] & 3u) != 3u || (output_bitmasks[0] & 1u) != 1u)
		return 0;
	return 1;
}

static int _ccv_nnc_ngram_lookup_back_bitmask(const ccv_nnc_cmd_param_t cmd, const int input_size, const int output_size, const uint64_t* const input_bitmasks, const int input_bitmask_size, const uint64_t* const output_bitmasks, const int output_bitmask_size)
{
	return 0;
}

static void _ccv_nnc_ngram_lookup_tensor_auto_forw(const ccv_nnc_cmd_param_t cmd, const ccv_nnc_tensor_param_t* const inputs, const int input_size, const ccv_nnc_hint_t hint, ccv_nnc_tensor_param_t* const outputs, const int output_size)
{
	assert(input_size == 2);
	assert(output_size == 1);
	// Each row's values follow its head's, so the last dimension widens by head_dim; [N] becomes [N, head_dim].
	const int rows_nd = ccv_nnc_tensor_nd(inputs[1].dim);
	outputs[0] = inputs[1];
	outputs[0].datatype = CCV_16F;
	if (rows_nd <= 1)
	{
		memset(outputs[0].dim, 0, sizeof(outputs[0].dim));
		outputs[0].dim[0] = ccv_nnc_tensor_count(inputs[1]);
		outputs[0].dim[1] = cmd.ngram_lookup.head_dim;
	} else
		outputs[0].dim[rows_nd - 1] *= cmd.ngram_lookup.head_dim;
}

REGISTER_COMMAND(CCV_NNC_NGRAM_LOOKUP_FORWARD)(ccv_nnc_cmd_registry_t* const registry)
	FIND_BACKEND(ccv_nnc_ngram_lookup_cpu_ref.c, mps/ccv_nnc_ngram_lookup_mps.m)
{
	registry->bitmask = _ccv_nnc_ngram_lookup_forw_bitmask;
	registry->tensor_auto = _ccv_nnc_ngram_lookup_tensor_auto_forw;
}

REGISTER_COMMAND(CCV_NNC_NGRAM_LOOKUP_BACKWARD)(ccv_nnc_cmd_registry_t* const registry)
	FIND_BACKEND(ccv_nnc_ngram_lookup_cpu_ref.c)
{
	registry->bitmask = _ccv_nnc_ngram_lookup_back_bitmask;
	registry->tensor_auto = ccv_nnc_hint_tensor_auto_backward_from_inputs;
}

//@REGISTER_EASY_COMMAND_MACRO(CCV_NNC_NGRAM_LOOKUP_FORWARD)
#define CMD_NGRAM_LOOKUP_FORWARD(_head_dim, _cache_rows) ccv_nnc_cmd(CCV_NNC_NGRAM_LOOKUP_FORWARD, 0, ((ccv_nnc_cmd_param_t){.size={.dim={1,1,1}},.ngram_lookup={.head_dim=(_head_dim),.cache_rows=(_cache_rows)}}), 0)
