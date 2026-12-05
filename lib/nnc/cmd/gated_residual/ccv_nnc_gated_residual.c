#include "ccv.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "nnc/ccv_nnc_internal.h"

static int _ccv_nnc_gated_residual_allow_inplace(const ccv_nnc_cmd_param_t cmd, const int input_idx, const int input_size, const int output_idx, const int output_size)
{
	// The updated streams may replace the streams: each of their values is written after the mix has
	// read every stream, and reads only the streams at its position.
	return input_idx == 0 && output_idx == 2;
}

static int _ccv_nnc_gated_residual_forw_bitmask(const ccv_nnc_cmd_param_t cmd, const int input_size, const int output_size, const uint64_t* const input_bitmasks, const int input_bitmask_size, const uint64_t* const output_bitmasks, const int output_bitmask_size)
{
	// Inputs: streams [..., count * C], norm weights [count * C], down projection [R, count * C],
	// up projection [count * C, R], then optionally write_gate_weight [count, count * C], and the
	// previous block output [..., C] with prev_write_gate [..., count].
	// Outputs: mixed input x [..., C], optionally write_gate [..., count] when write_gate_weight
	// is given, and updated_streams [..., count * C] when block and prev_write_gate are given.
	if (input_size < 4 || input_size > 7 || output_size < 1 || output_size > 3)
		return 0;
	if ((input_bitmasks[0] & 15u) != 15u || (output_bitmasks[0] & 1u) != 1u)
		return 0;
	const int has_write_gate = input_size > 4 && ((input_bitmasks[0] >> 4) & 1);
	const int has_block = input_size > 5 && ((input_bitmasks[0] >> 5) & 1);
	const int has_prev_write_gate = input_size > 6 && ((input_bitmasks[0] >> 6) & 1);
	const int has_write_gate_out = output_size > 1 && ((output_bitmasks[0] >> 1) & 1);
	const int has_updated_streams = output_size > 2 && ((output_bitmasks[0] >> 2) & 1);
	if (has_block != has_prev_write_gate)
		return 0;
	if (has_write_gate_out != has_write_gate || has_updated_streams != has_block)
		return 0;
	return 1;
}

static int _ccv_nnc_gated_residual_back_bitmask(const ccv_nnc_cmd_param_t cmd, const int input_size, const int output_size, const uint64_t* const input_bitmasks, const int input_bitmask_size, const uint64_t* const output_bitmasks, const int output_bitmask_size)
{
	return 0;
}

static void _ccv_nnc_gated_residual_tensor_auto_forw(const ccv_nnc_cmd_param_t cmd, const ccv_nnc_tensor_param_t* const inputs, const int input_size, const ccv_nnc_hint_t hint, ccv_nnc_tensor_param_t* const outputs, const int output_size)
{
	assert(input_size >= 4 && input_size <= 7);
	assert(output_size >= 1 && output_size <= 3);
	const int count = ccv_max(cmd.gated_residual.count, 1);
	const int streams_nd = ccv_nnc_tensor_nd(inputs[0].dim);
	ccv_nnc_tensor_param_t params = inputs[0];
	params.datatype = CCV_32F;
	if (streams_nd < 1)
	{
		int i;
		for (i = 0; i < output_size; i++)
			outputs[i] = params;
		return;
	}
	const int width = inputs[0].dim[streams_nd - 1];
	outputs[0] = params;
	outputs[0].dim[streams_nd - 1] = width / count;
	if (output_size > 1)
	{
		outputs[1] = params;
		outputs[1].dim[streams_nd - 1] = count;
	}
	if (output_size > 2)
		outputs[2] = params;
}

REGISTER_COMMAND(CCV_NNC_GATED_RESIDUAL_FORWARD)(ccv_nnc_cmd_registry_t* const registry)
	FIND_BACKEND(ccv_nnc_gated_residual_cpu_ref.c, mps/ccv_nnc_gated_residual_mps.m)
{
	registry->bitmask = _ccv_nnc_gated_residual_forw_bitmask;
	registry->tensor_auto = _ccv_nnc_gated_residual_tensor_auto_forw;
	registry->allow_inplace = _ccv_nnc_gated_residual_allow_inplace;
}

REGISTER_COMMAND(CCV_NNC_GATED_RESIDUAL_BACKWARD)(ccv_nnc_cmd_registry_t* const registry)
	FIND_BACKEND(ccv_nnc_gated_residual_cpu_ref.c)
{
	registry->bitmask = _ccv_nnc_gated_residual_back_bitmask;
	registry->tensor_auto = ccv_nnc_hint_tensor_auto_backward_from_inputs;
}

//@REGISTER_EASY_COMMAND_MACRO(CCV_NNC_GATED_RESIDUAL_FORWARD)
#define CMD_GATED_RESIDUAL_FORWARD(_count, _epsilon, _scale) ccv_nnc_cmd(CCV_NNC_GATED_RESIDUAL_FORWARD, 0, ((ccv_nnc_cmd_param_t){.size={.dim={1,1,1}},.gated_residual={.count=(_count),.epsilon=(_epsilon),.scale=(_scale)}}), 0)
