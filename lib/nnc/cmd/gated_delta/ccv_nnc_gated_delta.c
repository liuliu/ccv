#include "ccv.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_internal.h"
#include "ccv_nnc_gated_delta_internal.h"

static int _ccv_nnc_gated_delta_forw_bitmask(const ccv_nnc_cmd_param_t cmd, const int input_size, const int output_size, const uint64_t* const input_bitmasks, const int input_bitmask_size, const uint64_t* const output_bitmasks, const int output_bitmask_size)
{
	// Inputs: q, k, v, decay / log_decay ([B, T, Hv] per head or [B, T, Hv, Dk] per key channel), beta, state_in,
	// then with a sigmoid or softplus gate its bias and per head scale. Outputs: y, state_out.
	// In the Gated DeltaProduct form a token has R successive key/value updates.
	// Keys and values are [B,T,R*heads,dim] in reflection-major order. The fourth
	// input packs beta and the raw decay gate as [B,T,R+1,Hv], followed by
	// state_in, gate bias and gate scale. Decay and readout occur once per token.
	if (!_ccv_nnc_gated_delta_arity_is_valid(cmd, input_size, output_size))
		return 0;
	const uint64_t input_mask = (1u << input_size) - 1;
	return (input_bitmasks[0] & input_mask) == input_mask && (output_bitmasks[0] & 3u) == 3u;
}

static int _ccv_nnc_gated_delta_back_bitmask(const ccv_nnc_cmd_param_t cmd, const int input_size, const int output_size, const uint64_t* const input_bitmasks, const int input_bitmask_size, const uint64_t* const output_bitmasks, const int output_bitmask_size)
{
	return 0;
}

static int _ccv_nnc_gated_delta_allow_inplace(const ccv_nnc_cmd_param_t cmd, const int input_idx, const int input_size, const int output_idx, const int output_size)
{
	return cmd.gated_delta.state_checkpoint_count == 0 && input_idx == _ccv_nnc_gated_delta_state_index(input_size) && output_idx == 1;
}

static void _ccv_nnc_gated_delta_tensor_auto_forw(const ccv_nnc_cmd_param_t cmd, const ccv_nnc_tensor_param_t* const inputs, const int input_size, const ccv_nnc_hint_t hint, ccv_nnc_tensor_param_t* const outputs, const int output_size)
{
	assert(_ccv_nnc_gated_delta_arity_is_valid(cmd, input_size, output_size));
#ifndef NDEBUG
	const ccv_nnc_tensor_param_t* params[8];
	int i;
	for (i = 0; i < input_size; i++)
		params[i] = &inputs[i];
	assert(_ccv_nnc_gated_delta_shapes_are_valid(cmd, params, input_size));
#endif
	const int state_idx = _ccv_nnc_gated_delta_state_index(input_size);
	outputs[0] = inputs[2];
	outputs[0].dim[2] = inputs[state_idx].dim[1];
	outputs[1] = inputs[state_idx];
	outputs[1].dim[1] *= cmd.gated_delta.state_checkpoint_count + 1;
}

REGISTER_COMMAND(CCV_NNC_GATED_DELTA_FORWARD)(ccv_nnc_cmd_registry_t* const registry)
	FIND_BACKEND(ccv_nnc_gated_delta_cpu_ref.c, gpu/ccv_nnc_gated_delta_gpu_ref.cu, mps/ccv_nnc_gated_delta_mps.m)
{
	registry->bitmask = _ccv_nnc_gated_delta_forw_bitmask;
	registry->tensor_auto = _ccv_nnc_gated_delta_tensor_auto_forw;
	registry->allow_inplace = _ccv_nnc_gated_delta_allow_inplace;
}

REGISTER_COMMAND(CCV_NNC_GATED_DELTA_BACKWARD)(ccv_nnc_cmd_registry_t* const registry)
{
	registry->bitmask = _ccv_nnc_gated_delta_back_bitmask;
}

//@REGISTER_EASY_COMMAND_MACRO(CCV_NNC_GATED_DELTA_FORWARD)
#define CMD_GATED_DELTA_FORWARD_X_F(...) ("This should not be used, you should have 2 parameters for CMD_GATED_DELTA_FORWARD")
#define CMD_GATED_DELTA_FORWARD_X_2(_log_decay, _state_checkpoint_count) ccv_nnc_cmd(CCV_NNC_GATED_DELTA_FORWARD, 0, ((ccv_nnc_cmd_param_t){.size={.dim={1,1,1}},.gated_delta={.log_decay=(_log_decay),.state_checkpoint_count=(_state_checkpoint_count)}}), 0)
#define CMD_GATED_DELTA_FORWARD_X_SEL(_0, _1, _2, _FX, ...) _FX
#define CMD_GATED_DELTA_FORWARD(...) CMD_GATED_DELTA_FORWARD_X_SEL(CMD_GATED_DELTA_FORWARD_X_F, ##__VA_ARGS__, CMD_GATED_DELTA_FORWARD_X_2, CMD_GATED_DELTA_FORWARD_X_F, CMD_GATED_DELTA_FORWARD_X_F)(__VA_ARGS__)
