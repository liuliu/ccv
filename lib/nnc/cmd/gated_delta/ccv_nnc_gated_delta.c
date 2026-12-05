#include "ccv.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_internal.h"

static int _ccv_nnc_gated_delta_forw_bitmask(const ccv_nnc_cmd_param_t cmd, const int input_size, const int output_size, const uint64_t* const input_bitmasks, const int input_bitmask_size, const uint64_t* const output_bitmasks, const int output_bitmask_size)
{
	// Inputs: q, k, v, decay / log_decay ([B, T, Hv] per head or [B, T, Hv, Dk] per key channel), beta, state_in,
	// then with a sigmoid or softplus gate its bias and per head scale. Outputs: y, state_out.
	const int expected_input_size = (cmd.gated_delta.sigmoid_gate || cmd.gated_delta.softplus_gate) ? 8 : 6;
	const uint64_t input_mask = (1u << expected_input_size) - 1;
	if (input_size == expected_input_size && output_size == 2 && (input_bitmasks[0] & input_mask) == input_mask && (output_bitmasks[0] & 3u) == 3u)
		return 1;
	return 0;
}

static int _ccv_nnc_gated_delta_back_bitmask(const ccv_nnc_cmd_param_t cmd, const int input_size, const int output_size, const uint64_t* const input_bitmasks, const int input_bitmask_size, const uint64_t* const output_bitmasks, const int output_bitmask_size)
{
	return 0;
}

static int _ccv_nnc_gated_delta_allow_inplace(const ccv_nnc_cmd_param_t cmd, const int input_idx, const int input_size, const int output_idx, const int output_size)
{
	if (cmd.gated_delta.state_checkpoint_count == 0 && input_idx == 5 && output_idx == 1)
		return 1;
	return 0;
}

static void _ccv_nnc_gated_delta_tensor_auto_forw(const ccv_nnc_cmd_param_t cmd, const ccv_nnc_tensor_param_t* const inputs, const int input_size, const ccv_nnc_hint_t hint, ccv_nnc_tensor_param_t* const outputs, const int output_size)
{
	assert(input_size == ((cmd.gated_delta.sigmoid_gate || cmd.gated_delta.softplus_gate) ? 8 : 6));
	assert(output_size == 2);
	const int q_nd = ccv_nnc_tensor_nd(inputs[0].dim);
	const int k_nd = ccv_nnc_tensor_nd(inputs[1].dim);
	const int v_nd = ccv_nnc_tensor_nd(inputs[2].dim);
	const int log_decay_nd = ccv_nnc_tensor_nd(inputs[3].dim);
	const int beta_nd = ccv_nnc_tensor_nd(inputs[4].dim);
	const int state_nd = ccv_nnc_tensor_nd(inputs[5].dim);
	const int state_checkpoint_count = cmd.gated_delta.state_checkpoint_count;
	assert(q_nd == 4);
	assert(k_nd == 4);
	assert(v_nd == 4);
	assert(log_decay_nd == 3 || log_decay_nd == 4);
	assert(beta_nd == 3);
	assert(state_nd == 4);
	assert(state_checkpoint_count >= 0);
	assert(state_checkpoint_count < inputs[0].dim[1]);
	assert(inputs[0].dim[0] == inputs[1].dim[0]);
	assert(inputs[0].dim[0] == inputs[2].dim[0]);
	assert(inputs[0].dim[1] == inputs[1].dim[1]);
	assert(inputs[0].dim[1] == inputs[2].dim[1]);
	assert(inputs[0].dim[2] == inputs[1].dim[2]);
	assert(inputs[0].dim[3] == inputs[1].dim[3]);
	assert(inputs[2].dim[2] % inputs[0].dim[2] == 0);
	assert(inputs[3].dim[0] == inputs[0].dim[0]);
	assert(inputs[3].dim[1] == inputs[0].dim[1]);
	assert(inputs[3].dim[2] == inputs[2].dim[2]);
	assert(log_decay_nd == 3 || inputs[3].dim[3] == inputs[0].dim[3]);
	assert(inputs[4].dim[0] == inputs[3].dim[0]);
	assert(inputs[4].dim[1] == inputs[3].dim[1]);
	assert(inputs[4].dim[2] == inputs[3].dim[2]);
	assert(inputs[5].dim[0] == inputs[0].dim[0]);
	assert(inputs[5].dim[1] == inputs[2].dim[2]);
	assert(inputs[5].dim[2] == inputs[2].dim[3]);
	assert(inputs[5].dim[3] == inputs[0].dim[3]);
	outputs[0] = inputs[2];
	outputs[1] = inputs[5];
	outputs[1].dim[1] = inputs[5].dim[1] * (state_checkpoint_count + 1);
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
