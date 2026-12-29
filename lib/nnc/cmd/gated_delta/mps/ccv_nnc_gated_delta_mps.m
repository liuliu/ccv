#include <ccv.h>
#include <ccv_internal.h>
#include <nnc/ccv_nnc.h>
#include "../ccv_nnc_gated_delta_internal.h"
#include <nnc/ccv_nnc_internal.h>
#include <nnc/mps/ccv_nnc_mps.h>

enum {
	CCV_NNC_MFA_MTL_DATA_TYPE_FLOAT = 3,
	CCV_NNC_MFA_MTL_DATA_TYPE_HALF = 16,
	CCV_NNC_MFA_MTL_DATA_TYPE_BFLOAT = 121,
};

static int _ccv_nnc_gated_delta_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (!_ccv_nnc_gated_delta_tensors_are_valid(cmd.info, inputs, input_size, outputs, output_size))
		return CCV_NNC_EXEC_INVALID;
	const int sigmoid_gate = cmd.info.gated_delta.sigmoid_gate;
	const int softplus_gate = cmd.info.gated_delta.softplus_gate;
	const int gated = sigmoid_gate || softplus_gate;
	const int state_idx = _ccv_nnc_gated_delta_state_index(input_size);
	const int product = state_idx == 4;
	const ccv_nnc_tensor_t* const q = inputs[0];
	const ccv_nnc_tensor_t* const k = inputs[1];
	const ccv_nnc_tensor_t* const v = inputs[2];
	const ccv_nnc_tensor_t* const log_decay = inputs[3];
	const ccv_nnc_tensor_t* const beta = inputs[state_idx - 1];
	const ccv_nnc_tensor_t* const state_in = inputs[state_idx];
	ccv_nnc_tensor_t* const y = outputs[0];
	ccv_nnc_tensor_t* const state_out = outputs[1];
	const int B = q->info.dim[0];
	const int T = q->info.dim[1];
	const int Hk = q->info.dim[2];
	const int Dk = q->info.dim[3];
	const int Hv = state_in->info.dim[1];
	const int Dv = v->info.dim[3];
	const int reflections = product ? beta->info.dim[2] - 1 : 1;
	const int channel_decay = !product && ccv_nnc_tensor_nd(log_decay->info.dim) == 4;
	const int state_checkpoint_count = cmd.info.gated_delta.state_checkpoint_count;
	@autoreleasepool {
		ccv_nnc_mfa_context_t* context = ccv_nnc_default_mfa_context();
		if (!ccv_nnc_mfa_context_supported(context) || (ccv_nnc_flags() & CCV_NNC_DISABLE_MFA))
			return CCV_NNC_EXEC_INVALID;
		const int input_datatype = q->info.datatype;
		// A raw sigmoid or softplus gate may come straight from a projection in the input datatype.
		if ((input_datatype != CCV_32F && input_datatype != CCV_16F && input_datatype != CCV_16BF) ||
			k->info.datatype != input_datatype || v->info.datatype != input_datatype ||
			(log_decay->info.datatype != CCV_32F && !(gated && log_decay->info.datatype == input_datatype)) || (beta->info.datatype != CCV_32F && beta->info.datatype != input_datatype) ||
			state_in->info.datatype != CCV_32F || y->info.datatype != input_datatype || state_out->info.datatype != CCV_32F)
			return CCV_NNC_EXEC_INVALID;
		ccv_nnc_mfa_gated_delta_params_t params = {
			.batch_size = (uint32_t)B,
			.sequence_length = (uint32_t)T,
			.reflections = (uint32_t)reflections,
			.key_head_count = (uint32_t)Hk,
			.value_head_count = (uint32_t)Hv,
			.key_dim = (uint32_t)Dk,
			.value_dim = (uint32_t)Dv,
			.data_type = input_datatype == CCV_16F ? CCV_NNC_MFA_MTL_DATA_TYPE_HALF : (input_datatype == CCV_16BF ? CCV_NNC_MFA_MTL_DATA_TYPE_BFLOAT : CCV_NNC_MFA_MTL_DATA_TYPE_FLOAT),
			.beta_data_type = beta->info.datatype == CCV_16F ? CCV_NNC_MFA_MTL_DATA_TYPE_HALF : (beta->info.datatype == CCV_16BF ? CCV_NNC_MFA_MTL_DATA_TYPE_BFLOAT : CCV_NNC_MFA_MTL_DATA_TYPE_FLOAT),
			.state_checkpoint_count = (uint32_t)state_checkpoint_count,
			.decay_data_type = log_decay->info.datatype == CCV_16F ? CCV_NNC_MFA_MTL_DATA_TYPE_HALF : (log_decay->info.datatype == CCV_16BF ? CCV_NNC_MFA_MTL_DATA_TYPE_BFLOAT : CCV_NNC_MFA_MTL_DATA_TYPE_FLOAT),
			.q_row_stride = _ccv_nnc_gated_delta_row_stride(q),
			.k_row_stride = _ccv_nnc_gated_delta_row_stride(k),
			.v_row_stride = _ccv_nnc_gated_delta_row_stride(v),
			.decay_row_stride = _ccv_nnc_gated_delta_row_stride(log_decay),
			.beta_row_stride = _ccv_nnc_gated_delta_row_stride(beta),
			.q_scale = cmd.info.gated_delta.q_scale,
			.gate_lower_bound = cmd.info.gated_delta.gate_lower_bound,
			.log_decay = cmd.info.gated_delta.log_decay != 0,
			.channel_decay = channel_decay,
			.loadM = !!(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M),
			.qk_l2norm = cmd.info.gated_delta.qk_l2norm != 0,
			.sigmoid_gate = sigmoid_gate != 0,
			.sigmoid_beta = cmd.info.gated_delta.sigmoid_beta != 0,
			.softplus_gate = softplus_gate != 0,
		};
		ccv_nnc_mfa_prepare_gated_delta(context, params);
		mtl_command_batch_t* command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
		// The sigmoid or softplus gate's bias and scale follow at 9 and 10; without a gate, the decay stands in.
		mtl_buffer_t* tensors[11] = {
			mpgetbuffer(inputs[0]),
			mpgetbuffer(inputs[1]),
			mpgetbuffer(inputs[2]),
			mpgetbuffer(inputs[3]),
			mpgetbuffer(inputs[state_idx - 1]),
			mpgetbuffer(inputs[state_idx]),
			mpgetbuffer(outputs[0]),
			mpgetbuffer(outputs[1]),
			NULL,
			mpgetbuffer(inputs[gated ? state_idx + 1 : 3]),
			mpgetbuffer(inputs[gated ? state_idx + 2 : 3]),
		};
		size_t tensor_offsets[11] = {
			q->dataof,
			k->dataof,
			v->dataof,
			log_decay->dataof + (product ? (size_t)reflections * Hv * CCV_GET_DATA_TYPE_SIZE(log_decay->info.datatype) : 0),
			beta->dataof,
			state_in->dataof,
			y->dataof,
			state_out->dataof,
			0,
			gated ? inputs[state_idx + 1]->dataof : log_decay->dataof,
			gated ? inputs[state_idx + 2]->dataof : log_decay->dataof,
		};
		ccv_nnc_mfa_encode_gated_delta(context, params, command_batch, tensors, tensor_offsets);
		ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
	}
	return CCV_NNC_EXEC_SUCCESS;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_GATED_DELTA_FORWARD, CCV_NNC_BACKEND_MPS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_gated_delta_forw;
}
