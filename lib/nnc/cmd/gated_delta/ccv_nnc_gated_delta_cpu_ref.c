#include "ccv.h"
#include "ccv_internal.h"
#include "nnc/ccv_nnc.h"
#include "ccv_nnc_gated_delta_internal.h"
#include "nnc/ccv_nnc_internal.h"
#include <math.h>
#include <string.h>

static inline float _ccv_nnc_gated_delta_sigmoid(const float x)
{
	return 1 / (1 + expf(-x));
}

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
	const int state_history_count = state_checkpoint_count + 1;
	if (q->info.datatype != CCV_32F || k->info.datatype != CCV_32F || v->info.datatype != CCV_32F ||
		log_decay->info.datatype != CCV_32F || beta->info.datatype != CCV_32F ||
		y->info.datatype != CCV_32F || state_out->info.datatype != CCV_32F)
		return CCV_NNC_EXEC_INVALID;
	const int log_decay_input = cmd.info.gated_delta.log_decay;
	const int qk_l2norm = cmd.info.gated_delta.qk_l2norm;
	// FLA's KDA L2 norm, x / sqrt(sum(x^2) + 1e-6).
	const float l2norm_epsilon = 1e-6;
	const float q_scale = cmd.info.gated_delta.q_scale;
	const float gate_lower_bound = cmd.info.gated_delta.gate_lower_bound;
	const int sigmoid_beta = cmd.info.gated_delta.sigmoid_beta;
	const float* const gate_bias = gated ? inputs[state_idx + 1]->data.f32 : 0;
	const float* const gate_scale = gated ? inputs[state_idx + 2]->data.f32 : 0;
	const size_t q_row_stride = _ccv_nnc_gated_delta_row_stride(q);
	const size_t k_row_stride = _ccv_nnc_gated_delta_row_stride(k);
	const size_t v_row_stride = _ccv_nnc_gated_delta_row_stride(v);
	const size_t gate_row_stride = _ccv_nnc_gated_delta_row_stride(log_decay);
	const size_t beta_row_stride = _ccv_nnc_gated_delta_row_stride(beta);
	const int hv_per_hk = Hv / Hk;
	float* const k_row = (float*)ccmalloc(sizeof(float) * Dk);
	const float* const qp = q->data.f32;
	const float* const kp = k->data.f32;
	const float* const vp = v->data.f32;
	const float* const gp = log_decay->data.f32 + (product ? reflections * Hv : 0);
	const float* const betap = beta->data.f32;
	const float* const state_inp = state_in->data.f32;
	float* const yp = y->data.f32;
	float* const state_outp = state_out->data.f32;
	int b, hv, dv, t, r, dk;
	for (b = 0; b < B; b++)
		for (hv = 0; hv < Hv; hv++)
		{
			const int hk = hv / hv_per_hk;
			for (dv = 0; dv < Dv; dv++)
			{
				const size_t state_in_offset = (((size_t)b * Hv + hv) * Dv + dv) * Dk;
				const size_t final_state_offset = (((size_t)b * state_history_count * Hv + hv) * Dv + dv) * Dk;
				if (state_inp != state_outp)
					memcpy(state_outp + final_state_offset, state_inp + state_in_offset, sizeof(float) * Dk);
				float* const state_row = state_outp + final_state_offset;
				for (t = 0; t < T; t++)
				{
					const size_t row = (size_t)b * T + t;
					const float* const decay_row = gp + row * gate_row_stride + (size_t)hv * (channel_decay ? Dk : 1);
					// The softplus gate's log decay is -scale * softplus(gate + bias), with softplus as in EWSOFTPLUS.
					const float head_gate = softplus_gate ? -gate_scale[hv] * ((decay_row[0] + gate_bias[hv] > 0) ? decay_row[0] + gate_bias[hv] + log1pf(expf(-(decay_row[0] + gate_bias[hv]))) : log1pf(expf(decay_row[0] + gate_bias[hv]))) : decay_row[0];
					const float head_decay = channel_decay ? 0 : (log_decay_input ? expf(head_gate) : head_gate);
					for (dk = 0; dk < Dk; dk++)
					{
						float decay = head_decay;
						if (channel_decay)
						{
							const float gate = sigmoid_gate ? gate_lower_bound * _ccv_nnc_gated_delta_sigmoid(gate_scale[hv] * (decay_row[dk] + gate_bias[(size_t)hv * Dk + dk])) : decay_row[dk];
							decay = log_decay_input ? expf(gate) : gate;
						}
						state_row[dk] *= decay;
					}
					for (r = 0; r < reflections; r++)
					{
						const float* const k_in = kp + row * k_row_stride + ((size_t)r * Hk + hk) * Dk;
						float k_norm = 1;
						if (qk_l2norm)
						{
							float k_sum = 0;
							for (dk = 0; dk < Dk; dk++)
								k_sum += k_in[dk] * k_in[dk];
							k_norm = 1 / sqrtf(k_sum + l2norm_epsilon);
						}
						float memory = 0;
						for (dk = 0; dk < Dk; dk++)
						{
							k_row[dk] = k_in[dk] * k_norm;
							memory += state_row[dk] * k_row[dk];
						}
						const float v_in = vp[row * v_row_stride + ((size_t)r * Hv + hv) * Dv + dv];
						const float beta_in = betap[row * beta_row_stride + (size_t)r * Hv + hv];
						const float delta = (v_in - memory) * (sigmoid_beta ? _ccv_nnc_gated_delta_sigmoid(beta_in) : beta_in);
						for (dk = 0; dk < Dk; dk++)
							state_row[dk] += delta * k_row[dk];
					}
					const float* const q_in = qp + row * q_row_stride + (size_t)hk * Dk;
					float q_norm = 1;
					if (qk_l2norm)
					{
						float q_sum = 0;
						for (dk = 0; dk < Dk; dk++)
							q_sum += q_in[dk] * q_in[dk];
						q_norm = q_scale / sqrtf(q_sum + l2norm_epsilon);
					}
					float out = 0;
					for (dk = 0; dk < Dk; dk++)
						out += state_row[dk] * (q_in[dk] * q_norm);
					yp[(row * Hv + hv) * Dv + dv] = out;
					const int history_index = T - 1 - t;
					if (history_index > 0 && history_index <= state_checkpoint_count)
					{
						const size_t checkpoint_state_offset = (((size_t)b * state_history_count * Hv + history_index * Hv + hv) * Dv + dv) * Dk;
						memcpy(state_outp + checkpoint_state_offset, state_row, sizeof(float) * Dk);
					}
				}
			}
		}
	ccfree(k_row);
	return CCV_NNC_EXEC_SUCCESS;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_GATED_DELTA_FORWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_gated_delta_forw;
}
