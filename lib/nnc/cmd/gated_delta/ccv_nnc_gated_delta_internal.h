#ifndef GUARD_ccv_nnc_gated_delta_internal_h
#define GUARD_ccv_nnc_gated_delta_internal_h

#include "nnc/ccv_nnc_easy.h"

static inline int _ccv_nnc_gated_delta_arity_is_valid(const ccv_nnc_cmd_param_t cmd, const int input_size, const int output_size)
{
	if (output_size != 2 || (cmd.gated_delta.sigmoid_gate && cmd.gated_delta.softplus_gate))
		return 0;
	if (cmd.gated_delta.softplus_gate)
		return cmd.gated_delta.log_decay && (input_size == 7 || input_size == 8);
	return cmd.gated_delta.sigmoid_gate ? (cmd.gated_delta.log_decay && input_size == 8) : input_size == 6;
}

// With packed beta and decay the recurrent state moves up one slot.
static inline int _ccv_nnc_gated_delta_state_index(const int input_size)
{
	return input_size == 7 ? 4 : 5;
}

static inline int _ccv_nnc_gated_delta_shapes_are_valid(const ccv_nnc_cmd_param_t cmd, const ccv_nnc_tensor_param_t* const* const inputs, const int input_size)
{
	const int state_idx = _ccv_nnc_gated_delta_state_index(input_size);
	const int product = state_idx == 4;
	const int* const q = inputs[0]->dim;
	const int* const k = inputs[1]->dim;
	const int* const v = inputs[2]->dim;
	const int* const gate = inputs[3]->dim;
	const int* const state = inputs[state_idx]->dim;
	const int Hv = state[1];
	const int reflections = product ? gate[2] - 1 : 1;
	if (ccv_nnc_tensor_nd(q) != 4 || ccv_nnc_tensor_nd(k) != 4 || ccv_nnc_tensor_nd(v) != 4 || ccv_nnc_tensor_nd(state) != 4 ||
		cmd.gated_delta.state_checkpoint_count < 0 || cmd.gated_delta.state_checkpoint_count >= q[1] ||
		q[2] <= 0 || Hv <= 0 || Hv % q[2] != 0 || reflections <= 0 || k[2] != (int64_t)reflections * q[2] || k[3] != q[3] ||
		v[2] != (int64_t)reflections * Hv || state[0] != q[0] || state[2] != v[3] || state[3] != q[3])
		return 0;
	int i;
	for (i = 1; i < state_idx; i++)
		if (inputs[i]->dim[0] != q[0] || inputs[i]->dim[1] != q[1])
			return 0;
	const int gate_nd = ccv_nnc_tensor_nd(gate);
	if (product)
	{
		if (gate_nd != 4 || gate[3] != Hv)
			return 0;
	} else {
		if ((gate_nd != 3 && gate_nd != 4) || gate[2] != Hv || (gate_nd == 4 && gate[3] != q[3]) ||
			(cmd.gated_delta.sigmoid_gate && gate_nd != 4) || (cmd.gated_delta.softplus_gate && gate_nd != 3) ||
			ccv_nnc_tensor_nd(inputs[4]->dim) != 3 || inputs[4]->dim[2] != Hv)
			return 0;
	}
	if (cmd.gated_delta.sigmoid_gate || cmd.gated_delta.softplus_gate)
	{
		const size_t bias_count = cmd.gated_delta.sigmoid_gate ? (size_t)Hv * q[3] : Hv;
		if (ccv_nnc_tensor_count(*inputs[state_idx + 1]) != bias_count || ccv_nnc_tensor_count(*inputs[state_idx + 2]) != Hv)
			return 0;
	}
	return 1;
}

// Elements between consecutive tokens (dimension 1).
static inline size_t _ccv_nnc_gated_delta_row_stride(const ccv_nnc_tensor_t* const tensor)
{
	const int nd = ccv_nnc_tensor_nd(tensor->info.dim);
	if (CCV_IS_TENSOR_VIEW(tensor))
		return ((const ccv_nnc_tensor_view_t*)tensor)->stride[1];
	size_t stride = 1;
	int i;
	for (i = 2; i < nd; i++)
		stride *= tensor->info.dim[i];
	return stride;
}

// Everything below a token row is packed, and batches follow each other row by row.
static inline int _ccv_nnc_gated_delta_rows_are_packed(const ccv_nnc_tensor_t* const tensor)
{
	if (!CCV_IS_TENSOR_VIEW(tensor) || CCV_IS_TENSOR_CONTIGUOUS(tensor))
		return 1;
	const ccv_nnc_tensor_view_t* const view = (const ccv_nnc_tensor_view_t*)tensor;
	const int nd = ccv_nnc_tensor_nd(tensor->info.dim);
	int i;
	int stride = 1;
	for (i = nd - 1; i >= 2; i--)
	{
		if (view->stride[i] != stride)
			return 0;
		stride *= tensor->info.dim[i];
	}
	return view->stride[1] >= stride && (tensor->info.dim[0] == 1 || view->stride[0] == view->stride[1] * tensor->info.dim[1]);
}

static inline int _ccv_nnc_gated_delta_tensors_are_valid(const ccv_nnc_cmd_param_t cmd, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size)
{
	if (!_ccv_nnc_gated_delta_arity_is_valid(cmd, input_size, output_size) || !outputs[0] || !outputs[1])
		return 0;
	const int state_idx = _ccv_nnc_gated_delta_state_index(input_size);
	const ccv_nnc_tensor_param_t* params[8];
	int i;
	for (i = 0; i < input_size; i++)
	{
		const ccv_nnc_tensor_t* const tensor = inputs[i];
		if (!tensor)
			return 0;
		params[i] = &tensor->info;
		if (i < state_idx)
		{
			if (!_ccv_nnc_gated_delta_rows_are_packed(tensor))
				return 0;
		} else if (tensor->info.datatype != CCV_32F || !CCV_IS_TENSOR_CONTIGUOUS(tensor))
			return 0;
	}
	if (!_ccv_nnc_gated_delta_shapes_are_valid(cmd, params, input_size))
		return 0;
	const int* const state = params[state_idx]->dim;
	const int* const y = outputs[0]->info.dim;
	const int* const next = outputs[1]->info.dim;
	return CCV_IS_TENSOR_CONTIGUOUS(outputs[0]) && CCV_IS_TENSOR_CONTIGUOUS(outputs[1]) &&
		ccv_nnc_tensor_nd(y) == 4 && y[0] == state[0] && y[1] == params[0]->dim[1] && y[2] == state[1] && y[3] == state[2] &&
		ccv_nnc_tensor_nd(next) == 4 && next[0] == state[0] && next[1] == (int64_t)state[1] * (cmd.gated_delta.state_checkpoint_count + 1) &&
		next[2] == state[2] && next[3] == state[3];
}

#endif
