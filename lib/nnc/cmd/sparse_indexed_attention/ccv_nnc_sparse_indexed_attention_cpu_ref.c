#include "ccv.h"
#include "ccv_internal.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "nnc/ccv_nnc_internal.h"
#include <float.h>
#include <math.h>
#include <string.h>

static int _ccv_nnc_sparse_indexed_attention_dense_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const q, ccv_nnc_tensor_t* const dense_k, ccv_nnc_tensor_t* const dense_v, ccv_nnc_tensor_t* const sinks, ccv_nnc_tensor_t* const out, ccv_nnc_stream_context_t* const stream_context)
{
	ccv_nnc_cmd_t attention = CMD_SCALED_DOT_PRODUCT_ATTENTION_FORWARD(cmd.info.sparse_indexed_attention.scale, cmd.info.sparse_indexed_attention.is_causal);
	attention.info.scaled_dot_product_attention.attention_sinks = cmd.info.sparse_indexed_attention.attention_sinks;
	attention.info.scaled_dot_product_attention.sliding_window = cmd.info.sparse_indexed_attention.sliding_window;
	ccv_nnc_tensor_t* attention_inputs[] = {
		q,
		dense_k,
		dense_v,
		0, 0, 0, 0, 0,
		sinks,
	};
	ccv_nnc_tensor_t* attention_outputs[] = { out };
	return ccv_nnc_cmd_exec(attention, hint, flags, attention_inputs, sinks ? 9 : 3, attention_outputs, 1, stream_context);
}

static inline void _ccv_nnc_sparse_indexed_attention_attend_row(const float* const q, const float* const k, const float* const v, const int D, const int value_dim, const float scale, double* const maxval, double* const sumval, double* const acc)
{
	int d;
	double score = 0;
	for (d = 0; d < D; d++)
		score += (double)q[d] * (double)k[d];
	score *= (double)scale;
	const double old_maxval = *maxval;
	const double new_maxval = ccv_max(old_maxval, score);
	const double old_scale = exp(old_maxval - new_maxval);
	const double row_scale = exp(score - new_maxval);
	for (d = 0; d < value_dim; d++)
		acc[d] = acc[d] * old_scale + (double)v[d] * row_scale;
	*sumval = *sumval * old_scale + row_scale;
	*maxval = new_maxval;
}

static inline void _ccv_nnc_sparse_indexed_attention_attend_sink(const float sink, const int D, double* const maxval, double* const sumval, double* const acc)
{
	const double score = (double)sink;
	const double old_maxval = *maxval;
	const double new_maxval = ccv_max(old_maxval, score);
	const double old_scale = exp(old_maxval - new_maxval);
	int d;
	for (d = 0; d < D; d++)
		acc[d] *= old_scale;
	*sumval = *sumval * old_scale + exp(score - new_maxval);
	*maxval = new_maxval;
}

static int _ccv_nnc_sparse_indexed_attention_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	assert(input_size == 6 || input_size == 7);
	assert(output_size == 1);
	if (outputs[0]->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	const int attention_sinks = cmd.info.sparse_indexed_attention.attention_sinks;
	const int is_causal = cmd.info.sparse_indexed_attention.is_causal;
	const int sliding_window = cmd.info.sparse_indexed_attention.sliding_window;
	const int block_size = ccv_max(cmd.info.sparse_indexed_attention.block_size, 1);
	if ((attention_sinks != 0) != (input_size == 7))
		return CCV_NNC_EXEC_INVALID;
	if (sliding_window < 0 || (sliding_window > 0 && !is_causal))
		return CCV_NNC_EXEC_INVALID;
	if (cmd.info.sparse_indexed_attention.block_size < 0 || (block_size > 1 && (!is_causal || sliding_window > 0)))
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_tensor_view_t* const q = (const ccv_nnc_tensor_view_t*)inputs[0];
	// When the dense pair is absent or empty, use the sparse layout with zero dense rows.
	const int sparse_only = !inputs[1] || inputs[1]->info.dim[0] == 0;
	if (sparse_only != (!inputs[2] || inputs[2]->info.dim[0] == 0) || !inputs[3] || !inputs[4])
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_tensor_view_t* const sparse_k = (const ccv_nnc_tensor_view_t*)inputs[3];
	const ccv_nnc_tensor_view_t* const sparse_v = (const ccv_nnc_tensor_view_t*)inputs[4];
	const int dense_only = sparse_k->info.dim[0] == 0;
	if (dense_only != (sparse_v->info.dim[0] == 0) || (dense_only && (sparse_only || block_size > 1)))
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_tensor_view_t* const dense_k = sparse_only ? sparse_k : (const ccv_nnc_tensor_view_t*)inputs[1];
	const ccv_nnc_tensor_view_t* const dense_v = sparse_only ? sparse_v : (const ccv_nnc_tensor_view_t*)inputs[2];
	const ccv_nnc_tensor_view_t* const indices = (const ccv_nnc_tensor_view_t*)inputs[5];
	const ccv_nnc_tensor_view_t* const sinks = attention_sinks ? (const ccv_nnc_tensor_view_t*)inputs[6] : 0;
	ccv_nnc_tensor_view_t* const out = (ccv_nnc_tensor_view_t*)outputs[0];
	assert(CCV_IS_TENSOR_CONTIGUOUS(q));
	assert(CCV_IS_TENSOR_CONTIGUOUS(indices));
	assert(CCV_IS_TENSOR_CONTIGUOUS(out));
	if (sinks)
		assert(CCV_IS_TENSOR_CONTIGUOUS(sinks));
	assert(q->info.datatype == CCV_32F);
	assert(dense_k->info.datatype == CCV_32F);
	assert(dense_v->info.datatype == CCV_32F);
	assert(sparse_k->info.datatype == CCV_32F);
	assert(sparse_v->info.datatype == CCV_32F);
	assert(indices->info.datatype == CCV_32S);
	assert(out->info.datatype == CCV_32F);
	if (sinks)
		assert(sinks->info.datatype == CCV_32F);
	const int q_nd = ccv_nnc_tensor_nd(q->info.dim);
	const int dense_k_nd = ccv_nnc_tensor_nd(dense_k->info.dim);
	const int dense_v_nd = ccv_nnc_tensor_nd(dense_v->info.dim);
	const int indices_nd = ccv_nnc_tensor_nd(indices->info.dim);
	const int out_nd = ccv_nnc_tensor_nd(out->info.dim);
	assert(q_nd == 4);
	assert(dense_k_nd == 4);
	assert(dense_v_nd == 4);
	assert(indices_nd == 1 || indices_nd == 2);
	assert(out_nd == 4);
	const int batch_size = q->info.dim[0];
	const int T = q->info.dim[1];
	const int H = q->info.dim[2];
	const int D = q->info.dim[3];
	const int dense_rows = sparse_only ? 0 : dense_k->info.dim[1];
	const int K = (indices_nd == 1) ? 0 : indices->info.dim[1];
	// Key-value heads; query head h reads head h / (H / kv_heads). Keys and values may be views
	// with any row and head strides, and values may be narrower or wider than keys.
	const int kv_heads = dense_k->info.dim[2];
	const int value_dim = dense_v->info.dim[3];
	assert(batch_size == 1);
	assert(dense_k->info.dim[0] == batch_size);
	assert(kv_heads > 0 && H % kv_heads == 0);
	assert(dense_k->info.dim[3] == D);
	assert(dense_v->info.dim[0] == batch_size);
	assert(dense_v->info.dim[1] == dense_k->info.dim[1]);
	assert(dense_v->info.dim[2] == kv_heads);
	assert(indices->info.dim[0] == T);
	assert(out->info.dim[0] == batch_size);
	assert(out->info.dim[1] == T);
	assert(out->info.dim[2] == H);
	assert(out->info.dim[3] == value_dim);
	if (dense_only)
	{
		if (!CCV_IS_TENSOR_CONTIGUOUS(dense_k) || !CCV_IS_TENSOR_CONTIGUOUS(dense_v) || kv_heads != 1 || value_dim != D)
			return CCV_NNC_EXEC_INVALID;
		return _ccv_nnc_sparse_indexed_attention_dense_forw(cmd, hint, flags, inputs[0], inputs[1], inputs[2], sinks ? inputs[6] : 0, outputs[0], stream_context);
	}
	const int sparse_k_nd = ccv_nnc_tensor_nd(sparse_k->info.dim);
	const int sparse_v_nd = ccv_nnc_tensor_nd(sparse_v->info.dim);
	assert(sparse_k_nd == 4);
	assert(sparse_v_nd == 4);
	const int sparse_rows = sparse_k->info.dim[1];
	assert(sparse_k->info.dim[0] == batch_size);
	assert(sparse_k->info.dim[2] == kv_heads);
	assert(sparse_k->info.dim[3] == D);
	assert(sparse_v->info.dim[0] == batch_size);
	assert(sparse_v->info.dim[1] == sparse_rows);
	assert(sparse_v->info.dim[2] == kv_heads);
	assert(sparse_v->info.dim[3] == value_dim);
	int dense_k_stride[CCV_NNC_MAX_DIM_ALLOC];
	int dense_v_stride[CCV_NNC_MAX_DIM_ALLOC];
	int sparse_k_stride[CCV_NNC_MAX_DIM_ALLOC];
	int sparse_v_stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_tensor_view_get_stride(dense_k, dense_k_stride);
	ccv_nnc_tensor_view_get_stride(dense_v, dense_v_stride);
	ccv_nnc_tensor_view_get_stride(sparse_k, sparse_k_stride);
	ccv_nnc_tensor_view_get_stride(sparse_v, sparse_v_stride);
	if (dense_k_stride[3] != 1 || dense_v_stride[3] != 1 || sparse_k_stride[3] != 1 || sparse_v_stride[3] != 1)
		return CCV_NNC_EXEC_INVALID;
	const int group = H / kv_heads;
	uint32_t sink_head_stride = 0;
	if (sinks)
	{
		const int sink_count = ccv_nnc_tensor_count(sinks->info);
		assert(sink_count == 1 || sink_count == H);
		sink_head_stride = (sink_count == 1) ? 0 : 1;
	}
	double* const acc = (double*)ccv_nnc_stream_context_get_workspace(stream_context, sizeof(double) * value_dim, CCV_TENSOR_CPU_MEMORY);
	const float scale = cmd.info.sparse_indexed_attention.scale;
	int t, h, d, r, i;
	for (t = 0; t < T; t++)
	{
		int dense_start = 0;
		int dense_end = dense_rows;
		if (is_causal)
		{
			dense_end = dense_rows - T + t + 1;
			if (dense_end < 0)
				dense_end = 0;
			else if (dense_end > dense_rows)
				dense_end = dense_rows;
			if (sliding_window > 0 && dense_end > sliding_window)
				dense_start = dense_end - sliding_window;
			// Blocked: dense rows are only the query's incomplete block; complete blocks
			// are visible only through the sparse indices.
			if (block_size > 1)
				dense_start = dense_end / block_size * block_size;
		}
		for (h = 0; h < H; h++)
		{
			memset(acc, 0, sizeof(double) * value_dim);
			double maxval = -DBL_MAX;
			double sumval = 0;
			const float* const q_ptr = q->data.f32 + (t * H + h) * D;
			const int g = h / group;
			for (r = dense_start; r < dense_end; r++)
				_ccv_nnc_sparse_indexed_attention_attend_row(q_ptr, dense_k->data.f32 + r * dense_k_stride[1] + g * dense_k_stride[2], dense_v->data.f32 + r * dense_v_stride[1] + g * dense_v_stride[2], D, value_dim, scale, &maxval, &sumval, acc);
			const int* const index_ptr = indices->data.i32 + t * K;
			for (i = 0; i < K; i++)
			{
				const int idx = index_ptr[i];
				if (idx < 0)
					break;
				if ((idx + 1) * block_size > sparse_rows)
					return CCV_NNC_EXEC_INVALID;
				for (r = idx * block_size; r < (idx + 1) * block_size; r++)
					_ccv_nnc_sparse_indexed_attention_attend_row(q_ptr, sparse_k->data.f32 + r * sparse_k_stride[1] + g * sparse_k_stride[2], sparse_v->data.f32 + r * sparse_v_stride[1] + g * sparse_v_stride[2], D, value_dim, scale, &maxval, &sumval, acc);
			}
			if (sinks)
				_ccv_nnc_sparse_indexed_attention_attend_sink(sinks->data.f32[h * sink_head_stride], value_dim, &maxval, &sumval, acc);
			float* const out_ptr = out->data.f32 + (t * H + h) * value_dim;
			if (sumval == 0)
				memset(out_ptr, 0, sizeof(float) * value_dim);
			else
				for (d = 0; d < value_dim; d++)
					out_ptr[d] = (float)(acc[d] / sumval);
		}
	}
	return CCV_NNC_EXEC_SUCCESS;
}

static int _ccv_nnc_sparse_indexed_attention_back(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	return CCV_NNC_EXEC_INVALID;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SPARSE_INDEXED_ATTENTION_FORWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_sparse_indexed_attention_forw;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SPARSE_INDEXED_ATTENTION_BACKWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW;
	registry->tensor_datatypes = CCV_32F | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_sparse_indexed_attention_back;
}
