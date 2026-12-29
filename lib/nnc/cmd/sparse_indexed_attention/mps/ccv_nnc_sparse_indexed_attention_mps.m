#include "ccv.h"
#include "ccv_internal.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "nnc/ccv_nnc_internal.h"
#ifdef HAVE_MPS
#include "nnc/mps/ccv_nnc_mps.h"
#endif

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
	if (q->info.datatype != dense_k->info.datatype || q->info.datatype != dense_v->info.datatype || q->info.datatype != sparse_k->info.datatype || q->info.datatype != sparse_v->info.datatype || q->info.datatype != out->info.datatype)
		return CCV_NNC_EXEC_INVALID;
	if (sinks && sinks->info.datatype != q->info.datatype)
		return CCV_NNC_EXEC_INVALID;
	if (indices->info.datatype != CCV_32S)
		return CCV_NNC_EXEC_INVALID;
	uint32_t mtl_data_type;
	if (q->info.datatype == CCV_32F)
		mtl_data_type = 3;
	else if (q->info.datatype == CCV_16F)
		mtl_data_type = 16;
	else if (q->info.datatype == CCV_16BF)
		mtl_data_type = 121;
	else
		return CCV_NNC_EXEC_INVALID;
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
	// Key-value heads; every query head of a group reads its group's head.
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
		// The dense fallback takes whole contiguous rows of one head.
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
	// Keys and values are views of the same rows: values sit value_offset elements after their
	// keys, with the keys' row and head strides, in the dense and the sparse rows alike.
	int dense_k_stride[CCV_NNC_MAX_DIM_ALLOC];
	int dense_v_stride[CCV_NNC_MAX_DIM_ALLOC];
	int sparse_k_stride[CCV_NNC_MAX_DIM_ALLOC];
	int sparse_v_stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_tensor_view_get_stride(dense_k, dense_k_stride);
	ccv_nnc_tensor_view_get_stride(dense_v, dense_v_stride);
	ccv_nnc_tensor_view_get_stride(sparse_k, sparse_k_stride);
	ccv_nnc_tensor_view_get_stride(sparse_v, sparse_v_stride);
	const int row_stride = dense_rows > 1 ? dense_k_stride[1] : (sparse_rows > 1 ? sparse_k_stride[1] : D);
	const int kv_head_stride = dense_k_stride[2];
	if (dense_k_stride[3] != 1 || dense_v_stride[3] != 1 || sparse_k_stride[3] != 1 || sparse_v_stride[3] != 1 ||
		(dense_rows > 1 && dense_v_stride[1] != row_stride) ||
		(sparse_rows > 1 && (sparse_k_stride[1] != row_stride || sparse_v_stride[1] != row_stride)) ||
		(kv_heads > 1 && (dense_v_stride[2] != kv_head_stride || sparse_k_stride[2] != kv_head_stride || sparse_v_stride[2] != kv_head_stride)))
		return CCV_NNC_EXEC_INVALID;
	uint32_t sink_head_stride = 0;
	if (sinks)
	{
		const int sink_count = ccv_nnc_tensor_count(sinks->info);
		assert(sink_count == 1 || sink_count == H);
		sink_head_stride = (sink_count == 1) ? 0 : 1;
	}
	@autoreleasepool {
		ccv_nnc_mfa_context_t* context = ccv_nnc_default_mfa_context();
		if (!ccv_nnc_mfa_context_supported(context) || (ccv_nnc_flags() & CCV_NNC_DISABLE_MFA))
			return CCV_NNC_EXEC_INVALID;
		const size_t element_size = CCV_GET_DATA_TYPE_SIZE(q->info.datatype);
		const int kv_in_rows = mpgetbuffer((ccv_nnc_tensor_t*)dense_k) == mpgetbuffer((ccv_nnc_tensor_t*)dense_v) && dense_v->dataof >= dense_k->dataof &&
			mpgetbuffer((ccv_nnc_tensor_t*)sparse_k) == mpgetbuffer((ccv_nnc_tensor_t*)sparse_v) &&
			sparse_v->dataof - sparse_k->dataof == dense_v->dataof - dense_k->dataof && (dense_v->dataof - dense_k->dataof) % element_size == 0;
		if (!kv_in_rows)
			return CCV_NNC_EXEC_INVALID;
		const int value_offset = (int)((dense_v->dataof - dense_k->dataof) / element_size);
		// DeepSeek's layout: one head of contiguous rows whose keys are their values.
		const int kv_is_shared = value_offset == 0 && value_dim == D && kv_heads == 1 && row_stride == D;
		// With no dense window, the indices specify all visible rows independently
		// for each query. A causal dense window must cover the preceding T - 1 rows.
		const int use_r1 = (T == 1 || (T <= 8 && (sparse_only || (is_causal && dense_rows >= T - 1)))) && D > 0 && D <= 512 && value_dim > 0 && value_dim <= 512 && mtl_data_type != 3;
		// The generic kernel stages each row's keys and values together.
		if (!use_r1 && ccv_max(D, value_offset + value_dim) > 512)
			return CCV_NNC_EXEC_INVALID;
		// The D=512 two-pass neural accelerator kernels stage rows as 16-byte vectors.
		const int na_shape = kv_is_shared && H == 64 && ((D == 512 && dense_k->dataof % 16 == 0 && sparse_k->dataof % 16 == 0) || (D == 128 && K > 0));
		// 256-wide keys and values, either four-row causal blocks or individual
		// selected rows without a dense window. Both read 16-byte vectors.
		const size_t vector_elements = 16 / element_size;
		const int grouped_na_shape = D == 256 && value_dim == 256 && H / kv_heads <= 16 && K > 0 && !attention_sinks &&
			((sparse_only && block_size == 1) || (is_causal && block_size == 4)) &&
			q->dataof % 16 == 0 && dense_k->dataof % 16 == 0 && sparse_k->dataof % 16 == 0 && out->dataof % 16 == 0 &&
			row_stride % vector_elements == 0 && (kv_heads == 1 || kv_head_stride % vector_elements == 0) && value_offset % vector_elements == 0;
		const int use_neural_accelerators = !use_r1 && mtl_data_type != 3 && (na_shape || grouped_na_shape) && !(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS) && ccv_nnc_mfa_has_neural_accelerators(context);
		if (!use_neural_accelerators && D > 512)
			return CCV_NNC_EXEC_INVALID;
		const uint32_t variant = use_neural_accelerators ? ((D == 256) ? 6 : ((D == 128) ? 4 : 3)) : 0;
		const ccv_nnc_mfa_sparse_indexed_attention_params_t params = {
			.data_type = mtl_data_type,
			.use_neural_accelerators = (uint8_t)use_neural_accelerators,
			.use_r1 = (uint8_t)use_r1,
			.T = (uint32_t)T,
			.dense_rows = (uint32_t)dense_rows,
			.sparse_rows = (uint32_t)sparse_rows,
			.H = (uint32_t)H,
			.D = (uint32_t)D,
			.K = (uint32_t)K,
			.value_dim = (uint32_t)value_dim,
			.value_offset = (uint32_t)value_offset,
			.row_stride = (uint32_t)row_stride,
			.kv_group = (uint32_t)(H / kv_heads),
			.kv_head_stride = (uint32_t)(kv_heads > 1 ? kv_head_stride : 0),
			.scale = cmd.info.sparse_indexed_attention.scale,
			.is_causal = (uint8_t)(is_causal != 0),
			.attention_sinks = (uint8_t)(attention_sinks != 0),
			.sliding_window = (uint32_t)sliding_window,
			.block_size = (uint32_t)block_size,
			.sink_head_stride = sink_head_stride,
			.variant = variant,
			.loadM = (ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M) != 0,
			.loadC = (ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_ATTENTION_SPECIALIZING_C) != 0,
		};
		ccv_nnc_mfa_prepare_sparse_indexed_attention(context, params);
		mtl_command_batch_t* command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
		mtl_buffer_t* tensors[9] = {
			mpgetbuffer((ccv_nnc_tensor_t*)q),
			mpgetbuffer((ccv_nnc_tensor_t*)dense_k),
			NULL,
			mpgetbuffer((ccv_nnc_tensor_t*)sparse_k),
			NULL,
			mpgetbuffer((ccv_nnc_tensor_t*)indices),
			attention_sinks ? mpgetbuffer((ccv_nnc_tensor_t*)sinks) : 0,
			mpgetbuffer((ccv_nnc_tensor_t*)out),
			NULL,
		};
		size_t tensor_offsets[8] = {
			q->dataof,
			dense_k->dataof,
			0,
			sparse_k->dataof,
			0,
			indices->dataof,
			attention_sinks ? sinks->dataof : 0,
			out->dataof,
		};
		ccv_nnc_mfa_encode_sparse_indexed_attention(context, params, command_batch, tensors, tensor_offsets);
		ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
	}
	return CCV_NNC_EXEC_SUCCESS;
}

static int _ccv_nnc_sparse_indexed_attention_back(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	return CCV_NNC_EXEC_INVALID;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SPARSE_INDEXED_ATTENTION_FORWARD, CCV_NNC_BACKEND_MPS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_sparse_indexed_attention_forw;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SPARSE_INDEXED_ATTENTION_BACKWARD, CCV_NNC_BACKEND_MPS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_sparse_indexed_attention_back;
}
