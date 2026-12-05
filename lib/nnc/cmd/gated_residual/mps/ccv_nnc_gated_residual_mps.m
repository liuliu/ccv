#include <ccv.h>
#include <ccv_internal.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
#include <nnc/mps/ccv_nnc_mps.h>

static int _ccv_nnc_gated_residual_mtl_data_type(const int datatype)
{
	switch (datatype)
	{
		case CCV_32F:
			return 3; // MTLDataTypeFloat
		case CCV_16F:
			return 16; // MTLDataTypeHalf
		case CCV_16BF:
			return 121; // MTLDataTypeBFloat
	}
	return 0;
}

// Whether two tensors share bytes of a buffer.
static int _ccv_nnc_gated_residual_overlaps(const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const b)
{
	// On MPS, data.u8 is the buffer and dataof the offset into it.
	if (!a || !b || a->data.u8 != b->data.u8)
		return 0;
	const off_t a_end = a->dataof + (off_t)ccv_nnc_tensor_data_size_without_padding(a->info);
	const off_t b_end = b->dataof + (off_t)ccv_nnc_tensor_data_size_without_padding(b->info);
	return a->dataof < b_end && b->dataof < a_end;
}

// A projection [N, K] is dense, or 8-bit rowwise with its scales for rows of its last axis, which is
// then K; its type, or its row scales' when quantized, is returned as a Metal data type, 0 when
// unsupported.
static int _ccv_nnc_gated_residual_weight_type(const ccv_nnc_tensor_t* const weight, const int n, const int k, int* const quantized)
{
	if (!CCV_IS_TENSOR_CONTIGUOUS(weight) || ccv_nnc_tensor_count(weight->info) != (size_t)n * k)
		return 0;
	*quantized = CCV_GET_DATA_TYPE(weight->info.datatype) == CCV_QX;
	const int weight_nd = ccv_nnc_tensor_nd(weight->info.dim);
	if (*quantized && ((weight->info.datatype & 0xf00) != CCV_NNC_QX_8I_ROWWISE || weight_nd < 1 || weight->info.dim[weight_nd - 1] != k))
		return 0;
	return _ccv_nnc_gated_residual_mtl_data_type(*quantized ? (weight->info.datatype & 0xff) << 12 : weight->info.datatype);
}

static size_t _ccv_nnc_gated_residual_align_up(const size_t value, const size_t alignment)
{
	return (value + alignment - 1) & ~(alignment - 1);
}

static size_t _ccv_nnc_gated_residual_vec4_align(const int data_type, const int quantized)
{
	return quantized ? 4 : (data_type == 3 ? 16 : 8);
}

typedef struct {
	int quantized;
	int use_scaled;
	ccv_nnc_mfa_scaled_gemm_params_t scaled;
	ccv_nnc_mfa_gemm_params_t gemm;
	ccv_nnc_mfa_dequantize_8i_rowwise_params_t decode;
	size_t decoded_offset;
	size_t reserved_scratch;
} ccv_nnc_gated_residual_proj_t;

static int _ccv_nnc_gated_residual_prepare_proj(ccv_nnc_mfa_context_t* const context, const int data_type, const int quantized, const int use_neural_accelerators, const int load_m, const size_t rows, const int n, const int k, ccv_nnc_gated_residual_proj_t* const proj)
{
	memset(proj, 0, sizeof(*proj));
	proj->quantized = quantized;
	const size_t elem_size = data_type == 3 ? sizeof(float) : sizeof(uint16_t);
	proj->use_scaled = quantized && (
		use_neural_accelerators ||
		((data_type == 3 || (data_type == 16 && (k % 8) == 0 && ccv_nnc_mfa_supports_int8_matmul(context, (uint32_t)rows, (uint32_t)n))) &&
		 (uint64_t)rows * k <= UINT32_MAX &&
		 (uint64_t)n * k <= UINT32_MAX &&
		 (uint64_t)rows * n <= UINT32_MAX));
	if (proj->use_scaled)
	{
		proj->scaled = (ccv_nnc_mfa_scaled_gemm_params_t){
			.data_type = (uint64_t)data_type,
			.M = (uint32_t)rows,
			.N = (uint32_t)n,
			.K = (uint32_t)k,
			.fused_bias = 0,
			.use_neural_accelerators = (uint8_t)use_neural_accelerators,
			.activation_hadamard_256 = 0,
			.batch_dimension = 1,
			.loadM = (uint8_t)load_m,
		};
		ccv_nnc_mfa_prepare_scaled_gemm(context, proj->scaled);
		proj->reserved_scratch = ccv_nnc_mfa_scaled_gemm_reserved_scratch_size(context, proj->scaled);
		return 1;
	}
	proj->gemm = (ccv_nnc_mfa_gemm_params_t){
		.data_type = (uint64_t)data_type,
		.M = (uint32_t)rows,
		.N = (uint32_t)n,
		.K = (uint32_t)k,
		.A_trans = 0,
		.B_trans = 1,
		.D_trans = 0,
		.fused_bias = 0,
		.register_float = 1,
		.use_neural_accelerators = (uint8_t)use_neural_accelerators,
		.batch_dimension = 1,
		.loadM = (uint8_t)load_m,
	};
	ccv_nnc_mfa_prepare_gemm(context, proj->gemm);
	const size_t gemm_reserved = ccv_nnc_mfa_gemm_reserved_scratch_size(proj->gemm);
	if (quantized)
	{
		if ((uint64_t)n * k > UINT32_MAX)
			return 0;
		proj->decode = (ccv_nnc_mfa_dequantize_8i_rowwise_params_t){
			.data_type = (uint64_t)data_type,
			.row_length = (uint64_t)k,
			.length = (uint64_t)n * k,
		};
		ccv_nnc_mfa_prepare_dequantize_8i_rowwise(context, proj->decode);
		proj->decoded_offset = _ccv_nnc_gated_residual_align_up(gemm_reserved, 256);
		proj->reserved_scratch = proj->decoded_offset + (size_t)n * k * elem_size;
	} else
		proj->reserved_scratch = gemm_reserved;
	return 1;
}

static void _ccv_nnc_gated_residual_encode_proj(ccv_nnc_mfa_context_t* const context, const ccv_nnc_gated_residual_proj_t* const proj, mtl_command_batch_t* const command_batch, mtl_buffer_t* const scratch, const size_t a_offset, mtl_buffer_t* weight_buf, size_t weight_offset, const size_t c_offset)
{
	if (proj->use_scaled)
	{
		mtl_buffer_t* tensors[4] = { scratch, weight_buf, scratch, NULL };
		size_t offsets[3] = { a_offset, weight_offset, c_offset };
		ccv_nnc_mfa_encode_scaled_gemm(context, proj->scaled, command_batch, tensors, offsets);
		return;
	}
	if (proj->quantized)
	{
		mtl_buffer_t* decode_tensors[3] = { weight_buf, scratch, NULL };
		size_t decode_offsets[2] = { weight_offset, proj->decoded_offset };
		ccv_nnc_mfa_encode_dequantize_8i_rowwise(context, proj->decode, command_batch, decode_tensors, decode_offsets);
		weight_buf = scratch;
		weight_offset = proj->decoded_offset;
	}
	mtl_buffer_t* tensors[4] = { scratch, weight_buf, scratch, NULL };
	size_t offsets[3] = { a_offset, weight_offset, c_offset };
	ccv_nnc_mfa_encode_gemm(context, proj->gemm, command_batch, tensors, offsets);
}

static int _ccv_nnc_gated_residual_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (input_size < 4 || input_size > 7 || output_size < 1 || output_size > 3)
		return CCV_NNC_EXEC_INVALID;
	int i;
	for (i = 0; i < 4; i++)
		if (!inputs[i] || !CCV_IS_TENSOR_CONTIGUOUS(inputs[i]))
			return CCV_NNC_EXEC_INVALID;
	for (i = 4; i < input_size; i++)
		if (inputs[i] && !CCV_IS_TENSOR_CONTIGUOUS(inputs[i]))
			return CCV_NNC_EXEC_INVALID;
	for (i = 0; i < output_size; i++)
		if (outputs[i] && !CCV_IS_TENSOR_CONTIGUOUS(outputs[i]))
			return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_tensor_t* const streams = inputs[0];
	const ccv_nnc_tensor_t* const norm = inputs[1];
	const ccv_nnc_tensor_t* const down = inputs[2];
	const ccv_nnc_tensor_t* const up = inputs[3];
	const ccv_nnc_tensor_t* const write_gate_weight = input_size > 4 ? inputs[4] : 0;
	const ccv_nnc_tensor_t* const block = input_size > 5 ? inputs[5] : 0;
	const ccv_nnc_tensor_t* const prev_write_gate = input_size > 6 ? inputs[6] : 0;
	ccv_nnc_tensor_t* const x = outputs[0];
	ccv_nnc_tensor_t* const write_gate = output_size > 1 ? outputs[1] : 0;
	ccv_nnc_tensor_t* const updated_streams = output_size > 2 ? outputs[2] : 0;
	if (!x || (!write_gate_weight) != (!write_gate) || (!block) != (!prev_write_gate) || (!block) != (!updated_streams))
		return CCV_NNC_EXEC_INVALID;
	const int count = cmd.info.gated_residual.count;
	if (count < 1 || count > CCV_NNC_MFA_GATED_RESIDUAL_MAX_COUNT || (count & (count - 1)) != 0)
		return CCV_NNC_EXEC_INVALID;
	if (streams->info.datatype != CCV_32F || norm->info.datatype != CCV_32F)
		return CCV_NNC_EXEC_INVALID;
	const int streams_nd = ccv_nnc_tensor_nd(streams->info.dim);
	if (streams_nd < 1)
		return CCV_NNC_EXEC_INVALID;
	const int width = streams->info.dim[streams_nd - 1];
	if (width <= 0 || width % count != 0)
		return CCV_NNC_EXEC_INVALID;
	const int channels = width / count;
	const int rank = down->info.dim[0];
	const size_t streams_size = ccv_nnc_tensor_count(streams->info);
	if (channels < 4 || channels % 4 != 0 || rank < 4 || rank % 4 != 0 || rank > CCV_NNC_MFA_GATED_RESIDUAL_MAX_RANK || streams_size % width != 0)
		return CCV_NNC_EXEC_INVALID;
	const size_t rows = streams_size / width;
	int down_quantized = 0, up_quantized = 0, write_gate_quantized = 0;
	const int down_type = _ccv_nnc_gated_residual_weight_type(down, rank, width, &down_quantized);
	const int up_type = _ccv_nnc_gated_residual_weight_type(up, width, rank, &up_quantized);
	const int write_gate_type = write_gate_weight ? _ccv_nnc_gated_residual_weight_type(write_gate_weight, count, width, &write_gate_quantized) : 3;
	const int output_type = _ccv_nnc_gated_residual_mtl_data_type(x->info.datatype);
	const int block_type = block ? _ccv_nnc_gated_residual_mtl_data_type(block->info.datatype) : 3;
	if (!down_type || !up_type || !write_gate_type || !output_type || !block_type || rows > UINT32_MAX ||
		ccv_nnc_tensor_count(norm->info) != (size_t)width || ccv_nnc_tensor_count(x->info) != rows * channels)
		return CCV_NNC_EXEC_INVALID;
	if ((size_t)streams->dataof % 16 != 0 || (size_t)norm->dataof % 16 != 0 ||
		(size_t)down->dataof % _ccv_nnc_gated_residual_vec4_align(down_type, down_quantized) != 0 ||
		(size_t)up->dataof % _ccv_nnc_gated_residual_vec4_align(up_type, up_quantized) != 0 ||
		(size_t)x->dataof % _ccv_nnc_gated_residual_vec4_align(output_type, 0) != 0)
		return CCV_NNC_EXEC_INVALID;
	if (write_gate_weight && (write_gate->info.datatype != CCV_32F || ccv_nnc_tensor_count(write_gate->info) != rows * count ||
		(size_t)write_gate_weight->dataof % _ccv_nnc_gated_residual_vec4_align(write_gate_type, write_gate_quantized) != 0 ||
		(size_t)write_gate->dataof % 4 != 0))
		return CCV_NNC_EXEC_INVALID;
	if (block && (ccv_nnc_tensor_count(block->info) != rows * channels ||
		prev_write_gate->info.datatype != CCV_32F || ccv_nnc_tensor_count(prev_write_gate->info) != rows * count ||
		updated_streams->info.datatype != CCV_32F || ccv_nnc_tensor_count(updated_streams->info) != streams_size ||
		(size_t)block->dataof % _ccv_nnc_gated_residual_vec4_align(block_type, 0) != 0 ||
		(size_t)prev_write_gate->dataof % 4 != 0 ||
		(size_t)updated_streams->dataof % 16 != 0))
		return CCV_NNC_EXEC_INVALID;
	// The updated streams may be the streams in place, as each of their values is written by the one
	// thread that reads the stream there, after the mix has read them all; no other output may share
	// bytes with an input or another output.
	for (i = 0; i < output_size; i++)
	{
		int j;
		if (!outputs[i])
			continue;
		for (j = 0; j < input_size; j++)
			if (_ccv_nnc_gated_residual_overlaps(outputs[i], inputs[j]) && !(i == 2 && j == 0 && outputs[i]->dataof == inputs[j]->dataof))
				return CCV_NNC_EXEC_INVALID;
		for (j = i + 1; j < output_size; j++)
			if (_ccv_nnc_gated_residual_overlaps(outputs[i], outputs[j]))
				return CCV_NNC_EXEC_INVALID;
	}
	@autoreleasepool {
		ccv_nnc_mfa_context_t* const context = ccv_nnc_default_mfa_context();
		if (!ccv_nnc_mfa_context_supported(context) || (ccv_nnc_flags() & CCV_NNC_DISABLE_MFA))
			return CCV_NNC_EXEC_INVALID;
		// A quantized projection's row scales start at the first multiple of 128 bytes after its
		// signed bytes.
		ccv_nnc_mfa_gated_residual_params_t params = {
			.block_data_type = (uint64_t)block_type,
			.output_data_type = (uint64_t)output_type,
			.down_data_type = (uint64_t)down_type,
			.up_data_type = (uint64_t)up_type,
			.write_gate_data_type = (uint64_t)write_gate_type,
			.down_quantized = (uint8_t)down_quantized,
			.up_quantized = (uint8_t)up_quantized,
			.write_gate_quantized = (uint8_t)write_gate_quantized,
			.has_write_gate = write_gate_weight != 0,
			.has_update = block != 0,
			.rows = (uint32_t)rows,
			.channels = (uint32_t)channels,
			.rank = (uint32_t)rank,
			.count = (uint32_t)count,
			.epsilon = cmd.info.gated_residual.epsilon,
			.scale = cmd.info.gated_residual.scale,
			.down_scale_offset = down_quantized ? (((uint64_t)rank * width + 127) & ~(uint64_t)127) : 0,
			.up_scale_offset = up_quantized ? (((uint64_t)width * rank + 127) & ~(uint64_t)127) : 0,
			.write_gate_scale_offset = write_gate_quantized ? (((uint64_t)count * width + 127) & ~(uint64_t)127) : 0,
		};
		const ccv_nnc_tensor_t* const all[10] = { streams, norm, down, up, write_gate_weight, block, prev_write_gate, x, write_gate, updated_streams };
		mtl_buffer_t* tensors[12];
		size_t offsets[12];
		for (i = 0; i < 10; i++)
		{
			tensors[i] = all[i] ? mpgetbuffer(all[i]) : 0;
			offsets[i] = all[i] ? all[i]->dataof : 0;
		}
		if (rows <= CCV_NNC_MFA_GATED_RESIDUAL_FEW_ROWS)
		{
			mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
			ccv_nnc_mfa_encode_gated_residual(context, params, command_batch, tensors, offsets);
			ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
			return CCV_NNC_EXEC_SUCCESS;
		}
		// Many rows: place reciprocals, normalized streams (overwritten by the up GEMM's gate
		// logits) and mix past the front region reserved for the down and up GEMMs in shared
		// scratch, then encode normalize -> down -> swish -> up -> tail in one command batch.
		if (up_type != down_type || (uint64_t)rows * rank > UINT32_MAX)
			return CCV_NNC_EXEC_INVALID;
		const int load_m = !!(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M);
		const int use_neural_accelerators = !(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS) && ccv_nnc_mfa_has_neural_accelerators(context) && (down_type != 121 || ccv_nnc_mfa_neural_accelerators_support_bfloat(context));
		ccv_nnc_gated_residual_proj_t down_proj, up_proj;
		if (!_ccv_nnc_gated_residual_prepare_proj(context, down_type, down_quantized, use_neural_accelerators, load_m, rows, rank, width, &down_proj) ||
			!_ccv_nnc_gated_residual_prepare_proj(context, down_type, up_quantized, use_neural_accelerators, load_m, rows, width, rank, &up_proj))
			return CCV_NNC_EXEC_INVALID;
		const ccv_nnc_mfa_swish_params_t swish_params = {
			.gradient = 0,
			.beta = 1,
			.data_type = (uint64_t)down_type,
			.length = (uint32_t)(rows * rank),
			.loadM = (uint8_t)load_m,
		};
		ccv_nnc_mfa_prepare_swish(context, swish_params);
		const size_t elem_size = down_type == 3 ? sizeof(float) : sizeof(uint16_t);
		const size_t gemm_scratch = ccv_max(down_proj.reserved_scratch, up_proj.reserved_scratch);
		const size_t reciprocals_offset = _ccv_nnc_gated_residual_align_up(gemm_scratch, 256);
		const size_t normalized_offset = _ccv_nnc_gated_residual_align_up(reciprocals_offset + rows * (size_t)count * sizeof(float), 256);
		const size_t mix_offset = _ccv_nnc_gated_residual_align_up(normalized_offset + rows * (size_t)width * elem_size, 256);
		const size_t total_scratch = mix_offset + rows * (size_t)rank * elem_size;
		mtl_buffer_t* const scratch = ccv_nnc_mfa_request_scratch(context, total_scratch);
		tensors[10] = scratch;
		offsets[10] = reciprocals_offset;
		tensors[11] = scratch;
		offsets[11] = normalized_offset;
		mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
		ccv_nnc_mfa_encode_gated_residual_normalize(context, params, command_batch, tensors, offsets);
		_ccv_nnc_gated_residual_encode_proj(context, &down_proj, command_batch, scratch, normalized_offset, tensors[2], offsets[2], mix_offset);
		mtl_buffer_t* swish_tensors[3] = { scratch, scratch, NULL };
		size_t swish_offsets[2] = { mix_offset, mix_offset };
		ccv_nnc_mfa_encode_swish(context, swish_params, command_batch, swish_tensors, swish_offsets);
		_ccv_nnc_gated_residual_encode_proj(context, &up_proj, command_batch, scratch, mix_offset, tensors[3], offsets[3], normalized_offset);
		ccv_nnc_mfa_encode_gated_residual_tail(context, params, command_batch, tensors, offsets);
		ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
	}
	return CCV_NNC_EXEC_SUCCESS;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_GATED_RESIDUAL_FORWARD, CCV_NNC_BACKEND_MPS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_QX;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_gated_residual_forw;
}
