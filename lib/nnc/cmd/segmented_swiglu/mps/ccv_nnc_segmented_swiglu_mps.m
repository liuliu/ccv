#include "ccv.h"
#include "ccv_internal.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "nnc/ccv_nnc_codebook.h"
#include "nnc/ccv_nnc_internal.h"
#include "nnc/mps/ccv_nnc_mps.h"

static uint64_t _ccv_nnc_segmented_swiglu_mtl_datatype(const int datatype)
{
	switch (datatype) {
		case CCV_16F:
			return 16;
		case CCV_16BF:
			return 121;
		case CCV_32F:
			return 3;
		default:
			return UINT64_MAX;
	}
}

// The MFA format and codebook of a TMCQ / FTQ gate / up pair reading an external pair codebook (ccv_nnc_codebook.h):
// format is the kernel format, with log2 of the entry count of the codebook in bits 16 - 23 for a nonzero slot (and,
// for FTQ, bit 24 for a quadrant-folded table). Both weights must name the same slot, and only TMCQ and static-rate
// FTQ take a nonzero one. Returns 0 if they cannot run together.
static int _ccv_nnc_segmented_swiglu_codebook(const ccv_nnc_tensor_view_t* const gate_w, const ccv_nnc_tensor_view_t* const up_w, uint32_t* const format, mtl_buffer_t** const codebook)
{
	*codebook = NULL;
	const ccv_nnc_tensor_view_t* const weights[2] = { gate_w, up_w };
	int slots[2] = { 0, 0 };
	int i;
	for (i = 0; i < 2; i++)
		if ((weights[i]->info.datatype & 0xf00) == CCV_NNC_QX_8I_ROWWISE_X)
		{
			slots[i] = ccv_nnc_codebook_slot_of(weights[i]->info.reserved);
			if (slots[i] && !ccv_nnc_8i_rowwise_x_is_tmcq(weights[i]->info.reserved) && !ccv_nnc_8i_rowwise_x_is_ftq(weights[i]->info.reserved))
				return 0;
		}
	if (slots[0] != slots[1])
		return 0;
	return ccv_nnc_mfa_codebook_format(ccv_nnc_default_mfa_context(), slots[0], ccv_nnc_8i_rowwise_x_is_ftq((int)*format), format, codebook);
}

static size_t _ccv_nnc_segmented_swiglu_align_up(const size_t value, const size_t alignment)
{
	return (value + alignment - 1) & ~(alignment - 1);
}

// The shared expert when it does not join the routed dispatch. These are the MFA kernels that
// SWIGLU_FORWARD encodes on this backend; keep the two in step.
static int _ccv_nnc_segmented_swiglu_shared_forw(const float clamp, const float gate_soft_cap, const float up_soft_cap, const ccv_nnc_tensor_view_t* const a, const ccv_nnc_tensor_view_t* const gate_w, const ccv_nnc_tensor_view_t* const up_w, ccv_nnc_tensor_view_t* const output, ccv_nnc_stream_context_t* const stream_context)
{
	if (output->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	const int a_nd = ccv_nnc_tensor_nd(a->info.dim);
	const int gate_w_nd = ccv_nnc_tensor_nd(gate_w->info.dim);
	const int up_w_nd = ccv_nnc_tensor_nd(up_w->info.dim);
	const int output_nd = ccv_nnc_tensor_nd(output->info.dim);
	if (a_nd < 1 || gate_w_nd != 2 || up_w_nd != 2 || output_nd != a_nd)
		return CCV_NNC_EXEC_INVALID;
	const int k_dim = a->info.dim[a_nd - 1];
	const int n_dim = gate_w->info.dim[gate_w_nd - 2];
	if (k_dim <= 0 || n_dim <= 0)
		return CCV_NNC_EXEC_INVALID;
	const uint32_t M = (uint32_t)(ccv_nnc_tensor_count(a->info) / k_dim);
	const uint32_t N = (uint32_t)n_dim;
	const uint32_t K = (uint32_t)k_dim;
	int output_shape_matches = output->info.format == a->info.format;
	int i;
	for (i = 0; i < a_nd - 1; i++)
		output_shape_matches = output_shape_matches && output->info.dim[i] == a->info.dim[i];
	const int gate_subtype = gate_w->info.datatype & 0xf00;
	const int up_subtype = up_w->info.datatype & 0xf00;
	const int gate_rowwise = gate_subtype == CCV_NNC_QX_8I_ROWWISE || gate_subtype == CCV_NNC_QX_8I_ROWWISE_X;
	const int up_rowwise = up_subtype == CCV_NNC_QX_8I_ROWWISE || up_subtype == CCV_NNC_QX_8I_ROWWISE_X;
	const uint32_t gate_format = gate_subtype == CCV_NNC_QX_8I_ROWWISE_X ? (uint32_t)ccv_nnc_8i_rowwise_x_kernel_format(gate_w->info.reserved) : 0;
	const uint32_t up_format = up_subtype == CCV_NNC_QX_8I_ROWWISE_X ? (uint32_t)ccv_nnc_8i_rowwise_x_kernel_format(up_w->info.reserved) : 0;
	// An FTQ format with a bit it does not define is not a weight any path here reads.
	if ((gate_subtype == CCV_NNC_QX_8I_ROWWISE_X && !ccv_nnc_8i_rowwise_x_ftq_bits_are_valid(gate_w->info.reserved)) ||
		(up_subtype == CCV_NNC_QX_8I_ROWWISE_X && !ccv_nnc_8i_rowwise_x_ftq_bits_are_valid(up_w->info.reserved)))
		return CCV_NNC_EXEC_INVALID;
	// TMCQ kernels take the codebook format; it equals gate_format for the built-in table.
	uint32_t gate_codebook_format = gate_format;
	mtl_buffer_t* codebook;
	if (!_ccv_nnc_segmented_swiglu_codebook(gate_w, up_w, &gate_codebook_format, &codebook))
		return CCV_NNC_EXEC_INVALID;
	const uint64_t mtl_datatype = _ccv_nnc_segmented_swiglu_mtl_datatype(a->info.datatype);
	ccv_nnc_mfa_context_t* const context = ccv_nnc_default_mfa_context();
	const int shape_supported =
		M > 0 && N > 0 && K > 0 &&
		gate_w->info.datatype == up_w->info.datatype && gate_format == up_format &&
		gate_w->info.dim[gate_w_nd - 1] == (int)K &&
		ccv_nnc_tensor_count(gate_w->info) == (size_t)N * K &&
		up_w->info.dim[up_w_nd - 2] == (int)N && up_w->info.dim[up_w_nd - 1] == (int)K &&
		ccv_nnc_tensor_count(up_w->info) == (size_t)N * K &&
		output_shape_matches && output->info.dim[output_nd - 1] == (int)N &&
		ccv_nnc_tensor_count(output->info) == (size_t)M * N &&
		output->info.datatype == a->info.datatype && mtl_datatype != UINT64_MAX &&
		CCV_IS_TENSOR_CONTIGUOUS(a) && CCV_IS_TENSOR_CONTIGUOUS(gate_w) &&
		CCV_IS_TENSOR_CONTIGUOUS(up_w) && CCV_IS_TENSOR_CONTIGUOUS(output) &&
		ccv_nnc_mfa_context_supported(context) && !(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA);
	if (!shape_supported)
		return CCV_NNC_EXEC_INVALID;
	const int dense_weights =
		CCV_GET_DATA_TYPE(gate_w->info.datatype) != CCV_QX && gate_w->info.datatype == a->info.datatype;
	const int rowwise_weights =
		gate_rowwise && up_rowwise && ((gate_w->info.datatype & 0xff) << 12) == a->info.datatype;
	if (!dense_weights && !rowwise_weights)
		return CCV_NNC_EXEC_INVALID;
	// TMCQ is a 16 x 16 tile grid (K % 16, N % 16); the other packed codecs take whole 256-weight blocks.
	const int rowwise_shape_supported = gate_format == 0 ?
		(K % 4) == 0 : ccv_nnc_8i_rowwise_x_is_tmcq(gate_format) ? (K % 16) == 0 && (N % 16) == 0 : (K % 256) == 0 && (N % 256) == 0;
	if (rowwise_weights && !rowwise_shape_supported)
		return CCV_NNC_EXEC_INVALID;
	// An FTQ shared expert only decodes through GEMM_FORWARD (routed FTQ experts take the FTQ paths of
	// _ccv_nnc_segmented_swiglu_routed_forw).
	if (rowwise_weights && ccv_nnc_8i_rowwise_x_is_ftq_any(gate_format))
		return CCV_NNC_EXEC_INVALID;
	// TMCQ shared weights take the matrix paths below, as in SWIGLU_FORWARD.
	if (rowwise_weights && ccv_nnc_8i_rowwise_x_is_tmcq(gate_format) && (gate_format & ~CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK))
		return CCV_NNC_EXEC_INVALID;

	// A few rows, as a speculative verify runs, read the weights once in the GEMV-style kernel.
	// Past 6 rows its per-row sums make it slower than the matrix paths on wide FFNs (M5 Max).
	// Q5_K and Q6_K weights take it too: their matrix paths decode both whole weights first.
	// It loads activations four elements at a time, so a view must start on that boundary.
	if (rowwise_weights && (gate_format == 0 || gate_format == CCV_NNC_QX_8I_ROWWISE_Q5_K || gate_format == CCV_NNC_QX_8I_ROWWISE_Q6_K) && M <= 6 &&
		(a->dataof % (4 * CCV_GET_DATA_TYPE_SIZE(a->info.datatype))) == 0)
	{
		const ccv_nnc_mfa_int8_swiglu_params_t params = {
			.data_type = mtl_datatype,
			.format = gate_format,
			.M = M,
			.N = N,
			.K = K,
			.clamp = clamp,
			.gate_soft_cap = gate_soft_cap,
			.up_soft_cap = up_soft_cap,
		};
		ccv_nnc_mfa_prepare_int8_swiglu(context, params);
		mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
		mtl_buffer_t* tensors[5] = {
			mpgetbuffer((ccv_nnc_tensor_t*)gate_w),
			mpgetbuffer((ccv_nnc_tensor_t*)up_w),
			mpgetbuffer((ccv_nnc_tensor_t*)a),
			mpgetbuffer((ccv_nnc_tensor_t*)output),
			NULL,
		};
		size_t tensor_offsets[4] = {
			gate_w->dataof, up_w->dataof, a->dataof, output->dataof,
		};
		ccv_nnc_mfa_encode_int8_swiglu(
			context, params, command_batch, tensors, tensor_offsets);
		ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
		return CCV_NNC_EXEC_SUCCESS;
	}

	const int use_neural_accelerators =
		!(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS) &&
		ccv_nnc_mfa_has_neural_accelerators(context) &&
		(mtl_datatype != 121 || ccv_nnc_mfa_neural_accelerators_support_bfloat(context));
	const int use_scaled_swiglu_without_neural_accelerators =
		!use_neural_accelerators && gate_format == 0 && a->info.datatype == CCV_32F &&
		(N % 8) == 0 && (K % 8) == 0 &&
		ccv_nnc_tensor_count(a->info) <= UINT32_MAX &&
		ccv_nnc_tensor_count(gate_w->info) <= UINT32_MAX &&
		ccv_nnc_tensor_count(output->info) <= UINT32_MAX;
	if (rowwise_weights && (use_neural_accelerators || use_scaled_swiglu_without_neural_accelerators))
	{
		const ccv_nnc_mfa_scaled_swiglu_params_t params = {
			.data_type = mtl_datatype,
			.format = gate_codebook_format,
			.codebook = codebook,
			.M = M,
			.N = N,
			.K = K,
			.loadM = !!(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M),
			.use_neural_accelerators = use_neural_accelerators,
			.clamp = clamp,
			.gate_soft_cap = gate_soft_cap,
			.up_soft_cap = up_soft_cap,
		};
		ccv_nnc_mfa_prepare_scaled_swiglu(context, params);
		mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
		mtl_buffer_t* tensors[5] = {
			mpgetbuffer((ccv_nnc_tensor_t*)gate_w),
			mpgetbuffer((ccv_nnc_tensor_t*)up_w),
			mpgetbuffer((ccv_nnc_tensor_t*)a),
			mpgetbuffer((ccv_nnc_tensor_t*)output),
			NULL,
		};
		size_t tensor_offsets[4] = {
			gate_w->dataof, up_w->dataof, a->dataof, output->dataof,
		};
		ccv_nnc_mfa_encode_scaled_swiglu(
			context, params, command_batch, tensors, tensor_offsets);
		ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
		return CCV_NNC_EXEC_SUCCESS;
	}

	const ccv_nnc_mfa_swish_mul_params_t swish_params = {
		.beta = 1,
		.scale = 1,
		.clamp = clamp,
		.gate_soft_cap = gate_soft_cap,
		.up_soft_cap = up_soft_cap,
		.a_data_type = mtl_datatype,
		.b_data_type = mtl_datatype,
		.weight_data_type = mtl_datatype,
		.length = M * N,
		.weighted = 0,
		.loadM = !!(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M),
	};
	const ccv_nnc_mfa_gemm_params_t gemm_params = {
		.data_type = mtl_datatype,
		.M = M,
		.N = N,
		.K = K,
		.A_trans = 0,
		.B_trans = 1,
		.D_trans = 0,
		.fused_bias = 0,
		.register_float = 1,
		.use_neural_accelerators = use_neural_accelerators,
		.batch_dimension = 1,
		.loadM = !!(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M),
	};
	ccv_nnc_mfa_prepare_swish_mul(context, swish_params);
	ccv_nnc_mfa_prepare_gemm(context, gemm_params);
	const size_t gemm_scratch_size = ccv_nnc_mfa_gemm_reserved_scratch_size(gemm_params);
	const size_t decoded_weight_offset = _ccv_nnc_segmented_swiglu_align_up(gemm_scratch_size, 256);
	const size_t decoded_weight_size = rowwise_weights ?
		(size_t)N * K * CCV_GET_DATA_TYPE_SIZE(a->info.datatype) : 0;
	const size_t intermediate_offset = _ccv_nnc_segmented_swiglu_align_up(
		decoded_weight_offset + decoded_weight_size, 256);
	const size_t intermediate_size =
		(size_t)M * N * CCV_GET_DATA_TYPE_SIZE(a->info.datatype);
	mtl_buffer_t* const scratch = ccv_nnc_mfa_request_scratch(
		context, intermediate_offset + intermediate_size);
	ccv_nnc_mfa_dequantize_8i_rowwise_params_t rowwise_decode_params = {};
	ccv_nnc_mfa_dequantize_8i_rowwise_x_fp_params_t rowwise_x_decode_params = {};
	if (rowwise_weights)
	{
		if (gate_format)
		{
			rowwise_x_decode_params = (ccv_nnc_mfa_dequantize_8i_rowwise_x_fp_params_t){
				.data_type = mtl_datatype,
				.format = gate_codebook_format,
				.row_length = K,
				.length = (uint64_t)N * K,
				.codebook = codebook,
			};
			ccv_nnc_mfa_prepare_dequantize_8i_rowwise_x_fp(context, rowwise_x_decode_params);
		} else {
			rowwise_decode_params = (ccv_nnc_mfa_dequantize_8i_rowwise_params_t){
				.data_type = mtl_datatype,
				.row_length = K,
				.length = (uint64_t)N * K,
			};
			ccv_nnc_mfa_prepare_dequantize_8i_rowwise(context, rowwise_decode_params);
		}
	}
	const ccv_nnc_tensor_view_t* const weights[2] = { gate_w, up_w };
	mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
	int projection;
	for (projection = 0; projection < 2; projection++)
	{
		mtl_buffer_t* weight_data = mpgetbuffer((ccv_nnc_tensor_t*)weights[projection]);
		size_t weight_offset = weights[projection]->dataof;
		if (rowwise_weights)
		{
			mtl_buffer_t* decode_tensors[3] = { weight_data, scratch, NULL };
			size_t decode_offsets[2] = { weight_offset, decoded_weight_offset };
			if (gate_format)
				ccv_nnc_mfa_encode_dequantize_8i_rowwise_x_fp(
					context, rowwise_x_decode_params, command_batch, decode_tensors, decode_offsets);
			else
				ccv_nnc_mfa_encode_dequantize_8i_rowwise(
					context, rowwise_decode_params, command_batch, decode_tensors, decode_offsets);
			weight_data = scratch;
			weight_offset = decoded_weight_offset;
		}
		mtl_buffer_t* const destination = projection == 0 ?
			scratch : mpgetbuffer((ccv_nnc_tensor_t*)output);
		const size_t destination_offset = projection == 0 ?
			intermediate_offset : output->dataof;
		mtl_buffer_t* gemm_tensors[4] = {
			mpgetbuffer((ccv_nnc_tensor_t*)a), weight_data, destination, NULL,
		};
		size_t gemm_offsets[3] = { a->dataof, weight_offset, destination_offset };
		ccv_nnc_mfa_encode_gemm(
			context, gemm_params, command_batch, gemm_tensors, gemm_offsets);
	}
	mtl_buffer_t* swish_tensors[4] = {
		mpgetbuffer((ccv_nnc_tensor_t*)output), scratch,
		mpgetbuffer((ccv_nnc_tensor_t*)output), NULL,
	};
	size_t swish_offsets[3] = {
		output->dataof, intermediate_offset, output->dataof,
	};
	ccv_nnc_mfa_encode_swish_mul(
		context, swish_params, command_batch, swish_tensors, swish_offsets);
	ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
	return CCV_NNC_EXEC_SUCCESS;
}

// The routed experts, and with shared (activation, gate and up weights, output) the shared expert.
// The shared expert needs no routed weights, so it is encoded first and runs while streamed routed
// weights finish loading (MOE_WEIGHTS_STREAMING_FORWARD has started the load and committed). Only
// resident routed weights, which need no readiness wait, let the packed decode kernel take it into
// the routed dispatch.
static int _ccv_nnc_segmented_swiglu_routed_forw(const ccv_nnc_cmd_t cmd, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs, ccv_nnc_tensor_t* const* const shared, ccv_nnc_stream_context_t* const stream_context)
{
	if (outputs[0]->info.dim[0] == 0)
		return shared ? _ccv_nnc_segmented_swiglu_shared_forw(cmd.info.segmented_swiglu.clamp, cmd.info.segmented_swiglu.gate_soft_cap, cmd.info.segmented_swiglu.up_soft_cap, (const ccv_nnc_tensor_view_t*)shared[0], (const ccv_nnc_tensor_view_t*)shared[1], (const ccv_nnc_tensor_view_t*)shared[2], (ccv_nnc_tensor_view_t*)shared[3], stream_context) : CCV_NNC_EXEC_SUCCESS;
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const indices = (const ccv_nnc_tensor_view_t*)inputs[1];
	const ccv_nnc_tensor_view_t* const counts = (const ccv_nnc_tensor_view_t*)inputs[2];
	const ccv_nnc_tensor_view_t* gate_w = (const ccv_nnc_tensor_view_t*)inputs[3];
	const ccv_nnc_tensor_view_t* up_w = (const ccv_nnc_tensor_view_t*)inputs[4];
	const ccv_nnc_tensor_view_t* const route_weight = (const ccv_nnc_tensor_view_t*)inputs[5];
	ccv_nnc_tensor_view_t* const output = (ccv_nnc_tensor_view_t*)outputs[0];
	ccv_nnc_mps_moe_weights_view_t gate_weight_view = {};
	ccv_nnc_mps_moe_weights_view_t up_weight_view = {};
	const int gate_resolved = ccv_nnc_mps_moe_weights_resolve(inputs[3], &gate_weight_view);
	const int up_resolved = ccv_nnc_mps_moe_weights_resolve(inputs[4], &up_weight_view);
	if (gate_resolved < 0 || up_resolved < 0)
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_tensor_view_t resolved_gate_weight;
	ccv_nnc_tensor_view_t resolved_up_weight;
	if (gate_resolved)
	{
		resolved_gate_weight = *(const ccv_nnc_tensor_view_t*)inputs[3];
		resolved_gate_weight.info = gate_weight_view.info;
		resolved_gate_weight.data.u8 = (uint8_t*)gate_weight_view.buffer;
		resolved_gate_weight.dataof = gate_weight_view.offset;
		gate_w = &resolved_gate_weight;
	}
	if (up_resolved)
	{
		resolved_up_weight = *(const ccv_nnc_tensor_view_t*)inputs[4];
		resolved_up_weight.info = up_weight_view.info;
		resolved_up_weight.data.u8 = (uint8_t*)up_weight_view.buffer;
		resolved_up_weight.dataof = up_weight_view.offset;
		up_w = &resolved_up_weight;
	}
	const int a_nd = ccv_nnc_tensor_nd(a->info.dim);
	const int w_nd = ccv_nnc_tensor_nd(gate_w->info.dim);
	const int up_w_nd = ccv_nnc_tensor_nd(up_w->info.dim);
	const int output_nd = ccv_nnc_tensor_nd(output->info.dim);
	if (a_nd < 2 || w_nd < 3 || up_w_nd < 3 || output_nd < 2)
		return CCV_NNC_EXEC_INVALID;
	const int k_dim = a->info.dim[a_nd - 1];
	const int n_dim = gate_w->info.dim[w_nd - 2];
	if (k_dim <= 0 || n_dim <= 0)
		return CCV_NNC_EXEC_INVALID;
	const uint32_t input_rows = (uint32_t)(ccv_nnc_tensor_count(a->info) / k_dim);
	const uint32_t M = (uint32_t)ccv_nnc_tensor_count(route_weight->info);
	const uint32_t K = (uint32_t)k_dim;
	const uint32_t N = (uint32_t)n_dim;
	const uint32_t broadcast_input = input_rows == 1 && M > 1;
	const int input_shape_supported = input_rows == M || input_rows == 1;
	const uint32_t expert_count = (uint32_t)(ccv_nnc_tensor_count(gate_w->info) / ((size_t)N * K));
	const uint32_t bincount = (uint32_t)ccv_nnc_tensor_count(indices->info);
	const int gate_subtype = gate_w->info.datatype & 0xf00;
	const int up_subtype = up_w->info.datatype & 0xf00;
	const int gate_rowwise = gate_subtype == CCV_NNC_QX_8I_ROWWISE || gate_subtype == CCV_NNC_QX_8I_ROWWISE_X;
	const int up_rowwise = up_subtype == CCV_NNC_QX_8I_ROWWISE || up_subtype == CCV_NNC_QX_8I_ROWWISE_X;
	const uint32_t gate_format = gate_subtype == CCV_NNC_QX_8I_ROWWISE_X ? (uint32_t)ccv_nnc_8i_rowwise_x_kernel_format(gate_w->info.reserved) : 0;
	const uint32_t up_format = up_subtype == CCV_NNC_QX_8I_ROWWISE_X ? (uint32_t)ccv_nnc_8i_rowwise_x_kernel_format(up_w->info.reserved) : 0;
	// An FTQ format with a bit it does not define is not a weight any path here reads.
	if ((gate_subtype == CCV_NNC_QX_8I_ROWWISE_X && !ccv_nnc_8i_rowwise_x_ftq_bits_are_valid(gate_w->info.reserved)) ||
		(up_subtype == CCV_NNC_QX_8I_ROWWISE_X && !ccv_nnc_8i_rowwise_x_ftq_bits_are_valid(up_w->info.reserved)))
		return CCV_NNC_EXEC_INVALID;
	// TMCQ kernels take the codebook format; it equals gate_format for the built-in table.
	uint32_t gate_codebook_format = gate_format;
	mtl_buffer_t* codebook;
	if (!_ccv_nnc_segmented_swiglu_codebook(gate_w, up_w, &gate_codebook_format, &codebook))
		return CCV_NNC_EXEC_INVALID;
	// TMCQ and FTQ are a 16 x 16 tile grid (K % 16, N % 16); the other packed codecs take whole 256-weight blocks.
	const int rowwise_shape_supported = gate_format == 0 ? (K % 4) == 0 : ccv_nnc_8i_rowwise_x_is_tiled(gate_format) ? (K % 16) == 0 && (N % 16) == 0 : (K % 256) == 0 && (N % 256) == 0;
	// Static-rate FTQ gate and up: each one blob of expert_count N x K experts (as SEGMENTED_GEMM_FORWARD), at
	// the same rate and codebook slot, with an FP16 or FP32 base matching the activation, read as 32-bit words. A few
	// rows take the packed SwiGLU kernel, gate and up in one pass; larger batches take the W8A8
	// segmented scaled SwiGLU, decoding the tiles in registers (N % 64, K % 64) or expanding the selected experts to int8
	// rows first. Variable-rate FTQ and Hadamard rotations are rejected.
	const int ftq_weights = gate_subtype == CCV_NNC_QX_8I_ROWWISE_X && ccv_nnc_8i_rowwise_x_is_ftq_any(gate_format);
	if ((ftq_weights || (up_subtype == CCV_NNC_QX_8I_ROWWISE_X && ccv_nnc_8i_rowwise_x_is_ftq_any(up_format))) &&
		(!ftq_weights || !ccv_nnc_8i_rowwise_x_is_ftq(gate_format) || (gate_format & CCV_NNC_QX_8I_ROWWISE_HADAMARD_256) ||
		 gate_format != up_format || gate_w->info.datatype != up_w->info.datatype ||
		 (a->info.datatype != CCV_16F && a->info.datatype != CCV_32F) || ((gate_w->info.datatype & 0xff) << 12) != a->info.datatype ||
		 !rowwise_shape_supported || (gate_w->dataof % 4) != 0 || (up_w->dataof % 4) != 0))
		return CCV_NNC_EXEC_INVALID;
	const uint64_t mtl_datatype = _ccv_nnc_segmented_swiglu_mtl_datatype(a->info.datatype);
	ccv_nnc_mfa_context_t* const context = ccv_nnc_default_mfa_context();
	const int use_neural_accelerators =
		!(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_NEURAL_ACCELERATORS) &&
		ccv_nnc_mfa_has_neural_accelerators(context) &&
		(mtl_datatype != 121 || ccv_nnc_mfa_neural_accelerators_support_bfloat(context));
	// Fused packed matrix tiles need no expanded weight bank, even for sparse batches.
	// The grouped matrix path needs one input row per output row, so a single input
	// row (token decode or a broadcast input) keeps the vector path. So do up to 36
	// routed rows, a 6-token speculative verify, provisionally: the vector path decodes an
	// expert's weights once per row, so it wins at about one row per expert and loses once
	// rows share experts (on M5 Max, 0.86x at 36 rows when consecutive tokens share half). FTQ's packed SwiGLU keeps up
	// to 64 rows: on M5 Ultra (FP32, 128 experts, top-8, n16 - n64) it took 5 - 22% less time than the fused tile path at
	// 48 and 64 rows for both 1152 x 2304 and 3072 x 2304 gate / up, but at 72 - 80 rows lost up to 3% (n16, n34) on
	// 3072 x 2304.
	const int fused_packed_matrix_supported =
		ccv_nnc_mfa_segmented_scaled_gemm_fuses_packed_format(gate_format, M, bincount, N, K) &&
		a->info.datatype == CCV_32F && use_neural_accelerators;
	const int direct_small_batch =
		input_shape_supported && (!fused_packed_matrix_supported || input_rows == 1 || M <= (ftq_weights ? 64 : 36)) &&
		(uint64_t)M <= (uint64_t)bincount * 3 &&
		M > 0 && N > 0 && K > 0 && expert_count > 0 &&
		gate_rowwise && up_rowwise && gate_format == up_format && rowwise_shape_supported &&
		gate_w->info.datatype == up_w->info.datatype &&
		((gate_w->info.datatype & 0xff) << 12) == a->info.datatype &&
		gate_w->info.dim[w_nd - 1] == (int)K &&
		ccv_nnc_tensor_count(gate_w->info) == (size_t)expert_count * N * K &&
		up_w->info.dim[up_w_nd - 2] == (int)N && up_w->info.dim[up_w_nd - 1] == (int)K &&
		ccv_nnc_tensor_count(up_w->info) == (size_t)expert_count * N * K &&
		ccv_nnc_tensor_count(counts->info) == bincount &&
		ccv_nnc_tensor_count(route_weight->info) == M &&
		indices->info.datatype == CCV_32S && counts->info.datatype == CCV_32S &&
		output->info.dim[output_nd - 1] == (int)N && output->info.datatype == a->info.datatype &&
		ccv_nnc_tensor_count(output->info) == (size_t)M * N &&
		route_weight->info.datatype == a->info.datatype && mtl_datatype != UINT64_MAX &&
		CCV_IS_TENSOR_CONTIGUOUS(a) && CCV_IS_TENSOR_CONTIGUOUS(indices) &&
		CCV_IS_TENSOR_CONTIGUOUS(counts) && CCV_IS_TENSOR_CONTIGUOUS(gate_w) &&
		CCV_IS_TENSOR_CONTIGUOUS(up_w) && CCV_IS_TENSOR_CONTIGUOUS(route_weight) &&
		CCV_IS_TENSOR_CONTIGUOUS(output) && ccv_nnc_mfa_context_supported(context) &&
		!(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA);
	const int packed_small_batch = direct_small_batch &&
		(gate_format == CCV_NNC_QX_8I_ROWWISE_IQ2_XXS ||
		 gate_format == CCV_NNC_QX_8I_ROWWISE_IQ2_XS ||
		 gate_format == CCV_NNC_QX_8I_ROWWISE_IQ3_XXS ||
		 gate_format == CCV_NNC_QX_8I_ROWWISE_Q2_K ||
		 gate_format == CCV_NNC_QX_8I_ROWWISE_IQ1_S ||
		 gate_format == CCV_NNC_QX_8I_ROWWISE_IQ1_M ||
		 // TMCQ (no modifier bits): one threadgroup per 16-row tile row (N % 16 and K % 16 above).
		 (ccv_nnc_8i_rowwise_x_is_tmcq(gate_format) && !(gate_format & ~CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK) &&
		  // The kernel reads tiles as 32-bit words.
		  (gate_w->dataof % 4) == 0 && (up_w->dataof % 4) == 0) ||
		 // Static-rate FTQ (checked above: word-aligned blobs, no Hadamard rotation): one threadgroup per 16-row tile
		 // row, gate and up summed in the order of the segmented FTQ GEMV. Its kernel has no soft caps, so soft-capped
		 // FTQ takes the paths below, which apply them.
		 (ftq_weights && !(cmd.info.segmented_swiglu.gate_soft_cap > 0) && !(cmd.info.segmented_swiglu.up_soft_cap > 0)));
	// A one-row shared expert with int8 rowwise (Q8_0, Q5_K or Q6_K) weights over the same FP32
	// input width joins the packed decode dispatch when the routed weights are resident.
	const ccv_nnc_tensor_view_t* const shared_a = shared ? (const ccv_nnc_tensor_view_t*)shared[0] : 0;
	const ccv_nnc_tensor_view_t* const shared_gate_w = shared ? (const ccv_nnc_tensor_view_t*)shared[1] : 0;
	const ccv_nnc_tensor_view_t* const shared_up_w = shared ? (const ccv_nnc_tensor_view_t*)shared[2] : 0;
	ccv_nnc_tensor_view_t* const shared_output = shared ? (ccv_nnc_tensor_view_t*)shared[3] : 0;
	const int shared_gate_nd = shared ? ccv_nnc_tensor_nd(shared_gate_w->info.dim) : 0;
	const uint32_t shared_rows = shared_gate_nd == 2 ? (uint32_t)shared_gate_w->info.dim[0] : 0;
	const uint32_t shared_format = shared && (shared_gate_w->info.datatype & 0xf00) == CCV_NNC_QX_8I_ROWWISE_X ? (uint32_t)ccv_nnc_8i_rowwise_x_kernel_format(shared_gate_w->info.reserved) : 0;
	// The shared expert never joins the dispatch with a codebook slot (only Q8_0 / Q5_K / Q6_K do); a TMCQ shared expert
	// with one runs through _ccv_nnc_segmented_swiglu_shared_forw, which checks it.
	// A TMCQ shared expert does not join the dispatch: it runs as SWIGLU_FORWARD, which decodes its
	// tiles to int8 first.
	const int shared_weights_supported = shared && (
		shared_gate_w->info.datatype == (CCV_QX | CCV_NNC_QX_8I_ROWWISE | (CCV_32F >> 12)) ||
		(shared_gate_w->info.datatype == (CCV_QX | CCV_NNC_QX_8I_ROWWISE_X | (CCV_32F >> 12)) &&
		 (shared_format == CCV_NNC_QX_8I_ROWWISE_Q5_K || shared_format == CCV_NNC_QX_8I_ROWWISE_Q6_K) &&
		 (shared_rows % 256) == 0 && (K % 256) == 0));
	const int routed_waits = (gate_resolved > 0 && gate_weight_view.readiness_value) || (up_resolved > 0 && up_weight_view.readiness_value);
	// FTQ routed weights never take the shared expert into their dispatch.
	const int fuse_shared = shared && packed_small_batch && !ftq_weights && !routed_waits &&
		a->info.datatype == CCV_32F && shared_a->info.datatype == CCV_32F && shared_output->info.datatype == CCV_32F &&
		shared_rows > 0 && shared_a->info.dim[ccv_nnc_tensor_nd(shared_a->info.dim) - 1] == (int)K &&
		ccv_nnc_tensor_count(shared_a->info) == K && ccv_nnc_tensor_count(shared_output->info) == shared_rows &&
		shared_weights_supported &&
		shared_up_w->info.datatype == shared_gate_w->info.datatype && shared_up_w->info.reserved == shared_gate_w->info.reserved &&
		shared_gate_w->info.dim[1] == (int)K && ccv_nnc_tensor_nd(shared_up_w->info.dim) == 2 &&
		shared_up_w->info.dim[0] == (int)shared_rows && shared_up_w->info.dim[1] == (int)K &&
		CCV_IS_TENSOR_CONTIGUOUS(shared_a) && CCV_IS_TENSOR_CONTIGUOUS(shared_gate_w) &&
		CCV_IS_TENSOR_CONTIGUOUS(shared_up_w) && CCV_IS_TENSOR_CONTIGUOUS(shared_output) &&
		// The shared rows load their FP32 input as float4.
		(shared_a->dataof % (4 * CCV_GET_DATA_TYPE_SIZE(CCV_32F))) == 0;
	if (shared && !fuse_shared)
	{
		const int status = _ccv_nnc_segmented_swiglu_shared_forw(cmd.info.segmented_swiglu.clamp, cmd.info.segmented_swiglu.gate_soft_cap, cmd.info.segmented_swiglu.up_soft_cap, shared_a, shared_gate_w, shared_up_w, shared_output, stream_context);
		if (status != CCV_NNC_EXEC_SUCCESS)
			return status;
	}
	if (direct_small_batch)
	{
		if (packed_small_batch)
		{
			const ccv_nnc_mfa_segmented_int8_swiglu_params_t params = {
				.data_type = mtl_datatype,
				.format = gate_codebook_format,
				.M = M,
				.N = N,
				.K = K,
				.expert_count = expert_count,
				.bincount = bincount,
				.broadcast_input = broadcast_input,
				.clamp = cmd.info.segmented_swiglu.clamp,
				.gate_soft_cap = cmd.info.segmented_swiglu.gate_soft_cap,
				.up_soft_cap = cmd.info.segmented_swiglu.up_soft_cap,
				.shared_rows = fuse_shared ? shared_rows : 0,
				.shared_format = fuse_shared ? shared_format : 0,
				.codebook = codebook,
			};
			ccv_nnc_mfa_prepare_segmented_int8_swiglu(context, params);
			mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
			ccv_nnc_mps_moe_weights_encode_wait(inputs[3], command_batch);
			if (!command_batch)
				return CCV_NNC_EXEC_INVALID;
			mtl_buffer_t* tensors[12] = {
				mpgetbuffer((ccv_nnc_tensor_t*)gate_w),
				mpgetbuffer((ccv_nnc_tensor_t*)up_w),
				mpgetbuffer((ccv_nnc_tensor_t*)a),
				mpgetbuffer((ccv_nnc_tensor_t*)indices),
				mpgetbuffer((ccv_nnc_tensor_t*)counts),
				mpgetbuffer((ccv_nnc_tensor_t*)route_weight),
				mpgetbuffer((ccv_nnc_tensor_t*)output),
				fuse_shared ? mpgetbuffer((ccv_nnc_tensor_t*)shared_gate_w) : NULL,
				fuse_shared ? mpgetbuffer((ccv_nnc_tensor_t*)shared_up_w) : NULL,
				fuse_shared ? mpgetbuffer((ccv_nnc_tensor_t*)shared_a) : NULL,
				fuse_shared ? mpgetbuffer((ccv_nnc_tensor_t*)shared_output) : NULL,
				NULL,
			};
			size_t tensor_offsets[11] = {
				gate_w->dataof, up_w->dataof, a->dataof, indices->dataof,
				counts->dataof, route_weight->dataof, output->dataof,
				fuse_shared ? shared_gate_w->dataof : 0, fuse_shared ? shared_up_w->dataof : 0,
				fuse_shared ? shared_a->dataof : 0, fuse_shared ? shared_output->dataof : 0,
			};
			ccv_nnc_mfa_encode_segmented_int8_swiglu(
				context, params, command_batch, tensors, tensor_offsets);
			ccv_nnc_mps_moe_weights_finish_command_batch(inputs + 3, 2, stream_context, command_batch);
			return CCV_NNC_EXEC_SUCCESS;
		}
		const size_t intermediate_size = (size_t)M * N * CCV_GET_DATA_TYPE_SIZE(a->info.datatype);
		mtl_buffer_t* const scratch = ccv_nnc_mfa_request_scratch(context, intermediate_size);
		const ccv_nnc_mfa_segmented_int8_gemv_params_t gemv_params = {
			.data_type = mtl_datatype,
			.format = gate_codebook_format,
			.M = M,
			.N = N,
			.K = K,
			.expert_count = expert_count,
			.bincount = bincount,
			.broadcast_input = broadcast_input,
			.codebook = codebook,
		};
		const ccv_nnc_mfa_swish_mul_params_t swish_params = {
			.beta = 1,
			.scale = 1,
			.clamp = cmd.info.segmented_swiglu.clamp,
			.gate_soft_cap = cmd.info.segmented_swiglu.gate_soft_cap,
			.up_soft_cap = cmd.info.segmented_swiglu.up_soft_cap,
			.a_data_type = mtl_datatype,
			.b_data_type = mtl_datatype,
			.weight_data_type = mtl_datatype,
			.length = M * N,
			.weight_count = M,
			.weighted = 1,
			.loadM = !!(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M),
		};
		ccv_nnc_mfa_prepare_segmented_int8_gemv(context, gemv_params);
		ccv_nnc_mfa_prepare_swish_mul(context, swish_params);
		mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
		ccv_nnc_mps_moe_weights_encode_wait(inputs[3], command_batch);
		if (!command_batch)
			return CCV_NNC_EXEC_INVALID;
		mtl_buffer_t* gate_tensors[6] = {
			mpgetbuffer((ccv_nnc_tensor_t*)a), mpgetbuffer((ccv_nnc_tensor_t*)indices),
			mpgetbuffer((ccv_nnc_tensor_t*)counts), mpgetbuffer((ccv_nnc_tensor_t*)gate_w),
			scratch, NULL,
		};
		size_t gate_offsets[5] = { a->dataof, indices->dataof, counts->dataof, gate_w->dataof, 0 };
		ccv_nnc_mfa_encode_segmented_int8_gemv(context, gemv_params, command_batch, gate_tensors, gate_offsets);
		mtl_buffer_t* up_tensors[6] = {
			mpgetbuffer((ccv_nnc_tensor_t*)a), mpgetbuffer((ccv_nnc_tensor_t*)indices),
			mpgetbuffer((ccv_nnc_tensor_t*)counts), mpgetbuffer((ccv_nnc_tensor_t*)up_w),
			mpgetbuffer((ccv_nnc_tensor_t*)output), NULL,
		};
		size_t up_offsets[5] = { a->dataof, indices->dataof, counts->dataof, up_w->dataof, output->dataof };
		ccv_nnc_mfa_encode_segmented_int8_gemv(context, gemv_params, command_batch, up_tensors, up_offsets);
		mtl_buffer_t* swish_tensors[5] = {
			mpgetbuffer((ccv_nnc_tensor_t*)output), scratch, mpgetbuffer((ccv_nnc_tensor_t*)route_weight),
			mpgetbuffer((ccv_nnc_tensor_t*)output), NULL,
		};
		size_t swish_offsets[4] = { output->dataof, 0, route_weight->dataof, output->dataof };
		ccv_nnc_mfa_encode_swish_mul(context, swish_params, command_batch, swish_tensors, swish_offsets);
		ccv_nnc_mps_moe_weights_finish_command_batch(inputs + 3, 2, stream_context, command_batch);
		return CCV_NNC_EXEC_SUCCESS;
	}

	const int grouped_supported =
		input_rows == M && M > 0 && N > 0 && K > 0 && expert_count > 0 && bincount > 0 &&
		gate_w->info.datatype == up_w->info.datatype && gate_format == up_format &&
		gate_w->info.dim[w_nd - 1] == (int)K &&
		ccv_nnc_tensor_count(gate_w->info) == (size_t)expert_count * N * K &&
		up_w->info.dim[up_w_nd - 2] == (int)N && up_w->info.dim[up_w_nd - 1] == (int)K &&
		ccv_nnc_tensor_count(up_w->info) == (size_t)expert_count * N * K &&
		ccv_nnc_tensor_count(counts->info) == bincount &&
		ccv_nnc_tensor_count(route_weight->info) == M &&
		indices->info.datatype == CCV_32S && counts->info.datatype == CCV_32S &&
		output->info.dim[output_nd - 1] == (int)N &&
		ccv_nnc_tensor_count(output->info) == (size_t)M * N &&
		output->info.datatype == a->info.datatype && route_weight->info.datatype == a->info.datatype &&
		mtl_datatype != UINT64_MAX && CCV_IS_TENSOR_CONTIGUOUS(a) &&
		CCV_IS_TENSOR_CONTIGUOUS(indices) && CCV_IS_TENSOR_CONTIGUOUS(counts) &&
		CCV_IS_TENSOR_CONTIGUOUS(gate_w) && CCV_IS_TENSOR_CONTIGUOUS(up_w) &&
		CCV_IS_TENSOR_CONTIGUOUS(route_weight) && CCV_IS_TENSOR_CONTIGUOUS(output) &&
		ccv_nnc_mfa_context_supported(context) && !(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA);
	if (!grouped_supported)
		return CCV_NNC_EXEC_INVALID;
	const int dense_weights =
		CCV_GET_DATA_TYPE(gate_w->info.datatype) != CCV_QX && gate_w->info.datatype == a->info.datatype;
	const int rowwise_weights =
		gate_rowwise && up_rowwise &&
		((gate_w->info.datatype & 0xff) << 12) == a->info.datatype;
	if (!dense_weights && !rowwise_weights)
		return CCV_NNC_EXEC_INVALID;
	// Every TMCQ path (fused tile decode or selected-expert expansion) reads the tiles as 32-bit
	// words, and none takes a Hadamard rotation.
	if (rowwise_weights && ccv_nnc_8i_rowwise_x_is_tmcq(gate_format) &&
		((gate_format & ~CCV_NNC_QX_8I_ROWWISE_FORMAT_MASK) || (gate_w->dataof % 4) != 0 || (up_w->dataof % 4) != 0))
		return CCV_NNC_EXEC_INVALID;
	const int use_segmented_scaled_swiglu_without_neural_accelerators =
		!use_neural_accelerators && rowwise_shape_supported && a->info.datatype == CCV_32F &&
		(N % 8) == 0 && (K % 8) == 0 &&
		ccv_nnc_tensor_count(a->info) <= UINT32_MAX &&
		ccv_nnc_tensor_count(gate_w->info) <= UINT32_MAX &&
		ccv_nnc_tensor_count(output->info) <= UINT32_MAX;
	// The segmented GEMM fallback below decodes weights to floating point, which FTQ does not have.
	if (ftq_weights && !use_neural_accelerators && !use_segmented_scaled_swiglu_without_neural_accelerators)
		return CCV_NNC_EXEC_INVALID;
	if (rowwise_weights && (use_neural_accelerators || use_segmented_scaled_swiglu_without_neural_accelerators))
	{
		const ccv_nnc_mfa_segmented_scaled_swiglu_params_t params = {
			.data_type = mtl_datatype,
			.format = gate_codebook_format,
			.M = M,
			.N = N,
			.K = K,
			.loadM = !!(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M),
			.expert_count = expert_count,
			.bincount = bincount,
			.use_neural_accelerators = use_neural_accelerators,
			.clamp = cmd.info.segmented_swiglu.clamp,
			.gate_soft_cap = cmd.info.segmented_swiglu.gate_soft_cap,
			.up_soft_cap = cmd.info.segmented_swiglu.up_soft_cap,
			// Streamed gate and up weights are expected to share a loader state.
			// Their shared readiness covers gate and up; down has a separate fence.
			.readiness_buffer = (__bridge mtl_buffer_t*)gate_weight_view.readiness_buffer,
			.readiness_value = gate_weight_view.readiness_value,
			.codebook = codebook,
		};
		ccv_nnc_mfa_prepare_segmented_scaled_swiglu(context, params);
		mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
		if (!command_batch)
			return CCV_NNC_EXEC_INVALID;
		mtl_buffer_t* tensors[8] = {
			mpgetbuffer((ccv_nnc_tensor_t*)gate_w),
			mpgetbuffer((ccv_nnc_tensor_t*)up_w),
			mpgetbuffer((ccv_nnc_tensor_t*)a),
			mpgetbuffer((ccv_nnc_tensor_t*)indices),
			mpgetbuffer((ccv_nnc_tensor_t*)counts),
			mpgetbuffer((ccv_nnc_tensor_t*)route_weight),
			mpgetbuffer((ccv_nnc_tensor_t*)output),
			NULL,
		};
		size_t tensor_offsets[7] = {
			gate_w->dataof, up_w->dataof, a->dataof, indices->dataof,
			counts->dataof, route_weight->dataof, output->dataof,
		};
		ccv_nnc_mfa_encode_segmented_scaled_swiglu(
			context, params, command_batch, tensors, tensor_offsets);
		ccv_nnc_mps_moe_weights_finish_command_batch(inputs + 3, 2, stream_context, command_batch);
		return CCV_NNC_EXEC_SUCCESS;
	}
	const ccv_nnc_mfa_swish_mul_params_t swish_params = {
		.beta = 1,
		.scale = 1,
		.clamp = cmd.info.segmented_swiglu.clamp,
		.gate_soft_cap = cmd.info.segmented_swiglu.gate_soft_cap,
		.up_soft_cap = cmd.info.segmented_swiglu.up_soft_cap,
		.a_data_type = mtl_datatype,
		.b_data_type = mtl_datatype,
		.weight_data_type = mtl_datatype,
		.length = M * N,
		.weight_count = M,
		.weighted = 1,
		.loadM = !!(ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_GEMM_SPECIALIZING_M),
	};
	ccv_nnc_mfa_prepare_swish_mul(context, swish_params);
	const size_t intermediate_size = (size_t)M * N * CCV_GET_DATA_TYPE_SIZE(a->info.datatype);
	const ccv_nnc_tensor_view_t* const weights[2] = { gate_w, up_w };
	const ccv_nnc_mfa_segmented_gemm_params_t gemm_params = {
		.data_type = mtl_datatype,
		.M = (uint32_t)(M + ccv_max((int)bincount - 2, 0)) / ccv_max((int)bincount - 1, 1),
		.N = N,
		.K = K,
		.originalM = M,
		.A_trans = 0,
		.B_trans = 1,
		.D_trans = 0,
		.fused_bias = 0,
		.register_float = 1,
		.use_neural_accelerators = use_neural_accelerators,
		.expert_count = expert_count,
		.bincount = bincount,
	};
	const size_t scratch_offset = ccv_nnc_mfa_segmented_gemm_reserved_scratch_size(gemm_params);
	const size_t decoded_weight_size = rowwise_weights ?
		(size_t)expert_count * N * K * CCV_GET_DATA_TYPE_SIZE(a->info.datatype) : 0;
	const size_t decoded_weight_offset = scratch_offset;
	const size_t intermediate_offset = decoded_weight_offset + decoded_weight_size;
	mtl_buffer_t* const scratch = ccv_nnc_mfa_request_scratch(context, intermediate_offset + intermediate_size);
	ccv_nnc_mfa_dequantize_8i_rowwise_params_t rowwise_decode_params = {};
	ccv_nnc_mfa_dequantize_8i_rowwise_x_fp_params_t rowwise_x_decode_params = {};
	if (rowwise_weights)
	{
		if (gate_format)
		{
			rowwise_x_decode_params = (ccv_nnc_mfa_dequantize_8i_rowwise_x_fp_params_t){
				.data_type = mtl_datatype,
				.format = gate_codebook_format,
				.row_length = K,
				.length = (uint64_t)expert_count * N * K,
				.codebook = codebook,
			};
			ccv_nnc_mfa_prepare_dequantize_8i_rowwise_x_fp(context, rowwise_x_decode_params);
		} else {
			rowwise_decode_params = (ccv_nnc_mfa_dequantize_8i_rowwise_params_t){
				.data_type = mtl_datatype,
				.row_length = K,
				.length = (uint64_t)expert_count * N * K,
			};
			ccv_nnc_mfa_prepare_dequantize_8i_rowwise(context, rowwise_decode_params);
		}
	}
	mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
	ccv_nnc_mps_moe_weights_encode_wait(inputs[3], command_batch);
	if (!command_batch)
		return CCV_NNC_EXEC_INVALID;
	int projection;
	for (projection = 0; projection < 2; projection++)
	{
		mtl_buffer_t* weight_data = mpgetbuffer((ccv_nnc_tensor_t*)weights[projection]);
		size_t weight_dataof = weights[projection]->dataof;
		if (rowwise_weights)
		{
			mtl_buffer_t* decode_tensors[3] = { weight_data, scratch, NULL };
			size_t decode_offsets[2] = { weight_dataof, decoded_weight_offset };
			if (gate_format)
				ccv_nnc_mfa_encode_dequantize_8i_rowwise_x_fp(
					context, rowwise_x_decode_params, command_batch, decode_tensors, decode_offsets);
			else
				ccv_nnc_mfa_encode_dequantize_8i_rowwise(
					context, rowwise_decode_params, command_batch, decode_tensors, decode_offsets);
			weight_data = scratch;
			weight_dataof = decoded_weight_offset;
		}
		mtl_buffer_t* const destination = projection == 0 ? scratch : mpgetbuffer((ccv_nnc_tensor_t*)output);
		const size_t destination_offset = projection == 0 ? intermediate_offset : output->dataof;
		mtl_buffer_t* gemm_tensors[6] = {
			mpgetbuffer((ccv_nnc_tensor_t*)a), mpgetbuffer((ccv_nnc_tensor_t*)indices),
			mpgetbuffer((ccv_nnc_tensor_t*)counts), weight_data, destination, NULL,
		};
		size_t gemm_offsets[5] = {
			a->dataof, indices->dataof, counts->dataof, weight_dataof, destination_offset,
		};
		ccv_nnc_mfa_encode_segmented_gemm(context, gemm_params, command_batch, gemm_tensors, gemm_offsets);
	}
	mtl_buffer_t* swish_tensors[5] = {
		mpgetbuffer((ccv_nnc_tensor_t*)output), scratch,
		mpgetbuffer((ccv_nnc_tensor_t*)route_weight), mpgetbuffer((ccv_nnc_tensor_t*)output), NULL,
	};
	size_t swish_offsets[4] = { output->dataof, intermediate_offset, route_weight->dataof, output->dataof };
	ccv_nnc_mfa_encode_swish_mul(context, swish_params, command_batch, swish_tensors, swish_offsets);
	ccv_nnc_mps_moe_weights_finish_command_batch(inputs + 3, 2, stream_context, command_batch);
	return CCV_NNC_EXEC_SUCCESS;
}

static int _ccv_nnc_segmented_swiglu_back(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	return CCV_NNC_EXEC_INVALID;
}

// Inputs: activation, indices, counts, gate and up weights, route weights, and optionally a shared
// expert's activation, gate and up weights, whose SwiGLU is the second output.
static int _ccv_nnc_segmented_swiglu_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (!(input_size == 6 && output_size == 1) && !(input_size == 9 && output_size == 2))
		return CCV_NNC_EXEC_INVALID;
	@autoreleasepool {
		// Weights in place with an inline codebook (TMCQ, FTQ), routed and shared: the data after the table, naming the
		// table's slot. Streamed weights (moe_weights_streaming) resolve theirs when they stream.
		ccv_nnc_tensor_t weight_views[4];
		ccv_nnc_tensor_t* routed_inputs[9];
		int i;
		for (i = 0; i < input_size; i++)
		{
			const int weight = i == 3 ? 0 : i == 4 ? 1 : i == 7 ? 2 : i == 8 ? 3 : -1;
			routed_inputs[i] = weight < 0 ? inputs[i] : (ccv_nnc_tensor_t*)ccv_nnc_mps_8i_rowwise_x_inline_view(inputs[i], &weight_views[weight]);
			if (!routed_inputs[i])
				return CCV_NNC_EXEC_INVALID;
		}
		ccv_nnc_tensor_t* const shared[4] = {
			input_size == 9 ? routed_inputs[6] : 0, input_size == 9 ? routed_inputs[7] : 0, input_size == 9 ? routed_inputs[8] : 0, output_size == 2 ? outputs[1] : 0,
		};
		return _ccv_nnc_segmented_swiglu_routed_forw(cmd, routed_inputs, outputs, input_size == 9 ? shared : 0, stream_context);
	}
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SEGMENTED_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_QX | CCV_32S | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_segmented_swiglu_forw;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SEGMENTED_SWIGLU_BACKWARD, CCV_NNC_BACKEND_MPS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_QX | CCV_32S | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_segmented_swiglu_back;
}
