#include "ccv.h"
#include "ccv_internal.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "nnc/ccv_nnc_internal.h"
#include <math.h>

// A projection [N, K] is dense in 32F, 16F or 16BF, or 8-bit rowwise: N * K signed bytes, then a
// scale for each row in the base type, from the first multiple of 128 bytes after them. Its scales
// are for rows of its last axis, which is then K.
static int _ccv_nnc_gated_residual_weight_is_supported(const ccv_nnc_tensor_t* const weight, const int n, const int k)
{
	const int datatype = weight->info.datatype;
	if (ccv_nnc_tensor_count(weight->info) != (size_t)n * k)
		return 0;
	if (CCV_GET_DATA_TYPE(datatype) == CCV_QX)
	{
		const int weight_nd = ccv_nnc_tensor_nd(weight->info.dim);
		if ((datatype & 0xf00) != CCV_NNC_QX_8I_ROWWISE || weight_nd < 1 || weight->info.dim[weight_nd - 1] != k)
			return 0;
		const int base = (datatype & 0xff) << 12;
		return base == CCV_32F || base == CCV_16F || base == CCV_16BF;
	}
	return datatype == CCV_32F || datatype == CCV_16F || datatype == CCV_16BF;
}

static float _ccv_nnc_gated_residual_scalar(const void* const data, const int datatype, const size_t i)
{
	if (datatype == CCV_16F)
	{
		float value;
		ccv_half_precision_to_float((uint16_t*)data + i, &value, 1);
		return value;
	}
	if (datatype == CCV_16BF)
	{
		float value;
		ccv_bfloat_to_float((const uint16_t*)data + i, &value, 1);
		return value;
	}
	return ((const float*)data)[i];
}

// Row n of a projection whose rows are k wide, decoded into row.
static void _ccv_nnc_gated_residual_weight_row(const ccv_nnc_tensor_t* const weight, const int n, const int k, float* const row)
{
	const int datatype = weight->info.datatype;
	int i;
	if (CCV_GET_DATA_TYPE(datatype) == CCV_QX)
	{
		const size_t count = ccv_nnc_tensor_count(weight->info);
		const int8_t* const q = (const int8_t*)weight->data.u8 + (size_t)n * k;
		const float scale = _ccv_nnc_gated_residual_scalar(weight->data.u8 + ((count + 127) & ~(size_t)127), (datatype & 0xff) << 12, n);
		for (i = 0; i < k; i++)
			row[i] = (float)q[i] * scale;
	} else {
		for (i = 0; i < k; i++)
			row[i] = _ccv_nnc_gated_residual_scalar(weight->data.u8, datatype, (size_t)n * k + i);
	}
}

// For each row of count streams of C channels, s (streams, plus scale * prev_write_gate[g] * block
// when updating), n[g] = s[g] / rms(s[g]) * norm[g], mix = down n, x = mean over g of
// sigmoid(up swish(mix))[g] * n[g], and write_gate = sigmoid(write_gate_weight n).
static int _ccv_nnc_gated_residual_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (input_size < 4 || input_size > 7 || output_size < 1 || output_size > 3)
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
	int i;
	for (i = 0; i < 4; i++)
		if (!inputs[i] || !CCV_IS_TENSOR_CONTIGUOUS(inputs[i]))
			return CCV_NNC_EXEC_INVALID;
	if (!x || !CCV_IS_TENSOR_CONTIGUOUS(x) || (!write_gate_weight) != (!write_gate) || (!block) != (!prev_write_gate) || (!block) != (!updated_streams))
		return CCV_NNC_EXEC_INVALID;
	const int count = cmd.info.gated_residual.count;
	const float epsilon = cmd.info.gated_residual.epsilon;
	const float scale = cmd.info.gated_residual.scale;
	if (count < 1 || streams->info.datatype != CCV_32F || norm->info.datatype != CCV_32F)
		return CCV_NNC_EXEC_INVALID;
	const int streams_nd = ccv_nnc_tensor_nd(streams->info.dim);
	if (streams_nd < 1)
		return CCV_NNC_EXEC_INVALID;
	const int width = streams->info.dim[streams_nd - 1];
	if (width <= 0 || width % count != 0)
		return CCV_NNC_EXEC_INVALID;
	const int channels = width / count;
	const int rank = down->info.dim[0];
	if (rank <= 0)
		return CCV_NNC_EXEC_INVALID;
	const size_t streams_size = ccv_nnc_tensor_count(streams->info);
	const size_t rows = streams_size / width;
	if (ccv_nnc_tensor_count(norm->info) != (size_t)width || ccv_nnc_tensor_count(x->info) != rows * channels ||
		(x->info.datatype != CCV_32F && x->info.datatype != CCV_16F && x->info.datatype != CCV_16BF) ||
		!_ccv_nnc_gated_residual_weight_is_supported(down, rank, width) ||
		!_ccv_nnc_gated_residual_weight_is_supported(up, width, rank))
		return CCV_NNC_EXEC_INVALID;
	if (write_gate_weight && (!CCV_IS_TENSOR_CONTIGUOUS(write_gate_weight) || !CCV_IS_TENSOR_CONTIGUOUS(write_gate) ||
		!_ccv_nnc_gated_residual_weight_is_supported(write_gate_weight, count, width) ||
		write_gate->info.datatype != CCV_32F || ccv_nnc_tensor_count(write_gate->info) != rows * count))
		return CCV_NNC_EXEC_INVALID;
	if (block && (!CCV_IS_TENSOR_CONTIGUOUS(block) || !CCV_IS_TENSOR_CONTIGUOUS(prev_write_gate) || !CCV_IS_TENSOR_CONTIGUOUS(updated_streams) ||
		(block->info.datatype != CCV_32F && block->info.datatype != CCV_16F && block->info.datatype != CCV_16BF) || ccv_nnc_tensor_count(block->info) != rows * channels ||
		prev_write_gate->info.datatype != CCV_32F || ccv_nnc_tensor_count(prev_write_gate->info) != rows * count ||
		updated_streams->info.datatype != CCV_32F || ccv_nnc_tensor_count(updated_streams->info) != streams_size))
		return CCV_NNC_EXEC_INVALID;
	float* const s = (float*)ccmalloc(sizeof(float) * ((size_t)width * 2 + (size_t)rank * 2 + (size_t)ccv_max(width, rank)));
	float* const n = s + width;
	float* const mix = n + width;
	float* const hidden = mix + rank;
	float* const row = hidden + rank;
	size_t t;
	int g, c, r;
	for (t = 0; t < rows; t++)
	{
		for (i = 0; i < width; i++)
			s[i] = streams->data.f32[t * width + i];
		if (block)
			for (g = 0; g < count; g++)
			{
				const float weight = scale * prev_write_gate->data.f32[t * count + g];
				for (c = 0; c < channels; c++)
					s[g * channels + c] += weight * _ccv_nnc_gated_residual_scalar(block->data.u8, block->info.datatype, t * channels + c);
			}
		for (g = 0; g < count; g++)
		{
			double sum = 0;
			for (c = 0; c < channels; c++)
				sum += (double)s[g * channels + c] * s[g * channels + c];
			const float reciprocal = 1.0 / sqrt(sum / channels + epsilon);
			for (c = 0; c < channels; c++)
				n[g * channels + c] = s[g * channels + c] * reciprocal * norm->data.f32[g * channels + c];
		}
		for (r = 0; r < rank; r++)
		{
			_ccv_nnc_gated_residual_weight_row(down, r, width, row);
			double sum = 0;
			for (i = 0; i < width; i++)
				sum += (double)row[i] * n[i];
			mix[r] = sum;
			hidden[r] = mix[r] / (1 + expf(-mix[r]));
		}
		for (c = 0; c < channels; c++)
		{
			double sum = 0;
			for (g = 0; g < count; g++)
			{
				_ccv_nnc_gated_residual_weight_row(up, g * channels + c, rank, row);
				double dot = 0;
				for (r = 0; r < rank; r++)
					dot += (double)row[r] * hidden[r];
				sum += n[g * channels + c] / (1 + exp(-dot));
			}
			const float value = sum / count;
			if (x->info.datatype == CCV_16F)
				ccv_float_to_half_precision(&value, (uint16_t*)x->data.u8 + t * channels + c, 1);
			else if (x->info.datatype == CCV_16BF)
				ccv_float_to_bfloat(&value, (uint16_t*)x->data.u8 + t * channels + c, 1);
			else
				x->data.f32[t * channels + c] = value;
		}
		if (write_gate_weight)
			for (g = 0; g < count; g++)
			{
				_ccv_nnc_gated_residual_weight_row(write_gate_weight, g, width, row);
				double sum = 0;
				for (i = 0; i < width; i++)
					sum += (double)row[i] * n[i];
				write_gate->data.f32[t * count + g] = 1 / (1 + exp(-sum));
			}
		if (block)
			for (i = 0; i < width; i++)
				updated_streams->data.f32[t * width + i] = s[i];
	}
	ccfree(s);
	return CCV_NNC_EXEC_SUCCESS;
}

static int _ccv_nnc_gated_residual_back(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	return CCV_NNC_EXEC_INVALID;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_GATED_RESIDUAL_FORWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_QX;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_gated_residual_forw;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_GATED_RESIDUAL_BACKWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_gated_residual_back;
}
