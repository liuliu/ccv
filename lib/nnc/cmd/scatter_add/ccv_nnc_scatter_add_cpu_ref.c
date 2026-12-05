#include "ccv.h"
#include "ccv_internal.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "nnc/ccv_nnc_internal.h"
#ifdef USE_OPENMP
#include <omp.h>
#endif
#ifdef USE_DISPATCH
#include <dispatch/dispatch.h>
#endif

// Initializes each output row i with sigmoid(gate[i]) * addend[i], or addend[i] without a gate.
static int _ccv_nnc_scatter_add_init_addend(ccv_nnc_tensor_view_t* const b, const int b_rows, const int b_cols, const int b_cols_inc, const ccv_nnc_tensor_view_t* const addend, const ccv_nnc_tensor_view_t* const gate)
{
	const int addend_nd = ccv_nnc_tensor_nd(addend->info.dim);
	if (addend->info.datatype != b->info.datatype || addend_nd > 2 || addend->info.dim[0] != b_rows || (addend_nd < 2 ? 1 : addend->info.dim[1]) != b_cols ||
		(CCV_IS_TENSOR_VIEW(addend) && addend_nd == 2 && addend->stride[1] != 1))
		return CCV_NNC_EXEC_INVALID;
	// The gate logits may be a column of a wider tensor.
	const int gate_nd = gate ? ccv_nnc_tensor_nd(gate->info.dim) : 0;
	if (gate && (gate->info.datatype != b->info.datatype || ccv_nnc_tensor_count(gate->info) != b_rows ||
		(!CCV_IS_TENSOR_CONTIGUOUS(gate) && (gate_nd > 2 || (gate_nd == 2 && gate->info.dim[1] != 1)))))
		return CCV_NNC_EXEC_INVALID;
	const int gate_stride = !gate || CCV_IS_TENSOR_CONTIGUOUS(gate) ? 1 : gate->stride[0];
	const int addend_cols_inc = CCV_IS_TENSOR_VIEW(addend) ? addend->stride[0] : b_cols;
	if (!gate && addend->data.u8 == b->data.u8 && addend_cols_inc == b_cols_inc)
		return CCV_NNC_EXEC_SUCCESS;
	int i;
	for (i = 0; i < b_rows; i++)
	{
		float scale = 1;
		if (gate)
		{
			float logit;
			if (gate->info.datatype == CCV_32F)
				logit = gate->data.f32[(size_t)i * gate_stride];
			else
				ccv_half_precision_to_float((uint16_t*)gate->data.f16 + (size_t)i * gate_stride, &logit, 1);
			scale = 1 / (1 + expf(-logit));
		}
		if (b->info.datatype == CCV_32F)
		{
			float* const bp = b->data.f32 + (size_t)b_cols_inc * i;
			const float* const ap = addend->data.f32 + (size_t)addend_cols_inc * i;
			parallel_for(j, b_cols) {
				bp[j] = scale * ap[j];
			} parallel_endfor
		} else {
			ccv_float16_t* const bp = b->data.f16 + (size_t)b_cols_inc * i;
			const ccv_float16_t* const ap = addend->data.f16 + (size_t)addend_cols_inc * i;
			parallel_for(j, b_cols) {
				float t;
				ccv_half_precision_to_float((uint16_t*)ap + j, &t, 1);
				float v = scale * t;
				ccv_float_to_half_precision(&v, (uint16_t*)bp + j, 1);
			} parallel_endfor
		}
	}
	return CCV_NNC_EXEC_SUCCESS;
}

static int _ccv_nnc_scatter_add_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	assert(input_size >= 2 && input_size <= 4);
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const addend = input_size > 2 ? (ccv_nnc_tensor_view_t*)inputs[2] : 0;
	const ccv_nnc_tensor_view_t* const gate = input_size > 3 ? (ccv_nnc_tensor_view_t*)inputs[3] : 0;
	if (gate && !addend)
		return CCV_NNC_EXEC_INVALID;
	if (outputs[0]->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	const ccv_nnc_tensor_view_t* const a = (ccv_nnc_tensor_view_t*)inputs[0];
	const int a_nd = ccv_nnc_tensor_nd(a->info.dim);
	assert(a_nd <= 2);
	const ccv_nnc_tensor_view_t* const indices = (ccv_nnc_tensor_view_t*)inputs[1];
	assert(ccv_nnc_tensor_nd(indices->info.dim) == 1);
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	const int b_nd = ccv_nnc_tensor_nd(b->info.dim);
	assert(b_nd <= 2);
	const int a_cols = a_nd < 2 ? 1 : a->info.dim[1];
	const int a_cols_inc = CCV_IS_TENSOR_VIEW(a) ? a->stride[0] : a_cols;
	const int a_rows = a->info.dim[0];
	const int b_cols = b_nd < 2 ? 1 : b->info.dim[1];
	const int b_cols_inc = CCV_IS_TENSOR_VIEW(b) ? b->stride[0] : b_cols;
	const int b_rows = b->info.dim[0];
	assert(a_rows == indices->info.dim[0]);
	assert(indices->info.datatype == CCV_32S);
	assert(a_cols == b_cols);
	assert(a->info.datatype == b->info.datatype);
	if (addend)
	{
		const int status = _ccv_nnc_scatter_add_init_addend(b, b_rows, b_cols, b_cols_inc, addend, gate);
		if (status != CCV_NNC_EXEC_SUCCESS)
			return status;
	} else
		ccv_nnc_tensor_zero((ccv_nnc_tensor_t*)b);
	int i;
	if (a->info.datatype == CCV_32F)
	{
		for (i = 0; i < a_rows; i++)
		{
			const int index = indices->data.i32[i];
			assert(index < b_rows);
			float* const bp = b->data.f32 + b_cols_inc * index;
			float* const ap = a->data.f32 + a_cols_inc * i;
			parallel_for(j, a_cols) {
				bp[j] += ap[j];
			} parallel_endfor
		}
	} else {
		for (i = 0; i < a_rows; i++)
		{
			const int index = indices->data.i32[i];
			assert(index < b_rows);
			ccv_float16_t* const bp = b->data.f16 + b_cols_inc * index;
			ccv_float16_t* const ap = a->data.f16 + a_cols_inc * i;
			parallel_for(j, a_cols) {
				float t, v;
				ccv_half_precision_to_float((uint16_t*)ap + j, &t, 1);
				ccv_half_precision_to_float((uint16_t*)bp + j, &v, 1);
				v += t;
				ccv_float_to_half_precision(&v, (uint16_t*)bp + j, 1);
			} parallel_endfor
		}
	}
	return CCV_NNC_EXEC_SUCCESS;
}

static int _ccv_nnc_scatter_add_back(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	assert(input_size >= 3);
	assert(output_size <= 2);
	const ccv_nnc_tensor_view_t* const g = (ccv_nnc_tensor_view_t*)inputs[0];
	const int g_nd = ccv_nnc_tensor_nd(g->info.dim);
	assert(g_nd <= 2);
	const ccv_nnc_tensor_view_t* const indices = (ccv_nnc_tensor_view_t*)inputs[2];
	assert(ccv_nnc_tensor_nd(indices->info.dim) == 1);
	ccv_nnc_tensor_view_t* const h = (ccv_nnc_tensor_view_t*)outputs[0];
	const int h_nd = ccv_nnc_tensor_nd(h->info.dim);
	assert(h_nd <= 2);
	if (output_size >= 2 && outputs[1])
		ccv_nnc_tensor_zero(outputs[1]);
	const int g_cols = g_nd < 2 ? 1 : g->info.dim[1];
	const int g_cols_inc = CCV_IS_TENSOR_VIEW(g) ? (g_nd < 2 ? 1 : g->stride[0]) : g_cols;
	const int g_rows = g->info.dim[0];
	const int h_cols = h_nd < 2 ? 1 : h->info.dim[1];
	const int h_cols_inc = CCV_IS_TENSOR_VIEW(h) ? (h_nd < 2 ? 1 : h->stride[0]) : h_cols;
	const int h_rows = h->info.dim[0];
	assert(h_rows == indices->info.dim[0]);
	assert(g_cols == h_cols);
	assert(indices->info.datatype == CCV_32S);
	assert(g->info.datatype == h->info.datatype);
	assert(g->info.datatype == CCV_32F || g->info.datatype == CCV_16F);
	const size_t data_size = CCV_GET_DATA_TYPE_SIZE(g->info.datatype);
	assert(g->info.datatype == CCV_32F || g->info.datatype == CCV_16F);
	parallel_for(i, h_rows) {
		const int index = indices->data.i32[i];
		assert(index < g_rows);
		uint8_t* const hp = h->data.u8 + data_size * h_cols_inc * i;
		uint8_t* const gp = g->data.u8 + data_size * g_cols_inc * index;
		memcpy(hp, gp, data_size * g_cols);
	} parallel_endfor
	return CCV_NNC_EXEC_SUCCESS;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SCATTER_ADD_FORWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_scatter_add_forw;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SCATTER_ADD_BACKWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_scatter_add_back;
}
