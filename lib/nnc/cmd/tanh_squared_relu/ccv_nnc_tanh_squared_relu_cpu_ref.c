#include "ccv.h"
#include "ccv_internal.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "nnc/ccv_nnc_internal.h"

static int _ccv_nnc_tanh_squared_relu_exec(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	const int backward = cmd.cmd == CCV_NNC_TANH_SQUARED_RELU_BACKWARD;
	assert(input_size == (backward ? 3 : 1));
	assert(output_size == 1);
	const ccv_nnc_tensor_t* const a = inputs[backward ? 2 : 0];
	const ccv_nnc_tensor_t* const g = backward ? inputs[0] : 0;
	ccv_nnc_tensor_t* const b = outputs[0];
	const size_t count = ccv_nnc_tensor_count(a->info);
	if (!CCV_IS_TENSOR_CONTIGUOUS(a) || !CCV_IS_TENSOR_CONTIGUOUS(b) || count != ccv_nnc_tensor_count(b->info) ||
		(g && (!CCV_IS_TENSOR_CONTIGUOUS(g) || count != ccv_nnc_tensor_count(g->info))))
		return CCV_NNC_EXEC_INVALID;
	const float soft_cap = cmd.info.tanh_squared_relu.soft_cap > 0 ? cmd.info.tanh_squared_relu.soft_cap : 1;
	size_t i;
	if (backward)
	{
		// The square root of the output recovers the positive part of the capped tanh.
		for (i = 0; i < count; i++)
		{
			const float z = sqrtf(a->data.f32[i]);
			const float y = z / soft_cap;
			b->data.f32[i] = (g ? g->data.f32[i] : 1) * (2 * z) * (1 - y * y);
		}
	} else {
		for (i = 0; i < count; i++)
		{
			const float y = soft_cap * tanh(a->data.f32[i] / soft_cap);
			b->data.f32[i] = y > 0 ? y * y : 0;
		}
	}
	return CCV_NNC_EXEC_SUCCESS;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_TANH_SQUARED_RELU_FORWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_tanh_squared_relu_exec;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_TANH_SQUARED_RELU_BACKWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_tanh_squared_relu_exec;
}
