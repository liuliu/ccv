extern "C" {
#include <ccv.h>
#include <ccv_internal.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
}
#include <nnc/gpu/ccv_nnc_compat.h>

template<typename NUM1, typename NUM2>
__global__ void _ccv_nnc_tanh_squared_relu_forw_kernel(const size_t count, const NUM1* const a, NUM2* const b, const float soft_cap, const float inv_soft_cap)
{
	CUDA_1D_KERNEL_LOOP(i, count) {
		// Match the soft-capped tanh kernel's accuracy under --use_fast_math.
		const float x = (float)a[i] * inv_soft_cap;
		const float t = expf(-2 * fabsf(x));
		const NUM2 y = (NUM2)(soft_cap * copysignf((1 - t) / (1 + t), x));
		const float z = (float)y;
		b[i] = (NUM2)(z > 0 ? z * z : 0);
	}
}

template<typename NUM1, typename NUM2>
__global__ void _ccv_nnc_tanh_squared_relu_back_kernel(const size_t count, const NUM1* const g, const NUM2* const b, NUM2* const h, const float inv_soft_cap)
{
	CUDA_1D_KERNEL_LOOP(i, count) {
		const float z = sqrtf((float)b[i]);
		const float y = z * inv_soft_cap;
		h[i] = (NUM2)((g ? (float)g[i] : 1) * (2 * z) * (1 - y * y));
	}
}

template<typename NUM1, typename NUM2>
static void _ccv_nnc_tanh_squared_relu_launch(const size_t count, const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const b, ccv_nnc_tensor_t* const output, const float soft_cap, cudaStream_t stream)
{
	const float inv_soft_cap = 1.f / soft_cap;
	if (b)
		_ccv_nnc_tanh_squared_relu_back_kernel<<<CUDA_GET_BLOCKS(count), CUDA_NUM_THREADS, 0, stream>>>(count, a ? (const NUM1*)a->data.u8 : nullptr, (const NUM2*)b->data.u8, (NUM2*)output->data.u8, inv_soft_cap);
	else
		_ccv_nnc_tanh_squared_relu_forw_kernel<<<CUDA_GET_BLOCKS(count), CUDA_NUM_THREADS, 0, stream>>>(count, (const NUM1*)a->data.u8, (NUM2*)output->data.u8, soft_cap, inv_soft_cap);
}

static int _ccv_nnc_tanh_squared_relu_exec(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	const int backward = cmd.cmd == CCV_NNC_TANH_SQUARED_RELU_BACKWARD;
	assert(input_size == (backward ? 3 : 1));
	assert(output_size == 1);
	const ccv_nnc_tensor_t* const a = inputs[0]; // x for forward, optional gradient for backward.
	const ccv_nnc_tensor_t* const b = backward ? inputs[2] : 0;
	ccv_nnc_tensor_t* const output = outputs[0];
	if (backward ? !b : !a)
		return CCV_NNC_EXEC_INVALID;
	const size_t count = ccv_nnc_tensor_count(output->info);
	if (count == 0)
		return CCV_NNC_EXEC_SUCCESS;
	if (!CCV_IS_TENSOR_CONTIGUOUS(output) || (a && (!CCV_IS_TENSOR_CONTIGUOUS(a) || ccv_nnc_tensor_count(a->info) != count)) ||
		(b && (!CCV_IS_TENSOR_CONTIGUOUS(b) || ccv_nnc_tensor_count(b->info) != count || b->info.datatype != output->info.datatype)))
		return CCV_NNC_EXEC_INVALID;
	const float soft_cap = cmd.info.tanh_squared_relu.soft_cap > 0 ? cmd.info.tanh_squared_relu.soft_cap : 1;
	cudaStream_t stream = ccv_nnc_stream_context_get_stream(stream_context);
	const int datatype = a ? a->info.datatype : output->info.datatype;
	if (datatype == CCV_32F && output->info.datatype == CCV_32F)
		_ccv_nnc_tanh_squared_relu_launch<float, float>(count, a, b, output, soft_cap, stream);
	else if (datatype == CCV_32F && output->info.datatype == CCV_16F)
		_ccv_nnc_tanh_squared_relu_launch<float, __half>(count, a, b, output, soft_cap, stream);
	else if (datatype == CCV_16F && output->info.datatype == CCV_32F)
		_ccv_nnc_tanh_squared_relu_launch<__half, float>(count, a, b, output, soft_cap, stream);
	else if (datatype == CCV_16F && output->info.datatype == CCV_16F)
		_ccv_nnc_tanh_squared_relu_launch<__half, __half>(count, a, b, output, soft_cap, stream);
	else
		return CCV_NNC_EXEC_INVALID;
	CUDA_ENFORCE(cudaGetLastError());
	return CCV_NNC_EXEC_SUCCESS;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_TANH_SQUARED_RELU_FORWARD, CCV_NNC_BACKEND_GPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_tanh_squared_relu_exec;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_TANH_SQUARED_RELU_BACKWARD, CCV_NNC_BACKEND_GPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_tanh_squared_relu_exec;
}
