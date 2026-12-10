#include <ccv.h>
#include <ccv_internal.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
#include <nnc/mps/ccv_nnc_mps.h>
#import <objc/runtime.h>
#import <os/lock.h>

// Each NGRAM_HASH signals once its rows are visible to the CPU, so a FileBacked NGRAM_LOOKUP of them starts reading
// as soon as the hash runs rather than after the layers between. The lookup checks the rows again where it runs.
@interface MFANGramHashSignalState : NSObject {
@public
	id<MTLBuffer> generation_buffer;
	uint32_t generation;
	uint32_t committed_generation;
	off_t offset;
	size_t size; // 0 when the latest NGRAM_HASH into the buffer did not signal.
}
@end

@implementation MFANGramHashSignalState
- (void)dealloc
{
	[generation_buffer release];
	[super dealloc];
}
@end

static char ccv_nnc_ngram_hash_signal_key;
static os_unfair_lock ccv_nnc_ngram_hash_signal_lock = OS_UNFAIR_LOCK_INIT;

int ccv_nnc_mps_ngram_hash_signal(id<MTLBuffer> const rows_buffer, ccv_nnc_mps_ngram_hash_signal_t* const signal)
{
	if (!rows_buffer || !signal)
		return 0;
	os_unfair_lock_lock(&ccv_nnc_ngram_hash_signal_lock);
	MFANGramHashSignalState* const state = objc_getAssociatedObject(rows_buffer, &ccv_nnc_ngram_hash_signal_key);
	if (!state || state->size == 0)
	{
		os_unfair_lock_unlock(&ccv_nnc_ngram_hash_signal_lock);
		return 0;
	}
	signal->generation_buffer = state->generation_buffer;
	signal->generation = state->generation;
	signal->committed = state->committed_generation >= state->generation;
	signal->offset = state->offset;
	signal->size = state->size;
	os_unfair_lock_unlock(&ccv_nnc_ngram_hash_signal_lock);
	return 1;
}

void ccv_nnc_mps_ngram_hash_signal_committed(id<MTLBuffer> const rows_buffer, const uint32_t generation)
{
	os_unfair_lock_lock(&ccv_nnc_ngram_hash_signal_lock);
	MFANGramHashSignalState* const state = objc_getAssociatedObject(rows_buffer, &ccv_nnc_ngram_hash_signal_key);
	if (state && state->committed_generation < generation)
		state->committed_generation = generation;
	os_unfair_lock_unlock(&ccv_nnc_ngram_hash_signal_lock);
}

// Makes the rows visible to the CPU and advances the buffer's generation, in the hash's own command batch and
// without a commit: the first FileBacked NGRAM_LOOKUP to wait for it commits.
static void _ccv_nnc_ngram_hash_signal(mtl_command_batch_t* const command_batch, id<MTLBuffer> const rows_buffer, const off_t offset, const size_t size)
{
	if (!rows_buffer || size == 0)
		return;
	os_unfair_lock_lock(&ccv_nnc_ngram_hash_signal_lock);
	MFANGramHashSignalState* state = objc_getAssociatedObject(rows_buffer, &ccv_nnc_ngram_hash_signal_key);
	if (!state)
	{
		state = [[MFANGramHashSignalState new] autorelease];
		state->generation_buffer = [ccv_nnc_default_device() newBufferWithLength:sizeof(uint32_t) options:MTLResourceCPUCacheModeDefaultCache | MTLResourceStorageModeShared];
		if (!state->generation_buffer)
		{
			os_unfair_lock_unlock(&ccv_nnc_ngram_hash_signal_lock);
			return;
		}
		*(uint32_t*)state->generation_buffer.contents = 0;
		objc_setAssociatedObject(rows_buffer, &ccv_nnc_ngram_hash_signal_key, state, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
	}
	state->size = 0;
	// The signal moves the word from the last generation to this one, so a failed encode keeps the last.
	if (rows_buffer.storageMode == MTLStorageModeShared && size > 0 && state->generation < UINT32_MAX &&
		ccv_nnc_mps_encode_fast_fence_signal_in_command_batch(command_batch, state->generation_buffer, 0, state->generation, state->generation + 1, rows_buffer, offset, size))
	{
		state->generation += 1;
		state->offset = offset;
		state->size = size;
	}
	os_unfair_lock_unlock(&ccv_nnc_ngram_hash_signal_lock);
}

static int _ccv_nnc_ngram_hash_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (input_size < 5 || input_size > 6 || output_size < 1 || output_size > 2)
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_tensor_view_t* const context = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const tokens = (const ccv_nnc_tensor_view_t*)inputs[1];
	const ccv_nnc_tensor_view_t* const multipliers = (const ccv_nnc_tensor_view_t*)inputs[2];
	const ccv_nnc_tensor_view_t* const sizes = (const ccv_nnc_tensor_view_t*)inputs[3];
	const ccv_nnc_tensor_view_t* const offsets = (const ccv_nnc_tensor_view_t*)inputs[4];
	const ccv_nnc_tensor_view_t* const token_map = input_size > 5 ? (const ccv_nnc_tensor_view_t*)inputs[5] : 0;
	const ccv_nnc_tensor_view_t* const rows = (const ccv_nnc_tensor_view_t*)outputs[0];
	const ccv_nnc_tensor_view_t* const context_out = output_size > 1 ? (const ccv_nnc_tensor_view_t*)outputs[1] : 0;
	const int ngram = cmd.info.ngram_hash.ngram;
	const int heads_per_ngram = cmd.info.ngram_hash.heads_per_ngram;
	const int state_checkpoint_count = cmd.info.ngram_hash.state_checkpoint_count;
	if (ngram < 2 || heads_per_ngram < 1 || state_checkpoint_count < 0)
		return CCV_NNC_EXEC_INVALID;
	const int heads = (ngram - 1) * heads_per_ngram;
	const int T = ccv_nnc_tensor_count(tokens->info);
	const int multipliers_nd = ccv_nnc_tensor_nd(multipliers->info.dim);
	const int L = multipliers_nd >= 2 ? multipliers->info.dim[0] : 1;
	const int context_length = ngram - 1 + state_checkpoint_count;
	if (context->info.datatype != CCV_32S || tokens->info.datatype != CCV_32S || multipliers->info.datatype != CCV_64S ||
		sizes->info.datatype != CCV_32S || offsets->info.datatype != CCV_32S || rows->info.datatype != CCV_32S ||
		(token_map && token_map->info.datatype != CCV_32S) || (context_out && context_out->info.datatype != CCV_32S))
		return CCV_NNC_EXEC_INVALID;
	if (!CCV_IS_TENSOR_CONTIGUOUS(context) || !CCV_IS_TENSOR_CONTIGUOUS(tokens) || !CCV_IS_TENSOR_CONTIGUOUS(multipliers) ||
		!CCV_IS_TENSOR_CONTIGUOUS(sizes) || !CCV_IS_TENSOR_CONTIGUOUS(offsets) || !CCV_IS_TENSOR_CONTIGUOUS(rows) ||
		(token_map && !CCV_IS_TENSOR_CONTIGUOUS(token_map)) || (context_out && !CCV_IS_TENSOR_CONTIGUOUS(context_out)))
		return CCV_NNC_EXEC_INVALID;
	if (ccv_nnc_tensor_count(context->info) != ngram - 1 || L < 1 || ccv_nnc_tensor_count(multipliers->info) != (size_t)L * ngram ||
		ccv_nnc_tensor_count(sizes->info) != (size_t)L * heads || ccv_nnc_tensor_count(offsets->info) != (size_t)L * heads ||
		ccv_nnc_tensor_count(rows->info) != (size_t)L * T * heads || state_checkpoint_count > T ||
		(context_out && ccv_nnc_tensor_count(context_out->info) != context_length))
		return CCV_NNC_EXEC_INVALID;
	// The kernel loads int and ulong elements.
	if ((context->dataof & 3) || (tokens->dataof & 3) || (multipliers->dataof & 7) || (sizes->dataof & 3) ||
		(offsets->dataof & 3) || (rows->dataof & 3) || (token_map && (token_map->dataof & 3)) || (context_out && (context_out->dataof & 3)))
		return CCV_NNC_EXEC_INVALID;
	const int vocabulary = token_map ? (int)ccv_nnc_tensor_count(token_map->info) : 0;
	if (token_map && (vocabulary < 1 || cmd.info.ngram_hash.eos >= vocabulary))
		return CCV_NNC_EXEC_INVALID;
	// The next context is a separate buffer: the threads that write it race the ones that read the context.
	if (context_out)
	{
		const ccv_nnc_tensor_view_t* const sources[] = { context, tokens };
		const off_t lengths[] = { ngram - 1, T };
		const off_t begin = context_out->dataof;
		const off_t end = begin + (off_t)sizeof(int32_t) * context_length;
		int i;
		for (i = 0; i < 2; i++)
			if (mpgetbuffer((ccv_nnc_tensor_t*)sources[i]) == mpgetbuffer((ccv_nnc_tensor_t*)context_out) &&
				begin < sources[i]->dataof + (off_t)sizeof(int32_t) * lengths[i] && sources[i]->dataof < end)
				return CCV_NNC_EXEC_INVALID;
	}
	if ((size_t)L * T * heads == 0 && !context_out)
		return CCV_NNC_EXEC_SUCCESS;
	@autoreleasepool {
		ccv_nnc_mfa_context_t* const mfa_context = ccv_nnc_default_mfa_context();
		if (!ccv_nnc_mfa_context_supported(mfa_context) || (ccv_nnc_flags() & CCV_NNC_DISABLE_MFA))
			return CCV_NNC_EXEC_INVALID;
		const ccv_nnc_mfa_ngram_hash_params_t params = {
			.token_count = (uint32_t)T,
			.layers = (uint32_t)L,
			.ngram = (uint32_t)ngram,
			.heads_per_ngram = (uint32_t)heads_per_ngram,
			.eos = cmd.info.ngram_hash.eos,
			.state_checkpoint_count = (uint32_t)state_checkpoint_count,
			.vocabulary = (uint32_t)vocabulary,
			.has_context_out = context_out ? 1 : 0,
		};
		mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
		// Without tokens, the tokens and rows have no buffers; the kernel reads no token and writes no row, so the
		// context stands in for them.
		mtl_buffer_t* tensors[] = {
			mpgetbuffer(inputs[0]),
			T ? mpgetbuffer(inputs[1]) : mpgetbuffer(inputs[0]),
			mpgetbuffer(inputs[2]),
			mpgetbuffer(inputs[3]),
			mpgetbuffer(inputs[4]),
			T ? mpgetbuffer(outputs[0]) : mpgetbuffer(inputs[0]),
			token_map ? mpgetbuffer(inputs[5]) : 0,
			context_out ? mpgetbuffer(outputs[1]) : 0,
		};
		size_t tensor_offsets[] = {
			context->dataof,
			T ? tokens->dataof : context->dataof,
			multipliers->dataof,
			sizes->dataof,
			offsets->dataof,
			T ? rows->dataof : context->dataof,
			token_map ? token_map->dataof : 0,
			context_out ? context_out->dataof : 0,
		};
		ccv_nnc_mfa_encode_ngram_hash(mfa_context, params, command_batch, tensors, tensor_offsets);
		if (T)
			_ccv_nnc_ngram_hash_signal(command_batch, mpgetbuffer(outputs[0]), rows->dataof, sizeof(int32_t) * L * T * heads);
		ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
	}
	return CCV_NNC_EXEC_SUCCESS;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_MPS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32S | CCV_64S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_ngram_hash_forw;
}
