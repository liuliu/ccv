#include <ccv.h>
#include <ccv_internal.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
#include <nnc/mps/ccv_nnc_mps.h>
#include "3rdparty/khash/khash.h"
#include "../ccv_nnc_ngram_lookup_internal.h"
#import <objc/runtime.h>
#import <errno.h>
#import <fcntl.h>
#import <limits.h>
#import <pthread.h>
#import <stdio.h>
#import <sys/stat.h>
#import <time.h>
#import <unistd.h>

KHASH_MAP_INIT_INT(ccv_nnc_ngram_lookup_rows, uint32_t)

enum {
	CCV_NNC_NGRAM_LOOKUP_DEFAULT_CACHE_ROWS = 32768,
	// A decode step or a verify misses a few rows, so advise every read before the first blocking one: the batch
	// waits about one device latency rather than one per row. A prefill chunk misses thousands, where one
	// advisory per row costs more than it saves.
	CCV_NNC_NGRAM_LOOKUP_ADVISED_ROWS = 32,
	CCV_NNC_NGRAM_LOOKUP_READERS = 32,
	CCV_NNC_NGRAM_LOOKUP_SCRATCH_ROWS = 512,
	CCV_NNC_NGRAM_LOOKUP_DECODE_VALUES = 32768,
};

// The lookup copies its row IDs to the front of its own output. Once the GPU signals, the table's
// serial worker saves the IDs, reads and decodes the rows over them, and releases the GPU wait.
@interface MFANGramLookupState : NSObject {
@public
	off_t region_offset;
	size_t region_size;
	uint32_t total_rows;
	uint32_t row_bytes;
	uint32_t cache_rows;
	int fd;
	dispatch_queue_t io_queue;
	// Encoding, under encode_lock, so calls take their generations in the order their workers run.
	pthread_mutex_t encode_lock;
	uint32_t generation;
	id<MTLBuffer> ids_ready;
	id<MTLBuffer> rows_ready;
	// The worker only.
	int32_t* scratch; // Only small lookups keep their workspace between calls.
	uint8_t* cache;
	int32_t* cache_slot_rows; // -1 for an empty slot.
	uint32_t cache_next; // Slots are replaced first in, first out.
	khash_t(ccv_nnc_ngram_lookup_rows)* cache_index;
	khash_t(ccv_nnc_ngram_lookup_rows)* batch_index;
	int reported;
}
@end

@implementation MFANGramLookupState
- (void)dealloc
{
	if (fd >= 0)
		close(fd);
	if (io_queue)
		dispatch_release(io_queue);
	pthread_mutex_destroy(&encode_lock);
	[ids_ready release];
	[rows_ready release];
	ccfree(scratch);
	ccfree(cache);
	ccfree(cache_slot_rows);
	if (cache_index)
		kh_destroy(ccv_nnc_ngram_lookup_rows, cache_index);
	if (batch_index)
		kh_destroy(ccv_nnc_ngram_lookup_rows, batch_index);
	[super dealloc];
}
@end

static char ccv_nnc_ngram_lookup_states_key;
static pthread_mutex_t ccv_nnc_ngram_lookup_states_lock = PTHREAD_MUTEX_INITIALIZER;

// Layer 1 and layer 14 can be views of one file at different offsets, so a file keeps a state for each region.
static MFANGramLookupState* _ccv_nnc_ngram_lookup_find_state(NSMutableArray* const states, const ccv_nnc_mps_file_backed_region_t region, const uint32_t total_rows, const uint32_t row_bytes, const uint32_t cache_rows)
{
	for (MFANGramLookupState* state in states)
		if (state->region_offset == region.offset && state->region_size == region.size && state->total_rows == total_rows &&
			state->row_bytes == row_bytes && state->cache_rows == cache_rows)
			return state;
	return nil;
}

static MFANGramLookupState* _ccv_nnc_ngram_lookup_new_state(const ccv_nnc_mps_file_backed_region_t region, const uint32_t total_rows, const uint32_t row_bytes, const uint32_t cache_rows)
{
	const int fd = open(region.path.fileSystemRepresentation, O_RDONLY);
	if (fd < 0)
		return nil;
	struct stat status;
	if (fstat(fd, &status) != 0 || status.st_size < 0 || (uint64_t)region.offset > (uint64_t)status.st_size ||
		(uint64_t)total_rows * row_bytes > (uint64_t)status.st_size - (uint64_t)region.offset)
	{
		close(fd);
		return nil;
	}
	MFANGramLookupState* const state = [[MFANGramLookupState new] autorelease];
	pthread_mutex_init(&state->encode_lock, 0);
	state->fd = fd;
	state->region_offset = region.offset;
	state->region_size = region.size;
	state->total_rows = total_rows;
	state->row_bytes = row_bytes;
	state->cache_rows = cache_rows;
	dispatch_queue_attr_t const attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
	state->io_queue = dispatch_queue_create("ccv.nnc.ngram-lookup", attr);
	id<MTLDevice> const device = ccv_nnc_default_device();
	// Metal tracks dependencies per buffer. Order GPU updates to ids_ready with each other
	// without making an independent capture depend on a wait for rows_ready.
	state->ids_ready = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
	state->rows_ready = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
	state->cache = (uint8_t*)ccmalloc((size_t)cache_rows * row_bytes);
	state->cache_slot_rows = (int32_t*)ccmalloc(sizeof(int32_t) * cache_rows);
	state->cache_index = kh_init(ccv_nnc_ngram_lookup_rows);
	state->batch_index = kh_init(ccv_nnc_ngram_lookup_rows);
	if (!state->io_queue || !state->ids_ready || !state->rows_ready || !state->cache || !state->cache_slot_rows || !state->cache_index || !state->batch_index)
		return nil;
	*(uint32_t*)state->ids_ready.contents = 0;
	*(uint32_t*)state->rows_ready.contents = 0;
	memset(state->cache_slot_rows, 0xff, sizeof(int32_t) * cache_rows);
	return state;
}

static MFANGramLookupState* _ccv_nnc_ngram_lookup_state(const ccv_nnc_tensor_t* const table, const ccv_nnc_mps_file_backed_region_t region, const uint32_t total_rows, const uint32_t row_bytes, const uint32_t cache_rows)
{
	id const object = (id)table->data.u8;
	pthread_mutex_lock(&ccv_nnc_ngram_lookup_states_lock);
	NSMutableArray* states = objc_getAssociatedObject(object, &ccv_nnc_ngram_lookup_states_key);
	MFANGramLookupState* state = _ccv_nnc_ngram_lookup_find_state(states, region, total_rows, row_bytes, cache_rows);
	if (!state)
	{
		state = _ccv_nnc_ngram_lookup_new_state(region, total_rows, row_bytes, cache_rows);
		if (state && !states)
		{
			states = [NSMutableArray array];
			objc_setAssociatedObject(object, &ccv_nnc_ngram_lookup_states_key, states, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
		}
		if (state)
			[states addObject:state];
	}
	// The caller keeps the state even if the file object goes first.
	[[state retain] autorelease];
	pthread_mutex_unlock(&ccv_nnc_ngram_lookup_states_lock);
	return state;
}

static int _ccv_nnc_ngram_lookup_pread(const int fd, const off_t offset, uint8_t* const destination, const size_t size)
{
	size_t completed = 0;
	while (completed < size)
	{
		// macOS rejects requests above INT_MAX instead of returning a partial read.
		const size_t read_size = ccv_min(size - completed, (size_t)INT_MAX);
		const ssize_t result = pread(fd, destination + completed, read_size, offset + (off_t)completed);
		if (result > 0)
			completed += (size_t)result;
		else if (result < 0 && errno == EINTR)
			continue;
		else
			return 0;
	}
	return 1;
}

// GPU work queued ahead of a signal can take milliseconds, or a whole prefill chunk: spin briefly for a decode
// step's latency, then poll without holding a core. A signal that never comes (its command buffer failed or was
// never committed) stops waiting after a minute, longer than the GPU's own waits.
static int _ccv_nnc_ngram_lookup_wait(const uint32_t* const word, const uint32_t value)
{
	const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	uint64_t spin;
	for (spin = 0; __atomic_load_n(word, __ATOMIC_ACQUIRE) < value; spin++)
	{
		if ((spin & 1023) != 1023)
			continue;
		const uint64_t elapsed = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
		if (elapsed > 60000000000ull)
			return 0;
		if (elapsed > 2000000)
			usleep(20);
	}
	return 1;
}

// Save the IDs before overwriting the output. Keep a single allocation for decode steps and
// release the larger prefill workspace as soon as all readers and decoders finish.
static void _ccv_nnc_ngram_lookup_load(MFANGramLookupState* const state, uint8_t* const destination, const uint32_t row_count, const int head_dim, const int datatype, const size_t stride)
{
	const size_t row_bytes = state->row_bytes;
	const size_t scratch_bytes = sizeof(int32_t) + 2 * sizeof(uint32_t) + sizeof(uint8_t) + row_bytes;
	if (row_count <= CCV_NNC_NGRAM_LOOKUP_SCRATCH_ROWS && !state->scratch)
		state->scratch = (int32_t*)ccmalloc(scratch_bytes * CCV_NNC_NGRAM_LOOKUP_SCRATCH_ROWS);
	int32_t* const rows = row_count <= CCV_NNC_NGRAM_LOOKUP_SCRATCH_ROWS ? state->scratch : (int32_t*)ccmalloc(scratch_bytes * row_count);
	if (!rows)
	{
		memset(destination, 0, stride * row_count);
		return;
	}
	memcpy(rows, destination, sizeof(int32_t) * row_count);
	uint32_t* const sources = (uint32_t*)(rows + row_count); // First occurrence or UINT32_MAX for an invalid ID.
	uint32_t* const misses = sources + row_count;
	uint8_t* const failed = (uint8_t*)(misses + row_count);
	uint8_t* const staging = failed + row_count;
	kh_clear(ccv_nnc_ngram_lookup_rows, state->batch_index);
	uint32_t miss_count = 0;
	uint32_t i;
	for (i = 0; i < row_count; i++)
	{
		const int32_t row = rows[i];
		if (row < 0 || (uint32_t)row >= state->total_rows)
		{
			sources[i] = UINT32_MAX;
			memset(staging + row_bytes * i, 0, row_bytes);
			continue;
		}
		int ret;
		const khiter_t k = kh_put(ccv_nnc_ngram_lookup_rows, state->batch_index, row, &ret);
		if (ret == 0)
		{
			sources[i] = kh_val(state->batch_index, k);
			continue;
		}
		// Without memory to note the row (ret < 0), a repeat of it reads it again.
		if (ret > 0)
			kh_val(state->batch_index, k) = i;
		sources[i] = i;
		const khiter_t cached = kh_get(ccv_nnc_ngram_lookup_rows, state->cache_index, row);
		if (cached != kh_end(state->cache_index))
			memcpy(staging + row_bytes * i, state->cache + row_bytes * kh_val(state->cache_index, cached), row_bytes);
		else
			misses[miss_count++] = i;
	}
	if (miss_count > 1 && miss_count <= CCV_NNC_NGRAM_LOOKUP_ADVISED_ROWS)
		for (i = 0; i < miss_count; i++)
		{
			struct radvisory advisory = {
				.ra_offset = state->region_offset + (off_t)rows[misses[i]] * (off_t)row_bytes,
				.ra_count = (int)row_bytes,
			};
			(void)fcntl(state->fd, F_RDADVISE, &advisory);
		}
	const int fd = state->fd;
	const off_t region_offset = state->region_offset;
	void (^read_misses)(size_t) = ^(size_t reader) {
		const uint32_t readers = ccv_min(miss_count, (uint32_t)CCV_NNC_NGRAM_LOOKUP_READERS);
		uint32_t j;
		for (j = (uint32_t)reader; j < miss_count; j += readers)
		{
			uint8_t* const packed = staging + row_bytes * misses[j];
			failed[j] = !_ccv_nnc_ngram_lookup_pread(fd, region_offset + (off_t)rows[misses[j]] * (off_t)row_bytes, packed, row_bytes);
			if (failed[j])
				memset(packed, 0, row_bytes);
		}
	};
	if (miss_count == 1)
		read_misses(0);
	else if (miss_count > 1)
		dispatch_apply(ccv_min(miss_count, (uint32_t)CCV_NNC_NGRAM_LOOKUP_READERS), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), read_misses);
	for (i = 0; i < row_count; i++)
		if (sources[i] != UINT32_MAX && sources[i] != i)
			memcpy(staging + row_bytes * i, staging + row_bytes * sources[i], row_bytes);
	int failures = 0;
	for (i = miss_count > state->cache_rows ? miss_count - state->cache_rows : 0; i < miss_count; i++)
	{
		if (failed[i])
		{
			++failures;
			continue;
		}
		const int32_t row = rows[misses[i]];
		const uint32_t slot = state->cache_next;
		state->cache_next = slot + 1 < state->cache_rows ? slot + 1 : 0;
		if (state->cache_slot_rows[slot] >= 0)
		{
			// A row read twice in one call has two slots; only the one its entry names drops the entry.
			const khiter_t evicted = kh_get(ccv_nnc_ngram_lookup_rows, state->cache_index, state->cache_slot_rows[slot]);
			if (evicted != kh_end(state->cache_index) && kh_val(state->cache_index, evicted) == slot)
				kh_del(ccv_nnc_ngram_lookup_rows, state->cache_index, evicted);
		}
		int ret;
		const khiter_t k = kh_put(ccv_nnc_ngram_lookup_rows, state->cache_index, row, &ret);
		if (ret < 0)
		{
			state->cache_slot_rows[slot] = -1;
			continue;
		}
		state->cache_slot_rows[slot] = row;
		kh_val(state->cache_index, k) = slot;
		memcpy(state->cache + row_bytes * slot, staging + row_bytes * misses[i], row_bytes);
	}
	if (failures && !state->reported)
	{
		state->reported = 1;
		fprintf(stderr, "ccv_nnc_ngram_lookup: cannot read %d rows of the table; they decode to zeros\n", failures);
	}
	// Decode contiguous ranges of rows. Small lookups stay on the worker.
	const size_t rows_per_chunk = ccv_max(1, CCV_NNC_NGRAM_LOOKUP_DECODE_VALUES / head_dim);
	void (^decode)(size_t) = ^(size_t chunk) {
		const size_t end = ccv_min((chunk + 1) * rows_per_chunk, row_count);
		size_t j;
		for (j = chunk * rows_per_chunk; j < end; j++)
			_ccv_nnc_ngram_lookup_decode(staging + j * row_bytes, head_dim, datatype, destination + j * stride);
	};
	if (row_count <= rows_per_chunk)
		decode(0);
	else
		dispatch_apply((row_count + rows_per_chunk - 1) / rows_per_chunk, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), decode);
	if (rows != state->scratch)
		ccfree(rows);
}

static int _ccv_nnc_ngram_lookup_mtl_data_type(const int datatype)
{
	switch (datatype)
	{
		case CCV_32F:
			return MTLDataTypeFloat;
		case CCV_16F:
			return MTLDataTypeHalf;
		case CCV_16BF:
			return MTLDataTypeBFloat;
	}
	return 0;
}

static int _ccv_nnc_ngram_lookup_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (input_size != 2 || output_size != 1)
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_tensor_view_t* const table = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const rows = (const ccv_nnc_tensor_view_t*)inputs[1];
	const ccv_nnc_tensor_view_t* const embeddings = (const ccv_nnc_tensor_view_t*)outputs[0];
	const int head_dim = cmd.info.ngram_lookup.head_dim;
	const int cache_rows = cmd.info.ngram_lookup.cache_rows ? cmd.info.ngram_lookup.cache_rows : CCV_NNC_NGRAM_LOOKUP_DEFAULT_CACHE_ROWS;
	if (head_dim < 32 || (head_dim % 32) != 0 || cache_rows < 0)
		return CCV_NNC_EXEC_INVALID;
	const int data_type = _ccv_nnc_ngram_lookup_mtl_data_type(embeddings->info.datatype);
	if (table->info.datatype != CCV_8U || rows->info.datatype != CCV_32S || !data_type)
		return CCV_NNC_EXEC_INVALID;
	if (!CCV_IS_TENSOR_CONTIGUOUS(table) || !CCV_IS_TENSOR_CONTIGUOUS(rows) || !CCV_IS_TENSOR_CONTIGUOUS(embeddings))
		return CCV_NNC_EXEC_INVALID;
	const uint32_t row_bytes = head_dim + head_dim / 32;
	const int table_nd = ccv_nnc_tensor_nd(table->info.dim);
	const size_t row_count = ccv_nnc_tensor_count(rows->info);
	const size_t total_rows = ccv_nnc_tensor_count(table->info) / row_bytes;
	if (table_nd < 1 || table->info.dim[table_nd - 1] != (int)row_bytes || total_rows > UINT32_MAX ||
		row_count > UINT32_MAX / head_dim || ccv_nnc_tensor_count(embeddings->info) != row_count * head_dim)
		return CCV_NNC_EXEC_INVALID;
	// The kernel loads a row's values a word at a time and stores 4 outputs at once.
	const size_t output_alignment = 4 * CCV_GET_DATA_TYPE_SIZE(embeddings->info.datatype);
	if ((rows->dataof % sizeof(int32_t)) != 0 || (embeddings->dataof % output_alignment) != 0)
		return CCV_NNC_EXEC_INVALID;
	if (row_count == 0)
		return CCV_NNC_EXEC_SUCCESS;
	@autoreleasepool {
		ccv_nnc_mfa_context_t* const mfa_context = ccv_nnc_default_mfa_context();
		if (!ccv_nnc_mfa_context_supported(mfa_context) || (ccv_nnc_flags() & CCV_NNC_DISABLE_MFA))
			return CCV_NNC_EXEC_INVALID;
		ccv_nnc_mps_file_backed_region_t region;
		if (!ccv_nnc_mps_file_backed_region((const ccv_nnc_tensor_t*)table, &region))
		{
			if ((table->dataof % sizeof(uint32_t)) != 0)
				return CCV_NNC_EXEC_INVALID;
			const ccv_nnc_mfa_ngram_lookup_params_t params = {
				.row_count = (uint32_t)row_count,
				.head_dim = (uint32_t)head_dim,
				.total_rows = (uint32_t)total_rows,
				.data_type = (uint64_t)data_type,
			};
			mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
			mtl_buffer_t* tensors[] = {
				mpgetbuffer(inputs[0]),
				mpgetbuffer(inputs[1]),
				mpgetbuffer(outputs[0]),
			};
			size_t tensor_offsets[] = {
				table->dataof,
				rows->dataof,
				embeddings->dataof,
			};
			ccv_nnc_mfa_encode_ngram_lookup(mfa_context, params, command_batch, tensors, tensor_offsets);
			ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
			return CCV_NNC_EXEC_SUCCESS;
		}
		if ((uint64_t)total_rows * row_bytes > region.size)
			return CCV_NNC_EXEC_INVALID;
		MFANGramLookupState* const state = _ccv_nnc_ngram_lookup_state((const ccv_nnc_tensor_t*)table, region, (uint32_t)total_rows, row_bytes, (uint32_t)cache_rows);
		if (!state)
			return CCV_NNC_EXEC_INVALID;
		id<MTLBuffer> const output = mpgetbuffer(outputs[0]);
		const int datatype = embeddings->info.datatype;
		const size_t stride = (size_t)head_dim * CCV_GET_DATA_TYPE_SIZE(datatype);
		const size_t output_size_bytes = row_count * stride;
		if (!output || (size_t)embeddings->dataof > output.length || output_size_bytes > output.length - embeddings->dataof)
			return CCV_NNC_EXEC_INVALID;
		// On Intel the output can be private. Only then use a shared buffer and copy the result after the wait.
		id<MTLBuffer> const shared = output.storageMode == MTLStorageModeShared ? output :
			[[ccv_nnc_default_device() newBufferWithLength:output_size_bytes options:MTLResourceStorageModeShared] autorelease];
		if (!shared)
			return CCV_NNC_EXEC_INVALID;
		const size_t offset = shared == output ? embeddings->dataof : 0;
		// An iPad's GPU restarts once a kernel has waited about half a second, less than a slow read of the file
		// takes. With the fast fence disabled, the caller waits for the IDs on the CPU and writes the rows before
		// it encodes their consumers, so no kernel waits on the file.
		if (ccv_nnc_flags() & CCV_NNC_DISABLE_MFA_NGRAM_LOOKUP_FAST_FENCE)
		{
			mtl_command_batch_t* const capture = ccv_nnc_stream_context_start_command_batch(stream_context);
			mtl_buffer_t* tensors[] = { mpgetbuffer(inputs[1]), shared };
			size_t offsets[] = { rows->dataof, offset };
			ccv_nnc_mfa_encode_ngram_lookup_copy(mfa_context, (uint32_t)row_count, capture, tensors, offsets);
			id<MTLCommandBuffer> const command_buffer = [(id<MTLCommandBuffer>)capture->command_buffer retain];
			ccv_nnc_stream_context_commit_command_batch(stream_context, capture);
			[command_buffer waitUntilCompleted];
			const int captured = command_buffer.status == MTLCommandBufferStatusCompleted;
			[command_buffer release];
			uint8_t* const destination = (uint8_t*)shared.contents + offset;
			if (captured)
			{
				// The cache stays the worker's, so the read takes its turn on the queue.
				dispatch_sync(state->io_queue, ^{
					_ccv_nnc_ngram_lookup_load(state, destination, (uint32_t)row_count, head_dim, datatype, stride);
				});
			} else {
				// The command buffer failed, as after a GPU restart, and the output holds no IDs to read.
				memset(destination, 0, output_size_bytes);
				fprintf(stderr, "ccv_nnc_ngram_lookup: the GPU did not capture the row IDs; the rows decode to zeros\n");
			}
			if (shared != output)
			{
				mtl_command_batch_t* const batch = ccv_nnc_stream_context_start_command_batch(stream_context);
				mtl_buffer_t* copies[] = { shared, output };
				size_t copy_offsets[] = { 0, embeddings->dataof };
				ccv_nnc_mfa_encode_ngram_lookup_copy(mfa_context, (uint32_t)(output_size_bytes / sizeof(uint32_t)), batch, copies, copy_offsets);
				ccv_nnc_stream_context_finish_command_batch(stream_context, batch);
			}
			return CCV_NNC_EXEC_SUCCESS;
		}
		// The fast fence indexes the entire ID range in 32-bit words. Check the range and prepare
		// the signal and wait pipelines before writing any IDs.
		if (offset / sizeof(uint32_t) + row_count - 1 > UINT32_MAX || !ccv_nnc_mfa_prepare_fast_fence(mfa_context))
			return CCV_NNC_EXEC_INVALID;
		const size_t ids_size = row_count * sizeof(int32_t);
		// Every capture is committed to the same MPS queue under encode_lock. The GPU advances ids_ready
		// in that order and the serial queue publishes rows_ready in the same order, even across streams.
		pthread_mutex_lock(&state->encode_lock);
		if (state->generation == UINT32_MAX)
		{
			pthread_mutex_unlock(&state->encode_lock);
			return CCV_NNC_EXEC_INVALID;
		}
		const uint32_t generation = state->generation + 1;
		mtl_command_batch_t* const capture = ccv_nnc_stream_context_start_command_batch(stream_context);
		mtl_buffer_t* tensors[] = { mpgetbuffer(inputs[1]), shared };
		size_t offsets[] = { rows->dataof, offset };
		ccv_nnc_mfa_encode_ngram_lookup_copy(mfa_context, (uint32_t)row_count, capture, tensors, offsets);
		const int signaled = ccv_nnc_mps_encode_fast_fence_signal_in_command_batch(capture, state->ids_ready, 0, state->generation, generation, shared, offset, ids_size);
		// Submit the IDs now so the worker can read while the caller encodes the layers ahead.
		ccv_nnc_stream_context_commit_command_batch(stream_context, capture);
		if (!signaled)
		{
			pthread_mutex_unlock(&state->encode_lock);
			return CCV_NNC_EXEC_INVALID;
		}
		state->generation = generation;
		dispatch_block_t load = ^{
			@autoreleasepool {
				if (_ccv_nnc_ngram_lookup_wait((const uint32_t*)state->ids_ready.contents, generation))
					_ccv_nnc_ngram_lookup_load(state, (uint8_t*)shared.contents + offset, (uint32_t)row_count, head_dim, datatype, stride);
				else
					fprintf(stderr, "ccv_nnc_ngram_lookup: the GPU did not reach the lookup in a minute\n");
				// Always publish, including on a failed read.
				__atomic_store_n((uint32_t*)state->rows_ready.contents, generation, __ATOMIC_RELEASE);
			}
		};
		// With no stream and no copy back, the only consumer waiting here is the calling thread.
		// Enqueue under the lock in generation order, then wait for just this call outside the lock.
		if (!stream_context && shared == output)
		{
			dispatch_block_t const work = dispatch_block_create(0, load);
			dispatch_async(state->io_queue, work);
			pthread_mutex_unlock(&state->encode_lock);
			dispatch_block_wait(work, DISPATCH_TIME_FOREVER);
			Block_release(work);
			return CCV_NNC_EXEC_SUCCESS;
		}
		dispatch_async(state->io_queue, load);
		pthread_mutex_unlock(&state->encode_lock);
		// Leave the GPU wait for the next commit.
		mtl_command_batch_t* const batch = ccv_nnc_stream_context_start_command_batch(stream_context);
		// Track the CPU write with the wait even if the next consumer is in another encoder.
		if (shared == output)
			[(id<MTLComputeCommandEncoder>)batch->command_encoder useResource:output usage:MTLResourceUsageWrite];
		const int wait_encoded = ccv_nnc_mps_encode_fast_fence_wait_in_command_batch(batch, state->rows_ready, 0, generation);
		if (wait_encoded && shared != output)
		{
			mtl_buffer_t* copies[] = { shared, output };
			size_t copy_offsets[] = { 0, embeddings->dataof };
			ccv_nnc_mfa_encode_ngram_lookup_copy(mfa_context, (uint32_t)(output_size_bytes / sizeof(uint32_t)), batch, copies, copy_offsets);
		}
		ccv_nnc_stream_context_finish_command_batch(stream_context, batch);
		return wait_encoded ? CCV_NNC_EXEC_SUCCESS : CCV_NNC_EXEC_INVALID;
	}
}

REGISTER_COMMAND_BACKEND(CCV_NNC_NGRAM_LOOKUP_FORWARD, CCV_NNC_BACKEND_MPS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_8U | CCV_32S | CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_ngram_lookup_forw;
}
