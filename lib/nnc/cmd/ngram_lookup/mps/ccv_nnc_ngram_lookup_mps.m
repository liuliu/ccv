#include <ccv.h>
#include <ccv_internal.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
#include <nnc/mps/ccv_nnc_mps.h>
#include "3rdparty/khash/khash.h"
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
	// Decode and verify steps fit the persistent staging buffer; longer chunks stage into a buffer of their own.
	CCV_NNC_NGRAM_LOOKUP_STAGING_ROWS = 512,
	// A decode step or a verify misses a few rows, so advise every read before the first blocking one: the batch
	// waits about one device latency rather than one per row. A prefill chunk misses thousands, where one
	// advisory per row costs more than it saves.
	CCV_NNC_NGRAM_LOOKUP_ADVISED_ROWS = 32,
	CCV_NNC_NGRAM_LOOKUP_READERS = 32,
};

// A table read from its file through the CPU. Each call stages its row IDs and their rows' raw bytes in order, from
// a cache of the rows read before or from the file, on the table's serial queue, and the GPU decodes them. When the
// latest NGRAM_HASH into the rows' buffer wrote them, the worker reads them as soon as the hash signals, so the reads
// overlap the layers between. GPU work since may have written the rows again, so where the lookup runs the GPU
// compares the rows with the staged IDs: it decodes straight away when they match, and otherwise it writes the rows
// it read into the staging buffer and the worker stages those. The GPU orders work only by the buffers it shares, so
// the CPU's reads and writes are ordered explicitly: each decode signals once it has read the staging buffer, and the
// next worker waits for that before writing it; the check binds the rows, so the next GPU write to them waits until
// the lookup, after the worker's early read.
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
	uint32_t consumed_generation;
	id<MTLBuffer> staging; // The staged row IDs, the IDs the check read, then the rows, for CCV_NNC_NGRAM_LOOKUP_STAGING_ROWS.
	id<MTLBuffer> words; // CCV_NNC_MFA_NGRAM_LOOKUP_WORDS of them.
	// The worker only.
	uint8_t* cache;
	int32_t* cache_slot_rows; // -1 for an empty slot.
	uint32_t cache_next; // Slots are replaced first in, first out.
	khash_t(ccv_nnc_ngram_lookup_rows)* cache_index;
	khash_t(ccv_nnc_ngram_lookup_rows)* batch_index;
	uint32_t* sources; // The first index with each index's row, or UINT32_MAX for a row outside the table.
	uint32_t* misses;
	uint8_t* failed;
	size_t scratch_capacity;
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
	[staging release];
	[words release];
	ccfree(cache);
	ccfree(cache_slot_rows);
	if (cache_index)
		kh_destroy(ccv_nnc_ngram_lookup_rows, cache_index);
	if (batch_index)
		kh_destroy(ccv_nnc_ngram_lookup_rows, batch_index);
	ccfree(sources);
	ccfree(misses);
	ccfree(failed);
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
	state->staging = [device newBufferWithLength:(size_t)CCV_NNC_NGRAM_LOOKUP_STAGING_ROWS * (2 * sizeof(int32_t) + row_bytes) options:MTLResourceCPUCacheModeDefaultCache | MTLResourceStorageModeShared];
	state->words = [device newBufferWithLength:sizeof(uint32_t) * CCV_NNC_MFA_NGRAM_LOOKUP_WORDS options:MTLResourceCPUCacheModeDefaultCache | MTLResourceStorageModeShared];
	state->cache = (uint8_t*)ccmalloc((size_t)cache_rows * row_bytes);
	state->cache_slot_rows = (int32_t*)ccmalloc(sizeof(int32_t) * cache_rows);
	state->cache_index = kh_init(ccv_nnc_ngram_lookup_rows);
	state->batch_index = kh_init(ccv_nnc_ngram_lookup_rows);
	if (!state->io_queue || !state->staging || !state->words || !state->cache || !state->cache_slot_rows || !state->cache_index || !state->batch_index)
		return nil;
	memset(state->words.contents, 0, sizeof(uint32_t) * CCV_NNC_MFA_NGRAM_LOOKUP_WORDS);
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

static void _ccv_nnc_ngram_lookup_publish(uint32_t* const word, const uint32_t generation)
{
	uint32_t current = __atomic_load_n(word, __ATOMIC_ACQUIRE);
	while (current < generation && !__atomic_compare_exchange_n(word, &current, generation, 1, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {}
}

static int _ccv_nnc_ngram_lookup_reserve(MFANGramLookupState* const state, const size_t count)
{
	if (count <= state->scratch_capacity)
		return 1;
	uint32_t* const sources = (uint32_t*)ccrealloc(state->sources, sizeof(uint32_t) * count);
	if (sources)
		state->sources = sources;
	uint32_t* const misses = (uint32_t*)ccrealloc(state->misses, sizeof(uint32_t) * count);
	if (misses)
		state->misses = misses;
	uint8_t* const failed = (uint8_t*)ccrealloc(state->failed, count);
	if (failed)
		state->failed = failed;
	if (!sources || !misses || !failed)
		return 0;
	state->scratch_capacity = count;
	return 1;
}

// Stages each row's raw bytes at its index: hits from the cache, misses from the file, a row repeated from its
// first index, and zeros for a row outside the table or one that fails to read. The misses then replace the
// oldest cached rows; a call that misses more than the cache holds keeps its last.
static void _ccv_nnc_ngram_lookup_load(MFANGramLookupState* const state, const int32_t* const rows, const uint32_t row_count, uint8_t* const staging)
{
	const size_t row_bytes = state->row_bytes;
	if (!_ccv_nnc_ngram_lookup_reserve(state, row_count))
	{
		memset(staging, 0, row_bytes * row_count);
		return;
	}
	kh_clear(ccv_nnc_ngram_lookup_rows, state->batch_index);
	uint32_t* const sources = state->sources;
	uint32_t* const misses = state->misses;
	uint8_t* const failed = state->failed;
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
			uint8_t* const destination = staging + row_bytes * misses[j];
			failed[j] = !_ccv_nnc_ngram_lookup_pread(fd, region_offset + (off_t)rows[misses[j]] * (off_t)row_bytes, destination, row_bytes);
			if (failed[j])
				memset(destination, 0, row_bytes);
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
		ccv_nnc_tensor_count(embeddings->info) != row_count * head_dim || row_count * head_dim > UINT32_MAX)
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
				.staged = 0,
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
		// The waits and signals below cannot fail to encode once their pipelines exist.
		if ((uint64_t)total_rows * row_bytes > region.size || !ccv_nnc_mfa_prepare_fast_fence(mfa_context))
			return CCV_NNC_EXEC_INVALID;
		MFANGramLookupState* const state = _ccv_nnc_ngram_lookup_state((const ccv_nnc_tensor_t*)table, region, (uint32_t)total_rows, row_bytes, (uint32_t)cache_rows);
		if (!state)
			return CCV_NNC_EXEC_INVALID;
		id<MTLBuffer> const rows_buffer = mpgetbuffer(inputs[1]);
		const off_t rows_offset = rows->dataof;
		const size_t rows_size = sizeof(int32_t) * row_count;
		// The staged row IDs, the IDs the check read, then the rows. The block and the command buffer that decodes
		// them each retain a chunk's own staging buffer.
		id<MTLBuffer> const staging = row_count <= CCV_NNC_NGRAM_LOOKUP_STAGING_ROWS ? [[state->staging retain] autorelease] :
			[[ccv_nnc_default_device() newBufferWithLength:(2 * sizeof(int32_t) + row_bytes) * row_count options:MTLResourceCPUCacheModeDefaultCache | MTLResourceStorageModeShared] autorelease];
		if (!staging)
			return CCV_NNC_EXEC_INVALID;
		pthread_mutex_lock(&state->encode_lock);
		if (state->generation == UINT32_MAX || state->consumed_generation == UINT32_MAX)
		{
			pthread_mutex_unlock(&state->encode_lock);
			return CCV_NNC_EXEC_INVALID;
		}
		// When the latest NGRAM_HASH into the buffer covers these rows, read them through the CPU as soon as it runs.
		ccv_nnc_mps_ngram_hash_signal_t signal = {};
		const int early = rows_buffer.storageMode == MTLStorageModeShared && ccv_nnc_mps_ngram_hash_signal(rows_buffer, &signal) && rows_offset >= signal.offset &&
			(size_t)(rows_offset - signal.offset) <= signal.size && rows_size <= signal.size - (size_t)(rows_offset - signal.offset);
		// Submit the hash so the GPU runs it, and the read starts, while this thread encodes the layers ahead.
		if (early && !signal.committed)
		{
			ccv_nnc_stream_context_commit(stream_context);
			ccv_nnc_mps_ngram_hash_signal_committed(rows_buffer, signal.generation);
		}
		const uint32_t generation = state->generation + 1;
		const uint32_t consumed = state->consumed_generation;
		mtl_command_batch_t* const command_batch = ccv_nnc_stream_context_start_command_batch(stream_context);
		if (!ccv_nnc_mps_encode_fast_fence_wait_in_command_batch(command_batch, state->words, sizeof(uint32_t) * CCV_NNC_MFA_NGRAM_LOOKUP_READY, generation))
		{
			ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
			pthread_mutex_unlock(&state->encode_lock);
			return CCV_NNC_EXEC_INVALID;
		}
		// The rest encodes too: the same fences with the same buffers. The check binds the rows, so GPU work after
		// the lookup cannot write them before the worker has read them.
		const ccv_nnc_mfa_ngram_lookup_check_params_t check_params = {
			.row_count = (uint32_t)row_count,
			.generation = generation,
		};
		mtl_buffer_t* check_tensors[] = {
			(__bridge mtl_buffer_t*)rows_buffer,
			(__bridge mtl_buffer_t*)staging,
			(__bridge mtl_buffer_t*)state->words,
		};
		size_t check_tensor_offsets[] = {
			rows_offset,
			0,
			0,
		};
		ccv_nnc_mfa_encode_ngram_lookup_check(mfa_context, check_params, command_batch, check_tensors, check_tensor_offsets);
		ccv_nnc_mps_encode_fast_fence_wait_in_command_batch(command_batch, state->words, sizeof(uint32_t) * CCV_NNC_MFA_NGRAM_LOOKUP_FINAL, generation);
		const ccv_nnc_mfa_ngram_lookup_params_t params = {
			.row_count = (uint32_t)row_count,
			.head_dim = (uint32_t)head_dim,
			.total_rows = 0,
			.data_type = (uint64_t)data_type,
			.staged = 1,
		};
		mtl_buffer_t* tensors[] = {
			(__bridge mtl_buffer_t*)staging,
			0,
			mpgetbuffer(outputs[0]),
		};
		size_t tensor_offsets[] = {
			2 * rows_size,
			0,
			embeddings->dataof,
		};
		ccv_nnc_mfa_encode_ngram_lookup(mfa_context, params, command_batch, tensors, tensor_offsets);
		// The signal rewrites a word of the staging buffer, so it runs once the decode has read it.
		const int signaled = ccv_nnc_mps_encode_fast_fence_signal_in_command_batch(command_batch, state->words, sizeof(uint32_t) * CCV_NNC_MFA_NGRAM_LOOKUP_CONSUMED, consumed, consumed + 1, staging, 0, sizeof(uint32_t));
		state->generation = generation;
		if (signaled)
			state->consumed_generation = consumed + 1;
		// The worker starts before the batch finishes: without a stream, finishing waits for the decode.
		id<MTLBuffer> const wait_buffer = early ? signal.generation_buffer : nil;
		const uint32_t wait_value = signal.generation;
		const int32_t* const rows_data = early ? (const int32_t*)((const uint8_t*)rows_buffer.contents + rows_offset) : 0;
		uint32_t* const words = (uint32_t*)state->words.contents;
		[state retain];
		[wait_buffer retain];
		[rows_buffer retain];
		[staging retain];
		dispatch_async(state->io_queue, ^{
			@autoreleasepool {
				int32_t* const staged_ids = (int32_t*)staging.contents;
				const int32_t* const checked_ids = staged_ids + row_count;
				uint8_t* const staged_rows = (uint8_t*)staging.contents + 2 * rows_size;
				// The previous call's decode reads the staging buffer until it signals.
				const int writable = _ccv_nnc_ngram_lookup_wait(words + CCV_NNC_MFA_NGRAM_LOOKUP_CONSUMED, consumed);
				if (writable && wait_buffer && _ccv_nnc_ngram_lookup_wait((const uint32_t*)wait_buffer.contents, wait_value))
				{
					memcpy(staged_ids, rows_data, rows_size);
					_ccv_nnc_ngram_lookup_load(state, staged_ids, (uint32_t)row_count, staged_rows);
					__atomic_store_n(words + CCV_NNC_MFA_NGRAM_LOOKUP_STAGED, generation, __ATOMIC_RELEASE);
				}
				_ccv_nnc_ngram_lookup_publish(words + CCV_NNC_MFA_NGRAM_LOOKUP_READY, generation);
				// The GPU has read the rows where the lookup runs: unless it found them staged, stage the ones it read.
				if (_ccv_nnc_ngram_lookup_wait(words + CCV_NNC_MFA_NGRAM_LOOKUP_CHECKED, generation))
				{
					if (__atomic_load_n(words + CCV_NNC_MFA_NGRAM_LOOKUP_MISMATCH, __ATOMIC_ACQUIRE) == generation)
						_ccv_nnc_ngram_lookup_load(state, checked_ids, (uint32_t)row_count, staged_rows);
				} else
					fprintf(stderr, "ccv_nnc_ngram_lookup: the GPU did not reach the lookup in a minute; it decodes what was staged\n");
				// Always publish, so the GPU never waits on a failed read.
				_ccv_nnc_ngram_lookup_publish(words + CCV_NNC_MFA_NGRAM_LOOKUP_FINAL, generation);
				[staging release];
				[rows_buffer release];
				[wait_buffer release];
				[state release];
			}
		});
		ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
		// Without an early read, the worker reads at the check: submit the lookup so the GPU gets there.
		if (!early && stream_context)
			ccv_nnc_stream_context_commit(stream_context);
		pthread_mutex_unlock(&state->encode_lock);
		return signaled ? CCV_NNC_EXEC_SUCCESS : CCV_NNC_EXEC_INVALID;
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
