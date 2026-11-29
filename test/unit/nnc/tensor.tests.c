#include "ccv.h"
#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "3rdparty/sqlite3/sqlite3.h"
#include "3rdparty/dsfmt/dSFMT.h"

TEST_SETUP()
{
	ccv_nnc_init();
}

TEST_CASE("zero out a tensor")
{
	const ccv_nnc_tensor_param_t params = {
		.type = CCV_TENSOR_CPU_MEMORY,
		.format = CCV_TENSOR_FORMAT_NHWC,
		.datatype = CCV_32F,
		.dim = {
			10, 20, 30, 4, 5, 6,
		},
	};
	ccv_nnc_tensor_t* tensor = ccv_nnc_tensor_new(0, params, 0);
	int i;
	for (i = 0; i < 10 * 20 * 30 * 4 * 5 * 6; i++)
		tensor->data.f32[i] = 1;
	ccv_nnc_tensor_zero(tensor);
	for (i = 0; i < 10 * 20 * 30 * 4 * 5 * 6; i++)
		REQUIRE_EQ(0, tensor->data.f32[i], "should be zero'ed at %d", i);
	ccv_nnc_tensor_free(tensor);
}

TEST_CASE("zero out a tensor view")
{
	const ccv_nnc_tensor_param_t params = {
		.type = CCV_TENSOR_CPU_MEMORY,
		.format = CCV_TENSOR_FORMAT_NHWC,
		.datatype = CCV_32F,
		.dim = {
			10, 20, 30, 4, 5, 6,
		},
	};
	ccv_nnc_tensor_t* a_tensor = ccv_nnc_tensor_new(0, params, 0);
	int c;
	for (c = 0; c < 10 * 20 * 30 * 4 * 5 * 6; c++)
		a_tensor->data.f32[c] = 1;
	int ofs[CCV_NNC_MAX_DIM_ALLOC] = {
		1, 2, 5, 1, 1, 1,
	};
	const ccv_nnc_tensor_param_t new_params = {
		.type = CCV_TENSOR_CPU_MEMORY,
		.format = CCV_TENSOR_FORMAT_NHWC,
		.datatype = CCV_32F,
		.dim = {
			8, 12, 15, 2, 3, 4,
		},
	};
	ccv_nnc_tensor_view_t a_tensor_view = ccv_nnc_tensor_view(a_tensor, new_params, ofs, DIM_ALLOC(20 * 30 * 4 * 5 * 6, 30 * 4 * 5 * 6, 4 * 5 * 6, 5 * 6, 6, 1));
	ccv_nnc_tensor_zero(&a_tensor_view);
	ccv_nnc_tensor_t* b_tensor = ccv_nnc_tensor_new(0, params, 0);
	for (c = 0; c < 10 * 20 * 30 * 4 * 5 * 6; c++)
		b_tensor->data.f32[c] = 1;
	ccv_nnc_tensor_view_t b_tensor_view = ccv_nnc_tensor_view(b_tensor, new_params, ofs, DIM_ALLOC(20 * 30 * 4 * 5 * 6, 30 * 4 * 5 * 6, 4 * 5 * 6, 5 * 6, 6, 1));
	int i[6];
	float* tvp[6];
	tvp[5] = b_tensor_view.data.f32;
	for (i[5] = 0; i[5] < b_tensor_view.info.dim[0]; i[5]++)
	{
		tvp[4] = tvp[5];
		for (i[4] = 0; i[4] < b_tensor_view.info.dim[1]; i[4]++)
		{
			tvp[3] = tvp[4];
			for (i[3] = 0; i[3] < b_tensor_view.info.dim[2]; i[3]++)
			{
				tvp[2] = tvp[3];
				for (i[2] = 0; i[2] < b_tensor_view.info.dim[3]; i[2]++)
				{
					tvp[1] = tvp[2];
					for (i[1] = 0; i[1] < b_tensor_view.info.dim[4]; i[1]++)
					{
						tvp[0] = tvp[1];
						for (i[0] = 0; i[0] < b_tensor_view.info.dim[5]; i[0]++)
						{
							tvp[0][i[0]] = 0;
						}
						tvp[1] += b_tensor_view.stride[4];
					}
					tvp[2] += b_tensor_view.stride[3];
				}
				tvp[3] += b_tensor_view.stride[2];
			}
			tvp[4] += b_tensor_view.stride[1];
		}
		tvp[5] += b_tensor_view.stride[0];
	}
	REQUIRE_TENSOR_EQ(a_tensor, b_tensor, "zero'ed tensor view should be equal");
	ccv_nnc_tensor_free(a_tensor);
	ccv_nnc_tensor_free(b_tensor);
}

TEST_CASE("hint tensor")
{
	ccv_nnc_tensor_param_t a = CPU_TENSOR_NHWC(32F, 234, 128, 3);
	ccv_nnc_hint_t hint = {
		.border = {
			.begin = {1, 1},
			.end = {1, 2}
		},
		.stride = {
			.dim = {8, 7}
		}
	};
	ccv_nnc_cmd_t cmd = CMD_CONVOLUTION_FORWARD(1, 128, 4, 5, 3);
	ccv_nnc_tensor_param_t b;
	ccv_nnc_tensor_param_t w = CPU_TENSOR_NHWC(32F, 128, 4, 5, 3);
	ccv_nnc_tensor_param_t bias = CPU_TENSOR_NHWC(32F, 128);
	ccv_nnc_hint_tensor_auto(cmd, TENSOR_PARAM_LIST(a, w, bias), hint, &b, 1);
	REQUIRE_EQ(b.dim[0], 30, "height should be 30");
	REQUIRE_EQ(b.dim[1], 19, "width should be 19");
	REQUIRE_EQ(b.dim[2], 128, "channel should be the convolution filter count");
}

TEST_CASE("tensor mapped from file")
{
	FILE* w = fopen("data/tensor.bin", "w+");
	float* w_a = (float*)ccmalloc(sizeof(float) * 4096 * 5);
	int i;
	for (i = 0; i < 4096 * 5; i++)
		w_a[i] = (float)(i + 1);
	fwrite(w_a, 1, sizeof(float) * 4096 * 5, w);
	fclose(w);
	ccfree(w_a);
	float a[] = {1, 2, 3, 4, 5};
	ccv_nnc_tensor_t* tensor_a = ccv_nnc_tensor_new_from_file(CPU_TENSOR_NHWC(32F, 5), "data/tensor.bin", 0, 0);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor_a->data.f32, a, 5, 1e-5, "the first 5 element should be equal");
	float b[] = {4096 * 4 + 1, 4096 * 4 + 2, 4096 * 4 + 3, 4096 * 4 + 4};
	ccv_nnc_tensor_t* tensor_b = ccv_nnc_tensor_new_from_file(CPU_TENSOR_NHWC(32F, 4), "data/tensor.bin", (4096 * 4 * 4), 0);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor_b->data.f32, b, 4, 1e-5, "the first 4 element should be equal");
	ccv_nnc_tensor_free(tensor_a);
	ccv_nnc_tensor_free(tensor_b);
}

TEST_CASE("tensor persistence")
{
	sqlite3* handle;
	sqlite3_open("tensors.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensor->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_write(tensor, handle, "x", 0);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = 0;
	ccv_nnc_tensor_read(handle, "x", 0, 0, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	ccv_nnc_tensor_read(handle, "x", 0, 0, 0, &tensor2);
	sqlite3_close(handle);
	REQUIRE_TENSOR_EQ(tensor1, tensor, "the first tensor should equal to the second");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor2->data.f32, tensor->data.f32, 10, 1e-5, "the first 10 element should be equal");
	REQUIRE(ccv_nnc_tensor_nd(tensor2->info.dim) == 1, "should be 1-d tensor");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 1-d tensor with 10-element");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensor);
}

static int _tensor_split_count(sqlite3* const handle, const char* const name)
{
	const char tensor_split_count_qs[] = "SELECT COUNT(*) FROM tensor_splits WHERE name=$name";
	sqlite3_stmt* tensor_split_count_stmt = 0;
	if (sqlite3_prepare_v2(handle, tensor_split_count_qs, sizeof(tensor_split_count_qs), &tensor_split_count_stmt, 0) != SQLITE_OK)
		return -1;
	sqlite3_bind_text(tensor_split_count_stmt, 1, name, -1, SQLITE_STATIC);
	int count = -1;
	if (sqlite3_step(tensor_split_count_stmt) == SQLITE_ROW)
		count = sqlite3_column_int(tensor_split_count_stmt, 0);
	sqlite3_finalize(tensor_split_count_stmt);
	return count;
}

static int _tensor_split_table_exists(sqlite3* const handle)
{
	const char tensor_split_table_qs[] = "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='tensor_splits'";
	sqlite3_stmt* tensor_split_table_stmt = 0;
	if (sqlite3_prepare_v2(handle, tensor_split_table_qs, sizeof(tensor_split_table_qs), &tensor_split_table_stmt, 0) != SQLITE_OK)
		return -1;
	int exists = -1;
	if (sqlite3_step(tensor_split_table_stmt) == SQLITE_ROW)
		exists = sqlite3_column_int(tensor_split_table_stmt, 0);
	sqlite3_finalize(tensor_split_table_stmt);
	return exists;
}

static sqlite_int64 _tensor_format(sqlite3* const handle, const char* const name)
{
	const char tensor_format_qs[] = "SELECT format FROM tensors WHERE name=$name";
	sqlite3_stmt* tensor_format_stmt = 0;
	if (sqlite3_prepare_v2(handle, tensor_format_qs, sizeof(tensor_format_qs), &tensor_format_stmt, 0) != SQLITE_OK)
		return -1;
	sqlite3_bind_text(tensor_format_stmt, 1, name, -1, SQLITE_STATIC);
	sqlite_int64 format = -1;
	if (sqlite3_step(tensor_format_stmt) == SQLITE_ROW)
		format = sqlite3_column_int64(tensor_format_stmt, 0);
	sqlite3_finalize(tensor_format_stmt);
	return format;
}

TEST_CASE("tensor persistence without split blobs does not create split table")
{
	sqlite3* handle;
	sqlite3_open(":memory:", &handle);
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	int i;
	for (i = 0; i < 10; i++)
		tensor->data.f32[i] = (float)(i + 1);
	REQUIRE_EQ(ccv_nnc_tensor_write(tensor, handle, "x", 0), CCV_IO_FINAL, "write should succeed");
	REQUIRE_EQ(_tensor_split_table_exists(handle), 0, "non-split write should not create tensor_splits");
	ccv_nnc_tensor_t* tensor1 = 0;
	REQUIRE_EQ(ccv_nnc_tensor_read(handle, "x", 0, 0, 0, &tensor1), CCV_IO_FINAL, "read should succeed");
	REQUIRE_TENSOR_EQ(tensor1, tensor, "tensor should round-trip");
	sqlite3_close(handle);
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor);
}

// The dim column as other writers store it: a shape of whole ints, shorter than CCV_NNC_MAX_DIM_ALLOC (8 bytes as a
// writer that stores only the dimensions used, 32 bytes as ccv before 12 dimensions), reads with zeros past it; an empty
// column, a partial int or more than CCV_NNC_MAX_DIM_ALLOC ints does not read.
TEST_CASE("tensor persistence takes a short dim column of whole ints and rejects other lengths")
{
	sqlite3* handle;
	sqlite3_open(":memory:", &handle);
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 4, 6), 0);
	int i;
	for (i = 0; i < 24; i++)
		tensor->data.f32[i] = (float)(i + 1);
	REQUIRE_EQ(ccv_nnc_tensor_write(tensor, handle, "x", 0), CCV_IO_FINAL, "write should succeed");
	const int lengths[] = { 8, 32, 48, 0, 7, 52 };
	for (i = 0; i < (int)(sizeof(lengths) / sizeof(lengths[0])); i++)
	{
		uint8_t dim[52] = { 0 };
		const int shape[2] = { 4, 6 };
		memcpy(dim, shape, sizeof(shape));
		sqlite3_stmt* stmt = 0;
		REQUIRE_EQ(sqlite3_prepare_v2(handle, "UPDATE tensors SET dim = ?1 WHERE name = 'x'", -1, &stmt, 0), SQLITE_OK, "prepare");
		if (lengths[i])
			sqlite3_bind_blob(stmt, 1, dim, lengths[i], SQLITE_TRANSIENT);
		else
			sqlite3_bind_zeroblob(stmt, 1, 0);
		REQUIRE_EQ(sqlite3_step(stmt), SQLITE_DONE, "update");
		sqlite3_finalize(stmt);
		ccv_nnc_tensor_t* tensor1 = 0;
		const int result = ccv_nnc_tensor_read(handle, "x", 0, 0, 0, &tensor1);
		if (lengths[i] && lengths[i] % 4 == 0 && lengths[i] <= 48)
		{
			REQUIRE_EQ(result, CCV_IO_FINAL, "a %d-byte dim column should read", lengths[i]);
			REQUIRE_EQ(ccv_nnc_tensor_nd(tensor1->info.dim), 2, "a %d-byte dim column should read 2 dimensions", lengths[i]);
			REQUIRE_TENSOR_EQ(tensor1, tensor, "a %d-byte dim column should round-trip", lengths[i]);
			ccv_nnc_tensor_free(tensor1);
		} else {
			REQUIRE_EQ(result, CCV_IO_ERROR, "a %d-byte dim column should not read", lengths[i]);
			REQUIRE(tensor1 == 0, "a %d-byte dim column should leave no tensor", lengths[i]);
		}
	}
	sqlite3_close(handle);
	ccv_nnc_tensor_free(tensor);
}

TEST_CASE("tensor persistence with split blobs")
{
	sqlite3* handle;
	sqlite3_open("tensors_split.sqlite3", &handle);
	sqlite3_limit(handle, SQLITE_LIMIT_LENGTH, 8192);
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 5000), 0);
	int i;
	for (i = 0; i < 5000; i++)
		tensor->data.f32[i] = (float)(i + 1);
	REQUIRE_EQ(ccv_nnc_tensor_write(tensor, handle, "x", 0), CCV_IO_FINAL, "write should succeed");
	const int split_count = _tensor_split_count(handle, "x");
	REQUIRE(split_count > 0, "large tensor should be split");
	ccv_nnc_tensor_t* tensor1 = 0;
	REQUIRE_EQ(ccv_nnc_tensor_read(handle, "x", 0, 0, 0, &tensor1), CCV_IO_FINAL, "read should succeed");
	REQUIRE_TENSOR_EQ(tensor1, tensor, "split tensor should round-trip");
	ccv_nnc_tensor_t* const small_tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	for (i = 0; i < 10; i++)
		small_tensor->data.f32[i] = (float)(i + 1) * 0.5;
	REQUIRE_EQ(ccv_nnc_tensor_write(small_tensor, handle, "x", 0), CCV_IO_FINAL, "small rewrite should succeed");
	REQUIRE_EQ(_tensor_format(handle, "x") >> 32, 0, "small rewrite should clear split marker");
	REQUIRE_EQ(_tensor_split_count(handle, "x"), split_count, "small rewrite should not touch old split rows");
	ccv_nnc_tensor_t* small_tensor1 = 0;
	REQUIRE_EQ(ccv_nnc_tensor_read(handle, "x", 0, 0, 0, &small_tensor1), CCV_IO_FINAL, "small read should succeed");
	REQUIRE_TENSOR_EQ(small_tensor1, small_tensor, "rewritten small tensor should round-trip");
	sqlite3_close(handle);
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(small_tensor1);
	ccv_nnc_tensor_free(tensor);
	ccv_nnc_tensor_free(small_tensor);
}

static int _tensor_xor_encode(const void* const data, const size_t data_size, const int datatype, const int* const dimensions, const int dimension_count, void* const context, void* const encoded, size_t* const encoded_size, ccv_nnc_tensor_param_t* const params, unsigned int* const identifier)
{
	unsigned char* const u8 = (unsigned char*)data;
	unsigned char* const u8enc = (unsigned char*)encoded;
	int i;
	for (i = 0; i < data_size; i++)
		u8enc[i] = u8[i] ^ 0x13;
	*encoded_size = data_size;
	*identifier = 1;
	return 1;
}

static int _tensor_xor_decode(const void* const data, const size_t data_size, const int datatype, const int* const dimensions, const int dimension_count, const unsigned int identifier, void* const context, const ccv_nnc_tensor_param_t tensor_params, ccv_nnc_tensor_t** const tensor_out, void* decoded, size_t* const decoded_size)
{
	if (identifier != 1)
		return 0;
	if (!tensor_out[0])
	{
		tensor_out[0] = ccv_nnc_tensor_new(0, tensor_params, 0);
		if (!decoded)
			decoded = tensor_out[0]->data.u8;
	}
	unsigned char* const u8 = (unsigned char*)data;
	unsigned char* const u8dec = (unsigned char*)decoded;
	const size_t expected_size = *decoded_size;
	int i;
	for (i = 0; i < ccv_min(expected_size, data_size); i++)
		u8dec[i] = u8[i] ^ 0x13;
	*decoded_size = ccv_min(expected_size, data_size);
	return 1;
}

static int _tensor_noop_encode(const void* const data, const size_t data_size, const int datatype, const int* const dimensions, const int dimension_count, void* const context, void* const encoded, size_t* const encoded_size, ccv_nnc_tensor_param_t* const params, unsigned int* const identifier)
{
	return 0;
}

static int _tensor_noop_decode(const void* const data, const size_t data_size, const int datatype, const int* const dimensions, const int dimension_count, const unsigned int identifier, void* const context, const ccv_nnc_tensor_param_t tensor_params, ccv_nnc_tensor_t** const tensor_out, void* const decoded, size_t* const decoded_size)
{
	return 0;
}

TEST_CASE("tensor persistence with split blobs and encoder / decoder")
{
	sqlite3* handle;
	sqlite3_open("tensors_split_de.sqlite3", &handle);
	sqlite3_limit(handle, SQLITE_LIMIT_LENGTH, 8192);
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 5000), 0);
	int i;
	for (i = 0; i < 5000; i++)
		tensor->data.f32[i] = (float)(i + 1);
	ccv_nnc_tensor_io_option_t options = {
		.encode = _tensor_xor_encode,
		.decode = _tensor_xor_decode
	};
	REQUIRE_EQ(ccv_nnc_tensor_write(tensor, handle, "x", &options), CCV_IO_FINAL, "write should succeed");
	REQUIRE(_tensor_split_count(handle, "x") > 0, "encoded large tensor should be split");
	ccv_nnc_tensor_t* tensor1 = 0;
	REQUIRE_EQ(ccv_nnc_tensor_read(handle, "x", &options, 0, 0, &tensor1), CCV_IO_FINAL, "read should succeed");
	REQUIRE_TENSOR_EQ(tensor1, tensor, "split encoded tensor should round-trip");
	sqlite3_close(handle);
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor);
}

TEST_CASE("tensor persistence with encoder / decoder")
{
	sqlite3* handle;
	sqlite3_open("tensors_de.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensor->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_io_option_t options = {
		.encode = _tensor_xor_encode,
		.decode = _tensor_xor_decode
	};
	ccv_nnc_tensor_write(tensor, handle, "y", &options);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors_de.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = 0;
	ccv_nnc_tensor_read(handle, "y", &options, 0, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	ccv_nnc_tensor_read(handle, "y", &options, 0, 0, &tensor2);
	sqlite3_close(handle);
	REQUIRE_TENSOR_EQ(tensor1, tensor, "the first tensor should equal to the second");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor2->data.f32, tensor->data.f32, 10, 1e-5, "the first 10 element should be equal");
	REQUIRE(ccv_nnc_tensor_nd(tensor2->info.dim) == 1, "should be 1-d tensor");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 1-d tensor with 10-element");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensor);
}

TEST_CASE("tensor persistence with noop encoder / decoder")
{
	sqlite3* handle;
	sqlite3_open("tensors_noop_de.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensor->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_io_option_t options = {
		.encode = _tensor_noop_encode,
		.decode = _tensor_noop_decode
	};
	ccv_nnc_tensor_write(tensor, handle, "y", &options);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors_noop_de.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = 0;
	ccv_nnc_tensor_read(handle, "y", &options, 0, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	ccv_nnc_tensor_read(handle, "y", &options, 0, 0, &tensor2);
	sqlite3_close(handle);
	REQUIRE_TENSOR_EQ(tensor1, tensor, "the first tensor should equal to the second");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor2->data.f32, tensor->data.f32, 10, 1e-5, "the first 10 element should be equal");
	REQUIRE(ccv_nnc_tensor_nd(tensor2->info.dim) == 1, "should be 1-d tensor");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 1-d tensor with 10-element");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensor);
}

TEST_CASE("tensor persistence and read metadata only")
{
	sqlite3* handle;
	sqlite3_open("tensors_md.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensorf32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_t* const tensorf16 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10, 20, 30), 0);
	ccv_float_to_half_precision(tensorf32->data.f32, (uint16_t*)tensorf16->data.f16, 10 * 20 * 30);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_write(tensorf16, handle, "x", 0);
	ccv_nnc_tensor_write(tensorf32, handle, "y", 0);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors_md.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = 0;
	ccv_nnc_tensor_read(handle, "x", 0, CCV_NNC_TENSOR_READ_METADATA_ONLY, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = 0;
	ccv_nnc_tensor_read(handle, "y", 0, CCV_NNC_TENSOR_READ_METADATA_ONLY, 0, &tensor2);
	sqlite3_close(handle);
	REQUIRE(tensor1->data.u8 == 0, "should have no data");
	REQUIRE(tensor2->data.u8 == 0, "should have no data");
	REQUIRE_EQ(tensor1->info.dim[0], 10, "should be 3-d tensor with 10, 20, 30");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 3-d tensor with 10, 20, 30");
	REQUIRE_EQ(tensor1->info.dim[1], 20, "should be 3-d tensor with 10, 20, 30");
	REQUIRE_EQ(tensor2->info.dim[1], 20, "should be 3-d tensor with 10, 20, 30");
	REQUIRE_EQ(tensor1->info.dim[2], 30, "should be 3-d tensor with 10, 20, 30");
	REQUIRE_EQ(tensor2->info.dim[2], 30, "should be 3-d tensor with 10, 20, 30");
	REQUIRE_EQ(tensor1->info.dim[3], 0, "should be 3-d tensor with 10, 20, 30");
	REQUIRE_EQ(tensor2->info.dim[3], 0, "should be 3-d tensor with 10, 20, 30");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensorf16);
	ccv_nnc_tensor_free(tensorf32);
}

TEST_CASE("tensor persistence with type coercion")
{
	sqlite3* handle;
	sqlite3_open("tensors_tc.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensorf32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_t* const tensorf16 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10, 20, 30), 0);
	ccv_float_to_half_precision(tensorf32->data.f32, (uint16_t*)tensorf16->data.f16, 10 * 20 * 30);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_write(tensorf16, handle, "x", 0);
	ccv_nnc_tensor_write(tensorf32, handle, "y", 0);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors_tc.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	ccv_nnc_tensor_read(handle, "x", 0, 0, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10), 0);
	ccv_nnc_tensor_read(handle, "y", 0, 0, 0, &tensor2);
	sqlite3_close(handle);
	float* tensor1_ref = (float*)ccmalloc(sizeof(float) * 10);
	ccv_half_precision_to_float((uint16_t*)tensorf16->data.f16, tensor1_ref, 10);
	float* tensor2_ret = (float*)ccmalloc(sizeof(float) * 10);
	ccv_half_precision_to_float((uint16_t*)tensor2->data.f16, tensor2_ret, 10);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor1->data.f32, tensor1_ref, 10, 1e-3, "the first 10 element should be equal");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor2_ret, tensorf32->data.f32, 10, 1e-3, "the first 10 element should be equal");
	REQUIRE(ccv_nnc_tensor_nd(tensor1->info.dim) == 1, "should be 1-d tensor");
	REQUIRE(ccv_nnc_tensor_nd(tensor2->info.dim) == 1, "should be 1-d tensor");
	REQUIRE_EQ(tensor1->info.dim[0], 10, "should be 1-d tensor with 10-element");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 1-d tensor with 10-element");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensorf16);
	ccv_nnc_tensor_free(tensorf32);
	ccfree(tensor1_ref);
	ccfree(tensor2_ret);
}

TEST_CASE("tensor persistence with type coercion and encoder / decoder")
{
	sqlite3* handle;
	sqlite3_open("tensors_tc_de.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensorf32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_t* const tensorf16 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10, 20, 30), 0);
	ccv_float_to_half_precision(tensorf32->data.f32, (uint16_t*)tensorf16->data.f16, 10 * 20 * 30);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_io_option_t options = {
		.encode = _tensor_xor_encode,
		.decode = _tensor_xor_decode
	};
	ccv_nnc_tensor_write(tensorf16, handle, "x", &options);
	ccv_nnc_tensor_write(tensorf32, handle, "y", &options);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors_tc_de.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	ccv_nnc_tensor_read(handle, "x", &options, 0, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10), 0);
	ccv_nnc_tensor_read(handle, "y", &options, 0, 0, &tensor2);
	sqlite3_close(handle);
	float* tensor1_ref = (float*)ccmalloc(sizeof(float) * 10);
	ccv_half_precision_to_float((uint16_t*)tensorf16->data.f16, tensor1_ref, 10);
	float* tensor2_ret = (float*)ccmalloc(sizeof(float) * 10);
	ccv_half_precision_to_float((uint16_t*)tensor2->data.f16, tensor2_ret, 10);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor1->data.f32, tensor1_ref, 10, 1e-3, "the first 10 element should be equal");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor2_ret, tensorf32->data.f32, 10, 1e-3, "the first 10 element should be equal");
	REQUIRE(ccv_nnc_tensor_nd(tensor1->info.dim) == 1, "should be 1-d tensor");
	REQUIRE(ccv_nnc_tensor_nd(tensor2->info.dim) == 1, "should be 1-d tensor");
	REQUIRE_EQ(tensor1->info.dim[0], 10, "should be 1-d tensor with 10-element");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 1-d tensor with 10-element");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensorf16);
	ccv_nnc_tensor_free(tensorf32);
	ccfree(tensor1_ref);
	ccfree(tensor2_ret);
}

TEST_CASE("tensor persistence with type coercion and noop encoder / decoder")
{
	sqlite3* handle;
	sqlite3_open("tensors_tc_noop_de.sqlite3", &handle);
	ccv_nnc_tensor_t* const tensorf32 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10, 20, 30), 0);
	int i;
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 1);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_t* const tensorf16 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10, 20, 30), 0);
	ccv_float_to_half_precision(tensorf32->data.f32, (uint16_t*)tensorf16->data.f16, 10 * 20 * 30);
	for (i = 0; i < 10 * 20 * 30; i++)
		tensorf32->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
	ccv_nnc_tensor_io_option_t options = {
		.encode = _tensor_noop_encode,
		.decode = _tensor_noop_decode
	};
	ccv_nnc_tensor_write(tensorf16, handle, "x", &options);
	ccv_nnc_tensor_write(tensorf32, handle, "y", &options);
	sqlite3_close(handle);
	handle = 0;
	sqlite3_open("tensors_tc_noop_de.sqlite3", &handle);
	ccv_nnc_tensor_t* tensor1 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 10), 0);
	ccv_nnc_tensor_read(handle, "x", &options, 0, 0, &tensor1);
	ccv_nnc_tensor_t* tensor2 = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 10), 0);
	ccv_nnc_tensor_read(handle, "y", &options, 0, 0, &tensor2);
	sqlite3_close(handle);
	float* tensor1_ref = (float*)ccmalloc(sizeof(float) * 10);
	ccv_half_precision_to_float((uint16_t*)tensorf16->data.f16, tensor1_ref, 10);
	float* tensor2_ret = (float*)ccmalloc(sizeof(float) * 10);
	ccv_half_precision_to_float((uint16_t*)tensor2->data.f16, tensor2_ret, 10);
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor1->data.f32, tensor1_ref, 10, 1e-3, "the first 10 element should be equal");
	REQUIRE_ARRAY_EQ_WITH_TOLERANCE(float, tensor2_ret, tensorf32->data.f32, 10, 1e-3, "the first 10 element should be equal");
	REQUIRE(ccv_nnc_tensor_nd(tensor1->info.dim) == 1, "should be 1-d tensor");
	REQUIRE(ccv_nnc_tensor_nd(tensor2->info.dim) == 1, "should be 1-d tensor");
	REQUIRE_EQ(tensor1->info.dim[0], 10, "should be 1-d tensor with 10-element");
	REQUIRE_EQ(tensor2->info.dim[0], 10, "should be 1-d tensor with 10-element");
	ccv_nnc_tensor_free(tensor1);
	ccv_nnc_tensor_free(tensor2);
	ccv_nnc_tensor_free(tensorf16);
	ccv_nnc_tensor_free(tensorf32);
	ccfree(tensor1_ref);
	ccfree(tensor2_ret);
}

TEST_CASE("resize tensor")
{
	ccv_nnc_tensor_t* tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 12, 12, 3), 0);
	int i;
	for (i = 0; i < 12 * 12 * 3; i++)
		tensor->data.f32[i] = i;
	tensor = ccv_nnc_tensor_resize(tensor, CPU_TENSOR_NHWC(32F, 23, 23, 3));
	for (i = 12 * 12 * 3; i < 23 * 23 * 3; i++)
		tensor->data.f32[i] = i;
	ccv_nnc_tensor_t* b = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 23, 23, 3), 0);
	for (i = 0; i < 23 * 23 * 3; i++)
		b->data.f32[i] = i;
	REQUIRE_TENSOR_EQ(tensor, b, "should retain the content when resize a tensor");
	ccv_nnc_tensor_free(tensor);
	ccv_nnc_tensor_free(b);
}

TEST_CASE("format 5-d tensor into string")
{
	ccv_nnc_tensor_t* tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 2, 5, 2, 9, 9), 0);
	int i;
	for (i = 0; i < 81 * 2 * 5 * 2; i++)
		tensor->data.i32[i] = i;
	char* str = ccv_nnc_tensor_format_new(tensor);
	const char t[] = "[\n"
"  [[[[         0,          1,          2,  ...,          6,          7,          8],\n"
"     [         9,         10,         11,  ...,         15,         16,         17],\n"
"     [        18,         19,         20,  ...,         24,         25,         26],\n"
"     ...,\n"
"     [        54,         55,         56,  ...,         60,         61,         62],\n"
"     [        63,         64,         65,  ...,         69,         70,         71],\n"
"     [        72,         73,         74,  ...,         78,         79,         80]],\n"
"    [[        81,         82,         83,  ...,         87,         88,         89],\n"
"     [        90,         91,         92,  ...,         96,         97,         98],\n"
"     [        99,        100,        101,  ...,        105,        106,        107],\n"
"     ...,\n"
"     [       135,        136,        137,  ...,        141,        142,        143],\n"
"     [       144,        145,        146,  ...,        150,        151,        152],\n"
"     [       153,        154,        155,  ...,        159,        160,        161]]],\n"
"   [[[       162,        163,        164,  ...,        168,        169,        170],\n"
"     [       171,        172,        173,  ...,        177,        178,        179],\n"
"     [       180,        181,        182,  ...,        186,        187,        188],\n"
"     ...,\n"
"     [       216,        217,        218,  ...,        222,        223,        224],\n"
"     [       225,        226,        227,  ...,        231,        232,        233],\n"
"     [       234,        235,        236,  ...,        240,        241,        242]],\n"
"    [[       243,        244,        245,  ...,        249,        250,        251],\n"
"     [       252,        253,        254,  ...,        258,        259,        260],\n"
"     [       261,        262,        263,  ...,        267,        268,        269],\n"
"     ...,\n"
"     [       297,        298,        299,  ...,        303,        304,        305],\n"
"     [       306,        307,        308,  ...,        312,        313,        314],\n"
"     [       315,        316,        317,  ...,        321,        322,        323]]],\n"
"   ...,\n"
"   [[[       486,        487,        488,  ...,        492,        493,        494],\n"
"     [       495,        496,        497,  ...,        501,        502,        503],\n"
"     [       504,        505,        506,  ...,        510,        511,        512],\n"
"     ...,\n"
"     [       540,        541,        542,  ...,        546,        547,        548],\n"
"     [       549,        550,        551,  ...,        555,        556,        557],\n"
"     [       558,        559,        560,  ...,        564,        565,        566]],\n"
"    [[       567,        568,        569,  ...,        573,        574,        575],\n"
"     [       576,        577,        578,  ...,        582,        583,        584],\n"
"     [       585,        586,        587,  ...,        591,        592,        593],\n"
"     ...,\n"
"     [       621,        622,        623,  ...,        627,        628,        629],\n"
"     [       630,        631,        632,  ...,        636,        637,        638],\n"
"     [       639,        640,        641,  ...,        645,        646,        647]]],\n"
"   [[[       648,        649,        650,  ...,        654,        655,        656],\n"
"     [       657,        658,        659,  ...,        663,        664,        665],\n"
"     [       666,        667,        668,  ...,        672,        673,        674],\n"
"     ...,\n"
"     [       702,        703,        704,  ...,        708,        709,        710],\n"
"     [       711,        712,        713,  ...,        717,        718,        719],\n"
"     [       720,        721,        722,  ...,        726,        727,        728]],\n"
"    [[       729,        730,        731,  ...,        735,        736,        737],\n"
"     [       738,        739,        740,  ...,        744,        745,        746],\n"
"     [       747,        748,        749,  ...,        753,        754,        755],\n"
"     ...,\n"
"     [       783,        784,        785,  ...,        789,        790,        791],\n"
"     [       792,        793,        794,  ...,        798,        799,        800],\n"
"     [       801,        802,        803,  ...,        807,        808,        809]]]],\n"
"  [[[[       810,        811,        812,  ...,        816,        817,        818],\n"
"     [       819,        820,        821,  ...,        825,        826,        827],\n"
"     [       828,        829,        830,  ...,        834,        835,        836],\n"
"     ...,\n"
"     [       864,        865,        866,  ...,        870,        871,        872],\n"
"     [       873,        874,        875,  ...,        879,        880,        881],\n"
"     [       882,        883,        884,  ...,        888,        889,        890]],\n"
"    [[       891,        892,        893,  ...,        897,        898,        899],\n"
"     [       900,        901,        902,  ...,        906,        907,        908],\n"
"     [       909,        910,        911,  ...,        915,        916,        917],\n"
"     ...,\n"
"     [       945,        946,        947,  ...,        951,        952,        953],\n"
"     [       954,        955,        956,  ...,        960,        961,        962],\n"
"     [       963,        964,        965,  ...,        969,        970,        971]]],\n"
"   [[[       972,        973,        974,  ...,        978,        979,        980],\n"
"     [       981,        982,        983,  ...,        987,        988,        989],\n"
"     [       990,        991,        992,  ...,        996,        997,        998],\n"
"     ...,\n"
"     [      1026,       1027,       1028,  ...,       1032,       1033,       1034],\n"
"     [      1035,       1036,       1037,  ...,       1041,       1042,       1043],\n"
"     [      1044,       1045,       1046,  ...,       1050,       1051,       1052]],\n"
"    [[      1053,       1054,       1055,  ...,       1059,       1060,       1061],\n"
"     [      1062,       1063,       1064,  ...,       1068,       1069,       1070],\n"
"     [      1071,       1072,       1073,  ...,       1077,       1078,       1079],\n"
"     ...,\n"
"     [      1107,       1108,       1109,  ...,       1113,       1114,       1115],\n"
"     [      1116,       1117,       1118,  ...,       1122,       1123,       1124],\n"
"     [      1125,       1126,       1127,  ...,       1131,       1132,       1133]]],\n"
"   ...,\n"
"   [[[      1296,       1297,       1298,  ...,       1302,       1303,       1304],\n"
"     [      1305,       1306,       1307,  ...,       1311,       1312,       1313],\n"
"     [      1314,       1315,       1316,  ...,       1320,       1321,       1322],\n"
"     ...,\n"
"     [      1350,       1351,       1352,  ...,       1356,       1357,       1358],\n"
"     [      1359,       1360,       1361,  ...,       1365,       1366,       1367],\n"
"     [      1368,       1369,       1370,  ...,       1374,       1375,       1376]],\n"
"    [[      1377,       1378,       1379,  ...,       1383,       1384,       1385],\n"
"     [      1386,       1387,       1388,  ...,       1392,       1393,       1394],\n"
"     [      1395,       1396,       1397,  ...,       1401,       1402,       1403],\n"
"     ...,\n"
"     [      1431,       1432,       1433,  ...,       1437,       1438,       1439],\n"
"     [      1440,       1441,       1442,  ...,       1446,       1447,       1448],\n"
"     [      1449,       1450,       1451,  ...,       1455,       1456,       1457]]],\n"
"   [[[      1458,       1459,       1460,  ...,       1464,       1465,       1466],\n"
"     [      1467,       1468,       1469,  ...,       1473,       1474,       1475],\n"
"     [      1476,       1477,       1478,  ...,       1482,       1483,       1484],\n"
"     ...,\n"
"     [      1512,       1513,       1514,  ...,       1518,       1519,       1520],\n"
"     [      1521,       1522,       1523,  ...,       1527,       1528,       1529],\n"
"     [      1530,       1531,       1532,  ...,       1536,       1537,       1538]],\n"
"    [[      1539,       1540,       1541,  ...,       1545,       1546,       1547],\n"
"     [      1548,       1549,       1550,  ...,       1554,       1555,       1556],\n"
"     [      1557,       1558,       1559,  ...,       1563,       1564,       1565],\n"
"     ...,\n"
"     [      1593,       1594,       1595,  ...,       1599,       1600,       1601],\n"
"     [      1602,       1603,       1604,  ...,       1608,       1609,       1610],\n"
"     [      1611,       1612,       1613,  ...,       1617,       1618,       1619]]]]\n"
"]";
	REQUIRE(memcmp(str, t, strlen(t) + 1) == 0, "output should be equal");
	ccfree(str);
	ccv_nnc_tensor_free(tensor);
}

TEST_CASE("format small 2-d tensor into string")
{
	ccv_nnc_tensor_t* tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 4, 4), 0);
	int i;
	for (i = 0; i < 4 * 4; i++)
		tensor->data.i32[i] = i;
	char* str = ccv_nnc_tensor_format_new(tensor);
	const char t[] = "[\n"
"  [         0,          1,          2,          3],\n"
"  [         4,          5,          6,          7],\n"
"  [         8,          9,         10,         11],\n"
"  [        12,         13,         14,         15]\n"
"]";
	REQUIRE(memcmp(str, t, strlen(t) + 1) == 0, "output should be equal");
	ccfree(str);
	ccv_nnc_tensor_free(tensor);
}

TEST_CASE("format small 1-d tensor into string")
{
	ccv_nnc_tensor_t* tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 12), 0);
	int i;
	for (i = 0; i < 12; i++)
		tensor->data.i32[i] = i;
	char* str = ccv_nnc_tensor_format_new(tensor);
	const char t[] = "[\n"
"           0,          1,          2,          3,          4,          5,          6,          7,\n"
"           8,          9,         10,         11\n"
"]";
	REQUIRE(memcmp(str, t, strlen(t) + 1) == 0, "output should be equal");
	ccfree(str);
	ccv_nnc_tensor_free(tensor);
}

TEST_CASE("format large 1-d tensor into string")
{
	ccv_nnc_tensor_t* tensor = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 68), 0);
	int i;
	for (i = 0; i < 68; i++)
		tensor->data.i32[i] = i;
	char* str = ccv_nnc_tensor_format_new(tensor);
	const char t[] = "[\n"
"           0,          1,          2,          3,          4,          5,          6,          7,\n"
"           8,          9,         10,         11,         12,         13,         14,         15,\n"
"          16,         17,         18,         19,         20,         21,         22,         23,\n"
"  ...,\n"
"          48,         49,         50,         51,         52,         53,         54,         55,\n"
"          56,         57,         58,         59,         60,         61,         62,         63,\n"
"          64,         65,         66,         67\n"
"]";
	REQUIRE(memcmp(str, t, strlen(t) + 1) == 0, "output should be equal");
	ccfree(str);
	ccv_nnc_tensor_free(tensor);
}

TEST_CASE("allocate palettize tensor with quantization to 5-bit")
{
	ccv_nnc_tensor_t* const tensor = ccv_nnc_tensor_new(0, ccv_nnc_tensor_palettize(CPU_TENSOR_NHWC(32F, 10, 20, 30), 5, 512), 0);
	REQUIRE_EQ(5312, ccv_nnc_tensor_data_size(tensor->info), "should be this size");
	ccv_nnc_tensor_free(tensor);
}


TEST_CASE("tensor arena reinit refreshes saved alias pointers across prefix lengths")
{
	ccv_nnc_symbolic_graph_t* const symbolic_graph = ccv_nnc_symbolic_graph_new();
	const ccv_nnc_tensor_symbol_t input = ccv_nnc_tensor_symbol_new(symbolic_graph, CPU_TENSOR_NHWC(32F, 1, 6, 2, 128), "input");
	const ccv_nnc_tensor_symbol_t buffer = ccv_nnc_tensor_symbol_new(symbolic_graph, CPU_TENSOR_NHWC(32F, 1, 73, 2, 128), "buffer");
	const ccv_nnc_tensor_symbol_t suffix = ccv_nnc_tensor_symbol_alias_new(symbolic_graph, buffer,
		DIM_ALLOC(0, 67, 0, 0), DIM_ALLOC(73 * 256, 256, 128, 1), CPU_TENSOR_NHWC(32F, 1, 6, 2, 128), "suffix");
	ccv_nnc_graph_exec_symbol_new(symbolic_graph, CMD_DATA_TRANSFER_FORWARD(), TENSOR_SYMBOL_LIST(input), TENSOR_SYMBOL_LIST(suffix), "copy");
	ccv_nnc_graph_exec_symbol_autogen(symbolic_graph, 0, 0, CCV_NNC_AUTOGEN_ALL_EXECS | CCV_NNC_AUTOGEN_SOURCES_AND_DESTINATIONS);
	ccv_nnc_graph_t* graph = 0;
	ccv_nnc_tensor_arena_t* tensor_arena = 0;
	ccv_nnc_graph_exec_arena_t* graph_exec_arena = 0;
	ccv_nnc_symbolic_graph_compile(symbolic_graph, ccv_nnc_default_compile_params, 0, 0, 0, 0,
		SYMBOLIC_GRAPH_SOURCES(symbolic_graph), SYMBOLIC_GRAPH_DESTINATIONS(symbolic_graph), &graph, &tensor_arena, &graph_exec_arena);
	ccv_nnc_tensor_t* const x = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, 1, 6, 2, 128), 0);
	for (int i = 0; i < 6 * 256; i++)
		x->data.f32[i] = (float)i / 256;
	ccv_nnc_tensor_bind_symbol(tensor_arena, input, x);
	ccv_nnc_graph_run(graph, 0, TRAVERSE_FULL, 0, 0);
	const int lengths[] = {3, 67, 3, 67};
	for (int trial = 0; trial < 4; trial++)
	{
		const int length = lengths[trial];
		ccv_nnc_tensor_symbol_set(symbolic_graph, buffer, CPU_TENSOR_NHWC(32F, 1, length + 6, 2, 128));
		ccv_nnc_tensor_symbol_alias_set(symbolic_graph, suffix, DIM_ALLOC(0, length, 0, 0), DIM_ALLOC((length + 6) * 256, 256, 128, 1));
		REQUIRE_EQ(ccv_nnc_tensor_arena_reinit(tensor_arena, symbolic_graph), 0, "shrinking / restoring the prefix should reuse the arena");
		ccv_nnc_tensor_arena_clear_bindings(tensor_arena);
		ccv_nnc_tensor_t* const output = ccv_nnc_tensor_from_symbol(tensor_arena, buffer);
		ccv_nnc_cmd_exec(CMD_SET_FORWARD(-1), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(output), 0);
		ccv_nnc_tensor_bind_symbol(tensor_arena, input, x);
		ccv_nnc_graph_run(graph, 0, TRAVERSE_FULL, 0, 0);
		REQUIRE_ARRAY_EQ(float, output->data.f32 + length * 256, x->data.f32, 6 * 256, "writes should follow the current prefix offset after clearing bindings");
		for (int i = 0; i < length * 256; i++)
			REQUIRE_EQ(output->data.f32[i], -1, "the prefix should remain untouched");
	}
	ccv_nnc_tensor_free(x);
	ccv_nnc_graph_exec_arena_free(graph_exec_arena);
	ccv_nnc_tensor_arena_free(tensor_arena);
	ccv_nnc_graph_free(graph);
	ccv_nnc_symbolic_graph_free(symbolic_graph);
}

#include "case_main.h"
