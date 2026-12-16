#include "ccv.h"
#include "ccv_internal.h"
#include "nnc/ccv_nnc.h"
#include "nnc/ccv_nnc_easy.h"
#include "nnc/ccv_nnc_internal.h"
#include "ccv_nnc_ngram_lookup_internal.h"

// Each row of the table is head_dim E4M3FN bytes followed by head_dim / 32 E8M0 scales, one for each 32 values,
// as DeepSeek 4.1's Engram stores it. Each of the rows decodes its row of the table into head_dim values; a row
// outside the table decodes to zeros.
static int _ccv_nnc_ngram_lookup_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (input_size != 2 || output_size != 1)
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_tensor_view_t* const table = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const rows = (const ccv_nnc_tensor_view_t*)inputs[1];
	ccv_nnc_tensor_view_t* const embeddings = (ccv_nnc_tensor_view_t*)outputs[0];
	const int head_dim = cmd.info.ngram_lookup.head_dim;
	if (head_dim < 32 || (head_dim % 32) != 0)
		return CCV_NNC_EXEC_INVALID;
	const int datatype = embeddings->info.datatype;
	if (table->info.datatype != CCV_8U || rows->info.datatype != CCV_32S ||
		(datatype != CCV_32F && datatype != CCV_16F && datatype != CCV_16BF))
		return CCV_NNC_EXEC_INVALID;
	if (!CCV_IS_TENSOR_CONTIGUOUS(table) || !CCV_IS_TENSOR_CONTIGUOUS(rows) || !CCV_IS_TENSOR_CONTIGUOUS(embeddings))
		return CCV_NNC_EXEC_INVALID;
	const int row_bytes = head_dim + head_dim / 32;
	const int table_nd = ccv_nnc_tensor_nd(table->info.dim);
	const size_t N = ccv_nnc_tensor_count(rows->info);
	if (table_nd < 1 || table->info.dim[table_nd - 1] != row_bytes || ccv_nnc_tensor_count(embeddings->info) != N * head_dim)
		return CCV_NNC_EXEC_INVALID;
	const size_t total_rows = ccv_nnc_tensor_count(table->info) / row_bytes;
	const uint8_t* const table_data = table->data.u8;
	const int32_t* const rows_data = rows->data.i32;
	const size_t stride = (size_t)head_dim * CCV_GET_DATA_TYPE_SIZE(datatype);
	size_t i;
	for (i = 0; i < N; i++)
	{
		const int32_t row = rows_data[i];
		uint8_t* const output = embeddings->data.u8 + i * stride;
		if (row < 0 || (size_t)row >= total_rows)
			memset(output, 0, stride);
		else
			_ccv_nnc_ngram_lookup_decode(table_data + (size_t)row * row_bytes, head_dim, datatype, output);
	}
	return CCV_NNC_EXEC_SUCCESS;
}

static int _ccv_nnc_ngram_lookup_back(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	return CCV_NNC_EXEC_INVALID;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_NGRAM_LOOKUP_FORWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_8U | CCV_32S | CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_ngram_lookup_forw;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_NGRAM_LOOKUP_BACKWARD, CCV_NNC_BACKEND_CPU_REF)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_8U | CCV_32S | CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_ngram_lookup_back;
}
