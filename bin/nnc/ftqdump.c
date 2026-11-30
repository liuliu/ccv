// ftqdump <ckpt> <outdir> [external store]: lists every FTQ / FTQ-VR weight of a checkpoint in <outdir>/index.tsv and
// writes its CPU decode (FP16, whatever the base) as <outdir>/<name>.npy. Exits non-zero if any weight stored as FTQ
// does not read back as FTQ, does not decode or cannot be written.
//
// Two kinds of checkpoint are read, in one table, tensor by tensor:
// - ccv: the tensor's datatype column is an 8I_ROWWISE_X QX datatype with an FTQ / FTQ-VR format in its upper 32 bits
//   and the data is the blob (ccv_nnc_tensor_read reads and checks it).
// - Draw Things (s4nnc): the datatype column is the base (16F / 32F, nothing above it) and the upper 32 bits of the type
//   column are the s4nnc codec identifier: bits 0 - 27, without the codebook bits 25 - 27, are 0x8a1eaa + the ccv codec
//   + 0x100 w for the state window w = 0 or 1 (an L = 16 + 2 w bit window, format bits 26 - 27): 0x8a1eca ... 0x8a1f09
//   static rate and 0x8a1f0a ... 0x8a1f49 variable rate with the 16-bit window, 0x8a1fca ... 0x8a2049 the same with the
//   18-bit one. Codebook bits 7 (0x0e000000) mean an
//   inline codebook at the start of the data, P taken from its prefix; 1 - 6 (file-level codebooks) are rejected, and so
//   are the Hadamard bit (0x01000000), the bits s4nnc does not define (29 - 31) and any wider window (w = 2, 3). Bit 28 (0x10000000) means the data is a uint64 offset and a
//   uint64 length into the external store: the trailer of the checkpoint if bytes 60 - 63 of its file (big endian) name
//   one, else [external store] (default <ckpt>-tensordata). The bytes are then checked as ccv checks a raw blob.
//   Weights of other s4nnc codecs (ezm7, fpzip, zip, q4p ... and the other 8i codecs) are not FTQ and are skipped.
//
// index.tsv has a header line and then one tab-separated row per FTQ weight, in the order they are read (by name):
//   name        the tensor name
//   dims        "x"-joined, outermost first (64x1152x4096)
//   datatype    the base datatype, 16F or 32F
//   format      the whole in-memory 8I_ROWWISE_X format (the reserved field) as 0x%08x, inline bits 24 - 25 (and the
//               inline slot 255 in bits 16 - 23) and window bits 26 - 27 included
//   rate        n<n> for static rate (n50); vr<nm>: and the distinct tile row rates of off[] ascending, comma-separated,
//               for FTQ-VR (vr32:24,32,40)
//   window      the state window L in bits: 16, 18, 20 or 22
//   codebook    builtin, or inline:<P>:<crc32 as 8 lowercase hex>:<flags: 0 plain, 1 FOLD, 3 FOLD | COSET64>
//   blob_bytes  the bytes after any inline prefix, S + 2 rows
//   file        the .npy, relative to <outdir>
// A weight that fails has no row (the failure goes to stderr). Shapes off the FTQ rules (fewer than 2 dimensions, rows or
// row length not a multiple of 16) are reported before the tensor is read, as ccv_nnc_tensor_read asserts on them.
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
#include <3rdparty/sqlite3/sqlite3.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static uint32_t _ftqdump_u32(const uint8_t* const p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t _ftqdump_u64(const uint8_t* const p)
{
	return (uint64_t)_ftqdump_u32(p) | ((uint64_t)_ftqdump_u32(p + 4) << 32);
}

// The s4nnc identifier bits (nnc/Store.swift).
#define FTQDUMP_DT_EXTERNAL (0x10000000u)
#define FTQDUMP_DT_HADAMARD (0x01000000u)
#define FTQDUMP_DT_CODEBOOK_MASK (0x0e000000u)
#define FTQDUMP_DT_CODEBOOK_INLINE (0x0e000000u)
#define FTQDUMP_DT_CODEC_BASE (0x8a1eaau)
#define FTQDUMP_DT_UNDEFINED (0xe0000000u)

// The window stride of the s4nnc FTQ identifiers: 0x8a1eaa + codec + 0x100 w.
#define FTQDUMP_DT_WINDOW_STRIDE (0x100u)

// The ccv codec and state window (codec | w << 26, w = 0 or 1) of an s4nnc identifier if it names FTQ / FTQ-VR
// (codebook, Hadamard and external bits aside), else -1.
static int ftqdump_dt_codec(const uint32_t identifier)
{
	const uint32_t code = identifier & 0x0fffffffu & ~FTQDUMP_DT_CODEBOOK_MASK & ~FTQDUMP_DT_HADAMARD;
	if (code < FTQDUMP_DT_CODEC_BASE)
		return -1;
	const uint32_t window = (code - FTQDUMP_DT_CODEC_BASE) / FTQDUMP_DT_WINDOW_STRIDE;
	const int codec = (int)((code - FTQDUMP_DT_CODEC_BASE) % FTQDUMP_DT_WINDOW_STRIDE);
	if (window > 1 || !ccv_nnc_8i_rowwise_x_is_ftq_any(codec))
		return -1;
	return codec | (int)(window << CCV_NNC_QX_8I_ROWWISE_FTQ_WINDOW_SHIFT);
}

// The in-memory ccv format of an s4nnc FTQ identifier whose data starts at data (size bytes), or -1: the codec and the
// state window, and for codebook bits 7 the inline codebook bits for the P in the prefix (offset 8). File-level codebook
// ids 1 - 6, the Hadamard bit and a bad P are rejected.
static int ftqdump_dt_format(const uint32_t identifier, const uint8_t* const data, const size_t size)
{
	const int codec = ftqdump_dt_codec(identifier);
	if (codec < 0 || (identifier & (FTQDUMP_DT_HADAMARD | FTQDUMP_DT_UNDEFINED)))
		return -1;
	const uint32_t codebook = identifier & FTQDUMP_DT_CODEBOOK_MASK;
	if (!codebook)
		return codec;
	if (codebook != FTQDUMP_DT_CODEBOOK_INLINE || !data || size < CCV_NNC_CODEBOOK_HEADER_SIZE)
		return -1;
	const uint32_t entries = _ftqdump_u32(data + 8);
	if (entries != 512 && entries != 1024 && entries != 2048)
		return -1;
	return ccv_nnc_8i_rowwise_x_with_inline_codebook(codec, (int)entries);
}

typedef struct {
	const char* ckpt;
	const char* external; // The external store file, or 0.
	uint64_t trailer; // The trailer offset in ckpt, or 0.
	const char* name;
	int failed; // The decode callback sets it and says why on stderr.
	int format; // The in-memory format it read.
} ftqdump_dt_t;

// Whether dim[0 .. nd) is a shape an FTQ weight may have: at least 2 dimensions, all positive, rows and row length
// multiples of 16. Writes the element count and row length.
static int ftqdump_shape_ok(const int* const dim, const int nd, size_t* const count_out, size_t* const row_length_out)
{
	if (nd < 2 || nd > CCV_NNC_MAX_DIM_ALLOC)
		return 0;
	size_t count = 1;
	int i;
	for (i = 0; i < nd; i++)
	{
		if (dim[i] <= 0 || count > SIZE_MAX / (size_t)dim[i])
			return 0;
		count *= (size_t)dim[i];
	}
	const size_t row_length = (size_t)dim[nd - 1];
	if (row_length % 16 != 0 || (count / row_length) % 16 != 0)
		return 0;
	*count_out = count, *row_length_out = row_length;
	return 1;
}

// The trailer offset of a Draw Things trailer store (bytes 60 - 63 of the file, big endian), or 0.
static uint64_t ftqdump_trailer_offset(const char* const path)
{
	FILE* const f = fopen(path, "rb");
	if (!f)
		return 0;
	uint8_t header[64];
	const int ok = fread(header, 1, 64, f) == 64;
	const uint32_t offset = ok ? ((uint32_t)header[60] << 24) | ((uint32_t)header[61] << 16) | ((uint32_t)header[62] << 8) | header[63] : 0;
	long size = 0;
	if (ok && fseek(f, 0, SEEK_END) == 0)
		size = ftell(f);
	fclose(f);
	return offset >= 100 && size > 0 && (uint64_t)offset <= (uint64_t)size ? offset : 0;
}

// length bytes at offset of path, at most limit bytes and never past the end of the file.
static uint8_t* ftqdump_read_at(const char* const path, const uint64_t offset, const uint64_t length, const uint64_t limit)
{
	struct stat st;
	if (length > limit || stat(path, &st) != 0 || st.st_size < 0 || offset > (uint64_t)st.st_size || length > (uint64_t)st.st_size - offset)
		return 0;
	FILE* const f = fopen(path, "rb");
	if (!f)
		return 0;
	uint8_t* const bytes = (uint8_t*)ccmalloc(length ? length : 1);
	const int ok = fseeko(f, (off_t)offset, SEEK_SET) == 0 && fread(bytes, 1, length, f) == length;
	fclose(f);
	if (!ok)
	{
		ccfree(bytes);
		return 0;
	}
	return bytes;
}

// ccv_nnc_tensor_read calls this with the stored data of a weight that has an identifier (all of its parts). It makes
// the 8I_ROWWISE_X tensor from an s4nnc FTQ identifier with the checks ccv runs on a raw blob, or sets failed (ccv then
// falls back to a float tensor, which the caller drops).
static int ftqdump_dt_decode(const void* const data, const size_t data_size, const int datatype, const int* const dimensions, const int dimension_count, const unsigned int identifier, void* const context, const ccv_nnc_tensor_param_t tensor_params, ccv_nnc_tensor_t** const tensor_out, void* const decoded, size_t* const decoded_size)
{
	ftqdump_dt_t* const dt = (ftqdump_dt_t*)context;
	dt->failed = 1;
	if (*tensor_out || decoded || dimension_count < 1)
	{
		fprintf(stderr, "%s: unexpected read call\n", dt->name);
		return 0;
	}
	size_t count, row_length;
	if (!ftqdump_shape_ok(dimensions, dimension_count, &count, &row_length))
	{
		fprintf(stderr, "%s: the shape is off the FTQ rules\n", dt->name);
		return 0;
	}
	const int codec = ftqdump_dt_codec(identifier);
	if (codec < 0)
	{
		fprintf(stderr, "%s: s4nnc identifier 0x%08x names no FTQ format ccv reads\n", dt->name, identifier);
		return 0;
	}
	// Static-rate FTQ has an FP16 or an FP32 base; variable rate FP16 only (as ccv_nnc_tensor_read).
	if (datatype != CCV_16F && (datatype != CCV_32F || ccv_nnc_8i_rowwise_x_is_ftq_vr(codec)))
	{
		fprintf(stderr, "%s: base datatype 0x%x\n", dt->name, datatype);
		return 0;
	}
	// The most bytes the weight can take: its blob and the largest inline codebook.
	ccv_nnc_tensor_param_t plain = tensor_params;
	plain.datatype = datatype;
	const uint64_t limit = ccv_nnc_tensor_data_size_without_padding(ccv_nnc_tensor_8i_rowwise_x(plain, codec)) + 128 + 2 * 2048;
	const uint8_t* bytes = (const uint8_t*)data;
	size_t size = data_size;
	uint8_t* external = 0;
	if (identifier & FTQDUMP_DT_EXTERNAL)
	{
		if (data_size < 16)
		{
			fprintf(stderr, "%s: external data reference of %zu bytes\n", dt->name, data_size);
			return 0;
		}
		const uint64_t offset = _ftqdump_u64(bytes), length = _ftqdump_u64(bytes + 8);
		const char* const path = dt->trailer ? dt->ckpt : dt->external;
		if (!path || (dt->trailer && offset > UINT64_MAX - dt->trailer) || !(external = ftqdump_read_at(path, dt->trailer + offset, length, limit)))
		{
			fprintf(stderr, "%s: cannot read %llu bytes at %llu of the %s\n", dt->name, (unsigned long long)length, (unsigned long long)offset, dt->trailer ? "trailer" : path ? path : "external store (none found)");
			return 0;
		}
		bytes = external, size = length;
	}
	int ok = 0;
	const int format = ftqdump_dt_format(identifier, bytes, size);
	if (format < 0)
		fprintf(stderr, "%s: s4nnc identifier 0x%08x names no FTQ format ccv reads\n", dt->name, identifier);
	else {
		ccv_nnc_tensor_param_t params = tensor_params;
		params.datatype = datatype;
		const ccv_nnc_tensor_param_t rowwise = ccv_nnc_tensor_8i_rowwise_x(params, format);
		const size_t prefix = ccv_nnc_8i_rowwise_x_inline_codebook_size(format);
		// The checks ccv runs on a raw FTQ blob: the inline codebook resolved with its flags, then the whole blob after it.
		const int resolved = prefix ? ccv_nnc_8i_rowwise_x_resolve_inline(bytes, size, format) : format;
		const int check_format = resolved < 0 ? -1 : ccv_nnc_codebook_with_slot(format & ~CCV_NNC_QX_8I_ROWWISE_CODEBOOK_INLINE_MASK, ccv_nnc_codebook_slot_of(resolved));
		if (resolved < 0)
			fprintf(stderr, "%s: format 0x%08x: the inline codebook prefix is broken\n", dt->name, (uint32_t)format);
		else if (size != ccv_nnc_tensor_data_size_without_padding(rowwise))
			fprintf(stderr, "%s: format 0x%08x: %zu bytes stored, %zu expected\n", dt->name, (uint32_t)format, size, ccv_nnc_tensor_data_size_without_padding(rowwise));
		else if (ccv_nnc_8i_rowwise_x_is_ftq_vr(format) ? ccv_nnc_8i_rowwise_x_ftq_vr_check(bytes + prefix, size - prefix, check_format, count / row_length, row_length, 0) != 0 : ccv_nnc_8i_rowwise_x_ftq_load_check(bytes + prefix, size - prefix, check_format, count / row_length, row_length) != 0)
			fprintf(stderr, "%s: format 0x%08x: the blob fails the load checks\n", dt->name, (uint32_t)format);
		else {
			*tensor_out = ccv_nnc_tensor_new(0, rowwise, 0);
			memcpy((*tensor_out)->data.u8, bytes, size);
			*decoded_size = size;
			dt->failed = 0;
			dt->format = format;
			ok = 1;
		}
	}
	if (external)
		ccfree(external);
	return ok;
}

// NPY v1.0 of count FP16 values, C order, shape dim[0 .. nd).
static int _ftqdump_write_npy(const char* const path, const int* const dim, const int nd, const uint16_t* const data, const size_t count)
{
	FILE* const f = fopen(path, "wb");
	if (!f)
		return -1;
	char header[256];
	int len = snprintf(header, sizeof(header), "{'descr': '<f2', 'fortran_order': False, 'shape': (");
	int i;
	for (i = 0; i < nd; i++)
		len += snprintf(header + len, sizeof(header) - len, "%s%d", i ? ", " : "", dim[i]);
	if (nd == 1)
		len += snprintf(header + len, sizeof(header) - len, ",");
	len += snprintf(header + len, sizeof(header) - len, "), }");
	// Pad with spaces and a newline so the data starts on a multiple of 64 bytes.
	const int total = (10 + len + 1 + 63) & ~63;
	const int header_len = total - 10;
	memset(header + len, ' ', header_len - 1 - len);
	header[header_len - 1] = '\n';
	const uint8_t magic[10] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (uint8_t)(header_len & 0xff), (uint8_t)(header_len >> 8) };
	const int ok = fwrite(magic, 1, 10, f) == 10 && fwrite(header, 1, header_len, f) == (size_t)header_len && fwrite(data, sizeof(uint16_t), count, f) == count;
	return fclose(f) == 0 && ok ? 0 : -1;
}

static int ftqdump_is_ftq_datatype(const int datatype, const int reserved)
{
	return CCV_GET_DATA_TYPE(datatype) == CCV_QX && (datatype & 0xf00) == CCV_NNC_QX_8I_ROWWISE_X && ccv_nnc_8i_rowwise_x_is_ftq_any(reserved);
}

int main(int argc, char** argv)
{
	if (argc != 3 && argc != 4)
	{
		fprintf(stderr, "usage: %s <ckpt> <outdir> [external store, default <ckpt>-tensordata]\n", argv[0]);
		return 2;
	}
	ccv_nnc_init();
	sqlite3* conn = 0;
	if (sqlite3_open_v2(argv[1], &conn, SQLITE_OPEN_READONLY, 0) != SQLITE_OK)
	{
		fprintf(stderr, "cannot open %s\n", argv[1]);
		return 1;
	}
	char path[4096];
	char external[4096];
	ftqdump_dt_t dt = { .ckpt = argv[1], .trailer = ftqdump_trailer_offset(argv[1]) };
	if (argc == 4)
		dt.external = argv[3];
	else {
		struct stat st;
		snprintf(external, sizeof(external), "%s-tensordata", argv[1]);
		if (stat(external, &st) == 0)
			dt.external = external;
	}
	const ccv_nnc_tensor_io_option_t dt_options = { .decode = ftqdump_dt_decode, .context = &dt };
	snprintf(path, sizeof(path), "%s/index.tsv", argv[2]);
	FILE* const index = fopen(path, "w");
	if (!index)
	{
		fprintf(stderr, "cannot write %s\n", path);
		sqlite3_close(conn);
		return 1;
	}
	fprintf(index, "name\tdims\tdatatype\tformat\trate\twindow\tcodebook\tblob_bytes\tfile\n");
	sqlite3_stmt* stmt = 0;
	if (sqlite3_prepare_v2(conn, "SELECT name, type, datatype, dim FROM tensors ORDER BY name", -1, &stmt, 0) != SQLITE_OK)
	{
		fprintf(stderr, "%s has no tensors table\n", argv[1]);
		fclose(index);
		sqlite3_close(conn);
		return 1;
	}
	char** files = 0; // Sanitized names written so far, to keep them apart.
	int file_count = 0, failures = 0, step;
	while ((step = sqlite3_step(stmt)) == SQLITE_ROW)
	{
		const char* const name = (const char*)sqlite3_column_text(stmt, 0);
		const uint32_t identifier = (uint32_t)((sqlite3_column_int64(stmt, 1) >> 32) & 0xffffffff);
		const sqlite_int64 mix = sqlite3_column_int64(stmt, 2);
		const int datatype = (int)(mix & 0xffffffff), reserved = (int)((mix >> 32) & 0xffffffff);
		// The stored format (or the s4nnc identifier) decides; a failed read must not hide the tensor.
		const int ccv_ftq = ftqdump_is_ftq_datatype(datatype, reserved);
		const int dt_ftq = !ccv_ftq && identifier && CCV_GET_DATA_TYPE(datatype) != CCV_QX && ftqdump_dt_codec(identifier) >= 0;
		if (!name || (!ccv_ftq && !dt_ftq))
			continue;
		// A ccv FTQ weight is its blob: one an identifier codec encoded is not, and ftqdump has no decoder for it.
		if (ccv_ftq && identifier != 0)
		{
			fprintf(stderr, "%s: stored as FTQ format 0x%08x but encoded by codec 0x%08x, which ftqdump does not decode\n", name, (uint32_t)reserved, identifier);
			++failures;
			continue;
		}
		// The shape first: ccv_nnc_tensor_read asserts on one off the tile grid.
		{
			int dim[CCV_NNC_MAX_DIM_ALLOC] = { 0 };
			const void* const dim_blob = sqlite3_column_blob(stmt, 3);
			const int dim_bytes = sqlite3_column_bytes(stmt, 3);
			if (dim_blob && dim_bytes > 0)
				memcpy(dim, dim_blob, ccv_min(sizeof(dim), (size_t)dim_bytes));
			size_t count, row_length;
			if (!ftqdump_shape_ok(dim, ccv_nnc_tensor_nd(dim), &count, &row_length))
			{
				fprintf(stderr, "%s: stored as FTQ but its shape is off the FTQ rules (2 or more dimensions, rows and row length multiples of 16)\n", name);
				++failures;
				continue;
			}
		}
		ccv_nnc_tensor_t* tensor = 0;
		dt.name = name, dt.failed = 0, dt.format = -1;
		const int result = ccv_nnc_tensor_read(conn, name, dt_ftq ? &dt_options : 0, CCV_NNC_TENSOR_READ_CPU_MEMORY, 0, &tensor);
		if (result != CCV_IO_FINAL || !tensor || dt.failed)
		{
			if (dt_ftq)
				fprintf(stderr, "%s: stored with s4nnc identifier 0x%08x but the read fails\n", name, identifier);
			else
				fprintf(stderr, "%s: stored as FTQ format 0x%08x but the read fails\n", name, (uint32_t)reserved);
			++failures;
			if (tensor)
				ccv_nnc_tensor_free(tensor);
			continue;
		}
		const ccv_nnc_tensor_param_t info = tensor->info;
		if (!ftqdump_is_ftq_datatype(info.datatype, info.reserved) || (dt_ftq && info.reserved != dt.format))
		{
			fprintf(stderr, "%s: stored as FTQ but reads back as datatype 0x%x reserved 0x%08x\n", name, info.datatype, (uint32_t)info.reserved);
			++failures;
			ccv_nnc_tensor_free(tensor);
			continue;
		}
		const int nd = ccv_nnc_tensor_nd(info.dim);
		if (nd < 2)
		{
			fprintf(stderr, "%s: reads back with %d dimensions\n", name, nd);
			++failures;
			ccv_nnc_tensor_free(tensor);
			continue;
		}
		const size_t count = ccv_nnc_tensor_count(info);
		const size_t row_length = info.dim[nd - 1];
		const size_t size = ccv_nnc_tensor_data_size_without_padding(info);
		const size_t prefix = ccv_nnc_8i_rowwise_x_inline_codebook_size(info.reserved);
		const uint8_t* const data = tensor->data.u8;
		char dims[128] = "", rate[256] = "", codebook[96] = "builtin";
		int i, len = 0;
		for (i = 0; i < nd; i++)
			len += snprintf(dims + len, sizeof(dims) - len, "%s%d", i ? "x" : "", info.dim[i]);
		if (ccv_nnc_8i_rowwise_x_is_ftq_vr(info.reserved))
		{
			// The rates of the tile rows, from the offsets at the start of the blob (the read has checked them).
			const uint64_t mask = ccv_nnc_8i_rowwise_x_ftq_vr_level_mask(data + prefix, count / row_length / 16, row_length / 16);
			len = snprintf(rate, sizeof(rate), "vr%d:", ccv_nnc_8i_rowwise_x_ftq_vr_rate(info.reserved));
			const int first = len;
			for (i = 0; i <= 40; i++)
				if ((mask >> i) & 1)
					len += snprintf(rate + len, sizeof(rate) - len, "%s%d", len > first ? "," : "", 8 + 2 * i);
			if (!mask)
			{
				fprintf(stderr, "%s: format 0x%08x reads but its tile row offsets name no rates\n", name, (uint32_t)info.reserved);
				++failures;
				ccv_nnc_tensor_free(tensor);
				continue;
			}
		} else
			snprintf(rate, sizeof(rate), "n%d", ccv_nnc_8i_rowwise_x_ftq_rate(info.reserved));
		if (prefix)
		{
			const uint32_t entries = _ftqdump_u32(data + 8);
			snprintf(codebook, sizeof(codebook), "inline:%u:%08x:%u", entries, _ftqdump_u32(data + 12), _ftqdump_u32(data + 16 + 2 * (size_t)entries));
		}
		const int base = (info.datatype & 0xff) << 12;
		uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * count);
		if (ccv_nnc_dequantize_8i_rowwise_x(data, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, row_length, info.reserved, out, count) != 0)
		{
			fprintf(stderr, "%s: the CPU decode of format 0x%08x fails\n", name, (uint32_t)info.reserved);
			++failures;
		} else {
			char file[1024];
			snprintf(file, sizeof(file), "%s", name);
			for (i = 0; file[i]; i++)
				if (!((file[i] >= 'A' && file[i] <= 'Z') || (file[i] >= 'a' && file[i] <= 'z') || (file[i] >= '0' && file[i] <= '9') || file[i] == '.' || file[i] == '_' || file[i] == '-'))
					file[i] = '_';
			// At most 200 bytes, so the name with a "__N" suffix and ".npy" stays within a file name (255 bytes) and a long
			// name cannot keep colliding with itself.
			if (strlen(file) > 200)
				file[200] = 0;
			const size_t stem = strlen(file);
			int k, n = 1;
			for (k = 0; k < file_count; k++)
				if (strcmp(files[k], file) == 0)
				{
					snprintf(file + stem, sizeof(file) - stem, "__%d", ++n);
					k = -1; // Check the new name from the start.
				}
			files = (char**)ccrealloc(files, sizeof(char*) * (file_count + 1));
			files[file_count++] = strdup(file);
			snprintf(path, sizeof(path), "%s/%s.npy", argv[2], file);
			if (_ftqdump_write_npy(path, info.dim, nd, out, count) != 0)
			{
				fprintf(stderr, "%s: cannot write %s\n", name, path);
				++failures;
			} else
				fprintf(index, "%s\t%s\t%s\t0x%08x\t%s\t%d\t%s\t%zu\t%s.npy\n", name, dims, base == CCV_32F ? "32F" : base == CCV_16F ? "16F" : "?", (uint32_t)info.reserved, rate, 16 + 2 * ccv_nnc_8i_rowwise_x_ftq_window(info.reserved), codebook, size - prefix, file);
		}
		ccfree(out);
		ccv_nnc_tensor_free(tensor);
	}
	if (step != SQLITE_DONE)
	{
		fprintf(stderr, "reading the tensors of %s stops with sqlite error %d (%s)\n", argv[1], step, sqlite3_errmsg(conn));
		++failures;
	}
	sqlite3_finalize(stmt);
	sqlite3_close(conn);
	if (fclose(index) != 0)
	{
		fprintf(stderr, "cannot write %s/index.tsv\n", argv[2]);
		++failures;
	}
	int i;
	for (i = 0; i < file_count; i++)
		free(files[i]);
	if (files)
		ccfree(files);
	if (failures)
		fprintf(stderr, "%d FTQ tensor(s) failed\n", failures);
	return failures ? 1 : 0;
}
