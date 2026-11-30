#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
#include <nnc/ccv_nnc_codebook.h>
#include <nnc/mps/ccv_nnc_mps.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <nnc/ccv_nnc_trellis_builtin_table.inc>
#include "trellis_table_alt.inc"
#include "3rdparty/sqlite3/sqlite3.h"

// FTQ (CCV_NNC_QX_8I_ROWWISE_FTQ_N16). The reference below lays tiles out by adding up tile lengths and decodes a
// tile from the spec (128 pairs, pair j reads the 16-bit LSB-first window ending at floor((j + 1) T / 128), wrapping
// inside the tile), independently of the codec and the kernels. Any bit string is a valid code, so codes are random
// bytes.

TEST_SETUP()
{
	ccv_nnc_init();
}

static uint32_t ftq_rng_next(uint32_t* const state)
{
	uint32_t x = *state;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*state = x;
	return x;
}

static ccv_nnc_tensor_param_t ftq_params(const int type, const int rows, const int cols)
{
	ccv_nnc_tensor_param_t params = {
		.type = type,
		.format = CCV_TENSOR_FORMAT_NHWC,
		.datatype = CCV_16F,
		.dim = { rows, cols, 0 },
	};
	return params;
}

static int ftq_format(const int n)
{
	return CCV_NNC_QX_8I_ROWWISE_FTQ_BLOCK_FIRST + (n - 8) / 2;
}

// Start bit and length of every tile (tile row major), by summing lengths: every tile has high (16 n) bits.
static void ftq_ref_layout(const int rows, const int cols, const uint32_t high, uint64_t* const starts, uint32_t* const lengths)
{
	const uint64_t count = (uint64_t)rows / 16 * (cols / 16);
	uint64_t bit = 0, t;
	for (t = 0; t < count; t++)
	{
		starts[t] = bit;
		lengths[t] = high;
		bit += high;
	}
}

static void ftq_ref_decode_matrix(const uint8_t* const code, const int rows, const int cols, const uint32_t high, const int8_t* const table, const int log2_entries, int8_t* const q8)
{
	const uint64_t count = (uint64_t)rows * cols / 256;
	uint64_t* const starts = (uint64_t*)ccmalloc(sizeof(uint64_t) * count);
	uint32_t* const lengths = (uint32_t*)ccmalloc(sizeof(uint32_t) * count);
	ftq_ref_layout(rows, cols, high, starts, lengths);
	const int strips = cols / 16;
	uint64_t t;
	for (t = 0; t < count; t++)
	{
		const uint64_t start = starts[t];
		const uint64_t T = lengths[t];
		int j, b;
		for (j = 0; j < 128; j++)
		{
			const uint64_t end = (uint64_t)(j + 1) * T / 128;
			uint32_t state = 0;
			for (b = 0; b < 16; b++)
			{
				const uint64_t p = start + (end + T - 16 + b) % T;
				state |= (uint32_t)((code[p >> 3] >> (p & 7)) & 1) << b;
			}
			const uint32_t k = (state * 0x83DCD12Du) >> (32 - log2_entries);
			const int row = (int)(t / strips) * 16 + j / 8;
			const int col = (int)(t % strips) * 16 + 2 * (j % 8);
			q8[(size_t)row * cols + col] = table[2 * k];
			q8[(size_t)row * cols + col + 1] = table[2 * k + 1];
		}
	}
	ccfree(lengths);
	ccfree(starts);
}

// A static-rate FTQ blob: random code bits from byte 0, zero padding, random FP16 scales.
static void ftq_fill(uint8_t* const data, const size_t size, const int format, const int rows, const int cols, uint32_t seed)
{
	const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
	memset(data, 0, size);
	size_t i;
	for (i = 0; i < schedule.code_bits / 8; i++)
		data[i] = (uint8_t)(ftq_rng_next(&seed) >> 24);
	float* const scales = (float*)ccmalloc(sizeof(float) * rows);
	int r;
	for (r = 0; r < rows; r++)
		scales[r] = (float)((ftq_rng_next(&seed) >> 8) & 0xffff) / 65536.0f * 0.02f + 1e-4f;
	ccv_float_to_half_precision(scales, (uint16_t*)(data + schedule.scale_offset), rows);
	ccfree(scales);
}

// (rows, cols, n): small grids (32 x 256 n16, 272 x 256 n16, a single tile row 16 x 256 n16 and 16 x 4352 n32),
// odd word counts per tile (n18, n = 2 * 9 words), n24, the real 0.8B / 4B projection sizes at n20, rates 36 - 48,
// the rates above 3 bpw (n56, n64; the lane windows span more than 64 bits) and every rate above 4 bpw (n66 - n88, tiles
// of 1056 - 1408 bits; n70, n78 and n86 have an odd word count per tile).
static const int ftq_cases[][3] = {
	{ 32, 256, 16 }, { 272, 256, 16 }, { 16, 256, 16 }, { 16, 4352, 32 }, { 48, 768, 18 }, { 64, 1024, 24 }, { 528, 1024, 20 }, { 3584, 1024, 20 }, { 9216, 2560, 20 },
	// Rates above TMCQ's (to 3 bpw, tiles to 768 bits).
	{ 528, 1024, 36 }, { 64, 1024, 40 }, { 9216, 2560, 36 }, { 9216, 2560, 40 }, { 9216, 2560, 48 }, { 16, 4352, 48 },
	// Above 3 bpw (tiles of 800 - 1024 bits).
	{ 272, 512, 50 }, { 48, 768, 54 }, { 3584, 1024, 56 }, { 9216, 2560, 56 }, { 528, 1024, 62 }, { 3584, 1024, 64 }, { 9216, 2560, 64 }, { 16, 4352, 64 },
	// Above 4 bpw (tiles of 1056 - 1408 bits).
	{ 272, 512, 66 }, { 48, 768, 68 }, { 528, 1024, 70 }, { 64, 1024, 72 }, { 9216, 2560, 72 }, { 16, 4352, 74 }, { 48, 768, 76 },
	{ 272, 512, 78 }, { 528, 1024, 80 }, { 48, 768, 82 }, { 64, 1024, 84 }, { 272, 512, 86 }, { 3584, 1024, 88 }, { 9216, 2560, 88 }, { 16, 4352, 88 },
};

TEST_CASE("ftq schedule has full word-aligned tiles and the TMCQ layout at n <= 32")
{
	int c;
	for (c = 0; c < (int)(sizeof(ftq_cases) / sizeof(ftq_cases[0])); c++)
	{
		const int rows = ftq_cases[c][0], cols = ftq_cases[c][1], n = ftq_cases[c][2];
		const int format = ftq_format(n);
		const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
		const size_t size = ccv_nnc_8i_rowwise_x_data_size(format, CCV_16F, (size_t)rows * cols, cols);
		const uint64_t tiles = (uint64_t)rows / 16 * (cols / 16);
		REQUIRE_EQ(schedule.tile_bits, 16u * n, "case %d tile_bits is 16 n", c);
		REQUIRE_EQ(schedule.code_bits, tiles * 16 * n, "case %d code bits", c);
		REQUIRE_EQ(schedule.scale_offset, (tiles * 2 * n + 127) & ~(uint64_t)127, "case %d scale offset", c);
		REQUIRE_EQ(size, (size_t)schedule.scale_offset + 2 * rows, "case %d size", c);
		if (n <= 32)
		{
			// No header: an FP16 FTQ_N<n> blob has the size of TMCQ_N<n>, code and FP16 scales.
			const int tmcq = CCV_NNC_QX_8I_ROWWISE_TMCQ_N16 + (n - 16) / 2;
			const size_t tmcq_size = ccv_nnc_8i_rowwise_x_data_size(tmcq, CCV_16F, (size_t)rows * cols, cols);
			REQUIRE_EQ(size, tmcq_size, "case %d size is TMCQ's", c);
		}
		const uint64_t count = schedule.tile_count;
		uint64_t* const starts = (uint64_t*)ccmalloc(sizeof(uint64_t) * count);
		uint32_t* const lengths = (uint32_t*)ccmalloc(sizeof(uint32_t) * count);
		ftq_ref_layout(rows, cols, schedule.tile_bits, starts, lengths);
		REQUIRE_EQ(starts[count - 1] + lengths[count - 1], schedule.code_bits, "case %d tiles fill the code", c);
		uint64_t t, misaligned = 0;
		for (t = 0; t < count; t++)
			misaligned += starts[t] % 32 != 0;
		REQUIRE_EQ((int)misaligned, 0, "case %d every tile starts on a 32-bit word", c);
		ccfree(lengths);
		ccfree(starts);
	}
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(CCV_NNC_QX_8I_ROWWISE_FTQ_N20, CCV_32F, 16 * 256, 256), 0, "FTQ is FP16 only");
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_BLOCK_FIRST, 32, "the static-rate FTQ block starts at 32");
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_BLOCK_LAST, 95, "and ends at 95");
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_BLOCK_FIRST, 96, "the variable-rate FTQ block starts at 96");
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_BLOCK_LAST, 159, "and ends at 159");
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_N16, 36, "FTQ codec ids are 32 + (n - 8) / 2");
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_N64, 60, "FTQ codec ids are 32 + (n - 8) / 2");
	REQUIRE(!ccv_nnc_8i_rowwise_x_is_ftq(CCV_NNC_QX_8I_ROWWISE_FTQ_BLOCK_FIRST) && !ccv_nnc_8i_rowwise_x_is_ftq(CCV_NNC_QX_8I_ROWWISE_FTQ_N16 - 1), "n8 .. n14 are not open");
	REQUIRE_EQ(ftq_format(66), 61, "n66 follows n64");
	REQUIRE_EQ(ftq_format(88), 72, "n88 is 72, as QuantStar's ftq_n88");
	int open_n;
	for (open_n = 16; open_n <= 88; open_n += 2)
		REQUIRE(ccv_nnc_8i_rowwise_x_is_ftq(ftq_format(open_n)) && ccv_nnc_8i_rowwise_x_ftq_rate(ftq_format(open_n)) == open_n, "n%d is open", open_n);
	REQUIRE(!ccv_nnc_8i_rowwise_x_is_ftq(ftq_format(90)) && !ccv_nnc_8i_rowwise_x_is_ftq(CCV_NNC_QX_8I_ROWWISE_FTQ_BLOCK_LAST), "n90 .. n134 are not open");
	REQUIRE(!ccv_nnc_8i_rowwise_x_is_tiled(CCV_NNC_QX_8I_ROWWISE_TMCQ_N32 + 1), "code 31 is empty");
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_rate(CCV_NNC_QX_8I_ROWWISE_FTQ_N50), 50, "n50");
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_rate(CCV_NNC_QX_8I_ROWWISE_FTQ_N64), 64, "n64");
}

TEST_CASE("cpu ftq decode matches the reference with the built-in and a registered table")
{
	// A registered 1024-pair table (its slot in the format).
	int8_t* const big = (int8_t*)ccmalloc(2048);
	uint32_t seed = 0xc0ffeeu;
	int i;
	for (i = 0; i < 2048; i++)
		big[i] = (int8_t)((int)(ftq_rng_next(&seed) % 255) - 127);
	const int slot = ccv_nnc_codebook_register(big, 1024);
	REQUIRE(slot >= 1, "the 1024-pair table registers");
	static const int cases[][3] = { { 32, 256, 16 }, { 272, 256, 16 }, { 48, 768, 18 }, { 64, 1024, 24 }, { 528, 1024, 20 }, { 528, 1024, 40 }, { 9216, 2560, 48 },
		{ 48, 768, 66 }, { 528, 1024, 72 }, { 272, 512, 80 }, { 64, 1024, 86 }, { 528, 1024, 88 } };
	int c, which;
	for (c = 0; c < (int)(sizeof(cases) / sizeof(cases[0])); c++)
		for (which = 0; which < 2; which++)
		{
			const int rows = cases[c][0], cols = cases[c][1], n = cases[c][2];
			const int format = ftq_format(n) | (which ? (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT) : 0);
			ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
			const size_t size = ccv_nnc_tensor_data_size_without_padding(hq->info);
			ftq_fill(hq->data.u8, size, format, rows, cols, 0x1700u + c);
			const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
			int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
			ftq_ref_decode_matrix(hq->data.u8, rows, cols, schedule.tile_bits, which ? big : ccv_nnc_trellis_builtin_table, which ? 10 : 9, q8);
			float* const scales = (float*)ccmalloc(sizeof(float) * rows);
			ccv_half_precision_to_float((uint16_t*)(hq->data.u8 + schedule.scale_offset), scales, rows);
			uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
			ccv_nnc_dequantize_8i_rowwise_x(hq->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, out, (size_t)rows * cols);
			size_t k, mismatches = 0;
			for (k = 0; k < (size_t)rows * cols; k++)
			{
				const float v = (float)q8[k] * scales[k / cols];
				uint16_t e;
				ccv_float_to_half_precision(&v, &e, 1);
				mismatches += out[k] != e;
			}
			REQUIRE_EQ((int)mismatches, 0, "FTQ %dx%d n%d %s table CPU decode", rows, cols, n, which ? "registered" : "built-in");
			ccfree(out);
			ccfree(scales);
			ccfree(q8);
			ccv_nnc_tensor_free(hq);
		}
	ccfree(big);
}

// One rejection case: a valid FTQ blob (528 x 1024 n20, a registered 1024-pair table), with `mutate` applied, must
// make the CPU decode return -1.
typedef void (*ftq_mutation_f)(uint8_t* const data, const ccv_nnc_8i_rowwise_x_ftq_schedule_t* const schedule, int* const format, const int slot);

static void ftq_unregistered_slot(uint8_t* const d, const ccv_nnc_8i_rowwise_x_ftq_schedule_t* const s, int* const f, const int slot) { *f = ccv_nnc_codebook_with_slot(*f, 250); }
static void ftq_inline_slot(uint8_t* const d, const ccv_nnc_8i_rowwise_x_ftq_schedule_t* const s, int* const f, const int slot) { *f = ccv_nnc_codebook_with_slot(*f, 255); }
static void ftq_first_padding(uint8_t* const d, const ccv_nnc_8i_rowwise_x_ftq_schedule_t* const s, int* const f, const int slot) { d[s->code_bits / 8] = 1; }
static void ftq_last_padding(uint8_t* const d, const ccv_nnc_8i_rowwise_x_ftq_schedule_t* const s, int* const f, const int slot) { d[s->scale_offset - 1] = 0x80; }
static void ftq_negative_scale(uint8_t* const d, const ccv_nnc_8i_rowwise_x_ftq_schedule_t* const s, int* const f, const int slot)
{
	d[s->scale_offset + 1] |= 0x80;
}
static void ftq_infinite_scale(uint8_t* const d, const ccv_nnc_8i_rowwise_x_ftq_schedule_t* const s, int* const f, const int slot)
{
	d[s->scale_offset + 2] = 0x00;
	d[s->scale_offset + 3] = 0x7c;
}
static void ftq_hadamard(uint8_t* const d, const ccv_nnc_8i_rowwise_x_ftq_schedule_t* const s, int* const f, const int slot) { *f |= CCV_NNC_QX_8I_ROWWISE_HADAMARD_256; }

TEST_CASE("cpu ftq decode rejects every broken container, also without asserts")
{
	int8_t* const big = (int8_t*)ccmalloc(2048);
	uint32_t seed = 0xbadu;
	int i;
	for (i = 0; i < 2048; i++)
		big[i] = (int8_t)((int)(ftq_rng_next(&seed) % 255) - 127);
	const int slot = ccv_nnc_codebook_register(big, 1024);
	REQUIRE(slot >= 1, "the table registers");
	// 33 x 48 n18 tiles end 64 bytes short of 128, so the code has padding after it, and K = 768 takes H256.
	const int rows = 528, cols = 768, n = 18;
	const int base = ftq_format(n) | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT);
	const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(base, rows, cols);
	REQUIRE(schedule.code_bits / 8 < schedule.scale_offset, "padding follows the code");
	const size_t size = ccv_nnc_8i_rowwise_x_data_size(base, CCV_16F, (size_t)rows * cols, cols);
	uint8_t* const blob = (uint8_t*)ccmalloc(size);
	uint8_t* const work = (uint8_t*)ccmalloc(size);
	uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
	ftq_fill(blob, size, base, rows, cols, 0x4242u);
	REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(blob, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, base, out, (size_t)rows * cols), 0, "the valid container decodes");
	static const struct {
		const char* name;
		ftq_mutation_f mutate;
	} cases[] = {
		{ "an unregistered slot", ftq_unregistered_slot }, { "the inline slot without an inline codebook", ftq_inline_slot },
		{ "first padding byte", ftq_first_padding }, { "last padding byte", ftq_last_padding },
		{ "a negative scale", ftq_negative_scale }, { "an infinite scale", ftq_infinite_scale },
		{ "H256", ftq_hadamard },
	};
	int c;
	for (c = 0; c < (int)(sizeof(cases) / sizeof(cases[0])); c++)
	{
		memcpy(work, blob, size);
		int format = base;
		cases[c].mutate(work, &schedule, &format, slot);
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(work, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, out, (size_t)rows * cols), -1, "FTQ with a broken %s is rejected", cases[c].name);
		// The load-time check runs the same container checks.
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_load_check(work, size, format, rows, cols), -1, "FTQ with a broken %s fails the load check", cases[c].name);
	}
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_load_check(blob, size, base, rows, cols), 0, "the valid container passes the load check");
	// A stored blob is exactly its size: one byte more or less fails the load check.
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_load_check(blob, size - 1, base, rows, cols), -1, "a short blob fails the load check");
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_load_check(blob, size + 1, base, rows, cols), -1, "a long blob fails the load check");
	// -0 passes as a scale.
	memcpy(work, blob, size);
	work[schedule.scale_offset] = 0, work[schedule.scale_offset + 1] = 0x80;
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_load_check(work, size, base, rows, cols), 0, "a -0 scale passes the load check");
	REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(work, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, base, out, (size_t)rows * cols), 0, "a -0 scale decodes");
	// The code is always whole bytes (16 n bits a tile) and the padding after it must be zero; the FP16-only
	// rule is checked on the same small container.
	{
		const int r2 = 16, c2 = 256, n2 = 18; // 16 n18 tiles are 576 bytes, so 64 bytes of padding follow the code.
		const int f2 = ftq_format(n2);
		const ccv_nnc_8i_rowwise_x_ftq_schedule_t s2 = ccv_nnc_8i_rowwise_x_ftq_schedule(f2, r2, c2);
		const size_t z2 = ccv_nnc_8i_rowwise_x_data_size(f2, CCV_16F, (size_t)r2 * c2, c2);
		REQUIRE_EQ(s2.code_bits % 8, 0, "the code is whole bytes");
		REQUIRE(s2.code_bits / 8 < s2.scale_offset, "padding follows the code");
		uint8_t* const b2 = (uint8_t*)ccmalloc(z2);
		ftq_fill(b2, z2, f2, r2, c2, 7);
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(b2, CCV_16F, CCV_TENSOR_CPU_MEMORY, z2, c2, f2, out, (size_t)r2 * c2), 0, "the small container decodes");
		b2[s2.code_bits / 8] = 1;
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(b2, CCV_16F, CCV_TENSOR_CPU_MEMORY, z2, c2, f2, out, (size_t)r2 * c2), -1, "FTQ with non-zero padding is rejected");
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_load_check(b2, z2, f2, r2, c2), -1, "FTQ with non-zero padding fails the load check");
		b2[s2.code_bits / 8] = 0;
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_load_check(b2, z2, f2, r2, c2), 0, "the small container passes the load check");
		// Not FP16 output and a short input are rejected too.
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(b2, CCV_32F, CCV_TENSOR_CPU_MEMORY, z2, c2, f2, out, (size_t)r2 * c2), -1, "FTQ decodes to FP16 only");
		ccfree(b2);
	}
	ccfree(out);
	ccfree(work);
	ccfree(blob);
	ccfree(big);
}

TEST_CASE("tmcq takes a registered codebook slot and other codecs reject one, also without asserts")
{
	int8_t* const table = (int8_t*)ccmalloc(1024);
	int i;
	for (i = 0; i < 1024; i++)
		table[i] = (int8_t)((i * 31) % 255 - 127);
	const int slot = ccv_nnc_codebook_register(table, 512);
	REQUIRE(slot >= 1, "the table registers");
	const int rows = 32, cols = 256;
	const int tmcq = CCV_NNC_QX_8I_ROWWISE_TMCQ_N20;
	const size_t size = ccv_nnc_8i_rowwise_x_data_size(tmcq, CCV_16F, (size_t)rows * cols, cols);
	REQUIRE(size > 0, "TMCQ has a size");
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(tmcq | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT), CCV_16F, (size_t)rows * cols, cols), size, "TMCQ with a slot has the same size");
	uint8_t* const blob = (uint8_t*)cccalloc(size, 1);
	uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
	REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(blob, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, tmcq, out, (size_t)rows * cols), 0, "TMCQ decodes");
	REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(blob, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, tmcq | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT), out, (size_t)rows * cols), 0, "TMCQ with a slot decodes");
	REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(blob, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, tmcq | (250 << CCV_NNC_CODEBOOK_SLOT_SHIFT), out, (size_t)rows * cols), -1, "TMCQ with an unregistered slot is rejected");
	REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(blob, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, CCV_NNC_QX_8I_ROWWISE_Q4_K | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT), out, (size_t)rows * cols), -1, "a codebook slot on a non-trellis codec is rejected");
#ifdef HAVE_MPS
	if (ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS))
	{
		// Allocated with a valid format, then given an unregistered slot, or a slot on a codec that takes none.
		const int bad[2] = { tmcq | (250 << CCV_NNC_CODEBOOK_SLOT_SHIFT), CCV_NNC_QX_8I_ROWWISE_Q4_K | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT) };
		const int good[2] = { tmcq | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT), CCV_NNC_QX_8I_ROWWISE_Q4_K };
		int b;
		for (b = 0; b < 2; b++)
		{
			ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), good[b]), 0);
			gq->info.reserved = bad[b];
			ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, 1, cols), 0);
			ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, 1, rows), 0);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_INVALID, "the GPU GEMM rejects case %d", b);
			ccv_nnc_tensor_free(gb);
			ccv_nnc_tensor_free(ga);
			ccv_nnc_tensor_free(gq);
		}
	}
#endif
	ccfree(out);
	ccfree(blob);
	ccfree(table);
}

#ifdef HAVE_MPS

TEST_CASE("mps ftq int8 decode matches the reference bit for bit")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	int c;
	for (c = 0; c < (int)(sizeof(ftq_cases) / sizeof(ftq_cases[0])); c++)
	{
		const int rows = ftq_cases[c][0], cols = ftq_cases[c][1], n = ftq_cases[c][2];
		const int format = ftq_format(n);
		ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
		ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(hq->info);
		ftq_fill(hq->data.u8, size, format, rows, cols, 0x5170u + c);
		const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
		int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
		ftq_ref_decode_matrix(hq->data.u8, rows, cols, schedule.tile_bits, ccv_nnc_trellis_builtin_table, 9, q8);
		const size_t out_scale_offset = ((size_t)rows * cols + 127) & ~(size_t)127;
		const size_t out_bytes = out_scale_offset + rows * 2;
		ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, (int)((out_bytes + 3) / 4)), 0);
		ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, (int)((out_bytes + 3) / 4)), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq), TENSOR_LIST(gq), 0);
		ccv_nnc_mps_dequantize_8i_rowwise_x_to_8i_rowwise(gq->data.u8, CCV_16F, size, cols, format, gout->data.u8, (size_t)rows * cols, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
		REQUIRE_EQ(memcmp(hout->data.u8, q8, (size_t)rows * cols), 0, "FTQ %dx%d n%d codes", rows, cols, n);
		REQUIRE_EQ(memcmp(hout->data.u8 + out_scale_offset, hq->data.u8 + schedule.scale_offset, rows * 2), 0, "FTQ %dx%d n%d scales", rows, cols, n);
		ccfree(q8);
		ccv_nnc_tensor_free(hout);
		ccv_nnc_tensor_free(gout);
		ccv_nnc_tensor_free(gq);
		ccv_nnc_tensor_free(hq);
	}
}

static float ftq_activation_value(const int row, const int k)
{
	return (float)(((row * 37 + k * 11) % 33) - 16) / 128.0f;
}

static float ftq_bias_value(const int col)
{
	return (float)((col * 7) % 13 - 6) / 64.0f;
}

// Resident 8I_ROWWISE weights from the reference codes and the blob's scales.
static ccv_nnc_tensor_t* ftq_rowwise_reference(const ccv_nnc_tensor_t* const hq, const int format, const int rows, const int cols)
{
	const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
	ccv_nnc_tensor_t* const hr = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols)), 0);
	const size_t r_scale = ((size_t)rows * cols + 127) & ~(size_t)127;
	memset(hr->data.u8, 0, r_scale);
	ftq_ref_decode_matrix(hq->data.u8, rows, cols, schedule.tile_bits, ccv_nnc_trellis_builtin_table, 9, (int8_t*)hr->data.u8);
	memcpy(hr->data.u8 + r_scale, hq->data.u8 + schedule.scale_offset, rows * 2);
	return hr;
}

TEST_CASE("mps ftq gemm from 4 rows equals the gemm on its decoded 8i rowwise weights")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	const uint64_t old_flags = ccv_nnc_flags();
	static const int cases[][3] = { { 528, 1024, 22 }, { 272, 256, 16 }, { 9216, 2560, 20 }, { 528, 1024, 36 }, { 9216, 2560, 40 }, { 9216, 2560, 48 }, { 3584, 1024, 56 }, { 9216, 2560, 64 },
		{ 528, 1024, 66 }, { 3584, 1024, 72 }, { 528, 1024, 80 }, { 9216, 2560, 88 } };
	int c;
	for (c = 0; c < (int)(sizeof(cases) / sizeof(cases[0])); c++)
	{
		const int rows = cases[c][0], cols = cases[c][1], n = cases[c][2];
		const int format = ftq_format(n);
		ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
		ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
		ftq_fill(hq->data.u8, ccv_nnc_tensor_data_size_without_padding(hq->info), format, rows, cols, 0x9a9au + c);
		ccv_nnc_tensor_t* const hr = ftq_rowwise_reference(hq, format, rows, cols);
		ccv_nnc_tensor_t* const gr = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols)), 0);
		ccv_nnc_tensor_param_t bias_params = ftq_params(CCV_TENSOR_CPU_MEMORY, rows, 0);
		bias_params.dim[1] = 0;
		ccv_nnc_tensor_t* const hbias = ccv_nnc_tensor_new(0, bias_params, 0);
		bias_params.type = CCV_TENSOR_GPU_MEMORY;
		ccv_nnc_tensor_t* const gbias = ccv_nnc_tensor_new(0, bias_params, 0);
		int j;
		for (j = 0; j < rows; j++)
		{
			const float v = ftq_bias_value(j);
			ccv_float_to_half_precision(&v, (uint16_t*)hbias->data.u8 + j, 1);
		}
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq, hr, hbias), TENSOR_LIST(gq, gr, gbias), 0);
		// Pass 0: default routing; pass 1: no ANE. From 4 rows FTQ decodes and takes the quantized scaled GEMM
		// like TMCQ; resident 8I_ROWWISE keeps its GEMV up to 8 rows, so its reference runs on at least 9 rows
		// (independent in the integer GEMM) and the first M rows are compared.
		static const int ms[] = { 4, 8, 9, 64 };
		int pass, mi, with_bias, i, k;
		for (pass = 0; pass < 2; pass++)
		{
			if (pass == 1)
				ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_ANE);
			for (mi = 0; mi < (int)(sizeof(ms) / sizeof(ms[0])); mi++)
			{
				const int m = ms[mi];
				const int mr = m < 9 ? 9 : m;
				ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mr, cols), 0);
				for (i = 0; i < mr; i++)
					for (k = 0; k < cols; k++)
					{
						const float v = ftq_activation_value(i, k);
						ccv_float_to_half_precision(&v, (uint16_t*)ha->data.u8 + (size_t)i * cols + k, 1);
					}
				ccv_nnc_tensor_t* const ham = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, cols), 0);
				memcpy(ham->data.u8, ha->data.u8, (size_t)m * cols * 2);
				ccv_nnc_tensor_t* const gar = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mr, cols), 0);
				ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, cols), 0);
				ccv_nnc_tensor_t* const gb1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, rows), 0);
				ccv_nnc_tensor_t* const gb2 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mr, rows), 0);
				ccv_nnc_tensor_t* const hb1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, rows), 0);
				ccv_nnc_tensor_t* const hb2 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mr, rows), 0);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ham, ha), TENSOR_LIST(ga, gar), 0);
				for (with_bias = 0; with_bias < 2; with_bias++)
				{
					int r1, r2;
					if (with_bias)
					{
						r1 = ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq, gbias), TENSOR_LIST(gb1), 0);
						r2 = ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(gar, gr, gbias), TENSOR_LIST(gb2), 0);
					} else {
						r1 = ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq), TENSOR_LIST(gb1), 0);
						r2 = ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(gar, gr), TENSOR_LIST(gb2), 0);
					}
					REQUIRE_EQ(r1, CCV_NNC_EXEC_SUCCESS, "FTQ GEMM case=%d pass=%d M=%d bias=%d runs", c, pass, m, with_bias);
					REQUIRE_EQ(r2, CCV_NNC_EXEC_SUCCESS, "8I_ROWWISE GEMM case=%d pass=%d M=%d bias=%d runs", c, pass, m, with_bias);
					ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb1, gb2), TENSOR_LIST(hb1, hb2), 0);
					REQUIRE_EQ(memcmp(hb1->data.u8, hb2->data.u8, (size_t)m * rows * 2), 0, "FTQ GEMM case=%d pass=%d M=%d bias=%d equals the 8I_ROWWISE GEMM", c, pass, m, with_bias);
				}
				ccv_nnc_tensor_free(hb2);
				ccv_nnc_tensor_free(hb1);
				ccv_nnc_tensor_free(gb2);
				ccv_nnc_tensor_free(gb1);
				ccv_nnc_tensor_free(ga);
				ccv_nnc_tensor_free(gar);
				ccv_nnc_tensor_free(ham);
				ccv_nnc_tensor_free(ha);
			}
		}
		if (!(old_flags & CCV_NNC_DISABLE_MFA_ANE))
			ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_ANE);
		ccv_nnc_tensor_free(gbias);
		ccv_nnc_tensor_free(hbias);
		ccv_nnc_tensor_free(gr);
		ccv_nnc_tensor_free(hr);
		ccv_nnc_tensor_free(gq);
		ccv_nnc_tensor_free(hq);
	}
}

TEST_CASE("mps ftq fused gemv for 1 to 3 rows matches the reference bit for bit")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	// One-hot activation rows make every output fp16(fp32(q8 * scale) [+ bias]) whatever the summation
	// order. Rates from n16 to n88, including an odd word count per tile (n54, 27 words; n70, 35 words; n86, 43 words),
	// the largest tiles (16 x 4352 n88) and the 4B size.
	static const int cases[][3] = { { 64, 1024, 24 }, { 528, 1024, 20 }, { 272, 256, 16 }, { 32, 256, 16 }, { 16, 4352, 32 }, { 64, 1024, 40 }, { 16, 4352, 48 }, { 9216, 2560, 36 }, { 9216, 2560, 48 }, { 272, 512, 54 }, { 3584, 1024, 56 }, { 16, 4352, 64 }, { 9216, 2560, 64 },
		{ 272, 512, 66 }, { 528, 1024, 70 }, { 64, 1024, 72 }, { 16, 4352, 80 }, { 272, 512, 86 }, { 3584, 1024, 88 }, { 16, 4352, 88 } };
	int c;
	for (c = 0; c < (int)(sizeof(cases) / sizeof(cases[0])); c++)
	{
		const int rows = cases[c][0], cols = cases[c][1], n = cases[c][2];
		const int format = ftq_format(n);
		ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
		ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
		ftq_fill(hq->data.u8, ccv_nnc_tensor_data_size_without_padding(hq->info), format, rows, cols, 0x77u + c);
		const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
		int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
		ftq_ref_decode_matrix(hq->data.u8, rows, cols, schedule.tile_bits, ccv_nnc_trellis_builtin_table, 9, q8);
		float* const scales = (float*)ccmalloc(sizeof(float) * rows);
		ccv_half_precision_to_float((uint16_t*)(hq->data.u8 + schedule.scale_offset), scales, rows);
		ccv_nnc_tensor_param_t bias_params = ftq_params(CCV_TENSOR_CPU_MEMORY, rows, 0);
		bias_params.dim[1] = 0;
		ccv_nnc_tensor_t* const hbias = ccv_nnc_tensor_new(0, bias_params, 0);
		bias_params.type = CCV_TENSOR_GPU_MEMORY;
		ccv_nnc_tensor_t* const gbias = ccv_nnc_tensor_new(0, bias_params, 0);
		int j;
		for (j = 0; j < rows; j++)
		{
			const float v = ftq_bias_value(j);
			ccv_float_to_half_precision(&v, (uint16_t*)hbias->data.u8 + j, 1);
		}
		float* const bias = (float*)ccmalloc(sizeof(float) * rows);
		ccv_half_precision_to_float((uint16_t*)hbias->data.u8, bias, rows);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq, hbias), TENSOR_LIST(gq, gbias), 0);
		int m;
		for (m = 1; m <= 3; m++)
		{
			ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, cols), 0);
			ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, cols), 0);
			ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, rows), 0);
			ccv_nnc_tensor_t* const hb = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, rows), 0);
			int c0, mismatches = 0;
			for (c0 = 0; c0 < cols; c0 += m)
			{
				const int with_bias = (c0 / m) & 1;
				memset(ha->data.u8, 0, (size_t)m * cols * 2);
				int i;
				for (i = 0; i < m; i++)
				{
					const float one = 1;
					ccv_float_to_half_precision(&one, (uint16_t*)ha->data.u8 + (size_t)i * cols + (c0 + i) % cols, 1);
				}
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha), TENSOR_LIST(ga), 0);
				int status;
				if (with_bias)
					status = ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq, gbias), TENSOR_LIST(gb), 0);
				else
					status = ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq), TENSOR_LIST(gb), 0);
				REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "FTQ GEMV M=%d runs", m);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(hb), 0);
				for (i = 0; i < m; i++)
					for (j = 0; j < rows; j++)
					{
						float v = (float)q8[(size_t)j * cols + (c0 + i) % cols] * scales[j];
						if (with_bias)
							v += bias[j];
						uint16_t e;
						ccv_float_to_half_precision(&v, &e, 1);
						mismatches += ((uint16_t*)hb->data.u8)[(size_t)i * rows + j] != e;
					}
			}
			REQUIRE_EQ(mismatches, 0, "FTQ %dx%d n%d GEMV M=%d one-hot outputs", rows, cols, n, m);
			ccv_nnc_tensor_free(hb);
			ccv_nnc_tensor_free(gb);
			ccv_nnc_tensor_free(ga);
			ccv_nnc_tensor_free(ha);
		}
		ccfree(bias);
		ccfree(scales);
		ccfree(q8);
		ccv_nnc_tensor_free(gbias);
		ccv_nnc_tensor_free(hbias);
		ccv_nnc_tensor_free(gq);
		ccv_nnc_tensor_free(hq);
	}
}

TEST_CASE("ftq quantize round trip: CPU, GPU int8 and fused GEMV decodes agree and stay within the error bound")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	// 48 rows (three tile rows) x 512 columns of rough Gaussians with row scales 0.02 .. 0.10 and a few outliers.
	enum { rows = 48, cols = 512, count = rows * cols };
	static const int rates[8] = { 16, 20, 32, 48, 56, 64, 72, 88 };
	// Upper bounds on sum (x - x_hat)^2 / sum x^2 per rate. Above n64 the built-in 512-pair table, not the rate, bounds the
	// error (0.0305 at both n72 and n88), so there the error only must not rise.
	static const double bounds[8] = { 0.24, 0.18, 0.09, 0.045, 0.038, 0.035, 0.033, 0.033 };
	float* const values = (float*)ccmalloc(sizeof(float) * count);
	uint16_t* const half = (uint16_t*)ccmalloc(sizeof(uint16_t) * count);
	uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * count);
	uint32_t state = 0x6a09e667u;
	int i, j, r;
	for (i = 0; i < rows; i++)
		for (j = 0; j < cols; j++)
		{
			double v = 0;
			int k;
			for (k = 0; k < 4; k++)
				v += (ftq_rng_next(&state) >> 8) / 16777216.0 - 0.5;
			if ((i * 131 + j * 17) % 251 == 0)
				v *= 6;
			values[i * cols + j] = (float)(v * 0.02 * (1 + i % 5));
		}
	ccv_float_to_half_precision(values, half, count);
	ccv_half_precision_to_float(half, values, count);
	double energy = 0;
	for (i = 0; i < count; i++)
		energy += (double)values[i] * values[i];
	double previous = DBL_MAX;
	for (r = 0; r < 8; r++)
	{
		const int n = rates[r];
		const int format = ftq_format(n);
		ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
		ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(hq->info);
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, format, 0, 0, 0, 0, hq->data.u8, size), size, "FTQ n%d quantizes to the blob size", n);
		const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
		// The code starts the blob: no header.
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_load_check(hq->data.u8, size, format, rows, cols), 0, "FTQ n%d blob passes the load check", n);
		// CPU decode equals stored scale times the reference codes, bit for bit.
		int8_t* const q8 = (int8_t*)ccmalloc(count);
		ftq_ref_decode_matrix(hq->data.u8, rows, cols, schedule.tile_bits, ccv_nnc_trellis_builtin_table, 9, q8);
		float* const scales = (float*)ccmalloc(sizeof(float) * rows);
		ccv_half_precision_to_float((uint16_t*)(hq->data.u8 + schedule.scale_offset), scales, rows);
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(hq->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, out, count), 0, "FTQ n%d CPU decode accepts the blob", n);
		int mismatches = 0;
		double err = 0;
		for (i = 0; i < count; i++)
		{
			const float v = (float)q8[i] * scales[i / cols];
			uint16_t e;
			ccv_float_to_half_precision(&v, &e, 1);
			mismatches += out[i] != e;
			float o;
			ccv_half_precision_to_float(out + i, &o, 1);
			err += ((double)o - values[i]) * ((double)o - values[i]);
		}
		REQUIRE_EQ(mismatches, 0, "FTQ n%d CPU decode is scale times the reference codes", n);
		const double relative = err / energy;
		printf("\n\tFTQ n = %d relative error %.6f", n, relative);
		REQUIRE(relative < bounds[r], "FTQ n%d relative error %g within %g", n, relative, bounds[r]);
		REQUIRE(n > 64 ? relative <= previous : relative < previous, "error falls as the rate rises (does not rise above n64)");
		previous = relative;
		// GPU int8 decode.
		const size_t out_scale_offset = ((size_t)count + 127) & ~(size_t)127;
		const size_t out_bytes = out_scale_offset + rows * 2;
		ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, (int)((out_bytes + 3) / 4)), 0);
		ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, (int)((out_bytes + 3) / 4)), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq), TENSOR_LIST(gq), 0);
		ccv_nnc_mps_dequantize_8i_rowwise_x_to_8i_rowwise(gq->data.u8, CCV_16F, size, cols, format, gout->data.u8, count, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
		REQUIRE_EQ(memcmp(hout->data.u8, q8, count), 0, "FTQ n%d GPU int8 codes", n);
		REQUIRE_EQ(memcmp(hout->data.u8 + out_scale_offset, hq->data.u8 + schedule.scale_offset, rows * 2), 0, "FTQ n%d GPU int8 scales", n);
		ccv_nnc_tensor_free(hout);
		ccv_nnc_tensor_free(gout);
		// Fused GEMV for 1 to 3 rows with one-hot activations: every output is fp16(q8 * scale).
		int m;
		for (m = 1; m <= 3; m++)
		{
			ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, cols), 0);
			ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, cols), 0);
			ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, rows), 0);
			ccv_nnc_tensor_t* const hb = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, rows), 0);
			int c0;
			mismatches = 0;
			for (c0 = 0; c0 < cols; c0 += m)
			{
				memset(ha->data.u8, 0, (size_t)m * cols * 2);
				for (i = 0; i < m; i++)
				{
					const float one = 1;
					ccv_float_to_half_precision(&one, (uint16_t*)ha->data.u8 + (size_t)i * cols + (c0 + i) % cols, 1);
				}
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha), TENSOR_LIST(ga), 0);
				REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_SUCCESS, "FTQ GEMV M=%d runs", m);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(hb), 0);
				for (i = 0; i < m; i++)
					for (j = 0; j < rows; j++)
						mismatches += ((uint16_t*)hb->data.u8)[(size_t)i * rows + j] != out[(size_t)j * cols + (c0 + i) % cols];
			}
			REQUIRE_EQ(mismatches, 0, "FTQ n%d GEMV M=%d one-hot outputs equal the CPU decode", n, m);
			ccv_nnc_tensor_free(hb);
			ccv_nnc_tensor_free(gb);
			ccv_nnc_tensor_free(ga);
			ccv_nnc_tensor_free(ha);
		}
		ccfree(scales);
		ccfree(q8);
		ccv_nnc_tensor_free(gq);
		ccv_nnc_tensor_free(hq);
	}
	ccfree(out);
	ccfree(half);
	ccfree(values);
}

TEST_CASE("mps ftq rejects an unregistered codebook and index select")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	const int rows = 32, cols = 256;
	// A slot nothing registered: the dispatch has no table to bind.
	const int slot = 250;
	REQUIRE(ccv_nnc_codebook_get(slot, 0, 0) == 0, "slot 250 is not registered");
	const int format = CCV_NNC_QX_8I_ROWWISE_FTQ_N20;
	ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT)), 0);
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, 1, cols), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, 1, rows), 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_INVALID, "an unregistered codebook slot is rejected");
	ccv_nnc_tensor_t* const gp = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
	if (ccv_nnc_cmd_ok(CCV_NNC_INDEX_SELECT_FORWARD, CCV_NNC_BACKEND_MPS))
	{
		ccv_nnc_tensor_t* const hindices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 1), 0);
		hindices->data.i32[0] = 3;
		ccv_nnc_tensor_t* const gindices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 1), 0);
		ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 1, cols), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hindices), TENSOR_LIST(gindices), 0);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_INDEX_SELECT_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gp, gindices), TENSOR_LIST(gout), 0), CCV_NNC_EXEC_INVALID, "FTQ tables do not support IndexSelect");
		ccv_nnc_tensor_free(gout);
		ccv_nnc_tensor_free(gindices);
		ccv_nnc_tensor_free(hindices);
	}
	ccv_nnc_tensor_free(gp);
	ccv_nnc_tensor_free(gb);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(gq);
}

// An external pair table for FTQ: its pairs (2 * 2^log2 int8) and the registry slot. expand > 0 replicates the
// built-in table (entry i = T[i >> expand]); 0 is a random table.
typedef struct {
	int8_t* pairs;
	int log2;
	int slot;
} ftq_table_t;

static ftq_table_t ftq_table_new(const int log2, const int expand, uint32_t seed)
{
	ftq_table_t t;
	const int entries = 1 << log2;
	t.pairs = (int8_t*)ccmalloc(2 * entries);
	int i;
	for (i = 0; i < entries; i++)
		if (expand > 0)
		{
			t.pairs[2 * i] = ccv_nnc_trellis_builtin_table[2 * (i >> expand)];
			t.pairs[2 * i + 1] = ccv_nnc_trellis_builtin_table[2 * (i >> expand) + 1];
		} else {
			t.pairs[2 * i] = (int8_t)((int)(ftq_rng_next(&seed) % 255) - 127);
			t.pairs[2 * i + 1] = (int8_t)((int)(ftq_rng_next(&seed) % 255) - 127);
		}
	t.log2 = log2;
	t.slot = ccv_nnc_codebook_register(t.pairs, entries);
	return t;
}

// One-hot GEMV outputs (M = 1 .. 3) against fp16(fp32(q8 * scale) [+ bias]); returns the number of mismatches.
static int ftq_onehot_mismatches(ccv_nnc_tensor_t* const gq, ccv_nnc_tensor_t* const gbias, const int8_t* const q8, const float* const scales, const float* const bias, const int rows, const int cols, const int m)
{
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, cols), 0);
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, cols), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, rows), 0);
	ccv_nnc_tensor_t* const hb = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, rows), 0);
	int c0, i, j, mismatches = 0;
	for (c0 = 0; c0 < cols; c0 += m)
	{
		const int with_bias = (c0 / m) & 1;
		memset(ha->data.u8, 0, (size_t)m * cols * 2);
		for (i = 0; i < m; i++)
		{
			const float one = 1;
			ccv_float_to_half_precision(&one, (uint16_t*)ha->data.u8 + (size_t)i * cols + (c0 + i) % cols, 1);
		}
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha), TENSOR_LIST(ga), 0);
		const int status = with_bias ?
			ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq, gbias), TENSOR_LIST(gb), 0) :
			ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq), TENSOR_LIST(gb), 0);
		if (status != CCV_NNC_EXEC_SUCCESS)
		{
			mismatches = -1;
			break;
		}
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(hb), 0);
		for (i = 0; i < m; i++)
			for (j = 0; j < rows; j++)
			{
				float v = (float)q8[(size_t)j * cols + (c0 + i) % cols] * scales[j];
				if (with_bias)
					v += bias[j];
				uint16_t e;
				ccv_float_to_half_precision(&v, &e, 1);
				mismatches += ((uint16_t*)hb->data.u8)[(size_t)i * rows + j] != e;
			}
	}
	ccv_nnc_tensor_free(hb);
	ccv_nnc_tensor_free(gb);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(ha);
	return mismatches;
}

TEST_CASE("mps ftq with external codebooks matches the reference and the built-in table")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	const uint64_t old_flags = ccv_nnc_flags();
	// The built-in table replicated to 1024 / 2048 pairs (decodes as the built-in table), then random 512 / 1024 / 2048 tables.
	ftq_table_t tables[5];
	tables[0] = ftq_table_new(10, 1, 0);
	tables[1] = ftq_table_new(11, 2, 0);
	tables[2] = ftq_table_new(9, 0, 0x1234u);
	tables[3] = ftq_table_new(10, 0, 0x5678u);
	tables[4] = ftq_table_new(11, 0, 0x9abcu);
	int ti;
	for (ti = 0; ti < 5; ti++)
		REQUIRE(tables[ti].slot >= 1, "table %d registers", ti);
	// (rows, cols, n, one-hot GEMV): small grids, the 4B size, and rates above 3 bpw.
	static const int cases[][4] = { { 64, 1024, 24, 1 }, { 528, 1024, 20, 1 }, { 272, 256, 16, 1 }, { 9216, 2560, 20, 0 }, { 64, 1024, 56, 1 }, { 272, 512, 64, 1 },
		{ 64, 1024, 66, 1 }, { 272, 512, 72, 1 }, { 64, 1024, 80, 1 }, { 272, 512, 88, 1 }, { 9216, 2560, 88, 0 } };
	int c;
	for (c = 0; c < (int)(sizeof(cases) / sizeof(cases[0])); c++)
	{
		const int rows = cases[c][0], cols = cases[c][1], n = cases[c][2], onehot = cases[c][3];
		const int base = ftq_format(n);
		const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(base, rows, cols);
		// The built-in table weights (slot 0) share the code with every table case.
		ccv_nnc_tensor_t* const h0 = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), base), 0);
		ccv_nnc_tensor_t* const g0 = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), base), 0);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(h0->info);
		ftq_fill(h0->data.u8, size, base, rows, cols, 0xe0e0u + c);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(h0), TENSOR_LIST(g0), 0);
		float* const scales = (float*)ccmalloc(sizeof(float) * rows);
		ccv_half_precision_to_float((uint16_t*)(h0->data.u8 + schedule.scale_offset), scales, rows);
		ccv_nnc_tensor_param_t bias_params = ftq_params(CCV_TENSOR_CPU_MEMORY, rows, 0);
		bias_params.dim[1] = 0;
		ccv_nnc_tensor_t* const hbias = ccv_nnc_tensor_new(0, bias_params, 0);
		bias_params.type = CCV_TENSOR_GPU_MEMORY;
		ccv_nnc_tensor_t* const gbias = ccv_nnc_tensor_new(0, bias_params, 0);
		float* const bias = (float*)ccmalloc(sizeof(float) * rows);
		int j;
		for (j = 0; j < rows; j++)
		{
			const float v = ftq_bias_value(j);
			ccv_float_to_half_precision(&v, (uint16_t*)hbias->data.u8 + j, 1);
		}
		ccv_half_precision_to_float((uint16_t*)hbias->data.u8, bias, rows);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hbias), TENSOR_LIST(gbias), 0);
		const size_t out_scale_offset = ((size_t)rows * cols + 127) & ~(size_t)127;
		const size_t out_bytes = out_scale_offset + rows * 2;
		ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, (int)((out_bytes + 3) / 4)), 0);
		ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, (int)((out_bytes + 3) / 4)), 0);
		int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
		for (ti = 0; ti < 5; ti++)
		{
			const ftq_table_t t = tables[ti];
			const int format = base | (t.slot << CCV_NNC_CODEBOOK_SLOT_SHIFT);
			ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
			ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
			memcpy(hq->data.u8, h0->data.u8, size);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq), TENSOR_LIST(gq), 0);
			ftq_ref_decode_matrix(hq->data.u8, rows, cols, schedule.tile_bits, t.pairs, t.log2, q8);
			// GPU int8 decode.
			ccv_nnc_mps_dequantize_8i_rowwise_x_to_8i_rowwise(gq->data.u8, CCV_16F, size, cols, format, gout->data.u8, (size_t)rows * cols, 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
			REQUIRE_EQ(memcmp(hout->data.u8, q8, (size_t)rows * cols), 0, "FTQ %dx%d n%d table %d GPU codes", rows, cols, n, ti);
			// CPU decode with the same table.
			uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
			ccv_nnc_dequantize_8i_rowwise_x(hq->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, out, (size_t)rows * cols);
			size_t k, cpu_mismatches = 0;
			for (k = 0; k < (size_t)rows * cols; k++)
			{
				const float v = (float)q8[k] * scales[k / cols];
				uint16_t e;
				ccv_float_to_half_precision(&v, &e, 1);
				cpu_mismatches += out[k] != e;
			}
			ccfree(out);
			REQUIRE_EQ((int)cpu_mismatches, 0, "FTQ %dx%d n%d table %d CPU decode", rows, cols, n, ti);
			// Fused GEMV, one-hot.
			int m;
			if (onehot)
				for (m = 1; m <= 3; m++)
					REQUIRE_EQ(ftq_onehot_mismatches(gq, gbias, q8, scales, bias, rows, cols, m), 0, "FTQ %dx%d n%d table %d GEMV M=%d one-hot", rows, cols, n, ti, m);
			// GEMM from 4 rows against resident 8I_ROWWISE of the reference codes (at least 9 rows), and for the
			// replicated built-in tables every M against the built-in table bit for bit.
			ccv_nnc_tensor_t* const hr = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols)), 0);
			memset(hr->data.u8, 0, out_scale_offset);
			memcpy(hr->data.u8, q8, (size_t)rows * cols);
			memcpy(hr->data.u8 + out_scale_offset, h0->data.u8 + schedule.scale_offset, rows * 2);
			ccv_nnc_tensor_t* const gr = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols)), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hr), TENSOR_LIST(gr), 0);
			static const int ms[] = { 1, 2, 3, 4, 8, 9, 64 };
			int pass, mi, i;
			for (pass = 0; pass < 2; pass++)
			{
				if (pass == 1)
					ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_ANE);
				for (mi = 0; mi < (int)(sizeof(ms) / sizeof(ms[0])); mi++)
				{
					const int mm = ms[mi];
					const int mr = mm < 9 ? 9 : mm;
					ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mr, cols), 0);
					for (i = 0; i < mr; i++)
						for (k = 0; k < (size_t)cols; k++)
						{
							const float v = ftq_activation_value(i, (int)k);
							ccv_float_to_half_precision(&v, (uint16_t*)ha->data.u8 + (size_t)i * cols + k, 1);
						}
					ccv_nnc_tensor_t* const ham = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mm, cols), 0);
					memcpy(ham->data.u8, ha->data.u8, (size_t)mm * cols * 2);
					ccv_nnc_tensor_t* const gar = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mr, cols), 0);
					ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mm, cols), 0);
					ccv_nnc_tensor_t* const gb1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mm, rows), 0);
					ccv_nnc_tensor_t* const gb0 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mm, rows), 0);
					ccv_nnc_tensor_t* const gb2 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mr, rows), 0);
					ccv_nnc_tensor_t* const hb1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mm, rows), 0);
					ccv_nnc_tensor_t* const hb0 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mm, rows), 0);
					ccv_nnc_tensor_t* const hb2 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mr, rows), 0);
					ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ham, ha), TENSOR_LIST(ga, gar), 0);
					REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq, gbias), TENSOR_LIST(gb1), 0), CCV_NNC_EXEC_SUCCESS, "FTQ table %d GEMM M=%d runs", ti, mm);
					REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, g0, gbias), TENSOR_LIST(gb0), 0), CCV_NNC_EXEC_SUCCESS, "FTQ built-in GEMM M=%d runs", mm);
					REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(gar, gr, gbias), TENSOR_LIST(gb2), 0), CCV_NNC_EXEC_SUCCESS, "8I_ROWWISE GEMM M=%d runs", mr);
					ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb1, gb0, gb2), TENSOR_LIST(hb1, hb0, hb2), 0);
					if (mm >= 4)
						REQUIRE_EQ(memcmp(hb1->data.u8, hb2->data.u8, (size_t)mm * rows * 2), 0, "FTQ %dx%d n%d table %d pass %d GEMM M=%d equals 8I_ROWWISE", rows, cols, n, ti, pass, mm);
					if (ti < 2)
						REQUIRE_EQ(memcmp(hb1->data.u8, hb0->data.u8, (size_t)mm * rows * 2), 0, "FTQ %dx%d n%d replicated table %d pass %d M=%d equals the built-in table", rows, cols, n, ti, pass, mm);
					ccv_nnc_tensor_free(hb2);
					ccv_nnc_tensor_free(hb0);
					ccv_nnc_tensor_free(hb1);
					ccv_nnc_tensor_free(gb2);
					ccv_nnc_tensor_free(gb0);
					ccv_nnc_tensor_free(gb1);
					ccv_nnc_tensor_free(ga);
					ccv_nnc_tensor_free(gar);
					ccv_nnc_tensor_free(ham);
					ccv_nnc_tensor_free(ha);
				}
			}
			if (!(old_flags & CCV_NNC_DISABLE_MFA_ANE))
				ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_ANE);
			ccv_nnc_tensor_free(gr);
			ccv_nnc_tensor_free(hr);
			ccv_nnc_tensor_free(gq);
			ccv_nnc_tensor_free(hq);
		}
		ccfree(q8);
		ccfree(bias);
		ccfree(scales);
		ccv_nnc_tensor_free(hout);
		ccv_nnc_tensor_free(gout);
		ccv_nnc_tensor_free(gbias);
		ccv_nnc_tensor_free(hbias);
		ccv_nnc_tensor_free(g0);
		ccv_nnc_tensor_free(h0);
	}
	for (ti = 0; ti < 5; ti++)
		ccfree(tables[ti].pairs);
}


// Quadrant-folded tables (FTQ table bits 16 - 17 = 1, CCV_NNC_CODEBOOK_FOLD). The reference expands the 512 base pairs
// to the explicit 2048-pair table (pair i: base pair i & 511, the first value negated by bit 9 of i, the second by bit
// 10) and looks it up with the index i = ((h >> 16) & 511) | bit 15 of h << 9 | bit 31 of h << 10, h = state *
// 0x83DCD12D, written independently of the codec.
// With ftq_ref_coset64 set, the reference is COSET64 instead (CCV_NNC_CODEBOOK_COSET64): base pair
// (h >> 16) & 511, each value v scaled to v + v / 8 (bit 29 / bit 30 of h set) or v - v / 8, negated as the fold, plus
// 2 ((h >> 25) & 3) - 3 / 2 ((h >> 27) & 3) - 3, clamped to [-127, 127].
static int ftq_ref_coset64 = 0;

static void ftq_ref_decode_fold(const uint8_t* const code, const int rows, const int cols, const uint32_t high, const int8_t* const base, int8_t* const q8)
{
	int8_t expanded[4096];
	int i;
	for (i = 0; i < 2048; i++)
	{
		const int a = base[2 * (i & 511)], b = base[2 * (i & 511) + 1];
		expanded[2 * i] = (int8_t)((i >> 9) & 1 ? -a : a);
		expanded[2 * i + 1] = (int8_t)((i >> 10) & 1 ? -b : b);
	}
	const uint64_t count = (uint64_t)rows * cols / 256;
	uint64_t* const starts = (uint64_t*)ccmalloc(sizeof(uint64_t) * count);
	uint32_t* const lengths = (uint32_t*)ccmalloc(sizeof(uint32_t) * count);
	ftq_ref_layout(rows, cols, high, starts, lengths);
	const int strips = cols / 16;
	uint64_t t;
	for (t = 0; t < count; t++)
	{
		const uint64_t start = starts[t];
		const uint64_t T = lengths[t];
		int j, b;
		for (j = 0; j < 128; j++)
		{
			const uint64_t end = (uint64_t)(j + 1) * T / 128;
			uint32_t state = 0;
			for (b = 0; b < 16; b++)
			{
				const uint64_t p = start + (end + T - 16 + b) % T;
				state |= (uint32_t)((code[p >> 3] >> (p & 7)) & 1) << b;
			}
			const uint32_t h = state * 0x83DCD12Du;
			const uint32_t k = ((h >> 16) & 511) | (((h >> 15) & 1) << 9) | ((h >> 31) << 10);
			const int row = (int)(t / strips) * 16 + j / 8;
			const int col = (int)(t % strips) * 16 + 2 * (j % 8);
			q8[(size_t)row * cols + col] = expanded[2 * k];
			q8[(size_t)row * cols + col + 1] = expanded[2 * k + 1];
			if (ftq_ref_coset64)
			{
				int c;
				for (c = 0; c < 2; c++)
				{
					const int a = base[2 * ((h >> 16) & 511) + c];
					int v = (h >> (29 + c)) & 1 ? a + a / 8 : a - a / 8;
					if ((h >> (15 + 16 * c)) & 1)
						v = -v;
					v += 2 * (int)((h >> (25 + 2 * c)) & 3) - 3;
					q8[(size_t)row * cols + col + c] = (int8_t)(v < -127 ? -127 : v > 127 ? 127 : v);
				}
			}
		}
	}
	ccfree(lengths);
	ccfree(starts);
}

static int8_t* ftq_fold_base_new(uint32_t seed)
{
	int8_t* const base = (int8_t*)ccmalloc(1024);
	int i;
	for (i = 0; i < 1024; i++)
		base[i] = (int8_t)(ftq_rng_next(&seed) % 128);
	return base;
}

TEST_CASE("codebook registry keeps folded and plain tables apart")
{
	int8_t* const base = ftq_fold_base_new(0x0f01u);
	const int plain = ccv_nnc_codebook_register(base, 512);
	const int folded = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	REQUIRE(plain >= 1 && folded >= 1 && plain != folded, "the same content plain and folded are two slots");
	REQUIRE_EQ(ccv_nnc_codebook_flags(plain), 0, "plain slot has no flags");
	REQUIRE_EQ(ccv_nnc_codebook_flags(folded), CCV_NNC_CODEBOOK_FOLD, "folded slot is folded");
	REQUIRE_EQ(ccv_nnc_codebook_fold_slot(plain), folded, "the folded slot of the plain one");
	REQUIRE_EQ(ccv_nnc_codebook_fold_slot(folded), -1, "a folded slot does not fold again");
	REQUIRE_EQ(ccv_nnc_codebook_fold_slot(0), -1, "the built-in table does not fold");
	REQUIRE_EQ(ccv_nnc_codebook_flags(0), 0, "built-in has no flags");
	REQUIRE_EQ(ccv_nnc_codebook_flags(251), -1, "unregistered slot");
	int8_t negative[1024];
	memcpy(negative, base, 1024);
	negative[5] = -3;
	REQUIRE_EQ(ccv_nnc_codebook_register_with_flags(negative, 512, CCV_NNC_CODEBOOK_FOLD), -1, "a folded table has no negative value");
	REQUIRE(ccv_nnc_codebook_fold_slot(ccv_nnc_codebook_register(negative, 512)) == -1, "a table with a negative value does not fold");
	int8_t big[2048];
	memset(big, 1, sizeof(big));
	REQUIRE_EQ(ccv_nnc_codebook_register_with_flags(big, 1024, CCV_NNC_CODEBOOK_FOLD), -1, "a folded table has 512 pairs");
	REQUIRE_EQ(ccv_nnc_codebook_register_with_flags(base, 512, 2), -1, "unknown flags");
	ccfree(base);
}

TEST_CASE("ftq quadrant-folded tables match the explicit 2048-pair reference on CPU, GPU, GEMV and GEMM")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	const uint64_t old_flags = ccv_nnc_flags();
	int8_t* const base = ftq_fold_base_new(0x0f17u);
	const int slot = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	REQUIRE(slot >= 1, "folded table registers");
	// (rows, cols, n, one-hot GEMV): small grids, the 4B size at n20, n40, n64 and n88, and n56, n66, n72 and n80.
	static const int cases[][4] = { { 64, 1024, 24, 1 }, { 272, 256, 16, 1 }, { 9216, 2560, 20, 0 }, { 9216, 2560, 40, 0 }, { 64, 1024, 56, 1 }, { 272, 512, 64, 1 }, { 9216, 2560, 64, 0 },
		{ 64, 1024, 66, 1 }, { 272, 512, 72, 1 }, { 64, 1024, 80, 1 }, { 9216, 2560, 88, 0 } };
	int c;
	for (c = 0; c < (int)(sizeof(cases) / sizeof(cases[0])); c++)
	{
		const int rows = cases[c][0], cols = cases[c][1], n = cases[c][2], onehot = cases[c][3];
		const int format = ftq_format(n) | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT);
		const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
		ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
		ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(hq->info);
		ftq_fill(hq->data.u8, size, format, rows, cols, 0xf0f0u + c);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq), TENSOR_LIST(gq), 0);
		int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
		ftq_ref_decode_fold(hq->data.u8, rows, cols, schedule.tile_bits, base, q8);
		size_t k, negatives = 0;
		for (k = 0; k < (size_t)rows * cols; k++)
			negatives += q8[k] < 0;
		REQUIRE(negatives > (size_t)rows * cols / 4, "the reference flips signs (%zu negative)", negatives);
		float* const scales = (float*)ccmalloc(sizeof(float) * rows);
		ccv_half_precision_to_float((uint16_t*)(hq->data.u8 + schedule.scale_offset), scales, rows);
		// CPU decode.
		uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(hq->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, out, (size_t)rows * cols), 0, "FTQ fold CPU decode runs");
		size_t cpu_mismatches = 0;
		for (k = 0; k < (size_t)rows * cols; k++)
		{
			const float v = (float)q8[k] * scales[k / cols];
			uint16_t e;
			ccv_float_to_half_precision(&v, &e, 1);
			cpu_mismatches += out[k] != e;
		}
		ccfree(out);
		REQUIRE_EQ((int)cpu_mismatches, 0, "FTQ fold %dx%d n%d CPU decode", rows, cols, n);
		// GPU int8 decode.
		const size_t out_scale_offset = ((size_t)rows * cols + 127) & ~(size_t)127;
		const size_t out_bytes = out_scale_offset + rows * 2;
		ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, (int)((out_bytes + 3) / 4)), 0);
		ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, (int)((out_bytes + 3) / 4)), 0);
		ccv_nnc_mps_dequantize_8i_rowwise_x_to_8i_rowwise(gq->data.u8, CCV_16F, size, cols, format, gout->data.u8, (size_t)rows * cols, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
		REQUIRE_EQ(memcmp(hout->data.u8, q8, (size_t)rows * cols), 0, "FTQ fold %dx%d n%d GPU codes", rows, cols, n);
		ccv_nnc_tensor_param_t bias_params = ftq_params(CCV_TENSOR_CPU_MEMORY, rows, 0);
		bias_params.dim[1] = 0;
		ccv_nnc_tensor_t* const hbias = ccv_nnc_tensor_new(0, bias_params, 0);
		bias_params.type = CCV_TENSOR_GPU_MEMORY;
		ccv_nnc_tensor_t* const gbias = ccv_nnc_tensor_new(0, bias_params, 0);
		float* const bias = (float*)ccmalloc(sizeof(float) * rows);
		int j;
		for (j = 0; j < rows; j++)
		{
			const float v = ftq_bias_value(j);
			ccv_float_to_half_precision(&v, (uint16_t*)hbias->data.u8 + j, 1);
		}
		ccv_half_precision_to_float((uint16_t*)hbias->data.u8, bias, rows);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hbias), TENSOR_LIST(gbias), 0);
		int m;
		// The fused GEMV takes 1 to 8 rows of a folded table.
		if (onehot)
			for (m = 1; m <= 8; m++)
				REQUIRE_EQ(ftq_onehot_mismatches(gq, gbias, q8, scales, bias, rows, cols, m), 0, "FTQ fold %dx%d n%d GEMV M=%d one-hot", rows, cols, n, m);
		// GEMV (M = 1 .. 8, the 4B shapes) and GEMM from 9 rows against resident 8I_ROWWISE of the reference codes;
		// GEMV rows sum in another order, so the GEMV is compared within FP16 rounding.
		ccv_nnc_tensor_t* const hr = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols)), 0);
		memset(hr->data.u8, 0, out_scale_offset);
		memcpy(hr->data.u8, q8, (size_t)rows * cols);
		memcpy(hr->data.u8 + out_scale_offset, hq->data.u8 + schedule.scale_offset, rows * 2);
		ccv_nnc_tensor_t* const gr = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols)), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hr), TENSOR_LIST(gr), 0);
		static const int ms[] = { 1, 3, 4, 8, 9, 64 };
		int pass, mi, i;
		for (pass = 0; pass < 2; pass++)
		{
			if (pass == 1)
				ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_ANE);
			for (mi = 0; mi < (int)(sizeof(ms) / sizeof(ms[0])); mi++)
			{
				const int mm = ms[mi];
				const int mr = mm < 9 ? 9 : mm;
				ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mr, cols), 0);
				for (i = 0; i < mr; i++)
					for (k = 0; k < (size_t)cols; k++)
					{
						const float v = ftq_activation_value(i, (int)k);
						ccv_float_to_half_precision(&v, (uint16_t*)ha->data.u8 + (size_t)i * cols + k, 1);
					}
				ccv_nnc_tensor_t* const ham = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mm, cols), 0);
				memcpy(ham->data.u8, ha->data.u8, (size_t)mm * cols * 2);
				ccv_nnc_tensor_t* const gar = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mr, cols), 0);
				ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mm, cols), 0);
				ccv_nnc_tensor_t* const gb1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mm, rows), 0);
				ccv_nnc_tensor_t* const gb2 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mr, rows), 0);
				ccv_nnc_tensor_t* const hb1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mm, rows), 0);
				ccv_nnc_tensor_t* const hb2 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mr, rows), 0);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ham, ha), TENSOR_LIST(ga, gar), 0);
				REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq, gbias), TENSOR_LIST(gb1), 0), CCV_NNC_EXEC_SUCCESS, "FTQ fold GEMM M=%d runs", mm);
				REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(gar, gr, gbias), TENSOR_LIST(gb2), 0), CCV_NNC_EXEC_SUCCESS, "8I_ROWWISE GEMM M=%d runs", mr);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb1, gb2), TENSOR_LIST(hb1, hb2), 0);
				if (mm >= 9) {
					REQUIRE_EQ(memcmp(hb1->data.u8, hb2->data.u8, (size_t)mm * rows * 2), 0, "FTQ fold %dx%d n%d pass %d GEMM M=%d equals 8I_ROWWISE", rows, cols, n, pass, mm);
				} else {
					// The fused GEMV against an FP64 sum of the reference codes: within two FP16 roundings of the
					// result plus FP32 summation error (bounded by the sum of |terms|).
					float* const f1 = (float*)ccmalloc(sizeof(float) * mm * rows);
					ccv_half_precision_to_float((uint16_t*)hb1->data.u8, f1, (size_t)mm * rows);
					float* const fa = (float*)ccmalloc(sizeof(float) * mm * cols);
					ccv_half_precision_to_float((uint16_t*)ham->data.u8, fa, (size_t)mm * cols);
					int bad = 0;
					for (i = 0; i < mm && !bad; i++)
						for (j = 0; j < rows && !bad; j++)
						{
							double sum = 0, magnitude = 0;
							for (k = 0; k < (size_t)cols; k++)
							{
								const double term = (double)q8[(size_t)j * cols + k] * fa[(size_t)i * cols + k];
								sum += term;
								magnitude += fabs(term);
							}
							const double expected = sum * scales[j] + bias[j];
							const double err = fabs((double)f1[(size_t)i * rows + j] - expected);
							if (err > fabs(expected) * (2.0 / 2048) + magnitude * scales[j] * 1e-6 + 1e-6)
								bad = 1;
						}
					ccfree(fa);
					ccfree(f1);
					REQUIRE(!bad, "FTQ fold %dx%d n%d GEMV M=%d within rounding of the FP64 sum", rows, cols, n, mm);
				}
				ccv_nnc_tensor_free(hb2);
				ccv_nnc_tensor_free(hb1);
				ccv_nnc_tensor_free(gb2);
				ccv_nnc_tensor_free(gb1);
				ccv_nnc_tensor_free(ga);
				ccv_nnc_tensor_free(gar);
				ccv_nnc_tensor_free(ham);
				ccv_nnc_tensor_free(ha);
			}
		}
		if (!(old_flags & CCV_NNC_DISABLE_MFA_ANE))
			ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_ANE);
		ccfree(bias);
		ccfree(scales);
		ccfree(q8);
		ccv_nnc_tensor_free(gr);
		ccv_nnc_tensor_free(hr);
		ccv_nnc_tensor_free(gbias);
		ccv_nnc_tensor_free(hbias);
		ccv_nnc_tensor_free(hout);
		ccv_nnc_tensor_free(gout);
		ccv_nnc_tensor_free(gq);
		ccv_nnc_tensor_free(hq);
	}
	ccfree(base);
}

TEST_CASE("mps ftq fused gemv takes 4 to 8 rows of a folded table, also with a bias and an activation view at a row offset")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	int8_t* const base = ftq_fold_base_new(0x0f18u);
	const int slot = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	REQUIRE(slot >= 1, "folded table registers");
	const int rows = 272, cols = 512, n = 40;
	const int format = ftq_format(n) | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT);
	ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
	ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
	ftq_fill(hq->data.u8, ccv_nnc_tensor_data_size_without_padding(hq->info), format, rows, cols, 0xf1f1u);
	ccv_nnc_tensor_param_t bias_params = ftq_params(CCV_TENSOR_CPU_MEMORY, rows, 0);
	bias_params.dim[1] = 0;
	ccv_nnc_tensor_t* const hbias = ccv_nnc_tensor_new(0, bias_params, 0);
	bias_params.type = CCV_TENSOR_GPU_MEMORY;
	ccv_nnc_tensor_t* const gbias = ccv_nnc_tensor_new(0, bias_params, 0);
	int i, k;
	for (i = 0; i < rows; i++)
	{
		const float v = ftq_bias_value(i);
		ccv_float_to_half_precision(&v, (uint16_t*)hbias->data.u8 + i, 1);
	}
	// 10 activation rows; the GEMMs below take rows 1 .. M, as a view (dataof > 0) and as a copy.
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, 10, cols), 0);
	for (i = 0; i < 10; i++)
		for (k = 0; k < cols; k++)
		{
			const float v = ftq_activation_value(i, k);
			ccv_float_to_half_precision(&v, (uint16_t*)ha->data.u8 + (size_t)i * cols + k, 1);
		}
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, 10, cols), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq, hbias, ha), TENSOR_LIST(gq, gbias, ga), 0);
	int m, with_bias;
	for (m = 4; m <= 9; m++)
		for (with_bias = 0; with_bias < 2; with_bias++)
		{
			ccv_nnc_tensor_view_t* const av = ccv_nnc_tensor_view_new(ga, ftq_params(CCV_TENSOR_GPU_MEMORY, m, cols), DIM_ALLOC(1, 0), DIM_ALLOC(cols, 1));
			ccv_nnc_tensor_t* const hc = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, cols), 0);
			memcpy(hc->data.u8, ha->data.u8 + (size_t)cols * 2, (size_t)m * cols * 2);
			ccv_nnc_tensor_t* const gc = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, cols), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hc), TENSOR_LIST(gc), 0);
			ccv_nnc_tensor_t* const gb1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, rows), 0);
			ccv_nnc_tensor_t* const gb2 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, rows), 0);
			ccv_nnc_tensor_t* const hb1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, rows), 0);
			ccv_nnc_tensor_t* const hb2 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, rows), 0);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)av, gq, with_bias ? gbias : 0), TENSOR_LIST(gb1), 0), CCV_NNC_EXEC_SUCCESS, "M=%d bias=%d view runs", m, with_bias);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(gc, gq, with_bias ? gbias : 0), TENSOR_LIST(gb2), 0), CCV_NNC_EXEC_SUCCESS, "M=%d bias=%d copy runs", m, with_bias);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb1, gb2), TENSOR_LIST(hb1, hb2), 0);
			REQUIRE_EQ(memcmp(hb1->data.u8, hb2->data.u8, (size_t)m * rows * 2), 0, "M=%d bias=%d: the activation view at row 1 equals its copy", m, with_bias);
			// Up to 8 rows (the fused GEMV), each output row is the same row's GEMV alone within FP16 rounding; 9 rows
			// take the scaled GEMM, which quantizes the activations.
			if (m <= 8) {
			float* const f = (float*)ccmalloc(sizeof(float) * m * rows);
			ccv_half_precision_to_float((uint16_t*)hb1->data.u8, f, (size_t)m * rows);
			int bad = 0;
			for (i = 0; i < m; i++)
			{
				ccv_nnc_tensor_view_t* const a1 = ccv_nnc_tensor_view_new(ga, ftq_params(CCV_TENSOR_GPU_MEMORY, 1, cols), DIM_ALLOC(1 + i, 0), DIM_ALLOC(cols, 1));
				ccv_nnc_tensor_t* const g1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, 1, rows), 0);
				ccv_nnc_tensor_t* const h1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, 1, rows), 0);
				REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)a1, gq, with_bias ? gbias : 0), TENSOR_LIST(g1), 0), CCV_NNC_EXEC_SUCCESS, "row %d runs", i);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(g1), TENSOR_LIST(h1), 0);
				float* const f1 = (float*)ccmalloc(sizeof(float) * rows);
				ccv_half_precision_to_float((uint16_t*)h1->data.u8, f1, rows);
				for (k = 0; k < rows; k++)
					if (fabsf(f1[k] - f[(size_t)i * rows + k]) > fabsf(f1[k]) * (2.0f / 1024) + 1e-3f)
						bad++;
				ccfree(f1);
				ccv_nnc_tensor_free(h1);
				ccv_nnc_tensor_free(g1);
				ccv_nnc_tensor_view_free(a1);
			}
			ccfree(f);
			REQUIRE_EQ(bad, 0, "M=%d bias=%d: each row within FP16 rounding of its one-row GEMV", m, with_bias);
			}
			ccv_nnc_tensor_free(hb2);
			ccv_nnc_tensor_free(hb1);
			ccv_nnc_tensor_free(gb2);
			ccv_nnc_tensor_free(gb1);
			ccv_nnc_tensor_free(gc);
			ccv_nnc_tensor_free(hc);
			ccv_nnc_tensor_view_free(av);
		}
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(ha);
	ccv_nnc_tensor_free(gbias);
	ccv_nnc_tensor_free(hbias);
	ccv_nnc_tensor_free(gq);
	ccv_nnc_tensor_free(hq);
	ccfree(base);
}

TEST_CASE("cpu ftq decode takes the fold from the codebook slot, and only for ftq")
{
	int8_t* const base = ftq_fold_base_new(0x0f23u);
	const int plain = ccv_nnc_codebook_register(base, 512);
	const int folded = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	REQUIRE(plain >= 1 && folded >= 1 && plain != folded, "the same pairs register plain and folded");
	const int rows = 64, cols = 1024;
	const int base_format = ftq_format(24);
	const size_t size = ccv_nnc_8i_rowwise_x_data_size(base_format, CCV_16F, (size_t)rows * cols, cols);
	const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(base_format, rows, cols);
	uint8_t* const data = (uint8_t*)ccmalloc(size);
	uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
	int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
	float* const scales = (float*)ccmalloc(sizeof(float) * rows);
	ftq_fill(data, size, base_format, rows, cols, 0x77u);
	ccv_half_precision_to_float((uint16_t*)(data + schedule.scale_offset), scales, rows);
	// The same blob with the plain and the folded slot: each decodes as its reference.
	int f;
	for (f = 0; f < 2; f++)
	{
		const int format = base_format | ((f ? folded : plain) << CCV_NNC_CODEBOOK_SLOT_SHIFT);
		if (f)
			ftq_ref_decode_fold(data, rows, cols, schedule.tile_bits, base, q8);
		else
			ftq_ref_decode_matrix(data, rows, cols, schedule.tile_bits, base, 9, q8);
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(data, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, out, (size_t)rows * cols), 0, "FTQ with the %s slot decodes", f ? "folded" : "plain");
		size_t k, mismatches = 0;
		for (k = 0; k < (size_t)rows * cols; k++)
		{
			const float v = (float)q8[k] * scales[k / cols];
			uint16_t e;
			ccv_float_to_half_precision(&v, &e, 1);
			mismatches += out[k] != e;
		}
		REQUIRE_EQ((int)mismatches, 0, "FTQ with the %s slot decodes as its reference", f ? "folded" : "plain");
	}
	// A folded slot names a table for FTQ only.
	const int tmcq_format = CCV_NNC_QX_8I_ROWWISE_TMCQ_N20 | (folded << CCV_NNC_CODEBOOK_SLOT_SHIFT);
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(tmcq_format, CCV_16F, (size_t)rows * cols, cols) > 0 ? ccv_nnc_dequantize_8i_rowwise_x(data, CCV_16F, CCV_TENSOR_CPU_MEMORY, ccv_nnc_8i_rowwise_x_data_size(tmcq_format, CCV_16F, (size_t)rows * cols, cols), cols, tmcq_format, out, (size_t)rows * cols) : -1, -1, "TMCQ with a folded slot");
	ccfree(scales);
	ccfree(q8);
	ccfree(out);
	ccfree(data);
	ccfree(base);
}

TEST_CASE("an ftq checkpoint with a folded table inline reads into the folded slot, and bad prefix flags or a broken blob fail to load")
{
	int8_t* const base = ftq_fold_base_new(0x0f31u);
	const int plain = ccv_nnc_codebook_register(base, 512);
	const int folded = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	REQUIRE(plain >= 1 && folded >= 1, "base table registers");
	// 4 x 63 n24 tiles end 64 bytes short of 128: the code has padding after it.
	const int rows = 64, cols = 1008;
	// The base table inline, its flags word naming the fold.
	const int file_format = ccv_nnc_8i_rowwise_x_with_inline_codebook(ftq_format(24), 512);
	const size_t prefix = ccv_nnc_8i_rowwise_x_inline_codebook_size(file_format);
	const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(ftq_format(24), rows, cols);
	REQUIRE(schedule.code_bits / 8 < schedule.scale_offset, "padding follows the code");
	sqlite3* db = 0;
	REQUIRE_EQ(sqlite3_open(":memory:", &db), SQLITE_OK, "in-memory database opens");
	// flags: the prefix flags word; broken: 0 as filled, 1 a non-zero padding byte, 2 a negative scale.
	const struct { const char* name; uint32_t flags; int folded; int broken; } tensors[] = {
		{ "w_fold", CCV_NNC_CODEBOOK_FOLD, 1, 0 },
		{ "w_plain", 0, 0, 0 },
		{ "w_bad_flags", 2, -1, 0 },
		{ "w_padding", CCV_NNC_CODEBOOK_FOLD, -1, 1 },
		{ "w_negative_scale", 0, -1, 2 },
	};
	const int tensor_count = (int)(sizeof(tensors) / sizeof(tensors[0]));
	int i;
	for (i = 0; i < tensor_count; i++)
	{
		ccv_nnc_tensor_t* const t = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), file_format), 0);
		REQUIRE_EQ(ccv_nnc_codebook_serialize_inline(plain, t->data.u8, prefix), prefix, "the base table serializes");
		memcpy(t->data.u8 + 16 + 1024, &tensors[i].flags, 4);
		uint8_t* const blob = t->data.u8 + prefix;
		ftq_fill(blob, ccv_nnc_tensor_data_size_without_padding(t->info) - prefix, ftq_format(24), rows, cols, 0x99u + i);
		if (tensors[i].broken == 1)
			blob[schedule.scale_offset - 1] = 1;
		else if (tensors[i].broken == 2)
			blob[schedule.scale_offset + 1] |= 0x80;
		REQUIRE_EQ(ccv_nnc_tensor_write(t, db, tensors[i].name, 0), CCV_IO_FINAL, "%s writes", tensors[i].name);
		ccv_nnc_tensor_free(t);
	}
	for (i = 0; i < tensor_count; i++)
	{
		ccv_nnc_tensor_t* restored = 0;
		const int result = ccv_nnc_tensor_read(db, tensors[i].name, 0, 0, 0, &restored);
		if (tensors[i].folded < 0)
		{
			REQUIRE(result != CCV_IO_FINAL && !restored, "%s is rejected", tensors[i].name);
			continue;
		}
		REQUIRE_EQ(result, CCV_IO_FINAL, "%s reads", tensors[i].name);
		REQUIRE_EQ(restored->info.reserved, file_format, "%s keeps the inline bits", tensors[i].name);
		const int resolved = ccv_nnc_8i_rowwise_x_resolve_inline(restored->data.u8, ccv_nnc_tensor_data_size_without_padding(restored->info), restored->info.reserved);
		REQUIRE(resolved >= 0, "%s resolves", tensors[i].name);
		const int slot = ccv_nnc_codebook_slot_of(resolved);
		REQUIRE_EQ(ccv_nnc_codebook_flags(slot), tensors[i].folded ? CCV_NNC_CODEBOOK_FOLD : 0, "%s slot flags", tensors[i].name);
		REQUIRE_EQ(slot, tensors[i].folded ? folded : plain, "%s takes the %s slot", tensors[i].name, tensors[i].folded ? "folded" : "plain");
		uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(restored->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, ccv_nnc_tensor_data_size_without_padding(restored->info), cols, restored->info.reserved, out, (size_t)rows * cols), 0, "%s decodes", tensors[i].name);
		ccfree(out);
		ccv_nnc_tensor_free(restored);
	}
	sqlite3_close(db);
	ccfree(base);
}

// Tile-row boundaries of the int8 decode, which runs in blocks of 2 neighbouring tiles x 16 rows: 1, 3, 13 and 17 tile
// rows (16 x 256, 48 x 256, 208 x 768, 272 x 512), at rates with three (n <= 48) and four (n > 48) words per lane.
// GPU int8 decode, CPU decode and the one-hot fused GEMV (M = 1 .. 3) must equal
// the reference bit for bit, for the built-in table and a quadrant-folded one.
TEST_CASE("mps ftq decode is exact across odd tile-row counts with the built-in and a folded table")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	int8_t* const base = ftq_fold_base_new(0xb0d7u);
	const int fold_slot = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	REQUIRE(fold_slot >= 1, "folded table registers");
	static const int shapes[][2] = { { 16, 256 }, { 48, 256 }, { 208, 768 }, { 272, 512 } };
	static const int rates[] = { 16, 22, 48, 56, 64, 66, 72, 86, 88 };
	int s, r, folded;
	for (s = 0; s < (int)(sizeof(shapes) / sizeof(shapes[0])); s++)
		for (r = 0; r < (int)(sizeof(rates) / sizeof(rates[0])); r++)
			for (folded = 0; folded < 2; folded++)
			{
				const int rows = shapes[s][0], cols = shapes[s][1], n = rates[r];
				const int format = ftq_format(n) | ((folded ? fold_slot : 0) << CCV_NNC_CODEBOOK_SLOT_SHIFT);
				const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
				ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
				ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
				const size_t size = ccv_nnc_tensor_data_size_without_padding(hq->info);
				ftq_fill(hq->data.u8, size, format, rows, cols, 0xb0d0u + s * 16 + r * 2 + folded);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq), TENSOR_LIST(gq), 0);
				int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
				if (folded)
					ftq_ref_decode_fold(hq->data.u8, rows, cols, schedule.tile_bits, base, q8);
				else
					ftq_ref_decode_matrix(hq->data.u8, rows, cols, schedule.tile_bits, ccv_nnc_trellis_builtin_table, 9, q8);
				float* const scales = (float*)ccmalloc(sizeof(float) * rows);
				ccv_half_precision_to_float((uint16_t*)(hq->data.u8 + schedule.scale_offset), scales, rows);
				// CPU decode.
				uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
				REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(hq->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, out, (size_t)rows * cols), 0, "FTQ %dx%d n%d fold %d CPU decode runs", rows, cols, n, folded);
				size_t k, cpu_mismatches = 0;
				for (k = 0; k < (size_t)rows * cols; k++)
				{
					const float v = (float)q8[k] * scales[k / cols];
					uint16_t e;
					ccv_float_to_half_precision(&v, &e, 1);
					cpu_mismatches += out[k] != e;
				}
				ccfree(out);
				REQUIRE_EQ((int)cpu_mismatches, 0, "FTQ %dx%d n%d fold %d CPU decode", rows, cols, n, folded);
				// GPU int8 decode, codes and scales.
				const size_t out_scale_offset = ((size_t)rows * cols + 127) & ~(size_t)127;
				const size_t out_bytes = out_scale_offset + rows * 2;
				ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, (int)((out_bytes + 3) / 4)), 0);
				ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, (int)((out_bytes + 3) / 4)), 0);
				ccv_nnc_mps_dequantize_8i_rowwise_x_to_8i_rowwise(gq->data.u8, CCV_16F, size, cols, format, gout->data.u8, (size_t)rows * cols, 0);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
				REQUIRE_EQ(memcmp(hout->data.u8, q8, (size_t)rows * cols), 0, "FTQ %dx%d n%d fold %d GPU codes", rows, cols, n, folded);
				REQUIRE_EQ(memcmp(hout->data.u8 + out_scale_offset, hq->data.u8 + schedule.scale_offset, rows * 2), 0, "FTQ %dx%d n%d fold %d GPU scales", rows, cols, n, folded);
				// One-hot fused GEMV.
				ccv_nnc_tensor_param_t bias_params = ftq_params(CCV_TENSOR_CPU_MEMORY, rows, 0);
				bias_params.dim[1] = 0;
				ccv_nnc_tensor_t* const hbias = ccv_nnc_tensor_new(0, bias_params, 0);
				bias_params.type = CCV_TENSOR_GPU_MEMORY;
				ccv_nnc_tensor_t* const gbias = ccv_nnc_tensor_new(0, bias_params, 0);
				float* const bias = (float*)ccmalloc(sizeof(float) * rows);
				int j, m;
				for (j = 0; j < rows; j++)
				{
					const float v = ftq_bias_value(j);
					ccv_float_to_half_precision(&v, (uint16_t*)hbias->data.u8 + j, 1);
				}
				ccv_half_precision_to_float((uint16_t*)hbias->data.u8, bias, rows);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hbias), TENSOR_LIST(gbias), 0);
				for (m = 1; m <= 3; m++)
					REQUIRE_EQ(ftq_onehot_mismatches(gq, gbias, q8, scales, bias, rows, cols, m), 0, "FTQ %dx%d n%d fold %d GEMV M=%d one-hot", rows, cols, n, folded, m);
				ccfree(bias);
				ccv_nnc_tensor_free(gbias);
				ccv_nnc_tensor_free(hbias);
				ccv_nnc_tensor_free(hout);
				ccv_nnc_tensor_free(gout);
				ccfree(scales);
				ccfree(q8);
				ccv_nnc_tensor_free(gq);
				ccv_nnc_tensor_free(hq);
			}
	ccfree(base);
}

// Variable-rate FTQ (CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N16). Tile row rates follow the r6a level set: nm + {-12, -8, -4, 0,
// +4, +12} by tile row mod 6, clamped to 8 ... 88 (every prefix of the offsets sums to at most nm per tile row).
static int ftq_vr_format(const int nm)
{
	return CCV_NNC_QX_8I_ROWWISE_FTQ_VR_BLOCK_FIRST + (nm - 8) / 2;
}

static void ftq_vr_rates(const int tile_rows, const int nm, int* const rates)
{
	static const int deltas[6] = { -12, -8, -4, 0, 4, 12 };
	int r;
	for (r = 0; r < tile_rows; r++)
	{
		const int n = nm + deltas[r % 6];
		rates[r] = n < 8 ? 8 : n > 88 ? 88 : n;
	}
}

// A variable-rate FTQ blob at the given tile row rates: offsets, random code words, zero padding, random FP16 scales.
static void ftq_vr_fill(uint8_t* const data, const size_t size, const int format, const int rows, const int cols, const int* const rates, uint32_t seed)
{
	const int tile_rows = rows / 16, tiles = cols / 16;
	memset(data, 0, size);
	int r;
	uint32_t* const off = (uint32_t*)data;
	off[0] = 0;
	for (r = 0; r < tile_rows; r++)
		off[r + 1] = off[r] + (uint32_t)(tiles * rates[r] / 2);
	uint32_t* const code = off + tile_rows + 1;
	uint32_t w;
	for (w = 0; w < off[tile_rows]; w++)
		code[w] = ftq_rng_next(&seed);
	const size_t scale_offset = size - 2 * rows;
	float* const scales = (float*)ccmalloc(sizeof(float) * rows);
	for (r = 0; r < rows; r++)
		scales[r] = (float)((ftq_rng_next(&seed) >> 8) & 0xffff) / 65536.0f * 0.02f + 1e-4f;
	ccv_float_to_half_precision(scales, (uint16_t*)(data + scale_offset), rows);
	ccfree(scales);
}

// The reference decode of a variable-rate FTQ blob: tile row r is static-rate FTQ at rate n_r from word off[r] of the
// code.
static void ftq_vr_ref_decode(const uint8_t* const data, const int rows, const int cols, const int8_t* const table, const int folded, int8_t* const q8)
{
	const int tile_rows = rows / 16, tiles = cols / 16;
	const uint32_t* const off = (const uint32_t*)data;
	const uint8_t* const code = (const uint8_t*)(off + tile_rows + 1);
	int r;
	for (r = 0; r < tile_rows; r++)
	{
		const uint32_t high = 16u * (2u * (off[r + 1] - off[r]) / tiles);
		if (folded)
			ftq_ref_decode_fold(code + 4 * (size_t)off[r], 16, cols, high, table, q8 + (size_t)r * 16 * cols);
		else
			ftq_ref_decode_matrix(code + 4 * (size_t)off[r], 16, cols, high, table, 9, q8 + (size_t)r * 16 * cols);
	}
}

// CPU decode, GPU int8 decode (codes and scales) and, with gemv, the one-hot fused GEMV for M = 1 .. 3 against the
// reference codes q8, bit for bit. Returns the CPU decode in out and the number of failed checks (each printed).
#define FTQ_VR_EXPECT(cond, ...) do { if (!(cond)) { printf("\n\tFAILED: "); printf(__VA_ARGS__); failures++; } } while (0)
static int ftq_vr_decodes(ccv_nnc_tensor_t* const hq, ccv_nnc_tensor_t* const gq, const int format, const int8_t* const q8, const int rows, const int cols, const int gemv, uint16_t* const out, const char* const what)
{
	int failures = 0;
	const size_t size = ccv_nnc_tensor_data_size_without_padding(hq->info);
	const size_t scale_offset = size - 2 * rows;
	float* const scales = (float*)ccmalloc(sizeof(float) * rows);
	ccv_half_precision_to_float((uint16_t*)(hq->data.u8 + scale_offset), scales, rows);
	FTQ_VR_EXPECT(ccv_nnc_dequantize_8i_rowwise_x(hq->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, out, (size_t)rows * cols) == 0, "%s CPU decode runs", what);
	size_t k, mismatches = 0;
	for (k = 0; k < (size_t)rows * cols; k++)
	{
		const float v = (float)q8[k] * scales[k / cols];
		uint16_t e;
		ccv_float_to_half_precision(&v, &e, 1);
		mismatches += out[k] != e;
	}
	FTQ_VR_EXPECT(mismatches == 0, "%s CPU decode, %zu mismatches", what, mismatches);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq), TENSOR_LIST(gq), 0);
	const size_t out_scale_offset = ((size_t)rows * cols + 127) & ~(size_t)127;
	const size_t out_bytes = out_scale_offset + rows * 2;
	ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, (int)((out_bytes + 3) / 4)), 0);
	ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, (int)((out_bytes + 3) / 4)), 0);
	ccv_nnc_mps_dequantize_8i_rowwise_x_to_8i_rowwise(gq->data.u8, CCV_16F, size, cols, format, gout->data.u8, (size_t)rows * cols, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
	FTQ_VR_EXPECT(memcmp(hout->data.u8, q8, (size_t)rows * cols) == 0, "%s GPU int8 codes", what);
	FTQ_VR_EXPECT(memcmp(hout->data.u8 + out_scale_offset, hq->data.u8 + scale_offset, rows * 2) == 0, "%s GPU int8 scales", what);
	ccv_nnc_tensor_free(hout);
	ccv_nnc_tensor_free(gout);
	if (gemv)
	{
		ccv_nnc_tensor_param_t bias_params = ftq_params(CCV_TENSOR_CPU_MEMORY, rows, 0);
		bias_params.dim[1] = 0;
		ccv_nnc_tensor_t* const hbias = ccv_nnc_tensor_new(0, bias_params, 0);
		bias_params.type = CCV_TENSOR_GPU_MEMORY;
		ccv_nnc_tensor_t* const gbias = ccv_nnc_tensor_new(0, bias_params, 0);
		float* const bias = (float*)ccmalloc(sizeof(float) * rows);
		int j, m;
		for (j = 0; j < rows; j++)
		{
			const float v = ftq_bias_value(j);
			ccv_float_to_half_precision(&v, (uint16_t*)hbias->data.u8 + j, 1);
		}
		ccv_half_precision_to_float((uint16_t*)hbias->data.u8, bias, rows);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hbias), TENSOR_LIST(gbias), 0);
		for (m = 1; m <= 3; m++)
		{
			const int gemv_mismatches = ftq_onehot_mismatches(gq, gbias, q8, scales, bias, rows, cols, m);
			FTQ_VR_EXPECT(gemv_mismatches == 0, "%s GEMV M=%d one-hot, %d mismatches", what, m, gemv_mismatches);
		}
		ccfree(bias);
		ccv_nnc_tensor_free(gbias);
		ccv_nnc_tensor_free(hbias);
	}
	ccfree(scales);
	return failures;
}

TEST_CASE("ftq_vr enum block, sizes and the rate formula")
{
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N16, 100, "FTQ_VR codec ids are 96 + (nm - 8) / 2");
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N64, 124, "FTQ_VR codec ids are 96 + (nm - 8) / 2");
	// QuantStar's CCV_FTQ_VR_FORMAT_IDS: ftq_vr_n66 ... ftq_vr_n88 = 125 ... 136.
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N66, 125, "FTQ_VR codec ids are 96 + (nm - 8) / 2");
	REQUIRE_EQ(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N88, 136, "FTQ_VR codec ids are 96 + (nm - 8) / 2");
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_vr_rate(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N20), 20, "nm20");
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_vr_rate(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N66), 66, "nm66");
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_vr_rate(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N88), 88, "nm88");
	int code;
	for (code = CCV_NNC_QX_8I_ROWWISE_FTQ_VR_BLOCK_FIRST; code <= CCV_NNC_QX_8I_ROWWISE_FTQ_VR_BLOCK_LAST; code++)
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_is_ftq_vr(code), code >= CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N16 && code <= CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N88, "code %d is open exactly for nm 16 ... 88", code);
	REQUIRE(!ccv_nnc_8i_rowwise_x_is_ftq_vr(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_BLOCK_FIRST) && !ccv_nnc_8i_rowwise_x_is_ftq_vr(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N88 + 1) && !ccv_nnc_8i_rowwise_x_is_ftq(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N20) && !ccv_nnc_8i_rowwise_x_is_ftq(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N88), "only the open variable-rate codes");
	// 48 x 512 at nm88: scale_offset = align128(16 + 3 * 32 * 2 * 88) = 16896 + 128 = 17024.
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N88, CCV_16F, 48 * 512, 512), 17024 + 96, "nm88 blob size");
	// 48 x 512: R = 3, C = 32, scale_offset = align128(16 + 3 * 32 * 2 * 20) = 3968.
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N20, CCV_16F, 48 * 512, 512), 3968 + 96, "blob size");
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_data_size(CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N20, CCV_32F, 48 * 512, 512), 0, "FP16 only");
}

// Only n (FTQ) and nm (FTQ_VR) 16 .. 88 are open: the other codes of both blocks neither quantize, decode nor load, and a
// variable-rate tile row rate above 88 does not quantize.
TEST_CASE("ftq and ftq_vr codes above n88 do not quantize, decode or load")
{
	enum { rows = 16, cols = 256, count = rows * cols };
	static uint16_t half[count];
	static uint8_t blob[count * 4];
	static uint16_t out[count];
	static const int rates[] = { 90, 100, 120, 134 };
	int i, vr;
	for (vr = 0; vr < 2; vr++)
		for (i = 0; i < (int)(sizeof(rates) / sizeof(rates[0])); i++)
		{
			const int n = rates[i];
			const int format = vr ? ftq_vr_format(n) : ftq_format(n);
			REQUIRE(!ccv_nnc_8i_rowwise_x_is_tiled(format) && !ccv_nnc_8i_rowwise_x_codebook_is_valid(format), "%s n%d is not a format", vr ? "FTQ_VR" : "FTQ", n);
			const int row_rates[1] = { n };
			const size_t written = vr ? ccv_nnc_quantize_8i_rowwise_x_ftq_vr(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, format, row_rates, blob, sizeof(blob)) : ccv_nnc_quantize_8i_rowwise_x(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, format, 0, 0, 0, 0, blob, sizeof(blob));
			REQUIRE_EQ(written, 0, "%s n%d does not quantize", vr ? "FTQ_VR" : "FTQ", n);
			REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(blob, CCV_16F, CCV_TENSOR_CPU_MEMORY, sizeof(blob), cols, format, out, count), -1, "%s n%d does not decode", vr ? "FTQ_VR" : "FTQ", n);
		}
	// FTQ_VR_N88 takes tile row rates up to 88.
	const int rates_over[1] = { 90 };
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x_ftq_vr(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N88, rates_over, blob, sizeof(blob)), 0, "a tile row at n90 does not quantize");
	// A checkpoint of an FTQ_N88 / FTQ_VR_N88 weight whose stored format is moved to n90 fails to load.
	sqlite3* db = 0;
	REQUIRE_EQ(sqlite3_open(":memory:", &db), SQLITE_OK, "in-memory database opens");
	for (vr = 0; vr < 2; vr++)
	{
		const int format = vr ? CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N88 : CCV_NNC_QX_8I_ROWWISE_FTQ_N88;
		ccv_nnc_tensor_t* const t = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(t->info);
		const int row_rates[1] = { 88 };
		REQUIRE_EQ(vr ? ccv_nnc_quantize_8i_rowwise_x_ftq_vr(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, format, row_rates, t->data.u8, size) : ccv_nnc_quantize_8i_rowwise_x(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, format, 0, 0, 0, 0, t->data.u8, size), size, "n88 quantizes");
		const char* const name = vr ? "vr" : "sr";
		REQUIRE_EQ(ccv_nnc_tensor_write(t, db, name, 0), CCV_IO_FINAL, "%s writes", name);
		ccv_nnc_tensor_t* restored = 0;
		REQUIRE_EQ(ccv_nnc_tensor_read(db, name, 0, 0, 0, &restored), CCV_IO_FINAL, "%s n88 loads", name);
		ccv_nnc_tensor_free(restored);
		sqlite3_stmt* stmt = 0;
		REQUIRE_EQ(sqlite3_prepare_v2(db, "UPDATE tensors SET datatype=$datatype WHERE name=$name", -1, &stmt, 0), SQLITE_OK, "update prepares");
		const int moved = format + 1;
		sqlite3_bind_int64(stmt, 1, ((sqlite_int64)moved << 32) | (unsigned int)t->info.datatype);
		sqlite3_bind_text(stmt, 2, name, -1, 0);
		REQUIRE_EQ(sqlite3_step(stmt), SQLITE_DONE, "the stored format moves to n90");
		sqlite3_finalize(stmt);
		restored = 0;
		REQUIRE_EQ(ccv_nnc_tensor_read(db, name, 0, 0, 0, &restored), CCV_IO_ERROR, "%s n90 does not load", name);
		REQUIRE(restored == 0, "%s leaves no tensor", name);
		REQUIRE_EQ(ccv_nnc_tensor_read(db, name, 0, CCV_NNC_TENSOR_READ_METADATA_ONLY, 0, &restored), CCV_IO_ERROR, "%s n90 metadata does not load", name);
		ccv_nnc_tensor_free(t);
	}
	sqlite3_close(db);
}

TEST_CASE("mps ftq_vr decode matches the reference on CPU, GPU int8 and fused GEMV across odd tile-row counts with the built-in and a folded table")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	int8_t* const base = ftq_fold_base_new(0x7a11u);
	const int fold_slot = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	REQUIRE(fold_slot >= 1, "folded table registers");
	// 1, 3, 13 and 17 tile rows; 1024 x 1024 has 2^16 row segments (one block per thread folded), 4096 x 4096 2^20 (two).
	static const int shapes[][3] = { { 16, 256, 1 }, { 48, 256, 1 }, { 208, 768, 1 }, { 272, 512, 1 }, { 1024, 1024, 0 }, { 4096, 4096, 0 } };
	// nm72 has the tile row rates 60 ... 84 (across 64), nm88 76 ... 88.
	static const int means[] = { 20, 32, 72, 88 };
	int s, m, folded;
	for (s = 0; s < (int)(sizeof(shapes) / sizeof(shapes[0])); s++)
		for (m = 0; m < (int)(sizeof(means) / sizeof(means[0])); m++)
			for (folded = 0; folded < 2; folded++)
			{
				const int rows = shapes[s][0], cols = shapes[s][1], nm = means[m];
				if (rows > 1024 && nm != 20)
					continue;
				const int format = ftq_vr_format(nm) | ((folded ? fold_slot : 0) << CCV_NNC_CODEBOOK_SLOT_SHIFT);
				int* const rates = (int*)ccmalloc(sizeof(int) * (rows / 16));
				ftq_vr_rates(rows / 16, nm, rates);
				ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
				ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
				const size_t size = ccv_nnc_tensor_data_size_without_padding(hq->info);
				ftq_vr_fill(hq->data.u8, size, format, rows, cols, rates, 0x7a00u + s * 8 + m * 2 + folded);
				REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_vr_check(hq->data.u8, size, format, rows, cols, 0), 0, "the filled blob passes the checks");
				int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
				ftq_vr_ref_decode(hq->data.u8, rows, cols, folded ? base : ccv_nnc_trellis_builtin_table, folded, q8);
				uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
				char what[128];
				snprintf(what, sizeof(what), "FTQ_VR %dx%d nm%d fold %d", rows, cols, nm, folded);
				REQUIRE_EQ(ftq_vr_decodes(hq, gq, format, q8, rows, cols, shapes[s][2], out, what), 0, "%s decodes bit for bit", what);
				ccfree(out);
				ccfree(q8);
				ccfree(rates);
				ccv_nnc_tensor_free(gq);
				ccv_nnc_tensor_free(hq);
			}
	ccfree(base);
}

TEST_CASE("ftq_vr quantize round trip at r6a rates: CPU, GPU int8 and fused GEMV agree and stay within the error bound")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	static const int shapes[][2] = { { 16, 256 }, { 48, 512 }, { 208, 256 }, { 272, 256 } };
	// nm66 has the tile row rates 54 ... 78 (across 64), nm88 76 ... 88.
	static const int means[] = { 20, 32, 66, 88 };
	// Upper bounds on sum (x - x_hat)^2 / sum x^2 per shape and mean rate (one tile row of 16 x 256 is all n = 8).
	static const double bounds[4][4] = { { 0.46, 0.17, 0.014, 0.0081 }, { 0.35, 0.13, 0.0115, 0.0088 }, { 0.26, 0.095, 0.0105, 0.0085 }, { 0.25, 0.093, 0.010, 0.0085 } };
	int s, m;
	for (s = 0; s < 4; s++)
		for (m = 0; m < 4; m++)
		{
			const int rows = shapes[s][0], cols = shapes[s][1], nm = means[m], count = rows * cols;
			const int format = ftq_vr_format(nm);
			int* const rates = (int*)ccmalloc(sizeof(int) * (rows / 16));
			ftq_vr_rates(rows / 16, nm, rates);
			float* const values = (float*)ccmalloc(sizeof(float) * count);
			uint16_t* const half = (uint16_t*)ccmalloc(sizeof(uint16_t) * count);
			uint32_t state = 0x3c6ef372u + s * 2 + m;
			int i, j;
			for (i = 0; i < rows; i++)
				for (j = 0; j < cols; j++)
				{
					double v = 0;
					int k;
					for (k = 0; k < 4; k++)
						v += (ftq_rng_next(&state) >> 8) / 16777216.0 - 0.5;
					values[i * cols + j] = (float)(v * 0.02 * (1 + i % 5));
				}
			ccv_float_to_half_precision(values, half, count);
			ccv_half_precision_to_float(half, values, count);
			ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
			ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
			const size_t size = ccv_nnc_tensor_data_size_without_padding(hq->info);
			REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x_ftq_vr(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, format, rates, hq->data.u8, size), size, "FTQ_VR %dx%d nm%d quantizes", rows, cols, nm);
			REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_vr_check(hq->data.u8, size, format, rows, cols, 0), 0, "the encoded blob passes the checks");
			const uint32_t* const off = (const uint32_t*)hq->data.u8;
			for (i = 0; i < rows / 16; i++)
				REQUIRE_EQ((int)(2 * (off[i + 1] - off[i]) / (cols / 16)), rates[i], "tile row %d has its rate", i);
			int8_t* const q8 = (int8_t*)ccmalloc(count);
			ftq_vr_ref_decode(hq->data.u8, rows, cols, ccv_nnc_trellis_builtin_table, 0, q8);
			uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * count);
			char what[128];
			snprintf(what, sizeof(what), "FTQ_VR round trip %dx%d nm%d", rows, cols, nm);
			REQUIRE_EQ(ftq_vr_decodes(hq, gq, format, q8, rows, cols, 1, out, what), 0, "%s decodes bit for bit", what);
			double err = 0, energy = 0;
			for (i = 0; i < count; i++)
			{
				float o;
				ccv_half_precision_to_float(out + i, &o, 1);
				err += ((double)o - values[i]) * ((double)o - values[i]);
				energy += (double)values[i] * values[i];
			}
			printf("\n\tFTQ_VR %dx%d nm %d relative error %.6f", rows, cols, nm, err / energy);
			REQUIRE(err / energy < bounds[s][m], "%s relative error %g within %g", what, err / energy, bounds[s][m]);
			// The same rate everywhere is static-rate FTQ at nm: the code words are identical.
			for (i = 0; i < rows / 16; i++)
				rates[i] = nm;
			REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x_ftq_vr(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, format, 0, hq->data.u8, size), size, "one rate quantizes");
			const size_t static_size = ccv_nnc_8i_rowwise_x_data_size(ftq_format(nm), CCV_16F, count, cols);
			uint8_t* const fixed = (uint8_t*)ccmalloc(static_size);
			REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, ftq_format(nm), 0, 0, 0, 0, fixed, static_size), static_size, "static rate quantizes");
			REQUIRE_EQ(memcmp(hq->data.u8 + 4 * (rows / 16 + 1), fixed, (size_t)count / 256 * 2 * nm), 0, "one rate gives the static-rate code");
			REQUIRE_EQ(memcmp(hq->data.u8 + size - 2 * rows, fixed + static_size - 2 * rows, 2 * rows), 0, "and its scales");
			ccfree(fixed);
			ccfree(out);
			ccfree(q8);
			ccv_nnc_tensor_free(gq);
			ccv_nnc_tensor_free(hq);
			ccfree(half);
			ccfree(values);
			ccfree(rates);
		}
}

TEST_CASE("ftq_vr quantize rejects rates outside the format")
{
	enum { rows = 48, cols = 256, count = rows * cols };
	static uint16_t half[count];
	static uint8_t output[count * 4];
	const int format = ftq_vr_format(20);
	const size_t size = ccv_nnc_8i_rowwise_x_data_size(format, CCV_16F, count, cols);
	static const int bad[][3] = { { 20, 20, 21 }, { 6, 20, 20 }, { 66, 8, 8 }, { 24, 24, 20 } }; // odd, below 8, over budget twice
	int i;
	memset(output, 0xa5, sizeof(output));
	for (i = 0; i < 4; i++)
		REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x_ftq_vr(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, format, bad[i], output, size), 0, "rates %d must fail", i);
	// Above 88 within the budget of nm88 (90 + 86 + 88 = 3 * 88).
	const int format88 = ftq_vr_format(88);
	const size_t size88 = ccv_nnc_8i_rowwise_x_data_size(format88, CCV_16F, count, cols);
	REQUIRE(size88 <= sizeof(output), "the nm88 blob fits");
	static const int above[3] = { 90, 86, 88 };
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x_ftq_vr(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, format88, above, output, size88), 0, "90 above 88 must fail");
	static uint16_t big[112 * 256];
	static const int levels[7] = { 8, 10, 12, 14, 16, 18, 20 }; // 7 levels
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x_ftq_vr(big, CCV_16F, CCV_TENSOR_CPU_MEMORY, 112 * 256, 256, format, levels, output, sizeof(output)), 0, "7 levels must fail");
	// 7 levels above 64 (sum 504 within 7 * 78): the levels above n70 count too.
	static const int high_levels[7] = { 66, 68, 70, 72, 74, 76, 78 };
	REQUIRE(ccv_nnc_8i_rowwise_x_data_size(ftq_vr_format(78), CCV_16F, 112 * 256, 256) <= sizeof(output), "the nm78 blob fits");
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x_ftq_vr(big, CCV_16F, CCV_TENSOR_CPU_MEMORY, 112 * 256, 256, ftq_vr_format(78), high_levels, output, sizeof(output)), 0, "7 levels above 64 must fail");
	for (i = 0; i < (int)sizeof(output); i++)
		REQUIRE_EQ(output[i], 0xa5, "rejected calls leave the output untouched");
	static const int ok[3] = { 8, 20, 32 };
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x_ftq_vr(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, format, ok, output, size), size, "8, 20, 32 quantizes");
	// 88, 8 and 70 at nm 56 (sum 166 <= 168): n88 is bit 40 of the level mask, n70 bit 31.
	const int format56 = ftq_vr_format(56);
	const size_t size56 = ccv_nnc_8i_rowwise_x_data_size(format56, CCV_16F, count, cols);
	static const int high[3] = { 88, 8, 70 };
	REQUIRE_EQ(ccv_nnc_quantize_8i_rowwise_x_ftq_vr(half, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, cols, format56, high, output, size56), size56, "88, 8, 70 quantizes");
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_vr_level_mask(output, rows / 16, cols / 16), ((uint64_t)1 << 0) | ((uint64_t)1 << 31) | ((uint64_t)1 << 40), "the offsets give n8, n70 and n88");
	uint64_t level_mask = 0;
	REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_vr_check(output, size56, format56, rows, cols, &level_mask), 0, "88, 8, 70 passes the checks");
	REQUIRE_EQ(level_mask, ((uint64_t)1 << 0) | ((uint64_t)1 << 31) | ((uint64_t)1 << 40), "the check returns the 41-bit level mask");
}

// Each rule of CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N16 broken once: the checkpoint fails to load and the CPU decode returns -1.
TEST_CASE("an ftq_vr checkpoint loads only when every rule of the format holds")
{
	// off = 0, 128, 320, 448 words; the budget is R C nm / 2 = 480.
	enum { rows = 48, cols = 256, tile_rows = 3, tiles = 16 };
	const int format = ftq_vr_format(20);
	static const int rates[tile_rows] = { 16, 24, 16 };
	sqlite3* db = 0;
	REQUIRE_EQ(sqlite3_open(":memory:", &db), SQLITE_OK, "in-memory database opens");
	enum {
		VALID, RATE_BELOW_8, DECREASING, OVER_BUDGET, NOT_MULTIPLE_OF_C, ZERO_RATE, NONZERO_PADDING, NONZERO_LAST_PADDING,
		NEGATIVE_SCALE, NONZERO_FIRST_OFFSET, CASES
	};
	static const char* const names[CASES] = {
		"valid", "a rate below 8", "decreasing offsets", "off[R] over the budget", "a delta not a multiple of C",
		"a delta of 0 (n_r = 0)", "non-zero padding", "non-zero last padding byte", "a negative scale", "off[0] != 0",
	};
	int c;
	for (c = 0; c < CASES; c++)
	{
		ccv_nnc_tensor_t* const t = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(t->info);
		ftq_vr_fill(t->data.u8, size, format, rows, cols, rates, 0x5eedu + c);
		uint8_t* const d = t->data.u8;
		uint32_t* const off = (uint32_t*)d;
		const size_t code_end = 4 * (tile_rows + 1) + 4 * (size_t)off[tile_rows];
		switch (c)
		{
			case RATE_BELOW_8: off[1] = tiles * 6 / 2; break; // n_0 = 6, n_1 = 34
			case DECREASING: off[2] = off[1] - tiles; break;
			case OVER_BUDGET: off[3] = off[2] + tiles * 64 / 2; break; // n_2 = 64, 104 > 60
			case NOT_MULTIPLE_OF_C: off[1] += tiles / 2; break; // deltas 136 and 184, multiples of C / 2 only
			case ZERO_RATE: off[1] = 0; break; // tile row 0 has delta 0
			case NONZERO_PADDING: d[code_end] = 1; break;
			case NONZERO_LAST_PADDING: d[size - 2 * rows - 1] = 1; break;
			case NEGATIVE_SCALE: d[size - 1] |= 0x80; break;
			case NONZERO_FIRST_OFFSET: off[0] = tiles; break;
		}
		char name[32];
		snprintf(name, sizeof(name), "w%d", c);
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_vr_check(d, size, format, rows, cols, 0), c == VALID ? 0 : -1, "%s: check", names[c]);
		uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(d, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, out, (size_t)rows * cols), c == VALID ? 0 : -1, "%s: CPU decode", names[c]);
		ccfree(out);
		REQUIRE_EQ(ccv_nnc_tensor_write(t, db, name, 0), CCV_IO_FINAL, "%s writes", names[c]);
		ccv_nnc_tensor_free(t);
		ccv_nnc_tensor_t* restored = 0;
		const int result = ccv_nnc_tensor_read(db, name, 0, 0, 0, &restored);
		if (c == VALID)
		{
			REQUIRE_EQ(result, CCV_IO_FINAL, "%s loads", names[c]);
			ccv_nnc_tensor_free(restored);
		} else
			REQUIRE(result != CCV_IO_FINAL, "%s fails to load", names[c]);
	}
	sqlite3_close(db);
}

// A 48 x 256 static-rate (n18: 1728 code bytes, so there is padding before the scales) or variable-rate (nm20, tile rows
// at 16, 24, 16) CPU tensor, filled with the built-in table, and its blob size.
static ccv_nnc_tensor_t* ftq_rule_tensor_new(const int vr, const uint32_t seed, size_t* const size)
{
	static const int rates[3] = { 16, 24, 16 };
	const int rows = 48, cols = 256;
	const int format = vr ? ftq_vr_format(20) : ftq_format(18);
	ccv_nnc_tensor_t* const t = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
	*size = ccv_nnc_tensor_data_size_without_padding(t->info);
	if (vr)
		ftq_vr_fill(t->data.u8, *size, format, rows, cols, rates, seed);
	else
		ftq_fill(t->data.u8, *size, format, rows, cols, seed);
	return t;
}

static int ftq_rule_check(const int vr, const uint8_t* const data, const size_t length)
{
	return vr ? ccv_nnc_8i_rowwise_x_ftq_vr_check(data, length, ftq_vr_format(20), 48, 256, 0) : ccv_nnc_8i_rowwise_x_ftq_load_check(data, length, ftq_format(18), 48, 256);
}

// Row scales (CCV_NNC_QX_8I_ROWWISE_FTQ_N16, FTQ_VR_N16; QuantStar ftq-spec-20261117, II and VII.5): every FP16 row
// scale is finite and not negative; -0 passes as 0, so do +0 and the smallest subnormal. A NaN, +Inf or -Inf scale (or
// a negative one) fails the blob check, the CPU decode and the checkpoint load, for static and variable rate alike.
TEST_CASE("ftq and ftq_vr reject a non-finite row scale in the check, the cpu decode and the checkpoint load")
{
	static const struct { const char* name; uint16_t h; int ok; } scales[] = {
		{ "the filled scale", 0, 1 }, { "+0", 0x0000, 1 }, { "-0", 0x8000, 1 }, { "the smallest subnormal", 0x0001, 1 },
		{ "the largest finite", 0x7bff, 1 }, { "NaN", 0x7e00, 0 }, { "a NaN with payload", 0x7c01, 0 }, { "-NaN", 0xfe00, 0 },
		{ "+Inf", 0x7c00, 0 }, { "-Inf", 0xfc00, 0 }, { "-1", 0xbc00, 0 },
	};
	sqlite3* db = 0;
	REQUIRE_EQ(sqlite3_open(":memory:", &db), SQLITE_OK, "in-memory database opens");
	int vr, c;
	for (vr = 0; vr < 2; vr++)
		for (c = 0; c < (int)(sizeof(scales) / sizeof(scales[0])); c++)
		{
			size_t size;
			ccv_nnc_tensor_t* const t = ftq_rule_tensor_new(vr, 0x5ca1u + c, &size);
			const char* const kind = vr ? "ftq_vr" : "ftq";
			// Row 17 (tile row 1, the n24 one for variable rate); its 2 bytes are at scale_offset + 34.
			if (c > 0)
				memcpy(t->data.u8 + size - 2 * 48 + 2 * 17, &scales[c].h, 2);
			REQUIRE_EQ(ftq_rule_check(vr, t->data.u8, size), scales[c].ok ? 0 : -1, "%s %s: check", kind, scales[c].name);
			uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * 48 * 256);
			REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(t->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, 256, t->info.reserved, out, 48 * 256), scales[c].ok ? 0 : -1, "%s %s: CPU decode", kind, scales[c].name);
			ccfree(out);
			char name[32];
			snprintf(name, sizeof(name), "s%d_%d", vr, c);
			REQUIRE_EQ(ccv_nnc_tensor_write(t, db, name, 0), CCV_IO_FINAL, "%s %s writes", kind, scales[c].name);
			ccv_nnc_tensor_free(t);
			ccv_nnc_tensor_t* restored = 0;
			const int result = ccv_nnc_tensor_read(db, name, 0, 0, 0, &restored);
			if (scales[c].ok)
			{
				REQUIRE_EQ(result, CCV_IO_FINAL, "%s %s loads", kind, scales[c].name);
				ccv_nnc_tensor_free(restored);
			} else
				REQUIRE(result != CCV_IO_FINAL && !restored, "%s %s fails to load", kind, scales[c].name);
		}
	sqlite3_close(db);
}

// Blob length: the stored blob of an FTQ / FTQ-VR checkpoint must be exactly the size its shape and rate give. One byte more or less fails the load and the blob checks. The CPU
// decode takes a buffer (possibly a padded tensor) and still decodes from one of at least that size.
TEST_CASE("ftq and ftq_vr checkpoints load only when the stored blob is exactly the size of the format")
{
	sqlite3* db = 0;
	REQUIRE_EQ(sqlite3_open(":memory:", &db), SQLITE_OK, "in-memory database opens");
	int vr, d;
	for (vr = 0; vr < 2; vr++)
	{
		const char* const kind = vr ? "ftq_vr" : "ftq";
		size_t size;
		ccv_nnc_tensor_t* const t = ftq_rule_tensor_new(vr, 0x1e9u + vr, &size);
		REQUIRE_EQ(size, ccv_nnc_8i_rowwise_x_data_size(t->info.reserved, CCV_16F, 48 * 256, 256), "%s blob size is the writer's", kind);
		uint8_t* const longer = (uint8_t*)ccmalloc(size + 1);
		memcpy(longer, t->data.u8, size);
		longer[size] = 0;
		REQUIRE_EQ(ftq_rule_check(vr, t->data.u8, size), 0, "%s exact size passes the check", kind);
		REQUIRE_EQ(ftq_rule_check(vr, longer, size + 1), -1, "%s one byte more fails the check", kind);
		REQUIRE_EQ(ftq_rule_check(vr, t->data.u8, size - 1), -1, "%s one byte less fails the check", kind);
		uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * 48 * 256);
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(longer, CCV_16F, CCV_TENSOR_CPU_MEMORY, size + 1, 256, t->info.reserved, out, 48 * 256), 0, "%s CPU decode takes a larger buffer", kind);
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(t->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, size - 1, 256, t->info.reserved, out, 48 * 256), -1, "%s CPU decode rejects a short buffer", kind);
		ccfree(out);
		// -1, 0, +1 bytes: write the valid tensor, then replace its stored blob.
		for (d = -1; d <= 1; d++)
		{
			char name[32];
			snprintf(name, sizeof(name), "l%d_%d", vr, d + 1);
			REQUIRE_EQ(ccv_nnc_tensor_write(t, db, name, 0), CCV_IO_FINAL, "%s writes", kind);
			sqlite3_stmt* update = 0;
			REQUIRE_EQ(sqlite3_prepare_v2(db, "UPDATE tensors SET data=?1 WHERE name=?2", -1, &update, 0), SQLITE_OK, "update prepares");
			sqlite3_bind_blob(update, 1, longer, (int)(size + d), SQLITE_TRANSIENT);
			sqlite3_bind_text(update, 2, name, -1, SQLITE_TRANSIENT);
			REQUIRE_EQ(sqlite3_step(update), SQLITE_DONE, "%s blob of %d bytes more is stored", kind, d);
			sqlite3_finalize(update);
			ccv_nnc_tensor_t* restored = 0;
			const int result = ccv_nnc_tensor_read(db, name, 0, 0, 0, &restored);
			if (d == 0)
			{
				REQUIRE_EQ(result, CCV_IO_FINAL, "%s exact blob loads", kind);
				REQUIRE(memcmp(restored->data.u8, t->data.u8, size) == 0, "%s exact blob reads back", kind);
				ccv_nnc_tensor_free(restored);
			} else
				REQUIRE(result != CCV_IO_FINAL && !restored, "%s blob of %d bytes more fails to load", kind, d);
		}
		ccfree(longer);
		ccv_nnc_tensor_free(t);
	}
	sqlite3_close(db);
}

// The whole static-rate blob is checked when a checkpoint loads, as for variable rate: the zero padding after the code
// and the row scales. Each broken blob replaces the stored data of a valid tensor and fails to load; the valid one loads.
TEST_CASE("an ftq checkpoint loads only when its whole blob holds")
{
	sqlite3* db = 0;
	REQUIRE_EQ(sqlite3_open(":memory:", &db), SQLITE_OK, "in-memory database opens");
	size_t size;
	ccv_nnc_tensor_t* const t = ftq_rule_tensor_new(0, 0xc0ffu, &size);
	const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(t->info.reserved, 48, 256);
	// Byte offset and value written there; offset -1 is the valid blob.
	const struct { const char* name; int offset; uint8_t value; } cases[] = {
		{ "the valid blob", -1, 0 }, { "padding", (int)(schedule.code_bits / 8), 1 }, { "the last padding byte", (int)schedule.scale_offset - 1, 0x80 },
		{ "a negative scale", (int)schedule.scale_offset + 1, 0xbc }, { "an infinite scale", (int)schedule.scale_offset + 1, 0x7c },
	};
	REQUIRE(schedule.code_bits / 8 < schedule.scale_offset, "padding follows the code");
	uint8_t* const work = (uint8_t*)ccmalloc(size);
	int c;
	for (c = 0; c < (int)(sizeof(cases) / sizeof(cases[0])); c++)
	{
		memcpy(work, t->data.u8, size);
		if (cases[c].offset >= 0)
			work[cases[c].offset] = cases[c].value;
		REQUIRE_EQ(ftq_rule_check(0, work, size), cases[c].offset < 0 ? 0 : -1, "ftq with %s: the load check", cases[c].name);
		char name[32];
		snprintf(name, sizeof(name), "c%d", c);
		REQUIRE_EQ(ccv_nnc_tensor_write(t, db, name, 0), CCV_IO_FINAL, "ftq writes");
		sqlite3_stmt* update = 0;
		REQUIRE_EQ(sqlite3_prepare_v2(db, "UPDATE tensors SET data=?1 WHERE name=?2", -1, &update, 0), SQLITE_OK, "update prepares");
		sqlite3_bind_blob(update, 1, work, (int)size, SQLITE_TRANSIENT);
		sqlite3_bind_text(update, 2, name, -1, SQLITE_TRANSIENT);
		REQUIRE_EQ(sqlite3_step(update), SQLITE_DONE, "ftq with %s is stored", cases[c].name);
		sqlite3_finalize(update);
		ccv_nnc_tensor_t* restored = 0;
		const int result = ccv_nnc_tensor_read(db, name, 0, 0, 0, &restored);
		if (cases[c].offset < 0)
		{
			REQUIRE_EQ(result, CCV_IO_FINAL, "ftq with %s loads", cases[c].name);
			REQUIRE(memcmp(restored->data.u8, work, size) == 0, "ftq with %s reads back", cases[c].name);
			ccv_nnc_tensor_free(restored);
		} else
			REQUIRE(result != CCV_IO_FINAL && !restored, "ftq with %s fails to load", cases[c].name);
	}
	// An FP32 base is the same blob with the same FP16 scales; it writes and reads back too.
	ccv_nnc_tensor_param_t f32_params = t->info;
	f32_params.datatype = ((CCV_32F >> 12) & 0xff) | CCV_QX | CCV_NNC_QX_8I_ROWWISE_X;
	REQUIRE_EQ(ccv_nnc_tensor_data_size_without_padding(f32_params), size, "the FP32 base takes the same blob");
	ccv_nnc_tensor_t* const t32 = ccv_nnc_tensor_new(0, f32_params, 0);
	memcpy(t32->data.u8, t->data.u8, size);
	REQUIRE_EQ(ccv_nnc_tensor_write(t32, db, "f32", 0), CCV_IO_FINAL, "the FP32 base writes");
	ccv_nnc_tensor_t* restored = 0;
	REQUIRE_EQ(ccv_nnc_tensor_read(db, "f32", 0, 0, 0, &restored), CCV_IO_FINAL, "the FP32 base loads");
	REQUIRE_EQ(restored->info.datatype, f32_params.datatype, "the FP32 base keeps its datatype");
	REQUIRE(memcmp(restored->data.u8, t->data.u8, size) == 0, "the FP32 base reads back");
	ccv_nnc_tensor_free(restored);
	ccv_nnc_tensor_free(t32);
	ccfree(work);
	ccv_nnc_tensor_free(t);
	sqlite3_close(db);
}

// Levels above 64 (CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N16): the level mask is derived from the offsets, n66 ... n88 its bits
// 29 - 40; a tile row rate above 88 is not one. Each blob is checked, decoded on the CPU and written and read back as a
// checkpoint.
TEST_CASE("an ftq_vr checkpoint above 64 derives its high levels from the offsets and loads only when they hold")
{
	// nm80, R = 3, C = 16: the budget is 3 * 80.
	enum { rows = 48, cols = 256, tile_rows = 3, tiles = 16 };
	const int format = ftq_vr_format(80);
	static const int high[tile_rows] = { 72, 88, 80 }; // bits 32, 40, 36
	static const int split[tile_rows] = { 66, 70, 88 }; // bits 29, 31, 40
	static const int over[tile_rows] = { 90, 70, 80 }; // n90 within the budget
	sqlite3* db = 0;
	REQUIRE_EQ(sqlite3_open(":memory:", &db), SQLITE_OK, "in-memory database opens");
	enum { VALID_HIGH, VALID_SPLIT, RATE_90, CASES };
	static const char* const names[CASES] = { "n72, n88, n80", "n66, n70, n88", "n90, n70, n80" };
	int c;
	for (c = 0; c < CASES; c++)
	{
		ccv_nnc_tensor_t* const t = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(t->info);
		const int* const rates = c == VALID_SPLIT ? split : c == RATE_90 ? over : high;
		ftq_vr_fill(t->data.u8, size, format, rows, cols, rates, 0x88a0u + c);
		uint8_t* const d = t->data.u8;
		uint64_t level_mask = 0;
		const int valid = c != RATE_90;
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_vr_check(d, size, format, rows, cols, &level_mask), valid ? 0 : -1, "%s: check", names[c]);
		if (c == VALID_HIGH)
			REQUIRE_EQ(level_mask, ((uint64_t)1 << 32) | ((uint64_t)1 << 36) | ((uint64_t)1 << 40), "%s: the level mask", names[c]);
		if (c == VALID_SPLIT)
			REQUIRE_EQ(level_mask, ((uint64_t)1 << 29) | ((uint64_t)1 << 31) | ((uint64_t)1 << 40), "%s: the level mask", names[c]);
		uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(d, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, out, (size_t)rows * cols), valid ? 0 : -1, "%s: CPU decode", names[c]);
		if (valid)
		{
			int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
			ftq_vr_ref_decode(d, rows, cols, ccv_nnc_trellis_builtin_table, 0, q8);
			float scales[rows];
			ccv_half_precision_to_float((uint16_t*)(d + size - 2 * rows), scales, rows);
			size_t k, mismatches = 0;
			for (k = 0; k < (size_t)rows * cols; k++)
			{
				const float v = (float)q8[k] * scales[k / cols];
				uint16_t e;
				ccv_float_to_half_precision(&v, &e, 1);
				mismatches += out[k] != e;
			}
			REQUIRE_EQ((int)mismatches, 0, "%s: CPU decode is the reference", names[c]);
			ccfree(q8);
		}
		ccfree(out);
		char name[32];
		snprintf(name, sizeof(name), "h%d", c);
		REQUIRE_EQ(ccv_nnc_tensor_write(t, db, name, 0), CCV_IO_FINAL, "%s writes", names[c]);
		ccv_nnc_tensor_t* restored = 0;
		const int result = ccv_nnc_tensor_read(db, name, 0, 0, 0, &restored);
		if (valid)
		{
			REQUIRE_EQ(result, CCV_IO_FINAL, "%s loads", names[c]);
			REQUIRE_EQ(restored->info.reserved, format, "%s keeps its format", names[c]);
			REQUIRE_EQ(memcmp(restored->data.u8, d, size), 0, "%s reads back byte for byte", names[c]);
			ccv_nnc_tensor_free(restored);
		} else
			REQUIRE(result != CCV_IO_FINAL && !restored, "%s fails to load", names[c]);
		ccv_nnc_tensor_free(t);
	}
	sqlite3_close(db);
}

// A folded-table blob (slot with CCV_NNC_CODEBOOK_FOLD) at rate n against the explicit
// 2048-pair reference: CPU decode, GPU int8 codes, the fused GEMV for M = 1 .. 3 (one-hot and bit for bit with onehot,
// else within FP16 rounding of an FP64 sum) and the GEMM for M = 4, 8 and 64 equal to the GEMM on resident 8I_ROWWISE of
// the reference codes, with and without the ANE path. Returns the number of failed checks (each printed).
// With ftq_rate_checks_window = w > 0 (COSET64 tests), the blob has state window w and the reference codes are
// the CPU decode's (ftq_ref_decode_fold reads 16-bit windows only), so the CPU check is moot and the GPU ones are
// against the CPU.
static int ftq_rate_checks_window = 0;

static int ftq_fold_rate_checks(const int slot, const int8_t* const base, const int rows, const int cols, const int n, const int onehot, const uint32_t seed)
{
	int failures = 0;
	const uint64_t old_flags = ccv_nnc_flags();
	const int format = ftq_format(n) | (ftq_rate_checks_window << CCV_NNC_QX_8I_ROWWISE_FTQ_WINDOW_SHIFT) | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT);
	const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
	ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
	ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
	const size_t size = ccv_nnc_tensor_data_size_without_padding(hq->info);
	ftq_fill(hq->data.u8, size, format, rows, cols, seed);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq), TENSOR_LIST(gq), 0);
	int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
	if (ftq_rate_checks_window)
	{
		// The CPU decode with every scale 1.
		uint8_t* const copy = (uint8_t*)ccmalloc(size);
		memcpy(copy, hq->data.u8, size);
		int r;
		for (r = 0; r < rows; r++)
			((uint16_t*)(copy + schedule.scale_offset))[r] = 0x3c00;
		uint16_t* const h = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
		FTQ_VR_EXPECT(ccv_nnc_dequantize_8i_rowwise_x(copy, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, h, (size_t)rows * cols) == 0, "fold w%d %dx%d n%d CPU codes", ftq_rate_checks_window, rows, cols, n);
		size_t p;
		for (p = 0; p < (size_t)rows * cols; p++)
		{
			float v;
			ccv_half_precision_to_float(h + p, &v, 1);
			q8[p] = (int8_t)v;
		}
		ccfree(h);
		ccfree(copy);
	} else
		ftq_ref_decode_fold(hq->data.u8, rows, cols, schedule.tile_bits, base, q8);
	float* const scales = (float*)ccmalloc(sizeof(float) * rows);
	ccv_half_precision_to_float((uint16_t*)(hq->data.u8 + schedule.scale_offset), scales, rows);
	// CPU decode.
	uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
	FTQ_VR_EXPECT(ccv_nnc_dequantize_8i_rowwise_x(hq->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, out, (size_t)rows * cols) == 0, "fold %dx%d n%d CPU decode runs", rows, cols, n);
	size_t k, mismatches = 0;
	for (k = 0; k < (size_t)rows * cols; k++)
	{
		const float v = (float)q8[k] * scales[k / cols];
		uint16_t e;
		ccv_float_to_half_precision(&v, &e, 1);
		mismatches += out[k] != e;
	}
	ccfree(out);
	FTQ_VR_EXPECT(mismatches == 0, "fold %dx%d n%d CPU decode, %zu mismatches", rows, cols, n, mismatches);
	// GPU int8 decode.
	const size_t out_scale_offset = ((size_t)rows * cols + 127) & ~(size_t)127;
	const size_t out_bytes = out_scale_offset + rows * 2;
	ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, (int)((out_bytes + 3) / 4)), 0);
	ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, (int)((out_bytes + 3) / 4)), 0);
	ccv_nnc_mps_dequantize_8i_rowwise_x_to_8i_rowwise(gq->data.u8, CCV_16F, size, cols, format, gout->data.u8, (size_t)rows * cols, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
	FTQ_VR_EXPECT(memcmp(hout->data.u8, q8, (size_t)rows * cols) == 0, "fold %dx%d n%d GPU codes", rows, cols, n);
	FTQ_VR_EXPECT(memcmp(hout->data.u8 + out_scale_offset, hq->data.u8 + schedule.scale_offset, rows * 2) == 0, "fold %dx%d n%d GPU scales", rows, cols, n);
	ccv_nnc_tensor_param_t bias_params = ftq_params(CCV_TENSOR_CPU_MEMORY, rows, 0);
	bias_params.dim[1] = 0;
	ccv_nnc_tensor_t* const hbias = ccv_nnc_tensor_new(0, bias_params, 0);
	bias_params.type = CCV_TENSOR_GPU_MEMORY;
	ccv_nnc_tensor_t* const gbias = ccv_nnc_tensor_new(0, bias_params, 0);
	float* const bias = (float*)ccmalloc(sizeof(float) * rows);
	int i, j, m;
	for (j = 0; j < rows; j++)
	{
		const float v = ftq_bias_value(j);
		ccv_float_to_half_precision(&v, (uint16_t*)hbias->data.u8 + j, 1);
	}
	ccv_half_precision_to_float((uint16_t*)hbias->data.u8, bias, rows);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hbias), TENSOR_LIST(gbias), 0);
	// The fused GEMV takes 1 to 8 rows of a folded table, 1 to 3 of a COSET64 one.
	const int gemv_rows = ccv_nnc_codebook_flags(slot) == CCV_NNC_CODEBOOK_FOLD ? 8 : 3;
	if (onehot)
		for (m = 1; m <= gemv_rows; m++)
			FTQ_VR_EXPECT(ftq_onehot_mismatches(gq, gbias, q8, scales, bias, rows, cols, m) == 0, "fold %dx%d n%d GEMV M=%d one-hot", rows, cols, n, m);
	ccv_nnc_tensor_t* const hr = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols)), 0);
	memset(hr->data.u8, 0, out_scale_offset);
	memcpy(hr->data.u8, q8, (size_t)rows * cols);
	memcpy(hr->data.u8 + out_scale_offset, hq->data.u8 + schedule.scale_offset, rows * 2);
	ccv_nnc_tensor_t* const gr = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols)), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hr), TENSOR_LIST(gr), 0);
	// M up to gemv_rows without onehot: the fused GEMV within rounding of an FP64 sum; above: the GEMM equals the GEMM on
	// the resident reference codes, both passes. The reference GEMM takes at least 9 rows (the first M are the same), so
	// it never runs the 8I_ROWWISE vector kernel, which sums in another order.
	static const int ms[] = { 1, 2, 3, 4, 8, 64 };
	int pass, mi;
	for (pass = 0; pass < 2; pass++)
	{
		if (pass == 1)
			ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_ANE);
		for (mi = 0; mi < (int)(sizeof(ms) / sizeof(ms[0])); mi++)
		{
			const int mm = ms[mi];
			if (mm <= gemv_rows && (onehot || pass == 1))
				continue;
			const int mr = mm < 9 ? 9 : mm;
			ccv_nnc_tensor_t* const har = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mr, cols), 0);
			for (i = 0; i < mr; i++)
				for (k = 0; k < (size_t)cols; k++)
				{
					const float v = ftq_activation_value(i, (int)k);
					ccv_float_to_half_precision(&v, (uint16_t*)har->data.u8 + (size_t)i * cols + k, 1);
				}
			ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mm, cols), 0);
			memcpy(ha->data.u8, har->data.u8, (size_t)mm * cols * 2);
			ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mm, cols), 0);
			ccv_nnc_tensor_t* const gar = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mr, cols), 0);
			ccv_nnc_tensor_t* const gb1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mm, rows), 0);
			ccv_nnc_tensor_t* const gb2 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mr, rows), 0);
			ccv_nnc_tensor_t* const hb1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mm, rows), 0);
			ccv_nnc_tensor_t* const hb2 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mr, rows), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha, har), TENSOR_LIST(ga, gar), 0);
			FTQ_VR_EXPECT(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq, gbias), TENSOR_LIST(gb1), 0) == CCV_NNC_EXEC_SUCCESS, "fold %dx%d n%d GEMM M=%d runs", rows, cols, n, mm);
			if (mm > gemv_rows)
			{
				FTQ_VR_EXPECT(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(gar, gr, gbias), TENSOR_LIST(gb2), 0) == CCV_NNC_EXEC_SUCCESS, "8I_ROWWISE GEMM M=%d runs", mr);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb1, gb2), TENSOR_LIST(hb1, hb2), 0);
				FTQ_VR_EXPECT(memcmp(hb1->data.u8, hb2->data.u8, (size_t)mm * rows * 2) == 0, "fold %dx%d n%d pass %d GEMM M=%d equals 8I_ROWWISE", rows, cols, n, pass, mm);
			} else {
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb1), TENSOR_LIST(hb1), 0);
				float* const f1 = (float*)ccmalloc(sizeof(float) * mm * rows);
				ccv_half_precision_to_float((uint16_t*)hb1->data.u8, f1, (size_t)mm * rows);
				float* const fa = (float*)ccmalloc(sizeof(float) * mm * cols);
				ccv_half_precision_to_float((uint16_t*)ha->data.u8, fa, (size_t)mm * cols);
				int bad = 0;
				for (i = 0; i < mm && !bad; i++)
					for (j = 0; j < rows && !bad; j++)
					{
						double sum = 0, magnitude = 0;
						for (k = 0; k < (size_t)cols; k++)
						{
							const double term = (double)q8[(size_t)j * cols + k] * fa[(size_t)i * cols + k];
							sum += term;
							magnitude += fabs(term);
						}
						const double expected = sum * scales[j] + bias[j];
						if (fabs((double)f1[(size_t)i * rows + j] - expected) > fabs(expected) * (2.0 / 2048) + magnitude * scales[j] * 1e-6 + 1e-6)
							bad = 1;
					}
				ccfree(fa);
				ccfree(f1);
				FTQ_VR_EXPECT(!bad, "fold %dx%d n%d GEMV M=%d within rounding of the FP64 sum", rows, cols, n, mm);
			}
			ccv_nnc_tensor_free(hb2);
			ccv_nnc_tensor_free(hb1);
			ccv_nnc_tensor_free(gb2);
			ccv_nnc_tensor_free(gb1);
			ccv_nnc_tensor_free(gar);
			ccv_nnc_tensor_free(ga);
			ccv_nnc_tensor_free(ha);
			ccv_nnc_tensor_free(har);
		}
	}
	if (!(old_flags & CCV_NNC_DISABLE_MFA_ANE))
		ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_ANE);
	ccfree(bias);
	ccfree(scales);
	ccfree(q8);
	ccv_nnc_tensor_free(gr);
	ccv_nnc_tensor_free(hr);
	ccv_nnc_tensor_free(gbias);
	ccv_nnc_tensor_free(hbias);
	ccv_nnc_tensor_free(hout);
	ccv_nnc_tensor_free(gout);
	ccv_nnc_tensor_free(gq);
	ccv_nnc_tensor_free(hq);
	return failures;
}

TEST_CASE("ftq with a folded table is exact at every open static rate, and at the 4B size for n16, n20 and n24")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	int8_t* const base = ftq_fold_base_new(0x0f41u);
	const int slot = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	REQUIRE(slot >= 1, "folded table registers");
	int n;
	// 3 tile rows x 32 tiles, every rate n = 16, 18, .., 88, one-hot GEMV.
	for (n = 16; n <= 88; n += 2)
		REQUIRE_EQ(ftq_fold_rate_checks(slot, base, 48, 512, n, 1, 0x4100u + n), 0, "fold 48x512 n%d", n);
	static const int large[] = { 16, 20, 24 };
	int i;
	for (i = 0; i < 3; i++)
		REQUIRE_EQ(ftq_fold_rate_checks(slot, base, 9216, 2560, large[i], 0, 0x4200u + large[i]), 0, "fold 9216x2560 n%d", large[i]);
	ccfree(base);
}

TEST_CASE("an ftq checkpoint with the folded table inline loads and decodes like the reference at n16, n20 and n88")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	int8_t* const base = ftq_fold_base_new(0x0f51u);
	const int plain = ccv_nnc_codebook_register(base, 512);
	REQUIRE(plain >= 1, "base table registers");
	const int folded = ccv_nnc_codebook_fold_slot(plain);
	REQUIRE(folded >= 1, "and folds");
	sqlite3* db = 0;
	REQUIRE_EQ(sqlite3_open(":memory:", &db), SQLITE_OK, "in-memory database opens");
	const int rows = 64, cols = 1024;
	static const int rates[] = { 16, 20, 88 };
	int i;
	for (i = 0; i < 3; i++)
	{
		const int n = rates[i];
		// The base table inline; the prefix flags word names the quadrant fold.
		const int file_format = ccv_nnc_8i_rowwise_x_with_inline_codebook(ftq_format(n), 512);
		ccv_nnc_tensor_t* const t = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), file_format), 0);
		const size_t prefix = ccv_nnc_8i_rowwise_x_inline_codebook_size(file_format);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(t->info) - prefix;
		REQUIRE_EQ(ccv_nnc_codebook_serialize_inline(folded, t->data.u8, prefix), prefix, "the folded table serializes");
		ftq_fill(t->data.u8 + prefix, size, ftq_format(n), rows, cols, 0x5100u + n);
		char name[16];
		snprintf(name, sizeof(name), "w_n%d", n);
		REQUIRE_EQ(ccv_nnc_tensor_write(t, db, name, 0), CCV_IO_FINAL, "%s writes", name);
		const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(ftq_format(n), rows, cols);
		int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
		ftq_ref_decode_fold(t->data.u8 + prefix, rows, cols, schedule.tile_bits, base, q8);
		float* const scales = (float*)ccmalloc(sizeof(float) * rows);
		ccv_half_precision_to_float((uint16_t*)(t->data.u8 + prefix + schedule.scale_offset), scales, rows);
		ccv_nnc_tensor_free(t);
		ccv_nnc_tensor_t* restored = 0;
		REQUIRE_EQ(ccv_nnc_tensor_read(db, name, 0, 0, 0, &restored), CCV_IO_FINAL, "%s reads", name);
		REQUIRE_EQ(restored->info.reserved, file_format, "%s keeps the inline bits", name);
		const int format = restored->info.reserved;
		const size_t rsize = ccv_nnc_tensor_data_size_without_padding(restored->info);
		const int slot = ccv_nnc_codebook_slot_of(ccv_nnc_8i_rowwise_x_resolve_inline(restored->data.u8, rsize, format));
		REQUIRE_EQ(ccv_nnc_codebook_flags(slot), CCV_NNC_CODEBOOK_FOLD, "%s takes a folded slot", name);
		REQUIRE_EQ(ccv_nnc_codebook_fold_slot(plain), slot, "%s takes the folded slot of the inline table", name);
		uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
		REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(restored->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, rsize, cols, format, out, (size_t)rows * cols), 0, "%s decodes", name);
		size_t k, mismatches = 0;
		for (k = 0; k < (size_t)rows * cols; k++)
		{
			const float v = (float)q8[k] * scales[k / cols];
			uint16_t e;
			ccv_float_to_half_precision(&v, &e, 1);
			mismatches += out[k] != e;
		}
		REQUIRE_EQ((int)mismatches, 0, "%s CPU decode equals the reference", name);
		// The loaded weights on the GPU: int8 codes equal the reference.
		ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(restored), TENSOR_LIST(gq), 0);
		const size_t out_bytes = (((size_t)rows * cols + 127) & ~(size_t)127) + rows * 2;
		ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, (int)((out_bytes + 3) / 4)), 0);
		ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, (int)((out_bytes + 3) / 4)), 0);
		ccv_nnc_mps_dequantize_8i_rowwise_x_to_8i_rowwise(gq->data.u8, CCV_16F, rsize, cols, format, gout->data.u8, (size_t)rows * cols, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
		REQUIRE_EQ(memcmp(hout->data.u8, q8, (size_t)rows * cols), 0, "%s GPU codes equal the reference", name);
		ccv_nnc_tensor_free(hout);
		ccv_nnc_tensor_free(gout);
		ccv_nnc_tensor_free(gq);
		ccfree(out);
		ccfree(scales);
		ccfree(q8);
		ccv_nnc_tensor_free(restored);
	}
	sqlite3_close(db);
	ccfree(base);
}

// FTQ and FTQ_VR at K % 16 (rows % 16): K = 1152 (72 tiles a tile row), 272 (17, odd), 16 and 48 (1 and 3), 96 (6:
// the variable-rate blocks of 2 T = 4 tiles do not tile it), 288 (18), 784 (49). The blobs are laid out on the tile grid
// here, so the Metal paths run before the CPU codec takes these shapes (its tensor constructor and container checks
// take K % 256 until then); every CPU comparison is skipped, and counted, while the CPU size is not the tile grid's.

// FP16 FTQ weights [rows, cols]; see tmcq_x_params in tmcq_mps.tests.c.
static ccv_nnc_tensor_param_t ftq_x_params(const int type, const int rows, const int cols, const int format)
{
	if (cols % 256 == 0)
		return ccv_nnc_tensor_8i_rowwise_x(ftq_params(type, rows, cols), format);
	ccv_nnc_tensor_param_t params = ftq_params(type, rows, cols);
	params.datatype = ((CCV_16F >> 12) & 0xff) | CCV_QX | CCV_NNC_QX_8I_ROWWISE_X;
	params.reserved = format;
	return params;
}

// The blob size on the tile grid: static rate n has (rows / 16) (cols / 16) tiles of 2 n bytes; variable rate nm the
// rows / 16 + 1 word offsets and at most that many tiles at 2 nm bytes; then the FP16 scales at the next 128 bytes.
static size_t ftq_k16_size(const int format, const int rows, const int cols)
{
	const size_t tiles = (size_t)(rows / 16) * (cols / 16);
	const size_t code = ccv_nnc_8i_rowwise_x_is_ftq_vr(format) ?
		4 * (size_t)(rows / 16 + 1) + tiles * 2 * ccv_nnc_8i_rowwise_x_ftq_vr_rate(format) :
		tiles * 2 * ccv_nnc_8i_rowwise_x_ftq_rate(format);
	return ((code + 127) & ~(size_t)127) + 2 * (size_t)rows;
}

static int ftq_k16_cpu_takes(const int format, const int rows, const int cols)
{
	return ccv_nnc_8i_rowwise_x_data_size(ccv_nnc_8i_rowwise_x_codec(format), CCV_16F, (size_t)rows * cols, cols) == ftq_k16_size(format, rows, cols);
}

// The static-rate schedule (ccv_nnc_ftq_schedule.inc) counts the tiles of the grid: the Metal descriptors check it
// against their own tile count, so the static-rate shapes wait for it.
static int ftq_k16_schedule_takes(const int format, const int rows, const int cols)
{
	const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
	return schedule.tile_count == (uint64_t)(rows / 16) * (cols / 16) && schedule.scale_offset + 2 * (size_t)rows == ftq_k16_size(format, rows, cols);
}

// GPU int8 decode (codes and scales), the one-hot fused GEMV for M = 1 .. 3 when gemv, the GEMM from 4 rows against
// the GEMM on the reference codes as resident 8I_ROWWISE when gemm, and the CPU decode when the CPU takes the shape;
// all bit for bit. Returns the number of failed checks (each printed); *cpu_skipped counts the skipped CPU decodes.
static int ftq_k16_checks(ccv_nnc_tensor_t* const hq, ccv_nnc_tensor_t* const gq, const int format, const int8_t* const q8, const int rows, const int cols, const int gemv, const int gemm, int* const cpu_skipped, const char* const what)
{
	int failures = 0;
	const size_t size = ftq_k16_size(format, rows, cols);
	const size_t scale_offset = size - 2 * (size_t)rows;
	float* const scales = (float*)ccmalloc(sizeof(float) * rows);
	ccv_half_precision_to_float((uint16_t*)(hq->data.u8 + scale_offset), scales, rows);
	if (ftq_k16_cpu_takes(format, rows, cols))
	{
		uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
		FTQ_VR_EXPECT(ccv_nnc_dequantize_8i_rowwise_x(hq->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, format, out, (size_t)rows * cols) == 0, "%s CPU decode runs", what);
		size_t k, mismatches = 0;
		for (k = 0; k < (size_t)rows * cols; k++)
		{
			const float v = (float)q8[k] * scales[k / cols];
			uint16_t e;
			ccv_float_to_half_precision(&v, &e, 1);
			mismatches += out[k] != e;
		}
		FTQ_VR_EXPECT(mismatches == 0, "%s CPU decode, %zu mismatches", what, mismatches);
		ccfree(out);
	} else
		++*cpu_skipped;
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq), TENSOR_LIST(gq), 0);
	const size_t out_scale_offset = ((size_t)rows * cols + 127) & ~(size_t)127;
	const size_t out_bytes = out_scale_offset + rows * 2;
	ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, (int)((out_bytes + 3) / 4)), 0);
	ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, (int)((out_bytes + 3) / 4)), 0);
	ccv_nnc_mps_dequantize_8i_rowwise_x_to_8i_rowwise(gq->data.u8, CCV_16F, size, cols, format, gout->data.u8, (size_t)rows * cols, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
	size_t k, code_mismatches = 0, first = (size_t)-1;
	for (k = 0; k < (size_t)rows * cols; k++)
		if ((int8_t)hout->data.u8[k] != q8[k])
		{
			if (first == (size_t)-1)
				first = k;
			code_mismatches++;
		}
	FTQ_VR_EXPECT(code_mismatches == 0, "%s GPU int8 codes, %zu mismatches, first at row %zu col %zu", what, code_mismatches, first == (size_t)-1 ? 0 : first / cols, first == (size_t)-1 ? 0 : first % cols);
	FTQ_VR_EXPECT(memcmp(hout->data.u8 + out_scale_offset, hq->data.u8 + scale_offset, rows * 2) == 0, "%s GPU int8 scales", what);
	ccv_nnc_tensor_free(hout);
	ccv_nnc_tensor_free(gout);
	ccv_nnc_tensor_param_t bias_params = ftq_params(CCV_TENSOR_CPU_MEMORY, rows, 0);
	bias_params.dim[1] = 0;
	ccv_nnc_tensor_t* const hbias = ccv_nnc_tensor_new(0, bias_params, 0);
	bias_params.type = CCV_TENSOR_GPU_MEMORY;
	ccv_nnc_tensor_t* const gbias = ccv_nnc_tensor_new(0, bias_params, 0);
	float* const bias = (float*)ccmalloc(sizeof(float) * rows);
	int j, m;
	for (j = 0; j < rows; j++)
	{
		const float v = ftq_bias_value(j);
		ccv_float_to_half_precision(&v, (uint16_t*)hbias->data.u8 + j, 1);
	}
	ccv_half_precision_to_float((uint16_t*)hbias->data.u8, bias, rows);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hbias), TENSOR_LIST(gbias), 0);
	if (gemv)
		for (m = 1; m <= 3; m++)
		{
			const int gemv_mismatches = ftq_onehot_mismatches(gq, gbias, q8, scales, bias, rows, cols, m);
			FTQ_VR_EXPECT(gemv_mismatches == 0, "%s GEMV M=%d one-hot, %d mismatches (-1: did not run)", what, m, gemv_mismatches);
		}
	if (gemm)
	{
		// Resident 8I_ROWWISE weights from the reference codes and the blob's scales; it keeps its GEMV up to 8 rows,
		// so it runs on at least 9 rows (independent in the integer GEMM) and the first M rows are compared.
		ccv_nnc_tensor_t* const hr = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols)), 0);
		const size_t r_scale = ((size_t)rows * cols + 127) & ~(size_t)127;
		memset(hr->data.u8, 0, r_scale);
		memcpy(hr->data.u8, q8, (size_t)rows * cols);
		memcpy(hr->data.u8 + r_scale, hq->data.u8 + scale_offset, rows * 2);
		ccv_nnc_tensor_t* const gr = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols)), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hr), TENSOR_LIST(gr), 0);
		static const int ms[] = { 4, 9, 65 };
		int mi, with_bias, i;
		for (mi = 0; mi < 3; mi++)
		{
			const int m = ms[mi];
			const int mr = m < 9 ? 9 : m;
			ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mr, cols), 0);
			for (i = 0; i < mr; i++)
				for (k = 0; k < (size_t)cols; k++)
				{
					const float v = ftq_activation_value(i, (int)k);
					ccv_float_to_half_precision(&v, (uint16_t*)ha->data.u8 + (size_t)i * cols + k, 1);
				}
			ccv_nnc_tensor_t* const ham = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, cols), 0);
			memcpy(ham->data.u8, ha->data.u8, (size_t)m * cols * 2);
			ccv_nnc_tensor_t* const gar = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mr, cols), 0);
			ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, cols), 0);
			ccv_nnc_tensor_t* const gb1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, rows), 0);
			ccv_nnc_tensor_t* const gb2 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, mr, rows), 0);
			ccv_nnc_tensor_t* const hb1 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, rows), 0);
			ccv_nnc_tensor_t* const hb2 = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, mr, rows), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ham, ha), TENSOR_LIST(ga, gar), 0);
			for (with_bias = 0; with_bias < 2; with_bias++)
			{
				int r1, r2;
				if (with_bias)
				{
					r1 = ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq, gbias), TENSOR_LIST(gb1), 0);
					r2 = ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(gar, gr, gbias), TENSOR_LIST(gb2), 0);
				} else {
					r1 = ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq), TENSOR_LIST(gb1), 0);
					r2 = ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(gar, gr), TENSOR_LIST(gb2), 0);
				}
				FTQ_VR_EXPECT(r1 == CCV_NNC_EXEC_SUCCESS && r2 == CCV_NNC_EXEC_SUCCESS, "%s GEMM M=%d bias=%d runs (%d, %d)", what, m, with_bias, r1, r2);
				ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb1, gb2), TENSOR_LIST(hb1, hb2), 0);
				FTQ_VR_EXPECT(memcmp(hb1->data.u8, hb2->data.u8, (size_t)m * rows * 2) == 0, "%s GEMM M=%d bias=%d equals the 8I_ROWWISE GEMM", what, m, with_bias);
			}
			ccv_nnc_tensor_free(hb2);
			ccv_nnc_tensor_free(hb1);
			ccv_nnc_tensor_free(gb2);
			ccv_nnc_tensor_free(gb1);
			ccv_nnc_tensor_free(ga);
			ccv_nnc_tensor_free(gar);
			ccv_nnc_tensor_free(ham);
			ccv_nnc_tensor_free(ha);
		}
		ccv_nnc_tensor_free(gr);
		ccv_nnc_tensor_free(hr);
	}
	ccfree(bias);
	ccv_nnc_tensor_free(gbias);
	ccv_nnc_tensor_free(hbias);
	ccfree(scales);
	return failures;
}

TEST_CASE("mps ftq static rate is exact at K % 16 on int8 decode, fused gemv and gemm, at n16, n18, n32 and the wide n56, n64, n72 and n88")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	// (rows, cols, n, gemv, gemm).
	static const int cases[][5] = {
		{ 2304, 1152, 16, 0, 1 }, { 2304, 1152, 56, 0, 1 }, { 64, 1152, 18, 1, 0 },
		{ 48, 272, 16, 1, 1 }, { 48, 272, 18, 1, 0 }, { 48, 272, 56, 1, 1 }, { 48, 272, 64, 1, 0 },
		{ 32, 16, 16, 1, 1 }, { 16, 48, 32, 1, 0 }, { 32, 96, 64, 1, 0 }, { 32, 288, 56, 1, 1 }, { 16, 784, 18, 1, 0 },
		{ 48, 272, 72, 1, 1 }, { 32, 16, 88, 1, 1 }, { 2304, 1152, 88, 0, 1 }, { 16, 784, 70, 1, 0 },
	};
	int c, cpu_skipped = 0, schedule_skipped = 0;
	for (c = 0; c < (int)(sizeof(cases) / sizeof(cases[0])); c++)
	{
		const int rows = cases[c][0], cols = cases[c][1], n = cases[c][2];
		const int format = ftq_format(n);
		if (!ftq_k16_schedule_takes(format, rows, cols))
		{
			schedule_skipped++;
			continue;
		}
		ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ftq_x_params(CCV_TENSOR_CPU_MEMORY, rows, cols, format), 0);
		ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ftq_x_params(CCV_TENSOR_GPU_MEMORY, rows, cols, format), 0);
		const size_t size = ftq_k16_size(format, rows, cols);
		REQUIRE(ccv_nnc_tensor_data_size_without_padding(hq->info) >= size, "FTQ %dx%d n%d: the tensor holds the tile grid", rows, cols, n);
		ftq_fill(hq->data.u8, size, format, rows, cols, 0x16f0u + c);
		const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
		int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
		ftq_ref_decode_matrix(hq->data.u8, rows, cols, schedule.tile_bits, ccv_nnc_trellis_builtin_table, 9, q8);
		char what[128];
		snprintf(what, sizeof(what), "FTQ %dx%d n%d", rows, cols, n);
		REQUIRE_EQ(ftq_k16_checks(hq, gq, format, q8, rows, cols, cases[c][3], cases[c][4], &cpu_skipped, what), 0, "%s decodes bit for bit", what);
		ccfree(q8);
		ccv_nnc_tensor_free(gq);
		ccv_nnc_tensor_free(hq);
	}
	if (schedule_skipped)
		printf("[ftq k16] the static-rate schedule does not count K %% 16 tiles yet: %d shapes skipped\n", schedule_skipped);
	if (cpu_skipped)
		printf("[ftq k16] the CPU codec does not take K %% 16 yet: %d CPU decodes skipped\n", cpu_skipped);
}

TEST_CASE("mps ftq_vr is exact at K % 16 on int8 decode, fused gemv and gemm, with the built-in and a folded table")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	int8_t* const base = ftq_fold_base_new(0x7a16u);
	const int fold_slot = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	REQUIRE(fold_slot >= 1, "folded table registers");
	// (rows, cols, gemv, gemm). The folded table decodes one block a thread below 2^20 row segments, two from there
	// (16384 x 1040: 65 tiles a row, 2^20 + 16384 segments); the built-in table always two.
	static const int shapes[][4] = {
		{ 2304, 1152, 0, 1 }, { 48, 272, 1, 1 }, { 16, 16, 1, 1 }, { 32, 48, 1, 0 }, { 16, 96, 1, 0 },
		{ 32, 288, 1, 1 }, { 48, 784, 1, 0 }, { 16384, 1040, 0, 0 },
	};
	static const int means[] = { 20, 32 };
	int s, m, folded, cpu_skipped = 0;
	for (s = 0; s < (int)(sizeof(shapes) / sizeof(shapes[0])); s++)
		for (m = 0; m < 2; m++)
			for (folded = 0; folded < 2; folded++)
			{
				const int rows = shapes[s][0], cols = shapes[s][1], nm = means[m];
				if (rows > 1024 && nm != 20)
					continue;
				const int format = ftq_vr_format(nm) | ((folded ? fold_slot : 0) << CCV_NNC_CODEBOOK_SLOT_SHIFT);
				int* const rates = (int*)ccmalloc(sizeof(int) * (rows / 16));
				ftq_vr_rates(rows / 16, nm, rates);
				ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ftq_x_params(CCV_TENSOR_CPU_MEMORY, rows, cols, format), 0);
				ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ftq_x_params(CCV_TENSOR_GPU_MEMORY, rows, cols, format), 0);
				const size_t size = ftq_k16_size(format, rows, cols);
				REQUIRE(ccv_nnc_tensor_data_size_without_padding(hq->info) >= size, "FTQ_VR %dx%d nm%d: the tensor holds the tile grid", rows, cols, nm);
				ftq_vr_fill(hq->data.u8, size, format, rows, cols, rates, 0x7a16u + s * 8 + m * 2 + folded);
				if (ftq_k16_cpu_takes(format, rows, cols))
				{
					REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_vr_check(hq->data.u8, size, format, rows, cols, 0), 0, "the filled blob passes the checks");
				}
				int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
				ftq_vr_ref_decode(hq->data.u8, rows, cols, folded ? base : ccv_nnc_trellis_builtin_table, folded, q8);
				char what[128];
				snprintf(what, sizeof(what), "FTQ_VR %dx%d nm%d fold %d", rows, cols, nm, folded);
				REQUIRE_EQ(ftq_k16_checks(hq, gq, format, q8, rows, cols, shapes[s][2], shapes[s][3] && !folded, &cpu_skipped, what), 0, "%s decodes bit for bit", what);
				ccfree(q8);
				ccfree(rates);
				ccv_nnc_tensor_free(gq);
				ccv_nnc_tensor_free(hq);
			}
	ccfree(base);
	if (cpu_skipped)
		printf("[ftq_vr k16] the CPU codec does not take K %% 16 yet: %d CPU decodes and container checks skipped\n", cpu_skipped);
}

// Tile rows above 64 in variable-rate FTQ: every pattern repeats over the tile rows (prefix sums stay within nm), with
// the built-in and a folded table, on shapes with 1, 3, 13 and 17 tile rows, an odd and a K % 16 tile count (the generic
// VR thread map) and 2^16 row segments; CPU decode, GPU int8 codes, the one-hot fused GEMV (M = 1 .. 3) and, with the
// built-in table, the GEMM from 4 rows (int8 decode then A8) against the GEMM on the reference codes, all bit for bit.
TEST_CASE("mps ftq_vr is exact with tile rows above 64: n66 - n88 alone and mixed with rates up to 64")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	int8_t* const base = ftq_fold_base_new(0x7a88u);
	const int fold_slot = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	REQUIRE(fold_slot >= 1, "folded table registers");
	// nm, pattern length, pattern.
	static const int patterns[][8] = {
		{ 66, 1, 66 }, { 72, 1, 72 }, { 80, 1, 80 }, { 88, 1, 88 },
		{ 68, 2, 48, 88 }, // across 64
		{ 72, 3, 72, 88, 56 },
		{ 64, 6, 8, 88, 64, 70, 66, 88 }, // n8, n64 and n66, n70 (mask bits 0 - 31) and n88 (bit 40)
		{ 78, 6, 66, 70, 72, 80, 84, 88 }, // six levels above 64, under budget
		{ 20, 2, 8, 32 }, // a low mean rate next to the high ones (same kernels as before)
	};
	// (rows, cols, gemv, gemm).
	static const int shapes[][4] = {
		{ 16, 256, 1, 1 }, { 48, 512, 1, 1 }, { 208, 768, 1, 0 }, { 272, 272, 1, 1 }, { 48, 784, 1, 0 }, { 1024, 1024, 0, 0 },
	};
	int p, s, folded, cpu_skipped = 0, checked = 0;
	for (p = 0; p < (int)(sizeof(patterns) / sizeof(patterns[0])); p++)
		for (s = 0; s < (int)(sizeof(shapes) / sizeof(shapes[0])); s++)
			for (folded = 0; folded < 2; folded++)
			{
				const int rows = shapes[s][0], cols = shapes[s][1], nm = patterns[p][0], length = patterns[p][1];
				const int tile_rows = rows / 16;
				int* const rates = (int*)ccmalloc(sizeof(int) * tile_rows);
				int r, sum = 0;
				for (r = 0; r < tile_rows; r++)
					sum += rates[r] = patterns[p][2 + r % length];
				// A partial last period may go over the budget: those rows take nm instead.
				for (r = tile_rows - 1; r >= 0 && sum > tile_rows * nm; r--)
					if (rates[r] > nm)
						sum -= rates[r] - nm, rates[r] = nm;
				const int format = ftq_vr_format(nm) | ((folded ? fold_slot : 0) << CCV_NNC_CODEBOOK_SLOT_SHIFT);
				ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ftq_x_params(CCV_TENSOR_CPU_MEMORY, rows, cols, format), 0);
				ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ftq_x_params(CCV_TENSOR_GPU_MEMORY, rows, cols, format), 0);
				const size_t size = ftq_k16_size(format, rows, cols);
				REQUIRE(ccv_nnc_tensor_data_size_without_padding(hq->info) >= size, "FTQ_VR %dx%d nm%d: the tensor holds the tile grid", rows, cols, nm);
				ftq_vr_fill(hq->data.u8, size, format, rows, cols, rates, 0x7a88u + p * 32 + s * 2 + folded);
				if (ftq_k16_cpu_takes(format, rows, cols))
				{
					REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_vr_check(hq->data.u8, size, format, rows, cols, 0), 0, "pattern %d %dx%d: the filled blob passes the checks", p, rows, cols);
				}
				int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
				ftq_vr_ref_decode(hq->data.u8, rows, cols, folded ? base : ccv_nnc_trellis_builtin_table, folded, q8);
				char what[128];
				snprintf(what, sizeof(what), "FTQ_VR pattern %d %dx%d nm%d fold %d", p, rows, cols, nm, folded);
				REQUIRE_EQ(ftq_k16_checks(hq, gq, format, q8, rows, cols, shapes[s][2], shapes[s][3] && !folded, &cpu_skipped, what), 0, "%s decodes bit for bit", what);
				checked++;
				ccfree(q8);
				ccfree(rates);
				ccv_nnc_tensor_free(gq);
				ccv_nnc_tensor_free(hq);
			}
	// The pipelines are keyed by the whole 41-bit mask: {n48, n88} and then {n48, n72} (the same mask bits 0 - 31, a
	// different bit above them) at the same format and shape each get their own kernel.
	{
		enum { rows = 64, cols = 512 };
		static const int a[4] = { 48, 88, 48, 88 }, b[4] = { 48, 72, 48, 72 };
		const int* const sets[3] = { a, b, a };
		const int format = ftq_vr_format(68);
		int i;
		for (i = 0; i < 3; i++)
		{
			ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ftq_x_params(CCV_TENSOR_CPU_MEMORY, rows, cols, format), 0);
			ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ftq_x_params(CCV_TENSOR_GPU_MEMORY, rows, cols, format), 0);
			const size_t size = ftq_k16_size(format, rows, cols);
			ftq_vr_fill(hq->data.u8, size, format, rows, cols, sets[i], 0x7a8fu + i);
			const uint64_t mask = ccv_nnc_8i_rowwise_x_ftq_vr_level_mask(hq->data.u8, rows / 16, cols / 16);
			REQUIRE_EQ((uint32_t)mask, 1u << 20, "mask bits 0 - 31 are n48 only");
			REQUIRE_EQ(mask >> 32, (uint64_t)1 << ((sets[i][1] - 8) / 2 - 32), "the bit above is n%d", sets[i][1]);
			int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
			ftq_vr_ref_decode(hq->data.u8, rows, cols, ccv_nnc_trellis_builtin_table, 0, q8);
			char what[128];
			snprintf(what, sizeof(what), "FTQ_VR n48 + n%d after the other", sets[i][1]);
			REQUIRE_EQ(ftq_k16_checks(hq, gq, format, q8, rows, cols, 1, 1, &cpu_skipped, what), 0, "%s decodes bit for bit", what);
			ccfree(q8);
			ccv_nnc_tensor_free(gq);
			ccv_nnc_tensor_free(hq);
		}
	}
	printf("\n\t%d high-rate FTQ_VR blobs, %d CPU decodes skipped (K %% 16)", checked, cpu_skipped);
	ccfree(base);
}

// Inline codebooks (CCV_NNC_QX_8I_ROWWISE_CODEBOOK_INLINE_MASK) on Metal: the same FTQ / FTQ_VR blob once naming its
// table's registered slot and once stored with its table inline (the serialized table, the flags word, zeros up to
// 128 + 2 P bytes, then the blob) and read back from a checkpoint. Moved to the GPU, the two run every Metal path bit
// for bit alike.
// ccv_nnc_mps.h declares these for Objective-C only (the buffer is an id<MTLBuffer>).
extern int ccv_nnc_mps_8i_rowwise_x_resolve_inline(void* buffer, const off_t offset, const int format);
extern const ccv_nnc_tensor_t* ccv_nnc_mps_8i_rowwise_x_inline_view(const ccv_nnc_tensor_t* const tensor, ccv_nnc_tensor_t* const view);

typedef struct {
	int slot; // The table the blob decodes with (folded for the folded table).
	int entries;
} ftq_inline_table_t;

static ftq_inline_table_t ftq_inline_table_of(const int slot)
{
	ftq_inline_table_t t = { .slot = slot };
	ccv_nnc_codebook_get(slot, &t.entries, 0);
	return t;
}

// The tables: the built-in table's content registered again, random 512, 1024 and 2048-pair tables, and a folded table.
static void ftq_inline_tables(ftq_inline_table_t* const tables)
{
	const int builtin = ccv_nnc_codebook_register(ccv_nnc_trellis_builtin_table, 512);
	tables[0] = ftq_inline_table_of(builtin);
	int i;
	for (i = 0; i < 3; i++)
	{
		ftq_table_t t = ftq_table_new(9 + i, 0, 0x1a11eu + i);
		tables[1 + i] = ftq_inline_table_of(t.slot);
		ccfree(t.pairs);
	}
	int8_t* const base = ftq_fold_base_new(0x1a1f0u);
	const int folded = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	tables[4] = ftq_inline_table_of(folded);
	ccfree(base);
}

// The inline form of an FTQ / FTQ_VR weight of base format `format` (no slot) whose blob is blob: params of `type`.
static ccv_nnc_tensor_t* ftq_inline_tensor_new(const int type, const int rows, const int cols, const int format, const int slot, const uint8_t* const blob, const size_t blob_size)
{
	int entries = 0;
	ccv_nnc_codebook_get(slot, &entries, 0);
	const int inline_format = ccv_nnc_8i_rowwise_x_with_inline_codebook(format, entries);
	ccv_nnc_tensor_t* const t = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), inline_format), 0);
	const size_t prefix = ccv_nnc_8i_rowwise_x_inline_codebook_size(inline_format);
	assert(ccv_nnc_tensor_data_size_without_padding(t->info) == prefix + blob_size);
	const size_t serialized = ccv_nnc_codebook_serialize_inline(slot, t->data.u8, prefix);
	assert(serialized == prefix);
	(void)serialized;
	memcpy(t->data.u8 + prefix, blob, blob_size);
	if (CCV_TENSOR_GET_MEMORY(type) == CCV_TENSOR_CPU_MEMORY)
		return t;
	ccv_nnc_tensor_t* const g = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(type, rows, cols), inline_format), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(t), TENSOR_LIST(g), 0);
	ccv_nnc_tensor_free(t);
	return g;
}

static ccv_nnc_tensor_t* ftq_inline_to_gpu(const ccv_nnc_tensor_t* const host)
{
	ccv_nnc_tensor_param_t params = host->info;
	params.type = CCV_TENSOR_GPU_MEMORY | 000;
	ccv_nnc_tensor_t* const g = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)host), TENSOR_LIST(g), 0);
	return g;
}

// GEMM_FORWARD of m rows of fixed activations against gq (with or without bias) into out (m x rows FP16). Returns the
// exec status.
static int ftq_inline_gemm(ccv_nnc_tensor_t* const gq, ccv_nnc_tensor_t* const gbias, const int m, const int rows, const int cols, uint16_t* const out)
{
	ccv_nnc_tensor_t* const ha = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, cols), 0);
	int i, k;
	for (i = 0; i < m; i++)
		for (k = 0; k < cols; k++)
		{
			const float v = ftq_activation_value(i * 3 + 1, k);
			ccv_float_to_half_precision(&v, (uint16_t*)ha->data.u8 + (size_t)i * cols + k, 1);
		}
	ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, cols), 0);
	ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, m, rows), 0);
	ccv_nnc_tensor_t* const hb = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_CPU_MEMORY, m, rows), 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(ha), TENSOR_LIST(ga), 0);
	const int status = gbias ?
		ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq, gbias), TENSOR_LIST(gb), 0) :
		ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq), TENSOR_LIST(gb), 0);
	if (status == CCV_NNC_EXEC_SUCCESS && out)
	{
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gb), TENSOR_LIST(hb), 0);
		memcpy(out, hb->data.u8, sizeof(uint16_t) * m * rows);
	}
	ccv_nnc_tensor_free(hb);
	ccv_nnc_tensor_free(gb);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(ha);
	return status;
}

// The Metal int8 decode (codes and scales) of a GPU weight of data size `size` and format `format`, out_bytes bytes.
static void ftq_inline_int8(ccv_nnc_tensor_t* const gq, const size_t size, const int format, const int rows, const int cols, uint8_t* const out, const size_t out_bytes)
{
	ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, (int)((out_bytes + 3) / 4)), 0);
	ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, (int)((out_bytes + 3) / 4)), 0);
	ccv_nnc_mps_dequantize_8i_rowwise_x_to_8i_rowwise(gq->data.u8, CCV_16F, size, cols, format, gout->data.u8, (size_t)rows * cols, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gout), TENSOR_LIST(hout), 0);
	memcpy(out, hout->data.u8, out_bytes);
	ccv_nnc_tensor_free(hout);
	ccv_nnc_tensor_free(gout);
}

// Writes t to name in db and reads it back on the CPU; NULL if either fails.
static ccv_nnc_tensor_t* ftq_inline_round_trip(sqlite3* const db, const char* const name, ccv_nnc_tensor_t* const t)
{
	if (ccv_nnc_tensor_write(t, db, name, 0) != CCV_IO_FINAL)
		return 0;
	ccv_nnc_tensor_t* restored = 0;
	if (ccv_nnc_tensor_read(db, name, 0, 0, 0, &restored) != CCV_IO_FINAL)
		return 0;
	return restored;
}

TEST_CASE("mps ftq and ftq_vr with an inline codebook equal the registered slot bit for bit on int8 decode, fused gemv and gemm")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	ftq_inline_table_t tables[5];
	ftq_inline_tables(tables);
	int ti;
	for (ti = 0; ti < 5; ti++)
		REQUIRE(tables[ti].slot >= 1, "table %d registers", ti);
	REQUIRE(ccv_nnc_codebook_flags(tables[4].slot) == CCV_NNC_CODEBOOK_FOLD, "table 4 is folded");
	// (rows, cols, static rate n or FTQ_VR mean nm, vr): FTQ at n20, n48 and n88 (above 4 bpw); FTQ_VR at nm20 (rates 8 -
	// 32), nm72 and nm88 (tile row rates above 72, level mask bits 32 - 40; nm88 over 6 tile rows reaches n88).
	static const int cases[][4] = { { 64, 1024, 20, 0 }, { 272, 512, 48, 0 }, { 48, 768, 88, 0 }, { 208, 768, 20, 1 }, { 96, 512, 72, 1 }, { 96, 1024, 88, 1 } };
	int c, compared = 0;
	for (c = 0; c < (int)(sizeof(cases) / sizeof(cases[0])); c++)
		for (ti = 0; ti < 5; ti++)
		{
			const int rows = cases[c][0], cols = cases[c][1], n = cases[c][2], vr = cases[c][3];
			// FTQ_VR runs the built-in table's content, a random 512-pair table and the folded table.
			if (vr && (ti == 2 || ti == 3))
				continue;
			const ftq_inline_table_t t = tables[ti];
			const int base = vr ? ftq_vr_format(n) : ftq_format(n);
			// The slot form names the table's registered slot.
			const int file_format = ccv_nnc_codebook_with_slot(base, t.slot);
			ccv_nnc_tensor_t* const hfile = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), file_format), 0);
			const size_t size = ccv_nnc_tensor_data_size_without_padding(hfile->info);
			const uint32_t seed = 0x1a1700u + c * 16 + ti;
			int* rates = 0;
			if (vr)
			{
				rates = (int*)ccmalloc(sizeof(int) * (rows / 16));
				ftq_vr_rates(rows / 16, n, rates);
				ftq_vr_fill(hfile->data.u8, size, base, rows, cols, rates, seed);
			} else
				ftq_fill(hfile->data.u8, size, base, rows, cols, seed);
			ccv_nnc_tensor_t* const hinline = ftq_inline_tensor_new(CCV_TENSOR_CPU_MEMORY, rows, cols, base, t.slot, hfile->data.u8, size);
			const int inline_format = hinline->info.reserved;
			sqlite3* inline_db = 0;
			REQUIRE_EQ(sqlite3_open(":memory:", &inline_db), SQLITE_OK, "in-memory database opens");
			char what[96];
			snprintf(what, sizeof(what), "%s %dx%d n%d table %d", vr ? "FTQ_VR" : "FTQ", rows, cols, n, ti);
			// A process slot means nothing in a file: only the inline form goes into the checkpoint.
			REQUIRE_EQ(ccv_nnc_tensor_write(hfile, inline_db, "slot", 0), CCV_IO_ERROR, "%s: the slot form is not written", what);
			ccv_nnc_tensor_t* const rfile = hfile;
			ccv_nnc_tensor_t* const rinline = ftq_inline_round_trip(inline_db, "w", hinline);
			REQUIRE(rinline, "%s: the inline form writes and reads", what);
			REQUIRE_EQ(rinline->info.reserved, inline_format, "%s: the inline form keeps the inline bits and slot 255", what);
			const int file_slot_format = rfile->info.reserved;
			const size_t inline_size = ccv_nnc_tensor_data_size_without_padding(rinline->info);
			REQUIRE_EQ(inline_size, ccv_nnc_8i_rowwise_x_inline_codebook_size(inline_format) + size, "%s: the inline form is the prefix and the blob", what);
			ccv_nnc_tensor_t* const gfile = ftq_inline_to_gpu(rfile);
			ccv_nnc_tensor_t* const ginline = ftq_inline_to_gpu(rinline);
			// The Metal view of the inline weight: the data after the prefix, the table's slot.
			ccv_nnc_tensor_t view;
			const ccv_nnc_tensor_t* const v = ccv_nnc_mps_8i_rowwise_x_inline_view(ginline, &view);
			REQUIRE(v == &view, "%s: the inline weight has a view", what);
			REQUIRE_EQ(view.info.reserved, file_slot_format, "%s: its view names the table's slot", what);
			REQUIRE_EQ((size_t)view.dataof, ccv_nnc_8i_rowwise_x_inline_codebook_size(inline_format), "%s: its view starts after the prefix", what);
			REQUIRE_EQ(ccv_nnc_mps_8i_rowwise_x_resolve_inline(ginline->data.u8, 0, inline_format), file_slot_format, "%s: the buffer resolves to the same slot", what);
			// int8 decode.
			const size_t out_bytes = (((size_t)rows * cols + 127) & ~(size_t)127) + rows * 2;
			uint8_t* const codes_file = (uint8_t*)ccmalloc(out_bytes);
			uint8_t* const codes_inline = (uint8_t*)ccmalloc(out_bytes);
			ftq_inline_int8(gfile, size, file_slot_format, rows, cols, codes_file, out_bytes);
			ftq_inline_int8(ginline, inline_size, inline_format, rows, cols, codes_inline, out_bytes);
			REQUIRE_EQ(memcmp(codes_file, codes_inline, out_bytes), 0, "%s: int8 codes and scales are the same", what);
			// CPU decode of the inline form.
			uint16_t* const cpu_file = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
			uint16_t* const cpu_inline = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
			REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(rfile->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, file_slot_format, cpu_file, (size_t)rows * cols), 0, "%s: the slot form decodes on the CPU", what);
			REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(rinline->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, inline_size, cols, inline_format, cpu_inline, (size_t)rows * cols), 0, "%s: the inline form decodes on the CPU", what);
			REQUIRE_EQ(memcmp(cpu_file, cpu_inline, sizeof(uint16_t) * rows * cols), 0, "%s: CPU decodes are the same", what);
			ccfree(cpu_inline);
			ccfree(cpu_file);
			// GEMM_FORWARD: the fused GEMV for 1 to 3 rows, from 4 rows the decode and the quantized GEMM; with a bias
			// for odd M.
			ccv_nnc_tensor_param_t bias_params = ftq_params(CCV_TENSOR_CPU_MEMORY, rows, 0);
			bias_params.dim[1] = 0;
			ccv_nnc_tensor_t* const hbias = ccv_nnc_tensor_new(0, bias_params, 0);
			bias_params.type = CCV_TENSOR_GPU_MEMORY;
			ccv_nnc_tensor_t* const gbias = ccv_nnc_tensor_new(0, bias_params, 0);
			int j;
			for (j = 0; j < rows; j++)
			{
				const float b = ftq_bias_value(j);
				ccv_float_to_half_precision(&b, (uint16_t*)hbias->data.u8 + j, 1);
			}
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hbias), TENSOR_LIST(gbias), 0);
			static const int ms[] = { 1, 2, 3, 4, 9, 64 };
			int mi;
			for (mi = 0; mi < (int)(sizeof(ms) / sizeof(ms[0])); mi++)
			{
				const int m = ms[mi];
				uint16_t* const out_file = (uint16_t*)ccmalloc(sizeof(uint16_t) * m * rows);
				uint16_t* const out_inline = (uint16_t*)ccmalloc(sizeof(uint16_t) * m * rows);
				REQUIRE_EQ(ftq_inline_gemm(gfile, (m & 1) ? gbias : 0, m, rows, cols, out_file), CCV_NNC_EXEC_SUCCESS, "%s: slot form GEMM M=%d runs", what, m);
				REQUIRE_EQ(ftq_inline_gemm(ginline, (m & 1) ? gbias : 0, m, rows, cols, out_inline), CCV_NNC_EXEC_SUCCESS, "%s: inline form GEMM M=%d runs", what, m);
				REQUIRE_EQ(memcmp(out_file, out_inline, sizeof(uint16_t) * m * rows), 0, "%s: GEMM M=%d outputs are the same", what, m);
				ccfree(out_inline);
				ccfree(out_file);
			}
			compared++;
			ccv_nnc_tensor_free(gbias);
			ccv_nnc_tensor_free(hbias);
			ccfree(codes_inline);
			ccfree(codes_file);
			ccv_nnc_tensor_free(ginline);
			ccv_nnc_tensor_free(gfile);
			ccv_nnc_tensor_free(rinline);
			sqlite3_close(inline_db);
			ccv_nnc_tensor_free(hinline);
			ccv_nnc_tensor_free(hfile);
			if (rates)
				ccfree(rates);
		}
	REQUIRE_EQ(compared, 24, "every case and table ran");
}

// A file holding the data of t, padded to its GPU size, as an on-demand file-backed GPU tensor (pread path).
static ccv_nnc_tensor_t* ftq_inline_file_backed(const ccv_nnc_tensor_t* const t, char path[64])
{
	strcpy(path, "/tmp/ccv-ftq-inline-XXXXXX");
	const int fd = mkstemp(path);
	if (fd < 0)
		return 0;
	const size_t data_size = ccv_nnc_tensor_data_size_without_padding(t->info);
	size_t written = 0;
	while (written < data_size)
	{
		const ssize_t result = write(fd, t->data.u8 + written, data_size - written);
		if (result <= 0)
			break;
		written += (size_t)result;
	}
	ccv_nnc_tensor_param_t params = t->info;
	params.type = CCV_TENSOR_GPU_MEMORY | 000;
	const int ok = written == data_size && ftruncate(fd, (off_t)ccv_nnc_tensor_data_size(params)) == 0;
	close(fd);
	return ok ? ccv_nnc_tensor_new_from_file(params, path, 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND) : 0;
}

TEST_CASE("mps ftq and ftq_vr reject an inline codebook whose prefix is broken or names a fold it cannot have")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	enum { rows = 64, cols = 512 };
	ftq_inline_table_t tables[5];
	ftq_inline_tables(tables);
	// A plain 512-pair table with negative values (not a valid folded table), a 1024-pair table and a folded table.
	const ftq_inline_table_t plain = tables[1], wide = tables[2], folded = tables[4];
	enum {
		GOOD, GOOD_FOLD, FLAGS_BIT_1, FLAGS_BIT_31, FOLD_NEGATIVE, FOLD_1024, UNFOLDED, PADDING, CRC, TABLE_BYTE, LEGACY_MAGIC, MUTATIONS,
	};
	static const char* const names[MUTATIONS] = {
		"good", "good folded", "flags bit 1", "flags bit 31", "FOLD on a table with negative values", "FOLD on a 1024-pair table",
		"the folded table without FOLD", "a non-zero byte after the flags word", "prefix crc + 1", "a table byte changed, the crc kept",
		"prefix magic CCVCB001",
	};
	int vr, mu, checked = 0;
	for (vr = 0; vr < 2; vr++)
		for (mu = 0; mu < MUTATIONS; mu++)
		{
			const ftq_inline_table_t t = mu == FOLD_1024 ? wide : (mu == GOOD_FOLD || mu == UNFOLDED) ? folded : plain;
			const int base = vr ? ftq_vr_format(20) : ftq_format(20);
			ccv_nnc_tensor_t* const blob = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), base), 0);
			const size_t size = ccv_nnc_tensor_data_size_without_padding(blob->info);
			int rates[rows / 16];
			if (vr)
			{
				ftq_vr_rates(rows / 16, 20, rates);
				ftq_vr_fill(blob->data.u8, size, base, rows, cols, rates, 0x1a1e00u + mu);
			} else
				ftq_fill(blob->data.u8, size, base, rows, cols, 0x1a1e00u + mu);
			ccv_nnc_tensor_t* const hq = ftq_inline_tensor_new(CCV_TENSOR_CPU_MEMORY, rows, cols, base, t.slot, blob->data.u8, size);
			uint8_t* const flags = hq->data.u8 + 16 + 2 * t.entries;
			switch (mu)
			{
				case FLAGS_BIT_1: flags[0] |= 2; break;
				case FLAGS_BIT_31: flags[3] |= 0x80; break;
				case FOLD_NEGATIVE: case FOLD_1024: flags[0] |= CCV_NNC_CODEBOOK_FOLD; break;
				case UNFOLDED: flags[0] = 0; break;
				case PADDING: flags[4] = 1; break;
				case CRC: hq->data.u8[12] ^= 1; break;
				case TABLE_BYTE: hq->data.u8[16] ^= 1; break;
				case LEGACY_MAGIC: memcpy(hq->data.u8, "CCVCB001", 8); break;
			}
			const int format = hq->info.reserved;
			const size_t data_size = ccv_nnc_tensor_data_size_without_padding(hq->info);
			char what[128];
			snprintf(what, sizeof(what), "%s inline %s", vr ? "FTQ_VR" : "FTQ", names[mu]);
			// The folded pairs without FOLD are a valid plain table of another slot.
			const int good = mu == GOOD || mu == GOOD_FOLD || mu == UNFOLDED;
			ccv_nnc_tensor_t* const gq = ftq_inline_to_gpu(hq);
			// The resolver that the int8 decode takes (it asserts on -1), the view every command takes, the CPU decode.
			const int resolved = ccv_nnc_mps_8i_rowwise_x_resolve_inline(gq->data.u8, 0, format);
			REQUIRE(good ? resolved >= 0 && (mu == UNFOLDED ? ccv_nnc_codebook_flags(ccv_nnc_codebook_slot_of(resolved)) == 0 : ccv_nnc_codebook_slot_of(resolved) == t.slot) : resolved == -1, "%s: the buffer %s", what, good ? "resolves to the table's slot" : "does not resolve");
			ccv_nnc_tensor_t view;
			REQUIRE((ccv_nnc_mps_8i_rowwise_x_inline_view(gq, &view) != 0) == good, "%s: the view %s", what, good ? "exists" : "is NULL");
			uint16_t* const cpu = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
			REQUIRE((ccv_nnc_dequantize_8i_rowwise_x(hq->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, data_size, cols, format, cpu, (size_t)rows * cols) == 0) == good, "%s: the CPU decode %s", what, good ? "runs" : "fails");
			ccfree(cpu);
			// GEMM_FORWARD through the fused GEMV and through the decode + quantized GEMM.
			uint16_t* const out = (uint16_t*)ccmalloc(sizeof(uint16_t) * 64 * rows);
			uint16_t* const out_file_backed = (uint16_t*)ccmalloc(sizeof(uint16_t) * 64 * rows);
			REQUIRE_EQ(ftq_inline_gemm(gq, 0, 1, rows, cols, out), good ? CCV_NNC_EXEC_SUCCESS : CCV_NNC_EXEC_INVALID, "%s: GEMV %s", what, good ? "runs" : "is rejected");
			REQUIRE_EQ(ftq_inline_gemm(gq, 0, 64, rows, cols, 0), good ? CCV_NNC_EXEC_SUCCESS : CCV_NNC_EXEC_INVALID, "%s: GEMM %s", what, good ? "runs" : "is rejected");
			// The same bytes on demand from a file, read with pread (twice: the second takes the cached slot).
			char path[64];
			ccv_nnc_tensor_t* const fq = ftq_inline_file_backed(hq, path);
			REQUIRE(fq, "%s: maps on demand", what);
			int pass;
			for (pass = 0; pass < 2; pass++)
			{
				REQUIRE_EQ(ftq_inline_gemm(fq, 0, 1, rows, cols, out_file_backed), good ? CCV_NNC_EXEC_SUCCESS : CCV_NNC_EXEC_INVALID, "%s: file-backed GEMV pass %d %s", what, pass, good ? "runs" : "is rejected");
				if (good)
					REQUIRE_EQ(memcmp(out, out_file_backed, sizeof(uint16_t) * rows), 0, "%s: file-backed GEMV pass %d equals the GEMV in memory", what, pass);
			}
			ccv_nnc_tensor_free(fq);
			unlink(path);
			ccfree(out_file_backed);
			ccfree(out);
			// A checkpoint: the read fails unless the prefix is good.
			sqlite3* db = 0;
			REQUIRE_EQ(sqlite3_open(":memory:", &db), SQLITE_OK, "in-memory database opens");
			REQUIRE_EQ(ccv_nnc_tensor_write(hq, db, "w", 0), CCV_IO_FINAL, "%s writes", what);
			ccv_nnc_tensor_t* restored = 0;
			REQUIRE_EQ(ccv_nnc_tensor_read(db, "w", 0, 0, 0, &restored), good ? CCV_IO_FINAL : CCV_IO_ERROR, "%s: the read %s", what, good ? "succeeds" : "fails");
			if (restored)
				ccv_nnc_tensor_free(restored);
			sqlite3_close(db);
			checked++;
			ccv_nnc_tensor_free(gq);
			ccv_nnc_tensor_free(hq);
			ccv_nnc_tensor_free(blob);
		}
	REQUIRE_EQ(checked, 2 * MUTATIONS, "every mutation ran");
	// IndexSelect and the dense SwiGLU take no FTQ weight, also not an inline one.
	{
		ccv_nnc_tensor_t* const blob = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), ftq_format(20)), 0);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(blob->info);
		ftq_fill(blob->data.u8, size, ftq_format(20), rows, cols, 0x1a1effu);
		ccv_nnc_tensor_t* const gq = ftq_inline_tensor_new(CCV_TENSOR_GPU_MEMORY, rows, cols, ftq_format(20), plain.slot, blob->data.u8, size);
		if (ccv_nnc_cmd_ok(CCV_NNC_INDEX_SELECT_FORWARD, CCV_NNC_BACKEND_MPS))
		{
			ccv_nnc_tensor_t* const hindices = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 1), 0);
			hindices->data.i32[0] = 3;
			ccv_nnc_tensor_t* const gindices = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 1), 0);
			ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 1, cols), 0);
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hindices), TENSOR_LIST(gindices), 0);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_INDEX_SELECT_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gq, gindices), TENSOR_LIST(gout), 0), CCV_NNC_EXEC_INVALID, "an inline FTQ weight does not support IndexSelect");
			ccv_nnc_tensor_free(gout);
			ccv_nnc_tensor_free(gindices);
			ccv_nnc_tensor_free(hindices);
		}
		if (ccv_nnc_cmd_ok(CCV_NNC_SWIGLU_FORWARD, CCV_NNC_BACKEND_MPS))
		{
			ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, 1, cols), 0);
			ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, 1, rows), 0);
			ccv_nnc_cmd_t swiglu = CMD_SWIGLU_FORWARD(10);
			swiglu.backend = CCV_NNC_BACKEND_MPS;
			REQUIRE_EQ(ccv_nnc_cmd_exec(swiglu, ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq, gq), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_INVALID, "the dense SwiGLU takes no inline FTQ weight");
			ccv_nnc_tensor_free(gb);
			ccv_nnc_tensor_free(ga);
		}
		ccv_nnc_tensor_free(gq);
		ccv_nnc_tensor_free(blob);
	}
}

// FTQ and FTQ_VR with an 18-bit state window (w = 1, CCV_NNC_QX_8I_ROWWISE_FTQ_WINDOW_SHIFT) on Metal: every path against
// a reference that decodes each tile from the spec, independently of the codec and the kernels (pair j reads the L-bit
// LSB-first window ending at floor((j + 1) T / 128), wrapping inside the tile, h = (s + (s >> 16)) * 0x83DCD12D, and
// takes pair h >> (32 - log2) of the table, or of a folded table base pair (h >> 16) & 511 negated by bits 15 / 31 of h),
// which the CPU decode must match too. The rates take every boundary of the window reads: a lane's 8 window offsets are
// k = floor((i + 1) n / 8) - floor(n / 8), up to 46 read from the low 64 funnelled bits and above from bits 32 - 95; k = 46
// first occurs at n52, k = 47 and 48 (which the 16-bit window reads low) at n54, n62, n64 and n76, the last offset 77 at
// n88; n48 is the last rate of three words a lane and n50 the first of four; (k & 31) = 15 or 16 (two funnels for 18 bits,
// one for 16 in the prefill decode) occurs at n18, and at n16 lane 1 starts at bit 0 of the tile.

// The codes of one tile of T bits from bit start of code, into q8 (row-major, cols wide) at row0, col0.
static void ftq_window_ref_tile(const uint8_t* const code, const uint64_t start, const uint32_t T, const int L, const int8_t* const table, const int log2_entries, const int fold, int8_t* const q8, const int cols, const int row0, const int col0)
{
	int j, b;
	for (j = 0; j < 128; j++)
	{
		const uint64_t end = (uint64_t)(j + 1) * T / 128;
		uint32_t state = 0;
		for (b = 0; b < L; b++)
		{
			const uint64_t p = start + (end + T - L + b) % T;
			state |= (uint32_t)((code[p >> 3] >> (p & 7)) & 1) << b;
		}
		const uint32_t h = (state + (state >> 16)) * 0x83DCD12Du;
		int8_t x, y;
		if (fold)
		{
			const uint32_t k = (h >> 16) & 511;
			x = (h & 0x8000u) ? -table[2 * k] : table[2 * k];
			y = (h & 0x80000000u) ? -table[2 * k + 1] : table[2 * k + 1];
		} else {
			const uint32_t k = h >> (32 - log2_entries);
			x = table[2 * k];
			y = table[2 * k + 1];
		}
		const size_t at = (size_t)(row0 + j / 8) * cols + col0 + 2 * (j % 8);
		q8[at] = x;
		q8[at + 1] = y;
	}
}

// The reference codes of a static- or variable-rate FTQ blob (format names which) with an L-bit window.
static void ftq_window_ref_decode(const uint8_t* const data, const int format, const int rows, const int cols, const int L, const int8_t* const table, const int log2_entries, const int fold, int8_t* const q8)
{
	const int tile_rows = rows / 16, tiles = cols / 16;
	int r, tc;
	if (ccv_nnc_8i_rowwise_x_is_ftq_vr(format))
	{
		const uint32_t* const off = (const uint32_t*)data;
		const uint8_t* const code = (const uint8_t*)(off + tile_rows + 1);
		for (r = 0; r < tile_rows; r++)
		{
			const uint32_t n = 2 * (off[r + 1] - off[r]) / tiles;
			for (tc = 0; tc < tiles; tc++)
				ftq_window_ref_tile(code, (uint64_t)off[r] * 32 + (uint64_t)tc * 16 * n, 16 * n, L, table, log2_entries, fold, q8, cols, r * 16, tc * 16);
		}
	} else {
		const uint32_t n = ccv_nnc_8i_rowwise_x_ftq_rate(format);
		for (r = 0; r < tile_rows; r++)
			for (tc = 0; tc < tiles; tc++)
				ftq_window_ref_tile(data, ((uint64_t)r * tiles + tc) * 16 * n, 16 * n, L, table, log2_entries, fold, q8, cols, r * 16, tc * 16);
	}
}

static int ftq_window_format(const int codec, const int w)
{
	return codec | (w << CCV_NNC_QX_8I_ROWWISE_FTQ_WINDOW_SHIFT);
}

TEST_CASE("mps ftq with an 18-bit state window matches the reference and the cpu decode on int8 decode, fused gemv and gemm at every window boundary rate")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	ftq_table_t external = ftq_table_new(10, 0, 0x18e7u);
	REQUIRE(external.slot >= 1, "the 1024-pair table registers");
	int8_t* const base = ftq_fold_base_new(0x18f0u);
	const int fold_slot = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	REQUIRE(fold_slot >= 1, "the folded table registers");
	// (rows, cols, n, gemv, gemm). K = 256 and 512 take the CPU decode too; K = 272 (17 tiles a row, odd) and 1152 only the
	// Metal paths (the CPU codec takes K % 256).
	static const int cases[][5] = {
		{ 48, 256, 16, 1, 1 }, { 48, 256, 18, 1, 0 }, { 32, 512, 20, 1, 0 }, { 48, 256, 32, 1, 0 }, { 48, 256, 46, 1, 0 },
		{ 48, 256, 48, 1, 1 }, { 48, 256, 50, 1, 0 }, { 48, 256, 52, 1, 0 }, { 48, 256, 54, 1, 1 }, { 48, 256, 56, 1, 0 },
		{ 48, 256, 62, 1, 0 }, { 48, 256, 64, 1, 1 }, { 48, 256, 70, 1, 0 }, { 48, 256, 76, 1, 0 }, { 48, 256, 86, 1, 0 },
		{ 48, 256, 88, 1, 1 }, { 48, 272, 54, 1, 1 }, { 48, 272, 88, 1, 0 }, { 512, 1152, 62, 0, 1 }, { 2304, 1152, 76, 0, 1 },
	};
	int c, t, cpu_skipped = 0, checked = 0;
	for (c = 0; c < (int)(sizeof(cases) / sizeof(cases[0])); c++)
		for (t = 0; t < 3; t++)
		{
			const int rows = cases[c][0], cols = cases[c][1], n = cases[c][2];
			// The external and folded tables at the rates where the reads change.
			if (t > 0 && n != 18 && n != 48 && n != 54 && n != 64 && n != 88)
				continue;
			if (t > 0 && rows > 512)
				continue;
			const int slot = t == 1 ? external.slot : t == 2 ? fold_slot : 0;
			const int format = ccv_nnc_codebook_with_slot(ftq_window_format(ftq_format(n), 1), slot);
			REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_window(format), 1, "the format names the 18-bit window");
			REQUIRE(ftq_k16_schedule_takes(format, rows, cols), "FTQ L18 %dx%d n%d: the schedule takes the tile grid", rows, cols, n);
			ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ftq_x_params(CCV_TENSOR_CPU_MEMORY, rows, cols, format), 0);
			ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ftq_x_params(CCV_TENSOR_GPU_MEMORY, rows, cols, format), 0);
			const size_t size = ftq_k16_size(format, rows, cols);
			REQUIRE(ccv_nnc_tensor_data_size_without_padding(hq->info) >= size, "FTQ L18 %dx%d n%d: the tensor holds the tile grid", rows, cols, n);
			ftq_fill(hq->data.u8, size, format, rows, cols, 0x18a0u + c * 3 + t);
			const int8_t* const table = t == 1 ? external.pairs : t == 2 ? base : ccv_nnc_trellis_builtin_table;
			const int log2 = t == 1 ? 10 : 9;
			int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
			int8_t* const q16 = (int8_t*)ccmalloc((size_t)rows * cols);
			ftq_window_ref_decode(hq->data.u8, format, rows, cols, 18, table, log2, t == 2, q8);
			ftq_window_ref_decode(hq->data.u8, format, rows, cols, 16, table, log2, t == 2, q16);
			// The 16-bit window decodes the same bits to other codes, so a path that kept it fails.
			REQUIRE(memcmp(q8, q16, (size_t)rows * cols) != 0, "FTQ L18 %dx%d n%d table %d: the 16-bit decode differs", rows, cols, n, t);
			char what[128];
			snprintf(what, sizeof(what), "FTQ L18 %dx%d n%d table %d", rows, cols, n, t);
			REQUIRE_EQ(ftq_k16_checks(hq, gq, format, q8, rows, cols, cases[c][3], cases[c][4] && t != 2, &cpu_skipped, what), 0, "%s decodes bit for bit", what);
			checked++;
			ccfree(q16);
			ccfree(q8);
			ccv_nnc_tensor_free(gq);
			ccv_nnc_tensor_free(hq);
		}
	REQUIRE(checked > 20 && cpu_skipped < checked, "%d weights checked, %d without the CPU decode", checked, cpu_skipped);
	ccfree(base);
	ccfree(external.pairs);
}

TEST_CASE("mps ftq_vr with an 18-bit state window matches the reference and the cpu decode on int8 decode, fused gemv and gemm")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	int8_t* const base = ftq_fold_base_new(0x18b0u);
	const int fold_slot = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	REQUIRE(fold_slot >= 1, "the folded table registers");
	// nm, pattern length, tile row rates (repeated over the tile rows, at most 6 levels, mean at most nm): n8 (the first
	// windows of rows 0 - 2 wrap to the tile end at 18 bits), the boundary rates n46 - n54, n62, n64 and n76, and n88.
	static const int patterns[][8] = {
		{ 36, 4, 8, 52, 64, 16 },
		{ 54, 6, 8, 54, 62, 76, 88, 18 },
		{ 50, 3, 46, 48, 50 },
		{ 72, 2, 56, 88 },
	};
	// (rows, cols, gemv, gemm): K = 256 and 512 take the CPU decode too, K = 272 (odd tile count, the generic VR thread
	// map) only the Metal paths.
	static const int shapes[][4] = { { 96, 256, 1, 1 }, { 208, 512, 1, 0 }, { 48, 272, 1, 1 }, { 1024, 1024, 0, 0 } };
	int p, s, folded, cpu_skipped = 0, checked = 0;
	for (p = 0; p < (int)(sizeof(patterns) / sizeof(patterns[0])); p++)
		for (s = 0; s < (int)(sizeof(shapes) / sizeof(shapes[0])); s++)
			for (folded = 0; folded < 2; folded++)
			{
				const int rows = shapes[s][0], cols = shapes[s][1], len = patterns[p][1];
				int* const rates = (int*)ccmalloc(sizeof(int) * (rows / 16));
				int r, sum = 0;
				for (r = 0; r < rows / 16; r++)
					sum += (rates[r] = patterns[p][2 + r % len]);
				// The mean rate takes the budget of a partial pattern too (3 tile rows of 8, 52, 64 need nm42).
				int nm = patterns[p][0];
				while (nm * (rows / 16) < sum)
					nm += 2;
				const int format = ccv_nnc_codebook_with_slot(ftq_window_format(ftq_vr_format(nm), 1), folded ? fold_slot : 0);
				ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ftq_x_params(CCV_TENSOR_CPU_MEMORY, rows, cols, format), 0);
				ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ftq_x_params(CCV_TENSOR_GPU_MEMORY, rows, cols, format), 0);
				const size_t size = ftq_k16_size(format, rows, cols);
				REQUIRE(ccv_nnc_tensor_data_size_without_padding(hq->info) >= size, "FTQ_VR L18 %dx%d nm%d: the tensor holds the tile grid", rows, cols, nm);
				ftq_vr_fill(hq->data.u8, size, format, rows, cols, rates, 0x18c0u + p * 16 + s * 2 + folded);
				if (ftq_k16_cpu_takes(format, rows, cols))
				{
					REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_vr_check(hq->data.u8, size, format, rows, cols, 0), 0, "FTQ_VR L18 %dx%d nm%d pattern %d fold %d: the filled blob passes the checks", rows, cols, nm, p, folded);
				}
				const int8_t* const table = folded ? base : ccv_nnc_trellis_builtin_table;
				int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
				int8_t* const q16 = (int8_t*)ccmalloc((size_t)rows * cols);
				ftq_window_ref_decode(hq->data.u8, format, rows, cols, 18, table, 9, folded, q8);
				ftq_window_ref_decode(hq->data.u8, format, rows, cols, 16, table, 9, folded, q16);
				REQUIRE(memcmp(q8, q16, (size_t)rows * cols) != 0, "FTQ_VR L18 %dx%d nm%d fold %d: the 16-bit decode differs", rows, cols, nm, folded);
				char what[128];
				snprintf(what, sizeof(what), "FTQ_VR L18 %dx%d nm%d fold %d", rows, cols, nm, folded);
				REQUIRE_EQ(ftq_k16_checks(hq, gq, format, q8, rows, cols, shapes[s][2], shapes[s][3] && !folded, &cpu_skipped, what), 0, "%s decodes bit for bit", what);
				checked++;
				ccfree(q16);
				ccfree(q8);
				ccfree(rates);
				ccv_nnc_tensor_free(gq);
				ccv_nnc_tensor_free(hq);
			}
	REQUIRE(checked == 32 && cpu_skipped < checked, "%d weights checked, %d without the CPU decode", checked, cpu_skipped);
	ccfree(base);
}

TEST_CASE("mps ftq and ftq_vr with an 18-bit state window and an inline codebook equal the registered slot bit for bit")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	ftq_inline_table_t tables[5];
	ftq_inline_tables(tables);
	// A plain 512-pair table, a 2048-pair table and the folded table.
	static const int table_index[3] = { 1, 3, 4 };
	enum { rows = 96, cols = 512 };
	static const int vr_rates[6] = { 8, 54, 62, 76, 88, 18 };
	int vr, ti, checked = 0;
	for (vr = 0; vr < 2; vr++)
		for (ti = 0; ti < 3; ti++)
		{
			const ftq_inline_table_t t = tables[table_index[ti]];
			REQUIRE(t.slot >= 1, "table %d registers", table_index[ti]);
			const int codec = ftq_window_format(vr ? ftq_vr_format(54) : ftq_format(54), 1);
			ccv_nnc_tensor_t* const blob = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), codec), 0);
			const size_t size = ccv_nnc_tensor_data_size_without_padding(blob->info);
			if (vr)
				ftq_vr_fill(blob->data.u8, size, codec, rows, cols, vr_rates, 0x18d0u + ti);
			else
				ftq_fill(blob->data.u8, size, codec, rows, cols, 0x18d0u + ti);
			const int format = ccv_nnc_codebook_with_slot(codec, t.slot);
			ccv_nnc_tensor_t* const hs = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
			memcpy(hs->data.u8, blob->data.u8, size);
			ccv_nnc_tensor_t* const gs = ftq_inline_to_gpu(hs);
			ccv_nnc_tensor_t* const hi = ftq_inline_tensor_new(CCV_TENSOR_CPU_MEMORY, rows, cols, codec, t.slot, blob->data.u8, size);
			const int inline_format = hi->info.reserved;
			REQUIRE_EQ(ccv_nnc_8i_rowwise_x_ftq_window(inline_format), 1, "the inline format keeps the window");
			const size_t inline_size = ccv_nnc_tensor_data_size_without_padding(hi->info);
			ccv_nnc_tensor_t* const gi = ftq_inline_to_gpu(hi);
			char what[64];
			snprintf(what, sizeof(what), "%s L18 inline table %d", vr ? "FTQ_VR" : "FTQ", table_index[ti]);
			const int resolved = ccv_nnc_mps_8i_rowwise_x_resolve_inline(gi->data.u8, 0, inline_format);
			REQUIRE(resolved >= 0 && ccv_nnc_codebook_slot_of(resolved) == t.slot && ccv_nnc_8i_rowwise_x_ftq_window(resolved) == 1, "%s resolves to the table's slot with the window", what);
			// The reference codes, which the CPU decode of the inline weight matches too.
			const int fold = ccv_nnc_codebook_flags(t.slot) == CCV_NNC_CODEBOOK_FOLD;
			int entries = 0;
			const int8_t* const pairs = ccv_nnc_codebook_get(t.slot, &entries, 0);
			int log2 = 9;
			while ((1 << log2) < entries)
				log2++;
			int8_t* const q8 = (int8_t*)ccmalloc((size_t)rows * cols);
			ftq_window_ref_decode(blob->data.u8, codec, rows, cols, 18, pairs, log2, fold, q8);
			float scales[rows];
			ccv_half_precision_to_float((uint16_t*)(blob->data.u8 + size - 2 * rows), scales, rows);
			uint16_t* const cpu = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
			REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(hi->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, inline_size, cols, inline_format, cpu, (size_t)rows * cols), 0, "%s CPU decode runs", what);
			size_t k, mismatches = 0;
			for (k = 0; k < (size_t)rows * cols; k++)
			{
				const float v = (float)q8[k] * scales[k / cols];
				uint16_t e;
				ccv_float_to_half_precision(&v, &e, 1);
				mismatches += cpu[k] != e;
			}
			REQUIRE_EQ((int)mismatches, 0, "%s CPU decode equals the reference", what);
			ccfree(cpu);
			// The Metal int8 decode of the inline weight: the reference codes and the blob's scales.
			const size_t out_scale_offset = ((size_t)rows * cols + 127) & ~(size_t)127;
			const size_t out_bytes = out_scale_offset + rows * 2;
			uint8_t* const codes = (uint8_t*)ccmalloc(out_bytes);
			ftq_inline_int8(gi, inline_size, inline_format, rows, cols, codes, out_bytes);
			REQUIRE_EQ(memcmp(codes, q8, (size_t)rows * cols), 0, "%s GPU int8 codes equal the reference", what);
			REQUIRE_EQ(memcmp(codes + out_scale_offset, blob->data.u8 + size - 2 * rows, rows * 2), 0, "%s GPU int8 scales", what);
			ccfree(codes);
			// GEMM_FORWARD through the fused GEMV (1 - 3 rows) and the decode + quantized GEMM (9 rows): the inline and the
			// slot weight alike.
			static const int ms[] = { 1, 2, 3, 9 };
			int mi;
			for (mi = 0; mi < 4; mi++)
			{
				uint16_t* const a = (uint16_t*)ccmalloc(sizeof(uint16_t) * ms[mi] * rows);
				uint16_t* const b = (uint16_t*)ccmalloc(sizeof(uint16_t) * ms[mi] * rows);
				REQUIRE_EQ(ftq_inline_gemm(gi, 0, ms[mi], rows, cols, a), CCV_NNC_EXEC_SUCCESS, "%s GEMM M=%d runs inline", what, ms[mi]);
				REQUIRE_EQ(ftq_inline_gemm(gs, 0, ms[mi], rows, cols, b), CCV_NNC_EXEC_SUCCESS, "%s GEMM M=%d runs with the slot", what, ms[mi]);
				REQUIRE_EQ(memcmp(a, b, sizeof(uint16_t) * ms[mi] * rows), 0, "%s GEMM M=%d equals the slot weight", what, ms[mi]);
				ccfree(b);
				ccfree(a);
			}
			checked++;
			ccfree(q8);
			ccv_nnc_tensor_free(gi);
			ccv_nnc_tensor_free(hi);
			ccv_nnc_tensor_free(gs);
			ccv_nnc_tensor_free(hs);
			ccv_nnc_tensor_free(blob);
		}
	REQUIRE_EQ(checked, 6, "every weight checked");
}

TEST_CASE("mps ftq and ftq_vr reject 20- and 22-bit state windows without asserting, with or without an inline codebook")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	ftq_inline_table_t tables[5];
	ftq_inline_tables(tables);
	enum { rows = 48, cols = 256 };
	static const int vr_rates[3] = { 16, 32, 24 };
	int vr, w, in, rejected = 0;
	for (vr = 0; vr < 2; vr++)
		for (w = 1; w <= 3; w++)
			for (in = 0; in < 2; in++)
			{
				const int codec = ftq_window_format(vr ? ftq_vr_format(24) : ftq_format(24), w);
				ccv_nnc_tensor_t* const blob = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), codec), 0);
				const size_t size = ccv_nnc_tensor_data_size_without_padding(blob->info);
				if (vr)
					ftq_vr_fill(blob->data.u8, size, codec, rows, cols, vr_rates, 0x18e0u + w);
				else
					ftq_fill(blob->data.u8, size, codec, rows, cols, 0x18e0u + w);
				ccv_nnc_tensor_t* const h = in ? ftq_inline_tensor_new(CCV_TENSOR_CPU_MEMORY, rows, cols, codec, tables[1].slot, blob->data.u8, size) : blob;
				const int format = h->info.reserved;
				ccv_nnc_tensor_t* const g = ftq_inline_to_gpu(h);
				const int resolved = ccv_nnc_mps_8i_rowwise_x_resolve_inline(g->data.u8, 0, format);
				ccv_nnc_tensor_t view;
				const ccv_nnc_tensor_t* const v = ccv_nnc_mps_8i_rowwise_x_inline_view(g, &view);
				// The CPU decodes every window.
				uint16_t* const cpu = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
				REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(h->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, ccv_nnc_tensor_data_size_without_padding(h->info), cols, format, cpu, (size_t)rows * cols), 0, "%s L%d inline %d: the CPU decodes", vr ? "FTQ_VR" : "FTQ", 16 + 2 * w, in);
				ccfree(cpu);
				int mi;
				static const int ms[] = { 1, 3, 9 };
				for (mi = 0; mi < 3; mi++)
				{
					const int status = ftq_inline_gemm(g, 0, ms[mi], rows, cols, 0);
					if (w == 1)
					{
						REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "%s L18 inline %d: GEMM M=%d runs", vr ? "FTQ_VR" : "FTQ", in, ms[mi]);
					} else {
						REQUIRE(status != CCV_NNC_EXEC_SUCCESS, "%s L%d inline %d: GEMM M=%d is rejected", vr ? "FTQ_VR" : "FTQ", 16 + 2 * w, in, ms[mi]);
						rejected++;
					}
				}
				if (w == 1)
				{
					REQUIRE(resolved >= 0 && ccv_nnc_8i_rowwise_x_ftq_window(resolved) == 1 && v != 0, "%s L18 inline %d: the resolver and the view take it", vr ? "FTQ_VR" : "FTQ", in);
				} else {
					REQUIRE(resolved == -1 && v == 0, "%s L%d inline %d: the resolver and the view reject it", vr ? "FTQ_VR" : "FTQ", 16 + 2 * w, in);
				}
				ccv_nnc_tensor_free(g);
				if (in)
					ccv_nnc_tensor_free(h);
				ccv_nnc_tensor_free(blob);
			}
	REQUIRE_EQ(rejected, 24, "every wider window is rejected");
	// Only FTQ and FTQ-VR have a window: TMCQ or Q4_K naming one is no weight (no tensor is made with it, so the window is
	// set on one made without), and the commands reject it.
	static const int others[2] = { CCV_NNC_QX_8I_ROWWISE_TMCQ_N24, CCV_NNC_QX_8I_ROWWISE_Q4_K };
	int o;
	for (o = 0; o < 2; o++)
	{
		const int format = ftq_window_format(others[o], 1);
		REQUIRE_EQ(ccv_nnc_8i_rowwise_x_codebook_is_valid(format), 0, "codec %d with a window is not valid", others[o]);
		ccv_nnc_tensor_param_t params = ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols);
		params.datatype = ((CCV_16F >> 12) & 0xff) | CCV_QX | CCV_NNC_QX_8I_ROWWISE_X;
		params.reserved = others[o];
		ccv_nnc_tensor_t* const g = ccv_nnc_tensor_new(0, params, 0);
		g->info.reserved = format;
		ccv_nnc_tensor_t view;
		REQUIRE(ccv_nnc_mps_8i_rowwise_x_inline_view(g, &view) == 0, "codec %d with a window: the view rejects it", others[o]);
		REQUIRE_EQ(ccv_nnc_mps_8i_rowwise_x_resolve_inline(g->data.u8, 0, format), -1, "codec %d with a window: the resolver rejects it", others[o]);
		static const int ms[] = { 1, 9 };
		int mi;
		for (mi = 0; mi < 2; mi++)
			REQUIRE(ftq_inline_gemm(g, 0, ms[mi], rows, cols, 0) != CCV_NNC_EXEC_SUCCESS, "codec %d with a window: GEMM M=%d is rejected", others[o], ms[mi]);
		g->info.reserved = others[o];
		ccv_nnc_tensor_free(g);
	}
}

// COSET64 (CCV_NNC_CODEBOOK_FOLD | CCV_NNC_CODEBOOK_COSET64) at every even rate n72 - n88 against the independent
// reference: CPU decode, GPU int8 codes, the fused GEMV (one-hot, bit for bit), the GEMM equal to the GEMM on resident
// 8I_ROWWISE of the reference codes; COSET64 needs FOLD, decodes otherwise than the fold, and Metal rejects it with a
// state window.
TEST_CASE("ftq with a coset64 folded table is exact at every even rate n72 - n88 with the 16- and 18-bit windows, and metal rejects a 20-bit window")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_MPS));
	int8_t* const base = ftq_fold_base_new(0x0c64u);
	const int fold_slot = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD);
	const int slot = ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_FOLD | CCV_NNC_CODEBOOK_COSET64);
	REQUIRE(slot >= 1 && fold_slot >= 1 && slot != fold_slot, "the same base registers folded and coset64 as two slots");
	REQUIRE_EQ(ccv_nnc_codebook_flags(slot), CCV_NNC_CODEBOOK_FOLD | CCV_NNC_CODEBOOK_COSET64, "coset64 slot flags");
	REQUIRE_EQ(ccv_nnc_codebook_register_with_flags(base, 512, CCV_NNC_CODEBOOK_COSET64), -1, "coset64 without the fold");
	static const int rates[] = { 72, 74, 76, 78, 80, 82, 84, 86, 88 };
	const int rate_count = (int)(sizeof(rates) / sizeof(rates[0]));
	int i;
	// The same code decodes otherwise with coset64 than with the fold, and the clamp is taken.
	{
		const int rows = 48, cols = 512;
		const int format = ftq_format(72) | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT);
		const ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule = ccv_nnc_8i_rowwise_x_ftq_schedule(format, rows, cols);
		ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
		ftq_fill(hq->data.u8, ccv_nnc_tensor_data_size_without_padding(hq->info), format, rows, cols, 0x6401u);
		int8_t* const a = (int8_t*)ccmalloc((size_t)rows * cols);
		int8_t* const b = (int8_t*)ccmalloc((size_t)rows * cols);
		ftq_ref_decode_fold(hq->data.u8, rows, cols, schedule.tile_bits, base, a);
		ftq_ref_coset64 = 1;
		ftq_ref_decode_fold(hq->data.u8, rows, cols, schedule.tile_bits, base, b);
		ftq_ref_coset64 = 0;
		int differ = 0, at_limit = 0;
		for (i = 0; i < rows * cols; i++)
			differ += a[i] != b[i], at_limit += b[i] == 127 || b[i] == -127;
		REQUIRE(differ > rows * cols / 2, "coset64 and the fold differ on %d of %d codes", differ, rows * cols);
		REQUIRE(at_limit > 0, "some coset64 codes are clamped");
		ccfree(b);
		ccfree(a);
		ccv_nnc_tensor_free(hq);
	}
	ftq_ref_coset64 = 1;
	for (i = 0; i < rate_count; i++)
		REQUIRE_EQ(ftq_fold_rate_checks(slot, base, 48, 512, rates[i], 1, 0x6400u + rates[i]), 0, "coset64 48x512 n%d", rates[i]);
	for (i = 0; i < rate_count; i++)
		REQUIRE_EQ(ftq_fold_rate_checks(slot, base, 1152, 2304, rates[i], 0, 0x6500u + rates[i]), 0, "coset64 1152x2304 n%d", rates[i]);
	ftq_ref_coset64 = 0;
	// The 18-bit window at n80: GPU int8, GEMV and GEMM against the CPU decode, which differs from L16's and the fold's.
	{
		const int rows = 48, cols = 512;
		const int f16 = ftq_format(80) | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT);
		const int f18 = f16 | (1 << CCV_NNC_QX_8I_ROWWISE_FTQ_WINDOW_SHIFT);
		const int f18_fold = ftq_format(80) | (1 << CCV_NNC_QX_8I_ROWWISE_FTQ_WINDOW_SHIFT) | (fold_slot << CCV_NNC_CODEBOOK_SLOT_SHIFT);
		ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), f18), 0);
		const size_t size = ccv_nnc_tensor_data_size_without_padding(hq->info);
		ftq_fill(hq->data.u8, size, f18, rows, cols, 0x6403u);
		uint16_t* o[3];
		const int fs[3] = { f18, f16, f18_fold };
		int j;
		for (j = 0; j < 3; j++)
		{
			o[j] = (uint16_t*)ccmalloc(sizeof(uint16_t) * rows * cols);
			REQUIRE_EQ(ccv_nnc_dequantize_8i_rowwise_x(hq->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, size, cols, fs[j], o[j], (size_t)rows * cols), 0, "CPU decode %d", j);
		}
		REQUIRE(memcmp(o[0], o[1], sizeof(uint16_t) * rows * cols) != 0, "coset64 L18 and L16 differ");
		REQUIRE(memcmp(o[0], o[2], sizeof(uint16_t) * rows * cols) != 0, "coset64 L18 and fold L18 differ");
		for (j = 0; j < 3; j++)
			ccfree(o[j]);
		ccv_nnc_tensor_free(hq);
		ftq_rate_checks_window = 1;
		for (i = 0; i < rate_count; i++)
			REQUIRE_EQ(ftq_fold_rate_checks(slot, base, 48, 512, rates[i], 1, 0x6480u + rates[i]), 0, "coset64 L18 48x512 n%d", rates[i]);
		REQUIRE_EQ(ftq_fold_rate_checks(slot, base, 1152, 2304, 80, 0, 0x6481u), 0, "coset64 L18 1152x2304 n80");
		ftq_rate_checks_window = 0;
	}
	// A 20-bit state window (w = 2) with coset64: GEMV and GEMM are rejected on Metal, without asserting.
	{
		const int rows = 48, cols = 512;
		const int format = ftq_format(72) | (2 << CCV_NNC_QX_8I_ROWWISE_FTQ_WINDOW_SHIFT) | (slot << CCV_NNC_CODEBOOK_SLOT_SHIFT);
		ccv_nnc_tensor_t* const hq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_CPU_MEMORY, rows, cols), format), 0);
		ftq_fill(hq->data.u8, ccv_nnc_tensor_data_size_without_padding(hq->info), format, rows, cols, 0x6402u);
		ccv_nnc_tensor_t* const gq = ccv_nnc_tensor_new(0, ccv_nnc_tensor_8i_rowwise_x(ftq_params(CCV_TENSOR_GPU_MEMORY, rows, cols), format), 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hq), TENSOR_LIST(gq), 0);
		static const int ms[] = { 1, 64 };
		int mi;
		for (mi = 0; mi < 2; mi++)
		{
			ccv_nnc_tensor_t* const ga = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, ms[mi], cols), 0);
			ccv_nnc_tensor_t* const gb = ccv_nnc_tensor_new(0, ftq_params(CCV_TENSOR_GPU_MEMORY, ms[mi], rows), 0);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(ga, gq), TENSOR_LIST(gb), 0), CCV_NNC_EXEC_INVALID, "coset64 with a 20-bit window, M=%d, is rejected", ms[mi]);
			ccv_nnc_tensor_free(gb);
			ccv_nnc_tensor_free(ga);
		}
		ccv_nnc_tensor_free(gq);
		ccv_nnc_tensor_free(hq);
	}
	ccfree(base);
}

#endif

#include "case_main.h"
