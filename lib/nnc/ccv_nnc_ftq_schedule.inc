/* FTQ tile schedule (see CCV_NNC_QX_8I_ROWWISE_FTQ_N16), shared by the C codec (ccv_nnc_easy.h) and the Metal
 * descriptors (C++). A row_count x row_length tensor (row_count % 16 == 0, row_length % 16 == 0) has
 * tiles = (row_count / 16) (row_length / 16) tiles of 16 x 16 weights. At rate n every tile has exactly 16 n bits,
 * the code fills tiles * 2 n bytes from byte 0 of the blob, and the FP16 scales start at align128(tiles * 2 n). With
 * n even every tile starts on a 32-bit word of the code, for any row_length % 16 == 0 (row_length % 256 is not
 * needed). */
#ifndef CCV_NNC_FTQ_SCHEDULE_INC
#define CCV_NNC_FTQ_SCHEDULE_INC

#include <stdint.h>

typedef struct {
	uint64_t tile_count;
	uint32_t tile_bits; // 16 n.
	uint64_t code_bits;
	uint64_t scale_offset;
} ccv_nnc_8i_rowwise_x_ftq_schedule_t;

/* The 16 x 16 tiles of a row_count x row_length TMCQ / FTQ tensor: (row_count / 16) tile rows of row_length / 16
 * tiles each. */
static inline uint64_t ccv_nnc_8i_rowwise_x_tile_count(const uint64_t row_count, const uint64_t row_length)
{
	return (row_count / 16) * (row_length / 16);
}

static inline ccv_nnc_8i_rowwise_x_ftq_schedule_t ccv_nnc_8i_rowwise_x_ftq_schedule_of_rate(const uint64_t n, const uint64_t row_count, const uint64_t row_length)
{
	const uint64_t tiles = ccv_nnc_8i_rowwise_x_tile_count(row_count, row_length);
	ccv_nnc_8i_rowwise_x_ftq_schedule_t schedule;
	schedule.tile_count = tiles;
	schedule.tile_bits = (uint32_t)(16 * n);
	schedule.code_bits = tiles * 16 * n;
	schedule.scale_offset = (tiles * 2 * n + 127) & ~(uint64_t)127;
	return schedule;
}

/* The level mask of a variable-rate FTQ blob (see CCV_NNC_QX_8I_ROWWISE_FTQ_VR_N16) from its tile row offsets off
 * (tile_rows + 1 little-endian uint32 at the start of the blob, tiles_per_row tiles a tile row): bit i is set when a
 * tile row has rate n_r = 2 (off[r + 1] - off[r]) / tiles_per_row = 8 + 2 i. 0 unless off[0] = 0, every delta is a
 * non-zero multiple of tiles_per_row, every n_r is 8 ... 88 and at most 6 rates occur. It does not check
 * off[tile_rows] against the budget. */
static inline uint64_t ccv_nnc_8i_rowwise_x_ftq_vr_level_mask(const uint8_t* const off, const uint64_t tile_rows, const uint64_t tiles_per_row)
{
	if (tile_rows == 0 || tiles_per_row == 0)
		return 0;
	uint64_t mask = 0;
	uint32_t previous = (uint32_t)off[0] | ((uint32_t)off[1] << 8) | ((uint32_t)off[2] << 16) | ((uint32_t)off[3] << 24);
	if (previous != 0)
		return 0;
	uint64_t r;
	for (r = 0; r < tile_rows; r++)
	{
		const uint8_t* const p = off + 4 * (r + 1);
		const uint32_t next = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
		if (next <= previous || (next - previous) % tiles_per_row != 0)
			return 0;
		const uint64_t nr = 2 * (uint64_t)(next - previous) / tiles_per_row;
		if (nr < 8 || nr > 88)
			return 0;
		mask |= (uint64_t)1 << ((nr - 8) / 2);
		previous = next;
	}
	return __builtin_popcountll(mask) <= 6 ? mask : 0;
}

#endif
