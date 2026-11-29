/* Pair codebooks for the trellis row-wise formats (TMCQ, FTQ).
 *
 * A codebook is P int8 pairs, interleaved like ccv_nnc_trellis_builtin_table, with P = 512, 1024 or 2048; pair k is
 * (table[2 k], table[2 k + 1]) and a trellis window w (15 bits for TMCQ, 16 for FTQ) selects
 * k = ((w * 0x83DCD12D) mod 2^32) >> (32 - log2 P).
 *
 * Codebooks live in a process-wide registry of slots. Slot 0 is the built-in table (512 pairs) and is always
 * present; registering a table returns a slot >= 1, and registering the same content again returns the same slot.
 * A tensor refers to its codebook through bits 16 - 23 of its reserved field (CCV_NNC_CODEBOOK_SLOT_SHIFT). A checkpoint
 * holds only slot 0 (the built-in table, also of files without a codebook) or an inline codebook (below); a slot
 * registered in this process is never stored.
 *
 * Serialized codebook: a 16-byte header, "CCVCBOOK", uint32 entries, uint32 crc32 (zlib crc32 of the 2 P bytes that
 * follow), then the 2 P int8 values, little-endian.
 *
 * Inline codebook (bits 24 - 25 of reserved, CCV_NNC_CODEBOOK_INLINE_SHIFT, with slot CCV_NNC_CODEBOOK_INLINE_SLOT):
 * the tensor data starts with a 128 + 2 P byte prefix, the serialized table, a uint32 flags word at 16 + 2 P (the
 * table's codebook flags, CCV_NNC_CODEBOOK_FOLD or 0; no other bit is set) and zeros, and the rest is the tensor
 * without it. No table is registered in the inline slot. Kernels still take a slot: a backend registers the inline
 * table with its flags (ccv_nnc_codebook_resolve_inline) and hands the kernel the data after it with the returned
 * reserved field. */
#ifndef GUARD_ccv_nnc_codebook_h
#define GUARD_ccv_nnc_codebook_h

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CCV_NNC_CODEBOOK_SLOT_SHIFT (16)
#define CCV_NNC_CODEBOOK_SLOT_MASK (0xff << CCV_NNC_CODEBOOK_SLOT_SHIFT)
#define CCV_NNC_CODEBOOK_MAX_SLOTS (256)
#define CCV_NNC_CODEBOOK_HEADER_SIZE (16)
#define CCV_NNC_CODEBOOK_MAGIC "CCVCBOOK" // 8 bytes, the start of a serialized codebook.
#define CCV_NNC_CODEBOOK_INLINE_SHIFT (24)
#define CCV_NNC_CODEBOOK_INLINE_MASK (0x3 << CCV_NNC_CODEBOOK_INLINE_SHIFT)
#define CCV_NNC_CODEBOOK_INLINE_SLOT (255) // Registered slots are 1 ... 254.

/* The codebook slot recorded in a tensor's reserved field. */
static inline int ccv_nnc_codebook_slot_of(const int reserved)
{
	return (reserved >> CCV_NNC_CODEBOOK_SLOT_SHIFT) & 0xff;
}

/* reserved with its codebook slot replaced by slot. */
static inline int ccv_nnc_codebook_with_slot(const int reserved, const int slot)
{
	return (reserved & ~CCV_NNC_CODEBOOK_SLOT_MASK) | ((slot & 0xff) << CCV_NNC_CODEBOOK_SLOT_SHIFT);
}

/* log2 of the entry count, 9 / 10 / 11, or -1 if entries is not 512 / 1024 / 2048. */
static inline int ccv_nnc_codebook_log2_entries(const int entries)
{
	return entries == 512 ? 9 : entries == 1024 ? 10 : entries == 2048 ? 11 : -1;
}

/* Codebook flags. CCV_NNC_CODEBOOK_FOLD: a quadrant-folded table (FTQ only): 512 non-negative base pairs standing for
 * 2048. With h = (state * 0x83DCD12D) mod 2^32 the pair is base pair (h >> 16) & 511, the first value negated when
 * bit 15 of h is set and the second when bit 31 is. The same content folded and not folded are different slots. */
#define CCV_NNC_CODEBOOK_FOLD (1)
/* CCV_NNC_CODEBOOK_COSET64: with CCV_NNC_CODEBOOK_FOLD only (flags 3, P = 512, the same
 * non-negative base pairs), each value of base pair a = (h >> 16) & 511 is first scaled, m0 = a0 + (a0 >> 3) when bit 29
 * of h is set, else a0 - (a0 >> 3) (m1 the same with bit 30), signed as the fold (bit 15 / bit 31), then offset by
 * 2 ((h >> 25) & 3) - 3 (first) and 2 ((h >> 27) & 3) - 3 (second) and clamped to [-127, 127]. */
#define CCV_NNC_CODEBOOK_COSET64 (2)
/* Whether flags are a valid codebook flags word: 0, CCV_NNC_CODEBOOK_FOLD, or FOLD | COSET64. */
static inline int ccv_nnc_codebook_flags_are_valid(const unsigned flags)
{
	return flags == 0 || flags == CCV_NNC_CODEBOOK_FOLD || flags == (CCV_NNC_CODEBOOK_FOLD | CCV_NNC_CODEBOOK_COSET64);
}
/* The pair count of the inline codebook named in reserved (512, 1024 or 2048), 0 if there is none. */
static inline int ccv_nnc_codebook_inline_entries(const int reserved)
{
	const int code = (reserved & CCV_NNC_CODEBOOK_INLINE_MASK) >> CCV_NNC_CODEBOOK_INLINE_SHIFT;
	return code ? 256 << code : 0;
}

/* zlib-compatible CRC-32 of size bytes. */
uint32_t ccv_nnc_codebook_crc32(const void* data, const size_t size);

/* Registers a table of entries pairs (2 * entries int8 values, copied). Returns its slot (>= 1, the same slot for the
 * same content), or -1 if entries is not 512 / 1024 / 2048, a value is -128, or the registry is full. */
int ccv_nnc_codebook_register(const int8_t* const pairs, const int entries);

/* As ccv_nnc_codebook_register, with flags (CCV_NNC_CODEBOOK_FOLD or 0). A folded table must have 512 pairs, all
 * values >= 0; returns -1 otherwise. Content and flags together identify a slot. */
int ccv_nnc_codebook_register_with_flags(const int8_t* const pairs, const int entries, const int flags);

/* The flags of slot (0 for slot 0), or -1 if the slot is not registered. */
int ccv_nnc_codebook_flags(const int slot);

/* The slot of slot's table registered as a folded table (registering it if needed), or -1 if slot is unknown, already
 * folded, slot 0, or its table cannot be folded (not 512 pairs or a negative value). */
int ccv_nnc_codebook_fold_slot(const int slot);

/* The pairs of slot (slot 0 is the built-in table), with the entry count in *entries and the crc32 of the 2 * entries bytes
 * in *crc32 (either may be NULL). NULL if the slot is not registered. The memory stays valid for the process. */
const int8_t* ccv_nnc_codebook_get(const int slot, int* const entries, uint32_t* const crc32);

/* Parses a serialized codebook of size bytes and registers it. Returns the slot, or -1 if the magic, entry count, size,
 * crc32 or values are invalid. */
int ccv_nnc_codebook_register_serialized(const void* const data, const size_t size);

/* Writes the serialized form of slot into data (CCV_NNC_CODEBOOK_HEADER_SIZE + 2 * entries bytes, size checked).
 * Returns the number of bytes written, or 0 if the slot is unknown or size is too small. */
size_t ccv_nnc_codebook_serialize(const int slot, void* const data, const size_t size);

/* Writes the inline codebook prefix of slot into data (128 + 2 * entries bytes, size checked): the serialized table,
 * the slot's flags word and zeros. Returns the number of bytes written, or 0 if the slot is unknown or size is too
 * small. */
size_t ccv_nnc_codebook_serialize_inline(const int slot, void* const data, const size_t size);

/* The reserved field of the data after the inline codebook of a TMCQ or FTQ tensor whose data starts at data (CPU
 * memory, at least 128 + 2 P bytes): the inline bits cleared and the slot of the table, registered with the prefix's
 * flags word, in bits 16 - 23. reserved unchanged if it has no inline codebook; -1 if the slot is not
 * CCV_NNC_CODEBOOK_INLINE_SLOT, or the magic, entry count (must be the P of reserved), crc32, flags (a bit other than
 * CCV_NNC_CODEBOOK_FOLD, or a folded table that is not 512 non-negative pairs), zero padding or values are invalid, or
 * the registry is full. Which codec may take a folded table is not checked here (ccv_nnc_8i_rowwise_x_resolve_inline).
 * A table registered before is found by its content without computing its crc32, so this is cheap to call per
 * command. */
int ccv_nnc_codebook_resolve_inline(const void* const data, const int reserved);

#ifdef __cplusplus
}
#endif

#endif
