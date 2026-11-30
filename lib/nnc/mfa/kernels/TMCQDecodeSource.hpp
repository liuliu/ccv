#ifndef MFA_TMCQ_DECODE_SOURCE_HPP_
#define MFA_TMCQ_DECODE_SOURCE_HPP_

#include <stdint.h>
#include <string>
#include "../ccv_nnc_mfa_error.hpp"

// The built-in pair codebook, ccv_nnc_trellis_builtin_table[1024] (512 pairs, interleaved int8), for TMCQ and
// FTQ table id 0. The Metal tables below are generated from it, so the .inc file stays the only copy.
#include "../../ccv_nnc_trellis_builtin_table.inc"
#include "../../ccv_nnc_ftq_schedule.inc"

// Metal helpers shared by every kernel that decodes CCV_NNC_QX_8I_ROWWISE_TMCQ_N* weights.
// Codec definition: see CCV_NNC_QX_8I_ROWWISE_TMCQ_N16 in ccv_nnc.h. A tile is 16 * n bits = n / 2
// little-endian 32-bit words (n is even), so every tile starts on a word boundary. Weight t's window
// is the 15-bit window ending at E_t = floor((t + 1) n / 16); weight 0's window wraps from the tile's
// end. TMCQ decodes weights in pairs: weights 2j and 2j + 1 both read the window of weight 2j + 1,
// cw, and take entry k = (cw * 0x83DCD12D) >> 23 of the 512-pair table as (q8[2j], q8[2j + 1]).
static const char* const ccv_nnc_mfa_tmcq_decode_helpers = R"(
// The 32 bits of the little-endian pair (lo, hi) starting at bit o (0 <= o < 32).
// (hi << 1) << (31 - o) is hi << (32 - o) without an undefined 32-bit shift when o == 0.
inline uint tmcq_funnel(uint lo, uint hi, uint o)
{
  return (lo >> o) | ((hi << 1) << (31u - o));
}

// Fills a threadgroup copy of the table, lane `index` of `count` threads. The caller adds the barrier.
inline void tmcq_load_table(threadgroup char2* table, uint index, uint count)
{
  for (uint i = index; i < 512u; i += count)
    table[i] = tmcq_table[i];
}

// int8 codes of row r (weights 16 r ... 16 r + 15) of a tile, as q[0 .. 3] = columns 0-3, ..., 12-15.
// `table` is tmcq_table (constant) or a threadgroup copy from tmcq_load_table.
// The row's windows start at bits first + k_j, k_j = floor((j + 1) n / 16) - floor(n / 16), with
// first = r n + floor(n / 16) - 15, and end by (r + 1) n: at most n + 14 <= 46 bits. Three words from
// the first window's word cover them; shifting that 96-bit value right by first % 32 leaves a 64-bit
// (a, b) where window j is bits [k_j, k_j + 15) with k_j <= 30 known at compile time. Only row 0
// starts before the tile (its first window is the tail-biting one); its word index wraps to the tile's
// end. No other window crosses the tile's end, so the wrapped third word is never used. Only the 8 odd
// windows (j = 2 i + 1) are read.
template <typename Table>
inline void tmcq_decode_row16(device const uint* tile, uint n, uint r, thread int4* q, Table table)
{
  const int words = int(n >> 1);
  const int first = int(r * n + (n >> 4)) - 15;
  const int w = first >> 5; // -1 only for row 0
  const uint s0 = uint(first) & 31u;
  const int i0 = w < 0 ? w + words : w;
  const int i1 = w + 1 >= words ? w + 1 - words : w + 1;
  const int i2 = w + 2 >= words ? w + 2 - words : w + 2;
  const uint w0 = tile[i0];
  const uint w1 = tile[i1];
  const uint w2 = tile[i2];
  const uint a = tmcq_funnel(w0, w1, s0);
  const uint b = tmcq_funnel(w1, w2, s0);
  int c[16];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i)
  {
    const uint k = (((2u * i + 2u) * n) >> 4) - (n >> 4);
    const uint window = k + 15u <= 32u ? (a >> k) : ((a >> k) | (b << (32u - k)));
    const char2 v = table[((window & 0x7fffu) * 0x83DCD12Du) >> 23];
    c[2u * i] = v.x;
    c[2u * i + 1u] = v.y;
  }
  q[0] = int4(c[0], c[1], c[2], c[3]);
  q[1] = int4(c[4], c[5], c[6], c[7]);
  q[2] = int4(c[8], c[9], c[10], c[11]);
  q[3] = int4(c[12], c[13], c[14], c[15]);
}
)";

// Helpers used only by the TMCQ GEMV kernels (dense Int8GemvKernel and SegmentedInt8GemvKernel).
// They take the three tile words a row needs and return the row's 16 weights as float4s, reading a
// half2 threadgroup copy of the pair table: every entry is one 32-bit bank word, and the weights need
// no int-to-float converts before the float dot products.
static const char* const ccv_nnc_mfa_tmcq_w1_helpers = R"(
// Word indices (within the n / 2-word tile) and bit offset of the first window of row r; see
// tmcq_decode_row16 for the layout. Only row 0 wraps, and only its first word.
struct tmcq_w1_row_words
{
  uint i0, i1, i2, s0;
};

inline tmcq_w1_row_words tmcq_w1_row_layout(uint n, uint r)
{
  const int words = int(n >> 1);
  const int first = int(r * n + (n >> 4)) - 15;
  const int w = first >> 5;
  tmcq_w1_row_words l;
  l.s0 = uint(first) & 31u;
  l.i0 = uint(w < 0 ? w + words : w);
  l.i1 = uint(w + 1 >= words ? w + 1 - words : w + 1);
  l.i2 = uint(w + 2 >= words ? w + 2 - words : w + 2);
  return l;
}

// Fills a half2 threadgroup copy of tmcq_table (int8 values are exact in half), lane `index` of
// `count` threads. The caller adds the barrier.
inline void tmcq_w1_load_table(threadgroup half2* table, uint index, uint count)
{
  for (uint i = index; i < 512u; i += count)
    table[i] = half2(float2(tmcq_table[i]));
}

// The 16 weights of a tile row from its three words w0, w1, w2 (tile words i0, i1, i2 of
// tmcq_w1_row_layout) and offset s0, as q[0 .. 3] = columns 0-3, ..., 12-15; same windows and
// codebook entries as tmcq_decode_row16.
inline void tmcq_w1_decode_words(uint w0, uint w1, uint w2, uint s0, uint n, thread float4* q, threadgroup const half2* table)
{
  const uint a = tmcq_funnel(w0, w1, s0);
  const uint b = tmcq_funnel(w1, w2, s0);
  float2 c[8];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i)
  {
    const uint k = (((2u * i + 2u) * n) >> 4) - (n >> 4);
    const uint window = k + 15u <= 32u ? (a >> k) : ((a >> k) | (b << (32u - k)));
    c[i] = float2(table[((window & 0x7fffu) * 0x83DCD12Du) >> 23]);
  }
  q[0] = float4(c[0], c[1]);
  q[1] = float4(c[2], c[3]);
  q[2] = float4(c[4], c[5]);
  q[3] = float4(c[6], c[7]);
}
)";

// MSL for the TMCQ GEMV main loop. In scope it needs M, STREAMS, stream, tc_end, tiles, layout and
// float sum[M]. Each lane walks tile columns tc = stream, stream + STREAMS, ... below tc_end, `unroll`
// tiles per iteration: all of their words are read before any is decoded, and each adds into its own
// accumulators acc<u>[M]; a one-tile loop takes the remainder, and the accumulators end in sum[M].
// `accumulate` is the per-tile statement, with '@' standing for the unroll index u: it reads tile
// column tc@ and weights q@[0 .. 3] and adds into acc@. `n` names the rate in MSL.
static inline std::string tmcq_w1_loop_source(const uint32_t unroll, const std::string& table, const std::string& accumulate, const std::string& n)
{
  auto at = [](const std::string& text, const uint32_t u) {
    std::string out;
    for (const char c : text)
      out += c == '@' ? std::to_string(u) : std::string(1, c);
    return out;
  };
  auto body = [&](const uint32_t count) {
    std::string b;
    for (uint32_t u = 0; u < count; u++) {
      const std::string i = std::to_string(u);
      b += "    const uint tc" + i + " = tc + " + i + "u * STREAMS;\n";
      b += "    device const uint* tile" + i + " = tiles + (ulong)tc" + i + " * (" + n + " / 2u);\n";
      b += "    const uint w0_" + i + " = tile" + i + "[layout.i0];\n";
      b += "    const uint w1_" + i + " = tile" + i + "[layout.i1];\n";
      b += "    const uint w2_" + i + " = tile" + i + "[layout.i2];\n";
    }
    for (uint32_t u = 0; u < count; u++) {
      const std::string i = std::to_string(u);
      b += "    float4 q" + i + "[4];\n";
      b += "    tmcq_w1_decode_words(w0_" + i + ", w1_" + i + ", w2_" + i + ", layout.s0, " + n + ", q" + i + ", " + table + ");\n";
      b += at(accumulate, u);
    }
    return b;
  };
  std::string s;
  for (uint32_t u = 0; u < unroll; u++)
    s += "  float acc" + std::to_string(u) + "[M];\n  for (uint m = 0; m < M; m++)\n    acc" + std::to_string(u) + "[m] = 0;\n";
  s += "  uint tc = stream;\n";
  s += "  for (; tc + " + std::to_string(unroll - 1) + "u * STREAMS < tc_end; tc += " + std::to_string(unroll) + "u * STREAMS) {\n" + body(unroll) + "  }\n";
  if (unroll > 1)
    s += "  for (; tc < tc_end; tc += STREAMS) {\n" + body(1) + "  }\n";
  s += "  for (uint m = 0; m < M; m++)\n    sum[m] = acc0[m]";
  for (uint32_t u = 1; u < unroll; u++)
    s += " + acc" + std::to_string(u) + "[m]";
  s += ";\n";
  return s;
}

// MSL for `constant char2 tmcq_table[512]` holding `table` followed by the helpers.
static inline std::string ccv_nnc_mfa_tmcq_decode_source_of(const int8_t* const table)
{
  std::string s = "constant char2 tmcq_table[512] = {\n";
  for (int i = 0; i < 512; i++)
  {
    s += "char2(" + std::to_string(table[2 * i]) + ", " + std::to_string(table[2 * i + 1]) + ")";
    s += (i % 8 == 7) ? ",\n" : ", ";
  }
  s += "};\n";
  s += ccv_nnc_mfa_tmcq_decode_helpers;
  return s;
}

// tmcq_table is the built-in table: TMCQ and FTQ with table id 0.
static inline const char* ccv_nnc_mfa_tmcq_decode_source()
{
  static const std::string source = ccv_nnc_mfa_tmcq_decode_source_of(ccv_nnc_trellis_builtin_table);
  return source.c_str();
}

// Register-fragment helpers for the segmented scaled GEMM prefill kernel only (tmcq_w3_*). They
// decode exactly like tmcq_decode_row16 but return a row's 16 codes packed as int8 bytes, columns
// 4c ... 4c + 3 in word c (little-endian), which is the layout the register fragments take.
static const char* const tmcq_w3_decode_helpers = R"(
// tmcq_decode_row16's windows, with each table entry read as one ushort (q8[2j] in the low byte).
template <typename Table>
inline uint4 tmcq_w3_decode_row16_words(device const uint* tile, uint n, uint r, Table table)
{
  const int words = int(n >> 1);
  const int first = int(r * n + (n >> 4)) - 15;
  const int w = first >> 5; // -1 only for row 0
  const uint s0 = uint(first) & 31u;
  const int i0 = w < 0 ? w + words : w;
  const int i1 = w + 1 >= words ? w + 1 - words : w + 1;
  const int i2 = w + 2 >= words ? w + 2 - words : w + 2;
  const uint w0 = tile[i0];
  const uint w1 = tile[i1];
  const uint w2 = tile[i2];
  const uint a = tmcq_funnel(w0, w1, s0);
  const uint b = tmcq_funnel(w1, w2, s0);
  uint t[8];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i)
  {
    const uint k = (((2u * i + 2u) * n) >> 4) - (n >> 4);
    const uint window = k + 15u <= 32u ? (a >> k) : ((a >> k) | (b << (32u - k)));
    t[i] = table[((window & 0x7fffu) * 0x83DCD12Du) >> 23];
  }
  return uint4(t[0] | (t[1] << 16), t[2] | (t[3] << 16), t[4] | (t[5] << 16), t[6] | (t[7] << 16));
}
)";

// MSL for `constant ushort tmcq_w3_table[512]` (entry i is ccv_nnc_trellis_builtin_table[2 i] in the low byte
// and [2 i + 1] in the high byte) followed by the tmcq_w3_* helpers. Append after
// ccv_nnc_mfa_tmcq_decode_source(), which defines tmcq_funnel.
static inline const char* tmcq_w3_decode_source()
{
  static const std::string source = [] {
    std::string s = "constant ushort tmcq_w3_table[512] = {\n";
    for (int i = 0; i < 512; i++)
    {
      const unsigned value = (unsigned)(uint8_t)ccv_nnc_trellis_builtin_table[2 * i] | ((unsigned)(uint8_t)ccv_nnc_trellis_builtin_table[2 * i + 1] << 8);
      s += std::to_string(value) + "u";
      s += (i % 16 == 15) ? ",\n" : ", ";
    }
    s += "};\n";
    s += tmcq_w3_decode_helpers;
    return s;
  }();
  return source.c_str();
}

// FTQ register-fragment helpers for the segmented scaled GEMM prefill kernel only (ftq_w3_*, CCV_NNC_QX_8I_ROWWISE_FTQ_N16):
// a tile row's 16 int8 codes packed like tmcq_w3_decode_row16_words, with the windows, pairs and fold of
// ftq_store_segment (Dequantize8iRowwiseXKernel), so the codes are the selected-expert decode's bit for bit. The table
// is a threadgroup ushort copy of the pairs (q8[2 j] in the low byte); log2Entries / fold as ccv_nnc_mfa_ftq_w1_source.
// A folded table's kernel then reads the codebook buffer's pair table instead (ftq_fold_rewrite_w3).
// Append after ccv_nnc_mfa_tmcq_decode_source(), which defines tmcq_funnel.
// ftq_w3_decode_row16_words holds up to N = 90, so for every open rate (n16 - n88): the last window ends at
// N - floor(N / 8) + 16 <= 95 bits past the row's start (three funnels, f[0 .. 2]), from sh <= 31 that is four words, and
// every window from offset 64 has (offset & 31) <= 16, so none reads past f[2].
// window: the FTQ state window w (ftq_window); w = 0 is the source above as it is, w = 1 (L = 18) its rewrite by
// ftq_window_rewrite_w3: the windows start 2 bits earlier (bit r N + floor(N / 8) - 18, same offsets), a window at
// offset k takes one funnel when (k & 31) + 18 <= 32, else (from N = 26) one 64-bit shift of its two funnels, the fourth
// word is read only by a row whose windows end past bit 96 (sh + N - floor(N / 8) + 18 > 96, none at n54, n56 and n64),
// and the 18-bit state s is premixed to s + (s >> 16) before the pair (CCV_NNC_QX_8I_ROWWISE_FTQ_WINDOW_SHIFT). The last
// window ends at N - floor(N / 8) + 18 <= 95 bits too, and every window from offset 64 has (offset & 31) <= 13.
// On M5 Ultra (Inkling Mini routed shapes, E128 top-8, 128 and 512 tokens) the two-funnel form with the premix took
// 10 - 16% longer than the L16 prefill at n34 - n40 and n44 - n50, and the fourth word 16 - 20% at n54; the 64-bit shift
// and the per-row fourth word take the L18 prefill to within 1 - 5% of L16 from n26 on (most rates from n56 up are faster
// than L16's). The shift was slower at n18 - n24 (by 4 - 16%), so those keep the two funnels.
static inline void ftq_window_rewrite_w3(std::string& shader);
static inline std::string ccv_nnc_mfa_ftq_w3_source(const uint32_t log2Entries, const bool fold, const uint32_t window = 0)
{
  std::string shader = "constant uint ftq_w3_index_shift = " + std::to_string(32 - log2Entries) + "u;\n";
  shader += "#define FTQ_W3_ENTRIES " + std::to_string(1u << log2Entries) + "u\n";
  shader += std::string("#define FTQ_W3_FOLD ") + (fold ? "1" : "0") + "\n";
  shader += R"(
// The 32 bits of the little-endian pair (lo, hi) from bit o (0 <= o < 32) as one 64-bit shift. A row's bit offset mod
// 32 varies with the row unless 32 divides n. With such a varying offset above rate 32 this form took less time than
// tmcq_funnel's two 32-bit shifts on M5 Ultra (the fused GEMM, n34 - n56: 2 - 16%), but more at n24 (4%) and, with the
// constant offset, at n64 (1 - 3%), so ftq_w3_decode_row16_words picks it by that rule.
inline uint ftq_w3_funnel(uint lo, uint hi, uint o)
{
  return uint(as_type<ulong>(uint2(lo, hi)) >> o);
}

// The packed pair of a 16-bit state. FTQ_W3_FOLD: base pair (h >> 16) & 511, each int8 negated by bit 15 / 31 of h,
// the expression of the selected-expert decode's ftq_fold_lookup.
inline uint ftq_w3_pair(threadgroup const ushort* table, uint state)
{
#if FTQ_W3_FOLD
  const uint h = state * 0x83DCD12Du;
  const char2 v = as_type<char2>(table[(h >> 16) & 511u]);
  return as_type<ushort>(char2((h & 0x8000u) ? -v.x : v.x, (h & 0x80000000u) ? -v.y : v.y));
#else
  return table[(state * 0x83DCD12Du) >> ftq_w3_index_shift];
#endif
}

// Row r of a rate N tile whose n / 2 words start at `tile`: its windows start at bit r N + floor(N / 8) - 16, row 0's
// before the tile, wrapping to its end, and the words from there are taken mod N / 2, as ftq_store_segment reads them.
// Window i is at offset floor((i + 1) N / 8) - floor(N / 8) of the funnelled bits, so the windows span
// N - floor(N / 8) + 16 bits: from bit offset sh <= 31 that is within three words up to N = 56 (ftq_store_segment reads a
// fourth from N = 50, whose bits no window uses there) and four words from N = 58.
template <uint N>
inline uint4 ftq_w3_decode_row16_words(device const uint* tile, uint r, threadgroup const ushort* table)
{
  constexpr uint W = N / 2u;
  const uint lane_bit = (r == 0u ? 16u * N : r * N) + (N >> 3) - 16u;
  const uint o0 = lane_bit >> 5;
  const uint o1 = o0 + 1u == W ? 0u : o0 + 1u;
  const uint o2 = o1 + 1u == W ? 0u : o1 + 1u;
  const uint sh = lane_bit & 31u;
  const uint w0 = tile[o0], w1 = tile[o1], w2 = tile[o2];
  constexpr bool wide_funnel = N > 32u && (N % 32u) != 0u;
  uint f[3];
  f[0] = wide_funnel ? ftq_w3_funnel(w0, w1, sh) : tmcq_funnel(w0, w1, sh);
  f[1] = wide_funnel ? ftq_w3_funnel(w1, w2, sh) : tmcq_funnel(w1, w2, sh);
  if (N > 48u) {
    // Bits of f[2] past the windows' end are never read, so up to N = 56 the fourth word may as well be 0.
    const uint w3 = 31u + N - (N >> 3) + 16u > 96u ? tile[o2 + 1u == W ? 0u : o2 + 1u] : 0u;
    f[2] = wide_funnel ? ftq_w3_funnel(w2, w3, sh) : tmcq_funnel(w2, w3, sh);
  } else
    f[2] = 0;
  uint t[8];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i)
  {
    const uint k = (((i + 1u) * N) >> 3) - (N >> 3);
    const uint sub = k & 31u;
    const uint state = (sub <= 16u ? (f[k >> 5] >> sub) : ((f[k >> 5] >> sub) | (f[(k >> 5) + 1u] << (32u - sub)))) & 0xffffu;
    t[i] = ftq_w3_pair(table, state);
  }
  return uint4(t[0] | (t[1] << 16), t[2] | (t[3] << 16), t[4] | (t[5] << 16), t[6] | (t[7] << 16));
}
)";
  CCV_NNC_MFA_PRECONDITION(window <= 1);
  if (window)
    ftq_window_rewrite_w3(shader);
  return shader;
}

// Helpers for the segmented SwiGLU decode. They read a half2 copy of the pair table: every int8 code
// is exact in half, and a half feeds a float FMA without the sign extension and int -> float
// conversion that a char2 entry needs. The decoded codes are the same as tmcq_decode_row16's.
static const char* const ccv_nnc_mfa_tmcq_w2_helpers = R"(
// Fills a threadgroup copy of tmcq_w2_table, lane `index` of `count` threads. The caller adds the
// barrier.
inline void tmcq_w2_load_table(threadgroup half2* table, uint index, uint count)
{
  for (uint i = index; i < 512u; i += count)
    table[i] = tmcq_w2_table[i];
}

// Codes of rows r0 .. r0 + R - 1 of an n = N tile: q[4 * rr .. 4 * rr + 3] are row r0 + rr's columns
// 0-3, ..., 12-15, with the same windows and table entries as tmcq_decode_row16, from a half2 table
// (tmcq_w2_table or a tmcq_w2_load_table copy). The R rows are one run of consecutive tile words
// (mod N / 2), loaded once for all of them: for N = 22 two rows take the same three words as one.
// N and R are template parameters so that the word and funnel arrays have fixed sizes and stay in
// registers.
template <uint N, uint R, typename Table>
inline void tmcq_w2_decode_rows(device const uint* tile, uint r0, thread half4* q, Table table)
{
  constexpr int words = int(N >> 1);
  // Bits from the first window of row r0 to the end of row r0 + R - 1, in 32-bit funnels.
  constexpr uint funnels = (R * N - (N >> 4) + 15u + 31u) >> 5;
  const int first = int(r0 * N + (N >> 4)) - 15;
  const int w = first >> 5; // -1 only for row 0
  const uint s0 = uint(first) & 31u;
  uint x[funnels + 1];
  #pragma clang loop unroll(full)
  for (uint m = 0; m <= funnels; ++m)
  {
    const int i = w + int(m);
    x[m] = tile[i < 0 ? i + words : (i >= words ? i - words : i)];
  }
  // One spare funnel so that the not taken arm of the window select below stays in bounds.
  uint f[funnels + 1];
  #pragma clang loop unroll(full)
  for (uint m = 0; m < funnels; ++m)
    f[m] = tmcq_funnel(x[m], x[m + 1], s0);
  f[funnels] = 0;
  #pragma clang loop unroll(full)
  for (uint rr = 0; rr < R; ++rr)
  {
    half2 c[8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
    {
      const uint k = rr * N + (((2u * i + 2u) * N) >> 4) - (N >> 4);
      const uint fi = k >> 5;
      const uint sub = k & 31u;
      const uint window = sub + 15u <= 32u ? (f[fi] >> sub) : ((f[fi] >> sub) | (f[fi + 1] << (32u - sub)));
      c[i] = table[((window & 0x7fffu) * 0x83DCD12Du) >> 23];
    }
    q[4 * rr + 0] = half4(c[0], c[1]);
    q[4 * rr + 1] = half4(c[2], c[3]);
    q[4 * rr + 2] = half4(c[4], c[5]);
    q[4 * rr + 3] = half4(c[6], c[7]);
  }
}
)";

// MSL for `constant half2 tmcq_w2_table[512]`, generated from ccv_nnc_trellis_builtin_table, followed by the
// W2 helpers. Goes after ccv_nnc_mfa_tmcq_decode_source(), whose tmcq_funnel the helpers use.
static inline const char* ccv_nnc_mfa_tmcq_w2_source()
{
  static const std::string source = [] {
    std::string s = "constant half2 tmcq_w2_table[512] = {\n";
    for (int i = 0; i < 512; i++)
    {
      s += "half2(" + std::to_string(ccv_nnc_trellis_builtin_table[2 * i]) + ", " + std::to_string(ccv_nnc_trellis_builtin_table[2 * i + 1]) + ")";
      s += (i % 8 == 7) ? ",\n" : ", ";
    }
    s += "};\n";
    s += ccv_nnc_mfa_tmcq_w2_helpers;
    return s;
  }();
  return source.c_str();
}

// FTQ GEMV helpers (CCV_NNC_QX_8I_ROWWISE_FTQ_N16), shared by the dense Int8GemvKernel and SegmentedInt8GemvKernel: the
// pair lookup from a half2 threadgroup copy of the table and the 8 windows of one lane. log2Entries / fold: the pair
// table (9 for the built-in one); fold is a quadrant-folded external table (CCV_NNC_MFA_CODEBOOK_FOLD, log2Entries 9).
// Append after ccv_nnc_mfa_tmcq_decode_source(), whose tmcq_funnel the rate loop uses.
// ftq_decode_lane holds up to N = 90, so for every open rate (n16 - n88): window offsets up to 48 read lo, the others
// hi >> (offset - 32) with offset - 32 + 16 <= 64, and the four words of the rate loops (n > 48) cover the last window's
// end, N - floor(N / 8) + 16 <= 95 bits from sh <= 31.
// window: the FTQ state window w (ftq_window); w = 0 is the source above as it is, w = 1 (L = 18) its rewrite by
// ftq_window_rewrite_w1: offsets k with k + 18 <= 64 (k <= 46) read lo, the others hi >> (k - 32), with
// k - 32 + 18 <= 64 up to the last offset N - floor(N / 8) = 77 of n88; the 18-bit state s takes the pair of
// s + (s >> 16) (CCV_NNC_QX_8I_ROWWISE_FTQ_WINDOW_SHIFT). The rate loops (ccv_nnc_mfa_ftq_w1_rate_source with the same
// window) start the lane 2 bits earlier; their three words up to n48 hold 31 + 42 + 18 = 91 bits, and four words above
// N - floor(N / 8) + 18 <= 95 bits from sh <= 31.
static inline void ftq_window_rewrite_w1(std::string& shader);
static inline std::string ccv_nnc_mfa_ftq_w1_source(const uint32_t log2Entries, const bool fold, const uint32_t window = 0)
{
  // 32 - log2 of the pair count.
  std::string shader = "constant uint ftq_index_shift = " + std::to_string(32 - log2Entries) + ";\n";
  shader += "constant uint ftq_entries = " + std::to_string(1u << log2Entries) + ";\n";
  shader += std::string("#define FTQ_FOLD ") + (fold ? "1" : "0") + "\n";
  shader += R"(
// The pair of a 16-bit state. FTQ_FOLD: quadrant fold, one and + one xor on the half2 bits (the fused GEMV is ALU
// bound, so the folded lookup must stay this short).
inline float2 ftq_lookup(threadgroup const half2* table, uint state)
{
#if FTQ_FOLD
  const uint h = state * 0x83DCD12Du;
  uint v = as_type<uint>(table[(h >> 16) & 511u]);
  v ^= h & 0x80008000u;
  return float2(as_type<half2>(v));
#else
  return float2(table[(state * 0x83DCD12Du) >> ftq_index_shift]);
#endif
}

// The 8 windows of a lane from its funnelled bits at rate N: window i at offset floor((i + 1) N / 8) - floor(N / 8) of the
// lane's first window start, from the low 64 bits or (N > 48 only, offsets past 48) from bits 32 .. 95.
template <uint N>
inline void ftq_decode_lane(ulong lo, ulong hi, thread float4* q, threadgroup const half2* table)
{
  float2 c[8];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; i++) {
    const uint k = (((i + 1u) * N) >> 3) - (N >> 3);
    const uint state = (k <= 48u ? uint(lo >> k) : uint(hi >> (k - 32u))) & 0xffffu;
    c[i] = ftq_lookup(table, state);
  }
  q[0] = float4(c[0], c[1]);
  q[1] = float4(c[2], c[3]);
  q[2] = float4(c[4], c[5]);
  q[3] = float4(c[6], c[7]);
}
)";
  CCV_NNC_MFA_PRECONDITION(window <= 1);
  if (window)
    ftq_window_rewrite_w1(shader);
  return shader;
}

// The tile loop of one threadgroup's 16 rows at the compile-time rate n, over row_code (the tile row's first word):
// the lane's three (n <= 48) or four words from its first window's start and its 8 windows at compile-time offsets.
// window: the FTQ state window w of ccv_nnc_mfa_ftq_w1_source, which the source must have been generated with; the
// first window starts L = 16 + 2 w bits before its end, the only difference here (w = 0 is the loop as before).
// Below n = 16 the first windows of rows 0 and 1 start before the tile and wrap to its end. In scope it needs r, stream,
// STREAMS, tiles_per_row, row_code, tmcq_tg (the half2 table); `accumulate` is the per-tile statement, which reads
// tile column tc and its weights qa[0 .. 3].
static inline std::string ccv_nnc_mfa_ftq_w1_rate_source(const uint32_t n, const std::string& accumulate, const uint32_t window = 0)
{
  CCV_NNC_MFA_PRECONDITION(window <= 1);
  // The lane's first window starts L = 16 + 2 w bits before its end.
  const std::string L = std::to_string(16 + 2 * window) + "u";
  std::string body = "  {\n  constexpr uint N = " + std::to_string(n) + "u;\n  constexpr uint W = N / 2u;\n";
  if (n >= 16)
    body += "  const uint lane_bit = (r == 0u ? 16u * N : r * N) + (N >> 3) - " + L + ";\n";
  else
    body += "  const uint lane_raw = r * N + (N >> 3) + 16u * N - " + L + ";\n"
      "  const uint lane_bit = lane_raw >= 16u * N ? lane_raw - 16u * N : lane_raw;\n";
  body += "  const uint o0 = lane_bit >> 5;\n"
    "  const uint o1 = o0 + 1u == W ? 0u : o0 + 1u;\n"
    "  const uint o2 = o1 + 1u == W ? 0u : o1 + 1u;\n";
  if (n > 48)
    body += "  const uint o3 = o2 + 1u == W ? 0u : o2 + 1u;\n";
  body += "  const uint sh = lane_bit & 31u;\n"
    "  // One tile per iteration.\n"
    "  for (uint tc = stream; tc < tiles_per_row; tc += STREAMS) {\n"
    "    device const uint* t = row_code + tc * W;\n";
  if (n > 48)
    body += "    const uint w0 = t[o0], w1 = t[o1], w2 = t[o2], w3 = t[o3];\n"
      "    const uint f1 = tmcq_funnel(w1, w2, sh);\n"
      "    const ulong lo = ((ulong)f1 << 32) | tmcq_funnel(w0, w1, sh);\n"
      "    const ulong hi = ((ulong)tmcq_funnel(w2, w3, sh) << 32) | f1;\n";
  else
    body += "    const uint w0 = t[o0], w1 = t[o1], w2 = t[o2];\n"
      "    const ulong lo = ((ulong)tmcq_funnel(w1, w2, sh) << 32) | tmcq_funnel(w0, w1, sh);\n"
      "    const ulong hi = 0;\n";
  body += "    float4 qa[4];\n"
    "    ftq_decode_lane<N>(lo, hi, qa, (threadgroup const half2*)tmcq_tg);\n";
  body += accumulate;
  body += "  }\n"
    "  }\n";
  return body;
}

// ccv_nnc_mfa_ftq_w1_rate_source over two weights of the same shape and rate at once (the segmented SwiGLU's gate and
// up): the same lane setup, then for every tile the windows of `codes[0]` decoded into `q[0]`[0 .. 3] and those of
// `codes[1]` into `q[1]`[0 .. 3], with the same words, funnels and lookups as the one-weight loop, so each decodes
// exactly as there. `accumulate` reads tile column tc and both weights.
static inline std::string ccv_nnc_mfa_ftq_w1_rate_pair_source(const uint32_t n, const std::string codes[2], const std::string q[2], const std::string& accumulate, const uint32_t window = 0)
{
  CCV_NNC_MFA_PRECONDITION(window <= 1);
  // The lane's first window starts L = 16 + 2 w bits before its end.
  const std::string L = std::to_string(16 + 2 * window) + "u";
  std::string body = "  {\n  constexpr uint N = " + std::to_string(n) + "u;\n  constexpr uint W = N / 2u;\n";
  if (n >= 16)
    body += "  const uint lane_bit = (r == 0u ? 16u * N : r * N) + (N >> 3) - " + L + ";\n";
  else
    body += "  const uint lane_raw = r * N + (N >> 3) + 16u * N - " + L + ";\n"
      "  const uint lane_bit = lane_raw >= 16u * N ? lane_raw - 16u * N : lane_raw;\n";
  body += "  const uint o0 = lane_bit >> 5;\n"
    "  const uint o1 = o0 + 1u == W ? 0u : o0 + 1u;\n"
    "  const uint o2 = o1 + 1u == W ? 0u : o1 + 1u;\n";
  if (n > 48)
    body += "  const uint o3 = o2 + 1u == W ? 0u : o2 + 1u;\n";
  body += "  const uint sh = lane_bit & 31u;\n"
    "  // One tile per iteration.\n"
    "  for (uint tc = stream; tc < tiles_per_row; tc += STREAMS) {\n";
  for (int i = 0; i < 2; i++) {
    body += "    float4 " + q[i] + "[4];\n    {\n"
      "    device const uint* t = " + codes[i] + " + tc * W;\n";
    if (n > 48)
      body += "    const uint w0 = t[o0], w1 = t[o1], w2 = t[o2], w3 = t[o3];\n"
        "    const uint f1 = tmcq_funnel(w1, w2, sh);\n"
        "    const ulong lo = ((ulong)f1 << 32) | tmcq_funnel(w0, w1, sh);\n"
        "    const ulong hi = ((ulong)tmcq_funnel(w2, w3, sh) << 32) | f1;\n";
    else
      body += "    const uint w0 = t[o0], w1 = t[o1], w2 = t[o2];\n"
        "    const ulong lo = ((ulong)tmcq_funnel(w1, w2, sh) << 32) | tmcq_funnel(w0, w1, sh);\n"
        "    const ulong hi = 0;\n";
    body += "    ftq_decode_lane<N>(lo, hi, " + q[i] + ", (threadgroup const half2*)tmcq_tg);\n    }\n";
  }
  body += accumulate;
  body += "  }\n"
    "  }\n";
  return body;
}


// External codebooks (ccv_nnc_codebook.h). In the format of an MFA params struct, bits 16 - 23 of a TMCQ / FTQ format
// hold log2 of the entry count of an external codebook (9, 10 or 11), 0 for the built-in table: the dispatch puts
// it there in place of the tensor's slot, so the pipeline key carries the table size and the table itself is a
// buffer. With 0 every kernel is generated exactly as before, with the compile-time constant table.
static inline uint32_t tmcq_codebook_log2(const uint32_t format)
{
  return (format >> 16) & 0xffu;
}

// Bit 24 of an FTQ format: the external codebook is quadrant folded (CCV_NNC_CODEBOOK_FOLD, log2 9): 512 base pairs,
// h = state * 0x83DCD12D takes base pair (h >> 16) & 511 with the first value negated by bit 15 of h and the second
// by bit 31. Folded and plain tables are different pipelines.
#define CCV_NNC_MFA_CODEBOOK_FOLD (1u << 24)

static inline bool tmcq_codebook_fold(const uint32_t format)
{
  return (format & CCV_NNC_MFA_CODEBOOK_FOLD) != 0;
}

// Bit 25 of an FTQ format, with bit 24 and window 0 or 1 only: COSET64 on the folded base (CCV_NNC_CODEBOOK_COSET64;
// ftq_coset64_rewrite_* at the end of this file).
#define CCV_NNC_MFA_CODEBOOK_COSET64 (1u << 25)

// Bits 26 - 27 of an FTQ format: the state window w (CCV_NNC_QX_8I_ROWWISE_FTQ_WINDOW_SHIFT, an L = 16 + 2 w bit
// window), where the tensor's reserved field has it (ccv_nnc_8i_rowwise_x_kernel_format keeps it). The Metal FTQ
// kernels take w = 0 and w = 1 (tmcq_codebook_format_ok); the window is in the format, so in every pipeline key, and
// w = 0 generates every kernel source exactly as it was before windows.
#define CCV_NNC_MFA_FTQ_WINDOW_SHIFT 26
#define CCV_NNC_MFA_FTQ_WINDOW_MASK (3u << CCV_NNC_MFA_FTQ_WINDOW_SHIFT)

static inline uint32_t ftq_window(const uint32_t format)
{
  return (format & CCV_NNC_MFA_FTQ_WINDOW_MASK) >> CCV_NNC_MFA_FTQ_WINDOW_SHIFT;
}

// Replaces the one `from` in an FTQ shader with `to`, checking that there is exactly one.
static inline void ftq_window_replace_one(std::string& shader, const std::string& from, const std::string& to)
{
  const size_t at = shader.find(from);
  CCV_NNC_MFA_PRECONDITION(at != std::string::npos && shader.find(from, at + 1) == std::string::npos);
  shader.replace(at, from.size(), to);
}

// The w = 1 (L = 18) forms of ccv_nnc_mfa_ftq_w1_source and ccv_nnc_mfa_ftq_w3_source (see there). The premix goes
// where the state is read, so the lookups (and every rewrite of them for external and folded tables) stay as they are.
static inline void ftq_window_rewrite_w1(std::string& shader)
{
  ftq_window_replace_one(shader,
    "    const uint state = (k <= 48u ? uint(lo >> k) : uint(hi >> (k - 32u))) & 0xffffu;\n",
    "    const uint s = (k <= 46u ? uint(lo >> k) : uint(hi >> (k - 32u))) & 0x3ffffu;\n"
    "    const uint state = s + (s >> 16);\n");
}

static inline void ftq_window_rewrite_w3(std::string& shader)
{
  ftq_window_replace_one(shader,
    "  const uint lane_bit = (r == 0u ? 16u * N : r * N) + (N >> 3) - 16u;\n",
    "  const uint lane_bit = (r == 0u ? 16u * N : r * N) + (N >> 3) - 18u;\n");
  ftq_window_replace_one(shader,
    "    const uint w3 = 31u + N - (N >> 3) + 16u > 96u ?",
    "    const uint w3 = 31u + N - (N >> 3) + 18u > 96u && sh + N - (N >> 3) + 18u > 96u ?");
  ftq_window_replace_one(shader,
    "    const uint state = (sub <= 16u ? (f[k >> 5] >> sub) : ((f[k >> 5] >> sub) | (f[(k >> 5) + 1u] << (32u - sub)))) & 0xffffu;\n",
    "    const uint s = (sub <= 14u ? (f[k >> 5] >> sub) : N > 24u ? uint(as_type<ulong>(uint2(f[k >> 5], f[(k >> 5) + 1u])) >> sub) : ((f[k >> 5] >> sub) | (f[(k >> 5) + 1u] << (32u - sub)))) & 0x3ffffu;\n"
    "    const uint state = s + (s >> 16);\n");
}

// Variable-rate FTQ int8 decode: blocks of 2 tiles x 16 rows (one per 32 threads) each thread takes in its tile row
// out of `segments` row segments (16 weights of one row inside one tile). 2, except 1 for a folded table on fewer
// than 2^20 segments, whose longer lookups need the threads. The kernel computes the same value.
static inline uint32_t ftq_vr_blocks_per_thread(const uint64_t segments, const bool fold)
{
  return fold && segments < (UINT64_C(1) << 20) ? 1 : 2;
}

// The 16 x 16 tile grid of a rows x cols TMCQ / FTQ weight (rows % 16 == 0, cols % 16 == 0): rows / 16 tile rows of
// cols / 16 tiles, tile-row-major. Every size and offset is a whole number of tiles; with cols % 256 != 0 the row-wise
// "groups of 256 weights per row" count ceil(cols / 256) is not the tile count (cols = 1152 has 4.5 tiles' worth of
// bits per row, cols = 272 has 17 tiles per tile row).
static inline uint64_t tmcq_tile_count(const uint64_t rows, const uint64_t cols)
{
  // The CPU codec's count (ccv_nnc_ftq_schedule.inc), so sizes and offsets agree with ccv_nnc_tensor_data_size.
  return ccv_nnc_8i_rowwise_x_tile_count(rows, cols);
}

// Bytes of the tiles of `rows` rows (rows % 16 == 0) at tile_bits = 16 n bits per tile (n even, a whole number of
// 32-bit words per tile).
static inline uint64_t tmcq_tile_rows_bytes(const uint64_t rows, const uint64_t cols, const uint32_t tile_bits)
{
  return tmcq_tile_count(rows, cols) * tile_bits / 8;
}

// Variable-rate FTQ int8 decode threads per tile row of tiles_per_row tiles at blocks_per_thread = T: 32 threads per
// G = ceil(floor(tiles_per_row / 2) / T) strided blocks of 2 tiles x 16 rows, plus 16 (one per row) for the last tile
// of an odd tiles_per_row. With tiles_per_row % (2 T) == 0 this is 16 tiles_per_row / T, the original mapping
// (ftq_vr_generic_blocks false); the descriptor's dispatch count and the kernel use this same value.
static inline uint32_t ftq_vr_threads_per_tile_row(const uint32_t tiles_per_row, const uint32_t blocks_per_thread)
{
  const uint32_t pairs = tiles_per_row / 2;
  return 32 * ((pairs + blocks_per_thread - 1) / blocks_per_thread) + 16 * (tiles_per_row & 1);
}

static inline bool ftq_vr_generic_blocks(const uint32_t tiles_per_row, const uint32_t blocks_per_thread)
{
  return (tiles_per_row % (2 * blocks_per_thread)) != 0;
}

// The format bits an MFA trellis kernel accepts: the codec, the codebook's log2 (bits 16 - 23) and, for FTQ, the fold
// bit with log2 9 and a state window of w = 0 or 1 (bits 26 - 27, ftq_window).
static inline bool tmcq_codebook_format_ok(const uint32_t format_with_window, const bool ftq)
{
  const uint32_t window = ftq_window(format_with_window);
  if (window && (!ftq || window > 1))
    return false;
  const uint32_t format = format_with_window & ~CCV_NNC_MFA_FTQ_WINDOW_MASK;
  const uint32_t log2 = tmcq_codebook_log2(format);
  if (log2 != 0 && (log2 < 9 || log2 > 11))
    return false;
  if (format & CCV_NNC_MFA_CODEBOOK_COSET64)
    return ftq && log2 == 9 && (format & ~(0xffu | 0xff0000u | CCV_NNC_MFA_CODEBOOK_COSET64)) == CCV_NNC_MFA_CODEBOOK_FOLD;
  if (tmcq_codebook_fold(format))
    return ftq && log2 == 9 && (format & ~(0xffu | 0xff0000u | CCV_NNC_MFA_CODEBOOK_FOLD)) == 0;
  return (format & ~(0xffu | 0xff0000u)) == 0;
}

// MSL helpers for an external codebook of 1 << log2 pairs: the index shift and entry count, a copy of the table into
// threadgroup memory, and accessors that read that copy like the built-in tables. The buffer holds the pairs already
// converted to half2 (ccv_nnc_mfa_codebook_buffer; int8 values are exact in half; the int8 pairs that follow are for
// the FTQ int8 decode), so the copy is plain 16-byte moves
// and the GEMV lookups are the same float2(table[k]) as with the built-in half2 copy. Storage and lookups go through
// these helpers only, so a different threadgroup layout changes this function alone.
static inline std::string tmcq_codebook_source(const uint32_t log2)
{
  std::string s;
  s += "constant uint tmcq_codebook_shift = " + std::to_string(32 - log2) + "u;\n";
  s += "#define TMCQ_CODEBOOK_ENTRIES " + std::to_string(1u << log2) + "u\n";
  s += R"(
// Lane `index` of `count` threads copies the table, four pairs per 16-byte load (the buffer starts at offset 0). The
// caller adds the barrier.
inline void tmcq_codebook_load(threadgroup half2* table, device const uint4* codebook, uint index, uint count)
{
  for (uint i = index; i < TMCQ_CODEBOOK_ENTRIES / 4u; i += count)
    ((threadgroup uint4*)table)[i] = codebook[i];
}

// The copy read as char2 (tmcq_decode_row16) and as ushort pairs, q8[2 k] in the low byte (the
// tmcq_w3 helpers).
struct tmcq_codebook_char2
{
  threadgroup const half2* t;
  char2 operator[](uint i) const { return char2(t[i]); }
};

struct tmcq_codebook_ushort
{
  threadgroup const half2* t;
  ushort operator[](uint i) const { return as_type<ushort>(char2(t[i])); }
};
)";
  return s;
}

// Replaces every `from` in `text` with `to`; returns the number of replacements.
static inline size_t tmcq_codebook_replace(std::string& text, const std::string& from, const std::string& to)
{
  size_t count = 0;
  size_t at = 0;
  while ((at = text.find(from, at)) != std::string::npos) {
    text.replace(at, from.size(), to);
    at += to.size();
    count++;
  }
  return count;
}

// Rewrites a generated shader for an external codebook: the helpers go after the first `using namespace metal;`,
// every pair index takes the codebook's shift instead of 23.
static inline void tmcq_codebook_rewrite(std::string& shader, const uint32_t log2)
{
  const std::string anchor = "using namespace metal;\n";
  const size_t at = shader.find(anchor);
  CCV_NNC_MFA_PRECONDITION(at != std::string::npos);
  shader.insert(at + anchor.size(), tmcq_codebook_source(log2));
  CCV_NNC_MFA_PRECONDITION(tmcq_codebook_replace(shader, "0x83DCD12Du) >> 23", "0x83DCD12Du) >> tmcq_codebook_shift") > 0);
}

// The pair table of a folded codebook (CCV_NNC_CODEBOOK_FOLD, 512 base pairs) for the segmented scaled GEMM prefill
// (ftq_w3): ccv_nnc_mfa_codebook_buffer appends it to that codebook's buffer at CCV_NNC_MFA_FOLD_PAIR_OFFSET, past the
// half2 and int8 base pairs, which stay where they were. With h = state * 0x83DCD12D, entry (h >> 15) & 0x103ff is the
// folded pair, packed as ftq_w3_pair returns it (the first value in the low byte), with both signs applied: index bit
// 0 is bit 15 of h (the first value's sign), bits 1 - 9 the base pair (h >> 16) & 511 and bit 16 bit 31 of h (the
// second value's sign). So the lookup is one multiply, one shift, one and and one load, and of the table's 130 KB only
// the 2 x 1024 entries at 0 and 65536 are ever read (4 KB).
static constexpr uint32_t CCV_NNC_MFA_FOLD_PAIR_OFFSET = 0x1000u;
static constexpr uint32_t CCV_NNC_MFA_FOLD_PAIR_ENTRIES = 0x10400u;
static constexpr uint32_t CCV_NNC_MFA_FOLD_BUFFER_SIZE = CCV_NNC_MFA_FOLD_PAIR_OFFSET + 2u * CCV_NNC_MFA_FOLD_PAIR_ENTRIES;

// Fills `table` (CCV_NNC_MFA_FOLD_PAIR_ENTRIES entries, the unused ones zero) from the 512 base pairs of a folded
// codebook, as the folded ftq_w3_pair: base pair (h >> 16) & 511, the first value negated by bit 15 of h, the second by
// bit 31.
static inline void ccv_nnc_mfa_fold_pair_table(const int8_t* const pairs, uint16_t* const table)
{
  for (uint32_t i = 0; i < CCV_NNC_MFA_FOLD_PAIR_ENTRIES; i++)
    table[i] = 0;
  for (uint32_t i = 0; i < 2048u; i++) {
    const uint32_t k = (i >> 1) & 511u;
    const int8_t x = (i & 1u) ? (int8_t)-pairs[2 * k] : pairs[2 * k];
    const int8_t y = (i >> 10) ? (int8_t)-pairs[2 * k + 1] : pairs[2 * k + 1];
    table[(i & 1023u) | ((i >> 10) << 16)] = (uint16_t)((uint8_t)x | ((uint16_t)(uint8_t)y << 8));
  }
}

// Rewrites a static-rate FTQ segmented scaled GEMM prefill on a folded codebook (ftq_w3 source, register tiles of
// `simdgroups` SIMD groups, `rows32` for the 32-row tile) to read the pair table of ccv_nnc_mfa_fold_pair_table from the
// codebook buffer (bound at buffer(7) as device ushort) instead of a threadgroup copy of the base pairs: no copy, no
// barrier before the first K step and no sign selects; the pairs are the same. The 32-row tile also decodes a K step's
// weights before it loads its activations, as the 64-row tile does, so the activation registers are not live across
// the lookups. On M5 Ultra (Inkling Mini routed shapes, E128 top-8, rates n30 - n58, 128 and 512 tokens, both state
// windows, fastest of 3 runs) the table alone took the prefill to 0.66 - 0.87 of its time with the threadgroup copy,
// and with the decode first 0.58 - 0.85 (byte-weighted over the Inkling rates 0.62 - 0.66); the same order without
// the table was not timed.
static inline void ftq_fold_rewrite_w3(std::string& shader, const uint32_t simdgroups, const bool rows32)
{
  ftq_window_replace_one(shader,
    "inline uint ftq_w3_pair(threadgroup const ushort* table, uint state)\n"
    "{\n"
    "#if FTQ_W3_FOLD\n"
    "  const uint h = state * 0x83DCD12Du;\n"
    "  const char2 v = as_type<char2>(table[(h >> 16) & 511u]);\n"
    "  return as_type<ushort>(char2((h & 0x8000u) ? -v.x : v.x, (h & 0x80000000u) ? -v.y : v.y));\n",
    "inline uint ftq_w3_pair(device const ushort* table, uint state)\n"
    "{\n"
    "#if FTQ_W3_FOLD\n"
    "  return table[((state * 0x83DCD12Du) >> 15) & 0x103ffu];\n");
  ftq_window_replace_one(shader,
    "inline uint4 ftq_w3_decode_row16_words(device const uint* tile, uint r, threadgroup const ushort* table)",
    "inline uint4 ftq_w3_decode_row16_words(device const uint* tile, uint r, device const ushort* table)");
  ftq_window_replace_one(shader,
    "struct decode_tables {\n  threadgroup const ushort* table;\n};",
    "struct decode_tables {\n  device const ushort* table;\n};");
  ftq_window_replace_one(shader,
    "  threadgroup ushort table[FTQ_W3_ENTRIES];\n"
    "  for (uint i = sgid * 32u + lane; i < FTQ_W3_ENTRIES; i += " + std::to_string(simdgroups) + "u * 32u)\n"
    "    table[i] = codebook[2u * FTQ_W3_ENTRIES + i];\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "  const decode_tables tables = { table };\n",
    "  const decode_tables tables = { codebook + " + std::to_string(CCV_NNC_MFA_FOLD_PAIR_OFFSET / 2u) + "u };\n");
  if (!rows32)
    return;
  // The K512 blocks and the K tail of the 32-row multiply_register (SegmentedScaledGEMMKernel).
  for (const char* const indent : { "      ", "    " })
    ftq_window_replace_one(shader,
      std::string(indent) + "register_tile a[2], b[2];\n" +
      indent + "load_activation_tiles<full_rows>(a, A + k, rows, origin);\n" +
      indent + "decode_weight_tiles(b, B, tables, k, origin);\n",
      std::string(indent) + "register_tile b[2];\n" +
      indent + "decode_weight_tiles(b, B, tables, k, origin);\n" +
      indent + "register_tile a[2];\n" +
      indent + "load_activation_tiles<full_rows>(a, A + k, rows, origin);\n");
}

// COSET64 (CCV_NNC_MFA_CODEBOOK_COSET64): the folded lookups of ccv_nnc_mfa_ftq_w1_source and
// ccv_nnc_mfa_ftq_w3_source, generated with fold (window 0 or 1: the window rewrites leave the lookup as it is), rewritten to scale base pair a = (h >> 16) & 511 by
// bits 29 / 30 (a +- (a >> 3)), sign it by bits 15 / 31 as the fold, add 2 ((h >> 25) & 3) - 3 / 2 ((h >> 27) & 3) - 3
// and clamp to [-127, 127], as the CPU decode. Every other source stays as generated.
static inline bool tmcq_codebook_coset64(const uint32_t format)
{
  return (format & CCV_NNC_MFA_CODEBOOK_COSET64) != 0;
}

// Byte offsets of the precomputed COSET64 tables appended to the codebook buffer (ccv_nnc_mfa_codebook.cpp).
static constexpr uint32_t CCV_NNC_MFA_COSET64_STATE_OFFSET = 0x001000u;
static constexpr uint32_t CCV_NNC_MFA_COSET64_FOLD15_OFFSET = 0x021000u;
static constexpr uint32_t CCV_NNC_MFA_COSET64_GS16_OFFSET = 0x031000u;
static constexpr uint32_t CCV_NNC_MFA_COSET64_H4_512_OFFSET = 0x051000u;

// COSET64 GEMV decode helpers: 4 KB pre-scaled half4[512] TG table (1 TG load/pair, zero offset-table loads) +
// vectorized 2-pair inline decode-and-dot (ftq_dot_lane_r) with half4 FMA offset & clamp in the TG load shadow.
static inline void ftq_coset64_rewrite_w1(std::string& shader, const uint32_t window = 0)
{
  const std::string state_extract = window == 0 ?
    "    const uint sub = k & 31u;\n"
    "    const uint state = (sub <= 16u ? (f[k >> 5] >> sub) : uint(as_type<ulong>(uint2(f[k >> 5], f[(k >> 5) + 1u])) >> sub)) & 0xffffu;\n" :
    "    const uint sub = k & 31u;\n"
    "    const uint s = (sub <= 14u ? (f[k >> 5] >> sub) : uint(as_type<ulong>(uint2(f[k >> 5], f[(k >> 5) + 1u])) >> sub)) & 0x3ffffu;\n"
    "    const uint state = s + (s >> 16);\n";
  const std::string state_extract_pair = window == 0 ?
    "    const uint sub0 = k0 & 31u;\n"
    "    const uint st0 = (sub0 <= 16u ? (f[k0 >> 5] >> sub0) : uint(as_type<ulong>(uint2(f[k0 >> 5], f[(k0 >> 5) + 1u])) >> sub0)) & 0xffffu;\n"
    "    const uint sub1 = k1 & 31u;\n"
    "    const uint st1 = (sub1 <= 16u ? (f[k1 >> 5] >> sub1) : uint(as_type<ulong>(uint2(f[k1 >> 5], f[(k1 >> 5) + 1u])) >> sub1)) & 0xffffu;\n" :
    "    const uint sub0 = k0 & 31u;\n"
    "    const uint s0 = (sub0 <= 14u ? (f[k0 >> 5] >> sub0) : uint(as_type<ulong>(uint2(f[k0 >> 5], f[(k0 >> 5) + 1u])) >> sub0)) & 0x3ffffu;\n"
    "    const uint st0 = s0 + (s0 >> 16);\n"
    "    const uint sub1 = k1 & 31u;\n"
    "    const uint s1 = (sub1 <= 14u ? (f[k1 >> 5] >> sub1) : uint(as_type<ulong>(uint2(f[k1 >> 5], f[(k1 >> 5) + 1u])) >> sub1)) & 0x3ffffu;\n"
    "    const uint st1 = s1 + (s1 >> 16);\n";
  const size_t pos = shader.find("inline float2 ftq_lookup(");
  CCV_NNC_MFA_PRECONDITION(pos != std::string::npos);
  shader.erase(pos);
  shader +=
    "inline half2 ftq_lookup(threadgroup const half4* table, uint state)\n"
    "{\n"
    "  const uint h = state * 0x83DCD12Du;\n"
    "  const half4 m = table[(h >> 16) & 511u];\n"
    "  const half2 o = fma(half2(ushort2((h >> 25) & 3u, (h >> 27) & 3u)), 2.0h, -3.0h);\n"
    "  const uint v = as_type<uint>(select(m.xy, m.zw, bool2(h & 0x20000000u, h & 0x40000000u))) ^ (h & 0x80008000u);\n"
    "  return clamp(as_type<half2>(v) + o, -127.0h, 127.0h);\n"
    "}\n"
    "template <uint N>\n"
    "inline void ftq_decode_lane(ulong lo, ulong hi, thread half4* q, threadgroup const half4* table)\n"
    "{\n"
    "  const uint f[3] = { uint(lo), uint(lo >> 32), uint(hi >> 32) };\n"
    "  half2 c[8];\n"
    "  #pragma clang loop unroll(full)\n"
    "  for (uint i = 0; i < 8u; i++) {\n"
    "    const uint k = (((i + 1u) * N) >> 3) - (N >> 3);\n" + state_extract +
    "    c[i] = ftq_lookup(table, state);\n"
    "  }\n"
    "  q[0] = half4(c[0], c[1]);\n"
    "  q[1] = half4(c[2], c[3]);\n"
    "  q[2] = half4(c[4], c[5]);\n"
    "  q[3] = half4(c[6], c[7]);\n"
    "}\n"
    "template <uint N, typename Y4>\n"
    "inline float ftq_dot_lane_r(uint f0, uint f1, uint f2, Y4 yv0, Y4 yv1, Y4 yv2, Y4 yv3, threadgroup const half4* table)\n"
    "{\n"
    "  const uint f[3] = { f0, f1, f2 };\n"
    "  const Y4 yv[4] = { yv0, yv1, yv2, yv3 };\n"
    "  float acc = 0.0f;\n"
    "  #pragma clang loop unroll(full)\n"
    "  for (uint j = 0; j < 4u; j++) {\n"
    "    const uint k0 = (((2u * j + 1u) * N) >> 3) - (N >> 3);\n"
    "    const uint k1 = (((2u * j + 2u) * N) >> 3) - (N >> 3);\n" + state_extract_pair +
    "    const uint h0 = st0 * 0x83DCD12Du;\n"
    "    const uint h1 = st1 * 0x83DCD12Du;\n"
    "    const half4 m0 = table[(h0 >> 16) & 511u];\n"
    "    const half4 m1 = table[(h1 >> 16) & 511u];\n"
    "    const half4 o = fma(half4(ushort4((h0 >> 25) & 3u, (h0 >> 27) & 3u, (h1 >> 25) & 3u, (h1 >> 27) & 3u)), 2.0h, -3.0h);\n"
    "    const uint v0 = as_type<uint>(select(m0.xy, m0.zw, bool2(h0 & 0x20000000u, h0 & 0x40000000u))) ^ (h0 & 0x80008000u);\n"
    "    const uint v1 = as_type<uint>(select(m1.xy, m1.zw, bool2(h1 & 0x20000000u, h1 & 0x40000000u))) ^ (h1 & 0x80008000u);\n"
    "    const half4 q = clamp(as_type<half4>(uint2(v0, v1)) + o, -127.0h, 127.0h);\n"
    "    acc += dot(float4(q), float4(yv[j]));\n"
    "  }\n"
    "  return acc;\n"
    "}\n";
}

// Rewrites the generic w1 kernel body (VR / M > 1 dense GEMV) to use the 16-byte aligned 4 KB TG half4[512] table.
static inline void ftq_coset64_rewrite_w1_body(std::string& shader)
{
  tmcq_codebook_replace(shader, "tmcq_funnel(w0, w1, sh)", "uint(as_type<ulong>(uint2(w0, w1)) >> sh)");
  tmcq_codebook_replace(shader, "tmcq_funnel(w1, w2, sh)", "uint(as_type<ulong>(uint2(w1, w2)) >> sh)");
  tmcq_codebook_replace(shader, "tmcq_funnel(w2, w3, sh)", "uint(as_type<ulong>(uint2(w2, w3)) >> sh)");
  tmcq_codebook_replace(shader, "    float4 qa[4];\n", "    half4 qa[4];\n");
  tmcq_codebook_replace(shader, "dot(qa[0],", "dot(float4(qa[0]),");
  tmcq_codebook_replace(shader, "dot(qa[1],", "dot(float4(qa[1]),");
  tmcq_codebook_replace(shader, "dot(qa[2],", "dot(float4(qa[2]),");
  tmcq_codebook_replace(shader, "dot(qa[3],", "dot(float4(qa[3]),");
  ftq_window_replace_one(shader,
    "  threadgroup half2 tmcq_tg[ftq_entries];\n\n"
    "  for (uint i = sgitg * 32u + tiisg; i < ftq_entries / 4u; i += S * 32u)\n"
    "    reinterpret_cast<threadgroup uint4*>(tmcq_tg)[i] = codebook[i];\n",
    "  threadgroup uint4 tmcq_tg_u4[256];\n"
    "  for (uint i = sgitg * 32u + tiisg; i < 256u; i += S * 32u)\n"
    "    tmcq_tg_u4[i] = codebook[(" + std::to_string(CCV_NNC_MFA_COSET64_H4_512_OFFSET / 16u) + "u) + i];\n");
  CCV_NNC_MFA_PRECONDITION(tmcq_codebook_replace(shader, "(threadgroup const half2*)tmcq_tg);", "reinterpret_cast<threadgroup const half4*>(tmcq_tg_u4));") >= 1);
}

// COSET64 fused prefill decode: device const ushort* L1-resident tables (zero TG copy / barrier).
//   L16 (window == 0): 128 KB direct state_u16[65536] -> single load, zero hash/sign ALU.
//   L18 (window == 1), fold15: the 64 KB fold15 table (also read by the int8 dequant), one load per pair indexed
//     by the hash with both signs folded out: a negative component flips its 2-bit offset index (o(3 - t) = -o(t))
//     and is negated after the load (the clamp is symmetric). Faster than gs16 with tile64, slower with tile32.
//   L18 (window == 1), otherwise: 128 KB global-sign gs16_u16[65536] -> branchless index + batched 8-load burst +
//     1 sign bit.
static inline void ftq_coset64_rewrite_w3(std::string& shader, const uint32_t window = 0, const bool fold15 = false)
{
  if (window == 0 || fold15) {
    const std::string pair = window == 0 ?
      "  return table[state];\n" :
      "  const uint h = state * 0x83DCD12Du;\n"
      "  const bool2 neg = as_type<short2>(h) < short2(0);\n"
      "  const uint idx = (h >> 16) ^ (neg.x ? 0x0600u : 0u) ^ (neg.y ? 0x9800u : 0u);\n"
      "  const char2 v = as_type<char2>(table[idx]);\n"
      "  return as_type<ushort>(select(v, -v, neg));\n";
    ftq_window_replace_one(shader,
      "inline uint ftq_w3_pair(threadgroup const ushort* table, uint state)\n"
      "{\n"
      "#if FTQ_W3_FOLD\n"
      "  const uint h = state * 0x83DCD12Du;\n"
      "  const char2 v = as_type<char2>(table[(h >> 16) & 511u]);\n"
      "  return as_type<ushort>(char2((h & 0x8000u) ? -v.x : v.x, (h & 0x80000000u) ? -v.y : v.y));\n",
      "inline uint ftq_w3_pair(device const ushort* table, uint state)\n"
      "{\n"
      "#if FTQ_W3_FOLD\n" + pair);
    ftq_window_replace_one(shader,
      "inline uint4 ftq_w3_decode_row16_words(device const uint* tile, uint r, threadgroup const ushort* table)",
      "inline uint4 ftq_w3_decode_row16_words(device const uint* tile, uint r, device const ushort* table)");
    return;
  }
  ftq_window_replace_one(shader,
    "inline uint ftq_w3_pair(threadgroup const ushort* table, uint state)",
    "inline uint ftq_w3_pair(device const ushort* table, uint state)");
  ftq_window_replace_one(shader,
    "inline uint4 ftq_w3_decode_row16_words(device const uint* tile, uint r, threadgroup const ushort* table)",
    "inline uint4 ftq_w3_decode_row16_words(device const uint* tile, uint r, device const ushort* table)");
  ftq_window_replace_one(shader,
    "  uint t[8];\n"
    "  #pragma clang loop unroll(full)\n"
    "  for (uint i = 0; i < 8u; ++i)\n"
    "  {\n"
    "    const uint k = (((i + 1u) * N) >> 3) - (N >> 3);\n"
    "    const uint sub = k & 31u;\n"
    "    const uint s = (sub <= 14u ? (f[k >> 5] >> sub) : N > 24u ? uint(as_type<ulong>(uint2(f[k >> 5], f[(k >> 5) + 1u])) >> sub) : ((f[k >> 5] >> sub) | (f[(k >> 5) + 1u] << (32u - sub)))) & 0x3ffffu;\n"
    "    const uint state = s + (s >> 16);\n"
    "    t[i] = ftq_w3_pair(table, state);\n"
    "  }\n",
    "  uint idx[8];\n"
    "  uint neg_mask = 0u;\n"
    "  #pragma clang loop unroll(full)\n"
    "  for (uint i = 0; i < 8u; ++i)\n"
    "  {\n"
    "    const uint k = (((i + 1u) * N) >> 3) - (N >> 3);\n"
    "    const uint sub = k & 31u;\n"
    "    const uint s = (sub <= 14u ? (f[k >> 5] >> sub) : N > 24u ? uint(as_type<ulong>(uint2(f[k >> 5], f[(k >> 5) + 1u])) >> sub) : ((f[k >> 5] >> sub) | (f[(k >> 5) + 1u] << (32u - sub)))) & 0x3ffffu;\n"
    "    const uint h = (s + (s >> 16)) * 0x83DCD12Du;\n"
    "    const uint m = uint(int(h) >> 31);\n"
    "    neg_mask |= (h >> 31) << i;\n"
    "    idx[i] = (h ^ (m & 0x9e008000u)) >> 15;\n"
    "  }\n"
    "  uint t[8];\n"
    "  #pragma clang loop unroll(full)\n"
    "  for (uint i = 0; i < 8u; ++i)\n"
    "  {\n"
    "    const char2 v = as_type<char2>(table[idx[i]]);\n"
    "    t[i] = as_type<ushort>((neg_mask & (1u << i)) ? -v : v);\n"
    "  }\n");
}

#endif
