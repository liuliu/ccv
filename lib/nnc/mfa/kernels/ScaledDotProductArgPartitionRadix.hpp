#ifndef MFA_SCALEDDOTPRODUCTARGPARTITIONRADIX_HPP_
#define MFA_SCALEDDOTPRODUCTARGPARTITIONRADIX_HPP_

#include <cstdint>

// Mode 4 scores dense keys with the index utilities. Generate both selectors
// together since the score width can change without rebuilding the pipeline.
constexpr bool sdpapSupportsRadix(uint8_t scoreMode, uint32_t kth) noexcept {
  return scoreMode == 4 && kth > 1024;
}

// Both score kernels use the same selection pass. For a large sorted top-k,
// find the boundary score, then compact in position order. This avoids sorting
// every tile and merging lists of essentially the same size as their inputs.
static constexpr const char* scaledDotProductArgPartitionRadix = R"(
inline uint descending_key(float value) {
  // Ordered from positive infinity to negative infinity. Make signed zeros tie.
  const uint bits = as_type<uint>(value);
  return (bits << 1) == 0 ? 0x7fffffffu : ((bits >> 31) ? bits : bits ^ 0x7fffffffu);
}

kernel void topk_radix(
  device const float* scores [[buffer(0)]],
  device int* selected [[buffer(1)]],
  constant SDPAPRuntimeParams& p [[buffer(2)]],
  uint t [[threadgroup_position_in_grid]],
  uint tid [[thread_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]],
  uint group [[simdgroup_index_in_threadgroup]]
) {
  constexpr uint threads = {{topk_threads}};
  constexpr uint kth = {{kth}};
  const uint visible = candidate_visible(t, p);
  scores += t * p.C;
  selected += t * kth;
  if (visible <= kth) {
    for (uint i = tid; i < kth; i += threads)
      selected[i] = i < visible ? int(i) : -1;
    return;
  }
  // Narrow the kth score one byte at a time. Rank is one-based, so when
  // narrowing finishes it is the number of equal scores to keep.
  threadgroup atomic_uint histogram[256];
  threadgroup uint2 offsets[threads / 32];
  threadgroup uint2 next;
  uint threshold = 0, rank = kth;
  for (int shift = 24; shift >= 0; shift -= 8) {
    const uint mask = 0xffffff00u << shift;
    if (tid < 256)
      atomic_store_explicit(histogram + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < visible; i += threads) {
      const uint key = descending_key(scores[i]);
      if ((key & mask) == threshold)
        atomic_fetch_add_explicit(histogram + ((key >> shift) & 255u), 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint count = 0, before = 0;
    if (tid < 256) {
      count = atomic_load_explicit(histogram + tid, memory_order_relaxed);
      before = simd_prefix_exclusive_sum(count);
      if (lane == 31)
        offsets[group].x = before + count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
      for (uint i = 0; i < group; ++i)
        before += offsets[i].x;
      if (before < rank && rank <= before + count)
        next = uint2(threshold | (tid << shift), rank - before);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threshold = next.x;
    rank = next.y;
  }
  // Each thread owns consecutive positions. Count higher and equal scores
  // separately so that a tie at the boundary retains the lowest indices.
  const uint stride = (visible + threads - 1) / threads;
  const uint begin = tid * stride, end = min(visible, begin + stride);
  uint2 counts = uint2(0);
  for (uint i = begin; i < end; ++i) {
    const uint key = descending_key(scores[i]);
    counts += uint2(key < threshold, key == threshold);
  }
  uint2 base = simd_prefix_exclusive_sum(counts);
  if (lane == 31)
    offsets[group] = base + counts;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group == 0) {
    const uint2 subtotal = lane < threads / 32 ? offsets[lane] : uint2(0);
    const uint2 before = simd_prefix_exclusive_sum(subtotal);
    if (lane < threads / 32)
      offsets[lane] = before;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  base += offsets[group];
  uint dst = base.x + min(base.y, rank);
  for (uint i = begin; i < end; ++i) {
    const uint key = descending_key(scores[i]);
    if (key < threshold || (key == threshold && base.y < rank))
      selected[dst++] = int(i);
    base.y += key == threshold;
  }
}

// Multiple threadgroups share a long score row. Each tile builds its own
// histogram. One group finds the next digit of the row's common cutoff.
// A final count and scatter preserve position order, including boundary ties.
kernel void topk_radix_tiles(
  device const float* scores [[buffer(0)]],
  device int* selected [[buffer(1)]],
  constant SDPAPRuntimeParams& p [[buffer(2)]],
  device uint* workspace [[buffer(3)]],
  constant uint2& pass [[buffer(4)]],
  uint2 gid [[threadgroup_position_in_grid]],
  uint tid [[thread_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]],
  uint group [[simdgroup_index_in_threadgroup]]
) {
  constexpr uint threads = 256;
  constexpr uint kth = {{kth}};
  const uint tile = gid.x, t = gid.y;
  const uint stage = pass.x, tiles = pass.y;
  const uint visible = candidate_visible(t, p);
  scores += t * p.C;
  selected += t * kth;
  if (visible <= kth) {
    if (stage == 9 && tile == 0)
      for (uint i = tid; i < kth; i += threads)
        selected[i] = i < visible ? int(i) : -1;
    return;
  }
  // Keep the four (threshold, remaining rank) pairs separate so the
  // group reducing one digit never rewrites the value it reads.
  device uint2* const state = (device uint2*)(workspace + t * (tiles * 258 + 8));
  device uint* const bins = (device uint*)(state + 4);
  device uint2* const totals = (device uint2*)(bins + tiles * 256);
  const uint digit = stage / 2;
  const uint2 cutoff = digit == 0 ? uint2(0, kth) : state[digit - 1];
  const uint threshold = cutoff.x, rank = cutoff.y;
  // Divide the row evenly, rounding each tile up to a whole threadgroup.
  const uint stride = (p.C + threads * tiles - 1) / (threads * tiles);
  const uint first = tile * threads * stride;
  const uint last = min(visible, first + threads * stride);
  threadgroup uint4 partial[threads / 32];
  if (stage < 8) {
    const uint shift = 24 - digit * 8;
    if ((stage & 1) == 0) {
      threadgroup atomic_uint histogram[256];
      atomic_store_explicit(histogram + tid, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint above = 0;
      const uint mask = 0xffffff00u << shift;
      for (uint i = first + tid; i < last; i += threads) {
        const uint key = descending_key(scores[i]);
        above += key < threshold;
        if ((key & mask) == threshold)
          atomic_fetch_add_explicit(histogram + ((key >> shift) & 255u), 1u, memory_order_relaxed);
      }
      // While reading the final byte, count the winners that were
      // already decided by the high three bytes.
      if (stage == 6) {
        const uint sum = simd_sum(above);
        if (lane == 0)
          partial[group].x = sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (stage == 6 && group == 0) {
        const uint hi = simd_sum(lane < threads / 32 ? partial[lane].x : 0u);
        if (tid == 0)
          totals[tile].x = hi;
      }
      bins[tile * 256 + tid] = atomic_load_explicit(histogram + tid, memory_order_relaxed);
    } else {
      uint count = 0;
      for (uint j = 0; j < tiles; ++j)
        count += bins[j * 256 + tid];
      uint before = simd_prefix_exclusive_sum(count);
      if (lane == 31)
        partial[group].x = before + count;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint j = 0; j < group; ++j)
        before += partial[j].x;
      if (before < rank && rank <= before + count)
        state[digit] = uint2(threshold | (tid << shift), rank - before);
    }
    return;
  }
  // Each tile needs the total strictly above the cutoff and the tie
  // count. The last histogram already holds the remaining information.
  if (stage == 8) {
    const uint lastByte = threshold & 255u;
    const uint bucket = bins[tile * 256 + tid];
    const uint sum = simd_sum(tid < lastByte ? bucket : 0u);
    if (lane == 0)
      partial[group].x = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
      const uint rest = simd_sum(lane < threads / 32 ? partial[lane].x : 0u);
      if (tid == 0)
        totals[tile] = uint2(totals[tile].x + rest, bins[tile * 256 + lastByte]);
    }
    return;
  }
  // Each SIMD group packs 32 adjacent positions into two masks. Up to
  // 256 masks cover a tile. Prefix sums assign disjoint sorted output
  // ranges, taking earlier ties first even across tile boundaries.
  threadgroup uint2 masks[256];
  for (uint i = first + tid; i < first + threads * stride; i += threads) {
    const uint key = i < last ? descending_key(scores[i]) : 0xffffffffu;
    const uint2 keep = uint2(i < last && key < threshold, i < last && key == threshold);
    const uint2 bits = simd_sum(keep << lane);
    if (lane == 0)
      masks[(i - first) / 32] = bits;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 bits = tid < threads * stride / 32 ? masks[tid] : uint2(0);
  const uint2 counts = popcount(bits);
  uint2 base = simd_prefix_exclusive_sum(counts);
  const uint2 previous = simd_sum(tid < tile ? totals[tid] : uint2(0));
  if (lane == 31)
    partial[group] = uint4(base + counts, previous);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint i = 0; i < threads / 32; ++i)
    base += partial[i].zw + (i < group ? partial[i].xy : uint2(0));
  uint dst = base.x + min(base.y, rank);
  uint winners = bits.x | (base.y < rank ? bits.y : 0u);
  while (winners) {
    const uint bit = ctz(winners);
    const bool tie = (bits.y & (1u << bit)) != 0;
    if (!tie || base.y < rank)
      selected[dst++] = int(first + tid * 32 + bit);
    base.y += tie;
    winners &= winners - 1;
  }
}
)";

#endif
