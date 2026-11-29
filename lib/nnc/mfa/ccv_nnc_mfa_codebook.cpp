#include "ccv_nnc_mfa.hpp"
#include "kernels/TMCQDecodeSource.hpp"
extern "C" {
#include "../ccv_nnc_codebook.h"
}
#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

mtl_buffer_t* ccv_nnc_mfa_codebook_buffer(ccv_nnc_mfa_context_t* context, int slot, int* entries)
{
  int count = 0;
  const int8_t* const pairs = ccv_nnc_codebook_get(slot, &count, nullptr);
  if (!pairs)
    return nullptr;
  if (entries)
    *entries = count;
  static std::mutex mutex;
  static std::map<std::pair<ccv_nnc_mfa_context_t*, int>, MTL::Buffer*> buffers;
  std::lock_guard<std::mutex> lock(mutex);
  const auto key = std::make_pair(context, slot);
  const auto it = buffers.find(key);
  if (it != buffers.end())
    return it->second;
  // Pair k as half2 ((half)q8[2 k], (half)q8[2 k + 1]): int8 values are exact in half; then the int8 pairs; for a
  // folded table, then the prefill's pair table (ccv_nnc_mfa_fold_pair_table).
  const int flags = ccv_nnc_codebook_flags(slot);
  const bool is_coset64 = (flags & CCV_NNC_CODEBOOK_COSET64) != 0 && count == 512;
  // A COSET64 codebook takes the COSET64 layout below (the fold pair table at 0x1000 is not read for it).
  const bool fold = !is_coset64 && (flags & CCV_NNC_CODEBOOK_FOLD) && count == 512;
  std::vector<uint8_t> bytes(is_coset64 ? (size_t)0x052000 : fold ? (size_t)CCV_NNC_MFA_FOLD_BUFFER_SIZE : (size_t)count * 6, 0);
  __fp16* const halves = reinterpret_cast<__fp16*>(bytes.data());
  for (size_t i = 0; i < (size_t)count * 2; i++)
    halves[i] = (__fp16)pairs[i];
  memcpy(bytes.data() + (size_t)count * 4, pairs, (size_t)count * 2);
  if (fold)
    ccv_nnc_mfa_fold_pair_table(pairs, reinterpret_cast<uint16_t*>(bytes.data() + CCV_NNC_MFA_FOLD_PAIR_OFFSET));
  if (is_coset64)
  {
    auto clamp127 = [](int v) -> int8_t {
      return (int8_t)(v < -127 ? -127 : (v > 127 ? 127 : v));
    };
    auto decode_h = [&](uint32_t h, int8_t& q0, int8_t& q1) {
      const int k = (int)((h >> 16) & 511u);
      const int a0 = pairs[2 * k], a1 = pairs[2 * k + 1];
      const int m0 = ((h >> 29) & 1u) ? a0 + (a0 >> 3) : a0 - (a0 >> 3);
      const int m1 = ((h >> 30) & 1u) ? a1 + (a1 >> 3) : a1 - (a1 >> 3);
      const int v0 = ((h & 0x8000u) ? -m0 : m0) + 2 * (int)((h >> 25) & 3u) - 3;
      const int v1 = ((h & 0x80000000u) ? -m1 : m1) + 2 * (int)((h >> 27) & 3u) - 3;
      q0 = clamp127(v0);
      q1 = clamp127(v1);
    };
    int8_t* const state_c = reinterpret_cast<int8_t*>(bytes.data() + 0x001000);
    for (uint32_t s = 0; s < 65536u; s++)
      decode_h(s * 0x83DCD12Du, state_c[2 * s], state_c[2 * s + 1]);
    int8_t* const fold15_c = reinterpret_cast<int8_t*>(bytes.data() + 0x021000);
    for (uint32_t u = 0; u < 32768u; u++)
    {
      const int k = (int)(u & 511u);
      const int k0 = (int)((u >> 9) & 3u);
      const int k1 = (int)((u >> 11) & 3u);
      const int a0 = pairs[2 * k], a1 = pairs[2 * k + 1];
      const int m0 = ((u >> 13) & 1u) ? a0 + (a0 >> 3) : a0 - (a0 >> 3);
      const int m1 = ((u >> 14) & 1u) ? a1 + (a1 >> 3) : a1 - (a1 >> 3);
      fold15_c[2 * u] = clamp127(m0 + 2 * k0 - 3);
      fold15_c[2 * u + 1] = clamp127(m1 + 2 * k1 - 3);
    }
    int8_t* const gs16_c = reinterpret_cast<int8_t*>(bytes.data() + 0x031000);
    for (uint32_t u = 0; u < 65536u; u++)
      decode_h(u << 15, gs16_c[2 * u], gs16_c[2 * u + 1]);
    __fp16* const h4_512 = reinterpret_cast<__fp16*>(bytes.data() + 0x051000);
    for (uint32_t k = 0; k < 512u; k++)
    {
      const int a0 = pairs[2 * k], a1 = pairs[2 * k + 1];
      h4_512[4 * k + 0] = (__fp16)(a0 - (a0 >> 3));
      h4_512[4 * k + 1] = (__fp16)(a1 - (a1 >> 3));
      h4_512[4 * k + 2] = (__fp16)(a0 + (a0 >> 3));
      h4_512[4 * k + 3] = (__fp16)(a1 + (a1 >> 3));
    }
  }
  MTL::Buffer* const buffer = context->device->newBuffer(bytes.data(), (NS::UInteger)bytes.size(), MTL::ResourceStorageModeShared);
  buffers[key] = buffer;
  return buffer;
}

int ccv_nnc_mfa_codebook_format(ccv_nnc_mfa_context_t* context, int slot, int allow_fold, uint32_t* format, mtl_buffer_t** codebook)
{
  *codebook = nullptr;
  if (!slot)
    return 1;
  int entries = 0;
  *codebook = ccv_nnc_mfa_codebook_buffer(context, slot, &entries);
  if (!*codebook)
    return 0;
  *format |= (uint32_t)ccv_nnc_codebook_log2_entries(entries) << 16;
  // A quadrant-folded table (FTQ only) is bit 24 of the MFA format (CCV_NNC_MFA_CODEBOOK_FOLD).
  if (ccv_nnc_codebook_flags(slot) & CCV_NNC_CODEBOOK_FOLD)
  {
    if (!allow_fold)
      return 0;
    *format |= 1u << 24;
  }
  // COSET64 is bit 25 (CCV_NNC_MFA_CODEBOOK_COSET64), with a state window w = 0 or 1 (bits 26 - 27).
  if (ccv_nnc_codebook_flags(slot) & CCV_NNC_CODEBOOK_COSET64)
  {
    if (((*format >> 26) & 3u) > 1)
      return 0;
    *format |= 1u << 25;
  }
  return 1;
}
