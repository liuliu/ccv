#include "NGramHashKernel.hpp"
#include "../ccv_nnc_mfa.hpp"
#include "CodeWriter.hpp"

NGramHashKernel::NGramHashKernel(NGramHashKernelDescriptor descriptor, MTL::Device* const device) {
  ngram = descriptor.ngram;

  source = createSource();
  threadgroupMemoryAllocation = 0;
  threadgroupSize = MTL::Size(64, 1, 1);

  auto string = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
  NS::Error* error = nil;
  library = NS::TransferPtr(device->newLibrary(string, nil, &error));
  CCV_NNC_MFA_CHECK_ERROR(error);
}

// One thread hashes one token of one layer with the 1 to NGram - 1 tokens before it that one of its heads
// takes and writes that head's row, as ccv_nnc_ngram_hash_cpu_ref.c describes: a thread for each row, so a
// few tokens do not wait on one thread's 64-bit remainders for all their heads. The rows are [Layers, T,
// Heads], and the first threads also write the next context.
std::string NGramHashKernel::createSource() const noexcept {
  CodeWriter source;
  source += "#include <metal_stdlib>\nusing namespace metal;\n\n" + createConstants();
  source += R"(
// Position p reads the context for p < NGram - 1, then the tokens.
inline int ngram_hash_token(device const int* context, device const int* tokens, uint p) {
  return p < NGram - 1 ? context[p] : tokens[p - (NGram - 1)];
}

// A token outside the token map reads as 0 rather than past it.
inline ulong ngram_hash_mapped(device const int* token_map, int token) {
  if (HasTokenMap)
    return ulong(uint((uint)token < Vocabulary ? token_map[token] : 0));
  return ulong(uint(token));
}

kernel void ngram_hash(
  device const int *context [[buffer(0)]],
  device const int *tokens [[buffer(1)]],
  device const ulong *multipliers [[buffer(2)]],
  device const uint *sizes [[buffer(3)]],
  device const uint *offsets [[buffer(4)]],
  device int *rows [[buffer(5)]],
  constant uint &token_count [[buffer(6)]],
  device const int *token_map [[buffer(7), function_constant(HasTokenMap)]],
  device int *context_out [[buffer(8), function_constant(HasContextOut)]],
  uint index [[thread_position_in_grid]]
) {
  const uniform<uint> T = make_uniform(token_count);
  // The next context is the last NGram - 1 + StateCheckpointCount positions.
  if (HasContextOut && index < NGram - 1 + StateCheckpointCount)
    context_out[index] = ngram_hash_token(context, tokens, T - StateCheckpointCount + index);
  if (index >= Layers * T * Heads)
    return;
  const uint lt = index / Heads;
  const uint h = index - lt * Heads;
  const uint l = lt / T;
  const uint t = lt - l * T;
  const uint n = h / HeadsPerNGram + 1;
  const uint position = NGram - 1 + t;
  device const ulong *m = multipliers + l * NGram;
  ulong hash = ngram_hash_mapped(token_map, ngram_hash_token(context, tokens, position)) * m[0];
  bool ended = false;
#pragma unroll
  for (uint g = 1; g < NGram; g++) {
    if (g > n)
      break;
    const int previous = EndOfSequence >= 0 && ended ? EndOfSequence : ngram_hash_token(context, tokens, position - g);
    hash ^= ngram_hash_mapped(token_map, previous) * m[g];
    ended = ended || (EndOfSequence >= 0 && previous == EndOfSequence);
  }
  // A zero size has no rows to divide by; it takes the head's first row.
  const uint size = sizes[l * Heads + h];
  rows[index] = int((size > 0 ? uint(hash % ulong(size)) : 0u) + offsets[l * Heads + h]);
}
)";
  return source.ToString();
}

std::string NGramHashKernel::createConstants() const noexcept {
  CodeWriter constants;
  constants.SetValue("NGRAM", std::to_string(ngram));
  constants += "constant uint NGram = {{NGRAM}};";
  constants += "constant uint HeadsPerNGram [[function_constant(0)]];";
  constants += "constant int EndOfSequence [[function_constant(1)]];";
  constants += "constant uint Layers [[function_constant(2)]];";
  constants += "constant uint StateCheckpointCount [[function_constant(3)]];";
  constants += "constant bool HasTokenMap [[function_constant(4)]];";
  constants += "constant uint Vocabulary [[function_constant(5)]];";
  constants += "constant bool HasContextOut [[function_constant(6)]];";
  constants += "constant uint Heads = (NGram - 1) * HeadsPerNGram;";
  return constants.ToString();
}
