#ifndef GUARD_ccv_nnc_mfa_ngram_hash_hpp
#define GUARD_ccv_nnc_mfa_ngram_hash_hpp

typedef struct {
  uint32_t token_count;
  uint32_t layers;
  uint32_t ngram;
  uint32_t heads_per_ngram;
  int32_t eos; // Negative for none.
  uint32_t state_checkpoint_count;
  uint32_t vocabulary; // The token map's size, 0 without one.
  uint8_t has_context_out;
} ccv_nnc_mfa_ngram_hash_params_t;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// Buffers: the ngram - 1 tokens before, the tokens, the multipliers, each head's table size and first row,
// the rows, then the token map and the next context (each null when absent).
void ccv_nnc_mfa_encode_ngram_hash(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_ngram_hash_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif
