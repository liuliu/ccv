#ifndef GUARD_ccv_nnc_mfa_ngram_lookup_hpp
#define GUARD_ccv_nnc_mfa_ngram_lookup_hpp

typedef struct {
  uint32_t row_count;
  uint32_t head_dim;
  uint32_t total_rows; // Rows past it decode to zeros.
  uint64_t data_type; // Of the output: 32F, 16F or 16BF.
} ccv_nnc_mfa_ngram_lookup_params_t;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// Buffers: the table, the row indices, then the output.
void ccv_nnc_mfa_encode_ngram_lookup(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_ngram_lookup_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);
// Copy the row IDs at the lookup, or the decoded words back to a private output.
void ccv_nnc_mfa_encode_ngram_lookup_copy(ccv_nnc_mfa_context_t* context, uint32_t word_count, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif
