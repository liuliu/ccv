#ifndef GUARD_ccv_nnc_mfa_ngram_lookup_hpp
#define GUARD_ccv_nnc_mfa_ngram_lookup_hpp

typedef struct {
  uint32_t row_count;
  uint32_t head_dim;
  uint32_t total_rows; // Rows past it decode to zeros. Unused when staged.
  uint64_t data_type; // Of the output: 32F, 16F or 16BF.
  uint8_t staged; // The table holds the rows in order, so there are no row indices.
} ccv_nnc_mfa_ngram_lookup_params_t;

// The words a FileBacked lookup's CPU worker and the GPU exchange for one call, each set to its generation.
enum {
  CCV_NNC_MFA_NGRAM_LOOKUP_READY = 0, // The worker has staged what it could before the lookup.
  CCV_NNC_MFA_NGRAM_LOOKUP_STAGED, // The staged rows are of the row IDs staged with them.
  CCV_NNC_MFA_NGRAM_LOOKUP_CHECKED, // The GPU has compared the staged row IDs with the rows at the lookup.
  CCV_NNC_MFA_NGRAM_LOOKUP_MISMATCH, // They differ, so the worker stages the rows the GPU wrote after them.
  CCV_NNC_MFA_NGRAM_LOOKUP_FINAL, // The decode can read the staged rows.
  CCV_NNC_MFA_NGRAM_LOOKUP_CONSUMED, // The decode has read them.
  CCV_NNC_MFA_NGRAM_LOOKUP_WORDS,
};

typedef struct {
  uint32_t row_count;
  uint32_t generation;
} ccv_nnc_mfa_ngram_lookup_check_params_t;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// Buffers: the table, the row indices (null when staged), then the output.
void ccv_nnc_mfa_encode_ngram_lookup(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_ngram_lookup_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);
// Buffers: the rows, the staged row IDs followed by room for row_count more, then the words. Sets FINAL when the
// words say the IDs of this generation are staged and they are the rows; otherwise writes the rows after the staged
// IDs for the CPU and sets MISMATCH. Then sets CHECKED. The rows are only read.
void ccv_nnc_mfa_encode_ngram_lookup_check(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_ngram_lookup_check_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif
