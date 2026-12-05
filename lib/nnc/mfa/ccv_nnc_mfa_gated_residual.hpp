#ifndef GUARD_ccv_nnc_mfa_gated_residual_hpp
#define GUARD_ccv_nnc_mfa_gated_residual_hpp

// The mix width a threadgroup of the gate holds for each of its rows.
#define CCV_NNC_MFA_GATED_RESIDUAL_MAX_RANK (256)
// The most streams, as a lane of the gate keeps a sum for each stream of each of its rows.
#define CCV_NNC_MFA_GATED_RESIDUAL_MAX_COUNT (16)
// Up to this many rows, one kernel computes the mix, the write gate and each stream's reciprocal
// RMS, and the gate kernel computes the up projection and the mean. More rows normalize the streams
// for the down and up GEMMs, and the tail takes the mean: past 8 rows, the mix's threadgroups each
// read their rows' streams again for every projection row, and at Qwen4's shape 9 to 16 rows took
// 150 to 190 us there against about 60 through the GEMMs on M5 Max.
#define CCV_NNC_MFA_GATED_RESIDUAL_FEW_ROWS (8)
// Up to this many rows split their mix by stream, as speculative decoding verifies.
#define CCV_NNC_MFA_GATED_RESIDUAL_SPLIT_ROWS (8)

typedef struct {
  uint64_t block_data_type; // The previous block output's, FP32 when there is none.
  uint64_t output_data_type; // The mixed input's.
  uint64_t down_data_type; // The down projection's, or its row scales' when quantized.
  uint64_t up_data_type; // The up projection's, or its row scales' when quantized.
  uint64_t write_gate_data_type; // The write-gate projection's, or its row scales' when quantized.
  uint8_t down_quantized; // Whether each projection is 8-bit rowwise.
  uint8_t up_quantized;
  uint8_t write_gate_quantized;
  uint8_t has_write_gate; // Whether there is a write-gate projection.
  uint8_t has_update; // Whether a previous block output updates the streams first.
  uint32_t rows;
  uint32_t channels;
  uint32_t rank;
  uint32_t count;
  float epsilon;
  float scale;
  // From each quantized projection's offset to its row scales.
  uint64_t down_scale_offset;
  uint64_t up_scale_offset;
  uint64_t write_gate_scale_offset;
} ccv_nnc_mfa_gated_residual_params_t;

#ifdef __cplusplus
extern "C" {
#endif

// Few-rows buffers (10 entries): streams, norm, down, up, write_gate_weight, block,
// prev_write_gate, x, write_gate, updated_streams. Absent optional buffers are null.
// Intermediate scratch is allocated via context->request_scratch.
void ccv_nnc_mfa_encode_gated_residual(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_gated_residual_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);
// Many-rows buffers (12 entries): the 10 buffers above followed by caller-reserved scratch for
// reciprocals [rows, count] (FP32) and normalized [rows, count * C] (down projection's type).
// Writes normalized, reciprocals, and optionally write_gate and updated_streams.
void ccv_nnc_mfa_encode_gated_residual_normalize(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_gated_residual_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);
// Many-rows buffers (12 entries): computes x from the gate logits in the down projection's type
// that the up GEMM wrote over normalized.
void ccv_nnc_mfa_encode_gated_residual_tail(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_gated_residual_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

#ifdef __cplusplus
}
#endif

#endif
