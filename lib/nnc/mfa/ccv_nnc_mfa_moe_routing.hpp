#ifndef GUARD_ccv_nnc_mfa_moe_routing_hpp
#define GUARD_ccv_nnc_mfa_moe_routing_hpp

// Up to this many tokens route in one threadgroup; more select, sort and gather in three dispatches.
#define CCV_NNC_MFA_MOE_ROUTING_FEW_TOKENS (16)
// Both multi-token kernels select up to this many experts per token.
#define CCV_NNC_MFA_MOE_ROUTING_MULTI_TOKEN_MAX_K (16)

typedef struct {
	uint32_t activation_data_type;
	uint32_t routing_data_type;
	uint32_t bias_data_type;
	uint32_t expert_count;
	uint32_t kth;
	uint32_t hidden;
	float weight_scale;
	uint32_t preselected;
	uint32_t single_input_token;
	float normalization_epsilon;
	uint32_t sigmoid;
	uint32_t token_count;
	uint32_t softmax;
	uint32_t logits_stride; // Elements between tokens' logits.
} ccv_nnc_mfa_moe_routing_params_t;

#ifdef __cplusplus
extern "C" {
#endif

void ccv_nnc_mfa_prepare_moe_routing(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_moe_routing_params_t params);
void ccv_nnc_mfa_encode_moe_routing(ccv_nnc_mfa_context_t* context, ccv_nnc_mfa_moe_routing_params_t params, mtl_command_batch_t* command_batch, mtl_buffer_t** tensors, size_t* tensor_offsets);

#ifdef __cplusplus
}
#endif

#endif
