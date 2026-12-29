#ifndef GUARD_ccv_nnc_hyper_connection_internal_h
#define GUARD_ccv_nnc_hyper_connection_internal_h

#include "nnc/ccv_nnc_easy.h"

static inline int _ccv_nnc_hyper_connection_arity_is_valid(const ccv_nnc_cmd_param_t cmd, const int input_size, const int output_size)
{
	// Only a normalized read can have three inputs and a single output.
	// Check this before accepting an empty output from a Sinkhorn command.
	if (input_size == 3 && output_size == 1)
		return cmd.hyper_connection.sinkhorn_iterations == 0 && cmd.hyper_connection.norm_epsilon > 0 &&
			(!cmd.hyper_connection.output_datatype || cmd.hyper_connection.output_datatype == CCV_32F || cmd.hyper_connection.output_datatype == CCV_16F);
	return (output_size == 3 && (input_size == 3 || input_size == 4)) ||
		(output_size == 1 && (input_size == 4 || input_size == 5)) ||
		(output_size == 4 && (input_size == 5 || input_size == 6));
}

static inline int _ccv_nnc_hyper_connection_prefix_matches(const ccv_nnc_tensor_param_t a, const int a_tail, const ccv_nnc_tensor_param_t b, const int b_tail)
{
	const int a_nd = ccv_nnc_tensor_nd(a.dim);
	const int b_nd = ccv_nnc_tensor_nd(b.dim);
	if (a_nd < a_tail || b_nd < b_tail || a_nd - a_tail != b_nd - b_tail)
		return 0;
	int i;
	for (i = 0; i < a_nd - a_tail; i++)
		if (a.dim[i] != b.dim[i])
			return 0;
	return 1;
}

static inline int _ccv_nnc_hyper_connection_read_normed_shapes_are_valid(const int count, const ccv_nnc_tensor_param_t residual, const ccv_nnc_tensor_param_t pre, const ccv_nnc_tensor_param_t scale, const ccv_nnc_tensor_param_t output)
{
	const int nd = ccv_nnc_tensor_nd(residual.dim);
	return count >= 1 && count <= 16 && nd >= 2 && residual.dim[nd - 2] == count &&
		_ccv_nnc_hyper_connection_prefix_matches(residual, 2, output, 1) &&
		residual.dim[nd - 1] == output.dim[nd - 2] && ccv_nnc_tensor_nd(pre.dim) == 1 && pre.dim[0] == count &&
		ccv_nnc_tensor_count(scale) == (size_t)residual.dim[nd - 1];
}

static inline int _ccv_nnc_hyper_connection_read_normed_is_valid(const ccv_nnc_cmd_param_t cmd, ccv_nnc_tensor_t* const* const inputs, const ccv_nnc_tensor_t* const output)
{
	const int datatype = cmd.hyper_connection.output_datatype ? cmd.hyper_connection.output_datatype : CCV_32F;
	if (output->info.datatype != datatype || !CCV_IS_TENSOR_CONTIGUOUS(output))
		return 0;
	int i;
	for (i = 0; i < 3; i++)
		if (inputs[i]->info.datatype != CCV_32F || !CCV_IS_TENSOR_CONTIGUOUS(inputs[i]))
			return 0;
	return _ccv_nnc_hyper_connection_read_normed_shapes_are_valid(cmd.hyper_connection.count, inputs[0]->info, inputs[1]->info, inputs[2]->info, output->info);
}

static inline int _ccv_nnc_hyper_connection_combination_matches(const ccv_nnc_tensor_param_t anchor, const int anchor_tail, const ccv_nnc_tensor_param_t combination, const int count)
{
	const int combination_nd = ccv_nnc_tensor_nd(combination.dim);
	if (_ccv_nnc_hyper_connection_prefix_matches(anchor, anchor_tail, combination, 1) && combination_nd >= 1 && combination.dim[combination_nd - 1] == count * count)
		return 1;
	return _ccv_nnc_hyper_connection_prefix_matches(anchor, anchor_tail, combination, 2) && combination_nd >= 2 && combination.dim[combination_nd - 2] == count && combination.dim[combination_nd - 1] == count;
}

static inline int _ccv_nnc_hyper_connection_split_shapes_are_valid(const int count, const ccv_nnc_tensor_param_t mix, const ccv_nnc_tensor_param_t scale, const ccv_nnc_tensor_param_t base, const ccv_nnc_tensor_param_t* const residual, const ccv_nnc_tensor_param_t* const pre, const ccv_nnc_tensor_param_t post, const ccv_nnc_tensor_param_t combination, const ccv_nnc_tensor_param_t* const weighted)
{
	if (count <= 0 || count > 16)
		return 0;
	const int mix_nd = ccv_nnc_tensor_nd(mix.dim);
	const int mix_dim = 2 * count + count * count;
	if (mix_nd < 1 || mix.dim[mix_nd - 1] != mix_dim || ccv_nnc_tensor_count(scale) != 3 || ccv_nnc_tensor_count(base) != mix_dim)
		return 0;
	const int post_nd = ccv_nnc_tensor_nd(post.dim);
	if (!_ccv_nnc_hyper_connection_prefix_matches(mix, 1, post, 1) || post_nd < 1 || post.dim[post_nd - 1] != count || !_ccv_nnc_hyper_connection_combination_matches(mix, 1, combination, count))
		return 0;
	if (residual)
	{
		if (!weighted || pre)
			return 0;
		const int residual_nd = ccv_nnc_tensor_nd(residual->dim);
		const int weighted_nd = ccv_nnc_tensor_nd(weighted->dim);
		if (!_ccv_nnc_hyper_connection_prefix_matches(mix, 1, *residual, 2) || residual_nd < 2 || residual->dim[residual_nd - 2] != count || residual->dim[residual_nd - 1] <= 0)
			return 0;
		return _ccv_nnc_hyper_connection_prefix_matches(mix, 1, *weighted, 1) && weighted_nd >= 1 && weighted->dim[weighted_nd - 1] == residual->dim[residual_nd - 1];
	}
	if (!pre || weighted)
		return 0;
	const int pre_nd = ccv_nnc_tensor_nd(pre->dim);
	return _ccv_nnc_hyper_connection_prefix_matches(mix, 1, *pre, 1) && pre_nd >= 1 && pre->dim[pre_nd - 1] == count;
}

static inline int _ccv_nnc_hyper_connection_addend_shape_is_valid(const ccv_nnc_tensor_param_t block, const ccv_nnc_tensor_param_t addend)
{
	return addend.datatype == block.datatype && memcmp(block.dim, addend.dim, sizeof(block.dim)) == 0;
}

// With two vectors [count], expansion uses the same post-mix and diagonal
// retention at every position. There is no token-dependent mixing matrix.
static inline int _ccv_nnc_hyper_connection_shared_diagonal(const int count, const ccv_nnc_tensor_param_t post, const ccv_nnc_tensor_param_t combination)
{
	return ccv_nnc_tensor_nd(post.dim) == 1 && post.dim[0] == count &&
		ccv_nnc_tensor_nd(combination.dim) == 1 && combination.dim[0] == count;
}

static inline int _ccv_nnc_hyper_connection_expand_shapes_are_valid(const int count, const ccv_nnc_tensor_param_t block, const ccv_nnc_tensor_param_t residual, const ccv_nnc_tensor_param_t post, const ccv_nnc_tensor_param_t combination, const ccv_nnc_tensor_param_t expanded)
{
	if (count <= 0 || count > 16)
		return 0;
	const int residual_nd = ccv_nnc_tensor_nd(residual.dim);
	const int block_nd = ccv_nnc_tensor_nd(block.dim);
	const int post_nd = ccv_nnc_tensor_nd(post.dim);
	if (residual_nd < 2 || residual.dim[residual_nd - 2] != count || residual.dim[residual_nd - 1] <= 0)
		return 0;
	if (!_ccv_nnc_hyper_connection_prefix_matches(residual, 2, block, 1) || block_nd < 1 || block.dim[block_nd - 1] != residual.dim[residual_nd - 1])
		return 0;
	if (!_ccv_nnc_hyper_connection_shared_diagonal(count, post, combination))
	{
		if (!_ccv_nnc_hyper_connection_prefix_matches(residual, 2, post, 1) || post_nd < 1 || post.dim[post_nd - 1] != count)
			return 0;
		if (!_ccv_nnc_hyper_connection_combination_matches(residual, 2, combination, count))
			return 0;
	}
	const int expanded_nd = ccv_nnc_tensor_nd(expanded.dim);
	if (expanded_nd != residual_nd)
		return 0;
	int i;
	for (i = 0; i < residual_nd; i++)
		if (expanded.dim[i] != residual.dim[i])
			return 0;
	return 1;
}

// Mix: residual [..., count, hidden], incoming pre [..., count], projection [mix_dim, count * hidden],
// scale [3], base [mix_dim] and RMSNorm scale [hidden] produce pre / post [..., count], combination
// [..., count * count] (or [..., count, count]) and the normalized collapse [..., hidden].
static inline int _ccv_nnc_hyper_connection_mix_shapes_are_valid(const int count, const ccv_nnc_tensor_param_t residual, const ccv_nnc_tensor_param_t* const incoming_pre, const ccv_nnc_tensor_param_t projection, const ccv_nnc_tensor_param_t scale, const ccv_nnc_tensor_param_t base, const ccv_nnc_tensor_param_t norm_scale, const ccv_nnc_tensor_param_t pre, const ccv_nnc_tensor_param_t post, const ccv_nnc_tensor_param_t combination, const ccv_nnc_tensor_param_t collapsed)
{
	if (count <= 0 || count > 16)
		return 0;
	const int residual_nd = ccv_nnc_tensor_nd(residual.dim);
	if (residual_nd < 2 || residual.dim[residual_nd - 2] != count || residual.dim[residual_nd - 1] <= 0)
		return 0;
	const int hidden = residual.dim[residual_nd - 1];
	const int mix_dim = 2 * count + count * count;
	if (ccv_nnc_tensor_count(projection) != (size_t)mix_dim * count * hidden || ccv_nnc_tensor_count(scale) != 3 || ccv_nnc_tensor_count(base) != mix_dim || ccv_nnc_tensor_count(norm_scale) != hidden)
		return 0;
	// Without an incoming pre-mix, the mix collapses with the pre it computes.
	if (incoming_pre && (!_ccv_nnc_hyper_connection_prefix_matches(residual, 2, *incoming_pre, 1) || incoming_pre->dim[ccv_nnc_tensor_nd(incoming_pre->dim) - 1] != count))
		return 0;
	const int out_pre_nd = ccv_nnc_tensor_nd(pre.dim);
	const int post_nd = ccv_nnc_tensor_nd(post.dim);
	const int collapsed_nd = ccv_nnc_tensor_nd(collapsed.dim);
	if (!_ccv_nnc_hyper_connection_prefix_matches(residual, 2, pre, 1) || pre.dim[out_pre_nd - 1] != count)
		return 0;
	if (!_ccv_nnc_hyper_connection_prefix_matches(residual, 2, post, 1) || post.dim[post_nd - 1] != count)
		return 0;
	if (!_ccv_nnc_hyper_connection_combination_matches(residual, 2, combination, count))
		return 0;
	return _ccv_nnc_hyper_connection_prefix_matches(residual, 2, collapsed, 1) && collapsed.dim[collapsed_nd - 1] == hidden;
}

#endif
