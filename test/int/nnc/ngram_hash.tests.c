#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include "3rdparty/dsfmt/dSFMT.h"
#include <math.h>
#include <pthread.h>
#include <unistd.h>

TEST_SETUP()
{
	ccv_nnc_init();
}

// Qwen4-35B-A3B's n-gram table (layer 1's ple_embedding): bigrams then trigrams, 8 heads each.
static const int64_t qwen4_multipliers[3] = { 23703573157769ll, 20109073645365ll, 8052911324071ll };
static const int32_t qwen4_sizes[16] = {
	10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
	10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
};
static const int32_t qwen4_offsets[16] = {
	0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
	80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
};
#define QWEN4_EOS (248044)
#define QWEN4_VOCABULARY (248320)

// DeepSeek 4.1 Flash's Engram (DeepSeek4_1Engram.swift): layers 1 and 14, bigrams to 4-grams, 8 heads each.
static const int64_t deepseek_multipliers[2][4] = {
	{ 76632096046245ll, 4839876093313ll, 35959672319349ll, 73987337458391ll },
	{ 67716810739261ll, 51510806800915ll, 30921347202721ll, 82619226485591ll },
};
static const int32_t deepseek_primes[2][24] = {
	{
		16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
		16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
		16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
	},
	{
		16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
		16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
		16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
	},
};
#define DEEPSEEK_VOCABULARY (129280)
#define DEEPSEEK_COMPRESSED_VOCABULARY (99092)
#define DEEPSEEK_PAD (2)

static void _deepseek_offsets(int32_t offsets[2][24])
{
	int l, h;
	for (l = 0; l < 2; l++)
	{
		int32_t offset = 0;
		for (h = 0; h < 24; h++)
		{
			offsets[l][h] = offset;
			offset += deepseek_primes[l][h];
		}
	}
}

static int32_t* _deepseek_token_map(void)
{
	// A stand-in for the vocabulary compression: any map into the compressed vocabulary hashes the same way.
	int32_t* const token_map = (int32_t*)ccmalloc(sizeof(int32_t) * DEEPSEEK_VOCABULARY);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 7);
	int i;
	for (i = 0; i < DEEPSEEK_VOCABULARY; i++)
		token_map[i] = (int32_t)(dsfmt_genrand_open_close(&dsfmt) * DEEPSEEK_COMPRESSED_VOCABULARY) % DEEPSEEK_COMPRESSED_VOCABULARY;
	return token_map;
}

typedef struct {
	int L;
	int ngram;
	int heads_per_ngram;
	int eos;
	int state_checkpoint_count;
	int vocabulary; // 0 without a token map.
	int multipliers_2d; // Multipliers [L, ngram] rather than [ngram], so the rows are [L, T, heads].
	const int64_t* multipliers;
	const int32_t* sizes;
	const int32_t* offsets;
	const int32_t* token_map;
} ngram_hash_setup_t;

// Each head's row as the hash is defined, head by head: raw holds the ngram - 1 context tokens, then the T tokens.
static void _ngram_hash_expected(const ngram_hash_setup_t* const s, const int32_t* const raw, const int T, int32_t* const rows)
{
	const int heads = (s->ngram - 1) * s->heads_per_ngram;
	int l, t, h, g;
	for (l = 0; l < s->L; l++)
		for (t = 0; t < T; t++)
			for (h = 0; h < heads; h++)
			{
				const int g_head = h / s->heads_per_ngram + 1;
				const int position = s->ngram - 1 + t;
				const uint64_t* const m = (const uint64_t*)s->multipliers + l * s->ngram;
				const int32_t token = raw[position];
				uint64_t hash = (uint64_t)(uint32_t)(s->token_map ? s->token_map[token] : token) * m[0];
				int ended = 0;
				for (g = 1; g <= g_head; g++)
				{
					const int32_t previous = s->eos >= 0 && ended ? s->eos : raw[position - g];
					hash ^= (uint64_t)(uint32_t)(s->token_map ? s->token_map[previous] : previous) * m[g];
					if (s->eos >= 0 && previous == s->eos)
						ended = 1;
				}
				rows[(l * T + t) * heads + h] = (int32_t)(hash % (uint32_t)s->sizes[l * heads + h] + (uint32_t)s->offsets[l * heads + h]);
			}
}

// DeepSeek4_1EngramHash in DeepSeek4_1Engram.swift: fewer than 4 previous tokens read as the pad token's
// compressed id, and the values are [T, layers, columns].
static void _deepseek_engram_hash_swift(const int32_t* const previous, const int previous_count, const int32_t* const tokens, const int T, const int32_t* const token_map, int32_t* const values)
{
	int32_t offsets[2][24];
	_deepseek_offsets(offsets);
	uint64_t* const compressed = (uint64_t*)ccmalloc(sizeof(uint64_t) * (previous_count + T));
	int i, token, layer, lookback, head;
	for (i = 0; i < previous_count + T; i++)
		compressed[i] = (uint64_t)token_map[i < previous_count ? previous[i] : tokens[i - previous_count]];
	const uint64_t pad = (uint64_t)token_map[DEEPSEEK_PAD];
	for (token = 0; token < T; token++)
	{
		const int position = previous_count + token;
		for (layer = 0; layer < 2; layer++)
		{
			uint64_t rolling = compressed[position] * (uint64_t)deepseek_multipliers[layer][0];
			for (lookback = 1; lookback < 4; lookback++)
			{
				const uint64_t prior = position >= lookback ? compressed[position - lookback] : pad;
				rolling ^= prior * (uint64_t)deepseek_multipliers[layer][lookback];
				for (head = 0; head < 8; head++)
				{
					const int column = (lookback - 1) * 8 + head;
					values[(token * 2 + layer) * 24 + column] = (int32_t)(rolling % (uint64_t)deepseek_primes[layer][column] + (uint64_t)offsets[layer][column]);
				}
			}
		}
	}
	ccfree(compressed);
}

static ccv_nnc_tensor_t* _gpu_copy(ccv_nnc_tensor_t* const host)
{
	ccv_nnc_tensor_param_t params = host->info;
	params.type = (params.type & ~CCV_TENSOR_CPU_MEMORY) | CCV_TENSOR_GPU_MEMORY;
	CCV_TENSOR_SET_DEVICE_ID(params.type, 0);
	ccv_nnc_tensor_t* const gpu = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(host), TENSOR_LIST(gpu), 0);
	return gpu;
}

static ccv_nnc_tensor_t* _host_copy(ccv_nnc_tensor_t* const gpu)
{
	ccv_nnc_tensor_param_t params = gpu->info;
	params.type = (params.type & ~CCV_TENSOR_GPU_MEMORY) | CCV_TENSOR_CPU_MEMORY;
	ccv_nnc_tensor_t* const host = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(gpu), TENSOR_LIST(host), 0);
	return host;
}

// The hash parameters on the host: multipliers, sizes, offsets and the token map, if any.
static void _ngram_hash_parameters(const ngram_hash_setup_t* const s, ccv_nnc_tensor_t** const parameters)
{
	const int heads = (s->ngram - 1) * s->heads_per_ngram;
	parameters[0] = s->multipliers_2d ? ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(64S, s->L, s->ngram), 0) : ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(64S, s->ngram), 0);
	memcpy(parameters[0]->data.i64, s->multipliers, sizeof(int64_t) * s->L * s->ngram);
	parameters[1] = s->multipliers_2d ? ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, s->L, heads), 0) : ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, heads), 0);
	memcpy(parameters[1]->data.i32, s->sizes, sizeof(int32_t) * s->L * heads);
	parameters[2] = s->multipliers_2d ? ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, s->L, heads), 0) : ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, heads), 0);
	memcpy(parameters[2]->data.i32, s->offsets, sizeof(int32_t) * s->L * heads);
	parameters[3] = 0;
	if (s->token_map)
	{
		parameters[3] = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, s->vocabulary), 0);
		memcpy(parameters[3]->data.i32, s->token_map, sizeof(int32_t) * s->vocabulary);
	}
}

static ccv_nnc_cmd_t _ngram_hash_cmd(const ngram_hash_setup_t* const s)
{
	return CMD_NGRAM_HASH_FORWARD(s->ngram, s->heads_per_ngram, s->eos, s->state_checkpoint_count);
}

// The rows and the next context on the CPU and on the GPU against the definition.
static void _ngram_hash_compare(char* __case_name__, int* __case_result__, const ngram_hash_setup_t* const s, const int32_t* const raw, const int T)
{
	const int heads = (s->ngram - 1) * s->heads_per_ngram;
	const int context_length = s->ngram - 1 + s->state_checkpoint_count;
	int32_t* const expected = (int32_t*)ccmalloc(sizeof(int32_t) * s->L * T * heads);
	_ngram_hash_expected(s, raw, T, expected);
	ccv_nnc_tensor_t* const hcontext = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, s->ngram - 1), 0);
	memcpy(hcontext->data.i32, raw, sizeof(int32_t) * (s->ngram - 1));
	ccv_nnc_tensor_t* const htokens = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, T), 0);
	memcpy(htokens->data.i32, raw + s->ngram - 1, sizeof(int32_t) * T);
	ccv_nnc_tensor_t* hparameters[4];
	_ngram_hash_parameters(s, hparameters);
	ccv_nnc_tensor_t* const hrows = s->multipliers_2d ? ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, s->L, T, heads), 0) : ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, T, heads), 0);
	ccv_nnc_tensor_t* const hcontext_out = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, context_length), 0);
	ccv_nnc_tensor_t* hinputs[6] = { hcontext, htokens, hparameters[0], hparameters[1], hparameters[2], hparameters[3] };
	ccv_nnc_tensor_t* houtputs[2] = { hrows, hcontext_out };
	const int input_size = s->token_map ? 6 : 5;
	REQUIRE_EQ(ccv_nnc_cmd_exec(_ngram_hash_cmd(s), ccv_nnc_no_hint, 0, hinputs, input_size, houtputs, 2, 0), CCV_NNC_EXEC_SUCCESS, "CPU n-gram hash should execute");
	REQUIRE_ARRAY_EQ(int, hrows->data.i32, expected, s->L * T * heads, "CPU n-gram hash rows should match the definition (T %d, ngram %d)", T, s->ngram);
	REQUIRE_ARRAY_EQ(int, hcontext_out->data.i32, raw + T - s->state_checkpoint_count, context_length, "CPU next context should be the last positions (T %d)", T);
	ccv_nnc_tensor_t* ginputs[6];
	int i;
	for (i = 0; i < input_size; i++)
		ginputs[i] = _gpu_copy(hinputs[i]);
	ccv_nnc_tensor_t* const grows = s->multipliers_2d ? ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, s->L, T, heads), 0) : ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, T, heads), 0);
	ccv_nnc_tensor_t* const gcontext_out = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, context_length), 0);
	ccv_nnc_tensor_t* goutputs[2] = { grows, gcontext_out };
	REQUIRE_EQ(ccv_nnc_cmd_exec(_ngram_hash_cmd(s), ccv_nnc_no_hint, 0, ginputs, input_size, goutputs, 2, 0), CCV_NNC_EXEC_SUCCESS, "GPU n-gram hash should execute");
	ccv_nnc_tensor_t* const rows = _host_copy(grows);
	ccv_nnc_tensor_t* const context_out = _host_copy(gcontext_out);
	REQUIRE_ARRAY_EQ(int, rows->data.i32, expected, s->L * T * heads, "GPU n-gram hash rows should match the definition (T %d, ngram %d)", T, s->ngram);
	REQUIRE_ARRAY_EQ(int, context_out->data.i32, raw + T - s->state_checkpoint_count, context_length, "GPU next context should be the last positions (T %d)", T);
	// Without the next context, the rows are the same.
	REQUIRE_EQ(ccv_nnc_cmd_exec(_ngram_hash_cmd(s), ccv_nnc_no_hint, 0, ginputs, input_size, goutputs, 1, 0), CCV_NNC_EXEC_SUCCESS, "GPU n-gram hash without the next context should execute");
	ccv_nnc_tensor_t* const rows_only = _host_copy(grows);
	REQUIRE_ARRAY_EQ(int, rows_only->data.i32, expected, s->L * T * heads, "GPU n-gram hash rows without the next context should match (T %d)", T);
	for (i = 0; i < input_size; i++)
		ccv_nnc_tensor_free(ginputs[i]);
	for (i = 0; i < 4; i++)
		if (hparameters[i])
			ccv_nnc_tensor_free(hparameters[i]);
	ccv_nnc_tensor_free(hcontext);
	ccv_nnc_tensor_free(htokens);
	ccv_nnc_tensor_free(hrows);
	ccv_nnc_tensor_free(hcontext_out);
	ccv_nnc_tensor_free(grows);
	ccv_nnc_tensor_free(gcontext_out);
	ccv_nnc_tensor_free(rows);
	ccv_nnc_tensor_free(context_out);
	ccv_nnc_tensor_free(rows_only);
	ccfree(expected);
}

static int32_t* _random_tokens(const int count, const int vocabulary, const int seed)
{
	int32_t* const raw = (int32_t*)ccmalloc(sizeof(int32_t) * count);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, seed);
	int i;
	for (i = 0; i < count; i++)
		raw[i] = (int32_t)(dsfmt_genrand_open_close(&dsfmt) * vocabulary) % vocabulary;
	return raw;
}

TEST_CASE("n-gram hash of qwen4 with end of sequence tokens")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_MPS));
	const ngram_hash_setup_t s = {
		.L = 1, .ngram = 3, .heads_per_ngram = 8, .eos = QWEN4_EOS,
		.multipliers = qwen4_multipliers, .sizes = qwen4_sizes, .offsets = qwen4_offsets,
	};
	const int Ts[] = { 1, 7, 515 };
	int i;
	for (i = 0; i < 3; i++)
	{
		const int T = Ts[i];
		int32_t* const raw = _random_tokens(T + 2, QWEN4_VOCABULARY, 1 + i);
		// An end of sequence in the context and among the tokens, then a decoded token right after one.
		raw[0] = QWEN4_EOS;
		if (T > 3)
			raw[2 + 2] = QWEN4_EOS;
		if (T == 1)
			raw[1] = QWEN4_EOS;
		_ngram_hash_compare(__case_name__, __case_result__, &s, raw, T);
		ccfree(raw);
	}
	// Multipliers [1, ngram] give rows [1, T, heads].
	ngram_hash_setup_t layered = s;
	layered.multipliers_2d = 1;
	int32_t* const raw = _random_tokens(9, QWEN4_VOCABULARY, 11);
	raw[3] = QWEN4_EOS;
	_ngram_hash_compare(__case_name__, __case_result__, &layered, raw, 7);
	ccfree(raw);
}

TEST_CASE("n-gram hash of deepseek engram layers with a token map")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_MPS));
	int32_t offsets[2][24];
	_deepseek_offsets(offsets);
	int32_t* const token_map = _deepseek_token_map();
	const ngram_hash_setup_t s = {
		.L = 2, .ngram = 4, .heads_per_ngram = 8, .eos = -1, .vocabulary = DEEPSEEK_VOCABULARY, .multipliers_2d = 1,
		.multipliers = &deepseek_multipliers[0][0], .sizes = &deepseek_primes[0][0], .offsets = &offsets[0][0], .token_map = token_map,
	};
	const int Ts[] = { 1, 6, 515 };
	int i, l, t, c;
	for (i = 0; i < 3; i++)
	{
		const int T = Ts[i];
		int32_t* const raw = _random_tokens(T + 3, DEEPSEEK_VOCABULARY, 21 + i);
		_ngram_hash_compare(__case_name__, __case_result__, &s, raw, T);
		// The Swift reference reads the context as its previous tokens, and at the start of a sequence pads the
		// context with the pad token: its rows are the same, in [T, layers, columns].
		int32_t* const swift = (int32_t*)ccmalloc(sizeof(int32_t) * T * 2 * 24);
		int32_t* const expected = (int32_t*)ccmalloc(sizeof(int32_t) * 2 * T * 24);
		int start;
		for (start = 0; start < 2; start++)
		{
			if (start)
				raw[0] = raw[1] = raw[2] = DEEPSEEK_PAD;
			_deepseek_engram_hash_swift(raw + (start ? 3 : 0), start ? 0 : 3, raw + 3, T, token_map, swift);
			_ngram_hash_expected(&s, raw, T, expected);
			int match = 1;
			for (l = 0; l < 2; l++)
				for (t = 0; t < T; t++)
					for (c = 0; c < 24; c++)
						match = match && expected[(l * T + t) * 24 + c] == swift[(t * 2 + l) * 24 + c];
			REQUIRE(match, "DeepSeek rows [L, T, heads] should match DeepSeek4_1EngramHash (T %d, start %d)", T, start);
		}
		_ngram_hash_compare(__case_name__, __case_result__, &s, raw, T);
		ccfree(swift);
		ccfree(expected);
		ccfree(raw);
	}
	ccfree(token_map);
}

TEST_CASE("n-gram hash keeps the context before each of the last tokens")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_MPS));
	int32_t offsets[2][24];
	_deepseek_offsets(offsets);
	int32_t* const token_map = _deepseek_token_map();
	// A verify chunk of 6 tokens keeps 3 + 5 positions; a prefill chunk keeps 3.
	ngram_hash_setup_t s = {
		.L = 2, .ngram = 4, .heads_per_ngram = 8, .eos = -1, .state_checkpoint_count = 5, .vocabulary = DEEPSEEK_VOCABULARY, .multipliers_2d = 1,
		.multipliers = &deepseek_multipliers[0][0], .sizes = &deepseek_primes[0][0], .offsets = &offsets[0][0], .token_map = token_map,
	};
	const int T = 6;
	int32_t* const raw = _random_tokens(3 + T + 1, DEEPSEEK_VOCABULARY, 31);
	_ngram_hash_compare(__case_name__, __case_result__, &s, raw, T);
	// Every accepted count takes the next context as a slice of the kept positions, here a view into the GPU
	// tensor: hashing the token after the accepted ones with it gives the rows a longer chunk gives.
	ccv_nnc_tensor_t* hcontext = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 3), 0);
	memcpy(hcontext->data.i32, raw, sizeof(int32_t) * 3);
	ccv_nnc_tensor_t* htokens = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, T), 0);
	memcpy(htokens->data.i32, raw + 3, sizeof(int32_t) * T);
	ccv_nnc_tensor_t* hparameters[4];
	_ngram_hash_parameters(&s, hparameters);
	ccv_nnc_tensor_t* const context = _gpu_copy(hcontext);
	ccv_nnc_tensor_t* const tokens = _gpu_copy(htokens);
	ccv_nnc_tensor_t* parameters[4];
	int i;
	for (i = 0; i < 4; i++)
		parameters[i] = _gpu_copy(hparameters[i]);
	ccv_nnc_tensor_t* const rows = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2, T, 24), 0);
	ccv_nnc_tensor_t* const kept = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 3 + 5), 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(4, 8, -1, 5), ccv_nnc_no_hint, 0, TENSOR_LIST(context, tokens, parameters[0], parameters[1], parameters[2], parameters[3]), TENSOR_LIST(rows, kept), 0), CCV_NNC_EXEC_SUCCESS, "GPU verify chunk should execute");
	s.state_checkpoint_count = 0;
	int accepted;
	for (accepted = 1; accepted <= T; accepted++)
	{
		int ofs[CCV_NNC_MAX_DIM_ALLOC] = { accepted - 1 };
		int stride[CCV_NNC_MAX_DIM_ALLOC] = { 1 };
		ccv_nnc_tensor_view_t* const next_context = ccv_nnc_tensor_view_new(kept, GPU_TENSOR_NHWC(000, 32S, 3), ofs, stride);
		ccv_nnc_tensor_t* const host_context = _host_copy((ccv_nnc_tensor_t*)next_context);
		REQUIRE_ARRAY_EQ(int, host_context->data.i32, raw + accepted, 3, "the context after %d accepted tokens should be the 3 tokens before the next", accepted);
		ccv_nnc_tensor_t* const next_token = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 1), 0);
		ccv_nnc_tensor_t* const htoken = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 1), 0);
		htoken->data.i32[0] = raw[3 + accepted];
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(htoken), TENSOR_LIST(next_token), 0);
		ccv_nnc_tensor_t* const next_rows = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2, 1, 24), 0);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(4, 8, -1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)next_context, next_token, parameters[0], parameters[1], parameters[2], parameters[3]), TENSOR_LIST(next_rows), 0), CCV_NNC_EXEC_SUCCESS, "GPU hash of the token after %d accepted should execute", accepted);
		ccv_nnc_tensor_t* const host_rows = _host_copy(next_rows);
		int32_t expected[2 * 24];
		_ngram_hash_expected(&s, raw + accepted, 1, expected);
		REQUIRE_ARRAY_EQ(int, host_rows->data.i32, expected, 2 * 24, "the rows after %d accepted tokens should match", accepted);
		ccv_nnc_tensor_view_free(next_context);
		ccv_nnc_tensor_free(host_context);
		ccv_nnc_tensor_free(next_token);
		ccv_nnc_tensor_free(htoken);
		ccv_nnc_tensor_free(next_rows);
		ccv_nnc_tensor_free(host_rows);
	}
	// A prefill chunk keeps the last 3.
	ccfree(raw);
	int32_t* const prefill = _random_tokens(3 + 515, DEEPSEEK_VOCABULARY, 32);
	_ngram_hash_compare(__case_name__, __case_result__, &s, prefill, 515);
	ccfree(prefill);
	for (i = 0; i < 4; i++)
	{
		ccv_nnc_tensor_free(hparameters[i]);
		ccv_nnc_tensor_free(parameters[i]);
	}
	ccv_nnc_tensor_free(hcontext);
	ccv_nnc_tensor_free(htokens);
	ccv_nnc_tensor_free(context);
	ccv_nnc_tensor_free(tokens);
	ccv_nnc_tensor_free(rows);
	ccv_nnc_tensor_free(kept);
	ccfree(token_map);
}

TEST_CASE("n-gram hash chains its next context through decode steps on a stream")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_MPS));
	int32_t offsets[2][24];
	_deepseek_offsets(offsets);
	int32_t* const token_map = _deepseek_token_map();
	const ngram_hash_setup_t s = {
		.L = 2, .ngram = 4, .heads_per_ngram = 8, .eos = -1, .vocabulary = DEEPSEEK_VOCABULARY, .multipliers_2d = 1,
		.multipliers = &deepseek_multipliers[0][0], .sizes = &deepseek_primes[0][0], .offsets = &offsets[0][0], .token_map = token_map,
	};
	enum { steps = 12 };
	int32_t* const raw = _random_tokens(3 + steps, DEEPSEEK_VOCABULARY, 41);
	int32_t* const expected = (int32_t*)ccmalloc(sizeof(int32_t) * 2 * steps * 24);
	_ngram_hash_expected(&s, raw, steps, expected);
	ccv_nnc_tensor_t* hparameters[4];
	_ngram_hash_parameters(&s, hparameters);
	ccv_nnc_tensor_t* parameters[4];
	int i, k, l;
	for (i = 0; i < 4; i++)
		parameters[i] = _gpu_copy(hparameters[i]);
	ccv_nnc_tensor_t* const hcontext = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 3), 0);
	memcpy(hcontext->data.i32, raw, sizeof(int32_t) * 3);
	// Each step reads the previous step's next context; only the tokens come from the host, uploaded before.
	ccv_nnc_tensor_t* contexts[2] = { _gpu_copy(hcontext), ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 3), 0) };
	ccv_nnc_tensor_t* tokens[steps];
	ccv_nnc_tensor_t* rows[steps];
	ccv_nnc_tensor_t* const htoken = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 1), 0);
	for (k = 0; k < steps; k++)
	{
		htoken->data.i32[0] = raw[3 + k];
		tokens[k] = _gpu_copy(htoken);
		rows[k] = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2, 1, 24), 0);
	}
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	for (k = 0; k < steps; k++)
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(4, 8, -1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(contexts[k & 1], tokens[k], parameters[0], parameters[1], parameters[2], parameters[3]), TENSOR_LIST(rows[k], contexts[(k + 1) & 1]), stream), CCV_NNC_EXEC_SUCCESS, "decode step %d should encode", k);
	ccv_nnc_stream_context_wait(stream);
	ccv_nnc_stream_context_free(stream);
	for (k = 0; k < steps; k++)
	{
		ccv_nnc_tensor_t* const host_rows = _host_copy(rows[k]);
		int match = 1;
		for (l = 0; l < 2; l++)
			for (i = 0; i < 24; i++)
				match = match && host_rows->data.i32[l * 24 + i] == expected[(l * steps + k) * 24 + i];
		REQUIRE(match, "decode step %d should match the rows of the whole chunk", k);
		ccv_nnc_tensor_free(host_rows);
		ccv_nnc_tensor_free(tokens[k]);
		ccv_nnc_tensor_free(rows[k]);
	}
	ccv_nnc_tensor_t* const last_context = _host_copy(contexts[steps & 1]);
	REQUIRE_ARRAY_EQ(int, last_context->data.i32, raw + steps, 3, "the context after the last step should be its last 3 tokens");
	ccv_nnc_tensor_free(last_context);
	for (i = 0; i < 4; i++)
	{
		ccv_nnc_tensor_free(hparameters[i]);
		ccv_nnc_tensor_free(parameters[i]);
	}
	ccv_nnc_tensor_free(contexts[0]);
	ccv_nnc_tensor_free(contexts[1]);
	ccv_nnc_tensor_free(hcontext);
	ccv_nnc_tensor_free(htoken);
	ccfree(expected);
	ccfree(raw);
	ccfree(token_map);
}

TEST_CASE("n-gram hash rejects invalid inputs")
{
	const ngram_hash_setup_t s = {
		.L = 1, .ngram = 3, .heads_per_ngram = 8, .eos = QWEN4_EOS,
		.multipliers = qwen4_multipliers, .sizes = qwen4_sizes, .offsets = qwen4_offsets,
	};
	ccv_nnc_tensor_t* hparameters[4];
	_ngram_hash_parameters(&s, hparameters);
	ccv_nnc_tensor_t* const hcontext = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 2), 0);
	hcontext->data.i32[0] = 5;
	hcontext->data.i32[1] = 6;
	ccv_nnc_tensor_t* const htokens = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 2), 0);
	htokens->data.i32[0] = 7;
	htokens->data.i32[1] = 8;
	ccv_nnc_tensor_t* const hrows = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 2, 16), 0);
	ccv_nnc_tensor_t* const hcontext_out = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 2), 0);
	// A head without rows.
	hparameters[1]->data.i32[3] = 0;
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(3, 8, QWEN4_EOS, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(hcontext, htokens, hparameters[0], hparameters[1], hparameters[2]), TENSOR_LIST(hrows), 0), CCV_NNC_EXEC_INVALID, "CPU should reject a zero table size");
	hparameters[1]->data.i32[3] = qwen4_sizes[3];
	// More kept positions than tokens.
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(3, 8, QWEN4_EOS, 3), ccv_nnc_no_hint, 0, TENSOR_LIST(hcontext, htokens, hparameters[0], hparameters[1], hparameters[2]), TENSOR_LIST(hrows, hcontext_out), 0), CCV_NNC_EXEC_INVALID, "CPU should reject more kept positions than tokens");
	// A token outside the token map.
	ccv_nnc_tensor_t* const htoken_map = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 8), 0);
	int i;
	for (i = 0; i < 8; i++)
		htoken_map->data.i32[i] = 7 - i;
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(3, 8, -1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(hcontext, htokens, hparameters[0], hparameters[1], hparameters[2], htoken_map), TENSOR_LIST(hrows), 0), CCV_NNC_EXEC_INVALID, "CPU should reject a token past the token map");
	// The next context over the context.
	ccv_nnc_tensor_t aliased = ccv_nnc_tensor(hcontext->data.i32, CPU_TENSOR_NHWC(32S, 2), 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(3, 8, QWEN4_EOS, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(hcontext, htokens, hparameters[0], hparameters[1], hparameters[2]), TENSOR_LIST(hrows, &aliased), 0), CCV_NNC_EXEC_INVALID, "CPU should reject a next context over the context");
	if (ccv_nnc_cmd_ok(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_MPS))
	{
		ccv_nnc_tensor_t* const context = _gpu_copy(hcontext);
		ccv_nnc_tensor_t* const tokens = _gpu_copy(htokens);
		ccv_nnc_tensor_t* parameters[3];
		for (i = 0; i < 3; i++)
			parameters[i] = _gpu_copy(hparameters[i]);
		ccv_nnc_tensor_t* const rows = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2, 16), 0);
		// Multipliers that do not start on an 8-byte boundary.
		ccv_nnc_tensor_t* const wide = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 8), 0);
		int ofs[CCV_NNC_MAX_DIM_ALLOC] = { 1 };
		int stride[CCV_NNC_MAX_DIM_ALLOC] = { 1 };
		ccv_nnc_tensor_view_t* const misaligned = ccv_nnc_tensor_view_new(wide, GPU_TENSOR_NHWC(000, 32S, 6), ofs, stride);
		misaligned->info.datatype = CCV_64S;
		misaligned->info.dim[0] = 3;
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(3, 8, QWEN4_EOS, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(context, tokens, (ccv_nnc_tensor_t*)misaligned, parameters[1], parameters[2]), TENSOR_LIST(rows), 0), CCV_NNC_EXEC_INVALID, "GPU should reject misaligned multipliers");
		// The next context over the context.
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(3, 8, QWEN4_EOS, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(context, tokens, parameters[0], parameters[1], parameters[2]), TENSOR_LIST(rows, context), 0), CCV_NNC_EXEC_INVALID, "GPU should reject a next context over the context");
		// A zero table size on the GPU takes the head's first row rather than divide by zero.
		ccv_nnc_tensor_t* const hzero = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 16), 0);
		memcpy(hzero->data.i32, qwen4_sizes, sizeof(qwen4_sizes));
		hzero->data.i32[3] = 0;
		ccv_nnc_tensor_t* const zero = _gpu_copy(hzero);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(3, 8, QWEN4_EOS, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(context, tokens, parameters[0], zero, parameters[2]), TENSOR_LIST(rows), 0), CCV_NNC_EXEC_SUCCESS, "GPU should hash with a zero table size");
		ccv_nnc_tensor_t* const host_rows = _host_copy(rows);
		REQUIRE_EQ(host_rows->data.i32[3], qwen4_offsets[3], "a head without rows should take its first row");
		REQUIRE_EQ(host_rows->data.i32[16 + 3], qwen4_offsets[3], "a head without rows should take its first row");
		ccv_nnc_tensor_free(host_rows);
		ccv_nnc_tensor_free(hzero);
		ccv_nnc_tensor_free(zero);
		ccv_nnc_tensor_view_free(misaligned);
		ccv_nnc_tensor_free(wide);
		ccv_nnc_tensor_free(rows);
		for (i = 0; i < 3; i++)
			ccv_nnc_tensor_free(parameters[i]);
		ccv_nnc_tensor_free(context);
		ccv_nnc_tensor_free(tokens);
	}
	for (i = 0; i < 3; i++)
		ccv_nnc_tensor_free(hparameters[i]);
	ccv_nnc_tensor_free(htoken_map);
	ccv_nnc_tensor_free(hcontext);
	ccv_nnc_tensor_free(htokens);
	ccv_nnc_tensor_free(hrows);
	ccv_nnc_tensor_free(hcontext_out);
}

TEST_CASE("n-gram hash of no tokens writes no rows and keeps the context")
{
	const ngram_hash_setup_t s = {
		.L = 1, .ngram = 3, .heads_per_ngram = 8, .eos = QWEN4_EOS,
		.multipliers = qwen4_multipliers, .sizes = qwen4_sizes, .offsets = qwen4_offsets,
	};
	ccv_nnc_tensor_t* hparameters[4];
	_ngram_hash_parameters(&s, hparameters);
	ccv_nnc_tensor_t* const hcontext = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 2), 0);
	hcontext->data.i32[0] = 5;
	hcontext->data.i32[1] = 6;
	ccv_nnc_tensor_t* const htokens = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 0), 0);
	const ccv_nnc_cmd_t cmd = CMD_NGRAM_HASH_FORWARD(3, 8, QWEN4_EOS, 0);
	// Multipliers [ngram] and [L, ngram] both infer rows without dimensions.
	ccv_nnc_tensor_param_t input_params[] = { hcontext->info, htokens->info, hparameters[0]->info, hparameters[1]->info, hparameters[2]->info };
	ccv_nnc_tensor_param_t output_params[2];
	ccv_nnc_hint_tensor_auto(cmd, input_params, 5, ccv_nnc_no_hint, output_params, 2);
	REQUIRE_EQ(ccv_nnc_tensor_count(output_params[0]), 0, "no tokens should infer no rows");
	REQUIRE_EQ(ccv_nnc_tensor_count(output_params[1]), 2, "no tokens should infer the whole next context");
	input_params[2] = CPU_TENSOR_NHWC(64S, 2, 3);
	ccv_nnc_tensor_param_t layered_params[2];
	ccv_nnc_hint_tensor_auto(cmd, input_params, 5, ccv_nnc_no_hint, layered_params, 2);
	REQUIRE_EQ(ccv_nnc_tensor_count(layered_params[0]), 0, "no tokens should infer no rows for each layer");
	ccv_nnc_tensor_t* const hrows = ccv_nnc_tensor_new(0, output_params[0], 0);
	ccv_nnc_tensor_t* const hcontext_out = ccv_nnc_tensor_new(0, output_params[1], 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(hcontext, htokens, hparameters[0], hparameters[1], hparameters[2]), TENSOR_LIST(hrows, hcontext_out), 0), CCV_NNC_EXEC_SUCCESS, "CPU should hash no tokens");
	REQUIRE_ARRAY_EQ(int32_t, hcontext_out->data.i32, hcontext->data.i32, 2, "CPU should keep the context");
	if (ccv_nnc_cmd_ok(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_MPS))
	{
		ccv_nnc_tensor_t* const context = _gpu_copy(hcontext);
		ccv_nnc_tensor_t* const tokens = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 0), 0);
		ccv_nnc_tensor_t* const rows = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 0), 0);
		ccv_nnc_tensor_t* parameters[3];
		int i;
		for (i = 0; i < 3; i++)
			parameters[i] = _gpu_copy(hparameters[i]);
		ccv_nnc_tensor_t* const hunset = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 2), 0);
		hunset->data.i32[0] = hunset->data.i32[1] = -1;
		ccv_nnc_tensor_t* const context_out = _gpu_copy(hunset);
		ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
		int pass;
		for (pass = 0; pass < 2; pass++)
		{
			ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hunset), TENSOR_LIST(context_out), 0);
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(context, tokens, parameters[0], parameters[1], parameters[2]), TENSOR_LIST(rows, context_out), pass ? stream : 0), CCV_NNC_EXEC_SUCCESS, "GPU should hash no tokens");
			if (pass)
				ccv_nnc_stream_context_wait(stream);
			ccv_nnc_tensor_t* const out = _host_copy(context_out);
			REQUIRE_ARRAY_EQ(int32_t, out->data.i32, hcontext->data.i32, 2, "GPU should keep the context (%s)", pass ? "on a stream" : "without a stream");
			ccv_nnc_tensor_free(out);
		}
		ccv_nnc_stream_context_free(stream);
		ccv_nnc_tensor_free(hunset);
		ccv_nnc_tensor_free(context_out);
		for (i = 0; i < 3; i++)
			ccv_nnc_tensor_free(parameters[i]);
		ccv_nnc_tensor_free(context);
		ccv_nnc_tensor_free(tokens);
		ccv_nnc_tensor_free(rows);
	}
	int i;
	for (i = 0; i < 3; i++)
		ccv_nnc_tensor_free(hparameters[i]);
	ccv_nnc_tensor_free(hcontext);
	ccv_nnc_tensor_free(htokens);
	ccv_nnc_tensor_free(hrows);
	ccv_nnc_tensor_free(hcontext_out);
}

// FP8_E4M3 in DeepSeek4_1Engram.swift, the values DeepSeek4_1EngramReader scales.
static const float deepseek_e4m3[256] = {
	0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
	0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
	0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
	0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
	0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
	0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
	0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
	1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
	2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
	4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
	8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
	16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
	32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
	64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
	128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
	256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, NAN,
	-0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
	-0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
	-0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
	-0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
	-0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
	-0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
	-0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
	-1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
	-2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
	-4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
	-8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
	-16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
	-32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
	-64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
	-128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
	-256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, NAN,
};

static uint32_t _f32_bits(const float value)
{
	uint32_t bits;
	memcpy(&bits, &value, sizeof(bits));
	return bits;
}

static float _f32_from_bits(const uint32_t bits)
{
	float value;
	memcpy(&value, &bits, sizeof(value));
	return value;
}

// DeepSeek4_1EngramReader's value: the E4M3 value times the scale 2^(scale - 127) in FP32 (2^-127 for 0), with
// one quiet NaN for each NaN, which the reader rejects.
static uint32_t _engram_f32(const uint8_t value, const uint8_t scale)
{
	const float e4m3 = deepseek_e4m3[value];
	if (scale == 255 || isnan(e4m3))
		return 0x7fc00000u;
	return _f32_bits(e4m3 * _f32_from_bits(scale ? (uint32_t)scale << 23 : 0x00400000u));
}

// Swift's Float16(Float) rounds to nearest even; so does the conversion on arm64.
static uint16_t _engram_f16(const uint32_t bits)
{
	if ((bits & 0x7fffffffu) > 0x7f800000u)
		return 0x7e00u;
#ifdef __aarch64__
	const _Float16 half = (_Float16)_f32_from_bits(bits);
	uint16_t half_bits;
	memcpy(&half_bits, &half, sizeof(half_bits));
	return half_bits;
#else
	const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
	const double magnitude = fabs((double)_f32_from_bits(bits));
	if (magnitude >= 65520)
		return sign | 0x7c00u;
	// Count in units of the spacing at the value's binade, then round to nearest even.
	int exponent;
	frexp(magnitude, &exponent);
	const double unit = ldexp(1, (exponent - 1 < -14 ? -14 : exponent - 1) - 10);
	const double units = magnitude / unit;
	double rounded = floor(units);
	if (units - rounded > 0.5 || (units - rounded == 0.5 && fmod(rounded, 2) != 0))
		rounded += 1;
	const double value = rounded * unit;
	if (value == 0)
		return sign;
	frexp(value, &exponent);
	if (exponent - 1 < -14)
		return sign | (uint16_t)(value / ldexp(1, -24));
	return sign | (uint16_t)((exponent - 1 + 15) << 10) | (uint16_t)(value / ldexp(1, exponent - 1 - 10) - 1024);
#endif
}

static uint16_t _engram_bf16(const uint32_t bits)
{
	if ((bits & 0x7fffffffu) > 0x7f800000u)
		return 0x7fc0u;
	return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

// Bit for bit, so NaNs and signed zeros count; the first difference is at first.
static int _bits_differ(const void* const a, const void* const b, const size_t count, const size_t size, size_t* const first)
{
	size_t i;
	*first = 0;
	for (i = 0; i < count; i++)
		if (memcmp((const uint8_t*)a + i * size, (const uint8_t*)b + i * size, size) != 0)
		{
			*first = i;
			return 1;
		}
	return 0;
}

static void _random_bytes(uint8_t* const bytes, const size_t count, const int seed)
{
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, seed);
	size_t i;
	for (i = 0; i < count; i++)
		bytes[i] = (uint8_t)(dsfmt_genrand_uint32(&dsfmt) >> 24);
}

// A table of Engram rows: random E4M3 values and scales around 2^0, as in a trained table.
static void _engram_table(uint8_t* const table, const size_t rows, const int head_dim, const int seed)
{
	const int row_bytes = head_dim + head_dim / 32;
	_random_bytes(table, rows * row_bytes, seed);
	size_t i;
	int j;
	for (i = 0; i < rows; i++)
		for (j = head_dim; j < row_bytes; j++)
			table[i * row_bytes + j] = 112 + table[i * row_bytes + j] % 24;
}

// The lookup on the CPU from htable and on the GPU from gtable, bit for bit.
static void _ngram_lookup_compare(char* __case_name__, int* __case_result__, ccv_nnc_tensor_t* const htable, ccv_nnc_tensor_t* const gtable, const int32_t* const row_ids, const int N, const int head_dim, const int cache_rows, const int datatype, ccv_nnc_stream_context_t* const stream)
{
	ccv_nnc_tensor_t* const hrows = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, N), 0);
	memcpy(hrows->data.i32, row_ids, sizeof(int32_t) * N);
	ccv_nnc_tensor_param_t output_params = CPU_TENSOR_NHWC(32F, N, head_dim);
	output_params.datatype = datatype;
	ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, output_params, 0);
	const ccv_nnc_cmd_t cmd = CMD_NGRAM_LOOKUP_FORWARD(head_dim, cache_rows);
	REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(htable, hrows), TENSOR_LIST(hout), 0), CCV_NNC_EXEC_SUCCESS, "CPU n-gram lookup should execute");
	ccv_nnc_tensor_t* const grows = _gpu_copy(hrows);
	output_params.type = CCV_TENSOR_GPU_MEMORY | 000;
	ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, output_params, 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST(gtable, grows), TENSOR_LIST(gout), stream), CCV_NNC_EXEC_SUCCESS, "GPU n-gram lookup should execute");
	if (stream)
		ccv_nnc_stream_context_wait(stream);
	ccv_nnc_tensor_t* const out = _host_copy(gout);
	size_t first;
	const size_t size = CCV_GET_DATA_TYPE_SIZE(datatype);
	REQUIRE(!_bits_differ(out->data.u8, hout->data.u8, (size_t)N * head_dim, size, &first), "GPU n-gram lookup should match the CPU bit for bit (N %d, cache %d, datatype %x, first difference at row %d)", N, cache_rows, datatype, (int)(first / head_dim));
	ccv_nnc_tensor_free(hrows);
	ccv_nnc_tensor_free(hout);
	ccv_nnc_tensor_free(grows);
	ccv_nnc_tensor_free(gout);
	ccv_nnc_tensor_free(out);
}

static int _write_file(const uint8_t* const data, const size_t size, const size_t mapped_size, char* const path);

// Runs a file-backed case with the caller waiting for the rows on the CPU instead of a kernel on the GPU.
static void _with_fast_fence_disabled(void (*const run)(char*, int*), char* __case_name__, int* __case_result__)
{
	const uint64_t old_flags = ccv_nnc_flags();
	ccv_nnc_enable_flag(CCV_NNC_DISABLE_MFA_NGRAM_LOOKUP_FAST_FENCE);
	run(__case_name__, __case_result__);
	ccv_nnc_disable_flag(CCV_NNC_DISABLE_MFA_NGRAM_LOOKUP_FAST_FENCE & ~old_flags);
}

TEST_CASE("n-gram lookup decodes every E4M3 value at every E8M0 scale as the engram reader does")
{
	enum { head_dim = 256, row_bytes = 264, table_rows = 256 + 64, N = table_rows + 8 };
	// Row s holds the 256 values with scale s in every block; the rows after mix random values and scales.
	ccv_nnc_tensor_t* const htable = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(8U, table_rows, row_bytes), 0);
	int i, j, k;
	for (i = 0; i < 256; i++)
		for (j = 0; j < row_bytes; j++)
			htable->data.u8[i * row_bytes + j] = j < head_dim ? j : i;
	_random_bytes(htable->data.u8 + 256 * row_bytes, 64 * row_bytes, 61);
	// Every row once in a shuffled order, then repeats and rows outside the table.
	int32_t row_ids[N];
	for (i = 0; i < table_rows; i++)
		row_ids[i] = (int32_t)((i * 97 + 13) % table_rows);
	const int32_t extra[8] = { 5, 5, -1, table_rows, INT32_MAX, INT32_MIN, 300, 0 };
	memcpy(row_ids + table_rows, extra, sizeof(extra));
	ccv_nnc_tensor_t* const hrows = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, N), 0);
	memcpy(hrows->data.i32, row_ids, sizeof(row_ids));
	const int mps = ccv_nnc_cmd_ok(CCV_NNC_NGRAM_LOOKUP_FORWARD, CCV_NNC_BACKEND_MPS);
	ccv_nnc_tensor_t* const gtable = mps ? _gpu_copy(htable) : 0;
	char path[] = "/tmp/ccv-ngram-lookup-XXXXXX";
	ccv_nnc_tensor_t* file = 0;
	if (mps)
	{
		const ccv_nnc_tensor_param_t params = GPU_TENSOR_NHWC(000, 8U, table_rows, row_bytes);
		REQUIRE(_write_file(htable->data.u8, table_rows * row_bytes, ccv_nnc_tensor_data_size(params), path), "the table should be written to a temporary file");
		file = ccv_nnc_tensor_new_from_file(params, path, 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
	}
	const int datatypes[3] = { CCV_32F, CCV_16F, CCV_16BF };
	for (k = 0; k < 3; k++)
	{
		const int datatype = datatypes[k];
		const size_t size = CCV_GET_DATA_TYPE_SIZE(datatype);
		ccv_nnc_tensor_param_t output_params = CPU_TENSOR_NHWC(32F, N, head_dim);
		output_params.datatype = datatype;
		ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, output_params, 0);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(head_dim, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(htable, hrows), TENSOR_LIST(hout), 0), CCV_NNC_EXEC_SUCCESS, "CPU n-gram lookup should execute");
		uint8_t* const expected = (uint8_t*)ccmalloc(size * N * head_dim);
		for (i = 0; i < N; i++)
			for (j = 0; j < head_dim; j++)
			{
				const int32_t row = row_ids[i];
				const int valid = row >= 0 && row < table_rows;
				const uint32_t bits = valid ? _engram_f32(htable->data.u8[row * row_bytes + j], htable->data.u8[row * row_bytes + head_dim + j / 32]) : 0;
				if (datatype == CCV_32F)
					((uint32_t*)expected)[i * head_dim + j] = bits;
				else
					((uint16_t*)expected)[i * head_dim + j] = !valid ? 0 : datatype == CCV_16F ? _engram_f16(bits) : _engram_bf16(bits);
			}
		size_t first;
		REQUIRE(!_bits_differ(hout->data.u8, expected, (size_t)N * head_dim, size, &first), "CPU n-gram lookup should match the engram reader bit for bit (datatype %x, row %d, column %d)", datatype, (int)(first / head_dim), (int)(first % head_dim));
		if (mps)
		{
			ccv_nnc_tensor_t* const grows = _gpu_copy(hrows);
			output_params.type = CCV_TENSOR_GPU_MEMORY | 000;
			ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, output_params, 0);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(head_dim, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(gtable, grows), TENSOR_LIST(gout), 0), CCV_NNC_EXEC_SUCCESS, "GPU n-gram lookup should execute");
			ccv_nnc_tensor_t* const out = _host_copy(gout);
			REQUIRE(!_bits_differ(out->data.u8, expected, (size_t)N * head_dim, size, &first), "GPU n-gram lookup should match the engram reader bit for bit (datatype %x, row %d, column %d)", datatype, (int)(first / head_dim), (int)(first % head_dim));
			ccv_nnc_tensor_free(out);
			// Write a view with a nonzero offset and immediately consume it on the GPU.
			ccv_nnc_cmd_exec(CMD_SET_FORWARD(0), ccv_nnc_no_hint, 0, TENSOR_LIST(), TENSOR_LIST(gout), 0);
			ccv_nnc_tensor_param_t padded = hout->info;
			padded.dim[0] += 2;
			ccv_nnc_tensor_t* const sentinel = ccv_nnc_tensor_new(0, padded, 0);
			memset(sentinel->data.u8, 0x5a, (N + 2) * head_dim * size);
			ccv_nnc_tensor_t* const buffer = _gpu_copy(sentinel);
			ccv_nnc_tensor_view_t* const view = ccv_nnc_tensor_view_new(buffer, output_params, DIM_ALLOC(1, 0), DIM_ALLOC(head_dim, 1));
			ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(head_dim, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(file, grows), TENSOR_LIST((ccv_nnc_tensor_t*)view), stream), CCV_NNC_EXEC_SUCCESS, "file lookup should execute");
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)view), TENSOR_LIST(gout), stream), CCV_NNC_EXEC_SUCCESS, "the GPU should copy the decoded view");
			ccv_nnc_stream_context_wait(stream);
			ccv_nnc_tensor_t* const decoded = _host_copy(gout);
			REQUIRE(!_bits_differ(decoded->data.u8, expected, (size_t)N * head_dim, size, &first), "file lookup should match the engram reader bit for bit (datatype %x, row %d, column %d)", datatype, (int)(first / head_dim), (int)(first % head_dim));
			ccv_nnc_tensor_t* const guarded = _host_copy(buffer);
			const size_t row_size = head_dim * size;
			REQUIRE_ARRAY_EQ(uint8_t, guarded->data.u8, sentinel->data.u8, row_size, "lookup must preserve the row before the output view");
			REQUIRE_ARRAY_EQ(uint8_t, guarded->data.u8 + (N + 1) * row_size, sentinel->data.u8, row_size, "lookup must preserve the row after the output view");
			ccv_nnc_tensor_free(guarded);
			ccv_nnc_tensor_free(sentinel);
			ccv_nnc_stream_context_free(stream);
			ccv_nnc_tensor_free(decoded);
			ccv_nnc_tensor_view_free(view);
			ccv_nnc_tensor_free(buffer);
			ccv_nnc_tensor_free(grows);
			ccv_nnc_tensor_free(gout);
		}
		ccfree(expected);
		ccv_nnc_tensor_free(hout);
	}
	if (mps)
	{
		ccv_nnc_tensor_free(file);
		unlink(path);
		// Rows of 33 and 66 bytes do not start on a word.
		const int head_dims[2] = { 32, 64 };
		for (k = 0; k < 2; k++)
		{
			const int width = head_dims[k] + head_dims[k] / 32;
			ccv_nnc_tensor_t* const narrow = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(8U, 101, width), 0);
			_random_bytes(narrow->data.u8, 101 * width, 63 + k);
			ccv_nnc_tensor_t* const gnarrow = _gpu_copy(narrow);
			int32_t narrow_rows[37];
			for (i = 0; i < 37; i++)
				narrow_rows[i] = (i * 31) % 103 - 1;
			for (j = 0; j < 3; j++)
				_ngram_lookup_compare(__case_name__, __case_result__, narrow, gnarrow, narrow_rows, 37, head_dims[k], 0, datatypes[j], 0);
			ccv_nnc_tensor_free(narrow);
			ccv_nnc_tensor_free(gnarrow);
		}
		ccv_nnc_tensor_free(gtable);
	}
	ccv_nnc_tensor_free(htable);
	ccv_nnc_tensor_free(hrows);
}

// DeepSeek-shaped hashing into small tables, so a test holds both layers' tables.
static void _small_engram_tables(int32_t sizes[2][24], int32_t offsets[2][24], int table_rows[2])
{
	int l, h;
	for (l = 0; l < 2; l++)
	{
		table_rows[l] = 0;
		for (h = 0; h < 24; h++)
		{
			sizes[l][h] = 997 + 6 * h + 40 * l;
			offsets[l][h] = table_rows[l];
			table_rows[l] += sizes[l][h];
		}
	}
}

TEST_CASE("n-gram lookup of resident tables after the hash")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_MPS) && ccv_nnc_cmd_ok(CCV_NNC_NGRAM_LOOKUP_FORWARD, CCV_NNC_BACKEND_MPS));
	int32_t sizes[2][24], offsets[2][24];
	int table_rows[2];
	_small_engram_tables(sizes, offsets, table_rows);
	int32_t* const token_map = _deepseek_token_map();
	const ngram_hash_setup_t s = {
		.L = 2, .ngram = 4, .heads_per_ngram = 8, .eos = -1, .vocabulary = DEEPSEEK_VOCABULARY, .multipliers_2d = 1,
		.multipliers = &deepseek_multipliers[0][0], .sizes = &sizes[0][0], .offsets = &offsets[0][0], .token_map = token_map,
	};
	ccv_nnc_tensor_t* htables[2];
	ccv_nnc_tensor_t* gtables[2];
	int i, l;
	for (l = 0; l < 2; l++)
	{
		htables[l] = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(8U, table_rows[l], 264), 0);
		_engram_table(htables[l]->data.u8, table_rows[l], 256, 71 + l);
		gtables[l] = _gpu_copy(htables[l]);
	}
	ccv_nnc_tensor_t* hparameters[4];
	_ngram_hash_parameters(&s, hparameters);
	ccv_nnc_tensor_t* parameters[4];
	for (i = 0; i < 4; i++)
		parameters[i] = _gpu_copy(hparameters[i]);
	const int Ts[3] = { 1, 6, 515 };
	for (i = 0; i < 3; i++)
	{
		const int T = Ts[i];
		int32_t* const raw = _random_tokens(3 + T, DEEPSEEK_VOCABULARY, 81 + i);
		int32_t* const expected_rows = (int32_t*)ccmalloc(sizeof(int32_t) * 2 * T * 24);
		_ngram_hash_expected(&s, raw, T, expected_rows);
		ccv_nnc_tensor_t* const hcontext = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 3), 0);
		memcpy(hcontext->data.i32, raw, sizeof(int32_t) * 3);
		ccv_nnc_tensor_t* const htokens = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, T), 0);
		memcpy(htokens->data.i32, raw + 3, sizeof(int32_t) * T);
		ccv_nnc_tensor_t* const context = _gpu_copy(hcontext);
		ccv_nnc_tensor_t* const tokens = _gpu_copy(htokens);
		ccv_nnc_tensor_t* const rows = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2 * T, 24), 0);
		ccv_nnc_tensor_t* outs[2];
		ccv_nnc_tensor_view_t* rows_views[2];
		ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(4, 8, -1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(context, tokens, parameters[0], parameters[1], parameters[2], parameters[3]), TENSOR_LIST(rows), stream), CCV_NNC_EXEC_SUCCESS, "GPU n-gram hash should execute");
		for (l = 0; l < 2; l++)
		{
			// Each layer's rows are a slice of the hash's [L, T, heads], assembled as [T, heads * head_dim].
			int ofs[CCV_NNC_MAX_DIM_ALLOC] = { l * T, 0 };
			int stride[CCV_NNC_MAX_DIM_ALLOC] = { 24, 1 };
			rows_views[l] = ccv_nnc_tensor_view_new(rows, GPU_TENSOR_NHWC(000, 32S, T, 24), ofs, stride);
			outs[l] = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, T, 24 * 256), 0);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(gtables[l], (ccv_nnc_tensor_t*)rows_views[l]), TENSOR_LIST(outs[l]), stream), CCV_NNC_EXEC_SUCCESS, "GPU n-gram lookup of layer %d should execute", l);
		}
		ccv_nnc_stream_context_wait(stream);
		ccv_nnc_stream_context_free(stream);
		for (l = 0; l < 2; l++)
		{
			ccv_nnc_tensor_t* const hrows = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, T, 24), 0);
			memcpy(hrows->data.i32, expected_rows + l * T * 24, sizeof(int32_t) * T * 24);
			ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, T, 24 * 256), 0);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(htables[l], hrows), TENSOR_LIST(hout), 0), CCV_NNC_EXEC_SUCCESS, "CPU n-gram lookup should execute");
			ccv_nnc_tensor_t* const out = _host_copy(outs[l]);
			size_t first;
			REQUIRE(!_bits_differ(out->data.u8, hout->data.u8, (size_t)T * 24 * 256, sizeof(uint16_t), &first), "GPU hash and lookup of layer %d should match the CPU (T %d, first difference at %d)", l, T, (int)first);
			ccv_nnc_tensor_free(hrows);
			ccv_nnc_tensor_free(hout);
			ccv_nnc_tensor_free(out);
			ccv_nnc_tensor_free(outs[l]);
			ccv_nnc_tensor_view_free(rows_views[l]);
		}
		ccv_nnc_tensor_free(rows);
		ccv_nnc_tensor_free(context);
		ccv_nnc_tensor_free(tokens);
		ccv_nnc_tensor_free(hcontext);
		ccv_nnc_tensor_free(htokens);
		ccfree(expected_rows);
		ccfree(raw);
	}
	for (i = 0; i < 4; i++)
	{
		ccv_nnc_tensor_free(hparameters[i]);
		ccv_nnc_tensor_free(parameters[i]);
	}
	for (l = 0; l < 2; l++)
	{
		ccv_nnc_tensor_free(htables[l]);
		ccv_nnc_tensor_free(gtables[l]);
	}
	ccfree(token_map);
}

static int _write_file(const uint8_t* const data, const size_t size, const size_t mapped_size, char* const path)
{
	const int fd = mkstemp(path);
	if (fd < 0)
		return 0;
	size_t written = 0;
	while (written < size)
	{
		const ssize_t result = write(fd, data + written, size - written);
		if (result <= 0)
		{
			close(fd);
			return 0;
		}
		written += (size_t)result;
	}
	const int success = ftruncate(fd, (off_t)mapped_size) == 0;
	close(fd);
	return success;
}

// The CPU lookup of rows of layer l's table, the expected output of a GPU lookup.
static ccv_nnc_tensor_t* _engram_expected(ccv_nnc_tensor_t* const htable, const int32_t* const row_ids, const int N)
{
	ccv_nnc_tensor_t* const hrows = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, N), 0);
	memcpy(hrows->data.i32, row_ids, sizeof(int32_t) * N);
	ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, N, 256), 0);
	ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(htable, hrows), TENSOR_LIST(hout), 0);
	ccv_nnc_tensor_free(hrows);
	return hout;
}

static void _ngram_lookup_two_tables_through_a_row_cache(char* __case_name__, int* __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_MPS) && ccv_nnc_cmd_ok(CCV_NNC_NGRAM_LOOKUP_FORWARD, CCV_NNC_BACKEND_MPS));
	int32_t sizes[2][24], offsets[2][24];
	int table_rows[2];
	_small_engram_tables(sizes, offsets, table_rows);
	const int total_rows = table_rows[0] + table_rows[1];
	// Layer 1's table then layer 14's, back to back as in the .engram file: the second starts mid-page.
	ccv_nnc_tensor_t* const hfile = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(8U, total_rows, 264), 0);
	_engram_table(hfile->data.u8, total_rows, 256, 91);
	const ccv_nnc_tensor_param_t file_params = GPU_TENSOR_NHWC(000, 8U, total_rows, 264);
	char path[] = "/tmp/ccv-ngram-lookup-XXXXXX";
	REQUIRE(_write_file(hfile->data.u8, (size_t)total_rows * 264, ccv_nnc_tensor_data_size(file_params), path), "the tables should be written to a temporary file");
	ccv_nnc_tensor_t* const gfile = ccv_nnc_tensor_new_from_file(file_params, path, 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
	ccv_nnc_tensor_view_t* htables[2];
	ccv_nnc_tensor_view_t* gtables[2];
	int i, k, l;
	for (l = 0; l < 2; l++)
	{
		int ofs[CCV_NNC_MAX_DIM_ALLOC] = { l ? table_rows[0] : 0, 0 };
		int stride[CCV_NNC_MAX_DIM_ALLOC] = { 264, 1 };
		htables[l] = ccv_nnc_tensor_view_new(hfile, CPU_TENSOR_NHWC(8U, table_rows[l], 264), ofs, stride);
		gtables[l] = ccv_nnc_tensor_view_new(gfile, GPU_TENSOR_NHWC(000, 8U, table_rows[l], 264), ofs, stride);
	}
	// Without the hash: misses, then hits, repeats and rows outside the table, eviction past 64 cached rows, the
	// evicted rows again, and a larger chunk, synchronously and on a stream.
	int32_t row_ids[600];
	for (i = 0; i < 600; i++)
		row_ids[i] = (int32_t)(((int64_t)i * 7919 + 17) % table_rows[1]);
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	_ngram_lookup_compare(__case_name__, __case_result__, (ccv_nnc_tensor_t*)htables[1], (ccv_nnc_tensor_t*)gtables[1], row_ids, 40, 256, 64, CCV_16F, 0);
	_ngram_lookup_compare(__case_name__, __case_result__, (ccv_nnc_tensor_t*)htables[1], (ccv_nnc_tensor_t*)gtables[1], row_ids, 40, 256, 64, CCV_16F, stream);
	int32_t mixed[48];
	for (i = 0; i < 48; i++)
		mixed[i] = row_ids[(i * 5) % 60];
	mixed[3] = mixed[4] = mixed[40];
	mixed[7] = -1;
	mixed[8] = table_rows[1];
	mixed[9] = INT32_MAX;
	_ngram_lookup_compare(__case_name__, __case_result__, (ccv_nnc_tensor_t*)htables[1], (ccv_nnc_tensor_t*)gtables[1], mixed, 48, 256, 64, CCV_16F, 0);
	_ngram_lookup_compare(__case_name__, __case_result__, (ccv_nnc_tensor_t*)htables[1], (ccv_nnc_tensor_t*)gtables[1], row_ids + 100, 200, 256, 64, CCV_16F, stream);
	_ngram_lookup_compare(__case_name__, __case_result__, (ccv_nnc_tensor_t*)htables[1], (ccv_nnc_tensor_t*)gtables[1], row_ids + 260, 80, 256, 64, CCV_32F, 0);
	_ngram_lookup_compare(__case_name__, __case_result__, (ccv_nnc_tensor_t*)htables[1], (ccv_nnc_tensor_t*)gtables[1], row_ids, 600, 256, 64, CCV_16BF, stream);
	_ngram_lookup_compare(__case_name__, __case_result__, (ccv_nnc_tensor_t*)htables[0], (ccv_nnc_tensor_t*)gtables[0], row_ids, 600, 256, 0, CCV_16F, 0);
	// Decode steps after the hash, pipelined on one stream before a single wait, with GPU work between: one rows
	// tensor takes every step's hash, as in a graph, and each layer reads its slice. The second pass caches 32 rows.
	int32_t* const token_map = _deepseek_token_map();
	const ngram_hash_setup_t s = {
		.L = 2, .ngram = 4, .heads_per_ngram = 8, .eos = -1, .vocabulary = DEEPSEEK_VOCABULARY, .multipliers_2d = 1,
		.multipliers = &deepseek_multipliers[0][0], .sizes = &sizes[0][0], .offsets = &offsets[0][0], .token_map = token_map,
	};
	ccv_nnc_tensor_t* hparameters[4];
	_ngram_hash_parameters(&s, hparameters);
	ccv_nnc_tensor_t* parameters[4];
	for (i = 0; i < 4; i++)
		parameters[i] = _gpu_copy(hparameters[i]);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 512, 512), 0);
	ccv_nnc_tensor_t* const w = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 512, 512), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, 512, 512), 0);
	ccv_nnc_cmd_exec(CMD_SET_FORWARD(0.5), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(a, w), 0);
	enum { steps = 8 };
	int pass;
	for (pass = 0; pass < 2; pass++)
	{
		const int cache_rows = pass ? 32 : 0;
		int32_t* const raw = _random_tokens(3 + steps, DEEPSEEK_VOCABULARY, 101 + pass);
		int32_t* const expected_rows = (int32_t*)ccmalloc(sizeof(int32_t) * 2 * steps * 24);
		_ngram_hash_expected(&s, raw, steps, expected_rows);
		ccv_nnc_tensor_t* const hcontext = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 3), 0);
		memcpy(hcontext->data.i32, raw, sizeof(int32_t) * 3);
		ccv_nnc_tensor_t* contexts[2] = { _gpu_copy(hcontext), ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 3), 0) };
		ccv_nnc_tensor_t* const htoken = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 1), 0);
		ccv_nnc_tensor_t* tokens[steps];
		ccv_nnc_tensor_t* outs[2][steps];
		for (k = 0; k < steps; k++)
		{
			htoken->data.i32[0] = raw[3 + k];
			tokens[k] = _gpu_copy(htoken);
			for (l = 0; l < 2; l++)
				outs[l][k] = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 1, 24 * 256), 0);
		}
		ccv_nnc_tensor_t* const rows = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2, 24), 0);
		ccv_nnc_tensor_view_t* rows_views[2];
		for (l = 0; l < 2; l++)
		{
			int ofs[CCV_NNC_MAX_DIM_ALLOC] = { l, 0 };
			int stride[CCV_NNC_MAX_DIM_ALLOC] = { 24, 1 };
			rows_views[l] = ccv_nnc_tensor_view_new(rows, GPU_TENSOR_NHWC(000, 32S, 1, 24), ofs, stride);
		}
		for (k = 0; k < steps; k++)
		{
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(4, 8, -1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(contexts[k & 1], tokens[k], parameters[0], parameters[1], parameters[2], parameters[3]), TENSOR_LIST(rows, contexts[(k + 1) & 1]), stream), CCV_NNC_EXEC_SUCCESS, "decode step %d should hash", k);
			for (l = 0; l < 2; l++)
			{
				ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(a, w), TENSOR_LIST(b), stream);
				REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, cache_rows), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)gtables[l], (ccv_nnc_tensor_t*)rows_views[l]), TENSOR_LIST(outs[l][k]), stream), CCV_NNC_EXEC_SUCCESS, "decode step %d should look up layer %d", k, l);
			}
		}
		ccv_nnc_stream_context_wait(stream);
		for (k = 0; k < steps; k++)
			for (l = 0; l < 2; l++)
			{
				int32_t step_rows[24];
				memcpy(step_rows, expected_rows + (l * steps + k) * 24, sizeof(step_rows));
				ccv_nnc_tensor_t* const expected = _engram_expected((ccv_nnc_tensor_t*)htables[l], step_rows, 24);
				ccv_nnc_tensor_t* const out = _host_copy(outs[l][k]);
				size_t first;
				REQUIRE(!_bits_differ(out->data.u8, expected->data.u8, 24 * 256, sizeof(uint16_t), &first), "decode step %d of layer %d should match the CPU (cache %d, first difference at %d)", k, l, cache_rows, (int)first);
				ccv_nnc_tensor_free(expected);
				ccv_nnc_tensor_free(out);
				ccv_nnc_tensor_free(outs[l][k]);
			}
		// Reuse one output for both slices of the hash. The first GPU copy must finish before
		// the second lookup overwrites the beginning of the output with its IDs.
		htoken->data.i32[0] = raw[3 + steps - 1];
		ccv_nnc_tensor_t* const reused = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 1, 24 * 256), 0);
		ccv_nnc_tensor_t* const twice[2] = {
			ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 1, 24 * 256), 0),
			ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 1, 24 * 256), 0),
		};
		ccv_nnc_tensor_t* const hcontext_twice = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 3), 0);
		memcpy(hcontext_twice->data.i32, raw + steps - 1, sizeof(int32_t) * 3);
		ccv_nnc_tensor_t* const context_twice = _gpu_copy(hcontext_twice);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(4, 8, -1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(context_twice, tokens[steps - 1], parameters[0], parameters[1], parameters[2], parameters[3]), TENSOR_LIST(rows), stream), CCV_NNC_EXEC_SUCCESS, "the hash should execute");
		for (l = 0; l < 2; l++)
		{
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, cache_rows), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)gtables[0], (ccv_nnc_tensor_t*)rows_views[l]), TENSOR_LIST(reused), stream), CCV_NNC_EXEC_SUCCESS, "the first table should be read with the rows of layer %d", l);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(reused), TENSOR_LIST(twice[l]), stream), CCV_NNC_EXEC_SUCCESS, "the GPU should consume lookup %d before reuse", l);
		}
		ccv_nnc_stream_context_wait(stream);
		ccv_nnc_tensor_free(reused);
		for (l = 0; l < 2; l++)
		{
			int32_t step_rows[24];
			memcpy(step_rows, expected_rows + (l * steps + steps - 1) * 24, sizeof(step_rows));
			ccv_nnc_tensor_t* const expected = _engram_expected((ccv_nnc_tensor_t*)htables[0], step_rows, 24);
			ccv_nnc_tensor_t* const out = _host_copy(twice[l]);
			size_t first;
			REQUIRE(!_bits_differ(out->data.u8, expected->data.u8, 24 * 256, sizeof(uint16_t), &first), "the first table read with the rows of layer %d should match the CPU (first difference at %d)", l, (int)first);
			ccv_nnc_tensor_free(expected);
			ccv_nnc_tensor_free(out);
			ccv_nnc_tensor_free(twice[l]);
		}
		for (k = 0; k < steps; k++)
			ccv_nnc_tensor_free(tokens[k]);
		for (l = 0; l < 2; l++)
			ccv_nnc_tensor_view_free(rows_views[l]);
		ccv_nnc_tensor_free(rows);
		ccv_nnc_tensor_free(contexts[0]);
		ccv_nnc_tensor_free(contexts[1]);
		ccv_nnc_tensor_free(context_twice);
		ccv_nnc_tensor_free(hcontext_twice);
		ccv_nnc_tensor_free(hcontext);
		ccv_nnc_tensor_free(htoken);
		ccfree(expected_rows);
		ccfree(raw);
	}
	// A prefill chunk, twice: from the file, then from the cache.
	enum { T = 515 };
	int32_t* const raw = _random_tokens(3 + T, DEEPSEEK_VOCABULARY, 111);
	int32_t* const expected_rows = (int32_t*)ccmalloc(sizeof(int32_t) * 2 * T * 24);
	_ngram_hash_expected(&s, raw, T, expected_rows);
	ccv_nnc_tensor_t* const hcontext = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 3), 0);
	memcpy(hcontext->data.i32, raw, sizeof(int32_t) * 3);
	ccv_nnc_tensor_t* const htokens = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, T), 0);
	memcpy(htokens->data.i32, raw + 3, sizeof(int32_t) * T);
	ccv_nnc_tensor_t* const context = _gpu_copy(hcontext);
	ccv_nnc_tensor_t* const tokens = _gpu_copy(htokens);
	ccv_nnc_tensor_t* const rows = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2 * T, 24), 0);
	ccv_nnc_tensor_view_t* rows_views[2];
	ccv_nnc_tensor_t* outs[2];
	for (l = 0; l < 2; l++)
	{
		int ofs[CCV_NNC_MAX_DIM_ALLOC] = { l * T, 0 };
		int stride[CCV_NNC_MAX_DIM_ALLOC] = { 24, 1 };
		rows_views[l] = ccv_nnc_tensor_view_new(rows, GPU_TENSOR_NHWC(000, 32S, T, 24), ofs, stride);
		outs[l] = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, T, 24 * 256), 0);
	}
	for (pass = 0; pass < 2; pass++)
	{
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(4, 8, -1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(context, tokens, parameters[0], parameters[1], parameters[2], parameters[3]), TENSOR_LIST(rows), stream), CCV_NNC_EXEC_SUCCESS, "the prefill hash should execute");
		for (l = 0; l < 2; l++)
		{
			ccv_nnc_cmd_exec(CMD_GEMM_FORWARD(NO_TRANSPOSE, TRANSPOSE(0, 1)), ccv_nnc_no_hint, 0, TENSOR_LIST(a, w), TENSOR_LIST(b), stream);
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, 0), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)gtables[l], (ccv_nnc_tensor_t*)rows_views[l]), TENSOR_LIST(outs[l]), stream), CCV_NNC_EXEC_SUCCESS, "the prefill lookup of layer %d should execute", l);
		}
		ccv_nnc_stream_context_wait(stream);
		for (l = 0; l < 2; l++)
		{
			ccv_nnc_tensor_t* const expected = _engram_expected((ccv_nnc_tensor_t*)htables[l], expected_rows + l * T * 24, T * 24);
			ccv_nnc_tensor_t* const out = _host_copy(outs[l]);
			size_t first;
			REQUIRE(!_bits_differ(out->data.u8, expected->data.u8, (size_t)T * 24 * 256, sizeof(uint16_t), &first), "the prefill lookup of layer %d should match the CPU (pass %d, first difference at %d)", l, pass, (int)first);
			ccv_nnc_tensor_free(expected);
			ccv_nnc_tensor_free(out);
		}
	}
	// Invalid parameters and layouts are rejected rather than read.
	ccv_nnc_tensor_t* const hrows = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 4), 0);
	memcpy(hrows->data.i32, row_ids, sizeof(int32_t) * 4);
	ccv_nnc_tensor_t* const grows = _gpu_copy(hrows);
	ccv_nnc_tensor_t* const wide = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 4 * 256 + 2), 0);
	int ofs[CCV_NNC_MAX_DIM_ALLOC] = { 2 };
	int stride[CCV_NNC_MAX_DIM_ALLOC] = { 1 };
	ccv_nnc_tensor_view_t* const misaligned = ccv_nnc_tensor_view_new(wide, GPU_TENSOR_NHWC(000, 16F, 4 * 256), ofs, stride);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, 0), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)gtables[0], grows), TENSOR_LIST((ccv_nnc_tensor_t*)misaligned), 0), CCV_NNC_EXEC_INVALID, "GPU should reject an output that does not start on 4 values");
	ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, 4, 256), 0);
	ccv_nnc_tensor_t* const hout = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(16F, 4, 256), 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(128, 0), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)gtables[0], grows), TENSOR_LIST(gout), 0), CCV_NNC_EXEC_INVALID, "GPU should reject a head_dim that is not the table's");
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(128, 0), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)htables[0], hrows), TENSOR_LIST(hout), 0), CCV_NNC_EXEC_INVALID, "CPU should reject a head_dim that is not the table's");
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(48, 0), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)gtables[0], grows), TENSOR_LIST(gout), 0), CCV_NNC_EXEC_INVALID, "GPU should reject a head_dim that is not a multiple of 32");
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, -1), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)gtables[0], grows), TENSOR_LIST(gout), 0), CCV_NNC_EXEC_INVALID, "GPU should reject a negative cache size");
	ccv_nnc_tensor_free(hrows);
	ccv_nnc_tensor_free(grows);
	ccv_nnc_tensor_view_free(misaligned);
	ccv_nnc_tensor_free(wide);
	ccv_nnc_tensor_free(gout);
	ccv_nnc_tensor_free(hout);
	for (l = 0; l < 2; l++)
	{
		ccv_nnc_tensor_view_free(rows_views[l]);
		ccv_nnc_tensor_free(outs[l]);
	}
	ccv_nnc_tensor_free(rows);
	ccv_nnc_tensor_free(context);
	ccv_nnc_tensor_free(tokens);
	ccv_nnc_tensor_free(hcontext);
	ccv_nnc_tensor_free(htokens);
	ccfree(expected_rows);
	ccfree(raw);
	ccv_nnc_stream_context_free(stream);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(w);
	ccv_nnc_tensor_free(b);
	for (i = 0; i < 4; i++)
	{
		ccv_nnc_tensor_free(hparameters[i]);
		ccv_nnc_tensor_free(parameters[i]);
	}
	for (l = 0; l < 2; l++)
	{
		ccv_nnc_tensor_view_free(htables[l]);
		ccv_nnc_tensor_view_free(gtables[l]);
	}
	ccv_nnc_tensor_free(gfile);
	ccv_nnc_tensor_free(hfile);
	unlink(path);
	ccfree(token_map);
}

TEST_CASE("n-gram lookup streams two tables from one file through a row cache")
{
	_ngram_lookup_two_tables_through_a_row_cache(__case_name__, __case_result__);
}

TEST_CASE("n-gram lookup streams two tables from one file through a row cache with the fast fence disabled")
{
	_with_fast_fence_disabled(_ngram_lookup_two_tables_through_a_row_cache, __case_name__, __case_result__);
}

// Each lookup captures the IDs where it runs, including writes after the hash or a previous lookup.
static void _ngram_lookup_rows_written_after_the_hash(char* __case_name__, int* __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_MPS) && ccv_nnc_cmd_ok(CCV_NNC_NGRAM_LOOKUP_FORWARD, CCV_NNC_BACKEND_MPS));
	int32_t sizes[2][24], offsets[2][24];
	int table_rows[2];
	_small_engram_tables(sizes, offsets, table_rows);
	ccv_nnc_tensor_t* const htable = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(8U, table_rows[0], 264), 0);
	_engram_table(htable->data.u8, table_rows[0], 256, 131);
	const ccv_nnc_tensor_param_t file_params = GPU_TENSOR_NHWC(000, 8U, table_rows[0], 264);
	char path[] = "/tmp/ccv-ngram-lookup-XXXXXX";
	REQUIRE(_write_file(htable->data.u8, (size_t)table_rows[0] * 264, ccv_nnc_tensor_data_size(file_params), path), "the table should be written to a temporary file");
	ccv_nnc_tensor_t* const gtable = ccv_nnc_tensor_new_from_file(file_params, path, 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
	int32_t* const token_map = _deepseek_token_map();
	const ngram_hash_setup_t s = {
		.L = 2, .ngram = 4, .heads_per_ngram = 8, .eos = -1, .vocabulary = DEEPSEEK_VOCABULARY, .multipliers_2d = 1,
		.multipliers = &deepseek_multipliers[0][0], .sizes = &sizes[0][0], .offsets = &offsets[0][0], .token_map = token_map,
	};
	ccv_nnc_tensor_t* hparameters[4];
	_ngram_hash_parameters(&s, hparameters);
	ccv_nnc_tensor_t* parameters[4];
	int c, i;
	for (i = 0; i < 4; i++)
		parameters[i] = _gpu_copy(hparameters[i]);
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	// Layer 0's rows of a decode step all rewritten by a GPU copy right after the hash, then all or one of them
	// rewritten from the host after a first lookup, and one of a prefill chunk's.
	const int Ts[] = { 1, 1, 1, 515 };
	for (c = 0; c < 4; c++)
	{
		const int T = Ts[c];
		const int N = T * 24;
		int32_t* const raw = _random_tokens(3 + T, DEEPSEEK_VOCABULARY, 141 + c);
		int32_t* const expected_rows = (int32_t*)ccmalloc(sizeof(int32_t) * 2 * N);
		_ngram_hash_expected(&s, raw, T, expected_rows);
		const int changed = c == 2 ? 5 : c == 3 ? N - 3 : 0;
		const int changed_count = c < 2 ? N : 1;
		int32_t* const new_rows = (int32_t*)ccmalloc(sizeof(int32_t) * N);
		memcpy(new_rows, expected_rows, sizeof(int32_t) * N);
		ccv_nnc_tensor_t* const hnew = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, changed_count), 0);
		for (i = 0; i < changed_count; i++)
			hnew->data.i32[i] = new_rows[changed + i] = (int32_t)(((int64_t)expected_rows[changed + i] + 7919ll * (i + 1)) % table_rows[0]);
		ccv_nnc_tensor_t* const gnew = _gpu_copy(hnew);
		ccv_nnc_tensor_t* const hcontext = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 3), 0);
		memcpy(hcontext->data.i32, raw, sizeof(int32_t) * 3);
		ccv_nnc_tensor_t* const htokens = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, T), 0);
		memcpy(htokens->data.i32, raw + 3, sizeof(int32_t) * T);
		ccv_nnc_tensor_t* const context = _gpu_copy(hcontext);
		ccv_nnc_tensor_t* const tokens = _gpu_copy(htokens);
		ccv_nnc_tensor_t* const rows = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2 * T, 24), 0);
		int ofs[CCV_NNC_MAX_DIM_ALLOC] = { 0, 0 };
		int stride[CCV_NNC_MAX_DIM_ALLOC] = { 24, 1 };
		ccv_nnc_tensor_view_t* const rows_view = ccv_nnc_tensor_view_new(rows, GPU_TENSOR_NHWC(000, 32S, T, 24), ofs, stride);
		int changed_ofs[CCV_NNC_MAX_DIM_ALLOC] = { changed };
		int changed_stride[CCV_NNC_MAX_DIM_ALLOC] = { 1 };
		ccv_nnc_tensor_view_t* const changed_view = ccv_nnc_tensor_view_new(rows, GPU_TENSOR_NHWC(000, 32S, changed_count), changed_ofs, changed_stride);
		ccv_nnc_tensor_t* const outs[2] = {
			ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, T, 24 * 256), 0),
			ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, T, 24 * 256), 0),
		};
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_HASH_FORWARD(4, 8, -1, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(context, tokens, parameters[0], parameters[1], parameters[2], parameters[3]), TENSOR_LIST(rows), stream), CCV_NNC_EXEC_SUCCESS, "case %d should hash", c);
		if (c > 0)
		{
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(gtable, (ccv_nnc_tensor_t*)rows_view), TENSOR_LIST(outs[0]), stream), CCV_NNC_EXEC_SUCCESS, "case %d should look up the hash's rows", c);
			ccv_nnc_stream_context_wait(stream);
		}
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(c == 0 ? gnew : hnew), TENSOR_LIST((ccv_nnc_tensor_t*)changed_view), stream);
		REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(gtable, (ccv_nnc_tensor_t*)rows_view), TENSOR_LIST(outs[1]), stream), CCV_NNC_EXEC_SUCCESS, "case %d should look up the rewritten rows", c);
		ccv_nnc_stream_context_wait(stream);
		int k;
		for (k = c > 0 ? 0 : 1; k < 2; k++)
		{
			ccv_nnc_tensor_t* const expected = _engram_expected(htable, k ? new_rows : expected_rows, N);
			ccv_nnc_tensor_t* const out = _host_copy(outs[k]);
			size_t first;
			REQUIRE(!_bits_differ(out->data.u8, expected->data.u8, (size_t)N * 256, sizeof(uint16_t), &first), "case %d should decode the %s rows (first difference at row %d)", c, k ? "rewritten" : "hash's", (int)(first / 256));
			ccv_nnc_tensor_free(expected);
			ccv_nnc_tensor_free(out);
		}
		ccv_nnc_tensor_free(outs[0]);
		ccv_nnc_tensor_free(outs[1]);
		ccv_nnc_tensor_view_free(changed_view);
		ccv_nnc_tensor_view_free(rows_view);
		ccv_nnc_tensor_free(rows);
		ccv_nnc_tensor_free(context);
		ccv_nnc_tensor_free(tokens);
		ccv_nnc_tensor_free(hcontext);
		ccv_nnc_tensor_free(htokens);
		ccv_nnc_tensor_free(gnew);
		ccv_nnc_tensor_free(hnew);
		ccfree(new_rows);
		ccfree(expected_rows);
		ccfree(raw);
	}
	ccv_nnc_stream_context_free(stream);
	for (i = 0; i < 4; i++)
	{
		ccv_nnc_tensor_free(hparameters[i]);
		ccv_nnc_tensor_free(parameters[i]);
	}
	ccv_nnc_tensor_free(gtable);
	ccv_nnc_tensor_free(htable);
	unlink(path);
	ccfree(token_map);
}

TEST_CASE("n-gram lookup of a file decodes the rows written after the hash")
{
	_ngram_lookup_rows_written_after_the_hash(__case_name__, __case_result__);
}

TEST_CASE("n-gram lookup of a file decodes the rows written after the hash with the fast fence disabled")
{
	_with_fast_fence_disabled(_ngram_lookup_rows_written_after_the_hash, __case_name__, __case_result__);
}

// The production .engram file: layer 1's table and layer 14's, 384006168 rows of 264 bytes each, back to back in
// 202 GB, so the second starts 101 GB in. The file is sparse: the rows read are written, and holes read as zeros.
TEST_CASE("n-gram lookup reads two tables of the production layout from a sparse file")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_NGRAM_LOOKUP_FORWARD, CCV_NNC_BACKEND_MPS));
	enum { table_rows = 384006168, N = 64 };
	const ccv_nnc_tensor_param_t file_params = GPU_TENSOR_NHWC(000, 8U, 2 * table_rows, 264);
	char path[] = "/tmp/ccv-ngram-lookup-XXXXXX";
	const int fd = mkstemp(path);
	REQUIRE(fd >= 0, "a temporary file should be created");
	REQUIRE_EQ(ftruncate(fd, (off_t)ccv_nnc_tensor_data_size(file_params)), 0, "the file should be extended to the production size");
	// Row i of each small table is what the lookup's row i reads: written rows across the table, its first and last,
	// a repeat, two rows outside it and three holes.
	int32_t ids[2][N];
	ccv_nnc_tensor_t* htables[2];
	int i, l;
	for (l = 0; l < 2; l++)
	{
		htables[l] = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(8U, N, 264), 0);
		_engram_table(htables[l]->data.u8, N, 256, 151 + l);
		for (i = 0; i < 56; i++)
			ids[l][i] = (int32_t)(((int64_t)i * 6000094 + 12345 * l + 7) % table_rows);
		ids[l][56] = 0;
		ids[l][57] = table_rows - 1;
		ids[l][58] = ids[l][3];
		memcpy(htables[l]->data.u8 + 58 * 264, htables[l]->data.u8 + 3 * 264, 264);
		ids[l][59] = table_rows;
		ids[l][60] = -1;
		for (i = 61; i < N; i++)
			ids[l][i] = ids[l][i - 50] + 1;
		memset(htables[l]->data.u8 + 59 * 264, 0, 264 * (N - 59));
		for (i = 0; i < 58; i++)
		{
			const off_t offset = ((off_t)l * table_rows + ids[l][i]) * 264;
			REQUIRE_EQ(pwrite(fd, htables[l]->data.u8 + i * 264, 264, offset), 264, "row %d of table %d should be written", ids[l][i], l);
		}
	}
	close(fd);
	ccv_nnc_tensor_t* const gfile = ccv_nnc_tensor_new_from_file(file_params, path, 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	int32_t sequence[N];
	for (i = 0; i < N; i++)
		sequence[i] = i;
	for (l = 0; l < 2; l++)
	{
		int ofs[CCV_NNC_MAX_DIM_ALLOC] = { l * table_rows, 0 };
		int stride[CCV_NNC_MAX_DIM_ALLOC] = { 264, 1 };
		ccv_nnc_tensor_view_t* const gtable = ccv_nnc_tensor_view_new(gfile, GPU_TENSOR_NHWC(000, 8U, table_rows, 264), ofs, stride);
		REQUIRE(gtable->dataof == (off_t)l * table_rows * 264, "table %d should start %lld bytes into the file", l, (long long)l * table_rows * 264);
		ccv_nnc_tensor_t* const expected = _engram_expected(htables[l], sequence, N);
		ccv_nnc_tensor_t* const grows = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, N), 0);
		ccv_nnc_tensor_t* const hrows = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, N), 0);
		memcpy(hrows->data.i32, ids[l], sizeof(int32_t) * N);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hrows), TENSOR_LIST(grows), 0);
		ccv_nnc_tensor_t* const gout = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, N, 256), 0);
		int pass;
		for (pass = 0; pass < 2; pass++)
		{
			REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, 0), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)gtable, grows), TENSOR_LIST(gout), pass ? stream : 0), CCV_NNC_EXEC_SUCCESS, "table %d should be read", l);
			if (pass)
				ccv_nnc_stream_context_wait(stream);
			ccv_nnc_tensor_t* const out = _host_copy(gout);
			size_t first;
			REQUIRE(!_bits_differ(out->data.u8, expected->data.u8, (size_t)N * 256, sizeof(uint16_t), &first), "table %d should decode its rows %s (first difference at row %d)", l, pass ? "from the cache on a stream" : "from the file", (int)(first / 256));
			ccv_nnc_tensor_free(out);
		}
		ccv_nnc_tensor_free(gout);
		ccv_nnc_tensor_free(hrows);
		ccv_nnc_tensor_free(grows);
		ccv_nnc_tensor_free(expected);
		ccv_nnc_tensor_view_free(gtable);
	}
	ccv_nnc_stream_context_free(stream);
	ccv_nnc_tensor_free(gfile);
	for (l = 0; l < 2; l++)
		ccv_nnc_tensor_free(htables[l]);
	unlink(path);
}

enum {
	NGRAM_LOOKUP_THREADS = 8,
	NGRAM_LOOKUP_CALLS = 12,
};

typedef struct {
	ccv_nnc_tensor_t* table;
	int cache_rows;
	ccv_nnc_tensor_t* rows[NGRAM_LOOKUP_CALLS];
	ccv_nnc_tensor_t* outs[NGRAM_LOOKUP_CALLS];
	int results[NGRAM_LOOKUP_CALLS];
} ngram_lookup_thread_t;

static void* _ngram_lookup_thread(void* const argument)
{
	ngram_lookup_thread_t* const thread = (ngram_lookup_thread_t*)argument;
	const int forked = ccv_nnc_fork();
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	int k;
	for (k = 0; k < NGRAM_LOOKUP_CALLS; k++)
	{
		// Exercise both synchronous lookups and independent streams. A GPU copy observes an early
		// release of the wait even if the worker catches up before the threads join.
		ccv_nnc_tensor_t* const out = k & 1 ? ccv_nnc_tensor_new(0, thread->outs[k]->info, 0) : thread->outs[k];
		thread->results[k] = ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, thread->cache_rows), ccv_nnc_no_hint, 0, TENSOR_LIST(thread->table, thread->rows[k]), TENSOR_LIST(out), k & 1 ? stream : 0);
		if (k & 1)
		{
			if (thread->results[k] == CCV_NNC_EXEC_SUCCESS)
				thread->results[k] = ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(out), TENSOR_LIST(thread->outs[k]), stream);
			ccv_nnc_tensor_free(out);
		}
	}
	ccv_nnc_stream_context_wait(stream);
	ccv_nnc_stream_context_free(stream);
	if (forked)
		ccv_nnc_join();
	return 0;
}

// Four threads share one table's state, two create another state at once, and two create one each.
static void _ngram_lookup_from_many_threads(char* __case_name__, int* __case_result__)
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_NGRAM_LOOKUP_FORWARD, CCV_NNC_BACKEND_MPS));
	int32_t sizes[2][24], offsets[2][24];
	int table_rows[2];
	_small_engram_tables(sizes, offsets, table_rows);
	ccv_nnc_tensor_t* const htable = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(8U, table_rows[0], 264), 0);
	_engram_table(htable->data.u8, table_rows[0], 256, 161);
	const ccv_nnc_tensor_param_t file_params = GPU_TENSOR_NHWC(000, 8U, table_rows[0], 264);
	char path[] = "/tmp/ccv-ngram-lookup-XXXXXX";
	REQUIRE(_write_file(htable->data.u8, (size_t)table_rows[0] * 264, ccv_nnc_tensor_data_size(file_params), path), "the table should be written to a temporary file");
	ccv_nnc_tensor_t* const gtable = ccv_nnc_tensor_new_from_file(file_params, path, 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND);
	ngram_lookup_thread_t threads[NGRAM_LOOKUP_THREADS];
	int32_t* ids[NGRAM_LOOKUP_THREADS][NGRAM_LOOKUP_CALLS];
	int counts[NGRAM_LOOKUP_CALLS];
	int t, k, i;
	for (k = 0; k < NGRAM_LOOKUP_CALLS; k++)
		counts[k] = k % 3 == 0 ? 600 : k % 3 == 1 ? 24 : 48;
	for (t = 0; t < NGRAM_LOOKUP_THREADS; t++)
	{
		threads[t].table = gtable;
		threads[t].cache_rows = t < 4 ? 64 : t < 6 ? 96 : 128 + t;
		for (k = 0; k < NGRAM_LOOKUP_CALLS; k++)
		{
			ccv_nnc_tensor_t* const hrows = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, counts[k]), 0);
			for (i = 0; i < counts[k]; i++)
				hrows->data.i32[i] = (int32_t)(((int64_t)(t * 131 + k * 17 + i) * 7919 + 3) % table_rows[0]);
			ids[t][k] = (int32_t*)ccmalloc(sizeof(int32_t) * counts[k]);
			memcpy(ids[t][k], hrows->data.i32, sizeof(int32_t) * counts[k]);
			threads[t].rows[k] = _gpu_copy(hrows);
			threads[t].outs[k] = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, counts[k], 256), 0);
			threads[t].results[k] = -1;
			ccv_nnc_tensor_free(hrows);
		}
	}
	// The pipelines and the shared state, on this thread first.
	ccv_nnc_tensor_t* const warm = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, counts[1], 256), 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, 64), ccv_nnc_no_hint, 0, TENSOR_LIST(gtable, threads[0].rows[1]), TENSOR_LIST(warm), 0), CCV_NNC_EXEC_SUCCESS, "the first lookup should execute");
	ccv_nnc_tensor_free(warm);
	pthread_t handles[NGRAM_LOOKUP_THREADS];
	for (t = 0; t < NGRAM_LOOKUP_THREADS; t++)
		pthread_create(&handles[t], 0, _ngram_lookup_thread, &threads[t]);
	for (t = 0; t < NGRAM_LOOKUP_THREADS; t++)
		pthread_join(handles[t], 0);
	for (t = 0; t < NGRAM_LOOKUP_THREADS; t++)
		for (k = 0; k < NGRAM_LOOKUP_CALLS; k++)
		{
			REQUIRE_EQ(threads[t].results[k], CCV_NNC_EXEC_SUCCESS, "lookup %d of thread %d should execute", k, t);
			ccv_nnc_tensor_t* const expected = _engram_expected(htable, ids[t][k], counts[k]);
			ccv_nnc_tensor_t* const out = _host_copy(threads[t].outs[k]);
			size_t first;
			REQUIRE(!_bits_differ(out->data.u8, expected->data.u8, (size_t)counts[k] * 256, sizeof(uint16_t), &first), "lookup %d of thread %d should match the CPU (cache %d, first difference at row %d)", k, t, threads[t].cache_rows, (int)(first / 256));
			ccv_nnc_tensor_free(expected);
			ccv_nnc_tensor_free(out);
			ccv_nnc_tensor_free(threads[t].rows[k]);
			ccv_nnc_tensor_free(threads[t].outs[k]);
			ccfree(ids[t][k]);
		}
	ccv_nnc_tensor_free(gtable);
	ccv_nnc_tensor_free(htable);
	unlink(path);
}

TEST_CASE("n-gram lookup of a file from many threads")
{
	_ngram_lookup_from_many_threads(__case_name__, __case_result__);
}

TEST_CASE("n-gram lookup of a file from many threads with the fast fence disabled")
{
	_with_fast_fence_disabled(_ngram_lookup_from_many_threads, __case_name__, __case_result__);
}

// DeepSeek's Engram as models: the hash, then each layer's lookup of its slice of the rows in its table, a slice of
// one tensor that holds both as the .engram file does. Each model runs on a resident copy of the file and on the file
// mapped on demand, two steps on a stream before a wait, the second hashing from the first's next context.
TEST_CASE("n-gram hash and lookup models read two tables of a file")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_MPS) && ccv_nnc_cmd_ok(CCV_NNC_NGRAM_LOOKUP_FORWARD, CCV_NNC_BACKEND_MPS));
	int32_t sizes[2][24], offsets[2][24];
	int table_rows[2];
	_small_engram_tables(sizes, offsets, table_rows);
	const int total_rows = table_rows[0] + table_rows[1];
	ccv_nnc_tensor_t* const hfile = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(8U, total_rows, 264), 0);
	_engram_table(hfile->data.u8, total_rows, 256, 171);
	const ccv_nnc_tensor_param_t file_params = GPU_TENSOR_NHWC(000, 8U, total_rows, 264);
	char path[] = "/tmp/ccv-ngram-lookup-XXXXXX";
	REQUIRE(_write_file(hfile->data.u8, (size_t)total_rows * 264, ccv_nnc_tensor_data_size(file_params), path), "the tables should be written to a temporary file");
	ccv_nnc_tensor_t* const files[2] = {
		_gpu_copy(hfile),
		ccv_nnc_tensor_new_from_file(file_params, path, 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND),
	};
	ccv_nnc_tensor_view_t* htables[2];
	int i, l, f, k, c;
	for (l = 0; l < 2; l++)
	{
		int ofs[CCV_NNC_MAX_DIM_ALLOC] = { l ? table_rows[0] : 0, 0 };
		int stride[CCV_NNC_MAX_DIM_ALLOC] = { 264, 1 };
		htables[l] = ccv_nnc_tensor_view_new(hfile, CPU_TENSOR_NHWC(8U, table_rows[l], 264), ofs, stride);
	}
	int32_t* const token_map = _deepseek_token_map();
	const ngram_hash_setup_t s = {
		.L = 2, .ngram = 4, .heads_per_ngram = 8, .eos = -1, .vocabulary = DEEPSEEK_VOCABULARY, .multipliers_2d = 1,
		.multipliers = &deepseek_multipliers[0][0], .sizes = &sizes[0][0], .offsets = &offsets[0][0], .token_map = token_map,
	};
	ccv_nnc_tensor_t* hparameters[4];
	_ngram_hash_parameters(&s, hparameters);
	ccv_nnc_tensor_t* parameters[4];
	for (i = 0; i < 4; i++)
		parameters[i] = _gpu_copy(hparameters[i]);
	ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(CCV_STREAM_CONTEXT_GPU);
	// A decode step, and a prefill chunk, both past the 64 cached rows.
	const int Ts[] = { 1, 515 };
	for (c = 0; c < 2; c++)
	{
		const int T = Ts[c];
		const int N = T * 24;
		const ccv_cnnp_model_io_t context_input = ccv_cnnp_input();
		const ccv_cnnp_model_io_t tokens_input = ccv_cnnp_input();
		const ccv_cnnp_model_io_t multipliers_input = ccv_cnnp_input();
		const ccv_cnnp_model_io_t sizes_input = ccv_cnnp_input();
		const ccv_cnnp_model_io_t offsets_input = ccv_cnnp_input();
		const ccv_cnnp_model_io_t token_map_input = ccv_cnnp_input();
		const ccv_cnnp_model_io_t file_input = ccv_cnnp_input();
		const ccv_cnnp_model_io_t hashed = ccv_cnnp_model_apply(ccv_cnnp_ngram_hash(4, 8, -1, 0, "hash"), MODEL_IO_LIST(context_input, tokens_input, multipliers_input, sizes_input, offsets_input, token_map_input));
		const ccv_cnnp_model_io_t rows = ccv_cnnp_model_apply(ccv_cnnp_extract(0, "rows"), MODEL_IO_LIST(hashed));
		const ccv_cnnp_model_io_t next = ccv_cnnp_model_apply(ccv_cnnp_extract(1, "next"), MODEL_IO_LIST(hashed));
		ccv_cnnp_model_io_t embeddings[2];
		for (l = 0; l < 2; l++)
		{
			const ccv_cnnp_model_io_t layer_rows = ccv_cnnp_model_apply(ccv_cnnp_reshape(0, DIM_ALLOC(T, 24), DIM_ALLOC(l * T, 0), DIM_ALLOC(24, 1), 0), MODEL_IO_LIST(rows));
			const ccv_cnnp_model_io_t table = ccv_cnnp_model_apply(ccv_cnnp_reshape(0, DIM_ALLOC(table_rows[l], 264), DIM_ALLOC(l ? table_rows[0] : 0, 0), DIM_ALLOC(264, 1), 0), MODEL_IO_LIST(file_input));
			embeddings[l] = ccv_cnnp_model_apply(ccv_cnnp_ngram_lookup(256, 64, CCV_16F, 0), MODEL_IO_LIST(table, layer_rows));
		}
		ccv_cnnp_model_t* const model = ccv_cnnp_model_new(MODEL_IO_LIST(context_input, tokens_input, multipliers_input, sizes_input, offsets_input, token_map_input, file_input), MODEL_IO_LIST(embeddings[0], embeddings[1], next), 0, "engram");
		ccv_cnnp_model_compile(model, TENSOR_PARAM_LIST(GPU_TENSOR_NHWC(000, 32S, 3), GPU_TENSOR_NHWC(000, 32S, T), parameters[0]->info, parameters[1]->info, parameters[2]->info, parameters[3]->info, file_params), CMD_NOOP(), CMD_NOOP());
		for (f = 0; f < 2; f++)
		{
			int32_t* const raw = _random_tokens(3 + 2 * T, DEEPSEEK_VOCABULARY, 181 + c * 2 + f);
			ccv_nnc_tensor_t* const hcontext = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 3), 0);
			memcpy(hcontext->data.i32, raw, sizeof(int32_t) * 3);
			ccv_nnc_tensor_t* const context = _gpu_copy(hcontext);
			ccv_nnc_tensor_t* tokens[2];
			ccv_nnc_tensor_t* outputs[2][3];
			for (k = 0; k < 2; k++)
			{
				ccv_nnc_tensor_t* const htokens = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, T), 0);
				memcpy(htokens->data.i32, raw + 3 + k * T, sizeof(int32_t) * T);
				tokens[k] = _gpu_copy(htokens);
				ccv_nnc_tensor_free(htokens);
				outputs[k][0] = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, T, 24 * 256), 0);
				outputs[k][1] = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 16F, T, 24 * 256), 0);
				outputs[k][2] = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 3), 0);
			}
			// The second step reads the first's next context, with no wait between them.
			for (k = 0; k < 2; k++)
				ccv_cnnp_model_evaluate(model, (ccv_cnnp_evaluate_param_t){.requires_grad = 0, .is_test = 1}, TENSOR_LIST(k ? outputs[0][2] : context, tokens[k], parameters[0], parameters[1], parameters[2], parameters[3], files[f]), outputs[k], 3, 0, stream);
			ccv_nnc_stream_context_wait(stream);
			int32_t* const expected_rows = (int32_t*)ccmalloc(sizeof(int32_t) * 2 * N);
			for (k = 0; k < 2; k++)
			{
				_ngram_hash_expected(&s, raw + k * T, T, expected_rows);
				for (l = 0; l < 2; l++)
				{
					ccv_nnc_tensor_t* const expected = _engram_expected((ccv_nnc_tensor_t*)htables[l], expected_rows + l * N, N);
					ccv_nnc_tensor_t* const out = _host_copy(outputs[k][l]);
					size_t first;
					REQUIRE(!_bits_differ(out->data.u8, expected->data.u8, (size_t)N * 256, sizeof(uint16_t), &first), "step %d of layer %d should match the CPU (T %d, %s table, first difference at row %d)", k, l, T, f ? "file" : "resident", (int)(first / 256));
					ccv_nnc_tensor_free(expected);
					ccv_nnc_tensor_free(out);
				}
				ccv_nnc_tensor_t* const hnext = _host_copy(outputs[k][2]);
				REQUIRE_ARRAY_EQ(int32_t, hnext->data.i32, raw + (k + 1) * T, 3, "step %d's next context should be its last 3 tokens (T %d, %s table)", k, T, f ? "file" : "resident");
				ccv_nnc_tensor_free(hnext);
			}
			ccfree(expected_rows);
			for (k = 0; k < 2; k++)
			{
				ccv_nnc_tensor_free(tokens[k]);
				for (i = 0; i < 3; i++)
					ccv_nnc_tensor_free(outputs[k][i]);
			}
			ccv_nnc_tensor_free(context);
			ccv_nnc_tensor_free(hcontext);
			ccfree(raw);
		}
		ccv_cnnp_model_free(model);
	}
	ccv_nnc_stream_context_free(stream);
	for (i = 0; i < 4; i++)
	{
		ccv_nnc_tensor_free(hparameters[i]);
		ccv_nnc_tensor_free(parameters[i]);
	}
	for (l = 0; l < 2; l++)
		ccv_nnc_tensor_view_free(htables[l]);
	ccv_nnc_tensor_free(files[0]);
	ccv_nnc_tensor_free(files[1]);
	ccv_nnc_tensor_free(hfile);
	unlink(path);
	ccfree(token_map);
}

// Qwen4's per-layer embedding as models: a hash without a token map, whose rows [T, heads] the lookup reads whole
// from one resident table, with ends of sequence among the tokens.
TEST_CASE("n-gram hash and lookup models of qwen4 without a token map")
{
	GUARD_ELSE_RETURN(ccv_nnc_cmd_ok(CCV_NNC_NGRAM_HASH_FORWARD, CCV_NNC_BACKEND_MPS) && ccv_nnc_cmd_ok(CCV_NNC_NGRAM_LOOKUP_FORWARD, CCV_NNC_BACKEND_MPS));
	const int T = 7;
	int32_t sizes[16], offsets[16];
	int table_rows = 0;
	int i;
	for (i = 0; i < 16; i++)
	{
		sizes[i] = 1009 + 8 * i;
		offsets[i] = table_rows;
		table_rows += sizes[i];
	}
	const ngram_hash_setup_t s = {
		.L = 1, .ngram = 3, .heads_per_ngram = 8, .eos = QWEN4_EOS, .vocabulary = 0, .multipliers_2d = 0,
		.multipliers = qwen4_multipliers, .sizes = sizes, .offsets = offsets, .token_map = 0,
	};
	ccv_nnc_tensor_t* hparameters[4];
	_ngram_hash_parameters(&s, hparameters);
	ccv_nnc_tensor_t* parameters[3];
	for (i = 0; i < 3; i++)
		parameters[i] = _gpu_copy(hparameters[i]);
	ccv_nnc_tensor_t* const htable = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(8U, table_rows, 264), 0);
	_engram_table(htable->data.u8, table_rows, 256, 191);
	ccv_nnc_tensor_t* const table = _gpu_copy(htable);
	int32_t* const raw = _random_tokens(2 + T, QWEN4_VOCABULARY, 197);
	raw[1] = QWEN4_EOS;
	raw[5] = QWEN4_EOS;
	ccv_nnc_tensor_t* const hcontext = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, 2), 0);
	memcpy(hcontext->data.i32, raw, sizeof(int32_t) * 2);
	ccv_nnc_tensor_t* const htokens = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, T), 0);
	memcpy(htokens->data.i32, raw + 2, sizeof(int32_t) * T);
	ccv_nnc_tensor_t* const context = _gpu_copy(hcontext);
	ccv_nnc_tensor_t* const tokens = _gpu_copy(htokens);
	const ccv_cnnp_model_io_t context_input = ccv_cnnp_input();
	const ccv_cnnp_model_io_t tokens_input = ccv_cnnp_input();
	const ccv_cnnp_model_io_t multipliers_input = ccv_cnnp_input();
	const ccv_cnnp_model_io_t sizes_input = ccv_cnnp_input();
	const ccv_cnnp_model_io_t offsets_input = ccv_cnnp_input();
	const ccv_cnnp_model_io_t table_input = ccv_cnnp_input();
	const ccv_cnnp_model_io_t hashed = ccv_cnnp_model_apply(ccv_cnnp_ngram_hash(3, 8, QWEN4_EOS, 0, "hash"), MODEL_IO_LIST(context_input, tokens_input, multipliers_input, sizes_input, offsets_input));
	const ccv_cnnp_model_io_t rows = ccv_cnnp_model_apply(ccv_cnnp_extract(0, "rows"), MODEL_IO_LIST(hashed));
	const ccv_cnnp_model_io_t next = ccv_cnnp_model_apply(ccv_cnnp_extract(1, "next"), MODEL_IO_LIST(hashed));
	const ccv_cnnp_model_io_t embeddings = ccv_cnnp_model_apply(ccv_cnnp_ngram_lookup(256, 0, CCV_32F, "lookup"), MODEL_IO_LIST(table_input, rows));
	ccv_cnnp_model_t* const model = ccv_cnnp_model_new(MODEL_IO_LIST(context_input, tokens_input, multipliers_input, sizes_input, offsets_input, table_input), MODEL_IO_LIST(embeddings, next), 0, "qwen4");
	ccv_cnnp_model_compile(model, TENSOR_PARAM_LIST(context->info, tokens->info, parameters[0]->info, parameters[1]->info, parameters[2]->info, table->info), CMD_NOOP(), CMD_NOOP());
	ccv_nnc_tensor_t* const out = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32F, T, 16 * 256), 0);
	ccv_nnc_tensor_t* const next_tensor = ccv_nnc_tensor_new(0, GPU_TENSOR_NHWC(000, 32S, 2), 0);
	ccv_cnnp_model_evaluate(model, (ccv_cnnp_evaluate_param_t){.requires_grad = 0, .is_test = 1}, TENSOR_LIST(context, tokens, parameters[0], parameters[1], parameters[2], table), TENSOR_LIST(out, next_tensor), 0, 0);
	int32_t expected_rows[7 * 16];
	_ngram_hash_expected(&s, raw, T, expected_rows);
	ccv_nnc_tensor_t* const hrows = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32S, T, 16), 0);
	memcpy(hrows->data.i32, expected_rows, sizeof(expected_rows));
	ccv_nnc_tensor_t* const expected = ccv_nnc_tensor_new(0, CPU_TENSOR_NHWC(32F, T, 16 * 256), 0);
	REQUIRE_EQ(ccv_nnc_cmd_exec(CMD_NGRAM_LOOKUP_FORWARD(256, 0), ccv_nnc_no_hint, 0, TENSOR_LIST(htable, hrows), TENSOR_LIST(expected), 0), CCV_NNC_EXEC_SUCCESS, "CPU n-gram lookup should execute");
	ccv_nnc_tensor_t* const hout = _host_copy(out);
	size_t first;
	REQUIRE(!_bits_differ(hout->data.u8, expected->data.u8, (size_t)T * 16 * 256, sizeof(float), &first), "the model should match the CPU bit for bit (first difference at row %d)", (int)(first / 256));
	ccv_nnc_tensor_t* const hnext = _host_copy(next_tensor);
	REQUIRE_ARRAY_EQ(int32_t, hnext->data.i32, raw + T, 2, "the next context should be the last 2 tokens");
	ccv_cnnp_model_free(model);
	ccv_nnc_tensor_free(hnext);
	ccv_nnc_tensor_free(hout);
	ccv_nnc_tensor_free(expected);
	ccv_nnc_tensor_free(hrows);
	ccv_nnc_tensor_free(next_tensor);
	ccv_nnc_tensor_free(out);
	ccv_nnc_tensor_free(tokens);
	ccv_nnc_tensor_free(context);
	ccv_nnc_tensor_free(htokens);
	ccv_nnc_tensor_free(hcontext);
	ccfree(raw);
	ccv_nnc_tensor_free(table);
	ccv_nnc_tensor_free(htable);
	for (i = 0; i < 3; i++)
	{
		ccv_nnc_tensor_free(hparameters[i]);
		ccv_nnc_tensor_free(parameters[i]);
	}
}

#include "case_main.h"
