include ../../../lib/config.mk

export LSAN_OPTIONS=suppressions=known-leaks.txt
LDFLAGS := -L"../../../lib" -lccv $(LDFLAGS)
CFLAGS := -O3 -Wall -I"../../../lib" -I"../../" $(CFLAGS)
TARGETS = cudnn.tests cublas.tests schedule.tests symbolic.graph.vgg.d.tests graph.vgg.d.tests dense.net.tests parallel.tests nccl.tests compression.tests index.tests dynamic.graph.tests cifar.tests imdb.tests loss.tests random.tests swish.tests sgd.tests rmsprop.tests adam.tests upsample.tests smooth_l1.tests roi_align.tests nms.tests compare.tests transform.tests cnnp.core.tests concat.tests lamb.tests reduce.tests lstm.tests gelu.tests rotate_half.tests walsh_hadamard_transform.tests hyper_connection.tests gated_delta.tests causal_convolution.tests moe_routing.tests moe_weights_streaming.tests swiglu.tests segmented_swiglu.tests conform_data_format.tests mpsblas.tests mpsdnn.tests mps.thread.tests leaky_relu.tests datatype.tests tensor.tests palettize.tests tmcq.tests pad.tests sort.tests partition.tests unique_consecutive.tests scatter_add.tests grid_sample.tests

ifeq ($(shell uname 2>/dev/null || echo Unknown),Darwin)
	LDFLAGS += -Wl,-U,___test_case_setup,-U,___test_case_teardown
endif

TARGETS += rmsnorm_gated.tests signed_sqrt.tests tanh_squared_relu.tests scaled_dot_product_arg_partition.tests packed_expert_addressing.tests empty_decoder.tests

TARGETS += sol_attention.tests

TARGETS += relative_bias_attention.tests attention_residual.tests message_gate.tests gated_residual.tests ngram_hash.tests

TARGETS += tmcq_mps.tests tmcq_cuda.tests tmcq_codebook_paths_mps.tests ftq.tests ftq_mps.tests

TARGET_SRCS := $(patsubst %,%.c,$(TARGETS))

.PRECIOUS: $(patsubst %,%.o,$(TARGETS))

.PHONY: release all test clean dep

release: all

include ../../../lib/scheme.mk

all: $(TARGETS)

test:
	@for test in $(TARGETS) ; do LLVM_PROFILE_FILE="$$test.profraw" ./"$$test" || exit ; done

clean:
	${MAKE} clean -C ../../../lib ; rm -f *.o $(TARGETS)

%.tests: %.tests.o libccv.a
	$(CC) -o $@ $< $(LDFLAGS)

libccv.a:
	${MAKE} -C ../../../lib

%.o: %.c
	$(CC) $< -o $@ -c $(CFLAGS)

.gitignore:
	echo $(TARGETS) | tr ' ' '\n' > .gitignore

dep: .dep.mk
.dep.mk: $(TARGET_SRCS)
	$(CC) $(CFLAGS) -MM $^ > .dep.mk

-include .dep.mk
