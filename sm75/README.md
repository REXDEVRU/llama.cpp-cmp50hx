# SM75 functional checks

Run these commands from the repository root after building with `sm75/build-qwen4.sh`. They use synthetic inputs and do not require a model or a running server.

```bash
set -eu
bin="$PWD/build-sm75/bin"
c++ -std=c++17 -O2 sm75/test-df7-policy.cpp -o "$bin/test-df7-policy"
"$bin/test-df7-policy"
c++ -std=c++17 -O2 -ffp-contract=off -Iggml/include sm75/test-df7-conv.cpp \
    -L"$bin" -Wl,-rpath,"$bin" -lggml -lggml-base -o "$bin/test-df7-conv"
"$bin/test-df7-conv" CPU
"$bin/test-df7-conv" CUDA0
# Requires three CUDA devices.
c++ -std=c++17 -O2 -Iggml/include sm75/test-df7-topk.cpp \
    -L"$bin" -Wl,-rpath,"$bin" -lggml -lggml-base -o "$bin/test-df7-topk"
"$bin/test-df7-topk"
GGML_SM75_Q6_MOE_TILE=1 GGML_TEST_SM75_Q6=1 "$bin/test-backend-ops" test -b CUDA0
for cutoff in 8 4; do
    GGML_SM75_Q6_MOE_MMVQ_MAX="$cutoff" GGML_TEST_SM75_Q6=1 \
        "$bin/test-backend-ops" test -b CUDA0
done
```

The convolution test covers both sides and block lengths from one to eight with three sequences per batch. The policy test checks exploration, incomplete rounds, hysteresis, fixed limits and request reset.

The TP3 test compares token IDs and logits for three uneven shards against the exact ranks of shuffled inputs. It also checks insufficient output capacity. Use `--verbosity 4` to see the tiled MoE dispatch message.

GPU top-k requires one DF7 slot, a contiguous vocabulary split or full replica and the standard sampler order with 1 to 127 candidates. The GPU returns one extra entry per shard to detect ties. For plain greedy requests it returns the best two entries per shard. Grammar, active penalties, biases, logprobs, reasoning control, imminent forced budget tokens, tied winners and unsupported layouts use the full logits path. For a seeded comparison check the output hash, draft acceptance, `DF7 bytes/round` and `DF7 host ms/round`. Include a request with penalties to verify fallback.

For server tests, use the same target, draft, sampling parameters, token budget and input. Compare the output, completion length and draft acceptance alongside wall time. Changing the verification length or the MoE kernel can change the token sequence. A higher acceptance rate on a different continuation does not establish a faster kernel.

`DF7 host ms/round` reports host intervals measured from the start of drafting through KV trimming. Injection can queue GPU work that completes in a later interval. The total includes bookkeeping between phases and excludes response serialization. The policy uses only complete rounds with the requested prefix length. `DF7 bytes/round` counts logical API payloads during generation, not measured PCIe traffic. Local feature reads still require synchronization between the target and the draft.
