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

The convolution test covers both sides and three sequences per batch at widths 2048 (lengths 1–8) and 6656 (lengths 1–16). The policy test checks exploration, incomplete rounds, hysteresis, fixed limits and request reset.

The TP3 test compares token IDs and logits for three uneven shards against the exact ranks of shuffled inputs. It also checks insufficient output capacity. Use `--verbosity 4` to see the tiled MoE dispatch message.

Muse-Glimmer 1.5 uses a 16-position DFlash2 block with up to 15 proposals. Use a matching Q8_0 draft with its own copies of the target token embedding and output tensors on one CUDA device. Set `--spec-draft-n-max 15` and use the same `LLAMA_DF7_LOCAL=1`, `LLAMA_DF7_CONV=1` and `LLAMA_DF7_GPU_TOP_K=1` switches as for Qwen. The server logs these rounds as `DF15` and ignores `LLAMA_DF7_VERIFY` for this fixed-length policy. Check the prompt and decode rates separately with prompt caching disabled. Confirm that the prompt was fully processed and the device feature path was selected.

GPU top-k requires one DF7 or DF15 slot, a contiguous vocabulary split or full replica and the standard sampler order with 1 to 127 candidates. The GPU returns one extra entry per shard to detect ties. For plain greedy requests it returns the best two entries per shard. Grammar, active penalties, biases, logprobs, reasoning control, imminent forced budget tokens, tied winners and unsupported layouts use the full logits path. For a seeded comparison check the output hash, draft acceptance, `DF7 bytes/round` and `DF7 host ms/round`. Include a request with penalties to verify fallback.

For server tests, use the same target, draft, sampling parameters, token budget and input. Compare the output, completion length and draft acceptance alongside wall time. Changing the verification length or the MoE kernel can change the token sequence. A higher acceptance rate on a different continuation does not establish a faster kernel.

`DF7 host ms/round` reports host intervals measured from the start of drafting through KV trimming. Injection can queue GPU work that completes in a later interval. The total includes bookkeeping between phases and excludes response serialization. The policy uses only complete rounds with the requested prefix length. `DF7 bytes/round` counts logical API payloads during generation, not measured PCIe traffic. Local feature reads still require synchronization between the target and the draft.

## SM75 expert routing

Build with `sm75/build-qwen4.sh`. The three optional dispatch switches require the signed Q6 build option. They only affect Turing MMVQ with 5 to 8 tokens, eight routes, F32 output and dense expert weights. The gate/up path requires plain fused SwiGLU with a shared input vector per token. Down uses one vector per route. Bias, external scales, shared expert fusion, other shapes and partial tiles keep the previous dispatch. Each flag is read once per process.

```bash
export GGML_SM75_Q6_MOE_TILE=1 GGML_TEST_SM75_Q6=1 OMP_NUM_THREADS=3
build-sm75/bin/test-backend-ops test -b CUDA0
GGML_SM75_Q6_PAIR=1 GGML_SM75_Q8_PAIR=1 build-sm75/bin/test-backend-ops test -b CUDA0
GGML_SM75_Q6_PROJECT=1 build-sm75/bin/test-backend-ops test -b CUDA0
GGML_SM75_Q6_PAIR=1 GGML_SM75_Q6_PROJECT=1 build-sm75/bin/test-backend-ops test -b CUDA0
```

The routing cases rotate experts across ranks, skip an assignment with a negative ID and cover entirely distinct routes. Check the dispatch messages as well as the case count. Each matching warp searches up to 64 assignments by ballot, then the first member computes both results. No route table survives a graph replay. The TP3 test changes the winners on the same allocation for 1 to 8 rows and checks capacity and exact ranks.

For end-to-end verification, compare each quantization to its own baseline with the same seed and no prompt cache. Check the complete response hash, acceptance, graph reuse, host timings, transfer counts and memory after the request. Repeat a short request on the same slot around the microbatch boundary. Interleave penalties, grammar, logprobs and a small reasoning budget. Check that full logits are used when required and the repeated request still matches. Leave unproven switches off.

## NUMA placement of NCCL shared memory on Linux SM75 TP3

Two independent settings are available to router presets. The defaults inherit the existing environment. Set them only for the target worker.

- `nccl-shm-locality = 1` selects sender buffers with NCCL 2.31.2. Use `2` for receiver buffers. This sets NCCL_SHM_LOCALITY in the child. Check the installed NCCL version and SHM transport when changing machines.
- `sm75-nccl-local = 1` requests rank-local allocations via GGML_SM75_NCCL_LOCAL. Each of three temporary threads selects its device and binds new host allocations to its nearest NUMA node before initializing its rank. The NCCL proxy threads inherit the policy. The loader's policy stays unchanged. MPOL_BIND restricts worker allocations to the selected node, so check available memory on both nodes.

This path requires Linux with CUDA 13+, three SM75 devices spanning host nodes 0 and 1, both nodes allowed, and the default caller policy. Failed preflight, thread creation or binding falls back to ncclCommInitAll. An error in blocking rank initialization uses NCCL_CHECK in the affected worker to avoid joining peers that can be waiting for it. To revert, remove both options and reload the preset. The settings do not enable P2P, force a protocol or change channel counts.

For verification, check just the two variables in the model worker environment. Inspect /proc/<worker-pid>/numa_maps after warm-up, counting each large /dev/shm/nccl-* object once. Expect two buffers on node 0 and four on node 1 for two channels and a 1+2 GPU topology. Compare output hash and draft counts at identical seed, target, draft, TP, context, batch and input. Record prefill and generation separately. Compare the interval from the latest kernel start to the latest kernel end across ranks for each collective. This includes synchronization and NCCL work.
