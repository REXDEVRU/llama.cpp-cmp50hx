# SM75 functional checks

Run from the repository root after building with `sm75/build-qwen4.sh`. The selection test uses GGUF metadata. The standalone backend tests use synthetic inputs.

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

Muse-Glimmer 1.5 uses a 16-position DFlash2 block with up to 15 proposals. Use a matching Q8_0 draft with its own copies of the target token embedding and output tensors on one CUDA device. The current Muse preset specifies `--spec-draft-n-max 15`. When testing in manual mode use the same `LLAMA_DF7_LOCAL=1`, `LLAMA_DF7_CONV=1` and `LLAMA_DF7_GPU_TOP_K=1` switches as for Qwen. The server logs these rounds as `DF15` and ignores `LLAMA_DF7_VERIFY` for this fixed-length policy. Check the prompt and decode rates separately with prompt caching disabled. Confirm that the prompt was fully processed and the device feature path was selected.

For a single DF7 or DF15 slot, GPU top-k requires a contiguous vocabulary split or full replica and the standard sampler order with 1 to 127 candidates. The [two-slot Muse paths](#two-muse-df15-slots-on-sm75) add their own eligibility checks. The GPU returns one extra entry per shard to detect ties. For plain greedy requests it returns the best two entries per shard. Grammar, active penalties, biases, logprobs, reasoning control, imminent forced budget tokens, tied winners and unsupported layouts use the full logits path. For a seeded comparison check the output hash, draft acceptance, `DF7 bytes/round` and `DF7 host ms/round`. Include a request with penalties to verify fallback.

For server tests, use the same target, draft, sampling parameters, token budget and input. Compare the output, completion length and draft acceptance alongside wall time. Changing the verification length or the MoE kernel can change the token sequence. A higher acceptance rate on a different continuation does not establish a faster kernel.

`DF7 host ms/round` reports host intervals measured from the start of drafting through KV trimming. Injection can queue GPU work that completes in a later interval. The total includes bookkeeping between phases and excludes response serialization. The policy uses only complete rounds with the requested prefix length. `DF7 bytes/round` counts logical API payloads during generation, not measured PCIe traffic. Local feature reads still require synchronization between the target and the draft.

## Automatic server settings

Use a [model preset](profiles/README.md) with the current `llama-server`. The [mode selector](../README.md#how-tuning-is-selected) runs once per model process, after path resolution and before loading the target or draft. The router itself receives no automatic tuning flags. Direct invocation with the same model and arguments uses the same policy. The selectors below apply to the server. Standalone backend tests still need explicit environment variables.

The hardware check requires tensor parallelism across three distinct physical SM75 devices in one CUDA backend. Each device must report a positive SM count. The counts may differ. The selector checks tensor dimensions and counts in the first GGUF shard. Different quantizations, incomplete metadata and other shard layouts can leave individual optimizations inactive. The backend still validates the operation before dispatch.

| Matching configuration | Settings added by `auto` |
| --- | --- |
| Muse Glimmer 52 layers, 6656 x 19968 Q8_0 gate/up throughout, split 9,8,9 and Q8_0 K/V | `sm75-muse-q8`, `-proj`, `-norm`, `-upload`, `-overlap`, `-ffn-overlap`, `-unified`, `-640` (all with the `sm75-muse` prefix) |
| Muse above with greedy DFlash2 x15 on a target rank, two slots, split KV, draft microbatch 256 | Additional `sm75-muse-draft`, `sm75-muse-kv`, `sm75-muse-solo`, `sm75-muse-pair`. Continuous batching with batch 2048 and microbatch 768 adds `sm75-muse-sched`. |
| Qwen3.8 27B UD Q6_K_XL (65 blocks) | Keep the fork's default dense MMVQ cutoff of three rows. Set `sm75-k-mmvq-8 = 1` explicitly to use the eight-row upstream cutoff for Q4_K, Q5_K and Q6_K. Changing kernels can change token IDs. |
| Muse and Qwen3.8 Q6 above, with [supported NUMA placement](#numa-placement-of-nccl-shared-memory-on-linux-sm75-tp3) | `sm75-nccl-local = 1` and `nccl-shm-locality = 1` |
| Qwen4 35B A3B UD Q6_K_XL or mixed Q4_K_XL with Q6_K down experts | `GGML_SM75_Q6_MOE_TILE`, `GGML_SM75_Q6_PAIR`, `GGML_SM75_Q6_PROJECT` for eligible Q6_K operations |
| Greedy local DFlash x7 on Qwen4 Q6/Q8 or DFlash2 x15 on Muse, compatible draft dimensions and convolution | `LLAMA_DF7_LOCAL`, `LLAMA_DF7_CONV`, `LLAMA_DF7_GPU_TOP_K` |
| Qwen3.8 Q8 with 65 Q8_0 gate/up pairs, `c = 262144`, MTP x4 | With one slot, Q8_0 K/V and supported NUMA placement, add `sm75-nccl-local = 1` and `nccl-shm-locality = 1`. The dense MMVQ cutoff stays unchanged. |
| Qwen4 Q6 as above with one slot, `c = 262144`, MTP x2 and Q8_0 K/V | Also add `sm75-nccl-local = 1` and `nccl-shm-locality = 1` on supported NUMA hosts. The larger MTP profile and DFlash keep default placement. |
| Qwen3.8 Q8 at 480000 and Qwen4 Q8 MTP | Built-in kernel dispatch only |

`sm75-muse-unified = 1` sets `GGML_SM75_MUSE_UNIFIED=1`. The loader checks all gate/up pairs before packing them once on the selected GPUs. The GGUF on disk is unchanged. Set the option to `0` to retain native weights. Experimental walk, Q8 pair, adaptive verifier and expert cutoff overrides remain manual.

Packed Muse gate/up uses the local MMQ schedule for each rank. Whole tiles write the result directly. For split tiles, gate and up accumulate separately in FP32 before SwiGLU. The two attention slices use the original batch geometry. No SM count override is needed after a hardware change.

For presets use the keys below inside the model section. With direct invocation use the corresponding environment variables. The flags listed in the startup log describe the worker configuration. Check backend messages for actual use. Automatic settings are applied after process startup and may be absent from Linux `/proc/PID/environ`.

### Historical benchmark settings

For the b13705 and b13707 rows in the [benchmark table](../README.md#benchmarks-on-three-cmp-50hx-gpus), use the matching source revision and template. These binaries predate the mode selector. The harness exported the following variables for the fork only, in addition to the common transport settings in the main README.

```bash
export GGML_SM75_Q6_MOE_TILE=1 GGML_SM75_Q6_PAIR=1 GGML_SM75_Q6_PROJECT=1
export LLAMA_DF7_LOCAL=1 LLAMA_DF7_CONV=1 LLAMA_DF7_GPU_TOP_K=1
```

For Muse, add all 13 `sm75-muse-*` settings from the first two table rows with value `1`. For Qwen3.8 Q6 on b13707 add `sm75-k-mmvq-8 = 1`. Both also used `sm75-nccl-local = 1` and `nccl-shm-locality = 1`. The historical Qwen4 rows had no explicit placement. Use a separate shell for these exports so the current selector can start with a clean environment.

### Test selection without loading weights

Run from the repository root on a host with the GGUFs referenced by the chosen preset. The test reads headers, parses the real preset and simulates device discovery. Run each file in a fresh shell process with no inherited tuning flags. The optional `--probe` uses real device discovery and expects the benchmark NUMA layout.

```bash
b="$PWD/build-sm75/bin"
c++ -std=c++17 -O1 -Wall -Wextra -Icommon -Iinclude -Iggml/include -Itools/server -Ivendor \
  sm75/test-auto.cpp -L"$b" -Wl,-rpath,"$b" -lllama-common -lllama -lggml -lggml-base -lggml-cpu -o "$b/test-auto"
for p in sm75/profiles/*.ini; do
  CUDA_VISIBLE_DEVICES="" "$b/test-auto" "$p" || exit 1
done
CUDA_DEVICE_ORDER=PCI_BUS_ID "$b/test-auto" sm75/profiles/muse-glimmer-1.5-30b-q8_0.ini --probe
```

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

Two independent settings are available to router presets. Explicit values override inherited and automatically selected settings. Set them only for the target worker.

- `nccl-shm-locality = 1` selects sender buffers with NCCL 2.31.2. Use `2` for receiver buffers. This sets NCCL_SHM_LOCALITY in the child. Check the installed NCCL version and SHM transport when changing machines.
- `sm75-nccl-local = 1` requests rank-local allocations via GGML_SM75_NCCL_LOCAL. Each of three temporary threads selects its device and binds new host allocations to its nearest NUMA node before initializing its rank. The NCCL proxy threads inherit the policy. The loader's policy stays unchanged. MPOL_BIND restricts worker allocations to the selected node, so check available memory on both nodes.

Automatic placement requires NCCL 2.31.2 at runtime. The local initialization path requires Linux with CUDA 13+, three SM75 devices spanning host nodes 0 and 1, both nodes allowed, and the default caller policy. Failed preflight, thread creation or binding falls back to ncclCommInitAll. An error in blocking rank initialization uses NCCL_CHECK in the affected worker to avoid joining peers that can be waiting for it. To revert, use manual mode, remove both options and unset the corresponding environment variables before starting a fresh worker. The settings do not enable P2P, force a protocol or change channel counts.

Check both switches in the worker startup log. If visible, `NCCL TP3 initialized with local NUMA workers` confirms successful initialization. Look for `local NCCL setup unavailable` on fallback. For SHM transport, set `pid` to the numeric PID of the model worker and run `grep "/dev/shm/nccl-" "/proc/$pid/numa_maps"` after warm-up. Count each large buffer once. With one GPU on node 0 and two on node 1, the benchmark host used roughly twice as many pages on node 1. MTP can create a second set of buffers. Compare output hash and draft counts at identical seed, target, draft, TP, context, batch and input. Record prefill and generation separately. Compare the interval from the latest kernel start to the latest kernel end across ranks for each collective. This includes synchronization and NCCL work.

## Muse Q8_0 prefill on SM75

Two worker presets target the CMP 50HX tensor split with local FFN widths 6912/6144/6912 and prefill batches of 768 and 512. Each defaults to off.

* `sm75-muse-q8 = 1` sets `GGML_SM75_MUSE_Q8=1`. Four consecutive Q8_0 projections of the same 6656-wide F32 input (two 2048 and two 128 outputs) share a single Q8_1 conversion. Each MMQ still owns its output and original Stream-K partition. Noncontiguous tensors, other shapes, concurrent streams and disabled fusion take the regular path.
* `sm75-muse-proj = 1` sets `GGML_SM75_MUSE_PROJ=1`. The output and down projections use 128 by 128 whole tiles for K of 2048, 6144 or 6912 and M of 6656. Split tiles preserve the per-device Stream-K boundaries of the full batch, including when attention overlaps communication. The kernel uses the existing int8 MMA loop and scale order. Decode and tail batches use the original dispatch.

Compare every output byte for two different activations per graph, including fallback batches 511 and 16. Run on an idle SM75 worker with the local shared libraries.

```bash
set -eo pipefail
b="$PWD/build-sm75/bin"
g++ -std=c++17 -O2 -Iggml/include sm75/test-muse-q8.cpp -L"$b" -lggml -lggml-base -Wl,-rpath,"$b" -o "$b/test-muse-q8"
for f in 0 1; do
    GGML_SM75_MUSE_Q8="$f" GGML_SM75_MUSE_PROJ="$f" "$b/test-muse-q8" | sha256sum
done
```

The two hashes must match. Also check a TP3 trace for fewer `quantize_mmq_q8_1` launches, `muse_q8_proj` grids of 6x52 and 4x52 and unchanged collective counts. Compare time to the last NCCL entry across ranks separately from collective completion. For DF15 replay the same uncached long request, checking response hash, token counts, acceptance and peak memory before enabling either option. Disable either option with 0 and reload the worker.

## Experimental TP3 prefill overlap for Muse

With both projection and post-reduction normalization enabled, the worker preset
`sm75-muse-overlap = 1` sets `GGML_SM75_MUSE_OVERLAP=1`.
Only a single-use `attn_o_proj` with two active Q8_0 [2048,6656] weights
and a zero contributor is eligible. Rows must be 512 or 768, or 640 with
the 640 preset. The existing SM75 projection processes 128 rows then the
rest. A separate stream per device reduces the first BF16 slice while the
remaining projection runs. Both grouped collectives rejoin before the
original post-norm. Three-contributor FFN and decode keep their original path.

Build test-muse-norm as below. On three idle GPUs run this additional check.

```bash
GGML_SM75_NCCL_LOCAL=1 NCCL_SHM_LOCALITY=1 GGML_SM75_MUSE_NORM=1 GGML_SM75_MUSE_UPLOAD=1 \
GGML_SM75_MUSE_PROJ=1 GGML_SM75_MUSE_640=1 GGML_SM75_MUSE_OVERLAP=1 LLAMA_MUSE_TIMING=1 \
"$b/test-muse-norm"
```

Check raw projection and post-norm bytes with the inactive rank rotating,
both prefix lengths and changed inputs. Require rejection of unsupported
shapes and three live contributors. For an application comparison use
the same two uncached long prompts, scheduler, TP split and NCCL settings,
with only the overlap preset toggled. Require dispatch logs on both 768
and 640, matching response hashes and acceptance per slot. Check the actual
intersection of the first NCCL kernel and the tail projection on each active
GPU, total pair time, second prefill rate, first stream pauses and peak VRAM.
A dispatch log alone does not establish a speedup.

### Start FFN during attention communication

With the previous overlap enabled, add the worker-only preset
`sm75-muse-ffn-overlap = 1` (`GGML_SM75_MUSE_FFN_OVERLAP=1`).
After the first 128 attention rows are reduced, start attention post-norm,
FFN pre-norm and fused Q8_0 gate/up/SwiGLU for those rows on the compute
stream. The rest of attention is reduced concurrently. Only the exact
nine-node suffix with two 6912-wide and one 6144-wide FFN shards qualifies.
Keep down and its three-input BF16 AllReduce full-sized. A miss before
submission falls back to attention-only overlap or the normal graph.
Each device uses 3.375 MiB of temporary head storage from the stream pool.
The specialized FFN kernel is limited to the validated slices.

Build the same test as below. On three idle GPUs run the attention test
above and repeat with `GGML_SM75_MUSE_FFN_OVERLAP=1`. Require byte equality
of SwiGLU, down and the full BF16 sum for 512/640/768 rows, including
alternating zero attention contributors. With Nsight check the 1x96 and
1x108 head grids against the second attention AllReduce and confirm just
one full FFN collective. The test attaches the normal eight-row MMVQ scratch
to the FFN scale node and rejects a broken back-link. Only the local slice
copy discards the link. Verify the original graph retains it on reuse.
Compare two unprofiled pairs with attention overlap
enabled in both. Require `Muse TP3 overlap rows=640 head=128 ffn=1` and the
corresponding 768 dispatch, identical hashes and acceptance per slot. Check
first stream stalls, second prefill speed, pair duration and sampled free VRAM.
Use 0 for this preset to keep attention overlap alone.

## Muse SM75 post-AllReduce normalization and prefill copies

The following two presets are independent. Scope them to the Muse worker. Leave NCCL reduction precision, rank order, placement and the existing Q8 presets unchanged.

* `sm75-muse-norm = 1` sets `GGML_SM75_MUSE_NORM=1`. For 6656-wide contiguous FP32 activations with 512 or 768 rows on SM75 TP3, the CUDA backend can consume the first three operations after a BF16 AllReduce. The normal RMSNorm kernel reads the private BF16 sum, applies the FP32 weight and adds the residual. Each rank must validate before submission. The original FP32 expansion and graph run on a miss.
* `sm75-muse-upload = 1` sets `GGML_SM75_MUSE_UPLOAD=1`. Large mirrored prefill inputs enqueue three host-to-device copies before waiting for completion. Synchronous Q8_0 KV exports of 128 to 8192 rows with a 136-byte shard and 272-byte output pitch use a contiguous transfer followed by host interleaving. The temporary host allocation is at most 1088 KiB per call.

With three idle cards and a shared SM75 build, compare each output byte with the original reduction and graph, including zero contributors, fallback shapes and interleaved checkpoint ranges.

```bash
b="$PWD/build-sm75/bin"
g++ -std=c++17 -O2 -Iggml/include -Iggml/src sm75/test-muse-norm.cpp -L"$b" -lggml -lggml-base -Wl,-rpath,"$b" -o "$b/test-muse-norm"
GGML_SM75_NCCL_LOCAL=1 NCCL_SHM_LOCALITY=1 GGML_SM75_MUSE_NORM=1 GGML_SM75_MUSE_UPLOAD=1 "$b/test-muse-norm"
```

For the server check, compare the tokens, full response digest and DFlash acceptance with the same uncached prompt. Check the BF16-input RMS kernels, the union of large upload intervals, and the number and duration of checkpoint transfers with Nsight Systems. Compare boundaries with and without checkpoints separately. Disable either option with 0 and reload the preset.

## Muse draft injection, KV checkpoints and isolated DF15 verification

Only enable these presets manually on a tested Muse worker.

* `sm75-muse-kv = 1` sets `GGML_SM75_MUSE_KV=1`. After both schedulers drain, export the two distinct caches concurrently for later checkpoints. Join before saving speculative state. The Q8_0 upload path reuses up to 1088 KiB of host scratch per reader.
* `sm75-muse-draft = 1` sets `GGML_SM75_MUSE_DRAFT=1`. Share the Q8_1 conversion across adjacent Q8_0 draft K/V projections with a common 6656 by 256 input and 1024 output channels. Leave smaller tails on the regular path.
* `sm75-muse-solo = 1` sets `GGML_SM75_MUSE_SOLO=1`. With `LLAMA_DF7_GPU_TOP_K=1` a two-slot worker can request compact logits for one complete, ordered DF15 verification. A mixed batch, replay or unsupported sampler keeps the ordinary path. The draft limit stays fixed.

Run the preceding checkpoint test with `GGML_SM75_MUSE_KV=1` as well. Run the top-k test above. Compare a warm uncached request and a long one with fixed seed and template date, then test cached prefix reuse, logprobs, penalties and simultaneous requests on distinct slots. Verify identical acceptance and response digests on equivalent inputs. Use `LLAMA_MUSE_TIMING=1` for diagnostic checkpoint times and single-request DF15 counters. Only total_us measures elapsed checkpoint time. Host intervals can include queued GPU work. Use a short Nsight Systems capture to check the number of Q8_1 conversions and D2H payloads.

## Two Muse DF15 slots on SM75

Keep np=2 and draft ubatch=256. Auto can enable pair. Walk requires explicit activation.

* `sm75-muse-pair = 1` sets `GGML_SM75_MUSE_PAIR=1`. With LLAMA_DF7_GPU_TOP_K=1 and two complete verification blocks the backend can return shard candidates for 32 ordered rows. Both independent samplers must allow the same width. An unsupported sampler, retry, partial block, mixed prompt, tie or suppressed candidate keeps full logits for both slots. Use `sm75-muse-solo` separately for a single active request.
* `sm75-muse-walk = 1` sets `GGML_SM75_MUSE_WALK=1`. With greedy drafting and p_min=0 the CUDA backend walks each 16-position lattice, returning 15 token IDs per sequence. Target sampling stays on the CPU. Other draft modes, reordered rows and split batches use the full lattice.

Run the guards on CPU. Run CUDA tests on three idle devices after building the fork.

```bash
b="$PWD/build-sm75/bin"
c++ -std=c++17 -O2 sm75/test-df15-pair.cpp -o "$b/test-df15-pair"
"$b/test-df15-pair"
for t in test-df7-topk test-df15-walk; do
    c++ -std=c++17 -O2 -Iggml/include sm75/$t.cpp -L"$b" -Wl,-rpath,"$b" -lggml -lggml-base -o "$b/$t"
    "$b/$t"
done
```

On an isolated worker, compare identical prompts, seeds and template dates with both flags off and on. Use distinct slots. Check per-request hashes, proposal and acceptance counts, then mix logprobs and ordinary sampling, reverse order, and reuse slot 1 alone. LLAMA_MUSE_TIMING=1 reports paired verification intervals and logical logits bytes. Require evidence of real overlap and compact rows before inferring any speedup. Timing runs with different batch schedules cannot establish numerical equivalence.

For a short diagnostic run only, set `LLAMA_MUSE_AUDIT=1` in the isolated worker environment. This copies both representations from the same forward pass and checks the GPU walk against the original CPU lattice, and each compact pair against the full logits. Require both `DF15 audit walk blocks=2 PASS` and `DF15 audit pair rows=32 PASS` and no FAIL. A mismatch keeps the original host result. Unset the variable before measuring speed.

## Interleave Muse decode and prefill

The preset-only option `sm75-muse-sched = 1` sets `GGML_SM75_MUSE_SCHED=1` for one model worker. Use only with the two-slot split-KV Muse DF15 profile, continuous batching, batch 2048, target ubatch 768 and draft ubatch 256. The scheduler requires two independent text completions. It leaves prompt-only, decode-only, replay, shared prompts, media and LoRA on the existing path.

Keep the decode rows first and admit prompt rows on every mixed step. The prompt budget is 640 rows below 32K tokens, 512 below 64K, 384 below 128K and 256 beyond that, using the larger of the two current token counts. Cap the base budget at 512 in the final 772 prompt rows. When slot 0 decodes, add up to 16 matching rows for the first equal split. Preserve checkpoint offsets 772 and 4 and user boundaries. No turns are reserved for decode alone. These limits are experimental and do not guarantee a wall-clock bound.

```bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror sm75/test-df15-schedule.cpp -o build-sm75/bin/test-df15-schedule
build-sm75/bin/test-df15-schedule
```

The independent preset `sm75-muse-640 = 1` sets `GGML_SM75_MUSE_640=1` for the worker. It extends the existing Q8 input sharing, output projection, mirrored upload and post-NCCL normalization paths to 640 rows. Each path still requires its own flag and constraints. The option applies to any eligible 640-row input in this worker, including prompt tails. It does not change batch boundaries. The projection uses the same full-batch K partition as the regular MMQ path.

Repeat the Q8 and normalization tests above with GGML_SM75_MUSE_640=0 and 1 while leaving all four paths enabled. Compare Q8 output bytes and require both normalization runs to pass, including the 639 and 641 fallbacks. With LLAMA_MUSE_TIMING=1 check for one-time "Muse 640 dispatch" lines for each path. Compare the scheduler with the extension off and on at identical admission steps before comparing with the unscheduled worker.

On an isolated worker, compare the same pair with scheduling off and on. Enable LLAMA_MUSE_TIMING=1 for the diagnostic run. Check DF15 sched lines for prompt rows, generated counts, decode rows and prompt limits. Measure first-slot inter-token gaps during overlap, second-slot first-token latency, both decode rates, total elapsed time, acceptance and free VRAM. Check cache hits, cancellation, slot reuse, reversed order, mixed logprobs and checkpoints. Verify tokens and acceptance at identical batch boundaries. If boundaries change, compare against a replay with those same boundaries before attributing any output difference to scheduling. Do not enable by default without a real two-client run.
