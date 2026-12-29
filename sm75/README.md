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

## Muse Q8_0 prefill on SM75

Two opt-in worker presets target the 56-SM CMP 50HX tensor split with local FFN widths 6912/6144/6912 and prefill batches of 768 and 512. Each defaults to off.

* `sm75-muse-q8 = 1` sets `GGML_SM75_MUSE_Q8=1`. Four consecutive Q8_0 projections of the same 6656-wide F32 input (two 2048 and two 128 outputs) share a single Q8_1 conversion. Each MMQ still owns its output and original Stream-K partition. Noncontiguous tensors, other shapes, concurrent streams and disabled fusion take the regular path.
* `sm75-muse-proj = 1` sets `GGML_SM75_MUSE_PROJ=1`. The output and down projections use 128 by 128 whole tiles for K of 2048, 6144 or 6912 and M of 6656. The original launch also assigns one block per tile at 312 or 208 tiles on 56 SMs. The kernel uses the existing int8 MMA loop and scale order. Decode and tail batches use the original dispatch.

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
`sm75-muse-overlap = 1` sets `GGML_SM75_MUSE_OVERLAP=1`. Default off.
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
`sm75-muse-ffn-overlap = 1` (`GGML_SM75_MUSE_FFN_OVERLAP=1`, default off).
After the first 128 attention rows are reduced, start attention post-norm,
FFN pre-norm and fused Q8_0 gate/up/SwiGLU for those rows on the compute
stream. The rest of attention is reduced concurrently. Only the exact
nine-node suffix with two 6912-wide and one 6144-wide FFN shards qualifies.
Keep down and its three-input BF16 AllReduce full-sized. A miss before
submission falls back to attention-only overlap or the normal graph.
Each device uses 3.375 MiB of temporary head storage from the stream pool.
The older standalone FFN specialization flag is not required.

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

The following two presets are independent and disabled by default. Scope them to the Muse worker. Leave NCCL reduction precision, rank order, placement and the existing Q8 presets unchanged.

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

Only enable these opt-in presets on a tested Muse worker.

* `sm75-muse-kv = 1` sets `GGML_SM75_MUSE_KV=1`. After both schedulers drain, export the two distinct caches concurrently for later checkpoints. Join before saving speculative state. The Q8_0 upload path reuses up to 1088 KiB of host scratch per reader.
* `sm75-muse-draft = 1` sets `GGML_SM75_MUSE_DRAFT=1`. Share the Q8_1 conversion across adjacent Q8_0 draft K/V projections with a common 6656 by 256 input and 1024 output channels. Leave smaller tails on the regular path.
* `sm75-muse-solo = 1` sets `GGML_SM75_MUSE_SOLO=1`. With `LLAMA_DF7_GPU_TOP_K=1` a two-slot worker can request compact logits for one complete, ordered DF15 verification. A mixed batch, replay or unsupported sampler keeps the ordinary path. The draft limit stays fixed.

Run the preceding checkpoint test with `GGML_SM75_MUSE_KV=1` as well. Run the top-k test above. Compare a warm uncached request and a long one with fixed seed and template date, then test cached prefix reuse, logprobs, penalties and simultaneous requests on distinct slots. Verify identical acceptance and response digests on equivalent inputs. Use `LLAMA_MUSE_TIMING=1` for diagnostic checkpoint times and single-request DF15 counters. Only total_us measures elapsed checkpoint time. Host intervals can include queued GPU work. Use a short Nsight Systems capture to check the number of Q8_1 conversions and D2H payloads.

## Two Muse DF15 slots on SM75

Keep np=2 and draft ubatch=256. Both options are off by default.

* `sm75-muse-pair = 1` sets `GGML_SM75_MUSE_PAIR=1`. With LLAMA_DF7_GPU_TOP_K=1 and two complete verification blocks the backend can return shard candidates for 32 ordered rows. Both independent samplers must allow the same width. An unsupported sampler, retry, partial block, tie or suppressed candidate keeps full logits for both slots. A mixed prompt is handled separately by the opt-in mixed path. Use `sm75-muse-solo` separately for a single active request.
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

The preset-only option `sm75-muse-sched = 1` sets `GGML_SM75_MUSE_SCHED=1` for one model worker. It is off by default. Use only with the two-slot split-KV Muse DF15 profile, continuous batching, batch 2048, target ubatch 768 and draft ubatch 256. The scheduler requires two independent text completions. It leaves prompt-only, decode-only, replay, shared prompts, media and LoRA on the existing path.

Keep the decode rows first and admit prompt rows on every mixed step. The prompt budget is 640 rows below 32K tokens, 512 below 64K, 384 below 128K and 256 beyond that, using the larger of the two current token counts. Cap the base budget at 512 in the final 772 prompt rows. When slot 0 decodes, add up to 16 matching rows for the first equal split. Preserve checkpoint offsets 772 and 4 and user boundaries. The default scheduler reserves no turns for decode alone. These limits are experimental and do not guarantee a wall-clock bound.

```bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror sm75/test-df15-schedule.cpp -o build-sm75/bin/test-df15-schedule
build-sm75/bin/test-df15-schedule
```

Optional sm75-muse-catchup = 1 sets GGML_SM75_MUSE_CATCHUP=1 for the worker. Requires sm75-muse-sched. After at least four full slices totaling at least 1920 prompt rows excluding the first equal splits, allow a single decode-only turn if the first request produced fewer than four tokens per mixed step on average. Consume the window even if the request was fast. Keep the original scheduler for partial verification, prompt progress reports and the final 1428 prompt rows. No changes to sampling or KV rollback.

For an isolated worker only, GGML_SM75_MUSE_CATCHUP_PAD=1 enables an experimental NCCL size match on the extra turn. Requires slot 0 decoding, catchup and the 52-layer Muse target. Keep the final layer at 16 output rows. Pad the intermediate attention and FFN reductions to match a 16+16 equal split. The added zero rows live only in temporary BF16 collective buffers. With LLAMA_MUSE_TIMING=1 check 102 padded calls per full turn. Check hashes again at the four-row prompt tail, where the normal graph uses different shapes.

Compare two pairs with only this preset changed. With LLAMA_MUSE_TIMING=1 check DF15 catchup between DF15 sched lines, total prompt rows, first-stream output during the second prefill, SSE gaps, both finish times, checkpoint positions, acceptance and first differing prefix. A new decode shape can change the output. Do not infer bit equality from matching prompt boundaries.

The independent preset `sm75-muse-640 = 1` sets `GGML_SM75_MUSE_640=1` for the worker. It extends the existing Q8 input sharing, output projection, mirrored upload and post-NCCL normalization paths to 640 rows. Each path still requires its own flag and constraints. The option applies to any eligible 640-row input in this worker, including prompt tails. It does not change batch boundaries. The projection uses 260 whole tiles on 56 SMs (260/280 occupancy by wave), preserving the original unsplit K order.

Repeat the Q8 and normalization tests above with GGML_SM75_MUSE_640=0 and 1 while leaving all four paths enabled. Compare Q8 output bytes and require both normalization runs to pass, including the 639 and 641 fallbacks. With LLAMA_MUSE_TIMING=1 check for one-time "Muse 640 dispatch" lines for each path. Compare the scheduler with the extension off and on at identical admission steps before comparing with the unscheduled worker.

On an isolated worker, compare the same pair with scheduling off and on. Enable LLAMA_MUSE_TIMING=1 for the diagnostic run. Check DF15 sched lines for prompt rows, generated counts, decode rows and prompt limits. Measure first-slot inter-token gaps during overlap, second-slot first-token latency, both decode rates, total elapsed time, acceptance and free VRAM. Check cache hits, cancellation, slot reuse, reversed order, mixed logprobs and checkpoints. Verify tokens and acceptance at identical batch boundaries. If boundaries change, compare against a replay with those same boundaries before attributing any output difference to scheduling. Do not enable by default without a real two-client run.

## Muse FFN and mixed-step pacing

Both worker presets default to off. They can be tested independently.

* `sm75-muse-ffn = 1` sets `GGML_SM75_MUSE_FFN=1`. Specialize an already fused dense Q8_0 SwiGLU with K=6656, M=6144 or 6912 and N=512 or 768. N=640 also requires `sm75-muse-640 = 1`. Keep the original MMQ fusion decision, quantizer, K traversal and activation. Require SM75 with 56 SMs and a native SM75 build. Each CTA writes 64 by 128 outputs.
* `sm75-muse-pace = 1` sets `GGML_SM75_MUSE_PACE=1`. Within the two-slot scheduler only, reduce a 640-row prompt slice to 512 after a full DF15 step returned one or two tokens. Apply only on another full 16-row verification block and only if the normal slice would stop short of the 772-row checkpoint. Recompute the hint on each verification. A replay, normal single-token sampling or a slot reset clears it. This changes batch shapes and can change floating-point results.

Run test-df15-schedule as above. With idle GPUs and b set to the absolute staged bin directory, check FFN output bytes in two processes.

```bash
set -eo pipefail
c++ -O2 -std=c++17 -Iggml/include sm75/test-muse-ffn.cpp -L"$b" -lggml -lggml-base -Wl,-rpath,"$b" -o ./test-muse-ffn
for flag in 0 1; do
    GGML_SM75_MUSE_640=1 GGML_SM75_MUSE_FFN="$flag" LLAMA_MUSE_TIMING=1 ./test-muse-ffn 2>"ffn-$flag.log" | sha256sum > "ffn-$flag.sha"
done
cmp ffn-0.sha ffn-1.sha
grep 'Muse FFN rows=' ffn-1.log
```

Check six dispatch shapes only with the flag enabled, no dispatch on 639, 641 or 32 columns. On the isolated two-slot worker, compare the installed scheduler with FFN off and on at identical admission steps. Require equal response digests, acceptance and sampler traces for this comparison. Then compare pacing with the faster correct kernel selection. Report first-slot tokens between prompt admission and completion per second of overlap, longest SSE gap, second-slot prompt throughput, first text latency and pair duration. Separate differences due to changed scheduling from those under identical shapes.

## Muse long-context prefill and cache diagnostics

The default-off worker preset `sm75-muse-small = 1` sets `GGML_SM75_MUSE_SMALL=1`.
It extends the separately enabled Q8 grouping, projection, TP3 upload and post-NCCL norm to
256 and 384 rows. It does not change scheduling or the experimental fused FFN. The projection
uses full tiles (104/112 and 156/168 by wave on 56 SMs). For this draft the output
projection input widths differ from the target and the draft has no TP3 collectives.

Run the Q8 and norm tests above in fresh processes, with the four paths and 640 enabled,
toggling only SMALL. Require identical Q8 bytes and successful TP3 comparisons for 256/384
and adjacent fallbacks. Set `LLAMA_MUSE_STATS=1` for a diagnostic run on a private worker.
It records LCP on selection and after cache handling, effective reuse, sampler blockers,
physical target ubatch sizes and compact logits decisions. The cache load result also
includes successful no-ops. The first sampler blocker does not enumerate every restriction.
Counts for other slots describe prefix similarity only. No sampler constraint is relaxed.

Compare identical admission points and cache sizes with a warm prefix above 131072 tokens.
Check both response hashes, acceptance, prefill, mixed decode, maximum streaming silence and
wall time. Exclude runs with different batch sequences from fixed-order comparisons.

## Muse DF15 grammar retry

Keep the worker-only preset `sm75-muse-grammar` off until the CUDA checks pass.
Setting it to 1 enables `GGML_SM75_MUSE_GRAMMAR=1` for eligible Muse verification
with GPU top-k enabled. The ordinary first choice still consumes RNG. If the
grammar rejects it, the sampler reads one full output row, applies the grammar
to the full vocabulary, and runs its existing second draw. A grammar-first call
uses the full row immediately. The fallback reads the synchronized graph output
only during sampling of that decode. No persistent GPU scratch is allocated.

The single- and two-slot routes require complete supported batches. Keep full
logits on unsupported layouts, shared compute, ties, suppression in the prefix,
lazy grammar, llguidance, logprobs, penalties, forced reasoning, replay or
unsupported sampler chains. `LLAMA_MUSE_STATS=1` reports each newly fetched row.
The pair verify counter precedes sampling, so include the later grammar restore
bytes separately in pair totals. The normal solo decode I/O counter includes
row reads. Disable the preset or omit it to keep the original policy.

CPU tests on Linux use the real Muse template and vocabulary with synthetic
scores. Context accessors in the sampler test are interposed by its executable.
The row test runs the actual accessor with a fixture and three CPU shards.
Set b to the absolute staged bin directory and MUSE_GGUF to the target GGUF.

```bash
export CUDA_VISIBLE_DEVICES=""
c++ -std=c++17 -O1 -rdynamic -Icommon -Iinclude -Isrc -Iggml/include -Ivendor \
    sm75/test-df15-grammar.cpp -L"$b" -Wl,-rpath,"$b" -lllama-common -lllama -lggml-base -o /tmp/test-df15-grammar
/tmp/test-df15-grammar "$MUSE_GGUF"
python3 -B sm75/test-df15-rows.py "$b"
```

With idle GPUs and CUDA visible in a fresh shell, run test-df7-topk and compare
one and two active Muse slots against the flag-off baseline with identical
admission, fixed template date, seeds and tool/schema requests. Require an
observed compact result and an actual rejection, matching response hashes,
accepted/drafted counts and subsequent samples. Check slot recycling, KV
rollback, graph replay, transfer bytes including retries, prefill and generation.
Do not infer a throughput gain from the CPU tests.

## Muse mixed verification and prefill

Leave the worker-only preset `sm75-muse-mixed = 1` off until validated on the deployment.
It sets GGML_SM75_MUSE_MIXED=1. Use with the existing Muse DF15 scheduler, GPU top-k,
two independent text slots and split KV. Grammar also requires sm75-muse-grammar.
A complete 16-output verification prefix may precede an unfinished prompt with
no outputs. Either slot can generate. Keep raw logits on final prompt output,
replay, unsupported sampling, reordered outputs, a split verification prefix
or any unsupported placement. No change to scheduling or RNG.

For grammar retry, three reusable native buffers preserve the first graph's
F32 output before a prompt-only graph can recycle it. The total payload is
16 x 202048 x 4 bytes across the devices, allocated on first use. Same-device
copies share the top-k synchronization. Synchronous plain sampling skips this snapshot.

From the tree root, set b to an absolute staged bin directory.

~~~sh
c++ -std=c++17 -O1 -fsanitize=undefined -fno-sanitize-recover=all sm75/test-df15-pair.cpp -o /tmp/test-df15-pair
/tmp/test-df15-pair
CUDA_VISIBLE_DEVICES="" python3 -B sm75/test-df15-rows.py "$b"
~~~

With all three GPUs available, run python3 -B sm75/test-df15-rows.py "$b" --cuda.
On an isolated worker, use LLAMA_MUSE_AUDIT=1 and verbosity 4 for a short
comparison of the compact prefix and saved rows against raw logits. Require
DF15 audit mixed rows=16 PASS and exercise rejection after a prompt-only graph.
Disable audit for measurements. Set LLAMA_MUSE_TIMING=1 in both runs. DF15 mixed
reports the requested and actual k (zero for fallback), total input rows,
host verify time including the prompt tail and bytes before sampling.
Add DF15 retry bytes for on-demand row reads. Compare both long responses,
acceptance, admission, schedule, inter-chunk silence, free memory and prefill.
Repeat functional checks with slots reversed, cancellation, reuse and KV rollback.
Omit the mixed preset to disable independently of solo, pair and grammar.

## Deferred top-k for Muse mixed batches

The worker-only preset sm75-muse-async = 1 sets GGML_SM75_MUSE_ASYNC=1.
It defaults to off and requires the mixed path above plus a prompt-only
ubatch after the 16 outputs. Keep it off in production until measured.

Three reusable physical CUDA events follow the compact D2H copies to pinned
memory (8064 bytes at k=20). Always snapshot the logits, even without grammar.
Submit the remaining prompt graph before waiting for those events. The CPU
merge is identical to synchronous top-k. Ties or suppressed tokens recover
the full matrix from the snapshot. Grammar can still request individual rows.
Missing capabilities retain the synchronous path. A failed tail drains its
pending events. The normal target synchronization before sampling still applies.

Use the same rows test above. The CPU fixture simulates deferred publication.
The --cuda variant requires real TP3, tests rejection of premature reads,
queues an overwrite, and exercises event reuse after an aborted job.
In an isolated short audit require DF15 audit async rows=16 compact=1 PASS,
no FAIL and a successful grammar retry. Disable audit for timing.
Compare the same two long prompts with mixed off, synchronous mixed and
deferred mixed. Keep both slot orders, hashes, acceptance and schedule under
review. LLAMA_MUSE_TIMING=1 appends deferred, queued_us (submission to wait),
wait_us (residual event wait) and merge_us (including any full recovery).
These are host intervals. Measure the actual D2H-to-H2D gap on a separate
CUDA trace. Check both prefill and generation before enabling this preset.
