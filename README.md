# llama.cpp for NVIDIA CMP 50HX

This fork targets Turing SM75 cards running Qwen4-35B-A3B and other GGUF models. It is based on [ggml-org/llama.cpp at 3eb48dc7e](https://github.com/ggml-org/llama.cpp/commit/3eb48dc7ea7bfedc76724ce88c37ac02825f268d).

- CUDA changes include signed DP4A for Q6_K, Q8_0 half conversion, IQ kernels, and small-batch matrix and gate/up dispatch tuned for SM75.
- The CPU path includes AVX1 repacking for older Xeons. The fork also carries changes to memory management, recurrent state handling and speculative decoding.
- The Linux build targets CUDA compute capability 7.5 with NCCL, OpenMP and RPC. Shared libraries are resolved relative to the executable.

Build on the deployment host with CUDA, NCCL, CMake and Ninja installed. Set `CUDA_HOME` if the CUDA toolkit is outside the default path. The build script does not install files or manage a service.

```bash
JOBS=8 ./sm75/build-qwen4.sh
python3 sm75/test-q6-signed.py
./build-sm75/bin/llama-server --version
```

## Benchmarks on three CMP 50HX GPUs

Muse Glimmer 1.5 30B had the largest prefill gain, from 624 to 998 tokens/s (+59.8%). Its end-to-end request time fell from 18.27 to 13.20 seconds. Qwen4 35B A3B Q6 with DFlash had the highest generation rate at 125.64 tokens/s.

### Profile results

Each cell shows [upstream b13689](https://github.com/ggml-org/llama.cpp/commit/3eb48dc7ea7bfedc76724ce88c37ac02825f268d) followed by [this fork b13705](https://github.com/REXDEVRU/llama.cpp-cmp50hx/commit/f1017aace36f871a2c39297c20ec1b7e63ac3651). Rates are in tokens/s. Percent changes use unrounded rates. Context is the configured capacity across all slots. The draft column gives the maximum proposal length.

| Model | Context | Draft | Prefill | Change | Generation | Change | Same tokens |
| --- | ---: | --- | ---: | ---: | ---: | ---: | :---: |
| Qwen3.8 27B Q6_K_XL | 262,144 | Off | 858.00 -> 743.18 | -13.38% | 38.22 -> 37.86 | -0.94% | No |
| Qwen3.8 27B Q6_K_XL | 524,288 | MTP 4 | 550.35 -> 656.78 | +19.34% | 53.76 -> 64.13 | +19.28% | No |
| Qwen3.8 27B Q8_K_XL | 262,144 | MTP 4 | 706.25 -> 691.14 | -2.14% | 53.61 -> 54.11 | +0.95% | Yes |
| Qwen3.8 27B Q8_K_XL | 480,000 | MTP 4 | 619.46 -> 603.22 | -2.62% | 44.42 -> 44.25 | -0.37% | Yes |
| Qwen4 35B A3B Q4_K_XL | 524,288 | MTP 2 | 1517.25 -> 1626.85 | +7.22% | 99.75 -> 103.05 | +3.30% | Yes |
| Qwen4 35B A3B Q6_K_XL | 262,144 | MTP 2 | 1632.81 -> 1564.88 | -4.16% | 99.62 -> 99.21 | -0.41% | Yes |
| Qwen4 35B A3B Q6_K_XL | 490,000 | MTP 2 | 1566.94 -> 1570.20 | +0.21% | 98.63 -> 100.12 | +1.51% | Yes |
| Qwen4 35B A3B Q6_K_XL | 768,000 | DFlash 7 | 1587.52 -> 1757.14 | +10.68% | 120.21 -> 125.64 | +4.52% | Yes |
| Qwen4 35B A3B Q8_K_XL | 262,144 | MTP 2 | 1056.72 -> 1049.45 | -0.69% | 82.64 -> 85.29 | +3.20% | Yes |
| Qwen4 35B A3B Q8_K_XL | 262,144 | DFlash 7 | 1175.59 -> 1295.29 | +10.18% | 89.52 -> 89.45 | -0.08% | Yes |
| Muse Glimmer 1.5 30B Q8_0 | 1,048,576 | DFlash2 15 | 624.32 -> 997.68 | +59.80% | 51.65 -> 53.11 | +2.82% | Yes |

**Output agreement.** Nine profiles produced identical token IDs and text. Both Qwen3.8 Q6_K_XL profiles diverged. Different output sequences can change generation speed and draft acceptance, so the Q6 MTP result does not isolate a kernel speedup.

**Method.** Each build processed one uncached 8,192-token prompt and generated 256 tokens per profile with greedy decoding and one active client. Muse had two 524,288-token slots. All other profiles used one slot. Both builds used the same weights, input IDs, tensor split, Q8_0 KV cache and draft settings within each pair. The fork used its profile-specific optimizations, including packed gate/up weights for Muse.

Both Release builds used CUDA 13.3, SM75, NCCL and Flash Attention on three 20 GiB cards at PCIe Gen3 x16. The idle governor stayed enabled. Each run required a 400 ms SM clock plateau on all cards and P0 with 7,000 MHz memory under load. Loading and warmup were excluded. Build order alternated by profile. Each rate is a single observation, so small differences may reflect run-to-run variation.

[Download the full measurements (CSV)](sm75/benchmarks/b13705.csv) for batch sizes, tensor splits, per-slot context, time to first token, request duration and draft acceptance. The CSV uses `stock` for upstream, `fork` for b13705, `pp` for prefill and `tg` for generation.

## DFlash2 experiments

For one-slot DFlash2 with a seven-token draft, the server logs host phase times, logical transfer sizes and the number of completed rounds per verified prefix. Sampler state is cloned only when rollback can use it. The optional switches below are process-wide.

| Environment variable | Effect |
| --- | --- |
| `LLAMA_DF7_VERIFY=auto` | Keep the eight-position draft graph and try verification prefixes of 5, 4 and 7. The controller measures 24 complete rounds per candidate before choosing by tokens per second. Fixed values `4`, `5` and `7` are also available. |
| `LLAMA_DF7_LOCAL=1` | Let a single-device draft read a complete local replica of Qwen4 attention features with tensor parallelism. Unsupported layouts fall back to host copies. |
| `LLAMA_DF7_CONV=1` | Fuse the two causal taps for F32 DFlash2 convolution with width 2048 and groups of 16. |
| `GGML_SM75_Q6_MOE_TILE=1` | Use a four-warp Q6_K expert tile for 5 to 8 rows of input on SM75. Supports F32 output and optional plain SwiGLU. Other paths retain the generic kernel. |
| `GGML_SM75_Q6_PROJECT=1` | Specialize Q6_K gate/up and down for the 256-wide expert shard. Down uses two independent 16-lane reductions per warp. |
| `GGML_SM75_Q6_PAIR=1` | Pair repeated Q6_K expert assignments across ranks. With `GGML_SM75_Q6_PROJECT=1`, pair only gate/up and use fixed down. |
| `GGML_SM75_Q8_PAIR=1` | Pair Q8_0 assignments on 128- and 256-wide expert shards with signed byte dot products. |
| `LLAMA_DF7_GPU_TOP_K=1` | Select candidates on each CUDA vocabulary shard during DF7 verification. Merge candidates on the host and keep the original sampling chain and RNG. |
| `GGML_SM75_Q6_MOE_MMVQ_MAX=4` | Test grouped MMQ above four rows for Q6_K experts on Turing. Values 4 through 8 are supported. The default is 8. This affects other models in the process and can change numerical results. |

The default verifier uses the configured draft limit. Local replica reads and fused convolutions are opt-in. The existing `--spec-draft-sampling probabilistic` option applies only to requests with positive temperature. See [SM75 checks](sm75/README.md) for validation commands.

The upstream README follows. Its release links and CI badges refer to ggml-org.

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License
