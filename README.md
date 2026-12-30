# llama.cpp for NVIDIA CMP 50HX

This fork targets Turing SM75 cards running Qwen4-35B-A3B and other GGUF models. It is based on [ggml-org/llama.cpp at 3eb48dc7e](https://github.com/ggml-org/llama.cpp/commit/3eb48dc7ea7bfedc76724ce88c37ac02825f268d).

- CUDA changes include signed DP4A for Q6_K, Q8_0 half conversion, IQ kernels, and small-batch matrix and gate/up dispatch tuned for SM75.
- The CPU path includes AVX1 repacking for older Xeons. The fork also carries changes to memory management, recurrent state handling and speculative decoding.
- The Linux build targets CUDA compute capability 7.5 with NCCL, OpenMP and RPC. Shared libraries are resolved relative to the executable.

## Install the SM75 server on Linux

This builds a standalone `llama-server` for NVIDIA Turing GPUs (compute capability 7.5). Build on the machine that will run it. The [build script](sm75/build-qwen4.sh) enables native CPU instructions and only targets SM75. One GPU is enough for the basic example if the model and its context fit. The benchmarks used three 20 GiB CMP 50HX cards.

### 1. Prepare the host

The test host used Ubuntu 22.04 x86-64, GCC 11.4, CMake 3.22, Ninja 1.10, NVIDIA driver 610.43.03, CUDA Toolkit 13.3 and NCCL 2.31.2. Install a compatible NVIDIA driver first and confirm that `nvidia-smi` lists your cards.

```bash
sudo apt update
sudo apt install git build-essential cmake ninja-build python3 libssl-dev ca-certificates curl
```

Install the [CUDA toolkit](docs/build.md#cuda) including `nvcc`, plus the NCCL runtime and development headers for your CUDA version. With NVIDIA's Ubuntu package repository configured for CUDA 13.3, the package names are `cuda-toolkit-13-3`, `libnccl2` and `libnccl-dev`. Choose the same CUDA variant and NCCL version for both packages. Set `CUDA_HOME` below to your toolkit directory. The [CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/) and [NCCL installation guide](https://docs.nvidia.com/deeplearning/nccl/install-guide/index.html) cover repository setup.

### 2. Build and install in a versioned directory

Run these commands in Bash. The pinned commit is the source used for **b13707**. Keep this page open while following the steps because that commit predates this guide. Skip the `git switch` line to build the current default branch. A shallow clone can report a different build number, so compare the commit ID.

```bash
git clone https://github.com/REXDEVRU/llama.cpp-cmp50hx.git
cd llama.cpp-cmp50hx
git switch --detach c77f9f37fecc8bf7a4dc35735ec7ea5f34c6c62b
export CUDA_HOME=/usr/local/cuda-13.3
"$CUDA_HOME/bin/nvcc" --version
HF_UI_VERSION=b13770 JOBS=8 ./sm75/build-qwen4.sh
python3 sm75/test-q6-signed.py
ctest --test-dir build-sm75 --output-on-failure -R '^(test-alloc|test-quantize-fns)$'
```

Reduce `JOBS` if compilation runs out of RAM. Execute the script directly. Sourcing it hides CUDA devices in your shell. The build can fetch prebuilt chat UI assets from Hugging Face. The API also works without the embedded UI. `HF_UI_VERSION` selects the UI assets independently of the server version.

The script builds selected targets. For a server-only install, keep the executable and shared libraries together because the runtime search path is `$ORIGIN`. Use a fresh directory for each build. This leaves any existing service untouched.

```bash
prefix="$HOME/.local/opt/llama-cmp50hx-$(git rev-parse --short=12 HEAD)"
mkdir -p "$prefix/bin"
cp -a build-sm75/bin/{llama-server,libggml*.so*,libllama*.so*,libmtmd.so*} "$prefix/bin/"
server="$prefix/bin/llama-server"
echo "$server"
ldd "$prefix/bin/libllama-server-impl.so"
"$server" --version
"$server" --list-devices
```

Check for missing libraries in `ldd`. The fork's libraries should resolve inside `$prefix/bin` and `libnccl.so` should be present for multi-GPU inference. CMake can finish without NCCL even when requested. If it is missing, install the matching development package and rebuild. Check that the device list includes your intended GPUs.

### 3. Serve a local GGUF and check the API

Supply a text model in GGUF format. Weights are separate from this repository. For a split model use the first shard and keep all shards together. Replace the example path and choose a free port.

```bash
model="/absolute/path/to/model.gguf"
"$server" -m "$model" -ngl 99 -c 2048 -np 1 --host 127.0.0.1 --port 18080
```

From another terminal, wait for `/health` to return `{"status":"ok"}`, then send a short request. Check the server log for GPU offload. If VRAM is tight, lower `-ngl` or use a smaller quantization.

```bash
curl -fsS http://127.0.0.1:18080/health
curl -fsS http://127.0.0.1:18080/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","n_predict":8,"temperature":0}'
```

Stop the foreground server with Ctrl+C. To roll back, run the executable from the previous directory with its matching profile. See the [server documentation](tools/server/README.md) for additional options.

### Optional Qwen3.8 Q6 profile for three GPUs

The fork's per-model settings take effect through the router. For three SM75 GPUs spanning NUMA nodes 0 and 1, check the [NUMA requirements](sm75/README.md#numa-placement-of-nccl-shared-memory-on-linux-sm75-tp3). Save this example as `q6.ini` and replace the model path. It starts with a small context and one slot. The Q6 preset restores the upstream dense MMVQ cutoff of eight rows for Q4_K, Q5_K and Q6_K. Use a dedicated cache directory to keep other cached models out of the router list.

```ini
version = 1
[qwen38-q6]
model = /absolute/path/to/qwen38-q6.gguf
load-on-startup = true
dev = CUDA0,CUDA1,CUDA2
ngl = 999
sm = tensor
ts = 0.85,1.0,1.0
c = 4096
np = 1
fa = on
cache-type-k = q8_0
cache-type-v = q8_0
sm75-nccl-local = 1
nccl-shm-locality = 1
sm75-k-mmvq-8 = 1
```

```bash
LLAMA_CACHE="$HOME/.cache/llama-cmp50hx-q6" \
  "$server" --models-preset "$PWD/q6.ini" --models-max 1 --host 127.0.0.1 --port 18080
```

Keep the router on a trusted host. The example listens on loopback without authentication. Use `"model":"qwen38-q6"` in the completion request. Adjust the tensor split and context to available memory. For other topologies, omit the two NCCL locality settings. The example runs without speculative decoding. The 512K benchmark also used a compatible MTP head and four draft tokens.

## Benchmarks on three CMP 50HX GPUs

These four profiles improved prefill throughput by **at least 10%** over [upstream b13689](https://github.com/ggml-org/llama.cpp/commit/3eb48dc7ea7bfedc76724ce88c37ac02825f268d) and matched all 256 output token IDs and the decoded text. Generation gains stayed below 10% for runs with matching output.

| Model | Total context | Draft | Fork build | Upstream tok/s | Fork tok/s | Prefill gain |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B Q8_0 | 1,048,576 | DFlash2 ×15 | b13705 | 624.32 | 997.68 | +59.80% |
| Qwen3.8 27B Q6_K_XL | 524,288 | MTP ×4 | b13707 | 550.35 | 731.60 | +32.93% |
| Qwen4 35B A3B Q6_K_XL | 768,000 | DFlash ×7 | b13705 | 1,587.52 | 1,757.14 | +10.68% |
| Qwen4 35B A3B Q8_K_XL | 262,144 | DFlash ×7 | b13705 | 1,175.59 | 1,295.29 | +10.18% |

Each rate comes from one uncached 8,192-token prompt with one active client and greedy decoding. The GPUs ran at P0 with 7,000 MHz memory on PCIe Gen3 ×16. Measurements started after SM clocks stabilized. Loading and warmup were excluded. Percentages use unrounded rates.

[Full b13705 results (CSV)](sm75/benchmarks/b13705.csv) cover 11 profiles. The [b13707 Qwen3.8 Q6 results (CSV)](sm75/benchmarks/b13707.csv) supersede the two earlier Q6 runs and reuse the same upstream baseline. Both Q6 profiles used `sm75-nccl-local = 1`, `nccl-shm-locality = 1` and `sm75-k-mmvq-8 = 1`. The CSV files include generation rates, request times and draft acceptance.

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
