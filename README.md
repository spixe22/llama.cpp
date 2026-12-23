# llama.cpp (Experimental Research Fork)

> [!IMPORTANT]
> **Notice & Disclaimer:** This repository is an **unofficial, experimental research fork** of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
> The author of this fork **claims no ownership, rights, or affiliation** with the original `llama.cpp` or `ggml` projects. All rights, copyrights, and credit for the upstream codebase belong exclusively to the [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) authors and contributors under the [MIT License](LICENSE). All experimental modifications in this fork are provided "as is" under the same MIT License for research and testing purposes.

### Experimental Additions & Usage

<p align="center">
  <img src="media/fork-overview.gif" alt="spixe22/llama.cpp Experimental KV & Attention Engines Overview" width="100%" />
</p>

> For full training scripts, reproducible benchmark harnesses, and real-world HumanEval / CRUXEval-O reports, see the companion lab repository: **[spixe22/TurboLab](https://github.com/spixe22/TurboLab)**.

#### 1. Semantic Gravity Fields (SGF) — $O(1)$ Fixed-Memory Long Context

<p align="center">
  <img src="media/fork-sgf-orbital.gif" alt="SGF Fixed-Memory O(1) Context Architecture" width="100%" />
</p>

> [!WARNING]
> **SGF is experimental and unstable, and can lose data on long contexts.**
> - Tier 1 gravitational well merging averages historical keys/values into fixed centroids, which blurs exact strings, numbers, and rare tokens if Tier 2 Orbital Recall misses them or exceeds the per-turn recall budget (`--sgf-recalled`).
> - In hybrid recurrent architectures (e.g., Gated DeltaNet / Mamba layers), recurrent state layers compress history irreversibly outside SGF's control.
> - In `llama-server`, multi-slot batching and prompt-cache prefix reuse (`--cache-prompt`) can conflict with shifted SGF KV positions — use `-np 1 --no-cache-prompt`.
> - Do **not** rely on SGF for lossless or mission-critical long-context workloads.

Two-tier fixed-memory KV architecture (`arXiv:2612.17084v1`, `src/llama-sgf.{h,cpp}`, `tools/sgf-eval`, `tests/test-sgf.cpp`) combining Tier 1 mass-weighted pre-RoPE gist wells (`+beta*ln(M)` bias) with Tier 2 disk-paged Orbital Memory and KV rehydration.

**Run `llama-server` with SGF:**
```bash
./build/bin/llama-server \
  -m models/model.gguf \
  --sgf \
  -c 4194304 \
  -np 1 \
  --no-cache-prompt \
  -ngl 99 \
  --host 127.0.0.1 --port 8080
```

**Key SGF flags:** `--sgf` / `--no-sgf`, `--sgf-orbital` / `--no-sgf-orbital`, `--sgf-anchor N` (default `128`), `--sgf-wells N` (default `384`), `--sgf-recalled N` (default `128`), `--sgf-bridge N` (default `64`), `--sgf-window N` (default `512`), `--sgf-mass-bias F` (default `1.0`), `--sgf-orbital-ram N` (MiB before disk paging), `--sgf-orbital-path PATH`.

**Run SGF benchmark & unit tests:**
```bash
./build/bin/test-sgf
./build/bin/llama-sgf-eval \
  -m models/Qwen4-35B-A3B-UD-IQ3_XXS.gguf \
  --lengths 256000 \
  --anchor 32 --wells 128 --recalled 96 --bridge 64 --window 256 \
  -ctk q4_0 -ctv q4_0 -ngl 99 --modes sgf
```

**Example `llama-sgf-eval` output (Apple Silicon Metal, 768 physical KV cells):**
```text
  [sgf_full | L~248801 | deep_passkey      ] PASS | expected='739184' | got='739184.  System Log Archive. Answer factual quer'
  [sgf_full | L~248801 | state_update_2hop ] PASS | expected='948215' | got='948215 Explanation: active_dispatch_key is an al'
  [sgf_full | L~249012 | multiturn_recall  ] PASS | expected='582907' | got='582907. User: Which batch number was logged imme'
=== Semantic Gravity Fields (SGF) Evaluation Summary ===
| Mode               | Tokens | Phys KV Cells | Compression | KV Mem (MiB) | Accuracy     | Prefill (tok/s) |  Merges | Orbital Recs | Rehydrated |
| :---               |  ---:  |          ---: |        ---: |         ---: |         ---: |            ---: |    ---: |         ---: |       ---: |
| sgf_full           | 249012 |           768 |     324.23x |        69.97 | 100.0% (3/3) |           429.8 | 7051280 |         8426 |        487 |
```

---

#### 2. Distilled / Dynamic Latent Sparse Attention (D-LSA)

<p align="center">
  <img src="media/fork-dlsa-128k.gif" alt="D-LSA Sparse Attention at 128k Context" width="100%" />
</p>

Sidecar-projected Ward-clustered sparse token selection (`src/llama-lsa.{h,cpp}`, [docs/lsa.md](docs/lsa.md), `tools/lsa-eval`, `tests/test-lsa.cpp`) with direct `kv_rows` (`src[5]`) FlashAttention indexing for CUDA and Metal, block-diagonal inverse FWHT for Hadamard-rotated KV caches, and integration for `gemma4`, `granite`, `qwen35`, and `qwen35moe`.

**Run `llama-cli` / `llama-server` with a D-LSA sidecar:**
```bash
./build/bin/llama-server \
  -m models/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --lsa-projections models/qwen_lsa.gguf \
  --lsa-top-k 2048 \
  -c 131072 -fa on -fit on -ctk q4_0 -ctv q4_0 \
  --cache-prompt -np 1
```

**Run D-LSA unit tests & teacher-forced decode evaluation (`llama-lsa-eval`):**
```bash
./build/bin/test-lsa

# 1. Save dense reference logits
./build/bin/llama-lsa-eval -m models/model.gguf --text corpus.txt \
  --n-ctx 4096 --n-nat 32 --copy-src 200 --copy-len 48 --save-ref ref.bin

# 2. Evaluate D-LSA sidecar against the dense reference
./build/bin/llama-lsa-eval -m models/model.gguf --text corpus.txt \
  --sidecar models/qwen_lsa.gguf --lsa-top-k 512 \
  --n-ctx 4096 --n-nat 32 --copy-src 200 --copy-len 48 --ref ref.bin
```

**Example `test-lsa` output:**
```text
PASS: Algorithm 1 Ward clustering produced exactly 128 buckets for 1024 tokens
PASS: All 128 centroids verified unit-norm ||c_b||_2 == 1.0
Selected 1601 sparse tokens in 62.75 microseconds
PASS: Block-diagonal Hadamard FWHT (k_rot_dim=64) exact inversion verified (max_diff=1.49e-07)
PASS: Query-Aware D-LSA retrieved far needle pos=100 (found_query=1, found_null=0)
ALL LSA UNIT TESTS PASSED SUCCESSFULLY!
```

---

#### 3. Adaptive Layer Looping & Recurrence Audit

Configurable per-layer recurrent compute profiles for Granite (`src/models/granite.cpp`, `LLAMA_ADAPTIVE_CONFIG`, `LLAMA_LOOP_LAYERS`) and a layerwise recurrence stability audit tool (`tools/recurrence-audit`). See [docs/lsa.md](docs/lsa.md) for all environment variables.

```bash
# Audit per-layer recurrence stability (outputs JSON with NLL, PPL, KL, Top-1, verdict)
./build/bin/llama-recurrence-audit \
  -m models/model.gguf --text corpus.txt \
  --n-prefill 1024 --n-decode 64 --layer-start 0 --layer-end 39 \
  --loops 1 --alpha 0.15 --out layerwise_audit.json

# Run with manual per-layer loop recipe (layer:count:alpha)
LLAMA_LOOP_LAYERS="16:2:0.10,32:1:0.15" ./build/bin/llama-cli -m models/granite.gguf -p "..."
```

---

#### 4. Hardware Build Preset

`CMakePresets.json` includes `x64-linux-rtx5080-zen5-release` targeting NVIDIA RTX 5080 (`sm_120a`, `GGML_CUDA_FA_ALL_QUANTS`, `GGML_CUDA_GRAPHS`) and Ryzen Zen 5 (`-march=znver5`, AVX-512, OpenMP):

```bash
cmake --preset x64-linux-rtx5080-zen5-release
cmake --build build-x64-linux-rtx5080-zen5-release \
  --target llama-server llama-cli llama-sgf-eval llama-lsa-eval test-sgf test-lsa -j
```

---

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
