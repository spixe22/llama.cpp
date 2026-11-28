# Distilled Latent Sparse Attention (D-LSA) & Stabilized Adaptive Compute

This document describes the **Distilled Latent Sparse Attention (D-LSA)** and **Stabilized Adaptive Compute** extensions implemented in this fork of `llama.cpp`, supporting both **Apple Metal** and **NVIDIA CUDA** backends.

---

## 1. Overview of Fused D-LSA

Standard autoregressive decoding scales linearly $O(N_{\text{ctx}})$ in memory bandwidth per generated token because every query head must read the entire historical KV-cache. **Distilled Latent Sparse Attention (D-LSA)** reduces KV-cache memory bandwidth during long-context autoregressive decoding (`n_tokens == 1`) from $O(N_{\text{ctx}})$ to $O(N_{\text{sink}} + K + N_{\text{window}})$ without modifying base model weights:

1. **Latent Projection Sidecar (`--lsa-projections`)**:
   Trained low-rank projections $W_q, W_k \in \mathbb{R}^{d_{\text{idx}} \times d_{\text{in}}}$ ($d_{\text{idx}} = 64$) map per-layer KV-cache keys (using the highest-frequency / lowest-wavelength RoPE tail dimensions across KV heads) into a 64-dimensional unit-hypersphere index space.
2. **Ward Hierarchical Clustering (`llama_lsa_bucket_cache`)**:
   Every block of $N_{\text{cluster}} = 512$ historical keys is pooled (`pool_size = 4`) and clustered via Ward's minimum-variance hierarchical agglomerative clustering into 64 unit-norm centroids ($\bar{N}_b = 8, N_{b,\max} = 16$).
   - On **Apple Metal / CPU** (Unified Memory), committed KV-cache keys are read zero-copy directly from `k->data`.
   - On **NVIDIA CUDA** (discrete VRAM), `sync_keys_from_kv_tensor` incrementally transfers only newly committed key rows `[start_tok .. n_kv)` via `ggml_backend_tensor_get`.
3. **Sub-Millisecond Bucket Selection**:
   At decode step $t \ge N_{\text{window}}$, `select_indices` always retains:
   - Initial **attention sinks** ($0 \dots N_{\text{sink}} - 1$, default `4`),
   - Top-$P$ highest-scoring historical buckets up to `top_k` tokens (default `2048`),
   - The local **sliding window** ($t - N_{\text{window}} + 1 \dots t$, default `512`).
   Selected indices are sorted in strictly ascending order and padded to a multiple of 32 with `-1` sentinels.
4. **Fused Sparse FlashAttention (`ggml_flash_attn_ext_set_sparse_idx`)**:
   Instead of materializing intermediate `ggml_get_rows` copies of the KV-cache, the 1D `GGML_TYPE_I32` index tensor is attached directly to `GGML_OP_FLASH_ATTN_EXT` (`op->src[5]`) with `op->src[3] == nullptr`:
   - **Metal (`fa_vec_common.metal`)**: Reads `pidx` directly from `src[5]`, skips the mask-scan kernel, and masks `-1` padding slots with `-MAXHALF`.
   - **CUDA (`fattn-vec.cuh` & `fattn-mma-f16.cuh`)**: Gathers K and V rows directly via `KV_rows_ptr` (`src[5]`) and masks `-1` padding slots with `-FLT_MAX / 2.0f` (vec kernel) or `-INFINITY` (MMA kernel).

---

## 2. CLI Flags & Environment Variables (D-LSA)

| Flag / Variable | Default | Description |
| :--- | :--- | :--- |
| `--lsa-projections PATH` / `LLAMA_LSA_PROJECTIONS` | *(none)* | Path to the `.gguf` sidecar file containing trained `blk.<il>.lsa_proj_{q,k}.weight` tensors and `lsa.*` metadata. |
| `--lsa-top-k N` / `LLAMA_LSA_TOP_K` | `0` (use GGUF) | Override the maximum number of long-range tokens gathered from historical buckets (`lsa.top_k`). |

### Example Usage

```bash
./build/bin/llama-cli \
  -m models/Qwen3.5-35B-A3B-Q4_K_M.gguf \
  --lsa-projections models/qwen35_lsa.gguf \
  --lsa-top-k 2048 \
  -c 32768 -f prompt_16k.txt
```

---

## 3. Stabilized Adaptive Compute (Middle-Cycle FFN Looping)

Supported architectures (`qwen35moe`, `qwen35`, `granite`) include middle-cycle FFN recurrence with three stabilization mechanisms:

1. **Latent Token Router & Domain Profiles**:
   Automatically classifies the prompt at sequence start (`pos == 0`) into `code`, `math`, `ru`, or `prose` profiles, or accepts manual recipes via `LLAMA_LOOP_LAYERS`.
2. **Entropy-Driven Ponder Gate (`build_entropy_ponder_gate`)**:
   For MoE layers (`qwen35moe`), computes the Shannon entropy $H(p) = -\sum_{e=1}^{E} p_e \ln(p_e)$ of the router softmax distribution and gates recurrent FFN iterations via $g(x) = \sigma\left(\frac{H(p) - \tau}{\beta}\right)$.
3. **Recurrent Micro-LoRA Adapter**:
   Applies an optional low-rank adapter $B_l(A_l \cdot \text{RMSNorm}(h))$ during recurrent FFN iterations (`LLAMA_RECURRENT_LORA`).

### Adaptive Compute Environment Variables

| Environment Variable | Format / Values | Description |
| :--- | :--- | :--- |
| `LLAMA_LOOP_LAYERS` | `auto`, `off`, or `il:count:alpha[:eg:tau:beta],...` | Configure per-layer FFN recurrence (e.g. `LLAMA_LOOP_LAYERS="14:1:0.15:1:1.5:0.4"`). |
| `LLAMA_LOOP_CONFIG` | Path to JSON | Override domain profiles (`code`, `math`, `ru`, `prose`). |
| `LLAMA_TOKEN_ROUTER` | Path to JSON | Load custom token-ID router calibration table. |
| `LLAMA_RECURRENT_LORA` | Path to `.bin` (`RLOR` magic) | Load Recurrent Micro-LoRA weights for loop stabilization. |
| `LLAMA_ENTROPY_GATE` | `0` / `1` | Force-disable or force-enable the MoE entropy ponder gate. |
| `LLAMA_ENTROPY_TAU` | Float (default `1.5`) | Router entropy threshold $\tau$ (in nats). |
| `LLAMA_ENTROPY_BETA` | Float (default `0.4`) | Router entropy temperature $\beta$. |
| `LLAMA_EARLY_EXIT` | Integer layer count | Truncate main model execution after `max_layer` layers. |
| `LLAMA_DRAFT_EARLY_EXIT` | Integer layer count | Truncate speculative draft context (`LLAMA_CONTEXT_TYPE_DRAFT`) after `max_layer` layers. |
| `LLAMA_LOOP_DEBUG` | `1` | Log router probabilities and active loop recipes to `stderr`. |

---

## 4. Training Custom D-LSA Mappers

To train custom `blk.<il>.lsa_proj_{q,k}.weight` sidecar files for a model, see the standalone trainer project in [`../trainer/README.md`](../../trainer/README.md).
