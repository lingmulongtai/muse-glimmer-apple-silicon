# Muse Glimmer 1.5 30B on Apple Silicon — Metal Kernel & Speculative Decoding Optimization

Pushing Meta's dense 30B multimodal model (**[Muse Glimmer 1.5 30B](https://huggingface.co/meta-llama)**) past Meta's official **ExecuTorch + Helion (`muse-inference`)** runtime on Apple Silicon (**M2 Max, 38-core GPU, 64 GB unified memory, 400 GB/s**) — combining six surgical `llama.cpp` C++/Metal patches with a KV-cache canonicalizing OpenAI proxy.

> **日本語サマリー**: Apple M2 Max (64 GB) 上で `Muse-Glimmer-1.5-30B-INT4-Q4_K` を実用極限まで高速化した C++/Metal パッチ群・3 エンジン統合 CLI（`llama.cpp` / Meta `muse-inference` / `oMLX`）・OpenAI 互換キャッシュ正規化プロキシ・M2 Max 実測ベンチマーク一式です。Meta 公式 ExecuTorch (`muse-inference`) を全ワークロードで上回り、実運用（21k ツール定義付きコーディングエージェント）の応答時間を **567.8 秒 → 数秒〜十数秒**、生成速度を **3.9–7.4 tok/s → 19–48 tok/s** まで引き上げました。

---

## Key Results (Apple M2 Max 64 GB, AC High Power Mode)

All 6 workloads run through [`bench/bench_suite.py`](bench/bench_suite.py) (`temperature=0.55`, `top_p=0.95`, `seed=42`, bilingual JA+EN abliterated weights/LoRA, `f16` KV cache). Raw JSON logs are archived in [`bench/results/`](bench/results/).

### 1. Full 6-Workload Head-to-Head (`llama.cpp` Turbo vs Stock `llama.cpp` vs Meta `muse-inference` ExecuTorch)

| Workload | Meta [`muse-inference`](https://pypi.org/project/muse-inference/) (ExecuTorch + Helion, `d=7`) | Stock [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`3d945ca`, `n=15` prob) | Stock `llama.cpp` (`3d945ca`, `n=7` prob) | **Patched `llama.cpp` Turbo (Fixed `n=7`)** | **Patched `llama.cpp` Turbo + Adaptive `{0,7,15}`** | Gain vs ExecuTorch |
|---|---:|---:|---:|---:|---:|---:|
| **JP Prose** (`low`, 256 tok) | 16.97s (16.3 t/s) | 23.04s (11.7 t/s) | 16.12s (17.2 t/s) | 14.86s (19.0 t/s) | **14.56s (19.2 t/s)** | **+17.8% tg** |
| **JP Math** (`medium`, 512 tok) | 15.27s (37.7 t/s) | 15.89s (35.4 t/s) | 14.12s (40.5 t/s) | 12.83s (45.0 t/s) | **12.56s (46.1 t/s)** | **+22.3% tg** |
| **Python Code** (`low`, 384 tok) | 11.09s (39.2 t/s) | 14.52s (28.6 t/s) | 11.90s (35.7 t/s) | 10.89s (39.3 t/s) | **9.65s (45.0 t/s)** | **+14.8% tg** |
| **OpenAI Tool Call** (`low`, ~103 tok) | 7.87s (44.2 t/s) | 7.28s (37.4 t/s) | 6.89s (44.4 t/s) | 6.74s (47.7 t/s) | **6.63s (47.9 t/s)** | **-15.8% wall / +8.4% tg** |
| **4-Case Subtotal** | **51.20s** | **60.74s** | **49.03s** | **45.48s** | **43.40s** | **-15.2% wall** |
| **18.8k Context Cold** (prefill + gen) | 127.62s (pp 152.8 / tg 33.2) | — | 119.94s (pp 160.8 / tg 27.9) | 119.81s (pp 160.9 / tg 28.1) | **116.96s (pp 164.8 / tg 30.5)** | **-10.7s wall / +7.9% pp** |
| **18.8k Context Warm** (prefix hit) | 3.71s (TTFT 0.68s / tg 34.3) | — | 5.50s (TTFT 0.51s / tg 33.1) | 3.43s (TTFT 0.48s / tg 33.7) | **3.94s (TTFT 0.48s / tg 44.1)** | **-29% TTFT / +28.6% tg** |
| **6-Case Total Wall** | **190.05s** *(182.78s warm)* | — | **174.47s** | **168.71s** | **164.71s** | **-13.3% wall (-25.3s)** |

*(For reference, `oMLX v0.8.8` with 3-bit MLX `LayerFit-MLX-3bit` + DFlash-2 adaptive measured 16.7 t/s JP / 25.1 t/s Code on the same machine because `oMLX`'s custom Metal verify kernel only accelerates 4-bit/8-bit affine weights, and post-training 3-bit drops DFlash-2 acceptance by ~15–18 percentage points compared to Meta's QAT `INT4-Q4_K`.)*

---

## Core Technical Discovery: The Apple Silicon Metal 8-Row MMA Tile Cliff

Profiling `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (14.60 GiB, 27.85B params, 100% `Q4_K` linear layers) with `llama-bench -fa 1 -ub 512` exposed a sharp step-function latency cliff at batch size `M = 8 → 9`:

| Batch Size `M` (`n_draft = M - 1`) | Stock `llama.cpp` (`Q4_K` generic MMA) | **Patched `llama.cpp` (`half8x8` `Q4_K` MMA + Apple8 tiling)** | Metal Kernel Regime |
|---:|---:|---:|---|
| `pp1` (`n_draft = 0`) | 20.50 t/s (**48.8 ms**) | 20.48 t/s (**48.8 ms**) | `mul_mv` (memory-BW bound, ~320 GB/s) |
| `pp2` (`n_draft = 1`) | 24.55 t/s (81.5 ms) | 23.73 t/s (84.3 ms) | `mul_mv` (2 passes) |
| `pp3..pp7` (`n_draft = 2..6`) | 33.43 → 76.77 t/s (89.7–91.2 ms) | 33.05 → 76.2+ t/s (~84–86 ms) | `mul_mv_mma` (`rt=1`, 1 × 8-row tile) |
| **`pp8` (`n_draft = 7`)** | **87.21 t/s (91.7 ms)** | **92.67 t/s (86.3 ms, +6.3%)** | **`mul_mv_mma` (`rt=1` peak)** |
| **`pp9` (`n_draft = 8`)** | **68.40 t/s (131.6 ms — +40 ms cliff!)** | — | **`mul_mv_mma` (`rt=2`, 2 × 8-row tiles)** |
| **`pp16` (`n_draft = 15`)** | **115.96 t/s (138.0 ms)** | **119.85 t/s (133.5 ms, +3.4%)** | **`mul_mv_mma` (`rt=2` peak)** |
| `pp512` (prefill chunk) | 181.05 t/s | **181.87 t/s** | `mul_mm_q4_K_f32` (`half × half → float`) |

The **exact same 8-row cliff** appears in Meta's ExecuTorch (`muse-inference` MLXBackend) on M2 Max:

| `muse-inference` `--dflash-n-draft` | 4-Case Total Wall | JP Prose | JP Math | Python Code | Tool Call |
|---:|---:|---:|---:|---:|---:|
| **`7` (`M = 8`, 1 tile)** | **51.20s** | **16.3 t/s** | **37.7 t/s** | **39.2 t/s** | **44.2 t/s** |
| `10` (`M = 11`, crosses cliff) | 73.75s (+44% slower) | 10.6 t/s | 28.7 t/s | 20.2 t/s | 35.9 t/s |
| `15` (`M = 16`, 2 tiles) | 68.73s (+34% slower) | 9.5 t/s | 33.9 t/s | 27.0 t/s | 41.7 t/s |

### Why Tile-Aware Adaptive DFlash-2 Wins Across *Both* Prose and Code

DFlash-2 is trained with `block_size = 16`, and its 5-layer drafter already computes the full 16-token selector lattice (`p_max[0..14]`) in ~8–10 ms. Instead of forcing a single static draft length:
- Always running `n_draft = 15` (`M = 16`) wastes 47 ms on a second MMA tile whenever Japanese prose rejects early (`11.7 t/s`).
- Always clamping `n_draft = 7` (`M = 8`) sacrifices 10–15 token bursts on predictable Python/JSON/Math (`39.0 t/s` vs `45.0 t/s`) and slightly degrades draft quality by shrinking the bidirectional diffusion block from 16 to 8.

**[`patches/06-dflash2-tile-aware-adaptive.diff`](patches/06-dflash2-tile-aware-adaptive.diff)** keeps the drafter at its native 16-token block (`--spec-draft-n-max 15`), estimates expected accepted tokens $E_n = 1 + \sum_{k=1}^{n} \prod_{j=1}^{k} \min(0.99, \alpha \cdot p_{\max,j}^{\gamma})$ directly from the selector lattice at zero extra GPU cost, and picks the optimal Metal verify regime per step:

$$n^* = \arg\max_{n \in \{0,\, 7,\, 15\}} \frac{E_n}{T_n} \quad (T_0 = 56.8\text{ ms},\; T_7 = 94.7\text{ ms},\; T_{15} = 143.3\text{ ms})$$

Because speculative decoding rejection sampling is strictly exact for any draft length $n \in \{0, \dots, 15\}$, this produces **zero quality change** while lifting Python code from `39.0 → 45.0 t/s (+15.4%)`, Japanese prose from `18.5 → 19.2 t/s`, and warm 18.8k context decode from `33.7 → 44.1 t/s (+30.9%)`.

---

## All 6 `llama.cpp` C++/Metal Patches

Every patch applies cleanly (individually or via the combined diff) against [`llama.cpp` commit `3d945ca`](https://github.com/ggml-org/llama.cpp/commit/3d945ca):

| # | Patch | What It Fixes | Measured Impact (M2 Max) |
|---|---|---|---|
| 01 | [`01-cvec-project-fast.diff`](patches/01-cvec-project-fast.diff) | Adds `--cvec-mode project` using 3-op orthogonal projection (`mul_mat(w^T) → mul_mat(w) → sub`, folding `sqrt(\|d\|)` at load time) instead of 5-op `mul + sum_rows + scale + mul_mat + sub`. | +11.6% prefill with `--cvec-mode project`; bit-exact output parity (`temp=0`). |
| 02 | [`02-metal-q4k-mma-half-apple8.diff`](patches/02-metal-q4k-mma-half-apple8.diff) | Adds dedicated `kernel_mul_mv_mma_q4_K_f32` (software-pipelined `uint2` loads + `half8x8 × half8x8 → float8x8` MMA + `simd_shuffle_xor` min reduction) instead of generic FP32 `dequantize_q4_K`, plus Apple8 (`gpu_family <= 8`) register-safe tiling (`nsg=4`; `nt=4` for `rt=1`, `nt=2` for `rt=2`). | `pp8`: `87.21 → 92.67 t/s` (**+6.3%**); `pp16`: `115.96 → 119.85 t/s` (**+3.4%**); +7–10% E2E decode with zero acceptance loss. |
| 03 | [`03-metal-fa-vec-apple8-dk128.diff`](patches/03-metal-fa-vec-apple8-dk128.diff) | Adds missing Apple8 `F16` `(dk=128, dv=128)` `ne01_b=4` (`M >= 5`) entries (`{Q=4, NE=4}`) in `ggml-metal-tuning.cpp`, preventing DFlash-2 verify batches (`M=8, 16`) from falling back to `{Q=1, NE=1}` (zero KV sharing). | Cuts F16 KV DRAM reads by up to 4× during long-context speculative verify. |
| 04 | [`04-lora-scale-fold-and-gate-sched.diff`](patches/04-lora-scale-fold-and-gate-sched.diff) | Folds LoRA `scale` onto the rank-`r` intermediate `[r, M]` (skipping `ggml_scale` completely when `scale == 1.0`, eliminating 104 `[6656, M]` dispatches/step for Rank-2 LoRA) and schedules Muse Glimmer's `wqkv_gate` projection ahead of `FLASH_ATTN_EXT` while `attn_inp` is hot in L1/L2. | Recovers LoRA dispatch overhead without bloating Q4_K weights to F16 via `export-lora`. |
| 05 | [`05-dflash2-swa-prefill-skip.diff`](patches/05-dflash2-swa-prefill-skip.diff) | Enables `swa_bound` for all pure-SWA DFlash drafts (removing the `dflash.hyper_connection.count` gate) and skips `common_speculative_process()` in `llama-server` for prefill chunks older than `prompt_len - swa_bound`. | Eliminates ~90% of draft prefill work on 18.8k–21k prompts (`160.8 → 164.8 t/s`, 3s faster cold TTFT). |
| 06 | [`06-dflash2-tile-aware-adaptive.diff`](patches/06-dflash2-tile-aware-adaptive.diff) | 3-regime Metal MMA tile-aware adaptive draft truncation `{0, 7, 15}` controlled by `LLAMA_DFLASH2_TILE_ADAPTIVE={0,1,2}` and `LLAMA_DFLASH2_GAMMA`. | `py_code`: `39.0 → 45.0 t/s` (**+15.4%**); `ctx_16k_warm`: `33.7 → 44.1 t/s` (**+30.9%**); 4-case wall `45.60s → 43.40s`. |
| All | [`all-in-one-llama-cpp-3d945ca.diff`](patches/all-in-one-llama-cpp-3d945ca.diff) | Single combined patch containing 01–06. | Full **-28.5% wall** vs stock `n=15` and **-15.2% wall** vs Meta ExecuTorch. |

---

## KV-Cache Canonicalizing Proxy & Multi-Engine CLI

Even with a fast inference kernel, real coding agents (OpenCode, MCP clients) often destroy KV-cache reuse:
1. **Per-session ephemeral MCP prefixes** (e.g., `t3-code-<16hex>_*`, `t3u-<8hex>-<server>_*`) embedded in `tools[]` and system prompts force **0% cross-thread KV cache hits** (~21k-token cold prefill on every new thread).
2. **Background utility calls** (conversation title generation) contend for the GPU and evict active prompt caches.
3. **HTTP/1.1 keep-alive stalls** can add 5.0 seconds of dead tail latency on streamed SSE completions.

[`proxy/stats_proxy.py`](proxy/stats_proxy.py) fixes all of these transparently on `:8081 → :8080`:
- **Bidirectional canonicalization**: strips ephemeral session hex IDs across both `tools[]` and `messages[]`, sorts `tools[]` deterministically, and restores exact session IDs across split SSE `tool_calls[].function.name` and `arguments` chunks (`98–99.4%` cross-thread cache hit rate verified E2E).
- **Background request serialization**: queues title-gen requests behind active main turns (`cache_prompt: false`, `temp=0.2`, `max_tokens <= 96`).
- **Optional scratch/temporary chat slimming**: set `MUSE_SLIM_DIR_MATCH=<substring>` (default `temp-chats`) to trim bloated coding-agent boilerplate in scratch chats while preserving web search tools.
- **Zero tail latency**: explicit `Connection: close` on both client and upstream sockets.
- **Unified telemetry**: appends concise `⚡ tok/s · prefill · cache · DFlash %` metrics for `llama.cpp`, `muse-inference`, and `oMLX`.

[`bin/muse-glimmer-server`](bin/muse-glimmer-server) wraps all three backends (`--engine llama|muse|omlx`) with one command (`start`, `stop`, `restart`, `status`, `logs`, `top`).

---

## Important Findings & Pitfalls (What *Not* to Do on M2 Max)

- **Never use `--spec-draft-sampling greedy` (default!) with `temperature > 0`**: DFlash-2 acceptance collapses to ~6% at `temp=1.0`. Always pass `--spec-draft-sampling probabilistic` and keep default `temp ≈ 0.55`.
- **Keep `-ctk f16 -ctv f16` on 64 GB Macs**: Muse Glimmer only has 2 KV heads (`n_head_kv=2`), so `f16` KV uses modest RAM while preserving DFlash-2 acceptance (quantizing KV to `q8_0` dropped high-temp JP DFlash acceptance in half).
- **Use `--kv-unified --swa-full --cache-disk`**: Because 39/52 layers use `SWA=2048`, `llama-server` disables cross-slot prompt sharing unless both `--kv-unified` and `--swa-full` are enabled.
- **Do not run `llama-export-lora` on `Q4_K` weights**: `export-lora` dequantizes adapted tensors to `F16` (3.5× memory bandwidth bloat on every adapted layer), slowing decode by ~1.5–1.9×. Use Patch 04 (`scale` folding) instead.
- **Check macOS Battery Low Power Mode**: `pmset` `powermode 1` throttles M2 Max GPU throughput by **~2.5×** (`165 → 68 tok/s` prefill). `muse-glimmer-server status` explicitly warns when `powermode=1` is active.
- **DFlash `Q4_K` vs `Q4_0` drafter**: `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` is ~1–2% faster on prose/code (`17.5 / 37.1` vs `17.2 / 35.7`), while Meta's QAT `INT4-Q4_K` drafter gets +19% higher acceptance on tool calling (`67.5%` vs `48.8%`) and wins overall wall time (`49.03s` vs `49.46s`).

---

## Quickstart

### 1. Build Patched `llama.cpp`

```bash
BASE_DIR="${MUSE_GLIMMER_DIR:-$HOME/.local/share/muse-glimmer}"
mkdir -p "$BASE_DIR/models"

git clone https://github.com/ggml-org/llama.cpp.git "$BASE_DIR/llama.cpp"
cd "$BASE_DIR/llama.cpp"
git checkout 3d945ca
git apply /path/to/muse-glimmer-apple-silicon/patches/all-in-one-llama-cpp-3d945ca.diff

cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build build --target llama-server llama-bench llama-cli -j
```

### 2. Place Models in `$BASE_DIR/models/`

- Base model (Meta official QAT INT4): `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
- DFlash-2 drafter: `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
- Optional vision encoder: `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`
- Optional bilingual JA+EN Rank-2 LoRA: [`uep1up-abliteration-lora.gguf`](https://huggingface.co/uep1up) (or use `--stock` / `--cvec`)

### 3. Install & Launch CLI + Proxy

```bash
cp proxy/stats_proxy.py "$BASE_DIR/stats_proxy.py"
cp bin/muse-glimmer-server ~/.local/bin/muse-glimmer-server
chmod +x ~/.local/bin/muse-glimmer-server

# Default: patched llama.cpp + Tile-Aware Adaptive DFlash-2 {0,7,15} + proxy on :8081
muse-glimmer-server start
muse-glimmer-server status

# Switch engines anytime:
muse-glimmer-server restart --engine llama --stock
muse-glimmer-server restart --engine muse   # Meta muse-inference (ExecuTorch)
muse-glimmer-server restart --engine omlx   # oMLX (MLX)
```

### 4. Run Tests & Reproducible Benchmarks

```bash
# Proxy unit tests
python3 -m unittest discover -s tests -v

# Run full 6-workload benchmark against any OpenAI-compatible local server
python3 bench/bench_suite.py \
  --url http://127.0.0.1:8080/v1/chat/completions \
  --model muse-glimmer-1.5-30b \
  --engine llama \
  --label "my-apple-silicon-run"
```

---

## Environment Variables (`patches/06-dflash2-tile-aware-adaptive.diff`)

| Variable | Default | Description |
|---|---:|---|
| `LLAMA_DFLASH2_TILE_ADAPTIVE` | `0` (`1` via CLI) | `0` = fixed `n_max`, `1` = 3-regime `{0, 7, 15}`, `2` = 2-regime `{7, 15}` |
| `LLAMA_DFLASH2_T0` | `56.8` | Step time (ms) for draft + `M=1` mat-vec verify |
| `LLAMA_DFLASH2_T7` | `94.7` | Step time (ms) for draft + `M=8` 1-tile MMA verify |
| `LLAMA_DFLASH2_T15` | `143.3` | Step time (ms) for draft + `M=16` 2-tile MMA verify |
| `LLAMA_DFLASH2_ALPHA` | `0.95` | Base draft-target agreement ceiling |
| `LLAMA_DFLASH2_GAMMA` | `0.85` | Confidence calibration exponent on `p_max[i]` |

Tune `T0`, `T7`, `T15` from `llama-bench -p 1,8,16` + ~8–10 ms draft time for other Apple Silicon chips (M1/M2/M3/M4/M5).

---

## References & Upstream Credits

- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (tested on commit `3d945ca`)
- [`muse-inference` (Meta ExecuTorch + Helion)](https://pypi.org/project/muse-inference/)
- [`jundot/omlx`](https://github.com/jundot/omlx)
- [`uep1up` bilingual JA+EN LoRA & ExecuTorch releases](https://huggingface.co/uep1up)

## License

[MITNC-1.1](LICENSE)
