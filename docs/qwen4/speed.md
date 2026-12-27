# Speed work on the Qwen4 kernels

Working notes of the agent that wrote the kernels, kept for the list of what helped and what did not. The numbers are from before drafting was added. The llama.cpp speeds quoted here (52 to 65 tok/s) were measured on a very repetitive text **with** its drafting on, which was not known at the time: without drafting it writes 33 to 34 tok/s. The README has the current comparison. Paths under `.job/` are not part of this repository.


## Executive Summary

Measured on this Mac with the release build (`blood_cpp`, `Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf`, `ctx = 8,192`, greedy, run alone on the machine, 3 runs each):

| Metric | `llama.cpp` (`JOB.md` table) | `llama.cpp` (measured, 3 runs) | Ours (initial `JOB.md` baseline) | Ours (final release, 3 runs) | Status |
|---|---|---|---|---|---|
| **Prompt, 512 tokens** | `210–270 tok/s` | `309.3–320.7 tok/s` (med `317`) | `92–118 tok/s` (PLE `1.9–2.4 s`, GPU `1.6 s`) | **`306.8–318.4 tok/s`** (`312.6 / 306.8 / 318.4`; GPU `1,495–1,501 ms`, PLE `134–200 ms`, peak `321.2 tok/s`) | **Goal beaten** (beats `JOB.md` target and matches `llama.cpp` on this Mac) |
| **Decode, 64 tokens after 512** | `52–58 tok/s` (`~17.5 ms/tok`) | `61.5–65.1 tok/s` (med `63.6`, `~15.7 ms/tok`) | `33–34 tok/s` (GPU `27 ms/tok`) | **`38.4–39.7 tok/s`** (`39.7 / 38.9 / 38.4`; GPU `24.65–25.20 ms/tok`, peak `40.4 tok/s` / `24.21 ms/tok`) | **+16–19% faster, short of `llama.cpp`** (detailed breakdown below) |
| **Non-weight GPU state** | `< 900 MB` | — | `494.4 MiB` (`518.4 MB`) | **`494.4 MiB` (`518.4 MB`)**, 0 weight copies | **Within budget** |
| **Unit + integration tests** | All `test q4` green | — | 47 / 47 | **`47 / 47` passed** (`0 failed, 0 skipped, 0 refused`) | **All green** |

---

## What Is Done

### Part 1 — Exactness Investigation & Top-200 Log-Probability Comparison

1. **Extended `tools/compare_llama.py` (`6a96c33`):**
   - Requests `n_probs: 200` from `llama-server` on all 4 prompts (`compare cpp`).
   - Computes log-probabilities from `blood_cpp q4-logits` output and prints both `mean` and `max` absolute log-probability differences across the top 200 tokens alongside the worst token ID (`compare blood`).
   - Runs 3 full benchmark iterations (`512` prompt tokens, `64` decode tokens) in both `compare cpp` and `compare blood`.

2. **Root Cause of the Prompt 1 Discrepancy (`760,6511,314,9338,369`):**
   - **Plain statement:** The discrepancy on Prompt 1 (`"The capital of France is"`, `top-200 mean=0.10918, max=0.40713`, and next-4 token reordering `7172 / 3750 / 1259 / 7201`) is **NOT** a bug or rounding error in our Blood/Metal engine. It originates inside **`llama.cpp`'s multi-token batched prompt path (`n_tokens >= 3`)**, while our engine's full-batch output matches `llama.cpp`'s 1-token-at-a-time (`s1b1`) evaluation to **`~0.00006` log-prob** (pure FP32 arithmetic rounding) and produces the exact same top-5 order and 48-token greedy continuation.
   - **Quantitative evidence:**
     1. **Our full-batch engine vs `llama-server` 1-token-at-a-time (`s1b1`, `-ub 1` / step-by-step), using `float32` sequential softmax sum (matching `llama.cpp`'s `softmax`):**
        - Prompt 1 (`[760, 6511, 314, 9338, 369]`, 5 tok): `top-200 mean = 0.00006, max = 0.00025`; identical top-5 order (`11751, 3750, 1259, 7201, 7172`); identical 48-token greedy text (`" Paris. The capital of France is not Lyon. The capital of France is not Marseille..."`).
        - Prompt 2 (`def fibonacci(n):\n    `, 6 tok): `top-200 mean = 0.00006, max = 0.00022`.
        - Prompt 3 (`Once upon a time in a small village by the sea,`, 12 tok): `top-200 mean = 0.00004, max = 0.00014`.
        - Prompt 4 (`Explique en une phrase pourquoi le ciel est bleu :`, 11 tok): `top-200 mean = 0.00012, max = 0.00041`.
     2. **Softmax precision note (`float64` vs `float32` sum):** Using Python's `float64` `sum(math.exp(x - mx))` adds a uniform `~0.0014` shift against `llama-server` because `llama.cpp` accumulates `248,320` `expf` values sequentially in `float32` (losing `~0.15%` tail mass). Switching the reference sum to `float32` removes that shift cleanly, leaving `~0.00004–0.00012`.
     3. **Prefix-length sweep inside `llama-server` (`batched` vs `s1b1` on Prompt 1):**
        - `n = 1` (`[760]`): `mean = 0.00000`
        - `n = 2` (`[760, 6511]`): `mean = 0.00003`
        - `n = 3` (`[760, 6511, 314]`): `mean = 0.00673`
        - `n = 4` (`[760, 6511, 314, 9338]`): `mean = 0.07563`
        - `n = 5` (`[760, 6511, 314, 9338, 369]`): `mean = 0.10903`
        The divergence turns on cleanly at `n_tokens == 3`, matching PLE's 3-gram window (`n_prev = 2` in `llama.cpp/src/models/qwen4exp.cpp:1626`).
     4. **Reproduces on `llama.cpp` CPU (`-ngl 0`, no Metal at all):** Comparing `llama.cpp` CPU `-ub 1` vs CPU `-ub 512` on Prompt 1 gives `mean = 0.17201, max = 0.89045` — confirming the cause is in `llama.cpp`'s batched graph path rather than Metal kernels or our engine.
     5. **Remaining `compare blood` diffs against default `llama-server` (`cpp.json`):**
        - Prompt 1: `mean=0.10918, max=0.40713` (33/221 chars; first token agrees `11751 " Paris"`, differs from `llama.cpp` batched path as proven above).
        - Prompt 2: `mean=0.02047, max=0.20573` (114/115 chars; identical top-5 order `264, 413, 4071, 653, 15336`).
        - Prompt 3: `mean=0.01418, max=0.04654` (31/231 chars; identical top-5 order `1017, 264, 11815, 1330, 279`).
        - Prompt 4: `mean=0.01896, max=0.07619` (194/194 chars exact match; identical top-5 order `271, 1147, 198, 3424, 272`).

---

### Part 2 — Speed Optimizations (Every Change Tried, Kept and Reverted)

#### A. Kept Optimizations (Committed)

| # | Commit | Change | Measured Effect (release `blood_cpp`, 512 prompt / 64 decode) |
|---|---|---|---|
| 1 | `ae0bd54` | **Parallel SSD PLE (`PoolTasks`) in CLI:** Added `.Scheduler` to `src/package.blood`, `gate0/package.blood`, `gate1/package.blood`, `server/package.blood`; provided `PoolTasks` in `src/main.blood`; added `Q4Graph.prefill_prompt_par` and wired `q4-run`, `q4-bench`, `q4-logits` to `forward_chunked_par` / `prefill_prompt_par`. | Prompt 512 tok jumped **`175–205` → `295–301 tok/s`** (`ssd_ple 911–1,263 ms` → `130–150 ms`). |
| 2 | `7a33dae` | **Decode `Q8_0` K-split + `Q4_K` 8-lane zero-shift:** Split `Q8_0` decode across K (128 threads, 2 rows/TG); replaced `Q4_K` decode bit-shifts with 8-lane zero-shift unpacking + small-K split. | Decode GPU dropped **`1,663–1,752 ms` → `1,623–1,638 ms`** (`38.1–38.5 tok/s`). |
| 3 | `068774e` | **`MTLResidencySet` API + F32 K-split decode + half-warp IQ MoE down split:** Added `bc_residency_new`/`bc_residency_drop` (`src/metal_bridge.m`, `src/metal_bridge.h`, `src/metal.blood`); K-split `q4_mm_r1_f32` (router); half-warp split (`n_ff == 512`) in `q4_moe_mat_r1_iq`. | `moe_routed` **`6.882` → `6.767 ms`**. |
| 4 | `de8c348` | **Fused HC `down+low` (`Q8_0`) & `up+mix` (`Q4_K`) + state-only `ResidencySet`:** Added `q4_mm_r1_q8_0_hc_down_low` and `q4_mm_r1_q4_K_hc_mix` (removing 160 small dispatches + 160 barriers/tok); restricted `MTLResidencySet` to the 494 MiB state/scratch buffers so short-lived processes avoid 16 GB Jetsam thrashing. | `hc` **`4.498` → `4.209 ms`**; decode `38.9 tok/s`, GPU `1,607.5 ms`. |
| 5 | `d3877d0` | **2-pass parallel GPU argmax + fused `moe_reduce_shexp`:** Replaced 1-TG argmax with 2-pass parallel reduction (`q4_argmax_part` + `q4_argmax_final`); fused routed MoE reduce with shared-expert sigmoid gate + add (`q4_moe_reduce_shexp`, eliminating 40 dispatches + 40 barriers/tok). | `head` & MoE tail overhead reduced; 40 fewer barriers/tok. |
| 6 | `1008a04` | **Decode `Q5_K` (`NR0=1, NSG=2`) + `IQ4_NL` (`NR0=2, NSG=2`):** Tuned register footprint and simdgroup row mapping for QSA/shared-expert `Q5_K` and `IQ4_NL` decode kernels. | Decode **`38.5–40.1 tok/s`**, GPU **`1,559.5–1,627.8 ms`**. |
| 7 | `fb75983` | **Prefill & IQ kernel cleanup:** Removed redundant per-TG IQ smem LUT copies in prefill, wrote `simdgroup_store` directly to output, vectorized `half4` IQ2 dot helper. | Prefill GPU **`1,555` → `1,488–1,500 ms`** (`306.5–313.5 tok/s`); `moe_routed` `7.189 → 6.892 ms`. |
| 8 | `bcf64bb` | **Overlap chunk-0 parallel SSD PLE behind GPU Layer 0 in prefill:** In `Q4Graph.forward_chunked_par`, submits Layer 0 (`0..ple_layer`) to GPU first while CPU runs `PoolTasks` parallel SSD PLE `pread` for chunk 0, then submits layers `ple_layer..nl`. | Hides `~35 ms` of SSD PLE behind Layer 0; prompt hit **`316.5–318.3 tok/s`** warm. |
| 9 | `ed78c06` | **Vectorize `Q4_K`/`Q8_0` decode loads + un-serialize `hc_up_mix`:** 64/128-bit coalesced loads in `Q4_K`/`Q8_0` and removed unnecessary warp serialization in `q4_mm_r1_q4_K_hc_mix`. | Decode GPU tightened to `1,569.1–1,569.4 ms` (`39.4–39.9 tok/s`); prompt `314.0–318.8 tok/s`. |
| 10 | `ecfc668` | **`NSG=4, NR0=2` threadgroup-LUT `q4_moe_gate_up_r1_iq`:** Upgraded routed MoE decode gate+up IQ kernel to 128 threads/TG (4 simdgroups × 2 rows) with vectorized 8 KB `threadgroup` LUT staging for `IQ1_S`/`IQ1_M` and sequential `w_gate → w_up` pass. | `moe_routed` hit **`6.584 ms`**; decode peaked at **`40.4 tok/s`** (`gpu 1,549.2 ms`). |
| 11 | `4c89aff` | **Vectorized `Q5_K` decode (`q4_q5k_blk_dot`) + `nb==2` half-warp split:** 128-bit `float4` `x` loads, 64-bit `packed_uint2` `qh/q1/q2` loads, branchless `uchar4` 5-bit unpack (removing `sc16` alias), plus half-warp split for `n_in == 512` (`ffn_down_shexp`). | `moe_shared` dropped **`1.63` → `1.39–1.42 ms`** (`~15–20%` speedup). |
| 12 | `7a6775e` | **Streamlined `Q4_K` decode (`NSG=4`, minimal registers, no `sc16` alias):** Stripped dead `nb==1/2` branches and `max_total_threads_per_threadgroup(64)`, removed `sc16` pointer cast, switched to 128 threads/TG (8 rows/TG). | `head` hit **`2.777 ms`** (`~105 GB/s`), `gpu_sum = 25.390 ms`, `-59` lines. |
| 13 | `42b867a` | **Fused decode `moe_reduce_shexp` + post-FFN `hc_combine_norm`:** Added `q4_moe_reduce_shexp_hc_norm` gated to decode (`r_out == 1u32`) so prefill does not re-read `[512, 8, 2048]` `down_out` 4× across HC streams. Eliminates 39 dispatches, 39 full-GPU barriers, and 39 `block_out` round-trips per decode token. | `cpu` **`16–18` → `14.6–15.9 ms`**; decode up to **`40.3 tok/s`** (`gpu 1,553.5 ms`); prefill preserved at `1,494 ms` GPU. |
| 14 | `920add2` | **Untracked read-only weight buffers (`MTLResourceHazardTrackingModeUntracked`):** Added `MTLResourceHazardTrackingModeUntracked` to read-only `mmap` weight buffers in `bc_map_file` and `bc_map_file_range` (`src/metal_bridge.m`). | New prefill peak **`321.2 tok/s`** (`gpu 1,493.3 ms`) and lowest profiled `gpu_sum = 25.379 ms`. |

#### B. Experiments That Did Not Help (Measured & Reverted)

| # | Experiment | Measured Result | Why Reverted |
|---|---|---|---|
| 1 | `q4_mm_r1_q5_K` with `NR0=2, NSG=2` | `moe_shared` regressed `1.483 → 1.577 ms`; decode `1,628 → 1,653 ms` | Register pressure spilled live accumulators; replaced with `NR0=1, NSG=2` (`1008a04`) + vectorized loads (`4c89aff`). |
| 2 | Single-pass interleaved `q4_moe_gate_up_r1_iq` (`w_gate` + `w_up` in same K-loop) | `moe_routed` regressed `6.767 → 7.334 ms` | Reading two distant expert weight slabs interleaved thrashed DRAM row buffers/TLB; sequential `w_gate → w_up` won (`ecfc668`). |
| 3 | 64-thread smem LUT staging in `q4_moe_mat_r1_iq` (`2/4/8 KB`) | `moe_routed` regressed `6.767 → 7.174 ms` | Insufficient reuse per TG at `n_in=512` to pay LUT copy + barrier cost. |
| 4 | Full `9.05 GiB` `MTLResidencySet` (pinning 8.55 GiB mmap weights + 494 MiB state) | `load` spiked `65 → 2,665 ms`; Run 3 decode collapsed to `2,195 ms` (`profile 72.8 ms`) | Wiring 9.05 GiB in short-lived processes triggered macOS Jetsam memory pressure on 16 GB RAM; switched to state-only residency (`de8c348`). |
| 5 | Splitting MoE `gate` + `up` into 2 concurrent `q4_moe_mat_r1` + `q4_swiglu` | Decode `38.4–38.7 tok/s` vs `38.5–39.4 tok/s` | Extra intermediate `up_out` write/read + barrier outweighed concurrency. |
| 6 | `MTLDispatchTypeSerial` compute encoder | Decode regressed `38.5–39.4 → 37.0–38.2 tok/s` | Lost concurrent routed + shared MoE and parallel projection overlap. |
| 7 | `simdgroup_half8x8` in `q4_mm_pre` / `q4_moe_mm_grouped` | Failed 4/47 accuracy tests (`bf16 3.24e-4 > 1e-5`, `mm pre 2.93e-4 > 2e-4`, `moe grp 5.29e-4 > 2e-4`, `moe shared 5.00e-4 > 2e-4`) | FP16 accumulation exceeded reference tolerances; kept FP32 `simdgroup_float8x8`. |
| 8 | `32×64` (128-thread) FP32 `q4_mm_pre` tile | 512-tok prefill GPU regressed `1,555 → 1,587 ms` (`+32 ms`) | 2× weight dequantization vs `64×64` tile. |
| 9 | `float4`/`uint4` sign-OR in `q4_iq2_dot8` + serialized `simd_shuffle_down` inside `f=0..3` | `moe_routed` regressed `6.77 → 7.19 ms` | Extra shuffle latency and register pressure. |
| 10 | Dropping 8 KB `threadgroup` LUT copy in `q4_moe_gate_up_r1_iq` (direct `constant` reads) | `moe_routed` regressed `6.584 → 6.785 ms` (`+0.201 ms`, decode `39.0–39.6 tok/s`) | Proved Apple Silicon constant-cache serializes divergent 32-lane `IQ1_S`/`IQ1_M` table lookups. |
| 11 | `q4_moe_mat_r1_iq` upgraded to `NSG=4` (128 threads, 32 rows/TG) with `threadgroup` LUT | `moe_routed` regressed `6.584 → 6.755 ms`; decode `38.5–39.1 tok/s` (`1,591–1,624 ms`) | At `n_in=512` (1 block/thread), LUT staging barrier isn't amortized. |
| 12 | Single-simdgroup (32-thread, 0-barrier, register-only) `q4_moe_topk` | No gain (`moe_routed 6.724 ms`, decode `37.8–38.5 tok/s`) | Top-k is already `< 0.1 ms` total across 40 layers. |
| 13 | `q4_moe_gate_up_r1_iq` with `NR0=8` (32 rows/TG, `sg_g[4][8]` for 4× LUT reuse) | `moe_routed/gdn_mm` ratio barely moved (`1.022 → 1.012`), decode `37.6–38.7 tok/s` | Higher register pressure reduced occupancy on 128-TG grid. |
| 14 | Applying `q4_moe_reduce_shexp_hc_norm` to multi-row prefill (`n=512`) | 512-tok prefill GPU regressed `1,500 → 1,543 ms` (`+43 ms`) | Each of 4 HC streams re-read `[512, 8, 2048]` `down_out` (`33.5 MB × 4`); fixed by gating fusion to `r_out == 1u32` (`42b867a`). |
| 15 | `q4_mm_r1_q4_K_hc_mix` upgraded to `NSG=4`, 4 cols/warp (`16` cols/TG) | `hc` regressed `4.231 → 4.437 ms` (`+0.206 ms`) | Too few threadgroups (`128`) and higher register footprint for 2048-col HC mix. |

---

## What Is Not Done and Why

- **Decode speed target (`52–58 tok/s` in `JOB.md`; `61.5–65.1 tok/s` measured for `llama.cpp` on this Mac):**
  - We improved decode from **`33–34 tok/s`** (`27.0 ms/tok` GPU in `JOB.md`) to **`38.4–39.7 tok/s`** in the final 3-run clean verification (`24.65–25.20 ms/tok` GPU; peak `40.4 tok/s` / `24.21 ms/tok` GPU), leaving a **`~8.5–9.5 ms/tok`** gap to `llama.cpp`'s `~15.7 ms/tok`.
  - **Per-category GPU bandwidth audit** (profiled at `gpu_sum = 25.379 ms` serialized, `~1,896 MB` total traffic/token):

| Category | Profiled GPU Time | Traffic / Token | Achieved Bandwidth | Notes |
|---|---:|---:|---:|---|
| `gdn_kern` (30 layers, F32 state R+W) | `1.029 ms` | `126 MB` | **`122 GB/s`** | Confirms hardware streaming ceiling `~122–126 GB/s` |
| `head` (`output.weight` Q4_K + head HC + argmax) | `2.77–2.90 ms` | `290 MB` | **`100–105 GB/s`** | Near hardware limit |
| `ple` (BF16 key/val + conv) | `0.413 ms` | `42 MB` | **`102 GB/s`** | Near hardware limit |
| `qsa_mm` (10 layers Q5_K + BF16) | `1.98–2.05 ms` | `193 MB` | **`94–98 GB/s`** | Efficient |
| `gdn_mm` (30 layers Q4_K + Q8_0) | `6.21–6.40 ms` | `571 MB` | **`89–92 GB/s`** | Within ~25% of peak |
| `hc` (80 layers Q8_0 + Q4_K + norms) | `4.19–4.23 ms` | `291 MB` | **`69 GB/s`** | 160 small `1–2 MB` dispatches + barriers |
| `moe_shared` (40 layers Q5_K) | `1.39–1.43 ms` | `87 MB` | **`61 GB/s`** | Overlapped with routed MoE in fast path |
| `moe_routed` (40 layers router F32 + 8× IQ1/IQ2 experts) | **`6.58–6.76 ms`** | **`315 MB`** | **`47–48 GB/s`** | **#1 bottleneck (~3.8 ms above peak bandwidth)** |
| `qsa_kern` (10 layers dense @ ~576 cells) | `0.380 ms` | — | — | Small |

  - **Three concrete causes of the remaining gap:**
    1. **IQ1/IQ2 MoE decode (`moe_routed 6.58–6.76 ms`, 48 GB/s):** Divergent 32-lane grid-table lookups (`q4_iq1s_grid[2048]`, `q4_iq2*_grid[256..1024]`) and scattered 8-expert reads across 40 layers leave `~3.8 ms/tok` on the table compared to `llama.cpp`'s specialized `kernel_mul_mv_iq1_s_f32` / `iq2_*` Metal kernels (which use function-constant unrolling and tighter per-block register packing).
    2. **16 GB RAM short-lived-process residency asymmetry:** `llama-server` runs as a single long-lived process with its weight `MTLBuffer`s wired in `MTLResidencySet` across all runs. `compare blood` launches 11 fresh `blood_cpp` processes back-to-back; pinning `9.05 GiB` in short-lived processes triggered macOS Jetsam paging (`decode` collapsed to `2,195 ms`), so we pin only the `494 MiB` state/scratch buffers and let the `8.55 GiB` mmap weights demand-page (adding slight run-to-run jitter `1,549–1,613 ms`).
    3. **Barrier & dispatch granularity across 40 hybrid layers:** Even after removing 239 barriers/token (160 HC + 40 MoE reduce/shexp + 39 post-FFN HC combine), `~600` `MTLBarrierScopeBuffers` remain per token inside a single compute command encoder (with `hc` alone executing 160 small `1–2 MB` dispatches), and `blood_cpp` encodes synchronously on one command buffer pair rather than `llama.cpp`'s multi-CB async pipeline.

---

## Public Functions, Exact Signatures, and Buffer Layouts

All existing `Q4Model`, `Q4Mm`, `Q4Moe`, `Q4HybridPipes`, `Q4AttnPipes`, and `Q4Graph` public APIs from `the source` remain intact and backward-compatible. New or updated public signatures introduced in this job:

### `src/metal_bridge.h` (C FFI)
```c
int32_t bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set);
void    bc_residency_drop(uint64_t queue, uint64_t set);
```
- `bc_map_file` and `bc_map_file_range` now create read-only `mmap` weight buffers with `MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked`.

### `src/metal.blood` (`namespace bcpp`)
```blood
@derive(Copy)
pub struct Residency { priv raw: u64 }

pub fn Gpu.resident(g: Gpu, bufs: [Buf]) needs { GpuSys } fails { GpuError }
pub fn Gpu.residency_open(g: Gpu, bufs: [Buf]) -> Residency needs { GpuSys } fails { GpuError }
pub fn Residency.release(r: Residency, g: Gpu) needs { GpuSys }
```

### `src/q4_graph.blood` (`namespace bcpp`)
```blood
pub fn Q4Graph.forward_chunked_par(mut gr: Q4Graph, tokens: [u32], chunk_size: u32, need_logits: bool) -> Q4StepStats needs { GpuSys, std.sys.Fs, std.tasks.Tasks } fails { GpuError }
pub fn Q4Graph.prefill_prompt_par(mut gr: Q4Graph, tokens: [u32]) -> (u32, u32, u32) needs { GpuSys, std.sys.Fs, std.tasks.Tasks } fails { GpuError }
```
- `Q4Graph.open` pins all non-weight persistent/scratch GPU buffers (`494.4 MiB`) in an `MTLResidencySet` (`gr.rset`) and releases it in `Q4Graph.release`.
- **Buffer layouts (unchanged from `the source`, total non-weight state `494.4 MiB` at `ctx = 8,192`):**
  - `h`, `xn`: `f32 [max_chunk][hc][n_embd]`
  - `gdn_conv_state`, `snap_gdn_conv`: `f32 [n_gdn][3][conv_dim]`
  - `gdn_ssm_state`, `snap_gdn_ssm`: `f32 [n_gdn][v_heads][128][128]`
  - `ple_conv_state`, `snap_ple_conv`: `f32 [9][hc * n_embd]`
  - `attn_caches[0..n_attn]`: `k_cache`/`v_cache` `f16 [kv_heads][ctx_len][256]`, `idx_k_raw` `f32 [ctx_len][128]`, `idx_k_pooled` `f32 [ctx_len/4][128]`
  - `ple_emb`: `f32 [max_chunk][n_embd]`
  - `logits`, `snap_logits`: `f32 [n_vocab]` (single last-token row)
  - `argmax_buf`: `u32` (2-pass partial + final argmax scratch, `256` partial `(val, idx)` pairs + final `u32`)
  - Shared scratch `mix_a` / `mix_b` / `mix_c`: reused across HC gate, PLE, GDN, QSA, and concurrent shared-expert stages.

### `src/q4_run.blood` (`namespace bcpp`)
```blood
pub fn q4_generate_core(model_path: str, prompt_text: str, max_n: u32, ctx_len: u32, sp: SampleParams, raw_mode: bool, effort: Q4Effort, system_text: str, have_system: bool, ignore_eos: bool, json_out: bool) needs { GpuSys, std.sys.Fs, std.sys.Stdio, std.tasks.Tasks } fails { GpuError }
pub fn q4_run_cmd(args: [str]) needs { GpuSys, std.sys.Fs, std.sys.Stdio, std.tasks.Tasks } fails { GpuError }
pub fn q4_logits_cmd(args: [str]) needs { GpuSys, std.sys.Fs, std.sys.Stdio, std.tasks.Tasks } fails { GpuError }
pub fn q4_bench_cmd(args: [str]) needs { GpuSys, std.sys.Fs, std.sys.Stdio, std.tasks.Tasks } fails { GpuError }
```
- `src/main.blood` wraps `bcpp.main` execution in `provide { std.tasks.PoolTasks }` using `.Scheduler` granted in `src/package.blood`, `gate0/package.blood`, `gate1/package.blood`, and `server/package.blood`.

---

## Verification, Test Counts, Worst Errors, and Final Measured GPU Times

### Build & Test Verification
- `bash .job/tests.sh check`: `ok: check` (`EXIT 0`)
- `bash .job/tests.sh build`: `ok: built bcpp.main -> blood_cpp` (`EXIT 0`)
- `bash .job/tests.sh test q4`: **`47 / 47 passed`** (`0 failed, 0 skipped, 0 refused`, `EXIT 0`, 14 s) — zero tolerances loosened, zero `tests/qwen4/vec/` answer sheets modified.

### Reference Sheet Tolerances (All Passing)
- `mm_IQ4_NL_512x64`, `mm_IQ4_NL_2048x260` (`q4_embed_iq4_nl`): `<= 1e-6`
- All 11 `q4_mm_r1_*` and `q4_mm_pre_*` sheets (`F32`, `BF16`, `Q8_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`): `F32/BF16 <= 1e-5`, quantized `<= 2e-4`
- All `q4_moe_*` sheets (routed single-row `r1`, grouped prefill `grp`, shared expert): `<= 2e-4`, exact router top-k IDs
- All `q4_hybrid` / `q4_attn` / `q4_ple` sheets: all passing original tolerances
- `q4_graph` synthetic + real `Qwen4-35B-A3B-UD-IQ1_S`: chunked vs whole `rel_l2 < 2e-3` (real model `1.88e-5`, exact argmax), parallel vs serial `PoolTasks` PLE `0.0` exact match, prompt rollback & multi-window exact match.

### Final Clean 3-Run Release Benchmark (`bash .job/tests.sh compare blood`, alone on machine)

- **Memory:** `state 494.4 MiB (kv+idx 210.0, gdn 62.8+62.8 snap, ple 0.6, scratch 158.0) | weights 8552.8 MiB | live 9049.1 MiB`
- **Run 1:**
  - `load`: `70.443 ms`
  - `prompt`: `512 tok in 1637.655 ms (312.6 tok/s; gpu 1499.189 ms, ssd_emb 21.978 ms, ssd_ple 143.674 ms)`
  - `decode`: `64 tok in 1611.293 ms (39.7 tok/s; gpu 1577.736 ms, ssd_emb 2.748 ms, ssd_ple 15.325 ms, cpu 15.483 ms)`
- **Run 2:**
  - `load`: `142.140 ms`
  - `prompt`: `512 tok in 1668.608 ms (306.8 tok/s; gpu 1495.264 ms, ssd_emb 0.833 ms, ssd_ple 199.925 ms)`
  - `decode`: `64 tok in 1645.007 ms (38.9 tok/s; gpu 1612.543 ms, ssd_emb 2.501 ms, ssd_ple 14.349 ms, cpu 15.613 ms)`
- **Run 3:**
  - `load`: `84.804 ms`
  - `prompt`: `512 tok in 1607.948 ms (318.4 tok/s; gpu 1501.157 ms, ssd_emb 0.708 ms, ssd_ple 133.861 ms)`
  - `decode`: `64 tok in 1663.450 ms (38.4 tok/s; gpu 1612.530 ms, ssd_emb 2.652 ms, ssd_ple 31.099 ms, cpu 17.167 ms)`
- **Profiled single-token GPU breakdown (same build, `--profile`):**
  - `gpu_sum = 25.379 ms`: `hc=4.220ms`, `gdn_mm=6.207ms`, `gdn_kern=1.029ms`, `qsa_mm=2.036ms`, `qsa_kern=0.380ms`, `ple=0.413ms`, `moe_routed=6.584–6.758ms`, `moe_shared=1.393–1.427ms`, `head=2.768–2.904ms`.

---

## Open Questions

1. **Closing the remaining `~8.5 ms/tok` decode gap to `llama.cpp`:**
   - **IQ1/IQ2 MoE decode (`6.58 ms`, 48 GB/s):** Porting `llama.cpp`'s function-constant-specialized `iq1_s` / `iq1_m` / `iq2_*` block-unrolling layout (processing multiple rows per simdgroup with reduced register pressure and zero-bank-conflict LUT access) is the largest single remaining GPU opportunity (`~2.5–3.5 ms/tok`).
   - **Persistent server / warm residency mode:** Adding a persistent `server` mode for `qwen4exp` (matching `llama-server`) would let macOS keep the `8.55 GiB` mapped weight pages hot across requests without short-lived-process page-fault jitter.
   - **Fusing `hc_down_low` + `hc_up_mix` or pre-computing `hc` norms with multi-CB async encoding:** Could trim another `~1.0–1.5 ms/tok` from the 160 small `hc` dispatches and barrier overhead.
2. **Upstream `llama.cpp` `qwen4exp` batched PLE 3-gram divergence:** Prompt 1's `n >= 3` batch vs `s1b1` difference inside `llama.cpp` (reproducing on CPU `-ngl 0`) is worth reporting or checking against newer `llama.cpp` revisions if exact parity with batched `llama-server` is ever required.
