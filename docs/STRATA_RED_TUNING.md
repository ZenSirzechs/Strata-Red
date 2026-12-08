# Strata Red — Optimization & Tuning Log (RTX 3070 Laptop / Zen 3)

A record of everything tried, measured, kept, and reverted on `ZenSirzechs/Strata-Red` for `Qwen4-35B-A3B` with the `loop_adapter`.

## Hardware & Target Setup

- **GPU:** NVIDIA GeForce RTX 3070 Laptop GPU (16 GB GDDR6, `sm_86`, 100 W, CUDA 13.5, WDDM)
- **CPU / RAM:** AMD Ryzen 7 5800H (Zen 3, 8 cores / 16 threads), 64 GB DDR4-3200
- **Model:** [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (`IQ3_XXS` native-experts pack, 40 layers, 256 experts, 8 routed)
- **Loop Adapter:** [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (`looped-qwen4-exp-v1`, step 180 `ckpt_best.safetensors`, core layers `12–27`, 3 passes = 72 effective layer executions/token, `delta_rms_match=true`)
- **Runtime Settings:** `--kv int8 --kv-grow --max-context 262144 --expert-cache auto --prefill 4096 --vram-reserve-mib 256`

---

## Summary Results

| Metric | Before | After | Delta |
|---|---:|---:|---:|
| **Looped Decode (3 passes, 111K+ ctx)** | `41.16 tok/s` | **`47.04–47.4 tok/s`** | **+14.3% to +15.2%** |
| **Looped Prefill (`STRATA_LOOP_PREFILL_FAST=1`)** | `1,142 tok/s` | **`2,047.77 tok/s`** | **+79.3%** |
| **Single-Pass Decode (`enable_thinking=false`)** | — | **`97.5 tok/s`** (`77.4 tok/s` e2e) | — |
| **Warm Startup (`session is up`)** | `13.65s` | **`13.12s`** | **-0.53s** |
| **Expert Cache Slots (262K max ctx)** | `9,706` | **`9,711`** (`99.6–99.7%` hit) | **+5 slots** |

---

## 1. What Worked & Was Kept

### Rebase + Opt-In Decode/Prefill Switches
- Rebased onto upstream `0.1.76` (`7f7dda380`) + merged 15 open PRs (`#8399`, `#8435`, `#8516`, `#8517`, `#8518`, `#8527`, `#8528`, `#8603`, `#8617`, `#8655`, `#8679`, `#8684`, `#8691`, `#8693`, `#8725`).
- Enabled switches in [strata-gsq-rco-iq3_xxs-loop.json](file:///E:/AI/models/strata-q4-lite/strata-gsq-rco-iq3_xxs-loop.json):
  - `STRATA_GR_FAST=1` (`gr_down_q8_decode_kernel`, `gr_up_q8_decode_kernel`)
  - `STRATA_IQ_FAST=1` (`native_gu_iq_decode_kernel`, `native_down_iq_decode_kernel` for `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`)
  - `STRATA_DF_BRANCH=1`
  - `STRATA_VERIFY_HYBRID_FAST=1`
  - `STRATA_PREFILL_GR_FAST=1`
  - `STRATA_LOOP_PREFILL_FAST=1` (1-pass prefill on `[0, n - tail)` + full 3-pass loop on the last `STRATA_LOOP_PREFILL_TAIL` tokens, default `1024`; full 3-pass decode)

### Slim Single-Tier Build (`STRATA_X86_TIER=avx2`) & Compiler Flags
- Added `-DSTRATA_X86_TIER=avx|avx2|avx512` across [CMakeLists.txt](file:///E:/AI/Strata/engine/CMakeLists.txt), [quant.cmake](file:///E:/AI/Strata/engine/cmake/backends/quant.cmake), [cpu.cmake](file:///E:/AI/Strata/engine/cmake/backends/cpu.cmake), [dispatch.cpp](file:///E:/AI/Strata/engine/src/quant/dispatch.cpp), [sk_dispatch.cpp](file:///E:/AI/Strata/engine/src/quant/sk_dispatch.cpp), [tq_cpu.cpp](file:///E:/AI/Strata/engine/src/kernels/cpu/tq_cpu.cpp), and [tier_stubs.cpp](file:///E:/AI/Strata/engine/src/kernels/cpu/tier_stubs.cpp).
- Compiles only the `avx2` CPU tier, skips unused AVX1 and AVX-512 translation units, removes runtime `sk_dispatch` table branching, and unlocks global Zen 3 flags across all host C++ code:
  - Compiler/Linker: `clang-cl` + `lld-link` (`q4_lite`, `sm_86`)
  - Host C/C++ flags: `/MD /clang:-O3 /Ob2 /DNDEBUG /clang:-march=znver3 /clang:-mtune=znver3 /clang:-fvectorize /clang:-fslp-vectorize /clang:-funroll-loops`
  - Linker flags: `/OPT:REF /OPT:ICF`
  - CUDA flags: `--extra-device-vectorization -Xcompiler=/arch:AVX2` (prefill libs `strata_pf_own` / `strata_pf_fp4` already use `--use_fast_math`; `strata_kernels` keeps exact FP math)

### `loop_adapter.cu` Vectorization & Batched Slab Upload
- **`dd3bf2f90`**: Vectorized `lora_proj_a_f32_kernel` (`float4` loads) and `lora_proj_b_add_kernel` (`__shared__ float s_tmp[128]` + `float4` loads on `b_eff`, preserving `r = 0..rank-1` summation order).
- **`433c27525`**: Replaced 730 individual `cudaMalloc` + synchronous `cudaMemcpy` calls in `LoopAdapterStore` with 32 MiB device slabs + batched `cudaMemcpy`, freeing VRAM fragmentation for `+5` expert cache slots (`9,706 -> 9,711`).

### Startup Flags
- `--pcie-frac 0.18`: Skips the 4-pass startup PCIe probe (`0.87s` saved; `6.7 GB/s` measured on this system).
- `STRATA_PREFILL_WARM=0`: Skips the `0.77s` upfront BF16/FP16 GEMM warmup (warms lazily on first prefill).
- Warm `session is up` time dropped from `13.65s` to `13.12s`.

---

## 2. What Was Tested & Reverted / Skipped

| Experiment | Result | Decision |
|---|---|---|
| **Fused 4-CTA `mixer_delta_rms_combine_kernel`** (`cb3ccac07`) | `46.5 tok/s` vs `47.3 tok/s` (`-0.8 tok/s`). Launching only `hc=4` CTAs on a 40-SM GPU to read 4 MB `mix_b` per mixer lost to cuBLAS `M=1` spreading across all 40 SMs. | **Reverted** (`170f32b63`) |
| **1-warp/row `kquant_warp_rows_kernel`** (`STRATA_KQ_WARP=1` in `native_mmvq.cu`) | `53.82 tok/s` (`1189.2 ms`) vs `53.93 tok/s` (`1186.7 ms`) on 64-token full-VRAM decode. `Q5_K`/`Q6_K`/`Q4_K` at `n_in=2048` are already DRAM-bandwidth-bound under 4-warp/row. | **Reverted** |
| **Global `/clang:-march=native`** (without `STRATA_X86_TIER`) | Broke multi-tier x86 `#error` guards (`act_avx.cpp`, `dot_avx.cpp`) and `dot_avx512.cpp` feature checks on Zen 3. | **Replaced** by `STRATA_X86_TIER=avx2` + `znver3` |
| **`/clang:-ffp-contract=fast` & `--use_fast_math` on `strata_kernels`** | Alters floating-point contraction / rounding (`__fadd_rn` / oracle parity). | **Skipped** (exact math preserved) |
| **CUDA Graphs in `verify.cpp`** | Already active (`Verifier::capture` uses `cudaStreamBeginCapture` / `cudaGraphLaunch`, `20.2 ms` capture time). | **Already present** |
| **`--mtp` (`mtp-rt` on disk)** | Intentionally not enabled yet to keep `T=1` decode and prose quality independent of draft-layer acceptance. | **Deferred** |

---

## 3. Nsight Systems (`nsys`) Bottleneck Profile (32-Token Looped Decode)

Top GPU consumers on `T=1` 3-pass looped decode (`2,304` effective layer passes):
- **Dense projections (`native_mmvq.cu`):** ~**35.2%** of GPU time (`Q5_K` 12.8%, `Q8_0` 9.6%, `Q6_K` 7.1%, `IQ4_XS` 3.4%, `Q4_K` 2.3%)
- **Routed IQ experts (`STRATA_IQ_FAST` `dp4a`):** ~**14%+** (`IQ3_S`, `IQ2_S`, `IQ2_XS`, etc.)
- **Hyper-connection GR (`STRATA_GR_FAST`):** **12.1%** (`gr_down_q8_decode_kernel` 6.7%, `gr_up_q8_decode_kernel` 5.4%)
- **CPU expert sync spins (`wait_flag_ge` / `wait_copy_i32`):** **4.6%**
- **`loop_adapter` kernels:** **< 0.8%** each

Conclusion: `T=1` looped decode without MTP is solidly bound by GDDR6 / PCIe memory bandwidth across 72 effective layer passes per token.

---

## 4. Long-Context Quality Check (111K Tokens)

- Tested `STRATA_LOOP_PREFILL_FAST=1` (default `STRATA_LOOP_PREFILL_TAIL=1024`) on a 111K-token novel/planning transcript:
  - Accurately audited structural changes between an earlier 13-chapter draft and a new plan across 111K tokens.
  - Retrieved exact buried needle **`7.41E+25`** from Ch 8 and disambiguated all three attempts across Ch 6 and Ch 8.
- **Note:** `STRATA_LOOP_PREFILL_TAIL` can be raised (e.g. `2048` or `4096`) in config `"env"` for coding tasks where more recent context should run full 3-pass prefill.
- **Optional untested switch for 111K+ QSA:** `STRATA_SELECT_LONG=1` (multi-CTA bit-exact QSA block scoring/top-k past `65,536` tokens; opt-in on `sm_86`).

---

## 5. Next Leads (measured 2026-12-08)

All runs: `strata.exe` greedy `--tokens ... --max-new N`, the config's args and env (`--spec 2 --suffix-draft 0`), short prompt, so short context. Numbers are from one run each; repeat runs of the same setting moved by about 1 tok/s.

| Setting | Looped decode | Notes |
|---|---:|---|
| 262K max ctx (as configured) | `54.8–55.7 tok/s` | 9,711 of 10,240 experts resident: the doorbell graph |
| 32K max ctx | `56.4 tok/s` | 10,198 resident: still the doorbell graph |
| 8K max ctx | **`61.7–62.0 tok/s`** | 10,240 resident: the zero-doorbell graph |
| 8K max ctx, `STRATA_VERIFY_ALL_RESIDENT=0` | `55.8 tok/s` | Same residency, doorbell graph forced |
| 262K, `--mtp mtp-rt --spec 2` (code prompt, 256 tokens) | **`68.3–70.1 tok/s`** | 85.5–91.0% of drafts accepted, 1.85–1.90 tokens per round, +538 MiB VRAM |
| 262K, `--mtp mtp-rt --spec 3` | `71.0 tok/s` | 63.3% accepted, 2.25 tokens per round |
| 262K, `STRATA_VERIFY_DEVICE_HITS=0 STRATA_VERIFY_DEVICE_PLAN=1` | `55.0 tok/s` | No gain; the greedy output differed from the default run at token 3 |
| 262K, `--prefill 1024` or `2048` | `56.1` / `55.8 tok/s` | Free VRAM before the expert cache unchanged (11.12 GiB) |

Findings:
- **The doorbell graph costs 1.85 ms per token (10.6%) with zero CPU experts.** The 8K pair above isolates it: same residency, same context, only the graph differs. At the target contexts (111K–262K) the elastic K/V always takes slots from the expert cache, so decode always runs the doorbell graph. A graph that skips a layer's miss handling when the device finds every routed expert resident (for example a CUDA conditional IF node on a device flag) would recover most of this at every context length. Not built.
- **MTP works with the loop.** On a code prompt it is +24% to +29%. The greedy output matched the plain run for the first 185–215 tokens, then took a different near-tie token. The 2-token window is not bit-identical to the 1-token window. Not yet measured on prose, thinking, or long context.
- **262K max context holds 0.75 GiB more VRAM before the expert cache than 8K** (11.12 vs 11.87 GiB free). Only 0.14 GiB of that is the K/V's initial cells, and the prefill chunk size is not the cause. Source not found yet.

## 6. Doorbell Graph Work (2026-12-08, uncommitted)

Where the doorbell graph lost time (nsys, 64 tokens, 8K context, all experts resident, doorbell forced against the zero-doorbell graph): 1.68 ms of extra GPU time per token. About 1.06 ms was the per-step waits for the host (`wait_flag_ge`, `wait_copy_i32`). About 0.5 ms was the PCIe-share kernels (`fetch_blobs`, `rebase_ptrs`, empty grouped launches), which ran even with no misses.

| Looped decode, 256 tokens, greedy | 262K config | 8K, doorbell forced | Output |
|---|---:|---:|---|
| Default (host plans every step, `--pcie-frac 0.18`) | `54.8–55.7 tok/s` | `55.1 tok/s` | reference |
| `STRATA_VERIFY_DEVICE_HITS=1 --pcie-frac 0` | `57.1–57.3 tok/s` | `57.2 tok/s` | identical |
| + `STRATA_VERIFY_HITS_SKIP=1` (new: per-step slots, no wait on all-hit steps, fused routing and finish kernels) | **`59.1 tok/s`** | `59.4 tok/s` | identical |
| + `STRATA_VERIFY_HITS_SHARED_AUX=1` (new: shared gate and router in one GEMV) | **`59.6 tok/s`** | `59.8 tok/s` | identical |
| Zero-doorbell graph (every expert resident) | — | `61.1 tok/s` | its own rounding |

- `STRATA_VERIFY_HITS_SKIP=1` without the fused kernels only gave `57.2 → 57.9 tok/s`: the waits were short (6.8 µs on average); the launch count was the cost.
- The new switches are opt-in; with them unset the launches are unchanged.

## 7. Other Measurements (2026-12-08)

- **CPU vs PCIe for expert misses** (looped decode, expert cache cut to 6,891 slots so 0.58 experts per layer step miss): all misses on the CPU (`--pcie-frac 0`) `53.1 tok/s`, about 34 µs of CPU work per expert, mostly hidden behind the GPU. All misses over PCIe (`--pcie-frac 1`) `43.7 tok/s`, about 127 µs per expert, which the GPU waits for. For decode the CPU is the better place for misses.
- **Serving overhead:** decode through the HTTP server measured client-side matches the engine (`97–99 tok/s` single-pass, `55.3–55.8 tok/s` looped). Sampling costs nothing measurable. The cost is short-prompt prefill: a new ~30-token prompt takes `0.38–0.53 s` to the first token, and a repeated one `0.06 s` (prompt cache).
- **Startup** (engine alone, `13.9 s` to "session is up", every stage serial): CUDA init `0.8 s`, token embedding `2.2 s` (CPU-bound), loop adapter `1.2 s`, dense weights `2.0 s`, PLE and head `0.9 s`, expert arena into RAM `3.7 s` (disk, `3.2 GiB/s`), expert cache allocation `1.0 s`, VRAM fill `1.9 s` (PCIe, `6 GB/s`).
- **`STRATA_FAST_START=1` (new, opt-in, uncommitted):** the expert arena read and the loop adapter load run on workers right after the token embedding. The loop adapter's upload uses its own stream beside the dense load. The VRAM fill starts as experts land. PLE's random-read probe is skipped when it would only warn. Same 9,711 slots, same decode output and speed. Time to "session is up":

  | File cache | Default | Fast start |
  |---|---:|---:|
  | Mostly cold | `14.5–14.9 s` | `11.3–11.8 s` (first pass) |
  | Warm, 3 alternating pairs | `11.39 / 11.62 / 12.07 s` | **`10.38 / 10.39 / 10.41 s`** |

  The last 2.7 s are still serial (expert cache allocation `1.0 s`, VRAM fill `1.7 s`). Sizing the cache early estimated 10,240 slots against the 9,711 measured, so the late sizing stays. The gap is about the same unexplained ~0.75 GiB as at 262K context above.
- **Short prompts, `STRATA_PROMPT_WIDE=1` (new, opt-in, uncommitted):** the server reads a fresh prompt through windows of up to 8 tokens even with `--suffix-draft 0`. Without it the window is 2 tokens (`--spec 2`), and the wide windows came only with suffix drafting on. Decode is unchanged. Time to first token for a fresh ~25-token prompt, 4 requests each:

  | | Single-pass | Looped |
  |---|---:|---:|
  | Default | `0.35 s` | `0.58 s` |
  | `STRATA_PROMPT_WIDE=1` | **`0.24 s`** | **`0.38 s`** |

  Greedy output matched the default for the first ~40 tokens, then took a different near-tie token. The 8-token window rounds differently from the 2-token one.
- **Expert swapping at 110K context** (looped decode, 1,024 tokens, the 262K config; traced with the new `STRATA_TRACE_SWAPS=FILE`): the K/V took 1,527 slots, so 8,184 of 10,240 experts were in VRAM, and 0.08 experts per layer step ran on the CPU. 435 experts were swapped in over 1,024 tokens. None was evicted again and none came in twice. 107 evicted experts came back a median of ~130 tokens later, which is drift, not ping-pong. With the swap tier off (`--adapt-swaps 0`) the CPU experts doubled (0.09 → 0.15 per layer step), but decode was the same (`49.1` vs `48.8 tok/s`). At this hit rate the swap tier neither helps nor hurts.
- **CPU expert threads under heavy offload** (expert cache cut to 3,000 slots, `--pcie-frac 0`, 2.1 CPU experts per layer step, looped decode): `--pool-workers 1 / 3 / 7 / 14` give `28.2 / 36.7 / 44.1 / 39.0 tok/s`, with CPU time per token of `18.7 / 10.2 / 5.8 / 6.5 ms`. Seven workers read the expert weights at about 30 GB/s; that figure is estimated from an average blob of about 1.2 MB. A plain AVX2 read test on this laptop peaks at `44.4 GB/s` with 4 threads and settles at about `40 GB/s` with 8–16. One worker is compute-bound (about 10 GB/s against `27.8 GB/s` for a plain single-thread read). Seven workers, one per physical core, are close to the memory ceiling. The SMT siblings (14 workers) are slower.
- **RAM copy of the experts:** all 10,240 experts stay in pinned RAM.

## 8. Ported Switches, Measured (2026-12-09)

Base: the 262K config with `STRATA_VERIFY_DEVICE_HITS=1 STRATA_VERIFY_HITS_SKIP=1 STRATA_VERIFY_HITS_SHARED_AUX=1 --pcie-frac 0`, on AC power. A video call and YouTube were running on the iGPU, so differences of about 1–2 tok/s at long context are within noise. "Output" compares the md5 of the greedy tokens against the base run of the same group.

| Switch (source) | Where | Result | Output | Verdict |
|---|---|---:|---|---|
| `STRATA_ATTN_PF=1` (mainline #8778) | decode 256 tok / 110K | `59.13 → 59.90` / `50.9 → 51.45 tok/s` | identical (short) | keep, small |
| `STRATA_KV_ELASTIC_IDX=1` (ours) | startup slots / decode | 9,711 → **10,146 slots**; `59.5 → 60.0`, `50.9 → 51.6 tok/s` at 110K; growth to 110K OK | different (more experts on the GPU) | keep; 94 slots short of all-resident |
| both | 262K short / 110K | `59.99` / `51.27 tok/s` | — | keep |
| `STRATA_HC_Q8_UP32=1` (#8778) | decode | `56.39 tok/s` (−4.6%) | different | reject |
| `STRATA_GR_DOWN_NOSPILL=1` (#8832) | decode (T=1) | `59.12` (no change) | identical | only for multi-token windows |
| `STRATA_PROMPT_ATTN_G8=1` (fork 0f6ab716d, reimplemented) | 32K prefill | `2,000–2,058 → 2,100 tok/s` | identical | keep, small |
| `STRATA_UC_SWZ=1` (#8778) | 32K prefill | `→ 2,124 tok/s` | identical | keep, small |
| `STRATA_I8_MMA=1` (#8778) | 32K prefill | `2,086 tok/s` | different | skip |
| #8804 defaults (`PF_HC_REGION`, `PF_FUSE_COMBINE_WRITE`, `PF_FUSE_INJECT`) | 32K prefill | on `2,000–2,058`, off `2,033–2,049` | output changes on/off (repeated) | reverted |
| `STRATA_Q8_HOIST` / `STRATA_Q8_V70` / `STRATA_MMVQ_IL_86Q` / `STRATA_GR_DOWN_NOSPILL` with `STRATA_PROMPT_WIDE=1` | server, fresh ~55-token prompt | `0.34–0.39 s` / `0.49–0.54 s` for every variant | — | no gain for prompt reads |

- **Reproducibility:** at 110K context two identical base runs gave different greedy tokens (same speed, `50.90` vs `50.96 tok/s`). The same held for two identical server runs. Which experts run on the CPU or the GPU changes with timing (adaptive tier, elastic K/V), and the two round differently. Short bench runs at 262K stay reproducible (`d_base` = `d_base2`). Check parity with short bench runs only.
- **LoRA fixes** (fork PR #16, 709d298dd, PR #13, PR #8, PR #7) only change checkpoints with `lora_rank > 0`. Ours has rank 0; it loads and runs as before.
- **ManifoldKV** (mainline #8855) is staged on branch `stage/pr8855-manifoldkv` and not built or measured yet. VRAM holds copies, and `release()` does nothing on Windows.
