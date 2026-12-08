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
