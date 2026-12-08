# Community benchmark: Qwen4-35B-A3B with the loop adapter on an RTX 3070 Laptop 16 GB

Measured on 2026-12-07 by ZenSirzechs, with the `strata.exe` command line (not the server). The aim was faster decode and prompt reading
at 128K-256K context on a laptop, with the loop adapter on (core layers 12-27 run three times). Six opt-in switches were written for this
and measured here. They are not in main: they are on the branch
[`perf/gr-iq-fast-decode`](https://github.com/ZenSirzechs/Strata-Red/tree/perf/gr-iq-fast-decode) (`ed6c7ea99`) of the fork
[ZenSirzechs/Strata-Red](https://github.com/ZenSirzechs/Strata-Red). This folder has the results only. Main limits: one machine, one model build, single runs in several rows, and no server or needle tests.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3070 Laptop GPU, 16 GB (sm_86), PCIe gen 3 x16 at most, 100 W maximum power limit; driver 621.40 (CUDA 13.5), WDDM
- CPU and memory: AMD Ryzen 7 5800H (Zen 3, 8 cores, 16 threads), 64 GB DDR4-3200 (63.4 GiB visible); model files on an NVMe SSD
- OS: Windows 11 Pro, build 26300
- Engine 0.1.75.2, source build (MSVC from Visual Studio 18 and CUDA 13.5, the `q4_lite` CMake build for sm_86, no changed build options)
  - "baseline": `f81b5bc73` on the fork. It is the fork's main plus support for the `looped-qwen4-exp-v1` adapter format used here;
    upstream main does not have that commit.
  - "switches": `ed6c7ea99` on the fork branch above, which is `f81b5bc73` plus the six switches. With every switch unset, its output
    tokens and decode speed match the baseline (row A).
- Power: on AC. A script checked the power state before each run, except for the rows marked "helper agent". The laptop's power mode was not recorded.
- Background: other coding sessions were open and sometimes compiled code. GPU runs went one at a time, but the CPU was not idle in every run.

## Model and configuration

- Model source: [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (`IQ3_XXS` GGUF in two shards, 15.5 GB + 21.8 GB), converted to a native-experts pack (`trunk40-GSQ-RCO-IQ3_XXS.gguf`,
  15.1 GB, plus `pack-GSQ-RCO-IQ3_XXS`). 40 layers, 256 experts, 8 routed. The PLE comes from the second shard.
- Loop adapter source: [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (`looped-qwen4-exp-v1` checkpoint, `ckpt_best.safetensors`, step 40, 26.1 M parameters, sparse `mixer_layers: [15, 19, 23, 27]`, `delta_rms_match`, `s_hat_mode: rms_match`, SHA-256 `ba5ee7d8…e20f`), core layers 12-27,
  `--loop-passes 3` (engine support for `looped-qwen4-exp-v1` implemented in Strata Red).
- Expert profiles (40 x 256, 81,944 bytes each):
  - `expert-profile-40x256.bin` (SHA-256 `2d2b771d…292c`): the profile used before. It lists the experts in id order, so it does not rank them by use.
  - `expert-profile-40x256-loop-traced.bin` (SHA-256 `757dd93c…b54d`): built for this report with
    `terminal/tools/make_profile.py --n-layer 40 --n-expert 256 --reorder` from 12 decode routing traces of the loop configuration. The
    traces came from prompts made of repository text (docs, C++, Python and three short chats).
- `--kv int8`, `--prefill 4096`, `--expert-cache auto` (10,240 slots at an 8K cap and 8,190 at a 128K cap; at 128K about 20% of the
  experts are held on the CPU), `--vram-reserve-mib 256`, greedy sampling, no MTP unless a row says so, no vision.
- `--spec 2` without `--mtp` drafts nothing (the log says "drafts accepted 0 of 0"), so every round produces one token.

The full command is in [launch-args.txt](launch-args.txt); the paths are replaced by `MODELS`.

## The switches

| Switch | What it does | Output |
| --- | --- | --- |
| `STRATA_GR_FAST=1` | Faster decode (T=1) kernels for the hyper-connection read: aligned async loads for the down projection, packed DP4A for the up projection | Same tokens; same FP32 summation order |
| `STRATA_IQ_FAST=1` | Faster T=1 kernels for the routed IQ experts (gate/up fused and down) | Same tokens |
| `STRATA_DF_BRANCH=1` | Turns on an existing decode branch (it was measured faster on this card) | Same tokens |
| `STRATA_VERIFY_HYBRID_FAST=1` | Less fixed cost per layer when some experts run on the CPU (hybrid path), the common case at a 128K+ cap | Tokens vary run to run at 128K, with or without the switch (see Limits) |
| `STRATA_PREFILL_GR_FAST=1` | Faster prompt kernels for the hyper-connection read | Same tokens |
| `STRATA_LOOP_PREFILL_FAST=1` | Prompt reading runs the loop core once (one pass), except for the last `STRATA_LOOP_PREFILL_TAIL` tokens (default 1024). It then copies pass 0's KV and GDN state into the other passes. Decode still loops. | **Not exact**: see the quality section |

## Results

Speeds are from the engine's own `decode` and `prefill` lines. Compare numbers only within one block (A to H). Blocks A and B were
measured in the morning on earlier binaries; blocks C to H hours later, on later binaries, sometimes while other code compiled. That is
why, for example, the same switches at an 8K cap give 61.4 tok/s in A and 57.9 in C. Every run starts a fresh process, which loads the model and fills the
expert cache from the profile. Load time is not counted, and no prompt is reused between runs. Medians are given with ranges. Each run is
in [results.json](results.json), together with a short hash of its output tokens.

Prompts:

- chat: 39 tokens, a chat request to write a CSV-parsing Python function ([text](prompt-chat38-text.txt), [ids](prompt-chat38.txt))
- 16K and 64K repeated: the chat prompt repeated to that length (artificial)
- 64K docs: the first 65,536 tokens of `docs/*.md` (files sorted by name) at `f81b5bc73`, plain text with no chat template
- 20K docs: the first 20,000 of those tokens
- held-out: two 2,000-token excerpts wrapped as chat, one from `docs/DETAILS.md` and one from `engine/src/core/expert_source.cpp`. They
  were not used to build the traced profile.

### A. Decode switches at an 8K cap (all experts in VRAM)

| Configuration | New tokens | Runs | Decode tok/s, median (range) | vs baseline |
| --- | ---: | ---: | --- | ---: |
| baseline | 64 | 6 | 52.81 (52.76-52.98) | |
| switches build, all unset | 64 | 3 | 52.81 (52.14-52.89) | 0% |
| `GR_FAST` | 64 | 6 | 56.19 (56.06-56.26) | +6.4% |
| `GR_FAST` + `IQ_FAST` | 64 | 3 | 60.14 (59.98-60.14) | +13.9% |
| `GR_FAST` + `IQ_FAST`, `DF_BRANCH=0` | 256 | 3 | 60.53 (60.53-60.64) | |
| `GR_FAST` + `IQ_FAST` + `DF_BRANCH=1` | 256 | 3 | 61.44 (61.37-61.51) | +1.5% over the row above |

In the 64-token rows every run gave the same tokens. In the 256-token rows the tokens were also the same, on and off. The runs alternated
between the builds.

### B. Other modes on the baseline (8K cap, chat prompt, for comparison)

| Configuration | New tokens | Runs | Decode tok/s | Drafts accepted |
| --- | ---: | ---: | --- | --- |
| loop, no drafter | 64 | 2 | 52.89, 52.96 | |
| loop + MTP `--spec 2` | 64 | 1 | 69.00 | 30 of 33 |
| loop + MTP `--spec 3` | 64 | 1 | 77.45 | 41 of 44 |
| loop, no drafter | 256 | 1 | 53.33 | |
| loop + MTP `--spec 3` | 256 | 1 | 72.94 | 133 of 158 |
| loop + MTP `--spec 4` | 256 | 1 | 64.52 | 121 of 170 |
| no loop adapter | 64 | 1 | 95.11 | |
| no loop adapter, `--suffix-draft 3` | 64 | 1 | 100.76 | 11 of 29 |

MTP was not measured together with the switches.

### C. What a large context cap costs (`GR_FAST` + `IQ_FAST` + `DF_BRANCH`, 128 new tokens, one run each)

| Cap | Prompt | Expert slots | Decode tok/s | Prompt tok/s |
| --- | --- | ---: | --- | --- |
| 8,192 | chat | 10,240 | 57.85 | |
| 32,768 | chat | not recorded | 49.53 | |
| 131,072 | chat | 8,190 | 47.59, 47.42 (two runs) | |
| 32,768 | 16K repeated | not recorded | 47.87 | 1,193.3 |
| 131,072 | 64K repeated | 8,190 | 43.96 | 1,158.5 |

The prompt in the first three rows is the same. A larger cap reserves more KV memory, so fewer experts fit in VRAM. The window then
takes the hybrid path, and its per-layer handoff to the CPU costs more than the longer attention does. The next two rows target that cost.

### D. `STRATA_VERIFY_HYBRID_FAST` at a 128K cap (`GR_FAST` + `IQ_FAST` + `DF_BRANCH`, 512 new tokens)

| Configuration | Prompt | Runs | Decode tok/s, median (range) |
| --- | --- | ---: | --- |
| `VERIFY_HYBRID_FAST=0` | chat | 3 | 49.66 (49.43-49.77) |
| `VERIFY_HYBRID_FAST=1` | chat | 3 | 51.69 (51.58-51.75), +4.1% |
| `VERIFY_HYBRID_FAST=1` + `CPU_LUT4=1` | chat | 3 | 51.74 (51.48-51.89) |
| `VERIFY_HYBRID_FAST=0` | 64K repeated | 1 | 45.81 |
| `VERIFY_HYBRID_FAST=1` + `CPU_LUT4=1` | 64K repeated | 1 | 47.32 |

### E. Traced expert profile (a helper agent's runs, 128K cap)

Four held-out prompts, 256 new tokens each. The traced profile cut CPU handoffs from 18.38 to 4.17 per token (mean of the four prompts),
with no engine change. Its decode speed is part of row G.

### F. Prompt reading

| Configuration | Prompt | Cap | Runs | Prompt time | Prompt tok/s |
| --- | --- | --- | ---: | --- | --- |
| `PREFILL_GR_FAST=0` (with GR/IQ/DF/HYBRID on) | 64K repeated (63,999 read) | 131,072 | 2 | 55.37 s, 55.44 s | 1,155.7, 1,154.5 |
| `PREFILL_GR_FAST=1` | same | 131,072 | 2 | 54.31 s, 54.34 s (-1.9%) | 1,178.3, 1,177.8 |
| build before `LOOP_PREFILL_FAST` (`3f698d393`, + GR/IQ/DF) | 20K docs (19,999 read) | 32,768 | 1 | 17.34 s | 1,153.3 |
| `ed6c7ea99`, `LOOP_PREFILL_FAST` unset | same | 32,768 | 1 | 17.34 s | 1,153.1 |
| `LOOP_PREFILL_FAST=1` | same | 32,768 | 1 | 10.91 s (1.59x) | 1,833.1 |
| `LOOP_PREFILL_FAST` off / on (helper agent) | 32K docs | 65,536 | 1 each | 27.8 s / 16.5 s (1.69x) | |

The two `PREFILL_GR_FAST` settings gave the same 16 tokens. The three 20K runs gave the same 32 tokens.

### G. All six switches and the traced profile, against the default path (128K cap, the same build)

| Prompt | New tokens | Default path: decode tok/s | All switches + traced profile: decode tok/s | Prompt time, default / all |
| --- | ---: | --- | --- | --- |
| held-out docs (1,999 read) | 256 | 42.73, 43.04 | 51.79, 50.90 | 2.31-2.39 s / 2.06-2.10 s |
| held-out C++ (1,999 read) | 256 | 42.94, 42.56 | 50.53, 51.19 | 2.35-2.36 s / 2.28-2.38 s |
| 64K docs (65,535 read) | 128 | 40.50 | 47.60 | 57.85 s (1,132.8 tok/s) / 32.69 s (2,004.5 tok/s) |

On the held-out prompts the median decode went from 42.84 (42.56-43.04) to 51.05 (50.53-51.79) tok/s, **+19%**. After a 64K-token prompt
decode went from 40.50 to 47.60 tok/s (+17.5%), and the prompt was read in 57% of the time. The two columns differ in three ways: the
switches, the profile, and `LOOP_PREFILL_FAST`, which does not compute the prompt exactly.

### H. Tried, no gain

| What | Result |
| --- | --- |
| `STRATA_CPU_LUT4=1` (fork): AVX2 LUT4 copies of the CPU-held IQ3 experts | The kernels are 2.2x faster in a microbenchmark (IQ3_S gate/up 33 -> 74 Gweights/s, 8 threads, bit-exact). End to end at 128K, the first version (transcoding inline) dropped decode from 49.1-49.5 to 42.5 tok/s. The second version (background transcoding) gave 48.6-49.8 against 49.1, which is no change. |
| `STRATA_TOPK_SPLIT=1` (in main) | 128K cap: chat prompt 47.42 -> 45.49 tok/s, 64K prompt 43.96 -> 42.01 (-4%) |
| `--kv k8v4` and `--kv q4_0` instead of `int8` at a 128K cap | They free VRAM for 479 and 958 more expert slots. Decode on the chat prompt: int8 48.82/48.77, k8v4 48.77/49.16, q4_0 49.74/49.21 (+1-2%). Prompt speed at 64K: int8 1,158.0, k8v4 959.8, q4_0 1,008.1 tok/s. q4_0's reply to the 64K repeated prompt turned into unrelated tokens; this was not checked further. |
| Splitting each window's submits (fork) | 8K cap: 58.25 against 58.29 tok/s |

## Quality of `STRATA_LOOP_PREFILL_FAST`

A helper agent ran this check on this machine. The power state was not checked. The prompt was the first 31,744 tokens of the docs text. With the
switch on, all of it but the tail is read with one pass of the core. Then 1,024 more tokens of the same text are fed one at a time through the full
loop, with the correct next token given each time (teacher forcing). The logits at those 1,024 positions are compared with a run that
has the switch off.

| Mode | Mean KL(off ‖ on) | Top-1 agreement with off | Mean next-token NLL |
| --- | --- | --- | --- |
| off (full loop prompt) | 0 (reference; two off runs gave identical logits) | 100% | 1.5518 |
| on, tail 1 | 0.0080 | 97.7% | 1.5611 (+0.6%) |
| on, tail 1024 (default) | 0.0093 | 97.1% | 1.5641 (+0.8%) |

So this is a speed/quality trade: next-token loss is about 0.6-0.8% higher than with the full loop. `GR_FAST`, `IQ_FAST`,
`DF_BRANCH` and `PREFILL_GR_FAST` gave the same tokens on and off (rows A and F). `VERIFY_HYBRID_FAST` could not be checked that way,
because at a 128K cap the tokens change from run to run anyway (see Limits).

## Limits

- One laptop, one model build and one loop-adapter checkpoint. No server, `strata bench` or needle runs. Not tested: 256K prompts, the
  MTP drafter together with the switches, and the no-loop mode with the switches.
- At a 128K cap the output tokens change from run to run, even with the default path. The adaptive tier moves experts between the GPU
  and the CPU at different moments, and the two round differently. So rows D and G cannot be compared token for token.
- The traced profile was built from prompts made of repository text. Prompts unlike that (other languages, prose) may gain less.
- Several rows are single runs (B, C, E, the 64K rows of D and G, and the 20K and 32K rows of F).
- The switches are opt-in. Their code is on the fork branch named at the top. No pull request for them has been opened.
