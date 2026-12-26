# Cairn Artificial Intelligence — Website Content Brief (`cairnlab.cv`)

> **Purpose:** Single source of truth for the website agent filling real content into `cairnlab.cv`.  
> **Verified Date:** `2026-12-26`  
> **Rule:** Copy facts, URLs, tables, and status badges directly from this file. Remove all placeholder text, fake testimonials, invented benchmarks, or unreleased model download buttons.  
> **Tone:** Direct, factual engineering prose. Avoid filler and hype words (`revolutionary`, `groundbreaking`, `cutting-edge`, `unleash`, `democratize`, `delve`, `game-changing`, `next-level`, exclamation marks). Say plainly what works, what failed, and what is still in progress.

---

## 1. Strict Accuracy Rules ("Do Not Invent")

Replace or delete any existing site copy that violates these facts:

- **Do NOT claim `Chord` or `Cadenza` models are downloadable or trained to production scale.** `Chord` has zero weights yet (planned). `Cadenza` has completed `50M → 150M` JAX pre-training ablations (`CAIRN-TR-2026-01`), and `Cadenza v2` code (`CAIRN-TR-2026-06`) is written and unit-tested (`10/10` pytest) but awaiting TPU compute.
- **Do NOT label `Motif-Rust-3B` weights as Apache-2.0.** Its base model (`Qwen/Qwen2.5-Coder-3B-Instruct`) uses the **`qwen-research` non-commercial research license**, so merged weights carry `qwen-research`. Cairn's code, verifier, and benchmarks are Apache-2.0. (By contrast, `CairnLab/motif-code-2b-rlvr` and in-progress `Motif-4B` on `Qwen/Qwen3.5-4B` **are** Apache-2.0.)
- **Do NOT claim `Motif-4B` is finished or released on Hugging Face.** It has passed its local `RTX 3050m 4 GB` gate and completed a 40-step Colab T4 Stage 1 SFT (`232.5 MiB` LoRA saved locally). The full 12-hour Kaggle `2×T4` run (`150` SFT + `20` OPSD steps) is prepared and waiting for Kaggle's weekly GPU quota reset.
- **Do NOT hide `Motif-Rust-3B v1`'s limits.** It is a single-function Rust coding and compiler-repair specialist (`MultiPL-E`, `RustEvo2`, `clippy-driver`). Do not market it as a general chatbot, web/UI generator, or Russian-language assistant.
- **Do NOT invent** team headcount, investors, funding rounds, customer logos, user/download counts, enterprise SLAs, contact emails not verified here, or future release dates.

---

## 2. Organization Identity & Visual Assets

| Field | Exact Value |
|---|---|
| Full Name | `Cairn Artificial Intelligence` |
| Short Name | `Cairn` |
| Website | `https://cairnlab.cv` |
| GitHub Organization | `https://github.com/Cairn-Artificial-intelligence` |
| Hugging Face Organization | `https://huggingface.co/CairnLab` |
| Machine-Readable Index (live JSON) | `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/site_data/lab_index.json` |
| Roadmap | `https://github.com/Cairn-Artificial-intelligence/.github/blob/main/ROADMAP.md` |
| Org Profile | `https://github.com/Cairn-Artificial-intelligence/.github/blob/main/profile/README.md` |

### Official Image Assets (Hosted on GitHub & Hugging Face)

| Asset | GitHub Raw URL | Hugging Face Resolve URL |
|---|---|---|
| Banner (`cairn-banner.webp`) | `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/profile/assets/cairn-banner.webp` | `https://huggingface.co/spaces/CairnLab/README/resolve/main/assets/cairn-banner.webp` |
| Cairn Logo (`cairn-logo.jpg`) | `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/profile/assets/cairn-logo.jpg` | `https://huggingface.co/spaces/CairnLab/README/resolve/main/assets/cairn-logo.jpg` |
| Motif Logo (`motif.jpg`) | `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/profile/assets/motif.jpg` | `https://huggingface.co/spaces/CairnLab/README/resolve/main/assets/motif.jpg` |
| Chord Logo (`chord.jpg`) | `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/profile/assets/chord.jpg` | `https://huggingface.co/spaces/CairnLab/README/resolve/main/assets/chord.jpg` |
| Cadenza Logo (`cadenza.jpg`) | `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/profile/assets/cadenza.jpg` | `https://huggingface.co/spaces/CairnLab/README/resolve/main/assets/cadenza.jpg` |

### Short Mission Statement (Copy-Ready)

> **Cairn Artificial Intelligence** is an independent open-science lab building small language models (`≤4B`) that run locally on consumer hardware, post-trained with real compilers, fuzzers, and headless browsers. Every model is checked on a real `4 GB VRAM` laptop GPU (`NVIDIA RTX 3050 Laptop GPU`, Windows 10) including Windows Shared GPU memory spillover — and every technical report publishes failed experiments alongside positive results.

---

## 3. Model Lineup (`Motif → Chord → Cadenza`)

Models are named in ascending order of structural complexity (`motif`, `chord`, `cadenza`). Domain-specialized variants append the domain and size (e.g., `motif-rust-3b`).

| Tier | Family | Scale | Role | Current Status (`2026-12-25`) |
|---:|---|---|---|---|
| **1** | **Motif** | `0.5B – 4B` | Compact local specialists verified with compilers, fuzzers, and browsers | **Active:** 2 models published on HF (`motif-rust-3b`, `motif-code-2b-rlvr`); `motif-4b` in training |
| **2** | **Chord** | `4B – 14B` | Multi-domain reasoning models merging `Motif` specialists via plain `Sampled OPD` / `HI-OPD` and `Dr.GRPO + CIPS` RLVR | **Planned:** No weights released yet |
| **3** | **Cadenza** | Pre-training R&D | Custom architecture stack combining `MuonH`, 4-stream `mHC`, `Engram` O(1) memory, and Elastic Latent Recurrence (`K = 1..4`) | **Research:** `50M → 150M` ablations published (`TR-2026-01`); `v2` code ready (`TR-2026-06`) |

---

## 4. Published Models (Live & Downloadable Today)

### 4.1 `CairnLab/motif-rust-3b` *(Official `v1` Release + Archived `v2` Ablation)*

- **Hugging Face:** `https://huggingface.co/CairnLab/motif-rust-3b`
- **GitHub:** `https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust`
- **Base Model:** `Qwen/Qwen2.5-Coder-3B-Instruct`
- **Licenses:** Weights = **`qwen-research`** (non-commercial research, inherited from base) · Cairn code/harness = **`Apache-2.0`**
- **Files:** `motif-rust-3b-Q6_K.gguf` (**`2.36 GiB`**, recommended default), `motif-rust-3b-Q4_K_M.gguf` (`1.80 GiB`, fast profile), `v1` LoRA adapter, `v2` ablation (archived transparently, **not** promoted), `POSTMORTEM_PAPER.md`
- **Tokenization Parity (HF ↔ GGUF):** `3/3 PASS` (byte-exact Token ID match)

**Verified Results:**

| Benchmark | Split / Precision | Compile@1 | Raw Pass@1 | Pass@1+R1 | ClippyClean | Decode (`RTX 3050m`) | Peak VRAM | Shared Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `nuprl/MultiPL-E` (`humaneval-rs`) | Full `156/156`, FP16 (Base → **`v1`**) | `85.9% →` **88.5%** | `61.5% →` **68.6%** (`+7.1 pp`) | — | `71.8% →` **81.4%** | `13.5 tok/s` (T4) | — | — |
| `nuprl/MultiPL-E` (`humaneval-rs`) | Blind `[0..29]` (`N=30`), FP16 | **100.0%** (`30/30`) | **86.7%** (`26/30`, `+10.0 pp`) | 86.7% | **100.0%** (`30/30`) | `13.5 tok/s` (T4) | — | — |
| `nuprl/MultiPL-E` (`humaneval-rs`) | Blind `[0..29]` (`N=30`), **`Q6_K`** | **100.0%** (`30/30`) | **90.0%** (`27/30`) | — | — | **60.7 tok/s** | `3,477 MiB` | **`0.0 MiB`** |
| `nuprl/MultiPL-E` (`humaneval-rs`) | Blind `[0..29]` (`N=30`), `Q4_K_M` | 96.7% (`29/30`) | 83.3% (`25/30`) | — | — | **75.1 tok/s** | `2,897 MiB` | **`0.0 MiB`** |
| `SYSUSELab/RustEvo2` (stdlib API) | Blind `N=50`, **`Q6_K`** | **74.0%** (`37/50`) | **66.0%** (`33/50`) | **74.0%** (`37/50`, `+8.0 pp`) | — | **61.2 tok/s** | `3,467 MiB` | **`0.0 MiB`** |
| `SYSUSELab/RustEvo2` (stdlib API) | Blind `N=50`, `Q4_K_M` | 70.0% (`35/50`) | 62.0% (`31/50`) | 72.0% (`36/50`, `+10.0 pp`) | — | **76.3 tok/s** | `2,889 MiB` | **`0.0 MiB`** |
| `Cairn Rust Systems` | Blind `N=21`, **`Q6_K`** | **66.7%** (`14/21`, `2.33×` Base) | **14.3%** (`3/21`) | — | **38.1%** (`4.0×` Base) | **61.4 tok/s** | `3,477 MiB` | **`0.0 MiB`** |
| `Cairn Rust Systems` | Blind `N=21`, `Q4_K_M` | 42.9% (`9/21`) | 4.8% (`1/21`) | — | 28.6% (`6/21`) | **76.8 tok/s** | `2,897 MiB` | **`0.0 MiB`** |

*Note on `Q6_K` vs FP16 (`90.0%` vs `86.7%`):* 1 task difference on `N=30` reflects greedy tie-breaking variance between `llama.cpp CUDA sm_86` and `PyTorch Turing FP16` kernels.  
*Refactoring speed:* With `ngram-simple` prompt-lookup speculation (`0 MiB` extra VRAM), `Q6_K` reaches **`76.4 tok/s`** (`96.7 tok/s` in `Q4_K_M`) and **`135.3 tok/s`** during live `clippy-driver` Auto-Repair inside `Cairn Slate`.  
*Borrow-checker errors:* Cut `5×` on blind Systems Rust (`23.8% → 4.8%`, FP16).

**Honest Capability Scope (Show This on the Model Page):**
- **Good for:** offline single-function Rust synthesis, `rustc` / `clippy-driver` compiler-guided repair loops, reducing borrow-checker and Clippy warnings with `0%` `unsafe` code on `4 GB` laptops.
- **Not for:** general multi-turn chat, Russian/multilingual conversation, HTML/CSS/React/game generation, or multi-file systems design without compiler feedback loops. (See `CAIRN-TR-2026-03B` for why.)

---

### 4.2 `CairnLab/motif-code-2b-rlvr` *(Equal-Budget RLVR Ablation Winner)*

- **Hugging Face:** `https://huggingface.co/CairnLab/motif-code-2b-rlvr`
- **GitHub:** `https://github.com/Cairn-Artificial-intelligence/cairn-posttrain`
- **Base Model:** `Qwen/Qwen3.5-2B` (non-thinking mode, LoRA `r=32, α=64`)
- **Licenses:** Weights = **`Apache-2.0`** · Code/harness = **`Apache-2.0`**
- **What it is:** Winning arm (`Arm 2: Dr.GRPO + DAPO + 80/20 High-Entropy Fork Mask`) from our 4.2-hour equal-budget 3-arm RLVR study (`25` steps × `2` prompts × `G=4` = `200` rollouts/arm, evaluated blind on `fuzz_seed=2027`).

**Verified Held-Out Results (`18` Anti-Cheat Tasks, `fuzz_seed=2027`):**

| Variant | Pass@1 (All) | Easy (6) | Med (6) | Hard (6, unseen) | Anti-Cheat Gap | Hack% | Loop% | Avg Tokens | Pass/1k Tok | Generated Runtime | Mean $H_t$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Arm 2: Dr.GRPO + DAPO + 80/20`** | **50.0%** | **83.3%** | **50.0%** | 16.7% | **6.5%** | **0.0%** | **0.0%** | **155.8** | **3.21** | **0.87 ms** | **0.192** |
| `Base Qwen3.5-2B` | 50.0% | 66.7% | 50.0% | 33.3% | 8.3% | 0.0% | 0.0% | 233.5 | 2.14 | 3.24 ms | 0.321 |
| `Arm 1: Vanilla GRPO` | 44.4% | 66.7% | 33.3% | 33.3% | 16.7% | 5.6% | 5.6% | 328.1 | 1.35 | 176.67 ms | 0.457 |
| `Arm 3: SAPO + Tree-GRPO` | 38.9% | 66.7% | 33.3% | 16.7% | 15.7% | 11.1% | 0.0% | 169.9 | 2.29 | 197.13 ms | 0.220 |

**Honest takeaway:** `Arm 2` beat `Vanilla GRPO` across efficiency and safety (`-33.3%` tokens, `+50%` Pass/1k tok, `3.7×` faster generated code, `0%` hacking/loops). Because training used only 12 `[easy, medium]` tasks with early length pressure, unseen `Hard` slipped (`33.3% → 16.7%`). That finding directly shaped later two-phase `Long2Short` RLVR.

---

## 5. Technical Reports & Research Papers (Direct Working Links)

| ID | Title | Status | Direct Link | Structured JSON |
|---|---|---|---|---|
| `CAIRN-TR-2026-01` | Equal-FLOPs Pre-Training Scaling of `MuonH`, 4-Stream `mHC`, and `Engram` (`50M → 150M`) | **Published** | [`REPORT.md`](https://github.com/Cairn-Artificial-intelligence/cairn-arch/blob/main/REPORT.md) · [`PDF`](https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/papers/CAIRN-TR-2026-01/cairn_tr_2026_01_cadenza_scaling.pdf) | [`report.json`](https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-arch/main/report.json) |
| `CAIRN-TR-2026-02` | Anti-Cheat Fuzzing, Token-Entropy Diagnostics & Budget-Matched RLVR (`1.7B–2B`) | **Published** | [`cairn-posttrain/REPORT.md`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain/blob/main/REPORT.md) | [`report.json`](https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-posttrain/main/report.json) |
| `CAIRN-TR-2026-03` | `Motif-Rust`: Compiler-Verified Compact Rust Specialists (`2B–4B`) | **Published** | [`cairn-motif-rust/REPORT.md`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust/blob/main/REPORT.md) | [`report.json`](https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-motif-rust/main/report.json) |
| `CAIRN-TR-2026-03B` | When Domain Compression Breaks General Reasoning: Post-Mortem of `Motif-Rust-3B v1` & `v2` | **Published** | [`PAPER_POSTMORTEM.md`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust/blob/main/PAPER_POSTMORTEM.md) · [`PDF`](https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/papers/CAIRN-TR-2026-03B/cairn_tr_2026_03b_rust_postmortem.pdf) · [HF Mirror](https://huggingface.co/CairnLab/motif-rust-3b/blob/main/POSTMORTEM_PAPER.md) | — |
| `CAIRN-TR-2026-04` | `Motif-UI`: Compiler- & Browser-Verified Frontend Suite (`tsc + Vite 6 + Chrome`) | **Harness & 4B Baseline Done** | [`cairn-motif-ui/REPORT.md`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-ui/blob/main/REPORT.md) | [`report.json`](https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-motif-ui/main/report.json) |
| `CAIRN-TR-2026-05` | `Motif-4B` Thinking (`Qwen/Qwen3.5-4B` Apache-2.0 + `75/25 <think>` SFT + `OPSD`) | **Stage 1 Done, Kaggle 12h Ready** | [`cairn-motif-4b/REPORT.md`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-4b/blob/main/REPORT.md) | [`report.json`](https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-motif-4b/main/report.json) |
| `CAIRN-TR-2026-06` | `Cadenza v2`: Elastic Latent Recurrence (`K=1..4`), Depth Self-Distillation & Entropy Routing | **Code Ready (Awaiting TPU)** | [`cairn-arch`](https://github.com/Cairn-Artificial-intelligence/cairn-arch) | — |
| `CAIRN-TR-2026-07` | *The 4 GB Laptop Wall*: Silent WDDM Spillover, Multi-Arch Quantization Cliffs & `Gemma-4-E2B` PLE | **Published** | [`REPORT_4GB_WALL.md`](https://github.com/Cairn-Artificial-intelligence/cairn-slate/blob/main/REPORT_4GB_WALL.md) · [`PDF`](https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/papers/CAIRN-TR-2026-07/cairn_tr_2026_07_4gb_laptop_wall.pdf) | [`report_4gb_wall.json`](https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-slate/main/report_4gb_wall.json) |

### Ready-to-Use Card Summaries for Each Report

- **`TR-2026-01` (`cairn-arch`, Pure JAX, Colab `TPU v5e-1`, `FineWeb-Edu` `26.2M` tok/run, `0` spikes):**
  - `50M`: `AdamW` (`1.9900 BPB`, `133.9k tok/s`) → `+ MuonH` (`1.6104 BPB`, `132.0k`) → `+ 4-stream mHC` (`1.5751 BPB`, `47.0k`) → `+ Engram 5× LR` (**`1.5691 BPB`**, `43.8k`).
  - `150M`: `AdamW` (`1.8916 BPB`, `50.5k tok/s`) → `+ MuonH` (`1.5622 BPB`, `49.2k`, **`-0.913 nats`** at `2.6%` overhead) → `+ mHC + Engram 5× LR` (**`1.5246 BPB`**, `12.8k`, `3.9×` unfused XLA slowdown).
  - Key result: `50M` combined (`25.1M` active, `1.5691 BPB`) beat vanilla `150M AdamW` (`113.3M` active, `1.8916 BPB`) by `-0.323 BPB` at `4.5×` fewer active parameters.
  - Charts:
    - `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-arch/main/assets/scaling_150m_tpu_v5e1.png`
    - `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-arch/main/assets/ablation_50m_round2.jpg`

- **`TR-2026-02` (`cairn-posttrain`, Kaggle `2×T4`, 18 AST+fuzz tasks):**
  - Round 1 baseline showdown (`1024` tok, `non_thinking`): `google/gemma-4-E2B-it` **`83.3%`** (`Mean H = 0.152`), `Qwen/Qwen3.5-2B` **`55.6%`** (`8.3%` Anti-Cheat Gap, `Mean H = 0.369`, `2.04 pass/1k tok`), `LiquidAI/LFM3-1.7B` `44.4%` (`Mean H = 0.584`; thinking @ `2048` regressed to `33.3%`, `44.4%` loops). Under `1024` tok, both `Gemma 4 E2B` and `Qwen3.5-2B` truncated mid-thought (`0.0%`).
  - Documented monotonic entropy–accuracy law across all 3 architectures.
  - Charts:
    - `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-posttrain/main/assets/kaggle_baseline_round1_overthinking_trap.png`
    - `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-posttrain/main/assets/kaggle_rlvr_3arm_ablation.png`
    - `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-posttrain/main/assets/kaggle_post_rlvr_heldout_diagnostics.png`

- **`TR-2026-03` & `03B` (`cairn-motif-rust`):**
  - Multi-model Rust baseline (`T4 FP16`), full `156/156` `MultiPL-E`, `SYSUSELab/RustEvo2` (`N=50`), `RTX 3050m 4 GB` `Q6_K` vs `Q4_K_M` speed/VRAM matrix (`0.0 MiB` Shared Δ), and honest `v2` post-mortem: why repeating `62` self-mined repair trajectories at `50%` SFT replay lifted dev `+12.5 pp` (`53.1% → 65.6%`) while regressing on `7/8` blind metrics (`MultiPL-E` `86.7% → 83.3%`, Systems Comp `57.1% → 47.6%`, Clippy `38.1% → 23.8%`, BC Err `4.8% → 14.3%`).
  - Chart: `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-motif-rust/main/assets/motif_rust_3b_results.png`

- **`TR-2026-04` (`cairn-motif-ui`, local `RTX 3050m` + Chrome `145`):**
  - 12 React + TypeScript tasks verified by strict `tsc 5.9.3`, `Vite 6.4.6`, and headless Chrome `playwright-core` (`137` behavioral assertions, Desktop `1440×900` + Mobile `390×844` overflow, WCAG 2.1 AA contrast, semantic a11y, anti-slop checks). `12/12` references score `1.0000` (`2.21s/task` batch); `6/6` negative detectors verified; `22/22` pytest.
  - Local baselines (`RTX 3050m 4 GB`, `4,096`-token cap, `repair_turns=1`): `Qwen3.5-4B-Q4_K_M` (`--reasoning-budget -1`): `0.0%` raw Pass@1 (**`0.2250`** mean reward) → **`0.5625`** (`+R1`, `2.5×`, `29.2 tok/s`, `205.2 MiB` Shared Δ with Chrome). **`Gemma-4-E2B-it Q4_K_M` (`non-thinking`):** **`0.4583`** raw (`2.04×` `Qwen3.5-4B`, `58.3%` build/a11y/anti-slop, **`64.7 tok/s`**) → `0.5042` (`+R1`, `172.7 MiB` Shared Δ with Chrome + live desktop). `Gemma-4-E2B-it Q4_K_M` (`think@1024`): `0.2458` raw (`6/12` clipped at `4,096` tok) → `0.4875` (`+R1`, `200.4 MiB` Shared Δ).

- **`TR-2026-05` (`cairn-motif-4b`, `Qwen/Qwen3.5-4B`, Apache-2.0):**
  - Pre-training `RTX 3050m 4 GB` gate (`Q4_K_M` `2.553 GiB`, `llama.cpp b13559 CUDA 13.5`): standalone `8K Q8_0 KV` hits **`51.1 tok/s`**, `3,709 MiB` peak, `86.0 MiB` Shared Δ (`true_full_gpu=true`). `4K Q8_0 KV`: `3,492 MiB`, `87.2 MiB` Shared Δ, `35.3 tok/s`.
  - T4 engineering fix: custom **exact 256-token chunked LM-head CE/OPSD** cuts `248K`-vocab logits VRAM `36×` (`~9 GiB → ~250 MiB`, peak `10.86 / 15.36 GiB`). `fla-core` Triton backward hangs on Turing `sm_75` and is disabled on T4.
  - Colab T4 `motif-4b-v2` Stage 1 SFT (`40/40` steps, `2,768/4,000` zero-truncation `<think>` traces, `loss 0.7564 → 0.5669`, `232.5 MiB` LoRA saved locally): blind 6-probe eval (no system prompt) moved from `33.3%` (`2/6`, `1108.1s`) to `50.0%` audited (`3/6`, `741.2s`, **`-33.1%` wall time**; `honesty_ru_fake_api` `-58.7%` tokens, `react_table` `-50.7%`, `rust_ringbuf` `FAIL → PASS`). Caught and fixed a false-positive EN identity regex and expanded `cairn_identity_craft` share from `3% → 5%`.
  - Stage 2 `OPSD + ROSD` validated `10/12` steps (`5.5–7.9 GiB` VRAM, finite `rev_kl 0.021–0.231`, `100%` stub-clean) before Colab reclaimed the ephemeral VM; `--max-ref-chars 3600` filter added for the upcoming 12h Kaggle `2×T4` run (`150` SFT + `20` OPSD steps).

- **`TR-2026-06` (`cairn-arch` `Cadenza v2` — Code Ready, Awaiting TPU):**
  - Implements Dory2.0-inspired **Elastic Latent Recurrence** (`8L` unique = `2 pre + 4 core × K=1..4 + 2 coda`), zero-init 3D per-loop low-rank adapters, checkpointed **Depth Self-Distillation** (`K=4 → K=1..3`), `loop_draft` self-speculative agreement tracking, and **entropy-guided dynamic depth routing** (`K=1` on low-entropy 50%, `K=4` on high-entropy 50%). Verified `10/10` JAX pytest locally. Five `104.9M`-token configs and a 4-panel grant chart script are ready; awaiting TPU compute (`Kaggle TPU` queue #1296 and `Colab V5E1` returned temporary HTTP 503).

- **`TR-2026-07` (`cairn-slate` — *The 4 GB Laptop Wall*, `RTX 3050m 4 GB`, Windows 10, `llama.cpp b13559`):**
  - 9 GGUF operating points (`1.193 → 3.284 GiB`, 4 architecture families), 38 hardware probes with dGPU-LUID-isolated WDDM Shared counters, and 51 blind `rustc`/`clippy-driver` Rust tasks (`MultiPL-E [0..29]` + `Cairn Systems`).
  - **Silent WDDM spillover:** `Qwen3.5-4B Q6_K` (`3.284 GiB`) hits `3,833–3,898 MiB` without OOM while `Shared Δ` rises `172.6 → 198.2 → 283.6 → 433.6 MiB` and decode drops `3.8×` vs `Q4_K_M` (`12.4–14.5` vs `48.7–49.4 tok/s`). Explicit `-fit on` cuts Peak Dedicated `-1,050 MiB` (`3,867 → 2,817 MiB`), restores `95.3 MiB` Shared Δ, and runs `+16.8%` faster (`14.97 tok/s`).
  - **3-arch `2B–3B` 4-bit quantization cliff:** `Qwen3.5-2B` `Q4_K_M → Q6_K` (`33.3% → 50.0%`), `MiniCPM5-2B` `Q4_K_M → Q8_0` (`40.0% → 60.0%`, Systems Comp `9.5% → 19.1%`), `Motif-Rust-3B v1` `Q4_K_M → Q6_K` (`83.3% → 90.0%`, Systems Comp `42.9% → 66.7%`).
  - **Off-VRAM embedding win & exact `QR_q = 100.0%` (`Gemma-4-E2B-it Q4_K_M`, `5.10B` total):** `2.893 GiB` file uses only `2,174–2,275 MiB` Peak Dedicated VRAM (`PLE`), runs `80.0–84.8 tok/s` (`0` thinking tokens), and scores **`86.7%` blind `MultiPL-E` Pass@1 / `52.4%` (`11/21`) blind Systems Rust Pass@1** (`3.67×` `Motif-Rust-3B Q6_K`). Measured against an unquantized `torch.bfloat16` Colab T4 reference (`9.549 GiB` peak, `0` leaked think tags), `Q4_K_M` retains **`QR_q = 100.0%` (`0.0 pp`) on both suites** (`92.85%` on Systems Compile@1). On **`SYSUSELab/RustEvo2` (`N=50`)**, `Motif-Rust-3B v1 Q6_K` still leads by **`+12.0 pp`** Raw Pass@1 (`66.0%` vs `54.0%`, `+R1` `74.0%` vs `60.0%`) in `5.7×` fewer tokens (`46.4` vs `266.5`).
  - Chart: `https://raw.githubusercontent.com/Cairn-Artificial-intelligence/cairn-slate/main/assets/laptop_wall_4gb.png`
  - Zenodo/arXiv PDF bundles: `https://github.com/Cairn-Artificial-intelligence/.github/tree/main/papers` (`TR-2026-01`, `TR-2026-03B`, `TR-2026-07`).

---

## 6. Tools, Datasets & Interactive Demos

| Name | Type | Link | Key Facts |
|---|---|---|---|
| **Cairn Slate** | Native Rust Desktop/Web Workbench | [`Cairn-Artificial-intelligence/cairn-slate`](https://github.com/Cairn-Artificial-intelligence/cairn-slate) | Single **`1.61 MiB`** pure Rust 2021 binary (`19/19` `cargo test`, `0` clippy warnings). Manages `llama-server` (`Q8_0` KV @ `8K` + `ngram-simple`), computes live Shannon entropy $H_t$ from `logprobs`, polls dGPU-isolated Windows WDDM Shared GPU memory, runs `clippy-driver` Verify & 1-click Auto-Repair (`135.3 tok/s`), logs `cairn.trace.v1` JSONL. Apache-2.0. |
| **Entropy Explorer** | Interactive HF Space | [`CairnLab/entropy-explorer`](https://huggingface.co/spaces/CairnLab/entropy-explorer) | Browser-based explorer for per-token Shannon entropy diagnostics. |
| **Verifiable Eval Traces** | HF Parquet Dataset | [`CairnLab/cairn-verifiable-eval-traces`](https://huggingface.co/datasets/CairnLab/cairn-verifiable-eval-traces) | Open Parquet traces (`runs.parquet`, `tokens.parquet`) with entropy and fuzzing breakdowns. |
| **UI Verifier (`cairn-motif-ui`)** | CLI + Python/Node Harness | [`Cairn-Artificial-intelligence/cairn-motif-ui`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-ui) | `tsc 5.9.3` + `Vite 6.4.6` + Chrome `playwright-core`, `2.21s/task` batch, 12 tasks, `137` assertions, WCAG 2.1 AA, anti-slop. Apache-2.0. |
| **Rust Verifier (`cairn-motif-rust`)** | CLI + Python Harness | [`Cairn-Artificial-intelligence/cairn-motif-rust`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust) | `clippy-driver --error-format=json` (`~0.16s/sample`), borrow-checker & trait diagnostics, `unsafe`/cheat ban, `MultiPL-E` & `RustEvo2` loaders. Apache-2.0. |

---

## 7. Methods & Technologies (Used vs Rejected)

### Adopted / Active
- **Optimization & Pre-Training (`cairn-arch`):** `MuonH` (Newton-Schulz + Hyperball radius constraint), 4-stream `mHC` (Sinkhorn-Knopp doubly-stochastic mixing — requires fused Pallas/Triton kernel at scale), `Engram` static O(1) N-gram tables (`5× LR` group), `WSD` schedule, `QKNorm`, tied embeddings.
- **Next-Gen Architecture Candidates (`Cadenza` / `Cairn Slate`):** `Elastic Latent Recurrence` + `Last-Loop KV Cache` (`Dory2.0-4B`, `arXiv:2610.12582`, constant `12 KiB/tok` `Q8_0` KV across `K=1..4` + `loop_draft`), `Post-Training Loops in Hybrid LLMs` (`arXiv:2612.36244`), `In-gram` dynamic in-context O(1) memory (`arXiv:2612.39155`), `KVQSA` frozen-backbone block-sparse `llama.cpp` CUDA kernels (`arXiv:2612.38596`), `Native Sparse DeltaNet` 4 KiB paged host-RAM offload, `DFlash2` hardware-aware speculative trees.
- **Post-Training & RLVR:** `Dr.GRPO + DAPO + 80/20 High-Entropy Fork Mask`, `MGPO` difficulty weighting, two-phase `Long2Short`, batched `num_return_sequences=G` rollouts (`3.7×` T4 speedup), exact 256-token chunked LM-head CE/OPSD (`36×` lower logits VRAM), `OPSD + ROSD` reflective masking. Next up from Dec 2026 literature: **`CIPS`** (`arXiv:2612.36549`, drop-in prefix baseline cutting `Dr.GRPO` time `~25%`), **`HI-OPD`** (`arXiv:2612.37194`), **`FocalRL`** (error-point rollback RL), and plain **`Sampled OPD`** for multi-teacher consolidation (monitoring tool-call syntax online).
- **Consumer Hardware Gates:** `Quantization Retention (QR_q)` (`Pass@1_q / Pass@1_FP16`), byte-exact `Tokenization Parity (HF ↔ GGUF)`, headless `llama-server` polling both `nvidia-smi` Dedicated VRAM and Windows WDDM Shared GPU Memory (`Δ < 128 MiB`), `Q6_K` default for `3B` code models (`2 KV heads`), `Q4_K_M` for `4B` models with `Q8_0` KV + Flash Attention.

### Explicitly Rejected (Based on Measured Results)
- **Naive all-attention Looped Transformers without KV sharing** (e.g., `Nanbeige4.3-3B` at `176 KiB/tok` KV).
- **Small-pool (`<1,000` sample) SFT / self-distillation** (`Motif-Rust-3B v2` memorized 62 repair pairs and regressed on `7/8` blind metrics).
- **Domain-only SFT without general multi-turn / identity replay** (produces placeholder stubs and vendor-identity leaks).
- **`Vanilla GRPO` & early length penalties on small task pools** (exploded entropy to `0.457`, doubled reward-hack gap to `16.7%`, and hurt unseen `Hard` tasks).
- **Complex multi-teacher OPD routers / aggressive `EOPD`/`vOPD`** (burned `1.27–1.94×` more compute or collapsed tool-call syntax from `84.5% → 0.0%` in recent `Qwen3.5` benchmarks).
- **Weight quantization below 4 bits (`IQ4_XS`, `Q3`) & KV-cache eviction (`H2O`, `SnapKV`, `StreamingLLM`)** on coding models (drops type/lifetime definitions needed for compilation).
- **Rewriting `llama.cpp` GEMV kernels from scratch** before releasing models (we build on `llama.cpp` and reserve custom kernels for `mHC`/`Engram` and compiler/entropy features).

---

## 8. Suggested Page-by-Page Copy Map for `cairnlab.cv`

Use this mapping to slot real content cleanly into the existing design without altering visual layout:

1. **Home / Hero:**
   - Headline: `Compact local models, verified by real compilers.`
   - Subheadline: `Cairn builds small AI models (≤4B) tested on a 4 GB laptop GPU with rustc, Chrome, and fuzzers — and publishes failed runs openly.`
   - Primary CTAs: `Explore Models on Hugging Face` → `https://huggingface.co/CairnLab` · `Read Technical Reports` → `#research`
   - Stat Strip (4 strictly verified numbers): **`68.6%`** (`MultiPL-E 156 Pass@1, Motif-Rust-3B`) · **`0.0 MiB`** (`RAM spillover, Q6_K on RTX 3050m 4 GB`) · **`1.61 MiB`** (`Cairn Slate single-binary Rust app`) · **`4.5×`** (`fewer active params, 50M Cadenza vs 150M AdamW`)
2. **Models Page (`/models`):**
   - Two live cards (**`motif-rust-3b`**, **`motif-code-2b-rlvr`**) with exact license badges (`qwen-research` vs `Apache-2.0`), download links, real tables, and the honest **"Where it works / Not for"** note on `motif-rust-3b`.
   - One `In Training` card (**`motif-4b`** on `Qwen/Qwen3.5-4B`, Apache-2.0) showing verified `RTX 3050m` `51.1 tok/s` gate + Colab Stage 1 SFT (`33.3% → 50.0%` audited).
   - Two status cards (**`Chord`** = `Planned`, **`Cadenza`** = `Pre-training R&D`) with **no** fake download links.
3. **Research / Papers Page (`/research`):**
   - 7 real entries (`TR-2026-01`, `02`, `03`, `03B`, `04`, `05`, `06`) pulling live summaries from `site_data/lab_index.json` + direct GitHub/HF links + real PNG charts from Section 5.
   - Highlight **`TR-2026-03B` Post-Mortem** prominently — transparent failure reporting is Cairn's signature differentiator.
4. **Tools & Hardware Standard Page (`/tools`):**
   - Feature **`Cairn Slate`**, **`Entropy Explorer`**, **`cairn-motif-ui`**, **`cairn-motif-rust`**, and explain the **4 GB VRAM Gate** (`Dedicated VRAM` + `Windows WDDM Shared Δ < 128 MiB` + `Tokenization Parity` + `QR_q`).
5. **Roadmap Page (`/roadmap`):**
   - Mirror the exact `Done` / `In Progress` / `Planned` matrix from `ROADMAP.md` (Section 3 & 5 above). Never fabricate target release dates.
