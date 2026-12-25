# Cairn Artificial Intelligence — Roadmap

> **Website:** [cairnlab.cv](https://cairnlab.cv) · **Hugging Face:** [huggingface.co/CairnLab](https://huggingface.co/CairnLab) · **GitHub:** [Cairn-Artificial-intelligence](https://github.com/Cairn-Artificial-intelligence)

Cairn organizes its models in three tiers: **`Motif`** (`0.5B–4B` local specialists), **`Chord`** (`4B–14B` multi-domain reasoning models), and **`Cadenza`** (custom pre-training architectures combining `MuonH`, `mHC`, `Engram`, and elastic latent recurrence).

Every project follows three working rules:
1. **Reproducible CLI compute** — training and evaluation run through scripted runners (`Kaggle 2×T4 CLI`, `Colab WSL2 CLI/MCP`), not ad-hoc notebook copy-paste.
2. **Deterministic ground truth** — rewards and benchmarks come from real compilers, fuzzers, and browsers (`pytest` + fuzzing, `rustc` + `clippy-driver`, `tsc` + `Vite 6` + Chrome Playwright).
3. **Open failure reporting** — each report documents failed runs, hardware spillovers, and regressions alongside positive results.

---

## Phase 0 — Infrastructure & Open Publishing *(Done)*

- [x] **GitHub Organization (7 public repos):** `.github`, `cairn-arch`, `cairn-posttrain`, `cairn-motif-rust`, `cairn-motif-ui`, `cairn-motif-4b`, `cairn-slate`.
- [x] **Hugging Face Hub (`CairnLab`):** Organization card (`CairnLab/README`), two published model repos (`CairnLab/motif-rust-3b`, `CairnLab/motif-code-2b-rlvr`), trace dataset (`CairnLab/cairn-verifiable-eval-traces`), and interactive Space (`CairnLab/entropy-explorer`).
- [x] **Autonomous Cloud Runners:** Kaggle CLI `2.2.5` (`30h/wk 2×T4` GPU, `20h/wk TPU v5e-8`) and Google Colab CLI `0.8.1` + `colab-mcp 1.0.1` via WSL2. Modal account review pending.

---

## Phase 1 — `Motif` Family (`0.5B–4B` Local Specialists)

Small models verified to run on consumer laptop hardware (reference machine: Windows 10, `NVIDIA RTX 3050 Laptop GPU 4 GB VRAM`, tracking both Dedicated VRAM and Windows WDDM Shared GPU spillover).

### 1.1 `Motif-Code-2B-RLVR` (`cairn-posttrain` · `CAIRN-TR-2026-02`) — *Done*
- Published at [`CairnLab/motif-code-2b-rlvr`](https://huggingface.co/CairnLab/motif-code-2b-rlvr) (Apache-2.0 LoRA on `Qwen/Qwen3.5-2B`).
- 18-task AST + fuzzing showdown across `Gemma 4 E2B-it` (`83.3%`), `Qwen3.5-2B` (`55.6%`), and `LFM3-1.7B` (`44.4%` non-thinking / `33.3%` thinking), followed by a 4.2h equal-budget 3-arm RLVR ablation.
- Winning arm **`Dr.GRPO + DAPO + 80/20`**: `50.0%` held-out Pass@1, `83.3%` Easy (`+16.6 pp`), `-33.3%` tokens, `+50%` Pass/1k tokens (`3.21`), `3.7×` faster generated code (`0.87 ms`), `0%` reward hacks/loops.

### 1.2 `Motif-Rust-3B` (`cairn-motif-rust` · `CAIRN-TR-2026-03` & `03B`) — *Done*
- Published at [`CairnLab/motif-rust-3b`](https://huggingface.co/CairnLab/motif-rust-3b) (`Q6_K` `2.36 GiB` default, `Q4_K_M` `1.80 GiB` fast profile, plus archived `v2` ablation; weights inherit `qwen-research` non-commercial license from `Qwen/Qwen2.5-Coder-3B-Instruct`, Cairn code is Apache-2.0).
- Full `156/156` `MultiPL-E humaneval-rs`: **`68.6%`** (`+7.1 pp` over base), blind `[0..29]` **`100.0%` Compile@1 & ClippyClean** (`90.0%` Pass@1 in `Q6_K`). Blind `SYSUSELab/RustEvo2` (`N=50`): **`66.0%` raw / `74.0% +R1`** in `Q6_K`. Blind `Cairn Systems` (`N=21`): `66.7%` Compile@1, `38.1%` ClippyClean, `14.3%` Pass@1. Local `RTX 3050m 4 GB`: `61.4–76.4 tok/s` (`Q6_K`), `3477 MiB` peak, **`0.0 MiB` Shared Δ**.
- Accompanied by [`PAPER_POSTMORTEM.md`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust/blob/main/PAPER_POSTMORTEM.md) (`CAIRN-TR-2026-03B`) analyzing 5 training mistakes and why `v2` (62 self-mined pairs) regressed on `7/8` blind metrics and was not promoted.

### 1.3 `Motif-UI` (`cairn-motif-ui` · `CAIRN-TR-2026-04`) — *Harness Done, Baseline Logged*
- Deterministic `tsc 5.9.3 + Vite 6.4.6 + playwright-core` (local Chrome `145`) verifier across 12 React + TypeScript tasks (`137` assertions, Desktop `1440×900` + Mobile `390×844`, WCAG 2.1 AA, a11y, anti-slop): `12/12` reference solutions at `1.0000`, `6/6` negative detectors verified, `22/22` pytest.
- First local `Qwen3.5-4B-Q4_K_M` baseline (`RTX 3050m 4 GB`): `0.0%` raw Pass@1 (`0.2250` mean reward) jumping `2.5×` to **`0.5625`** (`66.7%` compiling/responsive/WCAG/anti-slop) after 1 turn of deterministic `tsc + Playwright` feedback.
- Next: baseline `google/gemma-4-E2B-it` / `E4B-it` and run UI RLVR on top of `Motif-4B`.

### 1.4 `Motif-4B` Thinking (`cairn-motif-4b` · `CAIRN-TR-2026-05`) — *In Progress*
- Apache-2.0 `Qwen/Qwen3.5-4B` text-only `all-linear` LoRA (`24` GatedDeltaNet + `8` GQA layers), exact 256-token chunked-logits loss (`36×` less logits VRAM for `248K` vocab on T4), `75/25` `<think>` blend (`KodCode-V1-SFT-R1`, `smoltalk2`, `GrandMaster-PRO-MAX [ru]`, blind-disjoint Cairn identity & anti-stub pack), and Stage 2 `OPSD + ROSD`.
- Local `RTX 3050m 4 GB` gate verified (`Q4_K_M 2.553 GiB`: `3,709 MiB` peak at `8K Q8_0 KV`, `86.0 MiB` Shared Δ, `51.1 tok/s` standalone).
- Colab T4 `motif-4b-v2` completed Stage 1 SFT (`40/40` steps, `232.5 MiB` LoRA backed up locally): `33.3%` base → `50.0%` audited blind pass (`-33.1%` eval time, Rust probe fixed, honest RU/EN identity catch led to rubric hardening and `3% → 5%` craft share). Stage 2 `OPSD` validated `10/12` steps before VM reclaim (`--max-ref-chars 3600` fix applied).
- Next: push full 12h Kaggle `2×T4` run (`150` SFT + `20` OPSD steps) once weekly quota resets, then GGUF export, `RTX 3050m` gate, and Hugging Face release.

### 1.5 `Cairn Slate` (`cairn-slate`) — *Done*
- Single-binary **`1.61 MiB`** pure Rust 2021 local AI workbench (`19/19` `cargo test`, `0` clippy warnings): managed `llama-server` CUDA sidecar (`Q8_0` KV @ `8K` + `ngram-simple` speculation), exact per-token Shannon entropy $H_t$, dGPU-isolated Windows WDDM Shared GPU spillover telemetry, `clippy-driver` Verify & Auto-Repair (`135.3 tok/s` with `Motif-Rust-3B Q6_K` on `RTX 3050m 4 GB`), and `cairn.trace.v1` JSONL logging.

---

## Phase 2 — `Chord` Family (`4B–14B` Multi-Domain Models) — *Planned*

- Combine `Motif` domain experts (coding, Rust, UI, Russian/English dialogue, abstention) sharing a single tokenizer using plain **Sampled OPD** / **HI-OPD** (`arXiv:2612.37194`, avoiding brittle router variants that degrade tool-call syntax), followed by compiler/browser RLVR using **Dr.GRPO + DAPO + CIPS** (`arXiv:2612.36549`).
- No `Chord` weights or technical report are published yet.

---

## Phase 3 — `Cadenza` Architecture R&D — *Active Research*

- **`CAIRN-TR-2026-01` (`cairn-arch`, Done):** Equal-FLOPs `50M → 150M` JAX/TPU `v5e-1` ladder on `FineWeb-Edu` (`0` spikes). `MuonH` cut `150M` loss by `-0.913 nats` (`2.6%` overhead); `4-stream mHC + Engram (5× LR)` added `-0.104 nats`; `50M` combined (`1.5691 BPB`, `25.1M` active) beat vanilla `150M AdamW` (`1.8916 BPB`, `113.3M` active). Unfused XLA `mHC` cost `3.9×` wall-clock slowdown — motivating fused Pallas/Triton kernels.
- **`CAIRN-TR-2026-06` (`Cadenza v2`, Code Ready, Queued for Compute):** Implemented Elastic Latent Recurrence (`K=1..4`), zero-init per-loop adapters, checkpointed depth self-distillation, and entropy-guided depth routing (`10/10` JAX pytest passing locally; 5 configs + 4-panel grant chart script ready). Awaiting free TPU capacity or research grants (e.g., VK Cloud «Облако для науки»).

---

## Status Matrix (as of 2026-12-25)

| Area | Project | Repo | Report | Status |
|---|---|---|---|---|
| Pre-train R&D | `MuonH + mHC + Engram` (`50M → 150M`) | [`cairn-arch`](https://github.com/Cairn-Artificial-intelligence/cairn-arch) | `TR-2026-01` | **Done** |
| Pre-train R&D | `Cadenza v2` (ELR `K=1..4` + Depth Distill) | [`cairn-arch`](https://github.com/Cairn-Artificial-intelligence/cairn-arch) | `TR-2026-06` | **Code ready (awaiting TPU)** |
| **Motif** | `Motif-Code-2B-RLVR` | [`cairn-posttrain`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain) | `TR-2026-02` | **Published on HF** |
| **Motif** | `Motif-Rust-3B` (`v1` + `v2` ablation) | [`cairn-motif-rust`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust) | `TR-2026-03` / `03B` | **Published on HF** |
| **Motif** | `Motif-UI` Verifier + Baseline | [`cairn-motif-ui`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-ui) | `TR-2026-04` | **Harness & 4B baseline done** |
| **Motif** | `Motif-4B` Thinking (`Qwen3.5-4B`) | [`cairn-motif-4b`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-4b) | `TR-2026-05` | **Stage 1 done, Kaggle 12h queued** |
| Tooling | `Cairn Slate` (`1.61 MiB` Rust app) | [`cairn-slate`](https://github.com/Cairn-Artificial-intelligence/cairn-slate) | [`README`](https://github.com/Cairn-Artificial-intelligence/cairn-slate/blob/main/README.md) | **Done** |
| **Chord** | `Chord-4B / 9B` | Planned | Planned | **Not started** |
| **Cadenza** | `Cadenza` Custom Pre-Training | `cairn-arch` | Planned | **Grant / compute stage** |
