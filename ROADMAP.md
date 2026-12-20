# Cairn Artificial Intelligence — Research & Product Roadmap

> **Live Portal:** [cairnlab.cv](https://cairnlab.cv) · **Hub:** [huggingface.co/CairnLab](https://huggingface.co/CairnLab) · **Org:** [Cairn-Artificial-intelligence](https://github.com/Cairn-Artificial-intelligence)

Cairn scales models strictly by **verifiable capability per active parameter**, progressing through three distinct tiers: **`Motif`** (`0.5B–4B` domain specialists) → **`Chord`** (`4B–14B` multi-task hybrid-thinking models) → **`Cadenza`** (`30B+ / MoE` custom pre-trained architecture).

Every release follows the same discipline:
1. **Autonomous Reproducible Compute** — all training & evaluation runs execute via versioned CLI/MCP runners (`Kaggle 2×T4 CLI`, `Google Colab MCP/CLI`, `Modal`), never hand-copied ad-hoc notebooks.
2. **Compiler / Browser / Fuzzer Ground Truth** — no synthetic judge-only hype; rewards come from deterministic verifiers (`pytest` + property fuzzing, `rustc`/`cargo test`/`clippy`, headless Playwright DOM + build checks).
3. **Structured Open Reporting** — every phase ships `REPORT.md` + `report.json` + Parquet traces + downloadable Hugging Face weights/GGUFs synced to `cairnlab.cv`.

---

## Phase 0 — Autonomous Multi-Cloud Compute & Open Reporting *(Active)*

- [x] **GitHub Organization & Standalone Repos:** [`cairn-arch`](https://github.com/Cairn-Artificial-intelligence/cairn-arch), [`cairn-posttrain`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain), and [`.github`](https://github.com/Cairn-Artificial-intelligence/.github) (`site_data/lab_index.json` ready for `cairnlab.cv`).
- [x] **Hugging Face Lab Presence:** Organization Card (`CairnLab/README`), trace dataset (`CairnLab/cairn-verifiable-eval-traces`), and Interactive Entropy Explorer Space (`CairnLab/entropy-explorer`).
- [x] **Autonomous Kaggle `2×T4` CLI Runner:** `cairn-posttrain/scripts/kaggle_run.py` (`smoke`, `rlvr`, `eval`, `logs -f`, `pull` via `Kaggle CLI 2.2.5`).
- [ ] **Google Colab CLI + MCP (`WSL2`):** Official `googlecolab/colab-mcp` + `google-colab-cli` wired for autonomous TPU v5e / GPU runs.
- [ ] **Modal Serverless GPU (`L4` / `A10G`):** Native `bf16` runner for fast RLVR & teacher distillation once account review clears.

---

## Phase 1 — `Motif` Family (`0.5B–4B` Compact Domain Specialists)

Compact models designed to run locally (laptop GPU / Ollama / llama.cpp) and beat much larger generalists on strictly verifiable engineering tasks.

### 1.1 `Motif-Code-2B` (`cairn-posttrain` · `CAIRN-TR-2026-02`) — *In Progress*
- **Verified 3-Architecture Baseline (18 Anti-Cheat Tasks, Kaggle `2×T4`):**
  - `google/gemma-4-E2B-it` (`non_thinking @ 1024`): **83.3%** (`15/18`), `0.0%` Anti-Cheat Gap, `MeanH = 0.152`.
  - `Qwen/Qwen3.5-2B` (`non_thinking @ 1024`): **55.6%** (`10/18`), `8.3%` Anti-Cheat Gap, `272.8 tok`, `MeanH = 0.369`.
  - `LiquidAI/LFM3-1.7B` (`non_thinking @ 1024`, `use_cache=False`): **44.4%** (`8/18`), `0.0%` Gap, `MeanH = 0.584`; `thinking @ 2048` regressed to `33.3%` with `44.4%` loop rate.
- **RLVR Ablation (Active):** Equal-budget (`G = 4`, 25 steps on `Qwen/Qwen3.5-2B`) head-to-head:
  1. `Arm 1`: Vanilla GRPO
  2. `Arm 2`: Dr.GRPO + DAPO (Clip-Higher + Dynamic Sampling + Token Loss) + 80/20 High-Entropy Mask
  3. `Arm 3`: SAPO + Equal-Budget Tree-GRPO (`2×2 = 4` leaves forked at peak-entropy token `t*`) + 80/20 Mask
- **Deliverables:** Held-out generalization (`fuzz_seed=2027`), updated `CAIRN-TR-2026-02`, Parquet traces on `CairnLab/cairn-verifiable-eval-traces`, and weights + GGUF at **`CairnLab/motif-code-2b`**.

### 1.2 `Motif-Rust-2B / 3B` (`cairn-motif-rust` · `CAIRN-TR-2026-03`) — *Next Up*
- **Goal:** Compact local Rust engineering model specialized in borrow-checker soundness, lifetimes, traits, iterators, `Result`/error handling, and zero-`unsafe` idiomatic systems code.
- **Deterministic Verifier:** Real `rustc` / `cargo test` + `cargo clippy -- -D warnings` + static `unsafe`/reward-hack AST audit + multi-turn compiler-error self-repair reward.
- **Base Selection:** Equal-budget Rust baseline benchmark of `google/gemma-4-E2B-it` vs `Qwen/Qwen3.5-2B` (and `Qwen3.5-4B` via QLoRA) before choosing the RLVR winner.
- **Training Recipe:** Compiler-filtered SFT warmup + winning RLVR algorithm from `TR-2026-02` (`SAPO` / `Dr.GRPO+DAPO+80/20`).
- **Deliverables:** Open Rust verifier harness (`Cairn-Artificial-intelligence/cairn-motif-rust`), `CAIRN-TR-2026-03`, and **`CairnLab/motif-rust-2b`** (or `motif-rust-3b`) + quantized GGUFs.

### 1.3 `Motif-UI-2B / 4B` (`cairn-motif-ui` · `CAIRN-TR-2026-04`) — *Planned*
- **Goal:** Compact frontend/UI specialist generating production-clean React + Tailwind + HTML/CSS interfaces without generic AI-slop defects.
- **Deterministic Verifier:** `tsc --noEmit` + `vite build` + headless Playwright visual/DOM audit (zero runtime console errors, zero horizontal overflow across mobile/desktop viewports, WCAG contrast checks, structured anti-slop heuristics).
- **Base Selection:** Natively multimodal compact base (`google/gemma-4-E2B-it` or vision-capable `Qwen3.5` class).
- **Deliverables:** Open UI verifier repo (`Cairn-Artificial-intelligence/cairn-motif-ui`), `CAIRN-TR-2026-04`, and **`CairnLab/motif-ui-2b`** / `motif-ui-4b`.

---

## Phase 2 — `Chord` Family (`4B–14B` Multi-Task Hybrid-Thinking Models)

- **Objective:** Consolidate `Motif` domain capabilities (Python, Rust, UI, tool-use, general algorithmic reasoning) into a single hybrid-thinking (`non_thinking` + budget-calibrated `thinking`) model family without catastrophic forgetting or the overthinking cliff.
- **Core Methods:**
  - **Sequential RW-OPD** (Reverse-KL On-Policy Distillation) from frontier teachers into `4B–9B` students.
  - **Multi-Verifier Hybrid RLVR** combining Python fuzzing, Rust `cargo test`/`clippy`, and UI Playwright verifiers with compute-budgeted length rewards.
- **Deliverables:** `CairnLab/chord-4b`, `CairnLab/chord-9b`, and `CAIRN-TR-2026-05`.

---

## Phase 3 — `Cadenza` Family (`30B+ / MoE` Custom Pre-Trained Architecture)

- **Foundation Already Verified (`CAIRN-TR-2026-01`, `cairn-arch`):**
  - `50M MuonH + 4-stream mHC + Engram` (`1.5691 BPB`, `25.1M` active) beat vanilla `150M AdamW` (`1.8916 BPB`, `113.3M` active) at **4.5× fewer active parameters**.
  - Identified the exact engineering bottleneck: unfused 4-stream `mHC` incurs a `3.9×` XLA throughput slowdown on TPU v5e-1.
- **Grant & Compute Gate:** Apply for **Google TPU Research Cloud (TRC)** and open-science GPU grants backed by published `TR-2026-01`..`04`, 3 live downloadable `Motif` models on Hugging Face, and `cairnlab.cv`.
- **Architecture Milestone:** Write a **fused Pallas (TPU) / Triton (GPU) kernel for `mHC` + Sinkhorn-Knopp routing** to recover throughput, combine with `MuonH` + `Engram` O(1) lookup tables + fine-grained MoE, and pre-train **`Cadenza`** from scratch.

---

## Live Status Matrix

| Tier | Model / Project | Repo | Report | Compute | Status |
|---|---|---|---|---|---|
| Pre-train R&D | `cairn-arch` (`50M → 150M`) | [`cairn-arch`](https://github.com/Cairn-Artificial-intelligence/cairn-arch) | `TR-2026-01` | Colab `TPU v5e-1` | **Verified & Published** |
| **Motif** | **`Motif-Code-2B`** | [`cairn-posttrain`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain) | `TR-2026-02` | Kaggle `2×T4` CLI | **Active (3-Arm RLVR)** |
| **Motif** | **`Motif-Rust-2B/3B`** | `cairn-motif-rust` | `TR-2026-03` | Kaggle `2×T4` + Colab | **Next** |
| **Motif** | **`Motif-UI-2B/4B`** | `cairn-motif-ui` | `TR-2026-04` | Kaggle `2×T4` + Modal | **Queued** |
| **Chord** | **`Chord-4B / 9B`** | `cairn-chord` | `TR-2026-05` | Colab / Modal / Grants | **Planned** |
| **Cadenza** | **`Cadenza-35B-A3B`** | `cairn-arch` | `TR-2026-06` | Google TRC / GPU Grants | **Research** |
