<p align="center">
  <img src="assets/cairn-banner.webp" alt="Cairn Artificial Intelligence" width="100%" />
</p>

<h1 align="center">Cairn Artificial Intelligence</h1>

<p align="center">
  <strong>Open-science research lab engineering high-density compact architectures, verifiable post-training, and honest empirical benchmarks.</strong>
</p>

<p align="center">
  <a href="https://cairnlab.cv"><img src="https://img.shields.io/badge/Website-cairnlab.cv-111111?style=for-the-badge" alt="Website"></a>
  <a href="https://huggingface.co/CairnLab"><img src="https://img.shields.io/badge/Hugging%20Face-CairnLab-FFD21E?style=for-the-badge&logo=huggingface&logoColor=111111" alt="Hugging Face"></a>
  <a href="https://github.com/Cairn-Artificial-intelligence"><img src="https://img.shields.io/badge/GitHub-Cairn--AI-24292F?style=for-the-badge&logo=github" alt="GitHub"></a>
</p>

---

## Philosophy

Most small language models are scaled down as afterthoughts. At **Cairn**, we treat parameter efficiency, optimization geometry, and anti-cheat verifiable reinforcement learning as first-class research problems.

Every project we publish adheres to three non-negotiable standards:
1. **Equal-Compute & Equal-Rollout Discipline:** New architectures and RLVR algorithms are always benchmarked against strong, tuned baselines under identical FLOPs or rollout budgets.
2. **Zero Silent Failures:** Every technical report ships a dedicated **Failed Experiments & Tradeoffs** section alongside positive results.
3. **Structured Open Reporting:** Every repository maintains both a human-readable `REPORT.md` and a machine-readable `report.json` synced directly to **[cairnlab.cv](https://cairnlab.cv)** and **[huggingface.co/CairnLab](https://huggingface.co/CairnLab)**.

---

## Model Families

Our model lineup scales by structural complexity — from razor-sharp domain specialists to frontier multi-stream reasoning systems:

<table>
  <tr>
    <td align="center" width="33%">
      <img src="assets/motif.jpg" width="140" alt="Motif" /><br />
      <strong>Motif</strong><br />
      <sub><code>0.5B – 3B</code> · Compact Specialists</sub><br /><br />
      High-density domain-targeted models engineered for local inference &amp; zero reward hacking.<br />
      <em>Examples:</em> <code>motif-code-2b</code>, <code>motif-rust-1b</code>, <code>motif-rust-3b</code>
    </td>
    <td align="center" width="33%">
      <img src="assets/chord.jpg" width="140" alt="Chord" /><br />
      <strong>Chord</strong><br />
      <sub><code>4B – 14B</code> · Multi-Task Reasoning</sub><br /><br />
      Hybrid-thinking generalists trained via verifiable RLVR (<code>Dr.GRPO</code> / <code>DAPO</code> / <code>SAPO</code>) &amp; on-policy distillation.
    </td>
    <td align="center" width="33%">
      <img src="assets/cadenza.jpg" width="140" alt="Cadenza" /><br />
      <strong>Cadenza</strong><br />
      <sub><code>30B+ / MoE</code> · Frontier Systems</sub><br /><br />
      Complex multi-stream architectures combining <code>MuonH</code>, manifold-constrained residual routing (<code>mHC</code>), and conditional memory (<code>Engram</code>).
    </td>
  </tr>
</table>

---

## Open Research Tracks & Technical Reports

| Project | Research Track | Stack | Latest Verified Result | Report |
|---|---|---|---|---|
| **[`cairn-arch`](https://github.com/Cairn-Artificial-intelligence/cairn-arch)** | Pre-Training Architecture & Optimizer Scaling (`50M → 150M`) | Pure JAX / Optax (`TPU v5e`) | `50M MuonH+mHC+Engram` (`1.5691 BPB`) beats vanilla `150M AdamW` (`1.8916 BPB`) at **4.5× fewer active params**; `MuonH` cuts `150M` loss by `-0.913 nats` at `2.6%` overhead | [`TR-2026-01`](https://github.com/Cairn-Artificial-intelligence/cairn-arch/blob/main/REPORT.md) |
| **[`cairn-posttrain`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain)** | Anti-Cheat Fuzzing, Token-Entropy Diagnostics & 3-Arm RLVR | PyTorch + DuckDB (`2×T4` CLI) | `Arm 2 (Dr.GRPO+DAPO+80/20)` cuts tokens `-33.3%`, lifts Pass/1k tok `+50%` (`3.21`), `3.7×` faster code, `0%` hack/loop, Easy `83.3%` (`+16.6%`) | [`TR-2026-02`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain/blob/main/REPORT.md) |
| **[`cairn-motif-rust`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust)** | Compiler-Verified Compact Rust Specialist (`Motif-Rust-3B`) + Honest Post-Mortem (`TR-2026-03B`) | `rustc + clippy`, `MultiPL-E`, `RustEvo2`, `llama.cpp CUDA` | **Live on HF ([`CairnLab/motif-rust-3b`](https://huggingface.co/CairnLab/motif-rust-3b)):** Full `156/156` `MultiPL-E` **`68.6%`** (`+7.1 pp`), `100%` Blind Compile@1; local `RTX 3050m 4 GB` **`Q6_K`**: `90.0%` Blind Pass@1, `66.7%` Systems Comp, `74.0%` `RustEvo2 (+R1)`, `0.0 MiB` Shared Δ; honest `v2` ablation & 5-mistake failure paper published | [`TR-2026-03`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust/blob/main/REPORT.md) · [`Post-Mortem`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust/blob/main/PAPER_POSTMORTEM.md) |
| **[`cairn-motif-ui`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-ui)** | Compiler- & Headless-Browser-Verified Frontend Specialist (`Motif-UI-4B`) | `tsc`, `Vite 6`, `playwright-core` (Chrome), WCAG AA | Deterministic verifier + 12-task UI suite (`137` Playwright assertions, Desktop+Mobile overflow, WCAG AA contrast, anti-slop): **`12/12` refs @ `1.00`**, **`6/6` negative detectors**, `22/22` pytest clean | [`TR-2026-04`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-ui/blob/main/REPORT.md) |
| **[`cairn-motif-4b`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-4b)** | Next-Gen Apache-2.0 Thinking Specialist (`Motif-4B` on `Qwen/Qwen3.5-4B`) | `Qwen3.5-4B`, `75/25 <think>` SFT, `OPSD + ROSD`, Anti-Stub Gate | **Live-verified pipeline (`6/6` pytest + 5-source HF streaming `47–100%` accept):** text-only `all-linear` LoRA across `24` GatedDeltaNet + `8` GQA layers, `KodCode-R1 + smoltalk2 + GrandMaster-RU + Cairn Craft`, ROSD reflective OPSD | [`TR-2026-05`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-4b/blob/main/REPORT.md) |
| **[`cairn-slate`](https://github.com/Cairn-Artificial-intelligence/cairn-slate)** | Native Rust Local AI Workbench for `4 GB VRAM` GPUs | Pure Rust 2021 (`1.61 MiB` binary) + `llama.cpp` sidecar | Managed CUDA sidecar (`Q8_0` KV + `ngram-simple`), live Shannon entropy $H_t$, Windows WDDM Shared GPU spillover monitor, 1-click `clippy-driver` Verify & Auto-Repair, `cairn.trace.v1` | [`README`](https://github.com/Cairn-Artificial-intelligence/cairn-slate/blob/main/README.md) |

---

## Roadmap

Full milestone specification & status matrix: **[`ROADMAP.md`](https://github.com/Cairn-Artificial-intelligence/.github/blob/main/ROADMAP.md)**

- [x] **`CAIRN-TR-2026-01` (`cairn-arch`):** Equal-FLOPs `50M → 150M` scaling ladder on `FineWeb-Edu` (`TPU v5e-1`, 0 loss spikes).
- [x] **`CAIRN-TR-2026-02` (`cairn-posttrain`):** 18-task AST + fuzzing anti-cheat harness + 4.2h 3-Arm Equal-Budget RLVR ablation (`Dr.GRPO+DAPO+80/20` winner).
- [x] **Phase 1.2 — `Motif-Rust-3B` (`CAIRN-TR-2026-03` & `03B` Post-Mortem):** Published live on Hugging Face ([`CairnLab/motif-rust-3b`](https://huggingface.co/CairnLab/motif-rust-3b) & [`CairnLab/motif-code-2b-rlvr`](https://huggingface.co/CairnLab/motif-code-2b-rlvr)) alongside our candid post-mortem paper ([`PAPER_POSTMORTEM.md`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust/blob/main/PAPER_POSTMORTEM.md)) documenting `v2`'s small-pool regression and our pivot to native `<think>` bases.
- [ ] **Phase 1.3 — `Motif-4B` Thinking (`Qwen/Qwen3.5-4B`, `CAIRN-TR-2026-04`):** Apache-2.0 native `<think>` base + `10k–30k+` teacher reasoning traces (`75/25` RU/EN + Cairn identity + anti-placeholder) + **`OPSD` (On-Policy Self-Distillation)** + real `tsc + Vite + Chrome Playwright` verifier (harness already verified `22/22` pytest).
- [x] **Local Workbench — `Cairn Slate` (`cairn-slate`):** Single-binary `1.61 MiB` Rust workbench with live $H_t$ entropy, Windows Shared GPU spillover check, and `clippy-driver` auto-repair.
- [ ] **Phase 2 (`Chord-4B/9B`) → Phase 3 (`Cadenza-35B-A3B`):** Multi-domain distillation (`RW-MOPD`), Google TRC grant application, fused Pallas/Triton `mHC` kernel, and custom pre-training from scratch.
