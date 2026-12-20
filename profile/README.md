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
| **[`cairn-posttrain`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain)** | Anti-Cheat Fuzzing, Token-Entropy Diagnostics & Late-2026 RLVR | Pure PyTorch + DuckDB (`2×T4` CLI) | 3-architecture monotonic entropy–accuracy law verified (`Gemma 4 E2B` `83.3%`, `Qwen3.5-2B` `55.6%`, `LFM3-1.7B` `44.4%`); 3-Arm equal-budget RLVR (`GRPO` vs `Dr.GRPO+DAPO+80/20` vs `SAPO+Tree-GRPO`) active | [`TR-2026-02`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain/blob/main/REPORT.md) |

---

## Roadmap

Full milestone specification & status matrix: **[`ROADMAP.md`](https://github.com/Cairn-Artificial-intelligence/.github/blob/main/ROADMAP.md)**

- [x] **`CAIRN-TR-2026-01` (`cairn-arch`):** Equal-FLOPs `50M → 150M` scaling ladder on `FineWeb-Edu` (`TPU v5e-1`, 0 loss spikes).
- [x] **`CAIRN-TR-2026-02` Baseline (`cairn-posttrain`):** 18-task AST + fuzzing anti-cheat harness, DuckDB zero-extra-forward entropy profiler, verified 3-architecture showdown (`Gemma 4 E2B`, `Qwen3.5-2B`, `LFM3-1.7B`).
- [ ] **Phase 1.1 — `Motif-Code-2B` (`CAIRN-TR-2026-02`):** Autonomous 3-Arm RLVR ablation on `Qwen3.5-2B` + held-out fuzz generalization + first weights on `huggingface.co/CairnLab`.
- [ ] **Phase 1.2 — `Motif-Rust-2B/3B` (`cairn-motif-rust`):** Compiler-verified Rust RLVR specialist (`rustc`, `cargo test`, `cargo clippy -D warnings`, zero-`unsafe` reward engine).
- [ ] **Phase 1.3 — `Motif-UI-2B/4B` (`cairn-motif-ui`):** Multimodal React/Tailwind specialist verified via `tsc` + `vite build` + headless Playwright visual/DOM/anti-slop checks.
- [ ] **Phase 2 (`Chord-4B/9B`) → Phase 3 (`Cadenza-35B-A3B`):** Multi-domain hybrid-thinking distillation (`RW-OPD`), TRC/GPU grant applications, fused Pallas/Triton `mHC` kernel, and custom pre-training from scratch.
