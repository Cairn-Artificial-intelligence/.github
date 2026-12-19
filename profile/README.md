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
| **[`cairn-posttrain`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain)** | Anti-Cheat Fuzzing, Token-Entropy Diagnostics & Late-2026 RLVR | Pure PyTorch + DuckDB (`2×T4`) | Documented the **1024-token Overthinking Cliff** (`0/18` in thinking@1024), `8.3%` Anti-Cheat Gap on `Qwen3.5-2B`, and clean entropy separation; Staged `LFM3` + 3-Arm RLVR (`GRPO` vs `Dr.GRPO+DAPO+80/20` vs `SAPO+Tree-GRPO`) active | [`TR-2026-02`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain/blob/main/REPORT.md) |

---

## Roadmap

- [x] **`CAIRN-TR-2026-01` (`cairn-arch`):** Equal-FLOPs `50M → 150M` scaling ladder on `FineWeb-Edu` (`TPU v5e-1`, 0 loss spikes).
- [x] **`CAIRN-TR-2026-02` Round 1 (`cairn-posttrain`):** 18-task AST + fuzzing anti-cheat harness, DuckDB zero-extra-forward entropy profiler, Round-1 `Gemma 4 E2B` vs `Qwen3.5-2B` live baseline.
- [ ] **`CAIRN-TR-2026-02` Round 2 (`cairn-posttrain`):** Complete 3-way late-2026 eval (`LFM3-1.7B`, `Qwen3.5-2B`, `Gemma 4 E2B`) + equal-budget 3-Arm RLVR ablation & held-out generalization.
- [ ] **`Motif` First Weight Releases (`huggingface.co/CairnLab`):** `motif-code-2b` (RLVR-hardened Python/Algorithms) → **`motif-rust-1b` / `motif-rust-3b`** (compiler-verified Rust RLVR specialist with `cargo check` / `clippy` / borrow-checker reward engine).
- [ ] **Web Portal (`cairnlab.cv`):** Live research reports, interactive token-entropy heatmaps, and open model cards synced from `site_data/lab_index.json` and `report.json`.
