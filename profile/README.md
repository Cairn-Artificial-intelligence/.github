<p align="center">
  <img src="assets/cairn-banner.webp" alt="Cairn Artificial Intelligence" width="100%" />
</p>

<h1 align="center">Cairn Artificial Intelligence</h1>

<p align="center">
  <strong>Independent open-science AI lab building compact local models, compiler- and browser-verified post-training tools, and honest benchmarks tested on consumer 4 GB GPUs.</strong>
</p>

<p align="center">
  <a href="https://cairnlab.cv"><img src="https://img.shields.io/badge/Website-cairnlab.cv-111111?style=for-the-badge" alt="Website"></a>
  <a href="https://huggingface.co/CairnLab"><img src="https://img.shields.io/badge/Hugging%20Face-CairnLab-FFD21E?style=for-the-badge&logo=huggingface&logoColor=111111" alt="Hugging Face"></a>
  <a href="https://github.com/Cairn-Artificial-intelligence"><img src="https://img.shields.io/badge/GitHub-Cairn--AI-24292F?style=for-the-badge&logo=github" alt="GitHub"></a>
</p>

---

## How We Work

We build small models meant to run on real home hardware (our reference test laptop has an `NVIDIA RTX 3050 Laptop GPU` with `4 GB VRAM` on Windows 10) instead of chasing leaderboard screenshots on datacenter clusters.

Three practical rules govern every release:
1. **Equal-budget comparisons:** New architectures and RLVR algorithms are tested against tuned baselines under identical FLOPs or rollout counts.
2. **Real hardware & verifier checks:** We verify code with `pytest` + fuzzing, `rustc` + `clippy-driver`, and `tsc` + `Vite 6` + Chrome Playwright, and we track **Windows WDDM Shared GPU Memory** alongside Dedicated VRAM so silent RAM swaps are never mislabeled as full-GPU inference.
3. **Open failure reporting:** Every report includes what broke, what regressed, and when a candidate checkpoint was held back from release.

---

## Model Families

<table>
  <tr>
    <td align="center" width="33%">
      <img src="assets/motif.jpg" width="140" alt="Motif" /><br />
      <strong>Motif</strong><br />
      <sub><code>0.5B – 4B</code> · Local Specialists</sub><br /><br />
      Compact domain-focused models verified with compilers, fuzzers, and headless browsers.<br />
      <em>Published:</em> <code>motif-code-2b-rlvr</code>, <code>motif-rust-3b</code><br />
      <em>In progress:</em> <code>motif-4b</code>
    </td>
    <td align="center" width="33%">
      <img src="assets/chord.jpg" width="140" alt="Chord" /><br />
      <strong>Chord</strong><br />
      <sub><code>4B – 14B</code> · Multi-Domain Reasoning</sub><br /><br />
      Planned multi-task models combining <code>Motif</code> specialists via <code>Sampled OPD</code> / <code>HI-OPD</code> and <code>Dr.GRPO</code> / <code>CIPS</code> RLVR.<br />
      <em>Status:</em> Planned
    </td>
    <td align="center" width="33%">
      <img src="assets/cadenza.jpg" width="140" alt="Cadenza" /><br />
      <strong>Cadenza</strong><br />
      <sub><code>Pre-Training R&amp;D</code> · Custom Architectures</sub><br /><br />
      Research track studying <code>MuonH</code>, 4-stream <code>mHC</code>, <code>Engram</code> O(1) memory, and Elastic Latent Recurrence (<code>K=1..4</code>).<br />
      <em>Status:</em> <code>50M → 150M</code> ablations published
    </td>
  </tr>
</table>

---

## Repositories & Technical Reports

| Repo | Focus | Stack | Latest Verified Result | Report |
|---|---|---|---|---|
| **[`cairn-arch`](https://github.com/Cairn-Artificial-intelligence/cairn-arch)** | Pre-training ablations (`50M → 150M`) + `Cadenza v2` ELR code | Pure JAX / Optax (`TPU v5e`) | `50M MuonH+mHC+Engram` (`1.5691 BPB`) beats `150M AdamW` (`1.8916 BPB`) at 4.5× fewer active params; `MuonH` cuts `150M` loss by `-0.913 nats` (`2.6%` overhead). `Cadenza v2` ELR code passing `10/10` pytest, awaiting TPU compute. | [`TR-2026-01`](https://github.com/Cairn-Artificial-intelligence/cairn-arch/blob/main/REPORT.md) · [`PDF`](https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/papers/CAIRN-TR-2026-01/cairn_tr_2026_01_cadenza_scaling.pdf) · [`DOI`](https://doi.org/10.5281/zenodo.25836167) |
| **[`cairn-posttrain`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain)** | Python anti-cheat fuzzing, token entropy, 3-arm RLVR | PyTorch + DuckDB (`2×T4`) | **On HF ([`motif-code-2b-rlvr`](https://huggingface.co/CairnLab/motif-code-2b-rlvr), Apache-2.0):** `Dr.GRPO+DAPO+80/20` cuts tokens `-33.3%`, lifts Pass/1k tok `+50%` (`3.21`), `3.7×` faster code (`0.87 ms`), `0%` hack/loop, Easy `83.3%`. | [`TR-2026-02`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain/blob/main/REPORT.md) |
| **[`cairn-motif-rust`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust)** | Compiler-verified Rust RLVR + `v2` post-mortem | `rustc + clippy`, `MultiPL-E`, `RustEvo2`, `llama.cpp` | **On HF ([`motif-rust-3b`](https://huggingface.co/CairnLab/motif-rust-3b), `qwen-research`):** Full `156` `MultiPL-E` `68.6%` (`+7.1 pp`), `100%` blind Compile@1; local `RTX 3050m` `Q6_K`: `90.0%` blind Pass@1, `66.7%` Systems Comp, `74.0%` `RustEvo2 (+R1)`, `0.0 MiB` Shared Δ. | [`TR-2026-03`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust/blob/main/REPORT.md) · [`03B PDF`](https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/papers/CAIRN-TR-2026-03B/cairn_tr_2026_03b_rust_postmortem.pdf) · [`DOI`](https://doi.org/10.5281/zenodo.25836788) |
| **[`cairn-motif-ui`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-ui)** | Compiler & headless-browser UI verifier (12 tasks) | `tsc 5.9`, `Vite 6`, Chrome Playwright, WCAG AA | `12/12` reference solutions at `1.0000` (`22/22` pytest). First local `Qwen3.5-4B-Q4_K_M` baseline: `0.0%` raw (`0.2250` reward) → `0.5625` (`+0.3375`, `66.7%` build/WCAG/resp) after `+R1` feedback. | [`TR-2026-04`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-ui/blob/main/REPORT.md) |
| **[`cairn-motif-4b`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-4b)** | Native `<think>` `Motif-4B` (`Qwen/Qwen3.5-4B`, Apache-2.0) | Chunked-logits PyTorch/PEFT, `75/25 <think>`, `OPSD` | `RTX 3050m` `Q4_K_M` gate passed (`8K Q8_0 KV`: `3,709 MiB`, `86.0 MiB` Shared Δ, `51.1 tok/s`). Colab T4 Stage 1 SFT (`40/40`, `232.5 MiB` saved): `33.3% → 50.0%` audited (`-33.1%` eval time). `7/7` pytest clean. | [`TR-2026-05`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-4b/blob/main/REPORT.md) |
| **[`cairn-slate`](https://github.com/Cairn-Artificial-intelligence/cairn-slate)** | Native Rust workbench + `4 GB Laptop Wall` benchmark | Rust 2021 (`1.61 MiB` binary) + `llama.cpp` | `43` probes (`10` GGUFs, `5` archs) + `51` blind Rust tasks: silent WDDM spill on `Qwen3.5-4B Q6_K` (`3.8×`), `2B–3B Q4_K_M` cliff, `Gemma-4-E2B` PLE `2.17 GiB` / `52.4%` Sys, `Dory2.0-4B K=1..4` (`last_loop` avoids `4.95×` prefill spill, `+13.3 pp` ME, `1/12` UI `+R1`). | [`TR-2026-07`](https://github.com/Cairn-Artificial-intelligence/cairn-slate/blob/main/REPORT_4GB_WALL.md) · [`PDF`](https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/papers/CAIRN-TR-2026-07/cairn_tr_2026_07_4gb_laptop_wall.pdf) · [`DOI`](https://doi.org/10.5281/zenodo.25836791) |

---

## Published Assets & Docs

- **Models:** [`CairnLab/motif-rust-3b`](https://huggingface.co/CairnLab/motif-rust-3b) · [`CairnLab/motif-code-2b-rlvr`](https://huggingface.co/CairnLab/motif-code-2b-rlvr)
- **Dataset & Space:** [`CairnLab/cairn-verifiable-eval-traces`](https://huggingface.co/datasets/CairnLab/cairn-verifiable-eval-traces) · [`CairnLab/entropy-explorer`](https://huggingface.co/spaces/CairnLab/entropy-explorer)
- **Roadmap & Site Index:** [`ROADMAP.md`](https://github.com/Cairn-Artificial-intelligence/.github/blob/main/ROADMAP.md) · [`SITE_CONTENT_GUIDE.md`](https://github.com/Cairn-Artificial-intelligence/.github/blob/main/SITE_CONTENT_GUIDE.md) · [`site_data/lab_index.json`](https://github.com/Cairn-Artificial-intelligence/.github/blob/main/site_data/lab_index.json)
