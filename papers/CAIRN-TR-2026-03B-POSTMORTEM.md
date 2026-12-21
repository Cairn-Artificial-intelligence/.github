# When Domain Compression Breaks General Reasoning: An Empirical Post-Mortem of Small-Budget Rust Post-Training (`Motif-Rust-3B v1` & `v2`)

> **Technical Report:** `CAIRN-TR-2026-03B` (Canonical mirror in [`cairn-motif-rust/PAPER_POSTMORTEM.md`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust/blob/main/PAPER_POSTMORTEM.md))  
> **Organization:** [Cairn Artificial Intelligence](https://cairnlab.cv) · Hugging Face [`CairnLab/motif-rust-3b`](https://huggingface.co/CairnLab/motif-rust-3b)  
> **Date:** 2026-12-22

---

See full paper text and reproducible artifacts:
- Full Research Paper (`CAIRN-TR-2026-03B`): [`cairn-motif-rust/PAPER_POSTMORTEM.md`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust/blob/main/PAPER_POSTMORTEM.md)
- Published Weights & Post-Mortem on Hugging Face: [`CairnLab/motif-rust-3b`](https://huggingface.co/CairnLab/motif-rust-3b) · [`CairnLab/motif-code-2b-rlvr`](https://huggingface.co/CairnLab/motif-code-2b-rlvr)

## Key Takeaways (Executive Summary)
1. **The Paradox:** `Motif-Rust-3B v1` achieved **`100.0%` (`30/30`) Compile@1 / `90.0%` `Q6_K` Pass@1** on blind `MultiPL-E [0..29]`, **`74.0%` Pass@1+R1** on blind `RustEvo2`, and **`61–135 tok/s` inside `4 GB VRAM` (`0.0 MiB` Shared spillover)** — yet stalled at `9.5%–14.3%` Pass@1 on `250+`-token blind Systems Rust and degraded into stub comments (`// Add code here`) + upstream `Alibaba Cloud` identity in multi-turn chat.
2. **Five Root Mistakes Diagnosed:** (1) Non-thinking 2024 base (`Qwen2.5-Coder-3B-Instruct`); (2) `v2` small-pool (`62` self-mined pairs @ 50% SFT) memorization collapse (`+12.5 pp` dev, **`7/8` blind metrics regressed**); (3) short-horizon `18`-step sparse RLVR without `OPSD`; (4) `0%` general/multi-turn/identity replay; (5) underestimating `Q4_K_M` loss (`-14.2 pp` Systems Compile@1 vs `Q6_K`).
3. **Where `v1` Genuinely Excels:** Offline `4 GB VRAM` single-function Rust synthesis, `rustc`/`clippy-driver` automated repair (`135 tok/s` in `Cairn Slate`), and `5×` lower borrow-checker error rates (`4.8%`).
4. **Next Generation (`Motif-4B`):** Immediate pivot to Apache-2.0 **`Qwen/Qwen3.5-4B`** (native `<think>`, `32 KiB/tok` KV) + `10k–30k+` teacher `<think>` trajectories + **`75/25` multi-turn RU/EN + Cairn identity + anti-placeholder blend** + **`OPSD`** + iterative-length Playwright/Compiler RLVR.
