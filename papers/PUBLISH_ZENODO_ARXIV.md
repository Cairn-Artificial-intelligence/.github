# Publishing Cairn Papers to Zenodo (DOI), arXiv, and Hugging Face Papers

`huggingface.co/papers` only indexes preprints that carry an **arXiv ID** (no direct PDF or Markdown uploads).
This guide gives the fastest zero-cost path to persistent academic DOIs (**Zenodo**) and **arXiv → Hugging Face Daily Papers**.

---

## 1. Ready-to-Upload Publication Bundles

| Report ID | PDF | Zenodo Metadata | arXiv Source Tarball |
|---|---|---|---|
| `CAIRN-TR-2026-01` | [`cairn_tr_2026_01_cadenza_scaling.pdf`](CAIRN-TR-2026-01/cairn_tr_2026_01_cadenza_scaling.pdf) | [`.zenodo.json`](CAIRN-TR-2026-01/.zenodo.json) | [`cairn_tr_2026_01_arxiv.tar.gz`](CAIRN-TR-2026-01/cairn_tr_2026_01_arxiv.tar.gz) |
| `CAIRN-TR-2026-03B` | [`cairn_tr_2026_03b_rust_postmortem.pdf`](CAIRN-TR-2026-03B/cairn_tr_2026_03b_rust_postmortem.pdf) | [`.zenodo.json`](CAIRN-TR-2026-03B/.zenodo.json) | [`cairn_tr_2026_03b_arxiv.tar.gz`](CAIRN-TR-2026-03B/cairn_tr_2026_03b_arxiv.tar.gz) |
| `CAIRN-TR-2026-07` | [`cairn_tr_2026_07_4gb_laptop_wall.pdf`](CAIRN-TR-2026-07/cairn_tr_2026_07_4gb_laptop_wall.pdf) | [`.zenodo.json`](CAIRN-TR-2026-07/.zenodo.json) | [`cairn_tr_2026_07_arxiv.tar.gz`](CAIRN-TR-2026-07/cairn_tr_2026_07_arxiv.tar.gz) |

---

## 2. Step A — Mint Permanent Zenodo DOIs (5 Minutes, No Endorsement Required)

1. Go to <https://zenodo.org/uploads/new> (sign in with GitHub or ORCID).
2. Upload the compiled PDF (and optionally the `.tar.gz` source bundle).
3. Copy the fields verbatim from `.zenodo.json` inside that paper's folder:
   - **Resource type:** `Publication / Preprint`
   - **Title, Creators, Description, Keywords, Publication date**
   - **License:** `Creative Commons Attribution 4.0 International (CC-BY-4.0)`
   - **Related identifiers:** GitHub repo URL (`isSupplementedBy`) and Hugging Face org/model URL
4. Click **Publish** → save the assigned DOI (`10.5281/zenodo.XXXXXXX`).
5. Add the DOI badge and BibTeX entry to `CairnLab` Hugging Face model cards, `SITE_CONTENT_GUIDE.md`, and the grant application (**VK Cloud «Облако для науки»** / **MWS AI Radar**).

*(Tip: enabling GitHub ↔ Zenodo integration on `cairn-arch`, `cairn-motif-rust`, and `cairn-slate` automatically mints software DOIs on every tagged release.)*

---

## 3. Step B — arXiv Endorsement (`cs.LG` / `cs.CL`) → `huggingface.co/papers`

In 2026, first-time independent submitters to arXiv `cs.LG` or `cs.CL` need **one personal endorsement** from an active author in that category (an `.edu` address alone is no longer enough).

1. Create an arXiv account and start a submission uploading `*_arxiv.tar.gz` (contains only `main.tex`, `main.bbl`, `references.bib`, and `figures/*` — zero parent paths).
2. arXiv will display a **6-character alphanumeric endorsement code** and direct URL.
3. Contact **5–10 researchers whose papers or benchmarks you directly cite and build upon** (for example: authors of `RustEvo2`, `MultiPL-E`, `Strandset-Rust`, `Dr.GRPO`, or `Dory2.0-4B` for `TR-2026-07` quantization retention). Keep the note short and concrete:

```text
Subject: Endorsement request for arXiv cs.LG — reproducible 4 GB GPU / Rust RLVR preprint

Hello <Name>,

I am an independent researcher at Cairn AI (cairnlab.cv). We built directly on <their paper/benchmark> in a short, reproducible empirical study:

  Title: <Title of TR-2026-07 or TR-2026-03B>
  PDF:   https://raw.githubusercontent.com/Cairn-Artificial-intelligence/.github/main/papers/<ID>/<file>.pdf
  Code:  https://github.com/Cairn-Artificial-intelligence/<repo>

We release all scripts, raw JSON traces, negative results, and Apache-2.0 verification harnesses. Could I kindly ask for a cs.LG endorsement if the draft looks appropriate for arXiv?

Endorsement code: <XXXXXX>
Link: <arXiv endorsement URL>

Thank you for your time and for publishing <their paper/benchmark>.

Best regards,
<Your Name>
Cairn Artificial Intelligence
```

4. Once arXiv publishes the preprint (`2612.xxxxx` / `2701.xxxxx`), submit the arXiv ID at:
   **<https://huggingface.co/papers/submit>**
   - Select organization **`CairnLab`** during submission so the paper appears under the *Papers* panel on <https://huggingface.co/CairnLab>.
   - Add `arxiv:XXXX.XXXXX` to the YAML frontmatter of the corresponding model/dataset READMEs so HF automatically cross-links weights, datasets, and the Paper Page.

---

## 4. Step C — Free Community Reach Without Waiting for arXiv

- **Hugging Face Community Blog PR:** Open a Pull Request on <https://github.com/huggingface/blog> summarizing `TR-2026-07` (*The 4 GB Laptop Wall*) with the 4-panel figure and links to `CairnLab`.
- **Habr (RU grant boost):** Publish a Russian engineering breakdown of `TR-2026-07` + `Cairn Slate` + honest `TR-2026-03B` post-mortem — reviewers for **VK Cloud «Облако для науки»** and **MWS AI Radar** strongly value public reproducible Russian technical write-ups.
