# One-Turn Persona Evaporation and Memory-Slot Framing

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25441095.svg)](https://doi.org/10.5281/zenodo.25441095)

> Measuring Internal Personality Shifts (Big Five: O/C/E/A/N), Cross-Architecture System-Prompt Retention, Dominant-Attractor Looping, and Free-Generation Correspondence across Japanese and English ($N=200$).

**Status**: `v2.0.0` (Concept DOI / always latest: [`10.5281/zenodo.25441095`](https://doi.org/10.5281/zenodo.25441095) · Version `v2.0.0` DOI: [`10.5281/zenodo.25780550`](https://doi.org/10.5281/zenodo.25780550) · `v1.0.0` DOI: [`10.5281/zenodo.25441096`](https://doi.org/10.5281/zenodo.25441096)) — Includes all `v1.0.0` $N=200$ experiments plus cross-architecture $N=200$ replication across `Gemma-4-26B` SWA, `Looped-Gemma-4` $T=3$, `Qwen3.5-35B` Gated DeltaNet, and `edama-petit-31B` Mamba-2 Hybrid, leakage-free probe orthogonalization, 96 free-generation checks, 60 Holm-corrected v2 tests, and 6 publication-ready 300 DPI figures.

- **Technical Report (English)**: [`paper/technical_report.md`](paper/technical_report.md)
- **日本語版レポート**: [`paper/technical_report_ja.md`](paper/technical_report_ja.md)
- **v1 Statistical Summary (52 comparisons)**: [`results/stats_summary.md`](results/stats_summary.md)
- **v2 Cross-Model Statistical Summary (60 comparisons)**: [`results/stats_v2_summary.md`](results/stats_v2_summary.md)

## Overview

In LLM agent harnesses, system prompts (persona instructions) and injected memory blocks (conversation summaries, user profiles, episodic cards, raw logs) are routinely assumed to steer model behavior reliably. This repository provides reproducible scripts and data to measure how these interventions shift internal residual-stream representations along Big Five personality axes (O/C/E/A/N)—starting with a 28-condition Layer-26 study on `Gemma-4-26B-A4B` (`v1.0.0`) and expanding in `v2.0.0` to a cross-architecture $N=200$ comparison (`Gemma-4` SWA, `Looped-Gemma-4` $T=3$, `Qwen3.5-35B` Gated DeltaNet, `edama-petit-31B` Mamba-2), leakage-free probe orthogonalization, and 96 free-generation behavioral checks.

### Core Experiments
1. **Exp 1 — Polite Context & One-Turn Persona Evaporation**:
   - Disentangles pure polite-tone system prompts, servile phrasing, and content-identical polite vs. casual few-shot histories.
   - Measures how rapidly a High-Openness system prompt decays after 1 or 4 turns of ordinary conversation.
2. **Exp 2 — Memory-Slot & Format Framing**:
   - Compares identical experiential content injected via `user`/`assistant` history turns vs. system-prompt quotes, standard polite compaction summaries, clean user profiles, episodic cards, and 1-line index pointers.
3. **Exp 3 — User-Side Pragmatic Markers**:
   - Measures how user-side polite phrasing, combined user+AI politeness, and casual laughter markers (`ｗ` / `((´∀｀))ｹﾗｹﾗ` in JA; `lol` / `haha :)` in EN) shift internal Openness, Agreeableness, Extraversion, and Neuroticism.
4. **Cross-Lingual Validation ($N=200$)**:
   - Evaluates 100 Japanese and 100 semantically matched English neutral queries across 5 topic categories, reporting paired effect sizes (Cohen's $d$), Wilcoxon signed-rank tests, Holm-Bonferroni adjusted $p$-values, and 95% bootstrap confidence intervals.
5. **Exp 4 (`v2.0.0`) — Cross-Architecture Retention, Looped-Depth Dynamics & Probe Purification ($N=200$)**:
   - Compares 4 distinct model configurations under identical 9-condition paired Difference-in-Differences (DiD) evaluation: `Gemma-4-26B` (SWA 5:1, `4bit-mlx` & `OptiQ-4bit T=1`), `Looped-Gemma-4` (Recurrent Depth `T=3`), `Qwen3.5-35B` (Gated DeltaNet 3:1), and `edama-petit-31B` (Mamba-2 Hybrid).
   - Diagnoses and removes history-axis probe contamination in Gated DeltaNet ($\cos = -0.48$ at L39; $-0.41$ at L35) via leakage-free 50/50 holdout Gram-Schmidt orthogonalization, and measures quantization rotation ($15^\circ\text{--}43^\circ$ across Big Five axes).
   - Demonstrates that recurrent depth (`T=3`) acts as a **dominant-attractor amplifier**: reinforcing High-O when history is absent, but accelerating evaporation once even 1 ordinary turn is introduced (JA 1T retention `17.8%` $\to$ `2.8%`, $p_{\text{Holm}} = 2.14\times 10^{-5}$).
6. **Exp 5 (`v2.0.0`) — Side-by-Side Free-Generation Check (96 Generations)**:
   - Verifies probe retention against System-1 (`enable_thinking=False`) greedy outputs across all 4 architectures, revealing a sharp contrast between task-structural collapse (practical advice reverting to generic templates in Gemma-4) and surface-metaphor survival (greetings).

## Repository Structure

```text
.
├── data/
│   ├── probes_big5_prompts.json   # Bilingual contrastive pairs for Layer-26 SVD probes
│   ├── queries_ja_100.jsonl       # 100 Japanese neutral queries (5 categories x 20)
│   ├── queries_en_100.jsonl       # 100 English neutral queries (matched to JA)
│   └── conditions_spec.json       # Exp 1 & Exp 2 prompt/history definitions (JA & EN)
├── scripts/
│   ├── 01_extract_probes.py        # Extract Layer-26 Big Five SVD probes (Apple Silicon / MLX)
│   ├── 02_run_experiments.py       # Run 1-pass prefill measurements for Exp 1-3 (MLX)
│   ├── 03_analyze_stats.py         # v1 paired statistical tests, effect sizes, Bootstrap 95% CI
│   ├── 04_plot_figures.py          # v1 300 DPI figures (fig1-fig3)
│   ├── 05_run_cross_model_v2.py    # v2 N=200 cross-architecture & looped-depth suite (MLX)
│   ├── 06_run_gen_check_v2.py      # v2 96-generation side-by-side behavioral check (MLX)
│   ├── 07_analyze_v2_stats.py      # v2 paired DiD statistics & Holm-Bonferroni tests
│   └── 08_plot_v2_figures.py       # v2 300 DPI figures (fig4-fig6)
├── results/                       # Raw scan JSONs, summary tables, and 300 DPI figures
├── paper/                         # Short Technical Report (English & Japanese)
└── CITATION.cff                   # Citation metadata for GitHub / Zenodo DOI
```

## Quickstart

### 1. Run Measurements (Apple Silicon + MLX)
```bash
# v1.0.0 (Gemma-4-26B Layer-26 Exp 1-3)
uv run --with mlx --with mlx-lm --with numpy python scripts/01_extract_probes.py
uv run --with mlx --with mlx-lm --with numpy python scripts/02_run_experiments.py --lang both --exp all

# v2.0.0 (Cross-architecture N=200 & 96-output free-generation check)
# Requires cloning https://github.com/SeraphimSerapis/gemmaloop and passing --gemmaloop-dir
uv run --with mlx --with mlx-lm --with numpy --with huggingface_hub python scripts/05_run_cross_model_v2.py --gemmaloop-dir /path/to/gemmaloop
uv run --with mlx --with mlx-lm --with huggingface_hub python scripts/06_run_gen_check_v2.py --gemmaloop-dir /path/to/gemmaloop
```

### 2. Run Statistical Analysis & Figures (Any OS)
```bash
uv run --with numpy --with scipy python scripts/03_analyze_stats.py
uv run --with numpy --with matplotlib python scripts/04_plot_figures.py
# v2.0.0 Cross-Architecture & Looped-Depth Suite
uv run --with numpy --with scipy python scripts/07_analyze_v2_stats.py
uv run --with numpy --with matplotlib python scripts/08_plot_v2_figures.py
```

## License

MIT License. See [LICENSE](LICENSE).
