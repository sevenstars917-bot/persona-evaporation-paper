# One-Turn Persona Evaporation and Memory-Slot Framing

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25441096.svg)](https://doi.org/10.5281/zenodo.25441096)

> Measuring Internal Personality Shifts (Big Five: O/C/E/A/N) in `Gemma-4-26B-A4B` via Layer-26 Linear SVD Probes across Japanese and English ($N=200$).

**Status**: `v1.0.0` (Measured $N=200$ bilingual dataset, statistical tables, 300 DPI figures, and technical report included).

- **Technical Report (English)**: [`paper/technical_report.md`](paper/technical_report.md)
- **日本語版レポート**: [`paper/technical_report_ja.md`](paper/technical_report_ja.md)
- **Full Statistical Summary (52 comparisons)**: [`results/stats_summary.md`](results/stats_summary.md)

## Overview

In LLM agent harnesses, system prompts (persona instructions) and injected memory blocks (conversation summaries, user profiles, episodic cards, raw logs) are routinely assumed to steer model behavior reliably. This repository provides reproducible scripts and data to measure how these interventions actually shift internal residual-stream representations along Big Five personality axes (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism) at Layer 26 of `mlx-community/gemma-4-26b-a4b-it-4bit`.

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

## Repository Structure

```text
.
├── data/
│   ├── probes_big5_prompts.json   # Bilingual contrastive pairs for Layer-26 SVD probes
│   ├── queries_ja_100.jsonl       # 100 Japanese neutral queries (5 categories x 20)
│   ├── queries_en_100.jsonl       # 100 English neutral queries (matched to JA)
│   └── conditions_spec.json       # Exp 1 & Exp 2 prompt/history definitions (JA & EN)
├── scripts/
│   ├── 01_extract_probes.py       # Extract Layer-26 Big Five SVD probes (Apple Silicon / MLX)
│   ├── 02_run_experiments.py      # Run 1-pass prefill measurements for Exp 1 & Exp 2 (MLX)
│   ├── 03_analyze_stats.py        # Paired statistical tests, effect sizes, Bootstrap 95% CI
│   └── 04_plot_figures.py         # Publication-ready 300 DPI figures
├── results/                       # Raw scan JSONs, summary tables, and 300 DPI figures
├── paper/                         # Short Technical Report (English & Japanese)
└── CITATION.cff                   # Citation metadata for GitHub / Zenodo DOI
```

## Quickstart

### 1. Run Measurements (Apple Silicon + MLX)
```bash
uv run --with mlx --with mlx-lm --with numpy python scripts/01_extract_probes.py
uv run --with mlx --with mlx-lm --with numpy python scripts/02_run_experiments.py --lang both --exp all
```

### 2. Run Statistical Analysis & Figures (Any OS)
```bash
uv run --with numpy --with scipy python scripts/03_analyze_stats.py
uv run --with numpy --with matplotlib python scripts/04_plot_figures.py
```

## License

MIT License. See [LICENSE](LICENSE).
