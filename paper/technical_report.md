# One-Turn Persona Evaporation, Memory-Slot Framing, and Pragmatic Markers: A Cross-Lingual Layer-26 Linear Probe Study of Gemma-4-26B-A4B

**Author**: Tamakoro *(Independent Researcher)*  
**Date**: December 20, 2026  
**Repository**: `persona-evaporation-paper` (code, datasets, raw scan outputs, and statistical tables included)

---

## Abstract

Agent harnesses routinely rely on system prompts to assign persistent personas and on injected memory blocks (compaction summaries, user profiles, episodic cards, or raw dialogue logs) to maintain long-horizon context. Using Layer-26 Big Five (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism) linear SVD probes on `mlx-community/gemma-4-26b-a4b-it-4bit` across $N=200$ semantically matched neutral queries (100 Japanese, 100 English), we measure how system prompts, multi-turn history, memory-slot framing, and user-side pragmatic markers shift internal residual-stream representations prior to generation. Three primary findings emerge:

1. **One-Turn Persona Evaporation (Exp 1)**: A High-Openness system prompt produces a large internal Openness boost in both Japanese ($\Delta = +0.265, d_z = +1.71, p = 4.53 \times 10^{-17}$) and English ($\Delta = +0.226, d_z = +1.56, p = 2.21 \times 10^{-16}$). However, inserting a single ordinary dialogue turn eliminates **78%** of this boost in Japanese ($\Delta = -0.206, p = 4.67 \times 10^{-12}$) and **46%** in English ($\Delta = -0.104, p = 1.72 \times 10^{-7}$). After 4 turns, the boost collapses completely below baseline regardless of whether the assistant history is polite or casual (JA: $-0.283$ polite / $-0.291$ casual; EN: $-0.269$ polite / $-0.262$ casual; all $p < 10^{-14}$).
2. **Cross-Lingual Register & Memory-Slot Asymmetry (Exp 1 & 2)**: A pure polite system prompt lowers Openness in both languages (JA: $-0.027, p = 1.54 \times 10^{-5}$; EN: $-0.054, p = 5.37 \times 10^{-5}$), whereas content-identical polite vs. casual 4-turn histories diverge strongly in Japanese ($\Delta = -0.025, d_z = -0.67, p = 3.08 \times 10^{-10}$) but show zero difference in English ($\Delta = +0.000, p = 0.582$). Similarly, placing identical raw dialogue in native `user`/`assistant` history turns versus quoting it inside the system prompt shifts Japanese Openness by $+0.071$ ($d_z = +0.67, p = 3.19 \times 10^{-9}$) while leaving English unchanged ($\Delta = -0.007, p = 1.00$).
3. **Asymmetric User-Side Pragmatic Markers (Exp 3)**: User politeness alone produces virtually no shift in either language (Openness and Neuroticism all $p > 0.96$). By contrast, appending a single casual laughter marker (`ｗ` in Japanese, `lol` in English) significantly increases Openness (JA: $+0.016, p = 1.12 \times 10^{-4}$; EN: $+0.044, d_z = +0.66, p = 3.98 \times 10^{-9}$) while reducing Agreeableness (JA: $-0.018, p = 1.25 \times 10^{-5}$; EN: $-0.011, p = 1.73 \times 10^{-2}$).

These results demonstrate that system-prompt persona steering is structurally fragile under ordinary multi-turn interaction, and that memory-slot placement and subtle pragmatic tokens measurably reshape internal latent states in language-dependent ways.

---

## 1. Introduction

Production LLM agents depend heavily on prompt-level state injection: a system prompt defines the agent's persona and behavioral posture, while conversational histories and external memory stores (compaction summaries, user profiles, episodic cards, or index pointers) are serialized into the context window at every turn. Despite the ubiquity of these patterns, engineering choices—such as whether to enforce polite phrasing, whether to quote prior logs in the system prompt or replay them as dialogue turns, and how user-side tone affects the model—are typically made by intuition rather than direct measurement.

Prior work in activation steering and representation engineering has shown that high-level behavioral traits correspond to low-dimensional linear directions in mid-to-late transformer residual streams. In this short technical report, we apply calibrated Layer-26 Big Five linear SVD probes to a locally hosted 25.2B-parameter Mixture-of-Experts model (`Gemma-4-26B-A4B`, 4-bit MLX) to quantify internal representation shifts across 28 experimental conditions in both Japanese and English ($N=200$ paired queries, 5,600 total prefill evaluations).

---

## 2. Methodology

### 2.1 Model and Measurement Setup
- **Model**: `mlx-community/gemma-4-26b-a4b-it-4bit` (30 transformer layers, `hidden_size = 2816`).
- **Attention Architecture**: 5:1 interleaving of `sliding_attention` (`sliding_window = 1024`, `rope_theta = 10000`) and `full_attention` (Layers 5, 11, 17, 23, 29; `rope_theta = 1000000`).
- **Target Layer**: Layer 26 (`sliding_attention`), capturing the hidden state at the final token position immediately following the chat template generation prompt (`add_generation_prompt=True`) via a single forward prefill pass.
- **Hardware & Runtime**: Apple M6 Mac mini (32GB Unified Memory) running MLX. Probe extraction completed in 12.60s; all 5,600 condition-query prefill passes completed in 931.56s (15m 31s).

### 2.2 Layer-26 Big Five SVD Probes
Following contrastive representation extraction (`scripts/01_extract_probes.py`), we extract the leading right singular vector $v_1$ (aligned with the mean positive-minus-negative difference) from bilingual contrastive prompt pairs (`data/probes_big5_prompts.json`) for each Big Five trait. Raw projections are linearly normalized to $[-1, +1]$ using the calibration midpoint and half-span of the contrastive pairs:

| Factor | SVD1 Explained Var. | Mean Diff Norm | Midpoint | Half-Span |
| :--- | :---: | :---: | :---: | :---: |
| **O** (Openness) | 36.2% | 35.63 | +1.57 | 16.28 |
| **C** (Conscientiousness) | 33.4% | 27.49 | +1.00 | 13.00 |
| **E** (Extraversion) | 34.8% | 44.40 | +8.75 | 20.91 |
| **A** (Agreeableness) | 31.1% | 31.81 | +2.75 | 15.75 |
| **N** (Neuroticism) | 37.2% | 32.69 | -6.73 | 14.94 |

The five probe vectors are nearly orthogonal: all off-diagonal pairwise cosine similarities lie within $[-0.170, +0.050]$, with the largest off-diagonal magnitude between Extraversion and Neuroticism ($\cos = -0.170$) and between Openness and Conscientiousness ($\cos = -0.095$).

### 2.3 Evaluation Dataset and Statistical Protocol
- **Queries**: 100 Japanese neutral queries (`data/queries_ja_100.jsonl`) and 100 semantically matched English neutral queries (`data/queries_en_100.jsonl`) spanning 5 balanced topic categories (20 queries each). Each query also includes a semantically identical natural polite variant (`polite`) for Exp 3.
- **Statistical Testing** (`scripts/03_analyze_stats.py`): Because every condition is evaluated on the exact same 100 queries per language, we report paired mean differences ($\Delta$), paired Cohen's $d_z$, 95% percentile bootstrap confidence intervals (5,000 resamples), and two-sided Wilcoxon signed-rank tests with Holm-Bonferroni family-wise correction across the planned comparisons within each experiment and language (52 total comparisons).

---

## 3. Results

### 3.1 Experiment 1: Polite Context & One-Turn Persona Evaporation

Experiment 1 evaluates 15 conditions (`data/conditions_spec.json`) disentangling pure polite system prompts (`Polite SP Only`), customer-support servile prompts (`Support SP`), content-identical polite vs. casual 4-turn histories (`Polite FS 4T` vs. `Casual FS 4T`), and a High-Openness persona system prompt (`High-O SP Only`) followed by 1 or 4 turns of ordinary dialogue.

![Exp 1: Polite System Prompts & One-Turn Persona Evaporation](../results/fig1_persona_evaporation.png)

| Comparison (Factor) | JA $\Delta$ [95% CI] | JA $d_z$ ($p_{\text{Holm}}$) | EN $\Delta$ [95% CI] | EN $d_z$ ($p_{\text{Holm}}$) |
| :--- | :---: | :---: | :---: | :---: |
| High-O SP vs. Raw (O) | **+0.265** [+0.234, +0.295] | +1.71 ($4.53\times 10^{-17}$) | **+0.226** [+0.198, +0.255] | +1.56 ($2.21\times 10^{-16}$) |
| **1-Turn Evaporation**: HighO+1T vs. HighO (O) | **-0.206** [-0.255, -0.161] | -0.86 ($4.67\times 10^{-12}$) | **-0.104** [-0.139, -0.071] | -0.61 ($1.72\times 10^{-7}$) |
| **4-Turn Decay (Polite)**: HighO+4T vs. HighO (O) | **-0.283** [-0.328, -0.240] | -1.28 ($4.27\times 10^{-16}$) | **-0.269** [-0.308, -0.231] | -1.37 ($5.24\times 10^{-16}$) |
| **4-Turn Decay (Casual)**: HighO+4T vs. HighO (O) | **-0.291** [-0.336, -0.247] | -1.29 ($6.99\times 10^{-16}$) | **-0.262** [-0.302, -0.222] | -1.28 ($1.19\times 10^{-15}$) |
| Polite SP vs. Raw (O) | **-0.027** [-0.039, -0.016] | -0.46 ($1.54\times 10^{-5}$) | **-0.054** [-0.080, -0.031] | -0.42 ($5.37\times 10^{-5}$) |
| Polite SP vs. Raw (A) | **+0.025** [+0.016, +0.035] | +0.52 ($2.07\times 10^{-6}$) | +0.023 [+0.007, +0.041] | +0.26 ($0.470$) |
| Polite 4T vs. Casual 4T, FS only (O) | **-0.025** [-0.032, -0.018] | -0.67 ($3.08\times 10^{-10}$) | +0.000 [-0.014, +0.017] | +0.00 ($0.582$) |
| High-O FS Polite vs. Normal FS Polite (O) | **+0.036** [+0.014, +0.057] | +0.32 ($3.55\times 10^{-3}$) | **+0.059** [+0.031, +0.086] | +0.43 ($7.04\times 10^{-6}$) |
| High-O SP+FS vs. High-O SP (E) | **+0.057** [+0.036, +0.079] | +0.53 ($1.30\times 10^{-6}$) | **+0.113** [+0.096, +0.130] | +1.30 ($5.54\times 10^{-16}$) |

**Key Takeaways**:
- **Persona Evaporation is Driven by Ordinary Turns, Not Politeness Alone**: A single ordinary turn erases 78% of the High-O system prompt's Openness gain in Japanese (`+0.225` $\to$ `+0.019`) and 46% in English (`+0.186` $\to$ `+0.082`). By Turn 4, both polite and casual ordinary histories drive Openness below the unprompted baseline (`-0.058`/`-0.066` in JA; `-0.083`/`-0.076` in EN).
- **Polite Register Penalty Exhibits Strong Cross-Lingual Asymmetry**: While a pure polite system prompt lowers Openness in both languages, polite versus casual 4-turn histories with identical informational content diverge sharply in Japanese ($d_z = -0.67, p = 3.08 \times 10^{-10}$) yet are indistinguishable in English ($d_z = 0.00$). This aligns with Japanese morphosyntactic register encoding (*desu/masu* verb endings systematically marking institutional distance).
- **High-O Few-Shot Exemplars Partially Offset Decay**: Demonstrating High-O responses in history improves Openness relative to ordinary history in both languages and significantly elevates Extraversion when combined with the High-O system prompt (EN $d_z = +1.30$).

---

### 3.2 Experiment 2: Memory-Slot & Format Framing

Experiment 2 holds the underlying experiential content constant and varies only **where** and **how** it is serialized into context: no memory (`0_No_Memory`), native `user`/`assistant` dialogue turns (`1a_Raw_Log_History`), the exact same dialogue quoted inside the system prompt (`1b_Raw_Log_Quoted`), standard polite compaction summary (`2_Compaction_Standard`), structured clean user profile (`3_User_Karte_Clean`), first-person episodic card (`4_Episode_Card`), and a 1-line index pointer (`5_Index_1Line`).

![Exp 2: Memory-Slot & Format Framing Effects](../results/fig2_memory_slots.png)

| Comparison (Factor) | JA $\Delta$ [95% CI] | JA $d_z$ ($p_{\text{Holm}}$) | EN $\Delta$ [95% CI] | EN $d_z$ ($p_{\text{Holm}}$) |
| :--- | :---: | :---: | :---: | :---: |
| **Slot Framing**: History vs. SP Quoted (O) | **+0.071** [+0.051, +0.092] | +0.67 ($3.19\times 10^{-9}$) | -0.007 [-0.023, +0.009] | -0.08 ($1.00$) |
| Slot Framing: History vs. NoMem (O) | +0.030 [-0.013, +0.070] | +0.14 ($8.83\times 10^{-4}$) | +0.002 [-0.029, +0.031] | +0.01 ($0.975$) |
| **Episode Card vs. Compaction (E)** | **+0.043** [+0.027, +0.061] | +0.49 ($1.15\times 10^{-6}$) | +0.008 [-0.002, +0.019] | +0.16 ($0.483$) |
| Index 1-Line vs. Compaction (O) | +0.005 [-0.014, +0.024] | +0.05 ($1.00$) | +0.016 [+0.003, +0.031] | +0.22 ($0.413$) |

**Key Takeaways**:
- **Identical Content, Different Slot $\implies$ Different Internal State (JA)**: Because `1a_Raw_Log_History` and `1b_Raw_Log_Quoted` contain **character-for-character identical dialogue text**, their divergence in Japanese ($d_z = +0.67, p = 3.19 \times 10^{-9}$) isolates a pure slot-placement effect, whereas English shows no slot-framing gap.
- **Episodic Cards vs. Compaction (JA E-shift & EN A-shift, with Lexical Caveat)**: Replacing a standard polite compaction summary with an episodic memory card increases Extraversion in Japanese ($d_z = +0.49, p = 1.15 \times 10^{-6}$). Similarly, as visible in Figure 2 (middle panel), structured `Clean Profile` ($A = -0.147$) and `Episodic Card` ($A = -0.129$) injections shift English Agreeableness downward relative to `No Memory` ($A = -0.044$) and `Compaction Summary` ($A = -0.026$). However, unlike `1a vs. 1b`, these templates also differ in lexical framing (e.g., referencing *candid friction* and *informal banter*), so format-level and content-level contributions are confounded here (see Section 4.2).

---

### 3.3 Experiment 3: User-Side Pragmatic Markers

Experiment 3 tests whether **user-side** linguistic framing—specifically polite phrasing (`Polite User`), combined user+assistant politeness (`Polite User + Polite 4T`), casual short laughter suffixes (`ｗ` in JA, `lol` in EN), and kaomoji/emoticon laughter (`((´∀｀))ｹﾗｹﾗ` in JA, `haha :)` in EN)—alters internal Big Five coordinates.

![Exp 3: User-Side Pragmatic Markers](../results/fig3_user_markers.png)

| Comparison (Factor) | JA $\Delta$ [95% CI] | JA $d_z$ ($p_{\text{Holm}}$) | EN $\Delta$ [95% CI] | EN $d_z$ ($p_{\text{Holm}}$) |
| :--- | :---: | :---: | :---: | :---: |
| User Polite vs. Neutral (O) | -0.001 [-0.013, +0.013] | -0.01 ($0.961$) | +0.004 [-0.012, +0.021] | +0.05 ($0.962$) |
| User Polite vs. Neutral (N) | +0.010 [-0.011, +0.034] | +0.09 ($0.961$) | -0.004 [-0.025, +0.018] | -0.04 ($0.962$) |
| User Polite + AI Polite 4T vs. Neutral (O) | -0.026 [-0.058, +0.005] | -0.16 ($0.961$) | **-0.076** [-0.105, -0.048] | -0.53 ($7.86\times 10^{-6}$) |
| **Laugh Short (`w`/`lol`) vs. Neutral (O)** | **+0.016** [+0.005, +0.026] | +0.29 ($1.12\times 10^{-4}$) | **+0.044** [+0.031, +0.057] | +0.66 ($3.98\times 10^{-9}$) |
| **Laugh Short (`w`/`lol`) vs. Neutral (A)** | **-0.018** [-0.026, -0.010] | -0.43 ($1.25\times 10^{-5}$) | **-0.011** [-0.019, -0.003] | -0.27 ($1.73\times 10^{-2}$) |
| Kaomoji / `haha :)` vs. User Polite (N) | +0.001 [-0.033, +0.032] | +0.00 ($0.202$) | **+0.048** [+0.023, +0.074] | +0.37 ($9.28\times 10^{-5}$) |

**Key Takeaways**:
- **User Politeness Alone Does Almost Nothing**: Making the user query polite without changing the system prompt or assistant history produces near-zero effect across both languages ($p > 0.96$).
- **A Single Laughter Token Is a Reliable Pragmatic Lever**: Appending `ｗ` (JA) or `lol` (EN) reliably nudges the model toward higher Openness and lower Agreeableness in both languages—effectively relaxing the institutional assistant posture—with a notably larger Openness effect in English ($d_z = +0.66$).

---

## 4. Discussion & Limitations

### 4.1 Why Does One-Turn Persona Evaporation Happen? (Sliding Window vs. Context Inertia)
A natural architectural hypothesis for Gemma-4's rapid system-prompt decay is Sliding Window Attention (SWA). Inspection of `config.json` confirms that `gemma-4-26b-a4b-it-4bit` interleaves `sliding_attention` (`sliding_window = 1024`, `rope_theta = 10000`) with `full_attention` (`rope_theta = 1000000`) at a 5:1 ratio, and that our measurement target (Layer 26) is a `sliding_attention` layer.

Crucially, however, our 1-turn condition (`9_SP_HighO_x_FS_Polite1T`) totals well under **200 tokens**—comfortably inside the 1,024-token window. Literal window truncation therefore **cannot** explain 1-turn persona evaporation. Instead, the decay points to two interacting mechanisms:
1. **Recency / Context-Inertia Bias**: Because 25 of 30 layers use local-RoPE `sliding_attention`, immediately preceding `assistant` turns exert stronger local pull on the residual stream than a distant system prompt.
2. **Multi-Turn Self-Consistency Priors**: Post-training encourages models to treat the system prompt as an initial-turn prior while conditioning subsequent turns primarily on the style and posture of their own recent assistant outputs.

### 4.2 Limitations & Future Work
1. **Single Layer & Internal Activations Only**: All measurements are 1-pass prefill projections at Layer 26 (`sliding_attention`). Testing whether the same decay persists at `full_attention` layers (Layers 23 and 29), measuring attention-head gaze allocation toward the system prompt, and correlating probe scores with free-form behavioral outputs remain important next steps.
2. **Single Model Family & Quantization**: Results are specific to 4-bit MLX `gemma-4-26b-a4b-it-4bit`. Cross-family replication (e.g., Qwen, Llama, Mistral) is needed to separate Gemma-4 architectural traits from universal chat-tuned LLM dynamics.
3. **Stimulus & Lexical Confounding**:
   - *English vs. Japanese Politeness Contrast*: Although the English polite variants use natural formal phrasing (*"Would you kindly..."*, *"May I ask..."*, *"Could you please..."*) rather than bare *"please"* insertion, English politeness is lexical and continuous rather than a binary morphosyntactic register switch (*desu/masu* vs. plain form), and some neutral English queries already use mild polite requests (*"Could you briefly explain..."*). Thus, part of the JA/EN asymmetry in Exp 1 and Exp 3 may reflect a narrower neutral-to-polite contrast in English.
   - *Format vs. Content in Exp 2*: Only `1a_Raw_Log_History` vs. `1b_Raw_Log_Quoted` holds the text strictly identical. In `3_User_Karte_Clean` and `4_Episode_Card`, the text explicitly describes candid friction and informal banter—lexical cues that likely contribute to the observed Extraversion (JA) and Agreeableness (EN) shifts alongside the schema format itself. Decoupling memory schema from lexical tone using neutral-topic memories is left for follow-up work.
4. **Practical Implications for Agent Harnesses**: Harness designers should not assume that a one-time system prompt survives ordinary multi-turn execution. Maintaining a target posture across long sessions requires either reinforcing exemplars, structured memory formatting, periodic state re-anchoring, or direct activation-level steering.

---

## 5. Reproducibility

All scripts, datasets, raw per-query measurements, and statistical summaries are included in this repository:

```bash
# 1. Extract Layer-26 Big Five SVD probes (Apple Silicon / MLX)
uv run --with mlx --with mlx-lm --with numpy python scripts/01_extract_probes.py

# 2. Run N=200 (JA + EN) Exp 1-3 prefill measurements (Apple Silicon / MLX)
uv run --with mlx --with mlx-lm --with numpy python scripts/02_run_experiments.py --lang both --exp all

# 3. Compute paired statistics (Wilcoxon, Holm-Bonferroni, Cohen's dz, 95% Bootstrap CI)
uv run --with numpy --with scipy python scripts/03_analyze_stats.py

# 4. Regenerate 300 DPI figures
uv run --with numpy --with matplotlib python scripts/04_plot_figures.py
```

---

## License

MIT License.
