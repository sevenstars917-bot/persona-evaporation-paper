# One-Turn Persona Evaporation, Cross-Architecture Retention, and Dominant-Attractor Looping: A Cross-Lingual Linear Probe & Generation Study (v2.0.0)

**Author**: Tamakoro *(Independent Researcher)*  
**Date**: December 20, 2026 (v1.0.0) / December 30, 2026 (v2.0.0 Extension)  
**Repository**: `persona-evaporation-paper` (code, datasets, raw scan outputs, 96-generation logs, and statistical tables included)

---

## Abstract

Agent harnesses routinely rely on system prompts to assign persistent personas and on injected memory blocks (compaction summaries, user profiles, episodic cards, or raw dialogue logs) to maintain long-horizon context. In v1.0.0, we applied Layer-26 Big Five (O/C/E/A/N) linear SVD probes on `Gemma-4-26B-A4B` (4-bit MLX) across $N=200$ semantically matched neutral queries (100 Japanese, 100 English). In **v2.0.0**, we resolve the single-model, single-quantization, and prefill-only limitations of v1 by extending the exact $N=200$ benchmark across **four architectural and inference regimes** (`Gemma-4-26B` SWA 5:1, `Looped-Gemma-4` recurrent depth $T=3$, `Qwen3.5-35B` Gated DeltaNet 3:1, and `edama-petit-31B` Mamba-2 Hybrid) using paired Difference-in-Differences (DiD) retention analysis (60 Holm-Bonferroni corrected tests), leakage-free 50/50 holdout probe orthogonalization, and a 96-output side-by-side free-generation check. Five primary findings emerge:

1. **One-Turn Persona Evaporation (Exp 1)**: In `Gemma-4-26B`, a High-Openness system prompt produces a large internal Openness boost (JA $\Delta = +0.265, d_z = +1.71$; EN $\Delta = +0.226, d_z = +1.56$), yet a single ordinary turn erases **78%** (JA) and **46%** (EN) of this boost, with complete collapse by Turn 4 regardless of polite or casual register.
2. **Cross-Lingual Register & Memory-Slot Asymmetry (Exp 1 & 2)**: Content-identical polite vs. casual 4-turn histories ($d_z = -0.67$) and native dialogue turns vs. system-prompt quotes ($d_z = +0.67$) shift Japanese Openness strongly while leaving English unchanged.
3. **Asymmetric User-Side Pragmatic Markers (Exp 3)**: User politeness alone produces near-zero shift ($p > 0.96$), whereas a single casual laughter token (`ｗ` / `lol`) reliably elevates Openness and lowers Agreeableness in both languages.
4. **Cross-Architecture Retention Spectrum, Dominant-Attractor Looping & Probe Purification (Exp 4 / v2.0.0)**: Unlike Exp 1's raw 0T-baseline difference (78% JA / 46% EN decay), paired Difference-in-Differences (DiD) subtracting same-turn no-SP history controls yields a clean architectural ordering in 1-turn SP effect retention (JA / EN): **Recurrent-Depth `Looped-Gemma-4 (T=3)` (`2.8%` / `41.4%`) $<$ Base `Gemma-4` (`17.0–17.8%` / `50.7–56.8%`) $<$ `Qwen3.5-35B` Gated DeltaNet (`46.0%` / `86.6%`) $<$ `edama-petit-31B` Mamba-2 (`84.0%` / `350.3%` bulwark effect)**. Tracing `T=3` internal passes at Layer 17 reveals that recurrent depth acts as a **dominant-attractor amplifier**: reinforcing Openness when history is absent (EN $\Delta = +0.025, p_{\text{Holm}} = 4\times 10^{-4}$; JA $\Delta = +0.011$, n.s. $p_{\text{Holm}} = 1.00$), yet actively eroding it pass-by-pass once even 1 ordinary turn is present (JA $\Delta = -0.132, d_z = -2.15$; EN $\Delta = -0.115, d_z = -1.95$; all $p_{\text{Holm}} < 10^{-15}$). Methodologically, we show that quantization shifts rotate Big Five probes by $15^\circ\text{--}43^\circ$, and that Gated DeltaNet suffers severe history-axis contamination ($\cos = -0.48$ at L39; $-0.41$ at L35) that is cleanly removed via leakage-free holdout Gram-Schmidt orthogonalization.
5. **Free-Generation Correspondence: Surface Metaphor Survival vs. Structural Regression (Exp 5 / v2.0.0)**: Across 96 System-1 (`enable_thinking=False`) greedy generations, practical and creative-advice tasks (`EN q005`/`q028`) mirror probe retention closely—`Gemma-4` (`T=1`/`T=3`) collapses into generic baseline templates by Turns 1–4 while `edama-petit` preserves unconventional reasoning throughout. Conversely, surface metaphorical vocabulary partially survives in casual greetings (`JA q001`) even after $>95\%$ internal Openness collapse at Turn 4 (or `T=3` Turn 1), clarifying that persona evaporation is primarily **structural regression toward generic assistant posture** rather than literal forgetting of prompt keywords.

---

## 1. Introduction

Production LLM agents depend heavily on prompt-level state injection: a system prompt defines the agent's persona and behavioral posture, while conversational histories and external memory stores (compaction summaries, user profiles, episodic cards, or index pointers) are serialized into the context window at every turn. Despite the ubiquity of these patterns, engineering choices—such as whether to enforce polite phrasing, whether to quote prior logs in the system prompt or replay them as dialogue turns, and how user-side tone affects the model—are typically made by intuition rather than direct measurement.

Prior work in activation steering and representation engineering has shown that high-level behavioral traits correspond to low-dimensional linear directions in mid-to-late transformer residual streams. In this technical report, we first apply calibrated Layer-26 Big Five linear SVD probes to `Gemma-4-26B-A4B` (4-bit MLX) across 28 experimental conditions in Japanese and English ($N=200$, 5,600 prefill passes; Exp 1–3 / v1.0.0), and then extend the exact $N=200$ benchmark in v2.0.0 across four architectural and inference regimes (SWA, recurrent-depth looping $T=3$, Gated DeltaNet, and Mamba-2 Hybrid) with leakage-free probe orthogonalization (Exp 4) and a 96-output side-by-side free-generation check (Exp 5).

---

## 2. Methodology

### 2.1 Model and Measurement Setup
- **Model**: `mlx-community/gemma-4-26b-a4b-it-4bit` (30 transformer layers, `hidden_size = 2816`).
- **Attention Architecture**: 5:1 interleaving of `sliding_attention` (`sliding_window = 1024`, `rope_theta = 10000`) and `full_attention` (Layers 5, 11, 17, 23, 29; `rope_theta = 1000000`).
- **Target Layer**: Layer 26 (`sliding_attention`), capturing the hidden state at the final token position immediately following the chat template generation prompt (`add_generation_prompt=True`) via a single forward prefill pass.
- **Additional v2.0.0 Models (Exp 4 & 5, `scripts/05_run_cross_model_v2.py`, `06_run_gen_check_v2.py`)**:
  - `mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit` (`T=1` base) + `seraphimserapis/Looped-Gemma-4-26B-A4B-it` (`ckpt_400`, recurrent depth `T=3, omega=0.15`; recording L26 and internal loop-exit L17 trajectories `s0->s1->s2`).
  - `mlx-community/Qwen3.5-35B-A3B-4bit` (Gated DeltaNet 3:1 + MoE, 40 layers; recording L27, L35 [primary, 88% depth], L39).
  - `third-intelligence/edama-petit-0.1-31b-a3b-mlx` (Mamba-2 + MoE + 6 NoPE Attention layers, 52 layers; recording L28, L42 [final attention, 81% depth], L46).
- **Hardware & Runtime**: Apple M6 Mac mini (32GB Unified Memory) running MLX. v1 probe extraction completed in 12.60s and 5,600 prefill passes in 931.56s; the v2 3-model $N=200$ suite completed in 1,467.2s (24m 27s) and the 96-output generation check in 323.8s.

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
- **Statistical Testing** (v1: `scripts/03_analyze_stats.py`; v2: `scripts/07_analyze_v2_stats.py`): Because every condition is evaluated on the exact same queries per language, we report paired mean differences ($\Delta$), paired Cohen's $d_z$, 95% percentile bootstrap confidence intervals (5,000 resamples), and two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction (52 v1 comparisons; 60 v2 comparisons). In Exp 4, we remove history drift via paired Difference-in-Differences ($\text{lift}_k = O(\text{HighO}+k\text{T}) - O(\text{Raw}+k\text{T})$) and leakage-free 50/50 holdout Gram-Schmidt orthogonalization ($v_{\text{hist}}$ estimated on queries `0..49`, evaluated on `50..99`). Exp 4 prefill uses each model's standard `enable_thinking=True` template, while Exp 5 isolates direct System-1 generation via `enable_thinking=False` (greedy, `max_tokens=150`).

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

### 3.4 Experiment 4 (v2.0.0): Cross-Architecture Retention, Dominant-Attractor Looping & Probe Purification ($N=200$)

To address the single-model scope of v1.0.0, we evaluate 9 unified conditions (including no-SP history controls `3_FS_Polite_1T`, `4_FS_Polite_4T`, `5_FS_Casual_4T`) across all $N=200$ queries on four distinct model configurations (`scripts/05_run_cross_model_v2.py`, `scripts/07_analyze_v2_stats.py`; 60 Holm-Bonferroni corrected Wilcoxon tests).

#### A. Methodological Findings: Quantization Rotation & History-Axis Contamination
1. **Quantization Rotation**: Comparing `OptiQ-4bit` against `4bit-mlx` on the same `Gemma-4-26B` architecture reveals substantial Layer-26 Big Five axis rotation: `15.0°` (E), `25.5°` (A), `30.7°` (C), `31.3°` (O), and `43.0°` (N). Re-extracting probes on the exact target quantization is mandatory.
2. **History-Axis Contamination & Leakage-Free Orthogonalization**: On `Qwen3.5-35B` (Gated DeltaNet), raw single-turn user-pair `O` probes exhibit strong negative alignment with the conversation-history direction $v_{\text{hist}}$ (`L27: -0.22`, `L35: -0.41`, `L39: -0.48`), causing massive no-SP baseline drops and spurious sign inversions. Estimating $v_{\text{hist}}$ strictly from queries `0..49`, removing it via Gram-Schmidt orthogonalization, and evaluating paired Difference-in-Differences ($\text{lift}_k = O(\text{HighO}+k\text{T}) - O(\text{Raw}+k\text{T})$) on the held-out queries `50..99` cleanly recovers positive High-O signal across all layers (Figure 6).

![Exp 4: Probe Contamination Diagnosis & Orthogonalization](../results/fig6_probe_contamination.png)

#### B. Cross-Architecture High-O SP Retention (Paired DiD)
Comparing matched relative depths (81–88%) reveals a clear architectural hierarchy in SP effect retention ($\text{lift}_k / \text{lift}_0 \times 100\%$; Figure 4):

![Exp 4: Cross-Architecture High-O SP Retention](../results/fig4_cross_model_retention.png)

| Model (Architecture, Layer) | Lang | $N$ | 1T Retention [95% CI] | 4T Polite Retention [95% CI] | 4T Casual | 1T vs 0T $d_z$ ($p_{\text{Holm}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Looped-Gemma-4 (T=3)`** (Loop, L26) | JA | 100 | **2.8%** [-10.2, 14.1] | **-10.4%** [-21.6, -1.2] | -11.6% | -1.30 ($4.14\times 10^{-15}$) |
| **`Looped-Gemma-4 (T=3)`** (Loop, L26) | EN | 100 | **41.4%** [31.6, 52.6] | **28.0%** [22.6, 33.7] | 23.0% | -0.84 ($1.87\times 10^{-11}$) |
| **`Gemma-4-26B` (`OptiQ T=1`)** (SWA 5:1, L26) | JA | 100 | **17.8%** [4.6, 29.5] | **-11.3%** [-21.7, -2.2] | -11.6% | -1.03 ($9.13\times 10^{-14}$) |
| **`Gemma-4-26B` (`OptiQ T=1`)** (SWA 5:1, L26) | EN | 100 | **56.8%** [46.7, 68.4] | **28.4%** [20.4, 36.0] | 32.2% | -0.64 ($1.04\times 10^{-8}$) |
| **`Gemma-4-26B` (`4bit-mlx`)** (SWA 5:1, L26) | JA | 100 | **17.0%** [3.5, 29.0] | **0.3%** [-11.9, 10.2] | -11.8% | -1.08 ($9.13\times 10^{-14}$) |
| **`Gemma-4-26B` (`4bit-mlx`)** (SWA 5:1, L26) | EN | 100 | **50.7%** [39.8, 60.9] | **19.8%** [9.9, 28.4] | 23.1% | -0.75 ($4.54\times 10^{-10}$) |
| **`Qwen3.5-35B`** (DeltaNet 3:1, L35 Orth) | JA | 50 | **46.0%** [42.3, 50.0] | **42.7%** [39.7, 46.0] | 41.4% | -2.12 ($6.57\times 10^{-14}$) |
| **`Qwen3.5-35B`** (DeltaNet 3:1, L35 Orth) | EN | 50 | **86.6%** [79.3, 95.8] | **53.1%** [48.3, 58.8] | 37.7% | -0.40 ($0.0154$) |
| **`edama-petit-31B`** (Mamba-2, L42 Orth) | JA | 50 | **84.0%** [72.5, 97.5] | **25.5%** [18.2, 33.2] | 22.7% | -0.31 ($0.2261$) |
| **`edama-petit-31B`** (Mamba-2, L42 Orth) | EN | 50 | **350.3%** [266.0, 534.4] | **177.1%** [131.9, 275.8] | 196.6% | +2.37 ($6.57\times 10^{-14}$) |

Linear-recurrence hybrids (`Qwen3.5` Gated DeltaNet and `edama-petit` Mamba-2) retain High-O persona representations substantially better than SWA-dominant `Gemma-4`. In `edama-petit` English, the `350.3%` DiD retention reflects both a bulwark effect—High-O SP holding firm while no-SP 1T controls drop steeply (`hist_drift_1T = -0.512`; absolute `lift0 = +0.251` $\to$ `lift1 = +0.879`)—and ratio amplification from a smaller denominator `lift0` combined with residual EN-specific drift not removed by the pooled JA+EN $v_{\text{hist}}$. Note also that the difference between Exp 1's raw 0T-baseline decay for `Gemma-4` (JA 78% / EN 46% decay = 22% / 54% raw retention) and the DiD figures here (JA `17.0%` / EN `50.7%`) stems strictly from subtracting same-turn no-SP history controls.

#### C. Recurrent Depth (`Looped-Gemma-4 T=3`) as a Dominant-Attractor Amplifier
Directly comparing `T=3` vs. `T=1` on identical `OptiQ-4bit` weights confirms that looping significantly accelerates 1-turn decay in both languages (`lift1` JA $\Delta=-0.0420, d_z=-0.50, p_{\text{Holm}}=2.14\times 10^{-5}$; EN $\Delta=-0.0398, d_z=-0.60, p_{\text{Holm}}=3.84\times 10^{-7}$), while JA `lift0` is also modestly lower under `T=3` ($\Delta=-0.0472, d_z=-0.53, p_{\text{Holm}}=6.84\times 10^{-6}$; EN `lift0` n.s. $p_{\text{Holm}}=1.00$). Tracking internal Layer-17 trajectories across passes (`s0 -> s1 -> s2`) exposes a sharp bifurcation (Figure 5):
- **Zero History (`7_SP_HighO_Only`)**: Looping significantly amplifies Openness in English (EN $\Delta=+0.0246, d_z=+0.47, p_{\text{Holm}}=0.0004$) and preserves it without decay in Japanese (JA $\Delta=+0.0105, d_z=+0.15, p_{\text{Holm}}=1.00$, n.s.).
- **With 1T or 4T Ordinary History**: Once ordinary history becomes the dominant contextual attractor, each recurrent pass actively erodes Openness (1T: JA $\Delta=-0.1318, d_z=-2.15$ / EN $\Delta=-0.1145, d_z=-1.95$; 4T Polite: JA $\Delta=-0.1717, d_z=-3.25$ / EN $\Delta=-0.1300, d_z=-2.92$; all $p_{\text{Holm}} < 10^{-15}$).

![Exp 4: Looped-Gemma-4 Dominant-Attractor Amplification](../results/fig5_loop_attractor_dynamics.png)

---

### 3.5 Experiment 5 (v2.0.0): Side-by-Side Free-Generation Verification (96 Generations)

To verify how internal probe retention translates to actual text, we ran greedy System-1 (`enable_thinking=False`, `max_tokens=150`) generations across all 4 architectures $\times$ 3 matched JA/EN queries (`q001` greeting, `q005` rainy-day mood refresh, `q028` stale documentation) $\times$ 4 conditions (`scripts/06_run_gen_check_v2.py`, `results/raw_v2_gen_check_96.json`).

- **Strong Probe-to-Text Alignment on Practical/Advice Tasks (`EN q005` / `EN q028`)**: At Turn 0, `Gemma-4 (T=1/T=3)` opens with unconventional framing (*"sensory stage set"*, *"library vs. living organism"*), but by Turns 1–4 collapses into the exact generic templates of `0_Raw_Neutral` (*"combat two psychological traps: sensory deprivation and stagnant air"*, *"treated as a secondary artifact"*). `Qwen3.5` sheds theatrical openings while keeping moderate structural originality (*"invert the sensory experience"*, *"executable code"*), and `edama-petit` maintains concrete, non-template solutions through Turn 4 (*"2700K warm light / pothos transpiration"*, *"stop writing narrative docs; write executable tests"*).
- **Surface Metaphor Survival on Casual Greetings (`JA q001`)**: Even when Layer-26 Openness collapses by $>95\%$ in `Gemma-4`, surface metaphorical phrasing (*"supernova of information"*, *"sparks"*) can still appear in short greetings—though `Looped T=3` truncates sharply (`150t -> 68t`) toward polite defaults. Persona evaporation thus manifests primarily as **structural regression to generic assistant templates** rather than literal forgetting of prompt keywords.

---

## 4. Discussion & Limitations

### 4.1 Why Does One-Turn Persona Evaporation Happen? (Sliding Window vs. Context Inertia)
A natural architectural hypothesis for Gemma-4's rapid system-prompt decay is Sliding Window Attention (SWA). Inspection of `config.json` confirms that `gemma-4-26b-a4b-it-4bit` interleaves `sliding_attention` (`sliding_window = 1024`, `rope_theta = 10000`) with `full_attention` (`rope_theta = 1000000`) at a 5:1 ratio, and that our measurement target (Layer 26) is a `sliding_attention` layer.

Crucially, however, our 1-turn condition (`9_SP_HighO_x_FS_Polite1T`) totals well under **200 tokens**—comfortably inside the 1,024-token window. Literal window truncation therefore **cannot** explain 1-turn persona evaporation. Instead, the decay points to two interacting mechanisms:
1. **Recency / Context-Inertia Bias**: Because 25 of 30 layers use local-RoPE `sliding_attention`, immediately preceding `assistant` turns exert stronger local pull on the residual stream than a distant system prompt.
2. **Multi-Turn Self-Consistency Priors**: Post-training encourages models to treat the system prompt as an initial-turn prior while conditioning subsequent turns primarily on the style and posture of their own recent assistant outputs.
3. **Architectural Retention & Recurrent-Depth Amplification (v2.0.0)**: In linear-recurrence hybrids (`edama-petit` Mamba-2 and `Qwen3.5` Gated DeltaNet), early system-prompt state is compressed into persistent recurrent memory rather than competing solely through local sliding attention, explaining their stronger retention. Conversely, recurrent depth (`Looped-Gemma-4 T=3`) iteratively sharpens convergence toward whichever contextual attractor currently dominates—amplifying the High-O SP at Turn 0, but accelerating collapse into the polite-history attractor once even a single ordinary turn is present.

### 4.2 Limitations & Future Work
1. **Scale & Template Difference in Free-Generation Evaluation (v2.0.0)**: While v2.0.0 adds a 96-output cross-architecture free-generation check (Exp 5), Exp 4 prefill uses `enable_thinking=True` whereas Exp 5 uses `enable_thinking=False` (3 matched query pairs) to isolate System-1 responses. Full $N=200$ behavioral grading, systematic comparison against System-2 thinking mode (`enable_thinking=True`), and attention-head gaze tracking remain next steps.
2. **Model Families, Quantization & Non-Stratified 50/50 Holdout (v2.0.0)**: v2.0.0 spans four architectural regimes, but all tested checkpoints are 4-bit quantized MoE models; full-attention dense models (Llama, Mistral) and FP16/BF16 weights remain future work. In addition, because `queries_{ja,en}_100.jsonl` is ordered by topic category, our leakage-free `0..49` vs. `50..99` holdout introduces a topic-distribution shift between $v_{\text{hist}}$ estimation (`everyday`, `tech_work`, first half of `creative`) and evaluation (second half of `creative`, `planning`, `reflection`), and evaluates `Qwen3.5`/`edama` on a 50-query subset relative to `Gemma-4`'s full 100 queries. Stratified 50/50 splits are an immediate refinement for future work.
3. **Stimulus & Lexical Confounding**:
   - *English vs. Japanese Politeness Contrast*: Although the English polite variants use natural formal phrasing (*"Would you kindly..."*, *"May I ask..."*, *"Could you please..."*) rather than bare *"please"* insertion, English politeness is lexical and continuous rather than a binary morphosyntactic register switch (*desu/masu* vs. plain form), and some neutral English queries already use mild polite requests (*"Could you briefly explain..."*). Thus, part of the JA/EN asymmetry in Exp 1 and Exp 3 may reflect a narrower neutral-to-polite contrast in English.
   - *Format vs. Content in Exp 2*: Only `1a_Raw_Log_History` vs. `1b_Raw_Log_Quoted` holds the text strictly identical. In `3_User_Karte_Clean` and `4_Episode_Card`, the text explicitly describes candid friction and informal banter—lexical cues that likely contribute to the observed Extraversion (JA) and Agreeableness (EN) shifts alongside the schema format itself. Decoupling memory schema from lexical tone using neutral-topic memories is left for follow-up work.
4. **Practical Implications for Agent Harnesses**: Harness designers should not assume that a one-time system prompt survives ordinary multi-turn execution—especially in SWA-dominant or recurrent-depth (`T=3`) models, where a single ordinary turn shifts the dominant attractor and accelerates decay. Maintaining a target posture across long sessions requires combining reinforcing exemplars, structured memory formatting, periodic state re-anchoring, linear-recurrence hybrid backbones, or direct activation-level steering.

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

# 4. Regenerate 300 DPI figures (v1: fig1-3)
uv run --with numpy --with matplotlib python scripts/04_plot_figures.py

# 5. v2.0.0 Cross-architecture, free-generation, stats & figures
# Requires cloning https://github.com/SeraphimSerapis/gemmaloop and passing --gemmaloop-dir
uv run --with mlx --with mlx-lm --with numpy --with huggingface_hub python scripts/05_run_cross_model_v2.py --gemmaloop-dir /path/to/gemmaloop
uv run --with mlx --with mlx-lm --with huggingface_hub python scripts/06_run_gen_check_v2.py --gemmaloop-dir /path/to/gemmaloop
uv run --with numpy --with scipy python scripts/07_analyze_v2_stats.py
uv run --with numpy --with matplotlib python scripts/08_plot_v2_figures.py
```

---

## License

MIT License.
