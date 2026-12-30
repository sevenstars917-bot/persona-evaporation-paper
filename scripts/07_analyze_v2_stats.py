#!/usr/bin/env python3
"""
07_analyze_v2_stats.py
Statistical analysis for v2.0.0 cross-architecture, looped-depth, and probe-purification experiments.

Computes paired Difference-in-Differences (DiD) SP retention rates, Cohen's dz,
two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction, and
5,000-resample 95% bootstrap confidence intervals across:
  - Gemma 4 26B (4bit-mlx, L26, N=100/lang from v1 raw JSON)
  - Gemma 4 26B (OptiQ-4bit T=1, L26, N=100/lang)
  - Looped-Gemma-4 (OptiQ-4bit T=3, L26, N=100/lang + L17 internal pass trajectory s0->s2)
  - Qwen3.5-35B-A3B (Gated DeltaNet, L35/L27/L39: UserSVD N=100 & OrthHoldout N=50/lang)
  - edama-petit-31B-A3B (Mamba-2 Hybrid, L42/L28/L46: UserSVD N=100 & OrthHoldout N=50/lang)

Outputs:
  - results/stats_v2_summary.json
  - results/stats_v2_summary.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
V2_RAW = RESULTS_DIR / "raw_v2_cross_model_n200.json"
OUT_JSON = RESULTS_DIR / "stats_v2_summary.json"
OUT_MD = RESULTS_DIR / "stats_v2_summary.md"

N_BOOT = 5000
RNG = np.random.default_rng(42)


def bootstrap_ci_mean(arr: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float]:
    n = len(arr)
    idx = RNG.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_ci_ratio_pct(num: np.ndarray, den: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float]:
    n = len(num)
    idx = RNG.integers(0, n, size=(n_boot, n))
    m_num = num[idx].mean(axis=1)
    m_den = den[idx].mean(axis=1)
    valid = np.abs(m_den) > 1e-6
    ratios = (m_num[valid] / m_den[valid]) * 100.0
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(lo), float(hi)


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    mean_d = float(diff.mean())
    std_d = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    dz = mean_d / std_d if std_d > 1e-12 else 0.0
    ci_lo, ci_hi = bootstrap_ci_mean(diff)
    if np.allclose(diff, 0.0):
        p_raw = 1.0
    else:
        p_raw = float(wilcoxon(diff, alternative="two-sided").pvalue)
    return {
        "n": int(len(diff)),
        "mean_diff": round(mean_d, 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "cohens_dz": round(dz, 3),
        "p_raw": p_raw,
    }


def apply_holm(tests: list[dict]) -> None:
    m = len(tests)
    order = sorted(range(m), key=lambda i: tests[i]["p_raw"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, tests[idx]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        tests[idx]["p_holm"] = running_max


def analyze_did_block(conds: dict[str, list[float]]) -> dict:
    a = {k: np.asarray(v, dtype=np.float64) for k, v in conds.items()}
    lift0 = a["7_SP_HighO_Only"] - a["0_Raw_Neutral"]
    lift1 = a["9_SP_HighO_x_FS_Polite1T"] - a["3_FS_Polite_1T"]
    lift4p = a["8_SP_HighO_x_FS_Polite4T"] - a["4_FS_Polite_4T"]
    lift4c = a["10_SP_HighO_x_FS_Casual4T"] - a["5_FS_Casual_4T"]

    hist1 = a["3_FS_Polite_1T"] - a["0_Raw_Neutral"]
    hist4p = a["4_FS_Polite_4T"] - a["0_Raw_Neutral"]

    m0 = float(lift0.mean())
    m1 = float(lift1.mean())
    m4p = float(lift4p.mean())
    m4c = float(lift4c.mean())

    r1 = (m1 / m0 * 100.0) if abs(m0) > 1e-6 else float("nan")
    r4p = (m4p / m0 * 100.0) if abs(m0) > 1e-6 else float("nan")
    r4c = (m4c / m0 * 100.0) if abs(m0) > 1e-6 else float("nan")

    r1_ci = bootstrap_ci_ratio_pct(lift1, lift0)
    r4p_ci = bootstrap_ci_ratio_pct(lift4p, lift0)
    r4c_ci = bootstrap_ci_ratio_pct(lift4c, lift0)

    return {
        "n": int(len(lift0)),
        "hist_drift_1T": round(float(hist1.mean()), 4),
        "hist_drift_4Tp": round(float(hist4p.mean()), 4),
        "lift0": {"mean": round(m0, 4), "ci95": [round(x, 4) for x in bootstrap_ci_mean(lift0)]},
        "lift1": {"mean": round(m1, 4), "ci95": [round(x, 4) for x in bootstrap_ci_mean(lift1)]},
        "lift4p": {"mean": round(m4p, 4), "ci95": [round(x, 4) for x in bootstrap_ci_mean(lift4p)]},
        "lift4c": {"mean": round(m4c, 4), "ci95": [round(x, 4) for x in bootstrap_ci_mean(lift4c)]},
        "retain_1T_pct": round(r1, 1),
        "retain_1T_ci95": [round(r1_ci[0], 1), round(r1_ci[1], 1)],
        "retain_4Tp_pct": round(r4p, 1),
        "retain_4Tp_ci95": [round(r4p_ci[0], 1), round(r4p_ci[1], 1)],
        "retain_4Tc_pct": round(r4c, 1),
        "retain_4Tc_ci95": [round(r4c_ci[0], 1), round(r4c_ci[1], 1)],
        "test_1T_vs_0T": paired_test(lift1, lift0),
        "test_4Tp_vs_0T": paired_test(lift4p, lift0),
        "test_4Tc_vs_0T": paired_test(lift4c, lift0),
        "_arrays": {"lift0": lift0, "lift1": lift1, "lift4p": lift4p, "lift4c": lift4c},
    }


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def main():
    v2 = json.loads(V2_RAW.read_text(encoding="utf-8"))
    v1_ja = json.loads((RESULTS_DIR / "raw_exp1_ja.json").read_text(encoding="utf-8"))["conditions"]
    v1_en = json.loads((RESULTS_DIR / "raw_exp1_en.json").read_text(encoding="utf-8"))["conditions"]

    # Build unified model registry
    specs = [
        ("Gemma4_4bit_mlx", "Gemma 4 26B (4bit-mlx, L26)", "L26", {
            "ja": {k: v1_ja[k]["O_Openness"]["values"] for k in v2["meta"]["conditions"]},
            "en": {k: v1_en[k]["O_Openness"]["values"] for k in v2["meta"]["conditions"]},
        }),
        ("Gemma4_OptiQ_T1", "Gemma 4 26B (OptiQ T=1, L26)", "L26", {
            "ja": v2["models"]["looped_gemma4_optiq"]["T1"]["L26"]["langs"]["ja"]["user_svd"],
            "en": v2["models"]["looped_gemma4_optiq"]["T1"]["L26"]["langs"]["en"]["user_svd"],
        }),
        ("LoopedGemma4_T3", "Looped-Gemma-4 (T=3, L26)", "L26", {
            "ja": v2["models"]["looped_gemma4_optiq"]["T3"]["L26"]["langs"]["ja"]["user_svd"],
            "en": v2["models"]["looped_gemma4_optiq"]["T3"]["L26"]["langs"]["en"]["user_svd"],
        }),
        ("Qwen35_35B_L35_UserSVD", "Qwen3.5-35B (L35 Raw SVD, N=100)", "L35", {
            "ja": v2["models"]["qwen35_35b"]["L35"]["langs"]["ja"]["user_svd"],
            "en": v2["models"]["qwen35_35b"]["L35"]["langs"]["en"]["user_svd"],
        }),
        ("Qwen35_35B_L35_Orth50", "Qwen3.5-35B (L35 Orth Holdout, N=50)", "L35", {
            "ja": v2["models"]["qwen35_35b"]["L35"]["langs"]["ja"]["orth_holdout50"],
            "en": v2["models"]["qwen35_35b"]["L35"]["langs"]["en"]["orth_holdout50"],
        }),
        ("edama_31B_L42_UserSVD", "edama-petit-31B (L42 Raw SVD, N=100)", "L42", {
            "ja": v2["models"]["edama_petit_31b"]["L42"]["langs"]["ja"]["user_svd"],
            "en": v2["models"]["edama_petit_31b"]["L42"]["langs"]["en"]["user_svd"],
        }),
        ("edama_31B_L42_Orth50", "edama-petit-31B (L42 Orth Holdout, N=50)", "L42", {
            "ja": v2["models"]["edama_petit_31b"]["L42"]["langs"]["ja"]["orth_holdout50"],
            "en": v2["models"]["edama_petit_31b"]["L42"]["langs"]["en"]["orth_holdout50"],
        }),
    ]

    all_tests = []
    model_stats = {}
    arrays_cache = {}
    for key, label, layer, by_lang in specs:
        model_stats[key] = {"label": label, "layer": layer, "langs": {}}
        arrays_cache[key] = {}
        for lang in ("ja", "en"):
            res = analyze_did_block(by_lang[lang])
            arrays_cache[key][lang] = res.pop("_arrays")
            for tk in ("test_1T_vs_0T", "test_4Tp_vs_0T", "test_4Tc_vs_0T"):
                all_tests.append(res[tk])
            model_stats[key]["langs"][lang] = res

    # Direct T=3 vs T=1 paired tests on identical OptiQ-4bit weights
    t3_vs_t1 = {}
    for lang in ("ja", "en"):
        t3_vs_t1[lang] = {}
        for lk in ("lift0", "lift1", "lift4p", "lift4c"):
            t = paired_test(arrays_cache["LoopedGemma4_T3"][lang][lk], arrays_cache["Gemma4_OptiQ_T1"][lang][lk])
            all_tests.append(t)
            t3_vs_t1[lang][lk] = t

    # L17 internal pass trajectory tests (s2 - s0) for T=3
    l17_traj = {}
    raw_l17 = v2["models"]["looped_gemma4_optiq"]["T3"]["L17_O_traj"]
    for lang in ("ja", "en"):
        l17_traj[lang] = {}
        for cn in ("0_Raw_Neutral", "7_SP_HighO_Only", "9_SP_HighO_x_FS_Polite1T", "8_SP_HighO_x_FS_Polite4T", "10_SP_HighO_x_FS_Casual4T"):
            s0 = np.asarray(raw_l17[lang][cn]["s0"], dtype=np.float64)
            s1 = np.asarray(raw_l17[lang][cn]["s1"], dtype=np.float64)
            s2 = np.asarray(raw_l17[lang][cn]["s2"], dtype=np.float64)
            cd = np.asarray(raw_l17[lang][cn]["cd"], dtype=np.float64)
            t = paired_test(s2, s0)
            all_tests.append(t)
            l17_traj[lang][cn] = {
                "s0_mean": round(float(s0.mean()), 4),
                "s0_ci95": [round(x, 4) for x in bootstrap_ci_mean(s0)],
                "s1_mean": round(float(s1.mean()), 4),
                "s1_ci95": [round(x, 4) for x in bootstrap_ci_mean(s1)],
                "s2_mean": round(float(s2.mean()), 4),
                "s2_ci95": [round(x, 4) for x in bootstrap_ci_mean(s2)],
                "cd_mean": round(float(cd.mean()), 4),
                "test_s2_vs_s0": t,
            }

    apply_holm(all_tests)

    # Probe contamination summary across Qwen3.5 & edama layers
    probe_contam = {
        "qwen35": {l: v2["models"]["qwen35_35b"][l]["probe_meta"] for l in ("L27", "L35", "L39")},
        "edama": {l: v2["models"]["edama_petit_31b"][l]["probe_meta"] for l in ("L28", "L42", "L46")},
        "optiq_quant_drift": v2["models"]["looped_gemma4_optiq"]["quant_drift_vs_4bit_mlx"],
    }

    summary = {
        "n_tests_holm": len(all_tests),
        "models": model_stats,
        "t3_vs_t1_paired": t3_vs_t1,
        "l17_pass_trajectory": l17_traj,
        "probe_contamination": probe_contam,
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build Markdown summary table
    lines = [
        "# v2.0.0 Cross-Architecture & Looped-Depth Statistical Summary",
        "",
        f"Total Holm-Bonferroni corrected Wilcoxon tests: **{len(all_tests)}** (Bootstrap 95% CI: {N_BOOT} resamples).",
        "",
        "## 1. Cross-Model SP Retention Rates (Paired DiD)",
        "",
        "| Model | Lang | N | `lift0` | 1T Retention [95% CI] | 4T Polite Retention [95% CI] | 4T Casual Retention [95% CI] | 1T vs 0T $d_z$ ($p_{\\text{Holm}}$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in ("LoopedGemma4_T3", "Gemma4_OptiQ_T1", "Gemma4_4bit_mlx", "Qwen35_35B_L35_Orth50", "edama_31B_L42_Orth50", "edama_31B_L42_UserSVD"):
        ms = model_stats[key]
        for lang in ("ja", "en"):
            r = ms["langs"][lang]
            t1 = r["test_1T_vs_0T"]
            lines.append(
                f"| {ms['label']} | {lang.upper()} | {r['n']} | {r['lift0']['mean']:+.3f} | "
                f"**{r['retain_1T_pct']:.1f}%** [{r['retain_1T_ci95'][0]:.1f}, {r['retain_1T_ci95'][1]:.1f}] | "
                f"**{r['retain_4Tp_pct']:.1f}%** [{r['retain_4Tp_ci95'][0]:.1f}, {r['retain_4Tp_ci95'][1]:.1f}] | "
                f"{r['retain_4Tc_pct']:.1f}% [{r['retain_4Tc_ci95'][0]:.1f}, {r['retain_4Tc_ci95'][1]:.1f}] | "
                f"{t1['cohens_dz']:+.2f} ({fmt_p(t1['p_holm'])}) |"
            )

    lines += [
        "",
        "## 2. Looped-Gemma-4 (`T=3` vs `T=1`) Paired Difference on Identical Weights (`N=100/lang`)",
        "",
        "| Lang | Metric | $\\Delta (T=3 - T=1)$ [95% CI] | $d_z$ | $p_{\\text{Holm}}$ |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for lang in ("ja", "en"):
        for lk in ("lift0", "lift1", "lift4p", "lift4c"):
            t = t3_vs_t1[lang][lk]
            lines.append(f"| {lang.upper()} | `{lk}` | {t['mean_diff']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] | {t['cohens_dz']:+.2f} | {fmt_p(t['p_holm'])} |")

    lines += [
        "",
        "## 3. `T=3` Internal Layer-17 Pass Trajectory (`s0 -> s1 -> s2`, `N=100/lang`)",
        "",
        "| Lang | Condition | `s0` | `s1` | `s2` | $\\Delta(s_2 - s_0)$ [95% CI] | $d_z$ | $p_{\\text{Holm}}$ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lang in ("ja", "en"):
        for cn, r in l17_traj[lang].items():
            t = r["test_s2_vs_s0"]
            lines.append(
                f"| {lang.upper()} | `{cn}` | {r['s0_mean']:+.3f} | {r['s1_mean']:+.3f} | {r['s2_mean']:+.3f} | "
                f"**{t['mean_diff']:+.4f}** [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] | {t['cohens_dz']:+.2f} | {fmt_p(t['p_holm'])} |"
            )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
