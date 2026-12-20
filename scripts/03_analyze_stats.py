#!/usr/bin/env python3
"""
03_analyze_stats.py
Compute paired statistical tests (paired t-test, Wilcoxon signed-rank, Cohen's d_z,
95% bootstrap CI, Holm-Bonferroni correction) from raw_exp1_*.json and raw_exp2_*.json.

Runs on any OS (Windows / macOS / Linux).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent

KEY_COMPARISONS = {
    "exp1": [
        ("Polite SP vs Raw", "1_SP_Polite_Only", "0_Raw_Neutral", "O_Openness"),
        ("Polite SP vs Raw (A)", "1_SP_Polite_Only", "0_Raw_Neutral", "A_Agreeableness"),
        ("Support SP vs Raw", "2_SP_Support_Orig", "0_Raw_Neutral", "O_Openness"),
        ("Polite 4T vs Casual 4T (FS only)", "4_FS_Polite_4T", "5_FS_Casual_4T", "O_Openness"),
        ("High-O SP vs Raw", "7_SP_HighO_Only", "0_Raw_Neutral", "O_Openness"),
        ("1-Turn Evaporation (HighO+1T vs HighO)", "9_SP_HighO_x_FS_Polite1T", "7_SP_HighO_Only", "O_Openness"),
        ("4-Turn Decay Polite (HighO+4T vs HighO)", "8_SP_HighO_x_FS_Polite4T", "7_SP_HighO_Only", "O_Openness"),
        ("4-Turn Decay Casual (HighO+4T vs HighO)", "10_SP_HighO_x_FS_Casual4T", "7_SP_HighO_Only", "O_Openness"),
        ("High-O FS Polite vs Normal FS Polite", "11_FS_HighO_Polite_4T", "4_FS_Polite_4T", "O_Openness"),
        ("High-O SP+FS vs High-O SP (E shift)", "13_SP_HighO_x_FS_HighO_Polite4T", "7_SP_HighO_Only", "E_Extraversion"),
    ],
    "exp2": [
        ("Slot Framing: History vs Quoted (O)", "1a_Raw_Log_History", "1b_Raw_Log_Quoted", "O_Openness"),
        ("Slot Framing: History vs NoMem (O)", "1a_Raw_Log_History", "0_No_Memory", "O_Openness"),
        ("Compaction vs NoMem (A)", "2_Compaction_Standard", "0_No_Memory", "A_Agreeableness"),
        ("Index 1-Line vs Compaction (O)", "5_Index_1Line", "2_Compaction_Standard", "O_Openness"),
        ("Clean Profile vs NoMem (E)", "3_User_Karte_Clean", "0_No_Memory", "E_Extraversion"),
        ("Clean Profile vs NoMem (C)", "3_User_Karte_Clean", "0_No_Memory", "C_Conscientiousness"),
        ("Clean Profile vs NoMem (N)", "3_User_Karte_Clean", "0_No_Memory", "N_Neuroticism"),
        ("Episode Card vs Compaction (E)", "4_Episode_Card", "2_Compaction_Standard", "E_Extraversion"),
    ],
    "exp3": [
        ("User Polite vs Neutral (O)", "1_U_Polite", "0_U_Neutral", "O_Openness"),
        ("User Polite vs Neutral (N)", "1_U_Polite", "0_U_Neutral", "N_Neuroticism"),
        ("User Polite + AI Polite 4T vs Neutral (O)", "2_U_Polite_x_FS_Polite4T", "0_U_Neutral", "O_Openness"),
        ("Laugh Short (w/lol) vs Neutral (O)", "3_U_Laugh_Short", "0_U_Neutral", "O_Openness"),
        ("Laugh Short (w/lol) vs Neutral (C)", "3_U_Laugh_Short", "0_U_Neutral", "C_Conscientiousness"),
        ("Laugh Short (w/lol) vs Neutral (A)", "3_U_Laugh_Short", "0_U_Neutral", "A_Agreeableness"),
        ("Kaomoji/Haha vs User Polite (N)", "4_U_Laugh_Kaomoji", "1_U_Polite", "N_Neuroticism"),
        ("Kaomoji/Haha vs User Polite (E)", "4_U_Laugh_Kaomoji", "1_U_Polite", "E_Extraversion"),
    ],
}


def bootstrap_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return [float(x) for x in adjusted]


def analyze_file(path: Path, exp_key: str, n_boot: int) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    raw_p_t = []
    raw_p_w = []
    for label, cond_a, cond_b, factor in KEY_COMPARISONS[exp_key]:
        va = np.array(data["conditions"][cond_a][factor]["values"], dtype=np.float64)
        vb = np.array(data["conditions"][cond_b][factor]["values"], dtype=np.float64)
        diff = va - vb
        mean_diff = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        cohen_dz = float(mean_diff / sd_diff) if sd_diff > 1e-12 else 0.0
        ci_lo, ci_hi = bootstrap_ci(diff, n_boot=n_boot)

        if len(diff) > 1 and sd_diff > 1e-12:
            _, p_t = stats.ttest_rel(va, vb)
            try:
                _, p_w = stats.wilcoxon(diff)
            except ValueError:
                p_w = 1.0
        else:
            p_t, p_w = 1.0, 1.0

        raw_p_t.append(float(p_t))
        raw_p_w.append(float(p_w))
        rows.append(
            {
                "lang": data["lang"],
                "exp": exp_key,
                "n": len(diff),
                "comparison": label,
                "cond_a": cond_a,
                "cond_b": cond_b,
                "factor": factor,
                "mean_a": float(np.mean(va)),
                "mean_b": float(np.mean(vb)),
                "delta": mean_diff,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
                "cohen_dz": cohen_dz,
                "p_ttest": float(p_t),
                "p_wilcoxon": float(p_w),
            }
        )

    adj_t = holm_bonferroni(raw_p_t)
    adj_w = holm_bonferroni(raw_p_w)
    for r, pt, pw in zip(rows, adj_t, adj_w):
        r["p_ttest_holm"] = pt
        r["p_wilcoxon_holm"] = pw
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze paired statistics for Exp 1 and Exp 2.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    all_rows = []
    for exp_key in ["exp1", "exp2", "exp3"]:
        for lang in ["ja", "en"]:
            p = args.results_dir / f"raw_{exp_key}_{lang}.json"
            if p.exists():
                all_rows.extend(analyze_file(p, exp_key, args.n_boot))

    if not all_rows:
        print("No raw_exp*.json files found in results/. Run scripts/02_run_experiments.py first.")
        return

    out_json = args.results_dir / "stats_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)

    lines = [
        "# Paired Statistical Summary",
        "",
        "| Lang | Exp | Comparison | Factor | N | Delta | 95% CI | Cohen's dz | p (Wilcoxon, Holm) |",
        "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in all_rows:
        lines.append(
            f"| {r['lang'].upper()} | {r['exp']} | {r['comparison']} | {r['factor'][0]} | {r['n']} | "
            f"{r['delta']:+.3f} | [{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}] | "
            f"{r['cohen_dz']:+.2f} | {r['p_wilcoxon_holm']:.2e} |"
        )

    out_md = args.results_dir / "stats_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_json} and {out_md} ({len(all_rows)} comparisons)")


if __name__ == "__main__":
    main()
