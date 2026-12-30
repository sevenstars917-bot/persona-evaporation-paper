#!/usr/bin/env python3
"""
08_plot_v2_figures.py
Generate publication-ready 300 DPI figures for v2.0.0:
  - results/fig4_cross_model_retention.png
  - results/fig5_loop_attractor_dynamics.png
  - results/fig6_probe_contamination.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
STATS_JSON = RESULTS_DIR / "stats_v2_summary.json"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def plot_fig4_cross_model(stats: dict):
    # Matches table ordering in technical reports: T=3 -> OptiQ T=1 -> 4bit-mlx -> Qwen3.5 -> edama
    models = [
        ("LoopedGemma4_T3", "Looped-Gemma-4\n(T=3 Loop)"),
        ("Gemma4_OptiQ_T1", "Gemma 4 26B\n(SWA OptiQ T=1)"),
        ("Gemma4_4bit_mlx", "Gemma 4 26B\n(SWA 4bit-mlx)"),
        ("Qwen35_35B_L35_Orth50", "Qwen3.5-35B\n(DeltaNet, Orth)"),
        ("edama_31B_L42_Orth50", "edama-petit-31B\n(Mamba-2, Orth)"),
    ]
    colors = ["#c0392b", "#f39c12", "#e67e22", "#2980b9", "#27ae60"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=False)
    for ax, (lang, title) in zip(axes, [("ja", "Japanese (JA)"), ("en", "English (EN)")]):
        x = np.arange(len(models))
        w = 0.36
        r1 = [stats["models"][k]["langs"][lang]["retain_1T_pct"] for k, _ in models]
        r4 = [stats["models"][k]["langs"][lang]["retain_4Tp_pct"] for k, _ in models]
        e1_lo = [r - stats["models"][k]["langs"][lang]["retain_1T_ci95"][0] for r, (k, _) in zip(r1, models)]
        e1_hi = [stats["models"][k]["langs"][lang]["retain_1T_ci95"][1] - r for r, (k, _) in zip(r1, models)]
        e4_lo = [r - stats["models"][k]["langs"][lang]["retain_4Tp_ci95"][0] for r, (k, _) in zip(r4, models)]
        e4_hi = [stats["models"][k]["langs"][lang]["retain_4Tp_ci95"][1] - r for r, (k, _) in zip(r4, models)]

        b1 = ax.bar(x - w / 2, r1, w, color=colors, alpha=0.90, edgecolor="#222", linewidth=0.7,
                    yerr=[e1_lo, e1_hi], capsize=3, error_kw={"lw": 1.0})
        b4 = ax.bar(x + w / 2, r4, w, color=colors, alpha=0.45, edgecolor="#222", linewidth=0.7, hatch="//",
                    yerr=[e4_lo, e4_hi], capsize=3, error_kw={"lw": 1.0})

        ax.axhline(100, color="#666", linestyle="--", linewidth=0.9)
        ax.axhline(0, color="#222", linewidth=0.8)

        pad = 3 if lang == "ja" else 12
        for rect, val, hi, lo in zip(b1, r1, e1_hi, e1_lo):
            y_pos = (val + hi + pad) if val >= 0 else (val - lo - pad)
            va = "bottom" if val >= 0 else "top"
            ax.text(rect.get_x() + rect.get_width() / 2, y_pos, f"{val:.0f}%",
                    ha="center", va=va, fontsize=8.0, fontweight="bold")
        for rect, val, hi, lo in zip(b4, r4, e4_hi, e4_lo):
            y_pos = (val + hi + pad) if val >= 0 else (val - lo - pad)
            va = "bottom" if val >= 0 else "top"
            ax.text(rect.get_x() + rect.get_width() / 2, y_pos, f"{val:.0f}%",
                    ha="center", va=va, fontsize=7.8)

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in models], fontsize=7.8)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("SP Effect Retention (% of 0T Lift, DiD)")
        if lang == "ja":
            ax.set_ylim(-35, 128)
        else:
            ax.set_ylim(-15, 610)
        ax.grid(axis="y", alpha=0.25)

    # Neutral legend patches so bar fill style is not confused with model hue
    legend_handles = [
        Patch(facecolor="#7f8c8d", alpha=0.90, edgecolor="#222", label="After 1 Turn (Polite)"),
        Patch(facecolor="#7f8c8d", alpha=0.45, edgecolor="#222", hatch="//", label="After 4 Turns (Polite)"),
        Line2D([0], [0], color="#666", linestyle="--", linewidth=0.9, label="100% (No Decay)"),
    ]
    axes[0].legend(handles=legend_handles, loc="upper left", fontsize=8.5, frameon=True)
    fig.suptitle("Cross-Architecture High-O System-Prompt Retention (Paired DiD, 95% Bootstrap CI)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig4_cross_model_retention.png", dpi=300)
    plt.close(fig)


def plot_fig5_loop_attractor(stats: dict):
    traj = stats["l17_pass_trajectory"]
    conds = [
        ("7_SP_HighO_Only", "High-O SP Only (0T)", "#27ae60", "-o"),
        ("9_SP_HighO_x_FS_Polite1T", "High-O SP + Polite 1T", "#e67e22", "-s"),
        ("8_SP_HighO_x_FS_Polite4T", "High-O SP + Polite 4T", "#c0392b", "-^"),
        ("0_Raw_Neutral", "Raw Neutral (No SP)", "#7f8c8d", "--d"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7), sharey=True)
    xs = [0, 1, 2]
    xlabels = ["Pass 1 (s0)", "Pass 2 (s1)", "Pass 3 (s2)"]

    for ax, (lang, title) in zip(axes, [("ja", "Japanese (N=100)"), ("en", "English (N=100)")]):
        for cn, label, col, style in conds:
            r = traj[lang][cn]
            ys = [r["s0_mean"], r["s1_mean"], r["s2_mean"]]
            lo = [r["s0_ci95"][0], r["s1_ci95"][0], r["s2_ci95"][0]]
            hi = [r["s0_ci95"][1], r["s1_ci95"][1], r["s2_ci95"][1]]
            delta = r["test_s2_vs_s0"]["mean_diff"]
            p_h = r["test_s2_vs_s0"]["p_holm"]
            sig = "n.s." if p_h >= 0.05 else ("*" if p_h >= 1e-4 else "***")
            ax.plot(xs, ys, style, color=col, linewidth=2.0, markersize=6, label=label)
            ax.fill_between(xs, lo, hi, color=col, alpha=0.14)
            # Annotate Δ at right end (s2) to avoid any legend collision
            ax.text(2.05, ys[2], f"Δ={delta:+.3f} ({sig})", color=col, fontsize=8.0,
                    va="center", fontweight="bold")

        ax.axhline(0, color="#444", linestyle=":", linewidth=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels)
        ax.set_xlim(-0.12, 2.72)
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Layer-17 Openness (O) Projection (Normalized)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Looped-Gemma-4 (T=3): Dominant-Attractor Amplification across Recurrent Passes", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(RESULTS_DIR / "fig5_loop_attractor_dynamics.png", dpi=300)
    plt.close(fig)


def plot_fig6_probe_contamination(stats: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Left: cosine between User-SVD O and history direction v_hist
    ax = axes[0]
    q_layers = ["L27", "L35", "L39"]
    q_cos = [stats["probe_contamination"]["qwen35"][l]["cos_userO_hist"] for l in q_layers]
    e_layers = ["L28", "L42", "L46"]
    e_cos = [stats["probe_contamination"]["edama"][l]["cos_userO_hist"] for l in e_layers]

    x = np.arange(3)
    w = 0.35
    ax.bar(x - w / 2, q_cos, w, color="#c0392b", alpha=0.85, label="Qwen3.5-35B (L27/L35/L39)")
    ax.bar(x + w / 2, e_cos, w, color="#27ae60", alpha=0.85, label="edama-petit-31B (L28/L42/L46)")
    ax.axhline(0, color="#222", linewidth=0.8)
    for i, (qv, ev) in enumerate(zip(q_cos, e_cos)):
        ax.text(i - w / 2, qv - 0.03, f"{qv:+.2f}", ha="center", va="top", fontsize=8.5, fontweight="bold")
        ax.text(i + w / 2, ev - 0.03, f"{ev:+.2f}", ha="center", va="top", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Mid (~60%)", "Late (~85%)", "Final (~95%)"])
    ax.set_ylabel("cos(User-SVD O, History Axis v_hist)")
    ax.set_ylim(-0.62, 0.12)
    ax.set_title("A. History-Axis Contamination by Depth", fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Right: Qwen3.5 L35 lift0 & 1T/4T DiD lift before vs after orthogonalization (with 95% CI)
    ax2 = axes[1]
    raw_ja = stats["models"]["Qwen35_35B_L35_UserSVD"]["langs"]["ja"]
    ort_ja = stats["models"]["Qwen35_35B_L35_Orth50"]["langs"]["ja"]
    raw_en = stats["models"]["Qwen35_35B_L35_UserSVD"]["langs"]["en"]
    ort_en = stats["models"]["Qwen35_35B_L35_Orth50"]["langs"]["en"]

    raw_items = [raw_ja["lift0"], raw_ja["lift1"], raw_ja["lift4p"], raw_en["lift0"], raw_en["lift1"], raw_en["lift4p"]]
    ort_items = [ort_ja["lift0"], ort_ja["lift1"], ort_ja["lift4p"], ort_en["lift0"], ort_en["lift1"], ort_en["lift4p"]]

    cats = ["JA 0T Lift", "JA 1T DiD", "JA 4T DiD", "EN 0T Lift", "EN 1T DiD", "EN 4T DiD"]
    y_raw = [it["mean"] for it in raw_items]
    y_ort = [it["mean"] for it in ort_items]
    e_raw = [[it["mean"] - it["ci95"][0] for it in raw_items], [it["ci95"][1] - it["mean"] for it in raw_items]]
    e_ort = [[it["mean"] - it["ci95"][0] for it in ort_items], [it["ci95"][1] - it["mean"] for it in ort_items]]

    x2 = np.arange(len(cats))
    ax2.bar(x2 - w / 2, y_raw, w, color="#95a5a6", alpha=0.85, yerr=e_raw, capsize=2.5, error_kw={"lw": 0.9},
            label="Raw User-SVD (Contaminated)")
    ax2.bar(x2 + w / 2, y_ort, w, color="#2980b9", alpha=0.90, yerr=e_ort, capsize=2.5, error_kw={"lw": 0.9},
            label="History-Orthogonalized (Holdout N=50)")
    ax2.axhline(0, color="#222", linewidth=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.2, rotation=15)
    ax2.set_ylabel("High-O SP Lift (Normalized O)")
    ax2.set_ylim(-0.24, 0.64)
    ax2.set_title("B. Qwen3.5 L35 Signal Recovery", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.2)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Probe Contamination Diagnosis & Leakage-Free Orthogonalization (Qwen3.5 vs edama)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig6_probe_contamination.png", dpi=300)
    plt.close(fig)


def main():
    stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    plot_fig4_cross_model(stats)
    plot_fig5_loop_attractor(stats)
    plot_fig6_probe_contamination(stats)
    print("Saved fig4, fig5, fig6 (300 DPI) ->", RESULTS_DIR)


if __name__ == "__main__":
    main()
