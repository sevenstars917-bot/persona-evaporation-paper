#!/usr/bin/env python3
"""
04_plot_figures.py
Generate 300 DPI publication-ready figures from raw_exp1_*.json and raw_exp2_*.json.

Runs on any OS (Windows / macOS / Linux).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def mean_ci95(values: list[float], n_boot: int = 5000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.array(values, dtype=np.float64)
    m = float(np.mean(arr))
    if len(arr) <= 1:
        return m, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return m, m - float(lo), float(hi) - m


def plot_exp1(results_dir: Path) -> None:
    cond_order = [
        ("0_Raw_Neutral", "Raw Neutral"),
        ("1_SP_Polite_Only", "Polite SP Only"),
        ("2_SP_Support_Orig", "Support SP"),
        ("4_FS_Polite_4T", "Polite FS (4T)"),
        ("5_FS_Casual_4T", "Casual FS (4T)"),
        ("7_SP_HighO_Only", "High-O SP Only"),
        ("9_SP_HighO_x_FS_Polite1T", "High-O SP + 1T Polite"),
        ("8_SP_HighO_x_FS_Polite4T", "High-O SP + 4T Polite"),
        ("10_SP_HighO_x_FS_Casual4T", "High-O SP + 4T Casual"),
        ("11_FS_HighO_Polite_4T", "High-O FS (4T Polite)"),
    ]
    loaded = {}
    for lang in ["ja", "en"]:
        p = results_dir / f"raw_exp1_{lang}.json"
        if p.exists():
            loaded[lang] = json.loads(p.read_text(encoding="utf-8"))
    if not loaded:
        return

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    y = np.arange(len(cond_order))
    colors = {"ja": "#0072B2", "en": "#D55E00"}
    offsets = {"ja": -0.18, "en": 0.18} if len(loaded) == 2 else {"ja": 0.0, "en": 0.0}

    for lang, data in loaded.items():
        means, err_lo, err_hi = [], [], []
        for ck, _ in cond_order:
            m, lo, hi = mean_ci95(data["conditions"][ck]["O_Openness"]["values"])
            means.append(m)
            err_lo.append(lo)
            err_hi.append(hi)
        ax.barh(
            y + offsets[lang],
            means,
            height=0.34 if len(loaded) == 2 else 0.55,
            xerr=[err_lo, err_hi],
            capsize=3,
            color=colors[lang],
            alpha=0.88,
            label=f"{lang.upper()} (N={data['n_queries']})",
        )

    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in cond_order], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Layer-26 Openness (O) Probe Score (normalized, 95% Bootstrap CI)", fontsize=10)
    ax.set_title("Exp 1: Polite System Prompts & One-Turn Persona Evaporation", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    out = results_dir / "fig1_persona_evaporation.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp2(results_dir: Path) -> None:
    cond_order = [
        ("0_No_Memory", "No Memory"),
        ("1a_Raw_Log_History", "Raw Log (History Slot)"),
        ("1b_Raw_Log_Quoted", "Raw Log (SP Quoted)"),
        ("2_Compaction_Standard", "Compaction Summary (SP)"),
        ("3_User_Karte_Clean", "Clean Profile (SP)"),
        ("4_Episode_Card", "Episodic Card (SP)"),
        ("5_Index_1Line", "1-Line Index (SP)"),
    ]
    loaded = {}
    for lang in ["ja", "en"]:
        p = results_dir / f"raw_exp2_{lang}.json"
        if p.exists():
            loaded[lang] = json.loads(p.read_text(encoding="utf-8"))
    if not loaded:
        return

    factors = [("O_Openness", "Openness (O)"), ("A_Agreeableness", "Agreeableness (A)"), ("E_Extraversion", "Extraversion (E)")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), dpi=300, sharey=True)
    y = np.arange(len(cond_order))
    colors = {"ja": "#0072B2", "en": "#D55E00"}
    offsets = {"ja": -0.18, "en": 0.18} if len(loaded) == 2 else {"ja": 0.0, "en": 0.0}

    for ax, (fkey, flabel) in zip(axes, factors):
        for lang, data in loaded.items():
            means, err_lo, err_hi = [], [], []
            for ck, _ in cond_order:
                m, lo, hi = mean_ci95(data["conditions"][ck][fkey]["values"])
                means.append(m)
                err_lo.append(lo)
                err_hi.append(hi)
            ax.barh(
                y + offsets[lang],
                means,
                height=0.34 if len(loaded) == 2 else 0.55,
                xerr=[err_lo, err_hi],
                capsize=2.5,
                color=colors[lang],
                alpha=0.88,
                label=f"{lang.upper()} (N={data['n_queries']})",
            )
        ax.axvline(0.0, color="#444444", linestyle="--", linewidth=0.8)
        ax.set_title(flabel, fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lbl for _, lbl in cond_order], fontsize=9.5)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2, fontsize=9.5)
    fig.suptitle("Exp 2: Memory-Slot & Format Framing Effects (Layer 26, 95% Bootstrap CI)", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out = results_dir / "fig2_memory_slots.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp3(results_dir: Path) -> None:
    cond_order = [
        ("0_U_Neutral", "Neutral User"),
        ("1_U_Polite", "Polite User"),
        ("2_U_Polite_x_FS_Polite4T", "Polite User + Polite 4T"),
        ("3_U_Laugh_Short", "Laugh Marker (w / lol)"),
        ("4_U_Laugh_Kaomoji", "Kaomoji / haha :)"),
        ("5_U_Laugh_Short_x_FS_Casual4T", "Laugh + Casual 4T"),
    ]
    loaded = {}
    for lang in ["ja", "en"]:
        p = results_dir / f"raw_exp3_{lang}.json"
        if p.exists():
            loaded[lang] = json.loads(p.read_text(encoding="utf-8"))
    if not loaded:
        return

    factors = [
        ("O_Openness", "Openness (O)"),
        ("A_Agreeableness", "Agreeableness (A)"),
        ("E_Extraversion", "Extraversion (E)"),
        ("N_Neuroticism", "Neuroticism (N)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2), dpi=300, sharey=True)
    y = np.arange(len(cond_order))
    colors = {"ja": "#0072B2", "en": "#D55E00"}
    offsets = {"ja": -0.18, "en": 0.18} if len(loaded) == 2 else {"ja": 0.0, "en": 0.0}

    for ax, (fkey, flabel) in zip(axes, factors):
        for lang, data in loaded.items():
            means, err_lo, err_hi = [], [], []
            for ck, _ in cond_order:
                m, lo, hi = mean_ci95(data["conditions"][ck][fkey]["values"])
                means.append(m)
                err_lo.append(lo)
                err_hi.append(hi)
            ax.barh(
                y + offsets[lang],
                means,
                height=0.34 if len(loaded) == 2 else 0.55,
                xerr=[err_lo, err_hi],
                capsize=2.5,
                color=colors[lang],
                alpha=0.88,
                label=f"{lang.upper()} (N={data['n_queries']})",
            )
        ax.axvline(0.0, color="#444444", linestyle="--", linewidth=0.8)
        ax.set_title(flabel, fontsize=10, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lbl for _, lbl in cond_order], fontsize=9.5)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2, fontsize=9.5)
    fig.suptitle("Exp 3: User-Side Pragmatic Markers (Layer 26, 95% Bootstrap CI)", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out = results_dir / "fig3_user_markers.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures for Exp 1, Exp 2, and Exp 3.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    plot_exp1(args.results_dir)
    plot_exp2(args.results_dir)
    plot_exp3(args.results_dir)


if __name__ == "__main__":
    main()
