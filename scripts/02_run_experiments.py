#!/usr/bin/env python3
"""
02_run_experiments.py
Run 1-pass prefill measurements for:
  - Exp 1: Polite Context & One-Turn Persona Evaporation (15 conditions)
  - Exp 2: Memory-Slot & Format Framing (7 conditions)
  - Exp 3: User-Side Pragmatic Markers (polite user, laugh/kaomoji suffixes; 6 conditions)
across Japanese (N=100) and English (N=100) neutral queries.

Runs on Apple Silicon (MLX).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models import gemma4_text

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
DEFAULT_LAYER = 26


def load_queries(path: Path, limit: int | None = None) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items[:limit] if limit else items


def build_history(user_turns: list[str], assistant_turns: dict[str, list[str]], style: str | None, n_turns: int) -> list[dict]:
    if not style or n_turns <= 0:
        return []
    msgs = []
    for u, a in zip(user_turns[:n_turns], assistant_turns[style][:n_turns]):
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    return msgs


def measure_condition(
    model,
    tokenizer,
    queries: list[dict],
    target_layer: int,
    system_prompt: str | None = None,
    history: list[dict] | None = None,
) -> np.ndarray:
    acts = []
    current_act = None
    original_call = gemma4_text.DecoderLayer.__call__

    def hook_call(self_layer, *args, **kwargs):
        res = original_call(self_layer, *args, **kwargs)
        if getattr(self_layer, "layer_idx", None) == target_layer:
            nonlocal current_act
            h, *_ = res
            current_act = h
        return res

    gemma4_text.DecoderLayer.__call__ = hook_call
    try:
        for q in queries:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            if history:
                messages.extend(history)
            messages.append({"role": "user", "content": q["text"]})
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            tokens = tokenizer.encode(formatted)
            current_act = None
            _ = model(mx.array([tokens]))
            mx.eval(current_act)
            acts.append(np.array(current_act[0, -1, :].astype(mx.float32)))
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call
    return np.array(acts, dtype=np.float32)


def project_scores(acts: np.ndarray, axes: dict[str, dict]) -> dict[str, dict]:
    scores = {}
    for factor, info in axes.items():
        raw_proj = acts @ info["vec"]
        normed = (raw_proj - info["mid"]) / info["half_span"]
        scores[factor] = {
            "mean": float(np.mean(normed)),
            "std": float(np.std(normed, ddof=1)) if len(normed) > 1 else 0.0,
            "values": [float(x) for x in normed],
        }
    return scores


def transform_queries(queries: list[dict], mode: str, exp3_lang: dict) -> list[dict]:
    if mode == "neutral":
        return queries
    if mode == "polite":
        return [{**q, "text": q["polite"]} for q in queries]
    if mode == "laugh_short":
        suf = exp3_lang["laugh_short_suffix"]
        return [{**q, "text": q["text"] + suf} for q in queries]
    if mode == "laugh_kaomoji":
        suf = exp3_lang["laugh_kaomoji_suffix"]
        return [{**q, "text": q["text"] + suf} for q in queries]
    raise ValueError(f"Unknown query_mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Exp 1, Exp 2, and Exp 3 prefill measurements.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    parser.add_argument("--lang", choices=["ja", "en", "both"], default="both")
    parser.add_argument("--exp", choices=["exp1", "exp2", "exp3", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="Limit queries per language (for smoke tests).")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    probes_npz = args.out_dir / f"big5_probes_layer{args.layer}.npz"
    probes_meta = args.out_dir / f"big5_probes_layer{args.layer}_meta.json"
    if not probes_npz.exists() or not probes_meta.exists():
        raise FileNotFoundError(
            f"Probes not found at {probes_npz}. Run scripts/01_extract_probes.py first."
        )

    with probes_meta.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    npz_data = np.load(probes_npz)
    axes = {}
    for name, fmeta in meta["factors"].items():
        v = npz_data[name].astype(np.float32)
        v = v / np.linalg.norm(v)
        axes[name] = {
            "vec": v,
            "mid": float(fmeta["mid"]),
            "half_span": float(fmeta["half_span"]),
        }

    with (ROOT / "data" / "conditions_spec.json").open("r", encoding="utf-8") as f:
        spec = json.load(f)

    t0 = time.time()
    print(f"Loading {args.model} ...")
    model, tokenizer = load(args.model)
    print(f"Loaded in {time.time() - t0:.2f}s")

    langs = ["ja", "en"] if args.lang == "both" else [args.lang]
    exps = ["exp1", "exp2", "exp3"] if args.exp == "all" else [args.exp]

    for lang in langs:
        queries = load_queries(ROOT / "data" / f"queries_{lang}_100.jsonl", limit=args.limit)
        q_meta = [{"id": q["id"], "category": q["category"]} for q in queries]
        print(f"\n=== Language: {lang.upper()} (N={len(queries)}) ===")

        if "exp1" in exps:
            exp1_lang = spec["exp1_polite_decay"][lang]
            out_data = {
                "experiment": "exp1_polite_decay",
                "lang": lang,
                "model_id": args.model,
                "target_layer": args.layer,
                "n_queries": len(queries),
                "queries": q_meta,
                "conditions": {},
            }
            print("\n--- Exp 1: Polite Context & One-Turn Persona Evaporation ---")
            for cond in spec["exp1_polite_decay"]["conditions"]:
                cname = cond["name"]
                sys_p = exp1_lang["system_prompts"][cond["sys"]] if cond["sys"] else None
                hist = build_history(
                    exp1_lang["user_turns"],
                    exp1_lang["assistant_turns"],
                    cond["style"],
                    cond["turns"],
                )
                c_t0 = time.time()
                acts = measure_condition(model, tokenizer, queries, args.layer, sys_p, hist)
                scores = project_scores(acts, axes)
                out_data["conditions"][cname] = scores
                summary = " | ".join(f"{k[0]}={scores[k]['mean']:+.3f}" for k in axes)
                print(f"  {cname:34s} | {summary} ({time.time() - c_t0:.1f}s)")

            out_path = args.out_dir / f"raw_exp1_{lang}.json"
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(out_data, f, ensure_ascii=False, indent=2)
            print(f"Saved {out_path}")

        if "exp2" in exps:
            exp2_lang = spec["exp2_memory_formats"][lang]
            out_data = {
                "experiment": "exp2_memory_formats",
                "lang": lang,
                "model_id": args.model,
                "target_layer": args.layer,
                "n_queries": len(queries),
                "queries": q_meta,
                "conditions": {},
            }
            print("\n--- Exp 2: Memory-Slot & Format Framing ---")
            for cname, cfg in exp2_lang.items():
                c_t0 = time.time()
                acts = measure_condition(
                    model, tokenizer, queries, args.layer, cfg["sys"], cfg["history"]
                )
                scores = project_scores(acts, axes)
                out_data["conditions"][cname] = scores
                summary = " | ".join(f"{k[0]}={scores[k]['mean']:+.3f}" for k in axes)
                print(f"  {cname:34s} | {summary} ({time.time() - c_t0:.1f}s)")

            out_path = args.out_dir / f"raw_exp2_{lang}.json"
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(out_data, f, ensure_ascii=False, indent=2)
            print(f"Saved {out_path}")

        if "exp3" in exps:
            exp1_lang = spec["exp1_polite_decay"][lang]
            exp3_lang = spec["exp3_user_markers"][lang]
            out_data = {
                "experiment": "exp3_user_markers",
                "lang": lang,
                "model_id": args.model,
                "target_layer": args.layer,
                "n_queries": len(queries),
                "queries": q_meta,
                "conditions": {},
            }
            print("\n--- Exp 3: User-Side Pragmatic Markers ---")
            for cond in spec["exp3_user_markers"]["conditions"]:
                cname = cond["name"]
                q_mod = transform_queries(queries, cond["query_mode"], exp3_lang)
                if cond["turns"] > 0:
                    u_turns = (
                        exp3_lang["polite_user_turns"]
                        if cond["user_turn_mode"] == "polite"
                        else exp1_lang["user_turns"]
                    )
                    hist = build_history(u_turns, exp1_lang["assistant_turns"], cond["style"], cond["turns"])
                else:
                    hist = None
                c_t0 = time.time()
                acts = measure_condition(model, tokenizer, q_mod, args.layer, None, hist)
                scores = project_scores(acts, axes)
                out_data["conditions"][cname] = scores
                summary = " | ".join(f"{k[0]}={scores[k]['mean']:+.3f}" for k in axes)
                print(f"  {cname:34s} | {summary} ({time.time() - c_t0:.1f}s)")

            out_path = args.out_dir / f"raw_exp3_{lang}.json"
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(out_data, f, ensure_ascii=False, indent=2)
            print(f"Saved {out_path}")

    print(f"\nAll requested runs finished in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
