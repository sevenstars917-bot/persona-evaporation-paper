#!/usr/bin/env python3
"""
01_extract_probes.py
Extract Layer-26 Big Five (O, C, E, A, N) linear SVD probes from bilingual contrastive pairs
and compute calibration statistics (midpoint, half-span, explained variance, cosine matrix).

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


def get_layer_activations(
    model,
    tokenizer,
    prompts: list[str],
    target_layer: int,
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
        for p in prompts:
            messages = [{"role": "user", "content": p}]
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


def extract_svd_v1(acts_pos: np.ndarray, acts_neg: np.ndarray) -> tuple[np.ndarray, float, float]:
    diff = acts_pos - acts_neg
    mean_diff = np.mean(diff, axis=0)
    _, s, vt = np.linalg.svd(diff, full_matrices=False)
    v1 = vt[0, :]
    if float(np.dot(v1, mean_diff)) < 0.0:
        v1 = -v1
    v1 = v1 / np.linalg.norm(v1)
    explained_pct = float((s[0] ** 2 / np.sum(s**2)) * 100.0)
    return v1.astype(np.float32), explained_pct, float(np.linalg.norm(mean_diff))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Layer-26 Big Five SVD probes.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    parser.add_argument("--prompts", type=Path, default=ROOT / "data" / "probes_big5_prompts.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with args.prompts.open("r", encoding="utf-8") as f:
        big5_prompts = json.load(f)

    t0 = time.time()
    print(f"Loading {args.model} ...")
    model, tokenizer = load(args.model)
    print(f"Loaded in {time.time() - t0:.2f}s")

    npz_payload: dict[str, np.ndarray] = {}
    meta: dict[str, object] = {
        "model_id": args.model,
        "target_layer": args.layer,
        "factors": {},
        "cosine_matrix": {},
    }

    vectors: dict[str, np.ndarray] = {}
    for name, pairs in big5_prompts.items():
        acts_pos = get_layer_activations(model, tokenizer, pairs["pos"], args.layer)
        acts_neg = get_layer_activations(model, tokenizer, pairs["neg"], args.layer)
        v1, explained_pct, raw_norm = extract_svd_v1(acts_pos, acts_neg)

        proj_pos = float(np.mean(acts_pos @ v1))
        proj_neg = float(np.mean(acts_neg @ v1))
        mid = 0.5 * (proj_pos + proj_neg)
        half_span = 0.5 * (proj_pos - proj_neg)

        vectors[name] = v1
        npz_payload[name] = v1
        meta["factors"][name] = {
            "explained_variance_pct": explained_pct,
            "raw_mean_diff_norm": raw_norm,
            "proj_pos": proj_pos,
            "proj_neg": proj_neg,
            "mid": mid,
            "half_span": half_span,
        }
        print(
            f"  {name:20s} | SVD1={explained_pct:5.1f}% | norm={raw_norm:7.2f} | "
            f"mid={mid:+8.2f} | half_span={half_span:7.2f}"
        )

    names = list(vectors.keys())
    for n1 in names:
        meta["cosine_matrix"][n1] = {}
        for n2 in names:
            c = float(np.dot(vectors[n1], vectors[n2]))
            meta["cosine_matrix"][n1][n2] = round(c, 4)

    npz_path = args.out_dir / f"big5_probes_layer{args.layer}.npz"
    meta_path = args.out_dir / f"big5_probes_layer{args.layer}_meta.json"
    np.savez(npz_path, **npz_payload)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nSaved probes: {npz_path}")
    print(f"Saved meta:   {meta_path} (total {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
