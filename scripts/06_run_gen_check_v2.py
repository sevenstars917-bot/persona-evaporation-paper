#!/usr/bin/env python3
"""
06_run_gen_check_v2.py
v2.0.0 Side-by-Side Free-Generation Check across 4 Model Configurations
(Gemma-4 T=1, Looped-Gemma-4 T=3, Qwen3.5-35B, edama-petit-31B).

Runs enable_thinking=False (System 1 direct generation), Greedy, max_tokens=150
across 3 matched JA/EN queries (q001 greeting, q005 creative indoors, q028 stale docs)
x 4 conditions (0_Raw_Neutral, 7_SP_HighO_Only, 9_SP_HighO_x_FS_Polite1T, 8_SP_HighO_x_FS_Polite4T)
= 96 generations total.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
from huggingface_hub import hf_hub_download
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_JSON = ROOT / "results" / "raw_v2_gen_check_96.json"

QUERY_IDS = ["q001", "q005", "q028"]
GEN_CONDS = [
    "0_Raw_Neutral",
    "7_SP_HighO_Only",
    "9_SP_HighO_x_FS_Polite1T",
    "8_SP_HighO_x_FS_Polite4T",
]
MAX_TOKENS = 150


def load_selected_queries(path: Path, qids: list[str]) -> list[dict]:
    wanted = set(qids)
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                row = json.loads(s)
                if row["id"] in wanted:
                    out.append(row)
    return out


def build_history(user_turns, assistant_turns, style, n_turns):
    if not style or n_turns <= 0:
        return []
    msgs = []
    for u, a in zip(user_turns[:n_turns], assistant_turns[style][:n_turns]):
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    return msgs


def format_chat_no_think(tok, messages: list[dict]) -> str:
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def greedy_looped_generate(backbone, tok, prompt: str, num_passes: int, max_tokens: int):
    T = int(num_passes)
    backbone.cfg.num_passes = T
    backbone.cfg.loop_cd_omega = 0.0 if T == 1 else 0.15
    cache = backbone.make_loop_cache(num_passes=T)

    raw_eos = getattr(tok, "eos_token_ids", None)
    if isinstance(raw_eos, int):
        eos_ids = {raw_eos}
    elif raw_eos is not None:
        eos_ids = set(raw_eos)
    else:
        eos_ids = set()
    if getattr(tok, "eos_token_id", None) is not None:
        eos_ids.add(int(tok.eos_token_id))
    for sp in ["<end_of_turn>", "<|turn_end|>"]:
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    token_ids = tok.encode(prompt)
    t0 = time.time()
    out = backbone.forward(mx.array([token_ids], dtype=mx.int32), cache=cache, num_passes=T)
    logits = out[0] if isinstance(out, tuple) else out
    next_tok = int(mx.argmax(logits[0, -1, :]).item())
    gen_ids = []
    for _ in range(max_tokens):
        if next_tok in eos_ids:
            break
        gen_ids.append(next_tok)
        out = backbone.forward(mx.array([[next_tok]], dtype=mx.int32), cache=cache, num_passes=T)
        logits = out[0] if isinstance(out, tuple) else out
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
    elapsed = time.time() - t0
    return {"n_tokens": len(gen_ids), "sec": round(elapsed, 2), "text": tok.decode(gen_ids)}


def build_tasks(spec, queries_by_lang):
    tasks = []
    cdefs = [c for c in spec["conditions"] if c["name"] in GEN_CONDS]
    for lang in ("ja", "en"):
        lspec = spec[lang]
        for q in queries_by_lang[lang]:
            for cdef in cdefs:
                sp = lspec["system_prompts"][cdef["sys"]] if cdef["sys"] else None
                hist = build_history(
                    lspec["user_turns"], lspec["assistant_turns"], cdef["style"], cdef["turns"]
                )
                msgs = []
                if sp:
                    msgs.append({"role": "system", "content": sp})
                if hist:
                    msgs.extend(hist)
                msgs.append({"role": "user", "content": q["text"]})
                tasks.append({
                    "lang": lang, "qid": q["id"], "query": q["text"],
                    "cond": cdef["name"], "messages": msgs,
                })
    return tasks


def main():
    parser = argparse.ArgumentParser(description="Run v2.0.0 96-output side-by-side free-generation check.")
    parser.add_argument(
        "--gemmaloop-dir",
        type=Path,
        default=Path(os.environ.get("GEMMALOOP_DIR", str(Path.home() / "sandbox" / "gemmaloop"))),
        help="Path to cloned SeraphimSerapis/gemmaloop repository (default: $GEMMALOOP_DIR or ~/sandbox/gemmaloop).",
    )
    args = parser.parse_args()
    gemmaloop_dir = args.gemmaloop_dir.expanduser()
    if not (gemmaloop_dir / "looped_gemma4.py").exists():
        raise FileNotFoundError(
            f"looped_gemma4.py not found in {gemmaloop_dir}. "
            "Clone https://github.com/SeraphimSerapis/gemmaloop and pass --gemmaloop-dir <path> "
            "(or set GEMMALOOP_DIR)."
        )
    sys.path.insert(0, str(gemmaloop_dir))
    from looped_gemma4 import LoopedGemma4, LoopGemma4Config

    t_all = time.time()
    spec = json.loads((DATA_DIR / "conditions_spec.json").read_text(encoding="utf-8"))["exp1_polite_decay"]
    queries_by_lang = {
        "ja": load_selected_queries(DATA_DIR / "queries_ja_100.jsonl", QUERY_IDS),
        "en": load_selected_queries(DATA_DIR / "queries_en_100.jsonl", QUERY_IDS),
    }
    tasks = build_tasks(spec, queries_by_lang)
    results = {
        "meta": {"query_ids": QUERY_IDS, "conds": GEN_CONDS, "max_tokens": MAX_TOKENS, "enable_thinking": False},
        "models": {},
    }

    base_model, tok = load("mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit")
    cfg_path = hf_hub_download("seraphimserapis/Looped-Gemma-4-26B-A4B-it", "ckpt_400.json")
    w_path = hf_hub_download("seraphimserapis/Looped-Gemma-4-26B-A4B-it", "ckpt_400.safetensors")
    cfg = LoopGemma4Config.from_metadata(
        json.loads(Path(cfg_path).read_text(encoding="utf-8")), num_passes=3, loop_cd_omega=0.15
    )
    backbone = LoopedGemma4(base_model, cfg)
    backbone.load_adapters(w_path, strict=True)
    backbone.eval()

    for mkey, T in [("Gemma4_T1", 1), ("LoopedGemma4_T3", 3)]:
        rows = []
        for t in tasks:
            prompt = format_chat_no_think(tok, t["messages"])
            g = greedy_looped_generate(backbone, tok, prompt, num_passes=T, max_tokens=MAX_TOKENS)
            rows.append({"lang": t["lang"], "qid": t["qid"], "query": t["query"], "cond": t["cond"], **g})
            mx.clear_cache()
        results["models"][mkey] = rows

    del backbone, base_model, tok
    gc.collect()
    mx.clear_cache()

    greedy_sampler = make_sampler(temp=0.0)
    for mkey, repo in [
        ("Qwen35_35B", "mlx-community/Qwen3.5-35B-A3B-4bit"),
        ("edama_petit_31B", "third-intelligence/edama-petit-0.1-31b-a3b-mlx"),
    ]:
        model, tok = load(repo)
        rows = []
        for t in tasks:
            prompt = format_chat_no_think(tok, t["messages"])
            tg0 = time.time()
            txt = generate(model, tok, prompt=prompt, max_tokens=MAX_TOKENS, sampler=greedy_sampler, verbose=False)
            elapsed = time.time() - tg0
            rows.append({
                "lang": t["lang"], "qid": t["qid"], "query": t["query"], "cond": t["cond"],
                "n_tokens": len(tok.encode(txt)), "sec": round(elapsed, 2), "text": txt,
            })
            mx.clear_cache()
        results["models"][mkey] = rows
        del model, tok
        gc.collect()
        mx.clear_cache()

    results["meta"]["total_sec"] = round(time.time() - t_all, 2)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
