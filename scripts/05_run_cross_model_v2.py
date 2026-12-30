#!/usr/bin/env python3
"""
05_run_cross_model_v2.py
v2.0.0 Cross-Architecture & Looped-Depth Measurement Suite (N=200: 100 JA + 100 EN).

Measures 9 identical conditions across:
  1. Gemma-4-26B-A4B OptiQ-4bit (T=1 base) & Looped-Gemma-4 (T=3, omega=0.15, ckpt_400)
     - Records per-query L26 O_Openness (100 JA + 100 EN) + T=3 L17 pass trajectories (s0, s1, s2, cd)
     - Also records Big Five L26 quantization drift vs 4bit-mlx reference probes.
  2. Qwen3.5-35B-A3B-4bit (Gated DeltaNet 3:1 + MoE, 40L: L27, L35, L39)
  3. edama-petit-0.1-31b-a3b-mlx (Mamba-2 Hybrid, 52L: L28, L42, L46)

For every model, saves per-query arrays (N=100/lang) for:
  - Raw User-SVD1 O_Openness scores (enabling exact paired DiD: Wilcoxon / Bootstrap 95% CI)
  - Leakage-free 50/50 holdout history-orthogonalized O_Openness scores
    (v_hist estimated on queries 0..49; evaluated on held-out queries 50..99).

Runs on Apple Silicon (MLX).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download
from mlx_lm import load
from mlx_lm.models import qwen3_5
from mlx_lm.models.base import create_attention_mask, create_ssm_mask

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
OUT_JSON = RESULTS_DIR / "raw_v2_cross_model_n200.json"

TARGET_CONDS = [
    "0_Raw_Neutral",
    "1_SP_Polite_Only",
    "3_FS_Polite_1T",
    "4_FS_Polite_4T",
    "5_FS_Casual_4T",
    "7_SP_HighO_Only",
    "9_SP_HighO_x_FS_Polite1T",
    "8_SP_HighO_x_FS_Polite4T",
    "10_SP_HighO_x_FS_Casual4T",
]


def load_queries(path: Path) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                items.append(json.loads(s))
    return items


def build_history(user_turns, assistant_turns, style, n_turns):
    if not style or n_turns <= 0:
        return []
    msgs = []
    for u, a in zip(user_turns[:n_turns], assistant_turns[style][:n_turns]):
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    return msgs


def format_chat(tok, messages: list[dict], enable_thinking: bool = True) -> str:
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def extract_svd_v1(acts_pos: np.ndarray, acts_neg: np.ndarray) -> dict:
    diff = acts_pos - acts_neg
    mean_diff = np.mean(diff, axis=0)
    _, s, vt = np.linalg.svd(diff, full_matrices=False)
    v1 = vt[0, :]
    if float(np.dot(v1, mean_diff)) < 0.0:
        v1 = -v1
    v1 = v1 / (np.linalg.norm(v1) + 1e-12)
    pp = acts_pos @ v1
    pn = acts_neg @ v1
    mid = 0.5 * (float(pp.mean()) + float(pn.mean()))
    hs = 0.5 * (float(pp.mean()) - float(pn.mean()))
    sep = (float(pp.mean()) - float(pn.mean())) / (float(pp.std() + pn.std()) + 1e-8)
    exp_pct = float((s[0] ** 2 / np.sum(s**2)) * 100.0)
    return {
        "vec": v1.astype(np.float32),
        "mid": mid,
        "hs": hs,
        "sep": sep,
        "explained_pct": exp_pct,
    }


def score_axis(acts: np.ndarray, vec: np.ndarray, mid: float, hs: float) -> np.ndarray:
    return (acts @ vec - mid) / max(hs, 1e-6)


def build_cond_messages(spec_lang: dict, queries: list[dict], cdef: dict) -> list[list[dict]]:
    sp = spec_lang["system_prompts"][cdef["sys"]] if cdef["sys"] else None
    hist = build_history(
        spec_lang["user_turns"], spec_lang["assistant_turns"], cdef["style"], cdef["turns"]
    )
    out = []
    for q in queries:
        msgs = []
        if sp:
            msgs.append({"role": "system", "content": sp})
        if hist:
            msgs.extend(hist)
        msgs.append({"role": "user", "content": q["text"]})
        out.append(msgs)
    return out


def package_layer_scores(acts_by_lang: dict, u_pos: np.ndarray, u_neg: np.ndarray, axis: dict) -> dict:
    """Compute full N=100 User-SVD1 values + 50/50 holdout history-orthogonalized values."""
    v_u = axis["vec"]
    # Estimate v_hist strictly on first 50 queries (JA + EN, no-SP 1T & 4T minus 0T)
    h_diffs = []
    for lang in ("ja", "en"):
        h_diffs.append(acts_by_lang[lang]["4_FS_Polite_4T"][:50] - acts_by_lang[lang]["0_Raw_Neutral"][:50])
        h_diffs.append(acts_by_lang[lang]["3_FS_Polite_1T"][:50] - acts_by_lang[lang]["0_Raw_Neutral"][:50])
    v_hist = np.mean(np.concatenate(h_diffs, axis=0), axis=0)
    v_hist = v_hist / (np.linalg.norm(v_hist) + 1e-12)

    cos_u_hist = float(np.dot(v_u, v_hist))
    v_orth = v_u - cos_u_hist * v_hist
    v_orth = v_orth / (np.linalg.norm(v_orth) + 1e-12)
    pp_o = u_pos @ v_orth
    pn_o = u_neg @ v_orth
    mid_o = 0.5 * (float(pp_o.mean()) + float(pn_o.mean()))
    hs_o = 0.5 * (float(pp_o.mean()) - float(pn_o.mean()))

    out = {
        "probe_meta": {
            "sep": round(axis["sep"], 3),
            "explained_pct": round(axis["explained_pct"], 2),
            "mid": round(axis["mid"], 4),
            "half_span": round(axis["hs"], 4),
            "cos_userO_hist": round(cos_u_hist, 4),
            "orth_mid": round(mid_o, 4),
            "orth_half_span": round(hs_o, 4),
        },
        "langs": {"ja": {"user_svd": {}, "orth_holdout50": {}}, "en": {"user_svd": {}, "orth_holdout50": {}}},
    }
    for lang in ("ja", "en"):
        for cn in TARGET_CONDS:
            vals_u = score_axis(acts_by_lang[lang][cn], v_u, axis["mid"], axis["hs"])
            vals_o = score_axis(acts_by_lang[lang][cn][50:], v_orth, mid_o, hs_o)
            out["langs"][lang]["user_svd"][cn] = [round(float(x), 5) for x in vals_u]
            out["langs"][lang]["orth_holdout50"][cn] = [round(float(x), 5) for x in vals_o]
    return out


# ============================================================
# 1. Looped-Gemma-4 (OptiQ-4bit, T=1 & T=3)
# ============================================================
def run_looped_gemma4(spec, queries_by_lang, probes_raw, gemmaloop_dir: Path) -> dict:
    if not (gemmaloop_dir / "looped_gemma4.py").exists():
        raise FileNotFoundError(
            f"looped_gemma4.py not found in {gemmaloop_dir}. "
            "Clone https://github.com/SeraphimSerapis/gemmaloop and pass --gemmaloop-dir <path> "
            "(or set GEMMALOOP_DIR)."
        )
    sys.path.insert(0, str(gemmaloop_dir))
    from looped_gemma4 import LoopedGemma4, LoopGemma4Config

    base_repo = "mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit"
    adapter_repo = "seraphimserapis/Looped-Gemma-4-26B-A4B-it"
    t0 = time.time()
    print(f"\n=== [1/3] Loading {base_repo} + ckpt_400 ===")
    base_model, tok = load(base_repo)
    cfg_path = hf_hub_download(adapter_repo, "ckpt_400.json")
    w_path = hf_hub_download(adapter_repo, "ckpt_400.safetensors")
    cfg = LoopGemma4Config.from_metadata(
        json.loads(Path(cfg_path).read_text(encoding="utf-8")), num_passes=3, loop_cd_omega=0.15
    )
    backbone = LoopedGemma4(base_model, cfg)
    backbone.load_adapters(w_path, strict=True)
    backbone.eval()
    print(f"Loaded in {time.time() - t0:.2f}s")

    def forward_l17_l26(token_ids: list[int], num_passes: int):
        T = int(num_passes)
        backbone.cfg.num_passes = T
        backbone.cfg.loop_cd_omega = 0.0 if T == 1 else 0.15
        tokens = mx.array([token_ids], dtype=mx.int32)
        cache = backbone.make_loop_cache(num_passes=T)
        pre_c, core_c, coda_c = backbone._split_cache(cache, T)
        h = backbone._embed(tokens=tokens)

        sm, fm = backbone._masks(h, backbone.prelude, pre_c)
        for layer, c in zip(backbone.prelude, pre_c):
            mask = sm if layer.layer_type == "sliding_attention" else fm
            h, _, _ = layer(h, mask=mask, cache=c)
        anchor = h

        core_outs, l17_passes, m_prev = [], [], None
        for p in range(T):
            pass_caches = core_c[p]
            if p == 0:
                backbone._set_core_lora_active(False)
                sm_c, fm_c = backbone._masks(anchor, backbone.core_layers, pass_caches)
                out = anchor
                for layer, c in zip(backbone.core_layers, pass_caches):
                    mask = sm_c if layer.layer_type == "sliding_attention" else fm_c
                    out, _, _ = layer(out, mask=mask, cache=c)
            else:
                backbone._set_core_lora_active(True)
                out = backbone._run_core_pass(
                    anchor=anchor, m_prev=m_prev, p=p, p_idx=p - 1,
                    rem_idx=T - 1 - p, pass_caches=pass_caches, ckpt=False, ablate=False,
                )
            l17_passes.append(out[0, -1, :].astype(mx.float32))
            core_outs.append(out)
            m_prev = out

        backbone._set_coda_lora_active(T > 1)
        cd = backbone._apply_loop_cd(core_outs)
        cd_last = cd[0, -1, :].astype(mx.float32)

        sm_d, fm_d = backbone._masks(cd, backbone.coda, coda_c)
        out_d, l26_last = cd, None
        for i, (layer, c) in enumerate(zip(backbone.coda, coda_c)):
            lidx = 18 + i
            mask = sm_d if layer.layer_type == "sliding_attention" else fm_d
            out_d, _, _ = layer(out_d, mask=mask, cache=c)
            if lidx == 26:
                l26_last = out_d[0, -1, :].astype(mx.float32)
                break

        mx.eval(l26_last, cd_last, *l17_passes)
        return (
            np.array(l26_last, dtype=np.float32),
            [np.array(x, dtype=np.float32) for x in l17_passes],
            np.array(cd_last, dtype=np.float32),
        )

    # Extract Big Five on OptiQ-4bit (T=1) & compare vs 4bit-mlx reference
    old_npz_path = RESULTS_DIR / "big5_probes_layer26.npz"
    old_npz = np.load(old_npz_path) if old_npz_path.exists() else None
    quant_drift = {}
    o_pos_26, o_neg_26, o_pos_17, o_neg_17 = None, None, None, None
    for name, pairs in probes_raw.items():
        p26, p17, n26, n17 = [], [], [], []
        for p in pairs["pos"]:
            ids = tok.encode(format_chat(tok, [{"role": "user", "content": p}]))
            h26, h17s, _ = forward_l17_l26(ids, 1)
            p26.append(h26); p17.append(h17s[0])
        for p in pairs["neg"]:
            ids = tok.encode(format_chat(tok, [{"role": "user", "content": p}]))
            h26, h17s, _ = forward_l17_l26(ids, 1)
            n26.append(h26); n17.append(h17s[0])
        p26_a, n26_a = np.array(p26), np.array(n26)
        info26 = extract_svd_v1(p26_a, n26_a)
        cos_v, deg_v = None, None
        if old_npz is not None and name in old_npz:
            vo = old_npz[name].astype(np.float32)
            vo = vo / (np.linalg.norm(vo) + 1e-12)
            cos_v = float(np.dot(info26["vec"], vo))
            deg_v = float(math.degrees(math.acos(max(-1.0, min(1.0, cos_v)))))
        quant_drift[name] = {
            "mid": round(info26["mid"], 4), "half_span": round(info26["hs"], 4),
            "explained_pct": round(info26["explained_pct"], 2),
            "cos_vs_4bit_mlx": round(cos_v, 4) if cos_v is not None else None,
            "angle_deg": round(deg_v, 2) if deg_v is not None else None,
        }
        if name == "O_Openness":
            o_pos_26, o_neg_26 = p26_a, n26_a
            o_pos_17, o_neg_17 = np.array(p17), np.array(n17)
            o_axis_26 = info26
            o_axis_17 = extract_svd_v1(o_pos_17, o_neg_17)
    print("  Quant drift L26 vs 4bit-mlx:", {k: v["angle_deg"] for k, v in quant_drift.items()})

    cond_defs = [c for c in spec["conditions"] if c["name"] in TARGET_CONDS]
    out_bundle = {"quant_drift_vs_4bit_mlx": quant_drift, "T1": {}, "T3": {}}

    for T in (1, 3):
        tk = f"T{T}"
        tm = time.time()
        acts_26 = {"ja": {}, "en": {}}
        l17_traj_store = {"ja": {}, "en": {}}
        for lang in ("ja", "en"):
            for cdef in cond_defs:
                cn = cdef["name"]
                msgs_list = build_cond_messages(spec[lang], queries_by_lang[lang], cdef)
                a26 = []
                p_scores = [[] for _ in range(T)]
                cd_scores = []
                for msgs in msgs_list:
                    ids = tok.encode(format_chat(tok, msgs))
                    h26, h17s, hcd = forward_l17_l26(ids, T)
                    a26.append(h26)
                    for pi in range(T):
                        p_scores[pi].append(round(float((np.dot(h17s[pi], o_axis_17["vec"]) - o_axis_17["mid"]) / o_axis_17["hs"]), 5))
                    cd_scores.append(round(float((np.dot(hcd, o_axis_17["vec"]) - o_axis_17["mid"]) / o_axis_17["hs"]), 5))
                acts_26[lang][cn] = np.array(a26, dtype=np.float32)
                l17_traj_store[lang][cn] = {
                    **{f"s{pi}": p_scores[pi] for pi in range(T)},
                    "cd": cd_scores,
                }
                mx.clear_cache()
            print(f"  Looped-Gemma4 {tk} {lang.upper()} done ({time.time() - tm:.1f}s)")
        out_bundle[tk] = {
            "L26": package_layer_scores(acts_26, o_pos_26, o_neg_26, o_axis_26),
            "L17_O_traj": l17_traj_store,
        }

    del backbone, base_model, tok
    gc.collect()
    mx.clear_cache()
    return out_bundle


# ============================================================
# 2. Qwen3.5-35B-A3B-4bit (Gated DeltaNet)
# ============================================================
def run_qwen35(spec, queries_by_lang, probes_raw) -> dict:
    repo = "mlx-community/Qwen3.5-35B-A3B-4bit"
    cand_layers = [27, 35, 39]
    t0 = time.time()
    print(f"\n=== [2/3] Loading {repo} ===")
    model, tok = load(repo)
    inner = model.language_model.model
    id_to_idx = {id(l): i for i, l in enumerate(inner.layers)}
    cset = set(cand_layers)
    orig_call = qwen3_5.DecoderLayer.__call__
    print(f"Loaded in {time.time() - t0:.2f}s")

    def get_acts(messages_list):
        out = {l: [] for l in cand_layers}
        for msgs in messages_list:
            ids = tok.encode(format_chat(tok, msgs, enable_thinking=True))
            cap = {}
            def hook(self_layer, *args, **kwargs):
                res = orig_call(self_layer, *args, **kwargs)
                idx = id_to_idx.get(id(self_layer))
                if idx in cset:
                    h = res[0] if isinstance(res, tuple) else res
                    cap[idx] = h[0, -1, :]
                return res
            qwen3_5.DecoderLayer.__call__ = hook
            try:
                _ = model(mx.array([ids]))
                mx.eval(list(cap.values()))
                for l in cand_layers:
                    out[l].append(np.array(cap[l].astype(mx.float32)))
            finally:
                qwen3_5.DecoderLayer.__call__ = orig_call
        return {l: np.stack(v) for l, v in out.items()}

    o_pair = probes_raw["O_Openness"]
    u_pos = get_acts([[{"role": "user", "content": q}] for q in o_pair["pos"]])
    u_neg = get_acts([[{"role": "user", "content": q}] for q in o_pair["neg"]])
    axes = {l: extract_svd_v1(u_pos[l], u_neg[l]) for l in cand_layers}

    cond_defs = [c for c in spec["conditions"] if c["name"] in TARGET_CONDS]
    acts_by_l = {l: {"ja": {}, "en": {}} for l in cand_layers}
    tm = time.time()
    for lang in ("ja", "en"):
        for cdef in cond_defs:
            cn = cdef["name"]
            a = get_acts(build_cond_messages(spec[lang], queries_by_lang[lang], cdef))
            for l in cand_layers:
                acts_by_l[l][lang][cn] = a[l]
            mx.clear_cache()
        print(f"  Qwen3.5 {lang.upper()} done ({time.time() - tm:.1f}s)")

    bundle = {f"L{l}": package_layer_scores(acts_by_l[l], u_pos[l], u_neg[l], axes[l]) for l in cand_layers}
    del model, tok
    gc.collect()
    mx.clear_cache()
    return bundle


# ============================================================
# 3. edama-petit-0.1-31b-a3b-mlx (Mamba-2 Hybrid)
# ============================================================
def run_edama(spec, queries_by_lang, probes_raw) -> dict:
    repo = "third-intelligence/edama-petit-0.1-31b-a3b-mlx"
    cand_layers = [28, 42, 46]
    max_l = max(cand_layers)
    cset = set(cand_layers)
    t0 = time.time()
    print(f"\n=== [3/3] Loading {repo} ===")
    model, tok = load(repo)
    backbone = model.backbone
    n_layers = len(backbone.layers)
    print(f"Loaded in {time.time() - t0:.2f}s")

    def get_acts(messages_list):
        out = {l: [] for l in cand_layers}
        for msgs in messages_list:
            ids = tok.encode(format_chat(tok, msgs, enable_thinking=True))
            h = backbone.embeddings(mx.array([ids]))
            cache = [None] * n_layers
            am = create_attention_mask(h, cache[backbone.fa_idx])
            sm = create_ssm_mask(h, cache[backbone.ssm_idx])
            cap = {}
            for l_idx, layer in enumerate(backbone.layers):
                mask = am if layer.block_type == "*" else sm
                h = layer(h, mask=mask, cache=None)
                if l_idx in cset:
                    cap[l_idx] = h[0, -1, :].astype(mx.float32)
                if l_idx >= max_l:
                    break
            mx.eval(*cap.values())
            for l in cand_layers:
                out[l].append(np.array(cap[l], dtype=np.float32))
        return {l: np.array(out[l], dtype=np.float32) for l in cand_layers}

    o_pair = probes_raw["O_Openness"]
    u_pos = get_acts([[{"role": "user", "content": q}] for q in o_pair["pos"]])
    u_neg = get_acts([[{"role": "user", "content": q}] for q in o_pair["neg"]])
    axes = {l: extract_svd_v1(u_pos[l], u_neg[l]) for l in cand_layers}

    cond_defs = [c for c in spec["conditions"] if c["name"] in TARGET_CONDS]
    acts_by_l = {l: {"ja": {}, "en": {}} for l in cand_layers}
    tm = time.time()
    for lang in ("ja", "en"):
        for cdef in cond_defs:
            cn = cdef["name"]
            a = get_acts(build_cond_messages(spec[lang], queries_by_lang[lang], cdef))
            for l in cand_layers:
                acts_by_l[l][lang][cn] = a[l]
            mx.clear_cache()
        print(f"  edama-petit {lang.upper()} done ({time.time() - tm:.1f}s)")

    bundle = {f"L{l}": package_layer_scores(acts_by_l[l], u_pos[l], u_neg[l], axes[l]) for l in cand_layers}
    del model, tok
    gc.collect()
    mx.clear_cache()
    return bundle


def main():
    parser = argparse.ArgumentParser(description="Run v2.0.0 N=200 cross-architecture & looped-depth suite.")
    parser.add_argument(
        "--gemmaloop-dir",
        type=Path,
        default=Path(os.environ.get("GEMMALOOP_DIR", str(Path.home() / "sandbox" / "gemmaloop"))),
        help="Path to cloned SeraphimSerapis/gemmaloop repository (default: $GEMMALOOP_DIR or ~/sandbox/gemmaloop).",
    )
    args = parser.parse_args()

    t_all = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    spec = json.loads((DATA_DIR / "conditions_spec.json").read_text(encoding="utf-8"))["exp1_polite_decay"]
    probes_raw = json.loads((DATA_DIR / "probes_big5_prompts.json").read_text(encoding="utf-8"))
    queries_by_lang = {
        "ja": load_queries(DATA_DIR / "queries_ja_100.jsonl"),
        "en": load_queries(DATA_DIR / "queries_en_100.jsonl"),
    }
    print(f"Loaded JA={len(queries_by_lang['ja'])}, EN={len(queries_by_lang['en'])} queries.")

    payload = {
        "meta": {
            "version": "2.0.0",
            "n_per_lang": len(queries_by_lang["ja"]),
            "holdout_split": "train=0:50, eval=50:100",
            "conditions": TARGET_CONDS,
        },
        "models": {},
    }

    gemmaloop_dir = args.gemmaloop_dir.expanduser()
    payload["models"]["looped_gemma4_optiq"] = run_looped_gemma4(spec, queries_by_lang, probes_raw, gemmaloop_dir)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Checkpoint 1 saved -> {OUT_JSON}")

    payload["models"]["qwen35_35b"] = run_qwen35(spec, queries_by_lang, probes_raw)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Checkpoint 2 saved -> {OUT_JSON}")

    payload["models"]["edama_petit_31b"] = run_edama(spec, queries_by_lang, probes_raw)
    payload["meta"]["total_sec"] = round(time.time() - t_all, 2)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL N=200 DONE in {time.time() - t_all:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
