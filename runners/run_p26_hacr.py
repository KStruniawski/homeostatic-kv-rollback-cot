#!/usr/bin/env python
"""Runner for Paper 26 (Protocol p26.P3 / p26.P5) — HACR & Baseline Evaluation.

Supports:
- Benchmarks: gsm8k (T_max=512), math500 (T_max=768)
- Fixed master-permutation disjoint splits (calib[0:50] | gate1[50:100] | gate2[100:300])
  independent of per-run --seed (G3)
- Item-level max-consec-2 entropy calibration of tau_H at full T_max, with --save-calib /
  --load-calib freeze support (G4)
- True DoLa decoding with adaptive plausibility constraint & JSD layer selection (G5)
- Incremental JSONL streaming & --resume-dir support, saving raw text, eos_suppressed_rate,
  and rollback_positions (G2)
- First-item equivalence check between model.generate and rollback_decode (G6)
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import typer
import yaml

from llmchem.battery import gsm8k, math500
from llmchem.interventions.head_gain import head_dim_of
from llmchem.interventions.homeostatic_kv_rollback import (
    PrefixMaskSchedule,
    _predictive_entropy,
    _suppress_eos,
    build_prefix_schedules,
    build_static_ranked_schedule,
    homeostatic_stage1_context,
    rollback_decode,
)
from llmchem.interventions.residual_noise import _get_decoder_layers
from llmchem.models.hf import _render_texts, load_model, model_load_kwargs
from llmchem.models.registry import load_model_config
from llmchem.utils import RunManager, set_seed

app = typer.Typer(add_completion=False)

POOL_SPLIT_SEED = 20261113

FULL_20_ARMS = [
    "clean_free",
    "clean",
    "burst_uncompensated",
    "iid_matched",
    "static_pruning_random",
    "static_pruning_ranked",
    "inverted_dropout",
    "attn_sublayer_drop",
    "mean_fill",
    "ranger_clip",
    "self_consistency_3x",
    "dola_decoding",
    "temp_resampling",
    "hacr_gain_only",
    "hacr_temporal_hold",
    "kvr_only",
    "hold_resample_w1",
    "hacr_full",
    "hacr_full_clean",
    "always_on_hold_resample_w5",
]

REPLICATION_8_ARMS = [
    "clean",
    "burst_uncompensated",
    "inverted_dropout",
    "mean_fill",
    "hacr_temporal_hold",
    "kvr_only",
    "temp_resampling",
    "hacr_full",
]

PILOT_MATH500_ARMS = ["clean_free", "clean", "burst_uncompensated"]

HEADROOM_2_ARMS = ["clean", "burst_uncompensated"]

MINI_PILOT_9_ARMS = [
    "clean_free",
    "clean",
    "hacr_full_clean",
    "burst_uncompensated",
    "hacr_temporal_hold",
    "temp_resampling",
    "kvr_only",
    "hold_resample_w1",
    "hacr_full",
]

PILOT_W1_7_ARMS = [
    "clean_free",
    "clean",
    "hold_resample_w1_clean",
    "burst_uncompensated",
    "hacr_temporal_hold",
    "temp_resampling",
    "hold_resample_w1",
]

SINGLE_SEED_CLEAN_ARMS = ("clean", "clean_free", "hacr_full_clean", "hold_resample_w1_clean")


def _resolve_eos_ids(model: Any, tokenizer: Any, model_name: str) -> set[int]:
    eos_ids: set[int] = set()
    raw = getattr(model.config, "eos_token_id", None)
    if isinstance(raw, int):
        eos_ids.add(raw)
    elif isinstance(raw, (list, tuple, set)):
        eos_ids.update(int(x) for x in raw)
    if tokenizer is not None:
        if getattr(tokenizer, "eos_token_id", None) is not None:
            eos_ids.add(int(tokenizer.eos_token_id))
        extra_tokens = []
        low = model_name.lower()
        if "llama" in low:
            extra_tokens = ["<|eot_id|>", "<|end_of_text|>"]
        elif "qwen" in low:
            extra_tokens = ["<|im_end|>", "<|endoftext|>"]
        for tok in extra_tokens:
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)
    return eos_ids


def _is_degenerate(text: str) -> bool:
    words = text.split()
    if len(words) < 30:
        return False
    return len(set(words[-30:])) <= 4


def _build_eval_item(benchmark: str, pool: list[dict[str, Any]], idx: int) -> Any:
    if benchmark == "gsm8k":
        return gsm8k.Gsm8kItem(
            question_id=f"gsm8k-test-{idx}",
            prompt=gsm8k.PROMPT_TEMPLATE.format(question=pool[idx]["question"]),
            target=gsm8k.gold_answer(pool[idx]["answer"]),
        )
    if benchmark == "math500":
        return math500.Math500Item(
            question_id=f"math500-{pool[idx].get('unique_id', idx)}",
            prompt=math500.PROMPT_TEMPLATE.format(problem=pool[idx]["problem"]),
            target=str(pool[idx]["answer"]).strip(),
            subject=str(pool[idx].get("subject", "")),
            level=int(pool[idx].get("level", 0)),
        )
    raise ValueError(f"Unknown benchmark: {benchmark!r}")


def load_disjoint_items(
    benchmark: str,
    *,
    calib_n: int = 50,
    gate1_n: int = 50,
    gate2_n: int = 200,
    split: str = "gate1",
    n_items: int | None = None,
) -> tuple[list[Any], list[Any]]:
    """Return (calib_items, eval_items) from one fixed master permutation (G3, P8)."""
    if benchmark == "gsm8k":
        pool = gsm8k._load_pool()
    elif benchmark == "math500":
        pool = math500._load_pool()
    else:
        raise ValueError(f"Unknown benchmark: {benchmark!r}")

    total_needed = calib_n + gate1_n + gate2_n
    rng = random.Random(POOL_SPLIT_SEED)
    base_indices = rng.sample(range(len(pool)), min(len(pool), total_needed))
    all_items = [_build_eval_item(benchmark, pool, idx) for idx in base_indices]

    calib = all_items[:calib_n]
    if split == "gate1":
        req = n_items if n_items is not None else gate1_n
        if req > gate1_n or calib_n + req > len(all_items):
            raise ValueError(f"Requested {req} gate1 items exceeds gate1 capacity ({gate1_n})")
        ev = all_items[calib_n : calib_n + req]
    elif split == "gate2":
        req = n_items if n_items is not None else gate2_n
        if req <= gate2_n:
            if calib_n + gate1_n + req > len(all_items):
                raise ValueError(f"Requested {req} gate2 items exceeds pool capacity ({len(all_items) - calib_n - gate1_n})")
            ev = all_items[calib_n + gate1_n : calib_n + gate1_n + req]
        else:
            if len(base_indices) < total_needed:
                raise ValueError(f"Pool size {len(pool)} too small for base split ({total_needed})")
            extra_needed = req - gate2_n
            used = set(base_indices)
            remaining = [i for i in range(len(pool)) if i not in used]
            if extra_needed > len(remaining):
                raise ValueError(
                    f"Requested {req} gate2 items exceeds remaining disjoint pool ({gate2_n + len(remaining)})"
                )
            extra_indices = random.Random(POOL_SPLIT_SEED + 1).sample(remaining, extra_needed)
            ev = all_items[calib_n + gate1_n : calib_n + gate1_n + gate2_n] + [
                _build_eval_item(benchmark, pool, idx) for idx in extra_indices
            ]
    elif split == "smoke":
        req = n_items if n_items is not None else 2
        if calib_n + req > len(all_items):
            raise ValueError(f"Requested {req} smoke items exceeds pool capacity")
        ev = all_items[calib_n : calib_n + req]
    else:
        raise ValueError(f"Unknown split: {split!r}")
    return calib, ev


def _score_item(benchmark: str, text: str, item: Any) -> tuple[bool, bool, bool]:
    if benchmark == "gsm8k":
        has_ans = gsm8k.has_final_answer(text)
        raw_ok = gsm8k.score(text, item) > 0.0
    else:
        has_ans = math500.has_final_answer(text)
        raw_ok = math500.score(text, item) > 0.0
    return bool(raw_ok and has_ans), bool(raw_ok), bool(has_ans)


def _safe_echo(run_obj: Any, msg: str) -> None:
    """Log to RunManager.log and echo to stdout without failing on broken SSH pipes."""
    log_obj = getattr(run_obj, "log", None)
    if log_obj is not None:
        log_obj.info(msg)
    try:
        typer.echo(msg)
    except OSError:
        pass


def _json_safe_float(val: float) -> float | None:
    """Convert non-finite floats (-inf, inf, nan) to None for strict RFC-8259 JSON."""
    return float(val) if math.isfinite(val) else None


def _discrete_quantile(values: list[float], q: float) -> float:
    """Smallest value with empirical CDF >= q (no interpolation)."""
    if not values:
        return float("-inf")
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return float(s[idx])


def _weighted_discrete_quantile(
    weighted_values: list[tuple[float, Fraction]], q: Fraction
) -> float:
    """Smallest value with weighted empirical CDF >= q (exact Fraction weights, no interpolation)."""
    if not weighted_values:
        return float("-inf")
    s = sorted(weighted_values, key=lambda x: x[0])
    cum = Fraction(0, 1)
    for val, w in s:
        cum += w
        if cum >= q:
            return float(val)
    return float(s[-1][0])


def _compute_g1r_tau_h(
    item_step_pairs: list[list[float]], prefix_len: int
) -> dict[str, Any]:
    """Compute G1R-calibration-v1 threshold and empirical calibration telemetry."""
    n_items = len(item_step_pairs)
    weighted_steps: list[tuple[float, Fraction]] = []
    pre_maxes: list[float] = []
    post_maxes: list[float] = []

    for s_list in item_step_pairs:
        m = len(s_list)
        if m > 0:
            w = Fraction(1, n_items * m)
            for v in s_list:
                weighted_steps.append((v, w))
        pre_vals = s_list[:prefix_len]
        post_vals = s_list[prefix_len:]
        pre_maxes.append(max(pre_vals) if pre_vals else float("-inf"))
        post_maxes.append(max(post_vals) if post_vals else float("-inf"))

    q_step = _weighted_discrete_quantile(weighted_steps, Fraction(99, 100))
    q_pre = _discrete_quantile(pre_maxes, 0.90)
    q_post = _discrete_quantile(post_maxes, 0.90)
    tau_h = float(max(q_step, q_pre, q_post))

    pre_trig = sum(1 for v in pre_maxes if v > tau_h)
    post_trig = sum(1 for v in post_maxes if v > tau_h)
    tot_trig = sum(1 for a, b in zip(pre_maxes, post_maxes) if max(a, b) > tau_h)
    weighted_step_rate = float(sum(w for v, w in weighted_steps if v > tau_h))

    return {
        "rule": "G1R-calibration-v1",
        "tau_h": tau_h,
        "q_step": _json_safe_float(q_step),
        "q_pre": _json_safe_float(q_pre),
        "q_post": _json_safe_float(q_post),
        "q_step_is_neg_inf": bool(q_step == float("-inf")),
        "q_pre_is_neg_inf": bool(q_pre == float("-inf")),
        "q_post_is_neg_inf": bool(q_post == float("-inf")),
        "pre_empty_items": int(sum(1 for v in pre_maxes if v == float("-inf"))),
        "post_empty_items": int(sum(1 for v in post_maxes if v == float("-inf"))),
        "n_items": n_items,
        "prefix_len": prefix_len,
        "cal_weighted_step_rate": weighted_step_rate,
        "cal_pre_item_triggers": pre_trig,
        "cal_post_item_triggers": post_trig,
        "cal_total_item_triggers": tot_trig,
    }


def _file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _calibrate(
    loaded: Any,
    calib_items: list[Any],
    *,
    max_calib_tokens: int,
    prefix_len: int = 80,
    eos_ids: set[int] | None = None,
    k_consec: int = 2,
    model_name: str = "",
    model_hf_id: str = "",
    model_revision: str = "",
    benchmark: str = "",
) -> tuple[
    dict[int, torch.Tensor],
    list[tuple[int, int]],
    dict[int, tuple[float, float]],
    dict[str, Any],
]:
    """Calibrate mean_state, ranked_heads, clip_bounds, and G1R-calibration-v1 tau_h."""
    model = loaded.model
    tokenizer = loaded.tokenizer
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    n_heads = int(model.config.num_attention_heads)
    hd = head_dim_of(model)
    device = next(model.parameters()).device

    if eos_ids is None:
        eos_ids = _resolve_eos_ids(model, tokenizer, model_name)

    sum_vecs = {l: torch.zeros(n_heads, hd, dtype=torch.float64) for l in range(n_layers)}
    sum_norms = {l: torch.zeros(n_heads, dtype=torch.float64) for l in range(n_layers)}
    counts = {l: 0 for l in range(n_layers)}
    act_samples: dict[int, list[torch.Tensor]] = {l: [] for l in range(n_layers)}
    item_step_pairs: list[list[float]] = []
    item_raw_traces: list[dict[str, Any]] = []
    item_ids: list[str] = []

    handles = []

    def make_hook(l_idx: int):
        def hook(_mod, args):
            x = args[0]
            if x.shape[1] == 1:
                z = x[0, 0, :].detach().float().view(n_heads, hd).cpu()
                sum_vecs[l_idx] += z.double()
                sum_norms[l_idx] += torch.linalg.norm(z, dim=-1).double()
                counts[l_idx] += 1
                if len(act_samples[l_idx]) < 200:
                    act_samples[l_idx].append(z.flatten()[::8])

        return hook

    for idx, layer in enumerate(layers):
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(make_hook(idx)))

    try:
        rendered = _render_texts(
            tokenizer, [it.prompt for it in calib_items], system_prompt=None, enable_thinking=False
        )
        with torch.no_grad():
            for it, txt in zip(calib_items, rendered):
                item_ids.append(it.question_id)
                enc = tokenizer(txt, return_tensors="pt").to(device)
                out = model(input_ids=enc["input_ids"], use_cache=True)
                past_kv = out.past_key_values
                raw_logits = out.logits[0, -1, :]
                h_prev = _predictive_entropy(raw_logits)
                if prefix_len > 0:
                    logits_eff, _ = _suppress_eos(raw_logits, eos_ids)
                else:
                    logits_eff = raw_logits
                tok = int(torch.argmax(logits_eff).item())
                gen_tokens: list[int] = [tok]
                raw_entropies: list[float] = [h_prev]
                n_toks = 1
                pos = 0
                s_list: list[float] = []
                terminated_by_eos = False
                eos_step_pos: int | None = None

                while n_toks < max_calib_tokens:
                    cur_in = torch.tensor([[tok]], dtype=torch.long, device=device)
                    out = model(input_ids=cur_in, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    raw_logits = out.logits[0, -1, :]
                    h_curr = _predictive_entropy(raw_logits)
                    if pos < prefix_len - 1:
                        logits_eff, _ = _suppress_eos(raw_logits, eos_ids)
                    else:
                        logits_eff = raw_logits
                    tok = int(torch.argmax(logits_eff).item())
                    gen_tokens.append(tok)
                    raw_entropies.append(h_curr)
                    n_toks += 1
                    # Skip terminal EOS step where rollback_decode exits before gate check
                    if tok in eos_ids and pos >= prefix_len - 1:
                        terminated_by_eos = True
                        eos_step_pos = pos
                        break
                    if k_consec == 2:
                        s_list.append(min(h_prev, h_curr))
                    else:
                        s_list.append(h_curr)
                    h_prev = h_curr
                    pos += 1
                item_step_pairs.append(s_list)
                item_raw_traces.append(
                    {
                        "item_id": it.question_id,
                        "raw_entropies": raw_entropies,
                        "token_ids": gen_tokens,
                        "qualifying_steps": len(s_list),
                        "terminated_by_eos": terminated_by_eos,
                        "eos_step_pos": eos_step_pos,
                    }
                )
    finally:
        for h in handles:
            h.remove()

    mean_state = {l: (sum_vecs[l] / max(1, counts[l])).float() for l in range(n_layers)}
    vuln_pairs = []
    for l in range(n_layers // 2, n_layers):
        mean_n = sum_norms[l] / max(1, counts[l])
        for h in range(n_heads):
            vuln_pairs.append((float(mean_n[h].item()), l, h))
    vuln_pairs.sort(reverse=True)
    ranked_heads = [(l, h) for (_n, l, h) in vuln_pairs]

    clip_bounds: dict[int, tuple[float, float]] = {}
    for l in range(n_layers):
        if act_samples[l]:
            cat = torch.cat(act_samples[l]).numpy()
            clip_bounds[l] = (float(np.quantile(cat, 0.001)), float(np.quantile(cat, 0.999)))
        else:
            clip_bounds[l] = (-10.0, 10.0)

    calib_meta = _compute_g1r_tau_h(item_step_pairs, prefix_len=prefix_len)
    calib_meta["model_name"] = model_name
    calib_meta["model_hf_id"] = model_hf_id
    calib_meta["model_revision"] = model_revision
    calib_meta["benchmark"] = benchmark
    calib_meta["eos_ids"] = sorted(eos_ids)
    calib_meta["prompt_config"] = {"system_prompt": None, "enable_thinking": False}
    calib_meta["max_calib_tokens"] = max_calib_tokens
    calib_meta["k_consec"] = k_consec
    calib_meta["pool_split_seed"] = POOL_SPLIT_SEED
    calib_meta["item_ids"] = item_ids
    calib_meta["item_step_pairs"] = item_step_pairs
    calib_meta["item_raw_traces"] = item_raw_traces
    calib_meta["code_hashes"] = {
        "run_p26_hacr.py": _file_sha256(Path(__file__)),
        "homeostatic_kv_rollback.py": _file_sha256(
            Path(__file__).resolve().parents[1]
            / "src"
            / "llmchem"
            / "interventions"
            / "homeostatic_kv_rollback.py"
        ),
    }
    return mean_state, ranked_heads, clip_bounds, calib_meta


def _save_calib(
    path: Path,
    mean_state: dict[int, torch.Tensor],
    ranked_heads: list[tuple[int, int]],
    clip_bounds: dict[int, tuple[float, float]],
    tau_h_or_meta: float | dict[str, Any],
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(tau_h_or_meta, dict):
        calib_meta = dict(tau_h_or_meta)
        tau_h = float(calib_meta["tau_h"])
    else:
        tau_h = float(tau_h_or_meta)
        calib_meta = {"tau_h": tau_h, "rule": "legacy"}

    for key in ("q_step", "q_pre", "q_post"):
        if key in calib_meta and isinstance(calib_meta[key], float):
            calib_meta[f"{key}_is_neg_inf"] = bool(calib_meta[key] == float("-inf"))
            calib_meta[key] = _json_safe_float(calib_meta[key])

    torch.save(
        {
            "mean_state": mean_state,
            "ranked_heads": ranked_heads,
            "clip_bounds": clip_bounds,
            "tau_h": tau_h,
            "calib_meta": calib_meta,
        },
        path,
    )
    sidecar_path = path.with_suffix(".json")
    sidecar_payload = {
        **calib_meta,
        "tau_h": _json_safe_float(tau_h),
        "ranked_heads": [list(h) for h in ranked_heads],
        "clip_bounds": {str(k): [float(v[0]), float(v[1])] for k, v in clip_bounds.items()},
    }
    sidecar_path.write_text(
        json.dumps(sidecar_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return _file_sha256(sidecar_path) or ""


def _load_calib(
    path: Path,
    *,
    strict_g1r: bool = False,
    expected_model_name: str | None = None,
    expected_model_hf_id: str | None = None,
    expected_model_revision: str | None = None,
    expected_benchmark: str | None = None,
    expected_max_calib_tokens: int | None = None,
    expected_prefix_len: int | None = None,
    expected_eos_ids: set[int] | None = None,
    expected_k_consec: int = 2,
) -> tuple[dict[int, torch.Tensor], list[tuple[int, int]], dict[int, tuple[float, float]], dict[str, Any]]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    meta = dict(data.get("calib_meta") or {"tau_h": float(data["tau_h"]), "rule": "legacy"})
    pt_sha256 = _file_sha256(path)
    sidecar_path = path.with_suffix(".json")
    sidecar_sha256 = _file_sha256(sidecar_path) if sidecar_path.exists() else None
    if strict_g1r:
        if meta.get("rule") != "G1R-calibration-v1":
            raise ValueError(f"Calibration rule mismatch: expected G1R-calibration-v1, got {meta.get('rule')}")
        checks = [
            ("model_name", expected_model_name),
            ("model_hf_id", expected_model_hf_id),
            ("model_revision", expected_model_revision),
            ("benchmark", expected_benchmark),
            ("max_calib_tokens", expected_max_calib_tokens),
            ("prefix_len", expected_prefix_len),
            ("k_consec", expected_k_consec),
            ("pool_split_seed", POOL_SPLIT_SEED),
        ]
        for field, expected in checks:
            if expected is not None and expected != "" and meta.get(field) != expected:
                raise ValueError(f"Calibration {field} mismatch: expected {expected!r}, got {meta.get(field)!r}")
        if expected_eos_ids is not None and meta.get("eos_ids") != sorted(expected_eos_ids):
            raise ValueError(
                f"Calibration eos_ids mismatch: expected {sorted(expected_eos_ids)!r}, got {meta.get('eos_ids')!r}"
            )
        if sidecar_path.exists():
            sidecar_data = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if sidecar_data.get("tau_h") != _json_safe_float(float(meta["tau_h"])):
                raise ValueError("Calibration .pt and .json sidecar tau_h mismatch")
            if "pt_sha256" in sidecar_data and sidecar_data["pt_sha256"] != pt_sha256:
                raise ValueError("Calibration .pt SHA-256 mismatch vs sidecar")
    if sidecar_sha256 is not None:
        meta["sidecar_sha256"] = sidecar_sha256
    meta["pt_sha256"] = pt_sha256
    return data["mean_state"], data["ranked_heads"], data["clip_bounds"], meta


def _run_greedy_arm(
    loaded: Any,
    prompt_text: str,
    schedule: PrefixMaskSchedule,
    mode: str,
    *,
    prefix_len: int,
    max_new_tokens: int,
    eos_ids: set[int],
    enforce_floor: bool,
    mean_state: dict[int, torch.Tensor] | None = None,
    clip_bounds: dict[int, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    model = loaded.model
    tokenizer = loaded.tokenizer
    device = next(model.parameters()).device
    enc = tokenizer(prompt_text, return_tensors="pt").to(device)
    prompt_len = int(enc["input_ids"].shape[1])

    min_tok = prefix_len if enforce_floor else 0
    with homeostatic_stage1_context(
        model, schedule, mode, mean_state=mean_state, clip_bounds=clip_bounds
    ) as session:
        with torch.no_grad():
            out = model.generate(
                **enc,
                min_new_tokens=min_tok,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                eos_token_id=list(eos_ids) if eos_ids else None,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
    gen_ids = out.sequences[0, prompt_len:].tolist()
    eos_sup = 0
    if enforce_floor and out.scores:
        for step_sc in out.scores[:prefix_len]:
            raw_arg = int(torch.argmax(step_sc[0]).item())
            if raw_arg in eos_ids:
                eos_sup += 1
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    truncated = len(gen_ids) >= max_new_tokens and (not gen_ids or gen_ids[-1] not in eos_ids)
    if mode != "clean" and enforce_floor:
        session.ledger.assert_budget_invariant()
    return {
        "generated_ids": gen_ids,
        "text": text,
        "committed_tokens": len(gen_ids),
        "n_forward_passes": session.ledger.decode_passes + 1,
        "truncated": truncated,
        "eos_suppressed_steps": eos_sup,
        "scheduled_budget": session.ledger.scheduled if mode != "clean" else 0,
        "committed_budget": session.ledger.committed if mode != "clean" else 0,
        "executed_budget": session.ledger.executed if mode != "clean" else 0,
        "n_rollbacks": 0,
        "rollback_positions": [],
    }


def _jsd(p: torch.Tensor, q: torch.Tensor) -> float:
    m = 0.5 * (p + q)
    kl_pm = F.kl_div(m.clamp_min(1e-12).log(), p, reduction="sum")
    kl_qm = F.kl_div(m.clamp_min(1e-12).log(), q, reduction="sum")
    return float(0.5 * (kl_pm + kl_qm).item())


def _run_dola_arm(
    loaded: Any,
    prompt_text: str,
    schedule: PrefixMaskSchedule,
    *,
    prefix_len: int,
    max_new_tokens: int,
    eos_ids: set[int],
    alpha_plaus: float = 0.1,
) -> dict[str, Any]:
    """True DoLa decoding (Chuang et al., ICLR 2024): plausibility mask + JSD layer selection (G5)."""
    model = loaded.model
    tokenizer = loaded.tokenizer
    device = next(model.parameters()).device
    enc = tokenizer(prompt_text, return_tensors="pt").to(device)
    input_ids = enc["input_ids"]
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    cand_layers = list(range(0, max(1, n_layers // 2), max(1, (n_layers // 2) // 4)))

    with homeostatic_stage1_context(model, schedule, "uncompensated") as session:
        session.auto_advance = False
        generated: list[int] = []
        eos_sup = 0
        with torch.no_grad():
            for step in range(-1, max_new_tokens - 1):
                if step >= 0:
                    session.set_decode_pos(step, commit=True)
                    cur = torch.tensor([[generated[-1]]], dtype=torch.long, device=device)
                    out = model(
                        input_ids=cur, past_key_values=past_kv, use_cache=True, output_hidden_states=True
                    )
                else:
                    out = model(input_ids=input_ids, use_cache=True, output_hidden_states=True)
                past_kv = out.past_key_values
                final_logits = out.logits[0, -1, :].float()
                p_final = F.softmax(final_logits, dim=-1)

                # Adaptive plausibility constraint V_head (Chuang et al., 2024)
                plaus_mask = p_final >= (alpha_plaus * p_final.max())

                # Select premature layer maximizing JSD(p_final || p_prem)
                best_prem_logits = None
                best_jsd = -1.0
                for l_idx in cand_layers:
                    h_prem = out.hidden_states[l_idx + 1][0, -1, :]
                    if hasattr(model, "model") and hasattr(model.model, "norm"):
                        h_prem = model.model.norm(h_prem)
                    prem_l = model.lm_head(h_prem).float()
                    p_prem = F.softmax(prem_l, dim=-1)
                    d_jsd = _jsd(p_final, p_prem)
                    if d_jsd > best_jsd:
                        best_jsd = d_jsd
                        best_prem_logits = prem_l

                dola_logits = F.log_softmax(final_logits, dim=-1) - F.log_softmax(
                    best_prem_logits, dim=-1
                )
                dola_logits = dola_logits.masked_fill(~plaus_mask, -float("inf"))
                if step < prefix_len - 1:
                    if int(torch.argmax(dola_logits).item()) in eos_ids:
                        eos_sup += 1
                    for eid in eos_ids:
                        if 0 <= eid < dola_logits.shape[-1]:
                            dola_logits[eid] = -float("inf")
                tok = int(torch.argmax(dola_logits).item())
                generated.append(tok)
                if tok in eos_ids and step >= prefix_len - 1:
                    break
        session.ledger.assert_budget_invariant()
    text = tokenizer.decode(generated, skip_special_tokens=True)
    truncated = len(generated) >= max_new_tokens and (not generated or generated[-1] not in eos_ids)
    return {
        "generated_ids": generated,
        "text": text,
        "committed_tokens": len(generated),
        "n_forward_passes": session.ledger.decode_passes + 1,
        "truncated": truncated,
        "eos_suppressed_steps": eos_sup,
        "scheduled_budget": session.ledger.scheduled,
        "committed_budget": session.ledger.committed,
        "executed_budget": session.ledger.executed,
        "n_rollbacks": 0,
        "rollback_positions": [],
    }


def _run_self_consistency_3x(
    loaded: Any,
    prompt_text: str,
    schedule: PrefixMaskSchedule,
    benchmark: str,
    *,
    prefix_len: int,
    max_new_tokens: int,
    eos_ids: set[int],
    seed: int,
) -> dict[str, Any]:
    model = loaded.model
    tokenizer = loaded.tokenizer
    device = next(model.parameters()).device
    enc = tokenizer(prompt_text, return_tensors="pt").to(device)
    prompt_len = int(enc["input_ids"].shape[1])

    texts: list[str] = []
    answers: list[str | None] = []
    valid_flags: list[bool] = []
    truncs: list[bool] = []
    total_passes = 0
    total_exec = 0
    for s_idx in range(3):
        torch.manual_seed(seed + s_idx * 31)
        with homeostatic_stage1_context(model, schedule, "uncompensated") as session:
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    min_new_tokens=prefix_len,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    eos_token_id=list(eos_ids) if eos_ids else None,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            session.ledger.assert_budget_invariant()
            total_passes += session.ledger.decode_passes + 1
            total_exec += session.ledger.executed
        gen_ids = out[0, prompt_len:].tolist()
        truncs.append(len(gen_ids) >= max_new_tokens and (not gen_ids or gen_ids[-1] not in eos_ids))
        txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
        texts.append(txt)
        if benchmark == "gsm8k":
            ans_val = gsm8k.extract_answer(txt)
            answers.append(str(ans_val) if ans_val is not None else None)
            valid_flags.append(gsm8k.has_final_answer(txt))
        else:
            answers.append(math500.extract_answer(txt))
            valid_flags.append(math500.has_final_answer(txt))

    valid_pairs = [(a, i) for i, (a, ok) in enumerate(zip(answers, valid_flags)) if ok and a is not None]
    if valid_pairs:
        counts = Counter(a for a, _ in valid_pairs)
        top_ans, top_cnt = counts.most_common(1)[0]
        if top_cnt >= 2:
            chosen_idx = next(i for a, i in valid_pairs if a == top_ans)
        else:
            chosen_idx = valid_pairs[0][1]
    else:
        chosen_idx = 0

    return {
        "generated_ids": [],
        "text": texts[chosen_idx],
        "committed_tokens": len(tokenizer.encode(texts[chosen_idx], add_special_tokens=False)),
        "n_forward_passes": total_passes,
        "truncated": truncs[chosen_idx],
        "eos_suppressed_steps": 0,
        "scheduled_budget": schedule.total_budget,
        "committed_budget": schedule.total_budget,
        "executed_budget": total_exec,
        "n_rollbacks": 0,
        "rollback_positions": [],
    }


@app.command()
def main(
    model_name: str = typer.Option("tiny-test-model", help="Model registry key"),
    benchmark: str = typer.Option("gsm8k", help="gsm8k or math500"),
    split: str = typer.Option("gate1", help="gate1, gate2, or smoke"),
    arms: str = typer.Option("full_20", help="full_20, replication_8, pilot_math500, or comma list"),
    n_items: int | None = typer.Option(None, help="Override item count"),
    n_seeds: int = typer.Option(3, help="Number of schedule seeds per item"),
    calib_items: int = typer.Option(50, help="Calibration split size (P6=50)"),
    prefix_len: int = typer.Option(80, help="Bounded prefix window length"),
    max_new_tokens: int = typer.Option(512, help="Horizon T_max (must exceed prefix_len)"),
    n_bursts: int = typer.Option(4, help="Constant bursts per schedule"),
    burst_len: int = typer.Option(3, help="Consecutive steps per burst"),
    head_fraction: float = typer.Option(0.40, help="Head fraction per burst step"),
    seed: int = typer.Option(42, help="Schedule master seed (1000 Gate1, 42 Gate2)"),
    gate_prefix_only: bool = typer.Option(
        False,
        "--gate-prefix-only/--no-gate-prefix-only",
        help="Restrict Stage 2 rollback gate to [0, prefix_len) (P7)",
    ),
    save_calib: Path | None = typer.Option(None, help="Save frozen calibration artifact"),
    load_calib: Path | None = typer.Option(None, help="Load frozen calibration artifact"),
    resume_dir: Path | None = typer.Option(None, help="Resume existing run dir"),
    tag: str = typer.Option("p26-run", help="Run slug"),
) -> None:
    if not isinstance(gate_prefix_only, bool):
        gate_prefix_only = bool(getattr(gate_prefix_only, "default", False))
    if max_new_tokens <= prefix_len:
        raise typer.BadParameter(f"max_new_tokens ({max_new_tokens}) must exceed prefix_len ({prefix_len}) (I1)")

    if arms == "full_20":
        arm_list = FULL_20_ARMS
    elif arms == "mini_pilot_9":
        arm_list = MINI_PILOT_9_ARMS
    elif arms == "pilot_w1_7":
        arm_list = PILOT_W1_7_ARMS
    elif arms == "headroom_2":
        arm_list = HEADROOM_2_ARMS
    elif arms == "replication_8":
        arm_list = REPLICATION_8_ARMS
    elif arms == "pilot_math500":
        arm_list = PILOT_MATH500_ARMS
    else:
        arm_list = [a.strip() for a in arms.split(",") if a.strip()]

    set_seed(seed)
    cfg_model = load_model_config(model_name)
    loaded = load_model(cfg_model["hf_id"], **model_load_kwargs(cfg_model))
    model = loaded.model
    tokenizer = loaded.tokenizer
    n_layers = len(_get_decoder_layers(model))
    n_heads = int(model.config.num_attention_heads)
    eos_ids = _resolve_eos_ids(model, tokenizer, model_name)

    calib, eval_items = load_disjoint_items(
        benchmark, calib_n=calib_items, gate1_n=50, gate2_n=200, split=split, n_items=n_items
    )
    calib_pt_sha256: str | None = None
    calib_sidecar_sha256: str | None = None
    calib_source_path: str | None = None
    model_hf_id = str(cfg_model.get("hf_id", ""))
    model_revision = str(getattr(model.config, "_commit_hash", "") or "")
    if load_calib is not None:
        mean_state, ranked_heads, clip_bounds, calib_meta = _load_calib(
            load_calib,
            strict_g1r=True,
            expected_model_name=model_name,
            expected_model_hf_id=model_hf_id,
            expected_model_revision=model_revision,
            expected_benchmark=benchmark,
            expected_max_calib_tokens=max_new_tokens,
            expected_prefix_len=prefix_len,
            expected_eos_ids=eos_ids,
            expected_k_consec=2,
        )
        calib_source_path = str(load_calib)
        calib_pt_sha256 = calib_meta.get("pt_sha256")
        calib_sidecar_sha256 = calib_meta.get("sidecar_sha256")
    else:
        mean_state, ranked_heads, clip_bounds, calib_meta = _calibrate(
            loaded,
            calib,
            max_calib_tokens=max_new_tokens,
            prefix_len=prefix_len,
            eos_ids=eos_ids,
            k_consec=2,
            model_name=model_name,
            model_hf_id=model_hf_id,
            model_revision=model_revision,
            benchmark=benchmark,
        )
        if save_calib is not None:
            save_calib.parent.mkdir(parents=True, exist_ok=True)
            calib_sidecar_sha256 = _save_calib(save_calib, mean_state, ranked_heads, clip_bounds, calib_meta)
            calib_pt_sha256 = _file_sha256(save_calib)
            calib_source_path = str(save_calib)
    calib_sha256 = calib_pt_sha256 or calib_sidecar_sha256
    tau_h = float(calib_meta["tau_h"])

    code_hashes = {
        "run_p26_hacr.py": _file_sha256(Path(__file__)),
        "homeostatic_kv_rollback.py": _file_sha256(
            Path(__file__).resolve().parents[1]
            / "src"
            / "llmchem"
            / "interventions"
            / "homeostatic_kv_rollback.py"
        ),
    }

    run_cfg = {
        "experiment": "p26_hacr",
        "model_name": model_name,
        "benchmark": benchmark,
        "split": split,
        "arms": arm_list,
        "n_items": len(eval_items),
        "n_seeds": n_seeds,
        "prefix_len": prefix_len,
        "max_new_tokens": max_new_tokens,
        "n_bursts": n_bursts,
        "burst_len": burst_len,
        "head_fraction": head_fraction,
        "calibration_rule": calib_meta.get("rule", "G1R-calibration-v1"),
        "tau_h": _json_safe_float(tau_h),
        "q_step": _json_safe_float(calib_meta["q_step"]) if calib_meta.get("q_step") is not None else None,
        "q_pre": _json_safe_float(calib_meta["q_pre"]) if calib_meta.get("q_pre") is not None else None,
        "q_post": _json_safe_float(calib_meta["q_post"]) if calib_meta.get("q_post") is not None else None,
        "q_pre_is_neg_inf": bool(calib_meta.get("q_pre_is_neg_inf", False)),
        "q_post_is_neg_inf": bool(calib_meta.get("q_post_is_neg_inf", False)),
        "calib_path": calib_source_path,
        "calib_sha256": calib_sha256,
        "calib_pt_sha256": calib_pt_sha256,
        "calib_sidecar_sha256": calib_sidecar_sha256,
        "code_hashes": code_hashes,
        "gate_prefix_only": gate_prefix_only,
        "gate_max_pos": prefix_len if gate_prefix_only else None,
        "seed": seed,
    }

    completed_keys: set[tuple[str, str, int]] = set()
    existing_records: list[dict[str, Any]] = []
    if resume_dir is not None:
        snap_path = resume_dir / "config.snapshot.yaml"
        res_path = resume_dir / "results.jsonl"
        if not snap_path.exists() or not res_path.exists():
            raise ValueError(f"--resume-dir {resume_dir} missing config.snapshot.yaml or results.jsonl")
        prev_cfg = yaml.safe_load(snap_path.read_text(encoding="utf-8")) or {}
        for k in (
            "model_name",
            "benchmark",
            "split",
            "n_items",
            "n_seeds",
            "prefix_len",
            "max_new_tokens",
            "n_bursts",
            "burst_len",
            "head_fraction",
            "seed",
            "calibration_rule",
            "calib_sha256",
            "tau_h",
            "gate_max_pos",
            "code_hashes",
        ):
            if prev_cfg.get(k) != run_cfg.get(k):
                raise ValueError(
                    f"--resume-dir config mismatch on {k!r}: prev={prev_cfg.get(k)!r} vs curr={run_cfg.get(k)!r}"
                )
        allowed_items = {it.question_id for it in eval_items}
        allowed_arms = set(arm_list)
        with open(res_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    key = (rec["item_id"], rec["arm"], int(rec["seed_idx"]))
                    if key[0] not in allowed_items or key[1] not in allowed_arms:
                        raise ValueError(f"--resume-dir contains out-of-scope record key {key}")
                    valid_seeds = (
                        {0} if key[1] in SINGLE_SEED_CLEAN_ARMS else set(range(n_seeds))
                    )
                    if key[2] not in valid_seeds:
                        raise ValueError(f"--resume-dir contains invalid seed_idx in {key}")
                    if key in completed_keys:
                        raise ValueError(f"--resume-dir contains duplicate record key {key}")
                    existing_records.append(rec)
                    completed_keys.add(key)

    records: list[dict[str, Any]] = list(existing_records)
    loop_equiv_ok: bool | None = None

    with RunManager(experiment="p26_hacr", config=run_cfg, slug=tag) as run:
        if eval_items:
            first_rendered = _render_texts(
                tokenizer, [eval_items[0].prompt], system_prompt=None, enable_thinking=False
            )[0]
            first_enc = tokenizer(first_rendered, return_tensors="pt").to(next(model.parameters()).device)
            empty_sched0 = PrefixMaskSchedule("clean", 0, prefix_len, {})
            eq_clean = _run_greedy_arm(
                loaded, first_rendered, empty_sched0, "clean",
                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                eos_ids=eos_ids, enforce_floor=True,
            )
            gate_max_pos = prefix_len if gate_prefix_only else None
            eq_rb = rollback_decode(
                model, tokenizer, first_enc["input_ids"], empty_sched0,
                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                eos_token_ids=eos_ids, entropy_threshold=1e9,
                gate_max_pos=gate_max_pos,
            )
            loop_equiv_ok = (eq_rb.generated_ids == eq_clean["generated_ids"])
            run.log.info(f"G6 loop_equivalence_ok={loop_equiv_ok} on item_0={eval_items[0].question_id}")
            if not loop_equiv_ok:
                raise RuntimeError("G6 loop equivalence check failed on item 0!")
        results_path = run.run_dir / "results.jsonl"
        with open(results_path, "w") as out_f:
            for rec in existing_records:
                out_f.write(json.dumps(rec) + "\n")
            out_f.flush()

            for item_idx, item in enumerate(eval_items):
                rendered = _render_texts(
                    tokenizer, [item.prompt], system_prompt=None, enable_thinking=False
                )[0]
                enc = tokenizer(rendered, return_tensors="pt").to(next(model.parameters()).device)
                clean_ids_first: list[int] | None = None

                for arm in arm_list:
                    seeds_to_run = (
                        [0]
                        if arm in SINGLE_SEED_CLEAN_ARMS
                        else list(range(n_seeds))
                    )
                    for s_idx in seeds_to_run:
                        if (item.question_id, arm, s_idx) in completed_keys:
                            continue
                        sched_seed = seed + item_idx * 1000 + s_idx
                        scheds = build_prefix_schedules(
                            n_layers=n_layers,
                            n_heads=n_heads,
                            prefix_len=prefix_len,
                            n_bursts=n_bursts,
                            burst_len=burst_len,
                            head_fraction=head_fraction,
                            seed=sched_seed,
                            ranked_heads=ranked_heads,
                        )
                        empty_sched = PrefixMaskSchedule("clean", 0, prefix_len, {})

                        if arm in ("clean", "clean_free"):
                            res = _run_greedy_arm(
                                loaded, rendered, empty_sched, "clean",
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                eos_ids=eos_ids, enforce_floor=(arm == "clean"),
                            )
                            if item_idx == 0 and arm == "clean":
                                clean_ids_first = res["generated_ids"]
                                # G6: Verify rollback_decode with tau_h=1e9 matches model.generate
                                eq_rb = rollback_decode(
                                    model, tokenizer, enc["input_ids"], empty_sched,
                                    prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                    eos_token_ids=eos_ids, entropy_threshold=1e9,
                                )
                                loop_equiv_ok = (eq_rb.generated_ids == clean_ids_first)
                                if not loop_equiv_ok:
                                    raise RuntimeError("G6 loop equivalence check failed on item 0!")
                        elif arm == "burst_uncompensated":
                            res = _run_greedy_arm(
                                loaded, rendered, scheds["burst"], "uncompensated",
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                eos_ids=eos_ids, enforce_floor=True,
                            )
                        elif arm in ("iid_matched", "static_pruning_random", "attn_sublayer_drop"):
                            res = _run_greedy_arm(
                                loaded, rendered, scheds[arm], "uncompensated",
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                eos_ids=eos_ids, enforce_floor=True,
                            )
                        elif arm == "static_pruning_ranked":
                            r_sched = build_static_ranked_schedule(
                                ranked_heads, prefix_len=prefix_len, total_budget=scheds["burst"].total_budget
                            )
                            res = _run_greedy_arm(
                                loaded, rendered, r_sched, "uncompensated",
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                eos_ids=eos_ids, enforce_floor=True,
                            )
                        elif arm in ("inverted_dropout", "mean_fill", "ranger_clip"):
                            res = _run_greedy_arm(
                                loaded, rendered, scheds["burst"], arm,
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                eos_ids=eos_ids, enforce_floor=True,
                                mean_state=mean_state, clip_bounds=clip_bounds,
                            )
                        elif arm == "hacr_gain_only":
                            res = _run_greedy_arm(
                                loaded, rendered, scheds["burst"], "gain_p05",
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                eos_ids=eos_ids, enforce_floor=True,
                            )
                        elif arm == "hacr_temporal_hold":
                            res = _run_greedy_arm(
                                loaded, rendered, scheds["burst"], "temporal_hold",
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                eos_ids=eos_ids, enforce_floor=True,
                            )
                        elif arm == "dola_decoding":
                            res = _run_dola_arm(
                                loaded, rendered, scheds["burst"],
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens, eos_ids=eos_ids,
                            )
                        elif arm == "self_consistency_3x":
                            res = _run_self_consistency_3x(
                                loaded, rendered, scheds["burst"], benchmark,
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                eos_ids=eos_ids, seed=sched_seed,
                            )
                        elif arm in (
                            "temp_resampling",
                            "hold_resample_w1",
                            "hold_resample_w1_clean",
                            "kvr_only",
                            "hacr_full",
                            "hacr_full_clean",
                            "always_on_hold_resample_w5",
                        ):
                            rb_sched = (
                                empty_sched
                                if arm in ("hacr_full_clean", "hold_resample_w1_clean")
                                else scheds["burst"]
                            )
                            w_val = (
                                1
                                if arm in ("temp_resampling", "hold_resample_w1", "hold_resample_w1_clean")
                                else 5
                            )
                            use_s1 = arm in (
                                "hold_resample_w1",
                                "hold_resample_w1_clean",
                                "hacr_full",
                                "hacr_full_clean",
                                "always_on_hold_resample_w5",
                            )
                            always_s1 = arm == "always_on_hold_resample_w5"
                            rb = rollback_decode(
                                model, tokenizer, enc["input_ids"], rb_sched,
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                eos_token_ids=eos_ids, w=w_val, n_candidates=3,
                                use_stage1_on_rollback=use_s1, always_on_stage1=always_s1,
                                entropy_threshold=tau_h, k_consec=2, max_rollbacks=3,
                                rng_seed=sched_seed, mean_state=mean_state,
                                gate_max_pos=prefix_len if gate_prefix_only else None,
                            )
                            res = {
                                "text": rb.text,
                                "committed_tokens": rb.committed_tokens,
                                "n_forward_passes": rb.n_forward_passes,
                                "truncated": rb.truncated,
                                "eos_suppressed_steps": rb.eos_suppressed_steps,
                                "scheduled_budget": rb.scheduled_budget,
                                "committed_budget": rb.committed_budget,
                                "executed_budget": rb.executed_budget,
                                "n_rollbacks": rb.n_rollbacks,
                                "rollback_positions": rb.rollback_positions,
                            }
                        else:
                            raise ValueError(f"Unknown arm: {arm!r}")

                        primary_ok, raw_ok, has_ans = _score_item(benchmark, res["text"], item)
                        rec = {
                            "item_id": item.question_id,
                            "arm": arm,
                            "seed_idx": s_idx,
                            "text": res["text"],
                            "correct": primary_ok,
                            "raw_correct": raw_ok,
                            "has_final_answer": has_ans,
                            "degenerate": _is_degenerate(res["text"]),
                            "committed_tokens": res["committed_tokens"],
                            "n_forward_passes": res["n_forward_passes"],
                            "truncated": res["truncated"],
                            "eos_suppressed_steps": res["eos_suppressed_steps"],
                            "eos_suppressed_rate": res["eos_suppressed_steps"] / max(1, prefix_len),
                            "scheduled_budget": res["scheduled_budget"],
                            "committed_budget": res["committed_budget"],
                            "executed_budget": res["executed_budget"],
                            "n_rollbacks": res["n_rollbacks"],
                            "rollback_positions": res["rollback_positions"],
                        }
                        records.append(rec)
                        out_f.write(json.dumps(rec) + "\n")
                        out_f.flush()

        by_arm: dict[str, dict[str, Any]] = {}
        for arm in arm_list:
            sub = [r for r in records if r["arm"] == arm]
            by_arm[arm] = {
                "n": len(sub),
                "accuracy_primary": float(np.mean([r["correct"] for r in sub])),
                "accuracy_raw": float(np.mean([r["raw_correct"] for r in sub])),
                "answer_format_rate": float(np.mean([r["has_final_answer"] for r in sub])),
                "truncation_rate": float(np.mean([r["truncated"] for r in sub])),
                "degenerate_rate": float(np.mean([r["degenerate"] for r in sub])),
                "eos_suppressed_rate": float(np.mean([r["eos_suppressed_rate"] for r in sub])),
                "mean_forward_passes": float(np.mean([r["n_forward_passes"] for r in sub])),
                "budget_mismatch_count": int(
                    sum(1 for r in sub if r["committed_budget"] != r["scheduled_budget"])
                ),
            }
        clean_trunc = by_arm.get("clean", {}).get("truncation_rate", 0.0)
        summary = {
            "model_name": model_name,
            "benchmark": benchmark,
            "split": split,
            "calibration_rule": calib_meta.get("rule", "G1R-calibration-v1"),
            "calib_path": calib_source_path,
            "calib_sha256": calib_sha256,
            "calib_pt_sha256": calib_pt_sha256,
            "calib_sidecar_sha256": calib_sidecar_sha256,
            "tau_h": _json_safe_float(tau_h),
            "tau_h_components": {
                "q_step": _json_safe_float(calib_meta["q_step"]) if calib_meta.get("q_step") is not None else None,
                "q_pre": _json_safe_float(calib_meta["q_pre"]) if calib_meta.get("q_pre") is not None else None,
                "q_post": _json_safe_float(calib_meta["q_post"]) if calib_meta.get("q_post") is not None else None,
                "q_pre_is_neg_inf": bool(calib_meta.get("q_pre_is_neg_inf", False)),
                "q_post_is_neg_inf": bool(calib_meta.get("q_post_is_neg_inf", False)),
            },
            "loop_equivalence_ok": loop_equiv_ok,
            "clean_truncation_void": clean_trunc > 0.02,
            "arms": by_arm,
        }
        run.write_json("summary.json", summary)
        _safe_echo(
            run,
            f"Completed {len(records)} evaluations; loop_equiv={loop_equiv_ok}; "
            f"clean_trunc_void={summary['clean_truncation_void']}",
        )


if __name__ == "__main__":
    app()
