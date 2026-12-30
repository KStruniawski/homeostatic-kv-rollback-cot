"""Runner for p26.P9: Base-Rate / Iatrogenic Paradox & Coincidence-Gated EMA Hold."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import typer
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from llmchem.battery import gsm8k
from llmchem.interventions.homeostatic_kv_rollback import (
    PrefixMaskSchedule,
    build_prefix_schedules,
    token_agreement_fork_decode,
)
from llmchem.interventions.residual_noise import _get_decoder_layers
from llmchem.models.hf import _render_texts, load_model, model_load_kwargs
from llmchem.models.registry import load_model_config
from llmchem.utils import RunManager, set_seed
from runners.run_p26_hacr import (
    _build_eval_item,
    _is_degenerate,
    _resolve_eos_ids,
    _run_greedy_arm,
    _safe_echo,
    _score_item,
    load_disjoint_items,
)

app = typer.Typer(add_completion=False)

P9_SPLIT_SEED = 20261118

PARADOX_ARMS = [
    "clean",
    "burst_uncompensated",
    "hacr_temporal_hold",
    "coincidence_ema_hold",
    "token_agreement_fork",
]

PARADOX_P9_5_ARMS = [
    "clean",
    "burst_uncompensated",
    "hacr_temporal_hold",
    "ema_hold",
    "coincidence_ema_hold",
]

HEADROOM_2_ARMS = ["clean", "burst_uncompensated"]

ARM_TO_STAGE1_MODE = {
    "burst_uncompensated": "uncompensated",
    "hacr_temporal_hold": "temporal_hold",
    "ema_hold": "ema_hold",
    "coincidence_ema_hold": "coincidence_ema_hold",
}


def load_p9_disjoint_items(split: str, n_items: int | None = None) -> list[Any]:
    """Return disjoint GSM8K items outside calib[0:50], gate1[50:100], and gate2_n400."""
    if split == "gate1":
        _, ev = load_disjoint_items(
            "gsm8k", calib_n=50, gate1_n=50, gate2_n=200, split="gate1", n_items=n_items
        )
        return ev

    cal, g2_400 = load_disjoint_items(
        "gsm8k", calib_n=50, gate1_n=50, gate2_n=200, split="gate2", n_items=400
    )
    _, g1 = load_disjoint_items(
        "gsm8k", calib_n=50, gate1_n=50, gate2_n=200, split="gate1", n_items=50
    )
    used_ids = {x.question_id for x in cal} | {x.question_id for x in g1} | {x.question_id for x in g2_400}

    pool = gsm8k._load_pool()
    remaining_indices = [i for i in range(len(pool)) if f"gsm8k-test-{i}" not in used_ids]
    if len(remaining_indices) < 350:
        raise ValueError(f"Remaining disjoint GSM8K pool {len(remaining_indices)} < 350")
    drawn = random.Random(P9_SPLIT_SEED).sample(remaining_indices, 350)

    if split == "p9_dose50":
        sel = drawn[:50]
    elif split == "p9_conf300":
        sel = drawn[50:350]
    else:
        raise ValueError(f"Unknown split for P9 runner: {split!r}")

    if n_items is not None:
        if n_items > len(sel):
            raise ValueError(f"Requested {n_items} items exceeds {split} size ({len(sel)})")
        sel = sel[:n_items]
    return [_build_eval_item("gsm8k", pool, idx) for idx in sel]


@app.command()
def main(
    model_name: str = typer.Option("qwen3-8b", help="Model registry key"),
    benchmark: str = typer.Option("gsm8k", help="gsm8k"),
    split: str = typer.Option("p9_dose50", help="gate1, p9_dose50, or p9_conf300"),
    arms: str = typer.Option("paradox_p9_5", help="paradox_p9_5, headroom_2, paradox_pilot, or comma list"),
    n_items: int | None = typer.Option(None, help="Override item count"),
    n_seeds: int = typer.Option(3, help="Schedule seeds per item"),
    prefix_len: int = typer.Option(80, help="Bounded prefix window length"),
    max_new_tokens: int = typer.Option(768, help="Horizon T_max"),
    n_bursts: int = typer.Option(6, help="Constant bursts per schedule"),
    burst_len: int = typer.Option(3, help="Consecutive steps per burst"),
    head_fraction: float = typer.Option(0.50, help="Head fraction per burst step"),
    lookahead_steps: int = typer.Option(2, help="Deterministic look-ahead steps for Direction 2"),
    seed: int = typer.Option(2026, help="Schedule master seed"),
    resume_dir: Path | None = typer.Option(None, help="Resume existing run dir"),
    tag: str = typer.Option("p26-p9", help="Run slug"),
) -> None:
    if benchmark != "gsm8k":
        raise typer.BadParameter(f"p26.P9 runner supports benchmark='gsm8k', got {benchmark!r}")
    if arms == "paradox_p9_5":
        arm_list = PARADOX_P9_5_ARMS
    elif arms == "headroom_2":
        arm_list = HEADROOM_2_ARMS
    elif arms == "paradox_pilot":
        arm_list = PARADOX_ARMS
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

    eval_items = load_p9_disjoint_items(split, n_items=n_items)

    run_cfg = {
        "experiment": "p26_p9",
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
        "lookahead_steps": lookahead_steps,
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
        ):
            if prev_cfg.get(k) != run_cfg.get(k):
                raise ValueError(
                    f"--resume-dir mismatch on {k!r}: prev={prev_cfg.get(k)!r} vs curr={run_cfg.get(k)!r}"
                )
        allowed_items = {it.question_id for it in eval_items}
        allowed_arms = set(arm_list)
        for line in res_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (rec["item_id"], rec["arm"], int(rec["seed_idx"]))
            if key[0] not in allowed_items or key[1] not in allowed_arms:
                raise ValueError(f"Out-of-scope record key {key}")
            valid_seeds = {0} if key[1] == "clean" else set(range(n_seeds))
            if key[2] not in valid_seeds:
                raise ValueError(f"Invalid seed_idx in {key}")
            if key in completed_keys:
                raise ValueError(f"Duplicate record key {key}")
            existing_records.append(rec)
            completed_keys.add(key)

    records: list[dict[str, Any]] = list(existing_records)
    with RunManager(experiment="p26_paradox_pilot", config=run_cfg, slug=tag) as run:
        _safe_echo(run, f"run started: {run.run_dir}")
        results_path = run.run_dir / "results.jsonl"
        with open(results_path, "w", encoding="utf-8") as out_f:
            for rec in existing_records:
                out_f.write(json.dumps(rec) + "\n")
            out_f.flush()

            for item_idx, item in enumerate(eval_items):
                rendered = _render_texts(
                    tokenizer, [item.prompt], system_prompt=None, enable_thinking=False
                )[0]
                enc = tokenizer(rendered, return_tensors="pt").to(next(model.parameters()).device)

                for arm in arm_list:
                    seeds_to_run = [0] if arm == "clean" else list(range(n_seeds))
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
                        )
                        empty_sched = PrefixMaskSchedule("clean", 0, prefix_len, {})

                        if arm == "clean":
                            res = _run_greedy_arm(
                                loaded, rendered, empty_sched, "clean",
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                eos_ids=eos_ids, enforce_floor=True,
                            )
                            extra = {"n_divergences": 0, "n_chose_hold": 0, "divergence_positions": []}
                        elif arm in ARM_TO_STAGE1_MODE:
                            res = _run_greedy_arm(
                                loaded, rendered, scheds["burst"], ARM_TO_STAGE1_MODE[arm],
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                eos_ids=eos_ids, enforce_floor=True,
                            )
                            extra = {"n_divergences": 0, "n_chose_hold": 0, "divergence_positions": []}
                        elif arm == "token_agreement_fork":
                            fk = token_agreement_fork_decode(
                                model, tokenizer, enc["input_ids"], scheds["burst"],
                                prefix_len=prefix_len, max_new_tokens=max_new_tokens,
                                eos_token_ids=eos_ids, lookahead_steps=lookahead_steps,
                            )
                            res = {
                                "text": fk.text,
                                "committed_tokens": fk.committed_tokens,
                                "n_forward_passes": fk.n_forward_passes,
                                "truncated": fk.truncated,
                                "eos_suppressed_steps": fk.eos_suppressed_steps,
                                "scheduled_budget": fk.scheduled_budget,
                                "committed_budget": fk.committed_budget,
                                "executed_budget": fk.executed_budget,
                            }
                            extra = {
                                "n_divergences": fk.n_divergences,
                                "n_chose_hold": fk.n_chose_hold,
                                "divergence_positions": fk.divergence_positions,
                            }
                        else:
                            raise ValueError(f"Unknown arm: {arm!r}")

                        correct, raw_ok, has_ans = _score_item(benchmark, res["text"], item)
                        rec = {
                            "item_id": item.question_id,
                            "arm": arm,
                            "seed_idx": s_idx,
                            "correct": correct,
                            "raw_correct": raw_ok,
                            "has_final_answer": has_ans,
                            "truncated": bool(res["truncated"]),
                            "degenerate": _is_degenerate(res["text"]),
                            "committed_tokens": int(res["committed_tokens"]),
                            "n_forward_passes": int(res["n_forward_passes"]),
                            "scheduled_budget": int(res["scheduled_budget"]),
                            "committed_budget": int(res["committed_budget"]),
                            "executed_budget": int(res["executed_budget"]),
                            **extra,
                            "text": res["text"],
                        }
                        records.append(rec)
                        out_f.write(json.dumps(rec) + "\n")
                out_f.flush()

        summary: dict[str, Any] = {"model_name": model_name, "benchmark": benchmark, "split": split, "arms": {}}
        for arm in arm_list:
            sub = [r for r in records if r["arm"] == arm]
            n = max(1, len(sub))
            summary["arms"][arm] = {
                "n": len(sub),
                "accuracy_primary": sum(r["correct"] for r in sub) / n,
                "accuracy_raw": sum(r["raw_correct"] for r in sub) / n,
                "answer_format_rate": sum(r["has_final_answer"] for r in sub) / n,
                "truncation_rate": sum(r["truncated"] for r in sub) / n,
                "mean_forward_passes": sum(r["n_forward_passes"] for r in sub) / n,
                "mean_divergences": sum(r["n_divergences"] for r in sub) / n,
                "mean_chose_hold": sum(r["n_chose_hold"] for r in sub) / n,
                "budget_mismatch_count": sum(1 for r in sub if r["committed_budget"] != r["scheduled_budget"]),
            }
        run.write_json("summary.json", summary)
        _safe_echo(run, f"Completed {len(records)} evaluations")


if __name__ == "__main__":
    app()
