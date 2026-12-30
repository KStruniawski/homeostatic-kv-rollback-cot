#!/usr/bin/env python
"""B1 Kill-Pilot for Paper 26: Temporal Head Continuity & Clean Length Distribution.

Measures on clean GSM8K derivations (greedy decoding, batch_size=1):
1. Per-head relative temporal difference r_j = ||z_t - z_{t-j}||_2 / ||z_t||_2
   for j in {1, 2, 3} across vulnerable layers l in [L/2, L).
   Pre-registered stop rule (REVIEW.md B1): if median r_1 >= 1.0, Stage 1B
   (Temporal Hold) is dropped.
2. Clean generation-length distribution (min, p10, median, p90, max, share <= 80 tokens).
3. Empirical attention-output norm ratio ||u_hat||_2 / ||u||_2 under random
   m = round(head_fraction * H) head masking with gain (H / (H - m))^p for p in {0, 0.5, 1}.

Usage (RTX 4090 / Mac smoke):
    python runners/run_p26_b1_temporal_pilot.py --model-name tiny-test-model --n-items 5
    python runners/run_p26_b1_temporal_pilot.py --model-name qwen3-8b --n-items 50
    python runners/run_p26_b1_temporal_pilot.py --model-name llama-3.1-8b --n-items 50
"""

from __future__ import annotations

import random
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import typer

from llmchem.battery import gsm8k
from llmchem.interventions.head_gain import head_dim_of
from llmchem.interventions.residual_noise import _get_decoder_layers
from llmchem.models.hf import generate, load_model, model_load_kwargs
from llmchem.models.registry import load_model_config
from llmchem.utils import RunManager, set_seed

app = typer.Typer(add_completion=False)


class TemporalCaptureTracker:
    """Collects per-step r_j and norm ratios during a single item's clean decode."""

    def __init__(
        self,
        n_layers: int,
        n_heads: int,
        head_dim: int,
        head_fraction: float = 0.40,
        seed: int = 42,
    ):
        self.start_layer = n_layers // 2
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.m_mask = max(1, min(n_heads - 1, int(round(head_fraction * n_heads))))
        self.rng = random.Random(seed)
        self.history: dict[int, deque[torch.Tensor]] = {
            l: deque(maxlen=4) for l in range(self.start_layer, n_layers)
        }
        self.r_values: dict[int, list[float]] = {1: [], 2: [], 3: []}
        self.norm_ratios: dict[float, list[float]] = {0.0: [], 0.5: [], 1.0: []}
        self.decode_steps = 0

    def reset_item(self, seed: int) -> None:
        self.rng = random.Random(seed)
        for q in self.history.values():
            q.clear()
        self.decode_steps = 0

    def record_step(self, layer_idx: int, x: torch.Tensor, o_proj_weight: torch.Tensor) -> None:
        # x shape: (1, seq_len, H * head_dim)
        if x.shape[0] != 1:
            raise ValueError(f"B1 pilot requires batch_size=1, got {x.shape[0]}")

        if x.shape[1] > 1:
            # Prefill pass: seed history with last prompt token's head states
            last_vec = x[0, -1, :].detach().float().view(self.n_heads, self.head_dim).cpu()
            self.history[layer_idx].clear()
            self.history[layer_idx].append(last_vec)
            return

        # Decode pass (seq_len == 1)
        if layer_idx == self.start_layer:
            self.decode_steps += 1

        z_curr = x[0, 0, :].detach().float().view(self.n_heads, self.head_dim).cpu()
        hist = self.history[layer_idx]

        # Compute r_j = ||z_t - z_{t-j}||_2 / ||z_t||_2 for j in {1, 2, 3}
        z_norms = torch.linalg.norm(z_curr, dim=-1)  # (H,)
        valid = z_norms > 1e-8
        for j in (1, 2, 3):
            if len(hist) >= j:
                z_prev = hist[-j]
                diff_norms = torch.linalg.norm(z_curr - z_prev, dim=-1)
                ratios = (diff_norms[valid] / z_norms[valid]).tolist()
                self.r_values[j].extend(ratios)

        # Compute ||u_hat|| / ||u|| for random m_mask heads under p in {0, 0.5, 1}
        with torch.no_grad():
            w = o_proj_weight.detach().float()  # (hidden_dim, H * head_dim)
            x_flat = z_curr.reshape(-1).to(w.device)
            u_full = torch.matmul(w, x_flat)
            u_norm = float(torch.linalg.norm(u_full).item())
            if u_norm > 1e-8:
                masked_idx = self.rng.sample(range(self.n_heads), self.m_mask)
                keep_mask = torch.ones(self.n_heads, dtype=torch.bool, device=w.device)
                keep_mask[masked_idx] = False
                x_masked = z_curr.to(w.device).clone()
                x_masked[~keep_mask] = 0.0
                u_masked = torch.matmul(w, x_masked.reshape(-1))
                base_ratio = float(torch.linalg.norm(u_masked).item()) / u_norm
                scale_base = self.n_heads / (self.n_heads - self.m_mask)
                for p in (0.0, 0.5, 1.0):
                    self.norm_ratios[p].append(base_ratio * (scale_base**p))

        hist.append(z_curr)


@contextmanager
def capture_temporal_continuity(
    model: Any,
    head_fraction: float = 0.40,
    seed: int = 42,
):
    """Attach pre-hooks on o_proj for layers [L/2, L) to measure B1 continuity."""
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    n_heads = int(model.config.num_attention_heads)
    hd = head_dim_of(model)

    tracker = TemporalCaptureTracker(
        n_layers=n_layers,
        n_heads=n_heads,
        head_dim=hd,
        head_fraction=head_fraction,
        seed=seed,
    )
    handles = []

    def make_hook(layer_idx: int):
        def hook(module, args):
            tracker.record_step(layer_idx, args[0], module.weight)
            return None

        return hook

    try:
        for idx in range(n_layers // 2, n_layers):
            handles.append(layers[idx].self_attn.o_proj.register_forward_pre_hook(make_hook(idx)))
        yield tracker
    finally:
        for h in handles:
            h.remove()


def _summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "frac_lt_1": float(np.mean(arr < 1.0)),
    }


def run_b1_pilot(
    model_name: str = "tiny-test-model",
    n_items: int = 50,
    max_new_tokens: int = 256,
    head_fraction: float = 0.40,
    seed: int = 42,
    loaded_model: Any | None = None,
) -> dict[str, Any]:
    """Run B1 temporal continuity measurement and return summary dict + item records."""
    set_seed(seed)
    if loaded_model is None:
        cfg = load_model_config(model_name)
        loaded = load_model(cfg["hf_id"], **model_load_kwargs(cfg))
    else:
        loaded = loaded_model

    items = gsm8k.generate_items(n=n_items, seed=seed)
    item_records: list[dict[str, Any]] = []

    with capture_temporal_continuity(loaded.model, head_fraction=head_fraction, seed=seed) as tracker:
        for idx, item in enumerate(items):
            tracker.reset_item(seed + idx * 1000)
            completions = generate(
                loaded,
                [item.prompt],
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                batch_size=1,
                enable_thinking=False,
                n_samples=1,
            )
            text = completions[0][0]
            correct = gsm8k.score(text, item) > 0.0
            has_ans = gsm8k.has_final_answer(text)
            item_records.append(
                {
                    "item_id": item.question_id,
                    "n_decode_steps": tracker.decode_steps,
                    "le_80_tokens": tracker.decode_steps <= 80,
                    "has_final_answer": has_ans,
                    "correct": correct,
                }
            )

    lengths = np.asarray([r["n_decode_steps"] for r in item_records], dtype=np.float64)
    r_summary = {f"r_{j}": _summarize(tracker.r_values[j]) for j in (1, 2, 3)}
    norm_summary = {f"p_{p}": _summarize(tracker.norm_ratios[p]) for p in (0.0, 0.5, 1.0)}

    median_r1 = r_summary["r_1"].get("median", float("nan"))
    verdict = "KEEP_STAGE_1B" if median_r1 < 1.0 else "DROP_STAGE_1B"

    summary = {
        "model_name": model_name,
        "n_items": len(item_records),
        "max_new_tokens": max_new_tokens,
        "head_fraction": head_fraction,
        "verdict": verdict,
        "stop_rule": "DROP_STAGE_1B if median(r_1) >= 1.0",
        "clean_accuracy": float(np.mean([r["correct"] for r in item_records])),
        "answer_format_rate": float(np.mean([r["has_final_answer"] for r in item_records])),
        "length_distribution": {
            "min": int(np.min(lengths)),
            "p10": float(np.percentile(lengths, 10)),
            "median": float(np.median(lengths)),
            "p90": float(np.percentile(lengths, 90)),
            "max": int(np.max(lengths)),
            "count_le_80": int(np.sum(lengths <= 80)),
            "share_le_80": float(np.mean(lengths <= 80)),
        },
        "temporal_continuity": r_summary,
        "norm_ratios": norm_summary,
        "item_records": item_records,
    }
    return summary


@app.command()
def main(
    model_name: str = typer.Option("tiny-test-model", help="Model registry key"),
    n_items: int = typer.Option(50, help="Number of GSM8K items"),
    max_new_tokens: int = typer.Option(256, help="Max new tokens per item"),
    head_fraction: float = typer.Option(0.40, help="Masked head fraction for norm ratio check"),
    seed: int = typer.Option(42, help="Random seed"),
    tag: str = typer.Option("b1-pilot", help="Run tag"),
) -> None:
    cfg = {
        "experiment": "p26_b1_temporal_pilot",
        "model_name": model_name,
        "n_items": n_items,
        "max_new_tokens": max_new_tokens,
        "head_fraction": head_fraction,
        "seed": seed,
    }
    with RunManager(experiment="p26_b1_temporal_pilot", config=cfg, slug=tag) as run:
        summary = run_b1_pilot(
            model_name=model_name,
            n_items=n_items,
            max_new_tokens=max_new_tokens,
            head_fraction=head_fraction,
            seed=seed,
        )
        item_records = summary.pop("item_records")
        run.write_jsonl("results.jsonl", item_records)
        run.write_json("summary.json", summary)

        typer.echo(f"\n=== B1 Kill-Pilot ({model_name}, N={n_items}) ===")
        typer.echo(f"Verdict: {summary['verdict']} ({summary['stop_rule']})")
        for j in (1, 2, 3):
            s = summary["temporal_continuity"][f"r_{j}"]
            typer.echo(
                f"  r_{j}: median={s.get('median', float('nan')):.4f}, "
                f"mean={s.get('mean', float('nan')):.4f}, "
                f"frac(<1)={s.get('frac_lt_1', float('nan')):.3f}"
            )
        ld = summary["length_distribution"]
        typer.echo(
            f"  Length: min={ld['min']}, p10={ld['p10']:.1f}, median={ld['median']:.1f}, "
            f"p90={ld['p90']:.1f}, max={ld['max']}, <=80: {ld['count_le_80']}/{n_items} ({100*ld['share_le_80']:.1f}%)"
        )
        for p in (0.0, 0.5, 1.0):
            ns = summary["norm_ratios"][f"p_{p}"]
            typer.echo(
                f"  ||u_hat||/||u|| (p={p}): median={ns.get('median', float('nan')):.4f}, "
                f"mean={ns.get('mean', float('nan')):.4f}"
            )


if __name__ == "__main__":
    app()
