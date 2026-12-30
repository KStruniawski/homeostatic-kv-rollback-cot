"""homeostatic_kv_rollback.py -- HACR Stage 1 & Stage 2 (EG-KVR) Engine.

Part of Paper 26 (Protocol p26.P3 / p26.P4).
Implements:
1. Constant-dose bounded-prefix mask schedule generators (t in [0, L_prefix - 1])
   for burst, stratified iid_matched, static_pruning (random & ranked), and
   attn_sublayer_drop, with exact integer budget matching (Delta B_committed == 0).
2. Pure-function fault injection & three-ledger budget accounting:
   - scheduled: head-tokens in the schedule
   - committed: fault events in committed decode passes (assert == scheduled)
   - executed: all fault events including discarded rollback passes (overhead)
3. Stage 1 compensation operators (vectorized):
   - uncompensated (zeroing)
   - inverted_dropout: (H / (H - m))^1.0 (Srivastava et al., 2014)
   - gain_family: (H / (H - m))^p (p=0.5 variance-preserving, m=H safe)
   - temporal_hold: zero-order hold z_{last_unmasked} (beta=1.0, prefill-seeded)
   - mean_fill: calibration-set mean head output (mean ablation baseline)
   - ranger_clip: layer-wise [q_low, q_high] activation range restriction
4. Unified Stage 2 Reactive Rollback Loop (`rollback_decode`):
   Covers `temp_resampling`, `hold_resample_w1`, `kvr_only`, and `hacr_full`
   with position-indexed `hold_state` snapshots, DynamicCache/tuple KV-cache
   truncation, post-token entropy branch scoring, and single-commit winner accounting.
"""

from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from llmchem.interventions.head_gain import head_dim_of
from llmchem.interventions.residual_noise import _get_decoder_layers

VALID_STAGE1_MODES = frozenset(
    {
        "clean",
        "uncompensated",
        "inverted_dropout",
        "gain_p05",
        "gain_family",
        "temporal_hold",
        "ema_hold",
        "coincidence_ema_hold",
        "mean_fill",
        "ranger_clip",
    }
)


@dataclass
class PrefixMaskSchedule:
    """Bounded-prefix fault schedule indexed by 0-based decode pass position."""

    arm: str
    total_budget: int
    prefix_len: int
    step_masks: dict[int, list[tuple[int, int]]]

    def heads_at(self, abs_decode_pos: int, layer_idx: int) -> list[int]:
        if abs_decode_pos < 0 or abs_decode_pos >= self.prefix_len:
            return []
        events = self.step_masks.get(abs_decode_pos)
        if not events:
            return []
        return [h for (l, h) in events if l == layer_idx]


@dataclass
class BudgetLedger:
    """Three-ledger budget tracker (scheduled, committed, executed)."""

    scheduled: int
    executed_events: list[tuple[int, int, int]] = field(default_factory=list)
    _committed_by_pos: dict[int, int] = field(default_factory=dict)
    _observed_in_pass: dict[int, int] = field(default_factory=dict)
    decode_passes: int = 0

    def record_pass_start(self) -> None:
        self.decode_passes += 1

    def reset_observed_for_pos(self, abs_decode_pos: int) -> None:
        self._observed_in_pass[abs_decode_pos] = 0

    def observed_for_pos(self, abs_decode_pos: int) -> int:
        return self._observed_in_pass.get(abs_decode_pos, 0)

    def record_injector_events(
        self,
        abs_decode_pos: int,
        layer_idx: int,
        masked_heads: list[int],
        *,
        commit: bool = True,
    ) -> None:
        """Record fault events in the injector BEFORE compensation."""
        n = len(masked_heads)
        if n == 0:
            return
        for h in masked_heads:
            self.executed_events.append((abs_decode_pos, layer_idx, h))
        self._observed_in_pass[abs_decode_pos] = (
            self._observed_in_pass.get(abs_decode_pos, 0) + n
        )
        if commit:
            self._committed_by_pos[abs_decode_pos] = (
                self._committed_by_pos.get(abs_decode_pos, 0) + n
            )

    def commit_position_count(self, abs_decode_pos: int, count: int) -> None:
        """Explicitly commit fault count for a winning candidate position (I3)."""
        if count > 0:
            self._committed_by_pos[abs_decode_pos] = count

    def clear_committed_from(self, pos_inclusive: int) -> None:
        """Drop committed counts at or after pos_inclusive upon KV-cache rollback."""
        for p in [k for k in self._committed_by_pos if k >= pos_inclusive]:
            del self._committed_by_pos[p]

    @property
    def executed(self) -> int:
        return len(self.executed_events)

    @property
    def committed(self) -> int:
        return sum(self._committed_by_pos.values())

    def assert_budget_invariant(self) -> None:
        if self.committed != self.scheduled:
            raise AssertionError(
                f"Realized committed budget mismatch: committed={self.committed} != scheduled={self.scheduled}"
            )


def _sample_spaced_burst_starts(
    rng: random.Random,
    prefix_len: int,
    n_bursts: int,
    burst_len: int,
    min_gap: int,
) -> list[int]:
    """Sample exactly n_bursts non-overlapping burst start steps in [0, prefix_len - burst_len]."""
    stride = burst_len + min_gap
    slack = prefix_len - n_bursts * burst_len - (n_bursts - 1) * min_gap
    if slack < 0:
        raise ValueError(
            f"Prefix length {prefix_len} too small for n_bursts={n_bursts}, "
            f"burst_len={burst_len}, min_gap={min_gap}"
        )
    cuts = sorted(rng.sample(range(slack + n_bursts), n_bursts))
    return [(c - idx) + idx * stride for idx, c in enumerate(cuts)]


def build_prefix_schedules(
    n_layers: int,
    n_heads: int,
    *,
    prefix_len: int = 80,
    n_bursts: int = 4,
    burst_len: int = 3,
    min_gap: int = 4,
    head_fraction: float = 0.40,
    seed: int = 42,
    n_strata: int = 5,
    ranked_heads: list[tuple[int, int]] | None = None,
) -> dict[str, PrefixMaskSchedule]:
    """Build constant-dose matched-budget schedules across all prefix perturbation arms.

    Raises ValueError if static_pruning_ranked is requested without ranked_heads?
    Note: `ranked_heads` is required when building `static_pruning_ranked`; if omitted,
    `static_pruning_ranked` is omitted from the returned dict (never silently falls back).
    """
    rng = random.Random(seed)
    vulnerable_layers = list(range(n_layers // 2, n_layers))
    all_vuln_heads = [(l, h) for l in vulnerable_layers for h in range(n_heads)]
    n_vuln = len(all_vuln_heads)
    heads_per_step = max(1, min(n_vuln, int(round(head_fraction * n_vuln))))
    exact_budget = n_bursts * burst_len * heads_per_step

    # 1. Burst schedule (constant n_bursts)
    burst_masks: dict[int, list[tuple[int, int]]] = defaultdict(list)
    starts = _sample_spaced_burst_starts(rng, prefix_len, n_bursts, burst_len, min_gap)
    for st in starts:
        chosen = sorted(rng.sample(all_vuln_heads, heads_per_step))
        for b in range(burst_len):
            burst_masks[st + b] = list(chosen)

    # 2. Stratified i.i.d. matched schedule
    iid_masks: dict[int, list[tuple[int, int]]] = defaultdict(list)
    stratum_size = max(1, prefix_len // n_strata)
    for s_idx in range(n_strata):
        s_start = s_idx * stratum_size
        s_end = prefix_len if s_idx == n_strata - 1 else min(prefix_len, (s_idx + 1) * stratum_size)
        stratum_budget = sum(len(burst_masks.get(t, ())) for t in range(s_start, s_end))
        if stratum_budget == 0:
            continue
        candidates = [(t, l, h) for t in range(s_start, s_end) for (l, h) in all_vuln_heads]
        if len(candidates) < stratum_budget:
            raise ValueError(
                f"Stratum [{s_start}, {s_end}) capacity {len(candidates)} < budget {stratum_budget}"
            )
        for t, l, h in rng.sample(candidates, stratum_budget):
            iid_masks[t].append((l, h))

    # 3. Static pruning (random & ranked) via floor + remainder over prefix_len
    base_k = exact_budget // prefix_len
    rem_k = exact_budget % prefix_len
    if base_k + (1 if rem_k > 0 else 0) > n_vuln:
        raise ValueError(f"Budget {exact_budget} exceeds static capacity {prefix_len * n_vuln}")

    rand_order = list(all_vuln_heads)
    rng.shuffle(rand_order)
    static_rand_masks: dict[int, list[tuple[int, int]]] = {}
    for t in range(prefix_len):
        k_t = base_k + (1 if t < rem_k else 0)
        if k_t > 0:
            static_rand_masks[t] = sorted(rand_order[:k_t])

    # 4. Inference-time attention-sublayer drop
    n_full_layers = exact_budget // n_heads
    rem_heads = exact_budget % n_heads
    layer_slots = [(t, l) for t in range(prefix_len) for l in vulnerable_layers]
    needed_slots = n_full_layers + (1 if rem_heads > 0 else 0)
    if needed_slots > len(layer_slots):
        raise ValueError(f"Budget {exact_budget} exceeds sublayer capacity")
    chosen_slots = rng.sample(layer_slots, needed_slots)
    sublayer_masks: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for t, l in chosen_slots[:n_full_layers]:
        sublayer_masks[t].extend((l, h) for h in range(n_heads))
    if rem_heads > 0:
        t_rem, l_rem = chosen_slots[-1]
        for h in rng.sample(range(n_heads), rem_heads):
            sublayer_masks[t_rem].append((l_rem, h))

    schedules = {
        "burst": PrefixMaskSchedule("burst", exact_budget, prefix_len, dict(burst_masks)),
        "iid_matched": PrefixMaskSchedule("iid_matched", exact_budget, prefix_len, dict(iid_masks)),
        "static_pruning_random": PrefixMaskSchedule(
            "static_pruning_random", exact_budget, prefix_len, static_rand_masks
        ),
        "attn_sublayer_drop": PrefixMaskSchedule(
            "attn_sublayer_drop", exact_budget, prefix_len, dict(sublayer_masks)
        ),
    }

    if ranked_heads is not None:
        if len(ranked_heads) < base_k + (1 if rem_k > 0 else 0):
            raise ValueError("ranked_heads too short for static_pruning_ranked budget")
        static_ranked_masks: dict[int, list[tuple[int, int]]] = {}
        for t in range(prefix_len):
            k_t = base_k + (1 if t < rem_k else 0)
            if k_t > 0:
                static_ranked_masks[t] = sorted(ranked_heads[:k_t])
        schedules["static_pruning_ranked"] = PrefixMaskSchedule(
            "static_pruning_ranked", exact_budget, prefix_len, static_ranked_masks
        )

    for name, sched in schedules.items():
        actual = sum(len(v) for v in sched.step_masks.values())
        if actual != exact_budget:
            raise AssertionError(f"{name} schedule sum {actual} != {exact_budget}")
        for t, events in sched.step_masks.items():
            if len(events) != len(set(events)):
                raise AssertionError(f"Duplicate (layer, head) at step {t} in {name}")

    return schedules


def build_static_ranked_schedule(
    ranked_heads: list[tuple[int, int]] | None,
    *,
    prefix_len: int = 80,
    total_budget: int,
) -> PrefixMaskSchedule:
    """Explicit builder for static_pruning_ranked; raises ValueError if ranked_heads is None (I5)."""
    if ranked_heads is None:
        raise ValueError("static_pruning_ranked requires non-None ranked_heads (no silent fallback)")
    base_k = total_budget // prefix_len
    rem_k = total_budget % prefix_len
    if len(ranked_heads) < base_k + (1 if rem_k > 0 else 0):
        raise ValueError("ranked_heads too short for requested total_budget")
    masks: dict[int, list[tuple[int, int]]] = {}
    for t in range(prefix_len):
        k_t = base_k + (1 if t < rem_k else 0)
        if k_t > 0:
            masks[t] = sorted(ranked_heads[:k_t])
    return PrefixMaskSchedule("static_pruning_ranked", total_budget, prefix_len, masks)


def apply_head_fault_and_compensation(
    x: torch.Tensor,
    *,
    layer_idx: int,
    abs_decode_pos: int,
    schedule: PrefixMaskSchedule,
    mode: str,
    n_heads: int,
    head_dim: int,
    ledger: BudgetLedger,
    hold_state: dict[int, torch.Tensor] | None = None,
    mean_state: dict[int, torch.Tensor] | None = None,
    clip_bounds: dict[int, tuple[float, float]] | None = None,
    gain_exponent: float = 0.5,
    commit: bool = True,
) -> torch.Tensor:
    """Pure-function vectorized fault injector and Stage 1 compensator on o_proj input."""
    if mode not in VALID_STAGE1_MODES:
        raise ValueError(f"Unknown Stage 1 mode: {mode!r}")
    if x.shape[0] != 1:
        raise ValueError(f"Paper 26 injector requires batch_size=1, got {x.shape[0]}")

    # Prefill pass (seq_len > 1): never masked; seed Temporal Hold from last prompt token
    if x.shape[1] > 1:
        if hold_state is not None:
            hold_state[layer_idx] = x[0, -1, :].detach().clone().view(n_heads, head_dim)
        return x

    if mode == "clean":
        return x

    # Decode pass (seq_len == 1)
    masked_heads = schedule.heads_at(abs_decode_pos, layer_idx)
    if masked_heads:
        ledger.record_injector_events(abs_decode_pos, layer_idx, masked_heads, commit=commit)

    z_view = x[0, 0, :].view(n_heads, head_dim)

    # Build boolean mask over heads (I6: vectorized, no per-head Python copy loop)
    if masked_heads:
        mask_bool = torch.zeros(n_heads, dtype=torch.bool, device=z_view.device)
        mask_bool[masked_heads] = True
    else:
        mask_bool = None

    # Update Temporal Hold / EMA buffer ONLY for unmasked heads (I5: fail if prefill not seen)
    if hold_state is not None:
        if layer_idx not in hold_state:
            if mode in ("temporal_hold", "ema_hold", "coincidence_ema_hold"):
                raise RuntimeError(
                    f"{mode} requires prefill-seeded hold_state for layer {layer_idx} (I5)"
                )
            hold_state[layer_idx] = z_view.detach().clone()
        else:
            prev = hold_state[layer_idx]
            if mode in ("ema_hold", "coincidence_ema_hold"):
                ema_decay = 0.85
                if mask_bool is None:
                    prev.mul_(ema_decay).add_(
                        z_view.detach().to(device=prev.device, dtype=prev.dtype), alpha=1.0 - ema_decay
                    )
                else:
                    active = ~mask_bool
                    prev[active] = prev[active].mul(ema_decay).add(
                        z_view[active].detach().to(device=prev.device, dtype=prev.dtype),
                        alpha=1.0 - ema_decay,
                    )
            else:
                if mask_bool is None:
                    prev.copy_(z_view.detach())
                else:
                    active = ~mask_bool
                    prev[active] = z_view[active].detach().to(device=prev.device, dtype=prev.dtype)

    if mask_bool is None:
        if mode == "ranger_clip" and clip_bounds is not None and layer_idx in clip_bounds:
            lo, hi = clip_bounds[layer_idx]
            return torch.clamp(x, min=lo, max=hi)
        return x

    z_mod = z_view.clone()
    m = len(masked_heads)

    if mode == "uncompensated":
        z_mod[mask_bool] = 0.0
    elif mode in ("inverted_dropout", "gain_p05", "gain_family"):
        p = 1.0 if mode == "inverted_dropout" else (0.5 if mode == "gain_p05" else gain_exponent)
        z_mod[mask_bool] = 0.0
        if m < n_heads:
            gamma = (n_heads / (n_heads - m)) ** p
            z_mod[~mask_bool] *= gamma
    elif mode == "temporal_hold":
        if hold_state is None or layer_idx not in hold_state:
            raise RuntimeError("temporal_hold requires prefill-seeded hold_state (I5)")
        held = hold_state[layer_idx].to(device=z_mod.device, dtype=z_mod.dtype)
        z_mod[mask_bool] = held[mask_bool]
    elif mode in ("ema_hold", "coincidence_ema_hold"):
        if hold_state is None or layer_idx not in hold_state:
            raise RuntimeError(f"{mode} requires prefill-seeded hold_state (I5)")
        held = hold_state[layer_idx].to(device=z_mod.device, dtype=z_mod.dtype)
        if mode == "ema_hold":
            alpha = 1.0
        elif m < n_heads:
            cos_surv = float(
                F.cosine_similarity(
                    z_view[~mask_bool].reshape(1, -1).float(),
                    held[~mask_bool].reshape(1, -1).float(),
                ).item()
            )
            alpha = max(0.0, min(1.0, cos_surv))
        else:
            alpha = 0.0
        z_mod[mask_bool] = alpha * held[mask_bool]
    elif mode == "mean_fill":
        if mean_state is None or layer_idx not in mean_state:
            raise RuntimeError(f"mean_fill requires mean_state for layer {layer_idx}")
        mean_vec = mean_state[layer_idx].to(device=z_mod.device, dtype=z_mod.dtype)
        z_mod[mask_bool] = mean_vec[mask_bool]
    elif mode == "ranger_clip":
        z_mod[mask_bool] = 0.0
        if clip_bounds is not None and layer_idx in clip_bounds:
            lo, hi = clip_bounds[layer_idx]
            z_mod = torch.clamp(z_mod, min=lo, max=hi)

    return z_mod.view_as(x)


class Stage1Session:
    """Runtime session for Stage 1 & Stage 2 hooks with position-indexed hold snapshots."""

    def __init__(self, schedule: PrefixMaskSchedule, mode: str):
        self.schedule = schedule
        self.mode = mode
        self.ledger = BudgetLedger(scheduled=schedule.total_budget)
        self.hold_state: dict[int, torch.Tensor] = {}
        self.hold_snapshots: dict[int, dict[int, torch.Tensor]] = {}
        self.abs_decode_pos: int = 0
        self.auto_advance: bool = True
        self.commit_next: bool = True

    def set_decode_pos(self, pos: int, *, commit: bool = True, mode: str | None = None) -> None:
        self.abs_decode_pos = pos
        self.commit_next = commit
        self.auto_advance = False
        if mode is not None:
            self.mode = mode

    def snapshot_hold(self, pos_key: int) -> None:
        """Save deep copy of current hold_state keyed by pos_key (-1 for prefill)."""
        self.hold_snapshots[pos_key] = {
            l: t.detach().clone() for l, t in self.hold_state.items()
        }

    def restore_hold(self, pos_key: int) -> None:
        """Restore hold_state from snapshot at pos_key (I2)."""
        if pos_key not in self.hold_snapshots:
            raise KeyError(f"Missing hold snapshot for pos_key={pos_key}")
        self.hold_state = {
            l: t.detach().clone() for l, t in self.hold_snapshots[pos_key].items()
        }


@contextmanager
def homeostatic_stage1_context(
    model: Any,
    schedule: PrefixMaskSchedule,
    mode: str,
    *,
    mean_state: dict[int, torch.Tensor] | None = None,
    clip_bounds: dict[int, tuple[float, float]] | None = None,
    gain_exponent: float = 0.5,
    snapshot_window: int | None = None,
):
    """Attach fault-injection and Stage 1 compensation hooks on layers [0, L)."""
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    n_heads = int(model.config.num_attention_heads)
    hd = head_dim_of(model)

    session = Stage1Session(schedule, mode)
    handles = []

    def make_pre_hook(layer_idx: int):
        def hook(module, args):
            x = args[0]
            if x.shape[1] == 1 and layer_idx == 0:
                session.ledger.record_pass_start()
            x_mod = apply_head_fault_and_compensation(
                x,
                layer_idx=layer_idx,
                abs_decode_pos=session.abs_decode_pos,
                schedule=schedule,
                mode=session.mode,
                n_heads=n_heads,
                head_dim=hd,
                ledger=session.ledger,
                hold_state=session.hold_state,
                mean_state=mean_state,
                clip_bounds=clip_bounds,
                gain_exponent=gain_exponent,
                commit=session.commit_next,
            )
            if x_mod is x:
                return args
            return (x_mod, *args[1:])

        return hook

    def make_post_hook(layer_idx: int):
        def hook(module, args, output):
            if layer_idx != n_layers - 1:
                return output
            x = args[0]
            if x.shape[1] > 1:
                session.snapshot_hold(-1)
            elif session.auto_advance:
                session.snapshot_hold(session.abs_decode_pos)
                if snapshot_window is not None:
                    cutoff = session.abs_decode_pos - (snapshot_window + 2)
                    for old_k in [k for k in session.hold_snapshots if k >= 0 and k < cutoff]:
                        del session.hold_snapshots[old_k]
                session.abs_decode_pos += 1
            return output

        return hook

    try:
        for idx, layer in enumerate(layers):
            o_proj = layer.self_attn.o_proj
            handles.append(o_proj.register_forward_pre_hook(make_pre_hook(idx)))
            handles.append(o_proj.register_forward_hook(make_post_hook(idx)))
        yield session
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# Stage 2 Unified Reactive Rollback Loop (R2, I2, I3, I4)
# ---------------------------------------------------------------------------


def _truncate_past_key_values(past_key_values: Any, keep_len: int) -> Any:
    """Deep-copy and truncate DynamicCache or legacy tuple past_key_values to keep_len."""
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "crop"):
        # Transformers DynamicCache
        cloned = copy.deepcopy(past_key_values)
        cloned.crop(keep_len)
        return cloned
    # Legacy tuple of (k, v) per layer with shape (batch, kv_heads, seq_len, head_dim)
    return tuple((k[:, :, :keep_len, :].clone(), v[:, :, :keep_len, :].clone()) for (k, v) in past_key_values)


def _predictive_entropy(logits_1d: torch.Tensor) -> float:
    probs = F.softmax(logits_1d.float(), dim=-1)
    log_probs = torch.log(probs.clamp_min(1e-12))
    return float(-(probs * log_probs).sum().item())


def _sample_top_p(
    logits_1d: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits_1d).item())
    scaled = logits_1d.float() / temperature
    probs = F.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        remove = cumsum - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        sampled_rel = int(torch.multinomial(sorted_probs, num_samples=1, generator=generator).item())
        return int(sorted_idx[sampled_rel].item())
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def _suppress_eos(logits_1d: torch.Tensor, eos_ids: set[int]) -> tuple[torch.Tensor, bool]:
    """Suppress EOS tokens in logits; return (modified_logits, was_eos_argmax)."""
    argmax_id = int(torch.argmax(logits_1d).item())
    was_eos = argmax_id in eos_ids
    if not eos_ids:
        return logits_1d, False
    mod = logits_1d.clone()
    for eid in eos_ids:
        if 0 <= eid < mod.shape[-1]:
            mod[eid] = -float("inf")
    return mod, was_eos


@dataclass
class RollbackDecodeResult:
    generated_ids: list[int]
    text: str
    committed_tokens: int
    n_forward_passes: int
    n_rollbacks: int
    eos_suppressed_steps: int
    truncated: bool
    scheduled_budget: int
    committed_budget: int
    executed_budget: int
    entropy_trace: list[float]
    rollback_positions: list[int] = field(default_factory=list)


def rollback_decode(
    model: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    schedule: PrefixMaskSchedule,
    *,
    prefix_len: int = 80,
    max_new_tokens: int = 512,
    eos_token_ids: set[int] | None = None,
    w: int = 5,
    n_candidates: int = 3,
    use_stage1_on_rollback: bool = True,
    always_on_stage1: bool = False,
    entropy_threshold: float = 1.5,
    k_consec: int = 2,
    max_rollbacks: int = 3,
    temperature: float = 0.7,
    top_p: float = 0.9,
    rng_seed: int = 42,
    mean_state: dict[int, torch.Tensor] | None = None,
    gate_max_pos: int | None = None,
) -> RollbackDecodeResult:
    """Unified Stage 2 reactive rollback decoding loop (R2, I2, I3, I4).

    Covers `temp_resampling` (w=1, use_stage1=False), `hold_resample_w1` (w=1, use_stage1=True),
    `kvr_only` (w=5, use_stage1=False), and `hacr_full` (w=5, use_stage1=True).
    """
    if max_new_tokens <= prefix_len:
        raise ValueError(
            f"max_new_tokens ({max_new_tokens}) must exceed prefix_len ({prefix_len}) (I1)"
        )
    if input_ids.shape[0] != 1:
        raise ValueError("rollback_decode requires batch_size=1")

    if eos_token_ids is None:
        raw_eos = getattr(model.config, "eos_token_id", None)
        if isinstance(raw_eos, int):
            eos_ids = {raw_eos}
        elif isinstance(raw_eos, (list, tuple, set)):
            eos_ids = {int(x) for x in raw_eos}
        else:
            eos_ids = set()
    else:
        eos_ids = set(eos_token_ids)

    device = input_ids.device
    prompt_len = int(input_ids.shape[1])
    base_mode = "temporal_hold" if always_on_stage1 else "uncompensated"
    rb_mode = "temporal_hold" if use_stage1_on_rollback else "uncompensated"

    with homeostatic_stage1_context(
        model, schedule, base_mode, mean_state=mean_state, snapshot_window=w
    ) as session:
        session.auto_advance = False
        with torch.no_grad():
            # Prefill pass produces token 1 (never masked)
            out = model(input_ids=input_ids, use_cache=True)
            past_kv = out.past_key_values
            logits = out.logits[0, -1, :]
            # Prefill suppresses EOS if prefix_len > 0 (token 1 is inside min_new_tokens)
            logits_eff, was_eos = _suppress_eos(logits, eos_ids)
            eos_suppressed_steps = int(was_eos)
            tok1 = int(torch.argmax(logits_eff).item())

            committed_tokens: list[int] = [tok1]
            entropy_trace: list[float] = [_predictive_entropy(logits)]
            rollback_positions: list[int] = []
            consec_high = 1 if entropy_trace[0] > entropy_threshold else 0
            n_rollbacks = 0
            cooldown_until = -1
            pos = 0
            pending_next: tuple[int, Any, float] | None = None  # (next_tok, next_kv, next_ent)

            while len(committed_tokens) < max_new_tokens:
                if pending_next is not None:
                    # Reuse winner's look-ahead pass (I4: not recomputed twice)
                    next_tok, past_kv, ent = pending_next
                    pending_next = None
                else:
                    session.set_decode_pos(pos, commit=True, mode=base_mode)
                    cur_in = torch.tensor([[committed_tokens[-1]]], dtype=torch.long, device=device)
                    out = model(input_ids=cur_in, past_key_values=past_kv, use_cache=True)
                    session.snapshot_hold(pos)
                    past_kv = out.past_key_values
                    logits = out.logits[0, -1, :]
                    ent = _predictive_entropy(logits)
                    if pos < prefix_len - 1:
                        # Passes 0 .. prefix_len - 2 produce tokens 2 .. prefix_len (EOS suppressed)
                        logits_eff, was_eos = _suppress_eos(logits, eos_ids)
                        eos_suppressed_steps += int(was_eos)
                    else:
                        logits_eff = logits
                    next_tok = int(torch.argmax(logits_eff).item())

                committed_tokens.append(next_tok)
                entropy_trace.append(ent)

                if next_tok in eos_ids and pos >= prefix_len - 1:
                    break

                if ent > entropy_threshold:
                    consec_high += 1
                else:
                    consec_high = 0

                # Check Stage 2 Entropy Gate trigger
                if (
                    consec_high >= k_consec
                    and n_rollbacks < max_rollbacks
                    and pos >= cooldown_until
                    and (gate_max_pos is None or pos < gate_max_pos)
                ):
                    t_back = max(-1, pos - w)
                    start_pos = t_back + 1
                    keep_len = prompt_len + t_back + 1

                    # Truncate committed tokens & ledger to t_back (I3)
                    committed_tokens = committed_tokens[: t_back + 2]
                    entropy_trace = entropy_trace[: t_back + 2]
                    session.ledger.clear_committed_from(start_pos)

                    best_cand = None
                    gen = torch.Generator(device=device).manual_seed(
                        rng_seed + n_rollbacks * 10007
                    )

                    for _c in range(n_candidates):
                        cand_kv = _truncate_past_key_values(past_kv, keep_len)
                        session.restore_hold(t_back)
                        cand_snaps: dict[int, torch.Tensor] = {}
                        cand_toks: list[int] = []
                        cand_ents: list[float] = []
                        cand_obs_counts: dict[int, int] = {}
                        cand_eos_sup = 0

                        # Re-decode [start_pos .. pos] token-by-token (commit=False)
                        prev_tok = committed_tokens[-1]
                        ended_early = False
                        for p_step in range(start_pos, pos + 1):
                            session.ledger.reset_observed_for_pos(p_step)
                            session.set_decode_pos(p_step, commit=False, mode=rb_mode)
                            step_in = torch.tensor([[prev_tok]], dtype=torch.long, device=device)
                            c_out = model(
                                input_ids=step_in, past_key_values=cand_kv, use_cache=True
                            )
                            cand_obs_counts[p_step] = session.ledger.observed_for_pos(p_step)
                            cand_kv = c_out.past_key_values
                            c_logits = c_out.logits[0, -1, :]
                            if p_step > start_pos:
                                cand_ents.append(_predictive_entropy(c_logits))
                            if p_step < prefix_len - 1:
                                c_logits_eff, w_eos = _suppress_eos(c_logits, eos_ids)
                                cand_eos_sup += int(w_eos)
                            else:
                                c_logits_eff = c_logits
                            sampled = _sample_top_p(
                                c_logits_eff,
                                temperature=temperature,
                                top_p=top_p,
                                generator=gen,
                            )
                            cand_toks.append(sampled)
                            prev_tok = sampled
                            if sampled in eos_ids and p_step >= prefix_len - 1:
                                ended_early = True
                                break

                        cand_snaps = {l: t.detach().clone() for l, t in session.hold_state.items()}
                        next_step_tuple = None
                        la_obs_count = 0
                        if not ended_early and len(committed_tokens) + len(cand_toks) < max_new_tokens:
                            # Look-ahead pass at pos + 1 for post-token entropy (R2, I4)
                            la_pos = pos + 1
                            session.ledger.reset_observed_for_pos(la_pos)
                            session.set_decode_pos(la_pos, commit=False, mode=base_mode)
                            la_in = torch.tensor([[prev_tok]], dtype=torch.long, device=device)
                            la_out = model(
                                input_ids=la_in, past_key_values=cand_kv, use_cache=True
                            )
                            la_obs_count = session.ledger.observed_for_pos(la_pos)
                            la_kv = la_out.past_key_values
                            la_logits = la_out.logits[0, -1, :]
                            la_ent = _predictive_entropy(la_logits)
                            cand_ents.append(la_ent)
                            if la_pos < prefix_len - 1:
                                la_eff, la_w_eos = _suppress_eos(la_logits, eos_ids)
                                cand_eos_sup += int(la_w_eos)
                            else:
                                la_eff = la_logits
                            la_tok = int(torch.argmax(la_eff).item())
                            next_step_tuple = (la_tok, la_kv, la_ent)
                            la_snaps = {l: t.detach().clone() for l, t in session.hold_state.items()}
                        else:
                            la_snaps = cand_snaps

                        # G1: immediate-EOS with 0 scored steps gets +inf (never beats continuing)
                        mean_ent = (
                            float(sum(cand_ents) / len(cand_ents)) if cand_ents else float("inf")
                        )
                        if best_cand is None or mean_ent < best_cand[0]:
                            best_cand = (
                                mean_ent,
                                cand_toks,
                                cand_kv,
                                cand_snaps,
                                la_snaps,
                                next_step_tuple,
                                cand_eos_sup,
                                ended_early,
                                cand_obs_counts,
                                la_obs_count,
                            )

                    # Commit winning candidate's observed injector counts once (I3, I4)
                    (
                        _best_ent,
                        w_toks,
                        w_kv,
                        w_snaps,
                        w_la_snaps,
                        w_next,
                        w_eos_sup,
                        w_ended,
                        w_obs_counts,
                        w_la_obs,
                    ) = best_cand
                    committed_tokens.extend(w_toks)
                    eos_suppressed_steps += w_eos_sup
                    for p_step, obs_cnt in w_obs_counts.items():
                        session.ledger.commit_position_count(p_step, obs_cnt)
                    past_kv = w_kv
                    session.hold_state = w_snaps
                    session.snapshot_hold(pos)

                    if w_next is not None:
                        la_pos = pos + 1
                        session.ledger.commit_position_count(la_pos, w_la_obs)
                        session.hold_state = w_la_snaps
                        session.snapshot_hold(la_pos)
                        pending_next = w_next

                    rollback_positions.append(pos)
                    n_rollbacks += 1
                    consec_high = 0
                    cooldown_until = pos + w + 1
                    if w_ended:
                        break

                pos += 1

        session.ledger.assert_budget_invariant()
        truncated = (len(committed_tokens) >= max_new_tokens) and (
            committed_tokens[-1] not in eos_ids
        )
        text = tokenizer.decode(committed_tokens, skip_special_tokens=True) if tokenizer is not None else ""
        return RollbackDecodeResult(
            generated_ids=committed_tokens,
            text=text,
            committed_tokens=len(committed_tokens),
            n_forward_passes=session.ledger.decode_passes + 1,
            n_rollbacks=n_rollbacks,
            eos_suppressed_steps=eos_suppressed_steps,
            truncated=truncated,
            scheduled_budget=session.ledger.scheduled,
            committed_budget=session.ledger.committed,
            executed_budget=session.ledger.executed,
            entropy_trace=entropy_trace,
            rollback_positions=rollback_positions,
        )


@dataclass
class ForkDecodeResult:
    """Output of Counterfactual Token-Agreement Micro-Fork decoding (Direction 2)."""

    generated_ids: list[int]
    text: str
    committed_tokens: int
    n_forward_passes: int
    n_divergences: int
    n_chose_hold: int
    divergence_positions: list[int]
    eos_suppressed_steps: int
    truncated: bool
    scheduled_budget: int
    committed_budget: int
    executed_budget: int


def _score_deterministic_lookahead(
    model: Any,
    session: Stage1Session,
    *,
    start_tok: int,
    start_kv: Any,
    start_hold: dict[int, torch.Tensor],
    start_pos: int,
    lookahead_steps: int,
    mode: str,
    prefix_len: int,
    max_new_tokens: int,
    eos_ids: set[int],
    device: torch.device,
) -> float:
    """Run deterministic T=0 look-ahead from a candidate step and return mean predictive entropy."""
    session.hold_state = {l: t.detach().clone() for l, t in start_hold.items()}
    kv = start_kv
    cur_tok = start_tok
    ents: list[float] = []
    for k in range(lookahead_steps):
        p = start_pos + k
        if p >= max_new_tokens - 1:
            break
        session.set_decode_pos(p, commit=False, mode=mode)
        inp = torch.tensor([[cur_tok]], dtype=torch.long, device=device)
        out = model(input_ids=inp, past_key_values=kv, use_cache=True)
        kv = out.past_key_values
        logits = out.logits[0, -1, :]
        ents.append(_predictive_entropy(logits))
        if p < prefix_len - 1:
            logits_eff, _ = _suppress_eos(logits, eos_ids)
        else:
            logits_eff = logits
        cur_tok = int(torch.argmax(logits_eff).item())
        if cur_tok in eos_ids and p >= prefix_len - 1:
            break
    if not ents:
        return float("inf")
    return sum(ents) / len(ents)


def token_agreement_fork_decode(
    model: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    schedule: PrefixMaskSchedule,
    *,
    prefix_len: int = 80,
    max_new_tokens: int = 512,
    eos_token_ids: set[int] | None = None,
    lookahead_steps: int = 2,
) -> ForkDecodeResult:
    """Deterministic Counterfactual Token-Agreement Micro-Fork (Direction 2).

    On unmasked steps, runs standard greedy decoding. On masked burst steps, probes
    both `uncompensated` and `temporal_hold`. When argmax agrees (`tok_u == tok_h`),
    commits `uncompensated` with zero hold contamination. Only on exact divergence
    (`tok_u != tok_h`), runs a deterministic T=0 look-ahead and picks the lower-entropy branch.
    """
    if max_new_tokens <= prefix_len:
        raise ValueError(f"max_new_tokens ({max_new_tokens}) must exceed prefix_len ({prefix_len})")
    if input_ids.shape[0] != 1:
        raise ValueError("token_agreement_fork_decode requires batch_size=1")

    if eos_token_ids is None:
        raw_eos = getattr(model.config, "eos_token_id", None)
        if isinstance(raw_eos, int):
            eos_ids = {raw_eos}
        elif isinstance(raw_eos, (list, tuple, set)):
            eos_ids = {int(x) for x in raw_eos}
        else:
            eos_ids = set()
    else:
        eos_ids = set(eos_token_ids)

    device = input_ids.device
    prompt_len = int(input_ids.shape[1])

    with homeostatic_stage1_context(
        model, schedule, "uncompensated", snapshot_window=2
    ) as session:
        session.auto_advance = False
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=True)
            past_kv = out.past_key_values
            logits = out.logits[0, -1, :]
            logits_eff, was_eos = _suppress_eos(logits, eos_ids)
            eos_suppressed_steps = int(was_eos)
            tok1 = int(torch.argmax(logits_eff).item())

            committed_tokens: list[int] = [tok1]
            session.snapshot_hold(-1)
            n_divergences = 0
            n_chose_hold = 0
            divergence_positions: list[int] = []
            pos = 0

            while len(committed_tokens) < max_new_tokens:
                cur_in = torch.tensor([[committed_tokens[-1]]], dtype=torch.long, device=device)
                is_masked = bool(schedule.step_masks.get(pos))
                if not is_masked:
                    session.set_decode_pos(pos, commit=True, mode="uncompensated")
                    out = model(input_ids=cur_in, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    logits = out.logits[0, -1, :]
                    if pos < prefix_len - 1:
                        logits_eff, was_eos = _suppress_eos(logits, eos_ids)
                        eos_suppressed_steps += int(was_eos)
                    else:
                        logits_eff = logits
                    next_tok = int(torch.argmax(logits_eff).item())
                else:
                    keep_len = prompt_len + pos
                    kv_u_in = _truncate_past_key_values(past_kv, keep_len)
                    session.set_decode_pos(pos, commit=True, mode="uncompensated")
                    out_u = model(input_ids=cur_in, past_key_values=kv_u_in, use_cache=True)
                    kv_u = out_u.past_key_values
                    logits_u = out_u.logits[0, -1, :]
                    if pos < prefix_len - 1:
                        logits_u_eff, eos_u = _suppress_eos(logits_u, eos_ids)
                    else:
                        logits_u_eff, eos_u = logits_u, False
                    tok_u = int(torch.argmax(logits_u_eff).item())
                    hold_u = {l: t.detach().clone() for l, t in session.hold_state.items()}

                    session.restore_hold(pos - 1)
                    kv_h_in = _truncate_past_key_values(past_kv, keep_len)
                    session.set_decode_pos(pos, commit=False, mode="temporal_hold")
                    out_h = model(input_ids=cur_in, past_key_values=kv_h_in, use_cache=True)
                    kv_h = out_h.past_key_values
                    logits_h = out_h.logits[0, -1, :]
                    if pos < prefix_len - 1:
                        logits_h_eff, eos_h = _suppress_eos(logits_h, eos_ids)
                    else:
                        logits_h_eff, eos_h = logits_h, False
                    tok_h = int(torch.argmax(logits_h_eff).item())
                    hold_h = {l: t.detach().clone() for l, t in session.hold_state.items()}

                    if tok_u == tok_h:
                        next_tok = tok_u
                        past_kv = kv_u
                        session.hold_state = hold_u
                        eos_suppressed_steps += int(eos_u)
                    else:
                        n_divergences += 1
                        divergence_positions.append(pos)
                        score_u = _score_deterministic_lookahead(
                            model,
                            session,
                            start_tok=tok_u,
                            start_kv=_truncate_past_key_values(kv_u, keep_len + 1),
                            start_hold=hold_u,
                            start_pos=pos + 1,
                            lookahead_steps=lookahead_steps,
                            mode="uncompensated",
                            prefix_len=prefix_len,
                            max_new_tokens=max_new_tokens,
                            eos_ids=eos_ids,
                            device=device,
                        )
                        score_h = _score_deterministic_lookahead(
                            model,
                            session,
                            start_tok=tok_h,
                            start_kv=_truncate_past_key_values(kv_h, keep_len + 1),
                            start_hold=hold_h,
                            start_pos=pos + 1,
                            lookahead_steps=lookahead_steps,
                            mode="temporal_hold",
                            prefix_len=prefix_len,
                            max_new_tokens=max_new_tokens,
                            eos_ids=eos_ids,
                            device=device,
                        )
                        if score_h < score_u:
                            n_chose_hold += 1
                            next_tok = tok_h
                            past_kv = kv_h
                            session.hold_state = hold_h
                            eos_suppressed_steps += int(eos_h)
                        else:
                            next_tok = tok_u
                            past_kv = kv_u
                            session.hold_state = hold_u
                            eos_suppressed_steps += int(eos_u)

                session.snapshot_hold(pos)
                committed_tokens.append(next_tok)
                if next_tok in eos_ids and pos >= prefix_len - 1:
                    break
                pos += 1

        session.ledger.assert_budget_invariant()
        truncated = (len(committed_tokens) >= max_new_tokens) and (
            committed_tokens[-1] not in eos_ids
        )
        text = tokenizer.decode(committed_tokens, skip_special_tokens=True) if tokenizer is not None else ""
        return ForkDecodeResult(
            generated_ids=committed_tokens,
            text=text,
            committed_tokens=len(committed_tokens),
            n_forward_passes=session.ledger.decode_passes + 1,
            n_divergences=n_divergences,
            n_chose_hold=n_chose_hold,
            divergence_positions=divergence_positions,
            eos_suppressed_steps=eos_suppressed_steps,
            truncated=truncated,
            scheduled_budget=session.ledger.scheduled,
            committed_budget=session.ledger.committed,
            executed_budget=session.ledger.executed,
        )
