"""Offline revision analyses for Paper 26 Round 1 (R2.3, R2.5, R2.6, R2.7, R2.8, R2.10, R3.1-offline, R3.5, R3.6)."""
import json
import sys
from collections import Counter
from math import comb, erf, sqrt
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent.parent if (BASE_DIR.parent.parent / "runs").exists() else BASE_DIR
RUNS_DIR = REPO_ROOT / "runs" / "p26-hacr"
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llmchem.battery import gsm8k
from llmchem.interventions.homeostatic_kv_rollback import build_prefix_schedules

RNG_SEED = 20261216
OUT_PATH = BASE_DIR / "validation" / "p26_revision1.json"

STAGE_B = {
    "qwen3-8b": RUNS_DIR / "20261116T093539Z_f7878372_p8b-qwen3-8b-gsm8k-gate2-n400",
    "llama-3.1-8b": RUNS_DIR / "20261117T031930Z_f7878372_p8b-llama-3-1-8b-gsm8k-gate2-n400",
}


def sign_flip_pvalue(diffs: np.ndarray, B: int = 100_000, seed: int = RNG_SEED) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(float(np.mean(diffs)))
    n = len(diffs)
    signs = rng.choice([-1.0, 1.0], size=(B, n))
    perm = np.abs(np.mean(signs * diffs[None, :], axis=1))
    return float((np.sum(perm >= obs - 1e-12) + 1) / (B + 1))


def cluster_bootstrap_ci(vals_a: np.ndarray, vals_b: np.ndarray | None = None,
                         B: int = 10_000, seed: int = RNG_SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(vals_a)
    idx = rng.integers(0, n, size=(B, n))
    if vals_b is None:
        means = np.mean(vals_a[idx], axis=1)
    else:
        means = np.mean(vals_a[idx] - vals_b[idx], axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def ratio_bootstrap_ci(nums: np.ndarray, dens: np.ndarray, B: int = 10_000, seed: int = RNG_SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(nums)
    idx = rng.integers(0, n, size=(B, n))
    s_num = np.sum(nums[idx], axis=1)
    s_den = np.sum(dens[idx], axis=1)
    valid = s_den > 0
    ratios = np.where(valid, s_num / np.maximum(s_den, 1e-12) * 100.0, 0.0)
    return [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))]


def power_curve_normal(sd_pp: float, n: int, deltas: list[float]) -> dict:
    def norm_cdf(x):
        return 0.5 * (1.0 + erf(x / sqrt(2.0)))
    se = sd_pp / sqrt(n)
    z_crit = 1.959963984540054
    mde_80 = (z_crit + 0.8416212335729143) * se
    powers = {}
    for d in deltas:
        ncp = abs(d) / se
        powers[str(d)] = float(1.0 - norm_cdf(z_crit - ncp) + norm_cdf(-z_crit - ncp))
    return {"sd_pp": float(sd_pp), "se_pp": float(se), "mde_80_pp": float(mde_80), "powers": powers}


def majority_vote_3(texts: list[str], item_obj) -> tuple[bool, bool, float]:
    """Return (vote_with_tiebreak_ok, strict_ge2_of_3_ok, chosen_idx)."""
    answers = []
    valid_flags = []
    correct_flags = []
    for txt in texts:
        ans = gsm8k.extract_answer(txt)
        ok_fmt = gsm8k.has_final_answer(txt)
        answers.append(str(ans) if ans is not None else None)
        valid_flags.append(ok_fmt)
        correct_flags.append(bool(ok_fmt and gsm8k.score(txt, item_obj) > 0.0))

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

    strict_ge2 = sum(correct_flags) >= 2
    return bool(correct_flags[chosen_idx]), bool(strict_ge2), float(chosen_idx)


def classify_token(tok_str: str) -> str:
    """Classify decoded token as numeric/arithmetic operator vs connective/word (excluding punctuation ., $)."""
    s = tok_str.strip()
    if any(ch.isdigit() for ch in s) or s in {"+", "-", "*", "/", "=", "%", "####"}:
        return "numeric_op"
    return "connective_word"


def main():
    pool = gsm8k._load_pool()
    results = {"rng_seed": RNG_SEED, "stage_b": {}, "math500_power": {}, "llama_gate1_diag": {}}

    qwen_tok = None
    try:
        from transformers import AutoTokenizer
        qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
    except Exception as e:
        print("Qwen tokenizer offline load note:", e)

    for model, rdir in STAGE_B.items():
        rows = [json.loads(l) for l in open(rdir / "results.jsonl")]
        by_key = {(r["item_id"], r["arm"], r["seed_idx"]): r for r in rows}
        items = list(dict.fromkeys(r["item_id"] for r in rows))
        item_objs = {}
        for it in items:
            pool_idx = int(it.split("-")[-1])
            item_objs[it] = gsm8k.Gsm8kItem(
                question_id=it,
                prompt=gsm8k.PROMPT_TEMPLATE.format(question=pool[pool_idx]["question"]),
                target=gsm8k.gold_answer(pool[pool_idx]["answer"]),
            )

        # Single-pass 1x means & CIs
        single_1x = {}
        single_arrays = {}
        for arm in ["clean", "burst_uncompensated", "hacr_temporal_hold", "temp_resampling", "hold_resample_w1"]:
            seeds = [0] if arm == "clean" else [0, 1, 2]
            arr = np.array([np.mean([float(by_key[(it, arm, s)]["correct"]) for s in seeds]) for it in items]) * 100.0
            fwds = np.array([np.mean([float(by_key[(it, arm, s)]["n_forward_passes"]) for s in seeds]) for it in items])
            single_arrays[arm] = arr
            single_1x[arm] = {
                "acc_pct": float(np.mean(arr)),
                "ci95": cluster_bootstrap_ci(arr),
                "mean_fwd": float(np.mean(fwds)),
            }

        # R2.3: Power & MDE
        m_burst = single_arrays["burst_uncompensated"]
        m_w1 = single_arrays["hold_resample_w1"]
        m_hold = single_arrays["hacr_temporal_hold"]
        sd_w1 = float(np.std(m_w1 - m_burst, ddof=1))
        sd_hold = float(np.std(m_hold - m_burst, ddof=1))
        power_w1 = power_curve_normal(sd_w1, len(items), [1.0, 1.25, 1.5, 2.0, 3.0, 4.92])
        power_hold = power_curve_normal(sd_hold, len(items), [1.0, 2.0, 3.0, 4.92])

        # R2.5 & R3.5: 3-seed majority voting
        vote_arms = ["burst_uncompensated", "hacr_temporal_hold", "temp_resampling", "hold_resample_w1"]
        vote_acc = {}
        vote_arrays = {}
        for arm in vote_arms:
            arr = []
            arr_ge2 = []
            fwds = []
            for it in items:
                txts = [by_key[(it, arm, s)]["text"] for s in range(3)]
                ok, ok_ge2, _ = majority_vote_3(txts, item_objs[it])
                arr.append(float(ok) * 100.0)
                arr_ge2.append(float(ok_ge2) * 100.0)
                fwds.append(sum(by_key[(it, arm, s)]["n_forward_passes"] for s in range(3)))
            arr_np = np.array(arr)
            vote_arrays[arm] = arr_np
            vote_acc[arm] = {
                "acc_pct": float(np.mean(arr_np)),
                "ci95": cluster_bootstrap_ci(arr_np),
                "ge2_of_3_acc_pct": float(np.mean(arr_ge2)),
                "mean_fwd_3x": float(np.mean(fwds)),
            }

        # Contrasts: compensated_3x - burst_3x, plus burst_3x - single_pass_1x
        vote_contrasts = {
            "burst3x_vs_hold1x": {
                "delta_pp": float(np.mean(vote_arrays["burst_uncompensated"] - m_hold)),
                "ci95": cluster_bootstrap_ci(vote_arrays["burst_uncompensated"], m_hold),
                "p_perm": sign_flip_pvalue(vote_arrays["burst_uncompensated"] - m_hold),
            },
            "burst3x_vs_w1_1x": {
                "delta_pp": float(np.mean(vote_arrays["burst_uncompensated"] - m_w1)),
                "ci95": cluster_bootstrap_ci(vote_arrays["burst_uncompensated"], m_w1),
                "p_perm": sign_flip_pvalue(vote_arrays["burst_uncompensated"] - m_w1),
            },
            "hold3x_vs_burst3x": {
                "delta_pp": float(np.mean(vote_arrays["hacr_temporal_hold"] - vote_arrays["burst_uncompensated"])),
                "ci95": cluster_bootstrap_ci(vote_arrays["hacr_temporal_hold"], vote_arrays["burst_uncompensated"]),
                "p_perm": sign_flip_pvalue(vote_arrays["hacr_temporal_hold"] - vote_arrays["burst_uncompensated"]),
            },
            "resampling3x_vs_burst3x": {
                "delta_pp": float(np.mean(vote_arrays["temp_resampling"] - vote_arrays["burst_uncompensated"])),
                "ci95": cluster_bootstrap_ci(vote_arrays["temp_resampling"], vote_arrays["burst_uncompensated"]),
                "p_perm": sign_flip_pvalue(vote_arrays["temp_resampling"] - vote_arrays["burst_uncompensated"]),
            },
            "w1_3x_vs_burst3x": {
                "delta_pp": float(np.mean(vote_arrays["hold_resample_w1"] - vote_arrays["burst_uncompensated"])),
                "ci95": cluster_bootstrap_ci(vote_arrays["hold_resample_w1"], vote_arrays["burst_uncompensated"]),
                "p_perm": sign_flip_pvalue(vote_arrays["hold_resample_w1"] - vote_arrays["burst_uncompensated"]),
            },
        }

        # R3.5: Unbiased U-statistic for >=2 of 3 from the 9 non-burst fault runs
        binom_plugin = []
        binom_ustat = []
        for it in items:
            other_9 = [
                int(bool(by_key[(it, a, s)]["correct"]))
                for a in ["hacr_temporal_hold", "temp_resampling", "hold_resample_w1"]
                for s in range(3)
            ]
            c_i = sum(other_9)
            pi = c_i / 9.0
            binom_plugin.append((pi**3 + 3.0 * (pi**2) * (1.0 - pi)) * 100.0)
            u_i = (comb(c_i, 3) + comb(c_i, 2) * comb(9 - c_i, 1)) / comb(9, 3) * 100.0
            binom_ustat.append(u_i)

        # R2.6: temp_resampling(s) same-seed comparator vs Burst(s) with item-cluster CIs
        tr_out = {}
        for pop_name, cond_fn in [("all", lambda it: True), ("clean_ok", lambda it: bool(by_key[(it, "clean", 0)]["correct"]))]:
            bw_arr, bo_arr, r_arr, c_arr = [], [], [], []
            for it in items:
                if not cond_fn(it):
                    continue
                bw_i = bo_i = r_i = c_i = 0
                for s in range(3):
                    b = bool(by_key[(it, "burst_uncompensated", s)]["correct"])
                    t = bool(by_key[(it, "temp_resampling", s)]["correct"])
                    if not b:
                        bw_i += 1
                        if t:
                            r_i += 1
                    else:
                        bo_i += 1
                        if not t:
                            c_i += 1
                bw_arr.append(bw_i)
                bo_arr.append(bo_i)
                r_arr.append(r_i)
                c_arr.append(c_i)
            bw_np, bo_np, r_np, c_np = map(np.array, (bw_arr, bo_arr, r_arr, c_arr))
            tr_out[pop_name] = {
                "bw": int(np.sum(bw_np)),
                "bo": int(np.sum(bo_np)),
                "r": int(np.sum(r_np)),
                "c": int(np.sum(c_np)),
                "rescue_pct": float(np.sum(r_np) / np.sum(bw_np) * 100.0),
                "rescue_ci95": ratio_bootstrap_ci(r_np, bw_np),
                "collat_pct": float(np.sum(c_np) / np.sum(bo_np) * 100.0),
                "collat_ci95": ratio_bootstrap_ci(c_np, bo_np),
            }

        # R2.7: 2x2 Entropy Detector Table (all runs + clean-correct fault-induced failures)
        def compute_detector_2x2(clean_ok_only: bool) -> dict:
            tp = fp = fn = tn = 0
            for it in items:
                if clean_ok_only and not bool(by_key[(it, "clean", 0)]["correct"]):
                    continue
                for s in range(3):
                    trig = by_key[(it, "hold_resample_w1", s)]["n_rollbacks"] > 0
                    err = not bool(by_key[(it, "burst_uncompensated", s)]["correct"])
                    if trig and err:
                        tp += 1
                    elif trig and not err:
                        fp += 1
                    elif not trig and err:
                        fn += 1
                    else:
                        tn += 1
            tot = tp + fp + fn + tn
            return {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "prevalence_pct": (tp + fn) / tot * 100.0 if tot else 0.0,
                "precision_pct": tp / (tp + fp) * 100.0 if (tp + fp) else 0.0,
                "recall_pct": tp / (tp + fn) * 100.0 if (tp + fn) else 0.0,
                "fpr_pct": fp / (fp + tn) * 100.0 if (fp + tn) else 0.0,
            }

        # R2.8: Truncation exclusion sensitivity
        trunc_rates = {
            arm: sum(1 for it in items for s in (range(1) if "clean" in arm else range(3)) if by_key[(it, arm, s)]["truncated"])
            for arm in ["clean", "burst_uncompensated", "hacr_temporal_hold", "temp_resampling", "hold_resample_w1"]
        }
        sens_pairwise = {}
        for comp_arm in ["hold_resample_w1", "hacr_temporal_hold"]:
            kept_diffs = []
            excl_pairs = 0
            for it in items:
                pair_diffs = []
                for s in range(3):
                    r_b = by_key[(it, "burst_uncompensated", s)]
                    r_c = by_key[(it, comp_arm, s)]
                    if r_b["truncated"] or r_c["truncated"]:
                        excl_pairs += 1
                    else:
                        pair_diffs.append((float(r_c["correct"]) - float(r_b["correct"])) * 100.0)
                if pair_diffs:
                    kept_diffs.append(float(np.mean(pair_diffs)))
            arr_d = np.array(kept_diffs)
            sens_pairwise[comp_arm] = {
                "excluded_pairs": excl_pairs,
                "kept_items": len(arr_d),
                "delta_pp": float(np.mean(arr_d)),
                "ci95": cluster_bootstrap_ci(arr_d),
                "p_perm": sign_flip_pvalue(arr_d),
            }

        cc_items = [
            it for it in items
            if not by_key[(it, "clean", 0)]["truncated"]
            and not any(by_key[(it, a, s)]["truncated"] for a in ["burst_uncompensated", "hacr_temporal_hold", "hold_resample_w1"] for s in range(3))
        ]
        cc_b = np.array([np.mean([float(by_key[(it, "burst_uncompensated", s)]["correct"]) for s in range(3)]) for it in cc_items]) * 100.0
        cc_w1 = np.array([np.mean([float(by_key[(it, "hold_resample_w1", s)]["correct"]) for s in range(3)]) for it in cc_items]) * 100.0
        cc_h = np.array([np.mean([float(by_key[(it, "hacr_temporal_hold", s)]["correct"]) for s in range(3)]) for it in cc_items]) * 100.0
        sens_complete = {
            "kept_items": len(cc_items),
            "excluded_items": len(items) - len(cc_items),
            "w1_vs_burst": {"delta_pp": float(np.mean(cc_w1 - cc_b)), "ci95": cluster_bootstrap_ci(cc_w1, cc_b), "p_perm": sign_flip_pvalue(cc_w1 - cc_b)},
            "hold_vs_burst": {"delta_pp": float(np.mean(cc_h - cc_b)), "ci95": cluster_bootstrap_ci(cc_h, cc_b), "p_perm": sign_flip_pvalue(cc_h - cc_b)},
        }

        burst_eq_clean = sum(1 for it in items for s in range(3) if by_key[(it, "burst_uncompensated", s)]["text"] == by_key[(it, "clean", 0)]["text"])

        # R3.1 offline: use exact runner item_idx (position in split 0..399) and clean token classifier
        r31_offline = None
        if model == "qwen3-8b" and qwen_tok is not None:
            num_layers, num_heads = 36, 32
            n_num_masked_err = []
            n_num_masked_ok = []
            div_tok_classes = Counter()
            pre_div_masked_classes = Counter()
            pre_mask_divs = 0
            for item_pos, it in enumerate(items):
                c_txt = by_key[(it, "clean", 0)]["text"]
                c_ids = qwen_tok.encode(c_txt, add_special_tokens=False)
                c_toks = [qwen_tok.decode([tid]) for tid in c_ids]
                c_cls = [classify_token(t) for t in c_toks]
                for s in range(3):
                    b_rec = by_key[(it, "burst_uncompensated", s)]
                    b_ids = qwen_tok.encode(b_rec["text"], add_special_tokens=False)
                    sched = build_prefix_schedules(
                        n_layers=num_layers, n_heads=num_heads,
                        prefix_len=80, n_bursts=6, burst_len=3, min_gap=4,
                        head_fraction=0.50, seed=42 + item_pos * 1000 + s,
                    )["burst"]
                    masked_steps = sorted(sched.step_masks.keys())
                    first_mask_tok_idx = masked_steps[0] + 1 if masked_steps else 999999
                    div_pos = None
                    for j in range(min(len(c_ids), len(b_ids))):
                        if c_ids[j] != b_ids[j]:
                            div_pos = j
                            break
                    if div_pos is not None and div_pos < len(c_cls):
                        if div_pos < first_mask_tok_idx:
                            pre_mask_divs += 1
                        div_tok_classes[c_cls[div_pos]] += 1
                        for mj in masked_steps:
                            tok_j = mj + 1
                            if tok_j <= div_pos and tok_j < len(c_cls):
                                pre_div_masked_classes[c_cls[tok_j]] += 1
                    num_hits = sum(1 for mj in masked_steps if (mj + 1) < len(c_cls) and c_cls[mj + 1] == "numeric_op")
                    frac_num = num_hits / max(len(masked_steps), 1)
                    if b_rec["correct"]:
                        n_num_masked_ok.append(frac_num)
                    else:
                        n_num_masked_err.append(frac_num)
            tot_div = sum(div_tok_classes.values())
            tot_pre = sum(pre_div_masked_classes.values())
            r31_offline = {
                "pre_mask_divergences": pre_mask_divs,
                "mean_num_op_mask_frac_burst_wrong": float(np.mean(n_num_masked_err)),
                "mean_num_op_mask_frac_burst_correct": float(np.mean(n_num_masked_ok)),
                "first_divergence_clean_token_classes": dict(div_tok_classes),
                "first_divergence_num_op_pct": div_tok_classes["numeric_op"] / tot_div * 100.0 if tot_div else 0.0,
                "pre_div_masked_token_classes": dict(pre_div_masked_classes),
                "pre_div_masked_num_op_pct": pre_div_masked_classes["numeric_op"] / tot_pre * 100.0 if tot_pre else 0.0,
            }

        results["stage_b"][model] = {
            "single_1x": single_1x,
            "power_w1": power_w1,
            "power_hold": power_hold,
            "vote_3x": vote_acc,
            "vote_contrasts": vote_contrasts,
            "binom_plugin_pred_pct": float(np.mean(binom_plugin)),
            "binom_ustat_pred_pct": float(np.mean(binom_ustat)),
            "temp_resampling_vs_burst_pairs": tr_out,
            "entropy_detector_2x2": {
                "all": compute_detector_2x2(False),
                "clean_ok": compute_detector_2x2(True),
            },
            "truncation_counts": trunc_rates,
            "truncation_sensitivity_pairwise": sens_pairwise,
            "truncation_sensitivity_complete_case": sens_complete,
            "burst_exact_clean_match_of_1200": burst_eq_clean,
            "r31_offline_tokenizer": r31_offline,
        }

    # R2.10: MATH-500 offline power simulation from Qwen N=50 T=2048 pilot
    math_dir = RUNS_DIR / "20261116T021108Z_d71db335_p7a-qwen3-8b-math500-t2048-w1-b6-f50"
    math_rows = [json.loads(l) for l in open(math_dir / "results.jsonl")]
    math_by = {(r["item_id"], r["arm"], r["seed_idx"]): r for r in math_rows}
    math_items = list(dict.fromkeys(r["item_id"] for r in math_rows))
    mb = np.array([np.mean([float(math_by[(it, "burst_uncompensated", s)]["correct"]) for s in range(3)]) for it in math_items]) * 100.0
    mh = np.array([np.mean([float(math_by[(it, "hacr_temporal_hold", s)]["correct"]) for s in range(3)]) for it in math_items]) * 100.0
    math_sd = float(np.std(mh - mb, ddof=1))
    results["math500_power"] = {
        "pilot_n": len(math_items),
        "pilot_hold_minus_burst_pp": float(np.mean(mh - mb)),
        "pilot_sd_pp": math_sd,
        "n50": power_curve_normal(math_sd, 50, [2.0, 3.0, 4.67]),
        "n200": power_curve_normal(math_sd, 200, [2.0, 3.0, 4.67]),
        "n300": power_curve_normal(math_sd, 300, [2.0, 3.0, 4.67]),
    }

    # R3.6: Llama Gate 1 (N=50) headroom CI
    g1_l = RUNS_DIR / "20261115T070707Z_d71db335_et2b-llama-3-1-8b-b6-f50"
    g1_rows = [json.loads(l) for l in open(g1_l / "results.jsonl")]
    g1_by = {(r["item_id"], r["arm"], r["seed_idx"]): r for r in g1_rows}
    g1_items = list(dict.fromkeys(r["item_id"] for r in g1_rows))
    g1_c = np.array([float(g1_by[(it, "clean", 0)]["correct"]) for it in g1_items]) * 100.0
    g1_b = np.array([np.mean([float(g1_by[(it, "burst_uncompensated", s)]["correct"]) for s in range(3)]) for it in g1_items]) * 100.0
    results["llama_gate1_diag"] = {
        "n": len(g1_items),
        "headroom_pp": float(np.mean(g1_c - g1_b)),
        "headroom_ci95": cluster_bootstrap_ci(g1_c, g1_b),
    }

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print("Wrote", OUT_PATH)
    for m in ["qwen3-8b", "llama-3.1-8b"]:
        s = results["stage_b"][m]
        print(f"=== {m} ===")
        print("  binom_plugin:", round(s["binom_plugin_pred_pct"], 2), "binom_ustat:", round(s["binom_ustat_pred_pct"], 2))
        print("  vote_contrasts:", {k: (round(v["delta_pp"], 2), [round(x, 2) for x in v["ci95"]], round(v["p_perm"], 4)) for k, v in s["vote_contrasts"].items()})
        print("  detector clean_ok:", s["entropy_detector_2x2"]["clean_ok"])
        print("  r31_offline:", s["r31_offline_tokenizer"])


if __name__ == "__main__":
    main()
