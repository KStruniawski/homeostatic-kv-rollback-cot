"""Reproducible post-hoc and aggregate analysis for Paper 26 (BDCC revision)."""
import json
import glob
from pathlib import Path
import numpy as np

RNG_SEED = 20261127
OUT_PATH = Path("papers/26-homeostatic-kv-rollback/validation/p26_posthoc_aggregate.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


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


def ratio_bootstrap_ci(num_arr: np.ndarray, den_arr: np.ndarray,
                       B: int = 10_000, seed: int = RNG_SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(num_arr)
    idx = rng.integers(0, n, size=(B, n))
    n_sum = np.sum(num_arr[idx], axis=1)
    d_sum = np.sum(den_arr[idx], axis=1)
    valid = d_sum > 0
    ratios = (n_sum[valid] / d_sum[valid]) * 100.0
    return [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))]


def main():
    # 1. Total tracked records across all p26 runs
    all_runs = sorted(glob.glob("runs/p26-*/*/results.jsonl"))
    total_records = 0
    run_counts = {}
    for rp in all_runs:
        cnt = sum(1 for _ in open(rp))
        total_records += cnt
        run_counts[rp] = cnt

    # 2. Stage B deep audit & post-hoc Burst(s+1) / Clean(s) analysis
    stage_b_dirs = {
        "qwen3-8b": Path("runs/p26-hacr/20261116T093539Z_f7878372_p8b-qwen3-8b-gsm8k-gate2-n400"),
        "llama-3.1-8b": Path("runs/p26-hacr/20261117T031930Z_f7878372_p8b-llama-3-1-8b-gsm8k-gate2-n400"),
    }
    stage_b_out = {}
    for model, rdir in stage_b_dirs.items():
        summary = json.load(open(rdir / "summary.json"))
        rows = [json.loads(l) for l in open(rdir / "results.jsonl")]
        by_key = {(r["item_id"], r["arm"], r["seed_idx"]): r for r in rows}
        items = sorted({r["item_id"] for r in rows})

        # Executed > committed count on rollback arms
        exec_gt_comm = {}
        for arm in ["hold_resample_w1", "temp_resampling"]:
            exec_gt_comm[arm] = sum(
                1 for it in items for s in range(3)
                if by_key[(it, arm, s)]["executed_budget"] > by_key[(it, arm, s)]["committed_budget"]
            )

        # Text identity between hold_resample_w1 and temp_resampling
        w1_eq_temp = sum(
            1 for it in items for s in range(3)
            if by_key[(it, "hold_resample_w1", s)]["text"] == by_key[(it, "temp_resampling", s)]["text"]
        )

        # Item-level contrasts (Hold vs Burst, Burst vs Clean, w1 vs Burst)
        def item_means(arm_name, field="correct"):
            if arm_name == "clean":
                return np.array([float(by_key[(it, "clean", 0)][field]) for it in items])
            return np.array([np.mean([float(by_key[(it, arm_name, s)][field]) for s in range(3)]) for it in items])

        m_clean = item_means("clean") * 100.0
        m_burst = item_means("burst_uncompensated") * 100.0
        m_hold = item_means("hacr_temporal_hold") * 100.0
        m_w1 = item_means("hold_resample_w1") * 100.0

        contrasts = {
            "burst_vs_clean": {
                "delta_pp": float(np.mean(m_burst - m_clean)),
                "ci95": cluster_bootstrap_ci(m_burst, m_clean),
                "p_perm": sign_flip_pvalue(m_burst - m_clean),
            },
            "hold_vs_burst": {
                "delta_pp": float(np.mean(m_hold - m_burst)),
                "ci95": cluster_bootstrap_ci(m_hold, m_burst),
                "p_perm": sign_flip_pvalue(m_hold - m_burst),
            },
            "w1_vs_burst": {
                "delta_pp": float(np.mean(m_w1 - m_burst)),
                "ci95": cluster_bootstrap_ci(m_w1, m_burst),
                "p_perm": sign_flip_pvalue(m_w1 - m_burst),
            },
        }

        # Transition decomposition: Hold(s), Burst(s+1), Clean(s) vs Burst(s)
        # Compute for both 'correct' (primary) and 'raw_correct', across ALL and CLEAN_OK
        transitions = {}
        for field in ["correct", "raw_correct"]:
            transitions[field] = {}
            for pop_name, cond_fn in [("all", lambda c: True), ("clean_ok", lambda c: bool(c[field]))]:
                sub_items = [it for it in items if cond_fn(by_key[(it, "clean", 0)])]
                res = {}
                for comp_name in ["hold", "burst_next", "clean"]:
                    bw_item = np.zeros(len(sub_items))
                    bo_item = np.zeros(len(sub_items))
                    r_item = np.zeros(len(sub_items))
                    c_item = np.zeros(len(sub_items))
                    for idx_i, it in enumerate(sub_items):
                        for s in range(3):
                            b = bool(by_key[(it, "burst_uncompensated", s)][field])
                            if comp_name == "hold":
                                comp = bool(by_key[(it, "hacr_temporal_hold", s)][field])
                            elif comp_name == "burst_next":
                                comp = bool(by_key[(it, "burst_uncompensated", (s + 1) % 3)][field])
                            else:
                                comp = bool(by_key[(it, "clean", 0)][field])
                            if not b:
                                bw_item[idx_i] += 1
                                if comp:
                                    r_item[idx_i] += 1
                            else:
                                bo_item[idx_i] += 1
                                if not comp:
                                    c_item[idx_i] += 1
                    bw_tot, bo_tot = int(np.sum(bw_item)), int(np.sum(bo_item))
                    r_tot, c_tot = int(np.sum(r_item)), int(np.sum(c_item))
                    res[comp_name] = {
                        "rescue_num": r_tot,
                        "burst_wrong": bw_tot,
                        "rescue_pct": float(r_tot / bw_tot * 100.0) if bw_tot else 0.0,
                        "rescue_ci95": ratio_bootstrap_ci(r_item, bw_item),
                        "collat_num": c_tot,
                        "burst_ok": bo_tot,
                        "collat_pct": float(c_tot / bo_tot * 100.0) if bo_tot else 0.0,
                        "collat_ci95": ratio_bootstrap_ci(c_item, bo_item),
                        "net": r_tot - c_tot,
                        "_r_item": r_item,
                        "_bw_item": bw_item,
                        "_c_item": c_item,
                        "_bo_item": bo_item,
                    }
                # Paired item-level count permutation test (unbiased w.r.t. item denominator weights)
                r_diff = res["hold"]["_r_item"] - res["burst_next"]["_r_item"]
                c_diff = res["hold"]["_c_item"] - res["burst_next"]["_c_item"]
                p_r_diff = sign_flip_pvalue(r_diff)
                p_c_diff = sign_flip_pvalue(c_diff)
                for k in res:
                    for priv in ["_r_item", "_bw_item", "_c_item", "_bo_item"]:
                        del res[k][priv]
                res["hold_vs_burst_next_p"] = {"rescue_p": p_r_diff, "collat_p": p_c_diff}
                transitions[field][pop_name] = res

        # Theoretical random-resampling prediction E[p(1-p)] / E[1-p] from item-level burst accuracy
        p_items = np.array([np.mean([float(by_key[(it, "burst_uncompensated", s)]["correct"]) for s in range(3)]) for it in items])
        pred_rescue = float(np.mean(p_items * (1.0 - p_items)) / np.mean(1.0 - p_items) * 100.0)
        pred_collat = float(np.mean(p_items * (1.0 - p_items)) / np.mean(p_items) * 100.0)

        # Prefix sharing (common prefix / len(Burst(s))) for Hold(s), Burst(s+1), Clean(s)
        prefix_stats = {}
        for comp_name in ["hold", "burst_next", "clean"]:
            fracs = []
            exact = 0
            for it in items:
                for s in range(3):
                    bt = by_key[(it, "burst_uncompensated", s)]["text"]
                    if comp_name == "hold":
                        ct = by_key[(it, "hacr_temporal_hold", s)]["text"]
                    elif comp_name == "burst_next":
                        ct = by_key[(it, "burst_uncompensated", (s + 1) % 3)]["text"]
                    else:
                        ct = by_key[(it, "clean", 0)]["text"]
                    if bt == ct:
                        exact += 1
                    cp = 0
                    for x, y in zip(bt, ct):
                        if x == y:
                            cp += 1
                        else:
                            break
                    fracs.append(cp / max(len(bt), 1) * 100.0)
            arr = np.array(fracs)
            prefix_stats[comp_name] = {
                "exact_matches": exact,
                "mean_pct": float(np.mean(arr)),
                "median_pct": float(np.median(arr)),
                "iqr_pct": [float(np.percentile(arr, 25)), float(np.percentile(arr, 75))],
            }

        stage_b_out[model] = {
            "tau_h": summary.get("tau_h"),
            "exec_gt_comm_of_1200": exec_gt_comm,
            "w1_eq_temp_of_1200": w1_eq_temp,
            "contrasts": contrasts,
            "theoretical_resampling_pred": {"rescue_pct": pred_rescue, "collat_pct": pred_collat},
            "transitions": transitions,
            "prefix_sharing": prefix_stats,
        }

    # 3. Exploratory Gate 1 (20 arms) & MATH-500 Hold
    g1_dirs = {
        "qwen3-8b": Path("runs/p26-hacr/20261113T135808Z_d71db335_gate1-qwen3-8b-gsm8k"),
        "llama-3.1-8b": Path("runs/p26-hacr/20261114T050428Z_d71db335_gate1-llama-3-1-8b-gsm8k"),
    }
    gate1_20arms = {}
    for m, d in g1_dirs.items():
        arms = json.load(open(d / "summary.json"))["arms"]
        gate1_20arms[m] = {
            k: {
                "n": v["n"],
                "acc_pct": round(v["accuracy_primary"] * 100.0, 2),
                "trunc_pct": round(v["truncation_rate"] * 100.0, 2),
                "fwd": round(v["mean_forward_passes"], 1),
            }
            for k, v in arms.items()
        }

    math_dir = Path("runs/p26-hacr/20261116T021108Z_d71db335_p7a-qwen3-8b-math500-t2048-w1-b6-f50")
    math_rows = [json.loads(l) for l in open(math_dir / "results.jsonl")]
    math_by = {(r["item_id"], r["arm"], r["seed_idx"]): r for r in math_rows}
    math_items = sorted({r["item_id"] for r in math_rows})
    m_b = np.array([np.mean([float(math_by[(it, "burst_uncompensated", s)]["correct"]) for s in range(3)]) for it in math_items]) * 100.0
    m_h = np.array([np.mean([float(math_by[(it, "hacr_temporal_hold", s)]["correct"]) for s in range(3)]) for it in math_items]) * 100.0
    math_hold_vs_burst = {
        "delta_pp": float(np.mean(m_h - m_b)),
        "ci95": cluster_bootstrap_ci(m_h, m_b),
        "p_perm": sign_flip_pvalue(m_h - m_b),
    }

    payload = {
        "rng_seed": RNG_SEED,
        "total_tracked_records": total_records,
        "n_run_files": len(all_runs),
        "stage_b": stage_b_out,
        "gate1_20arms": gate1_20arms,
        "math500_hold_vs_burst": math_hold_vs_burst,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {OUT_PATH} | total_tracked_records={total_records} across {len(all_runs)} runs")
    for m, v in stage_b_out.items():
        print(f"  {m}: tau_h={v['tau_h']:.4f}, exec>comm={v['exec_gt_comm_of_1200']}, w1==temp={v['w1_eq_temp_of_1200']}/1200")
        print(f"    contrasts: burst_vs_clean={v['contrasts']['burst_vs_clean']['delta_pp']:+.2f} (p={v['contrasts']['burst_vs_clean']['p_perm']:.4f}), hold_vs_burst={v['contrasts']['hold_vs_burst']['delta_pp']:+.2f} (p={v['contrasts']['hold_vs_burst']['p_perm']:.4f}), w1_vs_burst={v['contrasts']['w1_vs_burst']['delta_pp']:+.2f} (p={v['contrasts']['w1_vs_burst']['p_perm']:.4f})")
        print(f"    pred_rescue={v['theoretical_resampling_pred']['rescue_pct']:.1f}%, pred_collat={v['theoretical_resampling_pred']['collat_pct']:.1f}%")
        print(f"    hold_vs_burst_next_p (all): {v['transitions']['correct']['all']['hold_vs_burst_next_p']}")
        print(f"    hold_vs_burst_next_p (clean_ok): {v['transitions']['correct']['clean_ok']['hold_vs_burst_next_p']}")
        print(f"    prefix (mean/median): hold={v['prefix_sharing']['hold']['mean_pct']:.1f}/{v['prefix_sharing']['hold']['median_pct']:.1f}, burst_next={v['prefix_sharing']['burst_next']['mean_pct']:.1f}/{v['prefix_sharing']['burst_next']['median_pct']:.1f}, clean={v['prefix_sharing']['clean']['mean_pct']:.1f}/{v['prefix_sharing']['clean']['median_pct']:.1f}")
    print(f"  math500_hold_vs_burst: {math_hold_vs_burst}")


if __name__ == "__main__":
    main()
