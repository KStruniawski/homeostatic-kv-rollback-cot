"""Generate publication-grade vector PDF figures for Paper 26 from verified aggregates."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent.parent if (BASE_DIR.parent.parent / "runs").exists() else BASE_DIR
RUNS_DIR = REPO_ROOT / "runs"

OUT_DIR = BASE_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
AGG = json.load(open(BASE_DIR / "validation" / "p26_posthoc_aggregate.json"))
REV = json.load(open(BASE_DIR / "validation" / "p26_revision1.json"))

STAGE_B = {
    "Qwen3-8B": RUNS_DIR / "p26-hacr" / "20261116T093539Z_f7878372_p8b-qwen3-8b-gsm8k-gate2-n400",
    "Llama-3.1-8B": RUNS_DIR / "p26-hacr" / "20261117T031930Z_f7878372_p8b-llama-3-1-8b-gsm8k-gate2-n400",
}

QWEN_COLOR = "#4C78A8"
LLAMA_COLOR = "#E45756"

# --- Figure 1: Stage B Accuracy + Paired Differences with 95% CIs ---
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
arm_order = [
    ("clean", "Clean"),
    ("burst_uncompensated", "Burst"),
    ("hacr_temporal_hold", "Hold"),
    ("temp_resampling", "Resamp."),
    ("hold_resample_w1", "Hold+RB"),
]
x = np.arange(len(arm_order))
w = 0.36
q_sum = json.load(open(STAGE_B["Qwen3-8B"] / "summary.json"))["arms"]
l_sum = json.load(open(STAGE_B["Llama-3.1-8B"] / "summary.json"))["arms"]
yq = [q_sum[k]["accuracy_primary"] * 100.0 for k, _ in arm_order]
yl = [l_sum[k]["accuracy_primary"] * 100.0 for k, _ in arm_order]

bq = axes[0].bar(x - w/2, yq, width=w, label="Qwen3-8B (n=400)", color=QWEN_COLOR, edgecolor="#222", lw=0.6)
bl = axes[0].bar(x + w/2, yl, width=w, label="Llama-3.1-8B (n=400)", color=LLAMA_COLOR, edgecolor="#222", lw=0.6)
for bars in (bq, bl):
    for b in bars:
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.6)
axes[0].set_xticks(x)
axes[0].set_xticklabels([lbl for _, lbl in arm_order])
axes[0].set_ylim(70, 105)
axes[0].set_ylabel("Primary Accuracy (%)")
axes[0].set_title("(a) Confirmatory Primary Accuracy (N=400, K=3)")
axes[0].legend(frameon=False, loc="upper right")
axes[0].grid(axis="y", linestyle=":", alpha=0.45)

contrasts_plot = [
    ("Burst - Clean", "burst_vs_clean"),
    ("Hold - Burst", "hold_vs_burst"),
    ("Hold+RB - Burst", "w1_vs_burst"),
]
xc = np.arange(len(contrasts_plot))
for offset, (m_key, m_label, color) in [(-0.14, ("qwen3-8b", "Qwen3-8B", QWEN_COLOR)), (0.14, ("llama-3.1-8b", "Llama-3.1-8B", LLAMA_COLOR))]:
    deltas, err_lo, err_hi = [], [], []
    for _, c_key in contrasts_plot:
        c = AGG["stage_b"][m_key]["contrasts"][c_key]
        deltas.append(c["delta_pp"])
        err_lo.append(c["delta_pp"] - c["ci95"][0])
        err_hi.append(c["ci95"][1] - c["delta_pp"])
    axes[1].errorbar(xc + offset, deltas, yerr=[err_lo, err_hi], fmt="o", color=color, capsize=4, markersize=6, lw=1.6, label=m_label)
    for xi, d in zip(xc + offset, deltas):
        axes[1].text(xi, d + (0.6 if d >= 0 else -1.1), f"{d:+.2f}", ha="center", va="bottom", fontsize=8.0, color=color, fontweight="bold")

axes[1].axhline(0.0, color="#222222", lw=0.9)
axes[1].axhline(2.0, color="#666666", lw=0.9, linestyle="--", label="+2.0 pp Post-Hoc Ref.")
axes[1].set_xticks(xc)
axes[1].set_xticklabels([lbl for lbl, _ in contrasts_plot])
axes[1].set_ylim(-8.5, 4.0)
axes[1].set_ylabel("Paired Accuracy Difference (pp)")
axes[1].set_title("(b) Paired Contrasts & 95% Bootstrap CIs")
axes[1].legend(frameon=False, loc="lower right")
axes[1].grid(axis="y", linestyle=":", alpha=0.45)

fig.tight_layout()
fig.savefig(OUT_DIR / "fig1_stage_b_null.pdf", bbox_inches="tight")
plt.close(fig)

# --- Figure 2: Post-Hoc Trajectory Resampling Illusion (Hold(s), Burst(s+1), Resample(s), Clean(s)) ---
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
models = [("qwen3-8b", "Qwen3-8B\n(158 wrong / 1,042 intact)"), ("llama-3.1-8b", "Llama-3.1-8B\n(239 wrong / 961 intact)")]
xm = np.arange(len(models))
w2 = 0.19

comps = [
    ("hold", "Temporal Hold(s)", "#F58518"),
    ("burst_next", "Burst(s+1) [no comp.]", QWEN_COLOR),
    ("resample_same", "Resample(s) [late only]", "#B279A2"),
    ("clean", "Clean(s) [no fault]", "#54A24B"),
]

for panel_idx, (metric_key, ci_key, ylabel, title, ylim) in enumerate([
    ("rescue_pct", "rescue_ci95", "Wrong -> Correct (%)", "(a) Apparent Rescue on Burst-Wrong Pairs", (0, 82)),
    ("collat_pct", "collat_ci95", "Correct -> Wrong (%)", "(b) Collateral Flip on Burst-Correct Pairs", (0, 17)),
]):
    for idx_c, (comp_key, comp_label, color) in enumerate(comps):
        vals, lo, hi = [], [], []
        for m_key, _ in models:
            if comp_key == "resample_same":
                t = REV["stage_b"][m_key]["temp_resampling_vs_burst_pairs"]["all"]
            else:
                t = AGG["stage_b"][m_key]["transitions"]["correct"]["all"][comp_key]
            v = t[metric_key]
            vals.append(v)
            lo.append(v - t[ci_key][0])
            hi.append(t[ci_key][1] - v)
        pos = xm + (idx_c - 1.5) * w2
        bars = axes[panel_idx].bar(pos, vals, width=w2, yerr=[lo, hi], capsize=2.5, label=comp_label, color=color, edgecolor="#222", lw=0.6)
        for b, v, h in zip(bars, vals, hi):
            axes[panel_idx].text(b.get_x() + b.get_width()/2, v + h + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0)
    axes[panel_idx].set_xticks(xm)
    axes[panel_idx].set_xticklabels([lbl for _, lbl in models])
    axes[panel_idx].set_ylabel(ylabel)
    axes[panel_idx].set_title(title)
    axes[panel_idx].set_ylim(*ylim)
    axes[panel_idx].legend(frameon=False, loc="upper left" if panel_idx == 1 else "upper right")
    axes[panel_idx].grid(axis="y", linestyle=":", alpha=0.45)

fig.tight_layout()
fig.savefig(OUT_DIR / "fig2_resampling_illusion.pdf", bbox_inches="tight")
plt.close(fig)

# --- Figure 3: Exploratory Gate 1 & Stage P9-A Feasibility Stop ---
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
g1_q = json.load(open(RUNS_DIR / "p26-paradox-pilot/20261117T171742Z_f7878372_paradox-qwen3-8b-gate1/summary.json"))["arms"]
g1_l = json.load(open(RUNS_DIR / "p26-paradox-pilot/20261117T194802Z_f7878372_paradox-llama-3-1-8b-gate1/summary.json"))["arms"]
g1_arms = [
    ("clean", "Clean"),
    ("burst_uncompensated", "Burst"),
    ("hacr_temporal_hold", "Hold"),
    ("coincidence_ema_hold", "Coinc.\nEMA"),
    ("token_agreement_fork", "Token\nFork"),
]
xg = np.arange(len(g1_arms))
wq = 0.35
yq = [g1_q[k]["accuracy_primary"] * 100.0 for k, _ in g1_arms]
yl = [g1_l[k]["accuracy_primary"] * 100.0 for k, _ in g1_arms]
bq = axes[0].bar(xg - wq/2, yq, width=wq, label="Qwen3-8B (n=50)", color=QWEN_COLOR, edgecolor="#222", lw=0.6)
bl = axes[0].bar(xg + wq/2, yl, width=wq, label="Llama-3.1-8B (n=50)", color=LLAMA_COLOR, edgecolor="#222", lw=0.6)
axes[0].set_xticks(xg); axes[0].set_xticklabels([l for _, l in g1_arms])
axes[0].set_ylim(60, 110)
axes[0].set_ylabel("Primary Accuracy (%)")
axes[0].set_title("(a) Exploratory Paradox Pilot (N=50, (6, 0.50))")
axes[0].legend(frameon=False, loc="upper right", ncol=2)
axes[0].grid(axis="y", linestyle=":", alpha=0.45)
for bars in (bq, bl):
    for b in bars:
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.6, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.6)

p9a_runs = [
    ("Qwen\n(6, 0.50)", RUNS_DIR / "p26-paradox-pilot/20261117T215801Z_92eac774_p9a-qwen3-8b-b6-f50/summary.json", QWEN_COLOR),
    ("Qwen\n(8, 0.50)", RUNS_DIR / "p26-paradox-pilot/20261117T223721Z_92eac774_p9a-qwen3-8b-b8-f50/summary.json", QWEN_COLOR),
    ("Qwen\n(8, 0.60)", RUNS_DIR / "p26-paradox-pilot/20261117T231502Z_92eac774_p9a-qwen3-8b-b8-f60/summary.json", "#54A24B"),
    ("Llama\n(8, 0.60)", RUNS_DIR / "p26-paradox-pilot/20261117T235555Z_92eac774_p9a-llama-3-1-8b-b8-f60/summary.json", LLAMA_COLOR),
]
headrooms = []
for _, path, _ in p9a_runs:
    arms = json.load(open(path))["arms"]
    headrooms.append((arms["clean"]["accuracy_primary"] - arms["burst_uncompensated"]["accuracy_primary"]) * 100.0)
bars_p9 = axes[1].bar(range(len(p9a_runs)), headrooms, color=[c for _, _, c in p9a_runs], width=0.52, edgecolor="#222", lw=0.6)
axes[1].axhline(8.0, color="#222222", linestyle="--", linewidth=1.0, label="Feasibility Gate (8.0 pp)")
axes[1].set_xticks(range(len(p9a_runs))); axes[1].set_xticklabels([l for l, _, _ in p9a_runs])
axes[1].set_ylim(0, 14.5)
axes[1].set_ylabel("Clean - Burst Headroom (pp)")
axes[1].set_title("(b) Dose-Escalation Feasibility Gate (N=50, T_max=768)")
axes[1].legend(frameon=False, loc="upper left")
axes[1].grid(axis="y", linestyle=":", alpha=0.45)
for b, h in zip(bars_p9, headrooms):
    axes[1].text(b.get_x() + b.get_width()/2, h + 0.35, f"{h:.2f} pp", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

fig.tight_layout()
fig.savefig(OUT_DIR / "fig3_gate1_and_dose_headroom.pdf", bbox_inches="tight")
plt.close(fig)

# --- Figure 4: Post-Hoc Compute-Accuracy Trade-Off (1x vs 3x Voting) + Paired Contrasts ---
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

arm_markers = [
    ("burst_uncompensated", "Burst", "o"),
    ("hacr_temporal_hold", "Hold", "s"),
    ("temp_resampling", "Resamp.", "^"),
    ("hold_resample_w1", "RB+Hold", "D"),
]

for m_key, m_label, color in [("qwen3-8b", "Qwen3-8B", QWEN_COLOR), ("llama-3.1-8b", "Llama-3.1-8B", LLAMA_COLOR)]:
    s = REV["stage_b"][m_key]
    clean_acc = s["single_1x"]["clean"]["acc_pct"]
    axes[0].axhline(clean_acc, color=color, linestyle="--", lw=1.0, alpha=0.75, label=f"{m_label} Clean 1x ({clean_acc:.2f}%)")
    # 1x arms (open markers)
    for idx_a, (arm_k, arm_lbl, mk) in enumerate(arm_markers):
        d1 = s["single_1x"][arm_k]
        y_err = [[d1["acc_pct"] - d1["ci95"][0]], [d1["ci95"][1] - d1["acc_pct"]]]
        axes[0].errorbar(
            d1["mean_fwd"] + (idx_a - 1.5) * 6.0, d1["acc_pct"], yerr=y_err,
            fmt=mk, mfc="white", mec=color, ecolor=color, capsize=2.5, markersize=6, lw=1.1,
            label=f"{m_label} 1x" if idx_a == 0 else None,
        )
        # 3x voting arms (filled markers)
        d3 = s["vote_3x"][arm_k]
        y_err3 = [[d3["acc_pct"] - d3["ci95"][0]], [d3["ci95"][1] - d3["acc_pct"]]]
        axes[0].errorbar(
            d3["mean_fwd_3x"] + (idx_a - 1.5) * 6.0, d3["acc_pct"], yerr=y_err3,
            fmt=mk, mfc=color, mec="#222", ecolor=color, capsize=2.5, markersize=6.5, lw=1.1,
            label=f"{m_label} 3x Vote" if idx_a == 0 else None,
        )

axes[0].set_xlabel("Mean Forward Passes per Item (Compute Proxy)")
axes[0].set_ylabel("Primary Accuracy (%) [95% CI]")
axes[0].set_title("(a) Post-Hoc Accuracy vs. Forward-Pass Budget")
axes[0].set_xlim(190, 890)
axes[0].set_ylim(74, 97)
axes[0].legend(frameon=False, loc="lower right", fontsize=7.5, ncol=2)
axes[0].grid(True, linestyle=":", alpha=0.45)

# Panel (b): Paired Forest Plot
forest_rows = [
    ("Hold 3x - Burst 3x", "hold3x_vs_burst3x"),
    ("Resamp. 3x - Burst 3x", "resampling3x_vs_burst3x"),
    ("RB+Hold 3x - Burst 3x", "w1_3x_vs_burst3x"),
    ("Burst 3x - RB+Hold 1x", "burst3x_vs_w1_1x"),
]
yf = np.arange(len(forest_rows))
for offset, (m_key, m_label, color) in [(0.14, ("qwen3-8b", "Qwen3-8B", QWEN_COLOR)), (-0.14, ("llama-3.1-8b", "Llama-3.1-8B", LLAMA_COLOR))]:
    deltas, lo, hi = [], [], []
    for _, c_key in forest_rows:
        c = REV["stage_b"][m_key]["vote_contrasts"][c_key]
        d = c["delta_pp"]
        deltas.append(d)
        lo.append(d - c["ci95"][0])
        hi.append(c["ci95"][1] - d)
    axes[1].errorbar(deltas, yf + offset, xerr=[lo, hi], fmt="o", color=color, capsize=3.5, markersize=6, lw=1.5, label=m_label)
    for d, yi in zip(deltas, yf + offset):
        axes[1].text(d, yi + 0.16, f"{d:+.2f}", ha="center", va="bottom", fontsize=7.5, color=color, fontweight="bold")

axes[1].axvline(0.0, color="#222222", lw=0.9, linestyle="-")
axes[1].set_yticks(yf)
axes[1].set_yticklabels([lbl for lbl, _ in forest_rows])
axes[1].set_xlabel("Paired Accuracy Difference (pp) [95% CI]")
axes[1].set_title("(b) Paired Voting Contrasts (Post-Hoc)")
axes[1].set_xlim(-3.5, 9.8)
axes[1].legend(frameon=False, loc="lower right")
axes[1].grid(axis="x", linestyle=":", alpha=0.45)

fig.tight_layout()
fig.savefig(OUT_DIR / "fig4_voting_compute_tradeoff.pdf", bbox_inches="tight")
plt.close(fig)
print("Regenerated 4 publication figures successfully.")
