# Paper 26 Experiment State Log (`STATE.md`)

Clean English summary of experimental gates, protocol locks, and run outcomes for Paper 26 (*Homeostatic KV Rollback*).

## Gate & Stage Summary

- **Pre-implementation Temporal Pilot (`B1`, 2026-11-12):** Measured upper-half attention activation staleness ($r_1 = \|z_t - z_{t-1}\|_2 / \|z_t\|_2$) on 50 clean GSM8K items per model (`Qwen3-8B`: median $r_1 = 0.685$, $r_1 \ge 1.0$ in $24.6\%$; `Llama-3.1-8B-Instruct`: median $r_1 = 0.677$, $r_1 \ge 1.0$ in $23.3\%$). Stop rule (`B1`) noted in `run_p26_b1_temporal_pilot.py`.
- **Gate 1 Exploratory 20-Arm Screening (`(4, 0.40)`, $N=50, K=3$, 2026-11-13 to 2026-11-14):**
  - `Qwen3-8B` (`20261113T135808Z_d71db335_gate1-qwen3-8b-gsm8k`): Clean 96.00%, Uncompensated burst 90.00% ($+6.00\text{ pp}$ headroom), Self-consistency ($3\times$) 95.33%; local single-pass operators clustered near burst (88.67%–92.00%).
  - `Llama-3.1-8B-Instruct` (`20261114T050428Z_d71db335_gate1-llama-3-1-8b-gsm8k`): Clean 80.00%, Uncompensated burst 72.67% ($+7.33\text{ pp}$ headroom), Self-consistency ($3\times$) 86.00%; local single-pass operators 74.00%–76.67%.
- **Etap 2a Dose Headroom Check (`N=50, K=3`, 2026-11-14):**
  - Dose `(6, 0.40)`: Qwen headroom $+3.33\text{ pp}$, Llama headroom $+2.67\text{ pp}$ (below 8.0 pp gate).
  - Dose `(6, 0.50)`: Qwen headroom $+8.67\text{ pp}$, Llama headroom $+8.00\text{ pp}$ (passed 8.0 pp feasibility gate on both models).
- **Gate 1 Etap 2b (`mini_pilot_9`, `(6, 0.50)`, $N=50, K=3$, 2026-11-14 to 2026-11-15):**
  - `w=5` KV rollback policy closed as null/negative on both models; protocol narrowed to `w=1` (`pilot_w1_7`).
- **Stage A MATH-500 Horizon Check (`N=50, K=3`, 2026-11-15 to 2026-11-16):**
  - At $T_{\max}=768$: Void due to clean truncation (30.0% Qwen, 22.0% Llama).
  - At $T_{\max}=2048$ on Qwen (`(6, 0.50)`): Clean 84.00% (2.0% trunc.), Burst 74.67% ($+9.33\text{ pp}$ headroom), Rollback+hold 74.67% (triggered on only 2/150 runs; replication halted).
- **Stage B Confirmatory Trial (`P8`, GSM8K `gate2`, $N=400, K=3$, `(6, 0.50)`, $T_{\max}=512$, `seed=42`, 2026-11-16 to 2026-11-17):**
  - Locked prior to launch at commit `f7878372` (`2026-11-16T09:33Z`); Qwen launched `09:35:39Z`.
  - `Qwen3-8B` (`20261116T093539Z_f7878372_p8b-qwen3-8b-gsm8k-gate2-n400`): Clean 91.75% (2.75% trunc. qualification), Burst 86.83%, Rollback+hold 87.00% ($+0.17\text{ pp}$, $p=0.8724$).
  - `Llama-3.1-8B-Instruct` (`20261117T031930Z_f7878372_p8b-llama-3-1-8b-gsm8k-gate2-n400`): Clean 81.50%, Burst 80.08%, Rollback+hold 79.17% ($-0.92\text{ pp}$, $p=0.2139$).
  - Joint `P8` verdict: **Negative** (no detectable gain; Llama point estimate $\le 0$).
- **Exploratory Paradox Pilot & Stage P9-A Feasibility Halt (`N=50, K=3`, 2026-11-17):**
  - Coincidence-gated EMA (`(6, 0.50)`): non-significant on Qwen ($+2.00\text{ pp}$, $p=0.654$) and Llama ($+5.33\text{ pp}$, $p=0.173$).
  - Dose-escalation gate (`T_max=768`): Qwen reached 11.33 pp at `(8, 0.60)` with 0.00% clean trunc.; Llama halted at `(8, 0.60)` (4.00 pp headroom $< 8.0\text{ pp}$, 4.00% clean trunc. $> 2\%$).
