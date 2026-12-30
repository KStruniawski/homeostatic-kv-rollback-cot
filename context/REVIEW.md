# Paper 26 Audit & Review Log (`REVIEW.md`)

Clean English summary of internal protocol audits, stop rules, and pre-run verification checks for Paper 26.

## Audit History

1. **`B1` Pre-Implementation Temporal Pilot Stop Rule:**
   - Evaluated upper-half attention staleness $r_1 = \|z_t - z_{t-1}\|_2 / \|z_t\|_2$ on 50 clean GSM8K items per model (`Qwen3-8B` median $0.685$, `Llama-3.1-8B-Instruct` median $0.677$; $r_1 \ge 1.0$ in $24.6\%$ and $23.3\%$ of head-steps).
   - High staleness motivated testing entropy-gated KV rollback alongside temporal hold (`run_p26_b1_temporal_pilot.py`).

2. **Pre-Code Audit (`p26.P2 -> p26.P3`, `R1-R4`, 2026-11-13):**
   - **R1:** Set $T_{\max}=512$ (GSM8K) / $768$ (MATH-500) and enforced strict primary accuracy (`score AND has_final_answer`).
   - **R2:** Unified all Stage 2 rollback arms under a single inference loop with post-token entropy scoring.
   - **R3:** Clarified detection/rollback roles and `self_consistency_3x` baseline configuration.
   - **R4:** Registered explicit per-arm contrasts and three-way readout structure.

3. **Etap 2b Audit (`p26-etap2b-results-audit`, `(6, 0.50)`, 2026-11-14 to 2026-11-15):**
   - Closed `w=5` KV rollback as null/negative on both models; retained `w=1` (`pilot_w1_7`) for Stage B confirmatory testing.

4. **Pre-GPU Pass for Stage B (`p26.P8`, commit `f7878372`, 2026-11-16):**
   - Verified disjoint 400-item GSM8K `gate2` split (`gsm8k_gate2_n400_ids.json`, hash `18fb8c62...`, 200 base items + 200 items sampled with seed `20261114`).
   - Verified frozen calibration artifacts (`calib_*_gsm8k_g1r.pt`), `--gate-prefix-only` flag, `seed=42`, $T_{\max}=512$, and all unit tests passing prior to Stage B launch.
   - Confirmed three-way `P8` decision rule (`Supported` / `Negative` if point estimate $\le 0$ on either model / `Inconclusive`).
