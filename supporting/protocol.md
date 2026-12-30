# Paper 26 Pre-Registered Experimental & Algorithmic Protocol (`p26.P3` — Amended 2026-11-13)

> **Amendment Note (`p26.P2` $\to$ `p26.P3`):** Resolves remaining items **R1–R4** from Model B's partial `PRE_CODE_PASS` audit (`REVIEW.md`, 2026-11-13): sets `T_max = 512` (GSM8K) / `768` (MATH-500) with strict `score AND has_final_answer` primary accuracy (**R1**), unifies all four Stage 2 rollback arms under one loop with post-token entropy scoring (**R2**), clarifies detection/rollback roles and `self_consistency_3x` (**R3**), and registers five explicit claims with 3-way outcomes and a focused MATH-500 replication suite (**R4**).

---

## 1. Motivation, Fault Model & Editorial Design Requirements

Paper 26 targets *Neurocomputing* (Elsevier) and addresses three foundational requirements from prior Action Editor reviews (*Neural Networks*, *Neurocomputing*):

1. **Requirement A (Algorithmic & Theoretical Novelty):** Introduce a training-free runtime recovery algorithm (**HACR**) and formal KV-cache error propagation bounds (**Theorem 1**), paired with empirical KV-drift measurements.
2. **Requirement B (Exact Realized Dropout Budget Equality):** Eliminate the EOS-termination confound where realized head-token budgets ($\mathcal{B}_{\text{realized}}$) diverge from scheduled budgets ($\mathcal{B}_{\text{scheduled}}$).
3. **Requirement C (Multi-Realization Schedule Variance & Comprehensive Baselines):** Evaluate $K = 5$ independent stochastic schedule realizations per item and compare against published classical and runtime fault-tolerance/decoding baselines.

### 1.1 Physical Fault Model & Detection Interface
We model **transient hardware/runtime structural faults** (e.g., GPU tensor-core soft errors or transient attention-head stalls) that zero out a subset $\mathcal{M}_t^{(l)} \subset \{1, \dots, H\}$ of $m_t^{(l)}$ attention heads in deep layers $l \in [L/2, L)$ for a contiguous burst of $\Delta t = 3$ decode steps.
- **Stage 1 (`hacr_temporal_hold`):** Proactive zero-overhead compensation assuming hardware/kernel zero-slice telemetry ($\|z_t^{(l,h)}\|_2 = 0$ at `self_attn.o_proj` input).
- **Stage 2 (`hacr_full`):** Reactive recovery triggered by output predictive entropy $H(p_t) > \tau_H$, rolling back `past_key_values` by $w$ steps and activating Temporal Hold + counterfactual resampling over the re-decoded window.
- **Prior Structured Dropout Precedent:** **Scheduled DropHead** (Zhou et al., *Findings of EMNLP* 2020, `doi:10.18653/v1/2020.findings-emnlp.178`).

---

## 2. Exact Prefix-Window Budget Enforcement ($\Delta \mathcal{B}_{\text{realized}} \equiv 0$)

### 2.1 Indexing Convention, `EOS` Floor & Horizon (`p26.I1`, R1)
- **0-Based Decode-Pass Indexing:** The prefill pass (producing generated token 1) is **never masked**. Decode pass $j \in \{0, 1, \dots, L_{\text{prefix}} - 1\}$ consumes generated token $j+1$ and produces generated token $j+2$.
- **Prefix Injection Window:** All fault schedules are restricted strictly to decode passes $j \in W_{\text{inject}} = \{0, 1, \dots, 79\}$ ($L_{\text{prefix}} = 80$).
- **EOS Suppression Floor:** `min_new_tokens = 80` is enforced across all perturbed arms and `clean`. Token $81$ (produced by decode pass $j = 79$) is the earliest position where `EOS` may be emitted, guaranteeing all 80 decode passes execute on 100% of items (verified by `test_prefix_window_no_off_by_one_on_tiny_model`).
- **Horizon (`R1` Fix):** `T_max = 512` on GSM8K and `T_max = 768` on MATH-500 (targeting $\le 2\%$ clean truncation, matching Paper 22's `93.6%` clean GSM8K accuracy at `max_new_tokens = 512`).
- **Explicit Model Terminators & Batching:** `batch_size = 1`, no stop strings inside $W_{\text{inject}}$. Terminators: `Llama-3.1-8B-Instruct` (`<|eot_id|>`, `<|end_of_text|>`); `Qwen3-8B` (`<|im_end|>`, `<|endoftext|>`, `enable_thinking=False`).
- **Primary Scorer Hygiene (`R1` Fix):** Primary accuracy is strictly `correct = (score(text, item) > 0.0) and has_final_answer(text)`. Format failures count as incorrect. We also log `eos_suppressed_rate`, `truncation_rate`, and `answer_format_rate` per arm, plus `clean_free` (no `min_new_tokens` floor).

### 2.2 Pure-Function Injector & Three Budget Ledgers
- **Pure-Function Injector:** `apply_head_fault_and_compensation(..., abs_decode_pos=...)` takes the explicit 0-based decode position. Re-decoding during rollback executes **one token per forward pass (`seq_len == 1`)**.
- **Three Ledgers (Counted in Injector Before Compensation):**
  - `B_scheduled`: head-tokens in `schedule`.
  - `B_committed`: fault events in committed decode passes. **Hard Runtime Invariant:** `B_committed == B_scheduled` for every `(arm, item, seed)`.
  - `B_executed`: all fault events including discarded rollback passes (reported as overhead alongside `n_forward_passes`).

### 2.3 Constant Dose Across Seeds & Gate 1 Headroom Rule
Each schedule places a **fixed integer number of bursts** $N_{\text{bursts}} = 4$ of length $\Delta t = 3$ and $m = \text{round}(0.40 \cdot n_{\text{vuln}})$ heads per step, giving $\mathcal{B}_{\text{scheduled}} = 4 \times 3 \times m$ strictly constant across all $K$ seeds (`iid_matched`, `static_pruning_*`, and `attn_sublayer_drop` match this exact integer budget via stratification or floor+remainder allocation).
- **Gate 1 Headroom Rule:** Gate 1 ($N=50, K=3$) must achieve `clean - burst_uncompensated >= 8.0 pp` on GSM8K; if $< 8.0\text{ pp}$, step up along the pre-registered dose ladder: $(N_{\text{bursts}}=4, \alpha=0.40) \to (6, 0.40) \to (6, 0.50)$.

---

## 3. Proposed Algorithm: HACR

### 3.1 Empirical Foundation from B1 Kill-Pilot (`runs/p26-b1-temporal-pilot/`, $N=50$ each)
- **Temporal Continuity:** `Qwen3-8B` $r_1$ median `0.6850` (`75.4% < 1`), $r_2 = 0.8187$, $r_3 = 0.8718$; `Llama-3.1-8B-Instruct` $r_1$ median `0.6769` (`76.7% < 1`), $r_2 = 0.7841$, $r_3 = 0.8253$. Verdict: `KEEP_STAGE_1B`.
- **Norm Preservation ($p \in \{0, 0.5, 1\}$):** `p = 0.5` yields mean $\|\hat{u}\|/\|u\| = 1.0171$ (Qwen) and `1.0288` (Llama), whereas `p = 1.0` (`inverted_dropout`) over-amplifies to `1.3200` and `1.3351`.

### 3.2 Stage 1 Operators
- **`hacr_gain_only` (Ablation, $p=0.5$):** $\gamma_t^{(l)} = (H / (H - m_t^{(l)}))^{1/2}$ on active heads $\mathcal{A}_t^{(l)}$ (zero if $m_t^{(l)} = H$).
- **`hacr_temporal_hold` (Primary Stage 1):** $\gamma = 1.0$ on $\mathcal{A}_t^{(l)}$; $\tilde{z}_t^{(l,h)} = z_{\text{last\_unmasked}}^{(l,h)}$ ($\beta = 1.0$) on $\mathcal{M}_t^{(l)}$, seeded from prefill's last prompt token.

### 3.3 Unified Stage 2 Rollback Loop (`R2` Fix)
All four Stage 2 / resampling arms execute **one parameterized loop** `rollback_decode(w, C, use_stage1_on_rollback, always_on_stage1)` with trigger $H(p_t) > \tau_H$ for $k_{\text{consec}}$ steps, cooldown $c_{\text{cool}} = w$, max rollbacks $R_{\max} = 3$, and $C = 3$ candidates ($T = 0.7$, top-$p = 0.9$, deterministic RNG per `(item_id, seed, rollback_idx)`):
1. On trigger at decode pass $t$, truncate `past_key_values` to `abs_decode_pos = t - w` and clear committed ledger entries $\ge t - w + 1$.
2. For each candidate $c \in \{1, \dots, C\}$, re-decode $[t - w + 1, t]$ token-by-token (`seq_len == 1`) with the **exact same position-locked fault mask $\mathcal{M}_\tau^{(l)}$**, followed by **1 post-token evaluation pass** at $t+1$ to obtain $p_{t+1}^{(c)}$.
3. **Non-Degenerate Branch Selection (`R2`):** Select the candidate minimizing mean **post-token** predictive entropy $\frac{1}{w}\sum_{\tau=t-w+2}^{t+1} H(p_\tau^{(c)})$ (non-degenerate even at $w = 1$; the extra pass is counted in `n_forward_passes` and `B_executed`).

| Arm | `w` | `C` | `use_stage1_on_rollback` | `always_on_stage1` | Role |
|---|---|---|---|---|---|
| `temp_resampling` | `1` | `3` | `False` | `False` | Cache-less resampling baseline |
| `hold_resample_w1` | `1` | `3` | `True` | `True` | Always-on Hold + $w=1$ resampling control |
| `kvr_only` | `5` | `3` | `False` | `False` | KV-rollback without Stage 1 |
| **`hacr_full`** | `5` | `3` | `True` | `False` | **Primary full method (reactive Stage 1 + EG-KVR)** |

*(Plus `hacr_full_clean` false-trigger control on clean input, and `hacr_full_transient_oracle` labelled upper bound where fault clears on wall-clock re-decode.)*

---

## 4. Formal Theoretical Result (Assumptions, Lemmas, Theorem 1 & Corollary)

- **A1 (Fault Model):** Fixed arbitrary mask $\mathcal{M}_t^{(l)}$ of size $m$ (worst-case); uniform $\binom{H}{m}$ mask (Lemma 1).
- **A2 (Bounded Head Increments):** $\|z_t^{(l,h)} - z_{t-1}^{(l,h)}\|_2 \le \epsilon_{\text{step}}$ along the realized trajectory.
- **A3 (Local Lipschitz Blocks):** Each block $f^{(l)}$ is $L_l$-Lipschitz on the bounded set with RMSNorm input $\|x\|_2 \ge \rho_{\min} > 0$ (Kim et al., ICML 2021, `2006.04710`).
- **A4 (Prefix Agreement):** Unperturbed and perturbed runs share the same token prefix up to step $t$.
- **Lemma 1 (Single-Layer Output Error):** Exact expected zeroing error $\mathbb{E}[\|\tilde{u}_t^{(l)} - u_t^{(l)}\|_2^2] = \alpha \frac{H-m}{H-1} S + \alpha \frac{m-1}{H-1} \|u_t^{(l)}\|_2^2$ (linear in $\alpha$); Temporal Hold error at burst age $j$ is bounded by $m \, j \, \sigma_{\max} \, \epsilon_{\text{step}}$.
- **Lemma 2 (Cross-Layer Propagation):** Perturbations summed across all masked layers $l \in [L/2, L)$ propagate to residual streams and KV projections $(k_t^{(l')}, v_t^{(l')})$ for $l' > l$ only.
- **Lemma 3 (Cross-Time KV-Cache Propagation):** Future attention drift at $\tau > t$ is bounded by attention-mass-weighted value drift $\sum_{s \in \text{burst}} a_{\tau, s}^{(l')} \|\Delta v_s^{(l')}\|_2$ plus key-routing sensitivity.
- **Theorem 1 & Corollary 1:** Combines Lemmas 1–3 under A1–A4 (paired with empirical teacher-forced $\|\tilde{K}-K\|_F, \|\tilde{V}-V\|_F$ drift measurements) and links logit perturbation to token-flip immunity ($\Delta \text{logit}_t > 2 \|\Delta \text{logit}_t^{\text{pert}}\|_\infty$). *(Full inequalities to be verified before manuscript drafting per R6.)*

---

## 5. Comprehensive Baseline Hierarchy & Benchmark Scope

1. **Category 0 (Reference):** `clean_free`, `clean`, `burst_uncompensated`, `iid_matched` (stratified single-step head-token dropout matched to `burst_uncompensated` per stratum and total budget).
2. **Category 1 (Classical):** `static_pruning_random`, `static_pruning_ranked` (Michel et al. 2019 `1905.10650`; Voita et al. 2019 `1905.09418`), `inverted_dropout` ($p=1.0$, Srivastava et al. 2014), `attn_sublayer_drop` (Fan et al., ICLR 2020 `1909.11556`), `mean_fill`.
3. **Category 2 (Published Runtime & SOTA):** `ranger_clip` (Ranger, Chen et al., DSN 2021 `2003.13874`; FT-ClipAct, Hoang et al., DATE 2020 `1912.00941`), `self_consistency_3x` (Wang et al., ICLR 2023 `2203.11171`, 3-sample majority vote, $\sim 3\times$ compute baseline), `dola_decoding` (Chuang et al., ICLR 2024 `2309.03883`), `temp_resampling` ($w=1, C=3$).
4. **Category 3 (HACR & Controls):** `hacr_gain_only`, **`hacr_temporal_hold`**, `kvr_only`, `hold_resample_w1`, **`hacr_full`**, `hacr_full_clean`, `hacr_full_transient_oracle`.

- **Benchmark Scope (`R4` Decision):**
  - **GSM8K:** Full 19-arm suite ($N = 200 \times K = 5$ in Gate 2).
  - **MATH-500 (`HuggingFaceH4/MATH-500`, `test` split):** Focused 8-arm replication suite (`clean`, `burst_uncompensated`, `inverted_dropout`, `mean_fill`, `hacr_temporal_hold`, `kvr_only`, `temp_resampling`, `hacr_full`; $N = 200 \times K = 5$ in Gate 2), covering all 5 primary claims.

---

## 6. Registered Claims, Contrast Family & Statistical Protocol (`R4`)

- **Primary Test:** Monte Carlo sign-flip permutation test on item-level mean differences $d_i = \bar{y}_i^{(a)} - \bar{y}_i^{(b)}$ ($B = 10^5$ draws, $p = (b+1)/(B+1)$).
- **Confidence Intervals:** Item-level cluster bootstrap ($10^4$ draws, resampling items $i$ with all $K$ seeds intact).
- **Sensitivity & Variance Decomposition:** Per-contrast logistic mixed-effects model with by-item random slope (fallback: item-clustered logistic regression); report between-item vs. within-item variance and cross-seed flip-rate.
- **Primary Holm-Bonferroni Family ($\alpha = 0.05$, 5 claims $\times$ 2 models = 10 tests on GSM8K; separate 10-test replication family on MATH-500):**
  - **Outcome Rule (Margin $\Delta_{\min} = 2.0\text{ pp}$):** **Confirmed** if $p_{\text{holm}} < 0.05$ and $\text{CI}_{95,\text{low}} > 0$ and $\hat{\Delta} \ge 2.0\text{ pp}$; **Refuted** if $p_{\text{holm}} < 0.05$ and $\hat{\Delta} < 0$; **Inconclusive** otherwise.
  1. **C1:** `hacr_temporal_hold` vs. `burst_uncompensated`
  2. **C2a:** `hacr_temporal_hold` vs. `inverted_dropout`
  3. **C2b:** `hacr_temporal_hold` vs. `mean_fill`
  4. **C3:** `hacr_full` vs. `kvr_only`
  5. **C4:** `hacr_full` vs. `temp_resampling`
  *(Secondary diagnostics outside primary family: `hacr_full` vs. `hacr_temporal_hold`, `hacr_full` vs. `self_consistency_3x`, `hacr_full` vs. `ranger_clip`, `hacr_full` vs. `dola_decoding`, `clean` vs. `clean_free`.)*

---

## 7. Amendment `p26.P4` (2026-11-13 — Closing Conditions P1–P6)

> **Protocol Versioning Rule:** From `p26.P3` onward, `protocol.md` is append-only via dated amendment sections. All clauses below take precedence over earlier sections where they refine or restore parameters.

### P1. Clean Truncation Void Rule
- **Void Criterion:** Gate 1 (and the MATH-500 pilot) is **void** for any `(model, benchmark)` pair whose `clean` truncation rate at `T_max` exceeds `2.0%`. If void, `T_max` is raised (e.g., `512 -> 768 -> 1024`) and the pilot is re-run before Gate 2 lock.

### P2. Stage 2 Hyperparameter Rules, Active Gate & Closed $2 \times 2$ Design
- **Non-Accuracy-Tuned $\tau_H$ & $k_{\text{consec}}$:** Fix $k_{\text{consec}} = 2$. Set $\tau_H$ strictly from the **clean** Gate 1 pilot distribution as the $95\text{th}$ percentile (targeting $\le 5\%$ clean false-trigger rate, never tuned on burst accuracy).
- **Active Post-Window Gate:** The entropy gate remains active after $W_{\text{inject}}$ (`j >= 80`) so late KV corruption triggered by prefix bursts can still be rolled back.
- **Degenerate-Output Reporting:** Gate 1 reports the per-arm degenerate-output rate (repetition loops / non-terminating text) of committed candidates from raw outputs.
- **Closed $2 \times 2$ Design:** `hold_resample_w1` uses **reactive** Stage 1B (`always_on_stage1 = False`, `use_stage1_on_rollback = True`, `w = 1`), closing the exact $2 \times 2$ (`w in {1, 5}` $\times$ `use_stage1_on_rollback in {False, True}`). Optional `always_on_hold_resample_w5` (`always_on_stage1 = True`, `w = 5`) is logged only as a secondary diagnostic arm (total 20 arms on GSM8K).

### P3. Detection Story, `hacr_full` vs. `hacr_temporal_hold` Reading Rule & `self_consistency_3x`
- **Why `hacr_full` Leaves Hold Off on the First Pass:** Stage 2 models the setting where head-slice telemetry is only queried on demand (upon an entropy spike) or where uncompensated drift accumulates before detection. Because `hacr_temporal_hold` runs always-on at zero extra forward-pass cost when telemetry is available, `hacr_temporal_hold` is the direct competitor to `hacr_full`.
- **Registered Reading Rule (`hacr_full` vs. `hacr_temporal_hold`):** If `hacr_full` does not exceed `hacr_temporal_hold` by at least $\Delta_{\min} = 2.0\text{ pp}$ (with $p < 0.05$ and $\text{CI}_{95,\text{low}} > 0$) on a model, **Stage 1B (`hacr_temporal_hold`) is reported as the recommended method for that model and Stage 2 (`hacr_full`) is reported transparently as a negative/null incremental result**.
- **`self_consistency_3x` Specification:** 3 independent samples at $T = 0.7$, top-$p = 0.9$ under the **exact same burst mask**, scored by majority vote of extracted final answers (`score AND has_final_answer`); if all 3 answers are distinct, select the first valid-format answer (or sample 0 if none).

### P4. Four-Way Outcome Rule, Two-Model Combination, `clean` Margin & Dose-Ladder Stop
- **Four-Way Claim Outcomes ($\Delta_{\min} = 2.0\text{ pp}$):**
  - **Supported:** $p_{\text{holm}} < 0.05$, $\text{CI}_{95,\text{low}} > 0$, and $\hat{\Delta} \ge +2.0\text{ pp}$.
  - **Refuted:** $p_{\text{holm}} < 0.05$ and $\hat{\Delta} < 0$.
  - **No gain at the margin:** $\text{CI}_{95,\text{high}} < +2.0\text{ pp}$ (and not refuted).
  - **Inconclusive:** Otherwise.
- **Two-Model Combination Rule:** A primary claim is **Confirmed** for the paper only if it is *Supported* on **both** `Qwen3-8B` and `Llama-3.1-8B-Instruct`; if *Supported* on one model and *No gain* / *Inconclusive* on the other, it is reported as **Model-specific**.
- **`clean` vs. `clean_free` Margin:** The `min_new_tokens = 80` floor is valid if $|\text{Acc}(\text{clean}) - \text{Acc}(\text{clean\_free})| \le 2.0\text{ pp}$ on Gate 1.
- **Dose-Ladder Termination:** If `clean - burst_uncompensated < 8.0 pp` even at the top of the dose ladder $(N_{\text{bursts}} = 6, \alpha = 0.50)$, the benchmark/model is reported as **insufficient fault sensitivity** and not advanced to Confirmatory Gate 2.

### P5. MATH-500 Licence Verification & Pilot
- **Licence:** `HuggingFaceH4/MATH-500` (`test` split, 500 problems) is MIT-licensed on Hugging Face Hub (`mit`). No dataset files are committed to git.
- **MATH-500 Pilot:** Prior to Gate 2 lock, run a MATH-500 pilot ($N = 50$, `clean` and `burst_uncompensated`) verifying `T_max` ($\le 2\%$ clean truncation), scorer accuracy against raw outputs, and `>= 8.0 pp` headroom.

### P6. Restored Clauses from `p26.P2`
- **Disjoint Splits & Hyperparameter Freeze:** Gate 1 ($N = 50 \times K = 3$, seed `1000`) uses an item split **strictly disjoint** from Gate 2 ($N = 200 \times K = 5$, seed `42`). All hyperparameters ($\tau_H, k_{\text{consec}}, w$, clipping bounds) are frozen after Gate 1, with equal calibration/tuning budget (`N = 50` disjoint calibration split) for `mean_fill`, `static_pruning_ranked` (ranked by descending mean head $\ell_2$-norm on the calibration split), and `ranger_clip` (layer-wise $[q_{0.001}, q_{0.999}]$ activation bounds from the calibration split).
- **Schedule Pairing & Budget Details:** All compensation/control arms share the **identical** burst schedule for each `(item, seed)` (`min_gap = 4`). `static_pruning_*` and `attn_sublayer_drop` use exact floor+remainder allocation.
- **Pre-Gate-2 Power Simulation:** Run a Monte Carlo power simulation on Gate 1 pilot item-mean differences before locking Gate 2.

---

## 8. Amendment `p26.P5` (2026-11-13 — Closing G4 & G7)

### G4. Item-Level Calibration of $\tau_H$ & Frozen Calibration Artifact
- **Calibration Rule:** On the 50-item disjoint calibration split (`POOL_SPLIT_SEED = 20261113`, indices `[0..49]`) run at **full `T_max`** (`512` for GSM8K, `768` for MATH-500), compute for each clean item $i$ its maximum consecutive-$k_{\text{consec}}$ ($k_{\text{consec}} = 2$) predictive entropy:
  $$M_i = \max_t \min\big(H(p_{t-1}), \, H(p_t)\big).$$
- Set $\tau_H$ to the **$95\text{th}$ percentile of $\{M_i\}_{i=1}^{50}$**, guaranteeing an expected **$\le 5\%$ item-level clean false-trigger rate** (rather than a per-step exceedance rate).
- Freeze `tau_H`, `mean_state`, `ranked_heads`, and `clip_bounds` to disk (`--save-calib` during Gate 1, `--load-calib` during Gate 2) so hyperparameters never shift between Gate 1 and Gate 2.

### G7. MATH-500 Provenance, Licence Status & Scorer Rules
- **Provenance & Licence Note:** `HuggingFaceH4/MATH-500` (`test` split, 500 items) is a curated subset of the `test` split from OpenAI's `prm800k` repository. While the `openai/prm800k` repository carries an MIT Licence for its software/code, its README and Hugging Face Hub `cardData` metadata specify no explicit licence for the underlying MATH problem text. Used strictly offline for evaluation; no dataset files are committed to git.
- **Scorer Normalization:** `src/llmchem/battery/math500.py` normalizes `\dfrac`/`\tfrac` $\to$ `\frac`, strips display wrappers, and equates rational fractions (`a/b`, `\frac{a}{b}`) with their decimal values within `1e-6` (tested in `tests/battery/test_math500.py`).

### Honest Characterization of `ranger_clip` & `static_pruning_ranked`
- **`ranger_clip`:** Because zeroed head slices ($0.0$) lie inside $[q_{0.001}, q_{0.999}]$, `ranger_clip` cannot restore missing head energy directly and acts as a downstream activation-spike control (paired with `clean` / `hacr_full_clean` controls).
- **`static_pruning_ranked`:** Ranks vulnerable heads by descending calibration-split mean $\ell_2$-norm (`norm-ranked` static pruning), distinct from gradient/Taylor importance in Michel et al. (2019).

---

## 9. Amendment `p26.P6` (2026-11-14 — `G1R-calibration-v1` & Gate 1 Repeat Protocol)

Supersedes the $\tau_H$ calibration formula in `p26.P5` (`G4`) prospectively prior to the Gate 1 repeat (`(6, 0.40)` dose step) and MATH-500 pilot.

### `G1R-calibration-v1` ($\tau_H$ Calibration Rule)
1. **Split & Generation:** Exclusively on the fixed, disjoint 50-item clean calibration split (`POOL_SPLIT_SEED = 20261113`, indices `[0, 50)`), run clean greedy decoding to full `T_max` with the exact same EOS-floor (`prefix_len = 80`), terminator set, and model/prompt settings as evaluation.
2. **Step-Pair Statistic:** Compute predictive entropy $H_{i,j}$ from **raw logits** before EOS suppression, temperature, or top-$p$, including the prefill pass ($j = -1$) for $j = 0$. Skip terminal EOS decode passes where `rollback_decode` terminates before checking the gate. For each qualifying decode pass $j \ge 0$ ($k_{\text{consec}} = 2$), record:
   $$S_{i,j} = \min(H_{i, j-1}, H_{i,j}).$$
3. **Weighted Step Quantile ($q_{\text{step}}$):** Compute $q_{\text{step}}$ as the weighted empirical $99\text{th}$ percentile of all $\{S_{i,j}\}$, where each item $i$ has total weight $1/50$ split equally across its qualifying decode passes (operational target: $\le 1\%$ weighted clean step-pairs above $\tau_H$ on calibration).
4. **Window-Level Cap ($q_{\text{pre}}, q_{\text{post}}$):** Define $M_{i,\text{pre}} = \max(S_{i,j} : 0 \le j < 80)$ and $M_{i,\text{post}} = \max(S_{i,j} : j \ge 80)$, with empty-window maximum $= -\infty$. Compute $q_{\text{pre}}$ and $q_{\text{post}}$ as the unweighted empirical $90\text{th}$ percentiles of $\{M_{i,\text{pre}}\}$ and $\{M_{i,\text{post}}\}$ across the 50 items.
5. **Discrete Quantile & Final $\tau_H$:** Every quantile $Q_q$ in this rule is defined as the **smallest value with empirical CDF $\ge q$** (no interpolation). Freeze:
   $$\tau_H = \max(q_{\text{step}}, \, q_{\text{pre}}, \, q_{\text{post}}).$$
   Under strict `>` comparison, this bounds empirical clean calibration triggers to $\le 5/50$ items per window and $\le 10/50$ total. Gate remains active across the **full horizon** (`[0, 80)` and `>= 80`). `k=2`, `C=3`, `T=0.7`, `top_p=0.9`, `R_max=3`, `cooldown=w` remain frozen.
6. **Artifact & Provenance:** Save raw clean calibration traces, split IDs, `q_step`/`q_pre`/`q_post`/`tau_h`, empirical calibration rates, code/config hashes, and `mean_state`/`ranked_heads`/`clip_bounds`. Each `(model, benchmark, T_max)` requires its own calibration under this rule.

### Gate 1 Repeat & Diagnostic Exposure Criteria
- **Dose Escalation:** Per §2.3, since `(4, 0.40)` yielded `6.00 pp` (Qwen) and `7.33 pp` (Llama) `< 8.0 pp`, escalate to `(n_bursts=6, head_fraction=0.40)` (and `(6, 0.50)` if still `< 8.0 pp`).
- **Mini-Pilot Battery (`mini_pilot_9`, 1,050 records/model):** `clean_free`, `clean`, `hacr_full_clean` (`N=50` each) and `burst_uncompensated`, `hacr_temporal_hold`, `temp_resampling`, `kvr_only`, `hold_resample_w1`, `hacr_full` (`N=50, K=3` each).
- **Stage 2 Exposure Criteria (diagnostic):** Prefix rollback in $\ge 30/150$ (`20%`) fault runs, $\ge 10\text{ pp}$ activation excess over `hacr_full_clean`, $\ge 50\%$ of prefix rollbacks having their **re-decode window** $[\max(0, j - w + 1), j]$ intersect actually masked burst steps, clean false triggers $\le 5/50$ per window / $\le 10/50$ total, and `hacr_full_clean` point loss $\le 2\text{ pp}$ vs `clean`. Report item-cluster / paired uncertainty intervals (including for clean-control accuracy loss), qualifying step counts, forward-pass / executed-budget costs, and distinguish potential clean triggers on unperturbed calibration trajectories from actual post-rollback triggers. If unmet, STOP advancement of the current Stage 2 detector without post-hoc threshold tuning.

---

## 10. Amendment `p26.P7` (2026-11-15 — `w=1` Pivot & Prefix-Scoped Gate)

### Closure of `w=5` Thesis (`hacr_full`, `kvr_only`)
Following the Etap 2b (`mini_pilot_9`, GSM8K `gate1`, `N=50, K=3`, `(6, 0.50)`) audit (`REVIEW.md`, `p26-etap2b-results-audit`), the `w=5` KV rollback policy is **closed as a negative/null result**:
- Despite passing technical gates and Stage 2 burst exposure (`36%` / `42%` prefix rollback, `83.3%` / `100.0%` burst-window overlap), `hacr_full` (`w=5`) yielded `0.00 pp` (Qwen) and `-1.33 pp` (Llama) vs `hacr_temporal_hold`, `-4.00 pp` / `-1.33 pp` vs `hold_resample_w1` (`w=1`), and failed late-window clean specificity on `qwen3-8b` (`9/50 > 5/50`).
- `hacr_full` (`w=5`) and `kvr_only` (`w=5`) are retired from further GPU runs (`MATH-500` / `Gate 2`).

### New Preregistered Direction: `w=1` Stage-1-Gated Single-Step Rollback (`hold_resample_w1`)
- **Primary Candidate:** `hold_resample_w1` (`w=1`, `use_stage1_on_rollback=True`, `n_candidates=3`, `k_consec=2`, `max_rollbacks=3`, `cooldown=1`).
- **Prefix-Scoped Gate (`--gate-prefix-only`, `gate_max_pos = prefix_len = 80`):** Since burst perturbations occur strictly inside `[0, 80)` and unperturbed late-horizon triggers (`>= 80`) degraded clean specificity on `qwen3-8b` without improving recovery, the Stage 2 rollback gate is restricted to `0 <= pos < prefix_len` (`[0, 80)`).
- **Frozen Calibration:** `G1R-calibration-v1` remains unchanged (no post-hoc threshold tuning). GSM8K reuses the frozen `calib_*_gsm8k_g1r.pt` artifacts; MATH-500 calibrates once on `math500` `calib[0:50]` at `T_max=768` prior to `math500` `gate1`.
- **Compact 7-Arm Battery (`pilot_w1_7`):**
  1. `clean_free` (`N`, 1 seed)
  2. `clean` (`N`, 1 seed)
  3. `hold_resample_w1_clean` (`N`, 1 seed — clean specificity & no-harm control)
  4. `burst_uncompensated` (`N × K`)
  5. `hacr_temporal_hold` (`N × K` — Stage 1 alone)
  6. `temp_resampling` (`N × K` — `w=1` without Stage 1)
  7. `hold_resample_w1` (`N × K` — `w=1` with Stage 1, primary)
- **Two-Stage Evaluation & Decision Rules:**
  - **Stage A (`math500` `gate1`, `N=50, K=3`, `prefix_len=80`, `T_max=768` initially, `seed=1000`, `--gate-prefix-only`):**
    - Start at **`(n_bursts=4, head_fraction=0.40)`**. Verify `clean.truncation_rate <= 0.02` (`clean_truncation_void == False`), `|clean - clean_free| <= 2 pp`, `loop_equivalence_ok == True`, and `budget_mismatch_count == 0` before interpreting accuracy. If `clean.truncation_rate > 0.02`, raise `T_max` and **re-calibrate `G1R-calibration-v1` at the new `T_max`** before any `gate1` evaluation.
    - Select the **first** dose tier on `(4, 0.40) -> (6, 0.40) -> (6, 0.50)` achieving headroom `clean - burst_uncompensated >= 8.0 pp` (if `< 8.0 pp` at `(6, 0.50)`, STOP: `insufficient fault sensitivity`).
    - On that selected dose tier only, run `pilot_w1_7` (`750` records/model) and require: prefix RB `>= 30/150 (20%)`, `>= +10 pp` excess over `hold_resample_w1_clean`, `>= 50%` overlap of `{j}` with executed burst steps, `hold_resample_w1_clean` `[0, 80)` RB `<= 5/50` and accuracy loss `<= 2 pp` vs `clean`, and positive point-estimate gain `hold_resample_w1 > burst_uncompensated` and `hold_resample_w1 >= temp_resampling` on **both** models. If any criterion fails on the selected dose tier, **STOP** (do not escalate dose further to chase `w=1` accuracy or overlap). Report primary accuracy, paired/item-cluster 95% CIs, actual prefix trigger rate, and forward-pass/executed-budget costs (noting that zero late `>= 80` RB is enforced by `--gate-prefix-only` construction, not empirical population specificity).
  - **Stage B (Confirmatory `gsm8k` `gate2`, `N=200, K=3`, `T_max=512`, `prefix_len=80`, `(n_bursts=6, head_fraction=0.50)`, `burst_len=3`, `seed=42`, `--gate-prefix-only`, frozen `calib_*_gsm8k_g1r.pt`, `3,000` records/model):**
    - **Pre-Lock Power Gate:** After Stage A and prior to running or reading `gate2`, run a Monte Carlo power simulation verifying `>= 80%` power at `alpha=0.05` for `N=200, K=3` (escalating `K` or `N` only before running `gate2`, never post-hoc).
    - **Confirmation & Error-Control Rules (superseding P4's `w=5` / `+2 pp` margins for the `w=1` pivot while inheriting two-model replication and exact paired sign-flip `p`-values with `B = 10^5` from §6):**
      - *Primary Endpoint (`H_w1_primary`):* `hold_resample_w1 - burst_uncompensated > 0` tested per model (`alpha = 0.05`, two-sided paired sign-flip `B = 10^5` over `N=200` items, plus item-cluster bootstrap 95% CI). Declared **Supported** iff `p < 0.05` and point estimate `> 0` on **both** `qwen3-8b` and `llama-3.1-8b`, alongside `hold_resample_w1_clean` `[0, 80)` RB `<= 20/200 (10%)` and accuracy loss `<= 2 pp` vs `clean`; otherwise **Null/Negative**.
      - *Mechanistic Family (`H_w1_stage1`: `hold_resample_w1 - temp_resampling`; `H_w1_vs_hold`: `hold_resample_w1 - hacr_temporal_hold`):* Holm-Bonferroni corrected within each model (`alpha = 0.05`, 2 contrasts/model); each mechanistic claim is **Supported** iff `p_holm < 0.05` and point estimate `> 0` on **both** models. If `H_w1_primary` is Supported on both models while either mechanistic contrast fails `p_holm < 0.05` on both models, report overall recovery without claiming Stage 1 superiority over `temp_resampling` or `w=1` superiority over `hacr_temporal_hold`.

---

## 11. Amendment `p26.P8` (2026-11-16 — Stage A STOP, GSM8K-Scoped Stage B at `N=400`, and 3-Way Readout)

### Stage A (`math500` `gate1`) Outcome & Scope Restriction
- Stage A hit **STOP** per `p26.P7` on `qwen3-8b` (`T_max=2048`, `(6, 0.50)`): `hold_resample_w1` triggered in only `2/150` (`1.33%`) runs and yielded `+0.00 pp` over `burst_uncompensated` (`74.67%` vs `74.67%`), while `llama-3.1-8b` had only a void `T_max=768` run (`22%` clean truncation).
- MATH-500 is reported as a **negative result of the registered `G1R-calibration-v1` + `--gate-prefix-only` detector**, not as "unconfirmed".
- Stage B confirmation scope is **strictly narrowed to GSM8K** (updating the `p26.P7` sequence where Stage B followed Stage A).

### Stage B Configuration (`gsm8k` `gate2`, `N=400, K=3`)
- **Dataset & Disjoint Extension:** `benchmark = gsm8k`, `split = gate2`, `n_items = 400` (`6,000` records/model under `pilot_w1_7`). The base 300-item sample (`POOL_SPLIT_SEED = 20261113`: `calib[0:50]`, `gate1[50:100]`, `gate2[100:300]`) remains bit-for-bit unchanged; items `200..399` of `gate2` are drawn disjointly from the remaining `1,019` GSM8K test items using `POOL_SPLIT_SEED + 1` (`gsm8k_gate2_n400_ids.json`, tracked in git with SHA-256 hash).
- **Frozen Parameters:** `T_max=512`, `prefix_len=80`, `(n_bursts=6, burst_len=3, head_fraction=0.50)`, `K=3`, `seed=42`, `--gate-prefix-only`, frozen `--load-calib` (`calib_qwen3-8b_gsm8k_g1r.pt` and `calib_llama-3_1-8b_gsm8k_g1r.pt`), starting from a clean git checkout (`git_dirty=false`).
- **Pre-Lock Power Statement (without margin):** On `llama-3.1-8b` (`emp_sd = 18.86 pp` from Etap 2b), `N=400, K=3` provides **~80% power without margin** (`80.7%` analytical, `~80–81%` Monte Carlo sign-flip at `alpha=0.05`) for a `+2.67 pp` effect (`99.3%` for `+4.00 pp`), sensitive to higher true variance (`63%` if `sd = 23 pp`). On `qwen3-8b` (`4/50` discordant items in pilot), `99.9%` is not claimed as a general power estimate (power is `~79%` at `N=400` if true effect is `+1.33 pp`).
- **Single-Analysis Lock:** Evaluate **once** on all `N=400` items (`6,000` records/model) after completion; **no peeking** at contrasts after the first 200 items.

### Three-Way Readout Rule (Superseding Binary `Supported / Null-Negative` in `p26.P7`)
For `H_w1_primary` (`hold_resample_w1 - burst_uncompensated`, two-sided paired sign-flip `B = 10^5`, `alpha = 0.05`) and clean control (`hold_resample_w1_clean` `[0, 80)` RB `<= 40/400 (10%)` and accuracy loss `<= 2 pp` vs `clean`):
1. **Supported:** `p < 0.05` and point estimate `> 0` on **both** `qwen3-8b` and `llama-3.1-8b`, with clean specificity and no-harm satisfied on both models.
2. **Negative:** point estimate `<= 0` on either model (or clean-control specificity/no-harm failure).
3. **Inconclusive (`nierozstrzygnięte`):** positive point estimates on both models where at least one model has `p >= 0.05` (and clean controls pass).
Secondary mechanistic contrasts (`H_w1_stage1`, `H_w1_vs_hold`) retain per-model Holm-Bonferroni (`alpha = 0.05`, 2 tests/model).

---

## 12. Amendment `p26.P9` (2026-11-17 — Base-Rate / Iatrogenic Paradox & Coincidence-Gated EMA Hold)

### Scientific Framing (Two-Part Paper Structure)
- **Part I (Negative Record & Base-Rate / Iatrogenic Paradox):** Preserves the complete negative records from Etap 2b (`w=5`), Stage A (`MATH-500`), and Stage B (`GSM8K` `gate2` `N=400`, `Negative`), and formalizes the empirical finding across `12,000` Stage B fault trajectories: unconditional `hacr_temporal_hold` (`h(t-1)`) rescues `75.3%` (`61/81` Qwen) and `74.8%` (`80/107` Llama) of burst-broken runs, yet causes `6.0%` (`61/1020`) and `7.6%` (`66/871`) iatrogenic collateral damage on burst-intact runs, yielding `~0` net gain because intact trajectories outnumber broken ones by ~`10:1`.
- **Part II (Resolution via `coincidence_ema_hold`):** Replaces raw single-step `h(t-1)` with an exponential moving average (`ema_decay=0.85` over unmasked heads) gated by surviving-head cosine alignment `alpha = clamp(cos(z_surv, ema_surv), 0, 1)`, incurring **0 extra forward passes**.
  - Exploratory `gate1` (`N=50, K=3`, `(6, 0.50)`, `T_max=512`, `seed=1000`): `coincidence_ema_hold` beat both `burst_uncompensated` and `hacr_temporal_hold` on both models (`89.33%` vs `87.33%`/`86.00%` Qwen; `77.33%` vs `72.00%`/`74.67%` Llama, cutting Qwen collateral from `9.9%` to `6.1%` and raising Llama rescue from `50.0%` to `68.2%`), while `token_agreement_fork` (`-0.67 pp` / `+2.00 pp`) was retired.

### Disjoint Splits & Two-Stage Plan (`gsm8k`, `T_max=768`, `K=3`, `seed=2026`)
All `p26.P9` items are drawn disjointly from the remaining `819` GSM8K test items outside `calib[0:50]`, `gate1[50:100]`, and `gate2_n400[100:500]` (`P9_SPLIT_SEED = 20261118`, tracked in `supporting/gsm8k_p9_splits.json`, SHA-256 `a3fab4e7fe4139014c94c7a97bcb6a9f9b39dbd1f301f188f44cf455151866b1`):
1. **Stage P9-A (`p9_dose50`, `N=50, K=3`, `arms=headroom_2`, `T_max=768`):** Select the first dose tier on `(6, 0.50) -> (8, 0.50) -> (8, 0.60)` (`prefix_len=80, burst_len=3`) achieving `clean.truncation_rate <= 0.02` (`clean_truncation_void == False`) and headroom `clean - burst_uncompensated >= 8.0 pp` on **both** models (if `< 8.0 pp` even at `(8, 0.60)`, STOP: `insufficient fault sensitivity`).
2. **Stage P9-B (`p9_conf300`, `N=300, K=3`, `arms=paradox_p9_5`, `T_max=768`, `3,900` records/model at locked P9-A dose):**
   - Arms: `clean` (`300`), `burst_uncompensated` (`900`), `hacr_temporal_hold` (`900`), `ema_hold` (`900` — EMA `decay=0.85` without cosine gate, `alpha=1.0`), `coincidence_ema_hold` (`900` — primary candidate).
   - **Single-Analysis Lock & Three-Way Readout (`B = 10^5` two-sided paired sign-flip, `alpha = 0.05`):**
     - *Primary (`H_p9_primary`):* `coincidence_ema_hold - burst_uncompensated > 0`. **Supported** iff `p < 0.05` and point estimate `> 0` on **both** models (with `clean.truncation_rate <= 0.02` and `0` budget mismatches); **Negative** if point estimate `<= 0` on either model; **Inconclusive** if both `> 0` with at least one `p >= 0.05`.
     - *Mechanistic Ablations (`H_p9_vs_hold`: `coincidence_ema_hold - hacr_temporal_hold`; `H_p9_vs_ema`: `coincidence_ema_hold - ema_hold`):* Holm-Bonferroni corrected within each model (`alpha = 0.05`, 2 tests/model; `p_holm < 0.05` and `> 0` on both models required to claim that mechanistic advantage).
