# Supplementary Materials Guide (`p26_zenodo_archive.zip`)

This standalone replication archive accompanies the Round 2 Revision of *"No Confirmed Accuracy Gain from Local Temporal Compensation Under Position-Locked Attention-Head Dropout: A Pre-Specified Null on Qwen3-8B and a Resampling Pitfall"* (Big Data and Cognitive Computing, MDPI).

## Directory Overview

- `figures/` — Publication PDF figures (`fig1_stage_b_null.pdf`, `fig2_resampling_illusion.pdf`, `fig3_gate1_and_dose_headroom.pdf`, `fig4_voting_compute_tradeoff.pdf`) and generation script (`generate_figures.py`).
- `supporting/` — Versioned protocol specification (`protocol.md`), deterministic split manifests (`gsm8k_gate2_n400_ids.json`, `gsm8k_p9_splits.json`).
- `context/` — Clean English summaries of internal gate logs and protocol audits (`STATE.md`, `REVIEW.md`), including the commit `f7878372` verification prior to Stage B launch.
- `runners/` & `src/llmchem/` — Evaluation runners (`run_p26_hacr.py`, `run_p26_b1_temporal_pilot.py`, `run_p26_paradox_pilot.py`), GSM8K scorer (`battery/gsm8k.py`), and intervention modules (`homeostatic_kv_rollback.py`, `burst_head_mask.py`).
- `runs/` — Raw JSONL execution logs, manifests, summaries, frozen entropy-calibration artifacts (`calib_*.json`), paradox-pilot summaries (`runs/p26-paradox-pilot/`), and the pre-implementation temporal staleness pilot (`runs/p26-b1-temporal-pilot/`).
- `validation/` — Primary post-hoc script (`analyze_p26_posthoc.py`, `p26_posthoc_aggregate.json`, RNG seed `20261127`) and Round 1 revision analysis script (`analyze_p26_revision1.py`, `p26_revision1.json`, RNG seed `20261216`).
- `MANIFEST_SHA256.txt` — SHA-256 checksums for all files in the archive.

## Reproduction Commands (from extracted archive root)

```bash
python validation/analyze_p26_revision1.py
python figures/generate_figures.py
```
