"""llmchem — shared library for the LLM Brain Mimicry via Chemicals research program.

Submodules:
    interventions  — the "drug cabinet": content-free perturbations of inference
                      (sampling entropy, attention gain, residual noise, KV decay,
                      disinhibition, steering vectors). See papers/01, papers/02.
    battery        — text-adapted neuropsychological/behavioural tasks used to
                      score any intervention (working memory, inhibition, fluency,
                      planning, divergent thinking, risk, social cognition).
    models         — thin wrappers for loading/serving local models
                      (HF transformers, TransformerLens, vLLM) behind one interface.
    analysis       — dose-response fitting, clustering, RSA, isobologram analysis.
    judges         — local-LLM-as-judge scoring utilities.
    utils          — run management, seeding, config loading, logging.

See docs/file_index.md for how this package relates to papers/ and runners/.
"""

__version__ = "0.1.0"
