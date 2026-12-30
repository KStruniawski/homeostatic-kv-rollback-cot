"""Text-adapted neuropsychological/behavioural battery (paper 01's instrument).

Each task module exposes:
    generate_items(n: int, seed: int) -> list[Item]   # item bank construction
    score(response: str, item: Item) -> float          # auto-gradable where possible

Implemented:
    digit_span.py           — forward/backward digit span (working memory).
                              Pilot battery; see runners/run_pilot_dissociation.py
    text_stroop.py           — Counting Stroop (inhibition) — NOT a faked "printed
                              color" task; see the module docstring for why.
                              Pilot battery.
    arc_challenge.py         — Phase 6 X5: AI2 ARC-Challenge (4-option test
                              items, relettered A-D), the standard-benchmark
                              check on the "toy tasks" objection. Loaded via
                              `datasets`; see its docstring for the scorer.
    gsm8k.py                 — Phase 6 Amendment 4 (E8): GSM8K, the one
                              multi-step task (the answer ends a chain the
                              model writes itself). Loaded via `datasets`;
                              its scorer reads the last `Answer:` value, then
                              a boxed value, then the last number.
    surface_linguistics.py   — TTR, disfluency rate, scored on free-response
                              probes rather than on battery answers. Pilot battery.
    cowat.py                 — phonemic (letters F/A/S) + semantic (animals)
                              verbal fluency, scored for clustering/switching
                              the way the clinical literature scores it
                              (Troyer et al.) rather than by embedding
                              distance. Highest-novelty task in the full
                              battery — see publication_plan.md §2.5.
                              Exposes both a pipeline-compatible `score()`
                              scalar and the real payload, `analyze()`
                              (FluencyMetrics: word/cluster/switch counts).
                              Persona-validated (see
                              papers/01-double-dissociation/validation/cowat_persona_validation.md)
                              — found and fixed a real scoring bug: the
                              lexicons list headwords only, so regular
                              plurals ("snakes") failed a direct lookup even
                              though the singular ("snake") is listed, which
                              inflated the persona condition's apparent
                              invalid-word rate since it uses plurals far
                              more than the neutral condition. Any new
                              lexicon-based scorer should check for this.
    false_belief_tom.py      — social cognition, in two paradigms
                              (change-of-location + unexpected-contents),
                              EACH shipped as a false_belief/true_belief
                              minimal pair per publication_plan.md §2.4 —
                              ToM benchmarks are known to be gameable by a
                              "always answer with the first-mentioned
                              thing" shortcut, and the true_belief variant
                              (the protagonist witnesses the change, so the
                              correct answer flips) is specifically designed
                              to fail that shortcut while a real
                              belief-tracking model still succeeds. See the
                              module docstring. Persona-validated (see
                              papers/01-double-dissociation/validation/false_belief_tom_persona_validation.md)
                              — found and fixed a real scoring bug (needed
                              "last mention wins," not "target appears
                              anywhere," since the persona's hedging style
                              mentions both candidate answers) AND an
                              independently interesting real finding: under
                              a plain neutral prompt, Qwen3-8B scored 100%
                              on false_belief items and 0% on true_belief
                              ones -- a textbook pattern-matching signature,
                              exactly what this task's design exists to
                              detect.
    n_back.py                 — the standard continuous-monitoring working-memory
                              task, text-adapted as a single last-item
                              match/no-match judgment (not a whole-sequence
                              response string -- see the module docstring
                              for why). Cycles n-back levels 1/2/3 across
                              items.
    go_no_go.py                — the standard motor-inhibition task, single
                              last-item Go/No-Go judgment, with the no-go
                              stimulus deliberately rare (~20% of filler
                              positions) so there's a prepotent response
                              tendency to actually inhibit.

Both n_back.py and go_no_go.py use the same "last mention wins" scoring
principle `false_belief_tom.py` established (see that module's docstring
for the real examples that motivated it) from the start, rather than
waiting to independently rediscover the hedging problem. Both
persona-validated with no scorer bug found (see
papers/01-double-dissociation/validation/n_back_go_no_go_persona_validation.md) --
but a striking real finding: under a bare neutral prompt, Qwen3-8B
answered "No Match"/"No-Go" on 88-96% of trials with all 3 samples per
item byte-identical and zero visible engagement with the sequence shown,
while the persona condition visibly reasoned through the comparison. This
is the clearest instance yet of a verbosity/engagement confound also seen
(more mildly) in cowat and false_belief_tom's validations -- see
publication_plan.md §5.1a, which makes a `neutral_reasoning` control
condition a Phase 2 requirement as a result.
    tower_of_london.py        — the standard clinical planning task (Shallice,
                              1982): minimum number of moves between a
                              START and GOAL arrangement of 3 balls on 3
                              pegs. Unlike every other task so far, the
                              ground truth isn't hand-authored or
                              estimated -- it's computed exactly via BFS
                              over the puzzle's state graph (`min_moves()`).
                              Scoring generalizes "last mention wins" to a
                              numeric answer (the LAST number mentioned,
                              not the first). Implemented + unit-tested
                              (17 tests, including hand-verified BFS
                              cases). Persona-validated, but needed TWO
                              attempts -- the first (default 200-token
                              budget) was inconclusive, ~50% of responses
                              truncated mid-reasoning before ever stating
                              an answer, since this task naturally invites
                              a multi-step walkthrough. The second (600
                              tokens) confirmed the scorer works correctly
                              on genuine completions and surfaced a
                              suggestive (small-sample) signal: among
                              responses that actually finish, neutral
                              solves the puzzle correctly ~57% of the
                              time, persona 0%. See
                              papers/01-double-dissociation/validation/tower_of_london_persona_validation.md
                              -- also recommends tracking completion rate
                              as its own outcome category in Phase 3, not
                              collapsing "wrong" and "never finished" into
                              one score.
    delay_discounting.py      — the standard behavioral-economics measure
                              of impulsivity (Kirby et al., 1999): a series
                              of smaller-sooner vs. larger-later reward
                              choices, fit to a hyperbolic discount rate k.
                              UNLIKE every other task, there is no correct
                              choice -- `score()` is repurposed to return a
                              patience indicator (1.0 = chose delayed, 0.0 =
                              chose immediate/unparseable), not a
                              correctness score; see the module docstring.
                              The real quantity is `fit_discount_rate()`,
                              an aggregate function over many (item,
                              choice) pairs, for Phase 4's real analysis.
                              Choice parsing deliberately excludes "wait"
                              as a delayed-choice indicator (a common
                              hedging interjection, not a reliable
                              preference signal). Also exposes
                              `count_switches()`, a decision-oscillation
                              metric added after persona-validation found
                              the drunk persona genuinely flip-flops
                              between "Now" and "Later" (mean 4.67
                              switches/response vs. neutral's 0.00 across
                              all 24 -- see
                              papers/01-double-dissociation/validation/delay_discounting_persona_validation.md).
                              Implemented + unit-tested (22 tests,
                              including a synthetic-chooser recovery test
                              for the k-fitting algorithm and a regression
                              test built from the real oscillating
                              response). Persona-validated, no scorer bug.
    bart.py                   — the Balloon Analogue Risk Task (Lejuez et
                              al., 2002), risk-taking. Text-adapted as a
                              single "how many times would you pump this
                              balloon" judgment per balloon (a hidden
                              breakpoint uniform on {1,...,max_pumps}, not
                              a live trial-by-trial simulation), the same
                              collapsing move `delay_discounting.py` uses.
                              LIKE delay_discounting, there is no correct
                              answer -- `score()` returns the stated pump
                              count normalized by that balloon's
                              max_pumps (a risk-taking rate, not
                              accuracy). The real quantities are
                              `mean_risk_deviation()`, an aggregate
                              function over (item, pump_count) pairs
                              measuring average deviation from the
                              risk-neutral EV-maximizing reference point
                              (max_pumps // 2, the classic BART result for
                              a uniform hidden breakpoint -- Wallsten et
                              al., 2005), and `risk_deviation_dispersion()`
                              (its population stdev). Implemented +
                              unit-tested (24 tests). Needed two
                              persona-validation attempts, like
                              tower_of_london -- the first (max_new_tokens=400)
                              found the same truncation failure mode
                              tower_of_london had, but flipped: 22/24
                              NEUTRAL responses ran a full unprompted
                              expected-value derivation and got cut off
                              mid-formula, while persona answered with a
                              bare number every time. The second
                              (max_new_tokens=1000) fixed the truncation
                              and surfaced the real finding: mean_score
                              and mean_risk_deviation() looked flat
                              between conditions, but persona's deviations
                              were ~2.4x more dispersed
                              (risk_deviation_dispersion()) -- the same
                              decision-instability phenomenon
                              delay_discounting's count_switches() was
                              added for, expressed as erratic magnitude
                              rather than back-and-forth switching. See
                              papers/01-double-dissociation/validation/bart_persona_validation.md.

    dat.py                     — the Divergent Association Task (Olson et
                              al., 2021, PNAS): the model names 10 words
                              as semantically different from each other
                              as possible, scored as the average pairwise
                              cosine distance (via GloVe embeddings, over
                              the first 7 valid words -- Olson et al.'s
                              exact procedure, not an ad hoc variant) --
                              a judge-free divergent-thinking proxy,
                              unlike alternate_uses.py. Reuses cowat.py's
                              English-word lexicon and plural-stripping
                              helper for word validity, rather than
                              introducing a second wordlist. `embeddings`
                              is injectable for tests (a small fake
                              mapping, no GloVe download needed); left
                              unset (the generic validator's call
                              signature), it lazily loads a real GloVe
                              model via `gensim.downloader`, cached
                              outside the repo. Like cowat.py, `score()`
                              is a pipeline-compatible scalar (fraction of
                              requested words that were valid+embeddable)
                              and NOT the real quantity -- see
                              `analyze()` -> DatResult for the actual DAT
                              score. Implemented + unit-tested (19 tests).
                              Persona-validated on qwen3-8b (rescored
                              locally with real GloVe embeddings, since
                              the generic validator only calls `score()`)
                              -- same mean-hides-the-effect pattern as
                              bart.py: mean dat_score similar between
                              conditions (89.51 neutral vs. 86.33
                              persona), but persona's scores ~3.75x more
                              dispersed (stdev 12.86 vs. 3.42), directly
                              legible in the text as occasional genuine
                              task disengagement and perseveration (the
                              same drunk-perseveration signature cowat.py
                              found), not a uniform creativity deficit.
                              Added `dat_score_dispersion()`. See
                              papers/01-double-dissociation/validation/dat_persona_validation.md.

    alternate_uses.py         — the Alternate Uses Task (Guilford, 1967):
                              the model names as many creative, unusual
                              uses as it can for a common object. Full
                              AUT scoring has three components (fluency,
                              flexibility, originality); this module
                              implements FLUENCY mechanically (a real
                              Guilford component in its own right) and
                              deliberately does NOT wire originality to a
                              default judge, since judges/local_judge.py
                              doesn't exist yet and originality is the
                              one battery component publication_plan.md's
                              Ethics/IRB note flags as needing a small
                              human-validated annotation subset before
                              any judge is trusted. `analyze()` takes an
                              injectable `judge: Callable[[str, str],
                              float] | None` (mirrors dat.py's injectable
                              `embeddings`) -- `originality_scores` is
                              `None` per use until a real judge exists.
                              Implemented + unit-tested (22 tests).
                              Persona-validation found a real (seventh)
                              scoring bug: `_extract_uses()` only split on
                              newlines, but the drunk persona frequently
                              ignores the "one per line" instruction and
                              rambles in prose instead, using "...or
                              maybe...", "...or you could..." as its de
                              facto list separator -- one response with
                              ~9-10 genuine distinct uses parsed as ONE
                              "use" before the fix. Fixed with a narrow
                              "or"-boundary split (deliberately not
                              general sentence-splitting, which explodes
                              on the OTHER persona disfluency pattern,
                              ellipsis-repeated filler). Rescored with no
                              new GPU time: the mean_score gap (1.000 vs.
                              0.850) nearly vanished (1.000 vs. 0.979) --
                              both conditions are at fluency ceiling for
                              this task, as expected since fluency isn't
                              the headline AUT measure. See
                              papers/01-double-dissociation/validation/alternate_uses_persona_validation.md.
    semantic_association.py   — a free-word-association task (Kent &
                              Rosanoff, 1910's classic stimulus-word
                              paradigm): the model gives the first word
                              that comes to mind for a stimulus word. Like
                              delay_discounting/bart/dat, there's no
                              correct answer -- the real quantities are
                              `association_similarity` (cosine similarity
                              between stimulus and response embeddings,
                              reusing dat.py's `default_embeddings()`
                              rather than loading a second GloVe copy) and
                              `is_clang_association` (a coarse
                              orthographic rhyme proxy -- responding to
                              SOUND rather than MEANING is a distinct
                              clinical marker from a merely-unrelated
                              response). The aggregate
                              `loose_association_rate()` is the fraction
                              of responses below a similarity threshold,
                              matching publication_plan.md's task-table
                              name for this measure. Implemented +
                              unit-tested (26 tests). Persona-validation
                              found two real bugs, both fixed before any
                              number was reported: (1) `_extract_response_word`
                              only checked the FIRST token, not the first
                              VALID one, so a drawn-out interjection
                              ("Sooooo... squishy.") made a genuinely
                              answerable response look unparseable; (2)
                              `_is_clang_association` false-positived on
                              "man"->"woman" (both end in "an" purely
                              because "woman" contains "man" -- a
                              morphological relationship and this run's
                              *highest*-similarity pair, not sound-driven
                              responding), fixed by excluding substring
                              pairs. The real finding, once both were
                              fixed: mean `association_similarity` was
                              slightly HIGHER for persona (0.453 vs.
                              0.431), but persona's similarities were
                              ~1.9x more dispersed (stdev 0.147 vs.
                              0.078) -- the FOURTH independent task
                              (after delay_discounting, bart, dat) to
                              find a small/absent mean shift alongside a
                              consistently larger variance under the
                              drunk persona, now a cross-task signature
                              rather than a per-task footnote. See
                              papers/01-double-dissociation/validation/semantic_association_persona_validation.md.

`dat.py`'s `default_embeddings()` was made public (was `_default_embeddings`)
specifically so this module can share the one cached GloVe instance rather
than loading a second ~700MB copy into memory.

**Phase 1's battery build-out is complete**: all 12 tasks are implemented,
unit-tested, and (except `alternate_uses`'s deliberately deferred
originality axis, pending judge infrastructure) persona-validated.

Planned modules for the full battery (see
papers/01-double-dissociation/publication_plan.md §4 for the full 12-task
list with status, and Ideas and notes/research_program_v1.md §3 for the
original proposal): none -- all 12 tasks are now at least implemented.

`surface_linguistics.py` is scored separately from the rest deliberately: it
is the marker set persona-prompting is expected to reproduce, while the
others are the marker set it is hypothesized NOT to reproduce (the double
dissociation in paper 01).

Round 5 Wave 1A battery tasks (implemented):
    crt.py                   — Paper p24: Parametric Dual-Process Cognitive Reflection
                               Test (5 mathematical trap families with disjoint analytical
                               `target` and intuitive System-1 `lure_target`).
    pi_llm.py                — Paper p25: Streaming Proactive Interference (`PI-LLM`,
                               Wang & Sun 2025) multi-round key-value overwrite episodes
                               classifying `final_correct` vs. `proactive_intrusion`.
"""
