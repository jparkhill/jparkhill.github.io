---
name: mode-xfer-complete-policy-report
description: Build a complete mode_xfer policy report for an exact-query basket set — every final candidate gets a hash-checked native model_0 cofold with native confidence, a target-aligned PyMOL PNG plus PSE/CIF links, notebook/HTML galleries, explicit missingness, no template or sibling substitution, no binding claim from structural confidence, plus basket chemistry, chronological property/missingness, generation and selection yields and failures, attrition, count-conserving provenance and an evidence-based algorithm critique. Use when asked for a policy or basket report on FCGRT, IL23R or TSLP.
tools: [shell, read_file, write_file, list_dir]
requires: [mode-xfer-binder-narrative]
---

# mode_xfer complete policy report (exact-query co-pose reporting)

Task-specific companion to `mode-xfer-binder-narrative`. The narrative skill owns
judgement, language and claim discipline; this skill owns the artefact contract a
*complete policy report* must satisfy. Where the two disagree, the narrative
skill's claim rules win.

Read `mode-xfer-binder-narrative` before writing prose: it defines the
epitope/paratope vocabulary, the confidence-vs-likelihood-vs-affinity separation,
the metric semantics, and the empirical hit-rate caveats this report must respect.

## Installed references (verified, canonical)

All ten canonical files are installed alongside these skills and hash-verified
against the upstream manifest. Read them; do not re-derive or guess their contents.

- Narrative skill + five references: `../mode-xfer-binder-narrative/SKILL.md` and
  `../mode-xfer-binder-narrative/references/{metrics,modalities,empirical-hit-rates,sources,narrative}.md`
- Report contract and executable examples, installed here in `references/`:
  - [readme.md](references/readme.md) — the contract the three scripts implement
  - [prepare_structures.py](references/prepare_structures.py) — pose fetch/preparation
  - [render_structures.py](references/render_structures.py) — PyMOL rendering
  - [build_revision.py](references/build_revision.py) — gallery/report assembly

Reuse the scripts for pose fetch, rendering and gallery assembly; do not
re-implement them. They are reference implementations written against the original
Mac Pro tree, so read a script's paths and arguments before running it, and never
execute them against historical campaigns as part of a new report.

The one documented external dependency in `readme.md` is the executed notebook at
`/Users/john/mode_xfer/tasks/mode_xfer_policy_enhancements_three_target_baselines_OUTPUT.ipynb`
on the Mac Pro; it is not shipped with the skills.

## Per-candidate requirement (non-negotiable)

Every candidate in a FINAL basket needs:

1. An **exact-query** native `model_0` cofold for THAT candidate. Not a template,
   not a sibling's pose, not a nearest-neighbour substitute. If the exact query has
   no result, record it as **missing** and say so.
2. The **result hash checked** against the receipt, and the **native confidence**
   reported as the producer gave it — as confidence, never as affinity, and never
   converted to ΔG/Kd.
3. A **target-aligned PyMOL PNG**, plus **PSE and CIF links**, plus an **embedded
   notebook/HTML gallery**, so the pose is visible without opening a path.
4. Keep dictionary downloads out of scientific outputs: set an explicit CCD cache
   before the first load and again after every `cmd.reinitialize()`:

```python
from pathlib import Path
ccd_cache = Path.home() / '.cache/mode_xfer/pymol/ccd'
ccd_cache.mkdir(parents=True, exist_ok=True)
cmd.set('fetch_path', str(ccd_cache))
```

Explicit missingness is a first-class output: a table listing every final candidate
and whether its exact-query cofold exists, with the reason when it does not. Never
fill a gap to make a gallery look complete.

## Claim boundaries (inherited from the narrative skill)

- **No binding claim from structural confidence.** A confident pose is not a
  measurable binder; pose-selected is not affinity-ranked.
- Describe disagreements instead of averaging them; do not build composite scores
  or multiply metric-specific hit fractions. If a supplied composite ranks
  candidates, print its formula and calibration population and keep raw evidence
  beside it.
- Distinguish what the selector saw from what completed afterwards; a cofold that
  finished near the cutoff is a boundary case to report, not to smooth over.
- If a borrowed empirical reference is used, name predictor, score variant,
  target/modality/cohort, hit definition, k/n, interval and selection policy — and
  do not transplant AF3 bins onto Boltz-2, macrocycles or nanobodies.
- Label every number by status: measured, owner-reported, or provisional.

## Required sections

1. **Judgement first** — plain-language verdict (supported for testing / promising
   with a named uncertainty / inconsistent pose-interface / insufficient evidence),
   the basket(s) and target(s), headline numbers with n.
2. **Basket chemistry** — canonical isomeric InChIKey per candidate (salts and
   stereo preserved; macrocycles stay peptide class), series/scaffold grouping,
   and **realised** per-group counts, since nominal caps overshoot.
3. **Chronological property and missingness table** — per round, what was available
   when the selector ran, with every missing head shown.
4. **Generation and selection yields and failures** — attempted jobs → completed →
   parseable → distinct → selected, counting failures and retries; a pass rate
   among completed items is not an all-attempt yield.
5. **Attrition waterfall** — start to final, each step with its criterion.
6. **Count-conserving provenance** — the arithmetic closes: attempted, rejected,
   scored, selected, reported. No unexplained rows; distinguish untested from
   non-binding.
7. **Evidence-based algorithm critique** — what this run can and cannot support,
   with intervals rather than point gains, and the matching null/control arm named.

## Figures

Headline plot per stage; the exact-query poses and galleries; a per-round selection
trace (incumbent and all-proposals, fixed-reference utility); a missingness matrix
by candidate × evidence type. Keep common axes and scales across candidates, label
chain/token boundaries, and annotate every figure with n and cohort identity.

## Before shipping

- Recompute every headline number from artefacts and assert equality; print `STALE`
  on mismatch.
- Verify each listed PNG/PSE/CIF exists **and** is the exact-query artefact.
- Freeze an artefact manifest (`sha256` per file, config/checkpoint hashes, library
  version, `as_of`) into the report directory.
