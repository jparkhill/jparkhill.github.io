---
name: mode-xfer-binder-narrative
description: Interpret predicted protein–binder complexes and design campaigns in plain language, relating structural metrics to observed experimental hit rates. Use for binder-result narratives, candidate comparisons and campaign diagnosis, including helical peptides, helicoid/miniprotein binders, macrocycles and nanobodies.
---

# mode_xfer binder narrative

Write for John Parkhill: experienced in small-molecule affinity modelling, newer to protein binder design. Explain the binding site (**epitope**) and the binder residues that recognize it (**paratope**) on first use. Make a supported decision about what to investigate or test next. Confidence in a predicted pose, likelihood of a measurable binder, and affinity are different questions.

## Read the evidence

Start with the supplied campaign directory, score table or structure; inventory what actually exists. A missing metric limits that conclusion, not the whole narrative. Ask only for missing information that changes the requested decision, and continue with available evidence.

- Identify target construct and biological state, binder modality/sequence/length/connectivity, intended epitope, and explicit target/binder chains. “Helicoid” may mean an α-helical peptide or a larger helical-repeat/miniprotein scaffold; describe the observed/input topology instead of silently equating them.
- Match each structure, confidence file, design ID and seed/sample. Record predictor/checkpoint, MSA/template/initial-guess use, relaxation, filtering and selected retry. In mode_xfer use run/request records and explicit successful selections; a generation-only run has no independent refold evidence.
- Confirm residue/token/atom mapping, index order and units before computing interface summaries. Chain A is not inherently the target. Preserve insertion codes and native chain identity. PAE arrays and pLDDT arrays can have different indexing granularity.
- Keep original field names and values in an evidence table with scope, units, provenance and missingness. Distinguish global, binder-only, interface-only, CDR and pairwise values. Normalize pLDDT only from a documented producer scale; do not guess from a small observed value.

Read [metric semantics](references/metrics.md) when explaining or calculating scores. Read the relevant section of [modality guidance](references/modalities.md) for helical binders, macrocycles or nanobodies. Read [empirical hit rates](references/empirical-hit-rates.md) whenever discussing likely success/failure, thresholds or the number of candidates to test. [Source review](references/sources.md) records upstream revisions and corrections.

## Build the interpretation

Address the questions that the evidence can answer:

1. **Did the sequence reproduce the intended fold?** Explain binder-local confidence and designed-versus-refolded consistency separately from confidence in its placement on the target. If reporting RMSD, name atoms, residue mapping and alignment: binder-aligned fold RMSD and target-aligned binder pose RMSD answer different questions. A low whole-complex RMSD can hide binder displacement when a large target dominates.
2. **Is the proposed interface coherent?** Inspect the relevant cross-chain PAE blocks in both directions, native pairwise interface confidence, contact patch, intended hotspot coverage, geometry, buried polar groups and clashes. PAE describes relative-coordinate uncertainty; a small minimum is not evidence that an entire interface is well determined. Confident contacts should form a plausible patch rather than isolated, cherry-picked residue pairs.
3. **Is the pose reproducible and biologically possible?** Compare target-aligned poses, contact maps and epitope clusters across seeds/models. Report counts per pose cluster. Repeats of one sequence are not independent binder designs. Check full-length target accessibility, oligomers, membrane orientation, glycans and cofactors where supplied; missing biological context is uncertainty. Template/initial-guess agreement is partly conditioned evidence, not a new independent validation.
4. **What does this imply experimentally?** Use the matched empirical reference and state its population and limitations. Consider expression/aggregation, specificity and assay format separately. Predicted contacts, Rosetta energies and confidence scores are not measured Kd, potency or proof of binding. Do not convert any of them into ΔG/Kd without an independently validated affinity model.

Describe disagreements instead of averaging them away. A well-folded helix with uncertain docking, a confident VHH framework with uncertain CDR3, or a high global score with a weak intended interface each has a different explanation. Related confidence metrics are correlated evidence, not independent confirmations. Avoid new arbitrary composite scores or multiplying metric-specific hit fractions. If a supplied composite ranks candidates, give its formula and calibration population; keep raw evidence alongside it.

## Empirical expectations are part of the narrative

Do not stop at “not an affinity predictor.” Supply useful measured context when a compatible reference exists:

- Name predictor, score variant and aggregation, target/modality/cohort, assay hit definition, k/n, interval and selection policy. For example: “In the reference cohort, AF3 ipSAE_min 0.6–0.8 contained 242 hits among 630 designs (38.4%; descriptive 95% interval 34.7–42.3%).” This is not a 38.4% calibrated probability for this new binder. Report the substantial between-target variation too.
- The included benchmark contains 3,760 labelled candidate–target pairs across 15 targets, not the 3,766 in the paper title. Its strata are observational selected-design results. Read the reference before borrowing a number; never apply its AF3 bins directly to Boltz-2, macrocycles or nanobodies without matched validation.
- Distinguish **score distributions given hit/failure** from **fraction of hits within a score band**. AUROC, average precision, specificity and structural DockQ accuracy are not interchangeable with experimental hit probability.
- If matching evidence is unavailable, say which population is missing and offer the nearest reference explicitly as context, rather than inventing a rate. If labels are available for this campaign, report its own score-band fractions and target-stratified results; evaluate any fitted calibration on held-out targets/families before making new-target probability claims.
- ProteinDojo is an explanatory guide, not an empirical hit-rate dataset. Its retrieved ipSAE name/sign differs from canonical Dunbrack ipSAE. Negative “ipSAE” requires the producing formula/sign convention before interpreting it; do not silently flip a loss or reuse the site's colour thresholds as measured probabilities.

## Explain the campaign, not just its best model

Give stage-specific denominators: attempted jobs, completed predictions, distinct sequences/backbones, assessable interfaces, filter-passing candidates, diverse pose/sequence families, experimentally tested and confirmed hits. Retain failures/retries and distinguish untested from nonbinding. A pass rate among completed predictions is not an all-attempt yield. Compute experimental hit rates only from labelled tested designs, naming how expression failures and indeterminate assays were handled. Target-level success (“at least one hit”) is not per-design success.

For comparable groups report median, spread/quantiles, missingness, and where failures concentrate. Explain differences in modality, construct length, predictor or sampling budget before claiming one method improved. Rank and diversify within comparable groups. Discuss success as a sequence of events: computation completed; structure/pose has support; candidate merits testing; measured binding/function confirmed. These stages need not all succeed together.

## Deliver a self-contained narrative

Use [the report pattern and examples](references/narrative.md) as a flexible starting point. Lead with a plain-language judgement: supported for testing, promising with a named uncertainty, inconsistent pose/interface, or insufficient evidence for a specific conclusion. Include:

- What the design was meant to do and what the supplied calculations actually assessed.
- The few numbers that drive the judgement, attached to specific chains/regions and evidence paths.
- A modality-aware explanation of agreement and disagreement, plus matched empirical success/failure context when available.
- Campaign denominators/diversity and why particular candidates deserve priority.
- The next discriminating action: check an input/mapping, verify topology, compare independent poses, test a contact mutation/off-target, or run a binding assay. Recommend new compute where it resolves a specific uncertainty; do not launch inference, synthesize or order experiments merely because this skill was invoked.

Use an annotated cross-chain PAE plot, regional confidence plot or target-aligned interface view when it clarifies the conclusion. Keep common axes/scales across candidates and label chain/token boundaries; plot colour alone is not a measurement. Link artifacts and primary sources directly. If only scalar scores were supplied, do not imply that a structure or contact map was visually inspected.


## PyMOL residue dictionary cache

Before the first structure load, and again after every `cmd.reinitialize()` (which resets settings), create and set an explicit chemical-component cache. PyMOL's automatic residue dictionary downloads otherwise write files such as `ALA.cif` into the working directory. Apply the same setup inside generated PyMOL scripts and `pymol2` sessions, using the session's command object:

```python
from pathlib import Path

ccd_cache = Path.home() / '.cache/mode_xfer/pymol/ccd'
ccd_cache.mkdir(parents=True, exist_ok=True)
cmd.set('fetch_path', str(ccd_cache))
```

Keep dictionary downloads separate from scientific structure outputs. Existing root-level amino-acid dictionaries can be moved into this cache after checking residue identity and any existing destination bytes; retain a cleanup receipt. Do not hide the problem with a blanket CIF ignore rule.
