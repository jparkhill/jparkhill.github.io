# Empirical score reference

Pinned experimental table: 3760 unique candidate–target pairs; 436 labelled hits (11.6%); 15 targets. These are selected-cohort observations, not a new-target calibrated predictor.

| Metric and score interval | Hits / tested | Observed fraction | Wilson 95% interval |
|---|---:|---:|---:|
| AF3 ipSAE_min: [0, 0.2) | 90/2217 | 4.1% | 3.3%–5.0% |
| AF3 ipSAE_min: [0.2, 0.4) | 29/356 | 8.1% | 5.7%–11.5% |
| AF3 ipSAE_min: [0.4, 0.6) | 66/538 | 12.3% | 9.8%–15.3% |
| AF3 ipSAE_min: [0.6, 0.8) | 242/630 | 38.4% | 34.7%–42.3% |
| AF3 ipSAE_min: [0.8, 1] | 9/19 | 47.4% | 27.3%–68.3% |
| AF3 native ipTM model_0: [0, 0.2) | 0/94 | 0.0% | 0.0%–3.9% |
| AF3 native ipTM model_0: [0.2, 0.4) | 55/1224 | 4.5% | 3.5%–5.8% |
| AF3 native ipTM model_0: [0.4, 0.6) | 35/836 | 4.2% | 3.0%–5.8% |
| AF3 native ipTM model_0: [0.6, 0.8) | 40/515 | 7.8% | 5.8%–10.4% |
| AF3 native ipTM model_0: [0.8, 1] | 306/1091 | 28.0% | 25.5%–30.8% |
| AF2 initial-guess interface PAE (Å): [0, 5) | 81/324 | 25.0% | 20.6%–30.0% |
| AF2 initial-guess interface PAE (Å): [5, 10) | 217/747 | 29.0% | 25.9%–32.4% |
| AF2 initial-guess interface PAE (Å): [10, 15) | 24/222 | 10.8% | 7.4%–15.6% |
| AF2 initial-guess interface PAE (Å): [15, 20) | 12/228 | 5.3% | 3.0%–9.0% |
| AF2 initial-guess interface PAE (Å): ≥20 | 102/2239 | 4.6% | 3.8%–5.5% |
| AF2 initial-guess binder pLDDT (0–100): [0, 50) | 0/52 | 0.0% | 0.0%–6.9% |
| AF2 initial-guess binder pLDDT (0–100): [50, 70) | 24/467 | 5.1% | 3.5%–7.5% |
| AF2 initial-guess binder pLDDT (0–100): [70, 80) | 32/846 | 3.8% | 2.7%–5.3% |
| AF2 initial-guess binder pLDDT (0–100): [80, 90) | 187/1418 | 13.2% | 11.5%–15.0% |
| AF2 initial-guess binder pLDDT (0–100): [90, 100] | 193/977 | 19.8% | 17.4%–22.4% |

## What these numbers mean

These tables were computed directly from the [Overath/DigBioLab analysis table](https://github.com/DigBioLab/de_novo_binder_scoring/blob/3d4fc2710ae23e578190503164777240f99ce976/analysis/data/prepared_training_dataset.csv), commit `3d4fc2710ae23e578190503164777240f99ce976`, retrieved 2026-11-09. The associated [meta-analysis](https://www.biorxiv.org/content/10.1101/2025.08.14.670059v2) reports 3,766 designs in its title; the pinned prepared table contains **3,760 unique target–binder IDs**, 436 labelled hits and 3,324 labelled failures across 15 targets. We report the file actually analysed. All four illustrated score columns are present for all rows. Do not silently fill missing scores with zero in a future dataset.

“Hit” is the released binary `binder` label, pooling the original studies' assay definitions. Assay and selection heterogeneity prevents interpreting this as one universal Kd cutoff. The cohort is already selected for experimental testing and FGFR2 contributes 2,123/3,760 rows (56.5%). Pooled fractions are design-weighted, not equal-target averages. No new model was trained and these are not held-out predictions. Score bins were fixed for explanation, not optimized to maximize success.

In the AF3 ipSAE_min 0.6–0.8 band, target-specific observations with n≥20 were:

| Target | Hits / tested | Observed fraction |
|---|---:|---:|
| EGFR | 11/45 | 24.4% |
| FGFR2 | 73/155 | 47.1% |
| IL7Ra | 22/49 | 44.9% |
| InsulinR | 15/57 | 26.3% |
| Mdm2 | 46/80 | 57.5% |
| Pdl1 | 9/37 | 24.3% |
| TrkA | 4/60 | 6.7% |
| pMHC_NY1 | 39/66 | 59.1% |
| pMHC_SILSY1 | 2/40 | 5.0% |

This variation is the practical uncertainty for a new target; the narrow pooled Wilson interval does not capture it. Wilson intervals describe binomial sampling under an independence approximation, not uncertainty from target/family clustering, assay differences, selection bias or model transfer. The highest ipSAE bin has only 19 designs; do not call its 47.4% fraction precise or extrapolate it to 100% confidence. An observed zero is not proof of a zero underlying hit rate.

The accompanying [score distributions](score_distributions.csv) summarize score quantiles separately for hits and failures. These are P(score | outcome), while a score-bin hit fraction describes P(outcome | score band) **in this selected cohort**. Their overlap explains why even favourable scores retain many failures. The [per-target bins](target_score_bins.csv) and [target totals](targets.csv) expose heterogeneity rather than hiding it in an aggregate.

## Match the score definition

The source columns are **`af3_ipSAE_min`**, **`af3_iptm_model_0`**, **`af2_pae_interaction`** and **`af2_plddt_binder`**, not generically named metrics. AF2 refers to the source's initial-guess pipeline, not an interchangeable independent ColabFold run. AF3 ipTM is the released `model_0` field; do not substitute an average or best-of-many statistic. The upstream ipSAE extraction script defaults to PAE and distance cutoffs of 10 Å each. It averages the lower directional pair score across partner chains after excluding zero-distance pairs, and uses zero when no pairs survive. Per-row scoring parameters and original experimental assay thresholds are not encoded in this prepared CSV, so compatibility with a new pipeline requires checking its provenance. The minimum field is not `ipSAE_min_in_calculation`.

The source-code defaults describe that producer revision, not proof that every archived prediction used those defaults. Never reconstruct a new prediction's value just to fit these tables. Keep native pairwise scores and complete ipSAE outputs alongside any downstream summary.

## ProteinDojo: useful explanations, not calibrated hit fractions

The requested [ProteinDojo metrics page](https://www.proteindojo.com/help/metrics) was reviewed from its public JavaScript page source on 2026-11-09 because the text fetch was empty and the browser host was unavailable. Its informal thresholds explain score direction/size, but no labelled cohort or score-conditioned experimental fractions were present in the retrieved metrics component. Do not translate its colour bands into success probabilities.

Two corrections matter: its ipSAE definition/sign conflicts with the linked Dunbrack implementation; verify a negative value's producing convention. Its pDockQ/interface-area/contact categories describe structural proxies, not empirically calibrated binder-hit bins. Classic pDockQ predicts structural DockQ-like quality; it is not the chance that a design binds. Its raw contact category even notes that a very large count may include all PAE pairs. Use the producer's physical contact definition and report unique residue pairs separately from PAE-pair counts.

## Using evidence for a new campaign

Prefer the campaign's own labelled, comparable assay data where available. Otherwise quote an applicable reference band as measured context: counts, predictor/variant, selection and uncertainty, followed by how this target/modality differs. When the predictor is Boltz-2, the binder is a macrocycle/VHH or sampling differs materially, do not give the AF3 cohort fraction as that binder's personal probability. A planning range may use an explicitly declared reference/scenario; label its assumptions and include the target variation rather than suggesting calibration.

Do not multiply hit fractions from correlated metrics. Do not infer joint hit rates from the marginal tables. To model multiple metrics or update probabilities, retain labels and assay definitions, use target/sequence-family holdouts, and assess reliability on the held-out set. Score selection, threshold tuning and best-seed selection all belong inside the training/evaluation split. AUC or average precision improvements establish ranking performance, not automatic probability calibration.

For an existing experiment report both hits/tested and, when distinct, hits/assessable expressed designs. Keep missing/indeterminate and expression failures explicit. If predicting campaign yield with Np or 1−(1−p)^N, state that the calculations assume transferable per-design probability and independent trials; close variants and shared target failures violate these assumptions. Diversity is useful partly because failures are correlated.

Data and source provenance are in [empirical_provenance.json](empirical_provenance.json). Source-table MIT notice is retained under [licenses/overath.txt](licenses/overath.txt). Reproduction script and full source CSV remain in the mode_xfer project analysis directory; the installed skill contains only compact derived reference tables.
