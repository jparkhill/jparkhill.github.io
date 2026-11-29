# Score semantics and input checks

## What a metric answers

| Metric | Appropriate interpretation | Important limits |
|---|---|---|
| pLDDT | Local structural confidence; summarize binder, interface and variable loops separately | Common producer scales are 0–100 and normalized 0–1. A large target or VHH framework can dominate a whole-complex mean. High pLDDT does not establish an interface or specificity. Low unbound confidence may reflect a peptide that folds on binding. |
| PAE | Expected relative position error in Å, conditioned on an alignment frame | Generally asymmetric. Use the native array's documented row/column convention. Report both cross-chain blocks, aggregation (mean/median/quantile), region and masks. Do not swap minimum PAE with whole-interface mean PAE, normalized iPAE loss or PDE. |
| pTM | Confidence in overall arrangement/fold | A long target can dominate; small binders need regional analysis. It is not an affinity score. |
| Native ipTM | Confidence in relative interchain placement | Whole-complex, chain-specific and pairwise ipTM are different fields. A strong target–target interface can mask a weak binder–target interface. Retain asymmetric native fields if present rather than assuming symmetry. Mean PAE alone does not reconstruct native error-distribution-based ipTM. |
| ipSAE | PAE-derived interface-focused score with masking/length normalization; canonical values are nonnegative, larger is better | Record implementation, chain pair, cutoffs and directions. Dunbrack output distinguishes `asym` and symmetric `max`. A downstream minimum of the two directions is a different statistic; `ipSAE_min_in_calculation` can be another field again. No universal threshold transfers across implementations/modalities. |
| pDockQ / pDockQ2 | Empirical estimates of structural docking quality | These estimate DockQ-like structural accuracy, not probability of experimental binding. Classic pDockQ uses confidence and contact count and saturates at approximately 0.742. pDockQ2 is a different PAE-informed formula. Short interfaces and contact definitions affect comparison. |
| LIS / actifpTM / i_pDAE | Interface-focused confidence summaries with implementation-specific definitions | Record exact formula, masks and version. A local score computed from PAE is not independent physical energy evidence. Do not infer contact geometry from a PAE-only LIS. Inspect the actual code before discussing the directionality or no-contact value of unfamiliar variants. |
| RMSD / scRMSD | Agreement to an explicitly named reference, not correctness without reference truth | State alignment, atoms, correspondence, regions and whether target/binder aligned. Redock/re-predict agreement with a design is self-consistency. Measured-reference DockQ is distinct from predicted pDockQ. |
| SASA/BSA, contacts, shape complementarity | Geometric extent/packing of a proposed interface | Give atom/contact definition, distance cutoff and unique residue-pair counts. BSA conventions differ by a factor of two: SASA_A+SASA_B−SASA_AB versus half that quantity. Report definition, Å² and partner contributions. Size alone does not establish strength. |
| Rosetta interface score, H-bonds, buried unsatisfied polar groups | Additional physical plausibility checks | Rosetta units depend on scoring function and are not automatically kcal/mol or solution binding free energies. H-bonds need a stated geometric/energetic definition; distance alone is insufficient. Missing side chains, relaxation, waters and protonation affect counts. |

Traditional pLDDT descriptive bands on a 0–100 scale are <50 very uncertain, 50–70 low, 70–90 confident and >90 very high. They describe local prediction confidence, not experimental hit fractions. Quote interface PAE in Å without converting informal 5/10/15 Å bands into universal pass/fail rules. Inspect units before using a pipeline's normalized PAE loss.

## Native formats

- **AF2/ColabFold:** structure plus matched JSON/PKL confidence. Per-residue arrays usually follow concatenated input sequence order; residue numbers are not PAE indices. Use trusted existing PKL outputs only; prefer JSON where available rather than loading arbitrary downloaded pickle files.
- **AF3:** PAE/contact probabilities are token-indexed; `atom_plddts` is atom-indexed. Use native `token_chain_ids`, `token_res_ids`, atom IDs and structure mapping. Atom count is not necessarily token or residue count. The AF3 ranking score includes disorder and clash terms; it is not just AF2's 0.8 ipTM + 0.2 pTM ranking.
- **Boltz:** check producer schema for normalized pLDDT, PAE vs PDE, `pair_chains_iptm` and separate chain indices. Retain both off-diagonal values if they differ. Boltz-1 calibration is not automatically Boltz-2 calibration.
- **RFD4/BoltzGen:** native design-generation confidence, optional refold outputs and rank/filter metrics are distinct evidence. A task may export representations without assessing designed-binder success. Use the manifest and chain masks, not a filename-derived chain guess.
- **Experimental PDB:** the B-factor column usually is not pLDDT. Predicted PDB files may store pLDDT there, but require producer confirmation. A pLDDT-coloured structure is not an experimental structure.

Resolve chain identity and input ordering from provenance or validated sequence/atom correspondence before calculating PAE-based metrics. If alignment/mapping is ambiguous, retain supplied scalar values with that caveat and defer residue-resolved conclusions.

## Contact analysis and source-specific details

Walter Lab's CLI defaults are 8 Å minimum inter-residue atom distance, both residues pLDDT ≥50 and pair PAE ≤15 Å, with the **minimum** of the two directional PAEs. Its geometry test uses `< distance²`; the PAE filter rejects values above the cutoff. The helper function's pLDDT default is 70 but the CLI passes 50. A favourable minimum PAE may hide a poor reverse direction. Report both directions or use a declared conservative/average rule; record the upstream convention if reproducing it.

Its pDockQ routine separately uses CB coordinates (CA for glycine) within ≤8 Å, unique interface residues for mean confidence, and all such residue-pair contacts for the logarithmic contact term. That is not the same contact count as the PAE-filtered all-atom analysis. Its raw parser/CLI targets completed ColabFold AF2 files and makes assumptions about chain/residue order and supported amino acids; do not feed AF3/modified residues into it unchanged. Use its contact-persistence idea across models, with validated mappings, rather than assuming every input format works.

Orpowell's plotting code usefully separates AF3 atom pLDDT from AF2 residue pLDDT. Its PAE plotting colour maximum is set from each input; fix a common range for comparisons. Its displayed multimer summary uses 0.8 ipTM + 0.2 pTM; do not mistake that helper for a complete AF3 ranking formula or calibrated binding probability.

For optional ipSAE scoring use a pinned compatible implementation and preserve full output. Do not create an `ipSAE_min` field by negating an arbitrary loss. With no contacts, report the tool's explicit zero/undefined/missing convention and counts; never silently replace missing values with zero. Threshold sensitivity is informative when reported openly, not used to choose whichever cutoff flatters a candidate.

Primary references and the inspected source paths are in [sources.md](sources.md).
