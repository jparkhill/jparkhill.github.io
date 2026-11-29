# Modality changes the interpretation

These are mechanistic checks and evidence limits, not calibrated modality-specific thresholds. Establish which molecule is the binder: evidence about a protein binding a helical peptide target does not automatically validate a helical peptide used as the binder.

## Helical peptide, helical-repeat or “helicoid” binder

A stable local helix can receive high pLDDT even when its rotation, sequence register, translation or epitope is wrong. Compare the interface-facing residues and target-aligned pose, not merely overall helicity or binder-aligned RMSD. A scaffold with multiple helices also needs packing and inter-helix orientation assessed; local helicity alone misses that failure.

For short linear peptides examine flexible ends, the span of residues actually contacting the target, competing helices/coiled-coil partners, exposed hydrophobic faces and oligomerization. A peptide may become structured upon binding; low monomer confidence is not a universal rejection, and high bound-state confidence does not establish favourable folding/binding thermodynamics. Report whether the predictor encoded a staple, disulfide or other constraint, rather than interpreting a constrained design as an ordinary linear peptide.

Short binders have fewer possible contacts and different length normalization than miniproteins. Whole-complex scores and absolute interface area/contact thresholds can be misleading. Compare matched lengths/constructs and show which residues carry the interface. The ubiquitin-binding helical-peptide competition study below illustrates an assay-linked ensemble strategy; it does not supply a universal pLDDT-to-hit-rate curve.

## Macrocycle / cyclic peptide

Confirm intended connectivity first: head-to-tail, disulfide, side-chain linkage, staple or another chemistry. Check that the producing model actually received the closure/bond topology, residue stereochemistry and relevant noncanonical atom definitions. A model of the same sequence as a linear peptide is not validation of the intended macrocycle. A visually closed ring alone does not establish correct bond chemistry, geometry or chirality.

Inspect the closure bond and adjacent torsions, steric strain, cis/trans amide possibilities, missing atoms, disulfide connectivity and alternative conformations. Prefer target-aligned contact/pose comparisons and local interaction evidence to a large-protein contact count or BSA minimum. Small contact patches may be real; their specificity/affinity still require evidence.

AfCycDesign supports the importance of explicitly encoding cyclic topology in its evaluated setting. Its confidence observations apply to that chemistry/predictor/benchmark, not every cyclized or D/noncanonical peptide. Distinguish **standalone cyclic-fold recovery** from **protein–macrocycle binding success**. A cyclic-monomer pLDDT cutoff cannot be quoted as a binder hit probability. The empirical protein-design table in this skill does not provide a validated macrocycle stratum.

## Nanobody / VHH

A VHH is a single antibody variable domain. Its conserved framework can be highly confident while its variable binding loops—complementarity-determining regions, especially CDR3—are uncertain or misplaced. Report framework, each CDR and actual paratope confidence separately when boundaries are available. State the numbering scheme (for example IMGT) and mapping; do not guess CDRs from fixed raw sequence positions.

Compare target-aligned CDR placement and contacted epitope across predictions; high framework similarity can hide a different paratope pose. Framework-mediated binding is possible, so do not assume only CDRs contact the target. Check loop geometry, disulfides, glycan/oligomer occlusion and whether the proposed antigen conformation exists in the experimental construct. Treat surface hydrophobicity, solubility and expression as distinct developability questions; an unusual cysteine is not automatically an error without checking intended connectivity.

Use antibody/nanobody-specific, assay-matched evidence where available. The 2026 nanobody–GPCR study below is a target-class-specific empirical example, not a universal VHH score threshold. A study reporting the fraction of targets with at least one hit does not report the hit probability of each tested sequence. This skill's mixed de novo reference table does not establish a separate nanobody calibration.

## Relevant primary studies

- [AfCycDesign: cyclic topology, fold prediction and design](https://www.nature.com/articles/s41467-025-59940-7).
- [Helical ubiquitin-binding peptide ensemble competition and experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC11494501/).
- [Nanobody–GPCR screening with AlphaFold-Multimer](https://www.nature.com/articles/s41467-026-72093-5).

Describe the above modality checks as interpretation guidance. Do not assign an empirical percentage to them without a matched labelled dataset.
