# Narrative pattern and worked cases

Adapt length to the request. A candidate interpretation may take a few paragraphs; a campaign report benefits from a short evidence table and distribution/attrition figures. Avoid generic success labels that hide what succeeded.

## Useful report pattern

Lead with the judgement and limiting fact: “The designed helix is locally well defined, but its placement on the intended epitope is not reproducible enough to prioritize yet.” Then explain the evidence in causal order, in plain language.

For each candidate, retain the design/model/seed identifiers and evidence locations. A compact table can show binder-local confidence, intended pairwise confidence, interface PAE in both directions, target-aligned pose consistency, contact/hotspot support, topology/geometry issues and missing inputs. Name score scales and how each summary was calculated. Prioritize the few discriminating observations rather than listing every metric.

Include experimental context explicitly: “A selected reference cohort with this AF3 score band had k hits among n tested designs; that is useful context, not a calibrated probability for this target.” Explain whether the predictor, score aggregation, assay and modality match. Favourable scores still admit failures; poor scores can still contain hits. Do not replace that uncertainty with a fabricated certainty label or Kd.

For the campaign, show attempted → completed → assessable → filter-passing → diverse selected → tested → confirmed, with actual counts or explicit “not available.” Distinguish computational eligibility from empirical hits. State why some candidates offer independent information and others are near-duplicates. End with the one or two actions most likely to resolve the uncertainty.

## Case 1 — a confident helix, uncertain docking (synthetic)

Input: binder pLDDT 94/100; intended pair ipTM 0.42; directional interface mean PAEs 7 and 23 Å; one of five predictions occupies the intended epitope, four occupy another site. No experimental labels.

Appropriate interpretation: “The model is confident about the peptide's local helix, but not a single agreed binding pose. One PAE direction looks better than the other, and the preferred epitope across predictions differs from the design goal. I would check the target construct and hotspot specification, then compare target-aligned interfaces before selecting this sequence. There are no measured hits to estimate this campaign's hit rate.” A single minimum-PAE statistic would conceal the disagreement. Protein/miniprotein score-bin rates cannot be directly assigned to this peptide.

## Case 2 — topology has not been evaluated (synthetic macrocycle)

Input: high pLDDT and ipTM for a sequence intended as a head-to-tail macrocycle, but the producing request modelled it as linear and contains no ring-closure specification.

Appropriate interpretation: “This is encouraging evidence for a linear sequence's predicted complex, not a test of the intended cyclic chemistry. The missing closure could change the ring conformation and interface. Validate explicit cyclic connectivity and geometry before ranking the macrocycle by these scores.” Do not call the input a physical failed binder or extrapolate the protein reference hit fraction; the intended molecule has not been assessed.

## Case 3 — framework confidence hides paratope uncertainty (synthetic VHH)

Input: whole VHH pLDDT 93; mapped CDR3 median 58; target-aligned CDR3 shifts between two epitopes across five models; framework alignment is stable.

Appropriate interpretation: “The antibody scaffold is consistently folded, but the variable loop most implicated in the proposed contacts is uncertain and changes position. The high overall average mainly supports the framework. I would inspect the CDR mapping and contact residues, then compare independent paratope poses or test an interface mutation before claiming this VHH recognizes the proposed epitope.” Do not infer five successful designs or nanobody hit probabilities from five models of one sequence.

## Case 4 — strong score, substantial empirical failure rate

Input: compatible reference score `af3_ipSAE_min` 0.72.

Appropriate interpretation: “In the pinned mixed de novo benchmark, the 0.6–0.8 band contained 242 labelled hits among 630 tested designs (38.4%, descriptive Wilson 95% interval 34.7–42.3%). Thus most designs in that band still failed the source assays. Target-specific fractions ranged from 5% to 59% among groups with at least 20 designs; those differences are larger than the pooled counting uncertainty. If this campaign uses the same score definition, the band provides context for shortlisting, not a precise probability for a new target.” If this were Boltz-2 ipSAE or best-of-five scoring, explain the mismatch before quoting the number as context.

## Case 5 — a campaign denominator trap (synthetic)

Input: 100 unique sequences attempted, 80 completed predictions, 20 distinct sequences pass a declared computational filter; 10 sequences experimentally tested, 2 assay hits. Repeated seeds are not new sequences.

Appropriate interpretation: “The filter pass rate was 20/80 = 25% among completed predictions, or 20/100 = 20% of attempted sequences. The measured hit fraction was 2/10 = 20% among tested sequences. Untested designs are neither hits nor proven failures. We do not know whether the untested passers would bind, and cannot infer expression-adjusted success without those labels.” A 20-hit claim or a 2% experimental success rate across all attempted sequences would mix denominators.

## Case 6 — negative “ipSAE” in an exported dashboard

Input: dashboard field `ipSAE=-0.9`, no generating formula.

Appropriate interpretation: “This sign is inconsistent with canonical Dunbrack ipSAE. It may be a negated loss or another score, but the producing convention is needed before using higher/lower direction or an empirical score bin.” Continue interpreting independently identified metrics. Do not silently convert it to +0.9 or classify it from ProteinDojo's illustrative colour bands.
