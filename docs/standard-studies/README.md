# Paper experiments

Start with the [combined report](paper-summary/report.html) or its
[PDF](paper-summary/report.pdf). It brings together the three original controls,
their margin/PIP repetitions, and a fourth study crossing score with calibration
method and model quality. Figures are also exported individually as PNG, SVG,
and vector PDF for a paper.

## Design

| Study | Intervention | Fixed controls | Reports |
|---|---|---|---|
| Label balance | Uniform through severe power-law priors, both orientations; homogeneous and heterogeneous class-score laws | Correctness patterns and conditional generator settings within each block | [IP](label-balance/report.html), [margin](label-balance-margin/report.html), [PIP](label-balance-pip/report.html) |
| Prediction loss | Error confidence, true-label tail weight, class-localized error confidence | Exactly the same labels, argmax predictions, accuracy and splits | [IP](prediction-loss/report.html), [margin](prediction-loss-margin/report.html), [PIP](prediction-loss-pip/report.html) |
| Calibration size | Nested budgets 100, 500, 2,000, 6,000, 12,000 | Exactly the same probabilities, labels and test examples | [IP](calibration-size/report.html), [margin](calibration-size-margin/report.html), [PIP](calibration-size-pip/report.html) |
| Conformal score and method | IP/margin/PIP × standard/classwise/clustered in seven contexts | Exactly the same probabilities and calibration budget within each context | [HTML](conformal-score/report.html), [PDF](conformal-score/report.pdf) |

Every study uses five seeds (42–46), 30,000 observations per seed, 12 × 11 joint
labels, and 75/80/85/90/95% nominal coverage. The primary target is 95%.
The original three studies use standard CP at 80% expected joint accuracy.
The fourth study adds 70/80/90/95% accuracy, 100-example calibration, heterogeneous
class difficulty, and severe imbalance. These seven contexts are a targeted
interaction study; every original factor level is not crossed with every method.
There are 4,275 population evaluations across ten reports, plus balanced audits.

The fourth YAML uses anchors to share all nine method/score cases. Score is a
method parameter, e.g. `params: {score: pip}`; omitting it preserves IP behavior.
Clustering uses the chosen score to form its independent class embeddings.
PIP and margin compare candidates against the entire joint distribution, even
when evaluation processes candidate chunks. PIP ties use flattened label index.
Score definitions follow [Melki et al., Eqs. 5, 6 and 8](https://arxiv.org/html/2406.08884v1).

## Interpretation

At 95% target coverage, standard/IP mean set size falls from **113.23 to 5.79**
when expected model accuracy increases from **70% to 95%**. The accuracy sweep
uses 70%, 80%, 90%, and 95%; the other contexts retain the 80% model as a control.

Score effects depend on model quality. At 80% accuracy, standard/margin reduces
mean size from 103.93 to 99.67 and returns correct singletons on 7.95% of examples.
At 95% accuracy, standard/IP, margin, and PIP have mean sizes 5.79, 1.96, and 2.24.
The revised endpoint equals the coverage target, where finite calibration samples
can strongly affect whether sets must recover point-prediction errors.

### Reading the two coverage/informativeness metrics

**Correct single-label predictions (% of examples)** is the correct singleton
rate: the fraction of all test examples for which the set contains exactly one
joint label tuple and it is correct. It is not accuracy conditional on returning
a singleton. For example, `{red car}` counts if the truth is red car;
`{red car, blue car}` does not count, even if it covers the truth.

Zeros are common because a model below 95% accuracy must recover some mistakes
to reach 95% coverage. In this generator, low true-label probabilities on errors
often require large sets. At 80% accuracy, standard/IP returns no singletons:
its correct singleton rate is 0%, but its actual coverage is 94.88%. A zero can
also result from wrong singletons, which do not count as correct. Displayed
`0.00` values can round a tiny positive rate. The new **set-composition plot**
separates correct singletons, wrong singletons, multiple-candidate sets, and empties.

**Average per-class coverage shortfall (pp)** is macro class undercoverage:
for each observed joint class, calculate `max(95% - coverage, 0)`, then take the
unweighted average. Class coverages 90%, 95%, and 98% yield shortfalls 5, 0, and 0
percentage points, averaging **1.67 pp**. Frequent and rare classes have equal
weight. Overcoverage cannot offset undercoverage. Unobserved classes are omitted.

A zero shortfall does not guarantee useful sets: always returning all 132 labels
gives 100% coverage and zero shortfall, but no singletons. Finite test samples
also create noisy per-class coverage estimates; a positive empirical shortfall
alone does not refute a conformal guarantee.

Balance can have large effects when frequent classes have a different score law
from rare classes. Classwise methods address a stronger coverage objective but
can become uninformative with sparse calibration. These findings support a
qualified thesis about investing in predictive quality, rather than a universal
claim that calibration choices cannot substantially improve predictions.

The score report retains the original practical bounds:
5% of the same-method IP mean size, 2 percentage points for coverage, correct
singletons and macro class undercoverage, and 0.1 covered information bits.
`score_contrasts.csv` contains paired differences and exploratory 95% Student-t
intervals across five seeds. The 95% primary target and 70–95% sweep are an exploratory revision requested
after the initial 90%/80–98% analysis. These intervals are approximate and unadjusted
for multiple comparisons; they do not establish formal equivalence. Mean size,
actual coverage, correct singletons, empties, and class undercoverage should all
be reported. Synthetic improvements need validation with real model checkpoints.

## Reproduction

Run from the repository root with the plotting dependencies installed:

```bash
bash experiments/run-paper-studies.sh
# Rebuild only the synthesis from saved experiments:
.venv/bin/python -m src paper-report
# Rebuild an individual score repetition without new simulations:
.venv/bin/python -m src study experiments/study-label-balance.yaml \
  --set 'conformal.methods=[{name: standard, params: {score: margin}}]' \
  --output-dir docs/standard-studies/label-balance-margin \
  --manifest docs/standard-studies/label-balance-margin/study.json
```

Each report pins source runs and hashes in `study.json`, `source_runs.csv`, and
`report_manifest.json`. Within-study controls verify every split. The synthesis
also verifies exact probabilities and labels against IP for all 360 new
score-repetition/seed pairs. `all_evaluations.csv`, `paired_interventions.csv`,
`sweep_ranges.csv`, `cross_score_controls.json`, and `sources.csv` accompany the
combined report. Seed ranges and sample SDs are descriptive; they are not
confidence intervals.
