# Causal inference

Estimating the effect of interventions, not just correlations, from
experiments and observational data.

**Prerequisites:** [Supervised learning](../supervised_learning/index.md),
[Model evaluation](../model_evaluation/index.md),
[Bayesian inference](../bayesian_inference/index.md).

```{toctree}
:maxdepth: 1

```

## Planned

1. Potential outcomes (`potential_outcomes.ipynb`): the Rubin framework, ATE and ATT
2. Causal graphs (`causal_graphs.ipynb`): DAGs, d-separation, the backdoor criterion, do-calculus
3. Randomised experiments (`randomised_experiments.ipynb`): A/B testing, power, variance reduction (CUPED),
   sequential testing and peeking, sample ratio mismatch, interference between units. Builds on
   hypothesis testing in [Model evaluation](../model_evaluation/index.md)
4. Propensity scores (`propensity_scores.ipynb`): matching, IPW, doubly robust estimators
5. Difference-in-differences (`difference_in_differences.ipynb`)
6. Instrumental variables (`instrumental_variables.ipynb`)
7. Regression discontinuity (`regression_discontinuity.ipynb`)
8. Synthetic control (`synthetic_control.ipynb`)
9. Heterogeneous effects (`heterogeneous_effects.ipynb`): meta-learners, double ML, uplift
