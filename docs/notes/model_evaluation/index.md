# Model evaluation

How to tell whether a model is any good, compare models fairly, and keep
checking once it is deployed.

**Prerequisites:** the first few notebooks of
[Supervised learning](../supervised_learning/index.md).

Evaluation specific to one domain lives in that domain's section: posterior
predictive checks in [Bayesian inference](../bayesian_inference/index.md),
sampler diagnostics in [MCMC](../mcmc/index.md), backtesting in
[Time series](../time_series/index.md), ranking metrics in
[Recommender systems](../recommender_systems/index.md), and so on.

```{toctree}
:maxdepth: 1

3.1 Data splitting and leakage <data_splitting_and_leakage>
```

## Planned

1. Bias-variance trade-off (`bias_variance.ipynb`): underfitting and overfitting, with polynomial
   regression as the example; learning curves. Read before cross-validation and
   [Regularisation](../supervised_learning/index.md).
2. Cross-validation (`cross_validation.ipynb`): k-fold, stratified, grouped, nested
3. Classification metrics (`classification_metrics.ipynb`): confusion matrix, precision/recall, F-beta, ROC-AUC, PR-AUC, log loss
4. Regression metrics (`regression_metrics.ipynb`): MSE, MAE, MAPE, R², quantile loss
5. Imbalanced data (`imbalanced_data.ipynb`): resampling, class weights, threshold choice
6. Calibration (`calibration.ipynb`): reliability diagrams, Platt scaling, isotonic regression
7. Hyperparameter tuning (`hyperparameter_tuning.ipynb`): grid, random, Bayesian optimisation
8. Comparing models (`comparing_models.ipynb`): hypothesis testing (p-values, type I and II
   errors, confidence intervals), bootstrap CIs, paired tests, McNemar, multiple comparisons
9. Interpretability (`interpretability.ipynb`): permutation importance, partial dependence, SHAP
10. Fairness (`fairness.ipynb`): group metrics, trade-offs between fairness definitions
11. Monitoring and drift (`monitoring_and_drift.ipynb`): data and concept drift after deployment
