# Feature engineering and selection

Turning raw data into useful features, and choosing which ones to keep.

**Prerequisites:** [Supervised learning](../supervised_learning/index.md),
[Model evaluation](../model_evaluation/index.md).

```{toctree}
:maxdepth: 1

```

## Planned

1. Preprocessing (`preprocessing.ipynb`): scaling, missing values, imputation, outliers
2. Categorical encoding (`categorical_encoding.ipynb`): one-hot, ordinal, target encoding and its leakage risk
3. Feature construction (`feature_construction.ipynb`): interactions, polynomials, binning, dates, TF-IDF
4. Multicollinearity (`multicollinearity.ipynb`): correlation, VIF
5. Filter methods (`filter_methods.ipynb`): variance threshold, correlation, mutual information, chi-squared
6. Wrapper methods (`wrapper_methods.ipynb`): forward/backward selection, recursive feature elimination
7. Embedded methods (`embedded_methods.ipynb`): lasso paths, tree-based importances
8. Selection pitfalls (`selection_pitfalls.ipynb`): selecting inside cross-validation, stability selection
