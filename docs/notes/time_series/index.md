# Time series

Modelling and forecasting data ordered in time, from classical statistical
models to deep learning.

**Prerequisites:** [Supervised learning](../supervised_learning/index.md),
[Model evaluation](../model_evaluation/index.md),
[Bayesian inference](../bayesian_inference/index.md),
[Stochastic processes](../stochastic_processes/index.md); the deep learning
notebooks also need [Neural networks](../neural_networks/index.md).

```{toctree}
:maxdepth: 1

```

## Planned

### Classical models

1. Foundations (`foundations.ipynb`): stationarity, autocorrelation, decomposition
2. ARIMA (`arima.ipynb`): AR, MA, ARMA, ARIMA, SARIMA
3. Exponential smoothing (`exponential_smoothing.ipynb`): Holt–Winters
4. State-space models and the Kalman filter (`state_space_and_kalman.ipynb`)
5. Hidden Markov models (`hidden_markov_models.ipynb`): forward–backward, Viterbi
6. Forecast evaluation (`forecast_evaluation.ipynb`): backtesting, time-series cross-validation

### Machine learning and deep learning

7. ML for forecasting (`ml_for_forecasting.ipynb`): lag features, gradient boosting
8. Sequence framing (`sequence_framing.ipynb`): windowing, recursive vs direct multi-step forecasts
9. LSTM forecasting (`lstm_forecasting.ipynb`): applies the LSTM notebook from Neural networks
10. Temporal convolutions (`temporal_convolutions.ipynb`): TCNs, dilated convolutions
11. Transformers for forecasting (`transformers_for_forecasting.ipynb`): including pretrained forecasting models
12. Probabilistic forecasting (`probabilistic_forecasting.ipynb`): quantile forecasts, DeepAR-style models
