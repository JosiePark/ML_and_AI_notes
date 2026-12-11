# Stochastic processes

Random quantities that evolve over time: random walks, Markov chains,
martingales, Poisson processes, Brownian motion and stochastic differential
equations.

**Prerequisites:** [Foundations](../foundations/index.md) (especially
probability).

This section underpins several later ones. Markov chains are the basis of
[MCMC](../mcmc/index.md). AR models and state-space models in
[Time series](../time_series/index.md) are discrete-time stochastic processes,
and an AR(1) model is a discretised Ornstein–Uhlenbeck process. Diffusion models
in [Generative AI](../generative_ai/index.md) can be written as SDEs. Brownian
motion, Itô's lemma and SDEs are also the foundation of quantitative finance,
for example geometric Brownian motion and Black–Scholes.

```{toctree}
:maxdepth: 1

```

## Planned

### Discrete time

1. Introduction (`introduction.ipynb`): definitions, sample paths, filtrations, stationarity, independent increments
2. Random walks (`random_walks.ipynb`): gambler's ruin, hitting times, the reflection principle
3. Markov chains (`markov_chains.ipynb`): transition matrices, classifying states, stationary distributions, convergence, absorbing chains
4. Martingales (`martingales.ipynb`): fair games, the optional stopping theorem, martingale convergence

### Continuous time

5. Poisson processes (`poisson_processes.ipynb`): exponential inter-arrival times, thinning and superposition, compound Poisson processes
6. Continuous-time Markov chains (`continuous_time_markov_chains.ipynb`): generator matrices, birth–death processes, queues
7. Brownian motion (`brownian_motion.ipynb`): the limit of a random walk, properties, quadratic variation, simulation

### Stochastic calculus

8. Itô calculus (`ito_calculus.ipynb`): why ordinary calculus fails, the Itô integral, Itô's lemma
9. Stochastic differential equations (`sdes.ipynb`): geometric Brownian motion, the Ornstein–Uhlenbeck process, Euler–Maruyama simulation
10. Change of measure (`change_of_measure.ipynb`, optional): Girsanov's theorem, risk-neutral pricing
11. SDEs and PDEs (`feynman_kac.ipynb`, optional): the Fokker–Planck equation, the Feynman–Kac formula
