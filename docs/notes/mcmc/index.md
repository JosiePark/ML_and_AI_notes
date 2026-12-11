# MCMC

Sampling from distributions you can't compute directly, such as posteriors with
no closed form.

**Prerequisites:** [Bayesian inference](../bayesian_inference/index.md)
(notebooks 1–5), [Stochastic processes](../stochastic_processes/index.md)
(especially Markov chains).

```{toctree}
:maxdepth: 1

```

## Planned

1. Monte Carlo basics (`monte_carlo_basics.ipynb`): Monte Carlo integration, rejection and importance sampling
2. Markov chains for MCMC (`markov_chains.ipynb`): detailed balance, ergodicity, why a chain can sample from a target distribution (builds on the Markov chains notebook in Stochastic processes)
3. Metropolis–Hastings (`metropolis_hastings.ipynb`)
4. Gibbs sampling (`gibbs_sampling.ipynb`)
5. Hamiltonian Monte Carlo (`hamiltonian_monte_carlo.ipynb`)
6. Diagnostics (`diagnostics.ipynb`): trace plots, R-hat, effective sample size
