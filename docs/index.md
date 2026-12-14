# No Black Boxes

My reference notes on machine learning and mathematical modelling, written so that I
actually understand them.

## Why this exists

I'm working through machine learning and mathematical modelling: supervised and
unsupervised learning, Bayesian inference, stochastic processes, time series,
causal inference, neural networks and more. I want more than a passing familiarity
with the names of methods. I want to understand *why* they work: where each formula
comes from, what it assumes, and when it breaks.

## How the notes are written

I use Claude as a learning tool. I ask it to explain a concept, and whenever I don't
follow a step, I ask it to explain that step further, until I do. The explanation
that finally makes sense to me is what goes into the notes.

As a result, the notes explain things as they go:

- derivations are worked through step by step, without skipping the "obvious" bits
- terms and symbols are defined where they first appear
- each choice is justified (why this loss, why this function, why this method)
- figures show what the maths means, not just that it works

They are written at the level at which I understand each topic, and they grow as my
understanding does.

## Learning by building

Alongside the notes, I'm writing `noblackbox`, a Python package of from-scratch
implementations of the algorithms the notes describe, using only NumPy. Implementing
a method myself, test-first, is how I check that I really understand it: if I can't
build it, I don't understand it yet. The API reference documents what has been built
so far.

## Using this site

- **Start with the [overview of the notes](notes/index.md).** The notes are arranged
  as a guided path in numbered parts, and each part lists what it builds on.
- **Each note is a Jupyter notebook** that mixes explanation, LaTeX derivations and
  code. The code behind each figure is hidden by default; click to show it.
- **This is a work in progress.** Each section's page lists the notes written so far,
  followed by the ones still planned.

```{toctree}
:maxdepth: 2
:caption: Notes

Overview <notes/index>
0. Foundations <notes/foundations/index>
1. Optimisation <notes/optimisation/index>
2. Supervised learning <notes/supervised_learning/index>
3. Model evaluation <notes/model_evaluation/index>
4. Feature engineering and selection <notes/feature_engineering_and_selection/index>
5. Unsupervised learning <notes/unsupervised_learning/index>
6. Neural networks <notes/neural_networks/index>
7. Bayesian inference <notes/bayesian_inference/index>
8. Stochastic processes <notes/stochastic_processes/index>
9. MCMC <notes/mcmc/index>
10. Time series <notes/time_series/index>
11. Causal inference <notes/causal_inference/index>
12. Recommender systems <notes/recommender_systems/index>
13. Generative AI <notes/generative_ai/index>
14. LLMs <notes/llms/index>
15. LLM applications <notes/llm_applications/index>
```

```{toctree}
:maxdepth: 1
:caption: Reference

notation
autoapi/noblackbox/index
```
