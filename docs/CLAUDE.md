# Writing standards for `docs/`

These standards apply to the notes (`docs/notes/`) and the other pages of the site. The notes are written to be understood, not just to be correct: a reader should be able to follow every step without looking anything up.

## Notation and terms

- **Use the notation in [notation.md](notation.md)** for every symbol and term. It is the single source of truth: never give a symbol a second meaning, or a concept a second name.
- **Key conventions:** $\mathbf{x}$ features, $\mathbf{X}$ design matrix ($n \times d$), $y$ the true target, $\hat{y}$ the prediction, $\mathbf{w}$ weights, $b$ bias, $\boldsymbol{\theta}$ all parameters, $z$ the score, $\ell_i$ the loss on one example, $J$ the objective, $\eta$ the learning rate. $n$ counts examples and $d$ counts features; $p$ is always a probability.
- **Define every symbol and every technical term at its first use in each notebook**, even if an earlier notebook defined it. Readers arrive at a notebook from anywhere.
- **If a symbol must be reused locally** (e.g. $\sigma$ for a standard deviation), say so explicitly where it happens.
- **Use the term in the notation page's Terms table** ("feature", not "variable" or "predictor"). Mention common synonyms once, where the term is defined, so readers recognise them in other sources.
- **New symbols:** when a section needs a symbol the notation page doesn't have, add it to that page (in a section for that part of the notes) in the same change.

## Code in notebooks

- **Variable names mirror the maths:** `X`, `y`, `y_hat`, `w`, `b`, `z`, `theta`, `eta`, `lam` (since `lambda` is reserved), `n`, `d`. A reader should be able to match each line to an equation.
- Figure-only code cells are tagged `hide-input`; see the README for the rest of the notebook workflow.

## Style

- UK spelling.
- Explain why, not just what: where a formula comes from, what it assumes, when it breaks.
- Work derivations step by step; don't skip algebra a reader would need to reproduce.
