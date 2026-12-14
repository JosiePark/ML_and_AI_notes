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

## Figures

The site and the figures share one colour scheme, "plaster and eucalyptus", defined in `src/noblackbox/plotting.py`. It is Josie's scheme across all her projects; keep the module in step with it. `docs/conf.py` builds the site theme from the same module.

- **Use the scheme's colours wherever possible.** Call `apply_style()` in the notebook's first figure cell, and import colours by name from `noblackbox.plotting` (`EUCALYPTUS_DEEP`, `TERRACOTTA`, `SLATE`, `OCHRE`, and `INK`, `MUTED`, `GRID` for text, reference lines and grids). Never write hex codes or Matplotlib's named colours (`"red"`, `"C0"`, `"tab:blue"`) in a notebook. The one exception is `"white"`, for marker edges and gaps between marks.
- **Use the series colours in their order** (`SERIES`: deep eucalyptus, terracotta, slate, ochre). The order is checked to stay distinguishable under colour vision deficiencies. Ochre is light (2.6:1 on white), so use it for lines at least 2 pt wide, fills or large markers, never thin lines or text. If a figure needs more than four series, split it into panels rather than adding colours.
- **Keep a colour's meaning fixed within a notebook.** If eucalyptus is the training set in one figure, it is the training set in every figure.
- **Use the `_TINT` colours only for fills and shaded regions**, never for lines, markers or text.
- **Don't rely on colour alone.** Label lines directly or add a legend, and use line style or marker shape as well when two series must be compared.
- `PLASTER`, `PLASTER_DEEP`, `EUCALYPTUS`, `BEIGE` and `CARD` are the site's accents and backgrounds. Don't use them in figures. Figures keep a white background.
- The site has a light and a dark mode, both built in `docs/conf.py` from the `DARK_*` constants in `plotting.py`. Figures don't change between them: draw every figure for the white background and never use the `DARK_*` colours in a notebook.
- If a figure needs a colour the scheme lacks, add it to `plotting.py` (checked against the others for contrast and colour-blind separation) rather than defining it in a notebook.

## Style

- UK spelling.
- Explain why, not just what: where a formula comes from, what it assumes, when it breaks.
- Work derivations step by step; don't skip algebra a reader would need to reproduce.
