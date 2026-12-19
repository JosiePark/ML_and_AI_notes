# No Black Boxes

[![CI](https://github.com/JosiePark/no-black-boxes/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JosiePark/no-black-boxes/actions/workflows/ci.yml)
[![Docs](https://github.com/JosiePark/no-black-boxes/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/JosiePark/no-black-boxes/actions/workflows/docs.yml)

My reference notes on machine learning and mathematical modelling, with from-scratch Python
implementations, published as a website with [Sphinx](https://www.sphinx-doc.org/).

The notes are written with Claude as a learning tool: I ask for an explanation, ask again
wherever I don't follow a step, and the explanation that makes sense goes into the notes. The
`noblackbox` package is where I implement the algorithms myself, test-first, to check that I
really understand them. The site's home page says more.

**Site:** https://josiepark.github.io/no-black-boxes/

## Layout

```
docs/                     Sphinx source
├── conf.py               Sphinx settings; the theme colours come from noblackbox.plotting
├── _static/custom.css    small style additions to the Furo theme
├── index.md              landing page
├── data/                 real datasets used in the notes
├── notation.md           symbols and terms used throughout the notes
├── CLAUDE.md             writing standards for the notes (not part of the site)
└── notes/
    ├── index.md          the guided path: every section, in reading order
    └── <section>/        one folder per section, e.g. supervised_learning/
        ├── index.md      section page: prerequisites, toctree of written notes, planned notes
        └── <topic>.ipynb one Jupyter notebook per topic
src/noblackbox/      from-scratch implementations of the algorithms in the notes
tests/                    pytest tests for the package
```

## Setup

```bash
uv sync                    # creates .venv with the package + dev, docs and notebook tools
uv run pre-commit install  # ruff + notebook output stripping on commit
```

## Everyday workflow

| Task | Command |
| --- | --- |
| Write notes | `uv run jupyter lab` (or open a notebook in VS Code with the `.venv` kernel) |
| Run tests | `uv run pytest` |
| Lint / format | `uv run ruff check --fix .` then `uv run ruff format .` |
| Build the site | `uv run sphinx-build -W --keep-going -b html docs docs/_build/html` (as CI does: warnings are errors) |
| Live preview | `uv run --with sphinx-autobuild sphinx-autobuild docs docs/_build/html` |

### Adding a note

1. Create `docs/notes/<section>/<topic>.ipynb`, using the filename from the section's "Planned"
   list in `docs/notes/<section>/index.md`, e.g. `docs/notes/optimisation/convexity.ipynb`.
   The first Markdown cell must be a `# Title` heading. Tag code cells that only draw figures
   with `hide-input`, so the site shows the figure with the code collapsed. In the first
   figure cell, call `apply_style()` from `noblackbox.plotting` and take colours from that
   module, so figures match the site's colour scheme. Follow the
   writing standards in `docs/CLAUDE.md`: use the symbols and terms in `docs/notation.md`,
   define each one at its first use in the notebook, and add any new symbol to the notation
   page.
2. In `docs/notes/<section>/index.md`, add the notebook to the toctree, in reading order, with
   a numbered title: `<part>.<position> <Title> <notebook>`, e.g.
   `1.3 Newton's method <newtons_method>`. Remove it from the "Planned" list, and renumber any
   later entries if it goes in between. The toctrees are explicit, not globs, so the reading
   order and numbers are set by hand. A toctree entry for a notebook that
   doesn't exist yet fails the build, which is why planned notes are listed as plain text.
3. Put any from-scratch implementation in `src/noblackbox/`, with tests in `tests/`
   mirroring the package layout. The standards are in `src/CLAUDE.md`
   and `tests/CLAUDE.md`.

To add a new section, create `docs/notes/<section>/index.md` (copy an existing one), then add
`<part>. <Title> <notes/<section>/index>` to the "Notes" toctree in `docs/index.md` (which puts
it in the sidebar), and a linked row with the same part number to the table of parts in
`docs/notes/index.md`.

Notebooks are executed during the Sphinx build (`nb_execution_mode = "cache"` in `docs/conf.py`),
so outputs don't need to be committed. LaTeX works in Markdown cells with `$...$` and `$$...$$`.

## Publishing

Pushing to `main` runs `.github/workflows/docs.yml`, which builds the site and deploys it to
GitHub Pages. `ci.yml` runs ruff and pytest.
