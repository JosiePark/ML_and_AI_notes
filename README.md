# ML and AI Notes

[![CI](https://github.com/JosiePark/ML_and_AI_notes/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JosiePark/ML_and_AI_notes/actions/workflows/ci.yml)
[![Docs](https://github.com/JosiePark/ML_and_AI_notes/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/JosiePark/ML_and_AI_notes/actions/workflows/docs.yml)

Study notes and from-scratch Python implementations of machine learning and AI algorithms,
published as a website with [Sphinx](https://www.sphinx-doc.org/).

**Site:** https://josiepark.github.io/ML_and_AI_notes/

## Layout

```
docs/                     Sphinx source
├── conf.py
├── index.md              landing page
└── notes/                one folder per area, one Jupyter notebook (or .md file) per topic
src/ml_and_ai_notes/      reusable package imported by the notebooks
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
| Build the site | `uv run sphinx-build -b html docs docs/_build/html` |
| Live preview | `uv run --with sphinx-autobuild sphinx-autobuild docs docs/_build/html` |

### Adding a note

1. Create `docs/notes/<area>/<topic>.ipynb`, e.g. `docs/notes/supervised_learning/linear_regression.ipynb`.
   The first Markdown cell must be a `# Title` heading.
2. Put reusable code in a module under `src/ml_and_ai_notes/<area>/` with a test in `tests/<area>/`,
   then `from ml_and_ai_notes.<area>.<module> import ...` in the notebook.
3. New notebooks are picked up automatically by the glob toctree in `docs/notes/<area>/index.md`.
   For a new area, also create `docs/notes/<area>/index.md` (copy `supervised_learning/index.md`);
   `docs/notes/index.md` picks up every `<area>/index` automatically.

Notebooks are executed during the Sphinx build (`nb_execution_mode = "cache"` in `docs/conf.py`),
so outputs don't need to be committed. LaTeX works in Markdown cells with `$...$` and `$$...$$`.

## Publishing

Pushing to `main` runs `.github/workflows/docs.yml`, which builds the site and deploys it to
GitHub Pages. `ci.yml` runs ruff and pytest.
