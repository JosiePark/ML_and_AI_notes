# Coding standards for `src/`

These standards apply to the `ml_and_ai_notes` package. The package contains from-scratch implementations of the algorithms explained in the notes (`docs/notes/`). The goal is **clarity for learning**, so prefer readable code that mirrors the maths over clever or highly optimised code.

## Package layout

```
ml_and_ai_notes/
├── optimisation/
│   ├── base.py                 # Optimiser: abstract parent, runs the training loop
│   └── gradient_descent.py     # BatchGradientDescent, StochasticGradientDescent, MiniBatchGradientDescent
└── supervised_learning/
    ├── base.py                 # LinearModel: abstract parent, fit() via an optimiser
    ├── linear_regression.py    # LinearRegression
    └── logistic_regression.py  # LogisticRegression, sigmoid
```

- **Package names follow the notes.** Folders in `src/ml_and_ai_notes/` mirror `docs/notes/` (e.g. `supervised_learning/`), and each model's module matches its notebook (`linear_regression.py` ↔ `linear_regression.ipynb`). Future areas get their own package, e.g. `unsupervised_learning/`.
- **Models and optimisers are connected by composition.** A model takes an optimiser in its constructor and passes its own `_gradient` and `_objective` methods to `optimiser.minimise`. The model computes the gradient, and the optimiser decides how to step.

- **Model-agnostic code goes in `optimisation/`.** Optimisers must not know which model they are optimising. They take a gradient function as an argument and never import from `supervised_learning/`.
- **Model-specific code goes in that model's module.** This includes the prediction function, objective, gradient, and any closed-form solver.
- Imports go one way only: `supervised_learning` may import from `optimisation`, never the reverse.
- Every package directory has an `__init__.py` with a one-line module docstring.
- Use UK spelling in names and docs (`optimisation`, `minimise`), to match the notes.

## Dependencies

- The only runtime dependencies are **NumPy** and **Matplotlib**. Do not use scikit-learn, SciPy, PyTorch or similar in `src/`: the point is to implement the algorithms ourselves. These libraries may be used in `tests/` only, to check results.
- Matplotlib is for plotting helpers only. Algorithm code must not import it.
- Add a dependency only after asking, and then with `uv add`.

## Style

- Ruff (configured in `pyproject.toml`) is the source of truth for formatting, import order and lint rules. Run `uv run ruff check src tests` and `uv run ruff format src tests` before finishing.
- Prefer **object-oriented** code. See "Object-oriented design" below.
- Name variables after the notation in the notes where it is standard: `X`, `y`, `y_hat`, `w`, `b`, `learning_rate` (not `eta` or `lr` in public signatures).
- Vectorise with NumPy. Avoid Python loops over samples, except where the loop is the algorithm (e.g. iterating over mini-batches).
- No `print` in library code. Return values instead, e.g. a history of the objective for plotting.

## Object-oriented design

- **Algorithms are classes.** Each optimiser and each model is a class, configured through its constructor (hyperparameters such as `learning_rate` and `batch_size`) and used through its methods (e.g. `minimise`, `fit`, `predict`).
- **Shared behaviour lives in an abstract parent class.** Each family has an abstract base class (`abc.ABC`) in a `base.py` module, e.g. `optimisation/base.py` defines `Optimiser`. The parent implements everything that is the same across the family. Subclasses implement only what differs, through methods marked `@abstractmethod`.
- **Use the template-method pattern.** A public method on the parent (e.g. `Optimiser.minimise`) runs the overall algorithm and calls protected hooks (e.g. `_step`, `_reset`) where subclasses differ. Subclasses override the hooks, not the public method.
- **Named variants may be their own subclasses.** When an algorithm has well-known named variants that differ only in a setting, each variant may be a subclass that fixes that setting in its constructor. This makes the variant explicit and lets its docstring show its own maths. For example, `BatchGradientDescent`, `StochasticGradientDescent` and `MiniBatchGradientDescent` each fix `batch_size`. Settings that are not a named variant (e.g. `learning_rate`) stay as constructor arguments.
- **Related subclasses may share a module.** Several classes may live in one file if they are all children of the same parent and share its common logic, e.g. the three gradient descent variants in `optimisation/gradient_descent.py`. Logic the variants share goes in the parent, never copied between siblings beyond a one-line method body. Unrelated classes, or classes from different families, go in separate modules.
- **Prefer composition between families.** A model takes an optimiser instance as an argument (e.g. `LinearRegression(optimiser=GradientDescent(...))`) rather than inheriting from it.
- Keep inheritance shallow: one abstract parent and its concrete subclasses.
- Name protected methods with a leading underscore. Store constructor arguments as attributes with the same names. Store values learned during fitting with a trailing underscore (e.g. `self.w_`, `self.b_`), so they are distinct from settings.
- Return structured results as `@dataclass` objects (e.g. `OptimisationResult`), not tuples or dicts.
- Small, stateless mathematical helpers (e.g. `sigmoid`, or a loss and its gradient) may be plain module-level functions. Classes use them.

## Array conventions

- `X` has shape `(n_samples, n_features)`.
- `y`, `y_hat` and per-sample quantities have shape `(n_samples,)`.
- `w` has shape `(n_features,)`, and `b` is a `float`.
- Validate shapes at public entry points and raise `ValueError` with a message that states the expected and actual shapes.
- Never modify input arrays in place. Copy first if needed.

## Randomness

- Classes and functions that use randomness (shuffling, initialisation) take an `rng: np.random.Generator | None = None` argument (for classes, in the constructor) and fall back to `np.random.default_rng()` when it is `None`.
- Never use `np.random.seed` or the legacy global `np.random.*` functions.

## Type hints

- All public functions have full type hints, using `from __future__ import annotations` and modern syntax (`X | None`, `list[float]`).
- Annotate arrays as plain `np.ndarray`. Do not use `numpy.typing` (`npt.NDArray`) or an alias such as `Array`. Shapes and dtypes are documented in the docstring instead.
- Gradient and objective callbacks are typed with `collections.abc.Callable`.

## Docstrings

Use **NumPy-style** docstrings (rendered by `sphinx.ext.napoleon` and `sphinx-autoapi`). Document a class's constructor arguments in the class docstring, not in `__init__`. Abstract methods document what subclasses must do. Every public class, method and function has:

- a one-line summary;
- the maths it implements, in LaTeX, using the **same notation as the notes**;
- a description of what the parameters are;
- `Parameters` and `Returns` sections, with array shapes;
- `Raises`, if it raises.

```python
def mse(y: np.ndarray, y_hat: np.ndarray) -> float:
    r"""Mean squared error.

    .. math::

        J = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2

    Parameters
    ----------
    y : ndarray of shape (n_samples,)
        Observed targets.
    y_hat : ndarray of shape (n_samples,)
        Predicted targets.

    Returns
    -------
    float
        The mean squared error.
    """
```

Use raw strings (`r"""..."""`) for docstrings that contain LaTeX.

## Tests

Every public class, method and function needs tests. The testing standards are in `tests/CLAUDE.md`. To generate tests, use the `test-writer` agent (`.claude/agents/test-writer.md`).

After adding or changing a public class, method, function or docstring in `src/`, use the `test-writer` agent to add or update its tests before finishing. This also applies when the user has written the change and asks for a review. Tell the user which tests were added or changed, and pass on the agent's report of any failures or likely bugs.

## Working on this code

- The user writes the algorithm implementations themselves, to learn. Unless asked to implement something, explain, review or suggest, and leave the implementation to them.
- When a function in `src/` changes, check whether the notebooks in `docs/notes/` use it, and update them if needed.
