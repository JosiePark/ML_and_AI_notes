# Testing standards for `tests/`

These standards apply to all tests of the `noblackbox` package. The code conventions in `src/CLAUDE.md` (array shapes, naming, randomness) apply here too.

Tests serve two purposes in this project: they check that the code is correct, and they check that it **implements the maths in the notes**. A test that only shows the code runs without error is not enough.

## Layout and naming

- Mirror the package structure: the tests for `src/noblackbox/optimisation/base.py` go in `tests/optimisation/test_base.py`.
- Every subdirectory of `tests/` has an empty `__init__.py`, so test files with the same name in different folders do not clash.
- Group the tests for one class in a `Test<ClassName>` class (e.g. `TestOptimiser`), with no `__init__` and no shared mutable state. Module-level functions get plain `test_` functions.
- Name tests after the behaviour they check, not the method they call: `test_full_batch_yields_all_rows_once`, not `test_batches`.
- Shared fixtures used by more than one file go in a `conftest.py` in the nearest common folder. Fixtures used by one file stay in that file.

## What to test

For every public class, method and function, cover the following, where they apply:

1. **The maths.** Check the result against a value derived by hand or an independent calculation. For example:
   - an objective returns a value computed by hand on a dataset of 2–3 examples;
   - a gradient matches a central finite-difference approximation of its objective;
   - an optimiser converges to the closed-form solution (e.g. `np.linalg.lstsq`) on a small, well-conditioned problem.
2. **Shapes and types.** Outputs have the documented shape and dtype.
3. **Documented behaviour.** Every claim in the docstring is tested, e.g. "the last batch may be smaller", "`tol=None` disables early stopping", "`params0` is not modified".
4. **Edge cases.** For example, one example, one feature, `batch_size` equal to or larger than `n_examples`, and `n_examples` not a multiple of `batch_size`.
5. **Errors.** Each documented `ValueError` is raised for invalid input, checked with `pytest.raises(ValueError, match=...)` so the test also pins down the message.
6. **Inputs are not modified.** Pass a copy, then compare it with the original afterwards.

Test through the **public interface**. Do not call protected methods (`_step`, `_batches`, ...) directly, except to test a hook that subclasses rely on, and then say why in the test's docstring.

## Abstract base classes

- Test an abstract parent through a **minimal concrete subclass** defined in the test file (e.g. `class _DummyOptimiser(Optimiser)` whose `_step` returns `params - learning_rate * grad`). This tests the parent's shared behaviour without depending on any real subclass.
- Also test that the abstract class itself cannot be instantiated (`pytest.raises(TypeError)`).
- Each real subclass gets its own test file covering only what it adds, e.g. its update rule.

## Writing the tests

- **Arrange, act, assert.** Each test sets up its inputs, makes one call, and checks the result. Keep one behaviour per test.
- **Parametrise instead of copying.** Use `@pytest.mark.parametrize` with readable `ids` for the same check over several inputs (e.g. `batch_size` in `[None, 1, 7, 100]`).
- **Compare floats with tolerances**, never with `==`. Use `np.testing.assert_allclose(actual, expected, rtol=..., atol=...)` and choose the tolerance deliberately. Exact closed-form checks use tight tolerances (e.g. `rtol=1e-10`). Iterative optimisers use looser ones (e.g. `atol=1e-4`), with a comment saying why.
- **Keep randomness deterministic.** Create data with `np.random.default_rng(seed)` inside a fixture or test, and pass seeded generators to the code under test. Never rely on global random state.
- **Keep data small and well-conditioned.** Use a few dozen examples and a few features, with known true parameters (e.g. `y = 2x + 1`, with or without noise), so failures are easy to diagnose and the suite stays fast.
- **Use a docstring for anything non-obvious.** Each test may have a one-line docstring. Use it when the test name alone does not explain what is being checked or why the expected value is right.

## Dependencies

- Tests may use NumPy, pytest and the standard library. Ask before adding a reference library (e.g. scikit-learn) as a dev dependency.
- Do not import Matplotlib in tests, except in tests of plotting helpers (e.g. `tests/test_plotting.py`), which may read `matplotlib.rcParams`. Wrap each such test in `matplotlib.rc_context()` so style changes do not leak into other tests, and never draw or save figures.

## Code that is not implemented yet

The user writes the implementations themselves, so tests are often written first (test-driven development). Write tests for the **documented, intended behaviour**, even if the method currently raises `NotImplementedError`. Never write a test that asserts `NotImplementedError` is raised by unfinished code. Failures caused by `NotImplementedError` are expected and are not bugs.

A hook in `tests/conftest.py` reports any test that fails *only* because of `NotImplementedError` as `xfail` ("not implemented yet"), so CI stays green while work is in progress. Do not remove it or work around it. For the same reason, never catch `NotImplementedError` (or its parent `RuntimeError`) in a way that would turn unfinished code into a pass or an ordinary failure.

## Running

- Run the suite with `uv run pytest`. Coverage is reported automatically (see `pyproject.toml`).
- Run lint with `uv run ruff check tests` and formatting with `uv run ruff format tests`.
