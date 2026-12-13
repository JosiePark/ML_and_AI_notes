"""Tests for ``noblackbox.model_evaluation.splitting``."""

from __future__ import annotations

import numpy as np
import pytest

from noblackbox.model_evaluation.splitting import RandomSplit


def _make_data(n_examples: int, n_features: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(n_examples, n_features))
    y = rng.normal(size=n_examples)
    return X, y


class TestRandomSplit:
    def test_returns_list_of_one_split(self) -> None:
        X, y = _make_data(20)
        splitter = RandomSplit(test_fraction=0.2, rng=np.random.default_rng(0))

        splits = splitter.split(X, y)

        assert isinstance(splits, list)
        assert len(splits) == 1

    @pytest.mark.parametrize(
        ("n_examples", "test_fraction", "val_fraction", "expected_sizes"),
        [
            (20, 0.2, 0.0, (16, 0, 4)),
            (20, 0.25, 0.15, (12, 3, 5)),
            (9, 0.3, 0.2, (4, 2, 3)),  # 2.7 rounds to 3, 1.8 rounds to 2
            (3, 0.34, 0.33, (1, 1, 1)),
        ],
        ids=["no-val", "with-val", "rounding", "one-each"],
    )
    def test_sets_have_rounded_sizes(
        self,
        n_examples: int,
        test_fraction: float,
        val_fraction: float,
        expected_sizes: tuple[int, int, int],
    ) -> None:
        X, _ = _make_data(n_examples)
        splitter = RandomSplit(
            test_fraction=test_fraction, val_fraction=val_fraction, rng=np.random.default_rng(0)
        )

        (split,) = splitter.split(X)

        assert (len(split.train), len(split.val), len(split.test)) == expected_sizes

    @pytest.mark.parametrize(
        ("n_examples", "val_fraction"),
        [(20, 0.0), (20, 0.15), (9, 0.2), (3, 0.33)],
        ids=["n20-no-val", "n20-val", "n9", "n3"],
    )
    def test_sets_are_disjoint_and_cover_every_index_once(
        self, n_examples: int, val_fraction: float
    ) -> None:
        X, _ = _make_data(n_examples)
        splitter = RandomSplit(
            test_fraction=0.34 if n_examples == 3 else 0.3,
            val_fraction=val_fraction,
            rng=np.random.default_rng(0),
        )

        (split,) = splitter.split(X)

        all_indices = np.concatenate([split.train, split.val, split.test])
        np.testing.assert_array_equal(np.sort(all_indices), np.arange(n_examples))

    def test_indices_are_integers(self) -> None:
        X, _ = _make_data(20)
        splitter = RandomSplit(test_fraction=0.2, val_fraction=0.2, rng=np.random.default_rng(0))

        (split,) = splitter.split(X)

        for indices in (split.train, split.val, split.test):
            assert np.issubdtype(indices.dtype, np.integer)

    def test_val_is_empty_when_val_fraction_is_zero(self) -> None:
        X, _ = _make_data(20)
        splitter = RandomSplit(test_fraction=0.2, val_fraction=0.0, rng=np.random.default_rng(0))

        (split,) = splitter.split(X)

        assert split.val.shape == (0,)
        assert np.issubdtype(split.val.dtype, np.integer)

    def test_same_seed_gives_same_split(self) -> None:
        X, _ = _make_data(30)
        first = RandomSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X)[0]

        second = RandomSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X)[0]

        np.testing.assert_array_equal(first.train, second.train)
        np.testing.assert_array_equal(first.val, second.val)
        np.testing.assert_array_equal(first.test, second.test)

    def test_different_seeds_give_different_splits(self) -> None:
        """With n = 30 the chance two seeds give the same test set is negligible."""
        X, _ = _make_data(30)
        first = RandomSplit(0.2, rng=np.random.default_rng(0)).split(X)[0]

        second = RandomSplit(0.2, rng=np.random.default_rng(1)).split(X)[0]

        assert not np.array_equal(np.sort(first.test), np.sort(second.test))

    def test_split_is_shuffled(self) -> None:
        """The training set is not just the first n_train rows in order."""
        X, _ = _make_data(30)
        splitter = RandomSplit(0.2, rng=np.random.default_rng(0))

        (split,) = splitter.split(X)

        assert not np.array_equal(np.sort(split.train), np.arange(24))

    def test_does_not_modify_X_or_y(self) -> None:
        X, y = _make_data(20)
        X_copy, y_copy = X.copy(), y.copy()
        splitter = RandomSplit(test_fraction=0.2, val_fraction=0.2, rng=np.random.default_rng(0))

        splitter.split(X_copy, y_copy)

        np.testing.assert_array_equal(X_copy, X)
        np.testing.assert_array_equal(y_copy, y)

    def test_indices_select_matching_rows_of_X_and_y(self) -> None:
        """Indexing X and y with the same split keeps each row paired with its target."""
        X, _ = _make_data(20, n_features=1)
        y = X[:, 0] * 2.0 + 1.0
        splitter = RandomSplit(test_fraction=0.2, rng=np.random.default_rng(0))

        (split,) = splitter.split(X, y)

        # Exact arithmetic on the same floats, so equality to round-off is expected.
        np.testing.assert_allclose(y[split.test], X[split.test, 0] * 2.0 + 1.0, rtol=1e-12)
