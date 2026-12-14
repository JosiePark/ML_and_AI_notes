"""Tests for ``noblackbox.model_evaluation.splitting``."""

from __future__ import annotations

import numpy as np
import pytest

from noblackbox.model_evaluation.base import Split
from noblackbox.model_evaluation.splitting import (
    GroupSplit,
    RandomSplit,
    StratifiedSplit,
    TemporalSplit,
)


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

    def test_times_are_ignored(self) -> None:
        """Passing (even unsorted) times gives the same split as not passing them."""
        X, _ = _make_data(30)
        times = np.random.default_rng(3).permutation(30)
        without = RandomSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X)[0]

        with_times = RandomSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X, times=times)[0]

        np.testing.assert_array_equal(with_times.train, without.train)
        np.testing.assert_array_equal(with_times.val, without.val)
        np.testing.assert_array_equal(with_times.test, without.test)

    def test_groups_are_ignored(self) -> None:
        """Passing groups gives the same split as not passing them (groups are scattered)."""
        X, _ = _make_data(30)
        groups = np.repeat(np.arange(6), 5)
        without = RandomSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X)[0]

        with_groups = RandomSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X, groups=groups)[0]

        np.testing.assert_array_equal(with_groups.train, without.train)
        np.testing.assert_array_equal(with_groups.val, without.val)
        np.testing.assert_array_equal(with_groups.test, without.test)


def _make_labels(class_counts: dict, seed: int = 0) -> np.ndarray:
    """Labels with the given count of each class, in shuffled order."""
    y = np.concatenate([np.full(count, label) for label, count in class_counts.items()])
    return np.random.default_rng(seed).permutation(y)


def _counts_per_class(y: np.ndarray, indices: np.ndarray, labels: list) -> list[int]:
    """Number of examples of each label (in the order given) among ``y[indices]``."""
    return [int(np.sum(y[indices] == label)) for label in labels]


class TestStratifiedSplit:
    def test_raises_when_y_is_none(self) -> None:
        X, _ = _make_data(20)
        splitter = StratifiedSplit(test_fraction=0.2, rng=np.random.default_rng(0))

        with pytest.raises(ValueError, match="y must not be None"):
            splitter.split(X)

    def test_returns_list_of_one_split(self) -> None:
        y = _make_labels({0: 12, 1: 8})
        X, _ = _make_data(len(y))
        splitter = StratifiedSplit(test_fraction=0.2, rng=np.random.default_rng(0))

        splits = splitter.split(X, y)

        assert isinstance(splits, list)
        assert len(splits) == 1

    @pytest.mark.parametrize(
        ("class_counts", "test_fraction", "val_fraction", "expected"),
        [
            # n_test = 15; ideal shares 7.5, 4.5, 3.0 -> floors 7, 4, 3, one left over;
            # remainders 0.5, 0.5, 0 tie, so the leftover goes to the first class.
            ({0: 50, 1: 30, 2: 20}, 0.15, 0.0, ([42, 26, 17], [0, 0, 0], [8, 4, 3])),
            # n_val = 15 too, shared the same way.
            ({0: 50, 1: 30, 2: 20}, 0.15, 0.15, ([34, 22, 14], [8, 4, 3], [8, 4, 3])),
            # n_test = n_val = 3; ideal shares 1.5, 0.75, 0.75 -> floors 1, 0, 0, two left
            # over, which go to the two largest remainders (0.75, 0.75), not class 0 (0.5).
            ({0: 6, 1: 3, 2: 3}, 0.25, 0.25, ([4, 1, 1], [1, 1, 1], [1, 1, 1])),
            # n_test = round(2.04) = 2, n_val = round(1.02) = 1; every ideal share ties,
            # so the leftovers go to the earliest labels. Class 0 gets no training examples.
            ({0: 2, 1: 2, 2: 2}, 0.34, 0.17, ([0, 1, 2], [1, 0, 0], [1, 1, 0])),
            # Labels given in non-sorted order: allocation still follows sorted order.
            # n_test = 2, ideal 0.5, 0.5, 1.0 for labels 0, 1, 2 -> [1, 0, 1].
            ({2: 4, 1: 2, 0: 2}, 0.25, 0.0, ([1, 2, 3], [0, 0, 0], [1, 0, 1])),
        ],
        ids=["50-30-20-test", "50-30-20-test-val", "largest-remainder", "ties", "label-order"],
    )
    def test_per_class_counts_follow_largest_remainder_allocation(
        self,
        class_counts: dict,
        test_fraction: float,
        val_fraction: float,
        expected: tuple[list[int], list[int], list[int]],
    ) -> None:
        """Per-class (train, val, test) counts match hand-computed largest-remainder shares."""
        y = _make_labels(class_counts)
        X, _ = _make_data(len(y))
        labels = sorted(class_counts)
        splitter = StratifiedSplit(
            test_fraction=test_fraction, val_fraction=val_fraction, rng=np.random.default_rng(0)
        )

        (split,) = splitter.split(X, y)

        actual = tuple(
            _counts_per_class(y, indices, labels)
            for indices in (split.train, split.val, split.test)
        )
        assert actual == expected

    @pytest.mark.parametrize(
        ("class_counts", "test_fraction", "val_fraction", "expected_sizes"),
        [
            ({0: 50, 1: 30, 2: 20}, 0.15, 0.15, (70, 15, 15)),
            ({0: 7, 1: 2}, 0.3, 0.2, (4, 2, 3)),  # 2.7 rounds to 3, 1.8 rounds to 2
            ({0: 5, 1: 5}, 0.25, 0.0, (8, 0, 2)),  # round(2.5) == 2
            ({0: 11, 1: 5, 2: 3, 3: 1}, 0.3, 0.2, (10, 4, 6)),
        ],
        ids=["100", "rounding", "round-half-even", "four-classes"],
    )
    def test_sets_have_sizes_from_splitter(
        self,
        class_counts: dict,
        test_fraction: float,
        val_fraction: float,
        expected_sizes: tuple[int, int, int],
    ) -> None:
        y = _make_labels(class_counts)
        X, _ = _make_data(len(y))
        splitter = StratifiedSplit(
            test_fraction=test_fraction, val_fraction=val_fraction, rng=np.random.default_rng(0)
        )

        (split,) = splitter.split(X, y)

        assert (len(split.train), len(split.val), len(split.test)) == expected_sizes

    @pytest.mark.parametrize(
        ("class_counts", "val_fraction"),
        [
            ({0: 50, 1: 30, 2: 20}, 0.0),
            ({0: 50, 1: 30, 2: 20}, 0.15),
            ({0: 11, 1: 5, 2: 3, 3: 1}, 0.2),
            ({0: 2, 1: 2, 2: 2}, 0.17),
        ],
        ids=["no-val", "with-val", "four-classes", "tiny-classes"],
    )
    def test_sets_are_disjoint_and_cover_every_index_once(
        self, class_counts: dict, val_fraction: float
    ) -> None:
        y = _make_labels(class_counts)
        X, _ = _make_data(len(y))
        splitter = StratifiedSplit(
            test_fraction=0.34 if len(y) == 6 else 0.3,
            val_fraction=val_fraction,
            rng=np.random.default_rng(0),
        )

        (split,) = splitter.split(X, y)

        all_indices = np.concatenate([split.train, split.val, split.test])
        np.testing.assert_array_equal(np.sort(all_indices), np.arange(len(y)))

    def test_indices_are_integers(self) -> None:
        y = _make_labels({0: 12, 1: 8})
        X, _ = _make_data(len(y))
        splitter = StratifiedSplit(0.2, 0.2, rng=np.random.default_rng(0))

        (split,) = splitter.split(X, y)

        for indices in (split.train, split.val, split.test):
            assert np.issubdtype(indices.dtype, np.integer)

    def test_raises_when_class_too_small_for_test_and_val(self) -> None:
        """Five 1-example classes, n_test = n_val = 1: ties give class 0 both, so -1 train."""
        y = np.array([0, 1, 2, 3, 4])
        X, _ = _make_data(len(y))
        splitter = StratifiedSplit(0.2, 0.2, rng=np.random.default_rng(0))

        with pytest.raises(ValueError, match="too small to split"):
            splitter.split(X, y)

    def test_val_is_empty_when_val_fraction_is_zero(self) -> None:
        y = _make_labels({0: 12, 1: 8})
        X, _ = _make_data(len(y))
        splitter = StratifiedSplit(
            test_fraction=0.2, val_fraction=0.0, rng=np.random.default_rng(0)
        )

        (split,) = splitter.split(X, y)

        assert split.val.shape == (0,)
        assert np.issubdtype(split.val.dtype, np.integer)

    def test_same_seed_gives_same_split(self) -> None:
        y = _make_labels({0: 15, 1: 10, 2: 5})
        X, _ = _make_data(len(y))
        first = StratifiedSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X, y)[0]

        second = StratifiedSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X, y)[0]

        np.testing.assert_array_equal(first.train, second.train)
        np.testing.assert_array_equal(first.val, second.val)
        np.testing.assert_array_equal(first.test, second.test)

    def test_different_seeds_give_different_splits(self) -> None:
        """With 30 examples the chance two seeds pick the same test set is negligible."""
        y = _make_labels({0: 15, 1: 10, 2: 5})
        X, _ = _make_data(len(y))
        first = StratifiedSplit(0.2, rng=np.random.default_rng(0)).split(X, y)[0]

        second = StratifiedSplit(0.2, rng=np.random.default_rng(1)).split(X, y)[0]

        assert not np.array_equal(np.sort(first.test), np.sort(second.test))

    def test_works_with_string_labels(self) -> None:
        """Sorted label order is ant, bee, cat: the tied leftovers go to ant and bee."""
        y = np.array(["cat", "bee", "ant", "cat", "ant", "bee"])
        X, _ = _make_data(len(y))
        splitter = StratifiedSplit(test_fraction=0.34, rng=np.random.default_rng(0))

        (split,) = splitter.split(X, y)

        labels = ["ant", "bee", "cat"]
        assert _counts_per_class(y, split.test, labels) == [1, 1, 0]
        assert _counts_per_class(y, split.train, labels) == [1, 1, 2]

    def test_sets_are_shuffled_not_grouped_by_class(self) -> None:
        """With 2 x 20 training examples, a class-sorted order after shuffling is negligible."""
        y = np.repeat([0, 1], 25)
        X, _ = _make_data(len(y))
        splitter = StratifiedSplit(0.2, rng=np.random.default_rng(0))

        (split,) = splitter.split(X, y)

        assert not np.all(np.diff(y[split.train]) >= 0)
        assert not np.all(np.diff(split.train) >= 0)

    def test_does_not_modify_X_or_y(self) -> None:
        y = _make_labels({0: 12, 1: 8})
        X, _ = _make_data(len(y))
        X_copy, y_copy = X.copy(), y.copy()
        splitter = StratifiedSplit(0.2, 0.2, rng=np.random.default_rng(0))

        splitter.split(X_copy, y_copy)

        np.testing.assert_array_equal(X_copy, X)
        np.testing.assert_array_equal(y_copy, y)

    @pytest.mark.parametrize(
        ("class_counts", "total", "expected"),
        [
            ([50, 30, 20], 15, [8, 4, 3]),  # 7.5, 4.5, 3.0: tie goes to the first class
            ([1, 1, 1], 2, [1, 1, 0]),  # all tie at 2/3: earliest classes win
            ([6, 3, 3], 3, [1, 1, 1]),  # 1.5, 0.75, 0.75: largest remainders win
            ([7, 5, 3, 1], 9, [4, 3, 2, 0]),  # 3.9375, 2.8125, 1.6875, 0.5625
            ([3, 3, 3], 0, [0, 0, 0]),
            ([10], 4, [4]),
        ],
        ids=["50-30-20", "all-tie", "largest-remainder", "four-classes", "zero-total", "one-class"],
    )
    def test_allocate_matches_hand_computed_largest_remainder(
        self, class_counts: list[int], total: int, expected: list[int]
    ) -> None:
        """Called directly because the user asked for the private helper to be pinned down."""
        actual = StratifiedSplit._allocate(np.array(class_counts), total)

        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize(
        ("class_counts", "total"),
        [([50, 30, 20], 15), ([97, 2, 1], 13), ([7, 5, 3, 1], 9), ([4, 4, 4, 4, 4, 4, 4], 10)],
        ids=["50-30-20", "skewed", "four-classes", "seven-equal"],
    )
    def test_allocate_sums_to_total_and_is_within_one_of_ideal(
        self, class_counts: list[int], total: int
    ) -> None:
        """Called directly because the user asked for the private helper to be pinned down."""
        counts = np.array(class_counts)
        ideal = total * counts / counts.sum()

        actual = StratifiedSplit._allocate(counts, total)

        assert actual.sum() == total
        assert np.all(np.abs(actual - ideal) < 1)
        assert np.issubdtype(actual.dtype, np.integer)

    def test_times_are_ignored(self) -> None:
        """Passing (even unsorted) times gives the same split as not passing them."""
        y = _make_labels({0: 15, 1: 10, 2: 5})
        X, _ = _make_data(len(y))
        times = np.random.default_rng(3).permutation(len(y))
        without = StratifiedSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X, y)[0]

        with_times = StratifiedSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(
            X, y, times=times
        )[0]

        np.testing.assert_array_equal(with_times.train, without.train)
        np.testing.assert_array_equal(with_times.val, without.val)
        np.testing.assert_array_equal(with_times.test, without.test)

    def test_groups_are_ignored(self) -> None:
        """Passing groups gives the same split as not passing them."""
        y = _make_labels({0: 15, 1: 10, 2: 5})
        X, _ = _make_data(len(y))
        groups = np.repeat(np.arange(6), 5)
        without = StratifiedSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X, y)[0]

        with_groups = StratifiedSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(
            X, y, groups=groups
        )[0]

        np.testing.assert_array_equal(with_groups.train, without.train)
        np.testing.assert_array_equal(with_groups.val, without.val)
        np.testing.assert_array_equal(with_groups.test, without.test)


class TestTemporalSplit:
    def test_returns_list_of_one_split(self) -> None:
        X, _ = _make_data(10)
        splitter = TemporalSplit(test_fraction=0.2)

        splits = splitter.split(X)

        assert isinstance(splits, list)
        assert len(splits) == 1

    @pytest.mark.parametrize(
        ("n_examples", "test_fraction", "val_fraction", "expected"),
        [
            # n_test = 2, n_val = 3, n_train = 5
            (10, 0.2, 0.3, ([0, 1, 2, 3, 4], [5, 6, 7], [8, 9])),
            # n_test = round(2.7) = 3, n_val = round(1.8) = 2, n_train = 4
            (9, 0.3, 0.2, ([0, 1, 2, 3], [4, 5], [6, 7, 8])),
            # n_test = round(2.5) = 2 (round half to even), n_train = 8
            (10, 0.25, 0.0, ([0, 1, 2, 3, 4, 5, 6, 7], [], [8, 9])),
            # n_test = round(1.02) = 1, n_val = round(0.99) = 1, n_train = 1
            (3, 0.34, 0.33, ([0], [1], [2])),
        ],
        ids=["n10-with-val", "n9-rounding", "round-half-even-no-val", "n3-one-each"],
    )
    def test_sets_are_consecutive_blocks_of_rows(
        self,
        n_examples: int,
        test_fraction: float,
        val_fraction: float,
        expected: tuple[list[int], list[int], list[int]],
    ) -> None:
        """Train is the first n_train rows, val the next n_val, test the last n_test."""
        X, _ = _make_data(n_examples)
        splitter = TemporalSplit(test_fraction=test_fraction, val_fraction=val_fraction)

        (split,) = splitter.split(X)

        np.testing.assert_array_equal(split.train, expected[0])
        np.testing.assert_array_equal(split.val, expected[1])
        np.testing.assert_array_equal(split.test, expected[2])

    @pytest.mark.parametrize(
        ("n_examples", "test_fraction", "val_fraction", "expected_sizes"),
        [
            (20, 0.2, 0.0, (16, 0, 4)),
            (20, 0.25, 0.15, (12, 3, 5)),
            (9, 0.3, 0.2, (4, 2, 3)),  # 2.7 rounds to 3, 1.8 rounds to 2
            (10, 0.25, 0.0, (8, 0, 2)),  # round(2.5) == 2
        ],
        ids=["no-val", "with-val", "rounding", "round-half-even"],
    )
    def test_sets_have_rounded_sizes(
        self,
        n_examples: int,
        test_fraction: float,
        val_fraction: float,
        expected_sizes: tuple[int, int, int],
    ) -> None:
        X, _ = _make_data(n_examples)
        splitter = TemporalSplit(test_fraction=test_fraction, val_fraction=val_fraction)

        (split,) = splitter.split(X)

        assert (len(split.train), len(split.val), len(split.test)) == expected_sizes

    @pytest.mark.parametrize(
        ("n_examples", "val_fraction"),
        [(20, 0.0), (20, 0.15), (9, 0.2), (31, 0.1)],
        ids=["n20-no-val", "n20-val", "n9", "n31"],
    )
    def test_sets_are_disjoint_and_cover_every_index_once(
        self, n_examples: int, val_fraction: float
    ) -> None:
        X, _ = _make_data(n_examples)
        splitter = TemporalSplit(test_fraction=0.3, val_fraction=val_fraction)

        (split,) = splitter.split(X)

        all_indices = np.concatenate([split.train, split.val, split.test])
        np.testing.assert_array_equal(np.sort(all_indices), np.arange(n_examples))

    def test_every_training_row_comes_before_every_val_and_test_row(self) -> None:
        """Train on the past, test on the future: concatenating the sets gives 0, ..., n - 1."""
        X, _ = _make_data(31)
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.1)

        (split,) = splitter.split(X)

        np.testing.assert_array_equal(
            np.concatenate([split.train, split.val, split.test]), np.arange(31)
        )

    def test_indices_are_integers(self) -> None:
        X, _ = _make_data(20)
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.2)

        (split,) = splitter.split(X)

        for indices in (split.train, split.val, split.test):
            assert np.issubdtype(indices.dtype, np.integer)

    def test_val_is_empty_when_val_fraction_is_zero(self) -> None:
        X, _ = _make_data(20)
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.0)

        (split,) = splitter.split(X)

        assert split.val.shape == (0,)
        assert np.issubdtype(split.val.dtype, np.integer)

    @pytest.mark.parametrize("seed", [None, 0, 1], ids=["no-rng", "seed-0", "seed-1"])
    def test_split_does_not_depend_on_rng(self, seed: int | None) -> None:
        """Nothing is shuffled, so every rng (or none) gives the same hand-computed split."""
        X, _ = _make_data(10)
        rng = None if seed is None else np.random.default_rng(seed)
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.3, rng=rng)

        (split,) = splitter.split(X)

        np.testing.assert_array_equal(split.train, np.arange(5))
        np.testing.assert_array_equal(split.val, np.arange(5, 8))
        np.testing.assert_array_equal(split.test, np.arange(8, 10))

    def test_repeated_calls_give_the_same_split(self) -> None:
        X, _ = _make_data(10)
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.3)
        first = splitter.split(X)[0]

        second = splitter.split(X)[0]

        np.testing.assert_array_equal(first.train, second.train)
        np.testing.assert_array_equal(first.val, second.val)
        np.testing.assert_array_equal(first.test, second.test)

    def test_groups_are_ignored(self) -> None:
        """Groups straddling the boundaries do not move them: the split is still by position."""
        X, _ = _make_data(10)
        groups = np.array([0, 1, 0, 1, 2, 2, 0, 1, 2, 0])
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.3, rng=np.random.default_rng(7))

        (split,) = splitter.split(X, groups=groups)

        np.testing.assert_array_equal(split.train, np.arange(5))
        np.testing.assert_array_equal(split.val, np.arange(5, 8))
        np.testing.assert_array_equal(split.test, np.arange(8, 10))

    @pytest.mark.parametrize(
        "y",
        [None, np.arange(10.0)[::-1].copy(), np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0])],
        ids=["no-y", "decreasing-y", "labels"],
    )
    def test_y_is_ignored(self, y: np.ndarray | None) -> None:
        X, _ = _make_data(10)
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.3)

        (split,) = splitter.split(X, y)

        np.testing.assert_array_equal(split.train, np.arange(5))
        np.testing.assert_array_equal(split.val, np.arange(5, 8))
        np.testing.assert_array_equal(split.test, np.arange(8, 10))

    # --- times ---------------------------------------------------------------------

    @pytest.mark.parametrize(
        "times",
        [
            np.arange(10),
            np.array([0, 0, 1, 1, 1, 2, 5, 5, 9, 9]),
            np.full(10, 7),
            np.array([-3.5, -1.0, 0.0, 0.0, 0.25, 0.25, 1.0, 2.0, 2.0, 100.0]),
        ],
        ids=["increasing-ints", "ints-with-ties", "all-equal", "floats-with-ties"],
    )
    def test_non_decreasing_times_are_accepted(self, times: np.ndarray) -> None:
        """Equal times are allowed, and the split is still by position."""
        X, _ = _make_data(10)
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.3)

        (split,) = splitter.split(X, times=times)

        np.testing.assert_array_equal(split.train, np.arange(5))
        np.testing.assert_array_equal(split.val, np.arange(5, 8))
        np.testing.assert_array_equal(split.test, np.arange(8, 10))

    def test_datetime64_times_are_accepted(self) -> None:
        X, _ = _make_data(10)
        times = np.array(
            [
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
                "2024-01-05",
                "2024-02-01",
                "2024-02-01",
                "2024-03-10",
                "2024-06-30",
                "2025-01-01",
                "2025-01-01",
            ],
            dtype="datetime64[D]",
        )
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.3)

        (split,) = splitter.split(X, times=times)

        np.testing.assert_array_equal(split.train, np.arange(5))
        np.testing.assert_array_equal(split.val, np.arange(5, 8))
        np.testing.assert_array_equal(split.test, np.arange(8, 10))

    @pytest.mark.parametrize(
        ("times", "message"),
        [
            # times[1] = 0 < times[0] = 1: the very first pair
            (np.array([1, 0, 2, 3, 4, 5, 6, 7, 8, 9]), r"decreases at row 1: 1 then 0"),
            # a tie (2, 2) then a drop to 1 at row 4; the later drop at row 8 is not named
            (np.array([0, 1, 2, 2, 1, 3, 4, 5, 4, 9]), r"decreases at row 4: 2 then 1"),
            # only the last pair is out of order
            (np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 7]), r"decreases at row 9: 8 then 7"),
            # completely reversed
            (np.arange(10)[::-1].copy(), r"decreases at row 1: 9 then 8"),
        ],
        ids=["first-row", "after-tie", "last-row", "reversed"],
    )
    def test_decreasing_times_raise_naming_first_bad_row(
        self, times: np.ndarray, message: str
    ) -> None:
        X, _ = _make_data(10)
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.3)

        with pytest.raises(ValueError, match=r"needs the rows in time order.*" + message):
            splitter.split(X, times=times)

    def test_decreasing_datetime64_times_raise_naming_first_bad_row(self) -> None:
        X, _ = _make_data(4)
        times = np.array(["2024-01-01", "2024-01-03", "2024-01-02", "2024-01-04"], "datetime64[D]")
        splitter = TemporalSplit(test_fraction=0.25)

        with pytest.raises(ValueError, match=r"decreases at row 2: 2024-01-03 then 2024-01-02"):
            splitter.split(X, times=times)

    def test_times_are_checked_not_sorted(self) -> None:
        """Rows out of time order raise rather than being sorted into order."""
        X, _ = _make_data(5)
        times = np.array([4, 2, 0, 1, 3])
        splitter = TemporalSplit(test_fraction=0.2)

        with pytest.raises(ValueError, match="decreases at row 1"):
            splitter.split(X, times=times)

    def test_indices_are_row_positions_whatever_the_time_values(self) -> None:
        """Irregular gaps and ties in times do not move the boundaries: split is by count."""
        X, _ = _make_data(10)
        times = np.array([0, 0, 0, 0, 0, 0, 0, 1000, 1000, 1001])
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.3)

        (split,) = splitter.split(X, times=times)

        # A split by time value would put rows 0-6 (all at t = 0) together; this one cuts
        # them after row 4.
        np.testing.assert_array_equal(split.train, np.arange(5))
        np.testing.assert_array_equal(split.val, np.arange(5, 8))
        np.testing.assert_array_equal(split.test, np.arange(8, 10))

    def test_times_with_wrong_length_raises(self) -> None:
        """The shape check in Splitter.split applies to TemporalSplit too."""
        X, _ = _make_data(10)
        splitter = TemporalSplit(test_fraction=0.2)

        with pytest.raises(ValueError, match="times must be 1-D with one entry per example"):
            splitter.split(X, times=np.arange(9))

    def test_does_not_modify_X_y_or_times(self) -> None:
        X, y = _make_data(10)
        times = np.array([0, 1, 1, 3, 4, 4, 6, 7, 8, 9])
        X_copy, y_copy, times_copy = X.copy(), y.copy(), times.copy()
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.3)

        splitter.split(X_copy, y_copy, times=times_copy)

        np.testing.assert_array_equal(X_copy, X)
        np.testing.assert_array_equal(y_copy, y)
        np.testing.assert_array_equal(times_copy, times)

    def test_failed_time_order_check_does_not_modify_times(self) -> None:
        """The check raises without sorting or otherwise changing ``times`` in place."""
        X, _ = _make_data(10)
        times = np.array([0, 2, 1, 3, 4, 5, 6, 7, 8, 9])
        times_copy = times.copy()
        splitter = TemporalSplit(test_fraction=0.2, val_fraction=0.3)

        with pytest.raises(ValueError, match="decreases at row 2"):
            splitter.split(X, times=times_copy)

        np.testing.assert_array_equal(times_copy, times)


def _make_groups(group_counts: dict, seed: int = 99) -> np.ndarray:
    """Group labels with the given count of each group, rows in shuffled order."""
    groups = np.concatenate([np.full(count, label) for label, count in group_counts.items()])
    return np.random.default_rng(seed).permutation(groups)


def _rows_of(groups: np.ndarray, labels: list) -> list[int]:
    """Sorted row indices whose group is one of ``labels``."""
    return [i for i, g in enumerate(groups.tolist()) if g in labels]


def _set_of_each_group(split: Split, groups: np.ndarray) -> dict:
    """Map each group label to the set(s) its rows were put in."""
    where: dict = {}
    for name, indices in (("train", split.train), ("val", split.val), ("test", split.test)):
        for g in groups[indices].tolist():
            where.setdefault(g, set()).add(name)
    return where


class TestGroupSplit:
    # --- Groups are kept together --------------------------------------------------

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4], ids=lambda s: f"seed-{s}")
    def test_every_row_of_a_group_lands_in_the_same_set(self, seed: int) -> None:
        """No group appears in more than one set, for groups of unequal sizes."""
        groups = _make_groups({0: 3, 1: 1, 2: 5, 3: 2, 4: 4, 5: 3, 6: 2, 7: 6, 8: 1, 9: 3})
        X, _ = _make_data(len(groups))
        splitter = GroupSplit(0.2, 0.2, rng=np.random.default_rng(seed))

        (split,) = splitter.split(X, groups=groups)

        where = _set_of_each_group(split, groups)
        assert all(len(sets) == 1 for sets in where.values()), where

    @pytest.mark.parametrize(
        ("seed", "val_fraction"),
        [(0, 0.0), (1, 0.2), (2, 0.1), (3, 0.3)],
        ids=["seed-0-no-val", "seed-1-val", "seed-2-val", "seed-3-val"],
    )
    def test_sets_are_disjoint_and_cover_every_index_once(
        self, seed: int, val_fraction: float
    ) -> None:
        groups = _make_groups({0: 3, 1: 1, 2: 5, 3: 2, 4: 4, 5: 3, 6: 2, 7: 6, 8: 1, 9: 3})
        X, _ = _make_data(len(groups))
        splitter = GroupSplit(0.2, val_fraction, rng=np.random.default_rng(seed))

        (split,) = splitter.split(X, groups=groups)

        all_indices = np.concatenate([split.train, split.val, split.test])
        np.testing.assert_array_equal(np.sort(all_indices), np.arange(len(groups)))

    # --- Stopping rule, hand-computed ----------------------------------------------

    @pytest.mark.parametrize(
        ("seed", "expected_order", "expected_groups"),
        [
            # Sorted labels 10, 20, 30, 40, 50 with counts 1, 2, 3, 4, 5; n = 15, so
            # n_test = n_val = 3. Seed 0 shuffles positions to [2, 4, 3, 0, 1], i.e. groups
            # 30 (3), 50 (5), 40 (4), 10 (1), 20 (2). Test: 30 holds exactly 3, stop.
            # Val: 50 brings it to 5 >= 3, stop (overshoot). Train: the rest.
            (0, [2, 4, 3, 0, 1], ([10, 20, 40], [50], [30])),
            # Seed 1 shuffles to [4, 0, 1, 2, 3]: 50 (5), 10 (1), 20 (2), 30 (3), 40 (4).
            # Test: 50 gives 5 >= 3 (overshoot). Val: 10 gives 1 < 3, 20 brings it to 3,
            # stop. Train: 30 and 40.
            (1, [4, 0, 1, 2, 3], ([30, 40], [10, 20], [50])),
        ],
        ids=["seed-0", "seed-1"],
    )
    def test_whole_groups_taken_in_shuffled_order_until_target_reached(
        self, seed: int, expected_order: list[int], expected_groups: tuple
    ) -> None:
        """Expected sets worked out by hand from the seeded permutation of the 5 groups."""
        # Guard: the hand derivation assumes this permutation from the seeded generator.
        np.testing.assert_array_equal(np.random.default_rng(seed).permutation(5), expected_order)
        groups = _make_groups({10: 1, 20: 2, 30: 3, 40: 4, 50: 5})
        X, _ = _make_data(len(groups))
        splitter = GroupSplit(0.2, 0.2, rng=np.random.default_rng(seed))

        (split,) = splitter.split(X, groups=groups)

        train_groups, val_groups, test_groups = expected_groups
        assert sorted(split.train.tolist()) == _rows_of(groups, train_groups)
        assert sorted(split.val.tolist()) == _rows_of(groups, val_groups)
        assert sorted(split.test.tolist()) == _rows_of(groups, test_groups)

    @pytest.mark.parametrize(
        ("n_groups", "group_size", "test_fraction", "val_fraction", "expected_sizes"),
        [
            # 10 groups of 3: n_test = 6 -> exactly 2 groups, n_val = 3 -> exactly 1 group.
            (10, 3, 0.2, 0.1, (21, 3, 6)),
            # 5 groups of 4: n_test = 6 -> 2 groups (8), n_val = round(3.0) = 3 -> 1 group
            # (4); training gets 8, fewer than n_train = 11.
            (5, 4, 0.3, 0.15, (8, 4, 8)),
            # 6 groups of 5: n_test = round(7.5) = 8 -> 2 groups (10), no validation.
            (6, 5, 0.25, 0.0, (20, 0, 10)),
            # 4 groups of 1: behaves like a random split of the rows.
            (4, 1, 0.25, 0.25, (2, 1, 1)),
        ],
        ids=["exact-multiples", "overshoot", "overshoot-no-val", "singleton-groups"],
    )
    @pytest.mark.parametrize("seed", [0, 1], ids=["seed-0", "seed-1"])
    def test_equal_sized_groups_give_hand_computed_set_sizes(
        self,
        n_groups: int,
        group_size: int,
        test_fraction: float,
        val_fraction: float,
        expected_sizes: tuple[int, int, int],
        seed: int,
    ) -> None:
        """With equal groups the sizes do not depend on the shuffled order.

        Test takes ceil(n_test / size) groups, val ceil(n_val / size), training the rest.
        """
        groups = _make_groups(dict.fromkeys(range(n_groups), group_size))
        X, _ = _make_data(len(groups))
        splitter = GroupSplit(test_fraction, val_fraction, rng=np.random.default_rng(seed))

        (split,) = splitter.split(X, groups=groups)

        assert (len(split.train), len(split.val), len(split.test)) == expected_sizes

    @pytest.mark.parametrize("seed", range(8), ids=lambda s: f"seed-{s}")
    def test_test_and_val_reach_their_targets_and_overshoot_by_less_than_last_group(
        self, seed: int
    ) -> None:
        """test >= n_test and val >= n_val; training gets the rest, at most n_train.

        The stopping rule means dropping any one group from test (or val) leaves fewer than
        the target, in particular dropping its largest group. n = 30, so n_test = 6, n_val = 6.
        """
        counts = {0: 3, 1: 1, 2: 5, 3: 2, 4: 4, 5: 3, 6: 2, 7: 6, 8: 1, 9: 3}
        groups = _make_groups(counts)
        X, _ = _make_data(len(groups))
        n_test, n_val = 6, 6
        splitter = GroupSplit(0.2, 0.2, rng=np.random.default_rng(seed))

        (split,) = splitter.split(X, groups=groups)

        assert len(split.test) >= n_test
        assert len(split.val) >= n_val
        assert len(split.train) == len(groups) - len(split.test) - len(split.val)
        assert len(split.train) <= len(groups) - n_test - n_val
        largest_test = max(counts[g] for g in set(groups[split.test].tolist()))
        largest_val = max(counts[g] for g in set(groups[split.val].tolist()))
        assert len(split.test) - largest_test < n_test
        assert len(split.val) - largest_val < n_val

    # --- Other documented behaviour ------------------------------------------------

    def test_returns_list_of_one_split(self) -> None:
        groups = _make_groups(dict.fromkeys(range(5), 4))
        X, _ = _make_data(len(groups))
        splitter = GroupSplit(0.2, rng=np.random.default_rng(0))

        splits = splitter.split(X, groups=groups)

        assert isinstance(splits, list)
        assert len(splits) == 1
        assert isinstance(splits[0], Split)

    def test_indices_are_integers(self) -> None:
        groups = _make_groups(dict.fromkeys(range(5), 4))
        X, _ = _make_data(len(groups))
        splitter = GroupSplit(0.2, 0.2, rng=np.random.default_rng(0))

        (split,) = splitter.split(X, groups=groups)

        for indices in (split.train, split.val, split.test):
            assert np.issubdtype(indices.dtype, np.integer)

    def test_val_is_empty_when_val_fraction_is_zero(self) -> None:
        groups = _make_groups(dict.fromkeys(range(5), 4))
        X, _ = _make_data(len(groups))
        splitter = GroupSplit(0.2, 0.0, rng=np.random.default_rng(0))

        (split,) = splitter.split(X, groups=groups)

        assert split.val.shape == (0,)
        assert np.issubdtype(split.val.dtype, np.integer)

    def test_same_seed_gives_same_split(self) -> None:
        groups = _make_groups({0: 3, 1: 1, 2: 5, 3: 2, 4: 4, 5: 3, 6: 2, 7: 6, 8: 1, 9: 3})
        X, _ = _make_data(len(groups))
        first = GroupSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X, groups=groups)[0]

        second = GroupSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X, groups=groups)[0]

        np.testing.assert_array_equal(first.train, second.train)
        np.testing.assert_array_equal(first.val, second.val)
        np.testing.assert_array_equal(first.test, second.test)

    def test_sets_are_shuffled_not_grouped_or_sorted(self) -> None:
        """20 training rows from 4+ groups in sorted or group order by chance is negligible."""
        groups = np.repeat(np.arange(10), 3)  # contiguous groups, so np.isin alone sorts
        X, _ = _make_data(len(groups))
        splitter = GroupSplit(0.2, rng=np.random.default_rng(0))

        (split,) = splitter.split(X, groups=groups)

        assert not np.all(np.diff(split.train) >= 0)
        assert not np.all(np.diff(groups[split.train]) >= 0)

    def test_y_and_times_are_ignored(self) -> None:
        """Passing y and (unsorted) times gives the same split as not passing them."""
        groups = _make_groups({0: 3, 1: 1, 2: 5, 3: 2, 4: 4, 5: 3, 6: 2, 7: 6, 8: 1, 9: 3})
        X, y = _make_data(len(groups))
        times = np.random.default_rng(3).permutation(len(groups))
        without = GroupSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(X, groups=groups)[0]

        with_both = GroupSplit(0.2, 0.2, rng=np.random.default_rng(7)).split(
            X, y, times=times, groups=groups
        )[0]

        np.testing.assert_array_equal(with_both.train, without.train)
        np.testing.assert_array_equal(with_both.val, without.val)
        np.testing.assert_array_equal(with_both.test, without.test)

    def test_works_with_string_group_labels(self) -> None:
        """Sorted labels ant, bee, cat, dog; seed 0 shuffles positions to [2, 0, 1, 3].

        n = 8, n_test = 2: cat (2 rows) is taken first and reaches it exactly. n_val = 2:
        ant (2 rows). Training gets bee and dog.
        """
        np.testing.assert_array_equal(np.random.default_rng(0).permutation(4), [2, 0, 1, 3])
        groups = np.array(["dog", "cat", "ant", "bee", "cat", "dog", "ant", "bee"])
        X, _ = _make_data(len(groups))
        splitter = GroupSplit(0.25, 0.25, rng=np.random.default_rng(0))

        (split,) = splitter.split(X, groups=groups)

        assert sorted(split.test.tolist()) == [1, 4]
        assert sorted(split.val.tolist()) == [2, 6]
        assert sorted(split.train.tolist()) == [0, 3, 5, 7]

    def test_does_not_modify_X_y_times_or_groups(self) -> None:
        groups = _make_groups({0: 3, 1: 1, 2: 5, 3: 2, 4: 4, 5: 3, 6: 2, 7: 6, 8: 1, 9: 3})
        X, y = _make_data(len(groups))
        times = np.arange(len(groups))[::-1].copy()
        X_copy, y_copy = X.copy(), y.copy()
        times_copy, groups_copy = times.copy(), groups.copy()
        splitter = GroupSplit(0.2, 0.2, rng=np.random.default_rng(0))

        splitter.split(X_copy, y_copy, times=times_copy, groups=groups_copy)

        np.testing.assert_array_equal(X_copy, X)
        np.testing.assert_array_equal(y_copy, y)
        np.testing.assert_array_equal(times_copy, times)
        np.testing.assert_array_equal(groups_copy, groups)

    # --- Errors --------------------------------------------------------------------

    def test_raises_when_groups_is_none(self) -> None:
        X, y = _make_data(20)
        splitter = GroupSplit(0.2, rng=np.random.default_rng(0))

        with pytest.raises(ValueError, match="groups is required for GroupSplit"):
            splitter.split(X, y)

    def test_groups_with_wrong_shape_raises(self) -> None:
        """The shape check in Splitter.split applies to GroupSplit too."""
        X, _ = _make_data(10)
        splitter = GroupSplit(0.2, rng=np.random.default_rng(0))

        with pytest.raises(ValueError, match="groups must be 1-D with one entry per example"):
            splitter.split(X, groups=np.zeros(9))

    def test_raises_when_test_takes_every_group_leaving_none_for_validation(self) -> None:
        """2 groups of 5, n_test = 6: test needs both groups, so val (n_val = 2) gets none."""
        groups = _make_groups({0: 5, 1: 5})
        X, _ = _make_data(len(groups))
        splitter = GroupSplit(0.6, 0.2, rng=np.random.default_rng(0))

        with pytest.raises(
            ValueError, match="all 2 groups went to the test set, leaving none for validation"
        ):
            splitter.split(X, groups=groups)

    def test_raises_when_single_group_leaves_none_for_training(self) -> None:
        X, _ = _make_data(10)
        groups = np.zeros(10, dtype=int)
        splitter = GroupSplit(0.2, rng=np.random.default_rng(0))

        with pytest.raises(
            ValueError,
            match=r"1 test and 0 validation groups use all 1 groups, leaving none for training",
        ):
            splitter.split(X, groups=groups)

    def test_raises_when_test_and_val_take_every_group(self) -> None:
        """3 groups of 4: n_test = 3 -> 1 group, n_val = round(4.8) = 5 -> 2 groups, 0 left."""
        groups = _make_groups(dict.fromkeys(range(3), 4))
        X, _ = _make_data(len(groups))
        splitter = GroupSplit(0.25, 0.4, rng=np.random.default_rng(0))

        with pytest.raises(
            ValueError,
            match=r"1 test and 2 validation groups use all 3 groups, leaving none for training",
        ):
            splitter.split(X, groups=groups)

    # --- _n_groups_to_reach --------------------------------------------------------

    @pytest.mark.parametrize(
        ("group_counts", "target", "expected"),
        [
            ([3, 2, 4], 0, 0),  # target 0 takes no groups
            ([3, 2, 4], 5, 2),  # 3, 5: exact hit at the second group
            ([3, 2, 4], 4, 2),  # 3 < 4, then 5 >= 4: overshoot by 1
            ([3, 2, 4], 1, 1),  # first group alone overshoots
            ([3, 2, 4], 9, 3),  # exactly the total
            ([3, 2, 4], 10, 3),  # beyond the total: all groups
            ([7], 3, 1),  # one group
        ],
        ids=["zero", "exact", "overshoot", "first-overshoots", "total", "beyond-total", "one"],
    )
    def test_n_groups_to_reach_matches_hand_computed(
        self, group_counts: list[int], target: int, expected: int
    ) -> None:
        """Called directly to pin down the stopping rule that _split relies on."""
        actual = GroupSplit._n_groups_to_reach(np.array(group_counts), target)

        assert actual == expected
        assert isinstance(actual, int)
