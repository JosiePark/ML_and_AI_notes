"""Tests for the abstract splitter in ``noblackbox.model_evaluation.base``."""

from __future__ import annotations

import numpy as np
import pytest

from noblackbox.model_evaluation.base import Split, SplitData, Splitter
from noblackbox.model_evaluation.splitting import RandomSplit


class _RecordingSplitter(Splitter):
    """Minimal concrete splitter that records the arguments given to ``_split``.

    It puts the examples in order: training first, then validation, then test.
    """

    def _split(
        self,
        n_examples: int,
        n_train: int,
        n_val: int,
        n_test: int,
        y: np.ndarray | None,
        times: np.ndarray | None,
        groups: np.ndarray | None,
    ) -> list[Split]:
        self.calls = (n_examples, n_train, n_val, n_test, y)
        self.times = times
        self.groups = groups
        indices = np.arange(n_examples)
        return [
            Split(
                train=indices[:n_train],
                val=indices[n_train : n_train + n_val],
                test=indices[n_train + n_val :],
            )
        ]


def _make_X(n_examples: int, n_features: int = 2) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(n_examples, n_features))


def _make_labelled_data(n_examples: int = 5, n_features: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Data where every value says which example it belongs to.

    Row i of X is [10i, 10i + 1, ..., 10i + n_features - 1] and y_i = 100 + i.
    """
    i = np.arange(n_examples, dtype=float)
    X = 10.0 * i[:, None] + np.arange(n_features, dtype=float)
    y = 100.0 + i
    return X, y


def _hand_split() -> Split:
    """A split of 5 examples with known, unsorted indices."""
    return Split(train=np.array([3, 0]), val=np.array([4]), test=np.array([1, 2]))


class TestSplit:
    def test_stores_the_three_index_arrays(self) -> None:
        train, val, test = np.array([0, 3]), np.array([1]), np.array([2])

        split = Split(train=train, val=val, test=test)

        np.testing.assert_array_equal(split.train, train)
        np.testing.assert_array_equal(split.val, val)
        np.testing.assert_array_equal(split.test, test)

    # --- apply() -------------------------------------------------------------------

    def test_apply_returns_split_data(self) -> None:
        X, y = _make_labelled_data()

        data = _hand_split().apply(X, y)

        assert isinstance(data, SplitData)

    def test_apply_selects_X_rows_by_index(self) -> None:
        """Row i of X is [10i, 10i + 1], so the expected rows can be written out by hand."""
        X, y = _make_labelled_data()

        data = _hand_split().apply(X, y)

        np.testing.assert_array_equal(data.X_train, [[30.0, 31.0], [0.0, 1.0]])
        np.testing.assert_array_equal(data.X_val, [[40.0, 41.0]])
        np.testing.assert_array_equal(data.X_test, [[10.0, 11.0], [20.0, 21.0]])

    def test_apply_selects_y_entries_by_index(self) -> None:
        """Entry i of y is 100 + i."""
        X, y = _make_labelled_data()

        data = _hand_split().apply(X, y)

        np.testing.assert_array_equal(data.y_train, [103.0, 100.0])
        np.testing.assert_array_equal(data.y_val, [104.0])
        np.testing.assert_array_equal(data.y_test, [101.0, 102.0])

    def test_apply_keeps_each_example_features_and_target_together(self) -> None:
        """For every row, the target is still the one belonging to its features.

        Row i of X is [10i, 10i + 1] and y_i = 100 + i, so y = 100 + X[:, 0] / 10.
        """
        X, y = _make_labelled_data()

        data = _hand_split().apply(X, y)

        for X_set, y_set in [
            (data.X_train, data.y_train),
            (data.X_val, data.y_val),
            (data.X_test, data.y_test),
        ]:
            np.testing.assert_array_equal(y_set, 100.0 + X_set[:, 0] / 10.0)

    def test_apply_output_shapes(self) -> None:
        X, y = _make_labelled_data()

        data = _hand_split().apply(X, y)

        assert data.X_train.shape == (2, 2)
        assert data.X_val.shape == (1, 2)
        assert data.X_test.shape == (2, 2)
        assert data.y_train.shape == (2,)
        assert data.y_val.shape == (1,)
        assert data.y_test.shape == (2,)

    def test_apply_without_y_gives_none_targets_by_default(self) -> None:
        X, _ = _make_labelled_data()

        data = _hand_split().apply(X)

        assert data.y_train is None
        assert data.y_val is None
        assert data.y_test is None

    def test_apply_with_y_none_gives_none_targets(self) -> None:
        X, _ = _make_labelled_data()

        data = _hand_split().apply(X, None)

        assert data.y_train is None
        assert data.y_val is None
        assert data.y_test is None

    def test_apply_without_y_still_selects_X_rows(self) -> None:
        X, _ = _make_labelled_data()

        data = _hand_split().apply(X)

        np.testing.assert_array_equal(data.X_train, [[30.0, 31.0], [0.0, 1.0]])
        np.testing.assert_array_equal(data.X_val, [[40.0, 41.0]])
        np.testing.assert_array_equal(data.X_test, [[10.0, 11.0], [20.0, 21.0]])

    def test_apply_with_empty_val_gives_val_with_no_rows(self) -> None:
        """With no validation set, X_val has shape (0, n_features) and y_val is empty."""
        X, y = _make_labelled_data(n_examples=4, n_features=3)
        split = Split(train=np.array([0, 2]), val=np.array([], dtype=int), test=np.array([1, 3]))

        data = split.apply(X, y)

        assert data.X_val.shape == (0, 3)
        assert data.y_val is not None
        assert data.y_val.shape == (0,)

    def test_apply_with_empty_val_still_selects_train_and_test(self) -> None:
        X, y = _make_labelled_data(n_examples=4)
        split = Split(train=np.array([0, 2]), val=np.array([], dtype=int), test=np.array([1, 3]))

        data = split.apply(X, y)

        np.testing.assert_array_equal(data.X_train, [[0.0, 1.0], [20.0, 21.0]])
        np.testing.assert_array_equal(data.X_test, [[10.0, 11.0], [30.0, 31.0]])
        np.testing.assert_array_equal(data.y_train, [100.0, 102.0])
        np.testing.assert_array_equal(data.y_test, [101.0, 103.0])

    @pytest.mark.parametrize("n_rows", [4, 6], ids=["too-few-rows", "too-many-rows"])
    def test_apply_X_with_wrong_number_of_rows_raises(self, n_rows: int) -> None:
        """The hand-built split has 5 examples."""
        X, _ = _make_labelled_data(n_examples=n_rows)

        with pytest.raises(ValueError, match="X must have one row per example in the split"):
            _hand_split().apply(X)

    @pytest.mark.parametrize("n_entries", [4, 6], ids=["too-few-entries", "too-many-entries"])
    def test_apply_y_with_wrong_length_raises(self, n_entries: int) -> None:
        X, _ = _make_labelled_data()

        with pytest.raises(ValueError, match="y must have one entry per example in the split"):
            _hand_split().apply(X, np.zeros(n_entries))

    @pytest.mark.parametrize("shape", [(5,), (5, 2, 1)], ids=["1-D", "3-D"])
    def test_apply_X_not_2d_raises(self, shape: tuple[int, ...]) -> None:
        """X has the right number of rows, but the wrong number of dimensions."""
        with pytest.raises(ValueError, match="X must be 2-D"):
            _hand_split().apply(np.zeros(shape))

    def test_apply_y_not_1d_raises(self) -> None:
        """y has one row per example, but is a column vector rather than 1-D."""
        X, _ = _make_labelled_data()

        with pytest.raises(ValueError, match="y must be 1-D"):
            _hand_split().apply(X, np.zeros((5, 1)))

    def test_apply_returns_copies_of_X(self) -> None:
        """Writing to every returned feature array leaves X unchanged."""
        X, y = _make_labelled_data()
        X_original = X.copy()
        data = _hand_split().apply(X, y)

        data.X_train[:] = -1.0
        data.X_val[:] = -1.0
        data.X_test[:] = -1.0

        np.testing.assert_array_equal(X, X_original)

    def test_apply_returns_copies_of_y(self) -> None:
        """Writing to every returned target array leaves y unchanged."""
        X, y = _make_labelled_data()
        y_original = y.copy()
        data = _hand_split().apply(X, y)

        data.y_train[:] = -1.0
        data.y_val[:] = -1.0
        data.y_test[:] = -1.0

        np.testing.assert_array_equal(y, y_original)

    def test_apply_does_not_modify_inputs(self) -> None:
        X, y = _make_labelled_data()
        X_original, y_original = X.copy(), y.copy()

        _hand_split().apply(X, y)

        np.testing.assert_array_equal(X, X_original)
        np.testing.assert_array_equal(y, y_original)

    def test_apply_with_random_split_partitions_the_data(self) -> None:
        """Integration: a RandomSplit's sets, stacked, hold every example exactly once.

        Each row of X is unique, so sorting the stacked rows recovers X exactly.
        """
        X, y = _make_labelled_data(n_examples=20)
        splitter = RandomSplit(test_fraction=0.2, val_fraction=0.2, rng=np.random.default_rng(0))
        (random_split,) = splitter.split(X, y)

        data = random_split.apply(X, y)

        X_stacked = np.vstack([data.X_train, data.X_val, data.X_test])
        y_stacked = np.concatenate([data.y_train, data.y_val, data.y_test])
        order = np.argsort(y_stacked)
        assert (len(data.y_train), len(data.y_val), len(data.y_test)) == (12, 4, 4)
        np.testing.assert_array_equal(X_stacked[order], X)
        np.testing.assert_array_equal(y_stacked[order], y)


class TestSplitData:
    def test_stores_the_six_fields(self) -> None:
        X_train, X_val, X_test = np.zeros((2, 1)), np.ones((1, 1)), np.full((1, 1), 2.0)
        y_train, y_val, y_test = np.zeros(2), np.ones(1), np.full(1, 2.0)

        data = SplitData(
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
        )

        assert data.X_train is X_train
        assert data.X_val is X_val
        assert data.X_test is X_test
        assert data.y_train is y_train
        assert data.y_val is y_val
        assert data.y_test is y_test

    def test_targets_may_be_none(self) -> None:
        data = SplitData(
            X_train=np.zeros((2, 1)),
            X_val=np.zeros((0, 1)),
            X_test=np.zeros((1, 1)),
            y_train=None,
            y_val=None,
            y_test=None,
        )

        assert data.y_train is None
        assert data.y_val is None
        assert data.y_test is None


class TestSplitter:
    # --- Abstract class ------------------------------------------------------------

    def test_abstract_class_cannot_be_instantiated(self) -> None:
        with pytest.raises(TypeError):
            Splitter(test_fraction=0.2)  # type: ignore[abstract]

    # --- Constructor ---------------------------------------------------------------

    def test_stores_constructor_arguments(self) -> None:
        rng = np.random.default_rng(0)

        splitter = _RecordingSplitter(test_fraction=0.2, val_fraction=0.1, rng=rng)

        assert splitter.test_fraction == 0.2
        assert splitter.val_fraction == 0.1
        assert splitter.rng is rng

    def test_val_fraction_defaults_to_zero(self) -> None:
        splitter = _RecordingSplitter(test_fraction=0.2)

        assert splitter.val_fraction == 0.0

    def test_default_rng_is_a_new_generator(self) -> None:
        splitter = _RecordingSplitter(test_fraction=0.2, rng=None)

        assert isinstance(splitter.rng, np.random.Generator)

    @pytest.mark.parametrize(
        "test_fraction", [0.0, 1.0, -0.1, 1.5], ids=["zero", "one", "negative", "above-one"]
    )
    def test_test_fraction_outside_open_unit_interval_raises(self, test_fraction: float) -> None:
        with pytest.raises(ValueError, match=r"test_fraction must be in \(0, 1\)"):
            _RecordingSplitter(test_fraction=test_fraction)

    @pytest.mark.parametrize("val_fraction", [1.0, -0.1, 1.5], ids=["one", "negative", "above-one"])
    def test_val_fraction_outside_half_open_unit_interval_raises(self, val_fraction: float) -> None:
        with pytest.raises(ValueError, match=r"val_fraction must be in \[0, 1\)"):
            _RecordingSplitter(test_fraction=0.2, val_fraction=val_fraction)

    def test_val_fraction_zero_is_allowed(self) -> None:
        splitter = _RecordingSplitter(test_fraction=0.2, val_fraction=0.0)

        assert splitter.val_fraction == 0.0

    @pytest.mark.parametrize(
        ("test_fraction", "val_fraction"),
        [(0.5, 0.5), (0.6, 0.7), (0.9, 0.2)],
        ids=["sum-equals-one", "sum-above-one", "sum-just-above-one"],
    )
    def test_fractions_summing_to_one_or_more_raise(
        self, test_fraction: float, val_fraction: float
    ) -> None:
        with pytest.raises(ValueError, match=r"test_fraction \+ val_fraction must be less than 1"):
            _RecordingSplitter(test_fraction=test_fraction, val_fraction=val_fraction)

    # --- split(): input validation -------------------------------------------------

    @pytest.mark.parametrize("shape", [(10,), (10, 2, 1)], ids=["1-D", "3-D"])
    def test_X_not_2d_raises(self, shape: tuple[int, ...]) -> None:
        splitter = _RecordingSplitter(test_fraction=0.2)

        with pytest.raises(ValueError, match="X must be 2-D"):
            splitter.split(np.zeros(shape))

    def test_y_not_1d_raises(self) -> None:
        splitter = _RecordingSplitter(test_fraction=0.2)

        with pytest.raises(ValueError, match="y must be 1-D"):
            splitter.split(_make_X(10), np.zeros((10, 1)))

    def test_y_length_mismatch_raises(self) -> None:
        splitter = _RecordingSplitter(test_fraction=0.2)

        with pytest.raises(ValueError, match="y must have one entry per example"):
            splitter.split(_make_X(10), np.zeros(9))

    def test_y_none_is_allowed_and_passed_on(self) -> None:
        splitter = _RecordingSplitter(test_fraction=0.2)

        splitter.split(_make_X(10), None)

        assert splitter.calls[4] is None

    def test_y_is_passed_to_split_hook(self) -> None:
        """``_split`` receives the targets given to ``split`` (hook used by subclasses)."""
        splitter = _RecordingSplitter(test_fraction=0.2)
        y = np.arange(10.0)

        splitter.split(_make_X(10), y)

        np.testing.assert_array_equal(splitter.calls[4], y)

    def test_times_defaults_to_none_and_is_passed_on(self) -> None:
        """``_split`` receives None when ``times`` is omitted (hook used by subclasses)."""
        splitter = _RecordingSplitter(test_fraction=0.2)

        splitter.split(_make_X(10))

        assert splitter.times is None

    @pytest.mark.parametrize(
        "times",
        [
            np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3]),
            np.linspace(0.0, 4.5, 10),
            np.arange("2024-01-01", "2024-01-11", dtype="datetime64[D]"),
        ],
        ids=["int-unsorted", "float", "datetime64"],
    )
    def test_times_is_passed_to_split_hook_unchanged(self, times: np.ndarray) -> None:
        """``_split`` receives the times given to ``split``, values and dtype intact (hook).

        The base class does not check the order, so unsorted times are passed on too.
        """
        splitter = _RecordingSplitter(test_fraction=0.2)
        times_original = times.copy()

        splitter.split(_make_X(10), times=times)

        assert splitter.times.dtype == times_original.dtype
        np.testing.assert_array_equal(splitter.times, times_original)

    def test_split_does_not_modify_times(self) -> None:
        splitter = _RecordingSplitter(test_fraction=0.2)
        times = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])
        times_original = times.copy()

        splitter.split(_make_X(10), times=times)

        np.testing.assert_array_equal(times, times_original)

    @pytest.mark.parametrize(
        ("times_shape", "shape_text"),
        [((9,), r"\(9,\)"), ((11,), r"\(11,\)"), ((10, 1), r"\(10, 1\)"), ((2, 5), r"\(2, 5\)")],
        ids=["too-short", "too-long", "column-vector", "2-D-same-size"],
    )
    def test_times_with_wrong_shape_raises(
        self, times_shape: tuple[int, ...], shape_text: str
    ) -> None:
        splitter = _RecordingSplitter(test_fraction=0.2)

        with pytest.raises(
            ValueError,
            match=(
                r"times must be 1-D with one entry per example in X: expected shape \(10,\), "
                f"got {shape_text}"
            ),
        ):
            splitter.split(_make_X(10), times=np.zeros(times_shape))

    def test_groups_defaults_to_none_and_is_passed_on(self) -> None:
        """``_split`` receives None when ``groups`` is omitted (hook used by subclasses)."""
        splitter = _RecordingSplitter(test_fraction=0.2)

        splitter.split(_make_X(10))

        assert splitter.groups is None

    @pytest.mark.parametrize(
        "groups",
        [
            np.array([3, 1, 3, 2, 1, 1, 2, 3, 3, 2]),
            np.array(["a", "b", "a", "c", "b", "a", "c", "c", "b", "a"]),
            np.array([0.5, 0.5, 1.5, 1.5, 2.5, 2.5, 0.5, 1.5, 2.5, 0.5]),
        ],
        ids=["int", "str", "float"],
    )
    def test_groups_is_passed_to_split_hook_unchanged(self, groups: np.ndarray) -> None:
        """``_split`` receives the groups given to ``split``, values and dtype intact (hook)."""
        splitter = _RecordingSplitter(test_fraction=0.2)
        groups_original = groups.copy()

        splitter.split(_make_X(10), groups=groups)

        assert splitter.groups.dtype == groups_original.dtype
        np.testing.assert_array_equal(splitter.groups, groups_original)

    def test_split_does_not_modify_groups(self) -> None:
        splitter = _RecordingSplitter(test_fraction=0.2)
        groups = np.array([3, 1, 3, 2, 1, 1, 2, 3, 3, 2])
        groups_original = groups.copy()

        splitter.split(_make_X(10), groups=groups)

        np.testing.assert_array_equal(groups, groups_original)

    @pytest.mark.parametrize(
        ("groups_shape", "shape_text"),
        [((9,), r"\(9,\)"), ((11,), r"\(11,\)"), ((10, 1), r"\(10, 1\)"), ((2, 5), r"\(2, 5\)")],
        ids=["too-short", "too-long", "column-vector", "2-D-same-size"],
    )
    def test_groups_with_wrong_shape_raises(
        self, groups_shape: tuple[int, ...], shape_text: str
    ) -> None:
        splitter = _RecordingSplitter(test_fraction=0.2)

        with pytest.raises(
            ValueError,
            match=(
                r"groups must be 1-D with one entry per example in X: expected shape \(10,\), "
                f"got {shape_text}"
            ),
        ):
            splitter.split(_make_X(10), groups=np.zeros(groups_shape))

    # --- split(): rounding of small datasets ---------------------------------------

    def test_test_set_rounding_to_zero_raises(self) -> None:
        """0.1 * 4 = 0.4 rounds to 0 test examples."""
        splitter = _RecordingSplitter(test_fraction=0.1)

        with pytest.raises(ValueError, match="rounds to 0 test examples"):
            splitter.split(_make_X(4))

    def test_val_set_rounding_to_zero_raises_when_val_fraction_positive(self) -> None:
        """0.1 * 4 = 0.4 rounds to 0 validation examples, though one was asked for."""
        splitter = _RecordingSplitter(test_fraction=0.5, val_fraction=0.1)

        with pytest.raises(ValueError, match="rounds to 0 validation examples"):
            splitter.split(_make_X(4))

    def test_training_set_rounding_to_zero_raises(self) -> None:
        """With n = 2: n_test = round(1.2) = 1, n_val = round(0.6) = 1, so n_train = 0."""
        splitter = _RecordingSplitter(test_fraction=0.6, val_fraction=0.3)

        with pytest.raises(ValueError, match="leave 0 for training"):
            splitter.split(_make_X(2))

    def test_val_fraction_zero_with_small_dataset_does_not_raise(self) -> None:
        """An empty validation set is fine when none was asked for."""
        splitter = _RecordingSplitter(test_fraction=0.5, val_fraction=0.0)

        splitter.split(_make_X(2))

        assert splitter.calls[:4] == (2, 1, 0, 1)

    # --- split(): sizes passed to the hook -----------------------------------------

    @pytest.mark.parametrize(
        ("n_examples", "test_fraction", "val_fraction", "expected"),
        [
            (10, 0.2, 0.3, (10, 5, 3, 2)),
            (7, 0.3, 0.0, (7, 5, 0, 2)),  # 2.1 rounds to 2
            (9, 0.3, 0.2, (9, 4, 2, 3)),  # 2.7 rounds to 3, 1.8 rounds to 2
            (20, 0.25, 0.15, (20, 12, 3, 5)),
            (3, 0.34, 0.33, (3, 1, 1, 1)),  # 1.02 and 0.99 both round to 1
        ],
        ids=["n10-exact", "n7-no-val", "n9-rounding", "n20", "n3-one-each"],
    )
    def test_split_hook_receives_rounded_sizes(
        self,
        n_examples: int,
        test_fraction: float,
        val_fraction: float,
        expected: tuple[int, int, int, int],
    ) -> None:
        """``_split`` gets n, n_train, n_val and n_test from the docstring formula (hook)."""
        splitter = _RecordingSplitter(test_fraction=test_fraction, val_fraction=val_fraction)

        splitter.split(_make_X(n_examples))

        assert splitter.calls[:4] == expected

    def test_returns_what_the_hook_returns(self) -> None:
        splitter = _RecordingSplitter(test_fraction=0.2, val_fraction=0.3)

        splits = splitter.split(_make_X(10))

        assert isinstance(splits, list)
        assert len(splits) == 1
        np.testing.assert_array_equal(splits[0].train, np.arange(5))
        np.testing.assert_array_equal(splits[0].val, np.arange(5, 8))
        np.testing.assert_array_equal(splits[0].test, np.arange(8, 10))
