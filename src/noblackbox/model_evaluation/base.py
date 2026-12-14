"""Abstract parent class for splitting a dataset into training, validation and test sets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class Split:
    r"""One split of a dataset, as row indices into the data.

    In a split made by a :class:`Splitter`, the three sets are disjoint, and together
    they contain every row index :math:`0, \dots, n - 1` exactly once. The dataclass
    itself does not check this. Use :meth:`apply` to get the data in each
    set, or index the data directly, e.g. ``X[split.train]`` and ``y[split.train]``.

    Attributes
    ----------
    train : ndarray of int, shape (n_train,)
        Row indices of the training set :math:`\mathcal{D}_{\text{train}}`.
    val : ndarray of int, shape (n_val,)
        Row indices of the validation set :math:`\mathcal{D}_{\text{val}}`. Empty when
        the splitter has ``val_fraction == 0``.
    test : ndarray of int, shape (n_test,)
        Row indices of the test set :math:`\mathcal{D}_{\text{test}}`.
    """

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def apply(self, X: np.ndarray, y: np.ndarray | None = None) -> SplitData:
        r"""Select the rows of the data that belong to each set.

        Row :math:`i` of ``X`` (and entry :math:`i` of ``y``) goes to the set whose
        indices contain :math:`i`, so each example keeps its features and target together.
        The data must be the dataset the split was made for, with
        :math:`n = n_{\text{train}} + n_{\text{val}} + n_{\text{test}}` rows. Only the
        number of rows is checked.

        Parameters
        ----------
        X : ndarray of shape (n_examples, n_features)
            Design matrix :math:`\mathbf{X}`.
        y : ndarray of shape (n_examples,) or None, default None
            Targets :math:`\mathbf{y}`. If None, the ``y_`` fields of the result are None.

        Returns
        -------
        SplitData
            The features, and targets if given, of the training, validation and test sets.
            The arrays are copies, so changing them does not change ``X`` or ``y``.

        Raises
        ------
        ValueError
            If ``X`` is not 2-D, if ``y`` is given but is not 1-D, or if either does not
            have one row per example in the split.
        """
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_examples, n_features), got shape {X.shape}")
        if y is not None and y.ndim != 1:
            raise ValueError(f"y must be 1-D (n_examples,), got shape {y.shape}")

        n_examples = len(self.train) + len(self.val) + len(self.test)
        if X.shape[0] != n_examples:
            raise ValueError(
                f"X must have one row per example in the split: expected {n_examples} rows, "
                f"got shape {X.shape}"
            )
        if y is not None and y.shape[0] != n_examples:
            raise ValueError(
                f"y must have one entry per example in the split: expected {n_examples} "
                f"entries, got shape {y.shape}"
            )

        return SplitData(
            X_train=X[self.train],
            X_val=X[self.val],
            X_test=X[self.test],
            y_train=None if y is None else y[self.train],
            y_val=None if y is None else y[self.val],
            y_test=None if y is None else y[self.test],
        )


@dataclass
class SplitData:
    r"""The data in each set of a :class:`Split`, as returned by :meth:`Split.apply`.

    Attributes
    ----------
    X_train : ndarray of shape (n_train, n_features)
        Features of the training set :math:`\mathcal{D}_{\text{train}}`.
    X_val : ndarray of shape (n_val, n_features)
        Features of the validation set :math:`\mathcal{D}_{\text{val}}`. Has no rows when
        there is no validation set.
    X_test : ndarray of shape (n_test, n_features)
        Features of the test set :math:`\mathcal{D}_{\text{test}}`.
    y_train : ndarray of shape (n_train,) or None
        Targets of the training set, or None if no targets were given.
    y_val : ndarray of shape (n_val,) or None
        Targets of the validation set (empty when there is no validation set), or None if
        no targets were given.
    y_test : ndarray of shape (n_test,) or None
        Targets of the test set, or None if no targets were given.
    """

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray | None
    y_val: np.ndarray | None
    y_test: np.ndarray | None


class Splitter(ABC):
    r"""Abstract parent class for ways of splitting a dataset.

    Covers splitters that divide a dataset into training, validation and test sets,
    such as random, stratified, grouped and temporal splits. Subclasses implement
    :meth:`_split`, which chooses the examples in each set; :meth:`split` is shared.

    Parameters
    ----------
    test_fraction : float
        Fraction of the examples to put in the test set, in :math:`(0, 1)`.
    val_fraction : float, default 0.0
        Fraction of the examples to put in the validation set, in :math:`[0, 1)`; 0
        means no validation set. ``test_fraction + val_fraction`` must be less than 1.
    rng : numpy.random.Generator or None, default None
        Random number generator for subclasses that shuffle. If None, a new unseeded
        generator is created.
    """

    def __init__(
        self,
        test_fraction: float,
        val_fraction: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not (0 < test_fraction < 1):
            raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
        if not (0 <= val_fraction < 1):
            raise ValueError(
                f"val_fraction must be in [0, 1) (0 means no validation set), got {val_fraction}"
            )
        if test_fraction + val_fraction >= 1:
            raise ValueError(
                "test_fraction + val_fraction must be less than 1, to leave examples for "
                f"training, got {test_fraction} + {val_fraction} = {test_fraction + val_fraction}"
            )
        self.test_fraction = test_fraction
        self.val_fraction = val_fraction
        self.rng = rng if rng is not None else np.random.default_rng()

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        times: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> list[Split]:
        r"""Split a dataset into training, validation and test sets.

        Checks the inputs and works out the size of each set from the :math:`n` rows of
        ``X``, rounding to whole examples:

        .. math::

            n_{\text{test}} = \operatorname{round}(n \cdot \texttt{test\_fraction}), \qquad
            n_{\text{val}} = \operatorname{round}(n \cdot \texttt{val\_fraction}), \qquad
            n_{\text{train}} = n - n_{\text{val}} - n_{\text{test}}

        Rounding uses Python's ``round``, which rounds exact halves to the nearest even
        number (``round(2.5) == 2``). The subclass then chooses which examples go into
        each set.

        Parameters
        ----------
        X : ndarray of shape (n_examples, n_features)
            Design matrix :math:`\mathbf{X}`. Only its number of rows :math:`n` is used.
        y : ndarray of shape (n_examples,) or None, default None
            Targets :math:`\mathbf{y}`. Needed only by splitters that use the targets,
            e.g. to keep the class proportions the same in every set. Must not contain
            NaN.
        times : ndarray of shape (n_examples,) or None, default None
            Time of each example, e.g. ints, floats or ``datetime64``. Used only by
            splitters that need the time order, e.g.
            :class:`~noblackbox.model_evaluation.splitting.TemporalSplit`; others
            ignore it. Must not contain NaN or NaT.
        groups : ndarray of shape (n_examples,) or None, default None
            Group label :math:`g_i` of each example, e.g. the patient it came from. Used
            only by splitters that keep each group together in one set, e.g.
            :class:`~noblackbox.model_evaluation.splitting.GroupSplit`; others ignore
            it. Must not contain NaN.

        Returns
        -------
        list of Split
            The splits, as row indices. Splitters that make one split return a list of
            length 1.

        Raises
        ------
        ValueError
            If ``X`` is not 2-D, if ``y`` is given but is not 1-D with one entry per row of
            ``X``, if ``times`` or ``groups`` is given but does not have shape
            ``(n_examples,)``, or if rounding leaves the training set, the test set, or (when
            ``val_fraction > 0``) the validation set with no examples. Subclasses may
            raise ``ValueError`` for further reasons, e.g. when they need ``y`` or
            ``groups`` and it is None; see each subclass.
        """
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_examples, n_features), got shape {X.shape}")
        if y is not None and y.ndim != 1:
            raise ValueError(f"y must be 1-D (n_examples,), got shape {y.shape}")

        n_examples, _ = X.shape

        if y is not None and y.shape[0] != n_examples:
            raise ValueError(
                f"y must have one entry per example in X: expected shape ({n_examples},), "
                f"got {y.shape}"
            )
        if times is not None and times.shape != (n_examples,):
            raise ValueError(
                f"times must be 1-D with one entry per example in X: expected shape "
                f"({n_examples},), got {times.shape}"
            )
        if groups is not None and groups.shape != (n_examples,):
            raise ValueError(
                f"groups must be 1-D with one entry per example in X: expected shape "
                f"({n_examples},), got {groups.shape}"
            )

        # Each set must get at least one example once its fraction is rounded
        n_test = round(self.test_fraction * n_examples)
        n_val = round(self.val_fraction * n_examples)
        n_train = n_examples - n_val - n_test
        if n_test < 1:
            raise ValueError(
                f"test_fraction={self.test_fraction} of {n_examples} examples rounds to "
                f"{n_test} test examples; need at least 1"
            )
        if self.val_fraction > 0 and n_val < 1:
            raise ValueError(
                f"val_fraction={self.val_fraction} of {n_examples} examples rounds to "
                f"{n_val} validation examples; need at least 1 (or set val_fraction=0)"
            )
        if n_train < 1:
            raise ValueError(
                f"{n_examples} examples leave {n_train} for training after {n_test} test "
                f"and {n_val} validation examples; need at least 1"
            )

        return self._split(n_examples, n_train, n_val, n_test, y, times, groups)

    @abstractmethod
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
        """Choose which examples go into each set.

        Called by :meth:`split` with checked inputs and the set sizes. Return splits whose
        sets between them hold every row index exactly once. The sets should have these
        sizes, except where a subclass documents otherwise.

        Parameters
        ----------
        n_examples : int
            Number of examples.
        n_train, n_val, n_test : int
            Number of examples in each set.
        y : ndarray of shape (n_examples,) or None
            Targets, if given to :meth:`split`.
        times : ndarray of shape (n_examples,) or None
            Time of each example, if given to :meth:`split`.
        groups : ndarray of shape (n_examples,) or None
            Group label of each example, if given to :meth:`split`.

        Returns
        -------
        list of Split
            The splits, as row indices.
        """
