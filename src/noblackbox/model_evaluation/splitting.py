"""Ways of splitting a dataset into training, validation and test sets."""

from __future__ import annotations

import numpy as np

from .base import Split, Splitter


class RandomSplit(Splitter):
    r"""Split a dataset at random.

    Shuffles the row indices :math:`0, \dots, n - 1` with ``self.rng``, then cuts the
    shuffled indices into consecutive blocks of :math:`n_{\text{train}}`,
    :math:`n_{\text{val}}` and :math:`n_{\text{test}}` examples. Each example lands in
    the test set with probability :math:`n_{\text{test}} / n`, and likewise for the
    other sets. The indices in each set are in shuffled order, not sorted.

    A random split gives a fair estimate of the generalisation error only when the
    examples are i.i.d.: independent, and drawn from the same distribution as the data
    the model will meet in use. When examples come in groups (several per patient, say),
    or the model must predict the future, a random split leaks information from the test
    set into training.

    The targets ``y``, ``times`` and ``groups`` passed to :meth:`split` are ignored:
    which examples go where does not depend on them.

    Parameters
    ----------
    test_fraction : float
        Fraction of the examples to put in the test set, in :math:`(0, 1)`.
    val_fraction : float, default 0.0
        Fraction of the examples to put in the validation set, in :math:`[0, 1)`. Use 0
        for no validation set.
    rng : numpy.random.Generator or None, default None
        Random number generator used to shuffle. Pass a seeded generator for
        reproducible splits. If None, a new unseeded generator is created.

    Raises
    ------
    ValueError
        If ``test_fraction`` is not in :math:`(0, 1)`, if ``val_fraction`` is not in
        :math:`[0, 1)`, or if ``test_fraction + val_fraction >= 1``, which would leave no
        examples for training.

    See Also
    --------
    Splitter : The parent class, which checks the inputs and works out the set sizes.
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
        indices = self.rng.permutation(n_examples)
        train = indices[:n_train]
        val = indices[n_train : n_train + n_val]
        test = indices[n_train + n_val :]

        return [Split(train=train, val=val, test=test)]


class StratifiedSplit(Splitter):
    r"""Split a dataset at random within each class, keeping the class proportions.

    Finds the :math:`K` classes in ``y`` (in sorted label order) and the number of
    examples :math:`n_k` in each. The test set's :math:`n_{\text{test}}` examples are
    shared between the classes in proportion to their sizes, so class :math:`k` gets as
    close as possible to its ideal share

    .. math::

        n_{\text{test}} \cdot \frac{n_k}{n}

    test examples. The whole numbers are found by the largest-remainder method: each
    class gets the whole part of its ideal share, and the examples left over go one each
    to the classes with the largest fractional parts, ties going to the class that comes
    first in sorted label order. The :math:`n_{\text{val}}` validation examples are
    shared in the same way, and the rest of each class goes to training. A class may get
    no examples in a set if it is small.

    Within each class, the row indices are shuffled with ``self.rng`` and cut into
    consecutive blocks for training, validation and test, as :class:`RandomSplit` does
    for the whole dataset. Each set's blocks are then joined across the classes and
    shuffled again with ``self.rng``, so the indices in each set are in shuffled order,
    not grouped by class or sorted.

    Unlike rounding :math:`n_k` times each fraction separately for every class, this
    gives sets of exactly the sizes :math:`n_{\text{train}}`, :math:`n_{\text{val}}` and
    :math:`n_{\text{test}}` worked out by :meth:`Splitter.split`.

    Stratifying removes one source of noise in the estimates when a class is rare, but
    like a random split it assumes the examples are i.i.d. The targets ``y`` are
    required: they decide which examples go where. ``times`` and ``groups`` are
    ignored. NaN labels in ``y`` are not supported and not checked: NaN never equals
    any class label, so those examples end up in no set.

    Parameters
    ----------
    test_fraction : float
        Fraction of the examples to put in the test set, in :math:`(0, 1)`.
    val_fraction : float, default 0.0
        Fraction of the examples to put in the validation set, in :math:`[0, 1)`. Use 0
        for no validation set.
    rng : numpy.random.Generator or None, default None
        Random number generator used to shuffle. Pass a seeded generator for
        reproducible splits. If None, a new unseeded generator is created.

    Raises
    ------
    ValueError
        If ``test_fraction`` is not in :math:`(0, 1)`, if ``val_fraction`` is not in
        :math:`[0, 1)`, or if ``test_fraction + val_fraction >= 1``, which would leave no
        examples for training. Also raised by :meth:`split` if ``y`` is None, or if a
        class is so small that its shares of the test and validation examples add up to
        more examples than it has.

    See Also
    --------
    Splitter : The parent class, which checks the inputs and works out the set sizes.
    RandomSplit : Splits the whole dataset at random, ignoring the classes.
    """

    @staticmethod
    def _allocate(class_counts: np.ndarray, total: int) -> np.ndarray:
        """Share ``total`` examples between classes in proportion to their sizes.

        Uses the largest-remainder method: each class gets the whole part of its
        ideal share ``total * n_k / n``, and the examples left over go one each to
        the classes with the largest fractional parts. Ties go to the class that
        comes first in ``class_counts``. The counts sum exactly to ``total``, and
        each is less than 1 away from its ideal share.
        """
        ideal = total * class_counts / class_counts.sum()
        allocated = np.floor(ideal).astype(int)

        leftover = total - allocated.sum()
        remainders = ideal - allocated
        largest = np.argsort(-remainders, kind="stable")[:leftover]
        allocated[largest] += 1

        return allocated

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
        r"""Choose the examples in each set, class by class.

        Works in these steps:

        1. Check that ``y`` was given.
        2. Find the classes in ``y`` with ``np.unique_counts``, in sorted label order,
           and the number of examples :math:`n_k` in each.
        3. Share the ``n_test`` test examples, then the ``n_val`` validation examples,
           between the classes with :meth:`_allocate`.
        4. Give the rest of each class to training, and check that no class is left
           with a negative number of training examples.
        5. For each class, find its row indices, shuffle them with ``self.rng`` and cut
           them into consecutive blocks for training, validation and test.
        6. Join each set's blocks across the classes and shuffle the result with
           ``self.rng``.

        Parameters
        ----------
        n_examples : int
            Number of examples :math:`n`.
        n_train, n_val, n_test : int
            Number of examples in each set, as worked out by :meth:`Splitter.split`.
        y : ndarray of shape (n_examples,) or None
            Targets :math:`\mathbf{y}`, whose values are the class labels. Required.
        times : ndarray of shape (n_examples,) or None
            Time of each example, if given to :meth:`Splitter.split`. Ignored.
        groups : ndarray of shape (n_examples,) or None
            Group label of each example, if given to :meth:`Splitter.split`. Ignored.

        Returns
        -------
        list of Split
            A list of length 1. Its ``train``, ``val`` and ``test`` are ndarrays of int
            with shapes ``(n_train,)``, ``(n_val,)`` and ``(n_test,)``, in shuffled order.

        Raises
        ------
        ValueError
            If ``y`` is None, or if a class's shares of the test and validation examples
            add up to more examples than it has.
        """
        if y is None:
            raise ValueError("y must not be None to use StratifiedSplit")

        classes = np.unique_counts(y)

        class_counts = classes.counts

        test_allocated = self._allocate(class_counts, n_test)

        val_allocated = self._allocate(class_counts, n_val)

        train_allocated = class_counts - test_allocated - val_allocated
        if np.any(train_allocated < 0):
            raise ValueError(
                "A class is too small to split: its shares of the test and validation "
                "examples add up to more examples than it has. Classes and counts: "
                f"{dict(zip(classes.values.tolist(), class_counts.tolist(), strict=True))}"
            )

        all_examples = np.arange(n_examples)
        train_blocks: list[np.ndarray] = []
        val_blocks: list[np.ndarray] = []
        test_blocks: list[np.ndarray] = []
        for k, c in enumerate(classes.values):
            rows_c = all_examples[y == c]
            shuffled = self.rng.permutation(rows_c)

            n_train_c = train_allocated[k]
            n_val_c = val_allocated[k]
            train_blocks.append(shuffled[:n_train_c])
            val_blocks.append(shuffled[n_train_c : n_train_c + n_val_c])
            test_blocks.append(shuffled[n_train_c + n_val_c :])

        train = self.rng.permutation(np.concatenate(train_blocks))
        val = self.rng.permutation(np.concatenate(val_blocks))
        test = self.rng.permutation(np.concatenate(test_blocks))

        return [Split(train=train, val=val, test=test)]


class TemporalSplit(Splitter):
    r"""Split a dataset in time order: train on the past, test on the future.

    Assumes the rows of ``X`` are already in time order, earliest first. The first
    :math:`n_{\text{train}}` rows go to training, the next :math:`n_{\text{val}}` to
    validation and the last :math:`n_{\text{test}}` to test:

    .. math::

        \mathcal{D}_{\text{train}} = \{0, \dots, n_{\text{train}} - 1\}, \qquad
        \mathcal{D}_{\text{val}} = \{n_{\text{train}}, \dots,
            n_{\text{train}} + n_{\text{val}} - 1\}, \qquad
        \mathcal{D}_{\text{test}} = \{n_{\text{train}} + n_{\text{val}}, \dots, n - 1\}

    as row indices. Nothing is shuffled, so the indices in each set are sorted, and the
    split is the same every time.

    The model is therefore always evaluated on examples later than those it was trained
    on, as it will be once deployed to predict the future. A random split would instead
    let it train on examples from just before and just after each test example, so it
    would only have to interpolate between them, and its error would look much smaller
    than it really is.

    No gap is left between the sets. Examples on either side of a boundary are close in
    time and may be correlated, e.g. when the target spans a period that overlaps the
    start of the next set, so a little information can still leak across.

    If ``times`` is passed to :meth:`split`, the splitter checks that each time is not
    earlier than the one in the row before it (equal times are allowed). It does not
    sort the rows: put them in time order before splitting. ``times`` may be any array
    whose entries can be compared with ``<``, e.g. ints, floats or ``datetime64``.
    Without ``times``, the order is taken on trust. NaN and NaT in ``times`` are not
    supported and not checked: any comparison with them is False, so they can hide a
    decrease (``[3, nan, 1, 2]`` passes the check).

    The targets ``y`` and ``groups`` are ignored, and ``rng`` is not used.

    Parameters
    ----------
    test_fraction : float
        Fraction of the examples to put in the test set, in :math:`(0, 1)`. These are
        the latest examples.
    val_fraction : float, default 0.0
        Fraction of the examples to put in the validation set, in :math:`[0, 1)`. Use 0
        for no validation set.
    rng : numpy.random.Generator or None, default None
        Accepted for consistency with the other splitters, but not used.

    Raises
    ------
    ValueError
        If ``test_fraction`` is not in :math:`(0, 1)`, if ``val_fraction`` is not in
        :math:`[0, 1)`, or if ``test_fraction + val_fraction >= 1``, which would leave no
        examples for training. Also raised by :meth:`split` if ``times`` is given and
        some row's time is earlier than the row before it; the message names the first
        such row.

    See Also
    --------
    Splitter : The parent class, which checks the inputs and works out the set sizes.
    RandomSplit : Splits at random, which suits i.i.d. examples but not forecasting.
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
        if times is not None and np.any(times[1:] < times[:-1]):
            first_bad = int(np.flatnonzero(times[1:] < times[:-1])[0]) + 1
            raise ValueError(
                "TemporalSplit needs the rows in time order, but times decreases at row "
                f"{first_bad}: {times[first_bad - 1]} then {times[first_bad]}"
            )

        train = np.arange(n_train)
        val = np.arange(n_train, n_train + n_val)
        test = np.arange(n_train + n_val, n_examples)

        return [Split(train=train, val=val, test=test)]


class GroupSplit(Splitter):
    r"""Split a dataset by group, so that no group appears in more than one set.

    Examples often come in groups: several scans from each patient, several
    transactions from each customer. Examples in a group are more alike than examples
    from different groups, so they are not independent. A random split scatters each
    group across the sets, and a model can then score well on the test set by
    recognising the group (the patient, say) rather than by learning anything that
    carries over to new groups. Its error would look smaller than it will be on new
    groups.

    Each example :math:`i` belongs to a group :math:`g_i`, given by ``groups``. Whole
    groups are put into one set, so every example of a group lands in the same set:
    example :math:`i` is in the test set exactly when its group :math:`g_i` is one of
    the test groups, and likewise for the other sets.

    The distinct groups are shuffled with ``self.rng``. Whole groups are then taken, in
    that order, for the test set until it holds :math:`n_{\text{test}}` examples or
    more, stopping at the first group that brings it there. The next groups are taken
    for the validation set in the same way, until it holds :math:`n_{\text{val}}`
    examples or more (no groups when :math:`n_{\text{val}} = 0`). The remaining groups
    go to training. Each set's row indices are then shuffled with ``self.rng``, so they
    are in shuffled order, not grouped or sorted.

    Unlike the other splitters, the set sizes only approximately match the
    :math:`n_{\text{train}}`, :math:`n_{\text{val}}` and :math:`n_{\text{test}}` worked
    out by :meth:`Splitter.split`. The test and validation sets hold at least their
    target number of examples, and may overshoot it by less than the size of the last
    group they took. Training gets what is left, so it may hold fewer than
    :math:`n_{\text{train}}`. The larger the groups, the further the sizes can be from
    the targets.

    The test set holds only as many independent sources as it has groups, so the number
    of groups, not the number of examples, limits how reliable the estimate of the
    generalisation error is.

    The ``groups`` passed to :meth:`split` are required; the targets ``y`` and the
    ``times`` are ignored. NaN group labels are not supported and not checked: NaN
    never matches any group, so those examples end up in no set.

    Parameters
    ----------
    test_fraction : float
        Fraction of the examples to aim for in the test set, in :math:`(0, 1)`.
    val_fraction : float, default 0.0
        Fraction of the examples to aim for in the validation set, in :math:`[0, 1)`.
        Use 0 for no validation set.
    rng : numpy.random.Generator or None, default None
        Random number generator used to shuffle the groups and the indices in each set.
        Pass a seeded generator for reproducible splits. If None, a new unseeded
        generator is created.

    Raises
    ------
    ValueError
        If ``test_fraction`` is not in :math:`(0, 1)`, if ``val_fraction`` is not in
        :math:`[0, 1)`, or if ``test_fraction + val_fraction >= 1``, which would leave no
        examples for training. Also raised by :meth:`split` if ``groups`` is None or
        does not have shape ``(n_examples,)``, or if there are too few groups: when the
        test set takes every group, leaving none for validation (with
        ``val_fraction > 0``), or when the test and validation sets take every group,
        leaving none for training.

    See Also
    --------
    Splitter : The parent class, which checks the inputs and works out the set sizes.
    RandomSplit : Splits at random, ignoring the groups, which leaks when examples in a
        group are alike.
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
        r"""Choose the examples in each set, group by group.

        Works in these steps:

        1. Check that ``groups`` was given.
        2. Find the distinct groups with ``np.unique_counts``, and the number of
           examples in each.
        3. Shuffle the groups, together with their counts, with ``self.rng``.
        4. Take groups from the front for the test set with :meth:`_n_groups_to_reach`,
           stopping at the first that brings it to ``n_test`` examples or more.
        5. Take the next groups for the validation set in the same way, aiming for
           ``n_val`` examples (none when ``n_val`` is 0).
        6. Give the remaining groups to training, and check that validation (when
           ``n_val > 0``) and training each got at least one group.
        7. Put each row in the set that holds its group, using ``np.isin``.
        8. Shuffle each set's row indices with ``self.rng``.

        Parameters
        ----------
        n_examples : int
            Number of examples :math:`n`.
        n_train, n_val, n_test : int
            Number of examples to aim for in each set, as worked out by
            :meth:`Splitter.split`. Only ``n_val`` and ``n_test`` are used; training
            gets whatever is left.
        y : ndarray of shape (n_examples,) or None
            Targets, if given to :meth:`Splitter.split`. Ignored.
        times : ndarray of shape (n_examples,) or None
            Time of each example, if given to :meth:`Splitter.split`. Ignored.
        groups : ndarray of shape (n_examples,) or None
            Group label :math:`g_i` of each example. Required.

        Returns
        -------
        list of Split
            A list of length 1. Its ``train``, ``val`` and ``test`` are ndarrays of int,
            in shuffled order. The test set holds at least ``n_test`` examples and the
            validation set at least ``n_val``, either possibly more; training holds the
            rest, at most ``n_train``.

        Raises
        ------
        ValueError
            If ``groups`` is None, if ``n_val > 0`` and the test set took every group,
            leaving none for validation, or if no group is left for training.
        """
        if groups is None:
            raise ValueError("Argument groups is required for GroupSplit")

        unique_groups = np.unique_counts(groups)
        group_labels = unique_groups.values
        group_counts = unique_groups.counts

        order = self.rng.permutation(len(group_labels))
        group_labels = group_labels[order]
        group_counts = group_counts[order]

        n_test_groups = self._n_groups_to_reach(group_counts, n_test)

        n_val_groups = self._n_groups_to_reach(group_counts[n_test_groups:], n_val)

        n_groups = len(group_labels)
        n_train_groups = n_groups - n_test_groups - n_val_groups
        if n_val > 0 and n_val_groups < 1:
            raise ValueError(
                f"Not enough groups: all {n_groups} groups went to the test set, "
                "leaving none for validation"
            )
        if n_train_groups < 1:
            raise ValueError(
                f"Not enough groups: {n_test_groups} test and {n_val_groups} validation "
                f"groups use all {n_groups} groups, leaving none for training"
            )

        test_groups = group_labels[:n_test_groups]
        val_groups = group_labels[n_test_groups : n_test_groups + n_val_groups]
        train_groups = group_labels[n_test_groups + n_val_groups :]

        all_examples = np.arange(n_examples)
        test = all_examples[np.isin(groups, test_groups)]
        val = all_examples[np.isin(groups, val_groups)]
        train = all_examples[np.isin(groups, train_groups)]

        train = self.rng.permutation(train)
        val = self.rng.permutation(val)
        test = self.rng.permutation(test)

        return [Split(train=train, val=val, test=test)]

    @staticmethod
    def _n_groups_to_reach(group_counts: np.ndarray, target: int) -> int:
        """Number of groups, taken from the front, needed to hold ``target`` examples.

        Stops at the first group that brings the running total to ``target`` or more,
        so the groups may hold more than ``target`` examples. Returns 0 if ``target``
        is 0, and all the groups if together they hold fewer than ``target``.
        """
        if target == 0:
            return 0
        reached = np.cumsum(group_counts) >= target
        if not np.any(reached):
            return len(group_counts)
        # argmax of a boolean array is the position of its first True
        return int(np.argmax(reached)) + 1
