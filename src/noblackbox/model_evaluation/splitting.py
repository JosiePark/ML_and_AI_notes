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

    The targets ``y`` are ignored: which examples go where does not depend on them.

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
        self, n_examples: int, n_train: int, n_val: int, n_test: int, y: np.ndarray | None
    ) -> list[Split]:
        indices = self.rng.permutation(n_examples)
        train = indices[:n_train]
        val = indices[n_train : n_train + n_val]
        test = indices[n_train + n_val :]

        return [Split(train=train, val=val, test=test)]
