"""Tests for the colour scheme and Matplotlib style in ``noblackbox.plotting``.

Matplotlib is imported here under the plotting-helper exception in
``tests/CLAUDE.md``: only to read and restore rcParams and to normalise
colours. No figures are drawn.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

import matplotlib as mpl
import pytest

from noblackbox import plotting

HEX_COLOUR = re.compile(r"#[0-9a-f]{6}")

COLOUR_NAMES = [
    "SCHEME_SAPPHIRE",
    "SCHEME_PINK",
    "SCHEME_TERRACOTTA",
    "SCHEME_LAVENDER",
    "SCHEME_WHITE",
    "SCHEME_ASH",
    "SAPPHIRE",
    "TERRACOTTA",
    "LAVENDER",
    "SAGE",
    "INK",
    "MUTED",
    "GRID",
    "SAPPHIRE_TINT",
    "TERRACOTTA_TINT",
    "LAVENDER_TINT",
    "SAGE_TINT",
    "PINK_TINT",
]


@pytest.fixture(autouse=True)
def _restore_rcparams() -> Iterator[None]:
    """Undo any rcParams changes made by a test, so global state does not leak."""
    with mpl.rc_context():
        yield


# -- Colour constants -----------------------------------------------------------


@pytest.mark.parametrize("name", COLOUR_NAMES, ids=COLOUR_NAMES)
def test_colour_constant_is_seven_character_lowercase_hex(name: str) -> None:
    colour = getattr(plotting, name)

    assert isinstance(colour, str)
    assert HEX_COLOUR.fullmatch(colour), f"{name} = {colour!r} is not '#rrggbb' in lowercase"


def test_series_is_sapphire_terracotta_lavender_sage_in_order() -> None:
    assert plotting.SERIES == (
        plotting.SAPPHIRE,
        plotting.TERRACOTTA,
        plotting.LAVENDER,
        plotting.SAGE,
    )


def test_series_is_a_tuple() -> None:
    """A tuple, so the shared scheme cannot be changed in place by a caller."""
    assert isinstance(plotting.SERIES, tuple)


def test_series_colours_are_distinct() -> None:
    assert len(set(plotting.SERIES)) == len(plotting.SERIES)


# -- apply_style ----------------------------------------------------------------


def test_apply_style_returns_none() -> None:
    assert plotting.apply_style() is None


def test_apply_style_sets_colour_cycle_to_series_in_order() -> None:
    """Lines plotted without a colour take the series colours in order."""
    plotting.apply_style()

    colours = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    assert [mpl.colors.to_hex(c) for c in colours] == list(plotting.SERIES)


@pytest.mark.parametrize(
    ("key", "constant"),
    [
        ("text.color", "INK"),
        ("axes.labelcolor", "INK"),
        ("axes.titlecolor", "INK"),
        ("axes.edgecolor", "MUTED"),
        ("xtick.color", "MUTED"),
        ("ytick.color", "MUTED"),
        ("grid.color", "GRID"),
    ],
    ids=lambda v: v,
)
def test_apply_style_sets_text_axis_and_grid_inks(key: str, constant: str) -> None:
    plotting.apply_style()

    assert mpl.colors.to_hex(mpl.rcParams[key]) == getattr(plotting, constant)


@pytest.mark.parametrize(
    "key",
    ["figure.facecolor", "savefig.facecolor", "axes.facecolor"],
    ids=lambda v: v,
)
def test_apply_style_keeps_a_white_background(key: str) -> None:
    plotting.apply_style()

    assert mpl.colors.to_hex(mpl.rcParams[key]) == "#ffffff"


def test_apply_style_turns_the_grid_on() -> None:
    """The style sets a grid colour, so the grid must be shown for it to matter."""
    plotting.apply_style()

    assert mpl.rcParams["axes.grid"] is True


def test_apply_style_is_idempotent() -> None:
    """Calling it twice gives the same rcParams as calling it once."""
    plotting.apply_style()
    once = dict(mpl.rcParams)

    plotting.apply_style()

    assert dict(mpl.rcParams) == once
