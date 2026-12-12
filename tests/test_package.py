"""Smoke test: the package can be imported."""

import noblackbox


def test_package_imports() -> None:
    assert isinstance(noblackbox.__version__, str)
