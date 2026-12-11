"""Smoke test: the package can be imported."""

import ml_and_ai_notes


def test_package_imports() -> None:
    assert isinstance(ml_and_ai_notes.__version__, str)
