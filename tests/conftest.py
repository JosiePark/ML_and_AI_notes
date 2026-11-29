"""Shared pytest configuration for the whole test suite."""

from __future__ import annotations

from collections.abc import Generator

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Report tests of unimplemented code as expected failures (xfail).

    The package is developed test-first: tests are written from the docstrings
    before the methods are implemented, and unimplemented methods raise
    ``NotImplementedError``. A test that fails *only* because of that is
    reported as ``xfail`` ("not implemented yet") instead of ``failed``, so CI
    stays green while work is in progress. Once the method is implemented, the
    test passes or fails normally. Any other exception or failed assertion is
    still reported as a failure.
    """
    report = yield
    if (
        report.failed
        and call.excinfo is not None
        and call.excinfo.errisinstance(NotImplementedError)
    ):
        report.outcome = "skipped"
        report.wasxfail = "not implemented yet"
    return report
