"""
Fixtures and the check-accumulation gate for the upstream oracle suite.

Every file under this tree is a port of one of Spinach's own tests, and
upstream runs each of those in a session of its own. pytest runs all of them
in ONE process, so session state such as matplotlib's global figure registry,
which several of these tests count, would leak from one file into the next.
The fixtures below give each ported test the empty state a session of its own
starts with.

The second half of this file is the accumulation gate. `test_close` and
`test_true` do not raise on a failed check: they record its detail and return,
so the checks after a failed one are still evaluated, and the test's status is
decided from the record rather than from an exception. A helper called inside
a test body cannot fail that test once the body has returned, and
`pytest_runtest_call` is the hook that closes that gap, the only one that
closes it correctly.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import importlib
from typing import Any

import matplotlib.pyplot as plt
import pytest

# The checks the running test has recorded as failed, in the order they were
# recorded. `tests/lib/test_close.py` and `tests/lib/test_true.py` append to
# it, `spintropy/_testrecord.py` reads it, and the wrapper below raises on it.
_recorded_failures: list[str] = []


def record_failure(detail: str) -> None:
    """Record one failed check against the test currently running.

    The detail joins the module's failure list, so no result structure has to
    be threaded through every check by hand.
    """

    _recorded_failures.append(detail)


def recorded_failures() -> list[str]:
    """The live failure bag, in the order the checks recorded their details."""

    return _recorded_failures


def clear_failures() -> None:
    """Empty the failure bag, so no test can inherit or export a failed check."""

    _recorded_failures.clear()


@pytest.fixture(autouse=True)
def _oracle_figure_isolation():
    """Give each ported test the empty figure registry a session of its own starts with."""

    # Clear on the way in, so a leak cannot be inherited
    plt.close('all')

    yield

    # Clear on the way out, so a leak cannot be exported
    plt.close('all')


@pytest.fixture(autouse=True)
def _no_worker_count_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each ported test a session with no worker count asked for.

    The worker count `create()` takes from `sys['parallel']` is session state:
    `poolsize()` reads it, so it sizes every later parallel loop in the
    process. Many of these tests ask `create()` for one worker, and without
    this every later test in the run would inherit that width. The value
    before the test is put back after it.
    """
    monkeypatch.setattr(importlib.import_module('spintropy.kernel.utilities.poolsize'), '_REQUESTED_WIDTH', None)


@pytest.fixture(autouse=True)
def _oracle_failure_bag():
    """Give each ported test an empty failure list."""

    # Clear on the way in, so a leak cannot be inherited
    clear_failures()

    yield

    # Clear on the way out, so a leak cannot be exported
    clear_failures()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Any:
    """Fail a ported test whose body recorded a failed check.

    Raising HERE rather than in a report hook is what keeps the rest of pytest
    honest: the exception becomes part of `CallInfo`, which is where the xfail
    machinery reads the outcome from, so an `xfail(strict=True)` row that
    accumulates a failure is still reported XFAIL.
    """

    # Let the body run to the end, so every check it makes is evaluated
    result = yield

    # Report every failed check at once
    failures = recorded_failures()
    if failures:
        raise AssertionError('accumulated check failures:\n' + '\n'.join(failures))

    return result
