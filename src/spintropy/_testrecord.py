"""
Record what every oracle check measured, so the two languages can be compared.

The oracle tests under `spintropy/tests/` check the same physics, against the
same analytic references, as the `.m` files under Spinach's `tests/`. Only one
side says so out loud: Spinach's `test_close` appends

    PASS: 1H explicit formula, error=1.234e-16, tolerance=1.000e-09 -- ...

to `result.messages` for every check, while `spintropy.tests.lib` records only
the checks that FAIL, into the bag in `spintropy/tests/conftest.py`, and says
nothing about the ones that pass. So the output of the two suites cannot be
compared line for line.

This plugin closes that gap WITHOUT changing either helper. It replaces
`test_close` and `test_true` in `spintropy.tests.lib` with wrappers that call
the originals unchanged and record what each check measured, then writes one
JSON file for the development tooling to join against the MATLAB side.

    SPINTROPY_TESTRECORD=tmp/test_parity/python.json \\
        .venv/bin/python -m pytest -p spintropy._testrecord src/spintropy/tests -q

`-p` is what makes this work: plugin configuration happens before collection
imports any test module, and each oracle test does

    from spintropy.tests.lib.test_close import test_close

which binds the name at import. Patch after that and every one of them holds
the original. There is no programmatic entry point for the same reason -- by the
time you could call one from a test, it would be too late.

The wrappers are ADDITIVE: they call through to the original, return what it
returned, and compute their diagnostics afterwards behind a guard. A test
outcome is never changed by whether recording succeeded.

The outcome of a check is read from the failure bag in
`spintropy/tests/conftest.py`, NOT from an exception. The helpers record a
failure rather than raising one, so `except AssertionError` would record every
failing check as a PASS.

This module has no MATLAB counterpart.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import json
import math
import os
from functools import wraps
from pathlib import Path
from typing import Any

#: Where to write the recording. Required: asking for the plugin without
#: saying where its output goes is a mistake, not a default.
OUTPUT_ENV = 'SPINTROPY_TESTRECORD'

# The oracle tree. A test outside it has no Spinach counterpart to be compared
# against, so it is recorded as nothing
_ORACLE_ROOT = 'src/spintropy/tests/'

# id -> the record being built for it, in first-seen order
_tests: dict[str, dict[str, Any]] = {}

# The test whose checks are currently being recorded
_current: str | None = None

# Module-level so a second install() is a no-op rather than a wrapper around
# a wrapper, which would record every check twice
_installed = False


def test_key(nodeid: str) -> str | None:
    """The join key for an oracle test, or None if this is not one.

    The key is the FILE BASENAME, which the two sides carry verbatim::

        test_ppm_hz_roundtrip                       test_entry(...,'test_ppm_hz_roundtrip')
        tests/kernel/test_ppm_hz_roundtrip.m        in MATLAB Spinach
        src/spintropy/tests/kernel/test_ppm_hz_roundtrip.py

    NOT the manifest `id`, which looks like the obvious key and is not one.
    It is hand-written in Spinach's `test_manifest.m` rather than derived
    from the path, and disagrees with the filename for some tests, which a
    join on it would silently drop. The basename is a MATLAB function name,
    so Spinach's own path rules guarantee it is unique.
    """

    # Drop the ::test_function part, leaving the rootdir-relative file path
    path = Path(nodeid.split('::', 1)[0])

    # A test outside the oracle tree has nothing to be joined to, and a key
    # for it would make a parity row that could never be matched
    if not path.as_posix().startswith(_ORACLE_ROOT):
        return None

    return path.stem


def install() -> None:
    """Replace the two assertion helpers with recording wrappers."""

    global _installed

    # Wrapping twice would record every check twice
    if _installed:
        return

    # Swap each helper, in its own module, for its recording wrapper
    from spintropy.tests.lib import test_close as close_module
    from spintropy.tests.lib import test_true as true_module

    close_module.test_close = _wrap_close(close_module.test_close)
    true_module.test_true = _wrap_true(true_module.test_true)
    _installed = True


def _wrap_close(original: Any) -> Any:
    """Wrap `test_close` so each check's error norm and tolerance are kept."""

    @wraps(original)
    def test_close(
        label: str,
        observed: Any,
        reference: Any,
        abs_tol: Any,
        rel_tol: Any,
        why: str,
    ) -> None:
        # Note where the failure bag ends before the check records into it
        marker = _bag_length()

        # Call through first, so the outcome is the original's in every case
        original(label, observed, reference, abs_tol, rel_tol, why)

        # The check records a failure rather than raising one
        status, detail = _bag_outcome(marker)
        _append('close', label, why, status, detail, observed, reference, abs_tol, rel_tol)

    # pytest collects module-level names matching `test_*`, and every oracle module
    # imports this one; `wraps` copies the flag, but stating it keeps it explicit
    test_close.__test__ = False
    return test_close


def _wrap_true(original: Any) -> Any:
    """Wrap `test_true` so each logical check's outcome is kept.

    A logical check has no numeric content on either side -- Spinach's
    message is `PASS: <label> -- <why>` with no error norm -- so these
    contribute status agreement only.
    """

    @wraps(original)
    def test_true(label: str, condition: Any, why: str) -> bool:
        # Note where the failure bag ends before the check records into it
        marker = _bag_length()

        # Call through first, so the outcome is the original's in every case
        passed = original(label, condition, why)

        # The check records a failure rather than raising one
        status, detail = _bag_outcome(marker)
        _append('true', label, why, status, detail, None, None, None, None)

        # The flag guards the caller's dependent checks, so it is returned unchanged
        return passed

    # See the note in _wrap_close
    test_true.__test__ = False
    return test_true


def _bag_length() -> int:
    """How many failed checks the running test has recorded so far."""

    from spintropy.tests.conftest import recorded_failures

    return len(recorded_failures())


def _bag_outcome(marker: int) -> tuple[str, str]:
    """Read one check's outcome out of the failure bag it records into.

    The two helpers record a failure rather than raising one, so `except
    AssertionError` would see nothing. A check has failed exactly when it grew
    the bag, and the detail it appended is the `FAIL:` message that Spinach
    writes into `result.messages`.
    """

    from spintropy.tests.conftest import recorded_failures

    bag = recorded_failures()
    if len(bag) > marker:
        return 'FAIL', bag[-1]

    return 'PASS', ''


def _append(
    kind: str,
    label: str,
    why: str,
    status: str,
    detail: str,
    observed: Any,
    reference: Any,
    abs_tol: Any,
    rel_tol: Any,
) -> None:
    """Record one check against the test currently running."""

    # A check raised outside any test -- at import or in a fixture -- has
    # nothing to be attributed to, and inventing an owner for it would put
    # it in some other test's list
    if _current is None:
        return

    # Only a numeric check has an error norm and a limit to recompute
    error_norm, limit, note = (None, None, '')
    if kind == 'close':
        error_norm, limit, note = _diagnose(observed, reference, abs_tol, rel_tol)

    _tests[_current]['checks'].append(
        {
            'kind': kind,
            'label': label,
            'why': why,
            'status': status,
            'error_norm': error_norm,
            'limit': limit,
            'detail': _one_line(detail),
            'note': note,
        }
    )


def _diagnose(observed: Any, reference: Any, abs_tol: Any, rel_tol: Any) -> tuple[float | None, float | None, str]:
    """Recompute what `test_close` measured, using its own helpers.

    Reusing `_densify` and `_norm2` from `test_close` rather than
    reimplementing them is what keeps this in step with it: the recorded
    number is the number the check tested, not a second opinion about it.

    Returns (error_norm, limit, note). A note is non-empty exactly when the
    numbers could not be produced, so a missing measurement always says why
    rather than reading as an absent check.
    """

    from spintropy.tests.lib import test_close as close_module

    try:
        obs = close_module._densify(observed)
        ref = close_module._densify(reference)

        # The original fails a shape mismatch before it computes anything,
        # and so must this -- the subtraction below would broadcast instead
        if obs.shape != ref.shape:
            return None, None, f'size mismatch, observed {obs.shape} vs reference {ref.shape}'

        error_norm = close_module._norm2((obs - ref).ravel())
        limit = float(abs_tol) + float(rel_tol) * max(1.0, close_module._norm2(ref.ravel()))
    except Exception as exc:
        # Deliberately silenced, and deliberately not silent: recording must
        # never change a test's outcome, so the reason is carried in the row
        return None, None, f'{type(exc).__name__}: {exc}'

    # JSON has no spelling for inf or nan, and the original rejects both
    if not (math.isfinite(error_norm) and math.isfinite(limit)):
        return None, None, f'non-finite comparison scalar, error={error_norm}, limit={limit}'

    return float(error_norm), float(limit), ''


def _one_line(text: str) -> str:
    """Collapse a message to one line, for a field that ends up in a TSV."""

    return ' '.join(text.split())


def pytest_configure(config: Any) -> None:
    """pytest entry point, reached by `-p spintropy._testrecord`."""

    import pytest

    # A recording with nowhere to go is a usage error, not a default
    if not os.environ.get(OUTPUT_ENV, ''):
        raise pytest.UsageError(
            f'{OUTPUT_ENV} is not set. The recording plugin needs a destination for its '
            f'JSON output: {OUTPUT_ENV}=tmp/test_parity/python.json'
        )

    # Runs before collection imports any test module, which is the ordering
    # the `from ... import test_close` in every oracle module requires
    install()


def pytest_runtest_setup(item: Any) -> None:
    """Open a record for the test about to run, so its checks have an owner."""

    global _current

    _current = test_key(item.nodeid)
    if _current is None:
        return

    _tests.setdefault(
        _current,
        {'key': _current, 'nodeid': item.nodeid, 'status': 'NOTRUN', 'elapsed_s': 0.0, 'error': '', 'checks': []},
    )


def pytest_runtest_logreport(report: Any) -> None:
    """Record the test-level outcome once its body has run."""

    # Setup, call and teardown report separately; the call is the test body
    key = test_key(report.nodeid)
    if key is None or key not in _tests:
        return

    record = _tests[key]

    # A collection or fixture error never reaches the body, and reporting it
    # as anything other than a failure would hide it
    if report.when in ('setup', 'teardown') and report.failed:
        record['status'] = 'FAIL'
        record['error'] = _failure_reason(report.longreprtext)
        return

    # A skip is decided during setup, so its report never has a call phase
    if report.when == 'setup' and report.skipped:
        record['status'] = 'XFAIL' if hasattr(report, 'wasxfail') else 'SKIP'
        record['error'] = _skip_reason(report)
        return

    if report.when != 'call':
        return

    record['elapsed_s'] = float(report.duration)

    # An expected failure is neither a pass nor a failure, and Spinach's suite has
    # no such outcome, so it is named rather than folded into either
    if hasattr(report, 'wasxfail'):
        record['status'] = 'XPASS' if report.passed else 'XFAIL'
        record['error'] = _one_line(str(report.wasxfail))
    elif report.passed:
        record['status'] = 'PASS'
    elif report.skipped:
        record['status'] = 'SKIP'
        record['error'] = _skip_reason(report)
    else:
        record['status'] = 'FAIL'
        record['error'] = _failure_reason(report.longreprtext)


def pytest_sessionfinish(session: Any, exitstatus: int) -> None:
    """Write the recording where the development tooling will find it."""

    destination = Path(os.environ[OUTPUT_ENV])
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {'tests': list(_tests.values())}
    destination.write_text(json.dumps(payload, indent=1), encoding='utf-8')


def _failure_reason(text: str) -> str:
    """The exception message from a pytest traceback.

    pytest marks the exception lines with a leading `E`, and everything after
    them is the source location. Taking the last line instead yields the
    location of the raise in the conftest hook that fails a test whose body
    recorded a failed check -- true, and useless in a table, because every
    oracle test would report the same thing.
    """

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    flagged = [line[1:].strip() for line in lines if line == 'E' or line.startswith('E ')]
    if flagged:
        return _one_line(' '.join(flagged))
    return _one_line(lines[-1]) if lines else ''


def _skip_reason(report: Any) -> str:
    """The reason a test was skipped, from whichever shape longrepr took.

    It is a (path, lineno, reason) tuple for a plain skip and a full
    exception representation for an xfail, and indexing the second as if it
    were the first takes the whole session down with an INTERNALERROR.
    """

    longrepr = getattr(report, 'longrepr', None)
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        return _one_line(str(longrepr[2]))
    return _failure_reason(report.longreprtext)
