"""Tests for the oracle-suite recording plugin.

What the plugin PRODUCES is exercised end to end by the development tooling's
run of the oracle suite in both languages, which needs MATLAB. This file tests
the three parts that can be wrong without MATLAB being involved: the join key,
the wrapping of the two assertion helpers, and the report hook that turns a
pytest outcome into a recorded status.

It is careful to put the helpers back. `install()` mutates module attributes
in `spintropy.tests.lib`, and leaving a wrapper in place would keep recording
into a dictionary nobody drains for the rest of the session.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from spintropy import _testrecord
from spintropy.tests.conftest import clear_failures, recorded_failures


@pytest.fixture(autouse=True)
def _restore_helpers() -> Iterator[None]:
    """Guarantee the two helpers and the plugin state survive every test."""

    from spintropy.tests.lib import test_close as close_module
    from spintropy.tests.lib import test_true as true_module

    saved_close = close_module.test_close
    saved_true = true_module.test_true
    saved_installed = _testrecord._installed
    saved_tests = dict(_testrecord._tests)
    saved_current = _testrecord._current
    saved_failures = list(recorded_failures())

    try:
        yield
    finally:
        close_module.test_close = saved_close
        true_module.test_true = saved_true
        _testrecord._installed = saved_installed
        _testrecord._tests.clear()
        _testrecord._tests.update(saved_tests)
        _testrecord._current = saved_current
        clear_failures()
        recorded_failures().extend(saved_failures)


def _arm(key: str = 'test_probe') -> list[dict[str, Any]]:
    """Install the wrappers and open a record for them to write into."""

    _testrecord.install()
    clear_failures()
    _testrecord._tests.clear()
    _testrecord._tests[key] = {
        'key': key,
        'nodeid': '',
        'status': 'NOTRUN',
        'elapsed_s': 0.0,
        'error': '',
        'checks': [],
    }
    _testrecord._current = key
    return _testrecord._tests[key]['checks']


# --------------------------------------------------------------- the key ---


def test_key_is_the_file_basename() -> None:
    """The key is what both languages carry verbatim, with no derivation."""

    nodeid = 'src/spintropy/tests/kernel/test_ppm_hz_roundtrip.py::test_ppm_hz_roundtrip'
    assert _testrecord.test_key(nodeid) == 'test_ppm_hz_roundtrip'


def test_key_is_not_the_manifest_id() -> None:
    """The four tests whose manifest id disagrees with their filename.

    These are the ones a join on `id` would silently drop, so they are named
    individually rather than covered by the general rule above.
    """

    # 'optimcon/grape_one_spin' in the manifest, tests/kernel/ on disk
    assert (
        _testrecord.test_key('src/spintropy/tests/kernel/test_optimcon_grape_one_spin.py::x')
        == 'test_optimcon_grape_one_spin'
    )

    # 'kernel/dynamic_integrity_includes_mex' in the manifest, _suite on disk
    assert (
        _testrecord.test_key('src/spintropy/tests/kernel/test_dynamic_integrity_includes_mex_suite.py::x')
        == 'test_dynamic_integrity_includes_mex_suite'
    )

    # 'examples/dynamic_examples_smoke' in the manifest, tests/kernel/ on disk
    assert (
        _testrecord.test_key('src/spintropy/tests/kernel/test_dynamic_examples_smoke.py::x')
        == 'test_dynamic_examples_smoke'
    )


def test_key_rejects_a_test_outside_the_oracle_tree() -> None:
    """A test with no upstream counterpart has nothing to be joined to."""

    # This very file. Recording it would add a parity row that can only ever
    # read MISSING(matlab).
    assert _testrecord.test_key('tests/test__testrecord.py::test_key_is_the_file_basename') is None
    assert _testrecord.test_key('tests/kernel/test_create.py::test_create') is None


# ---------------------------------------------------------- the wrappers ---


def test_install_is_idempotent() -> None:
    """A second install() must not wrap the wrapper and record twice."""

    from spintropy.tests.lib import test_close as close_module

    _testrecord.install()
    first = close_module.test_close

    _testrecord.install()

    assert close_module.test_close is first


def test_wrappers_keep_dunder_test_false() -> None:
    """Without this, all 104 ported modules report a spurious collected test.

    pytest collects module-level names matching `test_*`, and every ported
    file imports both helpers into module scope.
    """

    from spintropy.tests.lib import test_close as close_module
    from spintropy.tests.lib import test_true as true_module

    _testrecord.install()

    assert close_module.test_close.__test__ is False
    assert true_module.test_true.__test__ is False


def test_a_passing_check_is_recorded_with_its_numbers() -> None:
    """The whole point: a PASS carries the error norm MATLAB prints."""

    checks = _arm()
    from spintropy.tests.lib.test_close import test_close

    test_close('probe', np.array([1.0, 2.0]), np.array([1.0, 2.0]), 1e-9, 1e-12, 'exact')

    assert len(checks) == 1
    assert checks[0] == {
        'kind': 'close',
        'label': 'probe',
        'why': 'exact',
        'status': 'PASS',
        'error_norm': 0.0,
        'limit': 1e-9 + 1e-12 * np.sqrt(5.0),
        'detail': '',
        'note': '',
    }


def test_a_failing_check_is_recorded_from_the_bag_not_from_an_exception() -> None:
    """The wrapper reads the failure bag, not `except AssertionError`.

    Upstream's helpers record a failed check instead of throwing, so an
    `except AssertionError` is silent: a wrapper relying on it records
    `status=PASS` for a check whose `error_norm=1.0` exceeds its `limit=0.0`.
    """

    checks = _arm()
    from spintropy.tests.lib.test_close import test_close

    test_close('probe', np.array([1.0]), np.array([2.0]), 0.0, 0.0, 'off by one')

    assert recorded_failures() == ['FAIL: probe, error=1.000e+00, limit=0.000e+00 -- off by one']
    assert len(checks) == 1
    assert checks[0]['status'] == 'FAIL'
    assert checks[0]['error_norm'] == pytest.approx(1.0)
    assert 'FAIL: probe' in checks[0]['detail']


def test_a_logical_check_records_status_only() -> None:
    """test_true has no numeric content on either side, and says so."""

    checks = _arm()
    from spintropy.tests.lib.test_true import test_true

    assert test_true('probe', True, 'because') is True

    assert checks[0]['kind'] == 'true'
    assert checks[0]['status'] == 'PASS'
    assert checks[0]['error_norm'] is None
    assert checks[0]['limit'] is None


def test_the_wrapper_returns_the_guard_flag_test_true_produces() -> None:
    """Upstream guards six dependent blocks on it, so it must survive wrapping.

    A wrapper that called the original and dropped its value would return None
    for a `test_true` that returned True, and every guarded block would be
    skipped.
    """

    checks = _arm()
    from spintropy.tests.lib.test_true import test_true

    assert test_true('probe', False, 'the precondition that did not hold') is False

    assert recorded_failures() == ['FAIL: probe -- the precondition that did not hold']
    assert checks[0]['status'] == 'FAIL'
    assert checks[0]['detail'] == 'FAIL: probe -- the precondition that did not hold'


def test_a_size_mismatch_is_noted_rather_than_silently_dropped() -> None:
    """A check with no recoverable numbers must say WHY it has none."""

    checks = _arm()
    from spintropy.tests.lib.test_close import test_close

    test_close('probe', np.zeros(3), np.zeros(4), 1e-9, 0.0, 'shapes differ')

    assert checks[0]['status'] == 'FAIL'
    assert checks[0]['error_norm'] is None
    assert 'size mismatch' in checks[0]['note']


def test_a_check_outside_any_test_is_not_attributed_to_one() -> None:
    """Inventing an owner would put the check in some other test's list."""

    _arm()
    _testrecord._current = None
    from spintropy.tests.lib.test_close import test_close

    test_close('orphan', np.zeros(2), np.zeros(2), 1e-9, 0.0, 'nobody is running')

    assert _testrecord._tests['test_probe']['checks'] == []


# ------------------------------------------------------- the report hook ---


def test_failure_reason_takes_the_message_not_the_source_location() -> None:
    """The last line of a pytest traceback names the file, not the reason.

    Taking it would make all 104 tests report the same line of `test_close.py`
    and `AssertionError`, which is true and says nothing.
    """

    traceback = (
        '    def test_probe():\n'
        '>       test_close(...)\n'
        'E       AssertionError: accumulated check failures: FAIL: cubic_roots triple root, error=4.931e-06\n'
        '\n'
        'src/spintropy/tests/lib/test_close.py:115: AssertionError'
    )

    assert _testrecord._failure_reason(traceback) == (
        'AssertionError: accumulated check failures: FAIL: cubic_roots triple root, error=4.931e-06'
    )


def test_failure_reason_falls_back_when_nothing_is_flagged() -> None:
    """A traceback with no `E` lines still has to yield something."""

    assert _testrecord._failure_reason('some\nplain\ntext') == 'text'
    assert _testrecord._failure_reason('') == ''


def test_skip_reason_survives_both_longrepr_shapes() -> None:
    """longrepr is a 3-tuple for a skip and an object for an xfail.

    Indexing the second as if it were the first raises TypeError inside a
    pluggy hook, which pytest turns into an INTERNALERROR that terminates the
    session and still leaves a recording, which is the shape of failure that
    looks complete.
    """

    plain_skip = type('R', (), {'longrepr': ('file.py', 12, 'Skipped: needs a pool'), 'longreprtext': ''})()
    assert _testrecord._skip_reason(plain_skip) == 'Skipped: needs a pool'

    # Any non-tuple longrepr, which is what an xfail carries
    xfail = type('R', (), {'longrepr': object(), 'longreprtext': 'E   AssertionError: known bug'})()
    assert _testrecord._skip_reason(xfail) == 'AssertionError: known bug'


def test_one_line_collapses_whitespace() -> None:
    """These fields end up in a tab separated table."""

    assert _testrecord._one_line('a\tb\n c  d ') == 'a b c d'
