"""
Adds a logical regression check with a clear message. Syntax:

    passed = test_true(label, condition, why)

Parameters:

    label      - check label

    condition  - logical pass/fail condition

    why        - explanation of the right answer

Outputs:

    passed     - True when the condition held

A failed check is recorded rather than raised, so that the checks that
follow it in the calling test are still evaluated; the recorded failures
decide the status of the test once its body has returned. Where
the check is a precondition for the statements that follow it, the
caller must guard those statements with the passed flag, because a
secondary Python exception would escape the test body and leave the
remaining checks unevaluated.

Translated from test_true.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sps

from spintropy.tests.conftest import record_failure

# numpy dtype kinds that count as logical or numeric
NUMERIC_KINDS = frozenset('biufc')


def test_true(label: str, condition: Any, why: str) -> bool:
    """Check that a scalar condition holds, and report whether it did.

    A non-scalar condition fails rather than being reduced, which is what
    stops ``all(...)`` being forgotten around an elementwise comparison.

    A failed check is RECORDED rather than raised, so the checks after it in
    the calling test are still evaluated. Where the check is a precondition
    for the statements that follow it, the caller must guard those statements
    with the returned flag, because a secondary Python exception would escape
    the test body and leave the remaining checks unevaluated.

    Parameters
    ----------
    label : str
        Check label, quoted verbatim in the failure message.

    condition : bool, np.bool_ or one-element array
        The condition under test.

    why : str
        Explanation of why the condition must hold.

    Returns
    -------
    bool
        True when the condition held.

    Raises
    ------
    ValueError
        When an argument is not of the kind the check can be made on.
    """

    # Check consistency
    _grumble(label, condition, why)

    # DIV: b54dc74985170d58d9a0d8

    # A sparse matrix does not survive np.asarray, so its values are read here
    if sps.issparse(condition):
        passed = math.prod(condition.shape) == 1 and bool(condition.toarray().reshape(-1)[0])

    # Evaluate the condition; a one-element array counts as a scalar
    else:
        value = np.asarray(condition)
        passed = value.size == 1 and bool(value.reshape(-1)[0])

    # Record the outcome of the check
    if not passed:
        record_failure(f'FAIL: {label} -- {why}')

    return passed


def _is_logical_or_numeric(value: Any) -> bool:
    """True for a logical or numeric value, decided on the numpy dtype kind."""

    # A sparse matrix carries its own dtype and never survives np.asarray
    if sps.issparse(value):
        return bool(value.dtype.kind in NUMERIC_KINDS)

    # Anything numpy cannot read as an array is neither logical nor numeric
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        return False

    return bool(array.dtype.kind in NUMERIC_KINDS)


def _is_nonempty_string(value: Any) -> bool:
    """True for a non-empty string, as a label or an explanation must be."""

    return isinstance(value, str) and value != ''


def _grumble(label: Any, condition: Any, why: Any) -> None:
    """Consistency enforcement for test_true function inputs."""

    # The label is quoted verbatim into every message this check emits
    if not _is_nonempty_string(label):
        raise ValueError('label must be a non-empty character string.')

    # A condition that is neither logical nor numeric has no truth value here
    if not _is_logical_or_numeric(condition):
        raise ValueError('condition must be logical or numeric.')

    # The explanation is what a reader of a failure has instead of the source
    if not _is_nonempty_string(why):
        raise ValueError('why must be a non-empty character string.')


# Not a test: see the comment on test_close.__test__
test_true.__test__ = False
