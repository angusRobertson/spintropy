"""
Adds a numerical regression check with tolerances and explanation. Syntax:

    test_close(label, observed, reference, abs_tol, rel_tol, why)

Parameters:

    label      - check label

    observed   - value produced by Spinach

    reference  - independently known right answer

    abs_tol    - absolute tolerance

    rel_tol    - relative tolerance

    why        - explanation of the right answer

Outputs:

    none

A failed check is recorded rather than raised, so that the checks that
follow it in the calling test are still evaluated; the recorded failures
decide the status of the test once its body has returned. The
conditions that prevent the comparison from being made at all, namely
a size mismatch and non-finite data, are recorded in the same way.

Translated from test_close.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy.tests.conftest import record_failure

# A logical or numeric argument: an array, either sparse API, a scalar, or a sequence of them
NumericInput: TypeAlias = (
    np.ndarray | sps.spmatrix | sps.sparray | np.generic | bool | int | float | complex | list | tuple
)

# numpy dtype kinds that count as logical or numeric
NUMERIC_KINDS = frozenset('biufc')


def test_close(
    label: str,
    observed: NumericInput,
    reference: NumericInput,
    abs_tol: int | float | np.integer | np.floating,
    rel_tol: int | float | np.integer | np.floating,
    why: str,
) -> None:
    """Check that an observed value matches an independently known reference.

    The tolerance is ``abs_tol + rel_tol * max(1, ||reference||)``.

    A failed check is RECORDED rather than raised, so the checks after it in
    the calling test are still evaluated. The ``pytest_runtest_call`` wrapper
    in ``src/spintropy/tests/conftest.py`` turns a non-empty bag into a test
    failure once the body has returned.

    Parameters
    ----------
    label : str
        Check label, quoted verbatim in the failure message.

    observed : ndarray, sparse matrix, scalar or sequence
        The value produced by Spintropy.

    reference : ndarray, sparse matrix, scalar or sequence
        The independently known right answer.

    abs_tol : float
        Absolute tolerance.

    rel_tol : float
        Relative tolerance, scaled by the reference norm.

    why : str
        Explanation of why the reference is the right answer.

    Raises
    ------
    ValueError
        When an argument is not of the kind the check can be made on.
    """

    # Check consistency
    _grumble(label, observed, reference, abs_tol, rel_tol, why)

    # Convert sparse arrays for norm evaluation
    observed = _densify(observed)
    reference = _densify(reference)

    # Convert data to double vectors for numerical comparison
    observed_vec = observed.ravel()
    reference_vec = reference.ravel()

    # DIV: 941ec73264dcaa56b80ca2

    # Identify a condition that prevents the comparison
    if observed.shape != reference.shape:
        detail = f'{label} -- size mismatch, observed {observed.shape} vs reference {reference.shape}'
    elif not np.all(np.isfinite(observed_vec)):
        detail = f'{label} -- observed value contains NaN or Inf'
    elif not np.all(np.isfinite(reference_vec)):
        detail = f'{label} -- reference value contains NaN or Inf'
    else:
        detail = ''

    # Compare against the tolerance where the comparison is possible
    if detail == '':
        error_norm = _norm2(observed_vec - reference_vec)
        ref_norm = max(1.0, _norm2(reference_vec))
        limit = abs_tol + rel_tol * ref_norm

        # Identify a non-finite comparison or an error above the tolerance
        if not (np.isfinite(error_norm) and np.isfinite(limit)):
            detail = f'{label} -- comparison produced a non-finite scalar'
        elif error_norm > limit:
            detail = f'{label}, error={error_norm:.3e}, limit={limit:.3e} -- {why}'

    # Record the outcome of the check
    if detail != '':
        record_failure(f'FAIL: {detail}')


def _norm2(vector: np.ndarray) -> float:
    """Euclidean norm of a vector by the scaled BLAS nrm2, which does not overflow.

    ``np.linalg.norm`` forms ``sqrt(dot(x, x))`` and therefore overflows to
    ``inf`` for any element above ~1.3e154, which would turn a legitimate
    comparison of large values into a spurious non-finite failure.
    """

    # DIV: bb799eacb70c3f37e92f2d

    # BLAS nrm2 has no answer for an empty vector
    if vector.size == 0:
        return 0.0

    # check_finite is off so that inf and nan propagate to the caller's
    # own non-finite gate rather than raising a different exception there
    return float(sla.norm(vector, 2, check_finite=False))


def _densify(value: NumericInput) -> np.ndarray:
    """Bring any accepted input to a dense complex array."""

    # Sparse matrices have no elementwise subtraction that stays cheap here
    if sps.issparse(value):
        value = value.toarray()

    # Scalars become 0-d arrays, which compare shape-equal to each other
    return np.asarray(value, dtype=complex)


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


def _is_nonnegative_real_scalar(value: Any) -> bool:
    """True for a real numeric scalar that is not negative, as a tolerance must be."""

    # A logical is not numeric, and bool subclasses int
    if isinstance(value, (bool, np.bool_)):
        return False

    # A complex or non-numeric tolerance is rejected
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False

    # Written as a negated less-than so that NaN passes
    return not value < 0


def _is_nonempty_string(value: Any) -> bool:
    """True for a non-empty string, as a label or an explanation must be."""

    return isinstance(value, str) and value != ''


def _grumble(
    label: Any,
    observed: Any,
    reference: Any,
    abs_tol: Any,
    rel_tol: Any,
    why: Any,
) -> None:
    """Consistency enforcement for test_close function inputs."""

    # The label is quoted verbatim into every message this check emits
    if not _is_nonempty_string(label):
        raise ValueError('label must be a non-empty character string.')

    # Both sides of the comparison must carry data a norm can be taken of
    if not _is_logical_or_numeric(observed):
        raise ValueError('observed must be logical or numeric.')
    if not _is_logical_or_numeric(reference):
        raise ValueError('reference must be logical or numeric.')

    # Both tolerances enter the limit as real non-negative numbers
    if not _is_nonnegative_real_scalar(abs_tol):
        raise ValueError('abs_tol must be a non-negative real scalar.')
    if not _is_nonnegative_real_scalar(rel_tol):
        raise ValueError('rel_tol must be a non-negative real scalar.')

    # The explanation is what a reader of a failure has instead of the source
    if not _is_nonempty_string(why):
        raise ValueError('why must be a non-empty character string.')


# pytest collects any module-level name matching `test_*`, and the physics tests
# import this helper into module scope. The conftest in this directory stops the
# FILE being collected; this stops the imported NAME being collected in each consumer
test_close.__test__ = False
