"""Tests for kernel/utilities/frob_chop.py.

Target: src/spintropy/kernel/utilities/frob_chop.py

Two parts of `frob_chop.m` are pinned here.

**The round-off cleanup is relative, and runs on validated raw input.** The
cleanup zeroes what lies below the numerical rank threshold, the validation
runs ahead of it so that `grumble` sees the raw argument, and the imaginary
and negative bands are relative to `max(abs(s))`. Demanding `isrealobj(s)`
and `all(s >= 0)` outright would refuse a singular-value vector carrying
ordinary SVD round-off.

**The numerical rank threshold has a floor, and the empty literal is
accepted.** `s=max(s,0)` floors the values, and the shape clause is
`(~isvector(s))&&(~isempty(s))`, so that `frob_chop([], tol)` returns 0
instead of erroring.

The floor is the interesting half, because it changes an answer rather than a
verdict: a singular value the producing SVD did not resolve is set to zero
before the cumulative sum, so it cannot be the value that carries the
discarded tail over the tolerance. `test_the_rank_threshold_floor_changes_the_
answer` computes both sides of that.

Nothing here has been compared against MATLAB; the reference values are
computed from the `.m`'s own arithmetic, transcribed into the test.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.kernel.utilities.frob_chop import frob_chop

# A spectrum whose tail is well clear of the numerical rank threshold
S = np.array([5.0, 4.0, 0.3, 0.1])


# --------------------------------------------------------------------------
# The cutting point
# --------------------------------------------------------------------------


def test_the_cutting_point_keeps_the_smallest_rank_whose_tail_fits():
    """`x=cumsum(s(end:-1:1).^2); k=find(x>=tol^2,1); r=numel(s)-k+1`."""

    # Discarding 0.1 costs 0.1 in the Frobenius norm; discarding 0.3 too costs
    # sqrt(0.09 + 0.01) = 0.3162, which is under 0.5, so two values survive
    assert frob_chop(S, 0.5) == 2
    assert frob_chop(S, 0.3) == 3
    assert frob_chop(S, 0.0) == 4


def test_a_tolerance_above_the_whole_norm_keeps_nothing():
    """`isempty(k)` is the zero case, and it returns 0 rather than erroring."""

    assert frob_chop(S, 1e3) == 0


# --------------------------------------------------------------------------
# The round-off cleanup
# --------------------------------------------------------------------------


def test_the_rank_threshold_floor_changes_the_answer():
    """`s(abs(s)<numel(s)*eps*max(abs(s)))=0` is not cosmetic.

    Both sides are computed here rather than asserted. With the floor, the
    unresolved 1e-17 becomes exactly zero, so the smallest surviving tail is
    zero and the tolerance is cleared one value earlier.
    """

    s = np.array([1.0, 1e-17])
    tol = 1e-17

    # What the .m computes, transcribed: floor, then cumulative sum
    floored = np.where(np.abs(s) < s.size * np.finfo(float).eps * np.max(np.abs(s)), 0.0, s)
    assert floored[1] == 0.0
    with_floor = s.size - int(np.argmax(np.cumsum(floored[::-1] ** 2) >= tol**2))

    # The same arithmetic without the floor
    without_floor = s.size - int(np.argmax(np.cumsum(s[::-1] ** 2) >= tol**2))

    assert with_floor == 1
    assert without_floor == 2
    assert frob_chop(s, tol) == with_floor


def test_a_negative_singular_value_inside_the_band_is_clamped_not_refused():
    """`s=max(s,0)` after a relative band, not a refusal by `any(s<0)`."""

    # -1e-12 is inside 1e-10*max(abs(s)) = 5e-10, so it is round-off, not data
    assert frob_chop(np.array([5.0, 4.0, -1e-12]), 0.5) == 2


def test_a_genuinely_negative_singular_value_is_still_refused():
    """The band is relative, so a value outside it is still an error."""

    with pytest.raises(ValueError, match='non-negative real numbers'):
        frob_chop(np.array([5.0, 4.0, -1.0]), 0.5)


def test_a_complex_vector_within_the_imaginary_band_is_accepted():
    """`any(abs(imag(s(:)))>1e-10*max(abs(s(:))))`, then `s=real(s(:))`."""

    assert frob_chop(np.array([5.0 + 1e-14j, 4.0, 0.3, 0.1]), 0.5) == 2


def test_a_complex_vector_outside_the_imaginary_band_is_refused():
    with pytest.raises(ValueError, match='non-negative real numbers'):
        frob_chop(np.array([5.0 + 1.0j, 4.0]), 0.5)


# --------------------------------------------------------------------------
# grumble
# --------------------------------------------------------------------------


def test_the_empty_literal_is_accepted_and_returns_zero():
    """The grumble's `(~isvector(s))&&(~isempty(s))`; `isvector([])` is false."""

    assert frob_chop(np.array([]), 0.5) == 0


def test_a_matrix_is_refused():
    with pytest.raises(ValueError, match='non-negative real numbers'):
        frob_chop(np.array([[1.0, 2.0], [3.0, 4.0]]), 0.5)


def test_a_non_finite_singular_value_is_refused():
    """The grumble's `any(~isfinite(s(:)))`."""

    with pytest.raises(ValueError, match='non-negative real numbers'):
        frob_chop(np.array([5.0, np.nan]), 0.5)

    with pytest.raises(ValueError, match='non-negative real numbers'):
        frob_chop(np.array([5.0, np.inf]), 0.5)


def test_a_negative_tolerance_is_refused():
    """`truncate.py` relies on this: a negative eps must not silently truncate."""

    with pytest.raises(ValueError, match='non-negative real scalar'):
        frob_chop(S, -1.0)


def test_a_non_scalar_tolerance_is_refused():
    with pytest.raises(ValueError, match='non-negative real scalar'):
        frob_chop(S, np.array([0.1, 0.2]))
