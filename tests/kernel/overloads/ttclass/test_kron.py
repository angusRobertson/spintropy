"""Tests for kernel/overloads/ttclass/kron.py, pinning the non-negative
propagated tolerance.

The tolerance is `c.tolerance=abs(a.coeff)*b.tolerance+abs(b.coeff)*a.tolerance;`,
not the signed `a.coeff*b.tolerance+b.coeff*a.tolerance`. The invariant being
defended is the `any(tolerance<0)` refusal of `@ttclass/ttclass.m`'s grumble,
mirrored at `ttclass.py`'s `_grumble`: a truncation tolerance is a non-negative real, and
`truncate.py` divides by it to pick singular values.

Two consequences, both measured here rather than argued:

**Sign.** With the signed expression, a negative coefficient on either operand
flips the propagated tolerance negative. That expression is evaluated alongside
the `abs()` one so the assertion is a genuine mutation pin, not a restatement.

**Dtype.** `TtClass.coeff` can be complex-dtype, as a complex multiplier or `rand`
leaves it, and a complex coefficient times a real tolerance is complex. `abs()`
of a coefficient is a float, so the same token closes the dtype leak.
`mtimes.py` declares its own `new_tolerance` array `dtype=float`, so a complex
value arriving there is a silent ComplexWarning truncation rather than an
error -- measured, not assumed.

The guarded zero branch above that line (`if a.coeff==0 || b.coeff==0`) is
pinned so a later edit cannot fold the two.

`kron` shrinks both operands before it reads their coefficients, so the expected
value is built from `shrink(a)` and `shrink(b)` rather than from the constructor
arguments -- otherwise the test would be asserting against numbers the function
never sees.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.kron import kron
from spintropy.kernel.overloads.ttclass.shrink import shrink

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[0.0, 1.0], [1.0, 0.0]])


def _train(coeff, tolerance):
    """A two-core train with the given coefficient and tolerance."""
    return TtClass(coeff, [[A], [B]], tolerance)


@pytest.mark.parametrize(
    ('a_coeff', 'a_tol', 'b_coeff', 'b_tol'),
    [
        (-2.0, 0.0, 3.0, 0.5),
        (3.0, 0.5, -2.0, 0.0),
        (-2.0, 0.0, -3.0, 0.0),
        (2.0, 0.0, 3.0, 0.25),
    ],
)
def test_the_propagated_tolerance_uses_the_coefficient_magnitudes(a_coeff, a_tol, b_coeff, b_tol):
    """`c.tolerance=abs(a.coeff)*b.tolerance+abs(b.coeff)*a.tolerance`."""
    a, b = _train(a_coeff, a_tol), _train(b_coeff, b_tol)
    a_s, b_s = shrink(a), shrink(b)
    expected = abs(a_s.coeff[0]) * b_s.tolerance[0] + abs(b_s.coeff[0]) * a_s.tolerance[0]
    assert kron(a, b).tolerance[0] == pytest.approx(float(np.real(expected)))


def test_a_negative_coefficient_no_longer_flips_the_sign():
    """The mutation pin: the signed expression returns the negative of this."""
    a, b = _train(-2.0, 0.0), _train(3.0, 0.5)
    a_s, b_s = shrink(a), shrink(b)
    pre_change = a_s.coeff[0] * b_s.tolerance[0] + b_s.coeff[0] * a_s.tolerance[0]
    assert np.real(pre_change) < 0
    assert kron(a, b).tolerance[0] > 0
    assert kron(a, b).tolerance[0] == pytest.approx(-float(np.real(pre_change)))


def test_the_propagated_tolerance_is_real_for_a_complex_coefficient():
    """`abs()` of a complex coefficient is a float, so the tolerance stays real."""
    a, b = _train(1j, 0.0), _train(2.0, 0.5)
    out = kron(a, b)
    assert not np.iscomplexobj(out.tolerance)
    assert out.tolerance[0] > 0


def test_a_zero_coefficient_still_takes_the_guarded_branch():
    """`if a.coeff==0 || b.coeff==0, c.tolerance=0;` keeps a zero coefficient's tolerance at 0."""
    assert kron(_train(0.0, 0.0), _train(3.0, 0.5)).tolerance[0] == 0
    assert kron(_train(3.0, 0.5), _train(0.0, 0.0)).tolerance[0] == 0


def test_the_tolerance_never_violates_the_class_invariant():
    """`ttclass.py`'s `_grumble` refuses `np.any(tolerance < 0)`; kron must not mint one."""
    for coeff in (-3.0, 3.0, -1j, 2 - 1j):
        assert np.all(kron(_train(coeff, 0.0), _train(2.0, 0.5)).tolerance >= 0)
        assert np.all(kron(_train(2.0, 0.5), _train(coeff, 0.0)).tolerance >= 0)


def test_a_negative_coefficient_now_carries_a_tolerance_into_kron():
    """A negative coefficient beside a non-zero tolerance reaches the propagated tolerance.

    `kron` shrinks both operands first and `shrink` calls `truncate`, which
    divides the tolerance by `abs(coeff)`; a division by the signed coefficient
    would give a negative `eps` that `frob_chop` refuses before either `abs()`
    in the tolerance line is reached. The propagated tolerance is the
    `abs(b.coeff)*a.tolerance` term.
    """
    a_s, b_s = shrink(_train(-2.0, 0.5)), shrink(_train(3.0, 0.0))
    out = kron(_train(-2.0, 0.5), _train(3.0, 0.0))
    assert out.tolerance[0] == pytest.approx(abs(b_s.coeff[0]) * a_s.tolerance[0])
    assert out.tolerance[0] > 0


def test_the_coefficient_itself_keeps_its_sign():
    """Only the tolerance takes `abs()`; `c.coeff=b.coeff*a.coeff` keeps the sign."""
    out = kron(_train(-2.0, 0.0), _train(3.0, 0.0))
    a_s, b_s = shrink(_train(-2.0, 0.0)), shrink(_train(3.0, 0.0))
    assert out.coeff[0] == pytest.approx(b_s.coeff[0] * a_s.coeff[0])
