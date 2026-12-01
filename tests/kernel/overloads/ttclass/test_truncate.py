"""Tests for kernel/overloads/ttclass/truncate.py.

Target: src/spintropy/kernel/overloads/ttclass/truncate.py

`truncate` hands `frob_chop` the relative accuracy

    eps=tt.tolerance(1,1)/abs(tt.coeff(1,1));

The tolerance is an absolute Frobenius budget and the coefficient carries the
scale of the train, so the budget relative to a unit-norm train is
`tolerance/|coeff|`. Divided by the signed coefficient instead,
`eps=tt.tolerance(1,1)/tt.coeff(1,1)`, the PHASE of the coefficient enters that
budget: a negative real coefficient makes `eps` negative and `frob_chop`
refuses it, and a complex one makes `eps` complex, which
`float(eps * norm(S))` reduces to its real part behind a `ComplexWarning`, so
the budget becomes `tolerance * cos(arg c) / |c|` -- zero at `+-1j`.

**The fixture puts the rank decision at a known threshold.** `_packed(w)` is
`kron(E11,E11) + w*kron(E22,E22)` packed into one rank-2 train with tolerance
`1e-3`. The two terms are orthogonal, so after `ttort(+1)` the last core's
singular values are `[1, w]/sqrt(1+w^2)` exactly, and `truncate` drops `w`
iff `w < 1e-3/sqrt(d) = 1e-3/sqrt(2) = 7.071e-4`, whatever the coefficient
`c` of `c * _packed(w)` is. The two tests bracket that threshold at `6.9e-4`
(dropped) and `7.25e-4` (kept), about 2.5% either side, so a wrong modulus --
`|Re c| + |Im c|`, `max(|Re c|, |Im c|)`, `|c|**2`, `max(|c|, 1)`, or no
division at all -- moves the threshold across one bracket for some `c` below.
The coefficients include magnitudes below 1 because the clamp `max(|c|, 1)`
differs from `|c|` only there: at `c = -0.2` it cuts the budget from about
`1e-3` to `2e-4`.

`pack` makes every `PHASES` coefficient complex-dtyped, because `pack` stores
`1+0j` where `pack.m` stores a real `1`. So the real-dtyped case
is tested separately, with the real `1` put back: an `abs()` applied only to a
complex coefficient would pass the whole `PHASES` sweep.

`abs()` applies to the coefficient only, so the sign of the TOLERANCE still
reaches `frob_chop`. A negative tolerance cannot come out of the constructor
or `mtimes`, but one written by hand onto `-1 * t` must be refused:
`truncate.m` computes a negative `eps=-0.5/abs(-1)`, and `frob_chop.m`'s
grumble refuses the negative `eps*norm(S)` it is handed (`tol<0`). That pins
the line against `abs(tolerance/coeff)`, which would launder the sign and
accept it. The signed division accepts it too, because `-0.5/-1` is
positive.

The expected ranks and the refusal were written from the derivation above. A
pinned MATLAB R2026a probe of the same fixture gave the same ranks for all
eleven `PHASES` coefficients at both `w`, and the same refusal. The physics
oracle `src/spintropy/tests/kernel/test_tt_phase.py` is the MATLAB comparison.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.full import full
from spintropy.kernel.overloads.ttclass.pack import pack
from spintropy.kernel.overloads.ttclass.ranks import ranks
from spintropy.kernel.overloads.ttclass.shrink import shrink
from spintropy.kernel.overloads.ttclass.truncate import truncate
from spintropy.kernel.overloads.ttclass.ttort import ttort

E11 = np.array([[1.0, 0.0], [0.0, 0.0]])
E22 = np.array([[0.0, 0.0], [0.0, 1.0]])

# Coefficients of every phase class (positive, negative, imaginary, general complex) at |c| = 1, |c| > 1 and |c| < 1
PHASES = [1.0, -1.0, 1j, -1j, (2 + 3j) / np.sqrt(13), 2 + 3j, -7.0, 7j, -0.2, 0.5j, 0.2 * np.exp(0.37j)]

# The singular value that must be dropped, and the one that must be kept
BELOW = 6.9e-4
ABOVE = 7.25e-4


def _packed(w):
    """kron(E11,E11) + w*kron(E22,E22): orthogonal terms, bond singular values [1, w] up to a norm."""

    return pack(TtClass([1.0, w], [[E11, E22], [E11, E22]], [5e-4, 5e-4]))


def _real_packed(w):
    """`_packed(w)` with the real coefficient `1` that `pack.m` stores; `pack` here stores `1+0j`."""

    q = _packed(w)
    q.coeff = q.coeff.real
    return q


def _truncated(c, w):
    """The scaled train, and truncate() of it after the left-to-right orthogonalisation it requires."""

    q = c * _packed(w)
    return q, truncate(ttort(q, +1)[0])


def test_the_fixture_sits_where_the_derivation_says():
    """Packed tolerance 1e-3, one packed train, and a bond of rank 2 before truncation."""

    q = _packed(BELOW)
    assert q.ntrains == 1
    assert q.tolerance[0] == pytest.approx(1e-3)
    assert ranks(q)[:, 0].tolist() == [1, 2, 1]
    assert BELOW < 1e-3 / np.sqrt(2) < ABOVE


@pytest.mark.parametrize('c', PHASES)
def test_the_budget_does_not_depend_on_the_coefficient_phase(c):
    """`eps=tt.tolerance(1,1)/abs(tt.coeff(1,1))`: w below 1e-3/sqrt(2) is dropped for every c."""

    q, out = _truncated(c, BELOW)
    assert ranks(out)[:, 0].tolist() == [1, 1, 1]
    assert np.linalg.norm(full(out) - c * full(_packed(BELOW)), 'fro') <= q.tolerance[0]


@pytest.mark.parametrize('c', PHASES)
def test_a_singular_value_above_the_budget_is_kept(c):
    """w above 1e-3/sqrt(2) survives for every c, and the value is then exact."""

    _, out = _truncated(c, ABOVE)
    assert ranks(out)[:, 0].tolist() == [1, 2, 1]
    assert np.allclose(full(out), c * full(_packed(ABOVE)), rtol=0, atol=1e-12 * abs(c))


@pytest.mark.parametrize('c', [-1.0, 1j, 2 + 3j])
def test_a_complex_dtyped_coefficient_raises_no_complex_warning(c):
    """`abs()` makes eps real, so the frob_chop argument discards no imaginary part."""

    q = c * _packed(BELOW)
    q.coeff = q.coeff.astype(complex)
    assert np.iscomplexobj(q.coeff)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        truncate(ttort(q, +1)[0])


@pytest.mark.parametrize('c', [-1.0, -1j, -7.0])
def test_shrink_honours_the_budget_for_a_negative_or_imaginary_coefficient(c):
    """The public route: shrink packs, orthogonalises and truncates, and must not refuse the phase."""

    out = shrink(c * _packed(BELOW))
    assert ranks(out)[:, 0].tolist() == [1, 1, 1]
    assert np.linalg.norm(full(out) - c * full(_packed(BELOW)), 'fro') <= abs(c) * 1e-3


@pytest.mark.parametrize('c', [-1.0, -7.0, -0.2])
def test_a_real_dtyped_negative_coefficient_takes_its_modulus_too(c):
    """`abs()` applies whatever the dtype: a real negative coefficient, as `pack.m` leaves it, keeps the budget."""

    q = c * _real_packed(BELOW)
    assert np.isrealobj(q.coeff) and q.coeff[0] < 0
    out = truncate(ttort(q, +1)[0])
    assert ranks(out)[:, 0].tolist() == [1, 1, 1]
    assert np.linalg.norm(full(out) - c * full(_packed(BELOW)), 'fro') <= q.tolerance[0]


def test_the_coefficient_keeps_its_phase():
    """Only the budget takes the magnitude; the output coefficient is still signed."""

    _, out = _truncated(-7.0, ABOVE)
    assert np.real(out.coeff[0]) < 0
    assert np.allclose(full(out), -7.0 * full(_packed(ABOVE)), rtol=0, atol=1e-11)


def test_a_hand_written_negative_tolerance_is_refused():
    """`abs()` takes the coefficient only: tolerance/|coeff| keeps the tolerance's sign, and frob_chop refuses it."""

    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[0.0, 1.0], [1.0, 0.0]])
    t = -1 * TtClass(1.0, [[A], [B]], 0.5)
    t.tolerance = np.array([-0.5])
    with pytest.raises(ValueError, match=r'tol must be a non-negative real scalar\.'):
        shrink(t)
    with pytest.raises(ValueError, match=r'tol must be a non-negative real scalar\.'):
        truncate(t)


def test_more_than_one_train_is_refused():
    """`grumble`: 'Please sum all tensor trains before calling truncate'."""

    with pytest.raises(ValueError, match='Please sum all tensor trains before calling truncate'):
        truncate(TtClass([1.0, 1.0], [[E11, E22], [E11, E22]], [0.0, 0.0]))
