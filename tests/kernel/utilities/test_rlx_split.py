"""Tests for the block selection of kernel/utilities/rlx_split.py.

The three returned blocks are

    R1=0*R; R1(long_sso_mask,long_sso_mask)=R(long_sso_mask,long_sso_mask);
    R2=0*R; R2(tran_sso_mask,tran_sso_mask)=R(tran_sso_mask,tran_sso_mask);
    Rm=R-R1-R2;

so `R1+R2+Rm == R` exactly. A form that keeps the cross blocks
(`R1=R; R1(~long,~long)=0;`) and builds `Rm` from a third `mso_mask` does not
reconstruct `R`.

The upstream oracle `tests/kernel/test_dynamic_rlx_split_suite.m` is BLIND to
the difference: it builds its reference with the cross-block formula on a
diagonal `R` whose non-category elements are pre-zeroed, and the two formulas
agree exactly on such an input. Its mirror,
`src/spintropy/tests/kernel/test_dynamic_rlx_split_suite.py`, follows the `.m`
as it stands. This file is what discriminates the two forms, so it uses a
fixture the oracle deliberately does not: an `R` with off-diagonal structure,
and a unit state whose diagonal element is non-zero.

NOT covered here: the sparse basis `basis()` actually stores. Every fixture below
is hand-written and dense. That coverage is the upstream oracle
`src/spintropy/tests/kernel/test_dynamic_rlx_split_suite.py`, which builds its
system through `create()` and `basis()` and so passes the basis sparse.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import lin2lm, rlx_split

# Six sphten-liouv basis rows for two spin-1/2 particles, in linear-index form.
# Row 0 is the unit state (all zeros), so it is neither single- nor multi-spin;
# row 5 is a two-spin order. lin2lm() reads them as:
#
#   row  basis   (L,M) spin 1   (L,M) spin 2   category
#    0   [0,0]   (0, 0)         (0, 0)         unit state -- neither sso nor mso
#    1   [1,0]   (1,+1)         (0, 0)         single-spin transverse
#    2   [2,0]   (1, 0)         (0, 0)         single-spin longitudinal
#    3   [0,1]   (0, 0)         (0,+1)         single-spin transverse
#    4   [3,0]   (1,-1)         (0, 0)         single-spin transverse
#    5   [1,1]   (1,+1)         (1,+1)         multi-spin
BASIS = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [3, 0], [1, 1]], dtype=int)

UNIT, TRAN_A, LONG, TRAN_B, TRAN_C, MSO = range(6)


def spin_system():
    """The smallest object rlx_split() reads: a formalism and a dense basis."""

    return {'bas': {'formalism': 'sphten-liouv', 'basis': BASIS}}


def superoperator():
    """A diagonal R with one off-diagonal pair straddling the unit state."""

    R = np.diag(np.arange(1.0, len(BASIS) + 1))
    R[UNIT, TRAN_A] = 10.0
    R[TRAN_A, UNIT] = 20.0
    return R


def test_the_basis_categories_are_what_the_docstring_claims():
    """A guard on the fixture itself: lin2lm() must read the rows as tabulated."""

    L, M = lin2lm(BASIS)
    sso = np.sum(BASIS.astype(bool), axis=1) == 1
    long_sso = np.any((L > 0) & (M == 0), axis=1) & sso
    tran_sso = np.any((L > 0) & (M != 0), axis=1) & sso

    assert list(long_sso) == [False, False, True, False, False, False]
    assert list(tran_sso) == [False, True, False, True, True, False]
    assert not sso[UNIT] and not sso[MSO]


def test_r1_is_the_pure_longitudinal_block():
    """Only long x long survives; cross blocks do not."""

    R1, _, _ = rlx_split(spin_system(), superoperator())

    expected = np.zeros((6, 6))
    expected[LONG, LONG] = 3.0
    assert np.array_equal(R1, expected)


def test_r2_is_the_pure_transverse_block_and_excludes_the_cross_terms():
    """THE discriminating assertion.

    Under the cross-block formula `R2=R; R2(~tran,~tran)=0`, the element at
    (unit, transverse) survives: only the ~tran x ~tran submatrix is zeroed, and
    that pair straddles it. `R2=0*R` with the tran x tran block copied in keeps
    nothing outside tran x tran.
    """

    _, R2, _ = rlx_split(spin_system(), superoperator())

    expected = np.zeros((6, 6))
    expected[TRAN_A, TRAN_A] = 2.0
    expected[TRAN_B, TRAN_B] = 4.0
    expected[TRAN_C, TRAN_C] = 5.0
    assert np.array_equal(R2, expected)
    assert R2[UNIT, TRAN_A] == 0.0


def test_rm_is_the_true_remainder_and_keeps_the_unit_state():
    """Rm=R-R1-R2, with no mso_mask.

    A formula that zeroed the ~mso x ~mso submatrix would destroy the unit
    state's own diagonal element and both cross terms: the whole 5x5 top-left
    block would go, leaving Rm = diag(0,0,0,0,0,6).
    """

    _, _, Rm = rlx_split(spin_system(), superoperator())

    expected = np.zeros((6, 6))
    expected[UNIT, UNIT] = 1.0
    expected[UNIT, TRAN_A] = 10.0
    expected[TRAN_A, UNIT] = 20.0
    expected[MSO, MSO] = 6.0
    assert np.array_equal(Rm, expected)


def test_the_three_blocks_reconstruct_the_input_exactly():
    """R1+R2+Rm == R exactly."""

    R = superoperator()
    R1, R2, Rm = rlx_split(spin_system(), R)

    assert np.array_equal(R1 + R2 + Rm, R)


def test_the_input_is_not_modified_in_place():
    """0*R and R-R1-R2 both allocate; nothing writes through to the caller's R."""

    R = superoperator()
    before = R.copy()
    rlx_split(spin_system(), R)

    assert np.array_equal(R, before)


def test_a_non_sphten_liouv_formalism_is_refused():
    """The grumble's formalism check, with the `.m`'s message."""

    ss = spin_system()
    ss['bas']['formalism'] = 'zeeman-liouv'

    with pytest.raises(ValueError, match=r'^this function is only available in sphten-liouv formalism\.$'):
        rlx_split(ss, superoperator())
