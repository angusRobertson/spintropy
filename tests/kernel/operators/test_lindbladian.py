"""Tests for kernel/operators/lindbladian.py.

Target: src/spintropy/kernel/operators/lindbladian.py

The rate clause of `lindbladian.m`'s grumble is `(~isreal(rlx_rate))||
(~isfinite(rlx_rate))||(rlx_rate<0)`, with the message `rlx_rate must be a
finite non-negative real number.`. Without it, a negative rate would silently
negate the header's own promise, `<rho|R|rho>/norm(rho,2)^2 = -rlx_rate`, and a
nan or inf rate would make every entry of `R` non-finite. Each of those three is
pinned below.

The silly-input test is scale-free. Run on the caller's unnormalised `rho` as
`abs(rho'*R*rho)<1e-10`, it would scale as `norm(rho)^2` and refuse a valid
Lindbladian for a state supplied at a small natural scale. The `.m` normalises
first and compares against the part of `R` that acts on `rho`:

    rho=rho/norm(rho,2);
    if abs(rho'*R*rho)<=1e-10*norm(R*rho,2)

and its grumble refuses a zero state with `rho must not be a zero vector.`. The
threshold tests below each kill one wrong predicate:

    rho = 1e-6*[1,1]       absolute test on the raw rho raises, this one passes
    rho = 1e-12*[1,1]      relative test on the UNnormalised rho raises, this one passes
    A_left=[[1e-3,2e7],[0,0]]  absolute test passes, this one raises
    A_left=[[1e-3,1e5],[0,0]]  test against norm(R) raises, this one passes

`test_an_operator_that_does_not_relax_the_state_is_refused` kills a `<=`
weakened to `<`: its zero operators give `0 <= 0`, which is true, and `0 < 0`,
which is not.

The last two rows also run at a second scale of `rho`, 1e-6 for the refusal and
1e6 for the acceptance. Both sides of the comparison are taken on the normalised
state; a `norm(R*rho)` taken on the caller's raw state would move the outcome
both ways.

Normalising removes the scale only if the norm itself survives it. MATLAB's
`norm(rho,2)` does: MATLAB R2026a calibrated upstream's probe to rate 3.5 at ten
scales from 1e-200 to 1e200. `np.linalg.norm` on a 1-D array is
`sqrt(dot(x, x))`. On `s*[1,1]` it returns 0 at s = 1e-162 and inf at
s = 1e154, so with it a non-zero state would be refused as a zero vector at
1e-200 and a relaxing one as not relaxing at 1e200. All three norms come from
`scipy.linalg.norm`, which calls the BLAS `nrm2` and returns `s*sqrt(2)` from
1e-320 to 1e308. Upstream's probe runs at 1e-200 and 1e200, dense and sparse;
the two threshold rows above run at both scales too; and an `R` with entries
near 5e159 tests the cutoff's norm. Putting `np.linalg.norm` back at any one of
the three sites fails at least one of these cases.

All four rows have a Hermitian `R`, where `norm(R*rho)` and `norm(R'*rho)` are
equal, so they cannot tell a cutoff taken on the adjoint from the right one. Two
rows with a non-Hermitian `R` pin the side, with `rho=[1,0]`:

    A_left=[[1e-3,1],[0,0]],   A_right=[[0,0],[0,1e10]]   norm(R*rho) 5e-4, norm(R'*rho) 1e10: accepted
    A_left=[[1e-3,2e7],[0,0]], A_right=[[0,0],[0,5e-4]]   norm(R*rho) 1e4, norm(R'*rho) 5e-7: refused

The accepting row also runs at `rho=1e-3*[1,0]`, where the absolute test on the
raw state refuses, so that case catches that predicate as well as the adjoint.

Only `test_a_complex_state_is_calibrated_as_lindbladian_m_calibrates_it`
compares with a MATLAB value: its `R` is R2025b's for one complex state.
MATLAB R2026a ran `lindbladian.m` on the threshold inputs, the zero state, the
non-Hermitian rows at both scales, the sparse relaxing pair and upstream's probe
at ten scales from 1e-200 to 1e200, in four probes. `lindbladian` gives the same
outcome on every one. MATLAB was not run on the large-`R` case.
"""

from __future__ import annotations

import tracemalloc
from typing import Any

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy.kernel.operators.lindbladian import lindbladian

# raising and lowering operators for one spin 1/2
LOWER = np.array([[0.0, 1.0], [0.0, 0.0]])


def _relaxing_pair():
    """Left and right product superoperators of a relaxing interaction.

    `A_left = kron(1, L-)` and `A_right = kron(L+, 1)` are the two sides of the
    same interaction in the column-stacking Liouville convention, and the state
    they relax is the excited-state population.
    """

    A_left = np.asarray(sps.kron(sps.eye(2), LOWER).todense())
    A_right = np.asarray(sps.kron(LOWER.T, sps.eye(2)).todense())
    rho = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
    return A_left, A_right, rho


# --------------------------------------------------------------------------
# The Lindbladian and its calibration
# --------------------------------------------------------------------------


@pytest.mark.parametrize('rate', [0.5, 3.0, 1e4])
def test_the_calibration_delivers_the_requested_rate(rate):
    """The header's contract: <rho|R|rho>/norm(rho,2)^2 = -rlx_rate."""

    A_left, A_right, rho = _relaxing_pair()
    R = lindbladian(A_left, A_right, rho, rate)
    measured = np.real(rho.conj() @ R @ rho / (rho @ rho))
    assert measured == pytest.approx(-rate, rel=1e-12)


def test_the_superoperator_is_the_lindblad_form_up_to_the_calibration_scale():
    """The Lindblad form; the calibration is one scalar, so the two are parallel."""

    A_left, A_right, rho = _relaxing_pair()
    R = lindbladian(A_left, A_right, rho, 3.0)
    raw = A_left @ A_right.conj().T - (A_left.conj().T @ A_left + A_right @ A_right.conj().T) / 2
    peak = np.unravel_index(np.argmax(np.abs(raw)), raw.shape)
    scale = R[peak] / raw[peak]
    assert np.allclose(R, scale * raw)


def test_a_zero_rate_is_accepted_and_gives_a_zero_superoperator():
    """The grumble rejects rlx_rate<0, so zero is inside the contract."""

    A_left, A_right, rho = _relaxing_pair()
    R = lindbladian(A_left, A_right, rho, 0.0)
    assert np.max(np.abs(R)) == 0.0


def test_sparse_inputs_take_the_same_path():
    """`lindbladian` branches on issparse for the two quadratic forms.

    The calibration rescales the Lindbladian, not its dense copy, so a sparse
    R comes back sparse, as it does from MATLAB.
    """

    A_left, A_right, rho = _relaxing_pair()
    R = lindbladian(sps.csc_matrix(A_left), sps.csc_matrix(A_right), sps.csc_matrix(rho).T, 3.0)
    assert sps.issparse(R)
    measured = np.real(rho.conj() @ R.toarray() @ rho / (rho @ rho))
    assert measured == pytest.approx(-3.0, rel=1e-12)


def test_an_operator_that_does_not_relax_the_state_is_refused():
    """The silly-input test: zero operators do not relax the state."""

    A_left, A_right, rho = _relaxing_pair()
    idle = np.zeros_like(A_left)
    with pytest.raises(ValueError, match=r'^the operator supplied does not appear to relax the given state\.$'):
        lindbladian(idle, idle, rho, 3.0)


# --------------------------------------------------------------------------
# The grumble's numeric and rate clauses
# --------------------------------------------------------------------------


def test_a_negative_rate_is_refused_rather_than_flipping_the_sign():
    """Accepted, a rate of -3.0 would give a calibrated rate of +3.0."""

    A_left, A_right, rho = _relaxing_pair()
    with pytest.raises(ValueError, match=r'^rlx_rate must be a finite non-negative real number\.$'):
        lindbladian(A_left, A_right, rho, -3.0)


@pytest.mark.parametrize('rate', [float('nan'), float('inf'), float('-inf')])
def test_a_non_finite_rate_is_refused_rather_than_poisoning_the_superoperator(rate):
    """Without the clause, nan and inf would both reach `R = -rlx_rate * R / calib_val`."""

    A_left, A_right, rho = _relaxing_pair()
    with pytest.raises(ValueError, match=r'^rlx_rate must be a finite non-negative real number\.$'):
        lindbladian(A_left, A_right, rho, rate)


@pytest.mark.parametrize('rate', [complex(3.0, 0.0), complex(3.0, 1.0)])
def test_a_complex_rate_is_refused_by_the_rate_clause_not_the_numeric_one(rate):
    """MATLAB's isreal is a property of the STORED value, so complex(3,0) is
    numeric and not real: it must reach the rate message, not the numeric one.
    """

    A_left, A_right, rho = _relaxing_pair()
    with pytest.raises(ValueError, match=r'^rlx_rate must be a finite non-negative real number\.$'):
        lindbladian(A_left, A_right, rho, rate)


def test_a_non_numeric_rate_is_refused_by_the_numeric_clause():
    """The numeric clause comes first, and keeps its own message."""

    A_left, A_right, rho = _relaxing_pair()
    with pytest.raises(ValueError, match=r'^all inputs must be numeric\.$'):
        lindbladian(A_left, A_right, rho, 'three')


def test_a_non_numeric_operator_is_refused():
    """The numeric clause, on the operand side."""

    A_left, A_right, rho = _relaxing_pair()
    with pytest.raises(ValueError, match=r'^all inputs must be numeric\.$'):
        lindbladian([[1.0, 0.0], [0.0, 1.0]], A_right, rho, 3.0)


# --------------------------------------------------------------------------
# Normalise, then a relative silly-input test
# --------------------------------------------------------------------------


@pytest.mark.parametrize('scale', [1e-6, 1e-12])
def test_a_tiny_state_is_normalised_before_the_check(scale):
    """Upstream's probe: A_left=diag([1 0]), A_right=diag([0 1]), rho=scale*[1;1], rate=3.5.

    1e-6 kills an absolute test on the raw state; 1e-12 also kills a
    relative test still evaluated on the raw state.
    """

    A_left = np.diag([1.0, 0.0])
    A_right = np.diag([0.0, 1.0])
    rho = scale * np.array([1.0, 1.0])
    R = lindbladian(A_left, A_right, rho, 3.5)
    measured = np.real(rho.conj() @ R @ rho / (rho @ rho))
    assert measured == pytest.approx(-3.5, rel=1e-12)


def _as_given(kind: str, A_left: Any, A_right: Any, rho: Any) -> tuple[Any, Any, Any]:
    """The three operands as dense arrays, or as csc matrices with rho a column."""
    if kind == 'dense':
        return A_left, A_right, rho
    return sps.csc_matrix(A_left), sps.csc_matrix(A_right), sps.csc_matrix(rho).T


def _rate_along(R, direction):
    """-<u|R|u> on the unit vector u, which cannot underflow or overflow as rho'*rho can."""
    u = direction / np.sqrt(direction @ direction)
    R = R.toarray() if sps.issparse(R) else R
    return -np.real(u.conj() @ R @ u)


@pytest.mark.parametrize('kind', ['dense', 'sparse'])
@pytest.mark.parametrize('scale', [1e-200, 1.0, 1e200])
def test_the_scale_of_rho_does_not_reach_the_outcome(scale, kind):
    """Upstream's probe at the scales where sqrt(dot(rho, rho)) underflows and overflows.

    MATLAB R2026a calibrated rate 3.5 at both. With np.linalg.norm in the zero
    clause, 1e-200 would be refused as 'rho must not be a zero vector.'; with it
    in the normalisation, 1e200 would be refused as not relaxing.
    """

    direction = np.array([1.0, 1.0])
    R = lindbladian(*_as_given(kind, np.diag([1.0, 0.0]), np.diag([0.0, 1.0]), scale * direction), 3.5)
    assert sps.issparse(R) == (kind == 'sparse')
    assert _rate_along(R, direction) == pytest.approx(3.5, rel=1e-12)


@pytest.mark.parametrize('kind', ['dense', 'sparse'])
def test_the_cutoff_norm_does_not_overflow_for_a_large_r(kind):
    """A_left=diag([1e80,0]), A_right=diag([0,1e80]) give R = -5e159*1, which relaxes every state.

    On the unit state R*rho has entries near -3.5e159, whose squares overflow,
    so np.linalg.norm would put the cutoff at inf and refuse. The BLAS norm is
    5e159, a cutoff of 5e149 against |<rho|R|rho>| = 5e159. MATLAB was not run
    on this row; by reading, R*rho is finite there too, so the .m calibrates.
    """

    direction = np.array([1.0, 1.0])
    R = lindbladian(*_as_given(kind, np.diag([1e80, 0.0]), np.diag([0.0, 1e80]), direction), 3.5)
    assert _rate_along(R, direction) == pytest.approx(3.5, rel=1e-12)


@pytest.mark.parametrize('scale', [1.0, 1e-6, 1e-200, 1e200])
def test_the_cutoff_is_relative_to_the_part_of_r_acting_on_rho(scale):
    """|<rho|R|rho>| = 5e-7 against norm(R*rho) = 1e4: refused, where an absolute 5e-7 >= 1e-10 would not be.

    Both sides are taken on the normalised state, with norms that neither
    underflow nor overflow, so the refusal does not depend on the scale of
    rho, at any of the four scales below. At 1e-6, norm(R*rho) on the
    caller's raw state would set the cutoff at 1e-12 and accept. At 1e-200 the
    unscaled np.linalg.norm would give the zero-vector message instead.
    """

    A_left = np.array([[1e-3, 2e7], [0.0, 0.0]])
    A_right = np.zeros((2, 2))
    rho = scale * np.array([1.0, 0.0])
    with pytest.raises(ValueError, match=r'^the operator supplied does not appear to relax the given state\.$'):
        lindbladian(A_left, A_right, rho, 3.0)


@pytest.mark.parametrize('scale', [1.0, 1e6, 1e-200, 1e200])
def test_the_cutoff_uses_r_times_rho_rather_than_the_norm_of_r(scale):
    """norm(R*rho) = 50 accepts; 1e-10*norm(R,2) = 0.5 would refuse.

    The second is a cutoff 'relative to the scale of R'. At 1e6, norm(R*rho)
    on the caller's raw state would set the cutoff at 5e-3 and refuse. The
    unscaled np.linalg.norm would refuse at 1e-200 as a zero vector and at
    1e200 as not relaxing.
    """

    A_left = np.array([[1e-3, 1e5], [0.0, 0.0]])
    A_right = np.zeros((2, 2))
    direction = np.array([1.0, 0.0])
    R = lindbladian(A_left, A_right, scale * direction, 3.0)
    assert _rate_along(R, direction) == pytest.approx(3.0, rel=1e-12)


@pytest.mark.parametrize('scale', [1.0, 1e-3])
def test_a_non_hermitian_r_is_accepted_on_r_times_rho_not_its_adjoint(scale):
    """norm(R*rho) = 5e-4 accepts; norm(R'*rho) = 1e10 would set the cutoff at 1 and refuse.

    Every row above has a Hermitian R, on which the two norms are equal. These
    jump operators make R non-Hermitian. At 1e-3 an absolute test on the
    caller's raw state, |<rho|R|rho>| = 5e-13, would also refuse.
    """

    A_left = np.array([[1e-3, 1.0], [0.0, 0.0]])
    A_right = np.array([[0.0, 0.0], [0.0, 1e10]])
    rho = scale * np.array([1.0, 0.0])
    R = lindbladian(A_left, A_right, rho, 3.0)
    measured = np.real(rho.conj() @ R @ rho / (rho @ rho))
    assert measured == pytest.approx(-3.0, rel=1e-12)


def test_a_non_hermitian_r_is_refused_on_r_times_rho_not_its_adjoint():
    """norm(R*rho) = 1e4 refuses; norm(R'*rho) = 5e-7 would set the cutoff at 5e-17 and accept."""

    A_left = np.array([[1e-3, 2e7], [0.0, 0.0]])
    A_right = np.array([[0.0, 0.0], [0.0, 5e-4]])
    rho = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match=r'^the operator supplied does not appear to relax the given state\.$'):
        lindbladian(A_left, A_right, rho, 3.0)


@pytest.mark.parametrize(
    'rho', [np.array([0.0, 2.0, 0.0, 0.0]), np.array([[0.0], [2.0], [0.0], [0.0]]), np.array([0, 3, 0, 0])]
)
def test_the_callers_state_is_not_rescaled(rho):
    """rho=rho/norm(rho,2) rebinds a local in MATLAB; ravel() is a view here.

    An in-place division would write through to the caller's float array, and
    on an int array, which both oracle callers pass, would raise instead.
    """

    A_left, A_right, _ = _relaxing_pair()
    before = rho.copy()
    lindbladian(A_left, A_right, rho, 3.0)
    assert rho.dtype == before.dtype
    assert np.array_equal(rho, before)


# --------------------------------------------------------------------------
# The grumble refuses a zero state
# --------------------------------------------------------------------------


@pytest.mark.parametrize('rho', [np.zeros(4), sps.csc_matrix((4, 1))], ids=['dense', 'sparse'])
def test_a_zero_state_is_refused_by_grumble(rho):
    """Without the clause the body divides by a zero norm and returns NaN."""

    A_left, A_right, _ = _relaxing_pair()
    with pytest.raises(ValueError, match=r'^rho must not be a zero vector\.$'):
        lindbladian(A_left, A_right, rho, 3.0)


def test_the_rate_clause_comes_before_the_zero_state_clause():
    """A zero state with a negative rate gets the rate message: the grumble tests the rate first."""

    A_left, A_right, _ = _relaxing_pair()
    with pytest.raises(ValueError, match=r'^rlx_rate must be a finite non-negative real number\.$'):
        lindbladian(A_left, A_right, np.zeros(4), -1.0)


@pytest.mark.parametrize('rate', [True, False, np.bool_(True)])
def test_a_boolean_rate_is_refused_by_the_numeric_clause(rate):
    """`isnumeric(true)` is false in MATLAB, so a boolean rate gets the numeric message."""

    A_left, A_right, rho = _relaxing_pair()
    with pytest.raises(ValueError, match=r'^all inputs must be numeric\.$'):
        lindbladian(A_left, A_right, rho, rate)


@pytest.mark.parametrize('rate', [1, 1.0, np.int64(1), np.float64(1.0)])
def test_an_ordinary_numeric_rate_is_still_accepted(rate):
    A_left, A_right, rho = _relaxing_pair()
    lindbladian(A_left, A_right, rho, rate)


@pytest.mark.parametrize('position', [0, 1, 2], ids=['A_left', 'A_right', 'rho'])
@pytest.mark.parametrize(
    'replace',
    [lambda operand: operand != 0, lambda operand: True, lambda operand: 'a'],
    ids=['logical-array', 'logical-scalar', 'text'],
)
def test_an_operand_that_is_not_numeric_is_refused(position, replace):
    """MATLAB's isnumeric covers all four inputs, and a logical or a char meets its message on any of them."""
    operands = list(_relaxing_pair()[:3])
    operands[position] = replace(operands[position])
    with pytest.raises(ValueError, match=r'^all inputs must be numeric\.$'):
        lindbladian(operands[0], operands[1], operands[2], 1.0)


# --------------------------------------------------------------------------
# A complex state, and a sparse R that stays sparse for the quadratic forms
# --------------------------------------------------------------------------

COMPLEX_LEFT = np.array([[0.5, 1j, 0, 0], [0, -1, 2, 0], [0.25, 0, 0, 1 - 1j], [0, 0, 3, 0.5j]])
COMPLEX_RIGHT = np.array([[1, 0, 0.5j, 0], [-1j, 0.5, 0, 0], [0, 0, 1, 2], [0.75, 0, 0, -1]])
COMPLEX_RHO = np.array([1, 1j, 0.5 - 0.25j, -0.75j])

# lindbladian.m's R for these inputs and a rate of 3.5, in MATLAB R2025b
COMPLEX_R = np.array(
    [
        [
            -0.48952113467209668 + 0.032557225108833028j,
            0.028939755652296031 + 0.43512989748630815j,
            -0.028939755652296031 - 0.43512989748630815j,
            -0.20309507091700607 + 0.23203482656930208j,
        ],
        [
            -0.028939755652296031 - 0.43512989748630815j,
            -3.6986041286336193 + 0.24598792304451625j,
            5.2215587698356982 - 0.34727706782755235j,
            0.043409633478444044 + 0.65269484622946228j,
        ],
        [
            0.46406965313860415 + 0.40619014183401214j,
            1.7694593455975287 + 0.31937087487712407j,
            -12.415155174834997 - 2.6707260216261766j,
            0.35528717876702715 + 0.41342508074708612j,
        ],
        [
            -1.0583682067125406 - 2.770464822356411j,
            -0.043409633478444044 - 0.65269484622946228j,
            7.1646566493470036 + 2.5828731919674208j,
            -3.3757449796376915 - 0.64959415812385912j,
        ],
    ]
)


@pytest.mark.parametrize('kind', ['dense', 'sparse'])
def test_a_complex_state_is_calibrated_as_lindbladian_m_calibrates_it(kind):
    """rho'*R*rho conjugates the left state: the answer is MATLAB's, digit for digit up to rounding."""
    A_left, A_right, rho = _as_given(kind, COMPLEX_LEFT, COMPLEX_RIGHT, COMPLEX_RHO)
    R = lindbladian(A_left, A_right, rho, 3.5)
    assert sps.issparse(R) == (kind == 'sparse')
    np.testing.assert_allclose(R.toarray() if kind == 'sparse' else R, COMPLEX_R, rtol=1e-13, atol=0)


@pytest.mark.parametrize('kind', ['dense', 'sparse'])
def test_a_complex_state_relaxes_at_the_requested_rate(kind):
    """Whatever the state's phase, its normalised quadratic form on the calibrated R is minus the rate."""
    A_left, A_right, rho = _as_given(kind, COMPLEX_LEFT, COMPLEX_RIGHT, COMPLEX_RHO)
    R = lindbladian(A_left, A_right, rho, 3.5)
    unit_rho = COMPLEX_RHO / np.linalg.norm(COMPLEX_RHO)
    assert unit_rho.conj() @ (R @ unit_rho) == pytest.approx(-3.5, rel=1e-13)


def test_a_sparse_generator_is_never_made_dense():
    """At dimension 2048 a dense R is 67 MB of complex, or 33.5 MB of real, and the sparse forms need far less."""
    dim = 2048
    A_left = sps.diags(np.linspace(0.5, 1.5, dim), format='csr')
    A_right = sps.diags(np.linspace(1.5, 0.5, dim), format='csr')
    rho = np.ones(dim) / np.sqrt(dim)

    # The peak of everything the call allocates, numpy's data included
    tracemalloc.start()
    R = lindbladian(A_left, A_right, rho, 2.0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert sps.issparse(R)
    assert peak < 4 * 2**20
    assert rho @ (R @ rho) == pytest.approx(-2.0, rel=1e-13)


def test_a_dense_operand_beside_a_sparse_one_gives_what_two_dense_operands_give():
    """ndarray plus spmatrix is an np.matrix, which must not reach the quadratic forms as one."""
    A_left, A_right, rho = _relaxing_pair()
    mixed = lindbladian(A_left, sps.csr_matrix(A_right), rho, 2.0)
    dense = lindbladian(A_left, A_right, rho, 2.0)
    np.testing.assert_array_equal(np.asarray(mixed), dense)


def test_a_dense_input_gives_the_same_bits_as_the_dense_form_written_out():
    """A dense R reaches the quadratic forms as the array it is, so nothing about it moves."""
    R_raw = (
        COMPLEX_LEFT @ COMPLEX_RIGHT.conj().T
        - (COMPLEX_LEFT.conj().T @ COMPLEX_LEFT + COMPLEX_RIGHT @ COMPLEX_RIGHT.conj().T) / 2
    )
    unit_rho = COMPLEX_RHO / sla.norm(COMPLEX_RHO, 2, check_finite=False)
    expected = -3.5 * R_raw / (unit_rho.conj() @ R_raw @ unit_rho)
    assert lindbladian(COMPLEX_LEFT, COMPLEX_RIGHT, COMPLEX_RHO, 3.5).tobytes() == expected.tobytes()


def _refuse_dense_copies(monkeypatch) -> None:
    """Make toarray raise on both compressed formats, which is what the sparse R is."""

    def refuse_a_dense_copy(*_args, **_kwargs):
        raise AssertionError('a sparse matrix was made dense')

    for sparse_type in (sps.csr_matrix, sps.csc_matrix):
        monkeypatch.setattr(sparse_type, 'toarray', refuse_a_dense_copy)


@pytest.mark.parametrize('sparse_type', [sps.csr_matrix, sps.csc_matrix], ids=['csr', 'csc'])
def test_a_sparse_r_is_never_copied_dense_and_gives_the_dense_answer(monkeypatch, sparse_type):
    """No toarray on the way, and the same matrix to rounding as the dense operands give."""
    dense_answer = lindbladian(COMPLEX_LEFT, COMPLEX_RIGHT, COMPLEX_RHO, 3.5)

    _refuse_dense_copies(monkeypatch)
    sparse_answer = lindbladian(sparse_type(COMPLEX_LEFT), sparse_type(COMPLEX_RIGHT), COMPLEX_RHO, 3.5)
    monkeypatch.undo()

    assert sps.issparse(sparse_answer)
    np.testing.assert_allclose(sparse_answer.toarray(), dense_answer, rtol=1e-14, atol=0)


@pytest.mark.parametrize('sparse_type', [sps.csr_matrix, sps.csc_matrix], ids=['csr', 'csc'])
def test_a_sparse_r_is_refused_on_r_times_rho_without_a_dense_copy(monkeypatch, sparse_type):
    """The non-Hermitian refusal of the dense test above: the sparse R must act on rho as R does, not as its adjoint."""
    A_left = sparse_type(np.array([[1e-3, 2e7], [0.0, 0.0]]))
    A_right = sparse_type(np.array([[0.0, 0.0], [0.0, 5e-4]]))
    rho = np.array([1.0, 0.0])

    _refuse_dense_copies(monkeypatch)
    with pytest.raises(ValueError, match=r'^the operator supplied does not appear to relax the given state\.$'):
        lindbladian(A_left, A_right, rho, 3.0)
