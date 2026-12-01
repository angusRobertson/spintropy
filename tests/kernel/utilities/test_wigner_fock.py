"""Tests for kernel/utilities/wigner_fock.py.

Target: src/spintropy/kernel/utilities/wigner_fock.py

`wigner_fock.m` evaluates

    W(alpha) = (2/pi) * real(trace(rho * D(alpha) * P * D(alpha)'))

with D(alpha) = expm(alpha*a' - conj(alpha)*a) and P the photon number parity,
both truncated to the dimension of rho.

Three kinds of evidence are used here, and each test says which it is.

MATLAB reference values. Every hard-coded number was printed by MATLAB R2026a
running `kernel/utilities/wigner_fock.m` from one of four probes:

    the main probe          states A (cat), B (mixed), the 2x3 array, single
                            precision, scalar and empty alpha, the tolerance
                            boundaries, every grumble message
    the sparse-alpha probe  a sparse alpha
    the follow-up probe     a complex scalar rho, an alpha holding 0+Inf*i or a
                            real Inf, and the classes of the body's
                            intermediates
    the Hermitian probe     the Hermitian check on a rho whose 1-norm is 0.1,
                            either side of the tolerance

Both states are rebuilt below from the same expressions the main probe used.

Identities derived from the .m's own definitions of D and P, exact in the
truncated basis and therefore held to round-off at any dimension:

    W(0) = (2/pi) * sum_k (-1)^k rho_kk          D(0) is the identity
    W[R rho R'](alpha) = W[rho](alpha*exp(1i*t))  R = diag(exp(-1i*t*k)), because
                                                  R'*a*R = a*exp(-1i*t) and R
                                                  commutes with P
    W[conj(rho)](alpha) = W[rho](conj(alpha))     a and P are real

Closed forms that hold only once the basis is large enough, as the header's
note warns, and checked in a basis that is:

    coherent state |beta>   W = (2/pi)*exp(-2*|alpha-beta|^2), the header's own
                            statement of the units of alpha
    Fock state |m>          W = (2/pi)*(-1)^m*exp(-2|alpha|^2)*L_m(4|alpha|^2),
                            from D(alpha)*P*D(alpha)' = D(2*alpha)*P and
                            <m|D(b)|m> = exp(-|b|^2/2)*L_m(|b|^2)
    unit integral           over the complex plane, per the Outputs section
"""

from __future__ import annotations

import re
from math import factorial

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.special import eval_laguerre

from spintropy import wigner_fock


def _cat_state() -> np.ndarray:
    """State A of the main probe: even cat state, beta=1.2, sixteen levels."""

    nlev = 16
    beta = 1.2
    amps = np.zeros(nlev)
    for m in range(0, nlev, 2):
        amps[m] = beta**m / np.sqrt(factorial(m))
    amps = amps / np.linalg.norm(amps, 2)
    return np.outer(amps, amps.conj())


def _mixed_state() -> np.ndarray:
    """State B of the main probe: a mixed state with complex coherences, twelve levels.

    psi=[1; 0.6i; -0.3; 0.2-0.1i; zeros(8,1)]; psi=psi/norm(psi,2);
    rho_mix=0.8*(psi*psi')+0.2*diag([0.5 0.3 0.2 zeros(1,9)]);
    """

    psi = np.zeros(12, dtype=complex)
    psi[:4] = [1, 0.6j, -0.3, 0.2 - 0.1j]
    psi = psi / np.linalg.norm(psi, 2)
    populations = np.zeros(12)
    populations[:3] = [0.5, 0.3, 0.2]
    return 0.8 * np.outer(psi, psi.conj()) + 0.2 * np.diag(populations)


def _fock_state(level: int, nlevels: int) -> np.ndarray:
    """Projector onto the Fock state |level> in a basis of nlevels."""

    rho = np.zeros((nlevels, nlevels))
    rho[level, level] = 1.0
    return rho


_ALPHA_MIX = np.array([0, 0.3 + 0.2j, -0.5 + 0.4j, 0.7 - 0.6j, -0.2 - 0.9j, 1.1])

# fmt: off
_W_MIX_MATLAB = np.array([0.28181035256804948, 0.33646602650929919, 0.27689620726663339,
                          0.022584565530592068, 0.063009359934053571, 0.078005870572269209])
# fmt: on


def test_matlab_reference_even_cat_state():
    """MATLAB R2026a, the main probe, rows `A 1`..`A 5`."""

    alpha = np.array([0, 0.4, -0.8 + 0.3j, 0.5j, 1.1 - 0.2j])
    # fmt: off
    expected = np.array([0.63661977236758138, 0.52330921565015764, 0.20114050687750101,
                         -0.24907249264094813, 0.3008937740742561])
    # fmt: on
    np.testing.assert_allclose(wigner_fock(_cat_state(), alpha), expected, rtol=1e-12, atol=0)


def test_matlab_reference_mixed_state_with_complex_coherences():
    """MATLAB R2026a, the main probe, rows `B 1`..`B 6`.

    The state is not symmetric under alpha -> conj(alpha) or alpha -> -alpha,
    so a conjugation or sign slip in the displacement operator shows here where
    it would not on the real-axis cat state.
    """

    np.testing.assert_allclose(wigner_fock(_mixed_state(), _ALPHA_MIX), _W_MIX_MATLAB, rtol=1e-12, atol=0)


def test_matlab_reference_two_dimensional_alpha_keeps_positions():
    """MATLAB R2026a, the main probe, rows `C r c`, printed by (row, column) subscript.

    W(n) is written at the linear index of alpha(n), so each value must land at
    the position of its own point whatever the memory order.
    """

    alpha = np.array([[0.1 + 0.2j, -0.3 + 0.1j, 0.4 - 0.5j], [0.6j, -0.7, 0.2 + 0.8j]])
    # fmt: off
    expected = np.array([[0.38429116944046493, 0.27848649956385441, -0.0011317487731488636],
                         [0.52733141468053746, 0.028293234788573918, 0.42025289343015865]])
    # fmt: on
    result = wigner_fock(_mixed_state(), alpha)
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, expected, rtol=1e-11, atol=1e-15)


def test_matlab_reference_real_rho_and_real_alpha():
    """MATLAB R2026a, the main probe, rows `H 1`..`H 3`: the smallest legal basis."""

    rho = np.array([[0.5, 0.5], [0.5, 0.5]])
    result = wigner_fock(rho, np.array([0.0, 0.5, -0.5]))
    assert result[0] == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(result[1:], [0.53569706680232765, -0.53569706680232765], rtol=1e-12, atol=0)


def test_sparse_rho_matches_dense_and_returns_dense():
    """MATLAB R2026a, the main probe, row `D`: class double, issparse 0, maxdiff 5.55e-17."""

    result = wigner_fock(sps.csr_matrix(_mixed_state()), _ALPHA_MIX)
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, _W_MIX_MATLAB, rtol=1e-12, atol=0)


def test_sparse_alpha_is_accepted_and_returns_dense():
    """MATLAB R2026a, the sparse-alpha probe: `isfloat` admits a sparse alpha.

    MATLAB returned a full 1x3 double; rows `S 1`..`S 3`.
    """

    alpha = sps.csr_matrix(np.array([[0, 0.3 + 0.2j, 1.1]]))
    result = wigner_fock(_mixed_state(), alpha)
    assert isinstance(result, np.ndarray)
    assert result.shape == (1, 3)
    np.testing.assert_allclose(
        result[0], [0.28181035256804948, 0.33646602650929919, 0.078005870572269237], rtol=1e-12, atol=0
    )


# fmt: off
_W_MIX_MATLAB_SINGLE_RHO = np.array([0.28181034326553345, 0.33646601438522339, 0.27689617872238159,
                                     0.022584572434425354, 0.063009344041347504, 0.078005865216255188])
_W_MIX_MATLAB_SINGLE_ALPHA = np.array([0.28181034326553345, 0.33646559715270996, 0.2768961489200592,
                                       0.022584481164813042, 0.063009321689605713, 0.078005731105804443])
# fmt: on


@pytest.mark.parametrize(
    'which, expected',
    [
        pytest.param('rho', _W_MIX_MATLAB_SINGLE_RHO, id='single_rho'),
        pytest.param('alpha', _W_MIX_MATLAB_SINGLE_ALPHA, id='single_alpha'),
    ],
)
def test_single_precision_input_agrees_with_matlab_to_single_precision(which, expected):
    """MATLAB R2026a, the main probe, rows `E` (single rho) and `F` (single alpha).

    Both come back `double` in MATLAB, as here. MATLAB evaluates the body in
    single precision; numpy promotes to double, so the two agree to single
    precision and no closer (measured: 2.3e-8 for single rho, 4.3e-7 for single
    alpha). `wigner_fock` instead stays within 5e-8 of the double-precision state B
    reference, that difference being the rounding of the single-precision input
    alone (measured: 8.4e-9 and 5.3e-9).
    """

    rho = _mixed_state()
    alpha = _ALPHA_MIX
    if which == 'rho':
        rho = rho.astype(np.complex64)
    else:
        alpha = alpha.astype(np.complex64)
    result = wigner_fock(rho, alpha)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result, _W_MIX_MATLAB, rtol=0, atol=5e-8)


def test_scalar_alpha_returns_zero_dimensional_array():
    """MATLAB R2026a, the main probe, row `G_scalar`: a 1x1 of 0.33646602650929919."""

    result = wigner_fock(_mixed_state(), 0.3 + 0.2j)
    assert isinstance(result, np.ndarray)
    assert result.shape == ()
    assert float(result) == pytest.approx(0.33646602650929919, rel=1e-12)


def test_empty_alpha_returns_empty_array_of_the_same_shape():
    """MATLAB R2026a, the main probe, row `G_empty`: size 0 3."""

    assert wigner_fock(_mixed_state(), np.zeros((0, 3))).shape == (0, 3)


@pytest.mark.filterwarnings('error::numpy.exceptions.ComplexWarning')
def test_output_is_real_for_complex_input():
    """`real(trace(...))` in the .m: the real part is taken before the value is stored.

    The dtype alone cannot show this, because W is allocated as a real array
    before the loop and numpy would drop the imaginary part on assignment. It
    does so with a ComplexWarning, which this test turns into an error.
    """

    result = wigner_fock(_mixed_state(), _ALPHA_MIX)
    assert result.dtype == np.float64


@pytest.mark.parametrize('nlevels', [2, 5, 12])
def test_origin_is_the_parity_expectation_value(nlevels):
    """Identity: at alpha=0 the displacement is the identity, so W(0) = (2/pi)*trace(rho*P).

    Exact in any truncation, including the smallest basis the grumbler allows.
    """

    generator = np.random.default_rng(20260914 + nlevels)
    factor = generator.standard_normal((nlevels, nlevels)) + 1j * generator.standard_normal((nlevels, nlevels))
    rho = factor @ factor.conj().T
    rho = rho / np.trace(rho).real
    expected = (2 / np.pi) * np.sum((-1.0) ** np.arange(nlevels) * np.diag(rho).real)
    assert float(wigner_fock(rho, 0.0)) == pytest.approx(expected, rel=1e-13, abs=1e-15)


def test_rotating_the_state_rotates_the_wigner_function():
    """Identity: W[R rho R'](alpha) = W[rho](alpha*exp(1i*t)) for R = diag(exp(-1i*t*k)).

    R'*a*R = a*exp(-1i*t) holds exactly for the truncated ladder operator and
    R commutes with the parity, so this is exact at any dimension. The opposite
    rotation direction is asserted to FAIL, which is what makes the identity
    sensitive to a swapped conj() in the displacement generator.
    """

    rho = _mixed_state()
    angle = 0.9
    rotation = np.diag(np.exp(-1j * angle * np.arange(rho.shape[0])))
    rotated = wigner_fock(rotation @ rho @ rotation.conj().T, _ALPHA_MIX)
    np.testing.assert_allclose(rotated, wigner_fock(rho, _ALPHA_MIX * np.exp(1j * angle)), rtol=0, atol=1e-14)
    assert np.max(np.abs(rotated - wigner_fock(rho, _ALPHA_MIX * np.exp(-1j * angle)))) > 0.1


def test_conjugating_the_state_conjugates_the_argument():
    """Identity: W[conj(rho)](alpha) = W[rho](conj(alpha)), because a and P are real."""

    rho = _mixed_state()
    np.testing.assert_allclose(
        wigner_fock(rho.conj(), _ALPHA_MIX), wigner_fock(rho, _ALPHA_MIX.conj()), rtol=0, atol=1e-14
    )
    assert np.max(np.abs(wigner_fock(rho, _ALPHA_MIX) - wigner_fock(rho, _ALPHA_MIX.conj()))) > 0.1


def test_coherent_state_is_the_gaussian_the_header_states():
    """Closed form from the header: |beta> has W = (2/pi)*exp(-2*|alpha-beta|^2).

    beta is off both axes so that a sign or a conjugation error moves the peak.
    Forty levels hold every displaced state here, |alpha-beta| <= 2.5.
    """

    beta = 0.7 - 0.4j
    nlevels = 40
    levels = np.arange(nlevels)
    amps = beta**levels / np.sqrt([float(factorial(int(k))) for k in levels])
    amps = amps / np.linalg.norm(amps, 2)
    alpha = np.array([0, 0.5, -0.3 + 0.8j, 1.2 - 0.4j, beta, -1.0 - 1.0j, 2.0j])
    expected = (2 / np.pi) * np.exp(-2 * np.abs(alpha - beta) ** 2)
    np.testing.assert_allclose(wigner_fock(np.outer(amps, amps.conj()), alpha), expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize('level', [0, 1, 2, 3])
def test_fock_states_follow_the_laguerre_form(level):
    """Closed form: W = (2/pi)*(-1)^m*exp(-2|alpha|^2)*L_m(4|alpha|^2) for |m>, in forty levels."""

    alpha = np.array([0, 0.5, -0.3 + 0.8j, 1.2 - 0.4j, -1.0 - 1.0j, 2.0j])
    radius_sq = np.abs(alpha) ** 2
    expected = (2 / np.pi) * (-1) ** level * np.exp(-2 * radius_sq) * eval_laguerre(level, 4 * radius_sq)
    np.testing.assert_allclose(wigner_fock(_fock_state(level, 40), alpha), expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    'state, tolerance',
    [
        ('fock_1', 1e-6),
        ('cat', 1e-4),
    ],
)
def test_unit_integral_over_the_complex_plane(state, tolerance):
    """Outputs section: W is normalised to a unit integral over the complex plane.

    Sixty levels, a 0.25 grid on [-3.5, 3.5]^2. The residual is the tail of the
    state outside the square, measured at 9.6e-8 for |1> and 6.3e-6 for the
    cat state; a wrong prefactor would be off by order one.
    """

    nlevels = 60
    if state == 'fock_1':
        rho = _fock_state(1, nlevels)
    else:
        rho = np.zeros((nlevels, nlevels))
        rho[:16, :16] = _cat_state()
    step = 0.25
    axis = np.arange(-3.5, 3.5 + step / 2, step)
    real_part, imag_part = np.meshgrid(axis, axis)
    values = wigner_fock(rho, real_part + 1j * imag_part)
    assert step * step * np.sum(values) == pytest.approx(1.0, abs=tolerance)


def test_too_small_a_basis_distorts_the_values():
    """The header's note, made concrete: the vacuum at alpha=2 needs more than six levels.

    The value is (2/pi)*exp(-8) = 2.14e-4 in sixty levels; in six it is not
    even of the right sign. Nothing warns, which is why the note tells the
    caller to check the unit integral.
    """

    exact = (2 / np.pi) * np.exp(-8.0)
    assert float(wigner_fock(_fock_state(0, 60), 2.0)) == pytest.approx(exact, rel=1e-10)
    assert float(wigner_fock(_fock_state(0, 6), 2.0)) < 0.0


_RHO_MESSAGE = 'rho must be a square floating-point matrix of dimension at least 2 with finite elements.'
_ALPHA_MESSAGE = 'alpha must be a floating-point array with finite elements.'


@pytest.mark.parametrize(
    'rho',
    [
        pytest.param(np.array([[1, 0], [0, 0]], dtype=np.int32), id='int32'),
        pytest.param(np.array([[True, False], [False, False]]), id='logical'),
        pytest.param('ab', id='char'),
        pytest.param(np.zeros((2, 2, 2)), id='three_dimensional'),
        pytest.param(np.array([[0.5, 0, 0], [0, 0.5, 0]]), id='non_square'),
        pytest.param(np.array([[1.0]]), id='one_by_one'),
        pytest.param(1.0, id='scalar'),
        pytest.param(1.0 + 0.5j, id='complex_scalar'),
        pytest.param(np.array([[np.nan, 0], [0, 1]]), id='nan'),
        pytest.param(np.array([[np.inf, 0], [0, 1]]), id='inf'),
    ],
)
def test_grumble_rejects_malformed_rho_as_matlab_does(rho):
    """MATLAB R2026a, the main probe, rows `ERR rho_*`: the same message for every one.

    The main probe's row `ERR rho_1x1` passed the MATLAB literal `1`, whose
    Python transcription is the float `scalar` row; `one_by_one` is the 2-D
    spelling of the same value. `complex_scalar` is the follow-up probe's row
    `ERR rho_scalar_complex`, the literal `1+0.5i`.
    """

    with pytest.raises(ValueError, match=re.escape(_RHO_MESSAGE)):
        wigner_fock(rho, 0.0)


@pytest.mark.parametrize(
    'rho',
    [
        pytest.param([[1.0, 0.0], [0.0, 0.0]], id='list'),
        pytest.param(np.array([[1, 0], [0, 0]], dtype=np.float16), id='float16'),
        pytest.param(np.array([1.0, 0.0]), id='one_dimensional'),
        pytest.param(sps.csr_matrix(np.array([[np.nan, 0], [0, 1]])), id='sparse_nan'),
    ],
)
def test_grumble_rejects_malformed_rho_without_a_matlab_row(rho):
    """Python-side refusals that no probe row measured.

    A list is the transcription of a cell array in this tree, which `isfloat`
    refuses; half precision is neither single nor double; a 1-D array fails
    `ismatrix`; and a NaN stored in a sparse matrix is found in its data array.
    """

    with pytest.raises(ValueError, match=re.escape(_RHO_MESSAGE)):
        wigner_fock(rho, 0.0)


@pytest.mark.parametrize(
    'rho, message',
    [
        pytest.param(np.array([[0.5, 0.1], [0, 0.5]]), 'rho must be Hermitian.', id='non_hermitian'),
        pytest.param(np.diag([0.5, 0.2]), 'rho must have unit trace.', id='trace'),
        pytest.param(np.diag([1.5, -0.5]), 'rho must be positive semidefinite.', id='not_psd'),
        pytest.param(sps.csr_matrix(np.array([[0.5, 0.1], [0, 0.5]])), 'rho must be Hermitian.', id='sparse_herm'),
        pytest.param(sps.csr_matrix(np.diag([1.5, -0.5])), 'rho must be positive semidefinite.', id='sparse_psd'),
    ],
)
def test_grumble_rejects_non_physical_rho(rho, message):
    """MATLAB R2026a, the main probe, rows `ERR rho_nonherm`, `rho_trace`, `rho_psd`.

    The two sparse copies have no probe row; they drive the sparse branches of
    the 1-norm and of the densified eigenvalue test.
    """

    with pytest.raises(ValueError, match=re.escape(message)):
        wigner_fock(rho, 0.0)


@pytest.mark.parametrize(
    'alpha',
    [
        pytest.param(np.int32(1), id='int32'),
        pytest.param(True, id='logical'),
        pytest.param('a', id='char'),
        pytest.param(np.nan, id='nan'),
        pytest.param(np.array([0, complex(0, np.inf)]), id='inf'),
        pytest.param(np.array([0, np.inf]), id='real_inf'),
        pytest.param([0.0], id='cell'),
        pytest.param(1, id='python_int'),
    ],
)
def test_grumble_rejects_malformed_alpha(alpha):
    """MATLAB R2026a, the main probe, rows `ERR alpha_*`.

    `inf` transcribes row `ERR alpha_inf`, MATLAB's `[0 1i*Inf]`, whose second
    element is `0+Inf*i` and not NaN (the follow-up probe's row `one_i_inf`).
    It is spelt `complex(0, np.inf)` because the Python product `1j * np.inf`
    is `nan+infj`, which would test the NaN refusal a second time. `real_inf`
    is the follow-up probe's row `ERR alpha_real_inf`. `python_int` has no
    MATLAB row: a literal 1 is a double there, and `wigner_fock` refuses it.
    """

    with pytest.raises(ValueError, match=re.escape(_ALPHA_MESSAGE)):
        wigner_fock(np.diag([1.0, 0.0]), alpha)


def test_grumble_checks_rho_before_alpha():
    """MATLAB R2026a, the main probe, row `ERR order_rho_and_alpha_bad`."""

    with pytest.raises(ValueError, match=r'rho must be Hermitian\.'):
        wigner_fock(np.array([[0.5, 0.1], [0, 0.5]]), np.nan)


@pytest.mark.parametrize(
    'rho, refusal',
    [
        pytest.param(np.array([[0.5, 1e-10], [0, 0.5]]), None, id='hermitian_1e-10'),
        pytest.param(np.array([[0.5, 1e-6], [0, 0.5]]), 'rho must be Hermitian.', id='hermitian_1e-6'),
        pytest.param(np.diag([0.5, 0.5 + 1e-5]), 'rho must have unit trace.', id='trace_double_1e-5'),
        pytest.param(np.diag([0.5, 0.5 + 1e-5]).astype(np.float32), None, id='trace_single_1e-5'),
        pytest.param(np.diag([1 + 1e-9, -1e-9]), None, id='psd_-1e-9'),
        pytest.param(np.diag([1 + 1e-6, -1e-6]), 'rho must be positive semidefinite.', id='psd_-1e-6'),
    ],
)
def test_grumble_tolerance_is_sqrt_eps_of_the_class_of_rho(rho, refusal):
    """MATLAB R2026a, the main probe, rows `tol_*`: accepted and refused alike.

    The single-precision trace offset passes because `sqrt(eps('single'))` is
    3.4e-4; the same offset in double precision is refused at 1.5e-8.
    """

    if refusal is None:
        assert np.isfinite(wigner_fock(rho, 0.0))
    else:
        with pytest.raises(ValueError, match=re.escape(refusal)):
            wigner_fock(rho, 0.0)


def _skewed_tenth_identity(entries: int, offset: float) -> np.ndarray:
    """eye(10)/10 with `offset` in the first `entries` places right of the diagonal in row one.

    norm(rho,1) is 0.1 to within `offset`, so the relative tolerance
    sqrt(eps)*norm(rho,1) is 1.49e-9, a tenth of the absolute sqrt(eps).
    """

    rho = np.eye(10) / 10
    rho[0, 1 : 1 + entries] = offset
    return rho


@pytest.mark.parametrize(
    'entries, offset, refused',
    [
        pytest.param(1, 1e-9, False, id='single_entry_1e-9'),
        pytest.param(1, 3e-9, True, id='single_entry_3e-9'),
        pytest.param(9, 1e-10, False, id='first_row_1e-10'),
        pytest.param(9, 3e-10, True, id='first_row_3e-10'),
    ],
)
def test_hermitian_check_is_the_one_norm_relative_to_the_one_norm_of_rho(entries, offset, refused):
    """`norm(rho-rho',1) > sqrt(eps(class(rho)))*norm(rho,1)`, with norm(rho,1) = 0.1.

    `single_entry_*` are MATLAB R2026a rows of the Hermitian probe, which puts
    `d` at `rho(1,2)`: `OK herm_rel_1e-09` and `ERR herm_rel_3e-09 rho must be
    Hermitian.`, the left side 3e-9 against the right side 1.49e-9. The
    skew part's 1-norm is `d`, so the pair sits at 0.67 and 2.0 times the
    threshold. An absolute tolerance (1.49e-8) and the Frobenius norm (4.24e-9
    against 4.71e-9) both accept 3e-9, so this pair catches them.

    `first_row_*` have no probe row. They put the offset in all nine places of
    row one, where the skew part's 1-norm is nine times the offset but its
    2-norm only three times, so at 3e-10 the 1-norm refuses (2.7e-9) and the
    2-norm accepts (9e-10); 1e-10 is accepted by both. The outcomes follow
    from the .m's expression, with norm(X,1) the maximum absolute column sum,
    and sit at 1.8 and 0.6 times the threshold, far outside round-off.

    Accepted rows evaluate to W(0) = (2/pi)*sum_k (-1)^k rho_kk = 0; MATLAB
    printed `0` for the accepted probe row.
    """

    rho = _skewed_tenth_identity(entries, offset)
    if refused:
        with pytest.raises(ValueError, match=re.escape('rho must be Hermitian.')):
            wigner_fock(rho, 0.0)
    else:
        assert float(wigner_fock(rho, 0.0)) == pytest.approx(0.0, abs=1e-15)
