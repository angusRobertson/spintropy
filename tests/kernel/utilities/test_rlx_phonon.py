"""Tests for kernel/utilities/rlx_phonon.py.

Every expectation here is an identity of the physics or a closed form read off
the `.m` header, never a number read back from `rlx_phonon`:

- the 'liouv' superoperator IS the Hilbert space dissipator
  -pi*([X,R*rho]+[X,R*rho]') acting on the COLUMN-stretched density matrix,
  which is the vectorisation Spintropy shares with MATLAB (`hilb2liouv`
  'statevec' is `order='F'`), so a MATLAB-built superoperator compares element
  for element; the row-stretched reading is shown to fail, so the convention
  is load-bearing and not assumed;
- the trace is conserved (the unit state is a left null vector);
- the thermal equilibrium state of H at T is a fixed point of the dissipator,
  and the full Liouvillian relaxes an arbitrary state onto it;
- the three regimes of the thermal factor match their closed forms, and the
  regime boundaries sit where the header puts them;
- the diagonal-H shortcut and the general branch agree after a change of basis.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import create, rlx_phonon

# Bath temperature for the physics tests, Kelvin
TEMPERATURE = 1.0

# Spectral density prefactor and exponent: super-Ohmic, as in every upstream caller
I0 = 1e-20
ALPHA = 2

# Hilbert space dimension of the random test systems
DIM = 5


@pytest.fixture(scope='module')
def spin_system():
    """A real spin system, so that tols['hbar'] and tols['kbol'] are the package's own."""

    return create({'magnet': 1.0, 'isotopes': ['E'], 'output': 'hush'}, {})


def beta(spin_system, temperature=TEMPERATURE):
    """hbar/(k*T), the factor that turns an angular frequency into a Boltzmann exponent."""

    return spin_system['tols']['hbar'] / (spin_system['tols']['kbol'] * temperature)


def random_hermitian(rng, scale=1.0, dim=DIM):
    """A dense complex Hermitian matrix with no special structure."""

    a = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    return scale * (a + a.conj().T) / 2


def hamiltonian_and_coupling(seed=3):
    """A complex Hermitian H with Boltzmann exponents of order one at 1 K, and a complex Hermitian X.

    X is deliberately complex: for a real symmetric X the transpose and the
    conjugate transpose coincide, and the `.'`-versus-`'` distinction the
    superoperator depends on would be invisible.
    """

    rng = np.random.default_rng(seed)
    H = random_hermitian(rng, scale=2 * np.pi * 1e10)
    X = random_hermitian(rng)
    return H, X


def hilbert_dissipator(X, R, rho):
    """The header's dissipator, -pi*([X,R*rho]+[X,R*rho]'), as matrix products."""

    comm = X @ (R @ rho) - (R @ rho) @ X
    return -np.pi * (comm + comm.conj().T)


def linear_dissipator(X, R, rho):
    """The same dissipator with the conjugate term written linearly in rho, valid for any rho."""

    return -np.pi * (X @ R @ rho - R @ rho @ X + rho @ R.conj().T @ X - X @ rho @ R.conj().T)


def gibbs(spin_system, H, temperature=TEMPERATURE):
    """Thermal equilibrium density matrix of H, from scipy's expm rather than an eigensystem."""

    rho = sla.expm(-beta(spin_system, temperature) * H)
    return rho / np.trace(rho)


# ---------------------------------------------------------------------------
# The Liouville space form and its vectorisation convention
# ---------------------------------------------------------------------------


def test_liouv_is_the_hilbert_dissipator_on_the_column_stretched_state(spin_system):
    """rlx_phonon.m's kron expression, applied to vec(rho), equals the header's dissipator.

    The comparison is made with the column-major stretch, the one hilb2liouv
    'statevec' uses and MATLAB's rho(:) is. The row-major reading is then shown
    to disagree grossly, so the test would fail if `rlx_phonon` ever built the
    superoperator for the other convention.
    """

    H, X = hamiltonian_and_coupling()
    R = rlx_phonon(spin_system, H, X, I0, ALPHA, TEMPERATURE, 'hilb')
    L = rlx_phonon(spin_system, H, X, I0, ALPHA, TEMPERATURE, 'liouv').toarray()
    rho = random_hermitian(np.random.default_rng(5))

    expected = hilbert_dissipator(X, R, rho)
    scale = np.max(np.abs(expected))

    np.testing.assert_allclose(L @ rho.flatten(order='F'), expected.flatten(order='F'), rtol=0, atol=1e-13 * scale)
    assert np.max(np.abs(L @ rho.flatten(order='C') - expected.flatten(order='C'))) > 1e-2 * scale


def test_liouv_is_linear_in_a_general_state(spin_system):
    """For a non-Hermitian rho the superoperator is the linear form, not the commutator-plus-conjugate form.

    This is what makes it an ordinary superoperator: every term of the kron
    expression is linear in rho, so a coherence (a non-Hermitian operator) is
    mapped by the linear expression the header's Hermitian form reduces to.
    """

    H, X = hamiltonian_and_coupling()
    R = rlx_phonon(spin_system, H, X, I0, ALPHA, TEMPERATURE, 'hilb')
    L = rlx_phonon(spin_system, H, X, I0, ALPHA, TEMPERATURE, 'liouv').toarray()
    rng = np.random.default_rng(6)
    rho = rng.standard_normal((DIM, DIM)) + 1j * rng.standard_normal((DIM, DIM))

    expected = linear_dissipator(X, R, rho)

    np.testing.assert_allclose(
        L @ rho.flatten(order='F'), expected.flatten(order='F'), rtol=0, atol=1e-13 * np.max(np.abs(expected))
    )


def test_the_trace_is_conserved(spin_system):
    """The header's note: the unit state is a left null vector of the superoperator.

    With a complex X this also pins the plain transpose in kron(X.',R): a body
    that wrote X' there loses the trace by tens of per cent.
    """

    H, X = hamiltonian_and_coupling()
    L = rlx_phonon(spin_system, H, X, I0, ALPHA, TEMPERATURE, 'liouv').toarray()
    unit = np.eye(DIM).flatten(order='F')

    assert np.max(np.abs(unit @ L)) <= 1e-13 * np.max(np.abs(L))


def test_the_unit_state_is_not_stationary(spin_system):
    """The header's note, second half: the destination is the thermal state, not the unit state.

    A dissipator symmetric in its up and down rates would fix the unit state;
    this one must not, or it would drive every system to infinite temperature.
    """

    H, X = hamiltonian_and_coupling()
    L = rlx_phonon(spin_system, H, X, I0, ALPHA, TEMPERATURE, 'liouv').toarray()
    unit = np.eye(DIM).flatten(order='F')

    assert np.max(np.abs(L @ unit)) > 1e-2 * np.max(np.abs(L))


# ---------------------------------------------------------------------------
# Detailed balance: the thermal state of H at T is where the bath takes the system
# ---------------------------------------------------------------------------


def test_the_gibbs_state_is_a_fixed_point_of_the_dissipator(spin_system):
    """phi(-w)*p_k == phi(w)*p_n for p proportional to exp(-hbar*E/kT), term by term.

    That is the detailed balance the thermal factor is built to satisfy, and it
    makes exp(-hbar*H/kT)/Z an exact zero of the dissipator -- populations and
    coherences alike. The Gibbs state comes from scipy's expm, independently of
    the eigensystem `rlx_phonon` computes. The test system keeps every transition in the
    normal regime, where the identity is exact rather than second-order.
    """

    H, X = hamiltonian_and_coupling()
    rho_eq = gibbs(spin_system, H)
    exponents = beta(spin_system) * np.abs(np.subtract.outer(np.linalg.eigvalsh(H), np.linalg.eigvalsh(H)))
    assert np.all((exponents == 0) | (exponents >= 1e-3)), 'a transition fell into the small-exponent regime'

    R = rlx_phonon(spin_system, H, X, I0, ALPHA, TEMPERATURE, 'hilb')
    L = rlx_phonon(spin_system, H, X, I0, ALPHA, TEMPERATURE, 'liouv').toarray()

    assert np.max(np.abs(hilbert_dissipator(X, R, rho_eq))) <= 1e-13 * np.max(np.abs(R))
    assert np.max(np.abs(L @ rho_eq.flatten(order='F'))) <= 1e-13 * np.max(np.abs(L))


def test_the_full_liouvillian_relaxes_onto_the_thermal_state(spin_system):
    """L=H_comm+1i*R, as the header prescribes, carries a pure state to the Gibbs state of H at T.

    Spinach propagates with exp(-1i*L*t), so the generator is -1i*H_comm+R. The
    start is a pure state that commutes with nothing in particular; the end,
    sixty of the generator's slowest decay times later, must be
    exp(-hbar*H/kT)/Z. The coupling is strong enough that relaxation and
    precession happen on similar time scales, which the fixed point does not
    care about and which keeps the matrix exponential well conditioned.
    """

    H, X = hamiltonian_and_coupling()
    R = rlx_phonon(spin_system, H, X, 1e-12, ALPHA, TEMPERATURE, 'liouv').toarray()
    unit = np.eye(DIM)
    generator = -1j * (np.kron(unit, H) - np.kron(H.T, unit)) + R

    rates = -np.real(np.linalg.eigvals(generator))
    assert np.sum(np.abs(rates) < 1e-9 * np.max(rates)) == 1, 'the stationary state is not unique'
    slowest = np.min(rates[np.abs(rates) >= 1e-9 * np.max(rates)])

    psi = np.random.default_rng(8).standard_normal(DIM) + 0j
    rho_0 = np.outer(psi, psi.conj()) / np.vdot(psi, psi)
    rho_t = (sla.expm(generator * (60 / slowest)) @ rho_0.flatten(order='F')).reshape(DIM, DIM, order='F')

    np.testing.assert_allclose(rho_t, gibbs(spin_system, H), rtol=0, atol=1e-10)


# ---------------------------------------------------------------------------
# The thermal factor, rlx_phonon.m's three regimes
# ---------------------------------------------------------------------------


def factor_matrix(spin_system, energies, alpha=ALPHA, temperature=TEMPERATURE):
    """phi(w_kn) as `rlx_phonon` computes it, read out through a coupling operator of all ones.

    With H diagonal the shortcut branch is taken and R is X.*phi, so an X of
    ones returns phi itself -- the diagonal included.
    """

    H = np.diag(np.asarray(energies, dtype=float))
    X = np.ones(H.shape)
    return rlx_phonon(spin_system, H, X, I0, alpha, temperature, 'hilb')


def exact_factor(spin_system, w, alpha=ALPHA, temperature=TEMPERATURE):
    """(I(w)-I(-w))/(exp(hbar*w/kT)-1) with I(w)=I0*w^alpha*theta(w), evaluated without approximation."""

    bw = beta(spin_system, temperature) * w
    return I0 * (max(w, 0.0) ** alpha - max(-w, 0.0) ** alpha) / math.expm1(bw)


def analytic_limit(spin_system, w, alpha=ALPHA, temperature=TEMPERATURE):
    """The header's small-exponent form, I0*|w|^(alpha-1)*kT/hbar - I0*sign(w)*|w|^alpha/2."""

    return I0 * abs(w) ** (alpha - 1) / beta(spin_system, temperature) - I0 * np.sign(w) * abs(w) ** alpha / 2


def energies_for(spin_system, exponents):
    """Level energies, rad/s, whose gaps from level 0 have the requested Boltzmann exponents."""

    return [0.0] + [x / beta(spin_system) for x in exponents]


@pytest.mark.parametrize('exponent', [1.5e-3, 2e-3, 0.5, 5.0, 60.0, -1.5e-3, -2e-3, -0.5, -5.0, -60.0])
def test_the_normal_regime_is_the_exact_thermal_factor(spin_system, exponent):
    """1e-3 <= |hbar*w/kT| and hbar*w/kT <= 700: num./expm1(beta_w), exactly the header formula.

    Both signs of w, since the up and down transitions use different halves of
    I(w)-I(-w). The reference is the closed form evaluated with math.expm1, and
    the tolerance is a few ulps of the exponent's own rounding, so it also pins
    expm1 over exp()-1: just above the 1e-3 boundary the cancellation in
    exp()-1 costs about 1e-14 relative, which this bound does not allow.
    """

    phi = factor_matrix(spin_system, energies_for(spin_system, [exponent]))
    w = energies_for(spin_system, [exponent])[1]
    tolerance = 1e-15 * max(1.0, abs(exponent))

    assert phi[1, 0] == pytest.approx(exact_factor(spin_system, w), rel=tolerance, abs=0.0)
    assert phi[0, 1] == pytest.approx(exact_factor(spin_system, -w), rel=tolerance, abs=0.0)


@pytest.mark.parametrize('exponent', [5e-4, -5e-4, 1e-6])
def test_the_small_regime_is_the_analytic_limit_and_is_accurate(spin_system, exponent):
    """|hbar*w/kT| < 1e-3: the two-term expansion is used, and it is within (beta*w)^2 of the truth.

    Two separate claims. The value IS the analytic form to rounding, which pins
    the branch; and it differs from the exact factor by no more than the
    expansion's own error, about (beta*w)^2/12 relative, which proves the form
    is the right limit -- a sign error in its second term would be off by
    beta*w, three orders of magnitude more.
    """

    w = energies_for(spin_system, [exponent])[1]
    phi = factor_matrix(spin_system, [0.0, w])

    assert phi[1, 0] == pytest.approx(analytic_limit(spin_system, w), rel=1e-14, abs=0.0)
    assert phi[1, 0] == pytest.approx(exact_factor(spin_system, w), rel=exponent**2, abs=0.0)
    assert phi[0, 1] == pytest.approx(analytic_limit(spin_system, -w), rel=1e-14, abs=0.0)
    assert phi[0, 1] == pytest.approx(exact_factor(spin_system, -w), rel=exponent**2, abs=0.0)


def test_the_regime_boundary_is_at_one_thousandth(spin_system):
    """Just above 1e-3 the exact form is used and just below it the expansion is, and they differ.

    At these exponents the two forms differ by about 1e-7 relative, far above
    rounding, so each side of the boundary identifies its own branch.
    """

    above = energies_for(spin_system, [1.0001e-3])[1]
    below = energies_for(spin_system, [0.9999e-3])[1]
    phi_above = factor_matrix(spin_system, [0.0, above])[1, 0]
    phi_below = factor_matrix(spin_system, [0.0, below])[1, 0]

    assert phi_above == pytest.approx(exact_factor(spin_system, above), rel=1e-14, abs=0.0)
    assert abs(phi_above / analytic_limit(spin_system, above) - 1) > 1e-8
    assert phi_below == pytest.approx(analytic_limit(spin_system, below), rel=1e-14, abs=0.0)
    assert abs(phi_below / exact_factor(spin_system, below) - 1) > 1e-8


@pytest.mark.parametrize('exponent', [700.5, 705.0, 710.0, 1e4])
def test_exponents_above_700_give_exactly_zero(spin_system, exponent):
    """hbar*w/kT > 700 is treated as infinite: phi stays at its preallocated zero.

    Between 700 and about 709.8 expm1 is still finite, so a body that dropped
    the cap would return a tiny non-zero number there; exactly zero is the
    header's contract.
    """

    phi = factor_matrix(spin_system, energies_for(spin_system, [exponent]))

    assert phi[1, 0] == 0.0


@pytest.mark.parametrize('exponent', [-700.5, -1e4])
def test_large_negative_exponents_stay_in_the_normal_regime(spin_system, exponent):
    """The cap is one-sided: at hbar*w/kT < -700 expm1 is -1 and phi is I0*|w|^alpha, the pure emission rate."""

    w = energies_for(spin_system, [-exponent])[1]
    phi = factor_matrix(spin_system, [0.0, w])

    assert phi[0, 1] == pytest.approx(I0 * w**ALPHA, rel=1e-14, abs=0.0)


@pytest.mark.parametrize('alpha, expected', [(1, 'kT/hbar'), (2, 0.0), (3.5, 0.0)])
def test_the_zero_frequency_limit(spin_system, alpha, expected):
    """The diagonal, w=0: I0*kT/hbar for an Ohmic bath, zero for any super-Ohmic one.

    0^0 is 1 in both languages, which is what gives the Ohmic bath its finite
    zero-frequency limit; alpha need not be an integer.
    """

    phi = factor_matrix(spin_system, [0.0, 1e9], alpha=alpha)
    target = I0 / beta(spin_system) if expected == 'kT/hbar' else expected

    assert phi[0, 0] == pytest.approx(target, rel=1e-15, abs=0.0)
    assert phi[1, 1] == pytest.approx(target, rel=1e-15, abs=0.0)


# ---------------------------------------------------------------------------
# The two branches and the storage of the answer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('form', ['hilb', 'liouv'])
def test_the_diagonal_shortcut_agrees_with_the_general_branch(spin_system, form):
    """rlx_phonon(H) equals rlx_phonon(diag(E)) taken back through the eigenvectors of H.

    This is how pulsed_field uses the function, so the shortcut is not a
    special case but the main path; the two must be the same operator.
    """

    H, X = hamiltonian_and_coupling()
    E, V = np.linalg.eigh(H)
    XE = V.conj().T @ X @ V
    XE = (XE + XE.conj().T) / 2

    general = rlx_phonon(spin_system, H, X, I0, ALPHA, TEMPERATURE, form)
    shortcut = rlx_phonon(spin_system, np.diag(E), XE, I0, ALPHA, TEMPERATURE, form)

    if form == 'hilb':
        back = V @ shortcut @ V.conj().T
        np.testing.assert_allclose(back, general, rtol=0, atol=1e-13 * np.max(np.abs(general)))
    else:
        W = np.kron(V.conj(), V)
        back = W @ shortcut.toarray() @ W.conj().T
        np.testing.assert_allclose(back, general.toarray(), rtol=0, atol=1e-13 * np.max(np.abs(general.toarray())))


def stored_zero_diagonal(energies):
    """A sparse diagonal matrix that also STORES an explicit zero off the diagonal."""

    dim = len(energies)
    rows = list(range(dim)) + [0]
    cols = list(range(dim)) + [dim - 1]
    data = list(energies) + [0.0]
    return sps.csc_matrix((data, (rows, cols)), shape=(dim, dim))


@pytest.mark.parametrize('storage', ['dense', 'sparse', 'stored zero'])
def test_a_diagonal_hamiltonian_takes_the_shortcut_whatever_its_storage(spin_system, storage):
    """isdiag(H): a dense, a sparse, and a sparse-with-a-stored-zero diagonal H all take the shortcut.

    On a diagonal H the general branch reproduces the shortcut's numbers exactly
    (the eigenvectors are a permutation), so the branch is observable only
    through what MATLAB's storage rules make of a sparse X: speye*(X.*phi)*speye'
    is sparse, whereas V'*X*V on the general branch is full. MATLAB has no
    stored zeros, so the third H must count as diagonal too.
    """

    energies = [1e10, 0.0, 4e10]
    H = {
        'dense': np.diag(energies),
        'sparse': sps.diags(energies, format='csc'),
        'stored zero': stored_zero_diagonal(energies),
    }[storage]
    if storage == 'stored zero':
        assert H.nnz == 4, 'the fixture no longer stores the off-diagonal zero, so this proves nothing'
    X = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 2.0], [0.0, 2.0, 0.0]])

    R = rlx_phonon(spin_system, H, sps.csc_matrix(X), I0, ALPHA, TEMPERATURE, 'hilb')
    R_dense = rlx_phonon(spin_system, np.diag(energies), X, I0, ALPHA, TEMPERATURE, 'hilb')

    assert sps.issparse(R)
    np.testing.assert_array_equal(R.toarray(), R_dense)


def test_a_sparse_coupling_operator_gives_a_dense_answer_on_the_general_branch(spin_system):
    """V'*X*V with a full V is full in MATLAB whatever X is, and `rlx_phonon`'s answer is an ndarray."""

    H, X = hamiltonian_and_coupling()

    general = rlx_phonon(spin_system, H, sps.csc_matrix(X), I0, ALPHA, TEMPERATURE, 'hilb')

    assert isinstance(general, np.ndarray)
    np.testing.assert_allclose(
        general,
        rlx_phonon(spin_system, H, X, I0, ALPHA, TEMPERATURE, 'hilb'),
        rtol=0,
        atol=1e-13 * np.max(np.abs(general)),
    )


def test_a_complex_typed_diagonal_is_read_as_real(spin_system):
    """A Hermitian H stored complex has an exactly real diagonal, and `rlx_phonon` reads it as real.

    MATLAB does the same on this path. Measured on R2026a:
    H=complex(diag([0 1e10]),0) has isreal(H)=0, but E=full(diag(H)) has
    isreal(E)=1 and isreal(E-E.')=1, dense and sparse alike. numpy instead
    keeps the complex dtype through diag() and the subtraction, which would
    make the max(w,0) of the thermal factor a lexicographic complex comparison;
    np.real restores MATLAB's value. The answer must be the one the real-typed
    diagonal gives, to the bit.
    """

    energies = [0.0, 3e10, 7e10]
    X = np.ones((3, 3))

    real = rlx_phonon(spin_system, np.diag(energies), X, I0, ALPHA, TEMPERATURE, 'hilb')
    complex_typed = rlx_phonon(spin_system, np.diag(energies).astype(complex), X, I0, ALPHA, TEMPERATURE, 'hilb')

    np.testing.assert_array_equal(complex_typed, real)


def test_the_liouville_form_is_a_sparse_matrix(spin_system):
    """DIVERGENCE: 'liouv' always returns scipy csc, where MATLAB is full for a full X.

    The values are the same; the storage is chosen so that adding it to a
    sparse commutation superoperator stays a sparse matrix rather than
    becoming np.matrix.
    """

    H, X = hamiltonian_and_coupling()

    L = rlx_phonon(spin_system, H, X, I0, ALPHA, TEMPERATURE, 'liouv')

    assert sps.issparse(L)
    assert L.format == 'csc'
    assert L.shape == (DIM**2, DIM**2)


# ---------------------------------------------------------------------------
# grumble, rlx_phonon.m's consistency enforcement
# ---------------------------------------------------------------------------

H_MESSAGE = '^H must be a Hermitian matrix with finite elements\\.$'
X_MESSAGE = '^X must be a Hermitian matrix of the same dimension as H with finite elements\\.$'
I0_MESSAGE = '^I0 must be a non-negative real scalar\\.$'
ALPHA_MESSAGE = '^alpha must be a real scalar not smaller than 1\\.$'
T_MESSAGE = '^T must be a positive real scalar\\.$'
FORM_MESSAGE = "^form must be 'hilb' or 'liouv'\\.$"

GOOD_H = np.diag([0.0, 1e10])
GOOD_X = np.array([[0.0, 1.0], [1.0, 0.0]])


@pytest.mark.parametrize(
    'H, message',
    [
        (np.array([[0.0, 1.0], [2.0, 0.0]]), H_MESSAGE),
        (np.array([[0.0, 1e10], [np.nextafter(1e10, 2e10), 0.0]]), H_MESSAGE),
        (np.array([[1j, 0.0], [0.0, 0.0]]), H_MESSAGE),
        (np.array([[np.nan, 0.0], [0.0, 0.0]]), H_MESSAGE),
        (np.array([[np.inf, 0.0], [0.0, 0.0]]), H_MESSAGE),
        (np.ones((2, 3)), H_MESSAGE),
        (np.array([[True, False], [False, True]]), H_MESSAGE),
        ([[0.0, 0.0], [0.0, 0.0]], H_MESSAGE),
    ],
)
def test_bad_hamiltonians_are_refused(spin_system, H, message):
    """rlx_phonon.m's first check; ishermitian is EXACT equality in MATLAB, so a one-ulp skew is refused."""

    with pytest.raises(ValueError, match=message):
        rlx_phonon(spin_system, H, GOOD_X, I0, ALPHA, TEMPERATURE, 'hilb')


@pytest.mark.parametrize(
    'X',
    [
        np.array([[0.0, 1.0], [2.0, 0.0]]),
        np.array([[0.0, 1j], [1j, 0.0]]),
        np.eye(3),
        np.array([[np.inf, 0.0], [0.0, 0.0]]),
        sps.csc_matrix(np.array([[0.0, 1.0], [0.0, 0.0]])),
        'X',
    ],
)
def test_bad_coupling_operators_are_refused(spin_system, X):
    """rlx_phonon.m's second check, dense and sparse."""

    with pytest.raises(ValueError, match=X_MESSAGE):
        rlx_phonon(spin_system, GOOD_H, X, I0, ALPHA, TEMPERATURE, 'hilb')


@pytest.mark.parametrize('value', [-1e-30, 1j, 1 + 0j, np.inf, np.nan, np.array([1.0, 2.0]), True, '1', None])
def test_bad_prefactors_are_refused(spin_system, value):
    """rlx_phonon.m's third check. MATLAB's isreal is false for any complex-typed value, 1+0i included."""

    with pytest.raises(ValueError, match=I0_MESSAGE):
        rlx_phonon(spin_system, GOOD_H, GOOD_X, value, ALPHA, TEMPERATURE, 'hilb')


@pytest.mark.parametrize('value', [0.999, 0, -1, 2j, np.inf, np.array([2, 2]), False])
def test_bad_exponents_are_refused(spin_system, value):
    """rlx_phonon.m's fourth check: sub-Ohmic baths diverge at zero frequency and are not supported."""

    with pytest.raises(ValueError, match=ALPHA_MESSAGE):
        rlx_phonon(spin_system, GOOD_H, GOOD_X, I0, value, TEMPERATURE, 'hilb')


@pytest.mark.parametrize('value', [0, 0.0, -1.0, 1j, np.inf, np.array([1.0, 1.0]), True])
def test_bad_temperatures_are_refused(spin_system, value):
    """rlx_phonon.m's fifth check. Unlike create(), zero and negative temperatures are refused here."""

    with pytest.raises(ValueError, match=T_MESSAGE):
        rlx_phonon(spin_system, GOOD_H, GOOD_X, I0, ALPHA, value, 'hilb')


@pytest.mark.parametrize('form', ['Hilb', 'liouville', '', None, 1])
def test_bad_forms_are_refused(spin_system, form):
    """rlx_phonon.m's last check, and its message, with MATLAB's doubled quotes resolved."""

    with pytest.raises(ValueError, match=FORM_MESSAGE):
        rlx_phonon(spin_system, GOOD_H, GOOD_X, I0, ALPHA, TEMPERATURE, form)


@pytest.mark.parametrize(
    'I0_value, alpha_value, T_value',
    [
        (0, 1, 1),
        (np.float64(1e-20), np.int64(2), np.float32(4.2)),
        (np.array(1e-20), np.array(2.5), np.array(0.5)),
    ],
)
def test_real_scalars_of_every_spelling_are_accepted(spin_system, I0_value, alpha_value, T_value):
    """Python numbers, NumPy scalars and zero-dimensional arrays are all scalars; zero I0 is allowed.

    DIVERGENCE: MATLAB's isscalar is numel==1, so its 1x1 is a scalar; here a
    one-element array of one or more dimensions is refused (see the test
    below).
    """

    R = rlx_phonon(spin_system, GOOD_H, GOOD_X, I0_value, alpha_value, T_value, 'hilb')

    assert R.shape == (2, 2)
    assert np.all(np.isfinite(R))


@pytest.mark.parametrize(
    'I0_value, alpha_value, T_value, message',
    [
        (np.array([1e-20]), ALPHA, TEMPERATURE, I0_MESSAGE),
        (I0, np.array([[2.0]]), TEMPERATURE, ALPHA_MESSAGE),
        (I0, ALPHA, np.array([300.0]), T_MESSAGE),
    ],
)
def test_one_element_arrays_are_not_scalars(spin_system, I0_value, alpha_value, T_value, message):
    """DIVERGENCE: the scalar rule is ndim==0. MATLAB would take its 1x1 counterparts of these.

    The measured harm is for alpha only: a (1,1) alpha broadcasts the thermal
    factor of the small regime into two dimensions, and the masked assignment
    then raises a TypeError deep inside the function. A (1,) I0 or T would run
    cleanly (measured with a probe). They are refused all the
    same, so that one rule decides what a scalar is for every argument here and
    in pulsed_field.
    """

    with pytest.raises(ValueError, match=message):
        rlx_phonon(spin_system, GOOD_H, GOOD_X, I0_value, alpha_value, T_value, 'hilb')


def test_zero_coupling_strength_gives_a_zero_operator(spin_system):
    """I0 multiplies every term of every regime, so I0=0 switches the bath off exactly."""

    H, X = hamiltonian_and_coupling()

    assert not np.any(rlx_phonon(spin_system, H, X, 0.0, ALPHA, TEMPERATURE, 'hilb'))
    assert rlx_phonon(spin_system, H, X, 0.0, ALPHA, TEMPERATURE, 'liouv').count_nonzero() == 0
