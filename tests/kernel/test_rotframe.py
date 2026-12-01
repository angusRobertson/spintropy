"""Tests for kernel/rotframe.py.

Target: src/spintropy/kernel/rotframe.py

The Hilbert-space case of `rotframe.m` is `case {'zeeman-hilb','zeeman-wavef'}`,
and an `otherwise` arm raises `unknown formalism specification.`. Without a
terminal arm, a `zeeman-wavef` call would fall through with `T` unbound and
die inside `intrep(...)` with an `UnboundLocalError`. Both arms are pinned
below, and the wavefunction arm is pinned by more than its own existence: it
must produce the same Hamiltonian as `zeeman-hilb`, and that Hamiltonian must
be the analytic second-order Bloch-Siegert shift.

`grumble` refuses three more cases: the carrier-free
solid-effect components `se_dnp_h+`, `se_dnp_h-` and `se_dnp_h0`, `cavity`
beside `nmr` as an all-spin rotating set, and `spin-phonon` beside `esr`,
`deer` and `deer-zz` for electrons. They are pinned below with the .m's
messages anchored at both ends, together with the .m's order: all three
behind the `ischar(isotope)` test and ahead of the `spin(isotope)` lookup, and
all three ahead of the Hermiticity test.

The Hermiticity test is ishermitian's: H == H' element for element, false
for a matrix that is not square, and applied to a sparse operand as it is
stored, without a dense copy. MATLAB's rotframe.m refuses an asymmetry of
1e-17, and the tests below pin the verdicts it gave on the same matrices.
np.allclose's tolerance would accept such matrices, and np.allclose has no
sparse path; carrier() returns sparse above the small_matrix threshold.

Apart from the Hermiticity verdicts, nothing here has been compared against
MATLAB; the oracle `src/spintropy/tests/kernel/test_rotor_assume.py` is what is.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, carrier, hamiltonian, spin
from spintropy.kernel import rotframe as rotframe_module
from spintropy.kernel.rotframe import rotframe
from spintropy.kernel.utilities import intrep as intrep_module
from spintropy.tests.lib.test_spin_system import test_spin_system as quiet_spin_system

MAGNET = 14.1
GAMMA = spin('1H')[1]

# a spin-1/2 Zeeman Hamiltonian, for which the periods below are real periods
IZ = np.diag([0.5, -0.5])
IX = np.array([[0.0, 0.5], [0.5, 0.0]])
NUTATION = 2 * np.pi * 1e3

# the smallest tolerance set intrep and its propagator/clean_up chain read
TOLS = {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14}


def _spin_system(formalism):
    """The smallest spin_system rotframe and intrep read."""

    return {
        'bas': {'formalism': formalism},
        'inter': {'assumptions': 'labframe', 'magnet': MAGNET},
        'sys': {'output': 'hush'},
        'tols': dict(TOLS),
    }


@pytest.fixture
def captured_period(monkeypatch):
    """Replace intrep with a spy, so the period itself can be read back.

    The period is the whole of rotframe's own arithmetic; everything after it
    belongs to intrep, which has its own tests.
    """

    seen = {}

    def spy_intrep(spin_system, H0, H, T, order):
        seen['T'] = T
        seen['order'] = order
        return H

    monkeypatch.setattr(rotframe_module, 'intrep', spy_intrep)
    return seen


# --------------------------------------------------------------------------
# the period switch, and its otherwise arm
# --------------------------------------------------------------------------


@pytest.mark.parametrize('formalism', ['zeeman-liouv', 'sphten-liouv'])
def test_the_liouville_formalisms_take_the_two_pi_period(formalism, captured_period):
    """T = -2*pi/(gamma*B0) in Liouville space."""

    H0 = GAMMA * MAGNET * IZ
    rotframe(_spin_system(formalism), H0, H0, '1H', 2)
    assert captured_period['T'] == pytest.approx(-2 * np.pi / (GAMMA * MAGNET), rel=1e-14)


@pytest.mark.parametrize('formalism', ['zeeman-hilb', 'zeeman-wavef'])
def test_the_hilbert_formalisms_take_the_four_pi_period(formalism, captured_period):
    """T = -4*pi/(gamma*B0) in Hilbert space, wavefunctions included."""

    H0 = GAMMA * MAGNET * IZ
    rotframe(_spin_system(formalism), H0, H0, '1H', 2)
    assert captured_period['T'] == pytest.approx(-4 * np.pi / (GAMMA * MAGNET), rel=1e-14)


def test_the_wavefunction_arm_no_longer_falls_through(captured_period):
    """The zeeman-wavef arm sets T, where a fall-through would end in an UnboundLocalError."""

    H0 = GAMMA * MAGNET * IZ
    rotframe(_spin_system('zeeman-wavef'), H0, H0, '1H', 2)
    assert 'T' in captured_period


def test_an_unrecognised_formalism_is_refused_rather_than_crashing(captured_period):
    """The otherwise arm upstream added, with the .m's own words."""

    H0 = GAMMA * MAGNET * IZ
    with pytest.raises(ValueError, match=r'^unknown formalism specification\.$'):
        rotframe(_spin_system('no-such-formalism'), H0, H0, '1H', 2)
    assert 'T' not in captured_period


# --------------------------------------------------------------------------
# the intrep call -- the transformation itself, end to end through the real intrep
# --------------------------------------------------------------------------


def test_zeeman_wavef_reproduces_zeeman_hilb_exactly():
    """The two Hilbert-space formalisms share one period, hence one answer."""

    H0 = GAMMA * MAGNET * IZ
    H = H0 + NUTATION * IX
    hilb = np.asarray(rotframe(_spin_system('zeeman-hilb'), H0, H, '1H', 2))
    wavef = np.asarray(rotframe(_spin_system('zeeman-wavef'), H0, H, '1H', 2))
    assert np.array_equal(hilb, wavef)


def test_the_second_order_transform_is_the_bloch_siegert_shift():
    """An analytic identity, so the test does not merely echo rotframe().

    A transverse field of nutation frequency w1 under a carrier w0 = gamma*B0
    shifts the Zeeman term by w1^2/(2*w0) at second order in perturbation
    theory, so Hr must be that multiple of Iz.
    """

    H0 = GAMMA * MAGNET * IZ
    H = H0 + NUTATION * IX
    Hr = np.asarray(rotframe(_spin_system('zeeman-wavef'), H0, H, '1H', 2))
    expected = (NUTATION**2 / (2 * GAMMA * MAGNET)) * IZ
    assert np.max(np.abs(Hr - expected)) < 1e-3 * np.max(np.abs(expected))


# --------------------------------------------------------------------------
# grumble, whose strings are the .m's byte for byte
# --------------------------------------------------------------------------


def test_a_non_string_isotope_is_refused():
    """The .m's ischar(isotope) message carries no full stop, and neither does rotframe()'s."""

    H0 = GAMMA * MAGNET * IZ
    with pytest.raises(ValueError, match=r'^isotope must be a character string$'):
        rotframe(_spin_system('zeeman-hilb'), H0, H0, 42, 2)


def test_a_missing_assumption_set_is_refused():
    """The isfield(spin_system.inter,'assumptions') test."""

    spin_system = _spin_system('zeeman-hilb')
    del spin_system['inter']['assumptions']
    H0 = GAMMA * MAGNET * IZ
    with pytest.raises(ValueError, match=r'assumption information is missing'):
        rotframe(spin_system, H0, H0, '1H', 2)


@pytest.mark.parametrize(
    'assumption,isotope,message',
    [
        ('nmr', '1H', r'^all spins are already in the rotating frame\.$'),
        ('nmr', 'E', r'^all spins are already in the rotating frame\.$'),
        ('cavity', '1H', r'^all spins are already in the rotating frame\.$'),
        ('cavity', 'E', r'^all spins are already in the rotating frame\.$'),
        ('esr', 'E', r'^electrons are already in the rotating frame\.$'),
        ('deer', 'E', r'^electrons are already in the rotating frame\.$'),
        ('deer-zz', 'E', r'^electrons are already in the rotating frame\.$'),
        ('spin-phonon', 'E', r'^electrons are already in the rotating frame\.$'),
        ('spin-phonon', 'E8', r'^electrons are already in the rotating frame\.$'),
        ('qnmr', '1H', r'^spin 1/2 nuclei are already in the rotating frame\.$'),
    ],
)
def test_spins_already_in_the_rotating_frame_are_refused(assumption, isotope, message):
    """The already-rotating refusals of grumble, cavity and spin-phonon among them.

    'E8' is refused because the .m tests isotope(1)=='E', the first
    character, not the whole name.
    """

    spin_system = _spin_system('zeeman-hilb')
    spin_system['inter']['assumptions'] = assumption
    H0 = GAMMA * MAGNET * IZ
    with pytest.raises(ValueError, match=message):
        rotframe(spin_system, H0, H0, isotope, 2)


@pytest.mark.parametrize('isotope', ['E', '1H'])
@pytest.mark.parametrize('component', ['se_dnp_h+', 'se_dnp_h-', 'se_dnp_h0'])
def test_solid_effect_components_are_refused(component, isotope):
    """Carrier-free solid-effect components are not laboratory Hamiltonians H0+H1."""

    spin_system = _spin_system('zeeman-hilb')
    spin_system['inter']['assumptions'] = component
    H0 = GAMMA * MAGNET * IZ
    with pytest.raises(
        ValueError, match=r'^numerical frames for solid-effect Hamiltonian components are not implemented\.$'
    ):
        rotframe(spin_system, H0, H0, isotope, 2)


def test_the_solid_effect_refusal_precedes_the_hermiticity_test():
    """In the .m the solid-effect test comes before ishermitian, so it wins."""

    spin_system = _spin_system('zeeman-hilb')
    spin_system['inter']['assumptions'] = 'se_dnp_h0'
    H0 = GAMMA * MAGNET * IZ
    H = np.array([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(
        ValueError, match=r'^numerical frames for solid-effect Hamiltonian components are not implemented\.$'
    ):
        rotframe(spin_system, H0, H, '1H', 2)


@pytest.mark.parametrize('operands', ['non-hermitian', 'sparse'])
@pytest.mark.parametrize(
    'assumption,isotope,message',
    [
        ('cavity', '1H', r'^all spins are already in the rotating frame\.$'),
        ('cavity', 'E', r'^all spins are already in the rotating frame\.$'),
        ('spin-phonon', 'E', r'^electrons are already in the rotating frame\.$'),
    ],
)
def test_the_cavity_and_spin_phonon_refusals_precede_the_hermiticity_test(assumption, isotope, message, operands):
    """In the .m, grumble refuses these before ishermitian, so a refused request never reaches it.

    Each operand pair fails the Hermiticity test: a dense non-Hermitian H,
    and a sparse non-Hermitian H beside a sparse carrier, which is the
    storage device() hands over under cavity. The premise checks that each
    pair does fail the test under labframe, which refuses nothing. A sparse
    pair gets the .m's message, as a dense pair does, where np.allclose would
    raise NotImplementedError.
    """

    H0 = GAMMA * MAGNET * IZ
    H = np.array([[0.0, 1.0], [0.0, 0.0]])
    if operands == 'sparse':
        H0 = sps.csc_matrix(H0)
        H = sps.csc_matrix(H)

    # The premise: under labframe the pair reaches the Hermiticity test and fails it
    with pytest.raises(ValueError, match=r'^both H and C must be Hermitian\.$'):
        rotframe(_spin_system('zeeman-hilb'), H0, H, isotope, 2)

    spin_system = _spin_system('zeeman-hilb')
    spin_system['inter']['assumptions'] = assumption
    with pytest.raises(ValueError, match=message):
        rotframe(spin_system, H0, H, isotope, 2)


@pytest.mark.parametrize(
    'assumption,isotope,message',
    [
        ('se_dnp_h0', 'Xx', r'^numerical frames for solid-effect Hamiltonian components are not implemented\.$'),
        ('cavity', 'Xx', r'^all spins are already in the rotating frame\.$'),
        ('spin-phonon', 'Ex', r'^electrons are already in the rotating frame\.$'),
    ],
)
def test_the_new_refusals_precede_the_isotope_lookup(assumption, isotope, message):
    """In the .m all three of these refusals come before [~,mult]=spin(isotope).

    'Xx' and 'Ex' are not isotopes, so the lookup would win if it came first.
    'Ex' still starts with 'E', which is all the electron refusal reads.
    """

    # The premise: the lookup itself refuses both names
    with pytest.raises(ValueError, match=r'unknown isotope'):
        spin(isotope)

    spin_system = _spin_system('zeeman-hilb')
    spin_system['inter']['assumptions'] = assumption
    H0 = GAMMA * MAGNET * IZ
    with pytest.raises(ValueError, match=message):
        rotframe(spin_system, H0, H0, isotope, 2)


@pytest.mark.parametrize(
    'assumption,message',
    [
        ('se_dnp_h0', r'^numerical frames for solid-effect Hamiltonian components are not implemented\.$'),
        ('cavity', r'^all spins are already in the rotating frame\.$'),
        ('spin-phonon', r'^electrons are already in the rotating frame\.$'),
    ],
)
def test_the_new_refusals_follow_the_character_string_test(assumption, message):
    """In the .m, ischar(isotope) is grumble's first test and all three of these refusals come after it.

    ['E'] is not a character string, and its first element is 'E', so an
    electron refusal that ran first would fire on it as well.
    """

    H0 = GAMMA * MAGNET * IZ

    # The premise: the character string 'E' reaches the refusal under test
    spin_system = _spin_system('zeeman-hilb')
    spin_system['inter']['assumptions'] = assumption
    with pytest.raises(ValueError, match=message):
        rotframe(spin_system, H0, H0, 'E', 2)

    spin_system = _spin_system('zeeman-hilb')
    spin_system['inter']['assumptions'] = assumption
    with pytest.raises(ValueError, match=r'^isotope must be a character string$'):
        rotframe(spin_system, H0, H0, ['E'], 2)


@pytest.mark.parametrize('assumption', ['esr', 'deer', 'deer-zz', 'spin-phonon'])
def test_nuclei_under_electron_only_sets_reach_the_transformation(assumption, captured_period):
    """Only electrons rotate under these sets, so a nuclear frame is still computed."""

    spin_system = _spin_system('zeeman-hilb')
    spin_system['inter']['assumptions'] = assumption
    H0 = GAMMA * MAGNET * IZ
    rotframe(spin_system, H0, H0, '1H', 2)
    assert captured_period['T'] == pytest.approx(-4 * np.pi / (GAMMA * MAGNET), rel=1e-14)


def test_a_non_hermitian_hamiltonian_is_refused():
    """The ishermitian test says 'C' where the argument is called H0; rotframe() matches."""

    H0 = GAMMA * MAGNET * IZ
    H = np.array([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match=r'^both H and C must be Hermitian\.$'):
        rotframe(_spin_system('zeeman-hilb'), H0, H, '1H', 2)


@pytest.mark.parametrize('order', [-1, 1.5, complex(2.0, 0.0), complex(2.0, 1.0)])
def test_a_bad_order_is_refused(order):
    """The order test. A complex order is caught by isrealobj, MATLAB's isreal."""

    H0 = GAMMA * MAGNET * IZ
    with pytest.raises(ValueError, match=r'^order must be a non-negative real integer\.$'):
        rotframe(_spin_system('zeeman-hilb'), H0, H0, '1H', order)


def test_an_infinite_order_is_accepted(captured_period):
    """The order test exempts inf from the integrality test."""

    H0 = GAMMA * MAGNET * IZ
    rotframe(_spin_system('zeeman-hilb'), H0, H0, '1H', np.inf)
    assert np.isinf(captured_period['order'])


# --------------------------------------------------------------------------
# the Hermiticity test, exact as ishermitian is, on dense and sparse operands
# --------------------------------------------------------------------------

# every storage the Hermiticity test may be handed
STORAGES = {
    'csr_matrix': sps.csr_matrix,
    'csc_matrix': sps.csc_matrix,
    'coo_matrix': sps.coo_matrix,
    'csr_array': sps.csr_array,
    'csc_array': sps.csc_array,
    'ndarray': lambda matrix: matrix.toarray(),
    'numpy.matrix': lambda matrix: np.asmatrix(matrix.toarray()),
}


class _UndensifiableCSR(sps.csr_matrix):
    """A csr_matrix that fails the test if anything converts it to a dense array."""

    def toarray(self, order=None, out=None):
        raise AssertionError('a sparse operand was converted to a dense array')

    def todense(self, order=None, out=None):
        raise AssertionError('a sparse operand was converted to a dense array')


def _hermiticity_cases():
    """Square sparse matrices that are and are not exactly Hermitian, inside and outside np.allclose's tolerance."""

    rng = np.random.default_rng(20261027)
    dim = 6

    # An exactly Hermitian base with a coupled pair at (1, 3) and an empty pair at (0, 5)
    base = rng.standard_normal((dim, dim)) * (rng.random((dim, dim)) < 0.5)
    base = base + 1j * rng.standard_normal((dim, dim)) * (rng.random((dim, dim)) < 0.5)
    base[1, 3], base[3, 1] = 0.7 + 0.2j, 0.0
    base[0, 5], base[5, 0] = 0.0, 0.0
    base = base + base.conj().T

    # Hermitian exactly, Hermitian to rounding, and neither
    unitary, _ = np.linalg.qr(rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim)))
    cases = {
        'real symmetric': base.real,
        'complex hermitian': base,
        'hermitian to rounding': unitary @ np.diag(rng.standard_normal(dim)) @ unitary.conj().T,
        'not hermitian': rng.standard_normal((dim, dim)),
        'all zero': np.zeros((dim, dim)),
    }

    # One entry moved off its partner by a multiple of atol + rtol*|partner|
    partner = np.conj(base[3, 1])
    for multiple in (0.5, 0.999999, 1.0, 1.000001, 2.0):
        moved = base.copy()
        moved[1, 3] = partner + multiple * (1e-8 + 1e-5 * abs(partner)) * np.exp(0.3j)
        cases[f'moved by {multiple} tolerances'] = moved

    # One entry whose partner is not stored at all
    for magnitude in (0.5e-8, 1e-8, 1.000001e-8, 2e-8, 1.0):
        lone = base.copy()
        lone[0, 5] = magnitude
        cases[f'lone entry of {magnitude}'] = lone

    # Entries that are not finite
    for name, position, value, mirror_value in (
        ('nan on the diagonal', (2, 2), np.nan, None),
        ('nan off the diagonal', (1, 3), np.nan, None),
        ('infinite symmetric pair', (1, 3), np.inf, np.inf),
        ('infinite hermitian pair', (1, 3), complex(np.inf, 1.0), complex(np.inf, -1.0)),
        ('infinite diagonal', (4, 4), np.inf, None),
        ('infinite against finite', (1, 3), np.inf, None),
        ('lone infinite entry', (0, 5), np.inf, None),
    ):
        unusual = base.copy()
        unusual[position] = value
        if mirror_value is not None:
            unusual[position[::-1]] = mirror_value
        cases[name] = unusual

    # Sparse storage of every dense case drops its zeros
    cases = {name: sps.coo_matrix(matrix) for name, matrix in cases.items()}

    # Stored entries a dense array cannot show: an explicit zero, and duplicates
    cases['explicit zero without a partner'] = sps.coo_matrix(([0.0, 1.0], ([2, 0], [4, 0])), shape=(dim, dim))
    cases['duplicates that sum to a symmetric pair'] = sps.coo_matrix(
        ([0.5, 0.5, 1.0], ([0, 0, 1], [1, 1, 0])), shape=(2, 2)
    )
    cases['duplicates that cancel'] = sps.coo_matrix(([1.0, -1.0], ([0, 0], [1, 1])), shape=(2, 2))
    cases['integer symmetric'] = sps.coo_matrix(np.array([[1, 2], [2, 3]]))
    cases['integer not symmetric'] = sps.coo_matrix(np.array([[1, 2], [3, 4]]))
    return cases


def _accepted_by_the_hermiticity_test(matrix, slot):
    """True if rotframe's grumble lets the matrix through in this slot, False if it refuses it as not Hermitian."""

    hermitian_partner = GAMMA * MAGNET * IZ
    if slot == 'H0':
        H0, H = matrix, hermitian_partner
    else:
        H0, H = hermitian_partner, matrix
    try:
        rotframe_module._grumble(_spin_system('zeeman-hilb'), H0, H, '1H', 2)
    except ValueError as error:
        if str(error) != 'both H and C must be Hermitian.':
            raise
        return False
    return True


@pytest.mark.parametrize('slot', ['H', 'H0'])
@pytest.mark.parametrize('storage', list(STORAGES))
def test_every_storage_reaches_the_exact_verdict_of_its_dense_copy(storage, slot):
    """ishermitian is H == H' element for element, so a matrix Hermitian only to rounding is refused.

    np.allclose's tolerance would accept the matrix Hermitian to rounding, the
    entries moved by less than one tolerance and the lone entries up to 1e-8;
    the exact test refuses all of them, in every storage. NaN equals nothing,
    so it is refused, and an infinite entry equal to its mirror is accepted.
    """

    disagreements = []
    verdicts = {}
    for name, case in _hermiticity_cases().items():
        dense_copy = case.toarray()
        expected = bool(np.array_equal(dense_copy, dense_copy.conj().T))
        accepted = _accepted_by_the_hermiticity_test(STORAGES[storage](case), slot)
        verdicts[name] = accepted
        if accepted != expected:
            disagreements.append((name, expected, accepted))
    assert disagreements == []

    # Exactly Hermitian matrices are accepted, infinite entries equal to their mirrors included
    assert verdicts['real symmetric'] and verdicts['complex hermitian'] and verdicts['all zero']
    assert verdicts['infinite symmetric pair'] and verdicts['infinite hermitian pair'] and verdicts['infinite diagonal']

    # What np.allclose's tolerance accepted is refused, down to a lone entry of 5e-9
    assert not verdicts['hermitian to rounding'] and not verdicts['moved by 0.5 tolerances']
    assert not verdicts['lone entry of 5e-09'] and not verdicts['lone entry of 1e-08']
    assert not verdicts['not hermitian'] and not verdicts['nan on the diagonal']


# 2x2 matrices and the verdicts MATLAB's rotframe.m gave on them, in both slots
MATLAB_VERDICTS = {
    'real, 1e-17 above the diagonal': (np.array([[1.0, 1e-17], [0.0, 1.0]]), False),
    'complex, 1e-17i above the diagonal': (np.array([[1.0, 1.0 + 1e-17j], [1.0, 1.0]]), False),
    'complex, 1e-17i on the diagonal': (np.array([[1.0 + 1e-17j, 0.0], [0.0, 1.0]]), False),
    'real, one ulp above the diagonal': (np.array([[1.0, 1.0 + np.finfo(float).eps], [1.0, 1.0]]), False),
    'complex hermitian': (np.array([[1.0, 2.0 + 3.0j], [2.0 - 3.0j, 4.0]]), True),
    'real symmetric': (np.array([[1.0, 2.0], [2.0, 4.0]]), True),
}


@pytest.mark.parametrize('slot', ['H', 'H0'])
@pytest.mark.parametrize('storage', list(STORAGES))
def test_the_hermiticity_test_gives_the_verdicts_matlab_gave(storage, slot):
    """MATLAB R2025b's rotframe.m refused an asymmetry of 1e-17, real or imaginary, dense or sparse, in either slot.

    It was given the first three matrices and the complex Hermitian one dense
    and sparse, and the other two dense. np.allclose's tolerance accepted all
    four that MATLAB refused.
    """

    verdicts = {
        name: _accepted_by_the_hermiticity_test(STORAGES[storage](sps.coo_matrix(matrix)), slot)
        for name, (matrix, _) in MATLAB_VERDICTS.items()
    }
    assert verdicts == {name: expected for name, (_, expected) in MATLAB_VERDICTS.items()}


@pytest.mark.parametrize('slot', ['H', 'H0'])
@pytest.mark.parametrize('storage', ['ndarray', 'numpy.matrix', 'csr_matrix', 'csc_array'])
def test_an_operand_that_is_not_square_is_refused_with_the_m_message(storage, slot):
    """ishermitian is false for a matrix that is not square, dense or sparse, so the .m refuses it with its message.

    While the test applied np.allclose, numpy's broadcasting error or scipy's
    inconsistent shapes error came out instead.
    """

    not_square = STORAGES[storage](sps.coo_matrix(np.ones((2, 3))))
    assert not _accepted_by_the_hermiticity_test(not_square, slot)


@pytest.mark.parametrize('slot', ['H', 'H0'])
@pytest.mark.parametrize(
    'operand',
    [np.array(5.0), np.array([1.0, 2.0, 3.0]), sps.coo_array(np.array([1.0, 2.0, 3.0]))],
    ids=['0-d ndarray', '1-d ndarray', '1-d coo_array'],
)
def test_an_operand_that_is_not_two_dimensional_is_refused_with_the_m_message(operand, slot):
    """A vector is a matrix that is not square, so ishermitian is false and the .m refuses it with its message.

    MATLAB R2025b's rotframe.m refused [1 2 3] and [1;2;3] in either slot. A
    MATLAB value has at least two dimensions, so numpy's 0-d and 1-d arrays have
    no MATLAB counterpart; they are refused as expmint refuses an operand that
    is not 2-D.
    """

    assert not _accepted_by_the_hermiticity_test(operand, slot)


@pytest.mark.parametrize('slot', ['H', 'H0'])
def test_dia_operands_reach_a_verdict(slot):
    """ishermitian takes any sparse storage; scipy broadcasts some DIA subtractions, which must not raise here."""

    assert _accepted_by_the_hermiticity_test(sps.dia_matrix((6, 6)), slot)
    assert _accepted_by_the_hermiticity_test(sps.dia_matrix(np.diag([1.0, 2.0, 0.0])), slot)
    assert not _accepted_by_the_hermiticity_test(sps.dia_matrix(np.array([[1.0, 2.0], [0.0, 1.0]])), slot)


@pytest.mark.parametrize('slot', ['H', 'H0'])
def test_the_hermiticity_test_never_densifies_a_sparse_operand(slot):
    """ishermitian works on the stored entries, and so must rotframe(), at any dimension."""

    hermitian = _UndensifiableCSR(sps.csr_matrix(np.array([[1.0, 2.0 - 1.0j], [2.0 + 1.0j, -3.0]])))
    not_hermitian = _UndensifiableCSR(sps.csr_matrix(np.array([[1.0, 2.0], [0.0, -3.0]])))

    # The premise: the stand-in refuses to become dense
    with pytest.raises(AssertionError, match='converted to a dense array'):
        hermitian.toarray()

    assert _accepted_by_the_hermiticity_test(hermitian, slot)
    assert not _accepted_by_the_hermiticity_test(not_hermitian, slot)


def test_a_sparse_non_hermitian_hamiltonian_is_refused():
    """The sparse twin of the dense refusal above, with the same message."""

    H0 = sps.csc_matrix(GAMMA * MAGNET * IZ)
    H = sps.csc_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    with pytest.raises(ValueError, match=r'^both H and C must be Hermitian\.$'):
        rotframe(_spin_system('zeeman-hilb'), H0, H, '1H', 2)


def _four_coupled_protons():
    """Four coupled protons in Liouville space under labframe, with the carrier and Hamiltonian the kernel builds.

    Four protons in Liouville space have 256 states, above the default
    small_matrix of 200, so the kernel stores both operands sparse.
    """

    sys = {'magnet': MAGNET, 'isotopes': ['1H', '1H', '1H', '1H']}
    inter = {
        'zeeman': {'scalar': [1.0, 2.5, 4.0, 7.0]},
        'coupling': {
            'scalar': [
                [None, 7.0, None, None],
                [None, None, 5.0, None],
                [None, None, None, 10.0],
                [None, None, None, None],
            ]
        },
    }
    bas = {'formalism': 'zeeman-liouv', 'approximation': 'none'}
    spin_system = assume(quiet_spin_system(sys, inter, bas), 'labframe')
    H, _ = hamiltonian(spin_system)
    C = carrier(spin_system, '1H')
    return spin_system, C, H


def test_a_sparse_carrier_from_the_kernel_is_transformed_as_its_dense_copy_is():
    """The production path: above small_matrix, carrier() and hamiltonian() return sparse operands.

    Four protons in Liouville space have 256 states, above the default
    small_matrix of 200, so the kernel stores both operands sparse. The rotating frame
    Hamiltonian must not depend on that storage.
    """

    spin_system, C, H = _four_coupled_protons()

    # The premise: the kernel stores both operands sparse at this size
    assert C.shape == (256, 256)
    assert sps.issparse(C) and sps.issparse(H)

    from_sparse = rotframe(spin_system, C, H, '1H', 2)
    from_dense = rotframe(spin_system, C.toarray(), H.toarray(), '1H', 2)
    from_sparse = from_sparse.toarray() if sps.issparse(from_sparse) else np.asarray(from_sparse)
    from_dense = from_dense.toarray() if sps.issparse(from_dense) else np.asarray(from_dense)
    assert np.max(np.abs(from_dense)) > 0
    assert np.max(np.abs(from_sparse - from_dense)) <= 1e-8 * np.max(np.abs(from_dense))


# --------------------------------------------------------------------------
# sparse operands, pinned by identities rather than by rotframe()'s dense path
# --------------------------------------------------------------------------

# 2**22 states: one dense complex128 copy of an operand would take 2**48 bytes,
# 256 TiB, more than a 64-bit process can map, so a densify anywhere on the way
# raises MemoryError at once, whichever conversion makes it
HUGE_DIMENSION = 2**22

# entries that make an operand non-Hermitian: the first two under np.allclose's tolerance as well,
# the last two under an exact test only, as ishermitian is
NON_HERMITIAN_ENTRIES = {
    'a lone entry': ([1.0], ([0], [1])),
    'a complex symmetric pair': ([0.5j, 0.5j], ([0, 1], [1, 0])),
    'a lone entry of 1e-17': ([1e-17], ([0], [1])),
    'an imaginary 1e-17 on the diagonal': ([1e-17j], ([2], [2])),
}


def _huge_carrier_and_hamiltonian():
    """Exactly Hermitian sparse operands that only their stored entries can describe.

    The carrier is diagonal. The Hamiltonian adds diagonal offsets and a
    Hermitian pair of corner entries, a perturbation far smaller than the
    carrier, so the order 0 shortcut applies to it.
    """

    # A diagonal carrier
    states = np.arange(HUGE_DIMENSION)
    C = sps.diags((1.0 + states % 5).astype(complex), format='csr')
    # A perturbation of diagonal offsets and one Hermitian pair of corner entries
    offsets = sps.diags(1e-3 * (states % 3), format='csr')
    corner = 0.01 + 0.02j
    corners = sps.csr_matrix(
        ([corner, np.conj(corner)], ([0, HUGE_DIMENSION - 1], [HUGE_DIMENSION - 1, 0])), shape=C.shape
    )
    return C, C + offsets + corners


@pytest.fixture
def unit_propagator(monkeypatch):
    """Replace intrep's propagator with the unity exp(-i*H0*T) is at a period; the period check itself still runs."""

    seen = []

    def propagator_at_a_period(spin_system, generator, timestep):
        seen.append(generator.shape)
        return sps.identity(generator.shape[0], dtype=complex, format='csr')

    monkeypatch.setattr(intrep_module, 'propagator', propagator_at_a_period)
    return seen


@pytest.fixture
def unreachable_propagator(monkeypatch):
    """Replace intrep's propagator with one that fails the test: in the .m a refused operand never reaches it."""

    def propagator_after_a_refusal(spin_system, generator, timestep):
        raise AssertionError('a non-Hermitian operand got past both Hermiticity tests')

    monkeypatch.setattr(intrep_module, 'propagator', propagator_after_a_refusal)


@pytest.mark.parametrize('order', [1, 2, 3])
def test_a_homonuclear_frame_from_sparse_kernel_operands_is_the_secular_hamiltonian(order):
    """An identity of the transformation, so the expected answer does not come from rotframe().

    In an isotropic liquid every term of a homonuclear lab frame Hamiltonian,
    the chemical shifts and the scalar couplings, commutes with the carrier.
    The interaction representation then leaves H - C as it is, at every order
    of the series. The operands are the sparse ones the kernel hands rotframe
    above small_matrix, which rotframe's Hermiticity test reads as stored.
    """

    spin_system, C, H = _four_coupled_protons()
    secular = H - C

    # The premise: the kernel stores both operands sparse at this size
    assert sps.issparse(C) and sps.issparse(H) and C.shape == (256, 256)

    # The premise: both are exactly Hermitian, so an exact test and a tolerant one give the same verdict
    assert abs(C - C.conj().T).max() == 0 and abs(H - H.conj().T).max() == 0

    # The premise: the identity applies, because H - C commutes with C
    assert abs(C @ secular - secular @ C).max() <= 1e-12 * abs(C).max() * abs(secular).max()

    # The rotating frame Hamiltonian at this order must be H - C
    Hr = rotframe(spin_system, C, H, '1H', order)
    Hr = Hr.toarray() if sps.issparse(Hr) else np.asarray(Hr)
    expected = secular.toarray()
    assert np.max(np.abs(expected)) > 0
    assert np.max(np.abs(Hr - expected)) <= 1e-6 * np.max(np.abs(expected))


def test_operands_too_big_to_densify_are_transformed(unit_propagator):
    """ishermitian reads its operand as stored, so rotframe() must, at any dimension.

    One dense copy of a production-size operand cannot be allocated: at
    164,635 states it is 404 GiB. Here it would be 256 TiB, which no allocator
    grants, so the Hermiticity tests, the period check and the order 0
    shortcut H - C must all work on the stored entries.
    """

    # The order 0 shortcut, reached through both Hermiticity tests and the period check
    C, H = _huge_carrier_and_hamiltonian()
    Hr = rotframe(_spin_system('zeeman-hilb'), C, H, '1H', 0)
    expected = H - C
    assert unit_propagator == [C.shape]
    assert sps.issparse(Hr) and Hr.shape == C.shape
    assert abs(expected).max() > 0
    assert abs(Hr - expected).max() <= 1e-12 * abs(expected).max()


@pytest.mark.parametrize('slot', ['H', 'H0'])
@pytest.mark.parametrize('entries', list(NON_HERMITIAN_ENTRIES))
def test_a_non_hermitian_operand_too_big_to_densify_is_refused_with_the_m_message(
    entries, slot, unreachable_propagator
):
    """The refusal of ishermitian, at a size where only the stored entries can be read.

    A complex symmetric pair equals its transpose and not its conjugate
    transpose, so only a test that conjugates the mirrored entry refuses it.
    An asymmetry of 1e-17 is refused only by an exact test, as rotframe.m
    refuses it.
    """

    # Add the non-Hermitian entries to the operand in the slot under test
    C, H = _huge_carrier_and_hamiltonian()
    values, positions = NON_HERMITIAN_ENTRIES[entries]
    extra = sps.csr_matrix((values, positions), shape=C.shape)
    if slot == 'H0':
        C = C + extra
    else:
        H = H + extra

    # The premise: the entries are still stored, not lost to rounding
    assert (C != C.conj().T).nnz > 0 or (H != H.conj().T).nnz > 0

    # The .m's refusal, before the propagator is reached
    with pytest.raises(ValueError, match=r'^both H and C must be Hermitian\.$'):
        rotframe(_spin_system('zeeman-hilb'), C, H, '1H', 0)


# --------------------------------------------------------------------------
# the exact test at its limits: MATLAB's own verdicts, and the (A + A')/2 identity
# --------------------------------------------------------------------------

# the smallest positive double, a subnormal
SMALLEST_SUBNORMAL = np.nextafter(0.0, 1.0)

# matrices at the limits of an exact test, and the verdict MATLAB R2025b gave on each; ishermitian, rotframe.m
# and intrep.m agreed on every one, dense and sparse, with the matrix in the H slot and in the H0 slot
MATLAB_LIMIT_VERDICTS = {
    'subnormal imaginary on the diagonal': ([[complex(1.0, SMALLEST_SUBNORMAL), 0.0], [0.0, 1.0]], False),
    'one ulp on an off-diagonal real part': ([[1.0, complex(np.nextafter(2.0, 3.0), 3.0)], [2.0 - 3.0j, 4.0]], False),
    'one ulp on an off-diagonal imaginary part': (
        [[1.0, complex(2.0, np.nextafter(3.0, 4.0))], [2.0 - 3.0j, 4.0]],
        False,
    ),
    'complex symmetric': ([[1.0, 2.0 + 3.0j], [2.0 + 3.0j, 4.0]], False),
    'nan on the diagonal': ([[np.nan, 0.0], [0.0, 1.0]], False),
    'nan symmetric pair': ([[1.0, np.nan], [np.nan, 1.0]], False),
    'infinite symmetric pair': ([[1.0, np.inf], [np.inf, 1.0]], True),
    'infinite diagonal': ([[np.inf, 0.0], [0.0, 1.0]], True),
    'infinite hermitian pair': ([[1.0, complex(np.inf, 1.0)], [complex(np.inf, -1.0), 1.0]], True),
    'negative zero imaginary on the diagonal': ([[complex(1.0, -0.0), 0.0], [0.0, 1.0]], True),
}


@pytest.mark.parametrize('slot', ['H', 'H0'])
@pytest.mark.parametrize('storage', list(STORAGES))
def test_the_hermiticity_test_gives_matlabs_verdicts_at_the_limits_of_exactness(storage, slot):
    """ishermitian compares entries exactly: MATLAB R2025b refused an asymmetry of one subnormal and of one ulp.

    The smallest asymmetry a double can carry, an imaginary part of 4.9e-324
    on the diagonal, was refused by ishermitian, rotframe.m and intrep.m, and
    so was one ulp on either part of an off-diagonal entry. A tolerance accepts
    the subnormal one unless the tolerance is smaller than the distance between
    that entry and its conjugate, twice the smallest subnormal. NaN equals
    nothing, so it was refused; an infinite entry equal to its mirror was
    accepted.
    """

    # The premise: the departures are the smallest a double allows, and survive sparse storage
    subnormal = sps.coo_matrix(np.array(MATLAB_LIMIT_VERDICTS['subnormal imaginary on the diagonal'][0]))
    assert subnormal.toarray()[0, 0].imag == SMALLEST_SUBNORMAL > 0
    assert np.nextafter(2.0, 3.0) - 2.0 == np.spacing(2.0) and np.nextafter(3.0, 4.0) - 3.0 == np.spacing(3.0)

    # The verdict in every storage and slot is the one MATLAB gave
    verdicts = {
        name: _accepted_by_the_hermiticity_test(STORAGES[storage](sps.coo_matrix(np.array(matrix))), slot)
        for name, (matrix, _) in MATLAB_LIMIT_VERDICTS.items()
    }
    assert verdicts == {name: expected for name, (_, expected) in MATLAB_LIMIT_VERDICTS.items()}


def _symmetrised_and_departed_pairs():
    """(A + A')/2 for random complex A, each with a copy one ulp away from it at one stored off-diagonal entry.

    The (i, j) entry of A + A' is A(i,j) + conj(A(j,i)) and the (j, i) entry
    is A(j,i) + conj(A(i,j)). Floating-point addition commutes, and
    conjugation only flips the sign of an imaginary part, so the two entries
    are conjugates bit for bit and halving keeps them so: (A + A')/2 is
    exactly Hermitian. It is the tidying the contexts apply before rotframe,
    and the one intrep applies to its own result.
    """

    rng = np.random.default_rng(20261028)
    pairs = []
    for trial in range(48):
        # A random complex matrix with some of its entries zero
        dim = int(rng.integers(2, 10))
        matrix = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        matrix[rng.random((dim, dim)) < 0.4] = 0.0
        symmetrised = (matrix + matrix.conj().T) / 2

        # One ulp up on the real part, or on the imaginary part, of one stored off-diagonal entry
        rows, cols = np.nonzero(symmetrised)
        off_diagonal = np.flatnonzero(rows != cols)
        if off_diagonal.size == 0:
            continue
        pick = off_diagonal[rng.integers(off_diagonal.size)]
        entry = symmetrised[rows[pick], cols[pick]]
        departed = symmetrised.copy()
        if trial % 2 == 0:
            departed[rows[pick], cols[pick]] = complex(np.nextafter(entry.real, np.inf), entry.imag)
        else:
            departed[rows[pick], cols[pick]] = complex(entry.real, np.nextafter(entry.imag, np.inf))
        pairs.append((symmetrised, departed))
    return pairs


@pytest.mark.parametrize('slot', ['H', 'H0'])
@pytest.mark.parametrize('storage', list(STORAGES))
def test_a_symmetrised_operand_is_accepted_and_one_ulp_away_from_it_is_refused(storage, slot):
    """An identity fixes the verdicts, so they do not come from rotframe().

    (A + A')/2 is Hermitian bit for bit, so ishermitian accepts it, and a copy
    one ulp away at a single entry is not, so ishermitian refuses it. MATLAB
    R2025b accepted all 1,941 random ones it was given, dense and sparse, and
    refused all 1,941 one-ulp departures; rotframe.m and intrep.m gave the
    same verdicts in both slots on the first 195 of each.
    """

    pairs = _symmetrised_and_departed_pairs()

    # The premise: each symmetrised matrix is Hermitian bit for bit, read from its parts; each departure is one entry
    assert len(pairs) >= 40
    for symmetrised, departed in pairs:
        assert np.array_equal(symmetrised.real, symmetrised.real.T)
        assert np.array_equal(symmetrised.imag, -symmetrised.imag.T)
        assert np.count_nonzero(departed != symmetrised) == 1

    # Every symmetrised operand is accepted, and every departure from one is refused
    in_storage = STORAGES[storage]
    accepted = [
        _accepted_by_the_hermiticity_test(in_storage(sps.coo_matrix(symmetrised)), slot) for symmetrised, _ in pairs
    ]
    refused = [
        not _accepted_by_the_hermiticity_test(in_storage(sps.coo_matrix(departed)), slot) for _, departed in pairs
    ]
    assert all(accepted)
    assert all(refused)


def _two_protons_and_two_carbons(formalism):
    """Two protons and two carbons under labframe, with each isotope's carrier and the Hamiltonian the kernel builds."""

    sys = {'magnet': MAGNET, 'isotopes': ['1H', '13C', '1H', '13C']}
    inter = {
        'zeeman': {'scalar': [1.0, 25.0, 4.0, 60.0]},
        'coupling': {
            'scalar': [
                [None, 140.0, 7.0, None],
                [None, None, None, 35.0],
                [None, None, None, 150.0],
                [None, None, None, None],
            ]
        },
    }
    bas = {'formalism': formalism, 'approximation': 'none'}
    spin_system = assume(quiet_spin_system(sys, inter, bas), 'labframe')
    H, _ = hamiltonian(spin_system)
    return spin_system, carrier(spin_system, '1H'), carrier(spin_system, '13C'), H


def _bitwise_hermitian(matrix):
    """True if every entry is the conjugate of its mirror bit for bit, read from the real and imaginary parts."""

    dense = matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)
    real_symmetric = np.array_equal(dense.real, dense.real.T)
    imaginary_antisymmetric = np.array_equal(dense.imag, -dense.imag.T)
    return dense.shape[0] == dense.shape[1] and real_symmetric and imaginary_antisymmetric


def _largest_magnitude(matrix):
    """The largest entry magnitude, whatever the storage."""

    return abs(matrix).max() if sps.issparse(matrix) else np.max(np.abs(matrix))


@pytest.mark.parametrize('formalism', ['zeeman-hilb', 'zeeman-liouv'])
def test_a_rotating_frame_hamiltonian_passes_the_exact_test_of_the_next_frame(formalism):
    """Two rframes chain: the liquid, crystal, powder and device contexts hand rotframe's result to the next rotframe.

    intrep returns (Hr + Hr')/2 rounded onto the clean-up grid. The sum is
    Hermitian bit for bit, and rounding half away from zero treats an entry
    and its conjugate alike, so the exact tests of the second frame, in
    rotframe and in intrep, must accept the first frame's result. Two protons
    and two carbons have 256 states in Liouville space, above small_matrix,
    so there the kernel's operands are sparse.
    """

    spin_system, proton_carrier, carbon_carrier, H = _two_protons_and_two_carbons(formalism)

    # The premise: the Liouville space operands are the sparse ones the kernel builds above small_matrix
    if formalism == 'zeeman-liouv':
        assert sps.issparse(H) and sps.issparse(proton_carrier) and sps.issparse(carbon_carrier)
        assert H.shape == (256, 256)

    # The first frame, as a context applies the first entry of rframes
    in_proton_frame = rotframe(spin_system, proton_carrier, H, '1H', 2)

    # The premise: the first frame's result is Hermitian bit for bit, in whichever storage the kernel chose
    assert _bitwise_hermitian(in_proton_frame)

    # The second frame takes that result as it is, with no tidying in between
    in_both_frames = rotframe(spin_system, carbon_carrier, in_proton_frame, '13C', 2)
    assert _bitwise_hermitian(in_both_frames)

    # Both carriers are gone, so what is left is far smaller than the lab frame Hamiltonian
    assert 0 < _largest_magnitude(in_both_frames) < 1e-3 * _largest_magnitude(H)
