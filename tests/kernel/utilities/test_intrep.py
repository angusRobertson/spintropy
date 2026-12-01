"""Tests for kernel/utilities/intrep.py.

Target: src/spintropy/kernel/utilities/intrep.py

intrep.m tests both operands with ishermitian and checks the period with
norm(P-speye(size(P)),1). Both work on a sparse matrix as it is stored, and
so do intrep()'s grumble and period check: a dense copy would be n^2 complex
numbers for an n-dimensional operator.

The Hermiticity test is ishermitian's: H == H' element for element, false
for a matrix that is not square, and applied to a sparse operand without a
dense copy. MATLAB's intrep.m refuses an asymmetry of 1e-17, and the tests
below pin the verdicts it gave on the same matrices. np.allclose's tolerance
would accept such matrices.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import spin
from spintropy.kernel.utilities import intrep as intrep_module
from spintropy.kernel.utilities.intrep import intrep

MAGNET = 14.1
GAMMA = spin('1H')[1]

# a spin-1/2 Zeeman Hamiltonian and a transverse field
IZ = np.diag([0.5, -0.5])
IX = np.array([[0.0, 0.5], [0.5, 0.0]])
NUTATION = 2 * np.pi * 1e3

# a carrier whose propagator returns to unity after one second
UNIT_PERIOD_CARRIER = 2 * np.pi * np.diag([0.0, 1.0])
PERTURBATION = np.diag([0.05, -0.02])

# the smallest tolerance set intrep and its propagator/clean_up chain read
TOLS = {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14}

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


def _spin_system():
    """The smallest spin_system intrep reads."""

    return {
        'bas': {'formalism': 'zeeman-hilb'},
        'inter': {'assumptions': 'labframe', 'magnet': MAGNET},
        'sys': {'output': 'hush'},
        'tols': dict(TOLS),
    }


def _dense(matrix):
    """A dense ndarray copy of a result, whatever its storage."""

    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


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
    """True if intrep's grumble lets the matrix through in this slot, False if it refuses it as not Hermitian."""

    hermitian_partner = np.diag([1.0, -1.0])
    if slot == 'H0':
        H0, H = matrix, hermitian_partner
    else:
        H0, H = hermitian_partner, matrix
    try:
        intrep_module._grumble(H0, H, 2)
    except ValueError as error:
        if str(error) != 'both H and H0 must be Hermitian.':
            raise
        return False
    return True


# --------------------------------------------------------------------------
# the Hermiticity test of grumble
# --------------------------------------------------------------------------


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


# 2x2 matrices and the verdicts MATLAB's intrep.m gave on them, in both slots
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
    """MATLAB R2025b's intrep.m refused an asymmetry of 1e-17, real or imaginary, dense or sparse, in either slot.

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

    MATLAB R2025b's intrep.m refused [1 2 3] and [1;2;3] in either slot. A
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
    """ishermitian works on the stored entries, and so must intrep(), at any dimension."""

    hermitian = _UndensifiableCSR(sps.csr_matrix(np.array([[1.0, 2.0 - 1.0j], [2.0 + 1.0j, -3.0]])))
    not_hermitian = _UndensifiableCSR(sps.csr_matrix(np.array([[1.0, 2.0], [0.0, -3.0]])))

    # The premise: the stand-in refuses to become dense
    with pytest.raises(AssertionError, match='converted to a dense array'):
        hermitian.toarray()

    assert _accepted_by_the_hermiticity_test(hermitian, slot)
    assert not _accepted_by_the_hermiticity_test(not_hermitian, slot)


def test_a_non_hermitian_operand_is_refused_with_the_m_message():
    """Both operands share one message, as in the .m."""

    not_hermitian = np.array([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match=r'^both H and H0 must be Hermitian\.$'):
        intrep(_spin_system(), UNIT_PERIOD_CARRIER, not_hermitian, 1.0, 0)
    with pytest.raises(ValueError, match=r'^both H and H0 must be Hermitian\.$'):
        intrep(_spin_system(), sps.csc_matrix(not_hermitian), UNIT_PERIOD_CARRIER, 1.0, 0)


# --------------------------------------------------------------------------
# the order test of grumble
# --------------------------------------------------------------------------


@pytest.mark.parametrize('order', [-1, 1.5, complex(2.0, 0.0), complex(2.0, 1.0)])
def test_a_bad_order_is_refused(order):
    """MATLAB's isreal asks how the value is stored, so a complex order is refused even with a zero imaginary part."""

    H = UNIT_PERIOD_CARRIER + PERTURBATION
    with pytest.raises(ValueError, match=r'^unsupported rotating frame transformation theory order\.$'):
        intrep(_spin_system(), UNIT_PERIOD_CARRIER, H, 1.0, order)


# --------------------------------------------------------------------------
# the period check
# --------------------------------------------------------------------------


def test_the_period_check_never_densifies_a_sparse_propagator(monkeypatch):
    """norm(P-speye(size(P)),1) is a sparse computation in the .m; intrep()'s must be one too."""

    seen = []

    def unit_propagator(spin_system, generator, timestep):
        seen.append(timestep)
        return _UndensifiableCSR(sps.identity(2, dtype=complex, format='csr'))

    monkeypatch.setattr(intrep_module, 'propagator', unit_propagator)
    H0 = sps.csc_matrix(UNIT_PERIOD_CARRIER)
    H = sps.csc_matrix(UNIT_PERIOD_CARRIER + PERTURBATION)
    Hr = intrep(_spin_system(), H0, H, 1.0, 0)
    assert seen == [1.0]
    np.testing.assert_allclose(_dense(Hr), PERTURBATION, rtol=0, atol=1e-14)


def test_the_period_check_refuses_a_sparse_propagator_that_is_not_unity(monkeypatch):
    """The same refusal as for a dense propagator, still without a dense copy."""

    def half_period_propagator(spin_system, generator, timestep):
        return _UndensifiableCSR(sps.diags([1.0, -1.0], format='csr').astype(complex))

    monkeypatch.setattr(intrep_module, 'propagator', half_period_propagator)
    H0 = sps.csc_matrix(UNIT_PERIOD_CARRIER)
    H = sps.csc_matrix(UNIT_PERIOD_CARRIER + PERTURBATION)
    with pytest.raises(ValueError, match=r'^the value of T supplied is not a period of exp\(-i\*H0\*t\) propagator\.$'):
        intrep(_spin_system(), H0, H, 1.0, 0)


@pytest.mark.parametrize('storage', ['dense', 'sparse'])
def test_a_half_period_is_refused_by_the_real_propagator(storage):
    """exp(-i*H0*T) at half the period is diag(1, -1), whose distance from unity is 2."""

    convert = sps.csc_matrix if storage == 'sparse' else np.asarray
    H0 = convert(UNIT_PERIOD_CARRIER)
    H = convert(UNIT_PERIOD_CARRIER + PERTURBATION)
    with pytest.raises(ValueError, match=r'^the value of T supplied is not a period'):
        intrep(_spin_system(), H0, H, 0.5, 0)


# --------------------------------------------------------------------------
# the transformation, end to end through the real propagator
# --------------------------------------------------------------------------


@pytest.mark.parametrize('storage', ['dense', 'sparse'])
def test_order_zero_returns_the_perturbation(storage):
    """The high-field shortcut is H - H0, whatever the storage."""

    convert = sps.csc_matrix if storage == 'sparse' else np.asarray
    Hr = intrep(_spin_system(), convert(UNIT_PERIOD_CARRIER), convert(UNIT_PERIOD_CARRIER + PERTURBATION), 1.0, 0)
    np.testing.assert_allclose(_dense(Hr), PERTURBATION, rtol=0, atol=1e-14)


def test_a_perturbation_bigger_than_the_carrier_is_refused():
    """H1 must be a perturbation; sparse operands reach this test."""

    H0 = sps.csc_matrix(UNIT_PERIOD_CARRIER)
    H = sps.csc_matrix(UNIT_PERIOD_CARRIER + 1000.0 * PERTURBATION)
    with pytest.raises(
        ValueError, match=r'^norm of H1 found to be bigger than norm of H0: H1 must be a perturbation\.$'
    ):
        intrep(_spin_system(), H0, H, 1.0, 0)


def test_the_second_order_series_gives_the_bloch_siegert_shift_from_sparse_operands():
    """An analytic identity, so the test does not merely echo intrep().

    A transverse field of nutation frequency w1 under a carrier w0 = gamma*B0
    shifts the Zeeman term by w1^2/(2*w0) at second order, so Hr must be that
    multiple of Iz; and the storage of the operands must not change it.
    """

    H0 = GAMMA * MAGNET * IZ
    H = H0 + NUTATION * IX
    period = -4 * np.pi / (GAMMA * MAGNET)
    from_sparse = _dense(intrep(_spin_system(), sps.csc_matrix(H0), sps.csc_matrix(H), period, 2))
    from_dense = _dense(intrep(_spin_system(), H0, H, period, 2))
    expected = (NUTATION**2 / (2 * GAMMA * MAGNET)) * IZ
    assert np.max(np.abs(from_sparse - expected)) < 1e-3 * np.max(np.abs(expected))
    assert np.max(np.abs(from_sparse - from_dense)) <= 1e-9 * np.max(np.abs(from_dense))


# --------------------------------------------------------------------------
# operands too big to densify, whichever conversion would make the copy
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
    """Replace the propagator with the unity exp(-i*H0*T) is at a period; the period check itself still runs."""

    seen = []

    def propagator_at_a_period(spin_system, generator, timestep):
        seen.append(generator.shape)
        return sps.identity(generator.shape[0], dtype=complex, format='csr')

    monkeypatch.setattr(intrep_module, 'propagator', propagator_at_a_period)
    return seen


@pytest.fixture
def unreachable_propagator(monkeypatch):
    """Replace the propagator with one that fails the test, because in the .m a refused operand never reaches it."""

    def propagator_after_a_refusal(spin_system, generator, timestep):
        raise AssertionError('a non-Hermitian operand got past the Hermiticity test')

    monkeypatch.setattr(intrep_module, 'propagator', propagator_after_a_refusal)


def test_operands_too_big_to_densify_are_transformed(unit_propagator):
    """ishermitian and norm(P-speye(size(P)),1) read their operands as stored, so intrep() must, at any dimension.

    One dense copy of a production-size operand cannot be allocated: at
    164,635 states it is 404 GiB. Here it would be 256 TiB, which no allocator
    grants, so the Hermiticity test, the period check and the order 0
    shortcut H - H0 must all work on the stored entries.
    """

    # The order 0 shortcut, reached through the Hermiticity test and the period check
    C, H = _huge_carrier_and_hamiltonian()
    Hr = intrep(_spin_system(), C, H, 1.0, 0)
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
    An asymmetry of 1e-17 is refused only by an exact test, as intrep.m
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
    with pytest.raises(ValueError, match=r'^both H and H0 must be Hermitian\.$'):
        intrep(_spin_system(), C, H, 1.0, 0)


def test_a_propagator_too_big_to_densify_that_is_not_unity_is_refused(monkeypatch):
    """A propagator that differs from unity in one state is 2 from it in the 1-norm, far above the .m's 1e-6."""

    def propagator_off_unity_in_one_state(spin_system, generator, timestep):
        diagonal = np.ones(generator.shape[0], dtype=complex)
        diagonal[0] = -1.0
        return sps.diags(diagonal, format='csr')

    # The .m's refusal of a T that is not a period, read from the stored entries of P
    monkeypatch.setattr(intrep_module, 'propagator', propagator_off_unity_in_one_state)
    C, H = _huge_carrier_and_hamiltonian()
    with pytest.raises(ValueError, match=r'^the value of T supplied is not a period of exp\(-i\*H0\*t\) propagator\.$'):
        intrep(_spin_system(), C, H, 1.0, 0)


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
    """An identity fixes the verdicts, so they do not come from intrep().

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
