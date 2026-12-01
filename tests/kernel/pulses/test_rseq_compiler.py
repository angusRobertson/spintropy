"""Tests for kernel/pulses/rseq_compiler.py.

Target: src/spintropy/kernel/pulses/rseq_compiler.py

The '90270_pulse' branch keys its propagator cache on the `(phase, duration)`
**pair**:

```matlab
seg_durs=repmat([pulse_dur(1); pulse_dur(2)],numel(pulse_phi)/2,1);
[phi_dur,~,T]=unique([pulse_phi(:) seg_durs],'rows');
P=cell(size(phi_dur,1),1);
for n=1:size(phi_dur,1)
    LP=L+pulse_amp*(Sx*cos(phi_dur(n,1))+Sy*sin(phi_dur(n,1)));
    P{n}=propagator(spin_system,LP,phi_dur(n,2));
```

The invariant is stated once and checked directly: **for every slice `i` of
the phase sequence, `P[T[i]]` is the propagator of phase `pulse_phi[i]` for the
duration belonging to slice `i`** — the first of the two durations on even
slices, the second on odd ones. A cache keyed on the phase alone fails it for
any input whose sorted-unique phase order differs from its sequence order,
which is most of them.

The two mirrored upstream oracles that exercise this function
(`src/spintropy/tests/kernel/test_dynamic_pulse_utilities_deep.py` and
`test_pulses_propagation_suite.py`) both use `pulse_phi=[0, pi/2]`, for which
sorted-unique order coincides with sequence order and a phase-keyed cache
agrees. They cannot see the pairing, which is why these tests exist.

The propagator references are built with `scipy.linalg.expm` on the same 2x2
matrices, the way the mirrored oracles build theirs, except in the last part of
the module, whose references come from a run of `rseq_compiler.m` and say so.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import pauli, rsequence
from spintropy.kernel.pulses import rseq_compiler as rseq_compiler_module
from spintropy.kernel.pulses.rseq_compiler import rseq_compiler
from spintropy.tests.lib.test_spin_system import test_spin_system as build_spin_system

PULSE_AMP = 1.0e4
DURS = np.array([0.01, 0.02])


@pytest.fixture(scope='module')
def quiet_system():
    """A silent one-spin Hilbert system, as the mirrored oracles build theirs."""

    sys_spec = {'magnet': 0, 'isotopes': ['1H']}
    inter = {'zeeman': {'scalar': [0]}}
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}
    return build_spin_system(sys_spec, inter, bas)


@pytest.fixture(scope='module')
def operators():
    """Sx and Sy for a single spin-1/2, Hermitian as the `.m`'s grumble requires."""

    S = pauli(2)
    return S['x'], S['y']


def _dense(matrix):
    return matrix.toarray() if hasattr(matrix, 'toarray') else np.asarray(matrix)


def _reference(Sx, Sy, phase, duration):
    """The `.m`'s `LP` and `propagator(...)` with L = 0: expm(-i*amp*(Sx cos phi + Sy sin phi)*dur)."""

    generator = _dense(Sx) * np.cos(phase) + _dense(Sy) * np.sin(phase)
    return sla.expm(-1j * PULSE_AMP * generator * duration)


def _segment_durations(pulse_phi):
    """The `.m`'s `seg_durs`, `repmat([pulse_dur(1); pulse_dur(2)],numel(pulse_phi)/2,1)`."""

    return np.tile(DURS, pulse_phi.size // 2)


# An R-element phase list shaped as rsequence shapes one at pf = 0.4 and n = 2, whose sorted
# unique order [-0.2pi, 0.2pi, 0.8pi, 1.2pi] is NOT its sequence order. rsequence does not
# call this function; the list is used only because its shape is realistic
STAGGERED_PHI = np.array([0.2 * np.pi, 1.2 * np.pi, -0.2 * np.pi, 0.8 * np.pi])

# Four phases, three of them distinct. Legal input: an even phase count and two
# durations, so the .m's grumble passes it.
ODD_UNIQUE_PHI = np.array([0.0, np.pi, 2 * np.pi, 0.0])


# --------------------------------------------------------------------------
# The composite branch keys on the (phase, duration) pair
# --------------------------------------------------------------------------


@pytest.mark.parametrize('pulse_phi', [STAGGERED_PHI, ODD_UNIQUE_PHI])
def test_every_slice_gets_its_own_phase_and_its_own_duration(quiet_system, operators, pulse_phi):
    """The whole invariant, checked slice by slice against a direct expm."""

    Sx, Sy = operators
    P, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, pulse_phi, PULSE_AMP, DURS, '90270_pulse')

    seg_durs = _segment_durations(pulse_phi)
    for i in range(pulse_phi.size):
        want = _reference(Sx, Sy, pulse_phi[i], seg_durs[i])
        assert np.allclose(_dense(P[T[i]]), want, rtol=0.0, atol=1e-14), f'slice {i}'


def test_a_phase_that_occurs_at_both_durations_gets_two_propagators(quiet_system, operators):
    """`unique(...,'rows')` counts `(phi, dur)`, so one phase can need two entries.

    In ODD_UNIQUE_PHI the phase 0.0 appears at slice 0 (first duration) and at
    slice 3 (second duration). Keying on the phase alone cannot represent that
    at all, whatever order the cache is built in.
    """

    Sx, Sy = operators
    P, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, ODD_UNIQUE_PHI, PULSE_AMP, DURS, '90270_pulse')

    assert len(P) == 4
    assert T[0] != T[3]
    assert np.allclose(_dense(P[T[0]]), _reference(Sx, Sy, 0.0, DURS[0]), rtol=0.0, atol=1e-14)
    assert np.allclose(_dense(P[T[3]]), _reference(Sx, Sy, 0.0, DURS[1]), rtol=0.0, atol=1e-14)


def test_repeated_phase_duration_pairs_are_compiled_once(quiet_system, operators):
    """`P=cell(size(phi_dur,1),1)`: the cache is the point of the file.

    Two identical R elements back to back give four slices and two unique
    pairs, so the propagator count must be two, not four.
    """

    Sx, Sy = operators
    pulse_phi = np.array([0.3, 1.7, 0.3, 1.7])
    P, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, pulse_phi, PULSE_AMP, DURS, '90270_pulse')

    assert len(P) == 2
    assert np.array_equal(T, np.array([0, 1, 0, 1]))


# A 2-D phase array whose flattenings differ, with four distinct entries so that every (phase,
# duration) pair is its own cache slot. The .m's pulse_phi(:) is column-major, so the sequence
# order is [0.2pi, 0.8pi, 1.2pi, -0.2pi] reading down the columns
STACKED_PHI = np.array([[0.2 * np.pi, 1.2 * np.pi], [0.8 * np.pi, -0.2 * np.pi]])


def test_a_two_dimensional_phase_array_is_flattened_down_the_columns(quiet_system, operators):
    """`unique([pulse_phi(:) seg_durs],'rows')` -- `(:)` is column-major.

    `_grumble` accepts any real array of even size on both sides, so a 2-D
    `pulse_phi` reaches the branch and is paired with the alternating durations
    in the order the flattening produces. On `[[0,1],[2,3]]` with
    `pulse_dur=[0.01,0.02]`, `np.ravel`'s C order pairs
    (0,0.01) (1,0.02) (2,0.01) (3,0.02) while MATLAB's `(:)` pairs
    (0,0.01) (2,0.02) (1,0.01) (3,0.02), so a C-order flattening gives phase 1
    the wrong duration, with no exception and no warning.
    """

    Sx, Sy = operators
    P, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, STACKED_PHI, PULSE_AMP, DURS, '90270_pulse')

    phi_column_major = np.ravel(STACKED_PHI, order='F')
    assert not np.array_equal(phi_column_major, np.ravel(STACKED_PHI)), 'fixture must discriminate the two orders'

    seg_durs = _segment_durations(phi_column_major)
    for i in range(phi_column_major.size):
        want = _reference(Sx, Sy, phi_column_major[i], seg_durs[i])
        assert np.allclose(_dense(P[T[i]]), want, rtol=0.0, atol=1e-14), f'slice {i}'


def test_the_index_map_is_one_dimensional_and_as_long_as_the_phase_sequence(quiet_system, operators):
    """MATLAB returns `T` as a column on both branches, for a row, a column or a matrix of phases.

    Measured in a run of `rseq_compiler.m`, against the header's 'of the same
    dimension as pulse_phi'. rseq_compiler's column is 1-D, which is the shape
    numpy's `axis=0` form gives -- asserted here rather than assumed, because
    numpy 2.0.0 changed the shape `return_inverse` comes back in.
    """

    Sx, Sy = operators
    _, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, STAGGERED_PHI, PULSE_AMP, DURS, '90270_pulse')

    assert T.ndim == 1
    assert T.shape == (STAGGERED_PHI.size,)
    assert np.issubdtype(T.dtype, np.integer)


def test_the_index_map_is_zero_based(quiet_system, operators):
    """A documented divergence: MATLAB's `ic` is 1-based, rseq_compiler's `T` is 0-based.

    The module docstring says '(0-based indices)', and it is load-bearing,
    since `T` indexes `P` directly.
    """

    Sx, Sy = operators
    P, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, STAGGERED_PHI, PULSE_AMP, DURS, '90270_pulse')

    assert T.min() == 0
    assert T.max() == len(P) - 1


# --------------------------------------------------------------------------
# The '180_pulse' branch
# --------------------------------------------------------------------------


def test_the_inversion_branch_compiles_one_propagator_per_unique_phase(quiet_system, operators):
    """The `.m`'s '180_pulse' branch: one scalar duration, one propagator per unique phase."""

    Sx, Sy = operators
    pulse_phi = np.array([0.0, np.pi, 0.0, np.pi / 3])
    P, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, pulse_phi, PULSE_AMP, 0.01, '180_pulse')

    assert len(P) == 3
    assert T[0] == T[2]
    for i in range(pulse_phi.size):
        want = _reference(Sx, Sy, pulse_phi[i], 0.01)
        assert np.allclose(_dense(P[T[i]]), want, rtol=0.0, atol=1e-14), f'slice {i}'


def test_moving_the_unique_call_into_the_branches_left_the_inversion_branch_alone(quiet_system, operators):
    """The inversion branch gives a repeated phase one cache slot: [0, pi, 0] maps to T = [0, 1, 0]."""

    Sx, Sy = operators
    pulse_phi = np.array([0.0, np.pi, 0.0])
    _, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, pulse_phi, 0, 0.1, '180_pulse')
    assert np.array_equal(T, np.array([0, 1, 0]))


# The phases of the matrix case, and what a run of rseq_compiler.m returned for
# them at pulse_amp=1e3, pulse_dur=1e-3: T=[1 4 2 1 3 2], 1-based, as a 6x1
# column, and one propagator per sorted unique phase.
MATRIX_PHI = np.array([[0.0, 1.0, 2.0], [3.0, 0.0, 1.0]])
MATLAB_MATRIX_T = np.array([1, 4, 2, 1, 3, 2]) - 1
# fmt: off
MATLAB_MATRIX_P = [
    np.array([[0.87758256189037276,                 -0.47942553860420295j],
              [                -0.47942553860420301j, 0.87758256189037276]]),
    np.array([[0.87758256189037276 - 6.9295271125367774e-18j, -0.40342268011133486 - 0.25903472399992572j],
              [0.40342268011133492 - 0.25903472399992572j,     0.87758256189037276 - 6.1071936799406295e-18j]]),
    np.array([[0.87758256189037276,                       -0.43594040860731831 + 0.19951142125004898j],
              [0.43594040860731831 + 0.19951142125004898j, 0.87758256189037276]]),
    np.array([[0.87758256189037276 + 3.4647635562683887e-18j, -0.067656535871931309 + 0.47462768589678817j],
              [0.067656535871931309 + 0.47462768589678822j,    0.87758256189037265 + 3.0535968399703147e-18j]]),
]
# fmt: on


def test_a_matrix_of_phases_gives_the_index_map_matlab_returns(quiet_system, operators):
    """`[phi,~,T]=unique(pulse_phi)` reads a matrix down its columns and returns one column."""
    Sx, Sy = operators
    P, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, MATRIX_PHI, 1e3, 1e-3, '180_pulse')

    assert T.shape == (6,)
    assert np.array_equal(T, MATLAB_MATRIX_T)
    assert len(P) == len(MATLAB_MATRIX_P)
    for n, matlab_propagator in enumerate(MATLAB_MATRIX_P):
        assert np.allclose(_dense(P[n]), matlab_propagator, rtol=0.0, atol=1e-14), f'propagator {n}'


def test_each_slice_of_a_matrix_of_phases_gets_its_own_propagator(quiet_system, operators):
    """Slice k of the map carries element k of the column-major phase sequence, as on the composite branch."""
    Sx, Sy = operators
    P, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, MATRIX_PHI, PULSE_AMP, 1e-4, '180_pulse')

    phi_column_major = np.ravel(MATRIX_PHI, order='F')
    for k in range(phi_column_major.size):
        want = _reference(Sx, Sy, phi_column_major[k], 1e-4)
        assert np.allclose(_dense(P[T[k]]), want, rtol=0.0, atol=1e-14), f'slice {k}'


@pytest.mark.parametrize(
    'pulse_phi',
    [
        np.array([0.0, 1.0, 0.0, 2.0]),
        np.array([[0.0, 1.0, 0.0, 2.0]]),
        np.array([[0.0], [1.0], [0.0], [2.0]]),
    ],
    ids=['flat', 'row', 'column'],
)
def test_every_vector_of_phases_gives_one_index_map(quiet_system, operators, pulse_phi):
    """MATLAB's T is a 4x1 column for the row and for the column; rseq_compiler's column is 1-D."""
    Sx, Sy = operators
    _, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, pulse_phi, 0, 0.1, '180_pulse')
    assert T.shape == (4,)
    assert np.array_equal(T, np.array([1, 2, 1, 3]) - 1)


# rsequence(1,4,1,1,1000,'180_pulse','homo_double_quantum_nucycle') in MATLAB gives eight
# phases of +/-pi/4; rseq_compiler.m then returns T=[2 1 2 1 1 2 1 2], 1-based, and this as P{1}.
# fmt: off
MATLAB_FIRST_R_PROPAGATOR = np.array(
    [[1.0616057796201452e-16j,                                0.70710678118654768 - 0.70710678118654757j],
     [-0.70710678118654735 - 0.70710678118654768j,           -1.0616057796201452e-16j]]
)
# fmt: on


def test_the_inversion_branch_composes_with_rsequence(quiet_system, operators):
    """The two functions compose in MATLAB; `rsequence` here returns its one duration as an array."""
    Sx, Sy = operators
    phases, pulse_amp, pulse_dur = rsequence(1, 4, 1, 1, 1000, '180_pulse', 'homo_double_quantum_nucycle')
    assert np.size(pulse_dur) == 1

    P, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, phases, pulse_amp, pulse_dur, '180_pulse')

    assert len(P) == 2
    assert np.array_equal(T, np.array([2, 1, 2, 1, 1, 2, 1, 2]) - 1)
    assert np.allclose(_dense(P[0]), MATLAB_FIRST_R_PROPAGATOR, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(
    'pulse_dur',
    [np.float64(1e-4), np.array(1e-4), np.array([1e-4]), np.array([[1e-4]]), [1e-4]],
    ids=['numpy-scalar', '0-d', 'size-1', '1x1', 'list'],
)
def test_every_spelling_of_the_one_duration_gives_what_the_float_gives(quiet_system, operators, pulse_dur):
    """`numel(pulse_dur)==1` is the `.m`'s whole requirement, and `_grumble` asks the same."""
    Sx, Sy = operators
    pulse_phi = np.array([0.0, 1.0, 0.0])
    reference, reference_map = rseq_compiler(
        quiet_system, np.zeros((2, 2)), Sx, Sy, pulse_phi, PULSE_AMP, 1e-4, '180_pulse'
    )
    P, T = rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, pulse_phi, PULSE_AMP, pulse_dur, '180_pulse')

    assert np.array_equal(T, reference_map)
    for n in range(len(reference)):
        assert np.array_equal(_dense(P[n]), _dense(reference[n])), f'propagator {n}'


# --------------------------------------------------------------------------
# The grumble
# --------------------------------------------------------------------------


def test_an_odd_number_of_phases_is_refused_for_a_composite_element(quiet_system, operators):
    Sx, Sy = operators
    with pytest.raises(ValueError, match='even number of phases'):
        rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, np.array([0.0, 1.0, 2.0]), PULSE_AMP, DURS, '90270_pulse')


def test_a_single_duration_is_refused_for_a_composite_element(quiet_system, operators):
    Sx, Sy = operators
    with pytest.raises(ValueError, match='even number of phases'):
        rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, STAGGERED_PHI, PULSE_AMP, np.array([0.01]), '90270_pulse')


def test_two_durations_are_refused_for_an_inversion_element(quiet_system, operators):
    Sx, Sy = operators
    with pytest.raises(ValueError, match='must be scalar for 180_pulse'):
        rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, STAGGERED_PHI, PULSE_AMP, DURS, '180_pulse')


def test_an_unsupported_element_type_is_refused(quiet_system, operators):
    Sx, Sy = operators
    with pytest.raises(ValueError, match='element_type is not supported'):
        rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, STAGGERED_PHI, PULSE_AMP, DURS, '270_pulse')


def _one_ulp_skew():
    """Sx with its upper off-diagonal element moved up by one ulp, so that it is Hermitian only to rounding."""

    skewed = _dense(pauli(2)['x']).copy()
    skewed[0, 1] = complex(np.nextafter(0.5, 1.0), 0.0)
    return skewed


# Operators that `ishermitian` calls false. The complex symmetric one equals its
# plain transpose and not its conjugate transpose, so a test that forgot the
# conjugation would let it through; the one-ulp skews would pass a test with a
# tolerance; the sparse non-square one cannot be compared with its transpose at
# all, so it needs the shape test that comes first.
NON_HERMITIAN_OPERATORS = {
    'one-ulp-skew': _one_ulp_skew,
    'sparse-one-ulp-skew': lambda: sps.csc_matrix(_one_ulp_skew()),
    'complex-symmetric': lambda: np.array([[0.0, 0.5j], [0.5j, 0.0]]),
    'sparse-raising-operator': lambda: sps.csc_matrix(np.array([[0.0, 1.0], [0.0, 0.0]])),
    'non-square': lambda: np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0]]),
    'sparse-non-square': lambda: sps.csc_matrix(np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0]])),
    'nan-on-diagonal': lambda: np.array([[np.nan, 0.0], [0.0, 0.0]]),
    'sparse-nan-on-diagonal': lambda: sps.csc_matrix(np.array([[np.nan, 0.0], [0.0, 0.0]])),
}


@pytest.mark.parametrize('operator_name', sorted(NON_HERMITIAN_OPERATORS))
@pytest.mark.parametrize('position', ['Sx', 'Sy'])
def test_an_operator_that_is_not_hermitian_is_refused(quiet_system, operators, operator_name, position):
    """`ishermitian(Sx)` and `ishermitian(Sy)` are exact tests, and a failure stops the call before any propagator.

    A run of `rseq_compiler.m` under R2025b refused the dense one-ulp skew, the
    complex symmetric operator, the sparse raising operator, the non-square
    operator and a NaN, dense and sparse, with this message.
    """

    Sx, Sy = operators
    bad_operator = NON_HERMITIAN_OPERATORS[operator_name]()
    if position == 'Sx':
        Sx = bad_operator
    else:
        Sy = bad_operator
    with pytest.raises(ValueError, match='^Sx and Sy matrices must be Hermitian\\.$'):
        rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, STAGGERED_PHI, PULSE_AMP, DURS, '90270_pulse')


def test_exactly_hermitian_operators_pass_dense_or_sparse(quiet_system, operators):
    """Dense and sparse spellings of the same exact operators give the same propagators.

    The dense `Sy` is complex and antisymmetric, so it equals its conjugate
    transpose and not its plain transpose: a test without the conjugation
    would refuse it.
    """

    Sx, Sy = operators
    sparse_P, sparse_T = rseq_compiler(
        quiet_system, np.zeros((2, 2)), Sx, Sy, STAGGERED_PHI, PULSE_AMP, DURS, '90270_pulse'
    )
    dense_P, dense_T = rseq_compiler(
        quiet_system, np.zeros((2, 2)), _dense(Sx), _dense(Sy), STAGGERED_PHI, PULSE_AMP, DURS, '90270_pulse'
    )

    assert np.array_equal(dense_T, sparse_T)
    for n in range(len(sparse_P)):
        assert np.allclose(_dense(dense_P[n]), _dense(sparse_P[n]), rtol=0.0, atol=1e-14), f'propagator {n}'


def test_the_hermiticity_check_comes_before_the_amplitude_check(quiet_system, operators):
    """The grumble tests `Sx` and `Sy` after `isnumeric` and before `pulse_amp`, so that message wins."""

    _, Sy = operators
    with pytest.raises(ValueError, match='must be Hermitian'):
        rseq_compiler(quiet_system, np.zeros((2, 2)), _one_ulp_skew(), Sy, STAGGERED_PHI, -1.0, DURS, '90270_pulse')


def _random_complex_square(seed):
    """A seeded 2x2 complex matrix with no symmetry of its own."""

    generator = np.random.default_rng(seed)
    return generator.standard_normal((2, 2)) + 1j * generator.standard_normal((2, 2))


# Storage forms the same operator can arrive in, the sparse array types included.
STORAGE_FORMS = {
    'dense': lambda matrix: matrix,
    'csc_matrix': sps.csc_matrix,
    'csr_array': sps.csr_array,
    'coo_array': sps.coo_array,
}


@pytest.mark.parametrize('form_name', sorted(STORAGE_FORMS))
@pytest.mark.parametrize('seed', [7, 11, 2026])
def test_a_matrix_plus_its_adjoint_passes_and_minus_it_is_refused(quiet_system, form_name, seed):
    """An identity independent of how the check is written: A + A^H is Hermitian, A - A^H and i(A + A^H) are not.

    IEEE addition commutes, so A + A^H equals its own conjugate transpose bit for
    bit and an exact test must pass it. A - A^H is anti-Hermitian and nonzero,
    and i(A + A^H) equals minus its own conjugate transpose, so an exact test
    must refuse both, in either place and in every storage form.
    """

    store = STORAGE_FORMS[form_name]
    general = _random_complex_square(seed)
    hermitian = general + general.conj().T
    anti_hermitian = general - general.conj().T
    single_phase = np.array([0.0])

    # a non-Hermitian operator is refused as Sx and as Sy
    for bad_operator in (anti_hermitian, 1j * hermitian):
        with pytest.raises(ValueError, match='^Sx and Sy matrices must be Hermitian\\.$'):
            rseq_compiler(
                quiet_system, np.zeros((2, 2)), store(bad_operator), hermitian, single_phase, 1.0, 0.1, '180_pulse'
            )
        with pytest.raises(ValueError, match='^Sx and Sy matrices must be Hermitian\\.$'):
            rseq_compiler(
                quiet_system, np.zeros((2, 2)), hermitian, store(bad_operator), single_phase, 1.0, 0.1, '180_pulse'
            )

    # a Hermitian operator in this storage form is accepted and gives the direct expm
    P, T = rseq_compiler(
        quiet_system, np.zeros((2, 2)), store(hermitian), store(hermitian), single_phase, 1.0, 0.1, '180_pulse'
    )
    assert np.asarray(T).ravel().tolist() == [0]
    assert np.allclose(_dense(P[0]), sla.expm(-1j * hermitian * 0.1), rtol=0.0, atol=1e-12)


# --------------------------------------------------------------------------
# the cache really is a cache: propagator is called once per unique pair
# --------------------------------------------------------------------------


def test_propagator_is_called_once_per_unique_phase_duration_pair(monkeypatch, quiet_system, operators):
    """The bookkeeping, recorded rather than inferred.

    `rseq_compiler.py` binds `propagator` as a module global at import, so a
    recorder in its place reports exactly which `(phase, duration)` pairs the
    branch asked to exponentiate.
    """

    Sx, Sy = operators
    calls: list[float] = []

    def recorder(_spin_system, _L, duration):
        calls.append(float(duration))
        return np.eye(2)

    monkeypatch.setattr(rseq_compiler_module, 'propagator', recorder)
    rseq_compiler(quiet_system, np.zeros((2, 2)), Sx, Sy, STAGGERED_PHI, PULSE_AMP, DURS, '90270_pulse')

    assert sorted(calls) == [DURS[0], DURS[0], DURS[1], DURS[1]]
