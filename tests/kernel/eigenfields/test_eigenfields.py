"""Tests for kernel/eigenfields/eigenfields.py: the order of the trisection's midpoint predictions.

The adaptive trisection predicts the level energies at the two thirds of each
field interval by cubic Hermite interpolation, diagonalises there, and accepts
the interval when the 1-norm of prediction minus result is below
`|gamma_e| * pp_tol`. The comparison is element by element, so the prediction
must be in the order the eigensolver returns its energies in. Without
`bas.sym_fact` the eigensolver's energies are sorted ascending and the
predictions are sorted to match. With `bas.sym_fact` the energies keep the
order they were computed in, which is block-local, and the predictions are left
unsorted.

The eigensolver is replaced by a stub that returns four linear levels in a fixed
order that is not ascending, so the Hermite prediction is exact in that order.
With `bas.sym_fact` the first pass converges: four knots and six midpoints, ten
eigensystem calls. Without it, the sorted prediction never matches, and the
trisection refuses to grow the grid past a thousand knots.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from spintropy import eigenfields

# Four levels, linear in the field, in an order that is never ascending on the window
LEVEL_OFFSETS = np.array([0.0, 4.0, 1.0, 5.0])
LEVEL_SLOPES = np.array([1.0, -1.0, 2.0, -2.0])


def _stub_rspt_eig(calls):
    """An eigensolver stub that returns the four levels in their fixed order and counts its calls."""

    def stub(spin_system, parameters, Hz, Hc, Hmw, B):
        calls.append(B)
        energies = LEVEL_OFFSETS + B * LEVEL_SLOPES
        return energies, np.eye(4), LEVEL_SLOPES.copy(), np.zeros((4, 4)), np.full(4, 0.25)

    return stub


def _spin_system(with_sym_fact):
    """A matrix-only zeeman-hilb descriptor, with the factorisation marker as asked."""
    spin_system = {'bas': {'formalism': 'zeeman-hilb'}}
    if with_sym_fact:
        spin_system['bas']['sym_fact'] = {'irr_dimensions': np.array([2, 2])}
    return spin_system


def _parameters():
    """A window across the levels and a peak position tolerance that only an exact prediction meets."""
    return {
        'mw_freq': 1.0,
        'window': [0.0, 3.0],
        'pp_tol': 1e-20,
        'tm_tol': 0.0,
        'fwhm': 0.01,
        'rspt_order': np.inf,
    }


def _liouville_system():
    """A matrix-only zeeman-liouv descriptor: the Liouville branch reads the formalism and nothing else."""
    return {'bas': {'formalism': 'zeeman-liouv'}}


def _liouville_parameters(mw_freq):
    """The parameters of a Liouville pencil whose left matrix is 2*pi*mw_freq times a unit matrix."""
    return {'mw_freq': mw_freq, 'window': [0.0, 2.0], 'tm_tol': 0.25, 'pp_tol': 1e-9, 'fwhm': 0.01}


# What MATLAB R2025b's eig(A,B) returned for these pencils, as the eigenvalue,
# then the 2-norm and the largest |re|+|im| of its column
# fmt: off
MATLAB_EIG_COLUMNS = {
    'chol_complex': (np.array([[2, 1 + 1j], [1 - 1j, 3]]), np.array([[2, 0.5j], [-0.5j, 1]]),
                     [(0.690692658584045, 0.79932782192719, 0.982748006476466),
                      (3.30930734141595, 1.03699602090792, 1.00392447519749)]),
    'chol_real': (np.array([[4.0, 1], [1, -2]]), np.array([[2.0, 1], [1, 3]]),
                  [(-0.869693845669907, 0.657235588093054, 0.624912689007941),
                   (2.06969384566991, 0.753685200693219, 0.747366878197792)]),
    'indefinite_real': (np.array([[4.0, 1, 0], [1, -2, 3], [0, 3, 1]]), np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, 0]]),
                        [(4.14589803375032, 1.10130030533097, 1.0),
                         (10.8541019662497, 1.05521384016344, 1.0)]),
    'semidefinite': (np.array([[4.0, 1, 0], [1, -2, 3], [0, 3, 1]]), np.diag([1.0, 1, 0]),
                     [(4.06637297521078, 1.02178946871814, 1.0),
                      (-11.0663729752108, 1.05432471130621, 1.0)]),
    'non_hermitian_left': (np.array([[1.0, 2], [3, 4]]), np.array([[2.0, 1], [1, 3]]),
                           [(-0.271779788708135, 1.20898783479777, 1.0),
                            (1.47177978870813, 1.03627421735284, 1.0)]),
    'non_hermitian_right': (np.array([[1.0, 2], [2, 4]]), np.array([[2.0, 1], [0, 3]]),
                            [(0.0, 1.11803398874989, 1.0),
                             (1.5, 1.03077640640442, 1.0)]),
    'near_hermitian_left': (np.array([[2.0, 1], [1 + 1e-13, 3]]), np.array([[2.0, 0], [0, 1]]),
                                                  [(0.775255128608391, 1.09637631717733, 1.0),
                                                   (3.22474487139161, 1.02494402638233, 1.0)]),
}
# fmt: on


def _spin_one_pencil():
    """A spin-1 electron with a zero-field splitting at X-band, in Liouville space: Hz, Hc and a unit Hmw column."""
    spin_z = np.diag([1.0, 0.0, -1.0])
    spin_x = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]) / np.sqrt(2)
    unit = np.eye(3)
    gamma_e = 1.76e11
    zero_field = 2 * np.pi * 1e9 * (spin_z @ spin_z) + 2 * np.pi * 0.2e9 * (spin_x @ spin_x)
    Hz = gamma_e * (np.kron(unit, spin_z) - np.kron(spin_z.T, unit))
    Hc = np.kron(unit, zero_field) - np.kron(zero_field.T, unit)
    Hmw = gamma_e * (np.kron(unit, spin_x) - np.kron(spin_x.T, unit))
    return Hz, Hc, Hmw[:, [0]] / np.linalg.norm(Hmw[:, 0])


@pytest.mark.parametrize('pencil', sorted(MATLAB_EIG_COLUMNS))
def test_the_columns_take_the_scale_matlab_eig_gives_them(pencil):
    """Each 2-norm is what MATLAB's eig(A,B) returned for that eigenvalue, and so is a real column's largest element."""
    left_mat, right_mat, columns = MATLAB_EIG_COLUMNS[pencil]
    module = importlib.import_module('spintropy.kernel.eigenfields.eigenfields')
    tf, uv = module.sla.eig(left_mat, right_mat)
    scaled = module._matlab_eig_scale(uv, left_mat, right_mat)
    for value, two_norm, largest in columns:
        column = scaled[:, np.argmin(np.abs(tf - value))]
        assert np.linalg.norm(column) == pytest.approx(two_norm, rel=1e-12)
        if np.isrealobj(left_mat) and np.isrealobj(right_mat):
            assert np.max(np.abs(column.real) + np.abs(column.imag)) == pytest.approx(largest, rel=1e-12)


def test_the_columns_of_a_realistic_real_pencil_take_matlab_scale():
    """The 2-norms MATLAB's eig(A,B) returned for two of the finite eigenvalues of a spin-1 Liouville pencil."""
    Hz, Hc, _ = _spin_one_pencil()
    left_mat = 2 * np.pi * 9.5e9 * np.eye(9) - Hc
    module = importlib.import_module('spintropy.kernel.eigenfields.eigenfields')
    tf, uv = module.sla.eig(left_mat, Hz)
    scaled = module._matlab_eig_scale(uv, left_mat, Hz)
    for value, two_norm in ((0.169537020436534, 1.00011082788566), (0.37126196796975, 1.00001155742016)):
        column = scaled[:, np.argmin(np.abs(tf - value))]
        assert np.linalg.norm(column) == pytest.approx(two_norm, rel=1e-9)


def test_a_complex_column_outside_the_cholesky_path_takes_the_convention_and_not_the_phase():
    """MATLAB and scipy give these columns different phases: only the convention and a factor of sqrt(2) are shared."""
    left_mat = np.array([[2, 1 + 1j, 0], [1 - 1j, 3, 0.5], [0, 0.5, -1]])
    right_mat = np.array([[1, 0.5j, 0], [-0.5j, -2, 0.3], [0, 0.3, 0]])
    module = importlib.import_module('spintropy.kernel.eigenfields.eigenfields')
    tf, uv = module.sla.eig(left_mat, right_mat)
    scaled = module._matlab_eig_scale(uv, left_mat, right_mat)
    for value, two_norm in (
        (-20.177131926515, 0.996184722197083),
        (1.84997291639515, 1.00351252965875),
        (-1.33950765654684, 1.38177433113482),
    ):
        column = scaled[:, np.argmin(np.abs(tf - value))]
        assert np.max(np.abs(column.real) + np.abs(column.imag)) == pytest.approx(1.0, rel=1e-14)
        assert two_norm / np.sqrt(2) <= np.linalg.norm(column) <= two_norm * np.sqrt(2)


def test_a_realistic_pencil_gives_what_matlab_gives():
    """The one line of a spin-1 electron in the window, from MATLAB's eigenfields on the same matrices."""
    Hz, Hc, Hmw = _spin_one_pencil()
    transitions = eigenfields(
        _liouville_system(),
        {'mw_freq': 9.5e9, 'window': [0.1, 0.5], 'tm_tol': 1e-3, 'pp_tol': 1e-9, 'fwhm': 0.01},
        Hz,
        Hc,
        Hmw,
    )
    np.testing.assert_allclose(transitions['tf'], [0.306998525588314], rtol=1e-10)
    np.testing.assert_allclose(transitions['tm'], [0.499983098401089], rtol=1e-10)
    np.testing.assert_allclose(transitions['tj'], [1.00055607025659], rtol=1e-10)


def test_a_huge_positive_definite_pencil_is_pruned_as_matlab_prunes_it():
    """eig(A,B) gives this pencil columns of 2-norm 1e-8 and 7.07e-9, below sqrt(eps): MATLAB returns no transition."""
    transitions = eigenfields(
        _liouville_system(),
        _liouville_parameters(1e16 / (2 * np.pi)),
        np.diag([1e16, 2e16]),
        np.zeros((2, 2)),
        np.array([[1.0], [0.0]]),
    )
    assert transitions['tf'].size == 0


def test_the_same_pencil_at_a_small_scale_keeps_its_transition():
    """The scale of the pencil is all that differs: at this one the prune stays silent, and the transition survives."""
    transitions = eigenfields(
        _liouville_system(),
        _liouville_parameters(1 / (2 * np.pi)),
        np.diag([1.0, 2.0]),
        np.zeros((2, 2)),
        np.array([[1.0], [0.0]]),
    )
    np.testing.assert_allclose(transitions['tf'], [1.0], rtol=1e-14)


def _transitions_with_eigenvalue_error(monkeypatch, eigenvalue_error):
    """The transitions of an indefinite pencil whose stubbed eigensolver is off by this much on one eigenvalue.

    The left matrix is a unit matrix and the column of equal elements has eigenvalue 1,
    so its residual is the error times the column's 2-norm: 2 under eig(A,B)'s scale.
    The limit is 1e-8 times (1 + (1 + error)), so about 2e-8.
    """
    module = importlib.import_module('spintropy.kernel.eigenfields.eigenfields')
    columns = np.array([[0.5, 0], [0.5, 0], [0.5, 0], [0.5, 0], [0, 1]], dtype=complex)
    eigenvalues = np.array([1 + eigenvalue_error, -1], dtype=complex)
    monkeypatch.setattr(module.sla, 'eig', lambda left, right: (eigenvalues, columns))
    return eigenfields(
        _liouville_system(),
        {**_liouville_parameters(1 / (2 * np.pi)), 'tm_tol': 0.0, 'window': [-3.0, 3.0]},
        np.diag([1.0, 1.0, 1.0, 1.0, -1.0]),
        np.zeros((5, 5)),
        np.ones((5, 1)),
    )


def test_the_residual_prune_reads_the_column_at_matlab_scale(monkeypatch):
    """1.4e-8 is inside the limit at unit 2-norm and outside it at the 2-norm eig(A,B) gives this column."""
    transitions = _transitions_with_eigenvalue_error(monkeypatch, 1.4e-8)
    np.testing.assert_allclose(transitions['tf'], [-1.0], rtol=1e-14)


def test_a_residual_inside_the_limit_at_either_scale_keeps_the_transition(monkeypatch):
    """0.4e-8 is inside the limit at both scales, so the scale changes nothing here."""
    transitions = _transitions_with_eigenvalue_error(monkeypatch, 0.4e-8)
    np.testing.assert_allclose(transitions['tf'], [-1.0, 1.0], rtol=1e-7)


def _transitions_at_unit_left_matrix_1e16(Hz, Hmw):
    """eigenfields on a two-level pencil whose left matrix is 1e16 times a unit matrix, over a window holding both."""
    return eigenfields(
        _liouville_system(),
        {**_liouville_parameters(1e16 / (2 * np.pi)), 'window': [-20.0, 20.0]},
        Hz,
        np.zeros((2, 2)),
        Hmw,
    )


@pytest.mark.parametrize(
    'Hz, Hmw',
    [
        (np.diag([1e15, 1e16]), np.array([[1.0], [1.0]]) / np.sqrt(2)),
        (np.array([[5.5e15, 4.5e15j], [-4.5e15j, 5.5e15]]), np.array([[1.0], [0.0]])),
    ],
    ids=['real', 'complex'],
)
def test_a_positive_definite_pencil_loses_only_the_column_below_the_norm_limit(Hz, Hmw):
    """Both right matrices have eigenvalues 1e15 and 1e16, so unit B-norm gives 2-norms of 3.2e-8 and 1e-8.

    sqrt(eps) is 1.5e-8, so only the second goes, leaving the eigenvalue 1e16/1e15. MATLAB's
    eigenfields returned this tf, tm and tj on both pencils, in R2025b.
    """
    transitions = _transitions_at_unit_left_matrix_1e16(Hz, Hmw)
    np.testing.assert_allclose(transitions['tf'], [10.0], rtol=1e-12)
    np.testing.assert_allclose(transitions['tm'], [0.5], rtol=1e-12)
    np.testing.assert_allclose(transitions['tj'], [0.000176085963023], rtol=1e-11)


def test_an_indefinite_pencil_at_the_same_scale_loses_neither_column():
    """A negative eigenvalue takes the pencil off the Cholesky path: both columns have a largest element of one."""
    transitions = _transitions_at_unit_left_matrix_1e16(np.diag([1e15, -1e16]), np.array([[1.0], [1.0]]) / np.sqrt(2))
    np.testing.assert_allclose(transitions['tf'], [-1.0, 10.0], rtol=1e-12)
    np.testing.assert_allclose(transitions['tm'], [0.5, 0.5], rtol=1e-12)
    np.testing.assert_allclose(transitions['tj'], [1.76085963023e-05, 0.000176085963023], rtol=1e-11)


def test_off_the_cholesky_path_the_largest_element_is_read_as_a_sum_of_moduli_and_not_as_a_modulus():
    """3+4j has modulus 5 and |re|+|im| 7, and it is the 7 that the first column is divided by."""
    module = importlib.import_module('spintropy.kernel.eigenfields.eigenfields')
    columns = np.array([[3 + 4j, 0.5], [1.0, -2j]])
    scaled = module._matlab_eig_scale(columns, np.eye(2), np.diag([1.0, -1.0]))
    np.testing.assert_allclose(scaled, np.array([[(3 + 4j) / 7, 0.25], [1 / 7, -1j]]), rtol=1e-15)


def test_with_sym_fact_the_predictions_keep_the_eigensolver_order(monkeypatch):
    """Unsorted predictions match unsorted energies, so the first trisection pass converges."""
    calls: list[float] = []
    monkeypatch.setattr(
        importlib.import_module('spintropy.kernel.eigenfields.eigenfields'), 'rspt_eig', _stub_rspt_eig(calls)
    )
    tran = eigenfields(
        _spin_system(True), _parameters(), np.diag(LEVEL_SLOPES), np.diag(LEVEL_OFFSETS), np.zeros((4, 4))
    )
    assert len(calls) == 10
    assert tran['tf'].shape == (0,)
    assert tran['ti'].shape == (0, 3)


def test_without_sym_fact_the_predictions_are_sorted(monkeypatch):
    """The same levels without the marker: sorted predictions never match, and the grid limit is reached."""
    calls: list[float] = []
    monkeypatch.setattr(
        importlib.import_module('spintropy.kernel.eigenfields.eigenfields'), 'rspt_eig', _stub_rspt_eig(calls)
    )
    with pytest.raises(ValueError, match='field grid construction failed'):
        eigenfields(_spin_system(False), _parameters(), np.diag(LEVEL_SLOPES), np.diag(LEVEL_OFFSETS), np.zeros((4, 4)))
    assert len(calls) > 1000


def test_the_hermiticity_bound_is_n_eps_on_either_side():
    """The dimension times eps of the largest element: 2*eps passes a 2 x 2, 3*eps does not, and it does a 3 x 3."""
    module = importlib.import_module('spintropy.kernel.eigenfields.eigenfields')
    eps = np.finfo(float).eps
    assert module._is_hermitian(np.array([[1.0, 1.0], [1.0 + 2 * eps, 1.0]]))
    assert not module._is_hermitian(np.array([[1.0, 1.0], [1.0 + 3 * eps, 1.0]]))
    assert module._is_hermitian(np.array([[1.0, 1.0, 0.0], [1.0 + 3 * eps, 1.0, 0.0], [0.0, 0.0, 1.0]]))


@pytest.mark.parametrize('asymmetry', [2e-9, 1e-13])
def test_an_hc_the_sqrt_eps_bound_would_admit_is_refused(asymmetry):
    """The reference's ishermitian returned false for both of these in a real run, and so does eigenfields' bound."""
    near_hermitian = np.array([[1.0, 1.0], [1.0 + asymmetry, 1.0]])
    with pytest.raises(ValueError, match='Hc and Hz must be Hermitian.'):
        eigenfields(_spin_system(False), _parameters(), np.eye(2), near_hermitian, np.zeros((2, 2)))
