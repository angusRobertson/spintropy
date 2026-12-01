"""Tests for kernel/steady.py, the steady state of a repeatedly applied dissipative propagator.

Target: src/spintropy/kernel/steady.py

The answers on an exactly singular Jacobian were measured in MATLAB R2025b,
for each propagator below, with sparse and with full storage.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

import spintropy.kernel.steady as module
from spintropy import basis, create, steady, thermalize, unit_state

SPHTEN = {
    'bas': {'formalism': 'sphten-liouv'},
    'tols': {'stst_tol': 1e-8, 'prop_chop': 1e-14, 'small_matrix': 1, 'dense_matrix': 0.99},
    'sys': {},
}
ZEEMAN = {**SPHTEN, 'bas': {'formalism': 'zeeman-liouv'}}

FIXED_POINT = np.array([1.0, 0.2, -0.1, 0.05])


def _contraction():
    """A real thermalised contraction whose fixed point is FIXED_POINT, from the upstream oracle's construction."""

    decay = np.diag([0.25, 0.5, 0.75])
    P = np.eye(4)
    P[1:, 1:] = decay
    P[1:, 0] = (np.eye(3) - decay) @ FIXED_POINT[1:]
    return P


def _decoupled():
    """Its last state decoupled: `J(2:end,2:end)` is `diag(-0.75,-0.5,0)`, which is exactly singular."""

    return np.array([[1, 0, 0, 0], [0.15, 0.25, 0, 0], [-0.05, 0, 0.5, 0], [0, 0, 0, 1.0]])


def _column_coupled():
    """A second state that takes from the decoupled one: the zero pivot reaches that row and no other."""

    P = _decoupled()
    P[1, 3] = 0.1
    return P


def _driven():
    """A first column that feeds the decoupled state: its residual is not zero, so its step is Inf and then NaN."""

    P = _decoupled()
    P[3, 0] = 0.1
    return P


def _two_level_zeeman():
    """A population exchange in a 2x2 stretched density matrix, with both coherences decaying."""

    return np.array([[0.7, 0, 0, 0.4], [0, 0.5, 0, 0], [0, 0, 0.5, 0], [0.3, 0, 0, 0.6]])


def _zeeman_with_a_fixed_coherence():
    """The same, with one coherence kept for ever: the bordered Jacobian is exactly singular."""

    P = _two_level_zeeman()
    P[1, 1] = 1.0
    return P


def _sparse_singular(*args):
    """The steady state on an exactly singular sparse matrix, which warns as MATLAB's backslash does."""

    with pytest.warns(sla.LinAlgWarning, match='singular'):
        return steady(*args)


class TestAnIntegerGuess:
    """`[1;0;0;0]` is a double in MATLAB and an int64 in numpy, and a slice of integers truncates each correction."""

    @pytest.mark.parametrize('to_storage', [np.array, sps.csc_matrix], ids=['dense', 'sparse'])
    def test_the_newton_iteration_converges(self, to_storage):
        rho = steady(SPHTEN, to_storage(_contraction()), np.array([1, 0, 0, 0]), 'newton')
        np.testing.assert_allclose(rho, FIXED_POINT, rtol=0, atol=1e-14)

    @pytest.mark.parametrize('method', ['newton', 'squaring'])
    def test_it_gives_the_float_guess_answer(self, method):
        from_int = steady(SPHTEN, _contraction(), np.array([1, 0, 0, 0]), method)
        from_float = steady(SPHTEN, _contraction(), np.array([1.0, 0, 0, 0]), method)
        np.testing.assert_array_equal(from_int, from_float)
        assert from_int.dtype == from_float.dtype

    def test_the_callers_guess_is_left_as_it_was(self):
        guess = np.array([1, 0, 0, 0])
        steady(SPHTEN, _contraction(), guess, 'newton')
        np.testing.assert_array_equal(guess, [1, 0, 0, 0])
        assert np.issubdtype(guess.dtype, np.integer)


class TestAWorkingProblem:
    """Inputs that worked before: the fixed point, in all three storage and guess combinations."""

    @pytest.mark.parametrize('to_storage', [np.array, sps.csc_matrix], ids=['dense', 'sparse'])
    @pytest.mark.parametrize('method', ['newton', 'squaring'])
    def test_the_default_guess_reaches_the_fixed_point(self, to_storage, method):
        rho = steady(SPHTEN, to_storage(_contraction()), None, method)
        np.testing.assert_allclose(rho, FIXED_POINT, rtol=0, atol=1e-7)

    def test_sparse_and_dense_newton_agree(self):
        np.testing.assert_allclose(
            steady(SPHTEN, sps.csc_matrix(_contraction()), None, 'newton'),
            steady(SPHTEN, _contraction(), None, 'newton'),
            rtol=0,
            atol=1e-14,
        )

    def test_a_nonsingular_sparse_jacobian_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            steady(SPHTEN, sps.csc_matrix(_contraction()), None, 'newton')

    @pytest.mark.parametrize('to_storage', [np.array, sps.csc_matrix], ids=['dense', 'sparse'])
    def test_the_trace_pinned_iteration_reaches_the_populations(self, to_storage):
        """The detailed balance of the exchange is independent of the iteration: 0.4/0.7 and 0.3/0.7."""
        rho = steady(ZEEMAN, to_storage(_two_level_zeeman()), None, 'newton')
        np.testing.assert_allclose(rho, [4 / 7, 0, 0, 3 / 7], rtol=0, atol=1e-14)


class TestAnExactlySingularSparseJacobian:
    """`steady.m`'s sparse `lu` goes on past a zero pivot and its backslash divides by it, so the state holds NaN."""

    @pytest.mark.parametrize(
        'propagator, guess, finite_elements, nan_elements',
        [
            pytest.param(_decoupled, None, [1.0, 0.2, -0.1], [3], id='decoupled, default guess'),
            pytest.param(_decoupled, np.array([1.0, 0, 0, 0]), [1.0, 0.2, -0.1], [3], id='decoupled, real guess'),
            pytest.param(_decoupled, np.array([1.0, 0, 0, 0.3]), [1.0, 0.2, -0.1], [3], id='guess in the singular row'),
            pytest.param(_column_coupled, None, [1.0, -0.1], [1, 3], id='a row that reads the zero pivot'),
            pytest.param(_driven, None, [1.0, 0.2, -0.1], [3], id='a residual in the singular row'),
        ],
    )
    def test_the_nan_sits_where_matlabs_does(self, propagator, guess, finite_elements, nan_elements):
        rho = _sparse_singular(SPHTEN, sps.csc_matrix(propagator()), guess, 'newton')
        assert np.flatnonzero(np.isnan(rho)).tolist() == nan_elements
        np.testing.assert_allclose(rho[~np.isnan(rho)], finite_elements, rtol=0, atol=1e-14)

    def test_the_trace_pinned_branch_goes_on_too(self):
        rho = _sparse_singular(ZEEMAN, sps.csc_matrix(_zeeman_with_a_fixed_coherence()), None, 'newton')
        assert np.flatnonzero(np.isnan(rho)).tolist() == [1]
        np.testing.assert_allclose(rho[[0, 2, 3]], [4 / 7, 0, 3 / 7], rtol=0, atol=1e-14)

    def test_each_newton_step_warns(self):
        """A residual in the singular row takes MATLAB two steps and two warnings, the first step being Inf."""
        with pytest.warns(sla.LinAlgWarning, match='singular') as caught:
            steady(SPHTEN, sps.csc_matrix(_driven()), np.array([1.0, 0, 0, 0]), 'newton')
        assert sum(issubclass(warning.category, sla.LinAlgWarning) for warning in caught) == 2

    @pytest.mark.parametrize(
        'jacobian, expected',
        [
            (
                [[1, 0, 0, 0], [0.15, 0.25, 0, 0], [-0.05, 0, 0.5, 0], [0, 0.1, 0, 1]],
                [1.0, 0.19999999999999998, -0.10000000000000001, np.nan],
            ),
            (
                [[1, 0, 0, 0], [0.125, 0.5, 0.25, 0], [0.125, 0.25, 0.875, 0], [0.05, 0, 0, 0.5]],
                [1.0, np.nan, np.nan, 0.1],
            ),
        ],
        ids=['last-row', 'middle-block'],
    )
    def test_a_second_step_leaves_a_nan_in_its_own_rows(self, jacobian, expected):
        """MATLAB's answers on a real guess: the second step's NaN reaches only rows with a stored factor element."""
        with pytest.warns(sla.LinAlgWarning, match='singular'):
            answer = steady(SPHTEN, sps.csc_matrix(jacobian), np.array([1.0, 0, 0, 0]), 'newton')
        np.testing.assert_allclose(np.ravel(answer), expected, rtol=1e-12, atol=0, equal_nan=True)

    def test_any_other_factorisation_failure_still_raises(self, monkeypatch):
        def failing_splu(matrix):
            raise RuntimeError('out of memory in the factorisation')

        monkeypatch.setattr(module.spla, 'splu', failing_splu)
        with pytest.raises(RuntimeError, match='out of memory'):
            steady(SPHTEN, sps.csc_matrix(_contraction()), None, 'newton')


class TestAnExactlySingularDenseJacobian:
    def test_the_dense_branch_warns_and_returns(self):
        with pytest.warns(sla.LinAlgWarning, match='(?i)singular'):
            rho = steady(SPHTEN, _decoupled(), None, 'newton')
        assert np.isnan(rho[3])
        assert rho[0] == 1


class TestTheGrumble:
    @pytest.mark.parametrize(
        'spin_system, P, rho, method, message',
        [
            pytest.param(
                {**SPHTEN, 'bas': {'formalism': 'zeeman-hilb'}},
                np.eye(4),
                np.ones(4),
                'newton',
                'only available',
                id='formalism',
            ),
            pytest.param(SPHTEN, np.ones((2, 3)), np.ones(3), 'newton', 'square', id='not square'),
            pytest.param(SPHTEN, _contraction(), np.array([1.0, 0, 0, 0]), 'other', 'newton', id='method'),
            pytest.param(SPHTEN, 2 * _contraction(), np.array([1.0, 0, 0, 0]), 'newton', 'P\\(1,:\\)', id='first row'),
            pytest.param(SPHTEN, np.eye(4), np.array([1.0, 0, 0, 0]), 'newton', 'thermalised', id='not thermalised'),
            pytest.param(SPHTEN, _contraction(), np.array([2.0, 0, 0, 0]), 'newton', 'rho\\[0\\]', id='first element'),
            pytest.param(SPHTEN, _contraction(), np.eye(4), 'newton', 'column', id='not a column'),
            pytest.param(ZEEMAN, 0.5 * _two_level_zeeman(), None, 'newton', 'conserve', id='trace not conserved'),
            pytest.param(ZEEMAN, _two_level_zeeman(), np.array([2.0, 0, 0, 0]), 'newton', 'unit trace', id='trace'),
        ],
    )
    def test_a_bad_argument_is_refused(self, spin_system, P, rho, method, message):
        with pytest.raises(ValueError, match=message):
            steady(spin_system, P, rho, method)


# Dense stays dense here: below small_matrix, clean_up keeps a matrix as it is
ZEEMAN_SMALL = {**ZEEMAN, 'tols': {'stst_tol': 1e-8, 'prop_chop': 1e-14, 'small_matrix': 200, 'dense_matrix': 0.99}}

ZEEMAN_POINT = np.array([4 / 7, 0, 0, 3 / 7])


class TestSquaringWithAPinnedTrace:
    """The pinning term is a dense array minus sparse matrices, which is an np.matrix; steady.m's is full."""

    @pytest.mark.parametrize('to_storage', [np.array, sps.csc_matrix], ids=['dense', 'sparse'])
    def test_the_answer_is_a_plain_vector_with_the_values_of_the_dot_m(self, to_storage):
        """steady.m gave 0.571428571428570 and 0.428571428571430 for this propagator (R2025b)."""

        answer = steady(ZEEMAN_SMALL, to_storage(_two_level_zeeman()), None, 'squaring')

        assert type(answer) is np.ndarray
        assert answer.shape == (4,)
        np.testing.assert_allclose(answer, ZEEMAN_POINT, rtol=0, atol=1e-12)

    def test_the_answer_can_be_indexed_as_a_vector(self):
        answer = steady(ZEEMAN_SMALL, _two_level_zeeman(), None, 'squaring')

        assert answer[3] == pytest.approx(3 / 7, abs=1e-12)

    def test_a_propagator_that_stays_sparse_gives_the_same_answer(self):
        """An input that has always worked: every operand of the pinning term is sparse."""

        answer = steady(ZEEMAN, sps.csc_matrix(_two_level_zeeman()), None, 'squaring')

        assert type(answer) is np.ndarray
        np.testing.assert_allclose(answer, ZEEMAN_POINT, rtol=0, atol=1e-12)


def _two_spin_zeeman_propagator() -> tuple[np.ndarray, np.ndarray]:
    """A trace-conserving 16 x 16 propagator and its fixed point, from its own eigenvector.

    A random generator with the trace row projected out, shifted so that everything but that
    row's left eigenvector decays. The eigenvector with eigenvalue one owes nothing to steady.
    """

    generator = np.random.default_rng(20261106).standard_normal((16, 16))
    unit = np.eye(4).reshape(-1, 1)
    projector = np.eye(16) - unit @ unit.T / 4
    generator = projector @ (generator - 5 * np.eye(16))
    P = sla.expm(0.5 * generator)

    # Trace conservation is the left eigenvector; the fixed point is the right one
    eigenvalues, eigenvectors = np.linalg.eig(P)
    fixed_point = eigenvectors[:, np.argmin(np.abs(eigenvalues - 1))]
    fixed_point = fixed_point / (unit.T @ fixed_point).item()
    return np.real(P), np.real(fixed_point)


class TestTheFailingCallOfTwoSpinsInZeeman:
    """Two spin-1/2 in zeeman-liouv, N=16 under small_matrix, and the default guess: an np.matrix row before."""

    @pytest.mark.parametrize('to_storage', [np.array, sps.csc_matrix], ids=['dense', 'sparse'])
    def test_it_is_the_fixed_point_of_the_propagator_it_was_given(self, to_storage):
        P, fixed_point = _two_spin_zeeman_propagator()
        unit = np.eye(4).reshape(-1)

        answer = steady(ZEEMAN_SMALL, to_storage(P), None, 'squaring')

        assert type(answer) is np.ndarray
        assert answer.shape == (16,)
        np.testing.assert_allclose(P @ answer, answer, rtol=0, atol=1e-7)
        np.testing.assert_allclose(answer, fixed_point, rtol=0, atol=1e-7)
        assert unit @ answer == pytest.approx(1.0, abs=1e-10)

    def test_a_sparse_state_can_be_projected_on_it(self):
        P, _ = _two_spin_zeeman_propagator()

        answer = steady(ZEEMAN_SMALL, P, None, 'squaring')

        # A sparse row times the answer: a dimension mismatch when the answer was a 1-by-16 matrix
        coil = sps.csc_matrix(np.eye(16)[0].reshape(1, -1))
        assert (coil @ answer).shape == (1,)


def _relaxing_proton() -> tuple[dict, np.ndarray, np.ndarray, float]:
    """One real proton in sphten-liouv: I + dt R, with R thermalised, leaves rho_eq where it stands."""

    spin_system = create(
        {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'},
        {'zeeman': {'scalar': [1.0]}},
    )
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    rho_eq = np.array([1.0, 0.1, 0.2, 0.3])
    thermalised = thermalize(spin_system, np.diag([0.0, -1.0, -2.0, -3.0]), None, None, rho_eq, 'IME')
    return spin_system, np.asarray(thermalised), rho_eq, 0.1


class TestAGuessFromThePortsOwnProducer:
    """unit_state returns a sparse column, which steady.m's iscolumn takes as a guess."""

    @pytest.mark.parametrize('method', ['newton', 'squaring'])
    def test_its_steady_state_is_the_equilibrium_the_relaxation_was_thermalised_to(self, method):
        spin_system, thermalised, rho_eq, dt = _relaxing_proton()
        guess = unit_state(spin_system)
        assert sps.issparse(guess) and guess.shape == (4, 1)

        answer = steady(spin_system, np.eye(4) + dt * thermalised, guess, method)

        # steady.m wrote Newton's update into the sparse guess, and squaring's full P made a full product (R2025b)
        assert sps.issparse(answer) is (method == 'newton')
        assert answer.shape == (4, 1)
        full_answer = answer.toarray() if sps.issparse(answer) else answer
        np.testing.assert_allclose(full_answer.ravel(), rho_eq, rtol=0, atol=1e-6)

    @pytest.mark.parametrize('to_storage', [np.array, sps.csc_matrix], ids=['dense', 'sparse'])
    def test_a_full_final_propagator_gives_a_sparse_guess_back_full(self, to_storage):
        """rho=P*rho with a full P is full: the two squaring cases below small_matrix (R2025b)."""

        answer = steady(
            ZEEMAN_SMALL, to_storage(_two_level_zeeman()), sps.csc_matrix([[0.5], [0], [0], [0.5]]), 'squaring'
        )

        assert type(answer) is np.ndarray
        assert answer.shape == (4, 1)
        np.testing.assert_allclose(answer.ravel(), ZEEMAN_POINT, rtol=0, atol=1e-12)


class TestAColumnGuess:
    """iscolumn takes an N-by-1 matrix, full or sparse. Each result's storage is steady.m's, R2025b."""

    CASES = [
        # formalism, method, sparse P, whether a sparse guess comes back sparse
        (SPHTEN, 'newton', False, True),
        (SPHTEN, 'newton', True, True),
        (SPHTEN, 'squaring', False, True),
        (SPHTEN, 'squaring', True, True),
        (ZEEMAN, 'newton', False, False),
        (ZEEMAN, 'newton', True, True),
        (ZEEMAN, 'squaring', False, True),
        (ZEEMAN, 'squaring', True, True),
    ]

    @staticmethod
    def _problem(spin_system, sparse_propagator):
        """A propagator, its fixed point and a unit guess, in that formalism."""
        if spin_system is SPHTEN:
            P, point, guess = _contraction(), FIXED_POINT, np.array([1.0, 0, 0, 0])
        else:
            P, point, guess = _two_level_zeeman(), ZEEMAN_POINT, np.array([0.5, 0, 0, 0.5])
        return (sps.csc_matrix(P) if sparse_propagator else P), point, guess

    @pytest.mark.parametrize('spin_system, method, sparse_propagator, sparse_result', CASES)
    def test_a_full_column_gives_a_full_column(self, spin_system, method, sparse_propagator, sparse_result):
        P, point, guess = self._problem(spin_system, sparse_propagator)

        answer = steady(spin_system, P, guess.reshape(-1, 1), method)

        assert type(answer) is np.ndarray
        assert answer.shape == (4, 1)
        np.testing.assert_allclose(answer.ravel(), point, rtol=0, atol=1e-12)

    @pytest.mark.parametrize('spin_system, method, sparse_propagator, sparse_result', CASES)
    def test_a_sparse_column_gives_the_storage_of_the_dot_m(
        self, spin_system, method, sparse_propagator, sparse_result
    ):
        P, point, guess = self._problem(spin_system, sparse_propagator)

        answer = steady(spin_system, P, sps.csc_matrix(guess.reshape(-1, 1)), method)

        assert sps.issparse(answer) is sparse_result
        assert answer.shape == (4, 1)
        full_answer = answer.toarray() if sps.issparse(answer) else answer
        np.testing.assert_allclose(full_answer.ravel(), point, rtol=0, atol=1e-12)

    @pytest.mark.parametrize('spin_system, method, sparse_propagator, sparse_result', CASES)
    def test_a_column_gives_exactly_what_the_1d_guess_gives(
        self, spin_system, method, sparse_propagator, sparse_result
    ):
        P, _, guess = self._problem(spin_system, sparse_propagator)

        by_column = steady(spin_system, P, guess.reshape(-1, 1), method)
        by_vector = steady(spin_system, P, guess, method)

        assert by_vector.shape == (4,)
        np.testing.assert_array_equal(by_column.ravel(), by_vector)

    def test_the_callers_column_is_not_changed(self):
        guess = np.array([[1.0], [0.0], [0.0], [0.0]])

        steady(SPHTEN, _contraction(), guess, 'newton')

        np.testing.assert_array_equal(guess, [[1.0], [0.0], [0.0], [0.0]])

    @pytest.mark.parametrize('to_storage', [np.array, sps.csc_matrix], ids=['dense', 'sparse'])
    def test_a_row_is_refused(self, to_storage):
        """steady.m: 'rho must be a column vector.'"""

        with pytest.raises(ValueError, match='column vector'):
            steady(SPHTEN, _contraction(), to_storage([[1.0, 0, 0, 0]]), 'newton')

    @pytest.mark.parametrize('to_storage', [np.array, sps.csc_matrix], ids=['dense', 'sparse'])
    def test_a_column_is_held_to_the_first_element_and_the_trace(self, to_storage):
        with pytest.raises(ValueError, match='rho\\[0\\]'):
            steady(SPHTEN, _contraction(), to_storage([[2.0], [0], [0], [0]]), 'newton')
        with pytest.raises(ValueError, match='unit trace'):
            steady(ZEEMAN, _two_level_zeeman(), to_storage([[2.0], [0], [0], [0]]), 'newton')
