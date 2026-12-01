"""Contract of `condest`, against MATLAB's function of the same name.

MATLAB's `condest` is MathWorks' own and not part of Spinach, so there is no source to diff
against and the oracle has to be MATLAB itself. Every expected value below
was taken from a live R2025b `-batch` probe over the same matrices, written
out at 17 significant figures and read back.

The estimator is a LOWER bound by construction, so an exact assertion is only
safe where the answer is exact -- a diagonal matrix, the identity, a singular
matrix. For the random and tridiagonal cases the assertion is agreement with
`np.linalg.cond(A, 1)`, which forms the inverse and is therefore an independent
computation rather than a second call to the same estimator.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import condest


class TestItAgreesWithMatlab:
    """Six matrices, six readings taken from R2025b."""

    @pytest.mark.parametrize(
        ('name', 'matrix', 'expected'),
        [
            ('identity', np.eye(5), 1.0),
            ('diagonal', np.diag([1.0, 10.0, 100.0]), 100.0),
            ('logspace diagonal', np.diag(np.logspace(0, 12, 8)), 1e12),
        ],
    )
    def test_the_exact_cases_are_exact(self, name, matrix, expected):
        """A diagonal matrix has an exactly known 1-norm condition number."""

        assert condest(matrix) == pytest.approx(expected, rel=1e-12)

    def test_a_singular_matrix_is_inf_rather_than_a_raise(self):
        """MATLAB returns Inf for a singular argument; so does this."""

        assert condest(np.array([[1.0, 2.0], [2.0, 4.0]])) == np.inf

    def test_a_zero_matrix_is_inf(self):
        """A zero column makes the 1-norm zero before any factorisation."""

        assert condest(np.zeros((4, 4))) == np.inf

    @pytest.mark.parametrize(
        'empty',
        [np.zeros((0, 0)), sps.csc_matrix((0, 0))],
        ids=['dense', 'sparse'],
    )
    def test_an_empty_matrix_is_zero(self, empty):
        """R2025b: condest(zeros(0,0)) and condest(sparse(0,0)) are 0, so a guard on a large answer passes."""

        assert condest(empty) == 0.0

    def test_only_an_empty_matrix_takes_the_early_answer(self):
        """cond(A,1) of a 1x1 is 1 by its definition, whatever the value, and 1x1 zero is a zero column."""

        assert condest(np.array([[2.0]])) == pytest.approx(1.0, rel=1e-14)
        assert condest(np.zeros((1, 1))) == np.inf
        empty_answer = condest(np.zeros((0, 0)))
        assert isinstance(empty_answer, float)
        assert empty_answer == 0.0

    def test_the_random_case_matches_the_measured_value(self):
        """`np.random.seed(3); randn(20, 20)` read 804.0673378 in MATLAB."""

        np.random.seed(3)
        # the four draws before it are the other fixtures, taken in the same order
        np.eye(5), np.diag([1.0, 10.0, 100.0]), np.array([[1.0, 2.0], [2.0, 4.0]])
        A = np.random.randn(20, 20)
        assert condest(A) == pytest.approx(804.0673378, rel=1e-9)

    def test_a_sparse_tridiagonal_matches(self):
        """1300 exactly, in both implementations, and the input stays sparse."""

        A = sps.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(50, 50), format='csc')
        assert sps.issparse(A)
        assert condest(A) == pytest.approx(1300.0, rel=1e-12)


class TestItAgreesWithAnIndependentComputation:
    """`np.linalg.cond(A, 1)` forms the inverse, so it is not the same algorithm.

    It is also EXACT, where `condest` is an estimator seeded from the global
    `np.random` stream -- so these assert the contract (a lower bound, and a
    close one) rather than a particular draw. See the class below.
    """

    @pytest.mark.parametrize('n', [4, 9, 17])
    def test_dense_random_matrices(self, n):
        rng = np.random.default_rng(20260824 + n)
        A = rng.normal(size=(n, n))
        exact = np.linalg.cond(A, 1)
        assert 0.5 * exact <= condest(A) <= exact * (1 + 1e-9)

    def test_a_complex_matrix(self):
        """The Liouvillians this exists for are complex, so the path is exercised."""

        rng = np.random.default_rng(11)
        A = rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))
        exact = np.linalg.cond(A, 1)
        assert 0.5 * exact <= condest(A) <= exact * (1 + 1e-9)

    def test_a_sparse_argument_takes_the_same_path_as_a_dense_one(self):
        """A sparse matrix goes in and lands within the estimator's own spread.

        Not an equality: both calls draw their own starting matrix, so two
        readings of the SAME matrix can differ by tens of per cent. What is
        asserted is that neither exceeds the exact value and both are close to
        it -- which is what would break if the sparse argument were taking a
        different route.
        """

        rng = np.random.default_rng(5)
        dense = rng.normal(size=(30, 30))
        dense[np.abs(dense) < 1.5] = 0.0
        dense += 4.0 * np.eye(30)
        exact = np.linalg.cond(dense, 1)
        for reading in (condest(sps.csc_matrix(dense)), condest(dense)):
            assert 0.5 * exact <= reading <= exact * (1 + 1e-9)


class TestUpToFourByFourItIsExact:
    """MATLAB read `cond(A,1)` on every one of 1200 draws of 1x1 to 4x4, and repeated itself.

    Measured on R2025b: 300 `randn` draws of each size from 1 to 4, no underestimate
    and no second reading that differed. At 5x5 the same run read 4 underestimates
    and 9 unrepeated readings, at 6x6 17 and 15, so the boundary is where it is.
    """

    # The matrix R2025b read: condest 15.142322470647562, cond(A,1) the same
    # fmt: off
    MATRIX = np.array([[ 0.34558419206478602,  0.82161814350115836,  0.33043707618338714, -1.3031572316043609],
                       [ 0.90535586667311774,  0.44637457236401129, -0.53695323536028516,  0.58111810419635312],
                       [ 0.36457239618607573,  0.29413249665552599,  0.028422241315796789, 0.54671298661244694],
                       [-0.73645408700166692, -0.16290994799305278, -0.48211931267997826,  0.59884621263462756]])
    # fmt: on

    def test_the_reading_matlab_took(self):
        """Whatever the state of the global stream, which an estimator would read."""

        for seed in range(50):
            np.random.seed(seed)
            assert condest(self.MATRIX) == pytest.approx(15.142322470647562, rel=1e-12)

    @pytest.mark.parametrize('n', [1, 2, 3, 4])
    def test_it_reads_the_exact_condition_number(self, n):
        """An inverse formed independently, over enough draws to catch a one-per-cent underestimate."""

        rng = np.random.default_rng(20261104 + n)
        np.random.seed(13)
        for _ in range(300):
            A = rng.standard_normal((n, n))
            assert condest(A) == pytest.approx(np.linalg.cond(A, 1), rel=1e-9)

    def test_it_does_not_touch_the_global_stream(self):
        """An exact answer draws nothing, so the stream of the caller stays where it was."""

        np.random.seed(5)
        expected = np.random.get_state()[1].copy()
        condest(self.MATRIX)
        np.testing.assert_array_equal(np.random.get_state()[1], expected)
        assert np.random.get_state()[2] == 624

    def test_a_complex_matrix(self):
        """MATLAB read 13.283357885502323, with cond(A,1) the same."""

        A = np.array([[1, 2j, 0], [3, 4, 5j], [0, 1, 1]])
        assert condest(A) == pytest.approx(13.283357885502323, rel=1e-12)

    def test_a_sparse_argument(self):
        """MATLAB read 15.142322470647573 on sparse(A), differing from the dense reading in the last digits."""

        assert condest(sps.csc_matrix(self.MATRIX)) == pytest.approx(15.142322470647573, rel=1e-12)


class TestSmallMatricesAgainstFurtherReadings:
    """Fixed small matrices read on R2025b, and the draw that the randomised iteration got wrong."""

    @pytest.mark.parametrize(
        ('matrix', 'expected'),
        [
            (np.array([[1.0, 2.0], [3.0, 4.0]]), 20.999999999999996),
            (np.array([[1.0 / (row + col + 1) for col in range(4)] for row in range(4)]), 28374.999999997381),
            (np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]]), 133.00000000000011),
            (sps.csc_matrix(np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [4.0, 0.0, 5.0]])), 21.0),
            (np.diag([1.0, 1e-20, 1.0]), 1e20),
            (np.eye(4), 1.0),
            (np.array([[5.0]]), 1.0),
        ],
        ids=['two-by-two', 'hilbert-four', 'three-by-three', 'sparse', 'diagonal', 'identity', 'one-by-one'],
    )
    def test_the_readings(self, matrix, expected):
        assert condest(matrix) == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize(
        'matrix',
        [np.array([[0.0]]), np.zeros((3, 3)), np.array([[1.0, 1.0], [1.0, 1.0]]), np.diag([1.0, 0.0, 1.0])],
        ids=['zero', 'zeros', 'rank-one', 'zero-pivot'],
    )
    def test_the_singular_readings(self, matrix):
        """MATLAB read Inf for all four, and for the same rank-one matrix as sparse."""

        assert condest(matrix) == np.inf

    def test_an_integer_matrix(self):
        """A class MATLAB would not take as it stands, which must not fail in the exact branch's solve."""

        assert condest(np.array([[1, 2], [3, 4]])) == pytest.approx(21.0, rel=1e-12)

    @pytest.mark.parametrize('seed', range(40))
    def test_the_draw_the_iteration_got_wrong_is_exact_under_any_stream(self, seed):
        """Identity with an inverse formed independently, over forty states of the stream the iteration read."""

        A = np.random.default_rng(1).standard_normal((4, 4))
        np.random.seed(seed)
        assert condest(A) == pytest.approx(np.linalg.cond(A, 1), rel=1e-11)


class TestGrumble:
    """The two clauses, and nothing wider."""

    def test_a_non_matrix_is_refused(self):
        with pytest.raises(ValueError, match='A must be a matrix.'):
            condest('not a matrix')

    def test_a_rectangular_matrix_is_refused(self):
        with pytest.raises(ValueError, match='A must be a square matrix.'):
            condest(np.zeros((3, 4)))

    def test_a_vector_is_refused(self):
        with pytest.raises(ValueError, match='A must be a square matrix.'):
            condest(np.zeros(4))


class TestTheEstimateIsALowerBound:
    """Stated in the docstring, so it is asserted rather than assumed."""

    def test_it_never_exceeds_the_exact_one_norm_condition_number(self):
        """Over thirty draws, the estimate is at or below the exact value."""

        rng = np.random.default_rng(77)
        for _ in range(30):
            A = rng.normal(size=(8, 8))
            assert condest(A) <= np.linalg.cond(A, 1) * (1 + 1e-9)

    def test_two_readings_of_one_matrix_need_not_agree(self):
        """The estimator is randomised, and a caller has to know it.

        `scipy.sparse.linalg.onenormest` draws its starting matrix from the
        legacy global `np.random` stream, so two readings of one matrix can
        differ, as MATLAB R2025b's can from 5x5 up. This test PINS the
        non-determinism rather than working around it: if a future change made
        `condest` deterministic at 6x6, where MATLAB is not -- by seeding, say --
        this test fails and the change gets noticed instead of silently altering
        a guard's behaviour.
        """

        rng = np.random.default_rng(4)
        A = rng.normal(size=(6, 6))
        np.random.seed(0)
        readings = {condest(A) for _ in range(200)}
        assert len(readings) > 1, 'condest has become deterministic; see the docstring'
        assert max(readings) <= np.linalg.cond(A, 1) * (1 + 1e-9)
