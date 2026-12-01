"""Tests for experiments/pseudocon/lpcs.py: a single rank given as a plain number.

`lpcs.m` loops over `numel(ranks)` and reads `Ilm{i}` by linear indexing, so a scalar
`ranks` is a one-element list and a scalar `Ilm{1}` is the documented form at rank zero.
`lpcs` must accept both. The reference numbers below come from running the `.m` under
MATLAB R2025b.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.experiments.pseudocon.lpcs import lpcs

NUCLEI = np.array([[3.0, 1.0, 2.0], [-2.0, 4.0, 1.0]])
ORIGIN = [0, 0, 0]
CHI = np.array([1.0, 0.2, 0.3, -0.4, 0.5])
RANK_TWO_MOMENTS = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

# What the .m returns on these nuclei, moments and susceptibility
MATLAB_RANK_TWO = np.array([-97.164237964483888, -102.10263968315006])
MATLAB_RANK_ZERO = np.array([1400.1557957495359, -132.88739240974917])
MATLAB_RANKS_ZERO_ONE = np.array([1268.9817175669918, -291.34171136700706])


class TestASingleRank:
    @pytest.mark.parametrize('rank', [2, np.int64(2), np.asarray(2), 2.0], ids=['int', 'numpy', '0-d', 'float'])
    def test_a_scalar_rank_gives_what_the_m_gives(self, rank):
        answer = lpcs(NUCLEI, ORIGIN, rank, [RANK_TWO_MOMENTS], CHI)
        assert answer.shape == (2,)
        np.testing.assert_allclose(answer, MATLAB_RANK_TWO, rtol=1e-12)

    def test_rank_zero_gives_what_the_m_gives(self):
        np.testing.assert_allclose(lpcs(NUCLEI, ORIGIN, 0, [np.array([0.28])], CHI), MATLAB_RANK_ZERO, rtol=1e-12)

    def test_a_scalar_rank_equals_the_one_element_list_exactly(self):
        by_scalar = lpcs(NUCLEI, ORIGIN, 2, [RANK_TWO_MOMENTS], CHI)
        assert np.array_equal(by_scalar, lpcs(NUCLEI, ORIGIN, [2], [RANK_TWO_MOMENTS], CHI))


class TestLinearIndexingOfTheMoments:
    @pytest.mark.parametrize('moment', [0.28, np.float64(0.28), np.asarray(0.28)], ids=['float', 'numpy', '0-d'])
    def test_a_bare_number_is_the_rank_zero_moment(self, moment):
        by_number = lpcs(NUCLEI, ORIGIN, 0, [moment], CHI)
        assert np.array_equal(by_number, lpcs(NUCLEI, ORIGIN, 0, [np.array([0.28])], CHI))

    @pytest.mark.parametrize('shape', [(1, 5), (5, 1)], ids=['row', 'column'])
    def test_a_row_and_a_column_are_the_vector(self, shape):
        by_shape = lpcs(NUCLEI, ORIGIN, [2], [RANK_TWO_MOMENTS.reshape(shape)], CHI)
        assert np.array_equal(by_shape, lpcs(NUCLEI, ORIGIN, [2], [RANK_TWO_MOMENTS], CHI))


class TestWhatWorkedBefore:
    def test_two_ranks_give_what_the_m_gives(self):
        moments = [np.array([0.28]), np.array([0.1, 0.2, 0.3])]
        np.testing.assert_allclose(lpcs(NUCLEI, ORIGIN, [0, 1], moments, CHI), MATLAB_RANKS_ZERO_ONE, rtol=1e-12)

    def test_the_metal_is_put_at_the_origin(self):
        """Moving the nuclei and the metal together moves nothing."""
        shift = np.array([1.0, -2.0, 0.5])
        moved = lpcs(NUCLEI + shift, shift, 2, [RANK_TWO_MOMENTS], CHI)
        np.testing.assert_allclose(moved, MATLAB_RANK_TWO, rtol=1e-12)


class TestTheGrumbleDidNotMove:
    def test_a_scalar_rank_needs_as_many_moments_as_its_rank_has(self):
        with pytest.raises(ValueError, match='5 elements'):
            lpcs(NUCLEI, ORIGIN, 2, [np.array([0.28])], CHI)

    def test_a_scalar_rank_needs_one_list_entry(self):
        with pytest.raises(ValueError, match='same size as ranks'):
            lpcs(NUCLEI, ORIGIN, 2, [RANK_TWO_MOMENTS, RANK_TWO_MOMENTS], CHI)

    def test_a_negative_scalar_rank_is_refused(self):
        with pytest.raises(ValueError, match='non-negative'):
            lpcs(NUCLEI, ORIGIN, -1, [np.array([0.28])], CHI)

    def test_a_matrix_of_ranks_is_refused(self):
        with pytest.raises(ValueError, match='vector of finite non-negative'):
            lpcs(NUCLEI, ORIGIN, np.array([[0, 1], [2, 3]]), [np.array([0.28])] * 4, CHI)


def test_a_matrix_of_multipole_coefficients_is_read_column_by_column():
    """MATLAB's Ilm{i}(k) is a column-major linear index: its answer, and not the row-major one, on a 3x3 at rank 4."""
    coefficients = np.array([[0.1, 0.4, 0.7], [0.2, 0.5, 0.8], [0.3, 0.6, 0.9]])
    nuclei = np.array([[3.0, 1.0, 2.0], [-2.0, 4.0, 1.0]])
    answer = lpcs(nuclei, [0, 0, 0], 4, [coefficients], np.array([1.0, 0.2, 0.3, -0.4, 0.5]))
    np.testing.assert_allclose(np.ravel(answer), [-1.0531949277236523, 21.394148456949164], rtol=1e-12, atol=0)
