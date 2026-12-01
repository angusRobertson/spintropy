"""Tests for etc/data_processing/destreak.py.

The reference answers are destreak.m's own, printed by MATLAB R2025b. MATLAB's
isvector is true of any array with extents 1-by-N or N-by-1 (a scalar included),
and its ndims never counts a trailing singleton, so an (N, M, 1) numpy array is
the same data as an (N, M) one.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import destreak

# The 2x2 and 2x2x2 inputs and answers of destreak.m
SPECTRUM_2D = np.array([[1.0, 2.0], [3.0, 5.0]])
ANSWER_2D = np.array([[0.0, 0.0], [0.0, 1.0]])
SPECTRUM_3D = np.stack([SPECTRUM_2D, np.array([[2.0, 4.0], [7.0, 11.0]])], axis=2)
ANSWER_3D = np.stack([np.zeros((2, 2)), np.array([[0.0, 0.0], [0.0, 1.0]])], axis=2)


@pytest.mark.parametrize(
    'spectrum',
    [
        np.array([[1.0], [2.0], [5.0]]),
        np.array([[1.0, 2.0, 5.0]]),
        np.array([1.0, 2.0, 5.0]),
        np.array(5.0),
        np.array([[[1.0]], [[2.0]], [[5.0]]]),
        np.array([[[[1.0]], [[2.0]]]]).reshape(1, 2, 1, 1),
    ],
    ids=['column', 'row', 'one-dimensional', 'scalar', 'column-with-a-trailing-singleton', 'row-with-two-singletons'],
)
def test_a_vector_is_refused_as_the_m_refuses_it(spectrum):
    """destreak.m says so for [1;2;5], for [1 2 5] and for 5, where the two lines would return zeros."""
    with pytest.raises(ValueError, match='not applicable to one-dimensional spectra'):
        destreak(spectrum)


def test_the_2d_answer_is_the_m_files():
    """x_ij - x_i1 - x_1j + x_11, from destreak.m on [1 2;3 5]."""
    np.testing.assert_array_equal(destreak(SPECTRUM_2D), ANSWER_2D)


@pytest.mark.parametrize('extra_axes', [(1,), (1, 1)], ids=['one-singleton', 'two-singletons'])
def test_a_trailing_singleton_takes_the_2d_path(extra_axes):
    """A 2x2x1 array is 2x2 to MATLAB, and its third subtraction must not zero it."""
    answer = destreak(SPECTRUM_2D.reshape((2, 2) + extra_axes))
    np.testing.assert_array_equal(answer, ANSWER_2D)


def test_a_non_square_array_with_a_trailing_singleton_takes_the_2d_path():
    """destreak(reshape([1 2 4;3 7 5],2,3,1)) printed [0 0 0;0 3 -1], by MATLAB R2025b: x_ij-x_i1-x_1j+x_11."""
    spectrum = np.array([[1.0, 2.0, 4.0], [3.0, 7.0, 5.0]])
    inclusion_exclusion = spectrum - spectrum[:, [0]] - spectrum[[0], :] + spectrum[0, 0]
    answer = destreak(spectrum[:, :, np.newaxis])
    assert answer.shape == (2, 3)
    np.testing.assert_array_equal(answer, np.array([[0.0, 0.0, 0.0], [0.0, 3.0, -1.0]]))
    np.testing.assert_array_equal(answer, inclusion_exclusion)


def test_a_three_dimensional_array_with_a_trailing_singleton_takes_the_3d_path():
    """destreak(reshape([1 3 2 5 2 7 4 11],2,2,2,1)) is 2x2x2 in MATLAB R2025b, with a one in the last corner."""
    answer = destreak(SPECTRUM_3D[:, :, :, np.newaxis])
    assert answer.shape == (2, 2, 2)
    np.testing.assert_array_equal(answer, ANSWER_3D)


def test_the_3d_answer_is_the_m_files():
    """destreak.m on cat(3,[1 2;3 5],[2 4;7 11]) leaves one in the last corner and zeros elsewhere."""
    np.testing.assert_array_equal(destreak(SPECTRUM_3D), ANSWER_3D)


def test_an_inner_singleton_stays_three_dimensional():
    """Only trailing singletons go: 2x1x2 is a three-dimensional array, which zeroes on its first subtraction."""
    answer = destreak(np.array([[[1.0, 2.0]], [[3.0, 5.0]]]))
    assert answer.shape == (2, 1, 2)
    np.testing.assert_array_equal(answer, np.zeros((2, 1, 2)))


def test_four_dimensions_are_refused():
    """Past the trailing singletons, the .m has no fourth arm."""
    with pytest.raises(ValueError, match='unsupported spectrum dimensionality'):
        destreak(np.ones((2, 2, 2, 2)))


def test_lists_and_dicts_are_processed_recursively():
    """A cell array and a structure of spectra."""
    answer = destreak({'spectra': [SPECTRUM_2D, SPECTRUM_3D]})
    np.testing.assert_array_equal(answer['spectra'][0], ANSWER_2D)
    np.testing.assert_array_equal(answer['spectra'][1], ANSWER_3D)


def test_the_input_is_not_written_through():
    """MATLAB's value semantics: the caller's spectrum keeps its data."""
    spectrum = SPECTRUM_2D.copy()
    destreak(spectrum)
    np.testing.assert_array_equal(spectrum, SPECTRUM_2D)


def test_a_non_numeric_input_is_refused():
    """The grumble's first check."""
    with pytest.raises(ValueError, match='numeric array'):
        destreak(np.array(['a', 'b']))
