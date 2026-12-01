"""Tests for src/spintropy/matlab/interp1_nearest.py, against MATLAB R2025b.

Every expected value below is what MATLAB R2025b Update 5's interp1 returned with its 'nearest' method,
measured on 2026-11-16. The 1556 queries of the reference file lie within a few units in the last place of
half way between two sample points, at four magnitudes and on one 51-point vector, or on exact ties and beyond
both ends of two 4-point vectors. There the rule that decides between two samples shows: MATLAB took the sample
whose difference from the query is smaller, the query less the sample below it against the sample above it less
the query, and the sample above it when the two differences are equal. Comparing the query with a computed
midpoint took the other sample in 608 of the 1556, and taking the lower sample on equal differences in 272.

Golden: tests/reference_data/interp1_nearest_reference.json, MATLAB's answer to each query asked one at a time,
with 'extrap' and without it, as the number of the sample point it took.
"""

from __future__ import annotations

import numpy as np
import pytest

from _reference import load_reference
from spintropy.matlab.interp1_nearest import interp1_nearest

REFERENCE = load_reference('interp1_nearest_reference')

# The sample points and values of the measurements at the ends and beyond them
SAMPLE_POINTS = np.array([0.0, 1.0, 2.0, 3.0])
SAMPLE_VALUES = np.array([10.0, 20.0, 30.0, 40.0])


def _matlab_answers(group: dict, key: str) -> np.ndarray:
    """The sample numbers MATLAB returned for one group of queries, NaN where it returned NaN."""
    return np.array([np.nan if answer is None else answer for answer in group[key]], dtype=float)


class TestTheNearTieQueries:
    """All 1556 queries, those of each sample vector in one call."""

    @pytest.mark.parametrize(('extrapolation', 'key'), [(None, 'default'), ('extrap', 'extrap')])
    def test_every_query_takes_the_sample_interp1_took(self, extrapolation, key):
        """interp1(x,1:numel(x),xq,'nearest'), and the same with 'extrap'."""
        query_count = 0
        for group in REFERENCE['groups']:
            sample_points = np.array(group['knots'])
            sample_numbers = np.arange(1.0, sample_points.size + 1)
            answer = interp1_nearest(sample_points, sample_numbers, np.array(group['queries']), extrapolation)
            np.testing.assert_array_equal(answer, _matlab_answers(group, key))
            query_count += len(group['queries'])
        assert query_count == 1556

    def test_the_two_modes_differ_only_beyond_the_sample_points(self):
        """Without 'extrap' MATLAB returned NaN for the four queries beyond the ends, and the same sample elsewhere."""
        nan_count = 0
        for group in REFERENCE['groups']:
            queries = np.array(group['queries'])
            default = _matlab_answers(group, 'default')
            outside = (queries < group['knots'][0]) | (queries > group['knots'][-1])
            assert np.all(np.isnan(default) == outside)
            np.testing.assert_array_equal(default[~outside], _matlab_answers(group, 'extrap')[~outside])
            nan_count += int(np.sum(outside))
        assert nan_count == 4


class TestTheEnds:
    """An ulp below the first sample point, on both end points, an ulp above the last, and further out."""

    QUERIES = np.array([np.nextafter(0.0, -1.0), 0.0, 3.0, np.nextafter(3.0, 4.0), 4.0, -1.0])

    def test_outside_the_sample_points_is_nan(self):
        """interp1([0 1 2 3],[10 20 30 40],q,'nearest')."""
        answer = interp1_nearest(SAMPLE_POINTS, SAMPLE_VALUES, self.QUERIES)
        np.testing.assert_array_equal(answer, [np.nan, 10.0, 40.0, np.nan, np.nan, np.nan])

    def test_outside_the_sample_points_takes_the_end_values_with_extrap(self):
        """interp1([0 1 2 3],[10 20 30 40],q,'nearest','extrap')."""
        answer = interp1_nearest(SAMPLE_POINTS, SAMPLE_VALUES, self.QUERIES, 'extrap')
        np.testing.assert_array_equal(answer, [10.0, 10.0, 40.0, 40.0, 40.0, 10.0])


class TestNonFiniteValuesAndQueries:
    """A NaN value is returned where its sample is the nearer; a NaN query gives NaN, and an infinite one is outside."""

    def test_a_nan_value_is_returned_where_its_sample_is_the_nearer(self):
        """interp1([0 1 2 3],[10 NaN 30 40],[0.4 0.6 1 1.4 1.6 2.6],'nearest')."""
        answer = interp1_nearest(SAMPLE_POINTS, [10.0, np.nan, 30.0, 40.0], [0.4, 0.6, 1.0, 1.4, 1.6, 2.6])
        np.testing.assert_array_equal(answer, [10.0, np.nan, np.nan, np.nan, 30.0, 40.0])

    @pytest.mark.parametrize(
        ('extrapolation', 'expected'),
        [
            (None, [10.0, np.nan, 30.0, np.nan, np.nan]),
            ('extrap', [10.0, np.nan, 30.0, 10.0, 40.0]),
        ],
    )
    def test_nan_and_infinite_queries(self, extrapolation, expected):
        """interp1([0 1 2 3],[10 20 30 40],[0.4 NaN 1.6 -Inf Inf],'nearest'), and the same with 'extrap'."""
        answer = interp1_nearest(SAMPLE_POINTS, SAMPLE_VALUES, [0.4, np.nan, 1.6, -np.inf, np.inf], extrapolation)
        np.testing.assert_array_equal(answer, expected)


class TestShapes:
    """The answer has the shape of the queries."""

    def test_a_matrix_of_queries(self):
        """interp1([0 1 2],[10 20 30],[0.2 1.7; 0.9 1.2],'nearest') is 2 x 2."""
        answer = interp1_nearest([0.0, 1.0, 2.0], [10.0, 20.0, 30.0], np.array([[0.2, 1.7], [0.9, 1.2]]))
        np.testing.assert_array_equal(answer, [[10.0, 30.0], [20.0, 20.0]])

    @pytest.mark.parametrize('queries', [np.array([0.2, 1.7]), np.array([[0.2], [1.7]]), np.array([[0.2, 1.7]])])
    def test_a_vector_of_queries_keeps_its_shape(self, queries):
        """A row of queries gave a row and a column a column."""
        answer = interp1_nearest([0.0, 1.0, 2.0], [10.0, 20.0, 30.0], queries)
        assert answer.shape == queries.shape
        np.testing.assert_array_equal(answer.ravel(), [10.0, 30.0])

    @pytest.mark.parametrize('values_shape', [(3,), (1, 3), (3, 1)])
    @pytest.mark.parametrize('points_shape', [(3,), (1, 3), (3, 1)])
    def test_sample_points_and_values_held_as_rows_or_columns(self, points_shape, values_shape):
        """interp1(x,v,[0.2 1.7],'nearest') gave the row [10 30] with x and v each a row or a column."""
        sample_points = np.array([0.0, 1.0, 2.0]).reshape(points_shape)
        sample_values = np.array([10.0, 20.0, 30.0]).reshape(values_shape)
        answer = interp1_nearest(sample_points, sample_values, np.array([[0.2, 1.7]]))
        assert answer.shape == (1, 2)
        np.testing.assert_array_equal(answer, [[10.0, 30.0]])

    @pytest.mark.parametrize(('points_shape', 'values_shape'), [((3, 1), (3, 1)), ((1, 3), (3, 1))])
    def test_columns_of_sample_points_and_values_with_extrap(self, points_shape, values_shape):
        """interp1(x(:),v(:),[-1 0.2 1.7 3],'nearest','extrap'), and the same with x a row: [10 10 30 30]."""
        sample_points = np.array([0.0, 1.0, 2.0]).reshape(points_shape)
        sample_values = np.array([10.0, 20.0, 30.0]).reshape(values_shape)
        answer = interp1_nearest(sample_points, sample_values, np.array([[-1.0, 0.2, 1.7, 3.0]]), 'extrap')
        np.testing.assert_array_equal(answer, [[10.0, 10.0, 30.0, 30.0]])

    def test_a_column_of_values_and_a_matrix_of_queries(self):
        """interp1([0 1 2],[10;20;30],[0.2 1.7; 0.9 1.2],'nearest') is 2 x 2."""
        answer = interp1_nearest(
            [0.0, 1.0, 2.0], np.array([[10.0], [20.0], [30.0]]), np.array([[0.2, 1.7], [0.9, 1.2]])
        )
        np.testing.assert_array_equal(answer, [[10.0, 30.0], [20.0, 20.0]])

    def test_one_query(self):
        """A scalar query gives one value."""
        answer = interp1_nearest([0.0, 1.0, 2.0], [10.0, 20.0, 30.0], 0.2)
        assert answer.shape == ()
        assert answer == 10.0

    def test_one_query_on_a_column_of_sample_points(self):
        """interp1([0;1;2],[10 20 30],0.2,'nearest') is the scalar 10."""
        answer = interp1_nearest(np.array([[0.0], [1.0], [2.0]]), [10.0, 20.0, 30.0], 0.2)
        assert answer.shape == ()
        assert answer == 10.0

    def test_no_queries(self):
        """interp1([0 1 2],[10 20 30],[],'nearest') is empty."""
        answer = interp1_nearest([0.0, 1.0, 2.0], [10.0, 20.0, 30.0], np.zeros((0, 0)))
        assert answer.shape == (0, 0)

    def test_integer_inputs_are_taken_as_doubles(self):
        """Sample points and values held as integers give the doubles' answer."""
        answer = interp1_nearest(np.arange(4), np.array([10, 20, 30, 40]), [0.5, 2.4])
        assert answer.dtype == np.float64
        np.testing.assert_array_equal(answer, [20.0, 30.0])


class TestRefusals:
    """What MATLAB refuses with a message of its own is refused with that message; the rest with this function's."""

    @pytest.mark.parametrize('extrapolation', [None, 'extrap'])
    def test_one_sample_point_is_refused_as_interp1_refuses_it(self, extrapolation):
        """interp1(1,5,1,'nearest'), and the same with 'extrap'."""
        message = 'Interpolation requires at least two sample points for each grid dimension.'
        with pytest.raises(ValueError, match=message):
            interp1_nearest([1.0], [5.0], [1.0], extrapolation)

    @pytest.mark.parametrize('extrapolation', [None, 'extrap'])
    @pytest.mark.parametrize(('sample_point', 'sample_value'), [(1.0, 5.0), (np.float64(1.0), np.array(5.0))])
    def test_a_scalar_sample_point_is_one_sample_point(self, sample_point, sample_value, extrapolation):
        """interp1(1,5,1,'nearest'): a scalar is a vector of one element, refused for want of a second."""
        message = 'Interpolation requires at least two sample points for each grid dimension.'
        with pytest.raises(ValueError, match=message):
            interp1_nearest(sample_point, sample_value, 1.0, extrapolation)

    @pytest.mark.parametrize('empty_shape', [(0,), (1, 0), (0, 1)])
    def test_an_empty_vector_of_sample_points_is_refused_for_want_of_two(self, empty_shape):
        """MATLAB failed on an index there, 'Index exceeds array bounds.'; this function names the cause."""
        message = 'Interpolation requires at least two sample points for each grid dimension.'
        with pytest.raises(ValueError, match=message):
            interp1_nearest(np.zeros(empty_shape), np.zeros(empty_shape), 0.4)

    def test_a_repeated_sample_point_is_refused_as_interp1_refuses_it(self):
        """interp1([0 1 1 2],[10 20 21 30],0.4,'nearest')."""
        with pytest.raises(ValueError, match='Sample points must be unique.'):
            interp1_nearest([0.0, 1.0, 1.0, 2.0], [10.0, 20.0, 21.0, 30.0], [0.4])

    def test_a_repeated_sample_point_in_a_column_is_refused_as_interp1_refuses_it(self):
        """interp1([0;1;1;2],[10;20;21;30],0.4,'nearest')."""
        sample_points = np.array([[0.0], [1.0], [1.0], [2.0]])
        with pytest.raises(ValueError, match='Sample points must be unique.'):
            interp1_nearest(sample_points, np.array([[10.0], [20.0], [21.0], [30.0]]), [0.4])

    def test_a_column_of_sample_points_out_of_order_is_refused(self):
        """MATLAB sorted [2;0;1;3] as it sorts a row; this function asks for ascending order whatever the shape."""
        with pytest.raises(ValueError, match='x must be in ascending order.'):
            interp1_nearest(np.array([[2.0], [0.0], [1.0], [3.0]]), [30.0, 10.0, 20.0, 40.0], [0.4])

    def test_values_of_another_length_are_refused_as_interp1_refuses_them(self):
        """interp1([0 1 2],[10 20],0.5,'nearest')."""
        with pytest.raises(ValueError, match='X and V must be of the same length.'):
            interp1_nearest([0.0, 1.0, 2.0], [10.0, 20.0], [0.5])

    @pytest.mark.parametrize(
        ('sample_points', 'sample_values'),
        [
            # interp1(1,[5 6],1,'nearest') and interp1(1,[5;6],1,'nearest'): the lengths are judged first
            (1.0, [5.0, 6.0]),
            (1.0, np.array([[5.0], [6.0]])),
            # interp1([0 1],5,0.4,'nearest') and interp1([0;1],5,0.4,'nearest')
            ([0.0, 1.0], 5.0),
            (np.array([[0.0], [1.0]]), 5.0),
            # interp1([0;1;2],[10;20],0.4,'nearest')
            (np.array([[0.0], [1.0], [2.0]]), np.array([[10.0], [20.0]])),
            # interp1(zeros(1,0),5,0.4,'nearest'): an empty row of sample points beside one value
            (np.zeros((1, 0)), 5.0),
        ],
    )
    def test_vectors_of_other_lengths_are_refused_as_interp1_refuses_them(self, sample_points, sample_values):
        """A scalar, a row and a column are vectors, of one element or more, and their lengths must agree."""
        with pytest.raises(ValueError, match='X and V must be of the same length.'):
            interp1_nearest(sample_points, sample_values, 0.4)

    @pytest.mark.parametrize(
        ('sample_points', 'sample_values'),
        [
            # interp1([0 1; 2 3],[10 20 30 40],0.4,'nearest'), and the same with a matrix of values
            (np.array([[0.0, 1.0], [2.0, 3.0]]), [10.0, 20.0, 30.0, 40.0]),
            (np.array([[0.0, 1.0], [2.0, 3.0]]), np.array([[10.0, 20.0], [30.0, 40.0]])),
            # interp1(reshape([0 1 2],1,1,3),[10 20 30],0.4,'nearest')
            (np.array([0.0, 1.0, 2.0]).reshape(1, 1, 3), [10.0, 20.0, 30.0]),
            # interp1([],[],0.4,'nearest')
            (np.zeros((0, 0)), np.zeros((0, 0))),
        ],
    )
    def test_sample_points_not_held_as_a_vector_are_refused_as_interp1_refuses_them(self, sample_points, sample_values):
        """A matrix, a page and MATLAB's empty matrix are not vectors."""
        with pytest.raises(ValueError, match='X must be a vector.'):
            interp1_nearest(sample_points, sample_values, 0.4)

    def test_a_matrix_of_values_without_a_row_per_sample_point_is_refused_as_interp1_refuses_it(self):
        """interp1([0 1 2],[10 20 30; 11 21 31],[0.2 1.7],'nearest')."""
        with pytest.raises(ValueError, match=r'LENGTH\(X\) and SIZE\(V,1\) must be the same.'):
            interp1_nearest([0.0, 1.0, 2.0], np.array([[10.0, 20.0, 30.0], [11.0, 21.0, 31.0]]), [0.2, 1.7])

    @pytest.mark.parametrize(
        'sample_values',
        [
            # MATLAB took each column: interp1([0 1 2],[10 11; 20 21; 30 31],[0.2 1.7],'nearest') is [10 11; 30 31]
            np.array([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]]),
            # MATLAB refused reshape([10 20 30],1,1,3) beside three sample points: 'X and V must be of the same length.'
            np.array([10.0, 20.0, 30.0]).reshape(1, 1, 3),
        ],
    )
    def test_values_held_as_a_matrix_or_a_page_are_refused(self, sample_values):
        """This function interpolates one vector of values; MATLAB takes a matrix's columns as several."""
        with pytest.raises(ValueError, match='v must be a real vector.'):
            interp1_nearest([0.0, 1.0, 2.0], sample_values, [0.2, 1.7])

    def test_sample_points_out_of_order_are_refused(self):
        """MATLAB takes them in ascending order; this function asks for that order."""
        with pytest.raises(ValueError, match='x must be in ascending order.'):
            interp1_nearest([2.0, 0.0, 1.0, 3.0], [30.0, 10.0, 20.0, 40.0], [0.4])

    def test_unsigned_sample_points_out_of_order_are_refused(self):
        """An unsigned vector's own differences wrap round, so the order is judged on the doubles."""
        with pytest.raises(ValueError, match='x must be in ascending order.'):
            interp1_nearest(np.array([2, 1, 0], dtype=np.uint8), [30.0, 20.0, 10.0], [0.5])

    @pytest.mark.parametrize('bad_point', [np.nan, np.inf])
    def test_a_non_finite_sample_point_is_refused(self, bad_point):
        with pytest.raises(ValueError, match='x must not contain NaN or Inf elements.'):
            interp1_nearest([0.0, 1.0, bad_point], [10.0, 20.0, 30.0], [0.4])

    @pytest.mark.parametrize(
        ('sample_points', 'sample_values', 'queries', 'message'),
        [
            ([True, False], [10.0, 20.0], [0.4], 'x must be a real vector.'),
            ([0.0 + 1.0j, 1.0], [10.0, 20.0], [0.4], 'x must be a real vector.'),
            (['a', 'b'], [10.0, 20.0], [0.4], 'x must be a real vector.'),
            ([0.0, 1.0], [10.0 + 1.0j, 20.0], [0.4], 'v must be a real vector.'),
            ([0.0, 1.0], [True, False], [0.4], 'v must be a real vector.'),
            ([0.0, 1.0], ['a', 'b'], [0.4], 'v must be a real vector.'),
            ([0.0, 1.0], [10.0, 20.0], [0.4 + 1.0j], 'xq must be a real numeric array.'),
            ([0.0, 1.0], [10.0, 20.0], [True], 'xq must be a real numeric array.'),
            ([0.0, 1.0], [10.0, 20.0], ['a'], 'xq must be a real numeric array.'),
        ],
    )
    def test_arguments_of_the_wrong_kind_are_refused(self, sample_points, sample_values, queries, message):
        with pytest.raises(ValueError, match=message):
            interp1_nearest(sample_points, sample_values, queries)

    @pytest.mark.parametrize('extrapolation', ['linear', 'EXTRAP', 0.0])
    def test_an_extrapolation_other_than_extrap_is_refused(self, extrapolation):
        with pytest.raises(ValueError, match="extrapolation must be None or 'extrap'."):
            interp1_nearest([0.0, 1.0], [10.0, 20.0], [0.4], extrapolation)
