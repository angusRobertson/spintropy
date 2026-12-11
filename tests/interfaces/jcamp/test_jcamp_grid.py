"""Contract tests for interfaces/jcamp/jcamp_grid.py.

jcamp_grid turns an array and its axes into the blocks the JCAMP writer takes.
What it must get right is an ordering: which samples go on which page, and
which coordinates label that page. The tests state it as an identity that holds
whatever the function does inside: the page for indices (i2, i3) is the slice
``values[:, i2, i3]``, pages run with the second dimension fastest, and a
complex array gives its real page and then its imaginary page at each
coordinate. The bytes that MATLAB R2025b wrote for arrays sent through this
function are pinned in the tests of the three wrappers that call it.

Two shapes behave as MATLAB R2025b was measured to behave: a signal that is a
single column, with two or more axes, gives a page whose ordinate is a row
(size [1 4] for four points), and a single row gives one page per point (size
[1 1], four pages).
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.interfaces.jcamp.jcamp_export import jcamp_export
from spintropy.interfaces.jcamp.jcamp_grid import jcamp_grid

BLOCK = {'title': 'Grid', 'type': 'EMR SIMULATION', 'metadata': [['.METHOD', 'FID']]}


def grid(axes, signal, units=None, names=None, block=None):
    units = ['SECOND', 'TESLA', 'KELVIN'][: len(axes)] if units is None else units
    names = ['First', 'Second', 'Third'][: len(axes)] if names is None else names
    return jcamp_grid(axes, signal, units, names, dict(BLOCK) if block is None else block)


class TestOneAxis:
    def test_the_block_is_a_named_trace(self):
        axis = np.array([0.0, 0.5, 2.0])
        signal = np.array([1 + 2j, 3 - 4j, 5 + 0j])
        (block,) = grid([axis], signal, ['SECOND'], ['Delay'])
        assert block['x'] is axis and block['y'] is signal
        assert (block['xunits'], block['yunits']) == ('SECOND', 'ARBITRARY UNITS')
        assert (block['xname'], block['yname']) == ('Delay', 'Signal')
        assert (block['title'], block['type'], block['metadata']) == ('Grid', 'EMR SIMULATION', [['.METHOD', 'FID']])
        assert 'variables' not in block and 'pages' not in block

    def test_a_column_is_one_dimensional_or_n_by_one(self):
        axis = np.array([0.0, 0.5, 2.0])
        (flat,) = grid([axis], np.array([1.0, 2.0, 3.0]))
        (tall,) = grid([axis.reshape(-1, 1)], np.array([[1.0], [2.0], [3.0]]))
        assert np.array_equal(flat['y'], tall['y'].reshape(-1))

    def test_a_row_is_refused(self):
        with pytest.raises(ValueError, match='signal component dimensions must match the supplied axes'):
            grid([np.array([0.0, 0.5, 2.0])], np.array([[1.0, 2.0, 3.0]]))
        with pytest.raises(ValueError, match='a one-dimensional signal must be a column vector'):
            grid([np.array([0.0])], np.array([[1.0, 2.0, 3.0]]))


class TestNamedComponents:
    def test_each_component_is_a_block_named_in_its_title_and_metadata(self):
        block = dict(BLOCK)
        metadata = block['metadata']
        signal = {'pos': np.array([1.0, 2.0]), 'neg': np.array([3.0, 4.0])}
        blocks = grid([np.array([0.0, 1.0])], signal, block=block)
        assert [item['title'] for item in blocks] == ['Grid/pos', 'Grid/neg']
        assert blocks[0]['metadata'] == [['.METHOD', 'FID'], ['$SPINACH COMPONENT', 'pos']]
        assert blocks[1]['metadata'] == [['.METHOD', 'FID'], ['$SPINACH COMPONENT', 'neg']]
        assert np.array_equal(blocks[1]['y'], [3.0, 4.0])
        assert block['title'] == 'Grid' and metadata == [['.METHOD', 'FID']]

    def test_an_unnamed_array_adds_no_component_record(self):
        (block,) = grid([np.array([0.0, 1.0])], np.array([1.0, 2.0]))
        assert block['title'] == 'Grid' and block['metadata'] == [['.METHOD', 'FID']]


class TestPages:
    def test_two_dimensions_give_one_page_per_column(self):
        rows = np.array([0.0, 1.0, 2.0, 3.0])
        columns = np.array([10.0, 20.0, 45.0])
        values = np.arange(12.0).reshape(4, 3) ** 2
        (block,) = grid([rows, columns], values)
        assert [variable['symbol'] for variable in block['variables']] == ['X1', 'X2', 'Y']
        assert [variable['type'] for variable in block['variables']] == ['INDEPENDENT', 'INDEPENDENT', 'DEPENDENT']
        assert [variable['name'] for variable in block['variables']] == ['First', 'Second', 'Signal']
        assert [variable['units'] for variable in block['variables']] == ['SECOND', 'TESLA', 'ARBITRARY UNITS']
        assert len(block['pages']) == 3
        for k, page in enumerate(block['pages']):
            assert page['x'] is rows and (page['xvar'], page['yvar']) == ('X1', 'Y')
            assert page['coordinates'] == [['X2', columns[k]]]
            assert np.array_equal(page['y'], values[:, k])

    def test_a_complex_array_gives_a_real_and_an_imaginary_page_at_each_coordinate(self):
        values = np.arange(12.0).reshape(4, 3) + 1j * np.arange(12.0, 0.0, -1.0).reshape(4, 3)
        (block,) = grid([np.arange(4.0), np.array([10.0, 20.0, 45.0])], values)
        assert [variable['symbol'] for variable in block['variables']] == ['X1', 'X2', 'R', 'I']
        assert [variable['name'] for variable in block['variables']][2:] == ['Real signal', 'Imaginary signal']
        assert [page['yvar'] for page in block['pages']] == ['R', 'I'] * 3
        for k in range(3):
            assert np.array_equal(block['pages'][2 * k]['y'], values[:, k].real)
            assert np.array_equal(block['pages'][2 * k + 1]['y'], values[:, k].imag)
            assert block['pages'][2 * k]['coordinates'] == block['pages'][2 * k + 1]['coordinates']

    def test_an_array_of_complex_type_with_no_imaginary_part_still_gives_both_pages(self):
        (block,) = grid([np.arange(4.0), np.arange(3.0)], np.ones((4, 3), dtype=complex))
        assert [page['yvar'] for page in block['pages']] == ['R', 'I'] * 3
        assert np.array_equal(block['pages'][1]['y'], np.zeros(4))

    @pytest.mark.parametrize('order', ['C', 'F'])
    def test_three_dimensions_run_with_the_second_fastest(self, order):
        axes = [np.array([0.1, 0.2]), np.array([1.0, 2.0, 4.0]), np.array([0.0, 1.0, 2.0, 3.0])]
        values = np.array(np.random.default_rng(3).standard_normal((2, 3, 4)), order=order)
        (block,) = grid(axes, values)
        assert len(block['pages']) == 12
        for i3 in range(4):
            for i2 in range(3):
                page = block['pages'][i2 + 3 * i3]
                assert page['coordinates'] == [['X2', axes[1][i2]], ['X3', axes[2][i3]]]
                assert np.array_equal(page['y'], values[:, i2, i3])

    def test_a_dimension_past_the_end_of_the_shape_has_length_one(self):
        axes = [np.array([0.1, 0.2]), np.array([1.0, 2.0, 4.0]), np.array([7.0])]
        values = np.arange(6.0).reshape(2, 3)
        (short,) = grid(axes, values)
        (full,) = grid(axes, values.reshape(2, 3, 1))
        assert len(short['pages']) == len(full['pages']) == 3
        for k in range(3):
            assert short['pages'][k]['coordinates'] == [['X2', axes[1][k]], ['X3', 7.0]]
            assert np.array_equal(short['pages'][k]['y'], values[:, k])
            assert np.array_equal(full['pages'][k]['y'], values[:, k])

    def test_the_writer_takes_the_blocks(self):
        blocks = grid([np.arange(4.0), np.array([10.0, 20.0, 45.0])], np.arange(12.0).reshape(4, 3))
        blocks[0]['metadata'] = [['.DETECTION MODE', 'PULSE'], ['.METHOD', 'FID']]
        blocks[0]['type'] = 'EMR MEASUREMENT'
        text = jcamp_export({'title': 'T', 'origin': 'O', 'owner': 'W', 'blocks': blocks})
        assert '##VAR_NAME=First, Second, Signal\r\n' in text
        assert (
            '##PAGE=X2=45\r\n##NPOINTS=4\r\n##DATA TABLE=(X1++(Y..Y)), XYDATA\r\n0 2\r\n1 5\r\n2 8\r\n3 11\r\n' in text
        )


class TestSingleColumnsAndRows:
    def test_a_single_column_with_two_axes_gives_a_row_ordinate_that_the_writer_refuses(self):
        blocks = grid([np.arange(4.0), np.array([0.0])], np.arange(1.0, 5.0).reshape(-1, 1), ['SECOND', 'SECOND'])
        assert len(blocks[0]['pages']) == 1
        assert np.shape(blocks[0]['pages'][0]['y']) == (1, 4)
        blocks[0]['metadata'] = [['.DETECTION MODE', 'PULSE'], ['.METHOD', 'FID']]
        blocks[0]['type'] = 'EMR MEASUREMENT'
        with pytest.raises(ValueError, match='page x/y must be equally sized real floating-point columns'):
            jcamp_export({'title': 'T', 'origin': 'O', 'owner': 'W', 'blocks': blocks})

    def test_a_single_column_with_three_axes_does_the_same(self):
        axes = [np.arange(4.0), np.array([0.0]), np.array([5.0])]
        blocks = grid(axes, np.arange(1.0, 5.0).reshape(-1, 1))
        assert np.shape(blocks[0]['pages'][0]['y']) == (1, 4)

    def test_a_single_row_gives_one_page_per_point(self):
        blocks = grid([np.array([0.0]), np.arange(4.0)], np.arange(1.0, 5.0).reshape(1, -1), ['SECOND', 'SECOND'])
        assert len(blocks[0]['pages']) == 4
        assert [np.size(page['y']) for page in blocks[0]['pages']] == [1, 1, 1, 1]
        assert [float(np.reshape(page['y'], -1)[0]) for page in blocks[0]['pages']] == [1.0, 2.0, 3.0, 4.0]

    def test_a_single_point_is_neither(self):
        blocks = grid([np.array([0.0]), np.array([1.0])], np.array([[2.5]]))
        assert np.shape(blocks[0]['pages'][0]['y']) == (1,)

    def test_a_one_dimensional_array_of_several_points_is_refused_with_two_axes(self):
        with pytest.raises(ValueError, match='neither a column \\(N, 1\\) nor a row \\(1, N\\)'):
            grid([np.arange(4.0), np.array([0.0])], np.arange(1.0, 5.0))
        with pytest.raises(ValueError, match='neither a column \\(N, 1\\) nor a row \\(1, N\\)'):
            grid([np.array([0.0]), np.arange(4.0)], np.arange(1.0, 5.0))

    def test_a_one_dimensional_array_of_one_point_is_accepted_with_two_axes(self):
        blocks = grid([np.array([0.0]), np.array([1.0])], np.array([2.5]))
        assert len(blocks[0]['pages']) == 1


class TestRefusals:
    @pytest.mark.parametrize('axes', [(), [], np.arange(3.0), [np.arange(2.0)] * 4, None])
    def test_the_axes_are_a_list_of_one_to_three(self, axes):
        with pytest.raises(ValueError, match='axes must be a list containing one to three column vectors'):
            jcamp_grid(axes, np.arange(2.0), ['SECOND'], ['A'], dict(BLOCK))

    @pytest.mark.parametrize('units, names', [(['A'], ['A', 'B']), (['A', 'B'], ['A']), ('A', ['A']), (['A'], None)])
    def test_one_unit_and_one_name_per_axis(self, units, names):
        with pytest.raises(ValueError, match='units and names must be lists with one entry per axis'):
            jcamp_grid([np.arange(2.0)], np.arange(2.0), units, names, dict(BLOCK))

    @pytest.mark.parametrize(
        'axis',
        [
            np.arange(3),
            np.arange(3.0).reshape(1, -1),
            np.zeros(0),
            np.array([0.0, np.nan, 1.0]),
            np.array([0.0, np.inf, 1.0]),
            np.arange(3.0) + 0j,
            [0.0, 1.0, 2.0],
            np.zeros((3, 1, 1)),
        ],
    )
    def test_an_axis_is_a_non_empty_finite_real_floating_point_column(self, axis):
        with pytest.raises(ValueError, match='each axis must be a non-empty finite real floating-point column'):
            grid([axis], np.arange(3.0))

    @pytest.mark.parametrize('units, names', [([''], ['A']), (['A'], ['']), ([5], ['A']), (['A'], [None])])
    def test_units_and_names_are_non_empty_strings(self, units, names):
        with pytest.raises(ValueError, match='axis units and names must be non-empty strings'):
            jcamp_grid([np.arange(2.0)], np.arange(2.0), units, names, dict(BLOCK))

    @pytest.mark.parametrize('missing', ['title', 'type', 'metadata'])
    def test_the_block_has_its_three_fields(self, missing):
        block = dict(BLOCK)
        del block[missing]
        with pytest.raises(ValueError, match='block must contain title, type, and metadata'):
            grid([np.arange(2.0)], np.arange(2.0), block=block)
        with pytest.raises(ValueError, match='block must contain title, type, and metadata'):
            grid([np.arange(2.0)], np.arange(2.0), block=[])

    def test_an_empty_component_dict(self):
        with pytest.raises(ValueError, match='signal must be a non-empty dict of components'):
            grid([np.arange(2.0)], {})

    @pytest.mark.parametrize(
        'signal',
        [
            np.arange(2),
            np.zeros(0),
            np.array([1.0, np.inf]),
            np.array([1.0, complex(0, -np.inf)]),
            [1.0, 2.0],
            np.zeros((2, 1, 2)),
            None,
        ],
    )
    def test_a_component_is_a_floating_point_array_without_infinity(self, signal):
        with pytest.raises(ValueError, match='signal components must be floating-point arrays without infinity'):
            grid([np.arange(2.0)], signal)

    def test_missing_values_are_kept(self):
        (block,) = grid([np.arange(2.0)], np.array([np.nan, 1.0]))
        assert np.isnan(block['y'][0])

    def test_every_component_matches_the_axes(self):
        axes = [np.arange(4.0), np.arange(3.0)]
        with pytest.raises(ValueError, match='signal component dimensions must match the supplied axes'):
            grid(axes, np.zeros((3, 4)))
        with pytest.raises(ValueError, match='signal component dimensions must match the supplied axes'):
            grid(axes, {'pos': np.zeros((4, 3)), 'neg': np.zeros((3, 4))})
        with pytest.raises(ValueError, match='signal component dimensions must match the supplied axes'):
            grid([np.arange(4.0)], np.arange(5.0))
