"""Contract of `matload`, against MATLAB's built-in `load`.

MATLAB's `load` has no `.m` of its own, so the oracle is MATLAB itself. Every
MATLAB value below was printed by R2025b, loading the same grid files that ship
in `kernel/grids`, at 17 significant figures (`%.17g`, which gives back the
same double).

The version 7.3 files built here by hand copy the layout that R2025b's
`save -v7.3` wrote for the same variables, as h5py reads it
back: the dimensions of every array reversed, the class in a `MATLAB_class`
attribute, a char array as uint16 codes, a logical array as uint8, an empty
array as its dimensions under `MATLAB_empty`, a complex array as a compound of
`real` and `imag`, a cell as object references into `#refs#`, and a struct or
a sparse matrix as a group. The expected values come from MATLAB's own
semantics -- `reshape` fills column-major -- and from the classes that R2025b's
`save -v7` file of the same variables reloads as, not from this function.
"""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.io

from _paths import PACKAGE
from spintropy.matlab.matload import matload

GRIDS = PACKAGE / 'kernel' / 'grids'

# MATLAB R2025b, load('rep_3ang_12800pts.mat'): every column double, size [12800 1];
# v(1), v(2), v(end) and sum(v) for each
REP_3ANG_12800_MATLAB = {
    'alphas': (-2.4100188502898456, 2.9728477832287927, -1.3013081156316992, 26.177867227721229),
    'betas': (0.51725363693988702, 1.5225212623472251, 1.9868313652138028, 20106.165573809027),
    'gammas': (0.0062925151485917295, 2.1195778137866332, -2.558417250231408, 19.350286002214901),
    'weights': (7.8125000000000002e-05, 7.8125000000000002e-05, 7.8125000000000002e-05, 1.0000000000000688),
}

# MATLAB R2025b, load('leb_2ang_rank_5.mat'): every column double, size [14 1]
LEB_RANK_5_MATLAB = {
    'alphas': (0.0, 0.0, 0.0, 0.0),
    'betas': (1.5707963267948966, 1.5707963267948966, 2.1862760354652839, 21.991148575128552),
    'gammas': (0.0, 3.1415926535897931, -2.3561944901923448, 6.2831853071795853),
    'weights': (0.066666666666666999, 0.066666666666666999, 0.074999999999999997, 1.0000000000000018),
}


def _assert_matches_matlab(variables, expected, length):
    """Each column is a float64 MATLAB column, with MATLAB's ends and sum."""

    assert set(variables) == set(expected)
    for name, (first, second, last, total) in expected.items():
        column = variables[name]
        assert column.dtype == np.float64, name
        assert column.shape == (length, 1), name
        assert column[0, 0] == first, name
        assert column[1, 0] == second, name
        assert column[-1, 0] == last, name
        # MATLAB sums in its own order, so only the rounding of the sum may differ
        assert column.sum() == pytest.approx(total, rel=0, abs=1e-12 * np.abs(column).sum()), name


def _write_v73(path, entries):
    """Write an HDF5 file laid out as MATLAB's `save -v7.3` lays out a variable.

    *entries* maps a variable name to ``(stored, attributes)``: the array as
    h5py reads it back from MATLAB's file, and the attributes MATLAB set on it.
    """

    with h5py.File(path, 'w', userblock_size=512) as handle:
        for name, (stored, attributes) in entries.items():
            dataset = handle.create_dataset(name, data=stored)
            for key, value in attributes.items():
                dataset.attrs[key] = value
    return path


def _double(stored):
    """A double array as MATLAB stores it in a version 7.3 file."""

    return np.asarray(stored, dtype=np.float64), {'MATLAB_class': np.bytes_(b'double')}


class TestTheShippedGridsLoadAsMatlabLoadsThem:
    """Real files, one of each format, against values MATLAB printed."""

    def test_the_version_7_3_grid_loads_as_matlab_columns(self):
        """`rep_3ang_12800pts.mat` is HDF5, which `scipy.io.loadmat` refuses.

        h5py reads each column as 1x12800, so the shape pins the transpose.
        """

        assert h5py.is_hdf5(GRIDS / 'rep_3ang_12800pts.mat')

        variables = matload(GRIDS / 'rep_3ang_12800pts.mat')

        _assert_matches_matlab(variables, REP_3ANG_12800_MATLAB, 12800)

    def test_a_double_stored_as_uint8_comes_back_float64(self):
        """`leb_2ang_rank_5.mat` stores its all-zero alphas as uint8.

        MATLAB's load returns them as a double column, and so does matload.
        """

        assert scipy.io.loadmat(GRIDS / 'leb_2ang_rank_5.mat')['alphas'].dtype == np.uint8

        variables = matload(GRIDS / 'leb_2ang_rank_5.mat')

        _assert_matches_matlab(variables, LEB_RANK_5_MATLAB, 14)
        assert not np.any(variables['alphas'])

    def test_both_formats_give_the_same_variables_and_shapes(self):
        """A v5 grid and a v7.3 grid of one family come back alike."""

        version_5 = matload(GRIDS / 'rep_2ang_12800pts_sph.mat')
        version_7_3 = matload(GRIDS / 'rep_2ang_25600pts_sph.mat')

        assert set(version_5) == set(version_7_3) == {'alphas', 'betas', 'gammas', 'weights'}
        assert {name: value.shape for name, value in version_5.items()} == dict.fromkeys(version_5, (12800, 1))
        assert {name: value.shape for name, value in version_7_3.items()} == dict.fromkeys(version_7_3, (25600, 1))
        assert {value.dtype for value in (*version_5.values(), *version_7_3.values())} == {np.dtype(np.float64)}
        assert version_5['weights'].sum() == pytest.approx(1.0, abs=1e-12)
        assert version_7_3['weights'].sum() == pytest.approx(1.0, abs=1e-12)

    def test_a_name_without_an_extension_finds_the_mat_file(self):
        """MATLAB R2025b's load of `.../leb_2ang_rank_5` read `leb_2ang_rank_5.mat`."""

        without_extension = matload(str(GRIDS / 'leb_2ang_rank_5'))
        with_extension = matload(str(GRIDS / 'leb_2ang_rank_5.mat'))

        assert set(without_extension) == set(with_extension)
        for name, value in with_extension.items():
            np.testing.assert_array_equal(without_extension[name], value)


class TestTheVersion73LayoutComesBackInMatlabOrientation:
    """Arrays whose element order would show a missing or wrong transpose."""

    def test_a_matrix_and_a_three_way_array(self, tmp_path):
        """`reshape(1:6,2,3)` and `reshape(1:24,2,3,4)` fill column-major."""

        path = _write_v73(
            tmp_path / 'orientation.mat',
            {
                'mat': _double([[1, 2], [3, 4], [5, 6]]),
                'cube': _double(np.arange(1, 25).reshape(4, 3, 2)),
                'col': _double([[1, 2, 3]]),
                'row': _double([[1], [2], [3]]),
                'scal': _double([[7.5]]),
            },
        )

        variables = matload(path)

        np.testing.assert_array_equal(variables['mat'], np.arange(1.0, 7.0).reshape(2, 3, order='F'))
        np.testing.assert_array_equal(variables['cube'], np.arange(1.0, 25.0).reshape(2, 3, 4, order='F'))
        np.testing.assert_array_equal(variables['col'], [[1.0], [2.0], [3.0]])
        np.testing.assert_array_equal(variables['row'], [[1.0, 2.0, 3.0]])
        np.testing.assert_array_equal(variables['scal'], [[7.5]])
        assert variables['mat'].dtype == np.float64

    @pytest.mark.parametrize(
        ('name', 'stored', 'attributes', 'expected'),
        [
            (
                'sgl',
                np.array([[1.5, 2.5]], dtype=np.float32),
                {'MATLAB_class': np.bytes_(b'single')},
                np.array([[1.5], [2.5]], dtype=np.float32),
            ),
            (
                'i16',
                np.array([[-3], [4]], dtype=np.int16),
                {'MATLAB_class': np.bytes_(b'int16')},
                np.array([[-3, 4]], dtype=np.int16),
            ),
            (
                'u8',
                np.array([[1, 3], [2, 4]], dtype=np.uint8),
                {'MATLAB_class': np.bytes_(b'uint8')},
                np.array([[1, 2], [3, 4]], dtype=np.uint8),
            ),
            (
                'lgc',
                np.array([[1], [0], [1]], dtype=np.uint8),
                {'MATLAB_class': np.bytes_(b'logical'), 'MATLAB_int_decode': np.int32(1)},
                np.array([[True, False, True]]),
            ),
        ],
    )
    def test_each_class_keeps_the_dtype_matlab_gives_it(self, tmp_path, name, stored, attributes, expected):
        """single, int16, uint8 and logical, as the `-v7` file reloads them."""

        path = _write_v73(tmp_path / f'{name}.mat', {name: (stored, attributes)})

        value = matload(path)[name]

        assert value.dtype == expected.dtype
        np.testing.assert_array_equal(value, expected)

    @pytest.mark.parametrize(
        'expected',
        [
            np.arange(1.0, 7.0).reshape(2, 3, order='F'),
            np.array([[1.5], [2.5]], dtype=np.float32),
            np.array([[-3, 4]], dtype=np.int16),
            np.array([[1, 2], [3, 4]], dtype=np.uint8),
            np.array([[True, False, True]]),
        ],
    )
    def test_the_two_formats_load_one_array_alike(self, tmp_path, expected):
        """The same array, through `scipy.io.savemat` and through the v7.3 layout."""

        matlab_class = {'float64': 'double', 'float32': 'single', 'bool': 'logical'}.get(
            expected.dtype.name, expected.dtype.name
        )
        stored = expected.T.astype(np.uint8) if expected.dtype == np.bool_ else expected.T
        version_7_3 = _write_v73(
            tmp_path / 'v73.mat', {'value': (stored, {'MATLAB_class': np.bytes_(matlab_class.encode())})}
        )
        version_5 = tmp_path / 'v5.mat'
        scipy.io.savemat(version_5, {'value': expected})

        from_version_5 = matload(version_5)['value']
        from_version_7_3 = matload(version_7_3)['value']

        assert from_version_5.dtype == from_version_7_3.dtype == expected.dtype
        np.testing.assert_array_equal(from_version_5, expected)
        np.testing.assert_array_equal(from_version_7_3, expected)


class TestWhatCannotBeReadIsRefusedByName:
    """Nothing is returned in a form MATLAB's load would not give."""

    def test_a_char_array_is_refused(self, tmp_path):
        """`'abc'`: uint16 character codes, which would otherwise read as numbers."""

        path = _write_v73(
            tmp_path / 'char.mat',
            {
                'col': _double([[1, 2, 3]]),
                'chr': (
                    np.array([[97], [98], [99]], dtype=np.uint16),
                    {'MATLAB_class': np.bytes_(b'char'), 'MATLAB_int_decode': np.int32(2)},
                ),
            },
        )

        with pytest.raises(NotImplementedError, match=r"variable 'chr' .*MATLAB class 'char'"):
            matload(path)

    def test_an_empty_array_is_refused(self, tmp_path):
        """`zeros(0,3)`: stored as its dimensions, which would otherwise read as data."""

        path = _write_v73(
            tmp_path / 'empty.mat',
            {
                'emp': (
                    np.array([0, 3], dtype=np.uint64),
                    {'MATLAB_class': np.bytes_(b'double'), 'MATLAB_empty': np.uint8(1)},
                )
            },
        )

        with pytest.raises(NotImplementedError, match=r"variable 'emp' .*an empty double array"):
            matload(path)

    def test_a_complex_array_is_refused(self, tmp_path):
        """A compound of real and imaginary parts."""

        compound = np.zeros((2, 2), dtype=[('real', '<f8'), ('imag', '<f8')])
        compound['real'] = [[1, 5], [3, 0]]
        compound['imag'] = [[2, 0], [-4, 6]]
        path = _write_v73(tmp_path / 'complex.mat', {'cplx': (compound, {'MATLAB_class': np.bytes_(b'double')})})

        with pytest.raises(NotImplementedError, match=r"variable 'cplx' .*a complex double array"):
            matload(path)

    def test_a_cell_is_refused(self, tmp_path):
        """`{1,'two'}`: object references into `#refs#`, which is not a variable."""

        path = tmp_path / 'cell.mat'
        with h5py.File(path, 'w', userblock_size=512) as handle:
            references = handle.create_group('#refs#')
            first = references.create_dataset('a', data=np.array([[1.0]]))
            first.attrs['MATLAB_class'] = np.bytes_(b'double')
            second = references.create_dataset('b', data=np.array([[116], [119], [111]], dtype=np.uint16))
            second.attrs['MATLAB_class'] = np.bytes_(b'char')
            cell = handle.create_dataset('cel', data=np.array([[first.ref], [second.ref]], dtype=h5py.ref_dtype))
            cell.attrs['MATLAB_class'] = np.bytes_(b'cell')

        with pytest.raises(NotImplementedError, match=r"variable 'cel' .*MATLAB class 'cell'"):
            matload(path)

    def test_a_struct_is_refused(self, tmp_path):
        """`struct('a',1,'b',[2 3])`: a group of its fields."""

        path = tmp_path / 'struct.mat'
        with h5py.File(path, 'w', userblock_size=512) as handle:
            record = handle.create_group('st')
            record.attrs['MATLAB_class'] = np.bytes_(b'struct')
            record.create_dataset('a', data=np.array([[1.0]])).attrs['MATLAB_class'] = np.bytes_(b'double')
            record.create_dataset('b', data=np.array([[2.0], [3.0]])).attrs['MATLAB_class'] = np.bytes_(b'double')

        with pytest.raises(NotImplementedError, match=r"variable 'st' .*MATLAB class 'struct'"):
            matload(path)

    def test_a_sparse_matrix_is_refused(self, tmp_path):
        """`sparse([1 0; 0 2])`: a group of its compressed columns."""

        path = tmp_path / 'sparse.mat'
        with h5py.File(path, 'w', userblock_size=512) as handle:
            matrix = handle.create_group('spm')
            matrix.attrs['MATLAB_class'] = np.bytes_(b'double')
            matrix.attrs['MATLAB_sparse'] = np.uint64(2)
            matrix.create_dataset('data', data=np.array([1.0, 2.0]))
            matrix.create_dataset('ir', data=np.array([0, 1], dtype=np.uint64))
            matrix.create_dataset('jc', data=np.array([0, 1, 2], dtype=np.uint64))

        with pytest.raises(NotImplementedError, match=r"variable 'spm' .*a sparse double matrix"):
            matload(path)

    def test_a_complex_array_in_a_version_5_file_never_loses_its_imaginary_part(self, tmp_path):
        """Under `mat_dtype=True`, scipy 1.16.1 returns only the real part, with a warning.

        matload refuses the file instead. Should a later scipy keep the
        imaginary part, the value must then come back whole.
        """

        value = np.array([[1.5 + 2.25j, 3.0 - 4.5j]])
        path = tmp_path / 'complex.mat'
        scipy.io.savemat(path, {'z': value})

        try:
            loaded = matload(path)
        except NotImplementedError as refusal:
            assert 'imaginary part' in str(refusal)
        else:
            np.testing.assert_array_equal(loaded['z'], value)


class TestTheFileName:
    """What MATLAB's load is given, and what this refuses before reading."""

    def test_the_entries_about_the_file_are_not_variables(self):
        """`__header__`, `__version__` and `__globals__` are scipy's, not MATLAB's."""

        assert set(matload(GRIDS / 'leb_2ang_rank_5.mat')) == {'alphas', 'betas', 'gammas', 'weights'}

    def test_a_missing_file_raises(self, tmp_path):
        """Both spellings name the .mat file that is not there."""

        with pytest.raises(FileNotFoundError, match='absent.mat'):
            matload(tmp_path / 'absent.mat')
        with pytest.raises(FileNotFoundError, match='absent.mat'):
            matload(str(tmp_path / 'absent'))

    @pytest.mark.parametrize('file_name', [42, None, b'grid.mat', ['grid.mat']])
    def test_a_file_name_that_is_not_text_is_refused(self, file_name):
        with pytest.raises(ValueError, match='file_name must be a character string or a path'):
            matload(file_name)

    def test_a_path_object_is_accepted(self):
        assert set(matload(Path(GRIDS) / 'leb_2ang_rank_5.mat')) == {'alphas', 'betas', 'gammas', 'weights'}


class TestEveryShippedGridIsAMatlabColumnGrid:
    """Every grid in `kernel/grids`, against facts that need no reading of a loader.

    Each holds `alphas`, `betas`, `gammas` and `weights` as double columns
    (MATLAB's `whos -file` class for all of them). A whole-sphere REPULSION or
    icosahedral grid names its point count in its file name, which fixes the
    column length (a `_hem` or `_oct` grid is a part of the sphere so named,
    and holds fewer); the weights of a quadrature sum to one; and a polar angle
    lies in [0, pi]. Four of the grids are version 7.3 files.
    """

    @pytest.mark.parametrize('grid_file', sorted(GRIDS.glob('*.mat')), ids=lambda path: path.name)
    def test_the_grid_is_four_double_columns_of_its_named_size(self, grid_file):
        variables = matload(grid_file)

        assert set(variables) == {'alphas', 'betas', 'gammas', 'weights'}
        lengths = {variables[name].shape[0] for name in variables}
        assert len(lengths) == 1
        (length,) = lengths
        for name, value in variables.items():
            assert value.dtype == np.float64, name
            assert value.shape == (length, 1), name
        named_size = re.search(r'_(\d+)pts(_sph)?\.mat$', grid_file.name)
        if named_size is not None:
            assert length == int(named_size.group(1))
        assert variables['weights'].sum() == pytest.approx(1.0, rel=0, abs=1e-10)
        assert np.all(variables['betas'] >= -1e-12)
        assert np.all(variables['betas'] <= np.pi + 1e-12)

    def test_four_of_them_are_version_7_3(self):
        """The version 7.3 branch is reached by real files, not only by built ones."""

        version_7_3 = sorted(path.name for path in GRIDS.glob('*.mat') if h5py.is_hdf5(path))

        assert version_7_3 == [
            'rep_2ang_25600pts_hem.mat',
            'rep_2ang_25600pts_oct.mat',
            'rep_2ang_25600pts_sph.mat',
            'rep_3ang_12800pts.mat',
        ]

    @pytest.mark.parametrize(
        'grid_file',
        sorted(path for path in GRIDS.glob('*.mat') if not h5py.is_hdf5(path)),
        ids=lambda path: path.name,
    )
    def test_a_version_5_grid_keeps_every_stored_value(self, grid_file):
        """`mat_dtype` changes the dtype only: each value is the stored one, as a double."""

        stored = scipy.io.loadmat(grid_file)
        variables = matload(grid_file)

        for name, value in variables.items():
            np.testing.assert_array_equal(value, stored[name].astype(np.float64), err_msg=name)
