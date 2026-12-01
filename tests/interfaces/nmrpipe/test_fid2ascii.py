"""Byte-parity tests for interfaces/nmrpipe/fid2ascii.py.

Every expected text is what MATLAB R2025b's fid2ascii.m wrote for the same
array. The file is read by whatever external program processes the data, so
the text is the contract: the columns, the order of the lines, and the space
fprintf leaves before each newline.

Three things the .m does that are easy to lose:

- **isvector is true of a row, a column and a scalar**, so a column FID, the
  shape of every MATLAB FID, is written as ``n value`` and not ``n k value``.
- **%12.8E spells the non-finite doubles NaN, Inf and -Inf**, where Python's E
  upper-cases them.
- **fid(n) narrows a zero imaginary part away**, so imag(fid(n)) of a -0 is +0.

The fourth is how the .m treats an index it should not:

- **[n value] takes the class of the value**, so past the maximum of an integer
  class every index reads that maximum, and the indices stop being unique. That
  is Spinach's defect, and fid2ascii writes what the .m writes.
"""

from __future__ import annotations

import hashlib
import importlib

import numpy as np
import pytest

from spintropy.interfaces.nmrpipe.fid2ascii import fid2ascii

COLUMN_TEXT = '1 1.00000000E+00 \n2 3.00000000E+00 \n3 2.00000000E+00 \n4 4.00000000E+00 \n'

# (the array, MATLAB's spelling of it, what fid2ascii.m wrote)
CASES = {
    'column': (np.array([[1 + 2j], [3 + 4j]]), '[1+2i;3+4i]', COLUMN_TEXT),
    'row': (np.array([[1 + 2j, 3 + 4j]]), '[1+2i 3+4i]', COLUMN_TEXT),
    'scalar_2d': (np.array([[5 + 0j]]), '5+0i', '1 5.00000000E+00 \n2 0.00000000E+00 \n'),
    'real_column': (
        np.array([[1.0], [2.0]]),
        '[1;2]',
        '1 1.00000000E+00 \n2 2.00000000E+00 \n3 0.00000000E+00 \n4 0.00000000E+00 \n',
    ),
    'empty_row': (np.zeros((1, 0)), 'zeros(1,0)', ''),
    'empty_column': (np.zeros((0, 1)), 'zeros(0,1)', ''),
    'empty': (np.zeros((0, 0)), 'zeros(0,0)', ''),
    'empty_matrix': (np.zeros((0, 3)), 'zeros(0,3)', ''),
    'matrix': (
        np.array([[1 + 2j, 3 + 0j], [4 + 0j, 5j]]),
        '[1+2i 3;4 5i]',
        '1 1 1.00000000E+00 \n2 1 4.00000000E+00 \n3 1 2.00000000E+00 \n4 1 0.00000000E+00 \n'
        '1 2 3.00000000E+00 \n2 2 0.00000000E+00 \n3 2 0.00000000E+00 \n4 2 5.00000000E+00 \n',
    ),
    'three_dimensional': (
        np.array([[[1, 3], [2, 4j]]]),
        'cat(3,[1 2],[3 4i])',
        '1 1 1 1.00000000E+00 \n2 1 1 0.00000000E+00 \n1 2 1 2.00000000E+00 \n2 2 1 0.00000000E+00 \n'
        '1 1 2 3.00000000E+00 \n2 1 2 0.00000000E+00 \n1 2 2 0.00000000E+00 \n2 2 2 4.00000000E+00 \n',
    ),
    'non_finite_complex': (
        np.array([[complex(np.nan, np.inf)], [complex(-np.inf, -0.0)]]),
        '[complex(NaN,Inf);complex(-Inf,-0)]',
        '1          NaN \n2         -Inf \n3          Inf \n4 0.00000000E+00 \n',
    ),
    'non_finite_real': (
        np.array([[np.nan], [np.inf], [-np.inf]]),
        '[NaN;Inf;-Inf]',
        '1          NaN \n2          Inf \n3         -Inf \n4 0.00000000E+00 \n5 0.00000000E+00 \n6 0.00000000E+00 \n',
    ),
    'magnitudes': (
        np.array([[1.5e-300], [1.5e300], [123456.789]]),
        '[1.5e-300;1.5e300;123456.789]',
        '1 1.50000000E-300 \n2 1.50000000E+300 \n3 1.23456789E+05 \n'
        '4 0.00000000E+00 \n5 0.00000000E+00 \n6 0.00000000E+00 \n',
    ),
    'minus_zero_real': (
        np.array([[-0.0], [1.0]]),
        '[-0;1]',
        '1 -0.00000000E+00 \n2 1.00000000E+00 \n3 0.00000000E+00 \n4 0.00000000E+00 \n',
    ),
    'minus_zero_imag': (
        np.array([[complex(1, -0.0)], [complex(2, 1)]]),
        'complex([1;2],[-0;1])',
        '1 1.00000000E+00 \n2 2.00000000E+00 \n3 0.00000000E+00 \n4 1.00000000E+00 \n',
    ),
    'int32_column': (
        np.array([[1], [-2]], dtype=np.int32),
        'int32([1;-2])',
        '1 1.00000000E+00 \n2 -2.00000000E+00 \n3 0.00000000E+00 \n4 0.00000000E+00 \n',
    ),
    'single_column': (
        np.array([[1.5], [2.0]], dtype=np.float32),
        'single([1.5;2])',
        '1 1.50000000E+00 \n2 2.00000000E+00 \n3 0.00000000E+00 \n4 0.00000000E+00 \n',
    ),
}


class TestItWritesWhatMatlabWrites:
    @pytest.mark.parametrize('name', sorted(CASES))
    def test_the_file_is_byte_identical(self, tmp_path, name):
        fid, _, expected = CASES[name]
        target = tmp_path / 'fid.txt'
        fid2ascii(str(target), fid)
        assert target.read_text() == expected


# More files from fid2ascii.m, for arrays built with reshape in MATLAB's column-major order
MORE_MATLAB_FILES = {
    # [1+2i 3+4i 5-6i]
    'row_of_three': (
        np.array([[1 + 2j, 3 + 4j, 5 - 6j]]),
        '1 1.00000000E+00 \n2 3.00000000E+00 \n3 5.00000000E+00 \n'
        '4 2.00000000E+00 \n5 4.00000000E+00 \n6 -6.00000000E+00 \n',
    ),
    # reshape((1:4)+1i*(4:-1:1),2,1,2): not a vector, because it has a third dimension
    'cube_2x1x2': (
        (np.arange(1, 5) + 1j * np.arange(4, 0, -1)).reshape((2, 1, 2), order='F'),
        '1 1 1 1.00000000E+00 \n2 1 1 2.00000000E+00 \n3 1 1 4.00000000E+00 \n4 1 1 3.00000000E+00 \n'
        '1 1 2 3.00000000E+00 \n2 1 2 4.00000000E+00 \n3 1 2 2.00000000E+00 \n4 1 2 1.00000000E+00 \n',
    ),
    # [complex(-0,-0) complex(1,-0);complex(0,1) complex(-0,2)]
    'minus_zero_matrix': (
        np.array([[complex(-0.0, -0.0), complex(1, -0.0)], [complex(0, 1), complex(-0.0, 2)]]),
        '1 1 -0.00000000E+00 \n2 1 0.00000000E+00 \n3 1 0.00000000E+00 \n4 1 1.00000000E+00 \n'
        '1 2 1.00000000E+00 \n2 2 -0.00000000E+00 \n3 2 0.00000000E+00 \n4 2 2.00000000E+00 \n',
    ),
    # reshape([complex(-0,-0) complex(1,-0) complex(0,1) complex(-0,2)],1,2,2)
    'minus_zero_cube': (
        np.array([complex(-0.0, -0.0), complex(1, -0.0), complex(0, 1), complex(-0.0, 2)]).reshape(
            (1, 2, 2), order='F'
        ),
        '1 1 1 -0.00000000E+00 \n2 1 1 0.00000000E+00 \n1 2 1 1.00000000E+00 \n2 2 1 0.00000000E+00 \n'
        '1 1 2 0.00000000E+00 \n2 1 2 1.00000000E+00 \n1 2 2 -0.00000000E+00 \n2 2 2 2.00000000E+00 \n',
    ),
    # [complex(NaN,Inf);complex(-Inf,NaN);complex(1e100,-1e-100)]
    'non_finite_and_three_digit_exponents': (
        np.array([[complex(np.nan, np.inf)], [complex(-np.inf, np.nan)], [complex(1e100, -1e-100)]]),
        '1          NaN \n2         -Inf \n3 1.00000000E+100 \n4          Inf \n5          NaN \n6 -1.00000000E-100 \n',
    ),
    # single([0.1;0.2]): the double nearest the single, not the shortest text
    'single_column_of_tenths': (
        np.array([[0.1], [0.2]], dtype=np.float32),
        '1 1.00000001E-01 \n2 2.00000003E-01 \n3 0.00000000E+00 \n4 0.00000000E+00 \n',
    ),
    # single([0.1+0.2i;0.3])
    'single_complex': (
        np.array([[0.1 + 0.2j], [0.3]], dtype=np.complex64),
        '1 1.00000001E-01 \n2 3.00000012E-01 \n3 2.00000003E-01 \n4 0.00000000E+00 \n',
    ),
}


class TestMoreFilesFromMatlab:
    @pytest.mark.parametrize('name', sorted(MORE_MATLAB_FILES))
    def test_the_file_is_byte_identical(self, tmp_path, name):
        fid, expected = MORE_MATLAB_FILES[name]
        target = tmp_path / 'fid.txt'
        fid2ascii(str(target), fid)
        assert target.read_bytes() == expected.encode()

    @pytest.mark.parametrize('shape', [(5, 1), (1, 5)])
    def test_a_vector_has_twice_its_points_and_two_columns_on_every_line(self, tmp_path, shape):
        """An identity of the vector branch: 2N lines, numbered 1 to 2N, each with one index."""
        target = tmp_path / 'fid.txt'
        fid2ascii(str(target), (np.arange(1, 6) * (1 + 1j)).reshape(shape))
        lines = target.read_text().splitlines()
        assert [int(line.split()[0]) for line in lines] == list(range(1, 11))
        assert all(len(line.split()) == 2 for line in lines)


class TestAOneDimensionalArrayIsAVector:
    """A 1-D array has no MATLAB counterpart of its own: it is the Python spelling of a vector."""

    def test_it_reads_as_a_column_does(self, tmp_path):
        target = tmp_path / 'fid.txt'
        fid2ascii(str(target), np.array([1 + 2j, 3 + 4j]))
        assert target.read_text() == COLUMN_TEXT

    def test_a_zero_dimensional_array_is_a_scalar(self, tmp_path):
        target = tmp_path / 'fid.txt'
        fid2ascii(str(target), np.array(5 + 0j))
        assert target.read_text() == '1 5.00000000E+00 \n2 0.00000000E+00 \n'


def _saw(count, modulus, dtype):
    """MATLAB's X(mod(1:count,modulus)), the values of the long files below."""

    return (np.arange(1, count + 1) % modulus).astype(dtype)


# (the array, its MATLAB spelling, the sha256 of the bytes R2025b's fid2ascii.m wrote for it)
SATURATED_FILES = {
    'int8_row': (
        _saw(130, 100, np.int8).reshape(1, -1),
        "int8(mod((1:130)',100)')",
        '94de3ae5e0d313a001091b516234c58b8cd356cc3af0109e332fffef76f2e44a',
    ),
    'uint8_column': (
        _saw(300, 200, np.uint8).reshape(-1, 1),
        "uint8(mod((1:300)',200))",
        'c27f1985caa0ccb3f25c578b68984c9eb38edbd476e30cb3410692b0b1e3e46d',
    ),
    'int8_negative_column': (
        (-_saw(130, 100, np.int16)).astype(np.int8).reshape(-1, 1),
        "int8(-mod((1:130)',100))",
        'f2078cd85ccde15c664eb5affe68b9e5631fffd752412f509311e3773378f320',
    ),
    'int16_column': (
        _saw(33000, 1000, np.int16).reshape(-1, 1),
        "int16(mod((1:33000)',1000))",
        '29cef5467e9567c3f6e874ad0b04bd3eb5b4c07e9bc1df545937c892d82b95ab',
    ),
    'uint16_column': (
        _saw(66000, 1000, np.uint16).reshape(-1, 1),
        "uint16(mod((1:66000)',1000))",
        'b50a90c8cf276d2d14b9a42400e5ad723d9a3a80e3b97ca9e69f373af0d68a63',
    ),
    'int8_matrix_of_many_columns': (
        _saw(260, 100, np.int8).reshape((2, 130), order='F'),
        'int8(reshape(mod(1:260,100),2,130))',
        '172643f9c18b1060cff15c32ba95a04280e3364c5d00f4158f7ca0d3bf081acb',
    ),
    'uint8_matrix_of_many_rows': (
        _saw(600, 200, np.uint8).reshape((300, 2), order='F'),
        'uint8(reshape(mod(1:600,200),300,2))',
        '239118936877be0043374a74f2f4c6a1a011bb6646d099a6b0dbf5b2d64b5094',
    ),
    'int8_cube_of_many_pages': (
        _saw(130, 100, np.int8).reshape((1, 1, 130), order='F'),
        'reshape(int8(mod(1:130,100)),1,1,130)',
        '5254783cb0346fbab905a102c8c7df9d9c9f73f9ef4ec99b097a5dbd74ed3aec',
    ),
    'int8_cube_of_many_rows': (
        _saw(260, 100, np.int8).reshape((130, 1, 2), order='F'),
        'reshape(int8(mod(1:260,100)),130,1,2)',
        'f6be4e923562a95cd35caf25b8ada613b018ebfda9aff56aae2f6d63a703ef87',
    ),
}


class TestTheIndexTakesTheClassOfTheValue:
    """fid2ascii.m writes [n value], and that concatenation converts n to the class of the value."""

    @pytest.mark.parametrize('name', sorted(SATURATED_FILES))
    def test_the_file_is_the_one_matlab_wrote(self, tmp_path, name):
        fid, _, expected = SATURATED_FILES[name]
        target = tmp_path / 'fid.txt'
        fid2ascii(str(target), fid)
        assert hashlib.sha256(target.read_bytes()).hexdigest() == expected

    def test_a_row_index_stops_at_the_class_maximum(self, tmp_path):
        """The lines of R2025b's file where int8 runs out, and the last line of its imaginary half."""
        target = tmp_path / 'fid.txt'
        fid2ascii(str(target), SATURATED_FILES['int8_row'][0])
        lines = target.read_text().splitlines(keepends=True)
        assert lines[126:129] == ['127 2.70000000E+01 \n', '127 2.80000000E+01 \n', '127 2.90000000E+01 \n']
        assert lines[-1] == '127 0.00000000E+00 \n'
        assert len(lines) == 260

    def test_every_index_of_a_line_saturates(self, tmp_path):
        """R2025b's last lines: the column index of a matrix and the page index of a cube saturate as a row's does."""
        matrix = tmp_path / 'matrix.txt'
        fid2ascii(str(matrix), SATURATED_FILES['int8_matrix_of_many_columns'][0])
        assert matrix.read_text().splitlines(keepends=True)[-1] == '4 127 0.00000000E+00 \n'

        cube = tmp_path / 'cube.txt'
        fid2ascii(str(cube), SATURATED_FILES['int8_cube_of_many_pages'][0])
        assert cube.read_text().splitlines(keepends=True)[-1] == '2 1 127 0.00000000E+00 \n'

    @pytest.mark.parametrize(
        ('dtype', 'expected'),
        [(np.int8, '127'), (np.uint8, '255'), (np.int16, '32767'), (np.uint16, '65535'), (np.int32, '100000')],
    )
    def test_the_maximum_is_the_class_maximum(self, dtype, expected):
        from spintropy.interfaces.nmrpipe.fid2ascii import _index_text

        assert _index_text(100000, np.dtype(dtype)) == expected

    # fmt: off
    # n, and the integer sprintf('%d',[n single(1.5)]) printed on R2025b
    SINGLE_INDEX = [
        (1,        '1'),
        (16777215, '16777215'),
        (16777216, '16777216'),
        (16777217, '16777216'),
        (16777218, '16777218'),
        (16777219, '16777220'),
        (16777220, '16777220'),
        (33554433, '33554432'),
        (33554435, '33554436'),
    ]
    # fmt: on

    @pytest.mark.parametrize(('index', 'expected'), SINGLE_INDEX)
    def test_single_rounds_the_index_as_matlab_does(self, index, expected):
        from spintropy.interfaces.nmrpipe.fid2ascii import _index_text

        assert _index_text(index, np.dtype(np.float32)) == expected

    @pytest.mark.parametrize('index', [1, 127, 128, 16777217, 33554435])
    def test_a_double_keeps_the_true_index(self, index):
        from spintropy.interfaces.nmrpipe.fid2ascii import _index_text

        assert _index_text(index, np.dtype(np.float64)) == str(index)

    @pytest.mark.parametrize(
        ('dtype', 'value_class'),
        [
            (np.complex64, np.float32),
            (np.float32, np.float32),
            (np.complex128, np.float64),
            (np.float64, np.float64),
            (np.int8, np.int8),
        ],
    )
    def test_a_complex_value_is_its_real_class(self, tmp_path, monkeypatch, dtype, value_class):
        """[n real(fid(n))] concatenates with a real part, so a complex64 FID indexes as single."""
        module = importlib.import_module('spintropy.interfaces.nmrpipe.fid2ascii')
        seen = []
        original = module._index_text

        def recording_index_text(index, given_class):
            seen.append(given_class)
            return original(index, given_class)

        monkeypatch.setattr(module, '_index_text', recording_index_text)
        fid2ascii(str(tmp_path / 'fid.txt'), np.array([[1], [2]], dtype=dtype))

        assert set(seen) == {np.dtype(value_class)}

    @pytest.mark.parametrize('dtype', [np.int32, np.int64])
    def test_a_wide_integer_class_below_its_maximum_writes_the_true_index(self, tmp_path, dtype):
        """R2025b's file for int32([1;-2;3]) and for int64([1;-2;3]), the same bytes."""
        target = tmp_path / 'fid.txt'
        fid2ascii(str(target), np.array([[1], [-2], [3]], dtype=dtype))
        assert target.read_text() == (
            '1 1.00000000E+00 \n2 -2.00000000E+00 \n3 3.00000000E+00 \n'
            '4 0.00000000E+00 \n5 0.00000000E+00 \n6 0.00000000E+00 \n'
        )

    def test_an_unsigned_wide_class_below_its_maximum_writes_the_true_index(self, tmp_path):
        """R2025b's file for uint64([1;2;3])."""
        target = tmp_path / 'fid.txt'
        fid2ascii(str(target), np.array([[1], [2], [3]], dtype=np.uint64))
        assert target.read_text() == (
            '1 1.00000000E+00 \n2 2.00000000E+00 \n3 3.00000000E+00 \n'
            '4 0.00000000E+00 \n5 0.00000000E+00 \n6 0.00000000E+00 \n'
        )

    def test_a_double_fid_past_the_int8_maximum_keeps_its_indices(self, tmp_path):
        """The class decides, not the length: the same long column in double is numbered 1 to 2N."""
        target = tmp_path / 'fid.txt'
        fid2ascii(str(target), _saw(130, 100, np.float64).reshape(-1, 1))
        lines = target.read_text().splitlines()
        assert [int(line.split()[0]) for line in lines] == list(range(1, 261))


class TestGrumble:
    def test_a_list_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match='numpy array'):
            fid2ascii(str(tmp_path / 'fid.txt'), [1.0, 2.0])

    def test_a_logical_array_is_refused(self, tmp_path):
        """isnumeric is false of a logical: fid2ascii.m says 'fid must be numeric.'"""
        with pytest.raises(ValueError, match='fid must be numeric'):
            fid2ascii(str(tmp_path / 'fid.txt'), np.array([[True], [False]]))

    def test_four_dimensions_are_refused(self, tmp_path):
        """ones(1,1,1,2) in MATLAB: 'unsupported data dimensionality.'"""
        with pytest.raises(ValueError, match='unsupported data dimensionality'):
            fid2ascii(str(tmp_path / 'fid.txt'), np.ones((1, 1, 1, 2)))
