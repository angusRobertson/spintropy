"""Decoder tests for interfaces/jsonlab_1_5/struct2jdata.py.

Two forms of what `savejson` writes are exercised here directly rather than
only through the round-trip, so a failure names the branch:

- **Sparse data is not always `[ix, iy, val]` triplets.** For a vector,
  jsonlab's `mat2json` stores only the *varying* index -- `[iy, val]` for a
  row, `[ix, val]` for a column -- so a decoder that assumed triplets would
  read a sparse vector's values out of the column-index slot.
- **A complex block is not always 2-D.** A complex *scalar* is a `1 x 2`
  matrix, and `matdata2json` writes any single-row matrix without the outer
  bracket, so it arrives as a flat `[re, im]`, which a guard on `arr.ndim > 1`
  would return as the real part alone.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from spintropy.interfaces.jsonlab_1_5.loadjson import loadjson
from spintropy.interfaces.jsonlab_1_5.savejson import savejson
from spintropy.interfaces.jsonlab_1_5.struct2jdata import struct2jdata


def jdata(**fields) -> dict:
    return dict(fields)


class TestDenseArrays:
    def test_a_real_nd_array_is_column_major(self):
        got = struct2jdata(jdata(_ArrayType_='double', _ArraySize_=[2, 3], _ArrayData_=[1, 2, 3, 4, 5, 6]))
        assert got.shape == (2, 3)
        assert np.array_equal(got, np.array([[1.0, 3, 5], [2, 4, 6]]))

    def test_a_complex_matrix_recombines(self):
        got = struct2jdata(
            jdata(
                _ArrayType_='double',
                _ArraySize_=[2, 2],
                _ArrayIsComplex_=1,
                _ArrayData_=[[1, 1], [3, 0], [2, 0], [4, -2]],
            )
        )
        assert np.array_equal(got, np.array([[1 + 1j, 2 + 0j], [3 + 0j, 4 - 2j]]))

    def test_a_complex_scalar_arrives_flat_and_still_recombines(self):
        """The branch a guard on ndim>1 would skip."""
        got = struct2jdata(jdata(_ArrayType_='double', _ArraySize_=[1, 1], _ArrayIsComplex_=1, _ArrayData_=[1, 2]))
        assert got.shape == (1, 1)
        assert got[0, 0] == 1 + 2j

    def test_the_dtype_follows_arraytype(self):
        got = struct2jdata(jdata(_ArrayType_='int32', _ArraySize_=[1, 3], _ArrayData_=[1, 2, 3]))
        assert got.dtype == np.int32

    def test_an_unknown_arraytype_falls_back_to_double(self):
        got = struct2jdata(jdata(_ArrayType_='nonesuch', _ArraySize_=[1, 2], _ArrayData_=[1, 2]))
        assert got.dtype == np.float64

    def test_an_empty_but_sized_array_keeps_its_shape(self):
        got = struct2jdata(jdata(_ArrayType_='double', _ArraySize_=[0, 3], _ArrayData_=None))
        assert got.shape == (0, 3)


class TestSparseArrays:
    def test_a_matrix_uses_two_index_columns(self):
        got = struct2jdata(
            jdata(
                _ArrayType_='double',
                _ArraySize_=[3, 3],
                _ArrayIsSparse_=1,
                _ArrayData_=[[1, 1, 1], [2, 2, 2], [3, 3, 3]],
            )
        )
        assert sp.issparse(got)
        assert np.array_equal(got.toarray(), np.diag([1.0, 2, 3]))

    def test_a_row_vector_uses_one(self):
        """[iy, val]. Read as [ix, iy] this produced values of 5 and 7 at the
        wrong places, or an index error."""
        got = struct2jdata(
            jdata(_ArrayType_='double', _ArraySize_=[1, 4], _ArrayIsSparse_=1, _ArrayData_=[[2, 5], [4, 7]])
        )
        assert got.shape == (1, 4)
        assert np.array_equal(got.toarray(), np.array([[0.0, 5, 0, 7]]))

    def test_a_column_vector_uses_one_too(self):
        got = struct2jdata(
            jdata(_ArrayType_='double', _ArraySize_=[4, 1], _ArrayIsSparse_=1, _ArrayData_=[[2, 5], [4, 7]])
        )
        assert got.shape == (4, 1)
        assert np.array_equal(got.toarray(), np.array([[0.0], [5], [0], [7]]))

    def test_a_complex_matrix_takes_four_columns(self):
        got = struct2jdata(
            jdata(
                _ArrayType_='double',
                _ArraySize_=[2, 2],
                _ArrayIsSparse_=1,
                _ArrayIsComplex_=1,
                _ArrayData_=[[1, 1, 1, 1], [2, 2, 2, -3]],
            )
        )
        assert np.array_equal(got.toarray(), np.array([[1 + 1j, 0], [0, 2 - 3j]]))

    # What MATLAB R2025b's struct2jdata.m returned: sparse, double whatever _ArrayType_ said, and 2-D
    @pytest.mark.parametrize(
        'array_type, array_size, flags, shape',
        [
            ('double', [3, 3], {}, (3, 3)),
            ('double', [2, 3], {}, (2, 3)),
            ('logical', [3, 3], {}, (3, 3)),
            ('single', [3, 3], {}, (3, 3)),
            ('double', [2, 3, 4], {}, (2, 12)),
            ('double', [1, 4], {}, (1, 4)),
            ('double', [4, 1], {}, (4, 1)),
            ('double', [3, 3], {'_ArrayIsComplex_': 1}, (3, 3)),
        ],
    )
    @pytest.mark.parametrize('empty_data', [None, np.zeros((0, 0))], ids=['null', 'loaded_null'])
    def test_an_all_zero_array_is_sparse(self, array_type, array_size, flags, shape, empty_data):
        got = struct2jdata(
            jdata(_ArrayType_=array_type, _ArraySize_=array_size, _ArrayIsSparse_=1, _ArrayData_=empty_data, **flags)
        )
        assert sp.issparse(got)
        assert got.shape == shape
        assert got.dtype == np.float64
        assert got.nnz == 0

    def test_an_all_zero_array_survives_the_round_trip(self):
        """savejson writes its data as null, and loadjson hands struct2jdata an empty matrix."""
        got = loadjson(savejson('x', sp.csc_matrix((3, 3))))['x']
        assert sp.issparse(got)
        assert got.shape == (3, 3)
        assert got.nnz == 0

    # loadjson(savejson('x',sparse(m,n))) in MATLAB R2025b: sparse, double, no non-zeros, the same size
    @pytest.mark.parametrize('shape', [(2, 3), (1, 5), (5, 1), (0, 3), (0, 0)])
    def test_every_empty_shape_comes_back_sparse(self, shape):
        got = loadjson(savejson('x', sp.csc_matrix(shape)))['x']
        assert sp.issparse(got)
        assert got.shape == shape
        assert got.dtype == np.float64
        assert got.nnz == 0

    def test_it_is_double_even_when_the_file_says_logical(self):
        got = loadjson('{"_ArrayType_": "logical", "_ArraySize_": [2,2], "_ArrayIsSparse_": 1, "_ArrayData_": null}')
        assert sp.issparse(got)
        assert got.dtype == np.float64


class TestPassThrough:
    """Anything without the annotations must be returned untouched."""

    def test_a_plain_dict_is_unchanged(self):
        payload = {'a': 1, 'b': 'text'}
        assert struct2jdata(payload) == payload

    def test_a_scalar_is_unchanged(self):
        assert struct2jdata(7) == 7

    def test_a_partial_annotation_is_not_decoded(self):
        """_ArrayType_ without _ArrayData_ is not a JData array."""
        payload = {'_ArrayType_': 'double'}
        assert struct2jdata(payload) == payload

    def test_a_list_maps_elementwise(self):
        got = struct2jdata([jdata(_ArrayType_='double', _ArraySize_=[1, 2], _ArrayData_=[1, 2]), 5])
        assert np.array_equal(got[0], np.array([[1.0, 2]]))
        assert got[1] == 5

    @pytest.mark.parametrize('recursive', [False, True])
    def test_recursion_is_opt_in(self, recursive):
        nested = {'outer': jdata(_ArrayType_='double', _ArraySize_=[1, 2], _ArrayData_=[1, 2])}
        got = struct2jdata(nested, recursive=recursive)['outer']
        assert isinstance(got, np.ndarray if recursive else dict)
