"""Tests for interfaces/jsonlab_1_5/saveubjson.py.

saveubjson.m writes a sparse or a complex array as a JData object: _ArrayType_ and _ArraySize_, then
_ArrayIsComplex_ and _ArrayIsSparse_ as they apply, then _ArrayData_. Every expected object below is what
MATLAB R2025b's saveubjson wrote, read back from its bytes. The bytes themselves differ: the .m stores a
matrix as one typed block with its size in the header, and py-ubjson stores nested lists, so these tests
compare the decoded objects, with their field order.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from spintropy.interfaces.jsonlab_1_5.saveubjson import saveubjson
from spintropy.interfaces.jsonlab_1_5.struct2jdata import struct2jdata

ubjson = pytest.importorskip('ubjson')


def jdata(size, data, is_complex=False, is_sparse=False, array_type='double'):
    """The object the .m writes, in the .m's field order."""
    expected = {'_ArrayType_': array_type, '_ArraySize_': size}
    if is_complex:
        expected['_ArrayIsComplex_'] = True
    if is_sparse:
        expected['_ArrayIsSparse_'] = True
    expected['_ArrayData_'] = data
    return expected


# fmt: off
MATLAB_OBJECTS = {
    'speye(2)':            (sp.eye(2, format='csr'),
                            jdata([2, 2], [[1, 1, 1], [2, 2, 1]], is_sparse=True)),
    'sparse row':          (sp.csr_matrix(np.array([[0.0, 2, 0, 4]])),
                            jdata([1, 4], [[2, 2], [4, 4]], is_sparse=True)),
    'sparse column':       (sp.csc_matrix(np.array([[0.0], [2], [0], [4]])),
                            jdata([4, 1], [[2, 2], [4, 4]], is_sparse=True)),
    'sparse fractions':    (sp.coo_matrix(np.array([[0.5, 0], [0, 1.5]])),
                            jdata([2, 2], [[1, 1, 0.5], [2, 2, 1.5]], is_sparse=True)),
    'sparse complex':      (sp.csr_matrix(np.array([[1 + 2j, 0], [0, 3 - 4j]])),
                            jdata([2, 2], [[1, 1, 1, 2], [2, 2, 3, -4]], is_complex=True, is_sparse=True)),
    'sparse no nonzero':   (sp.csr_matrix((2, 2)),
                            jdata([2, 2], None, is_sparse=True)),
    'sparse one nonzero':  (sp.csr_matrix(np.array([[0.0, 0], [0, 5]])),
                            jdata([2, 2], [2, 2, 5], is_sparse=True)),
    'sparse one complex':  (sp.csr_matrix(np.array([[0, 0], [0, 5 + 6j]])),
                            jdata([2, 2], [2, 2, 5, 6], is_complex=True, is_sparse=True)),
    'sparse logical':      (sp.csr_matrix(np.array([[True, False], [False, True]])),
                            jdata([2, 2], [[1, 1, 1], [2, 2, 1]], is_sparse=True, array_type='logical')),
    'sparse 0 by 3':       (sp.csr_matrix((0, 3)),
                            jdata([0, 3], None, is_sparse=True)),
    'complex row':         (np.array([1 + 2j, 3 - 4j]),
                            jdata([1, 2], [[1, 2], [3, -4]], is_complex=True)),
    'complex row 2-D':     (np.array([[1 + 2j, 3 - 4j]]),
                            jdata([1, 2], [[1, 2], [3, -4]], is_complex=True)),
    'complex column':      (np.array([[1 + 2j], [3 - 4j]]),
                            jdata([2, 1], [[1, 2], [3, -4]], is_complex=True)),
    'complex fractions':   (np.array([1.5 + 2j, 3 - 4.5j]),
                            jdata([1, 2], [[1.5, 2], [3, -4.5]], is_complex=True)),
    'complex scalar':      (1 + 2j,
                            jdata([1, 1], [1, 2], is_complex=True)),
    'numpy scalar':        (np.complex128(1 + 2j),
                            jdata([1, 1], [1, 2], is_complex=True)),
    'complex matrix':      (np.array([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]]),
                            jdata([2, 2], [[1, 2], [5, 6], [3, 4], [7, 8]], is_complex=True)),
    'complex zero imag':   (np.array([1 + 0j, 2 + 0j]),
                            jdata([1, 2], [[1, 0], [2, 0]], is_complex=True)),
    'single complex':      (np.complex64(1 + 2j),
                            jdata([1, 1], [1, 2], is_complex=True, array_type='single')),
}
# fmt: on


class TestSparseAndComplexAreJData:
    @pytest.mark.parametrize('name', sorted(MATLAB_OBJECTS))
    def test_the_object_is_the_one_the_m_writes(self, name):
        item, expected = MATLAB_OBJECTS[name]
        got = ubjson.loadb(saveubjson('', item))
        assert got == expected
        assert list(got) == list(expected)

    @pytest.mark.parametrize('name', sorted(set(MATLAB_OBJECTS) - {'sparse 0 by 3'}))
    def test_a_root_name_wraps_the_object(self, name):
        item, expected = MATLAB_OBJECTS[name]
        assert ubjson.loadb(saveubjson('x', item)) == {'x': expected}

    def test_a_named_empty_sparse_array_is_null(self):
        assert ubjson.loadb(saveubjson('x', sp.csr_matrix((0, 3)))) == {'x': None}
        assert ubjson.loadb(saveubjson('x', sp.csr_matrix((3, 0)))) == {'x': None}
        assert ubjson.loadb(saveubjson('x', sp.csr_matrix((0, 0)))) == {'x': None}

    def test_a_list_element_has_no_name(self):
        """saveubjson('',{speye(2)}): the .m writes the object even for an empty element."""
        got = ubjson.loadb(saveubjson('', [sp.csr_matrix((0, 3))]))
        assert got == [jdata([0, 3], None, is_sparse=True)]

    def test_a_dict_field_has_a_name(self):
        """saveubjson('',struct('s',speye(2),'z',1+2i,'e',sparse(0,3)))."""
        got = ubjson.loadb(saveubjson('', {'s': sp.eye(2, format='csr'), 'z': 1 + 2j, 'e': sp.csr_matrix((0, 3))}))
        assert got == {
            's': jdata([2, 2], [[1, 1, 1], [2, 2, 1]], is_sparse=True),
            'z': jdata([1, 1], [1, 2], is_complex=True),
            'e': None,
        }

    def test_a_three_dimensional_complex_array_is_column_major(self):
        """The .m's [real(item(:)) imag(item(:))], and _ArraySize_ keeps all three."""
        item = (np.arange(8.0) + 1j * np.arange(8.0, 16.0)).reshape((2, 2, 2), order='F')
        got = ubjson.loadb(saveubjson('', item))
        assert got['_ArraySize_'] == [2, 2, 2]
        assert got['_ArrayData_'] == [[float(n), float(n + 8)] for n in range(8)]

    def test_a_stored_zero_and_a_duplicate_are_not_entries(self):
        """A MATLAB sparse array has neither, so find() never sees them."""
        item = sp.coo_matrix(([1.0, 1.0, 0.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2))
        assert ubjson.loadb(saveubjson('', item))['_ArrayData_'] == [1, 1, 2]

    def test_the_input_is_not_changed(self):
        item = sp.coo_matrix(([1.0, 1.0, 0.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2))
        saveubjson('', item)
        assert item.nnz == 3


class TestTheObjectDecodes:
    """struct2jdata is the .m's decoder of the same object, so the original array must come back."""

    def test_complex_arrays_come_back(self):
        for item in (np.array([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]]), np.array([[1.5 + 2j], [3 - 4.5j]])):
            np.testing.assert_array_equal(struct2jdata(ubjson.loadb(saveubjson('', item))), item)

    def test_a_complex_scalar_comes_back(self):
        np.testing.assert_array_equal(struct2jdata(ubjson.loadb(saveubjson('', 1 + 2j))), np.array([[1 + 2j]]))

    def test_sparse_arrays_come_back(self):
        items = (
            sp.csr_matrix(np.array([[0.0, 2, 0, 4]])),
            sp.csc_matrix(np.array([[0.0], [2], [0], [4]])),
            sp.csr_matrix(np.array([[1 + 2j, 0], [0, 3 - 4j]])),
            sp.csr_matrix(np.array([[0.0, 0], [0, 5]])),
            sp.csr_matrix((2, 2)),
        )
        for item in items:
            got = struct2jdata(ubjson.loadb(saveubjson('', item)))
            np.testing.assert_array_equal(got.toarray(), item.toarray())


class TestWhatWorkedBeforeIsUnchanged:
    """The bytes of every input that did not crash, against py-ubjson's own encoding of the plain object."""

    @pytest.mark.parametrize(
        'item, plain',
        [
            (np.array([1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]),
            (np.array([[1, 2], [3, 4]]), [[1, 2], [3, 4]]),
            (np.ones((2, 2, 2)), np.ones((2, 2, 2)).tolist()),
            (np.zeros((0, 3)), []),
            (np.zeros((0, 3), dtype=complex), []),
            (np.int64(5), 5),
            (np.float64(1.5), 1.5),
            (5, 5),
            ('text', 'text'),
            (True, True),
            (None, None),
            ({'a': np.array([1.5]), 'b': [np.int32(2), 'c']}, {'a': [1.5], 'b': [2, 'c']}),
            ((1, 2.5), [1, 2.5]),
        ],
    )
    def test_the_bytes_are_the_same(self, item, plain):
        assert saveubjson('', item) == ubjson.dumpb(plain)
        assert saveubjson('x', item) == ubjson.dumpb({'x': plain})

    def test_it_writes_the_file_it_is_given(self, tmp_path):
        target = tmp_path / 'out.ubj'
        written = saveubjson('x', 1 + 2j, str(target))
        assert target.read_bytes() == written
