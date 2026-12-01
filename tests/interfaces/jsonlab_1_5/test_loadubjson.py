"""Tests for interfaces/jsonlab_1_5/loadubjson.py.

loadubjson reads through py-ubjson, which is not the .m's codec. These tests pin how far the two agree, on
bytes MATLAB R2025b's saveubjson wrote: a row of numbers, a string and a nested object read as written, and
a matrix does not, because the .m stores its size as an array in the typed header and py-ubjson expects a
single count. A JData object also stays a plain dict here, where loadubjson.m decodes it.
"""

from __future__ import annotations

import pytest

from spintropy.interfaces.jsonlab_1_5.loadubjson import loadubjson
from spintropy.interfaces.jsonlab_1_5.saveubjson import saveubjson

ubjson = pytest.importorskip('ubjson')

# saveubjson('',[1 2 3]), saveubjson('',[1.5 2.5]) and saveubjson('',[1 2;3 4]), as MATLAB R2025b wrote them
MATLAB_ROW = bytes.fromhex('5b2469235503010203')
MATLAB_FRACTIONS = bytes.fromhex('5b24442355023ff80000000000004004000000000000')
MATLAB_MATRIX = bytes.fromhex('5b2469235b2455235502020201030204')

# saveubjson('x',struct('a',1,'b','text','c',{{1,'two'}})), as MATLAB R2025b wrote it
MATLAB_STRUCT = bytes.fromhex('7b5501787b5501616901550162535504746578745501635b5b69015d53550374776f5d7d7d')


class TestBytesFromTheM:
    @pytest.mark.parametrize(
        ('payload', 'key'),
        [(b'{U\x03a-bi\x01}', 'a-b'), (b'{U\x021ai\x01}', '1a')],
        ids=['inner character', 'leading digit'],
    )
    def test_an_object_key_stays_as_it_is_written(self, payload, key):
        """MATLAB's field names cannot hold these, so loadubjson.m renames them; a dictionary key needs no renaming."""

        assert loadubjson(payload) == {key: 1}

    def test_a_row_of_integers(self):
        assert loadubjson(MATLAB_ROW) == [1, 2, 3]

    def test_a_row_of_doubles(self):
        assert loadubjson(MATLAB_FRACTIONS) == [1.5, 2.5]

    def test_a_nested_object(self):
        assert loadubjson(MATLAB_STRUCT) == {'x': {'a': 1, 'b': 'text', 'c': [[1], 'two']}}

    def test_a_matrix_is_refused(self):
        with pytest.raises(ubjson.DecoderException):
            loadubjson(MATLAB_MATRIX)


class TestItsOwnBytes:
    def test_bytes_and_a_file_read_alike(self, tmp_path):
        target = tmp_path / 'data.ubj'
        written = saveubjson('x', {'a': [1, 2.5], 'b': 'text'}, str(target))
        assert loadubjson(written) == loadubjson(str(target)) == {'x': {'a': [1, 2.5], 'b': 'text'}}

    def test_a_jdata_object_stays_a_dict(self):
        assert loadubjson(saveubjson('', 1 + 2j)) == {
            '_ArrayType_': 'double',
            '_ArraySize_': [1, 1],
            '_ArrayIsComplex_': True,
            '_ArrayData_': [1.0, 2.0],
        }
