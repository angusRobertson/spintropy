"""Decode tests for interfaces/jsonlab_1_5/loadjson.py.

As `loadjson.m` does, loadjson calls `struct2jdata` on every object it
parses, decodes the non-finite sentinels back into numbers, parses `null` as
MATLAB's empty matrix, and optionally collapses uniform cells (`SimplifyCell`,
default **0**). A file written by `savejson` -- including every file `s2json`
produces -- therefore comes back with its arrays decoded: a complex FID decodes
to a complex array, not to a dict with `_ArrayType_` and `_ArrayData_` keys.

The round-trip is the test, and it runs over the same 29 cases the
byte-parity suite uses.

`FastArrayParser` defaults to 1, and it makes `loadjson.m` return every
all-numeric JSON array as a double array before `SimplifyCell` is consulted.
loadjson returns a numpy array there, so `2 * v` computes rather than repeats a
list. `TestTheFastArrayParser` asserts what MATLAB R2026a returned for each
text, including the branch's quirks: rows cut at the length of the first inner
array, and up to two characters left unread at the end.

When that branch falls through, `loadjson.m` evaluates the array text as a
MATLAB cell literal before it parses element by element. `TestTheEvalRoute`
pins that: inner arrays are concatenated as MATLAB matrices, and `[]` is a 0x0
double. `TestNegativeZero` pins the sign of `-0`. Option names are matched in
any letter case. Every expected value is MATLAB R2026a output.

The branch reads each array's source text, whitespace included, as the .m
does. `TestTheSourceText` pins that, including savejson's own pretty-printed
output, which MATLAB reads back as a cell wherever a tab is left before a comma
or more than two are left at the end.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import scipy.sparse as sp

from spintropy.interfaces.jsonlab_1_5.loadjson import loadjson
from spintropy.interfaces.jsonlab_1_5.savejson import savejson

# Kept local rather than imported from test_savejson: pytest runs with
# --import-mode=importlib and test basenames repeat, so cross-importing
# between test modules is not safe here
CASES = {
    'real_matrix': np.array([[1.0, 2, 3], [4, 5, 6]]),
    'nd_array': np.arange(1, 25, dtype=float).reshape(2, 3, 4, order='F'),
    'complex_scalar': np.array(1 + 2j),
    'complex_colvec': np.array([[1 + 1j], [2 - 3j], [4 + 0j]]),
    'complex_matrix': np.array([[1 + 1j, 2 + 0j], [3 + 0j, 4 - 2j]]),
    'sparse_matrix': sp.csc_matrix(np.diag([1.0, 2, 3])),
    'sparse_rowvec': sp.csc_matrix(np.array([[0.0, 5, 0, 7]])),
    'sparse_colvec': sp.csc_matrix(np.array([[0.0], [5], [0], [7]])),
    'sparse_complex': sp.csc_matrix(np.array([[1 + 1j, 0], [0, 2 - 3j]])),
    'empty_sized': np.zeros((0, 3)),
    'nested': {'outer': {'inner': np.array([[1 + 1j], [2 + 0j]])}},
}


def _same(left, right) -> bool:
    if sp.issparse(left) or sp.issparse(right):
        a = left.toarray() if sp.issparse(left) else np.asarray(left)
        b = right.toarray() if sp.issparse(right) else np.asarray(right)
        return a.shape == b.shape and np.allclose(a, b)
    if isinstance(left, dict):
        return isinstance(right, dict) and set(left) == set(right) and all(_same(left[k], right[k]) for k in left)
    a, b = np.atleast_2d(np.asarray(left)), np.atleast_2d(np.asarray(right))
    if a.size == 0 and b.size == 0:
        return a.shape == b.shape
    return a.shape == b.shape and np.allclose(a, b, equal_nan=True)


class TestTheRoundTrip:
    """savejson -> loadjson must be the identity."""

    @pytest.mark.parametrize('name', sorted(CASES))
    def test_it_recovers_the_original(self, name):
        assert _same(CASES[name], loadjson(savejson('root', CASES[name]))['root'])

    def test_a_complex_array_does_not_come_back_as_a_dict(self):
        """The whole point: the bare json.loads returned the JData struct."""
        back = loadjson(savejson('root', np.array([1 + 2j, 3 - 4j])))['root']
        assert isinstance(back, np.ndarray)
        assert np.iscomplexobj(back)
        assert '_ArrayType_' not in str(back)

    def test_a_sparse_array_comes_back_sparse(self):
        back = loadjson(savejson('root', sp.csc_matrix(np.diag([1.0, 2]))))['root']
        assert sp.issparse(back)

    def test_the_bare_parser_would_have_failed_this(self):
        """Negative control: json.loads alone leaves the annotations in place."""
        raw = json.loads(savejson('root', np.array([1 + 2j])))
        assert isinstance(raw['root'], dict)
        assert '_ArrayType_' in raw['root']


class TestTheSentinels:
    """The non-finite sentinels and null, decoded as loadjson.m decodes them."""

    def test_the_non_finite_doubles_survive(self):
        want = np.array([np.nan, np.inf, -np.inf, 1.0])
        got = loadjson(savejson('root', want))['root']
        assert np.array_equal(got, want, equal_nan=True)

    @pytest.mark.parametrize(
        'text, expected',
        [
            ('"_NaN_"', np.nan),
            ('"_Inf_"', np.inf),
            ('"-_Inf_"', -np.inf),
        ],
    )
    def test_each_sentinel_decodes(self, text, expected):
        got = loadjson('{"v": ' + text + '}')['v']
        assert np.isnan(got) if np.isnan(expected) else got == expected

    def test_null_becomes_an_empty_matrix(self):
        """MATLAB has no null; loadjson.m returns []."""
        got = loadjson('{"v": null}')['v']
        assert isinstance(got, np.ndarray) and got.size == 0

    def test_an_ordinary_string_is_left_alone(self):
        assert loadjson('{"v": "_NaN"}')['v'] == '_NaN'


class TestSimplifyCell:
    """Default 0, per jsonopt('SimplifyCell',0,...) in loadjson.m."""

    def test_it_is_off_by_default(self):
        """The cell survives. FastArrayParser is switched off so that a cell is what the parse produces.

        MATLAB R2026a: loadjson('{"v": [1, 2, 3]}','FastArrayParser',0) gives a
        1x3 cell {1, 2, 3}. With the fast parser on, MATLAB returns a double row
        before the SimplifyCell block is reached; that is TestTheFastArrayParser.
        """
        got = loadjson('{"v": [1, 2, 3]}', FastArrayParser=0)['v']
        assert isinstance(got, list)
        assert got == [1, 2, 3]

    def test_on_it_collapses_a_uniform_numeric_cell(self):
        got = loadjson('{"v": [1, 2, 3]}', SimplifyCell=1)['v']
        assert isinstance(got, np.ndarray)
        assert np.array_equal(got, np.array([1.0, 2, 3]))

    def test_on_it_collapses_equal_length_rows(self):
        got = loadjson('{"v": [[1, 2], [3, 4]]}', SimplifyCell=1)['v']
        assert got.shape == (2, 2)

    def test_it_leaves_a_ragged_cell_alone(self):
        """cell2mat throws in MATLAB and the cell is kept."""
        got = loadjson('{"v": [[1, 2], [3]]}', SimplifyCell=1)['v']
        assert isinstance(got, list)

    def test_it_leaves_a_mixed_cell_alone(self):
        got = loadjson('{"v": [1, "two"]}', SimplifyCell=1)['v']
        assert isinstance(got, list)


class TestInputHandling:
    def test_it_reads_a_file(self, tmp_path):
        target = tmp_path / 'x.json'
        savejson('root', np.array([1 + 2j]), str(target))
        assert np.iscomplexobj(loadjson(str(target))['root'])

    def test_it_reads_a_string(self):
        assert loadjson('{"a": 1}') == {'a': 1}


class TestTextOrFileName:
    """loadjson.m's own test: JSON text starts with a [...] or ends with a {...}. Results are MATLAB R2025b's."""

    @pytest.mark.parametrize('name', ['run[1].json', 'brace{1}.json', 'plain.json', 'a]b.json', 'a}b.json'])
    def test_any_other_path_is_a_file(self, tmp_path, name):
        target = tmp_path / name
        target.write_text('{"a":1}')
        assert loadjson(str(target)) == {'a': 1}

    @pytest.mark.parametrize(
        'fname',
        ['missing.json', 'missing[1].json', '', '"a[b"', '"a"', '"{}"', '[1,2', '{"a":1', '5', 'x[1]'],
    )
    def test_any_other_text_is_a_file_that_does_not_exist(self, fname):
        with pytest.raises(FileNotFoundError) as caught:
            loadjson(fname)
        assert str(caught.value) == 'input file does not exist'

    @pytest.mark.parametrize('name', ['tail{1}', '[1].json'])
    def test_a_file_whose_name_passes_the_test_is_parsed_as_text(self, tmp_path, name, monkeypatch):
        """Both raise in MATLAB too, though each file exists and holds good JSON."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / name).write_text('{"a":1}')
        with pytest.raises(json.JSONDecodeError):
            loadjson(name)

    def test_text_before_a_braced_tail_is_still_text(self):
        with pytest.raises(json.JSONDecodeError):
            loadjson('x{"a":1}')

    @pytest.mark.parametrize(
        'text, expected',
        [
            ('{"a":1}', {'a': 1}),
            ('  {"a":1}  ', {'a': 1}),
            ('\n{"a":\n1}\n', {'a': 1}),
        ],
    )
    def test_an_object_is_text_with_any_whitespace_round_it(self, text, expected):
        assert loadjson(text) == expected

    @pytest.mark.parametrize(
        'text, expected',
        [
            ('[1,2,3]', [1.0, 2.0, 3.0]),
            ('\n[1,2]\n', [1.0, 2.0]),
            ('\t [1,2] ', [1.0, 2.0]),
        ],
    )
    def test_an_array_is_text_with_any_whitespace_round_it(self, text, expected):
        np.testing.assert_array_equal(loadjson(text), expected)

    def test_a_name_with_a_bracket_in_its_directory_is_a_file(self, tmp_path):
        folder = tmp_path / 'scan[2]'
        folder.mkdir()
        target = folder / 'x.json'
        target.write_text('[1,2]')
        np.testing.assert_array_equal(loadjson(str(target)), [1.0, 2.0])


def _matches(got, expected) -> bool:
    """Structural equality: a list is a cell, a dict a struct, an ndarray a double array."""
    if isinstance(expected, list):
        return isinstance(got, list) and len(got) == len(expected) and all(map(_matches, got, expected))
    if isinstance(expected, dict):
        return isinstance(got, dict) and set(got) == set(expected) and all(_matches(got[k], expected[k]) for k in got)
    if isinstance(expected, np.ndarray):
        return (
            isinstance(got, np.ndarray)
            and got.dtype == np.float64
            and got.shape == expected.shape
            and np.array_equal(got, expected, equal_nan=True)
        )
    return type(got) is type(expected) and got == expected


# What MATLAB R2026a's loadjson.m returned for each text, written in the Python
# spelling: a MATLAB 1xN row is a 1-D array, because that is how savejson.py
# reads one, and MATLAB's [] is np.zeros((0, 0)).
MATLAB_DOUBLE_ARRAYS = {
    # double[1 3] [1 2 3]
    '{"v": [1, 2, 3]}': np.array([1.0, 2, 3]),
    # double[2 3] [1 2 3;4 5 6]
    '{"v": [[1,2,3],[4,5,6]]}': np.array([[1.0, 2, 3], [4, 5, 6]]),
    # double[1 1] 5
    '{"v": [5]}': np.array([5.0]),
    # double[1 4] [1.5 NaN Inf -Inf]
    '{"v": [1.5, "_NaN_", "_Inf_", "-_Inf_"]}': np.array([1.5, np.nan, np.inf, -np.inf]),
    # double[3 1] [1;2;3]
    '{"v": [[1],[2],[3]]}': np.array([[1.0], [2], [3]]),
    # double[1 3] [1 2 3]
    '{"v": [[1,2,3]]}': np.array([[1.0, 2, 3]]),
    # double[1 2] [100000 -0.0025]
    '{"v": [1e5, -2.5E-3]}': np.array([1e5, -2.5e-3]),
    # double[3 2] [1 2;3 4;5 6]: rows are cut at the length of the first inner array
    '{"v": [[1,2],[3,4,5,6]]}': np.array([[1.0, 2], [3, 4], [5, 6]]),
    # double[2 2] [1 2;3 4]
    '{"v": [1,2,[3,4]]}': np.array([[1.0, 2], [3, 4]]),
    # double[2 2] [1 2;3 4]: the empty row leaves nothing to read
    '{"v": [[1,2],[3,4],[]]}': np.array([[1.0, 2], [3, 4]]),
    # double[1 1] 1: sscanf may leave two characters unread, and "" is two
    '{"v": [1, ""]}': np.array([1.0]),
    # double[0 0] []
    '{"v": [""]}': np.zeros((0, 0)),
    # double[0 0] []
    '{"v": [{}]}': np.zeros((0, 0)),
    # double[1 1] 1: spaces are removed before the read, so " " is "" by then
    '{"v": [1, " "]}': np.array([1.0]),
    # double[1 2] [Inf 2]: sscanf reads an overflowing number as Inf
    '{"v": [1E400, 2]}': np.array([np.inf, 2.0]),
}

# The arrays MATLAB R2026a's loadjson.m returned as cells, same provenance.
MATLAB_CELLS = {
    # cell[1 2]{[1 2] | 3}
    '{"v": [[1,2],[3]]}': [np.array([1.0, 2]), np.array([3.0])],
    # cell[1 2]{1 | "a"}
    '{"v": [1, "a"]}': [1, 'a'],
    # cell[1 2]{true | false}
    '{"v": [true, false]}': [True, False],
    # cell[1 2]{1 | []}
    '{"v": [1, null]}': [1, np.zeros((0, 0))],
    # cell[0 1]{}
    '{"v": []}': [],
    # cell[2 1]{[1 2;3 4] | [5 6;7 8]}
    '{"v": [[[1,2],[3,4]],[[5,6],[7,8]]]}': [np.array([[1.0, 2], [3, 4]]), np.array([[5.0, 6], [7, 8]])],
    # cell[1 2]{1 | [2 3]}
    '{"v": [1,[2,3]]}': [1, np.array([2.0, 3])],
    # cell[1 2]{struct(a=[1 2]) | struct(a=[3 4])}
    '{"v": [{"a":[1,2]},{"a":[3,4]}]}': [{'a': np.array([1.0, 2])}, {'a': np.array([3.0, 4])}],
}


class TestTheFastArrayParser:
    """loadjson.m's parse_array, FastArrayParser default 1: a numeric JSON array is a double array.

    The branch returns before the SimplifyCell block is reached, so it does not
    depend on that option. A list in its place would make arithmetic repeat
    or concatenate it instead of computing.
    """

    @pytest.mark.parametrize('text', sorted(MATLAB_DOUBLE_ARRAYS))
    def test_it_returns_the_double_array_matlab_returns(self, text):
        assert _matches(loadjson(text)['v'], MATLAB_DOUBLE_ARRAYS[text])

    @pytest.mark.parametrize('text', sorted(MATLAB_CELLS))
    def test_it_keeps_the_cells_matlab_keeps(self, text):
        assert _matches(loadjson(text)['v'], MATLAB_CELLS[text])

    def test_arithmetic_is_arithmetic(self):
        """MATLAB: 2*data.v is [2 4 6]. A list would have given [1, 2, 3, 1, 2, 3]."""
        assert _matches(2 * loadjson('{"v": [1, 2, 3]}')['v'], np.array([2.0, 4, 6]))

    def test_a_root_array_is_converted_too(self):
        """MATLAB: loadjson('[1,2,3]') is double[1 3]."""
        assert _matches(loadjson('[1,2,3]'), np.array([1.0, 2, 3]))

    def test_a_bracket_inside_a_string_still_counts(self):
        """The .m tests the text between the first '[' and the first ']' for a '[' character by character.

        Here that text is ``1,2,"["``. The '[' is inside a string, and it still
        leaves ``dim2`` empty, so no double array is built. MATLAB R2026a returns
        cell[1 1]{string[1 3] ["1","2","["]}. A test that skipped strings would
        set ``dim2`` to 2 and read the bracket-free text ``1,2,""`` to its end,
        which returns the 1x2 double [1 2]. The string array inside the cell is
        the known string divergence of
        ``test_an_array_holding_a_string_or_a_logical_is_walked_not_evaluated``.
        """
        got = loadjson('{"v": [[1,2,"["]]}')['v']
        assert isinstance(got, list)
        assert len(got) == 1

    def test_jdata_annotations_still_decode(self):
        """MATLAB: double[2 3] [1 3 5;2 4 6], column-major from _ArrayData_."""
        text = '{"a": {"_ArrayType_":"double","_ArraySize_":[2,3],"_ArrayData_":[1,2,3,4,5,6]}}'
        assert _matches(loadjson(text)['a'], np.array([[1.0, 3, 5], [2, 4, 6]]))

    def test_a_row_round_trips_as_a_row(self):
        """savejson.py reads a 1-D array as a MATLAB row, and loadjson gives one back."""
        assert _matches(loadjson(savejson('root', np.array([1.0, 2, 3])))['root'], np.array([1.0, 2, 3]))


# What MATLAB R2026a's loadjson.m returned for texts that carry whitespace.
# The .m decides on each array's own source text. It removes spaces, line
# feeds and carriage returns, and it keeps tabs. %f skips a tab, and the tab
# it skips counts as read. The literal comma of '%f,' does not skip one. A
# read is accepted only when at most two characters are left unread. The
# spelling is the one above.
MATLAB_WHITESPACE = {
    # cell[1 2]{1 , 2}: the read stops at the tab before the comma
    '{"v": [1\t,2]}': [1, 2],
    # double[1 2] [1 2]: %f skips the tab after the comma
    '{"v": [1,\t2]}': np.array([1.0, 2]),
    # cell[2 1]{[1 2] ; [3 4]}: the whole-array read stops at the tab before the comma
    '{"v": [[1,2]\t,[3,4]]}': [np.array([1.0, 2]), np.array([3.0, 4])],
    # cell[2 1]{[1 2] ; [3 4]}: the first row reads as one number, and the whole-array read stops at the tab
    '{"v": [[1\t,2],[3,4]]}': [np.array([1.0, 2]), np.array([3.0, 4])],
    # double[2 2] [1 2;3 4]: a tab after a comma is harmless in the first row too
    '{"v": [[1,\t2],[3,4]]}': np.array([[1.0, 2], [3, 4]]),
    # double[1 1] 1: the tab is read, so "" is all that is left unread
    '{"v": [1,\t""]}': np.array([1.0]),
    # double[1 1] 1: the same with {}
    '{"v": [1,\t{}]}': np.array([1.0]),
    # double[1 2] [1 2]: one trailing tab is left unread, inside the slack
    '{"v": [1, 2\t]}': np.array([1.0, 2]),
    # double[1 2] [1 2]: two are still inside it
    '{"v": [1, 2\t\t]}': np.array([1.0, 2]),
    # cell[1 2]{1 , 2}: three are not
    '{"v": [1, 2\t\t\t]}': [1, 2],
    # cell[1 2]{1 , 2}: the line feed is removed, and the three tabs after it stay
    '{"v": [1,2\n\t\t\t]}': [1, 2],
    # cell[1 2]{1 , 2}: carriage returns are removed as well
    '{"v": [1,\r\n\t2\r\n\t\t\t]}': [1, 2],
    # double[1 2] [1 2]: a line feed before a comma is removed, where a tab would stop the read
    '{"v": [1\n,2]}': np.array([1.0, 2]),
    # double[1 2] [1 2]: so is a carriage return
    '{"v": [1\r,2]}': np.array([1.0, 2]),
    # double[1 2] [1 2]: and the pair
    '{"v": [1\r\n,2]}': np.array([1.0, 2]),
    # double[2 2] [1 2;3 4]: the same in the whole-array read
    '{"v": [[1,2]\r\n,[3,4]]}': np.array([[1.0, 2], [3, 4]]),
    # double[2 2] [1 2;3 4]: the whole-array read strips trailing whitespace first
    '{"v": [[1,2],[3,4]\t\t\t]}': np.array([[1.0, 2], [3, 4]]),
    # double[1 2] [1 2]: the whitespace after the '[' is skipped before the text is taken
    '{"v": [\t\t\t1,2]}': np.array([1.0, 2]),
    # double[1 2] [1 2]: a space before a comma is removed before the read
    '{"v": [1 ,2]}': np.array([1.0, 2]),
}

# savejson's default output, and what MATLAB R2026a's loadjson.m made of the
# same bytes. A list is a MATLAB cell, which savejson writes one element to a
# line, with its closing bracket indented to its own level. A numeric array is
# written one row to a line. Each entry is the rootname, the object, the text
# savejson writes for them, and MATLAB's result.
# fmt: off
MATLAB_PRETTY = [
    # cell[2 1]{[1 140] ; [2 3]}
    ('', [[1.0, 140.0], [2.0, 3.0]],
     '[\n\t[\n\t\t1,\n\t\t140\n\t],\n\t[\n\t\t2,\n\t\t3\n\t]\n]\n',
     [np.array([1.0, 140]), np.array([2.0, 3])]),
    # s2json's layout: inter.zeeman.scalar is cell[1 2]{1.5 , 2.5}
    ('spinach', {'inter': {'zeeman': {'scalar': [1.5, 2.5]}}},
     '{\n\t"spinach": {\n\t\t"inter": {\n\t\t\t"zeeman": {\n\t\t\t\t"scalar": [\n\t\t\t\t\t1.5,\n'
     '\t\t\t\t\t2.5\n\t\t\t\t]\n\t\t\t}\n\t\t}\n\t}\n}\n',
     {'spinach': {'inter': {'zeeman': {'scalar': [1.5, 2.5]}}}}),
    # s2json's layout: inter.coupling.scalar is cell[1 2]{cell[1 2]{[] , 140} , cell[1 2]{[] , []}}
    ('spinach', {'inter': {'coupling': {'scalar': [[None, 140.0], [None, None]]}}},
     '{\n\t"spinach": {\n\t\t"inter": {\n\t\t\t"coupling": {\n\t\t\t\t"scalar": [\n\t\t\t\t\t[\n'
     '\t\t\t\t\t\tnull,\n\t\t\t\t\t\t140\n\t\t\t\t\t],\n\t\t\t\t\t[\n\t\t\t\t\t\tnull,\n'
     '\t\t\t\t\t\tnull\n\t\t\t\t\t]\n\t\t\t\t]\n\t\t\t}\n\t\t}\n\t}\n}\n',
     {'spinach': {'inter': {'coupling': {'scalar': [[np.zeros((0, 0)), 140],
                                                    [np.zeros((0, 0)), np.zeros((0, 0))]]}}}}),
    # double[1 2] [1.5 2.5]: nothing is left unread at the root
    ('', [1.5, 2.5],
     '[\n\t1.5,\n\t2.5\n]\n',
     np.array([1.5, 2.5])),
    # double[1 2] [1.5 2.5]: one tab is left unread
    ('a', [1.5, 2.5],
     '{\n\t"a": [\n\t\t1.5,\n\t\t2.5\n\t]\n}\n',
     {'a': np.array([1.5, 2.5])}),
    # double[1 2] [1.5 2.5]: two tabs are left unread
    ('a', {'b': [1.5, 2.5]},
     '{\n\t"a": {\n\t\t"b": [\n\t\t\t1.5,\n\t\t\t2.5\n\t\t]\n\t}\n}\n',
     {'a': {'b': np.array([1.5, 2.5])}}),
    # cell[1 2]{1.5 , 2.5}: three tabs are left unread
    ('a', {'b': {'c': [1.5, 2.5]}},
     '{\n\t"a": {\n\t\t"b": {\n\t\t\t"c": [\n\t\t\t\t1.5,\n\t\t\t\t2.5\n\t\t\t]\n\t\t}\n\t}\n}\n',
     {'a': {'b': {'c': [1.5, 2.5]}}}),
    # double[2 2] [1 2;3 4]: a matrix at the same depth, whose trailing tabs the whole-array read strips
    ('a', {'b': {'c': np.array([[1.0, 2], [3, 4]])}},
     '{\n\t"a": {\n\t\t"b": {\n\t\t\t"c": [\n\t\t\t\t[1,2],\n\t\t\t\t[3,4]\n\t\t\t]\n\t\t}\n\t}\n}\n',
     {'a': {'b': {'c': np.array([[1.0, 2], [3, 4]])}}}),
]
# fmt: on


class TestTheSourceText:
    """loadjson.m's fast branch reads each array's source text, and whitespace in it can change the answer.

    A branch run on a whitespace-free re-spelling of the parsed array would
    read every one of these as a double array. MATLAB returns a cell for the
    tab cases below, and for savejson's own
    pretty-printed cells three or more levels down, which is where s2json
    writes inter.zeeman.scalar and inter.coupling.scalar.
    """

    @pytest.mark.parametrize('text', sorted(MATLAB_WHITESPACE))
    def test_whitespace_is_read_as_matlab_reads_it(self, text):
        assert _matches(loadjson(text)['v'], MATLAB_WHITESPACE[text])

    @pytest.mark.parametrize(
        'rootname, obj, text, expected',
        MATLAB_PRETTY,
        ids=['list_of_lists', 's2json_zeeman', 's2json_coupling', 'list_0', 'list_1', 'list_2', 'list_3', 'matrix_3'],
    )
    def test_savejson_output_reads_back_as_matlab_reads_it(self, rootname, obj, text, expected):
        """The first assert pins the text MATLAB was given; the second is MATLAB's answer for it."""
        assert savejson(rootname, obj) == text
        assert _matches(loadjson(text), expected)


# What MATLAB R2026a's loadjson.m returned when the fast branch fell through
# and its eval of the array text succeeded. The spelling is the one above. A
# MATLAB cell with one row or one column is a flat list, and a wider one is a
# list of its rows. A concatenated inner array with an array inside it stays
# 2-D, as the fast branch keeps [[1,2,3]] at (1, 3). A bare number keeps its
# JSON type.
MATLAB_EVALUATED_CELLS = {
    # cell[2 1]{[1 2 3] ; [4 5 6]}
    '{"v": [[1,[2,3]],[4,[5,6]]]}': [np.array([[1.0, 2, 3]]), np.array([[4.0, 5, 6]])],
    # cell[1 2]{1 , [2 3 4]}
    '{"v": [1,[2,[3,4]]]}': [1, np.array([[2.0, 3, 4]])],
    # cell[1 2]{1 , double[0 0]}
    '{"v": [1,[]]}': [1, np.zeros((0, 0))],
    # cell[1 1]{double[0 0]}
    '{"v": [[]]}': [np.zeros((0, 0))],
    # cell[2 1]{double[0 0] ; [1 2]}: sscanf stops at the leading comma, so the rewrite runs
    '{"v": [[],[1,2]]}': [np.zeros((0, 0)), np.array([1.0, 2])],
    # cell[1 2]{double[0 0] , double[0 0]}: reshape throws first, so it does not
    '{"v": [[],[]]}': [np.zeros((0, 0)), np.zeros((0, 0))],
    # cell[2 2]{1 , [2 3] ; 4 , [5 6]}
    '{"v": [1,[2,[3]],4,[5,[6]]]}': [[1, np.array([[2.0, 3]])], [4, np.array([[5.0, 6]])]],
    # cell[2 1]{[1 2] ; [3 4]}
    '{"v": [[1,[2]],[3,[4]]]}': [np.array([[1.0, 2]]), np.array([[3.0, 4]])],
    # cell[2 1]{[1 2 3] ; 4}
    '{"v": [[[1,2,3]],[4]]}': [np.array([[1.0, 2, 3]]), np.array([4.0])],
    # cell[1 2]{[1 2] , [3 4 5]}
    '{"v": [[1,2],[3,[4,5]]]}': [np.array([1.0, 2]), np.array([[3.0, 4, 5]])],
    # cell[3 1]{[1 2] ; double[0 0] ; [3 4]}
    '{"v": [[1,2],[],[3,4]]}': [np.array([1.0, 2]), np.zeros((0, 0)), np.array([3.0, 4])],
    # cell[1 2]{Inf , 1}: the regexprep leaves --Inf, which sscanf cannot read and eval can
    '{"v": ["--_Inf_",[1]]}': [np.inf, np.array([1.0])],
    # cell[2 1]{[1;2] ; 3}
    '{"v": [[[1],[2]],[3]]}': [np.array([[1.0], [2]]), np.array([3.0])],
    # cell[1 1]{double[0 0]}
    '{"v": [[[]]]}': [np.zeros((0, 0))],
    # cell[3 1]{[1 2] ; [3 4] ; 5}
    '{"v": [[1,[2]],[3,[4]],[5]]}': [np.array([[1.0, 2]]), np.array([[3.0, 4]]), np.array([5.0])],
    # cell[2 1]{[1 NaN 2] ; [-Inf 3 4]}
    '{"v": [[1,"_NaN_",[2]],["-_Inf_",[3,4]]]}': [np.array([[1.0, np.nan, 2]]), np.array([[-np.inf, 3, 4]])],
    # cell[1 2]{[1 2] , [3 4 5]}: the reshape throws, so no rewrite turns [[3],4,5] into [[3];4,5]
    '{"v": [[1,2],[[3],4,5]]}': [np.array([1.0, 2]), np.array([[3.0, 4, 5]])],
    # cell[1 2]{1 , 2}: [] drops out of [2,[]]
    '{"v": [1,[2,[]]]}': [1, np.array([[2.0]])],
    # cell[2 1]{[1 2] ; [3 4]}: [] drops out of [[1,2];[]]
    '{"v": [[[1,2],[]],[3,4]]}': [np.array([[1.0, 2]]), np.array([3.0, 4])],
}

# The eval throws on these, and the .m parses element by element. Same provenance.
MATLAB_EVAL_THROWS = {
    # cell[1 1]{cell[1 2]{[1 2] , 3}}: [[1,2];3] cannot be concatenated
    '{"v": [[[1,2],3]]}': [[np.array([1.0, 2]), 3]],
    # cell[1 3]{[1;2] , 3 , 4}: the cell rows would hold 1 and 2 elements
    '{"v": [[1,[2]],3,[4]]}': [np.array([[1.0], [2]]), 3, np.array([4.0])],
    # cell[1 2]{struct(a=1) , [1;2]}: an object is not MATLAB syntax
    '{"v": [{"a":1},[1,[2]]]}': [{'a': 1}, np.array([[1.0], [2]])],
}


class TestTheEvalRoute:
    """When the fast branch falls through, the array text is evaluated as a cell literal, as in loadjson.m.

    Only when that eval throws does the .m parse the array element by element.
    Inside a successful eval an inner array is a MATLAB matrix literal. Its
    elements are joined with horzcat and vertcat whatever their nesting, and
    [] is a 0x0 double. A walk of such an array element by element would
    give [[1, [2 3]], [4, [5 6]]] for [[1,[2,3]],[4,[5,6]]], where MATLAB has
    {[1 2 3]; [4 5 6]}, and an empty list in [1,[]], where MATLAB has a 0x0
    double.
    """

    @pytest.mark.parametrize('text', sorted(MATLAB_EVALUATED_CELLS))
    def test_it_concatenates_as_matlab_does(self, text):
        assert _matches(loadjson(text)['v'], MATLAB_EVALUATED_CELLS[text])

    @pytest.mark.parametrize('text', sorted(MATLAB_EVAL_THROWS))
    def test_it_walks_where_the_eval_throws(self, text):
        assert _matches(loadjson(text)['v'], MATLAB_EVAL_THROWS[text])

    def test_a_root_array_is_evaluated_too(self):
        """loadjson('[[1,[2,3]],[4,[5,6]]]'): cell[2 1]{[1 2 3] ; [4 5 6]}."""
        assert _matches(loadjson('[[1,[2,3]],[4,[5,6]]]'), [np.array([[1.0, 2, 3]]), np.array([[4.0, 5, 6]])])

    def test_an_array_holding_a_string_or_a_logical_is_walked_not_evaluated(self):
        """A KNOWN divergence, pinned so that it cannot change unnoticed.

        The .m's eval succeeds on these too, and loadjson declines to evaluate
        any array with a leaf that is not a number. MATLAB R2026a returns:
        [[true,false]] as cell[1 1]{logical[1 2]}, [[1,true]] as
        cell[1 1]{double[1 2] [1 1]}, and [["a\\nb"],[1]] as
        cell[2 1]{"a\\nb" ; 1}. There the string holds a backslash and an n,
        because a MATLAB string literal has no escapes. [[1,2,"["]] comes back as
        cell[1 1]{string[1 3] ["1","2","["]}. loadjson walks each of them.
        """
        assert _matches(loadjson('{"v": [[true,false]]}')['v'], [[True, False]])
        assert _matches(loadjson('{"v": [[1,true]]}')['v'], [[1, True]])
        assert _matches(loadjson('{"v": [["a\\nb"],[1]]}')['v'], [['a\nb'], np.array([1.0])])
        assert _matches(loadjson('{"v": [[1,2,"["]]}')['v'], [[1, 2, '[']])
        # MATLAB R2026a: cell[1 1]{string[1 3] ["1","2","\u005b"]}, the escape left as six characters
        assert _matches(loadjson('{"v": [[1,2,"\\u005b"]]}')['v'], [[1, 2, '\\u005b']])

    def test_simplify_cell_keeps_a_cell_of_cells(self):
        """SimplifyCell 1 on [[[1,2],[3]]]: cell[1 1]{cell[1 2]{[1 2] , 3}}, fast parser on or off.

        cell2mat refuses a cell that holds a cell, so the cell is kept. Handing
        the inner list to np.asarray would raise on a ragged list.
        """
        want = [[np.array([1.0, 2]), np.array([3.0])]]
        assert _matches(loadjson('{"v": [[[1,2],[3]]]}', SimplifyCell=1)['v'], want)
        assert _matches(loadjson('{"v": [[[1,2],[3]]]}', SimplifyCell=1, FastArrayParser=0)['v'], want)

    def test_simplify_cell_keeps_a_two_dimensional_cell(self):
        """SimplifyCell 1 on [1,[2,[3]],4,[5,[6]]]: cell[2 2]{1 , [2 3] ; 4 , [5 6]}."""
        got = loadjson('{"v": [1,[2,[3]],4,[5,[6]]]}', SimplifyCell=1)['v']
        assert _matches(got, [[1, np.array([[2.0, 3]])], [4, np.array([[5.0, 6]])]])

    def test_simplify_cell_does_not_see_the_orientation_of_an_evaluated_cell(self):
        """A KNOWN divergence, pinned so that it cannot change unnoticed.

        MATLAB R2026a: SimplifyCell 1 on [[1,[2]],[3,[4]]] gives double[1 4]
        [1 2 3 4]. The eval makes a 2x1 cell, and cell2mat(object')' joins its
        two rows end to end. A Python list has no orientation, and loadjson's
        SimplifyCell joins only 1-D rows, so the cell is kept.
        """
        got = loadjson('{"v": [[1,[2]],[3,[4]]]}', SimplifyCell=1)['v']
        assert _matches(got, [np.array([[1.0, 2]]), np.array([[3.0, 4]])])


class TestTheFastArrayParserOption:
    """The option decides the depth at which the fast branch starts. Every expected value is MATLAB R2026a's."""

    def test_zero_switches_it_off(self):
        """loadjson('{"v": [1, 2, 3]}','FastArrayParser',0): cell[1 3]{1 | 2 | 3}."""
        assert _matches(loadjson('{"v": [1, 2, 3]}', FastArrayParser=0)['v'], [1, 2, 3])

    @pytest.mark.parametrize('key', ['FastArrayParser', 'fastarrayparser', 'fastArrayParser', 'FASTARRAYPARSER'])
    def test_any_letter_case_is_honoured(self, key):
        """varargin2struct.m stores every key as lower(key), so MATLAB accepts any casing.

        MATLAB R2026a gives cell[1 3]{1 | 2 | 3} for 'fastArrayParser', 'FASTARRAYPARSER'
        and 'fastarrayparser' alike.
        """
        assert _matches(loadjson('{"v": [1, 2, 3]}', **{key: 0})['v'], [1, 2, 3])

    def test_simplify_cell_is_matched_in_any_letter_case_too(self):
        """loadjson('{"v": [[1,2],[3,4]]}','FastArrayParser',0,'simplifyCELL',1): double[2 2] [1 2;3 4]."""
        got = loadjson('{"v": [[1,2],[3,4]]}', FastArrayParser=0, simplifyCELL=1)['v']
        assert _matches(got, np.array([[1.0, 2], [3, 4]]))

    def test_two_evaluates_each_inner_array(self):
        """FastArrayParser 2 on [[1,[2,3]],[4,[5,6]]]: cell[1 2]{cell[1 2]{1 | [2 3]} | cell[1 2]{4 | [5 6]}}.

        The outer array is below the threshold, so it is parsed element by
        element. Each inner array then fails the fast branch and is evaluated.
        """
        got = loadjson('{"v": [[1,[2,3]],[4,[5,6]]]}', FastArrayParser=2)['v']
        assert _matches(got, [[1, np.array([2.0, 3])], [4, np.array([5.0, 6])]])

    def test_two_starts_one_level_down(self):
        """loadjson('{"v": [[1,2],[3,4]]}','FastArrayParser',2): cell[1 2]{[1 2] | [3 4]}."""
        got = loadjson('{"v": [[1,2],[3,4]]}', FastArrayParser=2)['v']
        assert _matches(got, [np.array([1.0, 2]), np.array([3.0, 4])])

    def test_two_leaves_matrices_inside_a_three_level_array(self):
        """FastArrayParser 2 on [[[1,2],[3,4]],[[5,6],[7,8]]]: cell[1 2]{[1 2;3 4] | [5 6;7 8]}."""
        got = loadjson('{"v": [[[1,2],[3,4]],[[5,6],[7,8]]]}', FastArrayParser=2)['v']
        assert _matches(got, [np.array([[1.0, 2], [3, 4]]), np.array([[5.0, 6], [7, 8]])])

    def test_simplify_cell_does_the_collapsing_when_it_is_off(self):
        """FastArrayParser 0 with SimplifyCell 1 on [[1,2],[3,4]]: double[2 2] [1 2;3 4]."""
        got = loadjson('{"v": [[1,2],[3,4]]}', FastArrayParser=0, SimplifyCell=1)['v']
        assert _matches(got, np.array([[1.0, 2], [3, 4]]))


class TestNegativeZero:
    """sscanf and parse_number read the text '-0' as IEEE -0, so 1./x is -Inf in MATLAB.

    json.loads reads the integer -0 as the int 0, which has no sign, and a
    re-spelling as '0' would return +0. Every expected sign below is MATLAB
    R2026a's, measured as 1./x.
    """

    @pytest.mark.parametrize(
        'text, options, pick',
        [
            # [-0]: 1./x = -Inf, from the fast branch's one-row read
            ('[-0]', {}, lambda got: got[0]),
            # {"v": -0}: 1./x = -Inf, from parse_number
            ('{"v": -0}', {}, lambda got: got['v']),
            # [[-0,1],[2,3]]: 1./x(1,1) = -Inf, from the reshape
            ('{"v": [[-0,1],[2,3]]}', {}, lambda got: got['v'][0, 0]),
            # [1,[-0,[2]]]: 1./x{2}(1) = -Inf, from the eval
            ('{"v": [1,[-0,[2]]]}', {}, lambda got: got['v'][1][0, 0]),
            # [-0,1] under FastArrayParser 0: 1./x{1} = -Inf, from parse_number
            ('{"v": [-0, 1]}', {'FastArrayParser': 0}, lambda got: got['v'][0]),
            # [-0.0]: 1./x = -Inf; json.loads already kept this one
            ('{"v": [-0.0]}', {}, lambda got: got['v'][0]),
        ],
    )
    def test_it_keeps_the_sign(self, text, options, pick):
        value = pick(loadjson(text, **options))
        assert value == 0
        assert np.signbit(value)

    def test_a_positive_zero_stays_positive(self):
        """Control: loadjson('[0]') is 0, and 1./x is Inf."""
        assert not np.signbit(loadjson('[0]')[0])


class TestUnicodeEscapes:
    """parseStr copies a backslash-u escape into the string as its six characters.

    Python's json decodes it to the code point. Each expected value is what
    MATLAB R2025b's loadjson.m returned for the same text.
    """

    def test_a_value_keeps_the_six_characters(self):
        got = loadjson('{"a": "caf\\u00e9"}')['a']
        assert got == 'caf' + chr(92) + 'u00e9'
        assert len(got) == 9

    def test_a_surrogate_pair_keeps_all_twelve(self):
        assert len(loadjson('{"a": "\\ud83d\\ude00"}')['a']) == 12

    def test_an_escaped_backslash_before_a_u_is_one_backslash(self):
        """Six characters on both sides, and the scan must not read this one as an escape."""
        assert loadjson('{"a": "\\\\u0041"}')['a'] == chr(92) + 'u0041'

    def test_it_holds_inside_an_array(self):
        got = loadjson('{"a": ["x\\u00e9", {"b": 1}]}')['a'][0]
        assert got == 'x' + chr(92) + 'u00e9'

    def test_it_holds_where_the_m_evaluates_the_array(self):
        """MATLAB's eval route gives a string with the same character codes."""
        got = loadjson('{"a": [["x\\u00e9"],[1]]}')['a'][0][0]
        assert got == 'x' + chr(92) + 'u00e9'

    def test_a_sentinel_written_with_an_escape_is_not_a_sentinel(self):
        """The string is the ten characters, so _NaN_ never matches it."""
        assert loadjson('{"a": "\\u005fNaN_"}')['a'] == chr(92) + 'u005fNaN_'

    def test_a_key_keeps_the_six_characters(self):
        """loadjson.m's valid_field then mangles it to caf_0x5C_u00e9, which a dict does not need."""
        assert list(loadjson('{"caf\\u00e9": 1}')) == ['caf' + chr(92) + 'u00e9']

    def test_the_other_escapes_are_still_decoded(self):
        """loadjson.m gives the codes 10 9 47 34 8 12 13."""
        got = loadjson('{"a": "\\n\\t\\/\\"\\b\\f\\r"}')['a']
        assert [ord(character) for character in got] == [10, 9, 47, 34, 8, 12, 13]

    def test_they_are_decoded_beside_a_unicode_escape(self):
        assert loadjson('{"a": "\\n\\u00e9"}')['a'] == '\n' + chr(92) + 'u00e9'

    def test_a_literal_non_ascii_character_stays_itself(self):
        assert loadjson('{"a": "caf' + chr(233) + '"}')['a'] == 'caf' + chr(233)

    def test_savejson_writes_it_back_unchanged(self):
        """savejson.m returns the characters of "caf, the escape, ", newline."""
        text = 'caf' + chr(92) + 'u00e9'
        assert savejson('', loadjson('{"a": "caf\\u00e9"}')['a']) == '"' + text + '"\n'

    @pytest.mark.parametrize(
        'written, expected',
        [
            # An escaped backslash, then a whole escape: two backslashes and u00e9 in MATLAB R2025b
            (3 * chr(92) + 'u00e9', 2 * chr(92) + 'u00e9'),
            # Two escaped backslashes and no escape at all: the same text in MATLAB R2025b
            (4 * chr(92) + 'u00e9', 2 * chr(92) + 'u00e9'),
            # The escape with an escape of each other kind after it
            (chr(92) + 'u00e9' + chr(92) + 'n' + chr(92) + '"', chr(92) + 'u00e9\n"'),
        ],
    )
    def test_the_backslashes_are_read_in_pairs_from_the_left(self, written, expected):
        assert loadjson('{"a": "' + written + '"}')['a'] == expected

    def test_a_malformed_escape_is_still_refused(self):
        """The grammar stays json's."""
        with pytest.raises(json.JSONDecodeError):
            loadjson('{"a": "\\u00"}')
