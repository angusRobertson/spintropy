"""Byte-parity tests for interfaces/jsonlab_1_5/savejson.py.

`s2json.m` calls `savejson('spinach',spinach,file_name)` and the result is
read by MestReNova, which either parses the dialect or does not. So the
reference here is the JSON **text** rather than a parsed structure:
whitespace, the `%.10g` float format and the array nesting are all part of
the contract.

Each of the 29 cases below is compared with the exact text MATLAB R2025b's
savejson writes for it.

Three things the source made look simpler than they are:

- **The `_ArrayType_` struct is not unconditional.** jsonlab's `mat2json` forces
  it only for N-D, sparse, complex and empty-but-sized arrays; a plain real
  matrix goes out as nested JSON arrays, because `ArrayToStruct` defaults to
  **0**. An encoder that always emitted the struct would be as wrong as the
  one that never did.
- **`_ArrayData_` is column-major and its shape varies by branch.** A dense
  real N-D array flattens to one row; a dense complex array becomes an
  `N x 2` block of `[re, im]` pairs; a sparse matrix becomes `[ix, iy, val]`
  triplets, but a sparse **vector** stores only the varying index and so has
  one column fewer.
- **MATLAB's `%g` spells the non-finite doubles `NaN`, `Inf` and `-Inf`**,
  and jsonlab's own regexprep then rewrites them to `"_NaN_"`, `"_Inf_"` and
  `"-_Inf_"`. Python's `%g` spells them `nan`/`inf`, which that substitution
  does not match.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import scipy.sparse as sp

from _reference import load_reference
from spintropy.interfaces.jsonlab_1_5.savejson import savejson


@pytest.fixture(scope='module')
def golden():
    return load_reference('jsonlab_reference')


def _payload():
    """The structure s2json actually assembles."""
    n = np.arange(1, 9)
    return {
        'sys': {'magnet': 14.1, 'isotopes': ['1H', '13C']},
        'inter': {'zeeman': {'scalar': [1.5, 2.5]}, 'coupling': {'scalar': [[0, 140], [0, 0]]}},
        'parameters': {'spins': ['1H'], 'sweep': 5000, 'npoints': 8},
        'fid': (n * np.exp(-1j * n / 3)).reshape(-1, 1),
    }


CASES = {
    'real_scalar': 3.5,
    'real_rowvec': np.array([1.0, 2, 3]),
    'real_colvec': np.array([[1.0], [2], [3]]),
    'real_matrix': np.array([[1.0, 2, 3], [4, 5, 6]]),
    'real_negative': np.array([-1.5, 0.0, 2.25]),
    'real_precision': np.array([np.pi, 1 / 3, 1e-12, 123456789012345.0]),
    'nan_inf': np.array([np.nan, np.inf, -np.inf, 1.0]),
    'nd_array': np.arange(1, 25, dtype=float).reshape(2, 3, 4, order='F'),
    'complex_scalar': np.array(1 + 2j),
    'complex_rowvec': np.array([1 + 1j, 2 - 3j, 4 + 0j]),
    'complex_colvec': np.array([[1 + 1j], [2 - 3j], [4 + 0j]]),
    'complex_matrix': np.array([[1 + 1j, 2 + 0j], [3 + 0j, 4 - 2j]]),
    'empty_sized': np.zeros((0, 3)),
    'empty_plain': np.zeros((0, 0)),
    'sparse_matrix': sp.csc_matrix(np.diag([1.0, 2, 3])),
    'sparse_rowvec': sp.csc_matrix(np.array([[0.0, 5, 0, 7]])),
    'sparse_colvec': sp.csc_matrix(np.array([[0.0], [5], [0], [7]])),
    'sparse_complex': sp.csc_matrix(np.array([[1 + 1j, 0], [0, 2 - 3j]])),
    'logical_arr': np.array([True, False, True]),
    'int32_arr': np.array([1, 2, 3], dtype=np.int32),
    'single_arr': np.array([1.5, 2.5], dtype=np.float32),
    'string_scalar': 'hello world',
    'string_escaped': 'a"b\\c/d',
    'struct_flat': {'alpha': 1.0, 'beta': np.array([1.0, 2, 3]), 'gamma': 'text'},
    'struct_nested': {'outer': {'inner': {'value': 42.0}, 'other': np.array([1.0, 2])}},
    'cell_flat': [1.0, 'two', np.array([3.0, 4])],
    'struct_array': [{'a': 1.0}, {'a': 2.0}],
    's2json_payload': _payload(),
    's2json_states': {
        **_payload(),
        'fid': {
            'cos': np.arange(1, 7).reshape(3, 2, order='F') + 0.5j,
            'sin': np.arange(6, 0, -1).reshape(3, 2, order='F') - 0.25j,
        },
    },
}


class TestByteParityWithMatlab:
    """Every branch of savejson.m's mat2json, compared as text."""

    @pytest.mark.parametrize('name', sorted(CASES))
    def test_output_is_byte_identical(self, golden, name):
        # The two s2json cases carry the root name s2json.m passes
        rootname = 'spinach' if name.startswith('s2json') else 'root'
        assert savejson(rootname, CASES[name]) == golden[name]

    def test_the_golden_covers_every_case(self, golden):
        """Guard: a case silently dropped from the .m generator would make the
        parametrised test above shrink without failing."""
        assert set(golden) == set(CASES)
        assert len(CASES) == 29


class TestTheEncodingRulesThemselves:
    """Stated as properties, so a regression names its own cause."""

    def test_a_plain_real_matrix_is_not_wrapped_in_a_struct(self):
        """ArrayToStruct defaults to 0, so _ArrayType_ must NOT appear."""
        out = savejson('root', np.array([[1.0, 2], [3, 4]]))
        assert '_ArrayType_' not in out
        assert '[1,2]' in out and '[3,4]' in out

    def test_a_complex_array_always_is(self):
        out = savejson('root', np.array([1 + 1j]))
        assert '"_ArrayType_": "double"' in out
        assert '"_ArrayIsComplex_": 1' in out

    def test_complex_data_is_column_major_re_im_pairs(self):
        """Not {"real": [...], "imag": [...]}, which MestReNova does not understand."""
        out = savejson('root', np.array([[1 + 1j, 2 + 0j], [3 + 0j, 4 - 2j]]))
        assert '"real"' not in out and '"imag"' not in out
        body = out[out.index('"_ArrayData_"') :]
        order = [body.index(pair) for pair in ('[1,1]', '[3,0]', '[2,0]', '[4,-2]')]
        assert order == sorted(order)

    def test_a_sparse_vector_stores_one_index_column(self):
        """[iy, val], not [ix, iy, val]."""
        out = savejson('root', sp.csc_matrix(np.array([[0.0, 5, 0, 7]])))
        assert '"_ArrayIsSparse_": 1' in out
        assert '[2,5]' in out and '[4,7]' in out

    def test_non_finite_doubles_become_quoted_sentinels(self):
        out = savejson('root', np.array([np.nan, np.inf, -np.inf]))
        assert '"_NaN_"' in out and '"_Inf_"' in out and '"-_Inf_"' in out
        assert 'nan' not in out and 'inf' not in out

    def test_the_float_format_is_ten_significant_digits(self):
        """%.10g, not repr. A 17-digit float would not match MATLAB."""
        assert '3.141592654' in savejson('root', np.array([np.pi]))

    def test_forward_slash_is_escaped(self):
        """jsonlab escapes '/', which json.dumps does not."""
        assert '\\/' in savejson('root', 'a/b')

    def test_the_root_is_wrapped_and_newline_terminated(self):
        out = savejson('root', 3.5)
        assert out.startswith('{\n\t"root": ')
        assert out.endswith('}\n')

    def test_an_empty_root_name_merges_the_level_down(self):
        assert savejson('', np.array([1.0, 2])) == '[1,2]\n'


class TestOptions:
    """The option plumbing, since jsonopt is case-insensitive."""

    def test_array_to_struct_forces_the_struct_form(self):
        out = savejson('root', np.array([1.0, 2, 3]), ArrayToStruct=1)
        assert '"_ArrayType_": "double"' in out
        assert '"_ArraySize_": [1,3]' in out

    def test_float_format_is_honoured(self):
        assert '3.14' in savejson('root', np.array([np.pi]), FloatFormat='%.3g')

    def test_compact_drops_all_whitespace(self):
        out = savejson('root', np.array([1.0, 2]), Compact=1)
        assert '\t' not in out
        assert out == '{"root": [1,2]}\n'

    def test_options_are_case_insensitive(self):
        """jsonopt.m falls back to the lower-case key."""
        assert savejson('root', np.array([np.pi]), floatformat='%.3g') == savejson(
            'root', np.array([np.pi]), FloatFormat='%.3g'
        )


class TestFileOutput:
    def test_it_writes_the_same_text_it_returns(self, tmp_path):
        target = tmp_path / 'out.json'
        returned = savejson('root', _payload(), str(target))
        assert target.read_text() == returned


# MATLAB's [] is written None here. Each expected string is what MATLAB
# R2026a's savejson.m returned for the MATLAB spelling on the right, printed
# with jsonencode. None of the 29 goldens above carries an empty cell: the
# s2json payload writes its coupling cell with 0, not [].
NONE_CASES = {
    # savejson('',{[]})
    'cell_of_empty': (('', [None]), {}, '[\n\tnull\n]\n'),
    # savejson('',{[],140;[],[]})
    'coupling_cell': (
        ('', [[None, 140.0], [None, None]]),
        {},
        '[\n\t[\n\t\tnull,\n\t\t140\n\t],\n\t[\n\t\tnull,\n\t\tnull\n\t]\n]\n',
    ),
    # savejson('x',struct('a',[]))
    'struct_field': (('x', {'a': None}), {}, '{\n\t"x": {\n\t\t"a": null\n\t}\n}\n'),
    # savejson('',[])
    'bare_root': (('', None), {}, 'null\n'),
    # savejson('x',[])
    'named_root': (('x', None), {}, '{\n\t"x": null\n}\n'),
    # savejson('',{[]},'ArrayToStruct',1)
    'array_to_struct': (
        ('', [None]),
        {'ArrayToStruct': 1},
        '[\n\t{\n\t\t"_ArrayType_": "double",\n\t\t"_ArraySize_": [0,0],\n\t\t"_ArrayData_": null\n\t}\n]\n',
    ),
    # savejson('',{1,[]})
    'beside_a_number': (('', [1.0, None]), {}, '[\n\t1,\n\tnull\n]\n'),
    # savejson('spinach',struct('inter',struct('coupling',struct('scalar',{{[],140;[],[]}}))))
    's2json_inter': (
        ('spinach', {'inter': {'coupling': {'scalar': [[None, 140.0], [None, None]]}}}),
        {},
        '{\n\t"spinach": {\n\t\t"inter": {\n\t\t\t"coupling": {\n\t\t\t\t"scalar": [\n\t\t\t\t\t[\n'
        '\t\t\t\t\t\tnull,\n\t\t\t\t\t\t140\n\t\t\t\t\t],\n\t\t\t\t\t[\n\t\t\t\t\t\tnull,\n'
        '\t\t\t\t\t\tnull\n\t\t\t\t\t]\n\t\t\t\t]\n\t\t\t}\n\t\t}\n\t}\n}\n',
    ),
    # savejson('',{[]},'Compact',1)
    'compact': (('', [None]), {'Compact': 1}, '[null]'),
}


class TestNoneIsMatlabsEmptyMatrix:
    """mat2json does not force [] into the struct form, so matdata2json writes null.

    `[]` is 0x0: it is empty, but ``any(size(item))`` is false. Without a
    branch for None, ``float(None)`` would raise TypeError on every ``inter``
    built in the house style -- a coupling cell filled with None -- on its way
    through s2json.
    """

    @pytest.mark.parametrize('name', sorted(NONE_CASES))
    def test_it_writes_what_matlab_writes(self, name):
        (rootname, obj), options, expected = NONE_CASES[name]
        assert savejson(rootname, obj, **options) == expected


# Each expected string below is what MATLAB R2025b's savejson.m returned for the MATLAB call on the left.
FORCE_ROOT_CASES = {
    # savejson('',struct('a',1),'ForceRootName',1)
    'struct': (('', {'a': 1.0}), {'ForceRootName': 1}, '{\n\t"root": {\n\t\t"a": 1\n\t}\n}\n'),
    # savejson('',struct('a',1),'ForceRootName',2)
    'any_true_value': (('', {'a': 1.0}), {'ForceRootName': 2}, '{\n\t"root": {\n\t\t"a": 1\n\t}\n}\n'),
    # savejson('',{1,'b'},'ForceRootName',1)
    'cell': (('', [1.0, 'b']), {'ForceRootName': 1}, '{\n\t"root": [\n\t\t1,\n\t\t"b"\n\t]\n}\n'),
    # savejson('',struct(),'ForceRootName',1)
    'empty_struct': (('', {}), {'ForceRootName': 1}, '{\n\t"root": {\n\t}\n}\n'),
    # savejson('x',struct('a',1),'ForceRootName',1)
    'a_given_name_wins': (('x', {'a': 1.0}), {'ForceRootName': 1}, '{\n\t"x": {\n\t\t"a": 1\n\t}\n}\n'),
    # savejson('',[1 2],'ForceRootName',1): only a struct or a cell takes 'root'
    'numeric_stays_unnamed': (('', np.array([1.0, 2])), {'ForceRootName': 1}, '{\n\t[1,2]\n}\n'),
    # savejson('','abc','ForceRootName',1)
    'text_stays_unnamed': (('', 'abc'), {'ForceRootName': 1}, '{\n\t"abc"\n}\n'),
}


class TestForceRootName:
    """savejson.m names a struct or a cell 'root' when the name is empty and the option is on."""

    @pytest.mark.parametrize('name', sorted(FORCE_ROOT_CASES))
    def test_it_writes_what_matlab_writes(self, name):
        (rootname, obj), options, expected = FORCE_ROOT_CASES[name]
        assert savejson(rootname, obj, **options) == expected


EMPTY_STRUCT_CASES = {
    # savejson('',struct())
    'root': (('', {}), {}, '{\n}\n'),
    # savejson('a',struct())
    'named': (('a', {}), {}, '{\n\t"a": {\n\t}\n}\n'),
    # savejson('',struct('a',struct()))
    'nested': (('', {'a': {}}), {}, '{\n\t"a": {\n\t}\n}\n'),
    # savejson('a',struct(),'SingletArray',1)
    'singlet': (('a', {}), {'SingletArray': 1}, '{\n\t"a": [\n\t\t{\n\t\t}\n\t]\n}\n'),
    # savejson('',struct(),'SingletArray',1)
    'singlet_root': (('', {}), {'SingletArray': 1}, '{\n}\n'),
    # savejson('',struct(),'Compact',1)
    'compact': (('', {}), {'Compact': 1}, '{}'),
    # savejson('a',struct(),'Compact',1)
    'compact_named': (('a', {}), {'Compact': 1}, '{"a": {}}\n'),
    # savejson('',{struct()})
    'in_a_cell': (('', [{}]), {}, '[\n\t{\n\t}\n]\n'),
}


class TestAnEmptyDictIsAScalarStruct:
    """struct() is 1x1, so isempty is false for it. A dict is never struct([]), whose spelling is []."""

    @pytest.mark.parametrize('name', sorted(EMPTY_STRUCT_CASES))
    def test_it_writes_what_matlab_writes(self, name):
        (rootname, obj), options, expected = EMPTY_STRUCT_CASES[name]
        assert savejson(rootname, obj, **options) == expected

    def test_an_empty_list_is_still_the_empty_array(self):
        # savejson('',struct([])) is '[]' in MATLAB, and so is the empty cell
        assert savejson('', []) == '[]\n'


class TestFileNameAndJsonpAndNoRowBracket:
    """Three options of savejson.m, each of which does what the .m does."""

    @pytest.mark.parametrize('option', ['FileName', 'FILENAME'])
    def test_the_file_name_option_writes_the_file(self, tmp_path, option):
        target = tmp_path / 'out.json'
        returned = savejson('', {'a': 1.0}, **{option: str(target)})
        assert returned == '{\n\t"a": 1\n}\n'
        assert target.read_text() == returned

    def test_save_binary_writes_the_same_bytes(self, tmp_path):
        target = tmp_path / 'out.json'
        savejson('', {'a': 1.0}, FileName=str(target), SaveBinary=1)
        assert target.read_bytes() == b'{\n\t"a": 1\n}\n'

    def test_the_file_holds_the_padded_text(self, tmp_path):
        target = tmp_path / 'out.json'
        savejson('', 5.0, JSONP='foo', FileName=str(target))
        assert target.read_text() == 'foo([5]\n);\n'

    @pytest.mark.parametrize(
        'rootname, obj, options, expected',
        [
            ('', 5.0, {'JSONP': 'foo'}, 'foo([5]\n);\n'),
            ('', 5.0, {'jsonp': 'foo'}, 'foo([5]\n);\n'),
            ('a', 5.0, {'JSONP': 'foo'}, 'foo({\n\t"a": 5\n}\n);\n'),
            ('a', 5.0, {'JSONP': 'foo', 'Compact': 1}, 'foo({"a": 5}\n);'),
            ('', np.array([1.0, 2]), {'JSONP': 'foo', 'Compact': 1}, 'foo([1,2]);'),
        ],
    )
    def test_jsonp_wraps_what_matlab_wraps(self, rootname, obj, options, expected):
        assert savejson(rootname, obj, **options) == expected

    @pytest.mark.parametrize(
        'options, expected',
        [
            ({'NoRowBracket': 0}, '{\n\t"a": [5]\n}\n'),
            ({'NoRowBracket': 1}, '{\n\t"a": 5\n}\n'),
            ({'NoRowBracket': 0, 'SingletArray': 0}, '{\n\t"a": 5\n}\n'),
            ({'NoRowBracket': 1, 'SingletArray': 1}, '{\n\t"a": [5]\n}\n'),
        ],
    )
    def test_no_row_bracket_sets_singlet_array_unless_that_is_given(self, options, expected):
        with pytest.warns(UserWarning, match="Option 'NoRowBracket' is depreciated"):
            assert savejson('a', 5.0, **options) == expected

    def test_an_option_name_in_any_case_is_read(self):
        assert savejson('a', np.array([np.pi]), FLOATFORMAT='%.3g') == '{\n\t"a": 3.14\n}\n'

    def test_an_unknown_option_is_ignored_as_it_is_in_matlab(self):
        assert savejson('a', 5.0, NoSuchOption=1) == '{\n\t"a": 5\n}\n'


# (format, value, what MATLAB R2025b's sprintf(format,value) returned)
SPRINTF_CASES = [
    # An integer conversion on a value that is not an integer is overridden with %e
    ('%d', 2.7, '2.700000e+00'),
    ('%d', -2.7, '-2.700000e+00'),
    ('%i', -2.7, '-2.700000e+00'),
    ('%u', 2.5, '2.500000e+00'),
    ('%x', 2.7, '2.700000e+00'),
    ('%X', 2.7, '2.700000e+00'),
    ('%o', 2.7, '2.700000e+00'),
    ('%c', 2.7, '2.700000e+00'),
    ('%d', 1e-5, '1.000000e-05'),
    # The override keeps the flags, the width and the precision
    ('%20d', 2.7, '        2.700000e+00'),
    ('%-20d', 2.7, '2.700000e+00        '),
    ('%020d', -2.7, '-00000002.700000e+00'),
    ('%+d', 2.7, '+2.700000e+00'),
    ('% d', 2.7, ' 2.700000e+00'),
    ('%.3d', 2.7, '2.700e+00'),
    ('%+x', 2.7, '+2.700000e+00'),
    # An integer-valued double is printed as the integer
    ('%d', 3.0, '3'),
    ('%d', -3.0, '-3'),
    ('%d', -0.0, '0'),
    ('%x', 255.0, 'ff'),
    ('%X', 255.0, 'FF'),
    ('%o', 255.0, '377'),
    ('%u', 3.0, '3'),
    ('%ld', 3.0, '3'),
    ('%hd', 3.0, '3'),
    ('%lu', 3.0, '3'),
    # Only as far as the C type goes
    ('%d', 2.0**53, '9007199254740992'),
    ('%d', 2.0**63 - 1024, '9223372036854774784'),
    ('%d', 2.0**63, '9.223372e+18'),
    ('%d', -(2.0**63), '-9223372036854775808'),
    ('%d', -(2.0**63) - 2048, '-9.223372e+18'),
    ('%d', 1e20, '1.000000e+20'),
    ('%u', 2.0**63, '9223372036854775808'),
    ('%u', 2.0**64 - 2048, '18446744073709549568'),
    ('%u', 2.0**64, '1.844674e+19'),
    ('%x', 2.0**64 - 2048, 'fffffffffffff800'),
    ('%o', 2.0**63, '1000000000000000000000'),
    # The unsigned conversions refuse a negative value
    ('%u', -3.0, '-3.000000e+00'),
    ('%x', -3.0, '-3.000000e+00'),
    ('%o', -3.0, '-3.000000e+00'),
    ('%u', -0.0, '0'),
    # C's flags, where Python's % differs from it
    ('%+x', 255.0, 'ff'),
    ('% x', 255.0, 'ff'),
    ('%+u', 3.0, '3'),
    ('%+o', 3.0, '3'),
    ('%#x', 255.0, '0xff'),
    ('%#X', 255.0, '0XFF'),
    ('%#x', 0.0, '0'),
    ('%#o', 255.0, '0377'),
    ('%#o', 0.0, '0'),
    ('%#d', 3.0, '3'),
    ('%#8o', 255.0, '    0377'),
    ('%#08x', 255.0, '0x0000ff'),
    ('%#.3o', 255.0, '0377'),
    ('%#.3o', 3.0, '003'),
    ('%#.0o', 0.0, '0'),
    ('%#.5x', 3.0, '0x00003'),
    ('%#.0x', 0.0, ''),
    ('%05.3d', 3.0, '  003'),
    ('%05.3x', 255.0, '  0ff'),
    ('%-05d', 3.0, '3    '),
    ('%+05d', 3.0, '+0003'),
    ('% 05d', 3.0, ' 0003'),
    ('%.0d', 0.0, ''),
    ('%5.0d', 0.0, '     '),
    ('%.0d', 3.0, '3'),
    ('%+d', 0.0, '+0'),
    ('%+ d', 3.0, '+3'),
    ('%-+5d', 3.0, '+3   '),
    ('%05d', -3.0, '-0003'),
    ('%.3d', -3.0, '-003'),
    ('%8.3d', -3.0, '    -003'),
    # %c takes a UTF-16 code unit
    ('%c', 65.0, 'A'),
    ('%5c', 65.0, '    A'),
    ('%05c', 65.0, '0000A'),
    ('%+c', 65.0, 'A'),
    ('%c', 65535.0, chr(65535)),
    ('%c', 65536.0, '6.553600e+04'),
    ('%c', -3.0, '-3.000000e+00'),
    # A floating conversion is C's
    ('%.10g', np.pi, '3.141592654'),
    ('%.10g', -0.0, '-0'),
    ('%e', -0.0, '-0.000000e+00'),
    ('%.3e', 1.5, '1.500e+00'),
    # A format's literal text and its escapes
    ('<%5d>', 1.5, '<1.500000e+00>'),
    ('<%5d>', 2.0, '<    2>'),
    ('v%d%%', 2.0, 'v2%'),
    ('\\t%.5g', 1.5, '\t1.5'),
    ('\\n%g', 1.0, '\n1'),
    ('\\\\%g', 1.0, '\\1'),
    ('\\a%g', 1.0, '\a1'),
    ('\\b%g', 1.0, '\b1'),
    ('\\f%g', 1.0, '\f1'),
    ('\\r%g', 1.0, '\r1'),
    ('\\v%g', 1.0, '\v1'),
    ('\\x41%g', 1.0, 'A1'),
    ('\\101%g', 1.0, 'A1'),
]


class TestFloatFormatIsSprintf:
    """savejson.m's matdata2json renders every element with MATLAB's sprintf, which is not Python's %."""

    @pytest.mark.parametrize('floatformat, value, expected', SPRINTF_CASES)
    def test_an_element_reads_as_matlab_prints_it(self, floatformat, value, expected):
        # Two elements, so that no scalar path strips a bracket from the text
        out = savejson('', np.array([value, value]), FloatFormat=floatformat)
        assert out == '[' + expected + ',' + expected + ']\n'

    def test_the_failing_inputs_as_whole_texts(self):
        assert savejson('root', np.array([2.7, 3.0]), FloatFormat='%d') == '{\n\t"root": [2.700000e+00,3]\n}\n'
        assert savejson('root', np.array([255.0, 16.0]), FloatFormat='%x') == '{\n\t"root": [ff,10]\n}\n'

    @pytest.mark.parametrize(
        'array, floatformat, expected',
        [
            (np.array([-2.7, -3.0]), '%i', '{\n\t"root": [-2.700000e+00,-3]\n}\n'),
            (np.array([2.5, -3.0]), '%u', '{\n\t"root": [2.500000e+00,-3.000000e+00]\n}\n'),
            (np.array([True, False]), '%d', '{\n\t"root": [1,0]\n}\n'),
            (np.array([1, -2], dtype=np.int32), '%d', '{\n\t"root": [1,-2]\n}\n'),
            (np.array([2.5, 3.0], dtype=np.float32), '%d', '{\n\t"root": [2.500000e+00,3]\n}\n'),
            (np.array([1.5, 2.0]), '\\t%.5g', '{\n\t"root": [\t1.5,\t2]\n}\n'),
            (np.array([1.5, 2.0]), 'v%d%%', '{\n\t"root": [v1.500000e+00%,v2%]\n}\n'),
            (np.array([-0.0, 1.0]), '%.10g', '{\n\t"root": [-0,1]\n}\n'),
        ],
    )
    def test_each_class_and_each_literal_reads_as_in_matlab(self, array, floatformat, expected):
        assert savejson('root', array, FloatFormat=floatformat) == expected

    @pytest.mark.parametrize(
        'floatformat, expected',
        [
            ('%d', '["_NaN_","_Inf_","-_Inf_",1]'),
            ('%x', '["_NaN_","_Inf_","-_Inf_",1]'),
            ('%8.3f', '[     "_NaN_",     "_Inf_",    "-_Inf_",   1.000]'),
            ('%8g', '[     "_NaN_",     "_Inf_",    "-_Inf_",       1]'),
        ],
    )
    def test_a_non_finite_element_keeps_the_width(self, floatformat, expected):
        out = savejson('root', np.array([np.nan, np.inf, -np.inf, 1.0]), FloatFormat=floatformat)
        assert out == '{\n\t"root": ' + expected + '\n}\n'

    @pytest.mark.parametrize(
        'floatformat, nan_text, inf_text, minus_inf_text',
        [
            ('%8d', '     NaN', '     Inf', '    -Inf'),
            ('%-8d', 'NaN     ', 'Inf     ', '-Inf    '),
            ('%08d', '     NaN', '     Inf', '    -Inf'),
            ('%+d', 'NaN', '+Inf', '-Inf'),
            ('% d', 'NaN', ' Inf', '-Inf'),
            ('%.3d', 'NaN', 'Inf', '-Inf'),
            ('%+8d', '     NaN', '    +Inf', '    -Inf'),
            ('%08.3f', '     NaN', '     Inf', '    -Inf'),
            ('%.2f', 'NaN', 'Inf', '-Inf'),
            ('%+f', 'NaN', '+Inf', '-Inf'),
            ('%5c', '  NaN', '  Inf', ' -Inf'),
            ('<%5d>', '<  NaN>', '<  Inf>', '< -Inf>'),
            ('v%d%%', 'vNaN%', 'vInf%', 'v-Inf%'),
            ('%+x', 'NaN', '+Inf', '-Inf'),
        ],
    )
    def test_the_spelling_of_a_non_finite_element_before_the_sentinels(
        self, floatformat, nan_text, inf_text, minus_inf_text
    ):
        # Sentinels that write the sign and the name back unchanged show what sprintf wrote
        out = savejson(
            '', np.array([np.nan, np.inf, -np.inf]), FloatFormat=floatformat, Inf='$1Inf', NaN='NaN', Compact=1
        )
        assert out == '[' + nan_text + ',' + inf_text + ',' + minus_inf_text + ']'

    @pytest.mark.parametrize(
        'floatformat',
        [
            'abc',
            '%d/%d',
            '%a',
            '%A',
            '%r',
            '%lf',
            '%bx',
            '%tx',
            '%5%|%d',
            '\\q%g',
            # %s takes a whole run of integer-valued elements as one string
            '%s',
            '%8s',
            '%-5s',
            '%.0s',
            '%.2s',
            '%.s',
            'x%sy',
            # sprintf writes nothing for %c with a precision, and savejson.m then raises
            '%.3c',
            '%.0c',
            '%.c',
            '%8.3c',
            '%-08.3c',
            # The backslash that ends a format reads the comma savejson.m puts after it
            '%d\\',
            '%g\\\\\\',
            # A numeric escape past one UTF-16 code unit gives empty text, and savejson.m then raises
            '\\200000%d',
            '\\7777777%d',
            '\\x10000%d',
            '\\x110000%d',
        ],
    )
    @pytest.mark.parametrize('elements', [[65.0, 66.0], [1.5, 2.0], [65.0]])
    def test_a_format_the_port_cannot_follow_is_refused(self, floatformat, elements):
        with pytest.raises(ValueError, match='FloatFormat'):
            savejson('', np.array(elements), FloatFormat=floatformat)


# (FloatFormat, the elements, what MATLAB R2025b's whole savejson('',elements,'FloatFormat',format) returned)
WHOLE_TEXT_CASES = [
    ('%+x', [255.0, 255.0], '[ff,ff]\n'),
    ('%-8.3x', [255.0, 255.0], '[0ff     ,0ff     ]\n'),
    ('%X', [65535.0, 65535.0], '[FFFF,FFFF]\n'),
    ('%o', [2.7, 2.7], '[2.700000e+00,2.700000e+00]\n'),
    ('%c', [65.0, 65.0], '[A,A]\n'),
    ('%c', [65536.0, 65536.0], '[6.553600e+04,6.553600e+04]\n'),
    ('%8c', [65.0, 65.0], '[       A,       A]\n'),
    ('%08c', [65.0, 65.0], '[0000000A,0000000A]\n'),
    ('%d', [-(2.0**63), -(2.0**63)], '[-9223372036854775808,-9223372036854775808]\n'),
    ('%u', [2.0**63, 2.0**63], '[9223372036854775808,9223372036854775808]\n'),
    ('%x', [2.0**64, 2.0**64], '[1.844674e+19,1.844674e+19]\n'),
    ('%ld', [2.0**63, 2.0**63], '[9.223372e+18,9.223372e+18]\n'),
    ('%hd', [70000.0, 70000.0], '[70000,70000]\n'),
    ('%lx', [255.0, 255.0], '[ff,ff]\n'),
    ('%+.0d', [-0.0, 0.0], '[+,+]\n'),
    ('% 8.3d', [-3.0, -3.0], '[    -003,    -003]\n'),
    ('%#o', [0.0, 0.0], '[0,0]\n'),
    ('%#.0x', [0.0, 0.0], '[,]\n'),
    ('%#.3g', [1.0, 1.0], '[1.00,1.00]\n'),
    ('%.3e', [2.0**63, 2.0**63], '[9.223e+18,9.223e+18]\n'),
    ('%.30f', [2.7, 2.7], '[2.700000000000000177635683940025,2.700000000000000177635683940025]\n'),
    ('%g', [5e-324, 5e-324], '[4.94066e-324,4.94066e-324]\n'),
    ('%d', [np.nan, np.nan], '["_NaN_","_NaN_"]\n'),
    ('%08x', [np.inf, np.inf], '[     "_Inf_",     "_Inf_"]\n'),
    ('%+e', [-np.inf, -np.inf], '["-_Inf_","-_Inf_"]\n'),
    ('%c', [65.0, 66.0], '[A,B]\n'),
    # %c over elements that differ, where %s would run them together
    ('%c', [65.0, 2.7], '[A,2.700000e+00]\n'),
    ('%c', [2.7, 65.0], '[2.700000e+00,A]\n'),
    ('%c', [65.0, np.nan, 66.0], '[A,"_NaN_",B]\n'),
    ('%c', [[65.0, 66.0], [67.0, 68.0]], '[\n\t[A,B],\n\t[C,D]\n]\n'),
    # Under '-' and '0' together the zeros go on the right of a code unit, and a non-finite element takes spaces
    ('%-08c', [65.0, 66.0], '[A0000000,B0000000]\n'),
    ('%0-8c', [65.0, 66.0], '[A0000000,B0000000]\n'),
    ('%-08c', [65.0, 2.7], '[A0000000,2.700000e+00]\n'),
    ('%-08c', [np.nan, np.nan], '["_NaN_"     ,"_NaN_"     ]\n'),
    # A numeric escape reads every digit it can, as far as one UTF-16 code unit
    ('\\400%d', [1.0, 2.0], '[' + chr(256) + '1,' + chr(256) + '2]\n'),
    ('\\1234%d', [1.0, 2.0], '[' + chr(668) + '1,' + chr(668) + '2]\n'),
    ('\\177777%d', [1.0, 2.0], '[' + chr(65535) + '1,' + chr(65535) + '2]\n'),
    ('\\xFFFF%d', [1.0, 2.0], '[' + chr(65535) + '1,' + chr(65535) + '2]\n'),
    # Two backslashes that end a format are one literal backslash
    ('%d\\\\', [1.0, 2.0], '[1\\,2\\]\n'),
]


class TestTheWholeTextOfMatlabsSavejson:
    """Whole outputs of savejson.m under a FloatFormat, not one sprintf call at a time."""

    @pytest.mark.parametrize('floatformat, elements, expected', WHOLE_TEXT_CASES)
    def test_the_text_is_matlabs(self, floatformat, elements, expected):
        assert savejson('', np.array(elements), FloatFormat=floatformat) == expected


class TestTheTextParsesAsJson:
    """Identities a JSON parser checks, whatever anyone read in the .m."""

    @pytest.mark.parametrize(
        'obj, expected',
        [
            ({'a': 1.0}, {'root': {'a': 1}}),
            ([1.0, 'b'], {'root': [1, 'b']}),
            ((1.0, 'b'), {'root': [1, 'b']}),
            ({}, {'root': {}}),
        ],
    )
    def test_a_forced_root_name_gives_valid_json(self, obj, expected):
        assert json.loads(savejson('', obj, ForceRootName=1)) == expected

    def test_an_empty_dict_is_an_object_at_every_level(self):
        assert json.loads(savejson('', {})) == {}
        assert json.loads(savejson('a', {})) == {'a': {}}
        assert json.loads(savejson('', {'a': {'b': {}}})) == {'a': {'b': {}}}

    def test_the_file_option_and_the_return_value_are_one_text(self, tmp_path):
        target = tmp_path / 'out.json'
        returned = savejson('', {'a': np.array([1.5, 2.0])}, FileName=str(target), JSONP='foo')
        assert target.read_bytes().decode() == returned
        assert json.loads(returned[len('foo(') : -len(');\n')]) == {'a': [1.5, 2]}

    def test_the_file_name_argument_needs_no_option(self, tmp_path):
        target = tmp_path / 'out.json'
        assert savejson('', 5.0, str(target)) == target.read_text()


class TestASparseArrayListsOnlyWhatFindListsInMatlab:
    """MATLAB's find() never returns a stored zero or a repeated position."""

    def test_a_stored_zero_is_not_listed(self):
        with_zero = sp.csr_matrix(([1.0, 0.0, 2.0], ([0, 0, 1], [0, 1, 1])), shape=(2, 2))
        assert with_zero.nnz == 3
        assert savejson('root', with_zero) == savejson('root', sp.csc_matrix(np.diag([1.0, 2.0])))

    def test_repeated_positions_are_summed(self):
        repeated = sp.coo_matrix(([1.0, 1.0, 2.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2))
        assert savejson('root', repeated) == savejson('root', sp.csc_matrix(np.diag([2.0, 2.0])))

    def test_the_caller_s_matrix_is_left_as_it_was(self):
        with_zero = sp.csr_matrix(([1.0, 0.0, 2.0], ([0, 0, 1], [0, 1, 1])), shape=(2, 2))
        savejson('root', with_zero)
        assert with_zero.nnz == 3


class TestTheTripletsAreWhatFindGives:
    """The triplets of sparse([1 0;0 2]) by hand from find(): rows, columns and values, one based, column first."""

    def test_the_failing_call_lists_two_rows(self):
        with_zero = sp.csr_matrix(([1.0, 0.0, 2.0], ([0, 0, 1], [0, 1, 1])), shape=(2, 2))
        decoded = json.loads(savejson('root', with_zero))
        assert decoded['root']['_ArrayData_'] == [[1, 1, 1], [2, 2, 2]]

    def test_a_clean_matrix_writes_what_it_wrote(self):
        clean = sp.csc_matrix(np.array([[0.0, 3.0], [4.0, 0.0]]))
        decoded = json.loads(savejson('root', clean))
        assert decoded['root']['_ArrayData_'] == [[2, 1, 4], [1, 2, 3]]
