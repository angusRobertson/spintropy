"""Tests for interfaces/pdb_bmrb/read_bmrb.py: which rows textscan accepts, and what it reads from them.

The .m reads each line with textscan and the format '%f %f %s %s %s %f %f %f',
space as the delimiter and multiple delimiters as one, and keeps the row only when
all eight cells are filled. Every row and every expectation below was read back
from read_bmrb.m under MATLAB R2025b. A number ends at the first character that
cannot extend it; the format is recycled over what follows the eighth column, so
a ninth number lands in the first cell, harmlessly, and a tenth in the second, which
then cannot be assigned.

The shipped files' counts, sums and digests are read_bmrb.m's own on the same bytes.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from spintropy import read_bmrb
from spintropy.demodata import demodata_path

# The repository scratch tier; pytest's tmp_path resolves under /tmp, which is forbidden here
_SCRATCH_ROOT = Path(__file__).resolve().parents[3] / 'tmp'


def textscan_line(data_line, literal, field_types):
    """The private reader, imported here so that this module collects where it does not exist."""
    from spintropy.interfaces.pdb_bmrb.read_bmrb import _textscan_line

    return _textscan_line(data_line, literal, field_types)


_NOT_CANONICAL = 'BMRB file could not be parsed - the data format is not canonical.'
_NOT_ASSIGNABLE = (
    'Unable to perform assignment because the indices on the left side '
    'are not compatible with the size of the right side.'
)


@pytest.fixture
def bmrb_file(request):
    """A writer of one BMRB file under tmp/."""
    _SCRATCH_ROOT.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='read_bmrb-', dir=_SCRATCH_ROOT))
    request.addfinalizer(lambda: shutil.rmtree(scratch, ignore_errors=True))

    def write(text):
        path = scratch / 'row.bmrb'
        with open(path, 'w', newline='') as fid:
            fid.write(text)
        return str(path)

    return write


# fmt: off
ACCEPTED = [
    ('1 2 ALA HA H 4.23 0.02 1',                    2, 'ALA', 'HA', 4.23),
    ('     1     1 MET HA   H  4.23 0.02 1',        1, 'MET', 'HA', 4.23),
    ('5 2 ALA HA H 4.23 0.02 1 extra',              2, 'ALA', 'HA', 4.23),
    ('5 2 ALA HA H 4.23 0.02 1 9',                  2, 'ALA', 'HA', 4.23),
    ('5 2 ALA HA H 4.23 0.02 1 9 x',                2, 'ALA', 'HA', 4.23),
    ('5 2 ALA HA H 4.23 NaN Inf',                   2, 'ALA', 'HA', 4.23),
    ('5 2 ala ha h 4.23 0.02 1',                    2, 'ALA', 'ha', 4.23),
    ('5 2.5 ALA HA H 4.23 0.02 1',                  2.5, 'ALA', 'HA', 4.23),
    ('5.5 2 ALA HA H 4.23 0.02 1',                  2, 'ALA', 'HA', 4.23),
    ('5 2 ALA HA H 4.23-0.02 1',                    2, 'ALA', 'HA', 4.23),
    ('5 2 ALA HA H 4.23 0.02-1',                    2, 'ALA', 'HA', 4.23),
    ('5\t2\tALA\tHA\tH\t4.23\t0.02\t1',             2, 'ALA', 'HA', 4.23),
    ('5 2 1 2 3 4.23 0.02 1',                       2, '1', '2', 4.23),
    ('5 2 ALA HA H 1e1 0.02 1',                     2, 'ALA', 'HA', 10.0),
    ('5 2 ALA HA H 1d1 0.02 1',                     2, 'ALA', 'HA', 10.0),
    ('5 Inf ALA HA H 4.23 0.02 1',                  np.inf, 'ALA', 'HA', 4.23),
    ('5 2 ALA HA H 4.23 0.02 1\r',                  2, 'ALA', 'HA', 4.23),
]

REJECTED = [
    ' 5 2 ALA HA H 4.23 . 1',
    ' 5 2 ALA HA H 4.23 0.02 .',
    ' 5 2 ALA HA H 4.23 0.02',
    ' 5 2 ALA HA H 4.23 0.02 x',
    ' 5 2 ALA HA H . 0.02 1',
    'x 2 ALA HA H 4.23 0.02 1',
    '5 x ALA HA H 4.23 0.02 1',
    '5 2x ALA HA H 4.23 0.02 1',
    '5 2 ALA HA H 4.23x 0.02 1',
    '   ',
]

NOT_ASSIGNABLE = ['5 2 ALA HA H 4.23 0.02 1 9 8', '5 2 ALA HA H 4.23 0.02 1 9 8 ALA HB H 1.1 0.1 1']

# Token, the value textscan's %f reads, and what the %s after it reads; None when %f fails
TOKENS = [
    ('nan', np.nan, 'tail'),
    ('NAN', np.nan, 'tail'),
    ('-NaN', np.nan, 'tail'),
    ('inf', np.inf, 'tail'),
    ('INF', np.inf, 'tail'),
    ('-Inf', -np.inf, 'tail'),
    ('+inf', np.inf, 'tail'),
    ('NA', None, None),
    ('na', None, None),
    ('.', None, None),
    ('-', None, None),
    ('+', None, None),
    ('e5', None, None),
    ('1e', 1.0, 'e'),
    ('1e+', 1.0, 'e+'),
    ('1e5', 1e5, 'tail'),
    ('1E5', 1e5, 'tail'),
    ('1d5', 1e5, 'tail'),
    ('1D5', 1e5, 'tail'),
    ('1.5D+02', 150.0, 'tail'),
    ('.5', 0.5, 'tail'),
    ('5.', 5.0, 'tail'),
    ('+.5', 0.5, 'tail'),
    ('-5.', -5.0, 'tail'),
    ('0x10', 0.0, 'x10'),
    ('1_000', 1.0, '_000'),
    ('1,000', 1.0, ',000'),
    ('1.2.3', 1.2, '.3'),
    ('1..2', 1.0, '.2'),
    ('--1', None, None),
    ('+-1', None, None),
    ('1e5e5', 1e5, 'e5'),
    ('1e5.5', 1e5, '.5'),
    ('i', None, None),
    ('nanx', np.nan, 'x'),
    ('infx', np.inf, 'x'),
    ('1.0-2.0', 1.0, '-2.0'),
    ('1.0+2.0', 1.0, '+2.0'),
    ('1.0e-2-3', 0.01, '-3'),
    ('1-', 1.0, '-'),
    ('1+', 1.0, '+'),
    ('1f', 1.0, 'f'),
    ('1%', 1.0, '%'),
    ('#1', None, None),
    ('1/2', 1.0, '/2'),
    ('1.', 1.0, 'tail'),
    ('1.e3', 1000.0, 'tail'),
    ('.e3', None, None),
    ('00012', 12.0, 'tail'),
    ('1e400', np.inf, 'tail'),
]

# A line and the cells textscan fills, format '%s %s %s %s'
STRING_CASES = [
    ('a\tb c d',   [['a\tb'], ['c'], ['d'], []]),
    ('a\t b c d',  [['a\t'], ['b'], ['c'], ['d']]),
    ('\ta b c d',  [['a'], ['b'], ['c'], ['d']]),
    ('a b\t c d',  [['a'], ['b\t'], ['c'], ['d']]),
    ('a \tb c d',  [['a'], ['b'], ['c'], ['d']]),
    ('a b c\t',    [['a'], ['b'], ['c\t'], []]),
    ('a,b c d',    [['a,b'], ['c'], ['d'], []]),
    ('"a b" c d',  [['"a'], ['b"'], ['c'], ['d']]),
    ('a  b   c    d', [['a'], ['b'], ['c'], ['d']]),
]

# A line and the values textscan's 'ATOM %f' fills
LITERAL_CASES = [
    ('ATOM 1', [1.0]), ('atom 1', []), ('ATOM1', [1.0]), ('ATOM-1', [-1.0]), ('ATOM.5', [0.5]), ('ATOMx', []),
    ('\tATOM 1', [1.0]), ('ATOM\t1', [1.0]), (' ATOM 1', [1.0]), (' ATOM  1 ATOM 2', [1.0, 2.0]),
    ('ATOM 1 ATOM 2 ATOM', [1.0, 2.0]), ('AT 1', []), ('ATOM', []),
]

# Sums, counts and digests read_bmrb.m returned on the two shipped files
SHIPPED = [
    ('1D3Z.bmrb', 861, 32819, 36412.42500000001,
     '21fedf7ec1ad984344ab712bb72123bc8f0b5e61e05ff153310f7fc0cd36ba02',
     'd09dbf75593280744f5cac71d0951184da375831851aaa9cf2136df6316c13d9'),
    ('2N9K.bmrb', 697, 19790, 29346.495999999999,
     '126cb450191a9511e38da5155f61805a6555a94c81eb1317a08eb9b0b4593754',
     '4be4c9bb24e5725df82c54de4e8321bbbaef0ec62d56cf0cae892c11966f4572'),
]
# fmt: on


@pytest.mark.parametrize('row, residue, residue_type, atom_id, shift', ACCEPTED)
def test_a_row_textscan_fills_is_imported(bmrb_file, row, residue, residue_type, atom_id, shift):
    """The returned columns are what read_bmrb.m returned for the same row."""
    aa_num, aa_typ, pdb_id, chemsh = read_bmrb(bmrb_file(row + '\n'))
    assert aa_num == [residue]
    assert aa_typ == [residue_type]
    assert pdb_id == [atom_id]
    assert chemsh == [shift]


def test_a_whole_numbered_residue_is_an_int(bmrb_file):
    """The residue number keeps the type its consumers compare against."""
    aa_num, _, _, _ = read_bmrb(bmrb_file('1 2 ALA HA H 4.23 0.02 1\n'))
    assert type(aa_num[0]) is int


def test_a_nan_residue_is_imported(bmrb_file):
    """textscan reads NaN in the residue column, and read_bmrb.m keeps the row."""
    aa_num, _, _, _ = read_bmrb(bmrb_file('5 NaN ALA HA H 4.23 0.02 1\n'))
    assert np.isnan(aa_num[0])


@pytest.mark.parametrize('row', REJECTED)
def test_a_row_textscan_leaves_unfilled_is_dropped(bmrb_file, row):
    """With no other row in the file, read_bmrb.m raises its not-canonical message."""
    with pytest.raises(ValueError) as caught:
        read_bmrb(bmrb_file(row + '\n'))
    assert str(caught.value) == _NOT_CANONICAL


def test_the_rows_around_a_dropped_row_survive(bmrb_file):
    """The rejected row costs only itself."""
    text = '1 2 ALA HA H 4.23 0.02 1\n5 2 ALA HB H 4.23 . 1\n2 3 GLY HA H 3.5 0.02 1\n'
    aa_num, aa_typ, pdb_id, chemsh = read_bmrb(bmrb_file(text))
    assert (aa_num, aa_typ, pdb_id, chemsh) == ([2, 3], ['ALA', 'GLY'], ['HA', 'HA'], [4.23, 3.5])


@pytest.mark.parametrize('row', NOT_ASSIGNABLE)
def test_a_second_residue_value_is_refused(bmrb_file, row):
    """A row reaching the recycled second cell stops read_bmrb.m with an assignment error."""
    with pytest.raises(ValueError) as caught:
        read_bmrb(bmrb_file(row + '\n'))
    assert str(caught.value) == _NOT_ASSIGNABLE


def test_a_crlf_file_is_read(bmrb_file):
    """A CRLF line ending costs nothing."""
    aa_num, _, pdb_id, chemsh = read_bmrb(bmrb_file('5 2 ALA HA H 4.23 0.02 1\r\n'))
    assert (aa_num, pdb_id, chemsh) == ([2], ['HA'], [4.23])


def test_blank_lines_are_skipped(bmrb_file):
    """A line of spaces and an empty line hold no row."""
    aa_num, _, _, chemsh = read_bmrb(bmrb_file('   \n5 2 ALA HA H 4.23 0.02 1\n\n'))
    assert (aa_num, chemsh) == ([2], [4.23])


@pytest.mark.parametrize('token, value, rest', TOKENS)
def test_the_number_grammar_is_textscans(token, value, rest):
    """The longest prefix read as a number, and what is left for the next field."""
    numbers, strings = textscan_line(token + ' tail', '', 'fs')
    if value is None:
        assert numbers == []
        assert strings == []
    else:
        np.testing.assert_array_equal(numbers, [value])
        assert strings[0] == rest


@pytest.mark.parametrize('line, cells', STRING_CASES)
def test_a_string_field_ends_at_the_delimiter(line, cells):
    """A tab skipped before a field stays when it falls inside one."""
    assert textscan_line(line, '', 'ssss') == cells


@pytest.mark.parametrize('line, values', LITERAL_CASES)
def test_the_literal_needs_no_delimiter_after_it(line, values):
    """The literal is case-sensitive, and the format is recycled through it."""
    assert textscan_line(line, 'ATOM', 'f')[0] == values


def test_the_format_is_recycled_cell_by_cell():
    """A partial second cycle lengthens only the cells it reached."""
    cells = textscan_line('5 2 ALA HA H 4.23 0.02 1 9 8 ALA', '', 'ffsssfff')
    assert [len(cell) for cell in cells] == [2, 2, 2, 1, 1, 1, 1, 1]
    cells = textscan_line('ATOM 1 N MET A 1 2 3 4 5 6 ATOM 7', 'ATOM', 'fsssffffff')
    assert [len(cell) for cell in cells] == [2, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    cells = textscan_line('ATOM 1 N MET A 1 2 3 4 5 6 ATOM', 'ATOM', 'fsssffffff')
    assert [len(cell) for cell in cells] == [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]


@pytest.mark.parametrize('name, count, residue_sum, shift_sum, type_digest, atom_digest', SHIPPED)
def test_a_shipped_file_reads_as_matlab_reads_it(name, count, residue_sum, shift_sum, type_digest, atom_digest):
    """A well-formed file is untouched by everything above."""
    aa_num, aa_typ, pdb_id, chemsh = read_bmrb(demodata_path('bmrb', name))
    assert len(aa_num) == count
    assert sum(aa_num) == residue_sum
    assert all(type(value) is int for value in aa_num)
    np.testing.assert_allclose(sum(chemsh), shift_sum, rtol=1e-12, atol=0)
    assert hashlib.sha256(','.join(aa_typ).encode()).hexdigest() == type_digest
    assert hashlib.sha256(','.join(pdb_id).encode()).hexdigest() == atom_digest


# A second set of rows, from a separate reading of read_bmrb.m under MATLAB R2025b
# fmt: off
SECOND_READING = [
    ('5 2 ALA HA H .5 -.5 +.5',                 2, 'ALA', 'HA', 0.5),
    ('1e1 2e0 ALA HA H 4.23 0.02 1',            2, 'ALA', 'HA', 4.23),
    ('5 2 ALA HA H 1e400 0.02 1',               2, 'ALA', 'HA', np.inf),
    ('5 -3 ALA HA H 4.23 0.02 1',               -3, 'ALA', 'HA', 4.23),
    ('5 2 ALA HA H 4.23 0.02 1 i',              2, 'ALA', 'HA', 4.23),
    ('5 2 ALA HA H 4.23 0.02 1.5.5',            2, 'ALA', 'HA', 4.23),
    ('5 2 AL-A H-A H+ 4.23 0.02 1',             2, 'AL-A', 'H-A', 4.23),
    ('5 2 ALA HA H 4.2.3 1',                    2, 'ALA', 'HA', 4.2),
    ('5 2 ALA HA H 4.2-3-1',                    2, 'ALA', 'HA', 4.2),
    ('0005 007 ALA HA H 0004.2300 0.02 1',      7, 'ALA', 'HA', 4.23),
]
# fmt: on


@pytest.mark.parametrize('row, residue, residue_type, atom_id, shift', SECOND_READING)
def test_a_second_reading_of_rows_textscan_fills(bmrb_file, row, residue, residue_type, atom_id, shift):
    """Rows the first table does not hold, compared column by column with the .m's answer."""
    assert read_bmrb(bmrb_file(row + '\n')) == ([residue], [residue_type], [atom_id], [shift])


@pytest.mark.parametrize(
    'row', ['5 2 ALA HA H 1.5e 0.02 1', '5 2 ALA', '5 2 ALA HA H 4.23 i 0.02 1', '5 2 ALA HA H 4.2.3']
)
def test_a_second_reading_of_rows_textscan_leaves_unfilled(bmrb_file, row):
    """A column the line ran out of before filling leaves no row, and no row is the .m's error."""
    with pytest.raises(ValueError) as caught:
        read_bmrb(bmrb_file(row + '\n'))
    assert str(caught.value) == _NOT_CANONICAL


@pytest.mark.parametrize(
    'row',
    ['5 2 ALA HA H 4.23 0.02 1 9 8 7', '5 2 ALA HA H 4.23 0.02 1 NaN NaN', '5 2 ALA HA H 4.23 0.02 1 9 8e'],
)
def test_a_second_reading_of_rows_reaching_the_residue_cell(bmrb_file, row):
    """Two numbers after the eighth column reach the second cell, whatever they are."""
    with pytest.raises(ValueError) as caught:
        read_bmrb(bmrb_file(row + '\n'))
    assert str(caught.value) == _NOT_ASSIGNABLE
