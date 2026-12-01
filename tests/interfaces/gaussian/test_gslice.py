"""Tests for interfaces/gaussian/gslice.py: the deck it writes, and the atomic numbers it refuses.

The .m indexes its periodic table with the atomic number, which a Standard
orientation table can hold as 0 for a ghost, -1 for a dummy or -2 for a
translation vector. MATLAB R2025b refuses each of those subscripts, measured on
a cell array of symbols: "Array indices must be positive integers or logical
values.", and for a number past the table "Index exceeds the number of array
elements. Index must not exceed <n>.". A negative Python index wraps instead, so
gslice tests the value and refuses it rather than write a wrapped symbol.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from spintropy import gslice

# The repository scratch tier; pytest's tmp_path resolves under /tmp, which is forbidden here
_SCRATCH_ROOT = Path(__file__).resolve().parents[3] / 'tmp'

# The ruler that closes a Standard orientation table, compared exactly by gslice
_RULER = '-' * 69


@pytest.fixture
def work_dir():
    """A fresh directory under tmp/ for one test's files."""
    _SCRATCH_ROOT.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='gslice-', dir=_SCRATCH_ROOT))
    yield scratch
    shutil.rmtree(scratch, ignore_errors=True)


def write_inputs(work_dir, rows):
    """A log with one Standard orientation table holding the rows given, and a header file."""
    lines = [
        ' Standard orientation:',
        ' ' + _RULER,
        ' Center     Atomic      Atomic             Coordinates (Angstroms)',
        ' Number     Number       Type             X           Y           Z',
        ' ' + _RULER,
        *rows,
        ' ' + _RULER,
        ' -- Stationary point found.',
    ]
    log_file = work_dir / 'scan.log'
    log_file.write_text('\n'.join(lines) + '\n')
    header_file = work_dir / 'header.txt'
    header_file.write_text('%chk=probe\n# hf/sto-3g\n\ntitle\n\n0 1\n')
    return str(log_file), str(header_file)


def test_a_good_table_writes_the_deck(work_dir):
    """Every symbol is looked up 1-based, and the coordinates carry eight decimals."""
    log_file, header_file = write_inputs(
        work_dir,
        ['  1  1  0  1.000000  2.000000  3.000000', '  2  6  0  -1.500000  0.000000  0.250000', '  3  111  0  0  0  0'],
    )
    outputs = gslice(log_file, header_file, str(work_dir / 'decks'))
    assert outputs == [str(work_dir / 'decks' / 'g16_input_1.gjf')]
    deck = Path(outputs[0]).read_text().split('\n')
    assert deck[:6] == ['%chk=probe', '# hf/sto-3g', '', 'title', '', '0 1']
    assert deck[6:] == [
        'H       1.00000000  2.00000000  3.00000000',
        'C       -1.50000000   0.00000000   0.25000000',
        'Rg       0.00000000  0.00000000  0.00000000',
        '',
        '',
    ]


@pytest.mark.parametrize('atomic_number', [0, -1, -2])
def test_a_nonpositive_atomic_number_is_refused(work_dir, atomic_number):
    """Z=0, -1 and -2 raise MATLAB's bad-subscript message, and write no wrapped symbol."""
    log_file, header_file = write_inputs(
        work_dir, ['  1  1  0  1.0  2.0  3.0', f'  2  {atomic_number}  0  1.000000  2.000000  3.000000']
    )
    with pytest.raises(ValueError) as caught:
        gslice(log_file, header_file, str(work_dir / 'decks'))
    assert str(caught.value) == 'Array indices must be positive integers or logical values.'
    assert not any(line.split()[:1] in (['Rg'], ['Ds'], ['Mt']) for line in deck_lines(work_dir))


def deck_lines(work_dir):
    """The lines of the partial deck the refused run left behind."""
    return (work_dir / 'decks' / 'g16_input_1.gjf').read_text().split('\n')


def test_a_fractional_atomic_number_is_refused(work_dir):
    """MATLAB refuses the subscript 1.5, where int() would have read it as hydrogen."""
    log_file, header_file = write_inputs(work_dir, ['  1  1.5  0  1.0  2.0  3.0'])
    with pytest.raises(ValueError) as caught:
        gslice(log_file, header_file, str(work_dir / 'decks'))
    assert str(caught.value) == 'Array indices must be positive integers or logical values.'


def test_an_atomic_number_past_the_table_is_refused(work_dir):
    """The table ends at 111, and MATLAB names that bound in its message."""
    log_file, header_file = write_inputs(work_dir, ['  1  112  0  1.0  2.0  3.0'])
    with pytest.raises(ValueError) as caught:
        gslice(log_file, header_file, str(work_dir / 'decks'))
    assert str(caught.value) == 'Index exceeds the number of array elements. Index must not exceed 111.'


@pytest.mark.parametrize(
    ('row', 'expected'),
    [
        ('  1  6  0  0.5  -0.5  0.0', 'C       0.50000000  -0.50000000   0.00000000'),
        ('  1  6  0  10.5  -0.5  100.25', 'C       10.50000000   -0.50000000  100.25000000'),
        ('  1  6  0  0.5  0.5  0.5', 'C       0.50000000  0.50000000  0.50000000'),
        ('  1  6  0  0.5  -0.5  -0.0', 'C       0.50000000  -0.50000000   0.00000000'),
    ],
)
def test_coordinates_are_padded_to_a_common_width_as_num2str_pads_them(work_dir, row, expected):
    """num2str(x,'%1.8f  ') right-justifies every cell to the widest and strips the ends (R2025b, measured)."""
    log_file, header_file = write_inputs(work_dir, [row])
    outputs = gslice(log_file, header_file, str(work_dir / 'decks'))
    assert Path(outputs[0]).read_text().split('\n')[6] == expected


def test_the_footer_message_counts_the_headers_as_the_m_does(work_dir, capsys):
    """The .m prints length(std_geom_start) in the footer message, whatever the footer count."""

    # Two stationary points, the second table cut off before its closing ruler
    first_table = [' Standard orientation:', ' ' + _RULER, ' c', ' n', ' ' + _RULER, '  1  6  0  1.0  2.0  3.0']
    lines = [
        *first_table,
        ' ' + _RULER,
        ' -- Stationary point found.',
        *first_table,
        ' -- Stationary point found.',
    ]
    log_file = work_dir / 'cut.log'
    log_file.write_text('\n'.join(lines) + '\n')
    header_file = work_dir / 'header.txt'
    header_file.write_text('%chk=probe\n')

    # Both sides go on to fail on the missing footer; the message comes first
    with pytest.raises(Exception):
        gslice(str(log_file), str(header_file), str(work_dir / 'decks'))
    printed = capsys.readouterr().out
    assert 'slice: 2 standard orientation headers located.' in printed
    assert 'slice: 2 standard orientation footers located.' in printed


@pytest.mark.parametrize(
    ('row', 'expected'),
    [
        ('  1  6  0  -1e-10  0.5  1', 'C       -0.00000000   0.50000000   1.00000000'),
        ('  1  6  0  -0.0  -0.0  -0.0', 'C       0.00000000  0.00000000  0.00000000'),
        ('  1  6  0  -123.456  7.5  -0.25', 'C       -123.45600000     7.50000000    -0.25000000'),
    ],
)
def test_the_coordinate_line_is_what_num2str_printed_on_matlab(work_dir, row, expected):
    """Each expected line is num2str(x,'%1.8f  ') of that row, printed by R2025b."""
    log_file, header_file = write_inputs(work_dir, [row])
    outputs = gslice(log_file, header_file, str(work_dir / 'decks'))
    assert Path(outputs[0]).read_text().split('\n')[6] == expected
