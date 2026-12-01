"""Column-layout and unit-conversion tests for kernel/summaries/summary_mode_coup.py.

The function prints a fixed-width table through `report`, so the two things
that can silently go wrong are the COLUMN GEOMETRY and the 2*pi DIVISION.
Both are asserted here against strings measured from MATLAB R2025b rather
than reasoned from the format specifiers.

Output routing: `report` does not print to stdout unconditionally. It writes
to whatever sits in `spin_system['sys']['output']` -- 'hush' silences it, 1
and 2 are stdout and stderr, and any object carrying a `.write` method is
written to directly. These tests therefore hand it an `io.StringIO` and read
the table back out of that, which captures the bytes exactly and does not
depend on pytest's stdout capture being active.

Every emitted line carries `report`'s own call-stack prefix: a '[', a
call-stack string padded or truncated to exactly 50 characters, and ' ]  '.
That is a fixed 55 characters, which `_lines` strips after checking that the
bracket and the separator are where they should be.

The MATLAB reference strings below were produced by a pure sprintf/pad probe
in MATLAB, which never reaches create() and so never starts a pool.
"""

from __future__ import annotations

import copy
import io

import numpy as np
import pytest

from spintropy.kernel.summaries.summary_mode_coup import (
    _cell_empty,
    _coupling_row,
    _find_nonempty,
    summary_mode_coup,
)


# report() writes '[' + a 50-character call stack + ' ]  ' before every payload
REPORT_PREFIX = 55

# The four literal frame lines of summary_mode_coup.m, three above the table and the ruler below it, all 52
# characters, measured in R2025b
RULER = '===================================================='
CAPTIONS = 'Prt A   Prt B   Coupling type       Amplitude, Hz   '
DIVIDER = '----------------------------------------------------'

# One exchange row for a {1,2} entry holding 2*pi*1e6 rad/s, measured as
#   [pad(num2str(1),8) pad(num2str(2),8) pad('exchange',20) num2str(1e6,'%+10.4e')]
MATLAB_EXCHANGE_ROW = '1       2       exchange            +1.0000e+06'

# The same row with the 18-character radiation pressure label in its 20-wide
# column and a negative amplitude, measured the same way
MATLAB_RADIATION_ROW = '1       2       radiation pressure  -2.5000e-03'

# The amplitude column begins after the width-8, width-8 and width-20 columns
AMPLITUDE_COLUMN = 8 + 8 + 20

# MATLAB: [rows,cols]=find(~cellfun(@isempty,C)) on a 3x3 cell carrying entries
# at {1,2} {1,3} {2,1} {3,3} gives rows=[2 1 1 3], cols=[1 2 3 3]. Zero-based,
# as _find_nonempty returns them.
MATLAB_FIND_ORDER = [(1, 0), (0, 1), (0, 2), (2, 2)]

CHANNELS = ('exchange', 'kerr', 'longitudinal', 'dispersive')


def _spin_system(types, **couplings):
    """A minimal spin system carrying the four mode coupling cell arrays."""

    nspins = len(types)
    modes = {name: [[None] * nspins for _ in range(nspins)] for name in CHANNELS}
    for name, entries in couplings.items():
        for (row, col), value in entries.items():
            modes[name][row][col] = value

    sink = io.StringIO()
    spin_system = {
        'sys': {'output': sink},
        'comp': {'types': list(types)},
        'inter': {'modes': modes},
    }
    return spin_system, sink


def _lines(sink):
    """The report payloads, with report's fixed-width call-stack prefix stripped."""

    payloads = []
    for line in sink.getvalue().splitlines():
        assert line[0] == '[', 'report no longer opens its prefix with a bracket'
        assert line[REPORT_PREFIX - 4 : REPORT_PREFIX] == ' ]  ', 'report prefix width changed'
        payloads.append(line[REPORT_PREFIX:])

    return payloads


def test_empty_table_prints_only_its_frame():
    """No declared coupling means the header, the three rulers and nothing between them."""

    spin_system, sink = _spin_system(['C', 'S'])
    summary_mode_coup(spin_system, 'summary of bosonic mode couplings (Hz)')

    assert _lines(sink) == [
        'summary of bosonic mode couplings (Hz)',
        RULER,
        CAPTIONS,
        DIVIDER,
        RULER,
    ]


def test_frame_lines_are_all_fifty_two_characters():
    """The three literals of the .m are 52 characters each, trailing spaces included."""

    assert len(RULER) == 52
    assert len(CAPTIONS) == 52
    assert len(DIVIDER) == 52

    # The caption line is the column ruler: 8 + 8 + 20 + 16
    assert CAPTIONS[0:8] == 'Prt A   '
    assert CAPTIONS[8:16] == 'Prt B   '
    assert CAPTIONS[16:36] == 'Coupling type       '
    assert CAPTIONS[36:52] == 'Amplitude, Hz   '


def test_exchange_row_is_byte_identical_to_matlab():
    """The whole point of the column arithmetic, against a measured R2025b string."""

    spin_system, sink = _spin_system(['C', 'C'], exchange={(0, 1): 2 * np.pi * 1.0e6})
    summary_mode_coup(spin_system, 'header')

    assert _lines(sink)[4] == MATLAB_EXCHANGE_ROW
    assert len(_lines(sink)[4]) == 47


def test_radiation_pressure_row_is_byte_identical_to_matlab():
    """The longest of the five labels still leaves two spaces before the amplitude."""

    spin_system, sink = _spin_system(['C', 'V'], longitudinal={(0, 1): 2 * np.pi * -2.5e-3})
    summary_mode_coup(spin_system, 'header')

    assert _lines(sink)[4] == MATLAB_RADIATION_ROW
    assert len(_lines(sink)[4]) == 47


@pytest.mark.parametrize('hz', [1.0e6, -2.5e-3, 7.25e9, 0.0, 1.0e123])
def test_amplitude_column_divides_the_stored_value_by_two_pi(hz):
    """Couplings are stored in rad/s and the table caption says Hz."""

    spin_system, sink = _spin_system(['C', 'C'], exchange={(0, 1): 2 * np.pi * hz})
    summary_mode_coup(spin_system, 'header')

    assert _lines(sink)[4][AMPLITUDE_COLUMN:] == f'{hz:+10.4e}'


def test_undivided_amplitude_would_be_a_different_string():
    """Code that forgot the 2*pi would print 6.2832e+06 where MATLAB prints 1.0000e+06."""

    spin_system, sink = _spin_system(['C', 'C'], exchange={(0, 1): 2 * np.pi * 1.0e6})
    summary_mode_coup(spin_system, 'header')

    printed = _lines(sink)[4][AMPLITUDE_COLUMN:]
    assert printed == '+1.0000e+06'
    assert printed != f'{2 * np.pi * 1.0e6:+10.4e}'


def test_two_digit_indices_do_not_shift_the_columns():
    """The index columns are padded to 8, so a 10th particle keeps the layout."""

    types = ['C'] * 12
    spin_system, sink = _spin_system(types, exchange={(9, 11): 2 * np.pi * 1.0})
    summary_mode_coup(spin_system, 'header')

    row = _lines(sink)[4]
    assert row == '10      12      exchange            +1.0000e+00'
    assert row[0:8] == '10      '
    assert row[8:16] == '12      '
    assert row[16:36] == 'exchange            '
    assert row[AMPLITUDE_COLUMN:] == '+1.0000e+00'


@pytest.mark.parametrize('partners', [('C', 'C'), ('C', 'V'), ('V', 'T'), ('T', 'T')])
def test_longitudinal_is_relabelled_between_two_bosonic_partners(partners):
    """summary_mode_coup.m calls it radiation pressure when both partners are modes."""

    spin_system, sink = _spin_system(partners, longitudinal={(0, 1): 2 * np.pi * 1.0})
    summary_mode_coup(spin_system, 'header')

    row = _lines(sink)[4]
    assert row[16:36] == 'radiation pressure  '
    assert row[AMPLITUDE_COLUMN:] == '+1.0000e+00'


@pytest.mark.parametrize('partners', [('C', 'S'), ('S', 'C'), ('S', 'S')])
def test_longitudinal_keeps_its_name_when_a_spin_is_involved(partners):
    """One ordinary spin in the pair and the label stays longitudinal."""

    spin_system, sink = _spin_system(partners, longitudinal={(0, 1): 2 * np.pi * 1.0})
    summary_mode_coup(spin_system, 'header')

    row = _lines(sink)[4]
    assert row[16:36] == 'longitudinal        '
    assert row[AMPLITUDE_COLUMN:] == '+1.0000e+00'


def test_the_relabel_is_display_only():
    """Nothing is written back into the spin system by the printer."""

    spin_system, _ = _spin_system(['C', 'V'], longitudinal={(0, 1): 2 * np.pi * 1.0})
    before = spin_system['inter']['modes']['longitudinal'][0][1]
    summary_mode_coup(spin_system, 'header')

    assert spin_system['inter']['modes']['longitudinal'][0][1] == before
    assert 'radiation' not in spin_system['inter']['modes']


def test_channels_print_in_the_block_order_of_the_m():
    """exchange, then cross-Kerr, then longitudinal, then dispersive."""

    spin_system, sink = _spin_system(
        ['C', 'V'],
        exchange={(0, 1): 2 * np.pi * 1.0},
        kerr={(0, 1): 2 * np.pi * 2.0},
        longitudinal={(0, 1): 2 * np.pi * 3.0},
        dispersive={(0, 1): 2 * np.pi * 4.0},
    )
    summary_mode_coup(spin_system, 'header')

    body = _lines(sink)[4:8]
    assert [row[16:36].rstrip() for row in body] == [
        'exchange',
        'cross-Kerr',
        'radiation pressure',
        'dispersive',
    ]
    assert [row[AMPLITUDE_COLUMN:] for row in body] == [
        '+1.0000e+00',
        '+2.0000e+00',
        '+3.0000e+00',
        '+4.0000e+00',
    ]
    assert _lines(sink)[8] == RULER


@pytest.mark.parametrize(
    'types, channel, hz, expected',
    [
        # jaynes_cummings_a.m: sys.isotopes={'E','C5'}, exchange{1,2}=2.828e6
        (['S', 'C'], 'exchange', 2.828e6, '1       2       exchange            +2.8280e+06'),
        # cavity_fock_grape_b.m: sys.isotopes={'C4','E'}, dispersive{1,2}=656.2e3
        (['C', 'S'], 'dispersive', 656.2e3, '1       2       dispersive          +6.5620e+05'),
        # spin_phonon_dephasing.m: sys.isotopes={'E','V7'}, longitudinal{1,2}=4e6*sqrt(2)
        (['S', 'V'], 'longitudinal', 4.0e6 * np.sqrt(2), '1       2       longitudinal        +5.6569e+06'),
        # optomech_sideband.m: sys.isotopes={'C5','V11'}, longitudinal{1,2}=-sqrt(2)/(2*pi)
        (['C', 'V'], 'longitudinal', -np.sqrt(2) / (2 * np.pi), '1       2       radiation pressure  -2.2508e-01'),
    ],
    ids=['jaynes_cummings_a', 'cavity_fock_grape_b', 'spin_phonon_dephasing', 'optomech_sideband'],
)
def test_corpus_shaped_rows_are_byte_identical_to_matlab(types, channel, hz, expected):
    """Four decks the example corpus prints, measured in MATLAB R2025b."""

    spin_system, sink = _spin_system(types, **{channel: {(0, 1): 2 * np.pi * hz}})
    summary_mode_coup(spin_system, 'header')

    assert _lines(sink)[4] == expected


def test_find_nonempty_walks_column_major_like_matlab_find():
    """numpy's nonzero is row-major; MATLAB's find is not, and the order is printed."""

    cells = [[None] * 3 for _ in range(3)]
    cells[0][1] = 1.0
    cells[0][2] = 2.0
    cells[1][0] = 3.0
    cells[2][2] = 4.0

    rows, cols = _find_nonempty(cells)
    assert list(zip(rows, cols)) == MATLAB_FIND_ORDER

    row_major = [(0, 1), (0, 2), (1, 0), (2, 2)]
    assert list(zip(rows, cols)) != row_major, 'a row-major walk prints the table in the wrong order'


def test_printed_rows_follow_the_column_major_walk():
    """The same order, observed through the two index columns of the table."""

    spin_system, sink = _spin_system(
        ['C', 'C', 'C'],
        exchange={(0, 1): 2 * np.pi * 1.0, (0, 2): 2 * np.pi * 2.0, (1, 0): 2 * np.pi * 3.0, (2, 2): 2 * np.pi * 4.0},
    )
    summary_mode_coup(spin_system, 'header')

    body = _lines(sink)[4:8]
    printed = [(int(row[0:8]), int(row[8:16])) for row in body]
    assert printed == [(row + 1, col + 1) for row, col in MATLAB_FIND_ORDER]


def test_a_stored_zero_is_a_value_not_an_absence():
    """MATLAB isempty(0) is false, so an exact zero gets a row of its own."""

    spin_system, sink = _spin_system(['C', 'C'], exchange={(0, 1): 0.0})
    summary_mode_coup(spin_system, 'header')

    body = _lines(sink)[4:-1]
    assert len(body) == 1
    assert body[0] == '1       2       exchange            +0.0000e+00'


@pytest.mark.parametrize('empty', [None, [], (), np.array([]), np.zeros((0, 0))])
def test_cell_empty_accepts_every_spelling_of_matlab_empty(empty):
    """create stores None; a mechanically transcribed deck can leave a zero-size array."""

    assert _cell_empty(empty)


@pytest.mark.parametrize('value', [0.0, -1.0, 1.0e6, np.float64(2.5), 1.0 + 2.0j])
def test_cell_empty_rejects_every_value(value):
    """A number is never empty, whatever its magnitude or type."""

    assert not _cell_empty(value)


def test_empty_slots_produce_no_rows_at_all():
    """A cell array of None is what create preallocates and it must print nothing."""

    spin_system, sink = _spin_system(['C', 'C'])
    spin_system['inter']['modes']['kerr'][0][1] = np.array([])
    summary_mode_coup(spin_system, 'header')

    assert len(_lines(sink)) == 5


def test_complex_amplitude_prints_its_real_part():
    """A documented DIVERGENCE, not a match: MATLAB num2str prints both parts.

    Measured in R2025b on z = 1e6 + 5e6i: `num2str(z,'%+10.4e')` is
    '+1.0000e+06+5.0000e+06i', 23 characters. It is `sprintf`/`fprintf` that
    drop the imaginary part, and `num2str` is not `sprintf`. Python's
    `format(z, '+10.4e')` raises instead, so summary_mode_coup takes the real part.
    Unreachable through create(), whose grumble requires real finite scalars.
    """

    spin_system, sink = _spin_system(['C', 'C'], exchange={(0, 1): 2 * np.pi * (1.0e6 + 5.0e6j)})
    summary_mode_coup(spin_system, 'header')

    assert _lines(sink)[4][AMPLITUDE_COLUMN:] == '+1.0000e+06'

    # What MATLAB would have emitted, and why the row would not have been 47 wide
    assert len('+1.0000e+06+5.0000e+06i') == 23


def test_coupling_row_does_not_truncate_an_oversized_label():
    """MATLAB pad() never truncates, and neither does str.ljust."""

    row = _coupling_row(0, 1, 'a' * 25, 2 * np.pi)
    assert row == '1       2       ' + 'a' * 25 + '+1.0000e+00'


def test_hush_silences_the_whole_table():
    """The function writes only through report, so sys.output = 'hush' is total."""

    spin_system, sink = _spin_system(['C', 'C'], exchange={(0, 1): 2 * np.pi * 1.0e6})
    spin_system['sys']['output'] = 'hush'
    summary_mode_coup(spin_system, 'header')

    assert sink.getvalue() == ''


def test_grumble_rejects_a_non_dict_spin_system():
    """MATLAB isstruct, whose Python counterpart is the spin system dict."""

    with pytest.raises(ValueError) as caught:
        summary_mode_coup([], 'header')

    assert str(caught.value) == 'spin_system must be a structure.'


@pytest.mark.parametrize('header', [42, None, ['header'], np.array([1.0])])
def test_grumble_rejects_a_non_string_header(header):
    """MATLAB ischar, which a numeric array and a cell array both fail."""

    spin_system, _ = _spin_system(['C', 'C'])
    with pytest.raises(ValueError) as caught:
        summary_mode_coup(spin_system, header)

    assert str(caught.value) == 'header must be a character string.'


def test_the_header_is_printed_verbatim_as_the_first_line():
    """create calls it with 'summary of bosonic mode couplings (Hz)'."""

    spin_system, sink = _spin_system(['C', 'C'])
    summary_mode_coup(spin_system, 'summary of bosonic mode couplings (Hz)')

    assert _lines(sink)[0] == 'summary of bosonic mode couplings (Hz)'


def test_the_printer_mutates_nothing():
    """The .m has no output arguments and assigns into no field of the spin system."""

    spin_system, _ = _spin_system(
        ['C', 'V'],
        exchange={(0, 1): 2 * np.pi * 1.0},
        kerr={(0, 1): 2 * np.pi * 2.0},
        longitudinal={(0, 1): 2 * np.pi * 3.0},
        dispersive={(0, 1): 2 * np.pi * 4.0},
    )
    before = copy.deepcopy(spin_system['inter'])
    types_before = list(spin_system['comp']['types'])

    summary_mode_coup(spin_system, 'header')

    assert spin_system['inter'] == before
    assert spin_system['comp']['types'] == types_before
    assert set(spin_system) == {'sys', 'comp', 'inter'}
