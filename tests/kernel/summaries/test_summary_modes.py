"""Byte-exact table tests for kernel/summaries/summary_modes.py.

The golden strings below were MEASURED rather than reasoned. MATLAB R2025b was
handed a struct carrying exactly the fields summary_modes.m reads -- comp.nspins,
comp.isotopes, comp.types, comp.mults and the four inter.modes rate vectors --
and upstream's own summary_modes.m wrote its table to a file. Everything
asserted here is what that run printed, trailing blanks included.

Three properties of the .m that a reader will mistake for defects, and which
these tests therefore pin deliberately:

  * all four numeric columns are DIVIDED by 2*pi under headers that read Hz,
    so a mode whose damping was declared as a lifetime tau prints 1/(2*pi*tau)
    rather than the 1/tau that create.m stored;

  * inter.modes.carriers is never printed, although create.m absorbs it and
    hamiltonian.m consumes it -- the Freq column is the stored (rotating-frame)
    frequency whether or not a carrier was declared; and

  * a negative zero prints as +0.0000e+00, as MATLAB's num2str prints it. A
    bare Python format specifier prints -0.0000e+00, so summary_modes clears
    the sign by hand.

Output is captured by giving spin_system['sys']['output'] a StringIO. report()
writes to stdout only for the integer file IDs 1 and 2; any object with a
write() method is written to directly, which is both closer to what the .m does
with a MATLAB fid and immune to anything else the session prints.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

import spintropy
from spintropy.kernel.summaries.summary_modes import summary_modes

# report() prefixes every line with '[' + a 50-character call stack + ' ]  '
_PREFIX_WIDTH = 55

# Column geometry of one data row: 5 + 6 + 10 + 8, then four fields of 14
_NUMERIC_START = 29
_COLUMN_WIDTH = 14
_ROW_WIDTH = 85
_NUMERIC_COLUMNS = ('frqs', 'anharms', 'damp', 'dephase')

# Captured from MATLAB R2025b. The three data rows hold, in order, a cavity
# whose damping was declared as a 10 ns lifetime (1e8 rad/s, so 1.5915e+07 Hz),
# a phonon at a negative rotating-frame frequency, and a transmon carrying the
# negative anharmonicity that create.m accepts without a warning.
# fmt: off
ORACLE_TABLE = [
    'bosonic mode summary',
    '==========================================================================================',
    '#    Mode  Type      Levels  Freq, Hz      Anharm, Hz    Damping, Hz   Dephasing, Hz     ',
    '------------------------------------------------------------------------------------------',
    '2    C5    cavity    5       +6.0200e+09   +0.0000e+00   +1.5915e+07   +2.0000e+05   ',
    '3    V3    phonon    3       -1.5000e+06   +0.0000e+00   +0.0000e+00   +0.0000e+00   ',
    '4    T7    transmon  7       +1.0000e+08   -3.0000e+08   +0.0000e+00   +0.0000e+00   ',
    '==========================================================================================',
]

# Four more single-cavity rows from the same MATLAB run
ORACLE_NEGATIVE_ZERO_ROW = '1    C1    cavity    10      +0.0000e+00   +0.0000e+00   +0.0000e+00   +0.0000e+00   '
ORACLE_WIDE_ISOTOPE_ROW  = '1    C1234567890cavity    10      +0.0000e+00   +0.0000e+00   +0.0000e+00   +0.0000e+00   '
ORACLE_DOUBLE_MULT_ROW   = '1    C1    cavity    5       +1.2345e+06   +0.0000e+00   +0.0000e+00   +0.0000e+00   '
ORACLE_SIGNED_ROW        = '1    C1    cavity    10      -1.5000e+06   -3.0000e+08   +0.0000e+00   +0.0000e+00   '
# fmt: on


def oracle_system() -> dict:
    """The four-particle system the MATLAB oracle was run on, rebuilt in Python."""

    return {
        'sys': {'output': 1},
        'comp': {
            'nspins': 4,
            'isotopes': ['E', 'C5', 'V3', 'T7'],
            'types': ['S', 'C', 'V', 'T'],
            'mults': np.array([2, 5, 3, 7]),
        },
        'inter': {
            'modes': {
                'frqs': np.array([0.0, 2 * np.pi * 6.02e9, 2 * np.pi * (-1.5e6), 2 * np.pi * 100e6]),
                'carriers': np.array([0.0, 2 * np.pi * 7.00e9, 0.0, 0.0]),
                'anharms': np.array([0.0, 0.0, 0.0, 2 * np.pi * (-300e6)]),
                'damp': np.array([0.0, 1e8, 0.0, 0.0]),
                'dephase': np.array([0.0, 2 * np.pi * 2.0e5, 0.0, 0.0]),
            }
        },
    }


def one_mode_system(**rates: float) -> dict:
    """A single cavity whose four rate fields default to zero."""

    modes = {name: np.zeros(1) for name in _NUMERIC_COLUMNS}
    modes['carriers'] = np.zeros(1)
    for name, value in rates.items():
        modes[name] = np.array([value])
    return {
        'sys': {'output': 1},
        'comp': {'nspins': 1, 'isotopes': ['C1'], 'types': ['C'], 'mults': np.array([10])},
        'inter': {'modes': modes},
    }


def capture(spin_system: dict, header: str = 'bosonic mode summary') -> list[str]:
    """Run summary_modes and return its lines with report's call-stack prefix removed."""

    buffer = io.StringIO()
    spin_system['sys']['output'] = buffer
    summary_modes(spin_system, header)

    text = buffer.getvalue()
    assert text.endswith('\n')

    lines = []
    for line in text[:-1].split('\n'):
        assert line[0] == '['
        assert line[51:_PREFIX_WIDTH] == ' ]  '
        lines.append(line[_PREFIX_WIDTH:])
    return lines


def numeric_field(row: str, name: str) -> str:
    """One of the four 14-character numeric columns of a data row."""

    start = _NUMERIC_START + _COLUMN_WIDTH * _NUMERIC_COLUMNS.index(name)
    return row[start : start + _COLUMN_WIDTH]


def test_whole_table_matches_the_matlab_oracle():
    """Every line, character for character, against MATLAB R2025b's own output."""

    assert capture(oracle_system()) == ORACLE_TABLE


def test_data_rows_are_eighty_five_characters_wide():
    """5 + 6 + 10 + 8 + 4 x 14; the trailing blanks of the last column are real."""

    for row in capture(oracle_system())[4:7]:
        assert len(row) == _ROW_WIDTH


def test_header_is_printed_first_and_verbatim():
    """The header is passed through untouched, as report(spin_system,header) does."""

    lines = capture(oracle_system(), 'summary of the cavity QED deck')
    assert lines[0] == 'summary of the cavity QED deck'


@pytest.mark.parametrize('name', _NUMERIC_COLUMNS)
def test_each_numeric_column_is_divided_by_two_pi(name):
    """Every column is stored in rad/s and printed in Hz under a header saying Hz."""

    hz = 1.2345e6
    row = capture(one_mode_system(**{name: 2 * np.pi * hz}))[4]

    assert numeric_field(row, name) == '+1.2345e+06   '
    for other in _NUMERIC_COLUMNS:
        if other != name:
            assert numeric_field(row, other) == '+0.0000e+00   '


def test_a_lifetime_declared_damping_prints_one_over_two_pi_tau():
    """create.m stores 1/tau with no 2*pi; the printer then divides by 2*pi anyway.

    A 10 ns lifetime is 1e8 rad/s of damping and prints as 1.5915e+07 Hz, not
    1.0000e+08. Anyone "harmonising" the printer with the absorbed value breaks
    this and nothing else notices.
    """

    row = capture(one_mode_system(damp=1.0 / 10e-9))[4]

    assert numeric_field(row, 'damp') == '+1.5915e+07   '
    assert '+1.0000e+08' not in row


def test_signs_are_preserved_not_absolute_valued():
    """A negative rotating-frame frequency and a negative anharmonicity both print signed."""

    row = capture(one_mode_system(frqs=-2 * np.pi * 1.5e6, anharms=-2 * np.pi * 3.0e8))[4]

    assert row == ORACLE_SIGNED_ROW


def test_negative_zero_prints_with_a_plus_sign():
    """MATLAB's num2str prints a negative zero with a plus sign; a Python f-string does not."""

    negative_zero = -0.0
    assert f'{negative_zero:+10.4e}' == '-0.0000e+00', 'the divergence this test guards has gone away'

    system = one_mode_system(frqs=negative_zero, anharms=negative_zero, damp=negative_zero, dephase=negative_zero)
    assert capture(system, 'negative zero probe')[4] == ORACLE_NEGATIVE_ZERO_ROW


def test_carriers_is_never_read():
    """The Freq column is the stored frequency; the carrier is absorbed but not printed."""

    with_carrier = capture(oracle_system())

    without = oracle_system()
    del without['inter']['modes']['carriers']
    assert capture(without) == with_carrier

    # 7 GHz would be unmissable in the Freq column if it were ever consulted
    assert '+7.0000e+09' not in '\n'.join(with_carrier)


def test_non_bosonic_particles_are_skipped_and_the_numbering_still_counts_them():
    """The '#' column is the particle index over the whole system, not a mode counter."""

    rows = capture(oracle_system())[4:7]

    assert [row[:5] for row in rows] == ['2    ', '3    ', '4    ']
    assert not any(row.startswith('1 ') for row in rows), 'the electron at index 0 must print no row'


@pytest.mark.parametrize('letter, word', [('C', 'cavity'), ('V', 'phonon'), ('T', 'transmon')])
def test_the_type_letter_becomes_a_word(letter, word):
    """switch C/V/T -> cavity/phonon/transmon, left-justified in ten columns."""

    system = one_mode_system()
    system['comp']['types'] = [letter]
    row = capture(system)[4]

    assert row[11:21] == word.ljust(10)


def test_a_system_with_no_bosonic_particles_prints_an_empty_table():
    """Four framing lines and nothing between them; inter.modes is never touched."""

    system = {
        'sys': {'output': 1},
        'comp': {'nspins': 2, 'isotopes': ['1H', '13C'], 'types': ['S', 'S'], 'mults': np.array([2, 2])},
    }
    lines = capture(system)

    assert lines == [ORACLE_TABLE[0], ORACLE_TABLE[1], ORACLE_TABLE[2], ORACLE_TABLE[3], ORACLE_TABLE[7]]


def test_the_multiplicity_column_renders_an_integer_as_an_integer():
    """num2str routes a whole number through int2str, so a float 5.0 prints as 5."""

    system = one_mode_system(frqs=2 * np.pi * 1.2345e6)
    system['comp']['mults'] = np.array([5.0])

    assert capture(system)[4] == ORACLE_DOUBLE_MULT_ROW


def test_an_over_wide_column_is_not_truncated():
    """MATLAB pad() never shortens its argument and neither does str.ljust."""

    system = one_mode_system()
    system['comp']['isotopes'] = ['C1234567890']
    row = capture(system)[4]

    assert row == ORACLE_WIDE_ISOTOPE_ROW
    assert len(row) == _ROW_WIDTH + len('C1234567890') - 6


def test_hush_silences_the_whole_table(capsys):
    """report() returns before doing anything when the system is hushed."""

    system = oracle_system()
    system['sys']['output'] = 'hush'
    summary_modes(system, 'bosonic mode summary')

    assert capsys.readouterr().out == ''


def test_create_reaches_it_from_the_flat_namespace(capsys):
    """The name is exported, and create() prints this table for a deck with bosonic modes."""

    assert spintropy.summary_modes is summary_modes
    spintropy.create({'magnet': 0.33, 'isotopes': ['E', 'C5']}, {'modes': {'frqs': [None, 6.0e9]}})
    assert 'bosonic mode summary' in capsys.readouterr().out


def test_grumble_refuses_a_non_dict_spin_system():
    """MATLAB isstruct, whose Python counterpart is the spin system dict."""

    with pytest.raises(ValueError, match=r'^spin_system must be a structure\.$'):
        summary_modes(['not', 'a', 'struct'], 'bosonic mode summary')


@pytest.mark.parametrize('header', [42, None, ['bosonic mode summary']])
def test_grumble_refuses_a_non_string_header(header):
    """MATLAB ischar, which a numeric array and a cell array both fail."""

    with pytest.raises(ValueError, match=r'^header must be a character string\.$'):
        summary_modes(oracle_system(), header)
