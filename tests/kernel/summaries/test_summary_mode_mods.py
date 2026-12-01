"""Console-output tests for kernel/summaries/summary_mode_mods.py.

The printer walks two nested cell structures that NO example in MATLAB
Spinach exercises -- `inter.modes.coupling_mod` and `inter.modes.zeeman_mod`
are declared by grumble, consumed by hamiltonian.m, and never written by a
corpus deck. These tests are therefore their only oracle, and they are
written against measurements rather than against a reading of the .m.

The two exact row strings below were produced by MATLAB R2025b by
evaluating the .m's own concatenation:

    [pad(num2str(1),8) pad(num2str(2),8) pad(num2str(1),7) ...
     pad(['coupling {' num2str(2) ',' num2str(3) '}'],21) ...
     num2str(norm(X,'fro')/(2*pi),'%+10.4e')]

Four things are pinned that a numerical tolerance would never catch:

  * the 8/8/7/21 column widths and the two 61-character rulers;
  * the division by 2*pi, which turns the stored angular quantity back into
    the Hz the column header promises;
  * norm(...,'fro') on the coupling arm against norm(...,2) on the field arm
    -- the coupling leaf is 3x3, where the two differ in the fourth digit; and
  * MATLAB's find() walks column-major where numpy's walks row-major, and one
    non-empty cell is one printed line, so the order is observable.

Output is captured by handing report() a StringIO through
spin_system['sys']['output'] -- capsys would work only for the output==1
branch, and report() prepends a 50-character call-stack prefix either way,
which _strip_prefix removes.
"""

from __future__ import annotations

import io
import re

import numpy as np
import pytest

from spintropy.kernel.summaries.summary_mode_mods import (
    _find_nonempty,
    _find_nonempty_flat,
    _is_empty,
    summary_mode_mods,
)

# report() writes '[' + a 50-character call stack prefix + ' ]  ' + the message
PREFIX = re.compile(r'^\[.{50} \]  ')

# The table frame, transcribed from summary_mode_mods.m: three lines above the table and the ruler below it
RULER = '============================================================='
CAPTION = 'Mode A  Mode B  Order  Modulation target    Norm, Hz        '
DASHES = '-------------------------------------------------------------'

# The header create() passes
HEADER = 'summary of spin Hamiltonian modulation by modes'

# Measured in MATLAB R2025b, byte for byte
MATLAB_COUPLING_ROW = '1       2       1      coupling {2,3}       +1.6882e+01'
MATLAB_FIELD_ROW = '2       2       2      field, spin 3        +1.3000e+00'

# A 3x3 whose Frobenius norm (16.881943) and spectral norm (16.848103) differ
# in the fourth significant digit, so the printed column distinguishes them
COUPLING_TENSOR = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])

# A 1x3 whose 2-norm is exactly 1.3
FIELD_VECTOR = np.array([[0.3, -0.4, 1.2]])

NSPINS = 3


def _grid(n: int = NSPINS) -> list:
    """An n x n cell array of empties, as create.py preallocates one."""

    return [[None] * n for _ in range(n)]


def _flat(n: int = NSPINS) -> list:
    """A 1 x n row cell array of empties, the zeeman_mod third level."""

    return [None] * n


def _modes(coupling_mod: list | None = None, zeeman_mod: list | None = None) -> dict:
    """Both modulation channels, preallocated exactly as create() preallocates them."""

    return {
        'coupling_mod': _grid() if coupling_mod is None else coupling_mod,
        'zeeman_mod': _grid() if zeeman_mod is None else zeeman_mod,
    }


def _lines(modes: dict, header: str = HEADER) -> list[str]:
    """Every reported line, with report()'s call-stack prefix removed."""

    sink = io.StringIO()
    spin_system = {'sys': {'output': sink}, 'inter': {'modes': modes}}
    summary_mode_mods(spin_system, header)

    stripped = []
    for line in sink.getvalue().splitlines():
        match = PREFIX.match(line)
        assert match is not None, f'report() prefix missing from {line!r}'
        stripped.append(line[match.end() :])
    return stripped


def _rows(modes: dict) -> list[str]:
    """Just the data rows, between the caption and the closing ruler."""

    return _lines(modes)[4:-1]


def _one_coupling(row: int, col: int, order: int, spr: int, spc: int, leaf: np.ndarray) -> list:
    """A coupling_mod cell array carrying exactly one derivative block."""

    cells = _grid()
    block = _grid()
    block[spr][spc] = leaf
    cells[row][col] = [None] * order + [block]
    return cells


def _one_field(row: int, col: int, order: int, spr: int, leaf: np.ndarray) -> list:
    """A zeeman_mod cell array carrying exactly one derivative block."""

    cells = _grid()
    block = _flat()
    block[spr] = leaf
    cells[row][col] = [None] * order + [block]
    return cells


def test_table_frame_is_transcribed():
    """The header, the two rulers and the caption, verbatim from the .m."""

    lines = _lines(_modes())

    assert lines == [HEADER, RULER, CAPTION, DASHES, RULER]
    assert len(RULER) == 61
    assert len(CAPTION) == 60
    assert len(DASHES) == 61


def test_coupling_row_matches_matlab_r2025b():
    """The coupling arm reproduces the measured MATLAB row byte for byte."""

    cells = _one_coupling(0, 1, 0, 1, 2, 2 * np.pi * COUPLING_TENSOR)

    assert _rows(_modes(coupling_mod=cells)) == [MATLAB_COUPLING_ROW]


def test_field_row_matches_matlab_r2025b():
    """The field arm reproduces the measured MATLAB row byte for byte."""

    cells = _one_field(1, 1, 1, 2, 2 * np.pi * FIELD_VECTOR)

    assert _rows(_modes(zeeman_mod=cells)) == [MATLAB_FIELD_ROW]


def test_columns_are_eight_eight_seven_twentyone():
    """pad(...,8) pad(...,8) pad(...,7) pad(...,21) then the number."""

    cells = _one_coupling(0, 1, 0, 1, 2, 2 * np.pi * COUPLING_TENSOR)
    row = _rows(_modes(coupling_mod=cells))[0]

    assert row[0:8] == '1       '
    assert row[8:16] == '2       '
    assert row[16:23] == '1      '
    assert row[23:44] == 'coupling {2,3}       '
    assert row[44:] == '+1.6882e+01'

    # The caption's own column boundaries land in the same places
    assert CAPTION[0:8] == 'Mode A  '
    assert CAPTION[8:16] == 'Mode B  '
    assert CAPTION[16:23] == 'Order  '
    assert CAPTION[23:44] == 'Modulation target    '
    assert CAPTION[44:52] == 'Norm, Hz'


def test_coupling_norm_is_frobenius_not_spectral():
    """norm(X,'fro'), not norm(X,2): the two differ in the fourth digit here."""

    frobenius = float(np.linalg.norm(COUPLING_TENSOR, 'fro'))
    spectral = float(np.linalg.norm(COUPLING_TENSOR, 2))
    assert frobenius != pytest.approx(spectral, rel=1e-3)

    cells = _one_coupling(0, 0, 0, 0, 0, 2 * np.pi * COUPLING_TENSOR)
    row = _rows(_modes(coupling_mod=cells))[0]

    assert row[44:] == f'{frobenius:+10.4e}'
    assert row[44:] != f'{spectral:+10.4e}'


def test_field_norm_is_the_vector_two_norm():
    """norm(v,2) on a 1x3, which is 1.3 for this vector."""

    cells = _one_field(0, 0, 0, 0, 2 * np.pi * FIELD_VECTOR)
    row = _rows(_modes(zeeman_mod=cells))[0]

    assert row[44:] == '+1.3000e+00'

    # A 1x3 has rank one, so its spectral norm and its Frobenius norm coincide;
    # the explicit ord=2 is unobservable here and is kept because the .m has it
    assert np.linalg.norm(FIELD_VECTOR, 2) == pytest.approx(np.linalg.norm(FIELD_VECTOR, 'fro'), rel=1e-15)


@pytest.mark.parametrize('scale', [1.0, 2 * np.pi, 1.0 / (2 * np.pi)])
def test_coupling_norm_is_divided_by_two_pi(scale):
    """The stored tensor is angular; the column header says Hz."""

    leaf = scale * np.eye(3)
    cells = _one_coupling(0, 0, 0, 0, 0, leaf)
    row = _rows(_modes(coupling_mod=cells))[0]

    assert row[44:] == f'{scale * np.sqrt(3.0) / (2 * np.pi):+10.4e}'


@pytest.mark.parametrize('scale', [1.0, 2 * np.pi, 1.0 / (2 * np.pi)])
def test_field_norm_is_divided_by_two_pi(scale):
    """The same 2*pi on the field arm, taken from the same .m expression."""

    leaf = scale * np.array([[3.0, 4.0, 0.0]])
    cells = _one_field(0, 0, 0, 0, leaf)
    row = _rows(_modes(zeeman_mod=cells))[0]

    assert row[44:] == f'{scale * 5.0 / (2 * np.pi):+10.4e}'


def test_two_pi_omission_would_be_visible():
    """A guard on the guard: the undivided value renders differently."""

    cells = _one_coupling(0, 0, 0, 0, 0, 2 * np.pi * np.eye(3))
    row = _rows(_modes(coupling_mod=cells))[0]

    assert row[44:] == '+1.7321e+00'
    assert row[44:] != f'{2 * np.pi * np.sqrt(3.0):+10.4e}'


def test_mode_pair_scan_is_column_major():
    """MATLAB find() walks the mode-pair grid down its columns, not across."""

    cells = _grid()
    block = _grid()
    block[0][0] = np.eye(3)
    for row, col in [(1, 0), (0, 1), (0, 2), (2, 2)]:
        cells[row][col] = [block]

    printed = [(line[0:8].strip(), line[8:16].strip()) for line in _rows(_modes(coupling_mod=cells))]

    # MATLAB: [r,c]=find(...) on this pattern gives r=[2 1 1 3], c=[1 2 3 3]
    assert printed == [('2', '1'), ('1', '2'), ('1', '3'), ('3', '3')]


def test_spin_pair_scan_is_column_major():
    """The third level is scanned column-major too, and it is 1-based on the page."""

    block = _grid()
    for spr, spc in [(1, 0), (0, 1), (0, 2), (2, 2)]:
        block[spr][spc] = np.eye(3)
    cells = _grid()
    cells[0][0] = [block]

    printed = [line[23:44].strip() for line in _rows(_modes(coupling_mod=cells))]

    assert printed == ['coupling {2,1}', 'coupling {1,2}', 'coupling {1,3}', 'coupling {3,3}']


def test_field_spin_scan_is_ascending_and_one_based():
    """find() on a 1 x nspins row cell returns ascending linear indices."""

    block = _flat()
    block[2] = np.array([[1.0, 0.0, 0.0]])
    block[0] = np.array([[0.0, 2.0, 0.0]])
    cells = _grid()
    cells[0][0] = [block]

    printed = [line[23:44].strip() for line in _rows(_modes(zeeman_mod=cells))]

    assert printed == ['field, spin 1', 'field, spin 3']


def test_skipped_derivative_order_is_not_printed():
    """create.py's auto-grow leaves None below the highest written order."""

    cells = _one_coupling(0, 0, 1, 0, 0, np.eye(3))

    # Slot 0 is the skipped order; MATLAB leaves a 0x0 double there
    assert cells[0][0][0] is None
    assert len(cells[0][0]) == 2

    rows = _rows(_modes(coupling_mod=cells))
    assert len(rows) == 1
    assert rows[0][16:23].strip() == '2'


def test_both_derivative_orders_print_one_row_each():
    """numel(deriv_orders) drives the order loop; both orders are reported."""

    block = _grid()
    block[0][0] = np.eye(3)
    cells = _grid()
    cells[0][0] = [block, block]

    printed = [line[16:23].strip() for line in _rows(_modes(coupling_mod=cells))]

    assert printed == ['1', '2']


def test_empty_leaves_and_cells_are_skipped():
    """Every level is gated on ~isempty, and an empty grid prints no rows."""

    empty_block = _grid()
    cells = _grid()
    cells[0][0] = [empty_block]
    cells[1][1] = None
    cells[2][2] = []

    assert _rows(_modes(coupling_mod=cells)) == []
    assert _lines(_modes(coupling_mod=cells)) == [HEADER, RULER, CAPTION, DASHES, RULER]


def test_zero_tensor_is_non_empty_and_prints():
    """find() selects on emptiness, not on magnitude, so a zero block is a row."""

    cells = _one_coupling(0, 0, 0, 0, 0, np.zeros((3, 3)))

    assert _rows(_modes(coupling_mod=cells))[0][44:] == '+0.0000e+00'


def test_both_channels_print_coupling_first():
    """The .m prints all of coupling_mod, then all of zeeman_mod."""

    coupling = _one_coupling(0, 0, 0, 0, 0, np.eye(3))
    zeeman = _one_field(0, 0, 0, 0, np.array([[1.0, 0.0, 0.0]]))

    printed = [line[23:44].strip() for line in _rows(_modes(coupling, zeeman))]

    assert printed == ['coupling {1,1}', 'field, spin 1']


def test_output_routing_is_report_and_hush_silences_it(capsys):
    """report() honours sys.output, and this function prints through nothing else."""

    cells = _one_coupling(0, 0, 0, 0, 0, np.eye(3))

    loud = {'sys': {'output': 1}, 'inter': {'modes': _modes(coupling_mod=cells)}}
    summary_mode_mods(loud, HEADER)
    assert 'coupling {1,1}' in capsys.readouterr().out

    hushed = {'sys': {'output': 'hush'}, 'inter': {'modes': _modes(coupling_mod=cells)}}
    summary_mode_mods(hushed, HEADER)
    assert capsys.readouterr().out == ''


def test_nested_lists_are_accepted_as_leaves():
    """An example deck writes a tensor as a nested Python list, not an array."""

    cells = _one_coupling(0, 0, 0, 0, 0, [[2 * np.pi, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    assert _rows(_modes(coupling_mod=cells))[0][44:] == '+1.0000e+00'


def test_find_nonempty_matches_matlab_column_major_order():
    """MATLAB: [r,c]=find(~cellfun(@isempty,C)) gives r=[2 1 1 3], c=[1 2 3 3]."""

    cells = _grid()
    for row, col in [(1, 0), (0, 1), (0, 2), (2, 2)]:
        cells[row][col] = 1.0

    assert _find_nonempty(cells) == [(1, 0), (0, 1), (0, 2), (2, 2)]

    row_major = [(0, 1), (0, 2), (1, 0), (2, 2)]
    assert _find_nonempty(cells) != row_major, 'a row-major walk reorders the printed table'


def test_find_nonempty_flat_matches_matlab():
    """MATLAB: find(~cellfun(@isempty,D)) on a 1x4 with entries 2 and 4 gives [2 4]."""

    assert _find_nonempty_flat([None, 1.0, None, 1.0]) == [1, 3]
    assert _find_nonempty_flat([None, None]) == []


@pytest.mark.parametrize(
    'value, expected',
    [
        (None, True),
        ([], True),
        ((), True),
        (np.array([]), True),
        (np.zeros((0, 3)), True),
        (0.0, False),
        (np.zeros((3, 3)), False),
        ([[1.0, 2.0, 3.0]], False),
        ([None, None], False),
    ],
)
def test_is_empty_matches_matlab_isempty(value, expected):
    """MATLAB isempty(): a zero is a value, a 0x0 and a 0x3 are both empty."""

    assert _is_empty(value) is expected


def test_grumble_rejects_a_non_dict_spin_system():
    """MATLAB isstruct, whose Python counterpart is the spin system dict."""

    with pytest.raises(ValueError, match=re.escape('spin_system must be a structure.')):
        summary_mode_mods('not a spin system', HEADER)


@pytest.mark.parametrize('header', [1, None, ['a header'], np.array([1.0])])
def test_grumble_rejects_a_non_string_header(header):
    """MATLAB ischar, which a numeric array and a cell array both fail."""

    spin_system = {'sys': {'output': 'hush'}, 'inter': {'modes': _modes()}}

    with pytest.raises(ValueError, match=re.escape('header must be a character string.')):
        summary_mode_mods(spin_system, header)
