"""Tests for interfaces/pdb_bmrb/read_pdb_nuc.py: which ATOM lines textscan accepts.

The .m blanks column 22, then reads the line with textscan and the format
'ATOM %f %s %s %f %f %f %f %f %f %s', and keeps it only when all ten cells are
filled, the trailing %s and the occupancy and B-factor among them. Every line and
every expectation below was read back from read_pdb_nuc.m under MATLAB R2025b.
Blanking column 22 is why a free-format line reads x as 1.91: its '8' sits there.

The shipped file's count, sums and digests are read_pdb_nuc.m's own on the same bytes.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from spintropy import read_pdb_nuc
from spintropy.demodata import demodata_path

# The repository scratch tier; pytest's tmp_path resolves under /tmp, which is forbidden here
_SCRATCH_ROOT = Path(__file__).resolve().parents[3] / 'tmp'

_NOT_ASSIGNABLE = (
    'Unable to perform assignment because the indices on the left side '
    'are not compatible with the size of the right side.'
)


@pytest.fixture
def pdb_file(request):
    """A writer of one PDB file under tmp/."""
    _SCRATCH_ROOT.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='read_pdb_nuc-', dir=_SCRATCH_ROOT))
    request.addfinalizer(lambda: shutil.rmtree(scratch, ignore_errors=True))

    def write(text):
        path = scratch / 'row.pdb'
        path.write_text(text)
        return str(path)

    return write


# fmt: off
ACCEPTED = [
    ("ATOM      2  O5' GUA     1       1.918   0.003  -0.487  1.00  0.00      A", "O5'", [1.918, 0.003, -0.487]),
    ("ATOM 2 C1' GUA 1 1.918 0.003 -0.487 1.00 0.00 A", "C1'", [1.91, 0.003, -0.487]),
    ("ATOM 2 C1' GUA 1 1.918 0.003 -0.487 1.00 0.00 A X", "C1'", [1.91, 0.003, -0.487]),
    ("ATOM 2 C1' GUA 1 1.918-100.003 -0.487 1.00 0.00 A", "C1'", [1.91, -100.003, -0.487]),
    ("ATOM 2 C1' GUA 1 1.918 0.003 -0.487 1.00-1.00 A", "C1'", [1.91, 0.003, -0.487]),
    ("ATOM 2 C1' GUA 1 1.918 0.003 -0.487 1.00 0.00A", "C1'", [1.91, 0.003, -0.487]),
    ("ATOM2 C1' GUA 1 1.918 0.003 -0.487 1.00 0.00 A", "C1'", [1.918, 0.003, -0.487]),
    ("  ATOM 2 C1' GUA 1 1.918 0.003 -0.487 1.00 0.00 A", "C1'", [1.0, 18.0, 0.003]),
]

# Coordinates that run together past column 22, which a whitespace-token reader takes as one token and no atom
MERGED = "ATOM 2 C1' GUA 1 1.918 -1.003-100.487 1.00 0.00 A"

REJECTED = [
    "ATOM 2 C1' GUA 1 1.918 0.003 -0.487 1.00 0.00",
    "ATOM 2 C1' GUA 1 1.918 0.003 -0.487 1.00",
    "ATOM 2 C1' GUA 1 1.918 0.003 -0.487 1.00 x A",
    "ATOM 2 C1' GUA 1 1.918 0.003 -0.487 x 0.00 A",
    "ATOM x C1' GUA 1 1.918 0.003 -0.487 1.00 0.00 A",
    "HETATM 2 C1' GUA 1 1.918 0.003 -0.487 1.00 0.00 A",
]
# fmt: on


@pytest.mark.parametrize('line, atom_id, xyz', ACCEPTED)
def test_a_line_textscan_fills_is_imported(pdb_file, line, atom_id, xyz):
    """The returned fields are what read_pdb_nuc.m returned for the same line."""
    res_num, res_typ, pdb_id, coords = read_pdb_nuc(pdb_file(line + '\n'))
    assert res_num == [1]
    assert res_typ == ['GUA']
    assert pdb_id == [atom_id]
    np.testing.assert_array_equal(coords[0], xyz)


@pytest.mark.parametrize('line', REJECTED)
def test_a_line_textscan_leaves_unfilled_is_dropped(pdb_file, line):
    """No atom comes back, the 10-token line with no trailing column included."""
    assert read_pdb_nuc(pdb_file(line + '\n')) == ([], [], [], [])


def test_run_together_coordinates_are_separate_numbers(pdb_file):
    """A number ends where it stops being one, as textscan's %f ends it."""
    res_num, _, _, coords = read_pdb_nuc(pdb_file(MERGED + '\n'))
    assert res_num == [1]
    np.testing.assert_array_equal(coords[0], [1.91, -1.003, -100.487])


def test_a_second_atom_on_one_line_is_refused(pdb_file):
    """A recycled second residue value stops read_pdb_nuc.m with an assignment error."""
    line = "ATOM 2 C1' GUA 1 1.918 0.003 -0.487 1.00 0.00 A ATOM 3 C2' GUA 1 1.0 2.0 3.0 1.00 0.00 A"
    with pytest.raises(ValueError) as caught:
        read_pdb_nuc(pdb_file(line + '\n'))
    assert str(caught.value) == _NOT_ASSIGNABLE


def test_a_multichain_file_is_still_refused(pdb_file):
    """The refusal reads the chain column of the lines that were kept."""
    text = (
        'ATOM      1  P   GUA A   1       1.000   2.000   3.000  1.00  0.00      A\n'
        'ATOM      2  P   GUA B   2       1.000   2.000   3.000  1.00  0.00      A\n'
    )
    with pytest.raises(ValueError, match='multiple chains found'):
        read_pdb_nuc(pdb_file(text))


def test_the_shipped_file_reads_as_matlab_reads_it():
    """A well-formed file is untouched by everything above."""
    res_num, res_typ, pdb_id, coords = read_pdb_nuc(demodata_path('pdb', 'example.pdb'))
    assert len(res_num) == 910
    assert sum(res_num) == 13113
    assert all(type(value) is int for value in res_num)
    np.testing.assert_allclose(np.sum(coords), 28734.331999999995, rtol=1e-12, atol=0)
    digest = hashlib.sha256(','.join(res_typ).encode()).hexdigest()
    assert digest == '1769fe221a12caaac51f61b168f78ab4c87ae6b7c0de68552d02b7286733a56d'
    digest = hashlib.sha256(','.join(pdb_id).encode()).hexdigest()
    assert digest == '63c05d877fe02023772eca9a8462e38d18716442352791f7e4a74e846dd9571d'


# Lines in the fixed columns, chain in column 22, from a separate reading of read_pdb_nuc.m under MATLAB R2025b
_FIXED = 'ATOM      1  P     G A   1      1.000   2.000   3.000  1.00  0.00'


@pytest.mark.parametrize(
    'tail',
    # A trailing column in any form fills the last cell; a recycled serial and two strings go nowhere that is read
    ['           P', '      A ATOM 7', '      A ATOM 7 Q R', 'J', 'i A'],
)
def test_a_second_reading_of_a_kept_line(pdb_file, tail):
    """The atom comes back with its fields, whatever the line carries past the B-factor."""
    res_num, res_typ, pdb_id, coords = read_pdb_nuc(pdb_file(_FIXED + tail + '\n'))
    assert (res_num, res_typ, pdb_id) == ([1], ['G'], ['P'])
    np.testing.assert_array_equal(coords[0], [1.0, 2.0, 3.0])


def test_a_second_reading_of_no_trailing_column(pdb_file):
    """Trailing spaces fill nothing, so the fixed-column form of the 10-token line is dropped too."""
    assert read_pdb_nuc(pdb_file(_FIXED + ' \n')) == ([], [], [], [])


def test_a_second_reading_of_a_recycled_residue(pdb_file):
    """A recycled line that reaches the residue cell cannot be assigned, and only then."""
    with pytest.raises(ValueError) as caught:
        read_pdb_nuc(pdb_file(_FIXED + '      A ATOM 7 Q R 9\n'))
    assert str(caught.value) == _NOT_ASSIGNABLE


def test_a_second_reading_of_a_fractional_residue(pdb_file):
    """The residue is a double in the .m, and 1.5 stays 1.5."""
    line = 'ATOM      1  P     G A   1.5    1.000   2.000   3.000  1.00  0.00 A\n'
    assert read_pdb_nuc(pdb_file(line))[0] == [1.5]


def test_a_second_reading_of_fixed_columns_that_run_together(pdb_file):
    """A y of -200 touching its x is two numbers, with the chain column blanked first."""
    line = 'ATOM      1  P     G A   1      1.000-200.000   3.000  1.00  0.00      A\n'
    _, _, _, coords = read_pdb_nuc(pdb_file(line))
    np.testing.assert_array_equal(coords[0], [1.0, -200.0, 3.0])
