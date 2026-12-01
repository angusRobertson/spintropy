"""Tests for interfaces/pdb_bmrb/read_pdb_pro.py: which ATOM lines textscan accepts.

The .m reads each line with textscan and the format
'ATOM %f %s %s %s %f %f %f %f %f %f', and keeps it only when all ten cells are
filled, the occupancy and the B-factor among them. A number ends at the first
character that cannot extend it, so fixed-width coordinates that run together are
read as separate numbers. Every line and every expectation below was read back from
read_pdb_pro.m under MATLAB R2025b.

The shipped files' counts, sums and digests are read_pdb_pro.m's own on the same bytes.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from spintropy import read_pdb_pro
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
    scratch = Path(tempfile.mkdtemp(prefix='read_pdb_pro-', dir=_SCRATCH_ROOT))
    request.addfinalizer(lambda: shutil.rmtree(scratch, ignore_errors=True))

    def write(text):
        path = scratch / 'row.pdb'
        path.write_text(text)
        return str(path)

    return write


# fmt: off
ACCEPTED = [
    (
        'ATOM      1  N   MET A   1      52.923 -90.016   8.509  1.00  9.67           N  ',
        1, 'MET', 'N', [52.923, -90.016, 8.509], 1,
    ),
    (
        'ATOM 1 N MET A 1 27.340 24.430 2.614 1.00 9.67',
        1, 'MET', 'N', [27.34, 24.43, 2.614], 1,
    ),
    (
        'ATOM 1 N MET A 1 27.340 24.430 2.614 1.00 9.67 N',
        1, 'MET', 'N', [27.34, 24.43, 2.614], 1,
    ),
    (
        'ATOM 1234 CA ALA A 123 -12.345-100.123 12.345 1.00 20.00 C',
        123, 'ALA', 'CA', [-12.345, -100.123, 12.345], 1234,
    ),
    (
        'ATOM 1234 CA ALA A 123 -12.345-100.123-112.345 1.00 20.00 C',
        123, 'ALA', 'CA', [-12.345, -100.123, -112.345], 1234,
    ),
    (
        'ATOM 1234 CA ALA A 123 12.345 -100.123 12.345 1.00100.00 C',
        123, 'ALA', 'CA', [12.345, -100.123, 12.345], 1234,
    ),
    (
        'ATOM 1 N MET A 1 27.340 24.430 2.614 1.00 9.67 N ATOM 2 C MET A 1 1.0 2.0 3.0 1.00 9.67 C',
        1, 'MET', 'N', [27.34, 24.43, 2.614], 1,
    ),
    (
        'ATOM1 N MET A 1 27.340 24.430 2.614 1.00 9.67 N',
        1, 'MET', 'N', [27.34, 24.43, 2.614], 1,
    ),
    (
        '  ATOM 1 N MET A 1 27.340 24.430 2.614 1.00 9.67 N',
        1, 'MET', 'N', [27.34, 24.43, 2.614], 1,
    ),
]

REJECTED = [
    'ATOM 1 N MET A 1 27.340 24.430 2.614 1.00',
    'ATOM 1 N MET A 1 27.340 24.430 2.614 1.00 x',
    'ATOM 1 N MET A 1 27.340 24.430 2.614 x 9.67',
    'ATOM x N MET A 1 27.340 24.430 2.614 1.00 9.67',
    'ATOM 1234 CA ALA A1000 12.345 -100.123 12.345 1.00 20.00 C',
    'ATOM 1 N MET 1 27.340 24.430 2.614 1.00 9.67 N',
    'ATOMS 1 N MET A 1 27.340 24.430 2.614 1.00 9.67 N',
    'HETATM 1 N MET A 1 27.340 24.430 2.614 1.00 9.67 N',
    'ATOM\t1\tN\tMET\tA\t1\t27.340\t24.430\t2.614\t1.00\t9.67',
]

# Sums, counts and digests read_pdb_pro.m returned on the shipped files, model 1
SHIPPED = [
    ('1D3Z.pdb', 1231, 47342, 758296, -39574.302999999985,
     '6cece3e8d9016f57dd6c4007889ab740cf71863145c29c0ff3bb2e89d7072e77',
     '880b2ce9bf689ea1038f31dd5c23fdb8a353877f3ea7b6369f7fb01c51ac9dcc'),
    ('2N9K.pdb', 859, 24668, 369370, 12.759999999999657,
     '1690104300bf004b14ee4989eff3cf3e86d996e4f2dc1259a59e85809b3caa82',
     '58975482aa20874402d9717e3c71915721c76efd985ad9539586bc6f0030d9ce'),
    ('protein.pdb', 4047, 537578, 8191128, 15675.911000000026,
     '73a14e30b18e493da9d7c597c9a18d2d7409fd1094f96a62d52848b815a074d5',
     '1bc5db09db06999c75c10e95abfbd41f53e31c380fce8fd8ff4a8f4a3ba18b67'),
]
# fmt: on


@pytest.mark.parametrize('line, residue, residue_type, atom_id, xyz, serial', ACCEPTED)
def test_a_line_textscan_fills_is_imported(pdb_file, line, residue, residue_type, atom_id, xyz, serial):
    """The returned fields are what read_pdb_pro.m returned for the same line."""
    aa_num, aa_typ, pdb_id, coords, pdb_ser = read_pdb_pro(pdb_file(line + '\n'), 1)
    assert aa_num == [residue]
    assert aa_typ == [residue_type]
    assert pdb_id == [atom_id]
    np.testing.assert_array_equal(coords[0], xyz)
    assert pdb_ser == [serial]


@pytest.mark.parametrize('line', REJECTED)
def test_a_line_textscan_leaves_unfilled_is_dropped(pdb_file, line):
    """No atom comes back: no B-factor, a word for a number, a merged chain, tabs for spaces."""
    assert read_pdb_pro(pdb_file(line + '\n'), 1) == ([], [], [], [], [])


@pytest.mark.parametrize(
    'line',
    [
        # The recycled literal and serial, read by format, not assigned until pdb_ser
        'ATOM 1 N MET A 1 2 3 4 5 6 ATOM 7',
        # A whole second atom reaches the residue cell
        'ATOM 1 N MET A 1 2 3 4 5 6 ATOM 2 C MET A 1 1.0 2.0 3.0 1.00 9.67',
    ],
)
def test_a_second_value_in_an_assigned_column_is_refused(pdb_file, line):
    """Both are the same assignment error."""
    with pytest.raises(ValueError) as caught:
        read_pdb_pro(pdb_file(line + '\n'), 1)
    assert str(caught.value) == _NOT_ASSIGNABLE


def test_a_crlf_file_is_read(pdb_file):
    """A CRLF line ending costs nothing."""
    path = pdb_file('')
    with open(path, 'w', newline='') as fid:
        fid.write('ATOM 1 N MET A 1 27.340 24.430 2.614 1.00 9.67\r\n')
    assert read_pdb_pro(path, 1)[0] == [1]


def test_model_selection_still_reads_the_named_model(pdb_file):
    """The new field reader sits inside the ENDMDL loop."""
    text = (
        'MODEL 1\nATOM 1 N MET A 1 1.0 2.0 3.0 1.00 9.67\nENDMDL\n'
        'MODEL 2\nATOM 2 C MET A 2 4.0 5.0 6.0 1.00 9.67\nENDMDL\n'
    )
    aa_num, _, _, coords, pdb_ser = read_pdb_pro(pdb_file(text), 2)
    assert (aa_num, pdb_ser) == ([2], [2])
    np.testing.assert_array_equal(coords[0], [4.0, 5.0, 6.0])


@pytest.mark.parametrize('name, count, residue_sum, serial_sum, xyz_sum, type_digest, atom_digest', SHIPPED)
def test_a_shipped_file_reads_as_matlab_reads_it(
    name, count, residue_sum, serial_sum, xyz_sum, type_digest, atom_digest
):
    """A well-formed file is untouched by everything above."""
    aa_num, aa_typ, pdb_id, coords, pdb_ser = read_pdb_pro(demodata_path('pdb', name), 1)
    assert len(aa_num) == count
    assert sum(aa_num) == residue_sum
    assert sum(pdb_ser) == serial_sum
    assert all(type(value) is int for value in aa_num + pdb_ser)
    np.testing.assert_allclose(np.sum(coords), xyz_sum, rtol=1e-11, atol=0)
    assert hashlib.sha256(','.join(aa_typ).encode()).hexdigest() == type_digest
    assert hashlib.sha256(','.join(pdb_id).encode()).hexdigest() == atom_digest


# A second set of lines, from a separate reading of read_pdb_pro.m under MATLAB R2025b
# fmt: off
SECOND_READING = [
    ('ATOM 1 N MET A 1.5 1.0 2.0 3.0 4.0 5.0',    1.5, [1.0, 2.0, 3.0], 1),
    ('ATOM 1.5 N MET A 1 1.0 2.0 3.0 4.0 5.0',    1, [1.0, 2.0, 3.0], 1.5),
    ('ATOM -1 N MET A -2 1.0 2.0 3.0 4.0 5.0',    -2, [1.0, 2.0, 3.0], -1),
    ('ATOM 1 N MET A 1 1.0-2.0-3.0 1.00-9.67',    1, [1.0, -2.0, -3.0], 1),
    ('ATOM 1 N MET A 1 1 2 3 4 5 6',              1, [1.0, 2.0, 3.0], 1),
    ('ATOM 1 N MET A 1 1 2 3 4 5 ATOM x',         1, [1.0, 2.0, 3.0], 1),
    ('ATOM 1 N MET A 1 1e1 2d0 3E-1 4 5',         1, [10.0, 2.0, 0.3], 1),
    ('ATOM 1 N MET A 1 nan inf -inf 4 5',         1, [np.nan, np.inf, -np.inf], 1),
    ('ATOM 1 N MET A 1 1 2 3 4 5.5.5',            1, [1.0, 2.0, 3.0], 1),
    ('ATOM 1 N  MET   A    1 1 2 3 4 5  ',        1, [1.0, 2.0, 3.0], 1),
]
# fmt: on


@pytest.mark.parametrize('line, residue, xyz, serial', SECOND_READING)
def test_a_second_reading_of_lines_textscan_fills(pdb_file, line, residue, xyz, serial):
    """Lines the first table does not hold, compared field by field with the .m's answer."""
    aa_num, aa_typ, pdb_id, coords, pdb_ser = read_pdb_pro(pdb_file(line + '\n'), 1)
    assert (aa_num, aa_typ, pdb_id, pdb_ser) == ([residue], ['MET'], ['N'], [serial])
    np.testing.assert_array_equal(coords[0], xyz)


@pytest.mark.parametrize(
    'line',
    [
        'ATOMATOM 1 N MET A 1 1 2 3 4 5',
        'ANISOU 1 N MET A 1 1 2 3 4 5',
        'TER 1 N MET A 1 1 2 3 4 5',
        'REMARK ATOM 1 N MET A 1 1 2 3 4 5',
        'ATOM 1 N MET A 1 1 2 3 4',
        'ATOM 1 N MET A 1 1 2 3',
        'atom 1 N MET A 1 1 2 3 4 5',
    ],
)
def test_a_second_reading_of_lines_textscan_leaves_unfilled(pdb_file, line):
    """No atom comes back from a line that is not a whole ATOM record."""
    assert read_pdb_pro(pdb_file(line + '\n'), 1) == ([], [], [], [], [])


@pytest.mark.parametrize('line', ['ATOM 1 N MET A 1 1 2 3 4 5ATOM 7', 'ATOM 1 N MET A 1 1 2 3 4 5 ATOM 7 Q'])
def test_a_second_reading_of_a_recycled_serial(pdb_file, line):
    """The literal needs no space before it, and a second serial cannot be assigned."""
    with pytest.raises(ValueError) as caught:
        read_pdb_pro(pdb_file(line + '\n'), 1)
    assert str(caught.value) == _NOT_ASSIGNABLE


def test_kept_and_dropped_lines_in_one_file(pdb_file):
    """A run-together y keeps its atom, a missing B-factor loses its own, a fractional residue stays one."""
    text = (
        'HEADER x\n'
        'ATOM      1  N   MET A   1      27.340  24.430   2.614  1.00  9.67           N\n'
        'ATOM      2  CA  MET A   1      26.266-125.413   2.842  1.00 10.38           C\n'
        'ATOM      3  C   MET A   1      26.913  26.639   3.531  1.00\n'
        'HETATM    4  O   HOH A   2      1.000   2.000   3.000  1.00  9.67           O\n'
        'ATOM      5  O   MET A   2.5    1.000   2.000   3.000  1.00  9.67           O\n'
        'TER\nEND\n'
    )
    aa_num, aa_typ, pdb_id, coords, pdb_ser = read_pdb_pro(pdb_file(text), 1)
    assert aa_num == [1, 1, 2.5]
    assert aa_typ == ['MET', 'MET', 'MET']
    assert pdb_id == ['N', 'CA', 'O']
    assert pdb_ser == [1, 2, 5]
    np.testing.assert_array_equal(coords, [[27.34, 24.43, 2.614], [26.266, -125.413, 2.842], [1.0, 2.0, 3.0]])


def test_the_two_other_shipped_files_read_as_matlab_reads_them():
    """One has 596 atoms and the other holds no line the format fills, on both sides."""
    aa_num, aa_typ, pdb_id, coords, pdb_ser = read_pdb_pro(demodata_path('pdb', '1igv_original.pdb'), 1)
    assert (len(aa_num), sum(aa_num), sum(pdb_ser)) == (596, 22697, 177906)
    np.testing.assert_allclose(np.sum(coords), 27040.832999999999, rtol=1e-11, atol=0)
    digest = hashlib.sha256(','.join(aa_typ).encode()).hexdigest()
    assert digest == '6bdf3a001df38e4720cabf8e52fb0fcabfa54ff2bbdbf2c40a1ff24be1a6a888'
    digest = hashlib.sha256(','.join(pdb_id).encode()).hexdigest()
    assert digest == '7f2bd2e9bbf60871b7878e3a89b68a51cc466703707b44e4d77bb7cb16e1d911'
    assert read_pdb_pro(demodata_path('pdb', '1igv_processed.pdb'), 1) == ([], [], [], [], [])
