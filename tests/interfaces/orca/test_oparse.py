"""Tests for interfaces/orca/oparse.py: which printed rows are tensor rows, and the eigensystem of a tensor.

read_tensor accepts a row when sscanf(line,'%f') returns three values and consumed
the whole line. Every row and expected value below was measured on oparse.m and
on sscanf under MATLAB R2025b. sscanf reads NaN and Inf, ends a number at the first
character that cannot extend it, reads C hexadecimal, and stops at a Fortran 'D'
exponent. eig answers a matrix holding NaN or Inf with NaN throughout.

Coverage: SCOPE31-PARTIAL -- _scan_row, _eig and read_tensor's callers. The
shipped logs are covered by the upstream oracle.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from spintropy import oparse
from spintropy.interfaces.orca.oparse import _eig, _scan_row

# The repository scratch tier; pytest's tmp_path resolves under /tmp, which is forbidden here
_SCRATCH_ROOT = Path(__file__).resolve().parents[3] / 'tmp'

_HEAD = (
    'Program Version 5.0.4 -  RELEASE  -\n'
    '---------------------------------\n'
    'CARTESIAN COORDINATES (ANGSTROEM)\n'
    '---------------------------------\n'
    '  H      0.000000    0.000000    0.000000\n'
    '  C      1.000000    0.000000    0.000000\n\n'
)
_SHIELDING = (
    '--------------------------\nCHEMICAL SHIFTS\n--------------------------\n\n'
    ' Nucleus   0H :\n Total shielding tensor (ppm):\n'
)
_HYPERFINE = (
    '--------------------------\nELECTRIC AND MAGNETIC HYPERFINE STRUCTURE\n--------------------------\n\n'
    ' Nucleus   0H : A:ISTP=    1 I=  0.5 P=533.5514 MHz/au**3\n Raw HFC matrix (all values in MHz):\n'
)
_G_MATRIX = '--------------------------\nELECTRONIC G-MATRIX\n--------------------------\n\n The g-matrix:\n'
_SUSCEPTIBILITY = '  TEMPERATURE DEPENDENT MOLAR MAGNETIC SUSCEPTIBILITY\n TEMPERATURE/K:    298.00\n'


@pytest.fixture
def log_of(request):
    """A writer of one log under tmp/, whose section prints the same row three times."""
    _SCRATCH_ROOT.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='oparse-', dir=_SCRATCH_ROOT))
    request.addfinalizer(lambda: shutil.rmtree(scratch, ignore_errors=True))

    def write(section, row):
        path = scratch / 'probe.out'
        path.write_text(_HEAD + section + f'  {row}\n' * 3 + '\n')
        return str(path)

    return write


# fmt: off
ACCEPTED = [
    ('1 2 3',          [1, 2, 3]),
    ('.5 5. 1e3',      [0.5, 5, 1000]),
    ('+1 +2 +3',       [1, 2, 3]),
    ('1E2 1 2',        [100, 1, 2]),
    ('1.0-2.0 3',      [1, -2, 3]),
    ('1.0-2.0-3.0',    [1, -2, -3]),
    ('1.0+2.0 3',      [1, 2, 3]),
    ('1-2-3',          [1, -2, -3]),
    ('1.2.3 4',        [1.2, 0.3, 4]),
    ('1.2.3.4',        [1.2, 0.3, 0.4]),
    ('1e5.5 1',        [100000, 0.5, 1]),
    ('INF 1 2',        [np.inf, 1, 2]),
    ('iNf 1 2',        [np.inf, 1, 2]),
    ('nan inf -Inf',   [np.nan, np.inf, -np.inf]),
    ('+NaN -nan +inf', [np.nan, np.nan, np.inf]),
    ('1nan 2',         [1, np.nan, 2]),
    ('Inf-1 2',        [np.inf, -1, 2]),
    ('0x10 1 2',       [16, 1, 2]),
    ('0X10 1 2',       [16, 1, 2]),
    ('-0x10 1 2',      [-16, 1, 2]),
    ('0x1.8 1 2',      [1.5, 1, 2]),
    ('0x1p3 1 2',      [8, 1, 2]),
    ('1e400 1 2',      [np.inf, 1, 2]),
    ('1\t2\t3',        [1, 2, 3]),
]

REJECTED = ['', '1 2', '1 2 3 4', '1 2 3x', '1 2 3%', 'A(FC) -65 -65 -65', '---------', 'Infinity 1 2', 'infin 1 2',
            'NA 1 2', '1.5D+02 1 2', '1.5d+02 1 2', '1e 2 3', '1e+ 2 3', '1.5e 2 3', '1,2,3', '1+2i 3 4', '1i 2 3',
            '1_000 2 3', '- 1 2', '+ 1 2', '. 1 2', 'e5 1 2', '.e3 1 2', '--1 1 2', '+-1 1 2', 'nanx 1 2', 'infx 1 2',
            '1 nan2 3', 'nan nan', '1e5e5 1', '0x 1 2', '0xg 1 2']
# fmt: on


@pytest.mark.parametrize('row, expected', ACCEPTED)
def test_scan_row_accepts_what_sscanf_accepts(row, expected):
    """Three numbers come back, each the double sscanf reads."""
    np.testing.assert_array_equal(_scan_row(row), expected)


@pytest.mark.parametrize('row', REJECTED)
def test_scan_row_rejects_what_sscanf_rejects(row):
    """Anything other than exactly three numbers occupying the whole line is no row."""
    assert _scan_row(row) is None


def test_a_good_shielding_tensor_is_read(log_of):
    """A plain row of three numbers is read as three numbers."""
    props = oparse(log_of(_SHIELDING, '1.0 2.0 3.0'))
    np.testing.assert_array_equal(props['cst'][0], [[1, 2, 3], [1, 2, 3], [1, 2, 3]])
    assert props['cst'][1] is None


def test_a_nan_shielding_tensor_is_returned(log_of):
    """The register's failing input: MATLAB returns NaN(3,3) and marks the tensor found."""
    props = oparse(log_of(_SHIELDING, 'NaN NaN NaN'))
    assert np.isnan(props['cst'][0]).all()
    assert props['cst'][0].shape == (3, 3)


def test_a_run_together_shielding_tensor_is_split(log_of):
    """Signed numbers with no space between them are separate numbers."""
    props = oparse(log_of(_SHIELDING, '1.0-2.0 3.0'))
    np.testing.assert_array_equal(props['cst'][0], [[1, -2, 3], [1, -2, 3], [1, -2, 3]])


def test_a_fortran_exponent_is_not_a_tensor_row(log_of):
    """sscanf stops at the D, so oparse.m finds no tensor, and neither does oparse."""
    assert 'cst' not in oparse(log_of(_SHIELDING, '1.5D+02 1 2'))


def test_a_nan_susceptibility_is_returned(log_of):
    """The susceptibility branch raises on no row, and NaN is a row."""
    props = oparse(log_of(_SUSCEPTIBILITY, 'NaN NaN NaN'))
    assert np.isnan(props['chi_tensors'][0]).all()
    np.testing.assert_array_equal(props['chi_temps'], [298.0])


def test_a_run_together_susceptibility_is_split(log_of):
    """A run-together row reads as three numbers, as sscanf reads it."""
    props = oparse(log_of(_SUSCEPTIBILITY, '1.0-2.0 3.0'))
    np.testing.assert_array_equal(props['chi_tensors'][0], [[1, -2, 3], [1, -2, 3], [1, -2, 3]])


def test_a_good_susceptibility_is_read(log_of):
    """A plain row of three numbers is read as three numbers."""
    props = oparse(log_of(_SUSCEPTIBILITY, '1.0 2.0 3.0'))
    np.testing.assert_array_equal(props['chi_tensors'][0], [[1, 2, 3], [1, 2, 3], [1, 2, 3]])


def test_a_fortran_exponent_in_a_susceptibility_is_refused(log_of):
    """oparse.m has no tensor there, and so raises its own message."""
    with pytest.raises(ValueError, match='malformed magnetic susceptibility tensor'):
        oparse(log_of(_SUSCEPTIBILITY, '1.5D+02 1 2'))


@pytest.mark.parametrize('token', ['NaN', 'Inf'])
def test_a_nonfinite_hyperfine_tensor_has_nonfinite_eigensystem(log_of, token):
    """eig answers NaN throughout, so reaching _eig with this tensor must not raise."""
    props = oparse(log_of(_HYPERFINE, f'{token} {token} {token}'))
    full = props['hfc']['full']
    assert full['matrix'][0].shape == (3, 3)
    assert np.isnan(full['eigvals'][0]).all() and full['eigvals'][0].shape == (3,)
    assert np.isnan(full['eigvecs'][0]).all() and full['eigvecs'][0].shape == (3, 3)


@pytest.mark.parametrize('token', ['NaN', 'Inf'])
def test_a_nonfinite_g_matrix_has_nonfinite_eigensystem(log_of, token):
    """The same answer on the g-matrix branch."""
    props = oparse(log_of(_G_MATRIX, f'{token} {token} {token}'))
    assert np.isnan(props['g_tensor']['eigvals']).all()
    assert np.isnan(props['g_tensor']['eigvecs']).all()


@pytest.mark.parametrize(
    'matrix',
    [
        np.full((3, 3), np.nan),
        np.full((3, 3), np.inf),
        np.array([[1.0, 2.0, 3.0], [2.0, np.nan, 4.0], [3.0, 4.0, 5.0]]),
        np.array([[1.0, 2.0, 3.0], [2.0, np.inf, 4.0], [3.0, 4.0, 5.0]]),
        np.array([[1.0, 2.0, 3.0], [np.nan, np.nan, np.nan], [4.0, 5.0, 6.0]]),
    ],
)
def test_eig_answers_nan_throughout_on_a_nonfinite_matrix(matrix):
    """One NaN or Inf anywhere turns the whole of eig's answer to NaN."""
    eigvals, eigvecs = _eig(matrix)
    assert np.isnan(eigvals).all() and eigvals.shape == (3,)
    assert np.isnan(eigvecs).all() and eigvecs.shape == (3, 3)


def test_eig_on_a_finite_matrix_is_unchanged():
    """The symmetric branch still sorts ascending."""
    eigvals, eigvecs = _eig(np.diag([2.0, 1.0, 3.0]))
    np.testing.assert_array_equal(eigvals, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(np.abs(eigvecs), [[0, 1, 0], [1, 0, 0], [0, 0, 1]])


# A second set of rows, from a separate reading of sscanf under MATLAB R2025b
# fmt: off
SECOND_READING = [
    ('1e5-3 2',            [100000, -3, 2]),
    ('1.e3.5 1',           [1000, 0.5, 1]),
    ('  1 2 3',            [1, 2, 3]),
    ('1 2 3 ',             [1, 2, 3]),
    ('0x1P3 1 2',          [8, 1, 2]),
    ('0xA.8 1 2',          [10.5, 1, 2]),
    ('0x.8 1 2',           [0.5, 1, 2]),
    ('+0x10 1 2',          [16, 1, 2]),
    ('0x10-1 2',           [16, -1, 2]),
    ('0x1e5 1 2',          [485, 1, 2]),
    ('nan1 2',             [np.nan, 1, 2]),
    ('inf.5 1',            [np.inf, 0.5, 1]),
    ('1e-400 1 2',         [0, 1, 2]),
    ('.5.5.5',             [0.5, 0.5, 0.5]),
    ('1.0e+02-3.0e-1 5',   [100, -0.3, 5]),
    ('-inf-inf-inf',       [-np.inf, -np.inf, -np.inf]),
    ('1e+02 2E-01 3e0',    [100, 0.2, 3]),
]
# fmt: on


@pytest.mark.parametrize('row, expected', SECOND_READING)
def test_a_second_reading_of_rows_sscanf_accepts(row, expected):
    """Rows the first table does not hold, each with the three doubles sscanf returned."""
    np.testing.assert_array_equal(_scan_row(row), expected)


def test_a_broken_row_still_resets_the_rows_before_it(log_of):
    """read_tensor counts consecutive rows: 'Infinit 1' is no row, so two good ones before it are thrown away."""
    path = log_of(_SHIELDING, 'NaN 1 2')
    text = Path(path).read_text().replace('  NaN 1 2\n', '  1 2 3\n', 2).replace('  NaN 1 2\n', '  Infinit 1\n')
    Path(path).write_text(text + ' 4 5 6\n 7 8 9\n')
    assert 'cst' not in oparse(path)


# The two eigensystem tests below hold on any numpy eigensolver
def test_a_symmetric_tensor_takes_the_symmetric_branch():
    """An exactly symmetric tensor gives real eigenvalues in ascending order and orthonormal eigenvectors."""

    values, vectors = _eig(np.array([[3.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 1.0]]))
    assert values.dtype == np.float64
    np.testing.assert_allclose(values, [1.0, 2.0, 4.0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), rtol=0, atol=1e-14)


def test_a_nonsymmetric_tensor_with_real_eigenvalues_stays_real():
    """numpy 2.5's general solver answers in complex numbers, and a real tensor's real answer must not be."""

    tensor = np.array([[100.0, 0.02, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 80.0]])
    values, vectors = _eig(tensor)
    assert values.dtype == np.float64
    assert vectors.dtype == np.float64
    np.testing.assert_allclose(tensor @ vectors, vectors @ np.diag(values), rtol=0, atol=1e-10)
