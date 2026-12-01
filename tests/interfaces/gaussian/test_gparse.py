"""Parity tests for interfaces/gaussian/gparse.py.

Ground truth is read by eye out of the Gaussian logs shipped under
``src/spintropy/demodata/gaussian/``. Every literal asserted below appears
verbatim in one of those files; none of them was produced by the parser under
test. The module fixture is ``standard_systems/nitroxide.log``, a Gaussian 03
UB+HF-LYP calculation on a nitroxide radical (30 atoms, charge 0,
multiplicity 2). Three further shipped logs carry blocks nitroxide does not:
``standard_systems/methylaziridine_a.log`` (11 atoms, closed shell, an
``output=pickett`` run with a quadrupole block), ``standard_systems/
cyclopentyl.log`` (14 atoms, NoSymm, no standard orientation) and
``standard_systems/chrysene_cation.log`` (30 atoms, a Gaussian-03-for-Windows
isotope table). None of the three is loaded by any example.

Three tests here reason about the column slices ``line(5:18)``, ``line(26:39)``
and ``line(46:60)``, with which an earlier ``gparse.m`` read the g-tensor
block. The first two are 14 characters wide and start on the first *digit*, so
the minus sign one column earlier is discarded: ``XZ=-0.57650339D-03`` reads as
``+5.7650339e-04``, and the corrupted matrix is then symmetrised. Only the third
slice is 15 wide and therefore sign-safe. gparse never slices, and the current
``.m`` no longer does. The three tests reason about the string literals quoted
below rather than about the current ``.m``, and together they are what would
fail if gparse were made bug-compatible with the slicing reader. Do not relax
them.

Several branches of the parser are reached by no shipped log at all -- the
``[C]`` spin-rotation block, the missing-multiplicity and closed-shell hyperfine
branches, the 2S renormalisation above a doublet, a Pickett block with no
principal axis orientation above it, and an SCF energy printed in E format
(its expected values were measured in MATLAB). Those are tested against
synthetic logs written under ``tmp/`` at the repo root, never ``/tmp``, for the
reason ``tests/conftest.py`` gives.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from spintropy import cgsppm2ang, gparse
from spintropy.demodata import demodata_path
from spintropy.interfaces.gaussian.gparse import _FORTRAN_FLOAT_RE, _fortran_float, _read_coupling_block

# The g-tensor block header Gaussian 03 for Unix prints
G_HEADER = 'g tensor [g = g_e + g_RMC + g_DC + g_OZ/SOC]:'

# Column slices the earlier gparse.m applied to the g-tensor lines, as 1-based MATLAB ranges
MATLAB_G_SLICES = ((5, 18), (26, 39), (46, 60))

# The three g-tensor lines of nitroxide.log, quoted verbatim from the file
NITROXIDE_G_LINES = (
    'XX= 0.20104466D+01   YX= 0.12013942D-06   ZX=-0.35149112D-03',
    'XY= 0.12178808D-06   YY= 0.20064147D+01   ZY=-0.98277990D-08',
    'XZ=-0.57650339D-03   YZ=-0.16467778D-07   ZZ= 0.20021138D+01',
)


@pytest.fixture(scope='module')
def nitroxide_log() -> str:
    """Absolute path to the nitroxide Gaussian log."""
    return demodata_path('gaussian', 'standard_systems', 'nitroxide.log')


@pytest.fixture(scope='module')
def props(nitroxide_log) -> dict:
    """Parse the nitroxide log once for the whole module."""
    return gparse(nitroxide_log)


def _matlab_slice(line: str, first: int, last: int) -> str:
    """Emulate MATLAB's 1-based inclusive ``line(first:last)`` slice."""
    return line[first - 1 : last]


# ----------------------------------------------------------------------
# The g-tensor signs must survive
# ----------------------------------------------------------------------


def test_the_log_still_contains_the_lines_this_module_reasons_about(nitroxide_log):
    """Guard the quoted literals against the demo file being replaced."""
    with open(nitroxide_log) as handle:
        raw = handle.read().splitlines()
    hits = [i for i, s in enumerate(raw) if s.strip() == G_HEADER]
    assert len(hits) == 1, 'nitroxide.log must carry exactly one g-tensor block'
    stripped = tuple(raw[hits[0] + k].strip() for k in (1, 2, 3))
    assert stripped == NITROXIDE_G_LINES


def test_matlab_column_slices_discard_the_minus_sign():
    """Historical: what the retired slices read -- 14/14/15 widths, signs lost on the first two.

    The current ``gparse.m`` no longer slices. This test reasons about the
    string literals quoted above, not about the ``.m``.
    """
    widths = []
    fields = []
    for line in NITROXIDE_G_LINES:
        row = [_matlab_slice(line, a, b) for (a, b) in MATLAB_G_SLICES]
        widths.append(tuple(len(f) for f in row))
        fields.append(tuple(f.strip() for f in row))

    # The asymmetry: two 14-wide slices and one 15-wide slice per line
    assert widths == [(14, 14, 15)] * 3

    # The sign column sits one character before each 14-wide slice
    xz_line = NITROXIDE_G_LINES[2]
    assert xz_line[4 - 1] == '-' and xz_line[5 - 1] == '0'
    assert xz_line[25 - 1] == '-' and xz_line[26 - 1] == '0'
    # ... and inside the 15-wide slice, which is why ZZ survives
    assert xz_line[46 - 1] == ' ' and xz_line[47 - 1] == '0'

    # XZ is negative in the file and positive after the slice
    assert '-0.57650339D-03' in xz_line
    assert fields[2][0] == '0.57650339D-03'
    assert _fortran_float(fields[2][0]) == pytest.approx(+5.7650339e-04, rel=1e-15)
    # YZ loses its sign the same way; ZZ keeps its (positive) sign column
    assert fields[2][1] == '0.16467778D-07'
    assert fields[2][2] == '0.20021138D+01'


def test_g_tensor_keeps_the_minus_signs(props):
    """Spintropy must return the SIGNED g-tensor elements from the file.

    This is the guard against making gparse bug-compatible with the column
    slices of the earlier gparse.m. The current .m reads the same signed tensor.
    """
    g = props['g_tensor']['matrix']
    assert g.shape == (3, 3)

    # Symmetrised from the file's own literals, signs intact
    expected_xz = (-0.57650339e-03 + -0.35149112e-03) / 2
    expected_yz = (-0.16467778e-07 + -0.98277990e-08) / 2
    expected_xy = (+0.12013942e-06 + +0.12178808e-06) / 2

    assert g[0, 2] < 0.0, 'g_xz must be NEGATIVE -- the file says XZ=-0.57650339D-03'
    assert g[2, 0] < 0.0, 'symmetrisation must not resurrect the discarded sign'
    assert g[1, 2] < 0.0, 'g_yz must be NEGATIVE -- the file says YZ=-0.16467778D-07'

    np.testing.assert_allclose(g[0, 2], expected_xz, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(g[2, 0], expected_xz, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(g[1, 2], expected_yz, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(g[2, 1], expected_yz, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(g[0, 1], expected_xy, rtol=1e-14, atol=0.0)

    # The diagonal is untouched by symmetrisation and by the slice defect
    np.testing.assert_allclose(np.diag(g), [0.20104466e01, 0.20064147e01, 0.20021138e01], rtol=1e-15, atol=0.0)

    # The matrix is symmetric and its eigenvalues are ascending, as eigh gives
    np.testing.assert_allclose(g, g.T, rtol=0.0, atol=0.0)
    eigvals = props['g_tensor']['eigvals']
    assert np.all(np.diff(eigvals) >= 0.0)
    np.testing.assert_allclose(eigvals, np.linalg.eigvalsh(g), rtol=1e-14, atol=0.0)

    # The eigenvectors reconstruct the matrix, to the float64 round-off of a
    # matrix whose largest element is ~2
    v = props['g_tensor']['eigvecs']
    np.testing.assert_allclose(v @ np.diag(eigvals) @ v.T, g, rtol=1e-13, atol=1e-14)


def test_spintropy_differs_from_the_matlab_slice_result_by_the_lost_sign(props):
    """Pin the exact size of the divergence the retired slices produced.

    The comparison is against a slice result computed here from the quoted
    literals, not against the live ``gparse.m``, which no longer slices.
    """
    g_matlab = np.array(
        [
            [_fortran_float(_matlab_slice(line, a, b).strip()) for (a, b) in MATLAB_G_SLICES]
            for line in NITROXIDE_G_LINES
        ]
    )
    g_matlab = (g_matlab + g_matlab.T) / 2
    g_python = props['g_tensor']['matrix']

    # The slice result gets the xz element wrong in both magnitude AND sign
    np.testing.assert_allclose(g_matlab[0, 2], +1.1250613500e-04, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(g_python[0, 2], -4.6399725500e-04, rtol=1e-12, atol=0.0)
    assert np.sign(g_matlab[0, 2]) != np.sign(g_python[0, 2])

    # ZX / ZY / ZZ come from the 15-wide slice, so the diagonal must agree exactly
    np.testing.assert_allclose(np.diag(g_matlab), np.diag(g_python), rtol=0.0, atol=0.0)


# ----------------------------------------------------------------------
# The basics, checked against the log by eye
# ----------------------------------------------------------------------


def test_atom_count_charge_and_multiplicity(props):
    """ "Charge =  0 Multiplicity = 2", and 30 atoms in both orientations."""
    assert props['natoms'] == 30
    assert props['charge'] == 0.0
    assert props['multiplicity'] == 2.0
    assert props['error'] == 0
    assert props['complete'] == 1
    assert props['filename'].endswith('nitroxide.log')


def test_geometries(props):
    """Input and standard orientations, first and last atom of each."""
    assert props['inp_geom'].shape == (30, 3)
    assert props['std_geom'].shape == (30, 3)

    # Input orientation, atom 1 (C) and atom 2 (H)
    np.testing.assert_allclose(props['inp_geom'][0], [-1.556244, -0.732159, -1.673245], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(props['inp_geom'][1], [-2.228996, -0.067618, -1.125448], rtol=0.0, atol=0.0)

    # Standard orientation, atom 1 (C), atom 27 (N), atom 30 (H)
    np.testing.assert_allclose(props['std_geom'][0], [0.611070, -1.760920, 1.453015], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(props['std_geom'][26], [1.030153, 0.000031, -0.261137], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(props['std_geom'][29], [-3.336514, -0.000032, -1.026020], rtol=0.0, atol=0.0)


def test_atomic_numbers_and_symbols(props):
    """The nitroxide skeleton: C at 1 and 26, N at 27, O at 28 and 29, H at 30."""
    z = props['atomic_numbers']
    assert z.shape == (30,)
    assert [int(z[i]) for i in (0, 25, 26, 27, 28, 29)] == [6, 6, 7, 8, 8, 1]
    assert [props['symbols'][i] for i in (0, 25, 26, 27, 28, 29)] == ['C', 'C', 'N', 'O', 'O', 'H']
    assert len(props['symbols']) == 30
    assert props['symbols'].count('C') + props['symbols'].count('H') == 27


def test_scf_energy_and_method(props):
    """ "SCF Done:  E(UB+HF-LYP) =  -559.055545375  A.U. after 17 cycles"."""
    assert props['method'] == 'UB+HF-LYP'
    np.testing.assert_allclose(props['energy'], -559.055545375, rtol=0.0, atol=0.0)


def test_isotropic_hyperfines_and_isotopes(props):
    """Gauss column of the Isotropic Fermi Contact Couplings table."""
    iso = props['hfc']['iso']
    assert iso.shape == (30,)
    # atoms 1 (C13), 2 (H1), 27 (N14), 28 (O17), 30 (H1)
    np.testing.assert_allclose(iso[0], 5.89404, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(iso[1], -0.60934, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(iso[26], 12.59022, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(iso[27], -13.56340, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(iso[29], -0.01007, rtol=0.0, atol=0.0)
    # Negative isotropic couplings must survive too
    assert iso[1] < 0.0 and iso[27] < 0.0

    isotopes = props['isotopes']
    assert [int(isotopes[i]) for i in (0, 1, 26, 27, 29)] == [13, 1, 14, 17, 1]


def test_the_isotope_table_is_a_double_as_the_m_zeros_gives(props):
    """zeros(natoms,1) is a double, so a NaN can be stored in it."""
    isotopes = props['isotopes'].copy()
    assert isotopes.dtype == np.float64
    isotopes[0] = np.nan
    assert np.isnan(isotopes[0])


def test_anisotropic_hyperfine_tensor_of_the_first_carbon(props):
    """Baa/Bbb/Bcc plus the isotropic part, and the principal axes."""
    full = props['hfc']['full']
    assert len(full['eigvals']) == 30

    # Baa/Bbb/Bcc Gauss column for atom 1, shifted by its isotropic coupling
    np.testing.assert_allclose(full['eigvals'][0], np.array([-1.117, -0.817, 1.935]) + 5.89404, rtol=1e-14, atol=0.0)

    # The three principal axes, as printed
    np.testing.assert_allclose(
        full['eigvecs'][0],
        np.column_stack([[-0.4425, 0.7398, 0.5069], [0.8705, 0.4902, 0.0445], [0.2156, -0.4610, 0.8608]]),
        rtol=0.0,
        atol=0.0,
    )

    # The reconstructed tensor is symmetric. Its trace matches the eigenvalue sum only to the
    # accuracy of Gaussian's 4-decimal principal axes (max |V'V - I| = 1.1128e-04 for this
    # atom), a relative error of 7.8868e-06: the file's print precision, not a defect of gparse
    matrix = full['matrix'][0]
    assert matrix.shape == (3, 3)
    np.testing.assert_allclose(matrix, matrix.T, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.trace(matrix), np.sum(full['eigvals'][0]), rtol=3e-05, atol=0.0)


def test_shielding_tensor_of_the_first_carbon(props):
    """The SCF GIAO block; symmetrised, and its signs kept."""
    cst = props['cst']
    assert len(cst) == 30
    t = cst[0]
    np.testing.assert_allclose(np.diag(t), [145.8300, 152.9013, 179.1893], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(t[0, 1], (0.7646 + 4.4752) / 2, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(t[0, 2], (6.6141 + 6.7735) / 2, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(t[1, 2], (-13.3054 + -11.3653) / 2, rtol=1e-14, atol=0.0)
    assert t[1, 2] < 0.0
    np.testing.assert_allclose(t, t.T, rtol=0.0, atol=0.0)


def test_electric_dipole_moment(props):
    """ "X=  -1.4699   Y=   0.0001   Z=  -0.5250  Tot=   1.5609" -- first three."""
    np.testing.assert_allclose(props['el_dip_std'], [-1.4699, 0.0001, -0.5250], rtol=0.0, atol=0.0)


def test_blocks_absent_from_this_log_are_absent_from_props(props):
    """nitroxide.log carries no J/K, susceptibility, NQI, SRT or Gibbs block."""
    for key in ('j_couplings', 'k_couplings', 'chi', 'nqi', 'srt', 'gibbs'):
        assert key not in props


# ----------------------------------------------------------------------
# Options and contract
# ----------------------------------------------------------------------


def test_g_nosymm_leaves_the_tensor_unsymmetrised(nitroxide_log):
    """With 'g_nosymm' the raw, still-signed matrix is returned."""
    g = gparse(nitroxide_log, ['g_nosymm'])['g_tensor']['matrix']
    np.testing.assert_allclose(g[0, 2], -0.35149112e-03, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(g[2, 0], -0.57650339e-03, rtol=1e-14, atol=0.0)
    assert not np.allclose(g, g.T, rtol=0.0, atol=0.0)


def test_symmetrisation_options_are_honoured_independently(nitroxide_log):
    """cst_nosymm changes only the shielding tensors, not the g tensor."""
    plain = gparse(nitroxide_log)
    nosymm = gparse(nitroxide_log, ['cst_nosymm'])
    assert not np.allclose(nosymm['cst'][0], nosymm['cst'][0].T, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(plain['cst'][0], (nosymm['cst'][0] + nosymm['cst'][0].T) / 2, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(plain['g_tensor']['matrix'], nosymm['g_tensor']['matrix'], rtol=0.0, atol=0.0)


def test_grumble_rejects_bad_input(nitroxide_log):
    """grumble's contract checks, which follow gparse.m's."""
    with pytest.raises(ValueError, match='not found'):
        gparse(nitroxide_log + '.no_such_file')
    with pytest.raises(ValueError, match='list of character strings'):
        gparse(nitroxide_log, 'g_nosymm')
    with pytest.raises(ValueError, match='list of character strings'):
        gparse(nitroxide_log, [1])
    with pytest.raises(ValueError, match='invalid option'):
        gparse(nitroxide_log, ['no_such_option'])


def _coupling_block_lines(lower: np.ndarray) -> list[str]:
    """A K-coupling block laid out exactly as Gaussian prints one.

    Five columns per block, the lower triangle including the diagonal, printed
    column indices above each block, and Fortran ``D`` exponents on every value.
    """
    natoms = lower.shape[0]
    lines = ['Total nuclear spin-spin coupling K (Hz):']
    for block in range((natoms + 4) // 5):
        first = 5 * block
        lines.append('   '.join(f'{c + 1:d}' for c in range(first, min(first + 5, natoms))))
        for row in range(first, natoms):
            vals = ' '.join(f'{lower[row, c]:.6f}D+00' for c in range(first, min(row + 1, first + 5)))
            lines.append(f'{row + 1:d}  {vals}')
    return lines


def test_coupling_block_column_walk_and_doubled_diagonal():
    """_read_coupling_block: printed column indices, and the diagonal comes out doubled.

    gparse.m inlines this reader twice (K and J) and finishes with
    ``k_couplings=k_couplings+k_couplings'``, which doubles the diagonal
    because Gaussian prints the lower triangle *including* it. gparse keeps
    that deliberately rather than "correcting" it.

    The walk reads the printed column-index header and stops at the first line
    yielding no numbers, as the .m's does, so the fixture must carry a
    terminator: on a block without one, the .m runs off the end of
    ``g03_output``, and gparse does the same.

    The block below is synthetic -- 7 atoms, so two column blocks with 7 and 2
    data lines. Its numbers are chosen so that every element identifies its own
    (row, column).
    """
    natoms = 7
    lower = np.zeros((natoms, natoms))
    for i in range(natoms):
        lower[i, i] = 9.0
        for j in range(i):
            lower[i, j] = 10 * (i + 1) + (j + 1)

    lines = _coupling_block_lines(lower)
    lines.append('')

    got = _read_coupling_block(lines, 0, natoms)
    np.testing.assert_allclose(got, lower + lower.T, rtol=0.0, atol=0.0)

    # The two properties the docstring asserts, stated separately so a failure says which
    np.testing.assert_allclose(np.diag(got), np.full(natoms, 18.0), rtol=0.0, atol=0.0)
    # Element (6, 5) is in the last row of the second block
    np.testing.assert_allclose(got[6, 5], 76.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(got[5, 6], 76.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(got, got.T, rtol=0.0, atol=0.0)


def test_fortran_exponents_are_understood():
    """Python's float() rejects D exponents; _fortran_float and the regex accept them."""
    with pytest.raises(ValueError):
        float('0.20104466D+01')

    assert _fortran_float('0.20104466D+01') == pytest.approx(2.0104466, rel=1e-15)
    assert _fortran_float('-0.57650339D-03') == pytest.approx(-5.7650339e-04, rel=1e-15)
    assert _fortran_float('-0.16467778d-07') == pytest.approx(-1.6467778e-08, rel=1e-15)
    assert _fortran_float('-1.4699') == pytest.approx(-1.4699, rel=1e-15)

    found = re.findall(_FORTRAN_FLOAT_RE, NITROXIDE_G_LINES[2])[:3]
    assert found == ['-0.57650339D-03', '-0.16467778D-07', '0.20021138D+01']


def test_the_coupling_walk_stops_at_the_first_line_with_no_leading_number():
    """The walk ends on MATLAB's sscanf semantics, not on a counted row.

    The line following the last J block of ``gaussian_methyl_radical.out`` is
    ``End of Minotr F.D. properties file   721 does not exist.`` (line 405).
    MATLAB's ``sscanf(...,'%f')`` reads fields from the START of the string and
    returns nothing for it, so ``isempty(block_values)`` ends the walk. A
    whole-line number scan would return 721 and misparse.
    """
    natoms = 3
    lower = np.array([[1.0, 0.0, 0.0], [2.0, 3.0, 0.0], [4.0, 5.0, 6.0]])
    lines = _coupling_block_lines(lower)
    lines.append('End of Minotr F.D. properties file   721 does not exist.')

    got = _read_coupling_block(lines, 0, natoms)
    np.testing.assert_allclose(got, lower + lower.T, rtol=0.0, atol=0.0)


def test_g_nosymm_uses_the_general_eigendecomposition(nitroxide_log):
    """gparse dispatches on symmetry: the symmetric solver for a symmetric g, the general one otherwise.

    On the default path ``g`` is exactly symmetric, and gparse takes the
    symmetric solver. Under ``g_nosymm`` the matrix keeps its asymmetry, and the
    .m's ``[V,D]=eig(g)`` is then a GENERAL eigendecomposition:
    ``numpy.linalg.eigh`` reads only the lower triangle and silently discards
    the upper one, which moves the smallest eigenvalue of this tensor by 1.5e-05.
    """
    nosymm = gparse(nitroxide_log, ['g_nosymm'])['g_tensor']
    g = nosymm['matrix']
    assert np.max(np.abs(g - g.T)) > 1e-4

    np.testing.assert_allclose(np.sort(nosymm['eigvals']), np.sort(np.linalg.eigvals(g)), rtol=0.0, atol=0.0)
    eigvecs = nosymm['eigvecs']
    np.testing.assert_allclose(eigvecs @ np.diag(nosymm['eigvals']) @ np.linalg.inv(eigvecs), g, rtol=0.0, atol=1e-14)

    # The symmetric solver gives a measurably different answer on this matrix
    assert np.max(np.abs(np.sort(nosymm['eigvals']) - np.sort(np.linalg.eigvalsh(g)))) > 1e-6


# ----------------------------------------------------------------------
# The isotope table
# ----------------------------------------------------------------------


def test_isotope_table(props):
    """The five fields of the ``Isotopes and Nuclear Properties:`` block.

    Read off nitroxide.log's own table (lines 142-163), where atom 1 is 12C,
    atom 2 is 1H, atom 27 is 14N and atom 28 is 16O. ``nuc_spins`` is
    ``NucSpn/2``, as the .m reads it, i.e. the spin quantum number, so the printed
    ``NucSpn= 2`` of 14N comes back as 1.0.
    """
    fields = ('mass_numbers', 'atom_masses', 'nuc_spins', 'nuc_qmom', 'nuc_mmom')
    assert [len(props[field]) for field in fields] == [30] * 5

    np.testing.assert_allclose(props['mass_numbers'][[0, 1, 26, 27]], [12.0, 1.0, 14.0, 16.0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(props['atom_masses'][[0, 1, 26]], [12.0, 1.0078250, 14.0030740], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(props['nuc_spins'][[0, 1, 26]], [0.0, 0.5, 1.0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(props['nuc_qmom'][[0, 1, 26]], [0.0, 0.0, 2.0440000], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(props['nuc_mmom'][[0, 1, 26]], [0.0, 2.7928460, 0.4037610], rtol=0.0, atol=0.0)


def test_the_isotope_table_stops_at_an_unknown_label():
    """A Gaussian-03-for-Windows label set truncates the table, on both sides.

    ``chrysene_cation.log`` prints ``IAtSpn=``/``AtQMom=``/``AtGFac=`` where the
    Unix logs print ``NucSpn=``/``NQMom=``/``NMagM=``. The .m's switch has no
    case for those, so ``otherwise, break`` fires after the FIRST printed
    ``Atom`` block of ten and the five fields come back SHORTER than
    ``natoms``. MATLAB is ragged here too, so this is the reference behaviour
    and not a defect of gparse -- but never index these five fields by an atom
    number without checking the length first.
    """
    path = demodata_path('gaussian', 'standard_systems', 'chrysene_cation.log')
    with open(path) as handle:
        labels = [line.strip()[:6] for line in handle if line.strip()[:6] in ('IAtSpn', 'NucSpn')]
    assert 'IAtSpn' in labels and 'NucSpn' not in labels

    props = gparse(path)
    assert props['natoms'] == 30
    assert len(props['mass_numbers']) == 10
    assert len(props['atom_masses']) == 10
    assert len(props['nuc_spins']) == 0
    assert len(props['nuc_qmom']) == 0
    assert len(props['nuc_mmom']) == 0
    np.testing.assert_allclose(props['mass_numbers'][:4], [12.0, 12.0, 12.0, 12.0], rtol=0.0, atol=0.0)


# ----------------------------------------------------------------------
# The NoSymm fallback and the susceptibility reader
# ----------------------------------------------------------------------


def test_std_geom_falls_back_to_the_input_orientation_on_a_nosymm_log():
    """NoSymm prints no standard orientation, so the input one is it, as in the .m.

    ``cyclopentyl.log`` is one of three shipped logs run with NoSymm. Gaussian
    does not reorient the molecule, prints no ``Standard orientation:`` block at
    all, and every tensor refers to the input orientation -- so that is what
    ``std_geom`` must return.
    """
    path = demodata_path('gaussian', 'standard_systems', 'cyclopentyl.log')
    with open(path) as handle:
        assert not any(line.strip() == 'Standard orientation:' for line in handle)

    props = gparse(path)
    assert props['natoms'] == 14
    assert props['std_geom'].shape == (14, 3)
    np.testing.assert_allclose(props['std_geom'], props['inp_geom'], rtol=0.0, atol=0.0)

    # A value copy, as MATLAB's props.std_geom=props.inp_geom is, not an alias
    assert props['std_geom'] is not props['inp_geom']
    props['std_geom'][0, 0] = 12345.0
    assert props['inp_geom'][0, 0] != 12345.0


def test_the_susceptibility_tensor_is_read_and_symmetrised():
    """The CSGT branch: the offset steps over ``Isotropic =``, and chi is symmetrised.

    ``tetra_py_dft_run.log:1363`` carries the only susceptibility block in the
    shipped tree, in the CSGT spelling, whose header is followed by an
    ``Isotropic = / Anisotropy=`` line before the tensor. The .m steps over it
    with ``k=n+strcmp(current_line,'Magnetic susceptibility (cgs-ppm):')``, and
    so does gparse. The printed matrix is NOT symmetric -- ``YX=-0.2243``
    against ``XY=0.2243`` -- so the symmetrisation is visible in the answer.
    """
    printed_lines = (
        'XX=   -36.0876   YX=    -0.2243   ZX=     0.0000',
        'XY=     0.2243   YY=   -36.0876   ZY=     0.0000',
        'XZ=     0.0000   YZ=     0.0000   ZZ=  -328.6328',
    )
    path = demodata_path('gaussian', 'tetra_py_dft_run.log')
    with open(path) as handle:
        raw = [line.strip() for line in handle]
    hits = [i for i, line in enumerate(raw) if line == 'Magnetic susceptibility (cgs-ppm):']
    assert len(hits) == 1
    assert tuple(raw[hits[0] + k] for k in (2, 3, 4)) == printed_lines

    props = gparse(path)
    printed = np.array([[-36.0876, -0.2243, 0.0], [0.2243, -36.0876, 0.0], [0.0, 0.0, -328.6328]])
    expected = cgsppm2ang(printed)
    expected = (expected + expected.T) / 2
    np.testing.assert_allclose(props['chi'], expected, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(props['chi'], props['chi'].T, rtol=0.0, atol=0.0)
    assert props['chi'][0, 1] == 0.0


#: The Gauss column of the Isotropic Fermi Contact Couplings table in
#: standard_systems/parafluorotoluene.log, quoted from the log. The entries of
#: atoms 7-11, 13 and 14 are back-calculated from the MegaHertz column.
PFT_ISO_GAUSS = [
    8.53237,
    -15.36862,
    8.53237,
    -7.71618,
    10.16559,
    -7.71618,
    -5.82630,
    -5.82630,
    2.44698,
    12.95742,
    2.44698,
    22.12419,
    -17.13798,
    -17.13798,
]


def test_parafluorotoluene_passes_both_hyperfine_unit_checks_since_upstreams_data_fix():
    """The shipped log passes both hyperfine unit-column checks as they stand.

    Its 19 Gauss entries that disagreed with the MegaHertz column (7 isotropic,
    12 anisotropic) are back-calculated from it. The literals below are the
    repaired entries quoted from the log.
    """
    path = demodata_path('gaussian', 'standard_systems', 'parafluorotoluene.log')
    props = gparse(path)
    assert props['natoms'] == 14
    assert props['multiplicity'] == 2
    np.testing.assert_allclose(props['hfc']['iso'], PFT_ISO_GAUSS, rtol=0.0, atol=0.0)
    assert all(matrix is not None for matrix in props['hfc']['full']['matrix'])

    # Atom 7's repaired Baa/Bbb/Bcc Gauss entries, divided by 2S = 1, plus its isotropic part
    np.testing.assert_allclose(
        props['hfc']['full']['eigvals'][6], np.array([-2.187, -0.842, 3.029]) + (-5.82630), rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize(
    ('repaired_line', 'corrupted_line'),
    [
        (
            '     7  H(1)              -0.00365     -16.32818      -5.82630      -5.44650',
            '     7  H(1)              -0.00365     -16.32818      -5.47000      -5.44650',
        ),
        (
            '              Baa    -0.0115    -6.129    -2.187    -2.044  0.0000  0.3727  0.9279',
            '              Baa    -0.0115    -6.129    -0.000    -2.044  0.0000  0.3727  0.9279',
        ),
    ],
    ids=['isotropic', 'anisotropic'],
)
def test_the_hyperfine_unit_checks_still_refuse_a_pre_fix_gauss_entry(scratch, repaired_line, corrupted_line):
    """Both checks fire, with MATLAB's message, on a Gauss entry its MegaHertz entry contradicts.

    Each case puts back ONE Gauss entry of the parafluorotoluene log as it stood
    before its repair, in a copy under ``tmp/``, and requires the refusal. The
    anisotropic case leaves every isotropic row repaired, so the check that fires
    there can only be the anisotropic one.
    """
    path = demodata_path('gaussian', 'standard_systems', 'parafluorotoluene.log')
    with open(path) as handle:
        lines = handle.read().split('\n')
    assert lines.count(repaired_line) == 1
    corrupted = [corrupted_line if line == repaired_line else line for line in lines]
    with pytest.raises(ValueError, match='Gaussian import: hyperfine coupling unit columns disagree.'):
        gparse(_write_log(scratch, 'parafluorotoluene_pre_98bf2139.log', corrupted))


# ----------------------------------------------------------------------
# The Pickett frame fit on a real log
# ----------------------------------------------------------------------

#: Atom 6 of methylaziridine_a.log, the only non-zero Pickett tensor in the
#: shipped tree, quoted from the [Chi] block at line 3904 (MHz, inertial frame)
MAZ_CHI_ATOM_6 = np.array(
    [
        [-1.2932, 0.6251, 1.8700],
        [0.6251, 1.7170, -2.3127],
        [1.8700, -2.3127, -0.4238],
    ]
)

#: The rotation Gaussian itself prints at methylaziridine_a.log:3860-3862, used
#: here as an INDEPENDENT oracle for the rotation gparse fits from coordinates.
#: gparse does not read it (it is an identity matrix in some logs where the
#: principal axis coordinates are visibly permuted), which is exactly what makes
#: it a fair check on the fit.
MAZ_PRINTED_ROTATION = np.array(
    [
        [0.999252, 0.0381891, -0.00606942],
        [-0.0383686, 0.998722, -0.0328875],
        [0.00480572, 0.0330958, 0.999441],
    ]
)


@pytest.fixture(scope='module')
def methylaziridine_props() -> dict:
    """Parse the methylaziridine Pickett log once for the whole module."""
    return gparse(demodata_path('gaussian', 'standard_systems', 'methylaziridine_a.log'))


def test_the_methylaziridine_log_still_contains_the_lines_this_module_reasons_about():
    """Guard the quoted Pickett literals against the demo file being replaced."""
    path = demodata_path('gaussian', 'standard_systems', 'methylaziridine_a.log')
    with open(path) as handle:
        raw = [line.strip() for line in handle]

    hits = [i for i, line in enumerate(raw) if line == 'Nuclear quadrupole coupling constants [Chi] (MHz):']
    assert len(hits) == 1
    atom_6 = raw.index('6  N(14)', hits[0])
    assert tuple(raw[atom_6 + k] for k in (1, 2, 3)) == (
        'aa=    -1.2932   ba=     0.6251   ca=     1.8700',
        'ab=     0.6251   bb=     1.7170   cb=    -2.3127',
        'ac=     1.8700   bc=    -2.3127   cc=    -0.4238',
    )

    rotation = raw.index('Rotation matrix to Principal Axis frame:')
    assert tuple(raw[rotation + k] for k in (2, 3, 4)) == (
        '1   0.999252D+00  0.381891D-01 -0.606942D-02',
        '2  -0.383686D-01  0.998722D+00 -0.328875D-01',
        '3   0.480572D-02  0.330958D-01  0.999441D+00',
    )


def test_pickett_tensors_are_rotated_into_the_standard_orientation(methylaziridine_props):
    """The Pickett tensors are rotated into the standard orientation, on the only log that carries one.

    Gaussian prints the ``output=pickett`` tensors in the principal axis frame of
    the inertia tensor; everything else in ``props`` is in the standard
    orientation. gparse rotates them as the .m does, ``1e6*abc_rot*T*abc_rot'``, so:

    - the eigenvalues are unchanged, as a similarity transform requires;
    - the tensor MOVES -- by 0.13 MHz here, 5.7% of its largest element -- which
      a bare ``*1e6`` would get wrong;
    - it agrees with the rotation Gaussian itself printed, to the precision of
      that matrix's four decimals.
    """
    nqi = methylaziridine_props['nqi']
    assert len(nqi) == 11
    assert [i for i, tensor in enumerate(nqi) if np.max(np.abs(tensor)) > 0.0] == [5]

    tensor = nqi[5]
    np.testing.assert_allclose(tensor, tensor.T, rtol=0.0, atol=1e-9)
    assert abs(np.trace(tensor)) < 1e-6

    # A similarity transform preserves the spectrum, in Hz after the 1e6 scaling
    np.testing.assert_allclose(
        np.sort(np.linalg.eigvalsh(tensor)),
        np.sort(np.linalg.eigvalsh(1e6 * MAZ_CHI_ATOM_6)),
        rtol=1e-12,
        atol=0.0,
    )

    # ... and it is not the identity: the tensor really did move
    assert np.max(np.abs(tensor - 1e6 * MAZ_CHI_ATOM_6)) > 1e5

    # Against Gaussian's own printed rotation, forwards and as a round trip
    expected = 1e6 * MAZ_PRINTED_ROTATION @ MAZ_CHI_ATOM_6 @ MAZ_PRINTED_ROTATION.T
    expected = expected - np.eye(3) * np.trace(expected) / 3
    assert np.max(np.abs(tensor - expected)) < 1e-5 * np.max(np.abs(tensor))
    back = MAZ_PRINTED_ROTATION.T @ tensor @ MAZ_PRINTED_ROTATION / 1e6
    np.testing.assert_allclose(back, MAZ_CHI_ATOM_6, rtol=0.0, atol=1e-5)

    # The transposed convention -- numpy's Vh used where MATLAB's V is meant --
    # is wrong by five orders of magnitude, and would be silent without this
    wrong = 1e6 * MAZ_PRINTED_ROTATION.T @ MAZ_CHI_ATOM_6 @ MAZ_PRINTED_ROTATION
    assert np.max(np.abs(tensor - (wrong - np.eye(3) * np.trace(wrong) / 3))) > 1e5


# ----------------------------------------------------------------------
# Synthetic logs, for the branches no shipped log reaches
# ----------------------------------------------------------------------

#: The 69-dash rule Gaussian draws around every coordinate table.
_RULE = ' ' + '-' * 69

#: `tmp/` at the repo root, never `/tmp`, for the reason tests/conftest.py
#: gives.
_REPO_TMP = Path(__file__).resolve().parents[3] / 'tmp'

#: A chiral five-atom molecule, so that no PROPER rotation maps its mirror image
#: onto it, with an atomic number for each centre.
_CHIRAL_GEOM = np.array(
    [
        [0.31, -0.22, 0.13],
        [1.38, -0.22, 0.13],
        [-0.05, 0.79, 0.13],
        [-0.05, -0.73, 1.00],
        [-0.05, -0.73, -0.74],
    ]
)
_CHIRAL_Z = [7, 1, 1, 1, 1]

#: A one-atom Isotropic Fermi Contact Couplings table, laid out as nitroxide.log
#: lays one out. MegaHertz is 2.802495 x Gauss exactly, so the isotropic
#: unit-column check passes and the isotropic coupling comes back as 2.0 Gauss.
_ISO_HFC_BLOCK = [
    '                          Isotropic Fermi Contact Couplings',
    '        Atom                 a.u.       MegaHertz       Gauss      10(-4) cm-1',
    '     1  N(14)              0.01000       5.60499       2.00000       1.86000',
]

#: The matching Anisotropic Spin Dipole Couplings block: principal axes along x,
#: y and z, Gauss eigenvalues -4, -2 and 6, and MegaHertz = 2.802495 x Gauss
#: again, so the anisotropic unit-column check passes too.
_ANISO_HFC_BLOCK = [
    '              Anisotropic Spin Dipole Couplings in Principal Axis System',
    ' ' + '-' * 81,
    '',
    '       Atom             a.u.   MegaHertz   Gauss  10(-4) cm-1        Axes',
    '',
    '              Baa    -0.0233   -11.20998    -4.00000    -1.045  1.0000  0.0000  0.0000',
    '     1 N(14)  Bbb    -0.0171    -5.60499    -2.00000    -0.764  0.0000  1.0000  0.0000',
    '              Bcc     0.0404    16.81497     6.00000     1.809  0.0000  0.0000  1.0000',
    '',
]


@pytest.fixture
def scratch() -> Iterator[Path]:
    """A private directory under ``tmp/`` at the repo root, for synthetic logs."""
    _REPO_TMP.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='gparse-', dir=_REPO_TMP))
    yield directory
    shutil.rmtree(directory, ignore_errors=True)


def _orientation_block(header: str, atomic_numbers, coordinates, atom_type_column: bool = True) -> list[str]:
    """One Gaussian coordinate table, laid out as the real logs lay it out.

    ``Input``/``Z-Matrix``/``Standard orientation:`` tables print six numbers per
    row -- centre, atomic number, atomic type, x, y, z -- and the ``Principal
    axis orientation:`` table prints five, with no atomic-type column. gparse
    reads both by taking the last three numbers of a row, as the .m's
    ``S((end-2):end)`` does.
    """
    lines = [
        header,
        _RULE,
        ' Center     Atomic     Atomic              Coordinates (Angstroms)',
        ' Number     Number      Type              X           Y           Z',
        _RULE,
    ]
    for atom, (number, row) in enumerate(zip(atomic_numbers, coordinates), start=1):
        if atom_type_column:
            lines.append(f'{atom:>7d}{number:>11d}{0:>14d}{row[0]:>16.6f}{row[1]:>12.6f}{row[2]:>12.6f}')
        else:
            lines.append(f'{atom:>7d}{number:>11d}{row[0]:>21.6f}{row[1]:>12.6f}{row[2]:>12.6f}')
    lines.append(_RULE)
    return lines


def _pickett_block(header: str, symbols: dict, tensors: dict) -> list[str]:
    """A Pickett ``[C]`` or ``[Chi]`` block: an atom line, then three tensor rows."""
    lines = [header]
    for atom, tensor in tensors.items():
        lines.append(f'  {atom}  {symbols[atom]}')
        for m, labels in enumerate((('aa', 'ba', 'ca'), ('ab', 'bb', 'cb'), ('ac', 'bc', 'cc'))):
            lines.append('   ' + '   '.join(f'{label}={tensor[m, j]:>12.6f}' for j, label in enumerate(labels)))
    return lines


def _rotation(alpha: float, beta: float) -> np.ndarray:
    """A proper rotation: about z by ``alpha``, then about x by ``beta``."""
    about_z = np.array([[np.cos(alpha), -np.sin(alpha), 0.0], [np.sin(alpha), np.cos(alpha), 0.0], [0.0, 0.0, 1.0]])
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(beta), -np.sin(beta)], [0.0, np.sin(beta), np.cos(beta)]])
    return about_z @ about_x


def _write_log(directory: Path, name: str, lines) -> str:
    """Write a synthetic log under ``directory`` and return its path."""
    path = directory / name
    path.write_text('\n'.join(lines) + '\n')
    return str(path)


def _pickett_log(directory: Path, name: str, header: str, tensors: dict, rotation: np.ndarray) -> dict:
    """A minimal ``output=pickett`` log whose inertial frame is a known rotation away.

    The principal axis coordinates are the mean-centred standard orientation
    rotated by ``rotation``, which is the relationship the admissibility check
    tests with ``norm(cur_geom-abc_geom*abc_rot','fro')``: row vectors satisfy
    ``cur = abc*R'``, so the fit must return ``R``.
    """
    centred = _CHIRAL_GEOM - _CHIRAL_GEOM.mean(axis=0)
    lines = [' Entering Gaussian System']
    lines += _orientation_block('                          Standard orientation:', _CHIRAL_Z, _CHIRAL_GEOM)
    lines += _orientation_block(
        '                Principal axis orientation:', _CHIRAL_Z, centred @ rotation, atom_type_column=False
    )
    lines += _pickett_block(header, {1: 'N(14)', 2: 'H(1)'}, tensors)
    lines += [' Normal termination']
    return gparse(_write_log(directory, name, lines))


def test_the_fitted_pickett_rotation_is_orthogonal_and_recovers_a_known_rotation(scratch):
    """The inertial-frame fit, against a rotation chosen in advance.

    The frame is fitted by orthogonal Procrustes, as the .m's
    ``[U,~,V]=svd(abc_geom'*cur_geom); abc_rot=V*diag([1 1 det(V*U')])*U'``
    fits it, and applied as ``1e6*abc_rot*T*abc_rot'``. Two tensors in one
    synthetic log pin the whole of that:

    - the IDENTITY comes back as ``1e6*R*I*R'``, which is ``1e6*I`` if and only
      if the fitted matrix is orthogonal, whatever the printed coordinates are;
    - a general NON-SYMMETRIC tensor comes back as ``1e6*R*T*R'`` and pins the
      fitted matrix itself. numpy's ``svd`` returns ``Vh`` where MATLAB's returns
      ``V``, and the transposed convention is wrong by 9e6 Hz here.

    That the fitted matrix is a PROPER rotation, ``det(abc_rot) = +1``, is what
    ``test_a_reflected_principal_axis_frame_is_refused`` establishes. This test
    also carries the only coverage the ``[C]`` spin-rotation branch has: no log
    in the shipped tree prints one.
    """
    rotation = _rotation(0.7, 0.4)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, rtol=1e-14, atol=0.0)
    tensor = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, 6.0], [7.0, -8.0, 9.0]])

    props = _pickett_log(
        scratch,
        'pickett_srt.log',
        ' nuclear spin - molecular rotation tensor [C] (MHz):',
        {1: np.eye(3), 2: tensor},
        rotation,
    )
    srt = props['srt']
    assert len(srt) == 5

    # R I R' = I: the fitted matrix is orthogonal
    np.testing.assert_allclose(srt[0], 1e6 * np.eye(3), rtol=0.0, atol=1e-6)

    # R T R' with the rotation itself, to the precision of the printed coordinates
    expected = 1e6 * rotation @ tensor @ rotation.T
    assert np.max(np.abs(srt[1] - expected)) < 1e-6 * np.max(np.abs(expected))

    # The two ways of getting it wrong, both far outside that
    assert np.max(np.abs(srt[1] - 1e6 * rotation.T @ tensor @ rotation)) > 1e6
    assert np.max(np.abs(srt[1] - 1e6 * tensor)) > 1e6


def test_a_reflected_principal_axis_frame_is_refused(scratch):
    """The fit is a PROPER rotation, and a mirror image is therefore refused.

    ``abc_rot=V*diag([1 1 det(V*U')])*U'`` forces ``det(abc_rot) = +1``.
    Without that factor the SVD would return an improper "rotation" that maps
    the mirrored coordinates below onto the molecule exactly, and the
    admissibility check would pass. With it, no proper rotation can map a
    chiral molecule onto its mirror image, so the check fires -- which is what
    makes the determinant factor observable.
    """
    centred = _CHIRAL_GEOM - _CHIRAL_GEOM.mean(axis=0)
    mirrored = (centred @ _rotation(0.7, 0.4)) * np.array([1.0, 1.0, -1.0])
    lines = [' Entering Gaussian System']
    lines += _orientation_block('                          Standard orientation:', _CHIRAL_Z, _CHIRAL_GEOM)
    lines += _orientation_block(
        '                Principal axis orientation:', _CHIRAL_Z, mirrored, atom_type_column=False
    )
    lines += [' Normal termination']

    path = _write_log(scratch, 'reflected.log', lines)
    with pytest.raises(ValueError, match='Gaussian import: inertial frame coordinates do not match the molecule.'):
        gparse(path)


def test_the_quadrupole_branch_removes_the_trace_and_the_spin_rotation_branch_does_not(scratch):
    """Only ``[Chi]`` is projected traceless, and only after the rotation, as in the .m."""
    rotation = _rotation(0.7, 0.4)
    tensor = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, 6.0], [7.0, -8.0, 9.0]])

    srt = _pickett_log(
        scratch, 'srt.log', ' nuclear spin - molecular rotation tensor [C] (MHz):', {2: tensor}, rotation
    )['srt'][1]
    nqi = _pickett_log(
        scratch, 'nqi.log', ' Nuclear quadrupole coupling constants [Chi] (MHz):', {2: tensor}, rotation
    )['nqi'][1]

    assert np.trace(srt) == pytest.approx(1e6 * np.trace(tensor), rel=1e-9)
    assert np.trace(nqi) == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(nqi, srt - np.eye(3) * np.trace(srt) / 3, rtol=0.0, atol=1e-6)


def test_a_pickett_block_without_a_principal_axis_orientation_fails_like_matlab(scratch):
    """The .m reads ``abc_rot`` unguarded, so gparse fails where MATLAB fails.

    ``abc_rot`` is assigned only inside the ``Principal axis orientation:``
    branch and read unconditionally in the Pickett block, so a log carrying
    ``[C]`` or ``[Chi]`` with no principal axis
    block above it dies in MATLAB with ``Unrecognized function or variable
    'abc_rot'``. Python's own ``UnboundLocalError`` is that message in Python's
    spelling. Substituting an identity rotation would silently return
    inertia-frame tensors labelled as standard-orientation ones.
    """
    lines = [' Entering Gaussian System']
    lines += _orientation_block('                          Standard orientation:', _CHIRAL_Z, _CHIRAL_GEOM)
    lines += _pickett_block(' Nuclear quadrupole coupling constants [Chi] (MHz):', {1: 'N(14)'}, {1: np.eye(3)})
    lines += [' Normal termination']

    path = _write_log(scratch, 'no_principal_axis.log', lines)
    with pytest.raises(UnboundLocalError, match='abc_rot'):
        gparse(path)


# ----------------------------------------------------------------------
# The three-way multiplicity branch
# ----------------------------------------------------------------------


def _hyperfine_log(directory: Path, name: str, multiplicity: int | None) -> list[str]:
    """A one-atom log with both hyperfine blocks, and optionally a charge line."""
    lines = [' Entering Gaussian System']
    if multiplicity is not None:
        lines.append(f' Charge =  0 Multiplicity = {multiplicity}')
    lines += _orientation_block('                          Standard orientation:', [7], [[0.0, 0.0, 0.0]])
    lines += _ISO_HFC_BLOCK + _ANISO_HFC_BLOCK + [' Normal termination']
    return _write_log(directory, name, lines)


def test_anisotropic_hyperfines_need_the_multiplicity(scratch):
    """Without the multiplicity the 2S renormalisation is undefined, so it is an error."""
    path = _hyperfine_log(scratch, 'no_multiplicity.log', None)
    with pytest.raises(ValueError, match='Gaussian import: hyperfine normalisation needs the multiplicity'):
        gparse(path)


def test_a_closed_shell_log_drops_the_hyperfine_couplings(scratch):
    """Multiplicity 1 WARNS and removes ``hfc``; it does not raise.

    ``props`` comes back without an ``hfc`` field at all, and the isotope numbers read from the
    isotropic block survive, because ``rmfield`` removes only ``hfc``.
    """
    path = _hyperfine_log(scratch, 'closed_shell.log', 1)
    with pytest.warns(UserWarning, match='Gaussian import: hyperfine couplings of a closed-shell system ignored.'):
        props = gparse(path)

    assert 'hfc' not in props
    assert props['multiplicity'] == 1.0
    assert int(props['isotopes'][0]) == 14


def test_the_dipolar_part_is_renormalised_by_2s(scratch):
    """The spin dipole couplings are divided by ``multiplicity-1``.

    Gaussian divides its isotropic Fermi contact couplings by 2S but prints the
    anisotropic spin dipole couplings without that normalisation, so the two
    blocks disagree by 2S above a doublet. The synthetic block carries Gauss
    eigenvalues -4, -2 and 6 with an isotropic coupling of 2, and principal axes
    along x, y and z, so the arithmetic is visible: at multiplicity 2 the
    eigenvalues come back as ``[-4,-2,6]+2``, and at multiplicity 3 as
    ``[-4,-2,6]/2+2``.
    """
    doublet = gparse(_hyperfine_log(scratch, 'doublet.log', 2))
    triplet = gparse(_hyperfine_log(scratch, 'triplet.log', 3))

    np.testing.assert_allclose(doublet['hfc']['iso'], [2.0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(doublet['hfc']['full']['eigvals'][0], [-2.0, 0.0, 8.0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(triplet['hfc']['full']['eigvals'][0], [0.0, 1.0, 5.0], rtol=0.0, atol=0.0)

    # The principal axes are the identity here, so the tensor is the diagonal of
    # the renormalised dipolar part plus the isotropic part on the diagonal
    np.testing.assert_allclose(triplet['hfc']['full']['eigvecs'][0], np.eye(3), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(triplet['hfc']['full']['matrix'][0], np.diag([0.0, 1.0, 5.0]), rtol=0.0, atol=1e-15)


# ----------------------------------------------------------------------
# The SCF energy field, read the way textscan's %f reads it
# ----------------------------------------------------------------------

# What MATLAB R2026a's gparse.m read from each field in an 'SCF Done:' line, through its own
# textscan, printed with num2str(energy,17): seventeen digits name one double, so the test
# compares with ==. The last two rows are fixed-point controls
MATLAB_SCF_ENERGIES = [
    ('0.286297386788E-01', '0.028629738678800001'),
    ('-0.286297386788E-01', '-0.028629738678800001'),
    ('0.286297386788e-01', '0.028629738678800001'),
    ('0.286297386788D-01', '0.028629738678800001'),
    ('0.286297386788d-01', '0.028629738678800001'),
    ('0.286297386788D+01', '2.8629738678800001'),
    ('.5E-02', '0.0050000000000000001'),
    ('5.', '5'),
    ('-5', '-5'),
    ('-0.599310478394', '-0.59931047839399998'),
    ('-559.055545375', '-559.05554537499995'),
]


@pytest.mark.parametrize('field, matlab_energy', MATLAB_SCF_ENERGIES)
def test_the_scf_energy_keeps_its_exponent(scratch, field, matlab_energy):
    """The .m reads the energy with textscan's %f, which takes an exponent, and so does gparse.

    A capture that stopped at the exponent marker would return an E-format
    energy as its mantissa alone -- ten times too large for ``E-01``, with no
    error -- and would not read a field with no digit on one side of the
    point, or with no point at all.
    """
    lines = [
        ' Entering Gaussian System',
        f' SCF Done:  E(RPM6) =  {field} A.U. after   14 cycles',
        ' Normal termination',
    ]
    props = gparse(_write_log(scratch, 'scf_energy.log', lines))

    assert props['method'] == 'RPM6'
    assert props['energy'] == float(matlab_energy)
