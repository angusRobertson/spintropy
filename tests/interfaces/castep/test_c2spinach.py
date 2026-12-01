"""Parity tests for interfaces/castep/c2spinach.py.

Target: ``src/spintropy/interfaces/castep/c2spinach.py``
MATLAB: ``interfaces/castep/c2spinach.m``

Ground truth is the shipped CASTEP files under ``src/spintropy/demodata/magres/``,
read as text. Every expected number below was copied out of those files, or --
for the bond lengths and the K-couplings -- computed from copied numbers;
nothing here is taken on trust from the parser under test.

What these tests exist to pin
-----------------------------
The reader is block-aware, as Spinach's is: it keys every
``ms``/``efg``/``isc`` record to an atom by its label and index. Four things a
plausible implementation gets wrong:

- tensors keep the PRINTED component order ``xx xy xz yx yy yz zx zy zz``
  (``reshape(...,[3 3])'`` in the .m, a C-order reshape here);
- a tensor lands on the atom its record names, not on the next free slot,
  and an atom with no record gets an empty slot (None);
- a label and a three-digit index printed as one token (``ms H100``) are
  resolved against the atom list, and a token that fits two atoms is refused;
- ``isc`` records become ``k_couplings``, averaged over K(A,B) and K(B,A).

Every refusal message below was also produced verbatim by MATLAB's
``c2spinach.m`` on the same input.

``test_carbon_carbon_bond_length`` guards the coordinate columns. A column
offset can produce a plausible-looking coordinate triple, but it cannot produce
a correct interatomic distance by accident.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
import pytest

from spintropy.demodata import demodata_path
from spintropy import c2spinach

#: Repo root, derived from this file's position in the test mirror
#: (tests/interfaces/castep/test_c2spinach.py -> three levels up).
_REPO_ROOT = Path(__file__).resolve().parents[3]

#: The CASTEP file shipped with the package and used by two examples.
_GLYCINE = Path(demodata_path('magres', 'glycine.magres'))

#: The other shipped CASTEP file, read by examples/visualisation/efg_silicate.py.
#: 288 atoms, so every oxygen from O100 upwards is printed with a glued token.
_ALSILICATE = Path(demodata_path('magres', 'alsilicate.magres'))

#: The carbonate file read by the four mathies_carbonate examples; ms only.
_MHC = Path(demodata_path('magres', 'mhc.magres'))

#: The file Spinach's own oracle reads; 248 atoms, H100..H128 glued.
_PERCHLORATE = Path(demodata_path('magres', 'perchlorate.magres'))

#: Line counts in alsilicate.magres, counted from its raw text.
_AL_NATOMS = 288
_AL_MERGED = 93

#: Repo-local scratch. The project keeps scratch files out of /tmp, so the
#: synthetic-file tests are given an explicit dir= inside the repo.
_SCRATCH = _REPO_ROOT / 'tmp'

#: The magres K -> gparse units factor, 1e19 * mu_N**2 / h, as the .m spells it.
_K_FACTOR = 1e19 * (5.0507837461e-27) ** 2 / 6.62607015e-34

#: A 3x3 identity, printed as the nine numbers of a record.
_UNIT = '1 0 0 0 1 0 0 0 1'

#: Coordinates of the first four atoms, all carbons, copied verbatim from
#: the [atoms] block of glycine.magres. Columns 5, 6 and 7 of the line:
#:     atom C C 1 -1.55500000 0.33200000 5.25700000
_FIRST_FOUR_CARBONS = np.array(
    [
        [-1.55500000, 0.33200000, 5.25700000],
        [-1.05900000, 0.45000000, 3.82400000],
        [4.51100000, 3.46600000, -0.31400000],
        [4.01500000, 3.58400000, 1.11900000],
    ]
)

#: The last atom in the file:  atom O O 4 5.73600000 3.61800000 -0.48100000
_LAST_ATOM = np.array([5.73600000, 3.61800000, -0.48100000])

#: Full symbol list, in file order: 4 C, 10 H, 2 N, 4 O.
_SYMBOLS = ['C'] * 4 + ['H'] * 10 + ['N'] * 2 + ['O'] * 4

#: Row indices into std_geom for the atoms used in the bond-length tests.
#: The [atoms] block is ordered C1..C4, H1..H10, N1, N2, O1..O4.
_C1, _C2, _H4, _N1, _O1, _O2 = 0, 1, 7, 14, 16, 17

#: The nine ms elements of the first carbon, copied from
#:     ms C 1 -4.66606951 5.20775784 ... -58.84586308
#: in the printed order xx xy xz yx yy yz zx zy zz.
_MS_C1_FLAT = [
    -4.66606951,
    5.20775784,
    22.59259231,
    3.85527537,
    65.40449067,
    6.57364829,
    32.21294139,
    8.22273149,
    -58.84586308,
]

#: The nine efg elements of the first carbon, copied from
#:     efg C 1 -0.21479033 0.09154043 ... -0.21865326
_EFG_C1_FLAT = [
    -0.21479033,
    0.09154043,
    -0.01257035,
    0.09154043,
    0.43344359,
    0.05290680,
    -0.01257035,
    0.05290680,
    -0.21865326,
]

#: Number of atom / ms / efg lines in glycine.magres; all three agree.
_NATOMS = 20


@pytest.fixture(scope='module')
def props() -> dict:
    """Parse the shipped glycine file once for the whole module."""
    assert _GLYCINE.is_file(), f'demo file missing: {_GLYCINE}'
    return c2spinach(str(_GLYCINE))


def _distance(geom: np.ndarray, i: int, j: int) -> float:
    """Euclidean distance between two rows of a coordinate array, Angstrom."""
    return float(np.linalg.norm(geom[i] - geom[j]))


def _wrap(atom_lines: list[str], magres_lines: list[str]) -> list[str]:
    """A minimal file: the given records inside an [atoms] and a [magres] block."""
    return ['[atoms]', *atom_lines, '[/atoms]', '[magres]', *magres_lines, '[/magres]']


def _parse(lines: list[str]) -> dict:
    """Write the lines to a scratch .magres file under the repo tmp/ and parse it."""
    _SCRATCH.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(_SCRATCH)) as workdir:
        path = Path(workdir) / 'synthetic.magres'
        path.write_text(''.join(line + '\n' for line in lines))
        return c2spinach(str(path))


def test_natoms_and_symbols(props):
    """natoms and the symbol list come out of the [atoms] block intact."""
    assert props['natoms'] == _NATOMS
    assert props['symbols'] == _SYMBOLS
    assert props['std_geom'].shape == (_NATOMS, 3)
    assert props['filename'] == str(_GLYCINE)


def test_first_four_carbon_coordinates(props):
    """The coordinates are columns 5-7 of the atom line, not 4-6.

    A slice one column early fails it: it produces (index, x, y), so row 0
    would read (1.0, -1.555, 0.332).
    """
    np.testing.assert_allclose(props['std_geom'][:4], _FIRST_FOUR_CARBONS, rtol=0.0, atol=1e-12)


def test_last_atom_coordinates(props):
    """The final oxygen, to show the parser does not drift down the file."""
    np.testing.assert_allclose(props['std_geom'][-1], _LAST_ATOM, rtol=0.0, atol=1e-12)


def test_no_coordinate_column_is_the_atom_index(props):
    """Column 0 of std_geom is not the per-species atom index column.

    A slice one column early puts a small positive integer sequence there.
    Glycine's four carbons would carry 1.0, 2.0, 3.0, 4.0.
    """
    carbon_x = props['std_geom'][:4, 0]
    assert not np.allclose(carbon_x, [1.0, 2.0, 3.0, 4.0], rtol=0.0, atol=1e-12)


def test_carbon_carbon_bond_length(props):
    """|C1 - C2| is a textbook C-C single bond.

    This is the physically meaningful guard. Computed from the numbers
    copied into _FIRST_FOUR_CARBONS:

        d = |(-1.555, 0.332, 5.257) - (-1.059, 0.450, 3.824)|
          = sqrt(0.496^2 + 0.118^2 + 1.433^2) = 1.5209960552 A

    Reading the coordinates one column early, as (index, x, y), gives
    1.1224704896 A, shorter than a C-H bond and impossible for C-C. A column
    offset cannot satisfy an interatomic distance by accident.
    """
    reference = float(np.linalg.norm(_FIRST_FOUR_CARBONS[0] - _FIRST_FOUR_CARBONS[1]))
    measured = _distance(props['std_geom'], _C1, _C2)

    np.testing.assert_allclose(measured, reference, rtol=1e-12)
    np.testing.assert_allclose(measured, 1.5209960552, rtol=1e-9)

    # a C-C single bond is 1.45-1.60 A; 1.1225 A is outside it by a mile
    assert 1.45 < measured < 1.60, f'C1-C2 = {measured:.6f} A is not a C-C bond'

    # the second glycine molecule in the cell must give the same bond
    np.testing.assert_allclose(_distance(props['std_geom'], 2, 3), measured, rtol=1e-12)


def test_other_bond_lengths_are_chemically_sane(props):
    """C-N, C-O and C-H distances all land in their textbook bands.

    The values are measured from the parsed geometry; the bands are
    ordinary bond-length ranges, wide enough that only a correct column
    assignment can put all four inside at once.
    """
    geom = props['std_geom']

    c_n = _distance(geom, _C2, _N1)
    c_o1 = _distance(geom, _C1, _O1)
    c_o2 = _distance(geom, _C1, _O2)
    c_h = _distance(geom, _C2, _H4)

    np.testing.assert_allclose(c_n, 1.4841421765, rtol=1e-9)
    np.testing.assert_allclose(c_o1, 1.2283814554, rtol=1e-9)
    np.testing.assert_allclose(c_o2, 1.2466230385, rtol=1e-9)
    np.testing.assert_allclose(c_h, 1.0966043042, rtol=1e-9)

    assert 1.40 < c_n < 1.55, f'C2-N1 = {c_n:.6f} A is not a C-N bond'
    assert 1.20 < c_o1 < 1.35, f'C1-O1 = {c_o1:.6f} A is not a carboxyl C-O bond'
    assert 1.20 < c_o2 < 1.35, f'C1-O2 = {c_o2:.6f} A is not a carboxyl C-O bond'
    assert 1.00 < c_h < 1.15, f'C2-H4 = {c_h:.6f} A is not a C-H bond'


def test_tensor_counts_match_natoms(props):
    """One shielding tensor and one EFG tensor per atom, each 3x3."""
    assert len(props['cst']) == _NATOMS
    assert len(props['efg']) == _NATOMS
    assert len(props['cst']) == props['natoms']
    assert len(props['efg']) == props['natoms']
    assert all(t.shape == (3, 3) for t in props['cst'])
    assert all(t.shape == (3, 3) for t in props['efg'])


def test_first_shielding_tensor_is_row_major(props):
    """cst[0] keeps the printed order xx xy xz yx yy yz zx zy zz.

    The .m reads reshape(...,[3 3])', which is a C-order reshape. The
    shielding tensor is not symmetric -- xy = 5.20775784 against
    yx = 3.85527537 -- so a column-major reading (order='F') transposes it,
    and fails here.
    """
    expected = np.array(_MS_C1_FLAT).reshape(3, 3)
    np.testing.assert_allclose(props['cst'][0], expected, rtol=0.0, atol=1e-12)

    assert not np.allclose(props['cst'][0], props['cst'][0].T, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(props['cst'][0][0, 1], 5.20775784, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(props['cst'][0][1, 0], 3.85527537, rtol=0.0, atol=1e-12)


def test_first_efg_tensor(props):
    """efg[0] matches the file, is symmetric, and is traceless.

    glycine.magres prints its EFGs exactly symmetric, so this test cannot
    tell the component order apart; test_first_shielding_tensor_is_row_major
    and the perchlorate test do that.
    """
    expected = np.array(_EFG_C1_FLAT).reshape(3, 3)
    np.testing.assert_allclose(props['efg'][0], expected, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(props['efg'][0], props['efg'][0].T, rtol=0.0, atol=1e-12)

    assert abs(float(np.trace(props['efg'][0]))) < 1e-7


def test_atom_and_tensor_column_offsets_differ(props):
    """The atom line has two string columns; the ms and efg lines have one.

    Re-derived here from the raw text of the same file, independently of
    the parser, because the differing offsets within one file are what let
    a column-offset defect survive review.
    """
    lines = _GLYCINE.read_text().splitlines()

    atom_parts = next(line for line in lines if line.startswith('atom')).split()
    ms_parts = next(line for line in lines if line.startswith('ms')).split()
    efg_parts = next(line for line in lines if line.startswith('efg')).split()

    # the atom line has TWO string columns before the index
    assert atom_parts[:4] == ['atom', 'C', 'C', '1']

    # the ms and efg lines have ONE
    assert ms_parts[:3] == ['ms', 'C', '1']
    assert efg_parts[:3] == ['efg', 'C', '1']

    # coordinates: offset 4
    np.testing.assert_allclose(
        props['std_geom'][0],
        [float(x) for x in atom_parts[4:7]],
        rtol=0.0,
        atol=1e-12,
    )

    # and NOT offset 3, the column-offset defect
    assert not np.allclose(
        props['std_geom'][0],
        [float(x) for x in atom_parts[3:6]],
        rtol=0.0,
        atol=1e-12,
    )

    # tensors: offset 3, in the printed order
    np.testing.assert_allclose(
        props['cst'][0],
        np.array([float(x) for x in ms_parts[3:12]]).reshape(3, 3),
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        props['efg'][0],
        np.array([float(x) for x in efg_parts[3:12]]).reshape(3, 3),
        rtol=0.0,
        atol=1e-12,
    )


def test_symbol_comes_from_the_species_column(props):
    """props['symbols'][n] is the species column, parts[1], for every atom."""
    lines = [line for line in _GLYCINE.read_text().splitlines() if line.startswith('atom')]
    assert len(lines) == _NATOMS
    assert props['symbols'] == [line.split()[1] for line in lines]


def test_glued_label_and_index_token():
    """A three-digit index printed glued to its label, 'ms O100', lands on atom O 100.

    glycine.magres has only 20 atoms and cannot reach the glued form, so a
    minimal file is synthesised here; the real thing is exercised against
    alsilicate.magres and perchlorate.magres below.
    """
    parsed = _parse(
        _wrap(
            ['atom O O 100 1.00000000 2.00000000 3.00000000'],
            ['ms O100 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0', 'efg O100 9.0 8.0 7.0 6.0 5.0 4.0 3.0 2.0 1.0'],
        )
    )

    assert parsed['natoms'] == 1
    assert parsed['symbols'] == ['O']
    np.testing.assert_allclose(parsed['std_geom'], [[1.0, 2.0, 3.0]], rtol=0.0, atol=1e-12)

    assert len(parsed['cst']) == 1
    assert len(parsed['efg']) == 1
    np.testing.assert_allclose(parsed['cst'][0], np.arange(1.0, 10.0).reshape(3, 3), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(parsed['efg'][0], np.arange(9.0, 0.0, -1.0).reshape(3, 3), rtol=0.0, atol=1e-12)


def test_merged_tokens_in_the_shipped_silicate_file():
    """The glued form is live in alsilicate.magres, not hypothetical.

    288 atoms, 192 of them oxygen, so every oxygen from O100 upwards is
    printed with the label and index glued. 93 of the 288 ms lines and 93
    of the 288 efg lines therefore carry 11 whitespace-separated fields
    instead of 12, and both forms must be parsed from the same file. The
    99th and 100th ms lines are adjacent and show one of each.
    """
    assert _ALSILICATE.is_file(), f'demo file missing: {_ALSILICATE}'
    lines = _ALSILICATE.read_text().splitlines()

    ms_lines = [line for line in lines if line.startswith('ms')]
    efg_lines = [line for line in lines if line.startswith('efg')]
    assert len(ms_lines) == _AL_NATOMS
    assert len(efg_lines) == _AL_NATOMS
    assert sum(1 for line in ms_lines if len(line.split()) == 11) == _AL_MERGED
    assert sum(1 for line in efg_lines if len(line.split()) == 11) == _AL_MERGED

    props = c2spinach(str(_ALSILICATE))
    assert props['natoms'] == _AL_NATOMS
    assert len(props['cst']) == _AL_NATOMS
    assert len(props['efg']) == _AL_NATOMS

    # the 100th ms line is the first glued one: 'ms O100 <9 floats>'
    merged = ms_lines[99].split()
    assert merged[1] == 'O100'
    np.testing.assert_allclose(
        props['cst'][99],
        np.array([float(x) for x in merged[2:11]]).reshape(3, 3),
        rtol=0.0,
        atol=1e-12,
    )

    # its predecessor is delimited and must still be read at offset 3
    normal = ms_lines[98].split()
    assert normal[1:3] == ['O', '99']
    np.testing.assert_allclose(
        props['cst'][98],
        np.array([float(x) for x in normal[3:12]]).reshape(3, 3),
        rtol=0.0,
        atol=1e-12,
    )

    # and the same contrast on the efg block
    merged_efg = efg_lines[99].split()
    assert merged_efg[1] == 'O100'
    np.testing.assert_allclose(
        props['efg'][99],
        np.array([float(x) for x in merged_efg[2:11]]).reshape(3, 3),
        rtol=0.0,
        atol=1e-12,
    )


def test_perchlorate_glued_records_land_on_their_own_atoms():
    """'ms H100' lands on atom H 100, in the printed order, and 'ms H 99' on H 99.

    Spinach's oracle checks cst{100}(1,1) only, which passes its 1e-12
    tolerance on the eight atoms H 97 to H 104 and which a transpose does
    not move. The off-diagonal elements here tell H 99 from H100 (xy has
    opposite signs) and xy from yx.
    """
    lines = _PERCHLORATE.read_text().splitlines()
    assert sum(1 for line in lines if re.match(r'(ms|efg)\s+H1\d\d\s', line)) == 58

    atom_lines = [line.split() for line in lines if line.startswith('atom')]
    assert atom_lines[98][1:4] == ['H', 'H', '99']
    assert atom_lines[99][1:4] == ['H', 'H', '100']
    ms_h99 = next(line.split() for line in lines if line.split()[:3] == ['ms', 'H', '99'])
    ms_h100 = next(line.split() for line in lines if line.split()[:2] == ['ms', 'H100'])

    props = c2spinach(str(_PERCHLORATE))
    assert props['natoms'] == 248
    np.testing.assert_allclose(
        props['cst'][98], np.array([float(x) for x in ms_h99[3:12]]).reshape(3, 3), rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        props['cst'][99], np.array([float(x) for x in ms_h100[2:11]]).reshape(3, 3), rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(props['cst'][99][0, 1], -2.0347508045922953, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(props['cst'][99][1, 0], -1.7044606846918509, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(props['cst'][98][0, 1], 2.0347508045922953, rtol=0.0, atol=1e-12)


def test_reordered_ms_records_follow_label_and_index():
    """Atoms H, C, N with ms records in the order N, H, C.

    A reader that appends tensors in record order gives cst(1,1) = 30, 10, 20.
    Keyed by label and index, the tensors land on H, C, N as 10, 20, 30.
    """
    parsed = _parse(
        _wrap(
            ['atom H H 1 0 0 0', 'atom C C 1 1 0 0', 'atom N N 1 0 1 0'],
            ['ms N 1 30 0 0 0 30 0 0 0 30', 'ms H 1 10 0 0 0 10 0 0 0 10', 'ms C 1 20 0 0 0 20 0 0 0 20'],
        )
    )
    assert [float(tensor[0, 0]) for tensor in parsed['cst']] == [10.0, 20.0, 30.0]


def test_partial_records_leave_none_and_absent_fields():
    """An atom with no record gets an empty slot; a record type absent from the file gets no field."""
    parsed = _parse(_wrap(['atom H H 1 0 0 0', 'atom C C 1 1 0 0', 'atom N N 1 0 1 0'], ['ms C 1 1 2 3 4 5 6 7 8 9']))
    assert list(parsed) == ['filename', 'symbols', 'std_geom', 'natoms', 'cst']
    assert parsed['cst'][0] is None
    assert parsed['cst'][2] is None
    np.testing.assert_array_equal(parsed['cst'][1], np.arange(1.0, 10.0).reshape(3, 3))


def test_mhc_has_no_efg_field():
    """mhc.magres prints ms records only, so the four mathies_carbonate examples see no 'efg' field."""
    props = c2spinach(str(_MHC))
    assert props['natoms'] == 72
    assert 'efg' not in props
    assert 'k_couplings' not in props
    assert all(tensor is not None for tensor in props['cst'])


def test_isc_couplings_average_and_scale():
    """K(A,B) and K(B,A) records average into one symmetric entry in gparse units.

    Isotropic parts 3 and 6 in 10^19 T^2 J^-1 average to 4.5, times
    1e19 * mu_N^2 / h. The self-coupling record never reaches the diagonal,
    and an atom named by no record keeps a zero row.
    """
    parsed = _parse(
        _wrap(
            ['atom H H 001 0.0 0.0 0.0', 'atom C C1 1 1.0 0.0 0.0', 'atom N N 100 0.0 1.0 0.0'],
            [
                'isc C1 1 N100 3 0 0 0 3 0 0 0 3',
                'isc N100 C1 1 6 0 0 0 6 0 0 0 6',
                'isc N100 N100 1 0 0 0 1 0 0 0 1',
            ],
        )
    )
    k_couplings = parsed['k_couplings']
    assert k_couplings.shape == (3, 3)
    np.testing.assert_allclose(k_couplings[1, 2], 4.5 * _K_FACTOR, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(k_couplings[2, 1], 4.5 * _K_FACTOR, rtol=1e-12, atol=0.0)
    assert np.all(np.diag(k_couplings) == 0)
    assert np.all(k_couplings[0, :] == 0)
    assert np.all(k_couplings[:, 0] == 0)


def test_isc_isotropic_part_uses_the_diagonal():
    """Only xx, yy and zz enter the isotropic part: (1 + 2 + 3) / 3 = 2, not the first three numbers.

    The id is padded as CASTEP pads it ('ms H  1' in perchlorate.magres), so it
    must be split on runs of whitespace, as strsplit does, not on single spaces.
    """
    parsed = _parse(_wrap(['atom H H 1 0 0 0', 'atom C C 1 1 0 0'], ['isc H  1 C  1 1 7 7 7 2 7 7 7 3']))
    np.testing.assert_allclose(parsed['k_couplings'][0, 1], 2.0 * _K_FACTOR, rtol=1e-12, atol=0.0)


def test_k_couplings_field_presence():
    """Any total isc record creates the field, even a self-coupling; isc_fc and friends are not read."""
    atoms = ['atom H H 1 0 0 0', 'atom C C 1 1 0 0']

    self_only = _parse(_wrap(atoms, ['isc H 1 H 1 ' + _UNIT]))
    assert list(self_only) == ['filename', 'symbols', 'std_geom', 'natoms', 'k_couplings']
    np.testing.assert_array_equal(self_only['k_couplings'], np.zeros((2, 2)))

    contributions_only = _parse(_wrap(atoms, ['isc_fc H 1 C 1 ' + _UNIT]))
    assert 'k_couplings' not in contributions_only


def test_symbols_come_from_the_species_column_not_the_label():
    """props['symbols'] is the species; the keys that records match are built from the label.

    All shipped .magres files write the site label identically to the
    species, so none of them can tell the two columns apart; the magres
    format allows them to differ, so the choice is pinned synthetically.
    """
    atoms = ['atom Si Si7 7 1.00000000 2.00000000 3.00000000', 'atom Al AlX 1 4.00000000 5.00000000 6.00000000']

    parsed = _parse(_wrap(atoms, ['ms Si7 7 1 2 3 4 5 6 7 8 9']))
    assert parsed['symbols'] == ['Si', 'Al']
    np.testing.assert_allclose(parsed['std_geom'], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(parsed['cst'][0], np.arange(1.0, 10.0).reshape(3, 3))
    assert parsed['cst'][1] is None

    with pytest.raises(ValueError) as refusal:
        _parse(_wrap(atoms, ['ms Si 7 ' + _UNIT]))
    assert str(refusal.value) == 'tensor record does not match exactly one atom: ms Si 7 ' + _UNIT


def test_indented_commented_and_zero_padded_lines_are_read():
    """Lines are trimmed on both sides and stripped of comments before any tag or record is matched.

    One file, and MATLAB's c2spinach.m returns the same fields and tensor for it:

    - an indented block tag that carries a trailing comment still opens the block, and a
      closing tag with a comment glued to it still closes it: '#' starts a comment
      wherever it stands;
    - a tab-indented atom record and an indented ms record are both read;
    - 'ms H 01' lands on 'atom H H 001', so the record's index is canonicalised as
      well as the atom's;
    - atomic_charge, efg_local and isc_fc records are not read: the selectors take
      only atom, ms, efg and isc followed by whitespace, so the file yields one atom,
      a cst field and nothing else.
    """
    parsed = _parse(
        [
            '  [atoms] # indented tag with a comment',
            '\tatom H H 001 0 0 0',
            'atomic_charge H 1 0.5',
            '[/atoms]#glued comment',
            '[magres]',
            '  ms H 01 1 2 3 4 5 6 7 8 9',
            'efg_local H 1 ' + _UNIT,
            'isc_fc H 1 C 1 ' + _UNIT,
            '[/magres]',
        ]
    )
    assert list(parsed) == ['filename', 'symbols', 'std_geom', 'natoms', 'cst']
    assert parsed['natoms'] == 1
    assert parsed['symbols'] == ['H']
    np.testing.assert_array_equal(parsed['std_geom'], np.zeros((1, 3)))
    np.testing.assert_array_equal(parsed['cst'][0], np.arange(1.0, 10.0).reshape(3, 3))


def test_units_are_checked_only_for_known_tags_inside_the_two_blocks():
    """A units record outside [atoms]/[magres], for a tag c2spinach does not read, or with a third token, is ignored.

    The .m selects units records with the anchored pattern ^units\\s+(\\S+)\\s+(\\S+)$, so
    'units atom Bohr per_cell' is not a units record at all and its Bohr is never checked.
    """
    parsed = _parse(
        [
            '[calculation]',
            'units ms ppb',
            '[/calculation]',
            *_wrap(
                ['units lattice Bohr', 'units atom Bohr per_cell', 'atom H H 1 0 0 0'],
                ['units ms ppm', 'ms H 1 ' + _UNIT],
            ),
        ]
    )
    np.testing.assert_array_equal(parsed['cst'][0], np.eye(3))


def test_number_forms_the_pattern_admits():
    """A number may carry either sign and may start or end with its decimal point: .5, -.25, +1 and 1. are read.

    The shipped files print only 'd.d', integers and exponents, so none of them reaches
    these forms of the .m's number pattern. The tensor is not symmetric, so it also
    tells the printed order from its transpose.
    """
    parsed = _parse(_wrap(['atom H H 1 .5 -.25 +1'], ['ms H 1 .5 +.25 0 0 1. 0 0 0 +1']))
    np.testing.assert_array_equal(parsed['std_geom'], [[0.5, -0.25, 1.0]])
    np.testing.assert_array_equal(parsed['cst'][0], [[0.5, 0.25, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def test_glued_record_on_a_zero_padded_atom():
    """'ms H1' lands on 'atom H H 001': the glued key is built from the canonical index, not the printed one."""
    parsed = _parse(_wrap(['atom H H 001 0 0 0'], ['ms H1 1 2 3 4 5 6 7 8 9']))
    np.testing.assert_array_equal(parsed['cst'][0], np.arange(1.0, 10.0).reshape(3, 3))


@pytest.mark.parametrize(
    ('lines', 'message'),
    [
        # ambiguous and unmatched records
        (
            _wrap(['atom C C1 1 0 0 0', 'atom C C 11 1 0 0'], ['ms C11 ' + _UNIT]),
            'tensor record does not match exactly one atom: ms C11 ' + _UNIT,
        ),
        (
            _wrap(['atom H H 1 0 0 0'], ['ms X 9 ' + _UNIT]),
            'tensor record does not match exactly one atom: ms X 9 ' + _UNIT,
        ),
        (
            _wrap(['atom H H 1 0 0 0', 'atom C C 1 1 0 0'], ['isc H 1 Q 9 ' + _UNIT]),
            'isc record does not match exactly one atom pair: isc H 1 Q 9 ' + _UNIT,
        ),
        # two splits of one isc id each name a pair: Q5 + '5 11', and 'Q5 5' + 11
        (
            _wrap(
                ['atom Q Q 5 0 0 0', 'atom X 5 11 1 0 0', 'atom Q Q5 5 2 0 0', 'atom Y 1 1 3 0 0'],
                ['isc Q5 5 11 ' + _UNIT],
            ),
            'isc record does not match exactly one atom pair: isc Q5 5 11 ' + _UNIT,
        ),
        # a delimited index must be all digits; 1.0 is a number but not an index
        (
            _wrap(['atom H H 1 0 0 0'], ['ms H 1.0 ' + _UNIT]),
            'tensor record does not match exactly one atom: ms H 1.0 ' + _UNIT,
        ),
        # a glued token is compared with the canonical index: H001 does not name atom H 001
        (
            _wrap(['atom H H 001 0 0 0'], ['ms H001 ' + _UNIT]),
            'tensor record does not match exactly one atom: ms H001 ' + _UNIT,
        ),
        # repeated records and repeated atom keys, the second efg record glued
        (_wrap(['atom H H 1 0 0 0'], ['ms H 1 ' + _UNIT] * 2), 'repeated ms record: ms H 1 ' + _UNIT),
        (_wrap(['atom H H 1 0 0 0'], ['efg H 1 ' + _UNIT, 'efg H1 ' + _UNIT]), 'repeated efg record: efg H1 ' + _UNIT),
        (
            _wrap(['atom H H 1 0 0 0', 'atom H H 001 1 0 0'], []),
            'duplicate atom label and index pairs in the [atoms] block.',
        ),
        # malformed records
        (_wrap(['atom H H 1 0 0'], []), 'malformed atom record: atom H H 1 0 0'),
        (_wrap(['atom H H 1 nan 0 0'], []), 'malformed atom record: atom H H 1 nan 0 0'),
        (_wrap(['atom H H 1a 0 0 0'], []), 'malformed atom record: atom H H 1a 0 0 0'),
        # of two malformed atom records, the first is the one reported
        (_wrap(['atom H H 1 0 0', 'atom C C 1 x 0 0'], []), 'malformed atom record: atom H H 1 0 0'),
        (
            _wrap(['atom H H 1 0 0 0'], ['ms H 1 nan 0 0 0 1 0 0 0 1']),
            'malformed tensor record: ms H 1 nan 0 0 0 1 0 0 0 1',
        ),
        (
            _wrap(['atom H H 1 0 0 0', 'atom C C 1 1 0 0'], ['isc H 1 C 1 nan 0 0 0 1 0 0 0 1']),
            'malformed isc record: isc H 1 C 1 nan 0 0 0 1 0 0 0 1',
        ),
        # units
        (_wrap(['atom H H 1 0 0 0'], ['units ms ppb']), 'unsupported units for ms records: ppb'),
        (_wrap(['units atom Bohr', 'atom H H 1 0 0 0'], []), 'unsupported units for atom records: Bohr'),
        # units are checked before any atom record is parsed
        (_wrap(['units atom Bohr', 'atom H H 1 0 0'], []), 'unsupported units for atom records: Bohr'),
        # the comparison is case-sensitive, and against the unit of that tag only
        (_wrap(['units atom angstrom', 'atom H H 1 0 0 0'], []), 'unsupported units for atom records: angstrom'),
        (_wrap(['units atom ppm', 'atom H H 1 0 0 0'], []), 'unsupported units for atom records: ppm'),
        # records are checked one at a time in file order, so the first defect is the one reported
        (
            _wrap(['atom H H 1 0 0 0'], ['ms X 9 ' + _UNIT, 'ms H 1 nan 0 0 0 1 0 0 0 1']),
            'tensor record does not match exactly one atom: ms X 9 ' + _UNIT,
        ),
        # block structure; the line number is 1-based and counts blank lines
        (['[calculation]', 'calc_code CASTEP', '[/calculation]'], 'the file must contain exactly one [atoms] block.'),
        (
            [
                '[atoms]',
                'atom H H 1 0 0 0',
                '[/atoms]',
                '[atoms]',
                'atom C C 1 1 0 0',
                '[/atoms]',
                '[magres]',
                '[/magres]',
            ],
            'the file must contain exactly one [atoms] block.',
        ),
        (_wrap([], []), 'the [atoms] block contains no atom records.'),
        (
            [*_wrap(['atom H H 1 0 0 0'], []), '[magres]', '[/magres]'],
            'the file must contain exactly one [magres] block.',
        ),
        (
            ['[/atoms]', 'atom H H 1 0 0 0', '[/atoms]', '[magres]', '[/magres]'],
            'unexpected block tag in line 1: [/atoms]',
        ),
        (['[atoms]', '[magres]'], 'unexpected block tag in line 2: [magres]'),
        # the message quotes the line as trimmed and stripped of its comment
        (['[atoms]', 'atom H H 1 0 0 0', '  [/magres] # stray'], 'unexpected block tag in line 3: [/magres]'),
        (['[atoms]', '', 'atom H H 1 0 0 0', '', '[magres]'], 'unexpected block tag in line 5: [magres]'),
        (['[atoms]', 'atom H H 1 0 0 0', '[/atoms]', '[magres]'], 'block [magres] is never closed.'),
    ],
)
def test_refusals(lines, message):
    """Every malformed, ambiguous or unsupported file is an error with the .m's verbatim message."""
    with pytest.raises(ValueError) as refusal:
        _parse(lines)
    assert str(refusal.value) == message


def test_grumble_rejects_a_non_string_filename():
    """grumble(): 'file_name must be a character string.'"""
    with pytest.raises(ValueError, match='file_name must be a character string'):
        c2spinach(1234)


def test_grumble_rejects_a_path_object():
    """A Path is not a char array; MATLAB's ischar would reject it too."""
    with pytest.raises(ValueError, match='file_name must be a character string'):
        c2spinach(_GLYCINE)
