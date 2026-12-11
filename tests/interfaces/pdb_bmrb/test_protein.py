"""Tests for interfaces/pdb_bmrb/protein.py.

With noshift='keep', which is the default, unassigned spins are spread over -1 to 0 ppm. MATLAB's
linspace(-1, 0, 1) returns 0, where np.linspace(-1, 0, 1) returns -1, so a single unassigned spin sits at
0 ppm. The file readers and the coupling and anisotropy guesses are replaced by small stand-ins so that no
structure file is needed.

With options['csa_file'] the anisotropies come from an AFNMR table. A two-residue model with its own
assignments and tables, written to a temporary folder, covers the import: every table and every spelling of
a number tried here was also put through protein.m in MATLAB R2025b, and the expected outcome is what MATLAB
answered. The two shipped tables are checked against a plain reading of their text.

Coverage: SCOPE31-PARTIAL - this pins the placement of unassigned spins, the handling of a numeric
selection, and the CSA table import.
"""

from __future__ import annotations

import importlib
import math
import os
import warnings

import numpy as np
import pytest

from spintropy.demodata import demodata_path

protein_module = importlib.import_module('spintropy.interfaces.pdb_bmrb.protein')


@pytest.fixture
def alanine_with_assignments(monkeypatch):
    """One alanine whose CA, HA and H atoms are in the PDB model, and a BMRB table assigning the named ones."""

    def install(assigned_atoms):
        shifts = {'CA': 55.0, 'HA': 4.2, 'H': 8.1}

        def fake_read_pdb_pro(pdb_file, pdb_mol):
            coords = [np.zeros(3), np.ones(3), 2 * np.ones(3)]
            return [1, 1, 1], ['ALA', 'ALA', 'ALA'], ['CA', 'HA', 'H'], coords, [1, 2, 3]

        def fake_read_bmrb(bmrb_file):
            return (
                [1] * len(assigned_atoms),
                ['ALA'] * len(assigned_atoms),
                list(assigned_atoms),
                [shifts[atom] for atom in assigned_atoms],
            )

        monkeypatch.setattr(protein_module, 'read_pdb_pro', fake_read_pdb_pro)
        monkeypatch.setattr(protein_module, 'read_bmrb', fake_read_bmrb)
        monkeypatch.setattr(protein_module, 'guess_j_pro', lambda *args: [[None] * 3 for _ in range(3)])
        monkeypatch.setattr(protein_module, 'guess_csa_pro', lambda *args: [None] * 3)

    return install


class TestUnassignedSpinPlacement:
    """Unassigned spins fill the -1 to 0 ppm ramp, the last of them at 0 ppm."""

    def test_one_unassigned_spin_is_placed_at_zero_ppm_by_default(self, alanine_with_assignments):
        alanine_with_assignments(['CA', 'HA'])
        _, inter, _ = protein_module.protein('x.pdb', 'x.bmrb')
        assert inter['zeeman']['scalar'] == [55.0, 4.2, 0.0]

    def test_one_unassigned_spin_is_placed_at_zero_ppm_when_keep_is_given(self, alanine_with_assignments):
        alanine_with_assignments(['CA', 'HA'])
        options = {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep'}
        _, inter, _ = protein_module.protein('x.pdb', 'x.bmrb', options)
        assert inter['zeeman']['scalar'] == [55.0, 4.2, 0.0]

    def test_two_unassigned_spins_span_the_ramp(self, alanine_with_assignments):
        alanine_with_assignments(['CA'])
        _, inter, _ = protein_module.protein('x.pdb', 'x.bmrb')
        assert inter['zeeman']['scalar'] == [55.0, -1.0, 0.0]

    def test_the_message_names_zero_ppm(self, alanine_with_assignments, capsys):
        alanine_with_assignments(['CA', 'HA'])
        protein_module.protein('x.pdb', 'x.bmrb')
        assert 'the spin is placed at 0 ppm.' in capsys.readouterr().err


class TestTheCallersOptions:
    """protein.m adds its default to its own copy of the structure."""

    def test_the_callers_dict_gets_no_default(self, alanine_with_assignments):
        alanine_with_assignments(['CA', 'HA', 'H'])
        options = {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep'}
        protein_module.protein('x.pdb', 'x.bmrb', options)
        assert options == {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep'}

    def test_the_selection_stays_as_the_caller_spelled_it(self, alanine_with_assignments):
        alanine_with_assignments(['CA', 'HA', 'H'])
        options = {'select': 1, 'pdb_mol': 1, 'noshift': 'keep'}
        protein_module.protein('x.pdb', 'x.bmrb', options)
        assert options['select'] == 1


class TestAScalarOrTupleSelect:
    """A MATLAB scalar is a 1-by-1 array: a bare serial number and a tuple spell what a list spells."""

    @pytest.mark.parametrize('select', [1, 1.0, np.int64(1), np.float64(1.0), (1,)], ids=repr)
    def test_one_serial_number_selects_what_a_list_of_one_selects(self, alanine_with_assignments, select):
        alanine_with_assignments(['CA', 'HA', 'H'])
        options = {'select': [1], 'pdb_mol': 1, 'noshift': 'keep'}
        expected_sys, expected_inter, _ = protein_module.protein('x.pdb', 'x.bmrb', options)
        options = {'select': select, 'pdb_mol': 1, 'noshift': 'keep'}
        sys_out, inter, _ = protein_module.protein('x.pdb', 'x.bmrb', options)
        assert sys_out['isotopes'] == expected_sys['isotopes'] == ['13C']
        assert inter['zeeman']['scalar'] == expected_inter['zeeman']['scalar']

    def test_one_serial_number_of_1d3z_gives_matlabs_answer(self):
        """R2025b, options.select=8 on upstream's 1D3Z: one 13C, labelled CE, at 17.86 ppm."""
        options = {'select': 8, 'pdb_mol': 1, 'noshift': 'keep'}
        pdb_file = demodata_path('pdb', '1D3Z.pdb')
        bmrb_file = demodata_path('bmrb', '1D3Z.bmrb')
        sys_out, inter, _ = protein_module.protein(pdb_file, bmrb_file, options)
        assert sys_out['isotopes'] == ['13C']
        assert sys_out['labels'][0].split(':')[-1] == 'CE'
        assert inter['zeeman']['scalar'] == [17.86]

    def test_a_tuple_selects_what_a_list_selects(self, alanine_with_assignments):
        alanine_with_assignments(['CA', 'HA', 'H'])
        options = {'select': (1, 3), 'pdb_mol': 1, 'noshift': 'keep'}
        sys_out, inter, _ = protein_module.protein('x.pdb', 'x.bmrb', options)
        assert sys_out['isotopes'] == ['13C', '1H']
        assert inter['zeeman']['scalar'] == [55.0, 8.1]

    @pytest.mark.parametrize('select', [True, np.True_], ids=repr)
    def test_a_logical_is_refused(self, alanine_with_assignments, select):
        """R2025b, options.select=true: invalid value for options.select, please refer to the manual."""
        alanine_with_assignments(['CA', 'HA', 'H'])
        with pytest.raises(ValueError, match='invalid value for options'):
            protein_module.protein('x.pdb', 'x.bmrb', {'select': select, 'pdb_mol': 1, 'noshift': 'keep'})

    @pytest.mark.parametrize('select', [0, -1, 1.5, float('nan')], ids=repr)
    def test_a_number_that_is_no_serial_number_is_refused(self, alanine_with_assignments, select):
        alanine_with_assignments(['CA', 'HA', 'H'])
        with pytest.raises(ValueError, match='non-empty array of positive integer'):
            protein_module.protein('x.pdb', 'x.bmrb', {'select': select, 'pdb_mol': 1, 'noshift': 'keep'})

    @pytest.mark.parametrize('select', [8.0, np.int32(8), (8,), (8.0,)], ids=repr)
    def test_every_spelling_of_one_serial_number_gives_matlabs_answer_on_1d3z(self, select):
        """R2025b, options.select=8 and [8] on upstream's 1D3Z: one 13C at 17.86 ppm."""
        options = {'select': select, 'pdb_mol': 1, 'noshift': 'keep'}
        pdb_file = demodata_path('pdb', '1D3Z.pdb')
        bmrb_file = demodata_path('bmrb', '1D3Z.bmrb')
        sys_out, inter, _ = protein_module.protein(pdb_file, bmrb_file, options)
        assert sys_out['isotopes'] == ['13C']
        assert inter['zeeman']['scalar'] == [17.86]

    def test_the_whole_import_leaves_the_callers_dict_as_it_was(self):
        """On real files, neither protein nor guess_csa_pro plants a default in the caller's dict."""
        options = {'pdb_mol': 1, 'noshift': 'delete', 'select': 'backbone-minimal'}
        protein_module.protein(demodata_path('pdb', '1D3Z.pdb'), demodata_path('bmrb', '1D3Z.bmrb'), options)
        assert options == {'pdb_mol': 1, 'noshift': 'delete', 'select': 'backbone-minimal'}


class TestNumericSelectOfAnyShape:
    """setdiff and ismember read a numeric options.select as A(:), so its shape does not matter."""

    @pytest.mark.parametrize(
        'select',
        [
            [1, 3],
            np.array([1, 3]),
            np.array([[1], [3]]),
            [[1], [3]],
            np.array([[1, 3]]),
            np.array([[1, 3], [1, 3]]),
            [[1, 3], [3, 1]],
        ],
    )
    def test_every_shape_selects_the_same_atoms(self, alanine_with_assignments, select):
        alanine_with_assignments(['CA', 'HA', 'H'])
        options = {'select': select, 'pdb_mol': 1, 'noshift': 'keep'}
        sys_out, inter, _ = protein_module.protein('x.pdb', 'x.bmrb', options)
        assert sys_out['isotopes'] == ['13C', '1H']
        assert inter['zeeman']['scalar'] == [55.0, 8.1]

    @pytest.mark.parametrize('select', [np.array([[1], [99]]), [[1], [99]], np.array([[1, 99], [98, 3]])])
    def test_an_absent_serial_number_is_refused_in_every_shape(self, alanine_with_assignments, select):
        """MATLAB R2025b, on [1;999999]: PDB serial numbers not found in the model: 999999."""
        alanine_with_assignments(['CA', 'HA', 'H'])
        with pytest.raises(ValueError, match='PDB serial numbers not found in the model: '):
            protein_module.protein('x.pdb', 'x.bmrb', {'select': select, 'pdb_mol': 1, 'noshift': 'keep'})

    def test_a_killed_serial_number_is_reported_in_every_shape(self, alanine_with_assignments, monkeypatch, capsys):
        alanine_with_assignments(['CA', 'HA', 'H'])

        def fake_read_pdb_pro(pdb_file, pdb_mol):
            coords = [np.zeros(3), np.ones(3), 2 * np.ones(3), 3 * np.ones(3)]
            return [1, 1, 1, 1], ['ALA', 'ALA', 'ALA', 'ALA'], ['CA', 'HA', 'H', 'O'], coords, [1, 2, 3, 4]

        monkeypatch.setattr(protein_module, 'read_pdb_pro', fake_read_pdb_pro)
        options = {'select': np.array([[1], [4]]), 'pdb_mol': 1, 'noshift': 'keep'}
        sys_out, _, _ = protein_module.protein('x.pdb', 'x.bmrb', options)
        assert sys_out['isotopes'] == ['13C']
        assert 'serial numbers refer to unsupported atom types, dropped: 4' in capsys.readouterr().out

    def test_the_shipped_protein_selects_as_the_m_does(self):
        """MATLAB R2025b on 1D3Z, for the row, the column and the matrix: N CA C CE at -1, 54.509, 170.54, 17.86."""
        results = []
        for select in ([1, 2, 3, 7, 8], np.array([[1], [2], [3], [7], [8]]), np.array([[1, 3, 8], [2, 7, 8]])):
            options = {'select': select, 'pdb_mol': 1, 'noshift': 'keep'}
            results.append(
                protein_module.protein(demodata_path('pdb', '1D3Z.pdb'), demodata_path('bmrb', '1D3Z.bmrb'), options)
            )
        for sys_out, inter, _ in results:
            assert [label.split(':')[-1] for label in sys_out['labels']] == ['N', 'CA', 'C', 'CE']
            assert inter['zeeman']['scalar'] == [-1.0, 54.509, 170.54, 17.86]


# A two-residue fixture: serial numbers that are not consecutive, an oxygen that is removed, the label
# CA twice and a proton without an assignment. The tensor is traceless and not symmetric, and atom k
# of the model carries k times it, so a transposed, symmetrised or misplaced tensor cannot pass
_FIXTURE_SERIALS = (10, 20, 25, 30, 40, 50, 60)
_FIXTURE_LABELS = ('CA', 'C', 'O', 'N', 'H', 'CA', 'HA2')
_FIXTURE_RESNUMS = (1, 1, 1, 2, 2, 2, 2)
_FIXTURE_COORDS = ((-1, 0, 0), (0, 0, 0), (0, -1, 0), (0, 1.3, 0), (0, 1.3, 1), (1.4, 1.3, 0), (1.4, 2.3, 0))
_FIXTURE_TENSOR = np.array([[1.0, 2.0, 3.0], [4.0, -3.0, 5.0], [6.0, 7.0, 2.0]])

# The atoms that survive the removal of the oxygen, by their position in the model, counted from one
_FIXTURE_RETAINED = (1, 2, 4, 5, 6, 7)

# Where the first block of the table sits: its header line and its three rows, counted from zero
_HEADER, _ROW_1, _ROW_2, _ROW_3 = 5, 6, 7, 8


def _fixture_pdb_lines():
    """The model, one ATOM record per atom."""
    return [
        'ATOM %d %s GLY A %d %.3f %.3f %.3f 1.00 0.00' % (serial, label, resnum, *coords)
        for serial, label, resnum, coords in zip(_FIXTURE_SERIALS, _FIXTURE_LABELS, _FIXTURE_RESNUMS, _FIXTURE_COORDS)
    ]


def _fixture_bmrb_lines():
    """Assignments for the first six atoms: atom k sits at k + 0.125 ppm."""
    return [
        '%d %d GLY %s X %.4f 0 1' % (atom, _FIXTURE_RESNUMS[atom - 1], _FIXTURE_LABELS[atom - 1], atom + 0.125)
        for atom in range(1, 7)
    ]


def _fixture_csa_lines():
    """The table: five comment lines, then one block per atom, the last atom of the model first."""
    lines = ['# canonical CSA fixture'] * 5
    for atom in range(7, 0, -1):
        lines.append(
            '%d %s GLY %d' % (_FIXTURE_SERIALS[atom - 1], _FIXTURE_LABELS[atom - 1], _FIXTURE_RESNUMS[atom - 1])
        )
        lines.extend('%12.4f %12.4f %12.4f' % tuple(atom * row) for row in _FIXTURE_TENSOR)
    return lines


def _table(lines, line_end='\n'):
    """The text of a table from its lines."""
    return line_end.join(lines) + line_end


def _edited(replacements):
    """The fixture's table with some lines replaced, given as {line number counted from zero: text}."""
    lines = _fixture_csa_lines()
    for index, text in replacements.items():
        lines[index] = text
    return _table(lines)


def _with_diagonal(first, second, third):
    """The fixture's table with the diagonal of its first block spelled as given."""
    return _edited({_ROW_1: first + ' 2 3', _ROW_2: '4 ' + second + ' 5', _ROW_3: '6 7 ' + third})


def _write_fixture(folder, csa=None, pdb_lines=None):
    """Writes the model, the assignments and, when one is given, the table; returns the three file names."""
    pdb_file = os.path.join(folder, 'fixture.pdb')
    bmrb_file = os.path.join(folder, 'fixture.bmrb')
    csa_file = os.path.join(folder, 'fixture.csa')
    with open(pdb_file, 'w', newline='') as file_handle:
        file_handle.write(_table(_fixture_pdb_lines() if pdb_lines is None else pdb_lines))
    with open(bmrb_file, 'w', newline='') as file_handle:
        file_handle.write(_table(_fixture_bmrb_lines()))
    if csa is not None:
        with open(csa_file, 'wb') as file_handle:
            file_handle.write(csa if isinstance(csa, bytes) else csa.encode('utf-8'))
    return pdb_file, bmrb_file, csa_file


# What MATLAB R2025b answered when each table below was imported: the import of the unedited table, or a refusal
_READ = 'read'
_NO_LAYOUT = 'CSA file must have five # comment lines and four-line atom blocks.'
_NO_HEADER = 'CSA atom header must contain serial name resname resnum.'
_NO_INTEGERS = 'CSA atom serial and residue numbers must be finite integers, with positive serials.'
_NO_ROW = 'CSA tensor rows must contain three finite real numbers.'
_NO_TRACE = 'CSA tensors must be traceless within four-decimal rounding.'
_NO_MATCH = 'CSA labels do not match PDB atom 60.'
_NO_NH_CSA = "options['nh_csa'] must be 'tcb', 'bax', or 'pol'."

# The first tensor element of the first block, 7, spelled in ways a number can and cannot be spelled
# fmt: off
_ROW_FIELDS = (
    ('7', _READ), ('+7', _READ), ('7.', _READ), ('7.0', _READ), ('07', _READ), ('7e0', _READ), ('7E0', _READ),
    ('.7e1', _READ), ('+.7e1', _READ), ('7.e0', _READ), ('7e+00', _READ), ('7E-0', _READ), ('.7E+1', _READ),
    ('7,', _READ), (',7', _READ), ('7,000e-3', _READ), ('7.00000000000000001', _READ),
    ('6.9999999999999999999', _READ), ('0x7', _READ), ('0X7', _READ), ('0x7.0', _READ), ('0x7.', _READ),
    ('0x7p0', _READ), ('0x7p', _READ), ('0x1Cp-2', _READ), ('0x.7p4', _READ),
    ('7,0', _NO_TRACE), ('0,007e3', _NO_TRACE), ('-7', _NO_TRACE), ('-0x7', _NO_TRACE), ('0x7p1', _NO_TRACE),
    ('7d0', _NO_ROW), ('7D0', _NO_ROW), ('7_0', _NO_ROW), ('7i', _NO_ROW), ('7j', _NO_ROW), ('7+0i', _NO_ROW),
    ('7-0i', _NO_ROW), ('0+7i', _NO_ROW), ('Inf', _NO_ROW), ('-Inf', _NO_ROW), ('inf', _NO_ROW), ('NaN', _NO_ROW),
    ('nan', _NO_ROW), ('infinity', _NO_ROW), ('--7', _NO_ROW), ('+-7', _NO_ROW), ('7e', _NO_ROW), ('7e+', _NO_ROW),
    ('7e0.5', _NO_ROW), ('1e400', _NO_ROW), ('7f0', _NO_ROW), ('(7)', _NO_ROW), ('7.0.0', _NO_ROW), ('pi', _NO_ROW),
    ('true', _NO_ROW), ("7'", _NO_ROW), ('0b111', _NO_ROW), ('0x', _NO_ROW), ('7+0', _NO_ROW), ('.', _NO_ROW),
    ('+', _NO_ROW), ('e1', _NO_ROW), ('\N{FULLWIDTH DIGIT SEVEN}', _NO_ROW), ('0x7p+', _READ), ('0x7p-', _READ),
    ('0x7g', _NO_ROW), ('7\x1c', _READ), ('\x1c7', _READ), ('7\x00', _READ),
)

# The serial number of the first block, 60, likewise
_SERIAL_FIELDS = (
    ('60', _READ), ('+60', _READ), ('60.', _READ), ('60.0', _READ), ('6e1', _READ), ('6.0e1', _READ),
    ('600e-1', _READ), ('060', _READ), ('6,0', _READ), ('59.99999999999999999', _READ), ('0x3C', _READ),
    ('0X3C', _READ), ('0x3c', _READ), ('0x3C.0', _READ), ('0x1Ep1', _READ),
    ('6d1', _NO_INTEGERS), ('60i', _NO_INTEGERS), ('60.5', _NO_INTEGERS), ('-60', _NO_INTEGERS), ('0', _NO_INTEGERS),
    ('Inf', _NO_INTEGERS), ('NaN', _NO_INTEGERS), ('6_0', _NO_INTEGERS), ('1e400', _NO_INTEGERS),
    ('60+0', _NO_INTEGERS), ('0b111100', _NO_INTEGERS), ('60+0I', _NO_INTEGERS), ('60+1i', _NO_INTEGERS),
)

# Its residue number, 2, likewise
_RESNUM_FIELDS = (
    ('2', _READ), ('2.0', _READ), ('+2', _READ), ('2e0', _READ), ('02', _READ), ('2,', _READ), ('0x2', _READ),
    ('2.5', _NO_INTEGERS), ('NaN', _NO_INTEGERS), ('2i', _NO_INTEGERS), ('3', _NO_MATCH), ('-2', _NO_MATCH),
)

# A serial or a residue number with an imaginary part of zero: MATLAB reads its real part, and the import is
# that of the unedited table. This port reads no number spelled with an imaginary unit
# DIV: f2da11c60539505a704ca0
_IMAGINARY_SERIAL_FIELDS = ('60+0i', '60-0i', '60+0j', '+60+0i', '60+0.0i', '6e1+0i', '0x3C+0i', '0i+60')
_IMAGINARY_RESNUM_FIELDS = ('2+0i', '2-0i')
# fmt: on

# The model with the serial number 50 on two of its atoms
_TWIN_SERIAL_PDB_LINES = [line.replace('ATOM 60 ', 'ATOM 50 ') for line in _fixture_pdb_lines()]


def _matlab_cases():
    """Every call that was also made in MATLAB R2025b.

    {name: (table or None, options beyond the defaults, model or None, outcome)}. The outcome is _READ where
    MATLAB returned the import of the unedited table, the message where it refused, and None where a test of
    its own holds what it returned.
    """
    lines = _fixture_csa_lines()
    base = _table(lines)
    one_end = 'GLY 2\n'
    cases = {
        # The import and what surrounds it
        'base': (base, {}, None, _READ),
        'legacy': (None, {}, None, None),
        'legacy_nh_bax': (None, {'nh_csa': 'bax'}, None, None),
        'legacy_nh_wrong': (None, {'nh_csa': 'xyz'}, None, _NO_NH_CSA),
        'nh_tcb': (base, {'nh_csa': 'tcb'}, None, None),
        'nh_bax': (base, {'nh_csa': 'bax'}, None, None),
        'nh_pol': (base, {'nh_csa': 'pol'}, None, None),
        'nh_wrong': (base, {'nh_csa': 'xyz'}, None, _NO_NH_CSA),
        'select_deuterate': (base, {'select': [40, 50], 'deuterate': ['H']}, None, None),
        'delete_without_block': (_table(lines[:5] + lines[9:]), {'noshift': 'delete'}, None, None),
        'keep_without_block': (_table(lines[:5] + lines[9:]), {}, None, 'CSA tensor missing for retained PDB atom 60.'),
        'selected_only_table': (_table(lines[:5] + lines[25:]), {'select': [10, 20]}, None, None),
        'unretained_block_mislabelled': (_edited({21: '25 XX ALA 9'}), {}, None, _READ),
        'extra_block': (_table(lines + ['999 ZZ GLY 5', '1 2 3', '4 -3 5', '6 7 2']), {}, None, _READ),
        'zero_with_an_imaginary_unit': (_edited({_ROW_1: '7 0i 21'}), {}, None, None),
        # The layout of the table
        'crlf': (_table(lines, '\r\n'), {}, None, _READ),
        'cr': (_table(lines, '\r'), {}, None, _READ),
        'no_final_line_end': ('\n'.join(lines), {}, None, _READ),
        'leading_blank_lines': ('\n \n\t\n' + base, {}, None, _READ),
        'trailing_blank_lines': (base + '\n \n\t\n', {}, None, _READ),
        'tabs': (_table(lines[:5] + [line.replace(' ', '\t') for line in lines[5:]]), {}, None, _READ),
        'trailing_spaces': (_table([line + '  ' for line in lines]), {}, None, _READ),
        'indented_header': (_edited({_HEADER: '   60 HA2 GLY 2'}), {}, None, _READ),
        'form_feed_gap': (_edited({_HEADER: '60\fHA2 GLY 2'}), {}, None, _READ),
        'vertical_tab_gap': (_edited({_HEADER: '60\vHA2 GLY 2'}), {}, None, _READ),
        'no_break_space_gap': (_edited({_HEADER: '60\xa0HA2 GLY 2'}), {}, None, _READ),
        'next_line_gap': (_edited({_HEADER: '60\x85HA2 GLY 2'}), {}, None, _READ),
        'file_separator_gap': (_edited({_HEADER: '60\x1cHA2 GLY 2'}), {}, None, _NO_HEADER),
        'no_break_space_after_header': (_edited({_HEADER: '60 HA2 GLY 2\xa0'}), {}, None, _NO_HEADER),
        'file_separator_after_header': (_edited({_HEADER: '60 HA2 GLY 2\x1c'}), {}, None, _READ),
        'latin_1_comment': (base.encode().replace(b'canonical', b'canonical\xe9', 1), {}, None, _READ),
        'trailing_form_feed': (base + '\f', {}, None, _READ),
        'trailing_file_separator': (base + '\x1c', {}, None, _READ),
        'indented_comment': (_edited({1: ' # canonical CSA fixture'}), {}, None, _NO_LAYOUT),
        'not_a_comment': (_edited({0: 'not a comment'}), {}, None, _NO_LAYOUT),
        'eight_lines': (_table(lines[:8]), {}, None, _NO_LAYOUT),
        'one_line_short': (_table(lines[:-1]), {}, None, _NO_LAYOUT),
        'blank_line_inserted': (_table(lines[:6] + [''] + lines[6:]), {}, None, _NO_LAYOUT),
        'byte_order_mark': (b'\xef\xbb\xbf' + base.encode(), {}, None, _NO_LAYOUT),
        'empty_file': ('', {}, None, _NO_LAYOUT),
        'vertical_tab_line_end': (base.replace(one_end, 'GLY 2\v', 1), {}, None, _NO_LAYOUT),
        'form_feed_line_end': (base.replace(one_end, 'GLY 2\f', 1), {}, None, _NO_LAYOUT),
        'file_separator_line_end': (base.replace(one_end, 'GLY 2\x1c', 1), {}, None, _NO_LAYOUT),
        'next_line_line_end': (base.replace(one_end, 'GLY 2\x85', 1), {}, None, _NO_LAYOUT),
        'line_separator_line_end': (base.replace(one_end, 'GLY 2\N{LINE SEPARATOR}', 1), {}, None, _NO_LAYOUT),
        'paragraph_separator_line_end': (
            base.replace(one_end, 'GLY 2\N{PARAGRAPH SEPARATOR}', 1),
            {},
            None,
            _NO_LAYOUT,
        ),
        'trailing_nul': (base + '\x00', {}, None, _NO_LAYOUT),
        'trailing_no_break_space': (base + '\xa0', {}, None, _NO_LAYOUT),
        'trailing_next_line': (base + '\x85', {}, None, _NO_LAYOUT),
        # The shape of a block
        'blank_row': (_edited({_ROW_1: ''}), {}, None, _NO_ROW),
        'blank_header': (_edited({_HEADER: ''}), {}, None, _NO_HEADER),
        'two_numbers_in_a_row': (_edited({_ROW_1: '1 2'}), {}, None, _NO_ROW),
        'four_numbers_in_a_row': (_edited({_ROW_1: '1 2 3 4'}), {}, None, _NO_ROW),
        'three_fields_in_a_header': (_edited({_HEADER: '60 HA2 GLY'}), {}, None, _NO_HEADER),
        'five_fields_in_a_header': (_edited({_HEADER: '60 HA2 GLY 2 x'}), {}, None, _NO_HEADER),
        # Labels and serial numbers
        'atom_name_in_lower_case': (_edited({_HEADER: '60 ha2 GLY 2'}), {}, None, _NO_MATCH),
        'residue_name_in_lower_case': (_edited({_HEADER: '60 HA2 gly 2'}), {}, None, _NO_MATCH),
        'another_atom_name': (_edited({_HEADER: '60 HA3 GLY 2'}), {}, None, _NO_MATCH),
        'duplicate_serial': (
            _edited({_HEADER: '50 CA GLY 2'}),
            {},
            None,
            'CSA file contains duplicate atom serial numbers.',
        ),
        'duplicate_model_serial': (
            base,
            {},
            _TWIN_SERIAL_PDB_LINES,
            'Retained PDB atoms have ambiguous duplicate serial numbers.',
        ),
        'duplicate_model_serial_not_retained': (base, {'select': [10, 20]}, _TWIN_SERIAL_PDB_LINES, None),
        # The trace
        'trace_of_one_part_in_ten_thousand': (_with_diagonal('1.0000', '2.0000', '-2.9999'), {}, None, None),
        'trace_at_the_limit_summed': (_with_diagonal('1.00015', '2', '-3'), {}, None, None),
        'trace_at_the_limit': (_with_diagonal('0.00015', '0', '0'), {}, None, None),
        'large_diagonal_small_trace': (_with_diagonal('1e15', '-1e15', '0.0002'), {}, None, None),
        'large_diagonal_quarter_trace': (_with_diagonal('1e15', '-999999999999999.75', '0'), {}, None, None),
        'trace_of_two_parts_in_ten_thousand': (_with_diagonal('1.0001', '2.0000', '-2.9999'), {}, None, _NO_TRACE),
        'trace_of_minus_two_parts_in_ten_thousand': (
            _with_diagonal('-1.0001', '-2.0000', '2.9999'),
            {},
            None,
            _NO_TRACE,
        ),
        'trace_just_over_the_limit': (_with_diagonal('0.0001500000000001', '0', '0'), {}, None, _NO_TRACE),
        'large_diagonal_half_trace': (_with_diagonal('1e15', '-999999999999999.5', '0'), {}, None, _NO_TRACE),
        # Which complaint comes first
        'bad_trace_before_a_later_bad_header': (_edited({_ROW_1: '8 14 21', 9: '50 CA GLY'}), {}, None, _NO_TRACE),
        'bad_row_before_a_duplicate_serial': (_edited({_HEADER: '50 CA GLY 2', 10: '1 2'}), {}, None, _NO_ROW),
    }

    # One case per spelling of a number
    for n, (field, outcome) in enumerate(_ROW_FIELDS):
        cases['row_field_%02d' % n] = (_edited({_ROW_1: field + ' 14 21'}), {}, None, outcome)
    for n, (field, outcome) in enumerate(_SERIAL_FIELDS):
        cases['serial_field_%02d' % n] = (_edited({_HEADER: field + ' HA2 GLY 2'}), {}, None, outcome)
    for n, (field, outcome) in enumerate(_RESNUM_FIELDS):
        cases['resnum_field_%02d' % n] = (_edited({_HEADER: '60 HA2 GLY ' + field}), {}, None, outcome)
    for n, field in enumerate(_IMAGINARY_SERIAL_FIELDS):
        cases['imaginary_serial_field_%02d' % n] = (_edited({_HEADER: field + ' HA2 GLY 2'}), {}, None, None)
    for n, field in enumerate(_IMAGINARY_RESNUM_FIELDS):
        cases['imaginary_resnum_field_%02d' % n] = (_edited({_HEADER: '60 HA2 GLY ' + field}), {}, None, None)
    return cases


def _import_fixture(folder, csa=None, extra_options=None, pdb_lines=None):
    """Writes a fixture and imports it; options['csa_file'] is set only when a table is given."""
    pdb_file, bmrb_file, csa_file = _write_fixture(str(folder), csa, pdb_lines)
    options = {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep', 'deuterate': []}
    options.update(extra_options or {})
    if csa is not None:
        options['csa_file'] = csa_file
    return protein_module.protein(pdb_file, bmrb_file, options)


def _same_import(one, other):
    """Whether two imports are the same, tensor element for tensor element."""
    (one_sys, one_inter, one_aux), (other_sys, other_inter, other_aux) = one, other
    one_tensors, other_tensors = one_inter['zeeman']['matrix'], other_inter['zeeman']['matrix']
    return (
        one_sys == other_sys
        and one_inter['zeeman']['scalar'] == other_inter['zeeman']['scalar']
        and one_inter['coupling']['scalar'] == other_inter['coupling']['scalar']
        and len(one_tensors) == len(other_tensors)
        and all(
            (a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b))
            for a, b in zip(one_tensors, other_tensors)
        )
        and all(np.array_equal(a, b) for a, b in zip(one_inter['coordinates'], other_inter['coordinates']))
        and list(one_aux['pdb_aa_num']) == list(other_aux['pdb_aa_num'])
        and one_aux['pdb_aa_typ'] == other_aux['pdb_aa_typ']
    )


def _fixture_tensors(*atoms):
    """The tensors the table holds for the named atoms of the model, counted from one."""
    return [atom * _FIXTURE_TENSOR for atom in atoms]


@pytest.fixture(scope='module')
def base_import(tmp_path_factory):
    """The import of the unedited table."""
    return _import_fixture(tmp_path_factory.mktemp('base'), _table(_fixture_csa_lines()))


@pytest.fixture
def counted_calls(monkeypatch):
    """Counts the readings of a table and the runs of the estimator, leaving both to do their work."""
    calls = {'table': 0, 'estimator': 0}
    read_csa_lines, guess_csa_pro = protein_module._read_csa_lines, protein_module.guess_csa_pro

    def counting_read_csa_lines(*args):
        calls['table'] += 1
        return read_csa_lines(*args)

    def counting_guess_csa_pro(*args):
        calls['estimator'] += 1
        return guess_csa_pro(*args)

    monkeypatch.setattr(protein_module, '_read_csa_lines', counting_read_csa_lines)
    monkeypatch.setattr(protein_module, 'guess_csa_pro', counting_guess_csa_pro)
    return calls


class TestTheTableIsReadOnlyWhenItIsNamed:
    """options['csa_file'] gates the import, and with it the estimator runs only when options['nh_csa'] is given."""

    def test_without_a_table_the_estimator_runs_and_no_table_is_read(self, tmp_path, counted_calls):
        _import_fixture(tmp_path)
        assert counted_calls == {'table': 0, 'estimator': 1}

    def test_with_a_table_it_is_read_and_the_estimator_does_not_run(self, tmp_path, counted_calls):
        _import_fixture(tmp_path, _table(_fixture_csa_lines()))
        assert counted_calls == {'table': 1, 'estimator': 0}

    def test_with_a_table_and_nh_csa_both_run(self, tmp_path, counted_calls):
        with pytest.warns(UserWarning, match='overrides imported amide N/H anisotropy'):
            _import_fixture(tmp_path, _table(_fixture_csa_lines()), {'nh_csa': 'pol'})
        assert counted_calls == {'table': 1, 'estimator': 1}

    def test_without_a_table_the_tensors_are_the_estimators(self, tmp_path):
        """R2025b on this fixture: C, N and H carry diag(70,5,-75), diag(45,80,-125) and diag(0,-7,7), the rest none."""
        _, inter, _ = _import_fixture(tmp_path)
        retained = [atom - 1 for atom in _FIXTURE_RETAINED]
        guessed = protein_module.guess_csa_pro(
            np.array([_FIXTURE_RESNUMS[n] for n in retained]),
            [_FIXTURE_LABELS[n] for n in retained],
            [np.array(_FIXTURE_COORDS[n], dtype=float) for n in retained],
            {},
        )
        tensors = inter['zeeman']['matrix']
        assert [tensor is None for tensor in tensors] == [True, False, False, False, True, True]
        for n in (1, 2, 3):
            assert np.array_equal(tensors[n], guessed[n])
        np.testing.assert_allclose(tensors[1], np.diag([70.0, 5.0, -75.0]), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(tensors[2], np.diag([45.0, 80.0, -125.0]), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(tensors[3], np.diag([0.0, -7.0, 7.0]), rtol=1e-13, atol=1e-13)

    def test_without_a_table_nh_csa_still_chooses_the_estimate(self, tmp_path):
        """R2025b, nh_csa='bax' and no table: N and H carry diag(62,46,-108) and diag(0,-6,6), and nothing warns."""
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            _, inter, _ = _import_fixture(tmp_path, None, {'nh_csa': 'bax'})
        tensors = inter['zeeman']['matrix']
        assert [tensor is None for tensor in tensors] == [True, False, False, False, True, True]
        np.testing.assert_allclose(tensors[2], np.diag([62.0, 46.0, -108.0]), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(tensors[3], np.diag([0.0, -6.0, 6.0]), rtol=1e-13, atol=1e-13)

    def test_the_callers_options_are_left_as_they_were(self, tmp_path):
        pdb_file, bmrb_file, csa_file = _write_fixture(str(tmp_path), _table(_fixture_csa_lines()))
        options = {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep', 'csa_file': csa_file}
        protein_module.protein(pdb_file, bmrb_file, options)
        assert options == {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep', 'csa_file': csa_file}


class TestTheImportedTensors:
    """Each retained atom carries the rows of the block with its serial number, as they are printed."""

    def test_every_atom_carries_the_block_of_its_own_serial_number(self, base_import):
        """R2025b: the six retained atoms carry 1, 2, 4, 5, 6 and 7 times the tensor, though the table lists 7 first."""
        sys_out, inter, aux = base_import
        assert sys_out == {
            'isotopes': ['13C', '13C', '15N', '1H', '13C', '1H'],
            'labels': ['CA', 'C', 'N', 'H', 'CA', 'HA2'],
        }
        assert list(aux['pdb_aa_num']) == [1, 1, 2, 2, 2, 2]
        assert aux['pdb_aa_typ'] == ['GLY'] * 6
        assert len(inter['zeeman']['matrix']) == 6
        for tensor, expected in zip(inter['zeeman']['matrix'], _fixture_tensors(*_FIXTURE_RETAINED)):
            assert tensor.shape == (3, 3)
            assert tensor.dtype == np.float64
            assert np.array_equal(tensor, expected)

    def test_the_shifts_and_the_spin_system_are_those_of_the_import_without_a_table(self, tmp_path, base_import):
        """R2025b: 1.125, 2.125, 4.125, 5.125 and 6.125 ppm from the assignments, and the unassigned proton at 0 ppm."""
        sys_out, inter, aux = base_import
        legacy_sys, legacy_inter, legacy_aux = _import_fixture(tmp_path)
        assert inter['zeeman']['scalar'] == [1.125, 2.125, 4.125, 5.125, 6.125, 0.0]
        assert sys_out == legacy_sys
        assert inter['zeeman']['scalar'] == legacy_inter['zeeman']['scalar']
        assert inter['coupling']['scalar'] == legacy_inter['coupling']['scalar']
        assert list(aux['pdb_aa_num']) == list(legacy_aux['pdb_aa_num'])

    def test_no_two_atoms_share_a_tensor(self, base_import):
        tensors = base_import[1]['zeeman']['matrix']
        assert len({id(tensor) for tensor in tensors}) == len(tensors)

    def test_selection_is_by_serial_number_and_deuteration_follows_the_matching(self, tmp_path):
        """R2025b, select=[40 50] and deuterate={'H'}: D and CA, 2H and 13C, with 5 and 6 times the tensor."""
        table = _table(_fixture_csa_lines())
        sys_out, inter, _ = _import_fixture(tmp_path, table, {'select': [40, 50], 'deuterate': ['H']})
        assert sys_out == {'isotopes': ['2H', '13C'], 'labels': ['D', 'CA']}
        assert inter['zeeman']['scalar'] == [5.125, 6.125]
        for tensor, expected in zip(inter['zeeman']['matrix'], _fixture_tensors(5, 6), strict=True):
            assert np.array_equal(tensor, expected)

    def test_a_deleted_atom_needs_no_block(self, tmp_path):
        """R2025b, noshift='delete' and no block for the unassigned proton: the other five atoms, as before."""
        table, options, _, _ = _matlab_cases()['delete_without_block']
        sys_out, inter, _ = _import_fixture(tmp_path, table, options)
        assert sys_out['labels'] == ['CA', 'C', 'N', 'H', 'CA']
        for tensor, expected in zip(inter['zeeman']['matrix'], _fixture_tensors(1, 2, 4, 5, 6), strict=True):
            assert np.array_equal(tensor, expected)

    def test_a_kept_atom_needs_its_block(self, tmp_path):
        """R2025b, the same table with noshift='keep': CSA tensor missing for retained PDB atom 60."""
        table, options, _, message = _matlab_cases()['keep_without_block']
        with pytest.raises(ValueError, match='^CSA tensor missing for retained PDB atom 60.$'):
            _import_fixture(tmp_path, table, options)
        assert message == 'CSA tensor missing for retained PDB atom 60.'

    def test_only_the_selected_atoms_need_blocks(self, tmp_path):
        """R2025b, select=[10 20] and a table holding those two blocks only: CA and C with 1 and 2 times the tensor."""
        table, options, _, _ = _matlab_cases()['selected_only_table']
        sys_out, inter, _ = _import_fixture(tmp_path, table, options)
        assert sys_out['labels'] == ['CA', 'C']
        for tensor, expected in zip(inter['zeeman']['matrix'], _fixture_tensors(1, 2), strict=True):
            assert np.array_equal(tensor, expected)

    def test_a_serial_number_repeated_among_atoms_that_are_not_retained_is_no_obstacle(self, tmp_path):
        """R2025b, the model with serial 50 twice and select=[10 20]: CA and C with 1 and 2 times the tensor."""
        table, options, pdb_lines, _ = _matlab_cases()['duplicate_model_serial_not_retained']
        sys_out, inter, _ = _import_fixture(tmp_path, table, options, pdb_lines)
        assert sys_out['labels'] == ['CA', 'C']
        for tensor, expected in zip(inter['zeeman']['matrix'], _fixture_tensors(1, 2), strict=True):
            assert np.array_equal(tensor, expected)

    @pytest.mark.parametrize(
        ('name', 'diagonal'),
        [
            ('trace_of_one_part_in_ten_thousand', (1.0, 2.0, -2.9999)),
            ('trace_at_the_limit_summed', (1.00015, 2.0, -3.0)),
            ('trace_at_the_limit', (0.00015, 0.0, 0.0)),
            ('large_diagonal_small_trace', (1e15, -1e15, 0.0002)),
            ('large_diagonal_quarter_trace', (1e15, -999999999999999.75, 0.0)),
        ],
    )
    def test_a_trace_within_the_limit_is_kept_as_it_is(self, tmp_path, name, diagonal):
        """R2025b accepts each of these, and the tensor keeps the trace the table gives it."""
        table, options, _, _ = _matlab_cases()[name]
        _, inter, _ = _import_fixture(tmp_path, table, options)
        expected = np.array([[diagonal[0], 2.0, 3.0], [4.0, diagonal[1], 5.0], [6.0, 7.0, diagonal[2]]])
        assert np.array_equal(inter['zeeman']['matrix'][5], expected)


class TestTheAmideOverride:
    """options['nh_csa'] beside a table puts the estimate on the amide N and H, and warns."""

    @pytest.mark.parametrize(
        ('mode', 'nitrogen', 'proton_diagonal'),
        [
            ('tcb', np.diag([45.0, 80.0, -125.0]), [0.0, -7.0, 7.0]),
            ('bax', np.diag([62.0, 46.0, -108.0]), [0.0, -6.0, 6.0]),
            ('pol', np.diag([34.7, 57.7, -92.4]), [0.44364864864864856, -7.33, 6.8863513513513519]),
        ],
    )
    def test_the_estimate_replaces_the_amide_tensors_and_nothing_else(
        self, tmp_path, base_import, mode, nitrogen, proton_diagonal
    ):
        """R2025b on this fixture, per mode: the N tensor and the diagonal of the H tensor given here."""
        with pytest.warns(UserWarning) as caught:
            sys_out, inter, _ = _import_fixture(tmp_path, _table(_fixture_csa_lines()), {'nh_csa': mode})
        assert [str(warning.message) for warning in caught] == [
            "options['nh_csa'] overrides imported amide N/H anisotropy; isotropic shifts are unchanged."
        ]
        retained = [atom - 1 for atom in _FIXTURE_RETAINED]
        guessed = protein_module.guess_csa_pro(
            np.array([_FIXTURE_RESNUMS[n] for n in retained]),
            [_FIXTURE_LABELS[n] for n in retained],
            [np.array(_FIXTURE_COORDS[n], dtype=float) for n in retained],
            {'nh_csa': mode},
        )
        tensors, base_tensors = inter['zeeman']['matrix'], base_import[1]['zeeman']['matrix']
        assert np.array_equal(tensors[2], guessed[2])
        assert np.array_equal(tensors[3], guessed[3])
        np.testing.assert_allclose(tensors[2], nitrogen, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.diag(tensors[3]), proton_diagonal, rtol=1e-13, atol=1e-13)
        for n in (0, 1, 4, 5):
            assert np.array_equal(tensors[n], base_tensors[n])
        assert sys_out == base_import[0]
        assert inter['zeeman']['scalar'] == base_import[1]['zeeman']['scalar']

    def test_a_table_alone_does_not_warn(self, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            _import_fixture(tmp_path, _table(_fixture_csa_lines()))


_CASES = _matlab_cases()


class TestWhatMatlabReadsAndRefuses:
    """Every table here went through protein.m in R2025b: the port reads those it read and refuses the rest alike."""

    @pytest.mark.parametrize('name', [name for name, case in _CASES.items() if case[3] == _READ])
    def test_a_table_that_matlab_reads_gives_the_import_of_the_unedited_table(self, tmp_path, base_import, name):
        table, options, pdb_lines, _ = _CASES[name]
        assert _same_import(_import_fixture(tmp_path, table, options, pdb_lines), base_import)

    @pytest.mark.parametrize('name', [name for name, case in _CASES.items() if case[3] not in (None, _READ)])
    def test_a_table_that_matlab_refuses_is_refused_in_its_words(self, tmp_path, name):
        table, options, pdb_lines, message = _CASES[name]
        with pytest.raises(ValueError) as refusal:
            _import_fixture(tmp_path, table, options, pdb_lines)
        assert str(refusal.value) == message

    @pytest.mark.parametrize('name', [name for name in _CASES if name.startswith('imaginary_')])
    def test_a_header_number_with_an_imaginary_unit_is_refused(self, tmp_path, name):
        """R2025b reads these ten, whose imaginary part is zero, as their real part; the port reads none of them."""
        table, options, pdb_lines, _ = _CASES[name]
        with pytest.raises(ValueError) as refusal:
            _import_fixture(tmp_path, table, options, pdb_lines)
        assert str(refusal.value) == _NO_INTEGERS

    def test_a_zero_with_an_imaginary_unit_is_refused(self, tmp_path):
        """R2025b reads 0i as a real zero, and the tensor's row as 7 0 21; the port reads no such spelling."""
        table, options, pdb_lines, _ = _CASES['zero_with_an_imaginary_unit']
        with pytest.raises(ValueError) as refusal:
            _import_fixture(tmp_path, table, options, pdb_lines)
        assert str(refusal.value) == _NO_ROW


class TestTheFileOption:
    """options['csa_file'] names an existing file, as a non-empty character string."""

    @pytest.mark.parametrize('csa_file', [17, '', None, b'fixture.csa', ['fixture.csa']], ids=repr)
    def test_a_value_that_is_no_file_name_is_refused(self, tmp_path, csa_file):
        pdb_file, bmrb_file, _ = _write_fixture(str(tmp_path), _table(_fixture_csa_lines()))
        options = {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep', 'csa_file': csa_file}
        with pytest.raises(ValueError, match=r"^options\['csa_file'\] must name an existing file"):
            protein_module.protein(pdb_file, bmrb_file, options)

    def test_an_absent_file_and_a_folder_are_refused(self, tmp_path):
        pdb_file, bmrb_file, _ = _write_fixture(str(tmp_path), _table(_fixture_csa_lines()))
        for csa_file in (os.path.join(str(tmp_path), 'absent.txt'), str(tmp_path)):
            options = {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep', 'csa_file': csa_file}
            with pytest.raises(ValueError, match=r"^options\['csa_file'\] must name an existing file"):
                protein_module.protein(pdb_file, bmrb_file, options)

    def test_the_file_option_is_checked_before_any_file_is_read(self, tmp_path):
        options = {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep', 'csa_file': os.path.join(str(tmp_path), 'no.csa')}
        with pytest.raises(ValueError, match=r"^options\['csa_file'\] must name an existing file"):
            protein_module.protein('absent.pdb', 'absent.bmrb', options)

    def test_nh_csa_is_checked_before_any_file_is_read(self):
        options = {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep', 'nh_csa': 'xyz'}
        with pytest.raises(ValueError) as refusal:
            protein_module.protein('absent.pdb', 'absent.bmrb', options)
        assert str(refusal.value) == _NO_NH_CSA

    @pytest.mark.parametrize('nh_csa', ['xyz', 'TCB', '', 1, None, ['tcb']], ids=repr)
    def test_a_wrong_nh_csa_is_refused_with_or_without_a_table(self, tmp_path, nh_csa):
        """R2025b, nh_csa='xyz', with a table and without one: options.nh_csa must be 'tcb', 'bax', or 'pol'."""
        for table in (None, _table(_fixture_csa_lines())):
            with pytest.raises(ValueError) as refusal:
                _import_fixture(tmp_path, table, {'nh_csa': nh_csa})
            assert str(refusal.value) == _NO_NH_CSA


def _table_blocks(csa_file):
    """A plain reading of a shipped table: {(atom name, residue number): (residue name, 3x3 array)}."""
    with open(csa_file) as file_handle:
        lines = file_handle.read().split('\n')[5:]
    blocks = {}
    for start in range(0, len(lines) - 3, 4):
        _, name, resname, resnum = lines[start].split()
        rows = [[float(field) for field in lines[start + row].split()] for row in (1, 2, 3)]
        blocks[(name, int(resnum))] = (resname, np.array(rows))
    return blocks


class TestTheShippedTables:
    """The two example proteins and their tables, as the examples import them."""

    def test_chosen_atoms_of_1d3z_carry_what_matlab_gives_them(self):
        """R2025b, select=[1 2 3 7 8 1231]: N, CA, C, CE of MET 1 and HA3 of GLY 76, with these tensors."""
        options = {'select': [1, 2, 3, 7, 8, 1231], 'pdb_mol': 1, 'noshift': 'keep'}
        options['csa_file'] = demodata_path('csa', '1D3Z.csa')
        sys_out, inter, aux = protein_module.protein(
            demodata_path('pdb', '1D3Z.pdb'), demodata_path('bmrb', '1D3Z.bmrb'), options
        )
        # fmt: off
        expected = [
            [[ -4.1404,  14.0635,  -6.2175], [ 10.0556,   3.9967,  -6.7499], [ -6.1944,  -7.1525,   0.1436]],
            [[-11.3084,   9.8572,  -6.0086], [ 11.9967,   4.5133,  -3.2206], [-11.3566,   5.1395,   6.7950]],
            [[ 58.4432, -23.0703,  30.0792], [-19.6380, -82.5608, -20.9049], [ 22.3836, -17.0734,  24.1177]],
            [[ 20.6061,  -9.2447,  -4.6923], [ -9.1222,  -6.7947,   8.4499], [ -3.3802,  12.1902, -13.8113]],
            [[  0.4367,   2.6376,  -0.9789], [  3.9567,  -1.0184,  -1.6334], [ -1.4834,  -2.4589,   0.5816]],
        ]
        # fmt: on
        assert sys_out['labels'] == ['N', 'CA', 'C', 'CE', 'HA3']
        assert sys_out['isotopes'] == ['15N', '13C', '13C', '13C', '1H']
        assert list(aux['pdb_aa_num']) == [1, 1, 1, 1, 76]
        assert inter['zeeman']['scalar'] == [-1.0, 54.509, 170.54, 17.86, 3.817]
        for tensor, rows in zip(inter['zeeman']['matrix'], expected, strict=True):
            assert np.array_equal(tensor, np.array(rows))

    @pytest.mark.parametrize(
        ('protein_name', 'deuterate', 'spin_count'), [('1D3Z', [], 1006), ('2N9K', 'non-Me', 697)], ids=['1D3Z', '2N9K']
    )
    def test_every_atom_carries_the_block_with_its_name_and_residue(self, protein_name, deuterate, spin_count):
        """R2025b, select='all' and noshift='delete', as the examples ask: 1006 spins of 1D3Z and 697 of 2N9K."""
        options = {'select': 'all', 'pdb_mol': 1, 'noshift': 'delete', 'deuterate': deuterate}
        options['csa_file'] = demodata_path('csa', protein_name + '.csa')
        sys_out, inter, aux = protein_module.protein(
            demodata_path('pdb', protein_name + '.pdb'), demodata_path('bmrb', protein_name + '.bmrb'), options
        )
        blocks = _table_blocks(options['csa_file'])
        assert len(sys_out['labels']) == spin_count
        assert len(inter['zeeman']['matrix']) == spin_count
        for n in range(spin_count):
            # A deuteron keeps the name of its proton, less the first letter
            atom_name = 'H' + sys_out['labels'][n][1:] if sys_out['isotopes'][n] == '2H' else sys_out['labels'][n]
            resname, tensor = blocks[(atom_name, int(aux['pdb_aa_num'][n]))]
            assert resname == aux['pdb_aa_typ'][n]
            assert np.array_equal(inter['zeeman']['matrix'][n], tensor)

    def test_without_its_table_1d3z_gets_the_estimates_alone(self):
        """R2025b, select='all', noshift='keep' and no table: 1104 spins, 885 of them without a tensor."""
        options = {'select': 'all', 'pdb_mol': 1, 'noshift': 'keep'}
        _, inter, _ = protein_module.protein(
            demodata_path('pdb', '1D3Z.pdb'), demodata_path('bmrb', '1D3Z.bmrb'), options
        )
        tensors = inter['zeeman']['matrix']
        assert len(tensors) == 1104
        assert sum(tensor is None for tensor in tensors) == 885


# What MATLAB R2025b's str2double made of each spelling: the finite real number it read
# fmt: off
_SPELLINGS_READ = (
    ('7', 7.0), ('+7', 7.0), ('7.', 7.0), ('7.0', 7.0), ('07', 7.0), ('7e0', 7.0), ('7E0', 7.0), ('.7e1', 7.0),
    ('+.7e1', 7.0), ('7.e0', 7.0), ('7e+00', 7.0), ('7E-0', 7.0), ('.7E+1', 7.0), ('7,', 7.0), (',7', 7.0),
    ('7,000e-3', 7.0), ('7.00000000000000001', 7.0), ('6.9999999999999999999', 7.0), ('0x7', 7.0), ('0X7', 7.0),
    ('0x7.0', 7.0), ('0x7.', 7.0), ('0x7p0', 7.0), ('0x7p', 7.0), ('0x1Cp-2', 7.0), ('0x.7p4', 7.0), ('7,0', 70.0),
    ('0,007e3', 7000.0), ('-7', -7.0), ('-0x7', -7.0), ('0x7p1', 14.0), ('0x7p+', 7.0), ('0x7p-', 7.0),
    ('7\x1c', 7.0), ('\x1c7', 7.0), ('7\x00', 7.0), ('60', 60.0), ('+60', 60.0), ('60.', 60.0), ('60.0', 60.0),
    ('6e1', 60.0), ('6.0e1', 60.0), ('600e-1', 60.0), ('060', 60.0), ('6,0', 60.0), ('59.99999999999999999', 60.0),
    ('0x3C', 60.0), ('0X3C', 60.0), ('0x3c', 60.0), ('0x3C.0', 60.0), ('0x1Ep1', 60.0), ('60.5', 60.5),
    ('-60', -60.0), ('0', 0.0), ('2', 2.0), ('2.0', 2.0), ('+2', 2.0), ('2e0', 2.0), ('02', 2.0), ('2,', 2.0),
    ('0x2', 2.0), ('2.5', 2.5), ('3', 3.0), ('-2', -2.0), ('0x7F', 127.0), ('0xff', 255.0), ('+0x7', 7.0),
    ('0x7.8', 7.5), ('0x.8', 0.5), ('0x7e1', 2017.0), ('0x7p+1', 14.0), ('0x7P1', 14.0), ('0x7,0', 112.0),
    ('0x10', 16.0), ('0xA', 10.0), ('0xa', 10.0), ('0x1p-1074', 5e-324),
    ('0x1.fffffffffffffp1023', 1.7976931348623157e+308), ('0777', 777.0), ('1e1', 10.0), ('1e+1', 10.0),
    ('1e-1', 0.1), ('1E1', 10.0), ('1.5e3', 1500.0), ('1.e3', 1000.0), ('.5', 0.5), ('5.', 5.0), ('+.5', 0.5),
    ('-.5', -0.5), ('01', 1.0), ('00.5', 0.5), ('1,2,3', 123.0), (',,7', 7.0), ('7,,0', 70.0),
    ('1,2e1,0', 120000000000.0), ('1e1,0', 10000000000.0), ('1e,1', 10.0), ('+,7', 7.0), ('-,7', -7.0),
    ('1e-400', 0.0), ('4.9e-324', 5e-324), ('2.4e-324', 0.0), ('1e-320', 1e-320), ('0.1', 0.1),
    ('123456789012345678', 1.2345678901234568e+17), ('9007199254740993', 9007199254740992.0),
    ('0.30000000000000004', 0.30000000000000004), ('1.7976931348623157e308', 1.7976931348623157e+308),
    ('2.2250738585072011e-308', 2.225073858507201e-308), ('8.5', 8.5), ('-0', -0.0), ('-0.0', -0.0), ('0x7p+0', 7.0),
    ('0x7.p1', 14.0), ('7\x1f', 7.0), ('7\t', 7.0), (' 7', 7.0), ('7 ', 7.0), ('0x8p1020', 8.98846567431158e+307),
    ('0x1p-1075', 0.0), ('0x1p-1080', 0.0), ('1e308', 1e+308), ('-0x0', -0.0), ('0x0', 0.0), ('0X1P3', 8.0),
    ('0x1e3', 483.0),
)

# The spellings it read as no number, as an infinity or as a complex number
_SPELLINGS_NOT_READ = (
    '7d0', '7D0', '7_0', '7i', '7j', '7+0i', '7-0i', '0+7i', 'Inf', '-Inf', 'inf', 'NaN', 'nan', 'infinity', '--7',
    '+-7', '7e', '7e+', '7e0.5', '1e400', '7f0', '(7)', '7.0.0', 'pi', 'true', "7'", '0b111', '0x', '7+0', '.', '+',
    'e1', '\uff17', '0x7g', '6d1', '60i', '6_0', '60+0', '0b111100', '60+0I', '60+1i', '2i', '60+0i', '60-0i',
    '60+0j', '+60+0i', '60+0.0i', '6e1+0i', '0x3C+0i', '0i+60', '2+0i', '2-0i', '0xFG', '0x7s8', '0x7u8', '0B111',
    '0b', '0b12', '-0b111', '0b111s8', '00x7', '1x7', '0x7i', '0x1p1024', '0o7', '1e1.0', '1e+', ',', '1.2.3',
    '-1e400', '1.7976931348623159e308', 'INF', '+Inf', '-inf', 'Infinity', 'INFINITY', 'NAN', '+NaN', '-NaN',
    'nan(1)', 'i', 'j', '+i', '-i', '1i', '1j', '1I', '1J', 'i1', '1+i', '1-i', '1+1i', '1+1j', '1+0i', '1-0i',
    '1+0.0i', '1+0e0i', '1e1+0i', '+1+0i', '-1-0i', '1+-0i', '1++0i', '1+0', '1-1', '1+i0', '1+0*i', '1+i*0', '1*i',
    'i*1', '0+0i', 'Inf+0i', '1+Infi', '1+NaNi', 'NaN+0i', '1,0+0i', '1+0,0i', '1+0ii', '1i+1', '0i+1', '0j+1',
    '1+0x0i', '1e3i', '1.5i', '.5i', '5.i', '1+.0i', '1+0.i', '1_0', '1f', '1L', '1u', 'eps', '1/2', '2^3', '1e3d',
    '1d3', '1D3', '1e3f', '"1"', '[1]', '1;', '%1', '1%', '$1', '1e', 'e', 'E1', '-', '--1', '-+1', '+ 1', '1e 1',
    '\u0661', '1\xa0', '\u22121', '1\u2009000', '0x.p1', '0x1p+1024', '1e309',
)

# The spellings it read as a real number and this port reads as none: a zero with an imaginary unit, and a
# hexadecimal point without a digit
# DIV: f2da11c60539505a704ca0
_SPELLINGS_READ_BY_MATLAB_ALONE = (
    ('0i', 0.0), ('0j', 0.0), ('-0i', -0.0), ('+0i', 0.0), ('0.0i', 0.0), ('00i', 0.0), ('0e0i', 0.0), ('0x0i', 0.0),
    ('0*i', 0.0), ('i*0', 0.0), ('0x.', 0.0),
)
# fmt: on


class TestTheNumbersOfATable:
    """A field of the table is read as MATLAB's str2double reads it, where that is a finite real number."""

    @pytest.mark.parametrize(('field', 'value'), _SPELLINGS_READ, ids=[ascii(field) for field, _ in _SPELLINGS_READ])
    def test_a_spelling_matlab_reads_gives_the_same_double(self, field, value):
        read = protein_module._str2double(field)
        assert read == value
        assert math.copysign(1.0, read) == math.copysign(1.0, value)

    @pytest.mark.parametrize('field', _SPELLINGS_NOT_READ, ids=ascii)
    def test_a_spelling_matlab_does_not_read_as_a_finite_real_number_is_not_a_number(self, field):
        assert math.isnan(protein_module._str2double(field))

    @pytest.mark.parametrize('field', [field for field, _ in _SPELLINGS_READ_BY_MATLAB_ALONE], ids=ascii)
    def test_a_spelling_only_matlab_reads_is_not_a_number_here(self, field):
        assert math.isnan(protein_module._str2double(field))
