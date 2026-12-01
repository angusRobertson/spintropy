"""Tests for interfaces/pdb_bmrb/protein.py.

With noshift='keep', which is the default, unassigned spins are spread over -1 to 0 ppm. MATLAB's
linspace(-1, 0, 1) returns 0, where np.linspace(-1, 0, 1) returns -1, so a single unassigned spin sits at
0 ppm. The file readers and the coupling and anisotropy guesses are replaced by small stand-ins so that no
structure file is needed.

Coverage: SCOPE31-PARTIAL - this pins the placement of unassigned spins.
"""

from __future__ import annotations

import importlib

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
