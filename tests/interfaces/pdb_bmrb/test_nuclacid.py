"""Tests for interfaces/pdb_bmrb/nuclacid.py.

With noshift='keep', unassigned spins are spread over -1 to 0 ppm. MATLAB's linspace(-1, 0, 1) returns 0,
where np.linspace(-1, 0, 1) returns -1, so a single unassigned spin sits at 0 ppm. The PDB reader and the
J-coupling guess are replaced by small stand-ins so that no structure file is needed.

The shift file goes through textscan(line,'%f %s %f','delimiter','\t','MultipleDelimsAsOne',1) in the .m, and
a line with an empty field is skipped. TestShiftFileLines holds MATLAB R2025b's answer for each line that
nuclacid's float reading refuses: a %f reads the front of a field, so 5.875ppm is a shift and n/a is not.

Coverage: SCOPE31-PARTIAL - this pins the placement of unassigned spins and the reading of the shift file.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from spintropy.demodata import demodata_path

nuclacid_module = importlib.import_module('spintropy.interfaces.pdb_bmrb.nuclacid')


@pytest.fixture
def three_proton_system(monkeypatch, tmp_path):
    """Three protons of residue 1, with a shift file that assigns the first only or the first two."""

    def fake_read_pdb_nuc(pdb_file):
        return [1, 1, 1], ['ADE', 'ADE', 'ADE'], ['H1', 'H2', 'H3'], [np.zeros(3), np.ones(3), 2 * np.ones(3)]

    def fake_guess_j_nuc(res_num, res_typ, atom_id, coords):
        return [[None] * 3 for _ in range(3)]

    monkeypatch.setattr(nuclacid_module, 'read_pdb_nuc', fake_read_pdb_nuc)
    monkeypatch.setattr(nuclacid_module, 'guess_j_nuc', fake_guess_j_nuc)

    def write_shifts(lines):
        shift_file = tmp_path / 'shifts.txt'
        shift_file.write_text('\n'.join(lines) + '\n')
        return str(shift_file)

    return write_shifts


class TestDeuteration:
    """The .m's cell*double goes through Spinach's @cell/mtimes, entry by entry, along the row and the column."""

    def test_the_coupling_of_a_deuterated_spin_scales_by_the_gamma_ratio(self, three_proton_system, monkeypatch):
        """On rna_noesy_theo's inputs in R2025b, GUA(1):H1's -95 Hz to its neighbour became -14.583076461181317."""

        def couplings(res_num, res_typ, atom_id, coords):
            return [[None, -95.0, None], [None, None, None], [None, None, None]]

        monkeypatch.setattr(nuclacid_module, 'guess_j_nuc', couplings)
        shift_file = three_proton_system(['1 H1 7.5', '1 H2 8.5', '1 H3 9.5'])
        sys_out, inter = nuclacid_module.nuclacid('x.pdb', shift_file, {'noshift': 'keep', 'deut_list': ['ADE:H1']})
        assert sys_out['isotopes'] == ['2H', '1H', '1H']
        np.testing.assert_allclose(inter['coupling']['scalar'][0][1], -14.583076461181317, rtol=1e-15, atol=0)
        assert inter['coupling']['scalar'][1][0] is None

    def test_a_coupling_in_the_column_scales_too(self, three_proton_system, monkeypatch):
        """Both `(n,:)` and `(:,n)` are scaled, so which spin comes first does not matter."""

        def couplings(res_num, res_typ, atom_id, coords):
            return [[None, -95.0, None], [None, None, None], [None, None, None]]

        monkeypatch.setattr(nuclacid_module, 'guess_j_nuc', couplings)
        shift_file = three_proton_system(['1 H1 7.5', '1 H2 8.5', '1 H3 9.5'])
        _, inter = nuclacid_module.nuclacid('x.pdb', shift_file, {'noshift': 'keep', 'deut_list': ['ADE:H2']})
        np.testing.assert_allclose(inter['coupling']['scalar'][0][1], -14.583076461181317, rtol=1e-15, atol=0)


class TestDeuterationOnTheShippedInputs:
    """rna_noesy_theo's inputs with deut_list={'GUA:H1'}, which MATLAB R2025b reads with no error."""

    def test_the_port_deuterates_the_spins_the_m_deuterated(self):
        """R2025b, counted from 1: these nine spins of 357; spin 9's coupling to spin 8, -95, became this number."""

        shifts = demodata_path('txt', 'example_nucleic_shifts.txt')
        options = {'noshift': 'delete', 'deut_list': ['GUA:H1']}
        sys_out, inter = nuclacid_module.nuclacid(demodata_path('pdb', 'example.pdb'), shifts, options)

        deuterated = [n + 1 for n, isotope in enumerate(sys_out['isotopes']) if isotope == '2H']
        assert len(sys_out['isotopes']) == 357
        assert deuterated == [9, 23, 34, 129, 169, 181, 250, 311, 323]
        assert sys_out['labels'][8] == 'GUA(1):H1'
        np.testing.assert_allclose(inter['coupling']['scalar'][8][7], -14.583076461181317, rtol=1e-15, atol=0)


class TestUnassignedSpinPlacement:
    """Unassigned spins fill the -1 to 0 ppm ramp, the last of them at 0 ppm."""

    def test_one_unassigned_spin_is_placed_at_zero_ppm(self, three_proton_system):
        shift_file = three_proton_system(['1 H1 7.5', '1 H2 8.5'])
        _, inter = nuclacid_module.nuclacid('x.pdb', shift_file, {'noshift': 'keep', 'deut_list': []})
        assert inter['zeeman']['scalar'] == [7.5, 8.5, 0.0]

    def test_two_unassigned_spins_span_the_ramp(self, three_proton_system):
        shift_file = three_proton_system(['1 H1 7.5'])
        _, inter = nuclacid_module.nuclacid('x.pdb', shift_file, {'noshift': 'keep', 'deut_list': []})
        assert inter['zeeman']['scalar'] == [7.5, -1.0, 0.0]

    def test_the_message_names_zero_ppm(self, three_proton_system, capsys):
        shift_file = three_proton_system(['1 H1 7.5', '1 H2 8.5'])
        nuclacid_module.nuclacid('x.pdb', shift_file, {'noshift': 'keep', 'deut_list': []})
        assert 'the spin is placed at 0 ppm.' in capsys.readouterr().out


class TestShiftFileLines:
    """Each line stands before '1\\tH2\\t8.5', so H1 reads the line's shift or stays unassigned."""

    @staticmethod
    def imported_shifts(three_proton_system, line):
        shift_file = three_proton_system([line, '1\tH2\t8.5'])
        _, inter = nuclacid_module.nuclacid('x.pdb', shift_file, {'noshift': 'keep', 'deut_list': []})
        return inter['zeeman']['scalar']

    @pytest.mark.parametrize(
        'line',
        [
            'res atom shift',
            'res\tatom\tshift',
            '# comment line here',
            'x y z w',
            'a 1 2',
            '1 H1 n/a',
            '1 H1 5.875ppm',
            '1\tH1\tn/a',
            '1\tH1\t n/a',
            '1\tH1\t+',
            '1\tH1\t-',
            '1\tH1\t.',
            '1abc\tH1\t7.5',
            '1.5abc\tH1\t7.5',
            '1.2.3\tH1\t7.5',
            '1,0\tH1\t7.5',
            '0x10\tH1\t7.5',
            'nanx\tH1\t7.5',
            'infx\tH1\t7.5',
            'infinity\tH1\t7.5',
            'nan\tH1\tn/a',
        ],
    )
    def test_a_line_with_an_empty_field_is_skipped(self, three_proton_system, line):
        assert self.imported_shifts(three_proton_system, line) == [-1.0, 8.5, 0.0]

    @pytest.mark.parametrize('line', ['nan\tH1\t7.5', 'inf\tH1\t7.5', 'inf\tH1\t5.875ppm', '5x\t7\tH1'])
    def test_a_line_whose_residue_matches_nothing_assigns_nothing(self, three_proton_system, line):
        """The .m stores these with a residue number of NaN, Inf or 5, which no atom here has."""
        assert self.imported_shifts(three_proton_system, line) == [-1.0, 8.5, 0.0]

    @pytest.mark.parametrize(
        'line, shift',
        [
            ('1\tH1\t5.875ppm', 5.875),
            ('1\tH1\t5.875%', 5.875),
            ('1\tH1\t 7.5x', 7.5),
            ('1\tH1\t7.5x8.5', 7.5),
            ('1\tH1\t5.875ppm 6.0', 5.875),
            ('1\tH1\t5.875ppm\t6.0', 5.875),
            ('1\tH1\t1d2', 100.0),
            ('1\tH1\t1D2', 100.0),
            ('1\tH1\t1e2x', 100.0),
            ('1\tH1\t1e', 1.0),
            ('1\tH1\t1e+', 1.0),
            ('1\tH1\t1d', 1.0),
            ('1\tH1\t5.875e', 5.875),
            ('1\tH1\t5-', 5.0),
            ('1\tH1\t5+', 5.0),
            ('1\tH1\t5/6', 5.0),
            ('1\tH1\t5:6', 5.0),
            ('1\tH1\t7,5', 7.0),
            ('1\tH1\t1,5,6', 1.0),
            ('1\tH1\t0x10', 0.0),
            ('1\tH1\tInfx', np.inf),
            ('1\tH1\tNaNx', np.nan),
            ('1\tH1\tnanny', np.nan),
        ],
    )
    def test_the_front_of_a_field_is_the_shift(self, three_proton_system, line, shift):
        np.testing.assert_array_equal(self.imported_shifts(three_proton_system, line), [shift, 8.5, 0.0])

    @pytest.mark.parametrize('line', ['1\tH1\t1.2.3', '1\tH1\t5-6', '1\tH1\t1e5.5', '1\tH1\tinf5'])
    def test_a_field_that_reads_as_two_numbers_raises(self, three_proton_system, line):
        """textscan makes two rows of it, and the .m cannot assign two rows to one element."""
        with pytest.raises(ValueError, match='could not read a single chemical shift'):
            self.imported_shifts(three_proton_system, line)

    @pytest.mark.parametrize('line', ['1\tH1\t5i', '1\tH1\t5j', '1\tH1\t1+2i'])
    def test_a_complex_shift_raises(self, three_proton_system, line):
        """textscan reads these as complex numbers, and nuclacid has no complex shift to give."""
        with pytest.raises(ValueError, match='could not read a single chemical shift'):
            self.imported_shifts(three_proton_system, line)

    @pytest.mark.parametrize(
        'line, shift',
        [
            ('1\tH1\t7.5', 7.5),
            ('1\tH1\t7.5\textra', 7.5),
            ('1e0\tH1\t1e1', 10.0),
            (' 1\tH1\t7.5', 7.5),
            ('1.\tH1\t2.', 2.0),
        ],
    )
    def test_a_good_line_reads_as_it_did(self, three_proton_system, line, shift):
        assert self.imported_shifts(three_proton_system, line) == [shift, 8.5, 0.0]

    def test_the_shipped_file_with_bad_lines_added_imports_the_same(self, tmp_path):
        """MATLAB R2025b on the same two files: 662 spins, equal shifts and labels, starting 124.78, 4.46, 4.327."""
        with open(demodata_path('txt', 'example_nucleic_shifts.txt')) as shift_file:
            shift_text = shift_file.read()
        bad_lines = tmp_path / 'with_bad_lines.txt'
        bad_lines.write_text("res\tatom\tshift\n1\tH1'\tn/a\nres atom shift\n" + shift_text)

        options = {'noshift': 'keep', 'deut_list': []}
        pdb_file = demodata_path('pdb', 'example.pdb')
        sys_good, inter_good = nuclacid_module.nuclacid(
            pdb_file, demodata_path('txt', 'example_nucleic_shifts.txt'), options
        )
        sys_bad, inter_bad = nuclacid_module.nuclacid(pdb_file, str(bad_lines), options)
        assert len(sys_good['isotopes']) == 662
        np.testing.assert_allclose(inter_good['zeeman']['scalar'][:3], [124.78, 4.46, 4.327], rtol=0, atol=0)
        assert inter_bad['zeeman']['scalar'] == inter_good['zeeman']['scalar']
        assert sys_bad['labels'] == sys_good['labels']
