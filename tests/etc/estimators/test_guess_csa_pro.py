"""Tests for etc/estimators/guess_csa_pro.py.

The amide-proton tensor of residue n is built from atoms of residue n and the
carbon of residue n-1. Each atom must be found by its label in its own residue,
so a tensor depends on the geometry and not on the order in which a PDB file
happens to list the atoms of each residue.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import guess_csa_pro

# Atom positions of one residue relative to its amide nitrogen, in angstroms
RESIDUE_TEMPLATE = {
    'N': np.array([0.0, 0.0, 0.0]),
    'H': np.array([-0.45, -0.85, 0.0]),
    'CA': np.array([1.0, 1.1, 0.3]),
    'C': np.array([2.3, 0.6, 0.5]),
}
# Shift from one residue's amide nitrogen to the next one's
RESIDUE_SHIFT = np.array([3.4, -0.1, 0.2])
RESIDUE_COUNT = 3


def _peptide(orders):
    """Three residues, each listing its atoms in the order given for it."""
    aa_nums = []
    pdb_ids = []
    coords = []
    for residue_idx, order in enumerate(orders):
        for atom_id in order:
            aa_nums.append(residue_idx + 1)
            pdb_ids.append(atom_id)
            coords.append(RESIDUE_TEMPLATE[atom_id] + residue_idx * RESIDUE_SHIFT)
    return np.array(aa_nums), pdb_ids, coords


def _tensors_by_atom(aa_nums, pdb_ids, tensors):
    """The tensors keyed by (residue number, atom label), with the empty slots dropped."""
    return {(int(aa_nums[k]), pdb_ids[k]): tensors[k] for k in range(len(pdb_ids)) if tensors[k] is not None}


SAME_ORDER = [['N', 'H', 'CA', 'C']] * RESIDUE_COUNT
# Residue 2 lists C and N at positions that residue 1 and residue 3 use for other atoms
DIFFERENT_ORDER = [['N', 'H', 'CA', 'C'], ['C', 'H', 'N', 'CA'], ['CA', 'N', 'C', 'H']]


class TestTheTensorsDoNotDependOnAtomOrder:
    """The same geometry, listed in a different order, gives the same tensors."""

    @pytest.mark.parametrize('nh_csa', ['tcb', 'bax', 'pol'])
    def test_reordering_the_atoms_of_a_residue_changes_no_tensor(self, nh_csa):
        aa_nums, pdb_ids, coords = _peptide(SAME_ORDER)
        reference = _tensors_by_atom(aa_nums, pdb_ids, guess_csa_pro(aa_nums, pdb_ids, coords, {'nh_csa': nh_csa}))
        aa_nums, pdb_ids, coords = _peptide(DIFFERENT_ORDER)
        shuffled = _tensors_by_atom(aa_nums, pdb_ids, guess_csa_pro(aa_nums, pdb_ids, coords, {'nh_csa': nh_csa}))
        assert set(reference) == set(shuffled)
        # The nitrogen, carbonyl and amide proton tensors of this peptide are all present
        assert {(2, 'H'), (3, 'H'), (2, 'N'), (3, 'N'), (1, 'C'), (2, 'C')} <= set(shuffled)
        for key in reference:
            assert np.allclose(reference[key], shuffled[key], rtol=0, atol=1e-12), key

    def test_the_amide_proton_tensor_of_residue_two_uses_the_carbon_of_residue_one(self):
        aa_nums, pdb_ids, coords = _peptide(DIFFERENT_ORDER)
        tensors = _tensors_by_atom(aa_nums, pdb_ids, guess_csa_pro(aa_nums, pdb_ids, coords, {'nh_csa': 'tcb'}))

        # The axes written out from the geometry, with no reference to list positions
        shift = RESIDUE_SHIFT
        nitrogen = RESIDUE_TEMPLATE['N'] + shift
        hydrogen = RESIDUE_TEMPLATE['H'] + shift
        alpha_carbon = RESIDUE_TEMPLATE['CA'] + shift
        previous_carbon = RESIDUE_TEMPLATE['C']
        yy_axis = (hydrogen - alpha_carbon) / np.linalg.norm(hydrogen - alpha_carbon)
        xx_axis = np.cross(nitrogen - alpha_carbon, nitrogen - previous_carbon)
        xx_axis = xx_axis / np.linalg.norm(xx_axis)
        zz_axis = np.cross(xx_axis, yy_axis)
        zz_axis = zz_axis / np.linalg.norm(zz_axis)
        axes = np.column_stack([xx_axis, yy_axis, zz_axis])
        expected = axes @ np.diag([7.0, 0.0, -7.0]) @ axes.T
        assert np.allclose(tensors[(2, 'H')], expected, rtol=0, atol=1e-12)


class TestTheOptions:
    """The default stays in guess_csa_pro.m's own copy, and its grumbler refuses a bad choice up front."""

    @staticmethod
    def _backbone_without_protons():
        """A backbone with no amide proton: no branch that reads nh_csa is reached."""
        aa_nums, pdb_ids, coords = _peptide([list(RESIDUE_TEMPLATE)] * 3)
        kept = [n for n, atom_id in enumerate(pdb_ids) if atom_id != 'H']
        return aa_nums[kept], [pdb_ids[n] for n in kept], [coords[n] for n in kept]

    def test_the_callers_dict_gets_no_default(self):
        aa_nums, pdb_ids, coords = _peptide([list(RESIDUE_TEMPLATE)] * 3)
        options = {'pdb_mol': 1}
        guess_csa_pro(aa_nums, pdb_ids, coords, options)
        assert options == {'pdb_mol': 1}

    def test_the_default_is_the_tcb_table(self):
        aa_nums, pdb_ids, coords = _peptide([list(RESIDUE_TEMPLATE)] * 3)
        by_default = guess_csa_pro(aa_nums, pdb_ids, coords, {})
        passed_in = guess_csa_pro(aa_nums, pdb_ids, coords, {'nh_csa': 'tcb'})
        for first, second in zip(by_default, passed_in):
            assert (first is None and second is None) or np.array_equal(first, second)

    @pytest.mark.parametrize('nh_csa', ['TCB', 'xyz', 5, None])
    def test_a_bad_choice_is_refused_before_any_residue_is_read(self, nh_csa):
        """R2025b, on this backbone with 'TCB' and with 5: options.nh_csa must be 'tcb', 'bax', or 'pol'."""
        aa_nums, pdb_ids, coords = self._backbone_without_protons()
        with pytest.raises(ValueError, match='must be .tcb., .bax., or .pol.'):
            guess_csa_pro(aa_nums, pdb_ids, coords, {'nh_csa': nh_csa})

    @pytest.mark.parametrize('nh_csa', ['tcb', 'bax', 'pol'])
    def test_the_three_choices_of_the_m_all_pass_the_check(self, nh_csa):
        """The grumbler refuses nothing guess_csa_pro.m takes, and each choice gets a carbonyl tensor."""
        aa_nums, pdb_ids, coords = self._backbone_without_protons()
        tensors = guess_csa_pro(aa_nums, pdb_ids, coords, {'nh_csa': nh_csa})
        assert any(tensor is not None for tensor in tensors)
