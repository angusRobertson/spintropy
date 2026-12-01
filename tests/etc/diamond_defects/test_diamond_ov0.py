"""Tests for src/spintropy/etc/diamond_defects/diamond_ov0.py."""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import diamond_ov0, rotmat_align, zfs2mat

# Principal values of the four resolved 13C hyperfine tensors, MHz,
# transcribed from Table 9-3 of the thesis as the .m carries them
HFC_VALS_MHZ = [[197.4, 117.3, 118.2], [17.5, 11.7, 13.0], [12.6, 8.5, 8.5], [7.4, 4.3, 4.3]]

# Zero-field splitting of the centre, Hz
ZFS_D = 2888e6


@pytest.fixture(params=['111', '110', '100'])
def system(request):
    """The spin system at each of the three reported orientations."""
    sys_, inter = diamond_ov0({'orientation': request.param})
    return request.param, sys_, inter


class TestSystemStructure:
    """The isotope list, the labels and the shape of the interaction tables."""

    def test_it_returns_the_electron_and_four_carbons(self, system):
        _, sys_, _ = system
        assert sys_['isotopes'] == ['E3', '13C', '13C', '13C', '13C']

    def test_it_labels_the_centre_and_the_four_shells(self, system):
        _, sys_, _ = system
        assert sys_['labels'] == ['OV0', 'C_a', 'C_g', 'C_l', 'C_c']

    def test_the_interaction_tables_are_sized_by_the_isotope_count(self, system):
        _, _, inter = system
        assert len(inter['zeeman']['matrix']) == 5
        assert len(inter['coupling']['matrix']) == 5
        assert all(len(row) == 5 for row in inter['coupling']['matrix'])

    def test_only_the_electron_carries_a_zeeman_tensor(self, system):
        _, _, inter = system
        assert inter['zeeman']['matrix'][0] is not None
        assert inter['zeeman']['matrix'][1:] == [None] * 4

    def test_only_the_electron_row_carries_couplings(self, system):
        _, _, inter = system
        matrix = inter['coupling']['matrix']
        assert all(matrix[0][n] is not None for n in range(5))
        for row in range(1, 5):
            assert matrix[row] == [None] * 5


class TestElectronTensors:
    """The axial g-tensor and the zero-field splitting."""

    def test_the_g_tensor_keeps_its_principal_values(self, system):
        _, _, inter = system
        g_matrix = inter['zeeman']['matrix'][0]
        assert np.allclose(np.sort(np.linalg.eigvalsh(g_matrix)), [2.0025, 2.0025, 2.0029])

    def test_the_g_tensor_is_symmetric(self, system):
        _, _, inter = system
        g_matrix = inter['zeeman']['matrix'][0]
        assert np.allclose(g_matrix, g_matrix.T)

    def test_the_zfs_keeps_the_eigenvalues_of_an_axial_d(self, system):
        _, _, inter = system
        zfs = inter['coupling']['matrix'][0][0]
        assert np.allclose(np.sort(np.linalg.eigvalsh(zfs)), np.sort(np.linalg.eigvalsh(zfs2mat(ZFS_D, 0, 0, 0, 0))))

    def test_the_zfs_is_traceless(self, system):
        _, _, inter = system
        assert np.trace(inter['coupling']['matrix'][0][0]) == pytest.approx(0.0, abs=1e-3)

    def test_the_trigonal_axis_lies_along_the_field_in_the_111_orientation(self):
        # rotmat_align takes [1 1 1] onto [0 0 1], and the trigonal frame's
        # third column is [1 1 1]/sqrt(3), so both axial tensors go diagonal
        _, inter = diamond_ov0({'orientation': '111'})
        g_matrix = inter['zeeman']['matrix'][0]
        assert np.allclose(g_matrix, np.diag([2.0025, 2.0025, 2.0029]))
        assert inter['coupling']['matrix'][0][0][2, 2] == pytest.approx(2 * ZFS_D / 3, rel=1e-9)


class TestHyperfineTensors:
    """The four 13C tensors built from the eigenvalue and polar-angle tables."""

    def test_each_tensor_is_symmetric(self, system):
        _, _, inter = system
        for n in range(4):
            tensor = inter['coupling']['matrix'][0][n + 1]
            assert np.allclose(tensor, tensor.T)

    def test_each_tensor_recovers_its_tabulated_principal_values(self, system):
        # The three principal directions are only near-orthogonal -- the
        # first azimuth is 225.26 degrees against 225.00 for the second --
        # so the eigenvalues sit close to, not exactly on, the table
        _, _, inter = system
        for n in range(4):
            tensor = inter['coupling']['matrix'][0][n + 1]
            eigenvalues = np.sort(np.linalg.eigvalsh(tensor)) / 1e6
            assert np.allclose(eigenvalues, np.sort(HFC_VALS_MHZ[n]), rtol=1e-3)

    def test_the_tensors_are_ordered_by_shell(self, system):
        # a, g, l and c shells in decreasing hyperfine magnitude
        _, _, inter = system
        norms = [np.linalg.norm(inter['coupling']['matrix'][0][n + 1], 2) for n in range(4)]
        assert norms == sorted(norms, reverse=True)

    def test_the_orientation_is_a_rigid_rotation_of_the_tensors(self):
        # Every orientation differs from every other by the rotation that
        # rotmat_align builds, so the eigenvalues cannot move
        _, inter_111 = diamond_ov0({'orientation': '111'})
        _, inter_100 = diamond_ov0({'orientation': '100'})
        for n in range(4):
            eig_111 = np.sort(np.linalg.eigvalsh(inter_111['coupling']['matrix'][0][n + 1]))
            eig_100 = np.sort(np.linalg.eigvalsh(inter_100['coupling']['matrix'][0][n + 1]))
            assert np.allclose(eig_111, eig_100)

    def test_the_100_tensors_are_the_111_tensors_turned_by_rotmat_align(self):
        # C is applied to the crystal-frame tensor, so the two orientations
        # are related by C_100 * C_111' on both sides
        _, inter_111 = diamond_ov0({'orientation': '111'})
        _, inter_100 = diamond_ov0({'orientation': '100'})
        c_111 = rotmat_align(np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0]))
        c_100 = rotmat_align(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        turn = c_100 @ c_111.T
        for n in range(4):
            expected = turn @ inter_111['coupling']['matrix'][0][n + 1] @ turn.T
            assert np.allclose(inter_100['coupling']['matrix'][0][n + 1], expected)


class TestGrumble:
    """Consistency enforcement mirrors the .m grumble subfunction."""

    def test_it_refuses_a_non_structure(self):
        with pytest.raises(ValueError, match='parameters must be a structure.'):
            diamond_ov0('111')

    def test_it_requires_the_orientation_field(self):
        with pytest.raises(ValueError, match='parameters.orientation field is required.'):
            diamond_ov0({})

    def test_it_requires_a_character_string(self):
        with pytest.raises(ValueError, match='parameters.orientation must be a character string.'):
            diamond_ov0({'orientation': 111})

    def test_it_refuses_an_unlisted_plane(self):
        with pytest.raises(ValueError, match="parameters.orientation must be '111', '110', or '100'."):
            diamond_ov0({'orientation': '112'})
