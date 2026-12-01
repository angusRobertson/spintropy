"""Tests for kernel/states/zftrip.py, pinning the axis-labelling convention its
header documents.

The header states that `pops` is labelled in the organic triplet convention
|Dzz|>|Dxx|>|Dyy|, with D and E of opposite sign (Poole, Farach, Jackson,
J. Chem. Phys. 61, 2220 (1974)), and that populations quoted in the transition
metal convention, 0<E/D<1/3, must have X and Y swapped before the call.

The pin is an identity rather than a number taken from the code under test: for a spin-1
Cartesian eigenstate, `<X|Sx^2|X> = 0` while `<Y|Sx^2|Y> = <Z|Sx^2|Z> = 1`, so a
zero-field state with populations `[pX, pY, pZ]` on the correctly labelled axes
has `<Sx^2> = 1 - pX`, `<Sy^2> = 1 - pY` and `<Sz^2> = 1 - pZ`. The ZFS tensor
is the eigenframe `diag(-D/3+E, -D/3-E, 2D/3)` that `zfs2mat.m` builds, so the
lab axes are the molecular ones. At zero field the high-field projection keeps
the zero-field eigenbasis, provided the three energies are distinct.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import pauli, zftrip
from spintropy.tests.lib.test_spin_system import test_spin_system

POPS = np.array([0.6, 0.3, 0.1])
Z_TENSOR = np.eye(3) * 28e9


@pytest.fixture(scope='module')
def triplet():
    """A single triplet electron in Hilbert space, at zero field."""
    sys = {'magnet': 0, 'isotopes': ['E3']}
    inter = {'zeeman': {'scalar': [2.0023]}}
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}
    return test_spin_system(sys, inter, bas)


def _zfs_eigenframe(D, E):
    """`zfs2mat.m`'s eigenframe tensor, `diag(-D/3+E, -D/3-E, 2D/3)`, in Hz."""
    return np.diag([-D / 3 + E, -D / 3 - E, 2 * D / 3])


def _squared_projections(rho):
    """`<Sx^2>`, `<Sy^2>` and `<Sz^2>` of a Hilbert-space density matrix, trace-normalised."""
    rho = rho.toarray() if sps.issparse(rho) else np.asarray(rho)
    A = pauli(3)
    ops = [A[k].toarray() for k in ('x', 'y', 'z')]
    return np.array([np.real(np.trace(rho @ op @ op) / np.trace(rho)) for op in ops])


@pytest.mark.parametrize(('D', 'E'), [(1360.1e6, -47.2e6), (100e6, -20e6)])
def test_organic_convention_puts_each_population_on_its_own_axis(triplet, D, E):
    """With -1/3 < E/D < 0, `[pX pY pZ]` lands on the lab x, y and z eigenstates."""
    rho = zftrip(triplet, _zfs_eigenframe(D, E), POPS, Z_TENSOR, 0.0, 0)
    assert np.allclose(_squared_projections(rho), 1.0 - POPS, rtol=0.0, atol=1e-12)


def test_transition_metal_convention_swaps_x_and_y(triplet):
    """With 0 < E/D < 1/3 the X and Y labels exchange, as the header says."""
    rho = zftrip(triplet, _zfs_eigenframe(1360.1e6, 47.2e6), POPS, Z_TENSOR, 0.0, 0)
    swapped = POPS[[1, 0, 2]]
    assert np.allclose(_squared_projections(rho), 1.0 - swapped, rtol=0.0, atol=1e-12)


def test_swapping_before_the_call_restores_the_axes(triplet):
    """The header's remedy: swap X and Y in transition-metal populations before calling."""
    rho = zftrip(triplet, _zfs_eigenframe(1360.1e6, 47.2e6), POPS[[1, 0, 2]], Z_TENSOR, 0.0, 0)
    assert np.allclose(_squared_projections(rho), 1.0 - POPS, rtol=0.0, atol=1e-12)


def test_the_refusal_of_a_non_triplet_prints_the_number_matlab_prints():
    """zftrip.m raises on its 1-based idx, so the second spin of a system is spin 2 in the message."""
    # The proton is index 1 in the call and spin 2 in the message
    sys = {'magnet': 0, 'isotopes': ['E3', '1H']}
    inter = {'zeeman': {'scalar': [2.0023, 0.0]}}
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}
    spin_system = test_spin_system(sys, inter, bas)
    with pytest.raises(ValueError, match='^spin 2 is not a triplet electron\\.$'):
        zftrip(spin_system, np.zeros((3, 3)), POPS, Z_TENSOR, 0.0, 1)


# The tensors, populations and field of a zftrip.m run, and the density matrix it returned
# for the populations as a row and as a column alike.
LINEAR_ZFS = np.diag([-100e6 / 3 - 20e6, -100e6 / 3 + 20e6, 200e6 / 3])
LINEAR_POPS = [0.2, 0.3, 0.5]
LINEAR_FIELD = 0.01
MATLAB_RHO = np.array(
    [
        [0.24644670050761422, 0.0, 0.00025380710659898484],
        [0.0, 0.5, 0.0],
        [0.00025380710659898484, 0.0, 0.25355329949238581],
    ]
)


@pytest.mark.parametrize(
    'pops',
    [
        np.array([LINEAR_POPS]),
        np.array([LINEAR_POPS]).T,
        np.array(LINEAR_POPS),
        LINEAR_POPS,
    ],
    ids=['row', 'column', 'flat', 'list'],
)
def test_the_populations_are_read_by_linear_index_in_any_vector_shape(triplet, pops):
    """`pops(k)` in `zftrip.m` reads a row and a column alike, and `_grumble` checks only their count."""
    rho = zftrip(triplet, LINEAR_ZFS, pops, Z_TENSOR, LINEAR_FIELD, 0).toarray()
    assert np.allclose(rho, MATLAB_RHO, rtol=0.0, atol=1e-12)


def test_a_nested_list_tensor_gives_what_the_array_gives(triplet):
    """`_grumble` reads a nested list as a 3x3 matrix, so the body must read it as one."""
    reference = zftrip(triplet, LINEAR_ZFS, LINEAR_POPS, Z_TENSOR, LINEAR_FIELD, 0).toarray()
    zfs_list = zftrip(triplet, LINEAR_ZFS.tolist(), LINEAR_POPS, Z_TENSOR, LINEAR_FIELD, 0).toarray()
    zeeman_list = zftrip(triplet, LINEAR_ZFS, LINEAR_POPS, Z_TENSOR.tolist(), LINEAR_FIELD, 0).toarray()
    assert np.array_equal(zfs_list, reference)
    assert np.array_equal(zeeman_list, reference)
