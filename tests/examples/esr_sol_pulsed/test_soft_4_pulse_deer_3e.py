"""Tests for examples/esr_sol_pulsed/soft_4_pulse_deer_3e.py.

The example switches on the spin-orbit correction to the dipolar couplings:

    % Spin-orbit corrections
    % to the DD couplings
    sys.enable={'sodd'};

With the switch on, dipolar.m replaces each point dipole tensor D by
ddscal{row}'*D*ddscal{col}, and create.m sets ddscal to g/freeg for an
electron. Without the switch none of the three inter-electron dipolar tensors
carries the g-tensor scaling, which is 9.3%, 6.0% and 4.5% off in Frobenius
norm for pairs 1-2, 1-3 and 2-3.

The example is in the hours tier -- a 6400-point powder average of a
four-pulse soft DEER sequence -- so it is not run as written. It is run with
deer_4p_soft_diag() replaced by a stand-in that records the spin system the
example built and draws four empty figures of the simulation's layout, which the
example reads its results back from. That spin system is checked against
dipolar.m's formula evaluated on the example's own g-tensors and coordinates.

Coverage: SCOPE31-PARTIAL -- the spin system handed to deer_4p_soft_diag().
The DEER simulation itself is covered only by the corpus run.
"""

from __future__ import annotations

import copy

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import create, euler2dcm
from spintropy.examples.esr_sol_pulsed import soft_4_pulse_deer_3e as module


@pytest.fixture(scope='module')
def example_run():
    """Run soft_4_pulse_deer_3e() with the DEER simulation replaced; return what create() and the simulation got."""
    recorded: dict = {}

    def recording_create(sys, inter):
        recorded['sys'] = copy.deepcopy(sys)
        recorded['inter'] = copy.deepcopy(inter)
        return create(sys, inter)

    def recording_simulation(spin_system, parameters):
        recorded['spin_system'] = spin_system
        # The example reads its results back from the simulation's four figures, so the stand-in draws them
        spectra_figure = plt.figure()
        for panel in range(1, 5):
            spectra_figure.add_subplot(2, 2, panel).plot([0.0, 1.0])
        plt.figure()
        for _ in range(2):
            plt.figure().add_subplot(111).plot([0.0, 1.0])

    figures_before = set(plt.get_fignums())

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'create', recording_create)
    patch.setattr(module, 'deer_4p_soft_diag', recording_simulation)
    try:
        module.soft_4_pulse_deer_3e()
    finally:
        patch.undo()
        for number in set(plt.get_fignums()) - figures_before:
            plt.close(number)
    return recorded


def _g_tensor(eigs, euler):
    """create.m: S=euler2dcm(euler); component=S*diag(eigs)*S'; component=(component+component')/2."""
    S = euler2dcm(euler)
    component = S @ np.diag(eigs) @ S.T
    return (component + component.T) / 2


def _dipolar_tensor(spin_system, ddscal, coordinates, row, col):
    """dipolar.m's dipole tensor for one spin pair with no PBC images: ddscal{row}'*D*ddscal{col}, trace removed."""
    tols = spin_system['tols']
    gammas = spin_system['inter']['gammas']
    distvect = np.asarray(coordinates[col], dtype=float) - np.asarray(coordinates[row], dtype=float)
    distance = np.linalg.norm(distvect)
    ort = distvect / distance
    A = 0.5 * gammas[row] * gammas[col] * tols['hbar'] * tols['mu0'] / (4 * np.pi * (distance * 1e-10) ** 3)
    D = A * (np.eye(3) - 3 * np.outer(ort, ort))
    D = ddscal[row].T @ D @ ddscal[col]
    return D - np.eye(3) * np.trace(D) / 3


def test_the_example_switches_on_the_spin_orbit_dipolar_correction(example_run):
    """The example sets sys.enable={'sodd'}, as its .m does, and create() keeps it."""
    assert example_run['sys']['enable'] == ['sodd']
    assert 'sodd' in example_run['spin_system']['sys']['enable']


@pytest.mark.parametrize('row, col', [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)])
def test_the_dipolar_tensors_carry_the_g_over_ge_scaling(example_run, row, col):
    """create.m's ddscal{n}=g/freeg, then dipolar.m's D=ddscal{row}'*D*ddscal{col} made traceless."""
    spin_system = example_run['spin_system']
    zeeman = example_run['inter']['zeeman']
    coordinates = example_run['inter']['coordinates']
    freeg = spin_system['tols']['freeg']
    ddscal = [_g_tensor(eigs, euler) / freeg for eigs, euler in zip(zeeman['eigs'], zeeman['euler'])]

    expected = _dipolar_tensor(spin_system, ddscal, coordinates, row, col)
    unscaled = _dipolar_tensor(spin_system, [np.eye(3)] * 3, coordinates, row, col)
    actual = spin_system['inter']['coupling']['matrix'][row][col]

    assert np.linalg.norm(expected - unscaled) > 0.01 * np.linalg.norm(unscaled)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10 * np.linalg.norm(expected))
