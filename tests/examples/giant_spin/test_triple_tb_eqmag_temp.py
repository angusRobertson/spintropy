"""Tests for examples/giant_spin/triple_tb_eqmag_temp.py.

The example's .m switches on the spin-orbit correction to the dipolar couplings:

    % Spin-orbit corrections
    % to the DD couplings
    sys.enable={'sodd'};

With the switch on, dipolar.m replaces each point dipole tensor D by
ddscal{row}'*D*ddscal{col}, and create.m sets ddscal to g/freeg for an
electron -- about 0.74*I for these Tb(III) g-tensors, so every Tb-Tb dipolar
tensor shrinks to about 0.55 of its unscaled size.

The example is in the hours tier, so it is not run as written. It is run with
eqmag() replaced by a stand-in that records the spin system at the first two
temperature points and then stops the scan. Two, because the switch is set once,
before the loop, and create() must leave the caller's sys intact for the
second point to see it; the later points differ from the second only in the
temperature. Each recorded spin system is checked against dipolar.m's formula
evaluated on the example's own g-tensors and coordinates, plus the isotropic
exchange that create.m adds on top.

Coverage: SCOPE31-PARTIAL -- the spin systems handed to eqmag() at the first
two points. The equilibrium magnetisation itself is covered only by the
corpus run.
"""

from __future__ import annotations

import copy
import itertools

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import create
from spintropy.examples.giant_spin import triple_tb_eqmag_temp as module

PAIRS = list(itertools.permutations(range(3), 2))


class _StopAfterTwoPoints(Exception):
    """Raised by the eqmag() stand-in once two points of the scan have been recorded."""


@pytest.fixture(scope='module')
def example_run():
    """Run the first two temperature points of triple_tb_eqmag_temp() with eqmag() replaced; return what they got."""
    recorded: dict = {'sys': [], 'inter': [], 'spin_system': []}

    def recording_create(sys, inter):
        recorded['sys'].append(copy.deepcopy(sys))
        recorded['inter'].append(copy.deepcopy(inter))
        return create(sys, inter)

    def recording_simulation(spin_system, parameters):
        recorded['spin_system'].append(spin_system)
        if len(recorded['spin_system']) == 2:
            raise _StopAfterTwoPoints
        return np.array([0.0, 0.0, 1.0])

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'create', recording_create)
    patch.setattr(module, 'eqmag', recording_simulation)
    patch.setattr(module, 'spinach_capture', lambda **outputs: None)
    plt.close('all')
    try:
        module.triple_tb_eqmag_temp()
    except _StopAfterTwoPoints:
        pass
    finally:
        plt.close('all')
        patch.undo()
    return recorded


def _dipolar_tensor(spin_system, ddscal, coordinates, row, col):
    """dipolar.m's tensor for one spin pair with no PBC images: ddscal{row}'*D*ddscal{col}, trace removed."""
    tols = spin_system['tols']
    gammas = spin_system['inter']['gammas']
    distvect = np.asarray(coordinates[col], dtype=float) - np.asarray(coordinates[row], dtype=float)
    distance = np.linalg.norm(distvect)
    ort = distvect / distance
    A = 0.5 * gammas[row] * gammas[col] * tols['hbar'] * tols['mu0'] / (4 * np.pi * (distance * 1e-10) ** 3)
    D = A * (np.eye(3) - 3 * np.outer(ort, ort))
    D = ddscal[row].T @ D @ ddscal[col]
    return D - np.eye(3) * np.trace(D) / 3


def _exchange(inter, row, col):
    """create.m: coupling.matrix{row,col} gains 2*pi*eye(3)*inter.coupling.scalar{row,col}."""
    scalar = inter['coupling']['scalar'][row][col]
    return np.zeros((3, 3)) if scalar is None else 2 * np.pi * np.eye(3) * scalar


def test_the_switch_reaches_create_at_the_first_two_points(example_run):
    """The .m sets sys.enable={'sodd'}; once, and it is still set at the second point."""
    assert [inter['temperature'] for inter in example_run['inter']] == [1, 2]
    assert all(sys['enable'] == ['sodd'] for sys in example_run['sys'])
    assert all('sodd' in spin_system['sys']['enable'] for spin_system in example_run['spin_system'])


@pytest.mark.parametrize('row, col', PAIRS)
def test_the_dipolar_tensors_carry_the_g_over_ge_scaling(example_run, row, col):
    """create.m's ddscal{n}=g/freeg, then dipolar.m's D=ddscal{row}'*D*ddscal{col} made traceless."""
    for inter, spin_system in zip(example_run['inter'], example_run['spin_system'], strict=True):
        freeg = spin_system['tols']['freeg']
        ddscal = [np.asarray(g) / freeg for g in inter['zeeman']['matrix']]

        dipolar = _dipolar_tensor(spin_system, ddscal, inter['coordinates'], row, col)
        unscaled = _dipolar_tensor(spin_system, [np.eye(3)] * 3, inter['coordinates'], row, col)
        expected = dipolar + _exchange(inter, row, col)
        actual = spin_system['inter']['coupling']['matrix'][row][col]

        assert np.linalg.norm(dipolar - unscaled) > 0.01 * np.linalg.norm(unscaled)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10 * np.linalg.norm(expected))
