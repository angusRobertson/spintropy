"""Tests for the picklable triplet initial-condition adapter (examples/).

Two ESR examples put an orientation-dependent `rho0` closure into
`parameters`, which `powder()` and `fieldsweep()` both broadcast. The adapter
replaces the closure; what it owns is the rotation of the two molecular-frame
tensors and the routing of the arguments, so that is what is tested here.
`zftrip` itself is exercised by its own mirrored test and is stood in for, so
these stay fast and assert only the adapter's own contract.

The argument order carries a real requirement: binding five leading arguments
must leave the signature `powder` calls with, and binding four must leave the
one `fieldsweep` calls with. That is the whole reason one adapter serves both
examples, and it is silently lost if anyone reorders the parameters.

Coverage: FULL for zftrip_rho0.py.
"""

from __future__ import annotations

import inspect
import pickle
from functools import partial

import numpy as np
import pytest

import spintropy.examples.zftrip_rho0 as adapter_module
from spintropy.examples.zftrip_rho0 import zftrip_rho0
from spintropy.kernel.conventions.transforms.euler2dcm import euler2dcm

ZFS = np.diag([1.0, 2.0, -3.0])
Z = np.array([[2.0023, 0.1, 0.0], [0.1, 2.0021, 0.0], [0.0, 0.0, 2.0031]])
POPS = [0.56, 0.31, 0.13]


@pytest.fixture
def recorded(monkeypatch):
    """Capture what the adapter hands to zftrip, without running zftrip."""
    seen: dict = {}

    def fake_zftrip(spin_system, zfs, pops, zeeman, B, idx):
        seen.update(spin_system=spin_system, zfs=zfs, pops=pops, zeeman=zeeman, B=B, idx=idx)
        return 'rho0'

    monkeypatch.setattr(adapter_module, 'zftrip', fake_zftrip)
    return seen


def test_both_tensors_are_rotated_into_the_grid_orientation(recorded):
    """The grid turns the molecule, so ZFS and Z rotate together."""
    alp, bet, gam = 0.3, 0.7, 1.1
    dcm = euler2dcm(alp, bet, gam)

    zftrip_rho0('spin_system', ZFS, POPS, Z, 0.34, alp, bet, gam)

    assert np.array_equal(recorded['zfs'], dcm @ ZFS @ dcm.T)
    assert np.array_equal(recorded['zeeman'], dcm @ Z @ dcm.T)


def test_the_remaining_arguments_are_passed_straight_through(recorded):
    """Everything the adapter does not rotate, it must not touch."""
    zftrip_rho0('spin_system', ZFS, POPS, Z, 0.34, 0.0, 0.0, 0.0)

    assert recorded['spin_system'] == 'spin_system'
    assert recorded['pops'] == POPS
    assert recorded['B'] == 0.34
    assert recorded['idx'] == 0


def test_the_identity_orientation_leaves_the_tensors_alone(recorded):
    """A zero rotation must be exactly a no-op, not merely close to one."""
    zftrip_rho0('spin_system', ZFS, POPS, Z, 0.34, 0.0, 0.0, 0.0)

    assert np.allclose(recorded['zfs'], ZFS, rtol=0, atol=1e-15)
    assert np.allclose(recorded['zeeman'], Z, rtol=0, atol=1e-15)


def test_binding_five_leaves_the_signature_powder_calls_with():
    """esr_sol_pulsed/hpa_triplet.py: the field is fixed."""
    rho0 = partial(zftrip_rho0, 'spin_system', ZFS, POPS, Z, 0.34)

    assert list(inspect.signature(rho0).parameters) == ['alp', 'bet', 'gam']


def test_binding_four_leaves_the_signature_fieldsweep_calls_with():
    """esr_sol_swept/fieldsweep_triplet.py: the field is swept."""
    rho0 = partial(zftrip_rho0, 'spin_system', ZFS, POPS, Z)

    assert list(inspect.signature(rho0).parameters) == ['B', 'alp', 'bet', 'gam']


@pytest.mark.parametrize('n_bound', [4, 5], ids=['fieldsweep_form', 'powder_form'])
def test_the_bound_initial_condition_pickles(n_bound):
    """The failure this adapter exists to prevent, at both binding depths."""
    bound = partial(zftrip_rho0, *({'magnet': 0.34}, ZFS, POPS, Z, 0.34)[:n_bound])

    revived = pickle.loads(pickle.dumps(bound))

    assert revived.func is zftrip_rho0
    assert len(revived.args) == n_bound
    for original, restored in zip(bound.args, revived.args):
        assert np.array_equal(np.asarray(original, dtype=object), np.asarray(restored, dtype=object))
