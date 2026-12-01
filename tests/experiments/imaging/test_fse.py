"""Tests for experiments/imaging/fse.py.

**The detected row is conjugated twice.** fse.m reads

    fid(n,:)=(parameters.coil'*rho_stack)';

which is two conjugate transposes: ``coil'`` makes the 1-by-N row
``conj(coil).' * rho_stack``, and the trailing ``'`` conjugates it again. So
``fid(n,k) = conj(coil' * rho_stack(:,k))``. With only the first conjugation
the k-space would be ``conj`` of MATLAB's, and because the ``sqsin``
apodisation is real, the image would come out point-reflected through the
k-space origin for any object that is not point-symmetric.

The test records the Krylov trajectory that ``fse`` computes for each phase
encoding step and the k-space it hands to ``apodisation``, both by wrapping the
real functions, and checks every row against ``conj(coil' * rho_stack)`` computed
here from the recorded trajectory. The phantom is off-centre and not symmetric,
and the test asserts that the rows are far from real, so conjugation cannot pass
unnoticed.

Also under test: the formalism and spin-list clauses of the grumbler, as fse.m
has them.

Coverage: SCOPE31-PARTIAL -- the detection line and the grumbler. The image
reconstruction is not compared against MATLAB here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import imaging, state
from spintropy.experiments.imaging import fse as module
from spintropy.tests.lib.test_spin_system import test_spin_system

NPTS = [12, 10]
IMAGE_SIZE = [5, 7]


def _probe(spin_system, parameters, H, R, K, G, F):
    """Pulse sequence stand-in that hands back what imaging() built."""
    return {'parameters': parameters, 'H': H, 'R': R, 'K': K, 'G': G, 'F': F}


def _spin_system(formalism):
    """One proton with a small offset, in the given formalism."""
    sys = {'magnet': 14.1, 'isotopes': ['1H']}
    inter = {'zeeman': {'scalar': [0.0]}}
    bas = {'formalism': formalism, 'approximation': 'none'}
    return test_spin_system(sys, inter, bas)


def _problem(spin_system):
    """Build a 2D problem with an off-centre, asymmetric object through imaging()."""
    spn_dim = state(spin_system, 'Lz', '1H').shape[0]
    X, Y = np.meshgrid(np.arange(NPTS[0]), np.arange(NPTS[1]), indexing='ij')
    phantom = ((X - 3) ** 2 + (Y - 6) ** 2 < 6).astype(float) + 0.5 * ((X == 9) & (Y < 4))
    parameters: dict[str, Any] = {}
    parameters['spins'] = ['1H']
    parameters['offset'] = 50.0
    parameters['dims'] = [0.02, 0.02]
    parameters['npts'] = NPTS
    parameters['deriv'] = ['period', 3]
    parameters['u'] = np.zeros(NPTS)
    parameters['v'] = np.zeros(NPTS)
    parameters['diff'] = 0.0
    parameters['rlx_ph'] = [np.zeros(NPTS)]
    parameters['rlx_op'] = [sps.csc_matrix((spn_dim, spn_dim), dtype=complex)]
    parameters['rho0_ph'] = [phantom]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones(NPTS)]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]
    return imaging(spin_system, _probe, parameters)


@pytest.fixture(scope='module')
def sphten():
    """The sphten-liouv spin system and its problem."""
    spin_system = _spin_system('sphten-liouv')
    return spin_system, _problem(spin_system)


@pytest.fixture(scope='module')
def zeeman():
    """The zeeman-liouv spin system and its problem."""
    spin_system = _spin_system('zeeman-liouv')
    return spin_system, _problem(spin_system)


def _run(spin_system, problem, **overrides):
    """Run fse on a fresh copy of the problem's parameters."""
    parameters = dict(problem['parameters'])
    parameters['image_size'] = IMAGE_SIZE
    parameters['pe_grad_amp'] = 0.01
    parameters['ro_grad_amp'] = 0.02
    parameters['pe_grad_dur'] = 1e-3
    parameters['ro_grad_dur'] = 2e-3
    parameters.update(overrides)
    p = problem
    return module.fse(spin_system, parameters, p['H'], p['R'], p['K'], p['G'], p['F']), parameters


def _recorded_run(spin_system, problem, monkeypatch):
    """Run fse, recording each Krylov trajectory and the k-space before apodisation."""
    real_krylov = module.krylov
    real_apodisation = module.apodisation
    stacks = []
    kspace = []

    def krylov_recorder(*args, **kwargs):
        rho_stack = real_krylov(*args, **kwargs)
        stacks.append(np.array(rho_stack.toarray() if sps.issparse(rho_stack) else rho_stack, copy=True))
        return rho_stack

    def apodisation_recorder(spin_system, fid, window):
        kspace.append(np.array(fid, copy=True))
        return real_apodisation(spin_system, fid, window)

    monkeypatch.setattr(module, 'krylov', krylov_recorder)
    monkeypatch.setattr(module, 'apodisation', apodisation_recorder)
    mri, parameters = _run(spin_system, problem)
    return mri, parameters, stacks, kspace


def _matlab_rows(parameters, stacks):
    """fid(n,:)=(parameters.coil'*rho_stack)' as fse.m computes it, one row per stack."""
    coil = np.asarray(parameters['coil']).ravel()
    return np.array([(coil.conj() @ stack).conj() for stack in stacks])


def test_fse_detected_rows_are_matlab_double_ctranspose(sphten, monkeypatch):
    """Every k-space row is conj(coil' * rho_stack), not coil' * rho_stack."""
    spin_system, problem = sphten
    mri, parameters, stacks, kspace = _recorded_run(spin_system, problem, monkeypatch)
    assert len(stacks) == IMAGE_SIZE[0]
    assert len(kspace) == 1
    expected = _matlab_rows(parameters, stacks)
    assert expected.shape == tuple(IMAGE_SIZE)
    assert np.abs(expected.imag).max() > 0.1 * np.abs(expected).max()
    np.testing.assert_allclose(kspace[0], expected, rtol=1e-12, atol=1e-14 * np.abs(expected).max())
    assert mri.shape == tuple(IMAGE_SIZE)
    assert np.isrealobj(mri)


def test_fse_accepts_zeeman_liouv(zeeman, monkeypatch):
    """zeeman-liouv is accepted, and detects the same way."""
    spin_system, problem = zeeman
    mri, parameters, stacks, kspace = _recorded_run(spin_system, problem, monkeypatch)
    expected = _matlab_rows(parameters, stacks)
    assert np.abs(expected.imag).max() > 0.1 * np.abs(expected).max()
    np.testing.assert_allclose(kspace[0], expected, rtol=1e-12, atol=1e-14 * np.abs(expected).max())


def test_fse_accepts_a_multichannel_spin_list(sphten):
    """Any nonempty list of names is accepted; the first one is pulsed."""
    spin_system, problem = sphten
    mri_list, _ = _run(spin_system, problem, spins=['1H', '13C'])
    mri_one, _ = _run(spin_system, problem)
    np.testing.assert_allclose(mri_list, mri_one, rtol=1e-12, atol=0)


@pytest.mark.parametrize('spins', [[], ['1H', 1], '1H'])
def test_fse_grumbler_rejects_bad_spin_lists(sphten, spins):
    """Anything but a nonempty list of character strings is refused, with the .m's message."""
    spin_system, problem = sphten
    with pytest.raises(ValueError) as caught:
        _run(spin_system, problem, spins=spins)
    assert str(caught.value) == "parameters['spins'] must be a nonempty list of character strings."


def test_fse_grumbler_rejects_zeeman_hilb(sphten):
    """Only sphten-liouv and zeeman-liouv are accepted, with the .m's message."""
    spin_system, problem = sphten
    hilbert = dict(spin_system)
    hilbert['bas'] = dict(spin_system['bas'], formalism='zeeman-hilb')
    with pytest.raises(ValueError) as caught:
        _run(hilbert, problem)
    assert str(caught.value) == 'this function is only available in sphten-liouv and zeeman-liouv formalisms.'
