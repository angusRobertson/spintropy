"""
Tests one-spin optimal-control setup and Hilbert-space GRAPE. Syntax:

    test_optimcon_grape_one_spin()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that optimcon() accepts a minimal one-spin Hilbert-space
control problem, and that grape_hilb() fidelity and gradient agree with
independent matrix exponentiation and finite differences.

Translated from test_optimcon_grape_one_spin.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import grape_hilb, GrapeOutputs, hdot, no_dist, optimcon, pauli
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_optimcon_grape_one_spin():
    """optimcon() and grape_hilb() must handle a tiny Hilbert-space control problem."""

    # Build a minimal Hilbert-space Spinach object for setup and GRAPE
    spin_system = local_spin_system()

    # Define one-spin operators and a two-step timing grid
    S = pauli(2)
    drift = sps.csc_matrix((2, 2))
    pulse_dt = np.array([0.02, 0.03])

    # Configure a minimal optimal-control problem
    control = {
        'isotopes': ['E'],
        'channels': 1,
        'operators': [S['y']],
        'rho_init': [S['x']],
        'rho_targ': [S['z']],
        'pwr_levels': 1,
        'pulse_dt': pulse_dt,
        'drifts': [[drift]],
        'method': 'lbfgs',
        'max_iter': 0,
        'penalties': ['none'],
        'p_weights': 0,
        'l_bound': -100,
        'u_bound': 100,
        'plotting': [],
    }
    spin_system = optimcon(spin_system, control)

    # Check that optimcon() absorbed the control metadata consistently
    test_true(
        'optimcon control count',
        spin_system['control']['ncontrols'] == 1,
        'one supplied control operator must be registered',
    )
    test_close(
        'optimcon timing grid',
        spin_system['control']['pulse_dt'],
        pulse_dt,
        0,
        0,
        'the pulse timing grid must be stored without modification',
    )
    test_true(
        'optimcon rectangle grid',
        spin_system['control']['pulse_ntpts'] == pulse_dt.size,
        'rectangle integration must use one waveform value per interval',
    )

    # Check that distortions work when the optimiser method is defaulted
    # DIV: 11b067de4555abba14d2a2
    control_default = copy.deepcopy(control)
    del control_default['method']
    control_default['distortion'] = [no_dist]
    spin_default = optimcon(local_spin_system(), control_default)
    test_true(
        'optimcon distortion default method',
        spin_default['control']['method'] == 'lbfgs',
        'missing control.method must default before distortion processing',
    )
    test_true(
        'optimcon distortion supplied',
        len(spin_default['control']['distortion']) == 1,
        'a supplied distortion function must be stored after default method processing',
    )

    # Check that exact-Hessian methods remain incompatible with distortions
    control_hessian = copy.deepcopy(control)
    control_hessian['method'] = 'newton'
    control_hessian['distortion'] = [no_dist]
    try:
        optimcon(local_spin_system(), control_hessian)
        hessian_err = ''
    except Exception as err:
        hessian_err = str(err)
    test_true(
        'optimcon distortion Hessian block',
        'waveform distortions' in hessian_err,
        'distortions must still reject exact-Hessian optimisation methods',
    )

    # Evaluate the GRAPE fidelity and gradient for a non-trivial waveform
    waveform = np.array([[7.0, 11.0]])
    traj_data, fidelity, grad, _ = grape_hilb(
        spin_system, [drift], control['operators'], waveform, S['x'], S['z'], 'real', n_outputs=GrapeOutputs.GRADIENT
    )

    # Build the independent exact Hilbert-space trajectory
    # DIV: ec820ab373d19c8421b10f
    rho = S['x'].toarray()
    for n in range(pulse_dt.size):
        H = waveform[np.unravel_index(n, waveform.shape, order='F')] * S['y']
        P = sla.expm((-1j * H * pulse_dt[n]).toarray())
        rho = P @ rho @ P.conj().T
    fid_ref = np.real(hdot(rho, S['z']))

    # Check the fidelity against direct matrix exponentiation
    test_close(
        'grape_hilb fidelity',
        fidelity,
        fid_ref,
        1e-13,
        1e-13,
        'GRAPE fidelity must match direct Hilbert-space propagation',
    )

    # Compute a centred finite-difference gradient of the GRAPE fidelity
    step_size = np.finfo(float).eps ** (1 / 3)
    grad_ref = np.zeros(waveform.shape)
    for n in range(waveform.size):
        # Walk the waveform elements down its columns
        idx = np.unravel_index(n, waveform.shape, order='F')
        wf_plus = waveform.copy()
        wf_minus = waveform.copy()
        wf_plus[idx] = wf_plus[idx] + step_size
        wf_minus[idx] = wf_minus[idx] - step_size
        _, fid_plus, _, _ = grape_hilb(spin_system, [drift], control['operators'], wf_plus, S['x'], S['z'], 'real')
        _, fid_minus, _, _ = grape_hilb(spin_system, [drift], control['operators'], wf_minus, S['x'], S['z'], 'real')
        grad_ref[idx] = (fid_plus - fid_minus) / (2 * step_size)

    # Check the analytic GRAPE gradient against finite differences
    test_close(
        'grape_hilb gradient',
        grad,
        grad_ref,
        1e-8,
        1e-8,
        'GRAPE gradient must match centred finite differences',
    )

    # Check that no heavy trajectory is returned when plotting is disabled
    test_true(
        'grape_hilb trajectory suppression',
        _is_empty(traj_data['forward']),
        'empty plotting requests should suppress trajectory storage',
    )


def local_spin_system():
    """Build a minimal quiet Spinach object for Hilbert-space helpers."""

    # Quiet output, no feature toggles, and Hilbert-space matrix tolerances
    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': []},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
        'bas': {'formalism': 'zeeman-hilb'},
        'comp': {'isotopes': ['E']},
    }
    return spin_system


def _is_empty(value: object) -> bool:
    """Return True for a value that is None, an empty list, or has no elements.

    DIV: 65c08acf751af6392149ef
    """

    # An absent value is None here
    if value is None:
        return True

    # A sparse matrix counts STORED elements in .size, so ask its extent instead
    if sps.issparse(value):
        return bool(int(np.prod(value.shape)) == 0)

    # A list's entries may resist np.asarray, so its length decides
    if isinstance(value, list):
        return len(value) == 0

    # Everything else is empty when numpy counts no elements
    return bool(np.asarray(value).size == 0)
