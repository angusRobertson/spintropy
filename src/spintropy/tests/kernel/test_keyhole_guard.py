"""
Tests the supported boundaries of keyhole optimal control. Syntax:

    test_keyhole_guard()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

Spin-state projectors act between noncommuting spin-half pulse slices.
Density-vector and wavefunction bases reject Newton/Goodwin keyhole
methods at setup and direct-engine entry, retaining first derivatives.
Empty schedules and Hilbert-space keyhole Hessians remain supported.
The spherical basis uses normalised identity, T11, T10, and T1-1.

Translated from test_keyhole_guard.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import copy
from functools import partial

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import grape_liouv, grape_xy, GrapeOutputs, hilb2liouv, optimcon, pauli
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_keyhole_guard():
    """Unsupported Hessians must be refused without changing supported methods."""

    # Define a spin-half system with complex noncommuting controls
    spin_system: dict[str, Any] = {}
    spin_system['sys'] = {'output': 'hush', 'enable': [], 'disable': []}
    spin_system['tols'] = {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14}
    spin_system['comp'] = {'isotopes': ['1H']}
    spin_ops = pauli(2)
    rho_init = spin_ops['y'] + 0.2 * spin_ops['z']
    rho_targ = spin_ops['z'] - 0.4 * spin_ops['x']
    waveform = np.array([[-4.0, 2.0, 1.0], [1.0, -3.0, 5.0]])
    methods = ['lbfgs', 'rbfgs', 'newton', 'goodwin']
    formalisms = ['zeeman-liouv', 'sphten-liouv', 'zeeman-hilb', 'zeeman-wavef']

    # Change coordinates explicitly into normalised spherical tensors
    # fmt: off
    Q = np.array([[1 / np.sqrt(2), 0, 1 / np.sqrt(2), 0],
                  [0, 0, 0, 1], [0, -1, 0, 0], [1 / np.sqrt(2), 0, -1 / np.sqrt(2), 0]])
    # fmt: on

    # Exercise the density-operator and wavefunction formalisms
    for form_idx in range(len(formalisms)):
        spin_system['bas'] = {'formalism': formalisms[form_idx]}
        control: dict[str, Any] = {}
        control['isotopes'] = ['1H']
        control['channels'] = np.array([1, 1])
        # DIV: f6824144cb6750191b2dad
        if form_idx == 2:
            controls = [spin_ops['x'], spin_ops['y']]
            drift = 0.7 * spin_ops['z']
            source = rho_init
            target = rho_targ
            keyhole = _diagonal_keyhole
        elif form_idx == 3:
            controls = [spin_ops['x'], spin_ops['y']]
            drift = 0.7 * spin_ops['z']
            source = np.array([2.0, 1.0]) / np.sqrt(5)
            target = np.array([1.0, -1j]) / np.sqrt(2)
            P = np.diag([1.0, 0.0])
            keyhole = partial(np.matmul, P)
            control['fidelity'] = 'square'
        else:
            controls = [hilb2liouv(spin_ops['x'], 'comm'), hilb2liouv(spin_ops['y'], 'comm')]
            drift = 0.7 * hilb2liouv(spin_ops['z'], 'comm')
            source = rho_init.toarray().ravel(order='F')
            target = rho_targ.toarray().ravel(order='F')
            P = np.diag([1.0, 0.0, 0.0, 1.0])
            if form_idx == 1:
                controls = [Q.T @ controls[0] @ Q, Q.T @ controls[1] @ Q]
                drift = Q.T @ drift @ Q
                source = Q.T @ source
                target = Q.T @ target
                P = Q.T @ P @ Q
            keyhole = partial(np.matmul, P)

        # Supply the complete minimal control problem
        control['operators'] = controls
        control['drifts'] = [[drift]]
        control['rho_init'] = [source]
        control['rho_targ'] = [target]
        control['pwr_levels'] = 1
        control['pulse_dt'] = np.array([0.04, 0.05, 0.06])
        control['max_iter'] = 0
        control['penalties'] = ['none']
        control['p_weights'] = 0
        control['l_bound'] = -100
        control['u_bound'] = 100
        control['plotting'] = []

        # Check first-order projection derivatives and every exact-Hessian boundary
        for method_idx in range(len(methods)):
            control['method'] = methods[method_idx]
            control['keyholes'] = [keyhole, keyhole, None]
            label = formalisms[form_idx] + ' ' + methods[method_idx]
            if (form_idx != 2) and (method_idx > 1):
                # Require the specific unsupported-combination error from setup
                # DIV: 42d055e59f519146b741ef
                error_text = ''
                try:
                    optimcon(copy.deepcopy(spin_system), control)
                except Exception as exception:
                    error_text = str(exception)
                test_true(
                    label + ' setup guard',
                    ('keyholes with Newton/Goodwin Hessians' in error_text) and ('not implemented' in error_text),
                    'setup must explicitly refuse the unsupported combination',
                )

                # Bypass setup method validation without changing the physical problem
                control['method'] = 'lbfgs'
                local_system = optimcon(copy.deepcopy(spin_system), control)
                local_system['control']['method'] = methods[method_idx]
                error_text = ''
                try:
                    grape_liouv(
                        local_system,
                        [drift],
                        controls,
                        waveform,
                        source,
                        target,
                        local_system['control']['fidelity'],
                        n_outputs=GrapeOutputs.HESSIAN,
                    )
                except Exception as exception:
                    error_text = str(exception)
                test_true(
                    label + ' direct guard',
                    ('keyholes with Newton/Goodwin Hessians' in error_text) and ('not implemented' in error_text),
                    'direct engine calls must not bypass the unsupported boundary',
                )

                # Keep empty schedules available for both exact-Hessian methods
                control['method'] = methods[method_idx]
                control['keyholes'] = [None, None, None]

            # Preserve the requested method and compute supported derivatives
            local_system = optimcon(copy.deepcopy(spin_system), control)
            test_true(
                label + ' method retained',
                local_system['control']['method'] == methods[method_idx],
                'setup must never substitute another optimisation algorithm',
            )
            if (form_idx != 2) and (method_idx <= 1):
                # Refuse requested Hessians even under first-order methods
                error_text = ''
                try:
                    grape_xy(waveform, local_system, n_outputs=GrapeOutputs.HESSIAN)
                except Exception as exception:
                    error_text = str(exception)
                test_true(
                    label + ' requested Hessian guard',
                    error_text != '',
                    'first-order methods must not expose incorrect keyhole Hessians',
                )

                # Enforce the same boundary on direct engine calls
                error_text = ''
                try:
                    grape_liouv(
                        local_system,
                        [drift],
                        controls,
                        waveform,
                        source,
                        target,
                        local_system['control']['fidelity'],
                        n_outputs=GrapeOutputs.HESSIAN,
                    )
                except Exception as exception:
                    error_text = str(exception)
                test_true(
                    label + ' direct Hessian guard',
                    ('keyhole Hessians' in error_text) and ('not implemented' in error_text),
                    'direct requests must not expose incorrect keyhole Hessians',
                )
            if method_idx > 1:
                _, _, gradient, hessian = grape_xy(waveform, local_system, n_outputs=GrapeOutputs.HESSIAN)
            else:
                _, _, gradient, _ = grape_xy(waveform, local_system, n_outputs=GrapeOutputs.GRADIENT)
            gradient = gradient[:, :, 0]

            # Independently differentiate the composed physical objective
            step_size = np.finfo(float).eps ** (1 / 3)
            grad_ref = np.zeros(waveform.shape)
            hess_ref = np.zeros((waveform.size, waveform.size))
            for n in range(waveform.size):
                element = np.unravel_index(n, waveform.shape, order='F')
                plus = waveform.copy()
                minus = waveform.copy()
                plus[element] = plus[element] + step_size
                minus[element] = minus[element] - step_size
                _, fp, gp, _ = grape_xy(plus, local_system, n_outputs=GrapeOutputs.GRADIENT)
                _, fm, gm, _ = grape_xy(minus, local_system, n_outputs=GrapeOutputs.GRADIENT)
                grad_ref[element] = (fp[0] - fm[0]) / (2 * step_size)
                gp = gp[:, :, 0]
                gm = gm[:, :, 0]
                hess_ref[:, n] = (gp.ravel(order='F') - gm.ravel(order='F')) / (2 * step_size)
            test_close(
                label + ' gradient',
                gradient,
                grad_ref,
                1e-9,
                0,
                'first-order projected and supported Hessian paths retain their gradients',
            )
            if method_idx > 1:
                test_close(
                    label + ' Hessian',
                    hessian[:, :, 0],
                    hess_ref,
                    1e-9,
                    0,
                    'empty vector schedules and projected Hilbert Hessians remain valid',
                )

        # Refuse dissipative Newton keyholes without relying on unitary dynamics
        if form_idx < 2:
            control['method'] = 'newton'
            control['keyholes'] = [keyhole, keyhole, None]
            # DIV: 4e16c5c1a764d13718e97a
            dense_drift = drift.toarray() if sps.issparse(drift) else drift
            control['drifts'] = [[dense_drift - 1j * 0.3 * (np.eye(4) - P)]]
            error_text = ''
            try:
                optimcon(copy.deepcopy(spin_system), control)
            except Exception as exception:
                error_text = str(exception)
            test_true(
                formalisms[form_idx] + ' damped guard',
                ('keyholes with Newton/Goodwin Hessians' in error_text) and ('not implemented' in error_text),
                'dissipative Newton keyholes are also explicitly unsupported',
            )


def _diagonal_keyhole(rho: np.ndarray) -> np.ndarray:
    """The .m's anonymous keyhole @(rho)diag(diag(rho)): keep the populations.

    Parameters
    ----------
    rho : np.ndarray
        Density matrix at a keyhole node.

    Returns
    -------
    projected : np.ndarray
        The diagonal part of the density matrix.
    """

    # Keep the diagonal of the density matrix and drop the coherences
    return np.diag(np.diag(rho))
