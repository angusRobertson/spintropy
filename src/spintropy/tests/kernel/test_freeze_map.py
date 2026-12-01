"""
Tests frozen input derivatives through waveform maps. Syntax:

    test_freeze_map()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

Noncommuting one-spin transfers exercise temporal filters, phase cycles,
power scaling, and constrained Hessians in both density formalisms.

Translated from test_freeze_map.m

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

from spintropy import (
    DistortionOutputs,
    firf,
    grape_curv,
    grape_hilb,
    grape_liouv,
    grape_phase,
    grape_xy,
    GrapeOutputs,
    optimcon,
    pauli,
    spf,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_freeze_map():
    """Free derivatives must include every physical waveform coordinate."""

    # Initialise the regression result and a quiet numerical problem
    spin_system: dict[str, Any] = {}
    spin_system['sys'] = {'output': 'hush', 'enable': [], 'disable': []}
    spin_system['tols'] = {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14}
    spin_system['comp'] = {'isotopes': ['1H']}
    spin_ops = pauli(2)
    formalisms = ['zeeman-liouv', 'zeeman-hilb']

    # Exercise two non-collinear transfers and noncommuting pulse sequences
    for fixture in (1, 2):
        if fixture == 1:
            rho_init = spin_ops['x']
            rho_targ = spin_ops['y'] + 0.3 * spin_ops['z']
            waveform = np.array([[3.0, -1.0, 2.0], [2.0, 4.0, -3.0]])
        else:
            rho_init = spin_ops['y'] + 0.2 * spin_ops['z']
            rho_targ = spin_ops['z'] - 0.4 * spin_ops['x']
            waveform = np.array([[-4.0, 2.0, 1.0], [1.0, -3.0, 5.0]])
        for form_idx in (1, 2):
            # Configure equivalent Hilbert and vectorised Liouville problems
            spin_system['bas'] = {'formalism': formalisms[form_idx - 1]}
            control: dict[str, Any] = {}
            control['isotopes'] = ['1H']
            control['channels'] = np.array([[1], [1]])
            if form_idx == 1:
                lx = sps.kron(np.eye(2), spin_ops['x'], format='csr') - sps.kron(
                    spin_ops['x'].T, np.eye(2), format='csr'
                )
                ly = sps.kron(np.eye(2), spin_ops['y'], format='csr') - sps.kron(
                    spin_ops['y'].T, np.eye(2), format='csr'
                )
                lz = sps.kron(np.eye(2), spin_ops['z'], format='csr') - sps.kron(
                    spin_ops['z'].T, np.eye(2), format='csr'
                )
                control['rho_init'] = [rho_init.toarray().ravel(order='F')]
                control['rho_targ'] = [rho_targ.toarray().ravel(order='F')]
            else:
                lx = spin_ops['x']
                ly = spin_ops['y']
                lz = spin_ops['z']
                control['rho_init'] = [rho_init]
                control['rho_targ'] = [rho_targ]
            control['operators'] = [lx, ly]
            control['drifts'] = [[0.7 * lz]]
            control['pwr_levels'] = 1.3
            control['pulse_dt'] = np.array([0.04, 0.05, 0.06])
            control['method'] = 'lbfgs'
            control['max_iter'] = 0
            control['plotting'] = []
            control['penalties'] = ['none']
            control['p_weights'] = 0
            control['l_bound'] = -100
            control['u_bound'] = 100

            # Cover identity, temporal, phase, combined, empty-mask, and trapezium paths
            for variant in range(1, 7):
                # DIV: 022f40ac65339426450cf4
                local_control = copy.deepcopy(control)
                wave = waveform.copy()
                mask = np.zeros(wave.shape, dtype=bool)
                mask[:, -1] = True
                if variant in (2, 4, 5, 6):
                    local_control['distortion'] = [partial(firf, ker=[0.8, 0.4]), partial(spf, p=0.3)]
                if variant in (3, 4, 5, 6):
                    local_control['phase_cycle'] = np.array([[0.0, 0.7, 0.0]])
                    mask[0, 0] = True
                if variant == 5:
                    mask[:] = False
                if variant == 6:
                    local_control['integrator'] = 'trapezium'
                    local_control['pulse_dt'] = np.array([0.04, 0.05])
                local_control['freeze'] = mask
                local_system = optimcon(copy.deepcopy(spin_system), local_control)
                if variant == 5:
                    local_system['control']['freeze'] = np.array([], dtype=bool)
                _, fidelity, gradient, _ = grape_xy(wave, local_system, n_outputs=GrapeOutputs.GRADIENT)
                gradient = gradient[:, :, 0]
                label = f'f{fixture} r{form_idx} v{variant}'
                test_close(
                    label + ' frozen',
                    gradient[mask],
                    np.zeros(np.count_nonzero(mask)),
                    0,
                    0,
                    'frozen input derivatives must be exactly zero',
                )

                # Check objective preservation and unchanged unfrozen input derivatives
                # DIV: 76687448bf76e3ce12cbc8
                free_system = _unfrozen(local_system)
                _, free_fid, free_grad, _ = grape_xy(wave, free_system, n_outputs=GrapeOutputs.GRADIENT)
                free_grad = free_grad[:, :, 0]
                test_close(
                    label + ' value',
                    fidelity,
                    free_fid,
                    0,
                    0,
                    'freezing changes derivatives, not the propagated objective',
                )
                test_close(
                    label + ' pullback',
                    gradient[~mask],
                    free_grad[~mask],
                    1e-12,
                    1e-12,
                    'masking must follow the complete waveform-map pullback',
                )

                # Differentiate the public objective on free input coordinates
                for increment in (1e-3, 1e-4, np.finfo(float).eps ** (1 / 3)):
                    numerical = np.zeros(wave.shape)
                    for n in np.flatnonzero(~mask.ravel(order='F')):
                        idx = np.unravel_index(n, wave.shape, order='F')
                        plus = wave.copy()
                        minus = wave.copy()
                        plus[idx] = plus[idx] + increment
                        minus[idx] = minus[idx] - increment
                        _, fp, _, _ = grape_xy(plus, local_system, n_outputs=GrapeOutputs.FIDELITY)
                        _, fm, _, _ = grape_xy(minus, local_system, n_outputs=GrapeOutputs.FIDELITY)
                        numerical[idx] = (fp[0] - fm[0]) / (2 * increment)
                    test_close(
                        label + ' gradient',
                        gradient[~mask],
                        numerical[~mask],
                        1e-8,
                        1e-8,
                        'active gradients must agree with centred objective differences',
                    )

            # Check curvilinear masks after coupled and dimension-changing maps
            for variant in range(1, 10):
                local_control = copy.deepcopy(control)
                wave = waveform.copy()
                u2x = lambda u: u
                dx_du = lambda u: np.eye(np.size(u))
                if variant == 2:
                    u2x = lambda u: np.array([u[0] + 0.4 * u[1], 0.3 * u[0] + u[1]])
                    dx_du = lambda u: np.array([[1.0, 0.3], [0.4, 1.0]])
                elif variant == 3:
                    wave = np.vstack([waveform, [0.5, -0.7, 0.2]])
                    u2x = lambda u: np.array([u[0] + 0.4 * u[2], u[1] + 0.3 * u[2]])
                    dx_du = lambda u: np.array([[1.0, 0.0], [0.0, 1.0], [0.4, 0.3]])
                elif variant == 4:
                    wave = wave[:1, :]
                    u2x = lambda u: np.array([u[0], 0.6 * u[0]])
                    dx_du = lambda u: np.array([[1.0, 0.6]])
                elif variant >= 5:
                    wave = np.vstack([np.abs(wave[0, :]), 0.2 * wave[1, :]])
                    u2x = lambda u: np.array([u[0] * np.cos(u[1]), u[0] * np.sin(u[1])])
                    dx_du = lambda u: np.array(
                        [[np.cos(u[1]), np.sin(u[1])], [-u[0] * np.sin(u[1]), u[0] * np.cos(u[1])]]
                    )
                mask = np.zeros(wave.shape, dtype=bool)
                mask[0, 0] = True
                mask[-1, -1] = True
                if variant in (6, 7):
                    mask[:] = False
                if variant == 8:
                    local_control['integrator'] = 'trapezium'
                    local_control['pulse_dt'] = np.array([0.04, 0.05])
                if variant == 9:
                    local_control['distortion'] = [partial(firf, ker=[0.8, 0.4]), partial(spf, p=0.3)]
                    local_control['phase_cycle'] = np.array([[0.0, 0.7, 0.0]])
                local_control['penalties'] = ['NS']
                local_control['p_weights'] = 0.2
                local_control['freeze'] = mask
                local_system = optimcon(copy.deepcopy(spin_system), local_control)
                if variant == 6:
                    local_system['control']['freeze'] = np.array([], dtype=bool)
                label = f'curv f{fixture} r{form_idx} v{variant}'

                # Keep shape failures visible while allowing the remaining fixtures to run
                try:
                    _, fidelity, gradient, _ = grape_curv(
                        wave, u2x, dx_du, local_system, n_outputs=GrapeOutputs.GRADIENT
                    )
                except Exception as exception:
                    test_true(label + ' call', False, str(exception))
                    continue

                # Compare all objective channels with the unconstrained pullback
                free_system = _unfrozen(local_system)
                _, free_fid, free_grad, _ = grape_curv(wave, u2x, dx_du, free_system, n_outputs=GrapeOutputs.GRADIENT)
                test_close(
                    label + ' value',
                    fidelity,
                    free_fid,
                    0,
                    0,
                    'freezing must leave physical and penalty values unchanged',
                )
                full_mask = np.repeat(mask[:, :, np.newaxis], gradient.shape[2], axis=2)
                test_close(
                    label + ' frozen',
                    gradient[full_mask],
                    np.zeros(np.count_nonzero(full_mask)),
                    0,
                    0,
                    'curvilinear frozen coordinates must vanish in every objective channel',
                )
                test_close(
                    label + ' pullback',
                    gradient[~full_mask],
                    free_grad[~full_mask],
                    1e-12,
                    1e-12,
                    'free curvilinear coordinates must retain all Cartesian contributions',
                )

                # Differentiate the full public objective at three finite-difference increments
                for increment in (1e-4, 1e-5, np.finfo(float).eps ** (1 / 3)):
                    numerical = np.zeros(gradient.shape)
                    for n in np.flatnonzero(~mask.ravel(order='F')):
                        idx = np.unravel_index(n, wave.shape, order='F')
                        plus = wave.copy()
                        minus = wave.copy()
                        plus[idx] = plus[idx] + increment
                        minus[idx] = minus[idx] - increment
                        _, fp, _, _ = grape_curv(plus, u2x, dx_du, local_system, n_outputs=GrapeOutputs.FIDELITY)
                        _, fm, _, _ = grape_curv(minus, u2x, dx_du, local_system, n_outputs=GrapeOutputs.FIDELITY)
                        for k in range(np.size(fidelity)):
                            numerical[idx + (k,)] = (fp[k] - fm[k]) / (2 * increment)
                    test_close(
                        label + ' gradient',
                        gradient[~full_mask],
                        numerical[~full_mask],
                        1e-8,
                        1e-8,
                        'curvilinear derivatives must agree with objective differences',
                    )
                    print(
                        f'{label} h={increment:.1e} '
                        f'error={np.linalg.norm(gradient[~full_mask] - numerical[~full_mask]):.6e} '
                        f'reference={np.linalg.norm(numerical[~full_mask]):.6e}'
                    )

            # Preserve phase-only gradients and exact Hessians with power scaling
            local_control = copy.deepcopy(control)
            local_control['method'] = 'newton'
            local_control['amplitudes'] = np.array([[2.0, 3.0, 4.0]])
            local_control['freeze'] = np.array([[True, False, False]])
            local_control['phase_cycle'] = np.array([[0.0, 0.7, 0.0]])
            local_system = optimcon(copy.deepcopy(spin_system), local_control)
            phases = np.array([[0.2, -0.4, 0.7]])
            _, fidelity, gradient, hessian = grape_phase(phases, local_system, n_outputs=GrapeOutputs.HESSIAN)
            free_system = _unfrozen(local_system)
            _, free_fid, free_grad, free_hess = grape_phase(phases, free_system, n_outputs=GrapeOutputs.HESSIAN)
            free_grad[0, 0, 0] = 0
            free_hess[0, :, 0] = 0
            free_hess[:, 0, 0] = 0
            test_close('phase value', fidelity, free_fid, 0, 0, 'phase freezing preserves values')
            test_close(
                'phase gradient',
                gradient,
                free_grad,
                1e-12,
                1e-12,
                'phase freezing preserves free derivatives',
            )
            test_close(
                'phase Hessian',
                hessian,
                free_hess,
                1e-12,
                1e-12,
                'phase freezing preserves free curvature',
            )

            # Cover supported exact Hessians with phase mixing and asymmetric freezing
            methods = ['newton', 'goodwin', 'newton']
            for method_idx in (1, 2, 3):
                if (form_idx == 2) and (method_idx == 3):
                    continue
                local_control = copy.deepcopy(control)
                local_control['method'] = methods[method_idx - 1]
                local_control['phase_cycle'] = np.array([[0.0, 0.7, 0.0]])
                mask = np.zeros(waveform.shape, dtype=bool)
                mask[0, 0] = True
                mask[1, 2] = True
                local_control['freeze'] = mask
                if method_idx == 3:
                    local_control['drifts'] = [[0.7 * lz - 1j * 0.3 * sps.diags([0.0, 1.0, 1.0, 0.0])]]
                local_system = optimcon(copy.deepcopy(spin_system), local_control)
                _, fidelity, gradient, hessian = grape_xy(waveform, local_system, n_outputs=GrapeOutputs.HESSIAN)
                gradient = gradient[:, :, 0]
                hessian = hessian[:, :, 0]
                label = f'f{fixture} r{form_idx} m{method_idx}'
                test_close(
                    label + ' frozen gradient',
                    gradient[mask],
                    np.zeros(np.count_nonzero(mask)),
                    0,
                    0,
                    'exact-Hessian calls must preserve frozen gradient zeros',
                )
                test_close(
                    label + ' frozen rows',
                    hessian[mask.ravel(order='F'), :],
                    np.zeros((np.count_nonzero(mask), mask.size)),
                    0,
                    0,
                    'frozen input Hessian rows must be zero',
                )
                test_close(
                    label + ' frozen columns',
                    hessian[:, mask.ravel(order='F')],
                    np.zeros((mask.size, np.count_nonzero(mask))),
                    0,
                    0,
                    'frozen input Hessian columns must be zero',
                )
                free_system = _unfrozen(local_system)
                _, free_fid, _, _ = grape_xy(waveform, free_system, n_outputs=GrapeOutputs.FIDELITY)
                test_close(
                    label + ' value',
                    fidelity,
                    free_fid,
                    0,
                    0,
                    'Hessian masking must not change the objective',
                )

                # Compare active curvature with finite differences of production gradients
                for increment in (1e-3, 1e-4, np.finfo(float).eps ** (1 / 3)):
                    numerical = np.zeros((waveform.size, waveform.size))
                    for n in np.flatnonzero(~mask.ravel(order='F')):
                        idx = np.unravel_index(n, waveform.shape, order='F')
                        plus = waveform.copy()
                        minus = waveform.copy()
                        plus[idx] = plus[idx] + increment
                        minus[idx] = minus[idx] - increment
                        _, _, gp, _ = grape_xy(plus, local_system, n_outputs=GrapeOutputs.GRADIENT)
                        _, _, gm, _ = grape_xy(minus, local_system, n_outputs=GrapeOutputs.GRADIENT)
                        gp = gp[:, :, 0]
                        gm = gm[:, :, 0]
                        numerical[:, n] = (gp.ravel(order='F') - gm.ravel(order='F')) / (2 * increment)
                    test_close(
                        label + ' Hessian',
                        hessian,
                        numerical,
                        1e-8,
                        1e-8,
                        'active Hessians must differentiate the constrained gradient',
                    )

            # Preserve the direct Liouville engine mask without ensemble maps
            if form_idx == 1:
                direct_control = copy.deepcopy(control)
                direct_control['freeze'] = mask
                direct_system = optimcon(copy.deepcopy(spin_system), direct_control)
                _, _, direct_grad, _ = grape_liouv(
                    direct_system,
                    control['drifts'][0],
                    control['operators'],
                    waveform,
                    control['rho_init'][0],
                    control['rho_targ'][0],
                    'real',
                    n_outputs=GrapeOutputs.GRADIENT,
                )
                direct_system['control']['freeze'] = np.array([], dtype=bool)
                _, _, free_grad, _ = grape_liouv(
                    direct_system,
                    control['drifts'][0],
                    control['operators'],
                    waveform,
                    control['rho_init'][0],
                    control['rho_targ'][0],
                    'real',
                    n_outputs=GrapeOutputs.GRADIENT,
                )
                free_grad[mask] = 0
                test_close(
                    'direct engine mask',
                    direct_grad,
                    free_grad,
                    0,
                    0,
                    'direct engine calls must retain their existing mask semantics',
                )
            else:
                direct_control = copy.deepcopy(control)
                direct_control['freeze'] = mask
                direct_system = optimcon(copy.deepcopy(spin_system), direct_control)
                _, _, direct_grad, _ = grape_hilb(
                    direct_system,
                    control['drifts'][0],
                    control['operators'],
                    waveform,
                    control['rho_init'][0],
                    control['rho_targ'][0],
                    'real',
                    n_outputs=GrapeOutputs.GRADIENT,
                )
                direct_system['control']['freeze'] = np.array([], dtype=bool)
                _, _, free_grad, _ = grape_hilb(
                    direct_system,
                    control['drifts'][0],
                    control['operators'],
                    waveform,
                    control['rho_init'][0],
                    control['rho_targ'][0],
                    'real',
                    n_outputs=GrapeOutputs.GRADIENT,
                )
                test_close(
                    'direct Hilbert mask',
                    direct_grad,
                    free_grad,
                    0,
                    0,
                    'direct Hilbert calls retain their existing unmasked derivatives',
                )

    # Frozen long intervals must not request unreachable physical derivatives
    stroboscopic_steady_state = True
    if stroboscopic_steady_state:
        spin_system['bas'] = {'formalism': 'sphten-liouv'}
        spin_system['tols']['stst_tol'] = 1e-10
        control = {}
        control['isotopes'] = ['1H']
        control['channels'] = np.array([[1], [1]])
        control['operators'] = [0.2 * np.diag([0.0, 1.0, -1.0, 0.0]), 0.3 * np.diag([0.0, 0.0, 1.0, -1.0])]
        drift = np.diag([0, 0.3 - 0.1j, -0.3 - 0.1j, 0.2 - 0.1j])
        drift[3, 0] = -0.02j
        control['drifts'] = [[drift]]
        control['rho_init'] = [np.array([1.0, 0.0, 0.0, 0.0])]
        control['rho_targ'] = [np.array([0.0, 0.0, 0.0, 1.0])]
        control['pwr_levels'] = 1
        control['pulse_dt'] = np.array([0.02, 0.03, 0.03, 1e5])
        control['freeze'] = np.hstack([np.zeros((2, 2), dtype=bool), np.ones((2, 2), dtype=bool)])
        control['distortion'] = [partial(firf, ker=[0.8, 0.4])]
        control['method'] = 'rbfgs'
        control['max_iter'] = 0
        control['plotting'] = []
        control['steady'] = True
        control['budget'] = 1
        local_system = optimcon(copy.deepcopy(spin_system), control)
        _, fidelity, gradient, _ = grape_xy(
            np.array([[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]), local_system, n_outputs=GrapeOutputs.GRADIENT
        )
        test_true(
            'steady frozen delay',
            bool(np.all(np.isfinite(fidelity))) and bool(np.all(np.isfinite(gradient))),
            'a physically frozen long delay must not request its derivative',
        )

        # A rank-one distortion cancels the free phase-cycled input at the long delay
        control['freeze'] = np.hstack(
            [np.zeros((2, 2), dtype=bool), np.ones((2, 1), dtype=bool), np.array([[True], [False]])]
        )
        control['distortion'] = [_cancel_last]
        control['phase_cycle'] = np.array([[0.0, np.pi / 4, 0.0]])
        local_system = optimcon(copy.deepcopy(spin_system), control)
        _, fidelity, gradient, _ = grape_xy(
            np.array([[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]), local_system, n_outputs=GrapeOutputs.GRADIENT
        )
        test_true(
            'phase-cancelled frozen delay',
            bool(np.all(np.isfinite(fidelity))) and bool(np.all(np.isfinite(gradient))),
            'composed Jacobians must identify cancelled physical derivatives',
        )


def _unfrozen(system: dict) -> dict:
    """A copy of the system with an empty freeze mask, leaving the caller's mask in place."""

    # A new top level and a new control, so the caller's mask is left in place
    free_system = dict(system)
    free_system['control'] = dict(system['control'])
    free_system['control']['freeze'] = np.array([], dtype=bool)
    return free_system


def _cancel_last(waveform: np.ndarray, n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM):
    """Final [2 x nsteps] map and its [2*nsteps x 2*nsteps] Jacobian."""

    # Sum the last step's two channels into the first and zero the second, with the matching Jacobian
    rows = (waveform.shape[1] - 1) * waveform.shape[0] + np.arange(2)
    J = np.eye(waveform.size)
    J[rows, :] = 0
    J[rows[0], rows] = 1
    waveform = waveform.copy()
    waveform[:, -1] = [np.sum(waveform[:, -1]), 0.0]
    return waveform, sps.csc_matrix(J)
