"""
Tests small optimal-control support paths. Syntax:

    test_optimcon_support_paths()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test covers penalty functions, trapezium-product derivatives,
objective-function collection, and small line-search helper paths.

Translated from test_optimcon_support_paths.m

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

from spintropy import (
    alpha_conds,
    bracketing,
    cubic_interp,
    DistortionOutputs,
    GrapeOutputs,
    objeval,
    pauli,
    penalty,
    sectioning,
    trapdiff,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_optimcon_support_paths():
    """penalty(), trapdiff(), objeval(), and line-search helpers must pass small deterministic checks."""

    # Make a minimal quiet Spinach object for low-level helper calls
    spin_system = local_spin_system()

    # Check the no-penalty path
    waveform = np.array(
        [
            [-2.0, -0.5, 0.25, 2.0, 0.75, -1.25],
            [1.5, -1.5, 0.10, -0.1, 0.50, 1.25],
        ]
    )
    pen_none, grad_none, hess_none = penalty(waveform, 'none', -1, 1, n_outputs=DistortionOutputs.HESSIAN)
    test_close('penalty none term', pen_none, 0, 0, 0, 'the none penalty must have zero value')
    test_close(
        'penalty none gradient', grad_none, np.zeros(waveform.shape), 0, 0, 'the none penalty must have zero gradient'
    )
    test_close(
        'penalty none Hessian',
        hess_none,
        np.zeros((waveform.size, waveform.size)),
        0,
        0,
        'the none penalty must have zero Hessian',
    )

    # Check the norm-square penalty against its closed form
    pen_ns, grad_ns, hess_ns = penalty(waveform, 'NS', -1, 1, n_outputs=DistortionOutputs.HESSIAN)
    pen_ns_ref = np.sum(waveform**2) / waveform.shape[1]
    grad_ns_ref = 2 * waveform / waveform.shape[1]
    hess_ns_ref = 2 * np.eye(waveform.size) / waveform.shape[1]
    test_close(
        'penalty NS term', pen_ns, pen_ns_ref, 1e-14, 1e-14, 'NS penalty value is the mean squared waveform norm'
    )
    test_close(
        'penalty NS gradient',
        grad_ns,
        grad_ns_ref,
        1e-14,
        1e-14,
        'NS penalty gradient is twice the waveform divided by the number of time points',
    )
    test_close(
        'penalty NS Hessian', hess_ns, hess_ns_ref, 1e-14, 1e-14, 'NS penalty Hessian is a scaled identity matrix'
    )

    # Check the spillout penalty against explicit clipping residuals
    pen_sns, grad_sns, hess_sns = penalty(waveform, 'SNS', -1, 1, n_outputs=DistortionOutputs.HESSIAN)
    spill_hi = np.maximum(waveform - 1, 0)
    spill_lo = np.minimum(waveform + 1, 0)
    pen_sns_ref = np.sum(spill_hi**2) + np.sum(spill_lo**2)
    pen_sns_ref = pen_sns_ref / waveform.shape[1]
    grad_sns_ref = 2 * (spill_hi + spill_lo) / waveform.shape[1]
    spill_mask = (np.abs(spill_hi) + np.abs(spill_lo)) > 0
    hess_sns_ref = 2 * np.diag(spill_mask.ravel(order='F'))
    hess_sns_ref = hess_sns_ref / waveform.shape[1]
    test_close(
        'penalty SNS term',
        pen_sns,
        pen_sns_ref,
        1e-14,
        1e-14,
        'SNS penalty value is the mean square distance outside the bounds',
    )
    test_close(
        'penalty SNS gradient',
        grad_sns,
        grad_sns_ref,
        1e-14,
        1e-14,
        'SNS penalty gradient is twice the clipping residual divided by the number of time points',
    )
    test_close(
        'penalty SNS Hessian',
        hess_sns,
        hess_sns_ref,
        1e-14,
        1e-14,
        'SNS penalty Hessian is diagonal on points outside the bounds',
    )

    # Check the derivative norm-square gradient by finite differences
    pen_dns, grad_dns, hess_dns = penalty(waveform, 'DNS', -10, 10, n_outputs=DistortionOutputs.HESSIAN)
    grad_dns_ref = local_finite_grad(
        lambda x: local_penalty_term(x, waveform.shape, 'DNS', -10, 10), waveform.ravel(order='F')
    )
    test_true('penalty DNS finite term', np.isfinite(pen_dns), 'DNS penalty value must be finite for a small waveform')
    test_close(
        'penalty DNS gradient',
        grad_dns.ravel(order='F'),
        grad_dns_ref,
        1e-6,
        1e-6,
        'DNS penalty gradient must match centred finite differences',
    )
    test_true(
        'penalty DNS Hessian shape',
        hess_dns.shape == (waveform.size, waveform.size),
        'DNS penalty Hessian must be square over waveform elements',
    )

    # Check the amplitude spillout path on Cartesian controls
    amp_waveform = np.array(
        [
            [0.50, 2.00, -0.25, 0.20],
            [0.50, 0.50, 1.50, -0.10],
            [-0.40, 0.20, 1.20, -1.60],
            [0.30, -0.10, 0.90, -0.40],
        ]
    )
    pen_snsa, grad_snsa, hess_snsa = penalty(amp_waveform, 'SNSA', 0, 1, n_outputs=DistortionOutputs.HESSIAN)
    amp_snsa = np.array(
        [
            np.sqrt(amp_waveform[0, :] ** 2 + amp_waveform[1, :] ** 2),
            np.sqrt(amp_waveform[2, :] ** 2 + amp_waveform[3, :] ** 2),
        ]
    )
    spill_snsa = np.maximum(amp_snsa - 1, 0)
    pen_snsa_ref = np.sum(spill_snsa**2) / amp_waveform.shape[1]
    ch_map_snsa = amp_snsa > 1
    rad_scale = np.zeros(amp_snsa.shape)
    rad_scale[ch_map_snsa] = 2 * (amp_snsa[ch_map_snsa] - 1) / (amp_snsa[ch_map_snsa] * amp_waveform.shape[1])
    grad_snsa_ref = np.zeros(amp_waveform.shape)
    grad_snsa_ref[0, :] = rad_scale[0, :] * amp_waveform[0, :]
    grad_snsa_ref[1, :] = rad_scale[0, :] * amp_waveform[1, :]
    grad_snsa_ref[2, :] = rad_scale[1, :] * amp_waveform[2, :]
    grad_snsa_ref[3, :] = rad_scale[1, :] * amp_waveform[3, :]
    hess_snsa_ref = local_finite_hess(
        lambda x: local_penalty_grad(x, amp_waveform.shape, 'SNSA', 0, 1), amp_waveform.ravel(order='F')
    )
    test_true('penalty SNSA active', pen_snsa > 0, 'SNSA penalty must detect amplitudes above the ceiling')
    test_close(
        'penalty SNSA term',
        pen_snsa,
        pen_snsa_ref,
        1e-14,
        1e-14,
        'SNSA penalty value must match amplitude spillout beyond the ceiling',
    )
    test_close(
        'penalty SNSA gradient',
        grad_snsa,
        grad_snsa_ref,
        1e-14,
        1e-14,
        'SNSA penalty gradient must match the Cartesian radial projection',
    )
    test_close(
        'penalty SNSA Hessian finite diff',
        hess_snsa,
        hess_snsa_ref,
        1e-6,
        1e-6,
        'SNSA penalty Hessian must match centred finite differences of its gradient',
    )

    # Check trapezium derivative matrices against centred finite differences
    S = pauli(2)
    Hd = [2 * np.pi * 3 * S['z'] + 0.1 * S['x'], -2 * np.pi * 2 * S['z'] + 0.2 * S['y']]
    Hc = S['x'] + 0.3 * S['z']
    dt = 1e-3
    cL = 2.0
    cR = -1.5
    DL, DR = trapdiff(spin_system, Hd, Hc, dt, cL, cR)

    # Rebuild the trapezium generator and its edge directions explicitly
    H_dir_L = (1 / 2) * Hc + 1j * dt * (np.sqrt(3) / 12) * (Hc @ Hd[1] - Hd[1] @ Hc)
    H_dir_R = (1 / 2) * Hc + 1j * dt * (np.sqrt(3) / 12) * (Hd[0] @ Hc - Hc @ Hd[0])
    H = (Hd[0] + Hd[1]) / 2 + cL * H_dir_L + cR * H_dir_R

    # Reference derivatives by centred finite differences of the propagator
    dc = np.finfo(float).eps ** (1 / 3)
    DL_ref = (
        sla.expm((-1j * dt * (H + dc * H_dir_L)).toarray()) - sla.expm((-1j * dt * (H - dc * H_dir_L)).toarray())
    ) / (2 * dc)
    DR_ref = (
        sla.expm((-1j * dt * (H + dc * H_dir_R)).toarray()) - sla.expm((-1j * dt * (H - dc * H_dir_R)).toarray())
    ) / (2 * dc)
    test_close(
        'trapdiff left derivative',
        DL,
        DL_ref,
        1e-10,
        1e-10,
        'left-edge trapezium derivative must match finite differences',
    )
    test_close(
        'trapdiff right derivative',
        DR,
        DR_ref,
        1e-10,
        1e-10,
        'right-edge trapezium derivative must match finite differences',
    )

    # Check objective evaluation for fidelity, gradient, and Hessian collection
    data = local_data((2, 1))
    x = np.array([0.2, -0.4])

    # objeval() updates the data dict, so each call below gets its own copy
    # and sees counters starting from zero
    # KEEP: 44491d6beeee0f7a64efcb
    data_fx, fx, _, _ = objeval(x, local_objective, copy.deepcopy(data), spin_system, n_outputs=GrapeOutputs.FIDELITY)
    test_close(
        'objeval value',
        fx,
        local_total_objective(x),
        1e-14,
        1e-14,
        'objeval must combine fidelity and penalty terms by subtraction',
    )
    test_true(
        'objeval value count', data_fx['count']['fx'] == 1, 'objective-value calls must increment the value counter'
    )
    data_grad, fx_grad, grad, _ = objeval(
        x, local_objective, copy.deepcopy(data), spin_system, n_outputs=GrapeOutputs.GRADIENT
    )
    test_close(
        'objeval gradient value',
        fx_grad,
        local_total_objective(x),
        1e-14,
        1e-14,
        'gradient calls must return the same objective value',
    )
    test_close(
        'objeval gradient',
        grad,
        local_total_gradient(x),
        1e-14,
        1e-14,
        'objeval must combine gradient channels by subtraction',
    )
    test_true(
        'objeval gradient counts',
        (data_grad['count']['fx'] == 1) and (data_grad['count']['gfx'] == 1),
        'gradient calls must increment value and gradient counters',
    )
    data_hess, fx_hess, grad_hess, hess = objeval(
        x, local_objective, copy.deepcopy(data), spin_system, n_outputs=GrapeOutputs.HESSIAN
    )
    test_close(
        'objeval Hessian value',
        fx_hess,
        local_total_objective(x),
        1e-14,
        1e-14,
        'Hessian calls must return the same objective value',
    )
    test_close(
        'objeval Hessian gradient',
        grad_hess,
        local_total_gradient(x),
        1e-14,
        1e-14,
        'Hessian calls must return the combined gradient',
    )
    test_close(
        'objeval Hessian',
        hess,
        local_total_hessian(),
        1e-14,
        1e-14,
        'objeval must combine Hessian channels by subtraction',
    )
    test_true(
        'objeval Hessian counts',
        (data_hess['count']['fx'] == 1) and (data_hess['count']['gfx'] == 1) and (data_hess['count']['hfx'] == 1),
        'Hessian calls must increment all objective counters',
    )

    # Check direct line-search condition helpers
    spin_system['control'] = {}
    spin_system['control']['freeze'] = None
    spin_system['control']['ls_c1'] = 1e-2
    spin_system['control']['ls_c2'] = 0.9
    spin_system['control']['ls_tau1'] = 3
    spin_system['control']['ls_tau2'] = 0.1
    spin_system['control']['ls_tau3'] = 0.5
    direction = np.array([2.0, -4.0])
    gfx_0 = direction
    gfx_1 = np.array([1.6, -3.2])
    test_true(
        'alpha_conds monotonic',
        alpha_conds(0, None, 1, 2, None, None, None, spin_system),
        'monotonic line-search test must accept a larger objective value',
    )
    test_true(
        'alpha_conds Armijo',
        alpha_conds(1, 0.1, -5, -3.2, gfx_0, None, direction, spin_system),
        'Armijo test must accept sufficient ascent',
    )
    test_true(
        'alpha_conds curvature',
        alpha_conds(2, None, None, None, gfx_0, gfx_1, direction, spin_system),
        'strong Wolfe curvature test must accept the reduced directional derivative',
    )
    alpha_cubic, fx_cubic = cubic_interp(0, 1, 0, 1, 0, 1, 0, -1)
    test_close(
        'cubic_interp maximiser',
        alpha_cubic,
        0.5,
        1e-14,
        1e-14,
        'Hermite cubic with opposite endpoint slopes has its maximum halfway',
    )
    test_close(
        'cubic_interp value', fx_cubic, 0.25, 1e-14, 1e-14, 'the corresponding cubic maximum value is one quarter'
    )

    # Check bracketing accepts a short ascent step on a concave quadratic
    data_line = local_data((2, 1))
    x_0 = np.array([0.0, 0.0])
    data_line, fx_0, gfx_0, _ = objeval(
        x_0, local_line_objective, data_line, spin_system, n_outputs=GrapeOutputs.GRADIENT
    )
    direction = gfx_0
    br_a, br_b, alpha_br, fx_br, gfx_br, next_act, data_line = bracketing(
        local_line_objective, 0.1, direction, x_0, fx_0, gfx_0, data_line, spin_system
    )
    test_true(
        'bracketing immediate acceptance',
        next_act == 'none',
        'a conservative ascent step on a concave quadratic should satisfy Wolfe tests',
    )
    test_close(
        'bracketing step length',
        alpha_br,
        0.1,
        1e-14,
        1e-14,
        'accepted conservative trial step should be returned unchanged',
    )
    test_true('bracketing objective increase', fx_br > fx_0, 'accepted line-search step must increase the objective')
    test_true(
        'bracketing gradient shape',
        gfx_br.shape == gfx_0.shape,
        'bracketing must return a gradient vector with the original dimensions',
    )

    # Check sectioning recovers the bracketed maximum of the same quadratic
    a = {'alpha': 0, 'fx': fx_0, 'gfx': gfx_0}
    b = {'alpha': 1}
    _, b['fx'], b['gfx'], _ = objeval(
        x_0 + b['alpha'] * direction,
        local_line_objective,
        local_data((2, 1)),
        spin_system,
        n_outputs=GrapeOutputs.GRADIENT,
    )
    alpha_sec, fx_sec, gfx_sec, exitflag, _ = sectioning(
        local_line_objective, a, b, x_0, fx_0, gfx_0, direction, local_data((2, 1)), spin_system
    )
    test_close(
        'sectioning step length',
        alpha_sec,
        0.5,
        1e-12,
        1e-12,
        'sectioning must locate the one-dimensional quadratic maximum',
    )
    test_close('sectioning objective', fx_sec, 0, 1e-12, 1e-12, 'the quadratic objective reaches zero at its target')
    test_close(
        'sectioning gradient',
        gfx_sec,
        np.zeros(gfx_sec.shape),
        1e-12,
        1e-12,
        'the gradient must vanish at the quadratic maximum',
    )
    test_true('sectioning exit flag', exitflag == 0, 'sectioning should report successful Wolfe acceptance')


def local_spin_system():
    """Build a minimal quiet Spinach object for matrix-level helpers."""

    # Quiet output, no feature toggles, and small-matrix propagator settings
    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': []},
        'tols': {'small_matrix': 64, 'prop_chop': 1e-14},
        'bas': {'formalism': 'zeeman-hilb'},
    }
    return spin_system


def local_data(x_shape):
    """Build the optimisation workspace fields used by objeval()."""

    # Waveform shape and objective call counters
    data = {'x_shape': x_shape, 'count': {'fx': 0, 'gfx': 0, 'hfx': 0}}
    return data


def local_penalty_term(x, wf_size, pen_type, fb, cb):
    """Evaluate only the scalar penalty value for finite differences."""

    # Single-output penalty call on the folded waveform
    term, _, _ = penalty(x.reshape(wf_size, order='F'), pen_type, fb, cb)
    return term


def local_finite_grad(fun, x):
    """Compute a centred finite-difference gradient."""

    # Central differences element by element
    step_size = np.finfo(float).eps ** (1 / 3)
    grad = np.zeros(x.shape)
    for n in range(x.size):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[n] = x_plus[n] + step_size
        x_minus[n] = x_minus[n] - step_size
        grad[n] = (fun(x_plus) - fun(x_minus)) / (2 * step_size)
    return grad


def local_finite_hess(fun, x):
    """Compute a centred finite-difference Hessian."""

    # Central differences of the gradient, one column per element
    step_size = np.finfo(float).eps ** (1 / 3)
    grad = fun(x)
    hess = np.zeros((grad.size, x.size))
    for n in range(x.size):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[n] = x_plus[n] + step_size
        x_minus[n] = x_minus[n] - step_size
        hess[:, n] = (fun(x_plus) - fun(x_minus)) / (2 * step_size)
    return hess


def local_penalty_grad(x, wf_size, pen_type, fb, cb):
    """Evaluate only the penalty gradient for finite differences."""

    # Two-output penalty call on the folded waveform
    _, grad, _ = penalty(x.reshape(wf_size, order='F'), pen_type, fb, cb, n_outputs=DistortionOutputs.JACOBIAN)
    return grad.ravel(order='F')


def local_objective(
    x, _spin_system, n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY
) -> tuple[dict, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Define a two-channel objective with a penalty-like second component."""

    # Mark the trajectory data so its origin is identifiable
    traj_data = {'marker': 'local_objective'}

    # Quadratic residual against a fixed target
    target = np.array([[1.0], [-2.0]])
    residual = x - target

    # Fidelity channel and penalty-like channel
    # DIV: 5afc89f5caf2eb9efa1217
    fidelity = np.zeros(2)
    fidelity[0] = -np.sum(residual**2)
    fidelity[1] = 0.1 * np.sum(x**2)

    # Gradient channels over waveform elements
    grad = None
    if n_outputs > 2:
        grad = np.zeros((*x.shape, 2))
        grad[:, :, 0] = -2 * residual
        grad[:, :, 1] = 0.2 * x

    # Hessian channels over waveform elements
    hess = None
    if n_outputs > 3:
        hess = np.zeros((x.size, x.size, 2))
        hess[:, :, 0] = -2 * np.eye(x.size)
        hess[:, :, 1] = 0.2 * np.eye(x.size)
    return traj_data, fidelity, grad, hess


def local_total_objective(x):
    """Return the scalar objective assembled by objeval()."""

    # Combined fidelity minus penalty channel
    target = np.array([1.0, -2.0])
    residual = x - target
    value = -np.sum(residual**2) - 0.1 * np.sum(x**2)
    return value


def local_total_gradient(x):
    """Return the vector gradient assembled by objeval()."""

    # Combined gradient of both channels
    target = np.array([1.0, -2.0])
    residual = x - target
    grad = -2 * residual - 0.2 * x
    return grad


def local_total_hessian():
    """Return the Hessian assembled by objeval()."""

    # Combined Hessian of both channels
    hess = -2.2 * np.eye(2)
    return hess


def local_line_objective(
    x, _spin_system, n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY
) -> tuple[dict, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Define a concave quadratic objective for line-search tests."""

    # Mark the trajectory data so its origin is identifiable
    traj_data = {'marker': 'local_line_objective'}

    # Concave quadratic around a fixed target
    target = np.array([[1.0], [-2.0]])
    residual = x - target

    # Scalar fidelity as a one-element channel vector
    # DIV: 153028ac64748579a9c1d1
    fidelity = np.array([-np.sum(residual**2)])

    # Single gradient channel with an explicit channel axis
    grad = None
    if n_outputs > 2:
        grad = (-2 * residual)[:, :, np.newaxis]

    # Single Hessian channel with an explicit channel axis
    hess = None
    if n_outputs > 3:
        hess = (-2 * np.eye(x.size))[:, :, np.newaxis]
    return traj_data, fidelity, grad, hess
