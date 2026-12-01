"""
Tests remaining dynamic optimal-control helper paths. Syntax:

    test_dynamic_optimcon_remaining()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test covers the remaining optimcon helpers with small deterministic
fixtures: waveform distortions, FIR kernel estimation, quasi-Newton
updates, Hessian handling, waveform utilities, GRAPE wrappers, Liouville
GRAPE derivatives, TGRAPE duration gradients, fmaxnewton zero-iteration
handling, and diagnostic plotting smoke paths.

Translated from test_dynamic_optimcon_remaining.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import (
    amp_root,
    amp_tanh,
    aux_mat,
    bfgs,
    bfgs_upd,
    ctrl_trajan,
    DistortionOutputs,
    drifts,
    ensemble,
    fapt2sfo,
    firf,
    fmaxnewton,
    grape_coop,
    grape_curv,
    grape_liouv,
    grape_phase,
    grape_xy,
    GrapeOutputs,
    hess_reorder,
    hessreg,
    inst_freq,
    kernelest,
    lbfgs,
    marange,
    no_dist,
    non_orth,
    optimcon,
    pauli,
    spf,
    szf,
    tgrape,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_optimcon_remaining():
    """Remaining optimcon helper functions must pass small deterministic regression checks."""

    # Run independent groups of small checks
    _local_check_distortions()
    _local_check_quasi_newton()
    _local_check_wave_utils()
    _local_check_grape_family()


def _local_check_distortions() -> None:
    """Waveform distortion and FIR kernel estimation checks."""

    # Make a non-degenerate two-channel waveform
    waveform = np.array([[0.10, 0.40, -0.20, 1.00], [0.20, -0.30, 0.50, -0.50]])

    # Check the identity distortion and its Jacobian
    wave_none, j_none = no_dist(waveform, DistortionOutputs.JACOBIAN)
    test_close('no_dist identity', wave_none, waveform, 0, 0, 'no_dist must leave the waveform unchanged')
    test_close(
        'no_dist Jacobian',
        j_none,
        sps.eye(waveform.size),
        0,
        0,
        'no_dist must return the vectorised identity Jacobian',
    )

    # Check non-orthogonal channel mixing against its closed form
    xy_ang = 60
    wave_non, j_non = non_orth(waveform, xy_ang, DistortionOutputs.JACOBIAN)
    wave_non_ref = np.vstack(
        [
            waveform[0, :] + np.cos(np.deg2rad(xy_ang)) * waveform[1, :],
            np.sin(np.deg2rad(xy_ang)) * waveform[1, :],
        ]
    )
    test_close(
        'non_orth waveform',
        wave_non,
        wave_non_ref,
        1e-14,
        1e-14,
        'non_orth must tilt the Y channel by the requested angle',
    )
    _local_check_jacobian(
        'non_orth Jacobian',
        lambda x: non_orth(np.reshape(x, waveform.shape, order='F'), xy_ang)[0],
        waveform,
        j_non,
        1e-9,
    )

    # Check FIR filtering against explicit complex convolution
    ker = np.array([1.00, 0.25 + 0.10j, -0.15])
    wave_fir, j_fir = firf(waveform, ker, DistortionOutputs.JACOBIAN)
    wave_fir_ref = _local_firf_ref(waveform, ker)
    test_close(
        'firf waveform',
        wave_fir,
        wave_fir_ref,
        1e-14,
        1e-14,
        'firf must match truncated causal complex convolution',
    )
    _local_check_jacobian(
        'firf Jacobian',
        lambda x: firf(np.reshape(x, waveform.shape, order='F'), ker)[0],
        waveform,
        j_fir,
        1e-9,
    )

    # Check the single-pole filter recurrence and Jacobian
    pole = 0.35 + 0.15j
    wave_spf, j_spf = spf(waveform, pole, DistortionOutputs.JACOBIAN)
    wave_spf_ref = _local_spf_ref(waveform, pole)
    test_close(
        'spf waveform',
        wave_spf,
        wave_spf_ref,
        1e-14,
        1e-14,
        'spf must match the causal single-pole recurrence',
    )
    _local_check_jacobian(
        'spf Jacobian',
        lambda x: spf(np.reshape(x, waveform.shape, order='F'), pole)[0],
        waveform,
        j_spf,
        1e-9,
    )

    # Check the single-zero filter recurrence and Jacobian
    zero = 0.20 + 0.10j
    wave_szf, j_szf = szf(waveform, zero, DistortionOutputs.JACOBIAN)
    wave_szf_ref = _local_szf_ref(waveform, zero)
    test_close(
        'szf waveform',
        wave_szf,
        wave_szf_ref,
        1e-14,
        1e-14,
        'szf must match the causal single-zero recurrence',
    )
    _local_check_jacobian(
        'szf Jacobian',
        lambda x: szf(np.reshape(x, waveform.shape, order='F'), zero)[0],
        waveform,
        j_szf,
        1e-9,
    )

    # Check hyperbolic-tangent amplifier compression
    sat_lvl = 2.0
    wave_tanh, j_tanh = amp_tanh(waveform, sat_lvl, DistortionOutputs.JACOBIAN)
    wave_tanh_ref = _local_amp_tanh_ref(waveform, sat_lvl)
    amp_tanh_val = np.sqrt(np.sum(wave_tanh**2, axis=0))
    test_close(
        'amp_tanh waveform',
        wave_tanh,
        wave_tanh_ref,
        1e-14,
        1e-14,
        'amp_tanh must preserve phase and apply tanh amplitude compression',
    )
    test_true(
        'amp_tanh saturation',
        np.all(amp_tanh_val < sat_lvl),
        'amp_tanh amplitudes must remain below the saturation level',
    )
    _local_check_jacobian(
        'amp_tanh Jacobian',
        lambda x: amp_tanh(np.reshape(x, waveform.shape, order='F'), sat_lvl)[0],
        waveform,
        j_tanh,
        1e-8,
    )

    # Check root-sigmoidal amplifier compression
    shape = 4
    wave_root, j_root = amp_root(waveform, sat_lvl, shape, DistortionOutputs.JACOBIAN)
    wave_root_ref = _local_amp_root_ref(waveform, sat_lvl, shape)
    amp_root_val = np.sqrt(np.sum(wave_root**2, axis=0))
    test_close(
        'amp_root waveform',
        wave_root,
        wave_root_ref,
        1e-14,
        1e-14,
        'amp_root must preserve phase and apply root-sigmoid compression',
    )
    test_true(
        'amp_root monotonic compression',
        np.all(amp_root_val <= np.sqrt(np.sum(waveform**2, axis=0))),
        'amp_root must not increase radial amplitudes',
    )
    _local_check_jacobian(
        'amp_root Jacobian',
        lambda x: amp_root(np.reshape(x, waveform.shape, order='F'), sat_lvl, shape)[0],
        waveform,
        j_root,
        1e-8,
    )

    # Check causal FIR kernel estimation with all solver paths
    x = np.array([1.0, 0.0, -1.0, 2.0, 1.0, -2.0, 3.0])
    h_ref = np.array([0.60, -0.20, 0.10])
    y = np.convolve(x, h_ref)
    y = y[: x.size]
    methods = ['backslash', 'pinv', 'svd']
    for method in methods:
        h_est = kernelest(x, y, h_ref.size, method, 'causal')
        test_close(
            'kernelest ' + method,
            h_est,
            h_ref,
            1e-12,
            1e-12,
            'kernelest must recover a full-rank causal FIR kernel',
        )
    h_tikh = kernelest(x, y, h_ref.size, 'tikh', 'causal', 1e-12)
    test_close(
        'kernelest tikh',
        h_tikh,
        h_ref,
        1e-8,
        1e-8,
        'Tikhonov-regularised kernel estimation must approach the exact kernel',
    )

    # Check same-alignment kernel estimation
    conv_mat = sla.toeplitz(
        np.concatenate([x, np.zeros(h_ref.size - 1)]),
        np.concatenate([[x[0]], np.zeros(h_ref.size - 1)]),
    )
    row_start = h_ref.size // 2 + 1
    y_same = conv_mat[(row_start - 1) : (row_start - 1 + x.size), :] @ h_ref
    h_same = kernelest(x, y_same, h_ref.size, 'backslash', 'same')
    test_close(
        'kernelest same align',
        h_same,
        h_ref,
        1e-12,
        1e-12,
        'same-aligned kernel estimation must use the central convolution rows',
    )


def _local_check_quasi_newton() -> None:
    """Quasi-Newton update, Hessian reordering, and RFO regularisation checks."""

    # Check a good one-step BFGS update against a known diagonal Hessian
    H = bfgs_upd(None, np.array([1.0, 0.0]), np.array([-2.0, 0.0]))
    test_close(
        'bfgs_upd first good pair',
        H,
        2 * np.eye(2),
        1e-14,
        1e-14,
        'a single exact curvature pair must initialise the Hessian scale',
    )

    # Check bad-pair safeguards
    H_bad = bfgs_upd(None, np.array([1.0, 0.0]), np.array([2.0, 0.0]))
    test_close(
        'bfgs_upd first bad pair',
        H_bad,
        np.eye(2),
        1e-14,
        1e-14,
        'a first curvature pair with the wrong sign must fall back to identity',
    )
    H_unchanged = bfgs_upd(3 * np.eye(2), np.array([1.0, 0.0]), np.array([2.0, 0.0]))
    test_close(
        'bfgs_upd bad pair unchanged',
        H_unchanged,
        3 * np.eye(2),
        1e-14,
        1e-14,
        'a later bad curvature pair must leave the Hessian unchanged',
    )

    # Check full BFGS history reconstruction
    x_hist = np.array([[1.0, 0.0], [0.0, 1.0]])
    g_hist = np.array([[-2.0, 0.0], [0.0, -3.0]])
    H_hist = bfgs(x_hist, g_hist, np.array([2.0, 3.0]))
    test_close(
        'bfgs diagonal Hessian',
        H_hist,
        np.diag([2.0, 3.0]),
        1e-14,
        1e-14,
        'orthogonal curvature pairs must reconstruct a diagonal Hessian',
    )

    # Check LBFGS inverse-Hessian action on the same history
    lbfgs_dir = lbfgs(x_hist, g_hist, np.array([2.0, 3.0]))
    test_close(
        'lbfgs inverse action',
        lbfgs_dir,
        np.array([1.0, 1.0]),
        1e-14,
        1e-14,
        'LBFGS must apply the inverse of the reconstructed Hessian',
    )

    # Check Hessian reordering against explicit tensor permutation
    hess = np.arange(1.0, 37.0).reshape((6, 6), order='F')
    hess_ref = np.transpose(hess.reshape((2, 3, 2, 3), order='F'), (1, 0, 3, 2)).reshape((6, 6), order='F')
    hess_new = hess_reorder(hess, 2, 3)
    test_close(
        'hess_reorder permutation',
        hess_new,
        hess_ref,
        0,
        0,
        'hess_reorder must swap control-first and time-first ordering',
    )

    # Check RFO Hessian regularisation on an indefinite Hessian
    spin_system = {
        'control': {
            'reg_alpha': 1,
            'reg_phi': 2,
            'reg_max_iter': 8,
            'reg_max_cond': 1e4,
        }
    }
    data = {'count': {'rfo': 0}}
    H_reg, data = hessreg(spin_system, np.array([[-1.0, 0.0], [0.0, 2.0]]), np.array([1.0, 0.5]), data)
    try:
        np.linalg.cholesky(H_reg)
        chol_flag = 0
    except np.linalg.LinAlgError:
        chol_flag = 1
    test_true(
        'hessreg positive definite',
        chol_flag == 0,
        'hessreg must shift an indefinite Hessian to positive definiteness',
    )
    test_true(
        'hessreg counter',
        data['count']['rfo'] > 0,
        'hessreg must count the RFO iterations that it performs',
    )
    test_true(
        'hessreg finite',
        np.all(np.isfinite(H_reg)),
        'hessreg must return finite Hessian elements',
    )


def _local_check_wave_utils() -> None:
    """Waveform utility, drift extraction, and diagnostic plotting checks."""

    # Check frequency-amplitude-phase-time conversion on an explicit grid
    fapt = [
        np.array([1.00, 2.00, np.pi / 4, 0.00, 1.00]),
        np.array([0.50, 1.00, 0.00, 0.25, 0.75]),
    ]
    time_grid = marange(0, 0.25, 1)
    wave, dt, grid_out = fapt2sfo(fapt, time_grid)
    wave_ref = _local_fapt_ref(fapt, time_grid)
    test_close(
        'fapt2sfo waveform',
        wave,
        wave_ref,
        1e-14,
        1e-14,
        'fapt2sfo must add all active rotating components on the grid',
    )
    test_true(
        'fapt2sfo supplied dt',
        dt is None,
        'fapt2sfo must leave dt empty when a grid is supplied',
    )
    test_close(
        'fapt2sfo grid passthrough',
        grid_out,
        time_grid,
        0,
        0,
        'fapt2sfo must preserve a user-supplied time grid',
    )

    # Check instantaneous frequency for a quadratic phase signal
    sample_dt = 1e-3
    time_axis = marange(0, sample_dt, 6 * sample_dt)
    base_freq = 3
    chirp_rate = 4
    signal = np.exp(1j * 2 * np.pi * (base_freq * time_axis + 0.5 * chirp_rate * time_axis**2))
    freq_ref = base_freq + chirp_rate * time_axis
    freq = inst_freq(signal, sample_dt, 5, 2, 0)
    test_close(
        'inst_freq chirp',
        freq,
        freq_ref,
        1e-10,
        1e-10,
        'inst_freq must recover the exact frequency of a quadratic phase',
    )

    # Check low-amplitude stencil masking
    signal_masked = signal.copy()
    signal_masked[1] = 0.25 * signal_masked[1]
    freq_masked = inst_freq(signal_masked, sample_dt, 5, 2, 0.5)
    mask_ref = np.zeros(signal.shape, dtype=bool)
    mask_ref[0:4] = True
    test_true(
        'inst_freq low-amplitude stencil mask',
        np.array_equal(np.isnan(freq_masked), mask_ref),
        'inst_freq must mask every stencil containing a weak-amplitude point',
    )
    test_close(
        'inst_freq low-amplitude finite tail',
        freq_masked[~mask_ref],
        freq_ref[~mask_ref],
        1e-10,
        1e-10,
        'inst_freq must preserve unaffected local stencil estimates',
    )

    # Check zero-magnitude masking at zero tolerance
    signal_zero = signal.copy()
    signal_zero[1] = 0
    freq_zero = inst_freq(signal_zero, sample_dt, 5, 2, 0)
    test_true(
        'inst_freq zero-magnitude stencil mask',
        np.array_equal(np.isnan(freq_zero), mask_ref),
        'inst_freq must mask stencils containing zero-magnitude points at zero tolerance',
    )
    test_close(
        'inst_freq zero-magnitude finite tail',
        freq_zero[~mask_ref],
        freq_ref[~mask_ref],
        1e-10,
        1e-10,
        'inst_freq must preserve stencils without zero-magnitude points',
    )

    # Check drift extraction through a minimal context callback
    spin_system = {'bas': {'basis': sps.eye(2)}}
    parameters = {'marker': True}
    drift_cells, spc_dim = drifts(spin_system, _local_context, parameters, 'nmr')
    H = sps.csc_matrix(np.diag(np.arange(1.0, 5.0)))
    count_ok = test_true(
        'drifts ensemble count',
        len(drift_cells) == 2,
        'drifts must preserve the number of context ensemble members',
    )

    # Inspect the ensemble members only when the count guard held
    if count_ok:
        test_close(
            'drifts first member',
            drift_cells[0][0],
            H + 3j * H,
            1e-14,
            1e-14,
            'drifts must add Hamiltonian, relaxation, and kinetics components',
        )
        test_close(
            'drifts hydro member',
            drift_cells[1][0],
            2 * H + 6j * H,
            1e-14,
            1e-14,
            'drifts must include hydrodynamics when supplied by the context',
        )
    test_true(
        'drifts spatial dimension',
        spc_dim == 2,
        'drifts must infer the classical subspace dimension',
    )

    # Check trapezium-product auxiliary matrices
    S = pauli(2)
    drift_pair = [0.10 * S['z'], -0.20 * S['z']]
    controls = [S['x'], S['y']]
    cc_comm = [[None] * 2 for _ in range(2)]
    cc_comm_idx = np.zeros((2, 2), dtype=bool)
    for n in range(2):
        for k in range(2):
            cc_comm[n][k] = controls[n] @ controls[k] - controls[k] @ controls[n]
    time_step = 1e-3
    c_left = np.array([0.5, -0.3])
    c_right = np.array([0.2, 0.4])
    aux_l, aux_r = aux_mat(drift_pair, controls, cc_comm_idx, cc_comm, time_step, c_left, c_right, 0)
    G = _local_trap_generator(drift_pair, controls, time_step, c_left, c_right)
    DL = _local_trap_dir(drift_pair, controls, cc_comm, cc_comm_idx, time_step, c_left, c_right, 0, 'left')
    DR = _local_trap_dir(drift_pair, controls, cc_comm, cc_comm_idx, time_step, c_left, c_right, 0, 'right')
    test_close(
        'aux_mat left block',
        aux_l[0:2, 0:2],
        G,
        1e-14,
        1e-14,
        'aux_mat must put the trapezium generator on the diagonal',
    )
    test_close(
        'aux_mat left derivative',
        aux_l[0:2, 2:4],
        DL,
        1e-14,
        1e-14,
        'aux_mat left block must match the left directional derivative',
    )
    test_close(
        'aux_mat right derivative',
        aux_r[0:2, 2:4],
        DR,
        1e-14,
        1e-14,
        'aux_mat right block must match the right directional derivative',
    )
    aux_l3, aux_r3 = aux_mat(drift_pair, controls, cc_comm_idx, cc_comm, time_step, c_left, c_right, 0, 1)
    test_true(
        'aux_mat 3x3 sizes',
        aux_l3.shape == (6, 6) and aux_r3.shape == (6, 6),
        'aux_mat must build 3x3 block matrices for mixed derivatives',
    )

    # Check a lightweight diagnostic-plotting branch without showing figures
    plot_system = {
        'control': {
            'plotting': ['xy_controls'],
            'pulse_dt': np.array([0.01, 0.02, 0.03]),
            'pwr_levels': 1,
            'integrator': 'rectangle',
            'l_bound': -10,
            'u_bound': 10,
            'freeze': np.array([], dtype=bool),
        }
    }
    plot_wave = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
    ctrl_trajan(plot_system, plot_wave, [{}], 0.5)

    # Check instantaneous frequency plotting on a linear phase track
    time_step = 1e-4
    npoints = 65
    freq_ref = 123.4
    time_axis = np.arange(npoints) * time_step
    signal = np.exp(2j * np.pi * freq_ref * time_axis)
    plot_system['control']['plotting'] = ['frq_controls']
    plot_system['control']['pulse_dt'] = time_step * np.ones(npoints)
    plot_wave = np.vstack([np.real(signal), -np.imag(signal)])
    ctrl_trajan(plot_system, plot_wave, [{}], 0.5)
    line_obj = plt.gca().get_lines()
    freq_plot = np.asarray(line_obj[0].get_ydata())
    test_close(
        'ctrl_trajan frq_controls',
        freq_plot,
        freq_ref * np.ones(freq_plot.shape),
        1e-10,
        1e-10,
        'ctrl_trajan must recover the instantaneous frequency of a linear phase',
    )


def _local_check_grape_family() -> None:
    """GRAPE wrapper consistency, derivative, and optimiser interface checks."""

    # Build a tiny Hilbert-space optimal-control problem
    spin_system = _local_hilb_control_system()
    waveform = np.array([[4.0, 5.0, 6.0], [1.0, -2.0, 3.0]])

    # Check direct ensemble and Cartesian wrapper consistency
    _, fid_ens, grad_ens, _ = ensemble(waveform, spin_system, n_outputs=GrapeOutputs.GRADIENT)
    _, fid_xy, grad_xy, _ = grape_xy(waveform, spin_system, n_outputs=GrapeOutputs.GRADIENT)
    test_close(
        'ensemble grape_xy fidelity',
        fid_xy[0],
        fid_ens,
        1e-13,
        1e-13,
        'grape_xy must report the ensemble fidelity in its first channel',
    )
    test_close(
        'ensemble grape_xy gradient',
        grad_xy[:, :, 0],
        grad_ens,
        1e-8,
        1e-8,
        'grape_xy must report the ensemble gradient in its first channel',
    )
    test_true(
        'grape_xy penalty shape',
        grad_xy.shape[2] == 2,
        'grape_xy must append one gradient channel per penalty term',
    )

    # Check curvilinear wrapper for an identity coordinate transform
    _, fid_curv, grad_curv, _ = grape_curv(
        waveform, _local_u2x, _local_dx_du, spin_system, n_outputs=GrapeOutputs.GRADIENT
    )
    test_close(
        'grape_curv identity fidelity',
        fid_curv,
        fid_xy,
        1e-13,
        1e-13,
        'identity curvilinear coordinates must preserve the fidelity channels',
    )
    test_close(
        'grape_curv identity gradient',
        grad_curv,
        grad_xy,
        1e-8,
        1e-8,
        'identity curvilinear coordinates must preserve gradient channels',
    )

    # Check phase wrapper against Cartesian waveform and finite differences
    phi_profile = np.array([[0.2, -0.4, 0.7]])
    amp_profile = spin_system['control']['amplitudes']
    wave_phase = np.vstack(
        [
            amp_profile * np.cos(phi_profile),
            amp_profile * np.sin(phi_profile),
        ]
    )
    _, fid_phase, grad_phase, _ = grape_phase(phi_profile, spin_system, n_outputs=GrapeOutputs.GRADIENT)
    _, fid_cart, _, _ = grape_xy(wave_phase, spin_system, n_outputs=GrapeOutputs.FIDELITY)
    grad_phase_ref = _local_phase_grad(phi_profile, spin_system)
    test_close(
        'grape_phase fidelity',
        fid_phase,
        fid_cart,
        1e-13,
        1e-13,
        'grape_phase must be equivalent to its Cartesian waveform',
    )
    test_close(
        'grape_phase gradient',
        grad_phase[:, :, 0],
        grad_phase_ref,
        1e-6,
        1e-6,
        'grape_phase gradient must match centred finite differences',
    )

    # Check a zero-iteration fmaxnewton call without running optimisation
    newton_guess = np.zeros(waveform.shape)
    x_newton, data = fmaxnewton(spin_system, _local_quadratic_objective, newton_guess)
    test_close(
        'fmaxnewton zero iter point',
        x_newton,
        newton_guess,
        0,
        0,
        'fmaxnewton with max_iter zero must return the supplied point',
    )
    test_true(
        'fmaxnewton zero iter count',
        data['count']['iter'] == 0 and data['count']['gfx'] == 0 and data['count']['hfx'] == 0,
        'fmaxnewton with max_iter zero must not take iterations or derivative calls',
    )

    # Check Liouville-space GRAPE derivatives in a tiny vector-space fixture
    liouv_system, drift, controls, rho_init, rho_targ = _local_liouv_fixture('zeeman-liouv')
    liouv_wave = np.array([[0.7, -0.2], [0.3, 0.5]])
    _, fid_liouv, grad_liouv, hess_liouv = grape_liouv(
        liouv_system, [drift], controls, liouv_wave, rho_init, rho_targ, 'real', n_outputs=GrapeOutputs.HESSIAN
    )
    grad_liouv_ref = _local_grape_liouv_grad(liouv_system, drift, controls, liouv_wave, rho_init, rho_targ)
    test_true(
        'grape_liouv finite',
        np.all(
            np.isfinite(
                np.concatenate(
                    [
                        np.atleast_1d(fid_liouv),
                        grad_liouv.ravel(order='F'),
                        hess_liouv.ravel(order='F'),
                    ]
                )
            )
        ),
        'grape_liouv must return finite fidelity, gradient, and Hessian values',
    )
    test_close(
        'grape_liouv gradient',
        grad_liouv,
        grad_liouv_ref,
        1e-6,
        1e-6,
        'grape_liouv gradient must match centred finite differences',
    )
    test_close(
        'grape_liouv Hessian symmetry',
        hess_liouv,
        hess_liouv.T,
        1e-10,
        1e-10,
        'grape_liouv Hessian must be symmetric for a real fidelity',
    )

    # Check TGRAPE duration gradients against finite differences
    dt_grid = np.array([0.03, 0.04])
    fid_tgrape, grad_tgrape = tgrape(
        liouv_system, drift, controls, liouv_wave, dt_grid, 1, rho_init, rho_targ, n_outputs=DistortionOutputs.JACOBIAN
    )
    grad_tgrape_ref = _local_tgrape_grad(liouv_system, drift, controls, liouv_wave, dt_grid, rho_init, rho_targ)
    test_true(
        'tgrape finite',
        np.all(np.isfinite(np.concatenate([np.atleast_1d(fid_tgrape), grad_tgrape.ravel(order='F')]))),
        'tgrape must return finite fidelity and duration gradient values',
    )
    test_close(
        'tgrape gradient',
        grad_tgrape,
        grad_tgrape_ref,
        1e-6,
        1e-6,
        'tgrape duration gradients must match centred finite differences',
    )

    # Check cooperative phase wrapper on a tiny spherical-tensor-like fixture
    coop_system = _local_sphten_control_system()
    phi_pair = np.array([[0.2, -0.3], [-0.1, 0.4]])
    _, fid_coop, grad_coop, _ = grape_coop(phi_pair, coop_system, n_outputs=GrapeOutputs.GRADIENT)
    test_true(
        'grape_coop finite',
        np.all(
            np.isfinite(
                np.concatenate(
                    [
                        np.asarray(fid_coop).ravel(order='F'),
                        np.asarray(grad_coop).ravel(order='F'),
                    ]
                )
            )
        ),
        'grape_coop must return finite cooperative fidelity and gradient channels',
    )
    test_true(
        'grape_coop gradient shape',
        grad_coop.shape == (2, 2, 2),
        'grape_coop must return one phase-gradient row for each cooperative pulse',
    )


def _local_check_jacobian(
    label: str,
    fun: Callable[[np.ndarray], np.ndarray],
    waveform: np.ndarray,
    J: sps.spmatrix,
    tol: int | float | np.integer | np.floating,
) -> None:
    """Compare a Jacobian-vector product with centred finite differences."""

    # Compare a Jacobian-vector product with centred finite differences
    x = waveform.ravel(order='F')
    probe = np.sin(np.arange(1, x.size + 1, dtype=float))
    probe = probe / np.linalg.norm(probe, 2)
    step_size = np.finfo(float).eps ** (1 / 3)
    y_plus = fun(x + step_size * probe)
    y_minus = fun(x - step_size * probe)
    jv_ref = (y_plus.ravel(order='F') - y_minus.ravel(order='F')) / (2 * step_size)
    jv = J @ probe
    test_close(label, jv, jv_ref, tol, tol, 'the returned Jacobian must predict a finite-difference perturbation')


def _local_firf_ref(waveform: np.ndarray, ker: np.ndarray) -> np.ndarray:
    """Reference for the FIR convolution filter."""

    # Apply truncated complex convolution one XY channel pair at a time
    wave_ref = np.zeros(waveform.shape)
    for n in range(waveform.shape[0] // 2):
        signal = waveform[2 * n, :] + 1j * waveform[2 * n + 1, :]
        filtered = np.convolve(signal.ravel(), ker.ravel())
        filtered = filtered[: waveform.shape[1]]
        wave_ref[2 * n, :] = np.real(filtered)
        wave_ref[2 * n + 1, :] = np.imag(filtered)
    return wave_ref


def _local_spf_ref(waveform: np.ndarray, pole: complex) -> np.ndarray:
    """Reference for the single-pole filter."""

    # Apply the single-pole recurrence explicitly
    wave_ref = np.zeros(waveform.shape)
    for n in range(waveform.shape[0] // 2):
        signal = waveform[2 * n, :] + 1j * waveform[2 * n + 1, :]
        filtered = np.zeros(signal.shape, dtype=complex)
        filtered[0] = signal[0]
        for k in range(1, signal.size):
            filtered[k] = (1 - pole) * signal[k] + pole * filtered[k - 1]
        wave_ref[2 * n, :] = np.real(filtered)
        wave_ref[2 * n + 1, :] = np.imag(filtered)
    return wave_ref


def _local_szf_ref(waveform: np.ndarray, zero: complex) -> np.ndarray:
    """Reference for the single-zero filter."""

    # Apply the single-zero recurrence explicitly
    wave_ref = np.zeros(waveform.shape)
    for n in range(waveform.shape[0] // 2):
        signal = waveform[2 * n, :] + 1j * waveform[2 * n + 1, :]
        filtered = np.zeros(signal.shape, dtype=complex)
        filtered[0] = signal[0]
        for k in range(1, signal.size):
            filtered[k] = signal[k] / (1 - zero) - zero * signal[k - 1] / (1 - zero)
        wave_ref[2 * n, :] = np.real(filtered)
        wave_ref[2 * n + 1, :] = np.imag(filtered)
    return wave_ref


def _local_amp_tanh_ref(waveform: np.ndarray, sat_lvl: int | float | np.integer | np.floating) -> np.ndarray:
    """Reference for the hyperbolic-tangent amplifier model."""

    # Apply radial tanh compression while preserving phase
    amp = np.sqrt(waveform[0, :] ** 2 + waveform[1, :] ** 2)
    phi = np.arctan2(waveform[1, :], waveform[0, :])
    amp = sat_lvl * np.tanh(amp / sat_lvl)
    wave_ref = np.vstack([amp * np.cos(phi), amp * np.sin(phi)])
    return wave_ref


def _local_amp_root_ref(
    waveform: np.ndarray,
    sat_lvl: int | float | np.integer | np.floating,
    shape: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Reference for the root-sigmoid amplifier model."""

    # Apply radial root-sigmoid compression while preserving phase
    amp = np.sqrt(waveform[0, :] ** 2 + waveform[1, :] ** 2)
    phi = np.arctan2(waveform[1, :], waveform[0, :])
    amp = amp / (1 + (amp / sat_lvl) ** shape) ** (1 / shape)
    wave_ref = np.vstack([amp * np.cos(phi), amp * np.sin(phi)])
    return wave_ref


def _local_fapt_ref(fapt: list, time_grid: np.ndarray) -> np.ndarray:
    """Reference for the freq-ampl-phase-time waveform conversion."""

    # Add all frequency-amplitude-phase-time events explicitly
    wave_ref = np.zeros((2, time_grid.size))
    for n in range(len(fapt)):
        freq = fapt[n][0]
        ampl = fapt[n][1]
        phase = fapt[n][2]
        start_time = fapt[n][3]
        end_time = fapt[n][4]
        time_mask = (time_grid >= start_time) & (time_grid <= end_time)
        wave_ref[0, :] = wave_ref[0, :] + ampl * np.cos(2 * np.pi * freq * time_grid + phase) * time_mask
        wave_ref[1, :] = wave_ref[1, :] + ampl * np.sin(2 * np.pi * freq * time_grid + phase) * time_mask
    return wave_ref


def _local_context(_spin_system: dict, _gen_cap: Callable, _parameters: dict, _assumptions: str) -> list:
    """Minimal context callback for the drifts() check."""

    # Return two simple context systems for drifts()
    H = sps.csc_matrix(np.diag(np.arange(1.0, 5.0)))
    R = sps.csc_matrix(H)
    K = 2 * sps.csc_matrix(H)
    V = 3 * sps.csc_matrix(H)
    return [[H, R, K], [2 * H, R, K, None, V]]


def _local_trap_generator(
    drift_pair: list,
    controls: list,
    dt: int | float | np.integer | np.floating,
    c_left: np.ndarray,
    c_right: np.ndarray,
) -> sps.spmatrix:
    """Reference trapezium-product generator."""

    # Build the trapezium-product generator explicitly
    G_left = drift_pair[0]
    G_right = drift_pair[1]
    for n in range(len(controls)):
        G_left = G_left + c_left[n] * controls[n]
        G_right = G_right + c_right[n] * controls[n]
    G = (G_left + G_right) / 2 + 1j * dt * (G_left @ G_right - G_right @ G_left) / 12
    return G


def _local_trap_dir(
    drift_pair: list,
    controls: list,
    cc_comm: list,
    cc_comm_idx: np.ndarray,
    dt: int | float | np.integer | np.floating,
    c_left: np.ndarray,
    c_right: np.ndarray,
    k: int,
    side: str,
) -> sps.spmatrix:
    """Reference trapezium-product directional derivative."""

    # Build a trapezium-product directional derivative explicitly
    if side == 'left':
        D = (1 / 2) * controls[k] + 1j * dt * (controls[k] @ drift_pair[1] - drift_pair[1] @ controls[k]) / 12
        for n in range(len(controls)):
            if not cc_comm_idx[n, k]:
                D = D + 1j * dt * c_right[n] * cc_comm[k][n] / 12
    elif side == 'right':
        D = (1 / 2) * controls[k] + 1j * dt * (drift_pair[0] @ controls[k] - controls[k] @ drift_pair[0]) / 12
        for n in range(len(controls)):
            if not cc_comm_idx[n, k]:
                D = D + 1j * dt * c_left[n] * cc_comm[n][k] / 12
    return D


def _local_spin_system(formalism: str) -> dict:
    """Minimal quiet Spinach object for the control fixtures."""

    # Build a minimal quiet Spinach object
    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': [], 'scratch': 'tmp'},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
        'bas': {'formalism': formalism},
        'comp': {'isotopes': ['E']},
    }
    return spin_system


def _local_hilb_control_system() -> dict:
    """Minimal Hilbert-space one-spin optimal-control fixture."""

    # Build a minimal Hilbert-space one-spin optimal-control system
    spin_system = _local_spin_system('zeeman-hilb')
    S = pauli(2)
    control = {
        'isotopes': ['E'],
        'channels': np.array([1, 1]),
        'operators': [S['x'], S['y']],
        'rho_init': [S['x']],
        'rho_targ': [S['z']],
        'pwr_levels': 1,
        'pulse_dt': np.array([0.02, 0.03, 0.04]),
        'drifts': [[sps.csc_matrix((2, 2))]],
        'method': 'lbfgs',
        'max_iter': 0,
        'penalties': ['none'],
        'p_weights': 0,
        'l_bound': -100,
        'u_bound': 100,
        'plotting': [],
        'amplitudes': np.array([5.0, 6.0, 7.0]),
    }
    spin_system = optimcon(spin_system, control)
    return spin_system


def _local_liouv_fixture(formalism: str) -> tuple[dict, np.ndarray, list, np.ndarray, np.ndarray]:
    """Tiny vector-space optimal-control fixture."""

    # Build a tiny vector-space optimal-control fixture
    spin_system = _local_spin_system(formalism)
    spin_system['control'] = {
        'pulse_dt': np.array([0.03, 0.04]),
        'pulse_ntpts': 2,
        'pulse_nsteps': 2,
        'integrator': 'rectangle',
        'dead_time': 0,
        'prefix': None,
        'suffix': None,
        'keyholes': [None, None],
        'method': 'newton',
        'plotting': [],
        'freeze': np.array([], dtype=bool),
        'steady': False,
        'fid_type': 'terminal',
        'traj_pen': [],
    }
    drift = np.array([[0.20, 0.10], [-0.05, -0.10]])
    controls = [np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0, -1j], [1j, 0]])]
    rho_init = np.array([1.0, 0.2])
    rho_targ = np.array([0.3, 1.0])
    return spin_system, drift, controls, rho_init, rho_targ


def _local_sphten_control_system() -> dict:
    """Tiny spherical-tensor-like cooperative-control fixture."""

    # Build a tiny spherical-tensor-like cooperative-control fixture
    spin_system = _local_spin_system('sphten-liouv')
    spin_system['bas']['basis'] = np.array([[0], [1]])
    control = {
        'isotopes': ['E'],
        'channels': np.array([1, 1]),
        'operators': [np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0, -1j], [1j, 0]])],
        'rho_init': [np.array([1.0, 0.2])],
        'rho_targ': [np.array([0.3, 1.0])],
        'pwr_levels': 1,
        'pulse_dt': np.array([0.02, 0.03]),
        'drifts': [[sps.csc_matrix((2, 2))]],
        'method': 'lbfgs',
        'max_iter': 0,
        'penalties': ['none'],
        'p_weights': 0,
        'l_bound': -100,
        'u_bound': 100,
        'plotting': ['correlation_order'],
        'amplitudes': np.array([4.0, 5.0]),
    }
    spin_system = optimcon(spin_system, control)
    return spin_system


def _local_u2x(u: np.ndarray) -> np.ndarray:
    """Identity curvilinear-to-Cartesian map."""

    # Identity curvilinear-to-Cartesian map
    return u


def _local_dx_du(_u: np.ndarray) -> np.ndarray:
    """Identity curvilinear-coordinate Jacobian."""

    # Identity curvilinear-coordinate Jacobian
    return np.eye(2)


def _local_phase_grad(phi_profile: np.ndarray, spin_system: dict) -> np.ndarray:
    """Centred finite-difference phase gradient reference."""

    # Compute a centred finite-difference phase gradient
    step_size = np.finfo(float).eps ** (1 / 3)
    grad = np.zeros(phi_profile.shape)
    for n in range(phi_profile.size):
        idx = np.unravel_index(n, phi_profile.shape, order='F')
        phi_plus = phi_profile.copy()
        phi_minus = phi_profile.copy()
        phi_plus[idx] = phi_plus[idx] + step_size
        phi_minus[idx] = phi_minus[idx] - step_size
        grad[idx] = (_local_phase_fidelity(phi_plus, spin_system) - _local_phase_fidelity(phi_minus, spin_system)) / (
            2 * step_size
        )
    return grad


def _local_phase_fidelity(phi_profile: np.ndarray, spin_system: dict) -> float:
    """Physical fidelity channel from grape_phase."""

    # Return the physical fidelity channel from grape_phase
    _, fid, _, _ = grape_phase(phi_profile, spin_system, n_outputs=GrapeOutputs.FIDELITY)
    return fid[0]


def _local_quadratic_objective(
    waveform: np.ndarray, _spin_system: dict, n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY
) -> tuple[dict, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Simple concave quadratic objective with one dummy penalty."""

    # Evaluate a simple concave quadratic objective with one dummy penalty
    ref_wave = 0.1 * np.ones(waveform.shape)
    residual = waveform - ref_wave
    fidelity = np.array([-np.sum(residual**2), 0.0])
    traj_data: dict = {}
    grad = None
    if n_outputs > 2:
        grad = np.zeros(waveform.shape + (2,))
        grad[:, :, 0] = -2 * residual
    hess = None
    if n_outputs > 3:
        hess = np.zeros((waveform.size, waveform.size, 2))
        hess[:, :, 0] = -2 * np.eye(waveform.size)
    return traj_data, fidelity, grad, hess


def _local_grape_liouv_grad(
    spin_system: dict,
    drift: np.ndarray,
    controls: list,
    waveform: np.ndarray,
    rho_init: np.ndarray,
    rho_targ: np.ndarray,
) -> np.ndarray:
    """Centred finite-difference Liouville-GRAPE gradient reference."""

    # Compute a centred finite-difference Liouville-GRAPE gradient
    step_size = np.finfo(float).eps ** (1 / 3)
    grad = np.zeros(waveform.shape)
    for n in range(waveform.size):
        idx = np.unravel_index(n, waveform.shape, order='F')
        wave_plus = waveform.copy()
        wave_minus = waveform.copy()
        wave_plus[idx] = wave_plus[idx] + step_size
        wave_minus[idx] = wave_minus[idx] - step_size
        grad[idx] = (
            _local_grape_liouv_fid(spin_system, drift, controls, wave_plus, rho_init, rho_targ)
            - _local_grape_liouv_fid(spin_system, drift, controls, wave_minus, rho_init, rho_targ)
        ) / (2 * step_size)
    return grad


def _local_grape_liouv_fid(
    spin_system: dict,
    drift: np.ndarray,
    controls: list,
    waveform: np.ndarray,
    rho_init: np.ndarray,
    rho_targ: np.ndarray,
) -> float:
    """Real-overlap fidelity from grape_liouv."""

    # Return the real-overlap fidelity from grape_liouv
    _, fidelity, _, _ = grape_liouv(
        spin_system, [drift], controls, waveform, rho_init, rho_targ, 'real', n_outputs=GrapeOutputs.FIDELITY
    )
    return fidelity


def _local_tgrape_grad(
    spin_system: dict,
    drift: np.ndarray,
    controls: list,
    waveform: np.ndarray,
    dt_grid: np.ndarray,
    rho_init: np.ndarray,
    rho_targ: np.ndarray,
) -> np.ndarray:
    """Centred finite-difference TGRAPE duration gradient reference."""

    # Compute a centred finite-difference TGRAPE duration gradient
    step_size = np.finfo(float).eps ** (1 / 3)
    grad = np.zeros(dt_grid.shape)
    for n in range(dt_grid.size):
        dt_plus = dt_grid.copy()
        dt_minus = dt_grid.copy()
        dt_plus[n] = dt_plus[n] + step_size
        dt_minus[n] = dt_minus[n] - step_size
        grad[n] = (
            _local_tgrape_fid(spin_system, drift, controls, waveform, dt_plus, rho_init, rho_targ)
            - _local_tgrape_fid(spin_system, drift, controls, waveform, dt_minus, rho_init, rho_targ)
        ) / (2 * step_size)
    return grad


def _local_tgrape_fid(
    spin_system: dict,
    drift: np.ndarray,
    controls: list,
    waveform: np.ndarray,
    dt_grid: np.ndarray,
    rho_init: np.ndarray,
    rho_targ: np.ndarray,
) -> float:
    """TGRAPE fidelity for finite differences."""

    # Return the TGRAPE fidelity for finite differences
    fidelity, _ = tgrape(spin_system, drift, controls, waveform, dt_grid, 1, rho_init, rho_targ)
    return fidelity
