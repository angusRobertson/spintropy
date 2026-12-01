"""
Tests dynamic shaped-pulse propagation paths. Syntax:

    test_dynamic_shaped_pulses_deep()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks constant-generator reductions of shaped_pulse_xy
product-quadrature/method combinations and shaped_pulse_af Fokker-Planck
propagation paths.

Translated from test_dynamic_shaped_pulses_deep.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import operator, propagator, shaped_pulse_af, shaped_pulse_xy, state, step
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_dynamic_shaped_pulses_deep():
    """shaped-pulse helpers must reduce to exact constant-generator propagation when their controls are constant."""

    # Build a one-proton Liouville-space spin system
    spin_system = local_liouv_system(0)

    # Get compact Liouville-space controls
    Lx = operator(spin_system, 'Lx', 0)
    Ly = operator(spin_system, 'Ly', 0)
    Lz = operator(spin_system, 'Lz', 0)
    rho = state(spin_system, 'Lz', 0)

    # Define a constant Cartesian RF generator over two slices
    slice_durs = np.array([8e-5, 13e-5])
    amp_x = 2 * np.pi * 430
    amp_y = -2 * np.pi * 170
    drift = 2 * np.pi * 35 * Lz
    generator = drift + amp_x * Lx + amp_y * Ly
    ref_rho = step(spin_system, generator, rho, np.sum(slice_durs))
    ref_prop = propagator(spin_system, generator, np.sum(slice_durs))

    # Exercise the Krylov piecewise-constant path
    rho_obs, traj_obs, _ = shaped_pulse_xy(
        spin_system,
        drift,
        [Lx, Ly],
        [np.array([amp_x, amp_x]), np.array([amp_y, amp_y])],
        slice_durs,
        rho,
        'expv-pwc',
        return_traj=True,
    )
    test_close(
        'shaped_pulse_xy expv-pwc final',
        rho_obs,
        ref_rho,
        1e-10,
        1e-10,
        'constant PWC controls reduce to one exact Krylov step over the total duration',
    )
    test_close(
        'shaped_pulse_xy expv-pwc initial trajectory',
        traj_obs[0],
        rho,
        1e-15,
        1e-15,
        'the first trajectory point is the supplied initial state',
    )
    test_close(
        'shaped_pulse_xy expv-pwc final trajectory',
        traj_obs[-1],
        ref_rho,
        1e-10,
        1e-10,
        'the final trajectory point is the propagated final state',
    )

    # Exercise the Krylov piecewise-linear path
    rho_obs, traj_obs, _ = shaped_pulse_xy(
        spin_system,
        drift,
        [Lx, Ly],
        [amp_x * np.ones(3), amp_y * np.ones(3)],
        slice_durs,
        rho,
        'expv-pwl',
        return_traj=True,
    )
    test_close(
        'shaped_pulse_xy expv-pwl final',
        rho_obs,
        ref_rho,
        1e-10,
        1e-10,
        'constant PWL edges reduce to the same exact generator',
    )
    test_close(
        'shaped_pulse_xy expv-pwl final trajectory',
        traj_obs[-1],
        ref_rho,
        1e-10,
        1e-10,
        'PWL trajectory storage returns the final propagated state',
    )

    # Exercise explicit exponential product quadratures and propagator output
    methods = ['expm-pwc', 'expm-pwl', 'evol-pwc', 'evol-pwl']
    for n in range(len(methods)):
        # Select the matching amplitude table shape
        if methods[n][5:8] == 'pwc':
            amplitudes = [np.array([amp_x, amp_x]), np.array([amp_y, amp_y])]
        else:
            amplitudes = [amp_x * np.ones(3), amp_y * np.ones(3)]

        # Run the shaped pulse with propagator output
        rho_obs, traj_obs, prop_obs = shaped_pulse_xy(
            spin_system,
            drift,
            [Lx, Ly],
            amplitudes,
            slice_durs,
            rho,
            methods[n],
            return_traj=True,
            return_prop=True,
        )

        # Check final state and propagator consistency
        test_close(
            'shaped_pulse_xy ' + methods[n] + ' final',
            rho_obs,
            ref_rho,
            1e-10,
            1e-10,
            'matrix-exponential and evolution paths reduce to exact constant-generator propagation',
        )
        test_close(
            'shaped_pulse_xy ' + methods[n] + ' propagator',
            prop_obs,
            ref_prop,
            1e-10,
            1e-10,
            'propagator output is the ordered product of constant-slice propagators',
        )
        test_close(
            'shaped_pulse_xy ' + methods[n] + ' trajectory',
            traj_obs[-1],
            ref_rho,
            1e-10,
            1e-10,
            'trajectory storage returns the final propagated state',
        )

    # Define a constant amplitude-frequency pulse
    rf_phi = np.pi / 7
    rf_amp = np.sqrt(amp_x**2 + amp_y**2)
    af_generator = rf_amp * (np.cos(rf_phi) * Lx + np.sin(rf_phi) * Ly)
    af_durs = np.array([6e-5, 7e-5, 5e-5])
    ref_rho = step(spin_system, af_generator, rho, np.sum(af_durs))
    ref_prop = propagator(spin_system, af_generator, np.sum(af_durs))

    # Fold the reference into the flat shape that shaped_pulse_af returns
    # DIV: 3c512c34b3b67423294308
    ref_rho_folded = _flatten_state(ref_rho)

    # Exercise all shaped_pulse_af propagation methods
    methods = ['expv', 'expm', 'evolution']
    for n in range(len(methods)):
        # Run the Fokker-Planck shaped pulse
        if methods[n] == 'expm':
            rho_obs, traj_obs, prop_obs = shaped_pulse_af(
                spin_system,
                0 * Lx,
                Lx,
                Ly,
                rho,
                np.zeros(af_durs.shape),
                rf_amp * np.ones(af_durs.shape),
                af_durs,
                rf_phi,
                1,
                methods[n],
                return_traj=True,
                return_prop=True,
            )
            test_close(
                'shaped_pulse_af expm propagator',
                prop_obs,
                ref_prop,
                1e-10,
                1e-10,
                'zero frequency offset and constant RF amplitude project to the exact Liouville propagator',
            )
        else:
            rho_obs, traj_obs, _ = shaped_pulse_af(
                spin_system,
                0 * Lx,
                Lx,
                Ly,
                rho,
                np.zeros(af_durs.shape),
                rf_amp * np.ones(af_durs.shape),
                af_durs,
                rf_phi,
                1,
                methods[n],
                return_traj=True,
            )

        # Check the folded final state and trajectory
        test_close(
            'shaped_pulse_af ' + methods[n] + ' final',
            rho_obs,
            ref_rho_folded,
            1e-10,
            1e-10,
            'constant amplitude-frequency controls fold back to exact Cartesian propagation',
        )
        test_close(
            'shaped_pulse_af ' + methods[n] + ' trajectory',
            traj_obs[-1],
            ref_rho_folded,
            1e-10,
            1e-10,
            'the folded trajectory final point matches the returned final state',
        )


def local_liouv_system(magnet: int | float | np.integer | np.floating) -> dict:
    """Local quiet one-spin Liouville-space test system."""

    # Specify the spin system
    sys = {}
    sys['magnet'] = magnet
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}

    # Specify a full Liouville basis
    bas = {}
    bas['formalism'] = 'zeeman-liouv'
    bas['approximation'] = 'none'

    # Build the quiet regression-test system
    spin_system = test_spin_system(sys, inter, bas)

    return spin_system


def _flatten_state(rho: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Bring a Liouville-space column into the 1-D shape shaped_pulse_af returns."""

    # Sparse columns have no ravel that stays 1-D, so densify first
    if sps.issparse(rho):
        rho = rho.toarray()

    # np.matrix arises from dense-times-sparse products and its ravel stays 2-D
    return np.asarray(rho).ravel()
