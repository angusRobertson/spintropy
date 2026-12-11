"""
Designs a toroid excitation pulse under Skinner et al. geometry

Syntax:

    result, fig = toroid_oc_optim()

Parameters:

    No input parameters; the RF and offset ensemble is set below

Outputs:

    result - optimised RF waveform and physical response maps

    fig    - radius-offset response and hard-pulse comparison

Source: Skinner et al., J. Magn. Reson. 209, 282-290 (2011).
DOI: 10.1016/j.jmr.2011.01.026, Eqs. (1),(3),(4).
This is a new Spinach optimisation under the published probe
geometry, not the article's original optimised waveform.

Translated from toroid_oc_optim.m

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import norm as spnorm
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    fmaxnewton,
    grape_xy,
    hamiltonian,
    klegend,
    operator,
    optimcon,
    spinach_capture,
    state,
)
from spintropy.examples.optimal_control.case_studies.Skinner_JMR_2011.toroid_response_map import toroid_response_map


@add_citation('Skinner2011', 'Robust RF pulses for toroid cavity NMR')
def toroid_oc_optim():
    """Optimal control design of a toroid excitation pulse, checked against a hard pulse."""

    # Magnetic field and isotope
    sys = {'magnet': 4.7}
    sys['isotopes'] = ['1H']

    # Chemical shift, ppm
    inter = {'zeeman': {'scalar': [0]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Normalised initial and target states
    rho_z = state(spin_system, 'Lz', 0)
    rho_z = rho_z / spnorm(rho_z)
    rho_x = state(spin_system, 'Lx', 0)
    rho_x = rho_x / spnorm(rho_x)

    # Control and offset operators
    lx = operator(spin_system, 'Lx', 0)
    ly = operator(spin_system, 'Ly', 0)
    lz = operator(spin_system, 'Lz', 0)

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Sample physical radius uniformly, not the induced RF frequency
    radii_m = np.linspace(1e-3, 6e-3, 11)

    # Control parameters
    control = {}
    control['isotopes'] = ['1H']
    control['channels'] = [1, 1]
    control['drifts'] = [[H]]
    control['operators'] = [lx, ly]
    control['off_ops'] = [lz]
    control['offsets'] = [np.linspace(-1.5e3, 1.5e3, 9)]
    control['pwr_levels'] = 2 * np.pi * 25e3 * 6e-3 / radii_m
    control['rho_init'] = [rho_z]
    control['rho_targ'] = [rho_x]
    control['pulse_dt'] = 0.5e-6 * np.ones(44)
    control['penalties'] = ['SNSA']
    control['p_weights'] = 100
    control['method'] = 'lbfgs'
    control['max_iter'] = 160
    control['plotting'] = []

    # Reproducible random initial guess
    # DIV: 649937d0e342a53376a726
    np.random.seed(1)
    guess = np.random.randn(2 * control['pulse_dt'].size).reshape((2, control['pulse_dt'].size), order='F') / 10

    # Spinach optimal-control housekeeping
    spin_system = optimcon(spin_system, control)

    # Run the optimisation
    xy_profile, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Enforce the 25 kHz outer-wall cap
    peak_ratio = np.max(np.hypot(xy_profile[0, :], xy_profile[1, :]))
    rf_hz = 25e3 * xy_profile / max(1, peak_ratio)

    # Verify the shaped pulse and hard benchmark on the same dense grid
    check_offsets = np.linspace(-1.5e3, 1.5e3, 51)
    check_radii = np.linspace(1e-3, 6e-3, 51)

    # Verify the shaped pulse
    result = {}
    result['response'], fig = toroid_response_map(rf_hz, control['pulse_dt'], check_offsets, check_radii)

    # Simulate the paper's hard-pulse benchmark
    result['baseline'], baseline_fig = toroid_response_map(np.array([[0], [25e3]]), 3.74e-6, check_offsets, check_radii)
    plt.close(baseline_fig)

    # Package the waveform and optimisation ensemble
    result['rf_hz'] = rf_hz
    result['pulse_dt'] = control['pulse_dt']
    result['radius_m'] = radii_m
    result['offset_hz'] = control['offsets'][0]
    result['peak_hz'] = np.max(np.hypot(rf_hz[0, :], rf_hz[1, :]))

    # Compare the new Spinach design with the paper's hard-pulse benchmark
    # DIV: 2cdc252094a90d8acdfbd3
    plt.figure(fig.number)
    plt.subplot(1, 2, 2)
    plt.plot(result['baseline']['offset_hz'] / 1e3, result['baseline']['detected'], '--')
    klegend(['Spinach OC', 'hard benchmark'], loc='lower left')
    plt.ylim([0, 1])
    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        result_baseline_mag_x=result['baseline']['mag_x'], result_baseline_detected=result['baseline']['detected']
    )

    return result, fig


if __name__ == '__main__':
    toroid_oc_optim()
