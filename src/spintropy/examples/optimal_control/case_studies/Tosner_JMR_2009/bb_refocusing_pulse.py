"""
Spinach implementation of the broadband refocusing example from

         http://dx.doi.org/10.1016/j.jmr.2008.11.020

GRAPE is used to design a 200 us broadband x-phase pi pulse:

             {Sx ->  Sx,  Sy -> -Sy,  Sz -> -Sz}

over an offset range of +/-12.5 kHz.

Translated from bb_refocusing_pulse.m

MATLAB implementation author(s):

    aditya.dev@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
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
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    operator,
    optimcon,
    parfor,
    state,
)
from spintropy.examples.optimal_control.case_studies.Tosner_JMR_2009.refoc_offset_fidelity import (
    refoc_offset_fidelity,
)


@add_citation('Tosner2009', 'Optimal control pulses in SIMPSON')
def bb_refocusing_pulse():
    """Broadband x-phase refocusing pulse designed by GRAPE."""

    # Magnetic field (Tesla)
    sys = {'magnet': 14.1}
    sys['isotopes'] = ['1H']

    # Chemical shift (ppm)
    inter = {'zeeman': {'scalar': [0.0]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Normalised Cartesian basis states
    Sx = state(spin_system, 'Lx', 0)
    Sx = Sx / spnorm(Sx)
    Sy = state(spin_system, 'Ly', 0)
    Sy = Sy / spnorm(Sy)
    Sz = state(spin_system, 'Lz', 0)
    Sz = Sz / spnorm(Sz)

    # RF controls and offset operator
    Lx = operator(spin_system, 'Lx', 0)
    Ly = operator(spin_system, 'Ly', 0)
    Lz = operator(spin_system, 'Lz', 0)

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Control data structure: isotopes, channel map, drift, controls and offset operator
    control = {}
    control['isotopes'] = ['1H']
    control['channels'] = [1, 1]
    control['drifts'] = [[H]]
    control['operators'] = [Lx, Ly]
    control['off_ops'] = [Lz]

    # Offset range in Hz (as per the paper), initial and target states
    control['offsets'] = [np.linspace(-12.5e3, 12.5e3, 101)]
    control['rho_init'] = [Sx, Sy, Sz]
    control['rho_targ'] = [Sx, -Sy, -Sz]

    # Pulse grid and power level, as per the paper
    control['pulse_dt'] = (200e-6 / 600) * np.ones(600)
    control['pwr_levels'] = 2 * np.pi * 30e3

    # Penalties and their weights, optimiser and maximum iterations
    control['penalties'] = ['NS', 'SNS']
    control['p_weights'] = [0.01, 100]
    control['method'] = 'lbfgs'
    control['max_iter'] = 200

    # Visual diagnostics
    control['plotting'] = ['phi_controls', 'xy_controls', 'spectrogram', 'robustness']

    # Random initial guess
    # DIV: 61e5d5ef5ceab61d10db5f
    guess = np.random.randn(2, 600) / 10

    # Optimisation
    spin_system = optimcon(spin_system, control)
    xy_profile, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Convert normalised waveform to physical rad/s controls
    CLx = control['pwr_levels'] * xy_profile[0, :]
    CLy = control['pwr_levels'] * xy_profile[1, :]

    # Initial and target state matrices, hoisted out of the offset loop
    # DIV: a1fa32a2b28ea43977a268
    rho_init_multi = sps.hstack([Sx, Sy, Sz])
    rho_targ_multi = sps.hstack([Sx, -Sy, -Sz])

    # Test the pulse
    # DIV: 2f45305b4f05ff6bb39eb1
    offs_hz = np.linspace(-25e3, 25e3, 201)
    fidelities = np.zeros(offs_hz.shape)
    fidelities[:] = parfor(
        refoc_offset_fidelity,
        range(offs_hz.size),
        (offs_hz, H, Lz, spin_system, control, CLx, CLy, rho_init_multi, rho_targ_multi),
    )

    # Plot the fidelity profile
    kfigure()
    plt.plot(offs_hz / 1e3, fidelities)
    kgrid()
    kxlabel('offset, kHz')
    kylabel('fidelity')
    plt.xlim([-25, 25])
    plt.ylim([-1.1, 1.1])
    plt.show()


if __name__ == '__main__':
    bb_refocusing_pulse()
