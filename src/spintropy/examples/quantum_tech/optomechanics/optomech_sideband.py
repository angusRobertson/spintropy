"""
Optomechanical sideband transfer of a phonon Fock state into a
driven cavity. A red-detuned coherent drive on the cavity acti-
vates the beam-splitter part of the radiation pressure coupling,
and the second Fock state of the mechanical oscillator is cohe-
rently exchanged with the cavity field. Model and parameters
from the propagation test set of QuantumPropagators.jl; all
quantities are in the dimensionless units of the source, with
input values divided by 2*pi to cancel the Hz convention.

Translated from optomech_sideband.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    assume,
    basis,
    create,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    propagator,
    spinach_capture,
    state,
)


def optomech_sideband():
    """Optomechanical sideband transfer of a phonon Fock state into a driven cavity."""

    # Magnet field
    sys = {'magnet': 0}

    # Cavity with five and phonon mode with eleven Fock levels
    sys['isotopes'] = ['C5', 'V11']

    # Mode frequencies, cavity in the red-detuned drive rotating frame
    # DIV: 3f95abd085dc1eeb604262
    inter = {'modes': {}}
    inter['modes']['frqs'] = [10 / (2 * np.pi), 10 / (2 * np.pi)]

    # Radiation pressure coupling, cavity number times phonon coordinate
    # DIV: b7db3c93f8aa7c82912088
    inter['modes']['longitudinal'] = [[None, None], [None, None]]
    inter['modes']['longitudinal'][0][1] = -np.sqrt(2) / (2 * np.pi)

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Hamiltonian from the declared interactions
    # DIV: da07418a14e6681314f1ea
    H, _ = hamiltonian(assume(spin_system, 'labframe'), 'comm')

    # Coherent drive on the cavity
    H = H + 2 * (operator(spin_system, 'C', 0) + operator(spin_system, 'A', 0))

    # Number operators of the two modes
    Nc = operator(spin_system, 'N', 0)
    Nm = operator(spin_system, 'N', 1)

    # Empty cavity and second phonon Fock state
    rho = state(spin_system, ['BL1', 'BL3'], [0, 1])

    # Time grid of the source calculation
    nsteps = 250
    dt = 0.2
    time_axis = dt * np.arange(nsteps + 1)

    # Propagator over one time step
    P = propagator(spin_system, H, dt)

    # Preallocate occupation trajectories
    # DIV: c77186a1a3f3a4df7d1f8d
    n_cav = np.zeros(nsteps + 1)
    n_mech = np.zeros(nsteps + 1)

    # Propagate and record mode occupations
    for n in range(nsteps + 1):
        # DIV: 44d5f94c4ddfd9263114f2
        n_cav[n] = np.real((Nc @ rho).trace())
        n_mech[n] = np.real((Nm @ rho).trace())
        rho = P @ rho @ P.conj().T

    # Validate the trace preservation
    if np.abs(rho.trace() - 1) > 1e-6:
        raise RuntimeError('propagation is not trace-preserving.')

    # Validate the initial phonon occupation
    if np.abs(n_mech[0] - 2) > 1e-12:
        raise RuntimeError('initial phonon occupation is not two.')

    # Validate the sideband transfer into the cavity
    # KEEP: 38e355dc824a485f08a323
    if np.max(n_cav) < 1.5:
        raise RuntimeError('sideband transfer into the cavity did not occur.')

    # Plot the mode occupation dynamics
    # DIV: 1e814580e06d58d0c0276f
    kfigure()
    plt.plot(time_axis, np.column_stack([n_cav, n_mech]), linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('time, dimensionless')
    kylabel('mode occupation numbers')
    ktitle('optomechanical sideband transfer')
    klegend(['cavity', 'mechanical mode'], loc='best')

    plt.show()

    # DIV: a7cdf133675487ea15513b
    spinach_capture(time_axis=time_axis, n_cav=n_cav, n_mech=n_mech)


if __name__ == '__main__':
    optomech_sideband()
