"""
Field profile of a NOVEL DNP experiment. <I_z> on 1H after a
0.25 us contact time is calculated as a function of electron
pulse amplitude and offset. Further information in:

              https://doi.org/10.1063/1.5000528

Translated from novel_field_profile.m

Calculation time: seconds.

MATLAB implementation author(s):

    venkata-subbarao.redrouthu@uni-konstanz.de
    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    noveldnp,
    powder,
    spinach_capture,
    state,
)


@add_citation('Jain2017', 'Off-resonance NOVEL DNP')
def novel_field_profile():
    """NOVEL DNP field profile as a function of MW offset."""

    # X-band magnet
    sys = {'magnet': 0.34, 'isotopes': ['E', '1H', '1H'], 'output': 'hush'}

    # Zeeman interactions (g-tensor for trityl, ppm guess for 1H)
    inter = {
        'zeeman': {
            'eigs': [np.array([2.00319, 2.00319, 2.00258]), np.array([0, 0, 5]), np.array([0, 5, 0])],
            'euler': [
                (np.pi / 180) * np.array([0, 10, 0]),
                (np.pi / 180) * np.array([0, 0, 10]),
                (np.pi / 180) * np.array([100, 0, 0]),
            ],
        },
        'coordinates': [
            np.array([0.000, 0.000, 0.000]),
            np.array([0.000, 3.500, 0.000]),
            np.array([2.475, 2.475, 0.000]),
        ],
        'temperature': 80,
    }

    # Basis set
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Detection state and experiment parameters
    parameters = {
        'coil': state(spin_system, 'Lz', '1H'),
        'spins': ['E', '1H'],
        # Sequence time step, seconds; number of time steps; NOVEL pulse sequence
        'timestep': 1e-9,
        'nsteps': 250,
        'flippulse': 1,
        # Electron nutation frequency and 90-degree pulse duration
        'irr_powers': 14.48e6,
        'pulse_dur': 1 / (4 * 14.48e6),
        # Spherical averaging grid; sequence needs rho_eq
        'grid': 'rep_2ang_100pts_sph',
        'needs': ['aniso_eq'],
    }

    # Microwave offsets, Hz
    offsets = np.linspace(-35e6, 35e6, 71)
    reference_point = -3.3e6

    # Preallocate field profile
    field_prof = np.zeros(len(offsets))

    # Loop over offsets
    for m in range(len(offsets)):
        # Set the offset
        localpar = parameters.copy()
        localpar['offset'] = [offsets[m] + reference_point, 0]

        # Run the simulation
        contactcurve = powder(spin_system, noveldnp, localpar, 'esr')

        # Extract the answer
        field_prof[m] = np.real(contactcurve[-1])

    # Plotting
    kfigure()
    plt.plot(offsets / 1e6, field_prof)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kylabel(r'$I_{\rm{z}}$ expectation value on $^{1}$H')
    kxlabel('Microwave resonance offset, MHz')
    kgrid()
    plt.show()

    spinach_capture(offsets=offsets, field_prof=field_prof)


if __name__ == '__main__':
    novel_field_profile()
