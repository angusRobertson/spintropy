"""
Field profile of a TPPM DNP experiment. <I_z> after a fixed
contact time is calculated as a function of electron pulse
amplitude and offset. Further information in:

            https://doi.org/10.1063/5.0153053

Translated from tppm_field_profile.m

Calculation time: minutes (a large powder grid is needed)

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
    powder,
    spinach_capture,
    state,
    xixdnp,
)


@add_citation('Redrouthu2023', 'TPPM pulsed DNP sequence')
def tppm_field_profile():
    """TPPM DNP field profile as a function of MW offset."""

    # Q-band magnet
    sys = {'magnet': 1.2142, 'isotopes': ['E', '1H', '1H'], 'output': 'hush'}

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
        # Electron nutation frequency (Hz) and pulse duration (s)
        'irr_powers': 17.8e6,
        'pulse_dur': 48e-9,
        # Number of TPPM DNP blocks, second pulse 120 degrees off
        'nloops': 150,
        'phase': 2 * np.pi / 3,
        # Spherical averaging grid; the sequence needs rho_eq
        'grid': 'rep_2ang_1600pts_sph',
        'needs': ['aniso_eq'],
    }

    # MW resonance offset grid, Hz
    offsets = np.linspace(-150e6, 150e6, 120)
    reference_point = -13e6

    # Preallocate field profile
    field_prof = np.zeros(len(offsets))

    # Loop over offsets
    for m in range(len(offsets)):
        # Set the offsets
        localpar = parameters.copy()
        localpar['offset'] = [offsets[m] + reference_point, 0]

        # Get the contact curve
        contact_curve = powder(spin_system, xixdnp, localpar, 'esr')

        # Record the last point
        field_prof[m] = np.real(contact_curve[-1])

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
    tppm_field_profile()
