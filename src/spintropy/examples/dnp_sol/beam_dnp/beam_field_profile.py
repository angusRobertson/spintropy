"""
Field profile of a BEAM DNP experiment. <I_z> after a fixed
contact time is calculated as a function of electron pulse
amplitude and offset. Further information in:

           https://doi.org/10.1126/sciadv.abq0536

Translated from beam_field_profile.m

Calculation time: minutes (a large powder grid is needed)

MATLAB implementation author(s):

    venkata-subbarao.redrouthu@uni-konstanz.de
    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    beamdnp,
    create,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    powder,
    spinach_capture,
    state,
)


@add_citation('Wili2022', 'Broadband pulsed DNP sequences')
def beam_field_profile():
    """BEAM DNP field profile as a function of MW offset."""

    # X-band magnet
    sys = {'magnet': 0.3483, 'isotopes': ['E', '1H', '1H'], 'output': 'hush'}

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
        # Electron nutation frequency [Hz]
        'irr_powers': 32.0e6,
        # Pulse durations, seconds; number of BEAM DNP blocks
        'pulse_dur': [20.0e-9, 28.7e-9],
        'nloops': 165,
        # Powder averaging grid; sequence needs rho_eq
        'grid': 'rep_2ang_800pts_sph',
        'needs': ['aniso_eq'],
    }

    # MW resonance offset grid, Hz
    offsets = np.linspace(-60e6, 60e6, 120)
    reference_point = -3.3e6

    # Preallocate field profile
    field_prof = np.zeros(len(offsets))

    # Loop over offsets
    for m in range(len(offsets)):
        # Set the offsets
        localpar = parameters.copy()
        localpar['offset'] = [offsets[m] + reference_point, 0]

        # Get the contact curve
        contact_curve = powder(spin_system, beamdnp, localpar, 'esr')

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
    beam_field_profile()
