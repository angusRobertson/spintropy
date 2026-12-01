"""
The transformation of -E_z into I_z during the contact time of the
X-inverse-X DNP experiment. Further information in:

              https://doi.org/10.1021/jacs.1c09900

Translated from xix_contact_curve.m

Calculation time: seconds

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


@add_citation('Redrouthu2022', 'X-inverse-X pulsed DNP sequence')
def xix_contact_curve():
    """XiX DNP contact curve: -E_z to I_z transformation."""

    # Q-band magnet
    sys = {'magnet': 1.2142, 'isotopes': ['E', '1H', '1H']}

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
        # -13 MHz reference point, 59.5 MHz offset
        'offset': [(-13.0 + 59.5) * 1e6, 0],
        # Electron nutation frequency (Hz) and pulse duration (s)
        'irr_powers': 17.8e6,
        'pulse_dur': 48e-9,
        # Number of XiX DNP blocks, second pulse in inverted phase
        'nloops': 80,
        'phase': np.pi,
        # Powder averaging grid; the sequence needs rho_eq
        'grid': 'rep_2ang_1600pts_sph',
        'needs': ['aniso_eq'],
    }

    # Run the calculation
    contact_curve = powder(spin_system, xixdnp, parameters, 'esr')

    # Plotting
    time_axis = np.linspace(0, 2 * parameters['pulse_dur'] * parameters['nloops'], parameters['nloops'] + 1)
    kfigure()
    plt.plot(time_axis, np.real(contact_curve))
    kxlabel('contact time, seconds')
    kylabel(r'$I_{\rm{z}}$ expectation value on $^{1}$H')
    plt.xlim([time_axis[0], time_axis[-1]])
    kgrid()
    plt.show()

    spinach_capture(time_axis=time_axis, contact_curve=contact_curve)


if __name__ == '__main__':
    xix_contact_curve()
