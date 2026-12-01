"""
The transformation of -E_z into I_z during the contact time of the
NOVEL Solid Effect DNP experiment. Further information in:

              https://doi.org/10.1063/1.5000528

Translated from novel_contact_curve.m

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
    noveldnp,
    powder,
    spinach_capture,
    state,
)


@add_citation('Jain2017', 'Off-resonance NOVEL DNP')
def novel_contact_curve():
    """NOVEL DNP contact curve: -E_z to I_z transformation."""

    # X-band magnet
    sys = {'magnet': 0.34, 'isotopes': ['E', '1H', '1H']}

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
        # -3.3 MHz reference point, 0.0 MHz offset
        'offset': [(-3.3 + 0.0) * 1e6, 0],
        # Electron pulse nutation frequency [Hz] and 90-degree pulse duration
        'irr_powers': 14.48e6,
        'pulse_dur': 1 / (4 * 14.48e6),
        # Sequence time step, seconds; spherical averaging grid; number of time steps
        'timestep': 1e-9,
        'grid': 'rep_2ang_400pts_sph',
        'nsteps': 2400,
        # NOVEL pulse sequence; sequence needs rho_eq
        'flippulse': 1,
        'needs': ['aniso_eq'],
    }

    # Run the calculation
    contact_curve = powder(spin_system, noveldnp, parameters, 'esr')

    # Plotting
    time_axis = np.linspace(0, parameters['timestep'] * parameters['nsteps'], parameters['nsteps'] + 1)
    kfigure()
    plt.plot(time_axis, np.real(contact_curve))
    kxlabel('contact time, seconds')
    kylabel(r'$I_{\rm{z}}$ expectation value on $^{1}$H')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    plt.show()

    spinach_capture(time_axis=time_axis, contact_curve=contact_curve)


if __name__ == '__main__':
    novel_contact_curve()
