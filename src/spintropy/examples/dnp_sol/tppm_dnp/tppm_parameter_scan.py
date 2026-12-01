"""
2D parameter scan of a TPPM DNP experiment. <I_z> after a set
contact time is calculated as a function of electron pulse
amplitude and offset. Further information in:

             https://doi.org/10.1063/5.0153053

Translated from tppm_parameter_scan.m

Calculation time: minutes (a large powder grid is needed).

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
    kcolourbar,
    kfigure,
    kxlabel,
    kylabel,
    powder,
    spinach_capture,
    state,
    xixdnp,
)


@add_citation('Redrouthu2023', 'TPPM pulsed DNP sequence')
def tppm_parameter_scan():
    """TPPM DNP 2D parameter scan: offset vs nutation frequency."""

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
        # Pulse duration (s)
        'pulse_dur': 48e-9,
        # Number of TPPM DNP blocks, second pulse 120 degrees off
        'nloops': 150,
        'phase': 2 * np.pi / 3,
        # Spherical averaging grid; the sequence needs rho_eq
        'grid': 'rep_2ang_400pts_sph',
        'needs': ['aniso_eq'],
    }

    # Microwave resonance offset grid, Hz
    offsets = np.linspace(-100e6, 100e6, 120)
    reference_point = -13e6

    # Electron pulse nutation frequency grid, Hz
    nutfrqs = np.linspace(10e6, 50e6, 30)

    # Hush the output
    spin_system['sys']['output'] = 'hush'

    # Generate axis ticks
    X, Y = np.meshgrid(offsets / 1e6, nutfrqs / 1e6)

    # Get the figure going
    fig = kfigure()
    ax = fig.add_subplot()
    dnp_surf = np.zeros((len(nutfrqs), len(offsets)))

    # Loop over offsets
    for m in range(len(offsets)):
        # Set the offsets
        parameters['offset'] = [offsets[m] + reference_point, 0]

        # Loop over nutation freqs
        for n in range(len(nutfrqs)):
            # Set electron nutation frequency
            localpar = parameters.copy()
            localpar['irr_powers'] = nutfrqs[n]

            # Compute the contact curve
            contact_curve = powder(spin_system, xixdnp, localpar, 'esr')

            # Take the last point
            dnp_surf[n, m] = np.real(contact_curve[-1])

        # Update the plot
        ax.clear()
        ax.contourf(X, Y, dnp_surf, 100, cmap='jet')
        kylabel('Electron nutation frequency, MHz', ax=ax)
        kxlabel('Microwave resonance offset, MHz', ax=ax)
        kcolourbar(r'$I_{\rm{z}}$ expectation value on $^{1}$H', ax=ax)
        plt.pause(0.01)

    plt.show()

    spinach_capture(X=X, Y=Y, dnp_surf=dnp_surf)


if __name__ == '__main__':
    tppm_parameter_scan()
