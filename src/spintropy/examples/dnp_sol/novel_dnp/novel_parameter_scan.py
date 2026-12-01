"""
2D parameter scan of a NOVEL DNP experiment. <I_z> on 1H after a
0.25 us contact time is calculated as a function of electron pul-
se amplitude and offset. Further information in:

               https://doi.org/10.1063/1.5000528

Translated from novel_parameter_scan.m

Calculation time: minutes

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
    noveldnp,
    powder,
    spinach_capture,
    state,
)


@add_citation('Jain2017', 'Off-resonance NOVEL DNP')
def novel_parameter_scan():
    """NOVEL DNP 2D parameter scan: offset vs nutation frequency."""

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
        # Sequence needs rho_eq; spherical averaging grid
        'needs': ['aniso_eq'],
        'grid': 'rep_2ang_100pts_sph',
    }

    # Offset range, Hz
    offsets = np.linspace(-35e6, 35e6, 71)
    reference_point = -3.3e6

    # Nutation frequency range, Hz
    nutfrqs = np.linspace(1e6, 30e6, 30)

    # Hush the output
    spin_system['sys']['output'] = 'hush'

    # Generate axis ticks
    X, Y = np.meshgrid(offsets / 1e6, nutfrqs / 1e6)

    # Get the figure going
    fig = kfigure()
    ax = fig.add_subplot()
    dnp_surf = np.zeros((len(nutfrqs), len(offsets)))

    # Loop over powers
    for n in range(len(nutfrqs)):
        # Set nutation frequency
        parameters['irr_powers'] = nutfrqs[n]

        # Get 90-degree pulse duration
        parameters['pulse_dur'] = 1 / (4 * parameters['irr_powers'])

        # Loop over offsets
        for m in range(len(offsets)):
            # Set the offsets
            localpar = parameters.copy()
            localpar['offset'] = [offsets[m] + reference_point, 0]

            # Run the simulation
            contact_curve = powder(spin_system, noveldnp, localpar, 'esr')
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
    novel_parameter_scan()
