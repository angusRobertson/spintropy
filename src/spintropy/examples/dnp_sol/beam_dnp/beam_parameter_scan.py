"""
2D parameter scan of a BEAM DNP experiment. <I_z> after a set
contact time is calculated as a function of electron pulse
amplitude and offset. Further information in:

            https://doi.org/10.1126/sciadv.abq0536

Translated from beam_parameter_scan.m

Calculation time: minutes (a large powder grid is needed).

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
    kcolourbar,
    kfigure,
    kxlabel,
    kylabel,
    parfor,
    spinach_capture,
    state,
)
from spintropy.examples.dnp_sol.beam_dnp.beam_scan_point import beam_scan_point


@add_citation('Wili2022', 'Broadband pulsed DNP sequences')
def beam_parameter_scan():
    """BEAM DNP 2D parameter scan: offset vs nutation frequency."""

    # X-band magnet
    sys = {'magnet': 0.3483, 'isotopes': ['E', '1H', '1H']}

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

    # Electron pulse nutation frequency grid, Hz
    nutfrqs = np.linspace(20e6, 40e6, 30)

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

        # Parallel loop over nutation freqs
        dnp_surf[:, m] = parfor(beam_scan_point, range(len(nutfrqs)), (parameters, nutfrqs, spin_system, beamdnp))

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
    beam_parameter_scan()
