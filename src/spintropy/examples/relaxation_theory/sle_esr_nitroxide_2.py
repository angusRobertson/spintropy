"""
Slow motion regime simulation of an ESR spectrum of a nitroxide radical.
Set to reproduce Figure 2 from the paper by Concilio et al.:

                    http://arxiv.org/abs/1511.01667

Translated from sle_esr_nitroxide_2.m

Calculation time: seconds

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    gauss2mhz,
    gridfree,
    kfigure,
    plot_1d,
    slowpass,
    spinach_capture,
    state,
)


@add_citation('Concilio2015', 'Spin-labelled nitroxide EPR lineshape simulation')
def sle_esr_nitroxide_2():
    """Slow motion ESR spectrum of nitroxide radical."""

    # Magnet field
    sys = {'magnet': 0.3343}

    # Isotopes
    sys['isotopes'] = ['14N', 'E']

    # Coupling Matrices
    inter = {'coupling': {'matrix': [[None, None], [None, None]]}}
    inter['coupling']['matrix'][0][1] = 1e6 * gauss2mhz(
        np.array(
            [[1.000e001, 3.544e000, 1.170e001], [3.544e000, 1.800e001, 5.072e000], [1.170e001, 5.072e000, 3.000e001]]
        )
    )

    # Zeeman Interactions
    inter['zeeman'] = {'matrix': [None, None]}
    inter['zeeman']['matrix'][1] = np.array(
        [[2.0065794, -0.0007548, -0.0032848], [-0.0007548, 2.0056940, -0.0006008], [-0.0032848, -0.0006008, 2.0048920]]
    )

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # SLE parameters
    parameters = {}
    parameters['max_rank'] = 7
    parameters['tau_c'] = 17e-9
    parameters['rho0'] = state(spin_system, 'L+', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['decouple'] = []
    parameters['spins'] = ['E']
    parameters['sweep'] = [-2.2e8, 2e8]
    parameters['npoints'] = 1650
    parameters['zerofill'] = 1650
    parameters['axis_units'] = 'GHz-labframe'
    parameters['invert_axis'] = 1
    parameters['derivative'] = 1

    # SLE simulation
    spectrum_sle = gridfree(spin_system, slowpass, parameters, 'esr')

    # SLE plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum_sle), parameters)
    plt.show()

    spinach_capture(spectrum_sle=spectrum_sle)


if __name__ == '__main__':
    sle_esr_nitroxide_2()
