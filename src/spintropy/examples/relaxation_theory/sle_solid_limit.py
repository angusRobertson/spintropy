"""
Solid limit of Stochastic Liouville equation formalism.

Translated from sle_solid_limit.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    gauss2mhz,
    gridfree,
    kfigure,
    ktitle,
    kxlabel,
    num2str,
    plot_1d,
    scale_figure,
    slowpass,
    spinach_capture,
    state,
)


def sle_solid_limit():
    """Solid limit of SLE formalism."""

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
    parameters['rho0'] = state(spin_system, 'L+', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['decouple'] = []
    parameters['spins'] = ['E']
    parameters['sweep'] = [-2.2e8, 2e8]
    parameters['npoints'] = 240
    parameters['zerofill'] = 240
    parameters['axis_units'] = 'GHz-labframe'
    parameters['invert_axis'] = 1
    parameters['derivative'] = 0

    # Ranks and correlation times
    ranks = [3, 7, 15, 30]
    tau_c = [1e-9, 1e-8, 1e-7, 1e-6]

    # Start a figure
    fig = kfigure()
    scale_figure(np.array([3.0, 1.0]))
    axes = fig.subplots(1, len(ranks))

    # Loop over correlation times
    for n in range(len(ranks)):
        # Set the parameters
        parameters['max_rank'] = ranks[n]
        parameters['tau_c'] = tau_c[n]

        # SLE simulation
        spectrum_sle = gridfree(spin_system, slowpass, parameters, 'esr')

        # SLE plotting
        plt.sca(axes[n])
        plot_1d(spin_system, np.real(spectrum_sle), parameters)
        ktitle(f'$\\tau_{{c}}=10^{{{num2str(np.log10(tau_c[n]))}}}$', ax=axes[n])
        kxlabel('El. Zeeman freq., GHz', ax=axes[n])

    plt.show()

    spinach_capture(spectrum_sle=spectrum_sle)


if __name__ == '__main__':
    sle_solid_limit()
