"""
Matching condition plot for JDNP - proton polarisation at a particular
time as a function of the external field and the inter-electron exchange
coupling. Further details in:

          https://doi.org/10.1039/d1cp04186j

Translated from fig_1_exch_and_field_scan.m

Calculation time: hours, line-by-line plotting

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import add_citation, g2freq, kcolourbar, kfigure, kxlabel, kylabel, parfor, scale_figure, spinach_capture
from spintropy.examples.dnp_liq.jdnp.exchange_dnp_point import exchange_dnp_point
from spintropy.examples.dnp_liq.jdnp.system_specification import system_specification


@add_citation('Concilio2022', 'J-driven DNP in solution')
def fig_1_exch_and_field_scan():
    """JDNP matching condition: 1H DNP vs B0 and exchange coupling."""

    # Load the spin system
    sys, inter, bas, parameters = system_specification()

    # Experiment parameters: power in rad/s, duration in seconds
    parameters['mw_pwr'] = (2 * np.pi * 1e6) / 2
    parameters['mw_dur'] = 20e-3

    # Field and coupling grids, Tesla and Hz
    field_grid = np.linspace(0.25, 3.0, 256)
    exch_grid = np.linspace(-100e9, 100e9, 256)

    # Preallocate output array
    dnp = np.zeros((len(field_grid), len(exch_grid)))

    # Create and scale the figure
    kfigure()
    scale_figure(np.array([1.0, 0.65]))
    ax = plt.gca()

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Loop over the fields
    for n in range(len(field_grid)):
        # Set the magnet field
        sys['magnet'] = field_grid[n]

        # Trityl and free electron frequencies
        f_free = 2 * np.pi * g2freq(parameters['g_ref'], sys['magnet'])
        f_trityl = 2 * np.pi * g2freq(parameters['g_trityl'], sys['magnet'])

        # Microwave offset
        parameters['mw_off'] = f_trityl - f_free

        # Parallel loop over exchange couplings
        # KEEP: de1322a2c77b0c9ea1ff33
        dnp[n, :] = parfor(
            exchange_dnp_point,
            range(len(exch_grid)),
            (inter, exch_grid, sys, bas, parameters),
        )

        # Update the plot
        ax.clear()
        ax.imshow(
            dnp,
            aspect='auto',
            extent=[exch_grid[0] / 1e9, exch_grid[-1] / 1e9, field_grid[-1], field_grid[0]],
            origin='upper',
        )
        kxlabel(r'$\omega_{ex}$ / GHz', ax=ax)
        kylabel(r'$B_0$, Tesla', ax=ax)
        kcolourbar(r'$^{1}$H DNP @ 20 ms', ax=ax)
        plt.draw()
        plt.pause(0.01)

    plt.show()

    spinach_capture(dnp=dnp)


if __name__ == '__main__':
    fig_1_exch_and_field_scan()
