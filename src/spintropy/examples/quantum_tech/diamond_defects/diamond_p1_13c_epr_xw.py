"""
Field-swept powder EPR spectra of a P1 centre
in 13C-enriched diamond at X and W bands.

Translated from diamond_p1_13c_epr_xw.m

Calculation time: minutes.

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from spintropy import (
    basis,
    create,
    diamond_p1_13c,
    fieldsweep,
    kfigure,
    kgrid,
    kill_spin,
    ktitle,
    kxlabel,
    kylabel,
    scale_figure,
    spinach_capture,
)


def diamond_p1_13c_epr_xw():
    """Field-swept powder EPR spectra of a 13C-enriched P1 centre at X and W bands."""

    # Set P1 model parameters
    p1_params = {}
    p1_params['orientation'] = '111'
    p1_params['nitrogen'] = '14N'

    # Build the spin system
    sys, inter = diamond_p1_13c(p1_params)

    # Field sweep
    sys['magnet'] = 1

    # Define the basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Run Spinach housekeeping
    spin_system = create(sys, inter)

    # Keep 14N and 13C with HFC(iso) > 8 MHz
    # DIV: 6bd2738ab5e6aa5b641525
    spin_system = kill_spin(spin_system, [4, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19])

    # Basis and formalism processing
    spin_system = basis(spin_system, bas)

    # Set common EPR parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['grid'] = 'rep_2ang_100pts_sph'
    parameters['fwhm'] = 5e-4
    parameters['int_tol'] = 0.1
    parameters['tm_tol'] = 0.1
    parameters['npoints'] = 1024
    parameters['rspt_order'] = np.inf

    # Set X-band parameters
    parameters['mw_freq'] = 9.5e9
    parameters['window'] = [0.31, 0.36]

    # Run the X-band simulation
    spec_x = fieldsweep(spin_system, parameters)

    # Snapshot the parameters as fieldsweep() updated them
    # DIV: a9c8b8dce19a6d5bb46373
    par_x = dict(parameters)

    # Plot the X-band spectrum
    kfigure()
    scale_figure(np.array([1.50, 0.75]))
    plt.subplot(1, 2, 1)
    plt.plot(par_x['b_axis'], spec_x)
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    ktitle('13C-enriched P1 X-band EPR')
    _xlim_tight()
    _ylim_padded()
    kgrid()

    # Set W-band parameters
    parameters['mw_freq'] = 94e9
    parameters['window'] = [3.33, 3.38]

    # Run the W-band simulation
    spec_w = fieldsweep(spin_system, parameters)

    # Snapshot the parameters as fieldsweep() updated them
    # DIV: a9c8b8dce19a6d5bb46373
    par_w = dict(parameters)

    # Plot the W-band spectrum
    plt.subplot(1, 2, 2)
    plt.plot(par_w['b_axis'], spec_w)
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    ktitle('13C-enriched P1 W-band EPR')
    _xlim_tight()
    _ylim_padded()
    kgrid()

    # Show the figure
    # DIV: ea6a080c7de306019f15c2
    plt.show()

    spinach_capture(par_x_b_axis=par_x['b_axis'], spec_x=spec_x, par_w_b_axis=par_w['b_axis'], spec_w=spec_w)


def _xlim_tight(ax: Axes | None = None) -> None:
    """Fits the horizontal limits of one set of axes tightly to the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # A zero x margin is what makes an autoscale tight
    ax.set_xmargin(0.0)


def _ylim_padded(ax: Axes | None = None) -> None:
    """Pads the vertical limits of one set of axes around the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad the vertical limits by 7% of the data range on each side
    # DIV: de2296bd8a78c643f4358c
    ax.set_ymargin(0.07)
    ax.autoscale(enable=True, axis='y', tight=False)


if __name__ == '__main__':
    diamond_p1_13c_epr_xw()
