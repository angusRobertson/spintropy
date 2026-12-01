"""
Field-swept powder EPR spectra of Ni defects
in diamond at X and W bands.

Translated from diamond_ni_epr_xw.m

Calculation time: seconds.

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
    diamond_ni,
    fieldsweep,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    scale_figure,
    spinach_capture,
)


def diamond_ni_epr_xw():
    """Field-swept powder EPR spectra of Ni defects in diamond at X and W bands."""

    # Set Ni NE1 centre model parameters
    ni_params = {}
    ni_params['centre'] = 'ne1'
    ni_params['orientation'] = '111'

    # Build the spin system
    sys, inter = diamond_ni(ni_params)

    # Field sweep
    sys['magnet'] = 1

    # Define the basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # EPR sim parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['grid'] = 'rep_2ang_100pts_sph'
    parameters['fwhm'] = 0.0001
    parameters['int_tol'] = 1e-4
    parameters['tm_tol'] = 0.1
    parameters['npoints'] = 2048
    parameters['rspt_order'] = np.inf

    # Set X-band parameters
    parameters['mw_freq'] = 9.5e9
    parameters['window'] = [0.3, 0.36]

    # Run the X-band simulation
    spec_x = fieldsweep(spin_system, parameters)

    # Snapshot the parameters as fieldsweep() updated them
    # DIV: c4098d6c33a77c37aac0a2
    par_x = dict(parameters)

    # Plot the X-band spectrum
    kfigure()
    scale_figure(np.array([1.50, 0.75]))
    plt.subplot(1, 2, 1)
    # DIV: 3d851d3e947ee2458d5b3d
    plt.plot(par_x['b_axis'], np.real(spec_x))
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    ktitle('Ni NE1 X-band EPR')
    _xlim_tight()
    _ylim_padded()
    kgrid()

    # Set W-band parameters
    parameters['mw_freq'] = 94e9
    parameters['window'] = [3.1, 3.4]

    # Run the W-band simulation
    spec_w = fieldsweep(spin_system, parameters)

    # Snapshot the parameters as fieldsweep() updated them
    # DIV: c4098d6c33a77c37aac0a2
    par_w = dict(parameters)

    # Plot the W-band spectrum
    plt.subplot(1, 2, 2)
    # DIV: 3d851d3e947ee2458d5b3d
    plt.plot(par_w['b_axis'], np.real(spec_w))
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    ktitle('Ni NE1 W-band EPR')
    _xlim_tight()
    _ylim_padded()
    kgrid()

    # Show the figure
    # DIV: 33d070173dbfa2aa6c16ee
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
    # DIV: 7f0a031cc1527cdea0ed23
    ax.set_ymargin(0.07)
    ax.autoscale(enable=True, axis='y', tight=False)


if __name__ == '__main__':
    diamond_ni_epr_xw()
