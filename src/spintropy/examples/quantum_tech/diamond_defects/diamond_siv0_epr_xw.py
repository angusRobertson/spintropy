"""
Field-swept powder EPR spectra of SiV0 centre
in diamond at X and W bands.

Translated from diamond_siv0_epr_xw.m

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
    diamond_siv0,
    fieldsweep,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    scale_figure,
    spinach_capture,
)


def diamond_siv0_epr_xw():
    """Field-swept powder EPR spectra of SiV0 centre in diamond at X and W bands."""

    # Set SiV0 centre model parameters
    siv0_params = {}
    siv0_params['orientation'] = '111'
    siv0_params['silicon'] = '29Si'
    siv0_params['n_13c'] = 0

    # Build the spin system
    sys, inter = diamond_siv0(siv0_params)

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
    parameters['spins'] = ['E3']
    parameters['grid'] = 'rep_2ang_100pts_sph'
    parameters['fwhm'] = 0.001
    parameters['int_tol'] = 1e-4
    parameters['tm_tol'] = 0.001
    parameters['npoints'] = 2048
    parameters['rspt_order'] = np.inf

    # Set X-band parameters
    parameters['mw_freq'] = 9.5e9
    parameters['window'] = [0.1, 0.5]

    # Run the X-band simulation
    spec_x = fieldsweep(spin_system, parameters)

    # Snapshot the parameters as fieldsweep() updated them
    # DIV: d1e095b39a09ebad79a8dc
    par_x = dict(parameters)

    # Plot the X-band spectrum
    kfigure()
    scale_figure(np.array([1.50, 0.75]))
    plt.subplot(1, 2, 1)
    plt.plot(par_x['b_axis'], spec_x)
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    ktitle('SiV0 X-band EPR')
    _xlim_tight()
    _ylim_padded()
    kgrid()

    # Set W-band parameters
    parameters['mw_freq'] = 94e9
    parameters['window'] = [3.2, 3.5]

    # Run the W-band simulation
    spec_w = fieldsweep(spin_system, parameters)

    # Snapshot the parameters as fieldsweep() updated them
    # DIV: d1e095b39a09ebad79a8dc
    par_w = dict(parameters)

    # Plot the W-band spectrum
    plt.subplot(1, 2, 2)
    plt.plot(par_w['b_axis'], spec_w)
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    ktitle('SiV0 W-band EPR')
    _xlim_tight()
    _ylim_padded()
    kgrid()

    # Show the figure
    # DIV: 028cfab9f2e358473c2905
    plt.show()

    # Record each band's field axis and spectrum for parity comparison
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
    # DIV: 1fe6ad4b0ab1ee45a48a1e
    ax.set_ymargin(0.07)
    ax.autoscale(enable=True, axis='y', tight=False)


if __name__ == '__main__':
    diamond_siv0_epr_xw()
