"""
Field-swept powder EPR spectra of an NV centre
in diamond at X and W bands.

Translated from diamond_nvm_epr_xw.m

Calculation time: seconds.

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    diamond_nvm_gs,
    fieldsweep,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    scale_figure,
    spinach_capture,
)


def diamond_nvm_epr_xw():
    """Field-swept powder EPR spectra of an NV centre in diamond at X and W bands."""

    # Set NV centre parameters
    nv_params = {}
    nv_params['orientation'] = '111'
    nv_params['nitrogen'] = '14N'

    # Build the spin system
    sys, inter = diamond_nvm_gs(nv_params)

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
    parameters['int_tol'] = 0.0001
    parameters['tm_tol'] = 0.01
    parameters['npoints'] = 512
    parameters['rspt_order'] = np.inf

    # Set X-band parameters
    parameters['mw_freq'] = 9.5e9
    parameters['window'] = [0.1, 0.5]

    # Run the X-band simulation
    spec_x = fieldsweep(spin_system, parameters)

    # Snapshot the parameters as fieldsweep() updated them
    # DIV: e2fe1cf0537bd4516e892e
    par_x = dict(parameters)

    # Plot the X-band spectrum
    kfigure()

    # Figure scaling factors as a two-element array
    # DIV: 542926f1c40e231609caf1
    scale_figure(np.array([1.50, 0.75]))
    plt.subplot(1, 2, 1)

    # Plot the real part of the complex spectrum
    # DIV: 104c292b726d2ae230a450
    plt.plot(par_x['b_axis'], np.real(spec_x))
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    ktitle('NV$^{-}$ X-band EPR')
    _xlim_tight()
    _ylim_padded()
    kgrid()

    # Set W-band parameters
    parameters['mw_freq'] = 94e9
    parameters['window'] = [3.2, 3.5]

    # Run the W-band simulation
    spec_w = fieldsweep(spin_system, parameters)

    # Snapshot the parameters as fieldsweep() updated them
    # DIV: 58a58a0074229120988196
    par_w = dict(parameters)

    # Plot the W-band spectrum
    plt.subplot(1, 2, 2)
    plt.plot(par_w['b_axis'], np.real(spec_w))
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    ktitle('NV$^{-}$ W-band EPR')
    _xlim_tight()
    _ylim_padded()
    kgrid()

    # Display the figure
    plt.show()

    spinach_capture(par_x_b_axis=par_x['b_axis'], spec_x=spec_x, par_w_b_axis=par_w['b_axis'], spec_w=spec_w)


def _xlim_tight(ax=None):
    """Fits the horizontal limits of one set of axes tightly to the data range."""

    # DIV: 4bbdc97538f65f511ea567

    # Use current axes if none provided
    if ax is None:
        ax = plt.gca()

    # A zero x margin is what makes an autoscale tight
    ax.set_xmargin(0.0)


def _ylim_padded(ax=None):
    """Pads the vertical limits of one set of axes around the data range."""

    # DIV: d30db565d5d116ae1d24cf

    # Use current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad the vertical limits by 7% of the data range on each side
    ax.set_ymargin(0.07)


if __name__ == '__main__':
    diamond_nvm_epr_xw()
