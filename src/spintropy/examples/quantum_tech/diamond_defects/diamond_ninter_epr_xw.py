"""
Field-swept powder EPR spectra of a nitrogen interstitial
defect in diamond at X and W bands.

Translated from diamond_ninter_epr_xw.m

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
    diamond_n_inter,
    fieldsweep,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    scale_figure,
    spinach_capture,
)


def diamond_ninter_epr_xw():
    """Field-swept powder EPR spectra of a nitrogen interstitial defect in diamond."""

    # Set WAR9 nitrogen interstitial centre parameters
    ninter_params = {}
    ninter_params['orientation'] = '111'
    ninter_params['nitrogen'] = '15N'
    ninter_params['centre'] = 'war9'

    # Build the spin system
    sys, inter = diamond_n_inter(ninter_params)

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
    parameters['fwhm'] = 1e-5
    parameters['int_tol'] = 0.1
    parameters['tm_tol'] = 0.1
    parameters['npoints'] = 1024
    parameters['rspt_order'] = np.inf

    # Set X-band parameters
    parameters['mw_freq'] = 9.755e9
    parameters['window'] = [0.347, 0.349]

    # Run the X-band simulation
    spec_x = fieldsweep(spin_system, parameters)

    # Snapshot the parameters as fieldsweep() updated them
    # DIV: 1b5b5fbad9287c3b800662
    par_x = dict(parameters)

    # Plot the X-band spectrum
    kfigure()

    # Figure scaling factors as a two-element array
    # DIV: 99bec01d533d734c1b1c48
    scale_figure(np.array([1.50, 0.75]))
    plt.subplot(1, 2, 1)

    # Plot the real part of the complex spectrum
    # DIV: 823fb7c3269a1324be1494
    plt.plot(par_x['b_axis'], np.real(spec_x))
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    ktitle('WAR9 N interstitial X-band EPR')
    _xlim_tight()
    _ylim_padded()
    kgrid()

    # Set W-band parameters
    parameters['mw_freq'] = 94e9
    parameters['window'] = [3.351, 3.355]

    # Run the W-band simulation
    spec_w = fieldsweep(spin_system, parameters)

    # Snapshot the parameters as fieldsweep() updated them
    # DIV: 172d115c77831b8bf7a1d5
    par_w = dict(parameters)

    # Plot the W-band spectrum
    plt.subplot(1, 2, 2)

    # Plot the real part of the complex spectrum
    # DIV: 90231ea2a070bb3bd5e827
    plt.plot(par_w['b_axis'], np.real(spec_w))
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    ktitle('WAR9 N interstitial W-band EPR')
    _xlim_tight()
    _ylim_padded()
    kgrid()

    # Show the figure
    # DIV: b6586c631b291179e0adf5
    plt.show()

    spinach_capture(par_x_b_axis=par_x['b_axis'], spec_x=spec_x, par_w_b_axis=par_w['b_axis'], spec_w=spec_w)


def _xlim_tight(ax: Axes | None = None) -> None:
    """Fits the horizontal limits of one set of axes tightly to the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # A zero x margin is what makes an autoscale tight
    # DIV: c151f7e96321a84fd0344b
    ax.set_xmargin(0.0)


def _ylim_padded(ax: Axes | None = None) -> None:
    """Pads the vertical limits of one set of axes around the data range."""

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad the vertical limits by 7% of the data range on each side
    # DIV: cb0ac89320018fadb69e26
    ax.set_ymargin(0.07)

    # Re-run the vertical autoscale so the new margin takes effect
    # DIV: bd89beb9ed1ed02d1aa5db
    ax.autoscale(enable=True, axis='y', tight=False)


if __name__ == '__main__':
    diamond_ninter_epr_xw()
