"""
Field-swept powder EPR spectra of an N2V- centre
in diamond at X and W bands.

Translated from diamond_n2vm_epr_xw.m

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
    diamond_n2vm,
    fieldsweep,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    scale_figure,
    spinach_capture,
)


def diamond_n2vm_epr_xw():
    """Field-swept powder EPR spectra of an N2V- centre in diamond at X and W bands."""

    # Set N2V- centre parameters
    n2v_params = {}
    n2v_params['orientation'] = '111'
    n2v_params['nitrogen'] = '15N'
    n2v_params['include_13c'] = False

    # Build the spin system
    sys, inter = diamond_n2vm(n2v_params)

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
    parameters['fwhm'] = 0.00003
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
    # DIV: f031e75a435af9c9713f9f
    par_x = dict(parameters)

    # Plot the X-band spectrum
    kfigure()
    scale_figure(np.array([1.50, 0.75]))
    plt.subplot(1, 2, 1)

    # Plot the real part of the complex spectrum
    # DIV: 0a9dd2c51ed6abfe04a1dd
    plt.plot(par_x['b_axis'], np.real(spec_x))
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    ktitle('N2V$^{-}$ X-band EPR')
    _xlim_tight()
    _ylim_padded()
    kgrid()

    # Set W-band parameters
    parameters['mw_freq'] = 94e9
    parameters['window'] = [3.351, 3.355]

    # Run the W-band simulation
    spec_w = fieldsweep(spin_system, parameters)

    # Snapshot the parameters as fieldsweep() updated them
    # DIV: d24e0e983839ad7b9bd57b
    par_w = dict(parameters)

    # Plot the W-band spectrum
    plt.subplot(1, 2, 2)
    plt.plot(par_w['b_axis'], np.real(spec_w))
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    ktitle('N2V$^{-}$ W-band EPR')
    _xlim_tight()
    _ylim_padded()
    kgrid()

    # Display the figure
    plt.show()

    spinach_capture(par_x_b_axis=par_x['b_axis'], spec_x=spec_x, par_w_b_axis=par_w['b_axis'], spec_w=spec_w)


def _xlim_tight(ax: Axes | None = None) -> None:
    """Fits the horizontal limits of one set of axes tightly to the data range."""

    # DIV: e524769b50143c88576e98

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # A zero x margin is what makes an autoscale tight
    ax.set_xmargin(0.0)


def _ylim_padded(ax: Axes | None = None) -> None:
    """Pads the vertical limits of one set of axes around the data range."""

    # DIV: 77fb53d6f11e66a4b2f730

    # Use the current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Pad the vertical limits by 7% of the data range on each side
    ax.set_ymargin(0.07)

    # The margin alone is inert unless the autoscale is re-armed non-tight
    ax.autoscale(enable=True, axis='y', tight=False)


if __name__ == '__main__':
    diamond_n2vm_epr_xw()
