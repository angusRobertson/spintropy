"""
Powder averaged W-band field-swept ESR spectrum of Gd(III)
DOTA complex. Exact diagonalisation is used and a tempera-
ture dependence plot is produced.

Translated from temperature_gd_dota.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    fieldsweep,
    kfigure,
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    num2str,
    scale_figure,
    spinach_capture,
)


def temperature_gd_dota():
    """Temperature-dependent W-band field-swept ESR of Gd(III) DOTA complex."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['E8']

    # Magnet field (must be 1)
    sys['magnet'] = 1

    # Properties
    inter = {}
    inter['zeeman'] = {'scalar': [1.9918]}
    inter['coupling'] = {'eigs': [[None]], 'euler': [[None]]}
    inter['coupling']['eigs'][0][0] = [0.57e9 / 3, 0.57e9 / 3, -2 * 0.57e9 / 3]
    inter['coupling']['euler'][0][0] = [0, 0, 0]

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Get figure going
    kfigure()
    scale_figure([2.0, 1.5])

    # Temperatures, Kelvin
    T = [100, 10, 1, 0.1]

    # Loop over temperatures
    for n in range(4):
        # Set the temperature
        inter['temperature'] = T[n]

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Experiment parameters
        parameters = {}
        parameters['spins'] = ['E8']
        parameters['grid'] = 'rep_2ang_100pts_sph'
        parameters['mw_freq'] = 90e9
        parameters['fwhm'] = 2e-4
        parameters['int_tol'] = 1.0
        parameters['tm_tol'] = 0.1
        parameters['window'] = [3.05, 3.4]
        parameters['npoints'] = 4096
        parameters['rspt_order'] = np.inf

        # Run the simulation
        spec = fieldsweep(spin_system, parameters)

        # Plotting
        plt.subplot(2, 2, n + 1)
        plt.plot(parameters['b_axis'], np.real(spec))
        kxlabel('magnetic field, tesla')
        kylabel('intensity, a.u.')
        ktitle(num2str(T[n]) + ' K')
        plt.gca().set_xmargin(0.0)
        plt.gca().set_ymargin(0.07)
        kgrid()

    plt.show()

    spinach_capture(b_axis=parameters['b_axis'], spec=spec)


if __name__ == '__main__':
    temperature_gd_dota()
