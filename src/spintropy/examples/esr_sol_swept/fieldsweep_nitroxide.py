"""
Field swept EPR spectrum of nitroxide, computed by finding
resonance fields and transition moments.

Translated from fieldsweep_nitroxide.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import basis, create, fieldsweep, kfigure, kgrid, kxlabel, kylabel, spinach_capture, state


def fieldsweep_nitroxide():
    """Field swept EPR spectrum of nitroxide."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['E', '14N']

    # Magnet field (must be 1)
    sys['magnet'] = 1

    # Interactions
    inter = {}
    inter['zeeman'] = {'matrix': [None, None]}
    inter['zeeman']['matrix'][0] = np.array(
        [[2.01045, 0.00000, 0.00000], [0.00000, 2.00641, 0.00000], [0.00000, 0.00000, 2.00211]]
    )
    inter['coupling'] = {'matrix': [[None, None], [None, None]]}
    inter['coupling']['matrix'][0][1] = (
        np.array([[1.2356, 0.0000, 0.6322], [0.0000, 1.1266, 0.0000], [0.6322, 0.0000, 8.2230]]) * 1e7
    )

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['grid'] = 'rep_2ang_100pts_sph'
    parameters['mw_freq'] = 9e9
    parameters['fwhm'] = 1e-5
    parameters['int_tol'] = 10.0
    parameters['tm_tol'] = 0.1
    parameters['window'] = [0.316, 0.326]
    parameters['npoints'] = 1024
    parameters['rspt_order'] = np.inf

    # Run the simulation in the high-T approximation
    parameters['rho0'] = -state(spin_system, 'Lz', 'E')
    spec = fieldsweep(spin_system, parameters)

    # Plotting
    kfigure()
    plt.plot(parameters['b_axis'], np.real(spec))
    kxlabel('magnetic field, tesla')
    kgrid()
    kylabel('intensity, a.u.')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.07)
    plt.show()

    spinach_capture(b_axis=parameters['b_axis'], spec=spec)


if __name__ == '__main__':
    fieldsweep_nitroxide()
