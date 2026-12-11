"""
Powder averaged X-band field-swept ESR spectrum of photo-
generated pentacene triplet state.

Translated from fieldsweep_triplet.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from functools import partial

import numpy as np
import matplotlib.pyplot as plt

from spintropy import basis, create, fieldsweep, kfigure, kgrid, kxlabel, kylabel, spin, spinach_capture, zfs2mat
from spintropy.examples.zftrip_rho0 import zftrip_rho0


def fieldsweep_triplet():
    """Powder averaged X-band field-swept ESR spectrum of pentacene triplet."""

    # Magnet field (must be 1)
    sys = {}
    sys['magnet'] = 1

    # Triplet electron
    sys['isotopes'] = ['E3']

    # Zeeman tensor, assumed isotropic
    inter = {}
    inter['zeeman'] = {'matrix': [np.diag([2.0, 2.0, 2.0])]}

    # ZFS, photo-excited pentacene triplet (Hz)
    D = 1360.1 * 1e6
    E = -47.2 * 1e6
    inter['coupling'] = {'matrix': [[zfs2mat(D, E, 0, 0, 0)]]}

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters: microwave frequency in Hz,
    # line width and field window in Tesla
    parameters = {}
    parameters['spins'] = ['E3']
    parameters['grid'] = 'rep_2ang_100pts_sph'
    parameters['mw_freq'] = 9e9
    parameters['fwhm'] = 5e-4
    parameters['int_tol'] = 0.1
    parameters['tm_tol'] = 0.1
    parameters['window'] = [0.25, 0.40]
    parameters['npoints'] = 512
    parameters['rspt_order'] = np.inf

    # Zeeman tensor into Hz/Tesla
    _, gamma_e, _ = spin('E')
    Z = -gamma_e * inter['zeeman']['matrix'][0] / (2 * np.pi * 2.00231930436256)

    # Orientation- and field-dependent initial condition
    parameters['rho0'] = partial(zftrip_rho0, spin_system, inter['coupling']['matrix'][0][0], [0.56, 0.31, 0.13], Z)

    # Run the simulation
    spec = fieldsweep(spin_system, parameters)

    # Plotting
    kfigure()
    plt.plot(parameters['b_axis'], np.real(spec))
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    kgrid()
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.07)
    plt.show()

    spinach_capture(b_axis=parameters['b_axis'], spec=spec)


if __name__ == '__main__':
    fieldsweep_triplet()
