"""
Sample magnetisation during a finite-speed magnetic field sweep
for a spin-3/2 particle with a zero-field splitting.

Translated from quartet_magn.m

Calculation time: seconds

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import basis, create, fieldscan_magn, icm2hz, kfigure, kgrid, kxlabel, kylabel, spinach_capture, zfs2mat


def quartet_magn():
    """Magnetisation during a field sweep for a spin-3/2 particle with ZFS."""

    # This must be set to 1 Tesla
    sys = {}
    sys['magnet'] = 1.0

    # Particle
    sys['isotopes'] = ['E4']

    # Zeeman tensor
    inter = {}
    inter['zeeman'] = {'matrix': [np.array([[2, 0, 0], [0, 2, 0], [0, 0, 2]])]}

    # Zero-field splitting
    D = icm2hz(-0.5)
    E = 0.3 * D
    inter['coupling'] = {'matrix': [[zfs2mat(D, E, 0, 0, 0)]]}

    # Formalism and basis set
    bas = {}
    bas['approximation'] = 'none'
    bas['formalism'] = 'zeeman-hilb'

    # Temperature
    inter['temperature'] = 1.0

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters, sweep time in seconds
    parameters = {}
    parameters['fields'] = [0, 1]
    parameters['npoints'] = 1000
    parameters['sweep_time'] = 1e-9
    parameters['orientation'] = [0, 0, 0]
    parameters['nstates'] = 4

    # Run the field scan
    fields, z_magn = fieldscan_magn(spin_system, parameters)

    # Plot the results
    kfigure()
    plt.plot(fields, z_magn)
    kgrid()
    kxlabel('Magnetic field, Tesla')
    kylabel('Sample magnetisation')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.07)
    plt.show()

    spinach_capture(fields=fields, z_magn=z_magn)


if __name__ == '__main__':
    quartet_magn()
