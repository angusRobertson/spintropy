"""
Energy levels magnetic field scan for a spin-3/2 particle
with a zero-field splitting.

Translated from quartet_levels.m

Calculation time: seconds

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from spintropy import basis, create, fieldscan_enlev, icm2hz, spinach_capture, zfs2mat


def quartet_levels():
    """Energy level field scan for a spin-3/2 particle with ZFS."""

    # This must be set to 1 Tesla
    sys = {}
    sys['magnet'] = 1.0

    # Particle
    sys['isotopes'] = ['E4']

    # Zeeman tensor
    inter = {}
    inter['zeeman'] = {'matrix': [[[2, 0, 0], [0, 2, 0], [0, 0, 2]]]}

    # Zero-field splitting
    D = icm2hz(-0.5)
    E = 0.3 * D
    inter['coupling'] = {'matrix': [[zfs2mat(D, E, 0, 0, 0)]]}

    # Formalism and basis set
    bas = {}
    bas['approximation'] = 'none'
    bas['formalism'] = 'zeeman-hilb'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {}
    parameters['fields'] = [0, 1]
    parameters['npoints'] = 100
    parameters['orientation'] = [0, 0, 0]
    parameters['nstates'] = 4

    # Run the field scan
    # DIV: aaf7440d58d7c9d8bbb046
    level_energies, _ = fieldscan_enlev(spin_system, parameters)

    spinach_capture(level_energies=level_energies)


if __name__ == '__main__':
    quartet_levels()
