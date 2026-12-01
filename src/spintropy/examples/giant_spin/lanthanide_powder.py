"""
Powder spectrum of Gd(III) with ZFS up to 4th spherical rank
using the giant spin Hamiltonian formalism in a sweepable 400
MHz NMR magnet and microwaves at 263.2 GHz. Odd ranks are zero
because a zero-field Hamiltonian must be even under time rever-
sal. The 4th rank terms are converted from the Stevens parame-
ters b40=4e-4 cm^-1 and b44=-2e-4 cm^-1 reported for Gd(III)
in tetragonal BaTiO3 by Rimai and deMars:

               https://doi.org/10.1103/PhysRev.127.702

Translated from lanthanide_powder.m

Calculation time: seconds.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import add_citation, basis, create, fieldsweep, kfigure, kgrid, kxlabel, kylabel, spinach_capture, state


@add_citation('Rimai1962', 'Gd(III) zero-field splitting in titanates')
def lanthanide_powder():
    """Powder spectrum of Gd(III) with ZFS using giant spin formalism."""

    # Spin system properties
    sys = {}
    sys['isotopes'] = ['E8']
    inter = {}
    inter['zeeman'] = {'scalar': [1.9918]}
    inter['giant'] = {}
    # fmt: off
    inter['giant']['coeff'] = [[[0, 0, 0], [0, 0, -4.65e8, 0, 0], [0, 0, 0, 0, 0, 0, 0],
                                [-2.00e5, 0, 0, 0, 3.34e6, 0, 0, 0, -2.00e5]]]
    # fmt: on
    inter['giant']['euler'] = [[[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]]

    # Field sweep
    sys['magnet'] = 1

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {}
    parameters['spins'] = ['E8']
    parameters['grid'] = 'rep_2ang_100pts_sph'
    parameters['mw_freq'] = 263.2e9
    parameters['fwhm'] = 2e-4
    parameters['int_tol'] = 10.0
    parameters['tm_tol'] = 0.1
    parameters['window'] = [9.32, 9.56]
    parameters['npoints'] = 4096
    parameters['rspt_order'] = np.inf

    # Run the simulation in the high-T approximation
    parameters['rho0'] = -state(spin_system, 'Lz', 'E8')
    spec = fieldsweep(spin_system, parameters)

    # Plotting
    kfigure()
    plt.plot(parameters['b_axis'], np.real(spec))
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.07)
    kgrid()
    plt.show()

    spinach_capture(b_axis=parameters['b_axis'], spec=spec)


if __name__ == '__main__':
    lanthanide_powder()
