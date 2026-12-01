"""
Figure 5 from the paper by Timmel, Till, Brocklehurst, McLauchlan
and Hore:
             http://dx.doi.org/10.1080/00268979809483134

Translated from singlet_yield_5.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    h.j.hogben@chem.ox.ac.uk
    peter.hore@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    gauss2mhz,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    liquid,
    rydmr_exp,
    spinach_capture,
)


@add_citation('Timmel1998', 'Radical pair magnetic field effects')
def singlet_yield_5():
    """Figure 5 from Timmel, Till, Brocklehurst, McLauchlan and Hore."""

    # Unit magnet (field sweep)
    sys = {'magnet': 1}

    # System specification
    sys['isotopes'] = ['E', 'E', '1H', '1H']
    inter = {'zeeman': {'scalar': [2.0023, 2.0023, 0, 0]}}
    n = 4
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][2] = gauss2mhz(20) * 1e6
    inter['coupling']['scalar'][1][3] = gauss2mhz(20) * 1e6
    inter['coupling']['scalar'][3][3] = 0

    # Basis set
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Magnetic field and kinetics
    parameters = {}
    parameters['fields'] = np.linspace(0, 0.5 * 20 / 1e4, 200)
    parameters['rates'] = 2 * np.pi * np.array([1e-4, 1e-3, 0.01, 0.02, 0.05, 0.1, 0.2]) * gauss2mhz(20) * 1e6
    parameters['electrons'] = [0, 1]
    parameters['spins'] = ['E']
    parameters['needs'] = ['zeeman_op']

    # Spinach run
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    M = liquid(spin_system, rydmr_exp, parameters, 'labframe')

    # Plotting
    kfigure()
    plt.plot(np.linspace(0, 0.5, 200), M.T)
    kgrid()
    kylabel('singlet recombination yield')
    kxlabel(r'$\omega/a$')
    plt.axis([0, 0.5, 0.46, 0.58])
    plt.show()

    spinach_capture(M=M)


if __name__ == '__main__':
    singlet_yield_5()
