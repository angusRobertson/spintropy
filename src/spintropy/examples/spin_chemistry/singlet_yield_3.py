"""
Figure 1 from the paper by Timmel, Till, Brocklehurst, McLauchlan
and Hore:
               http://dx.doi.org/10.1080/00268979809483134

Translated from singlet_yield_3.m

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
def singlet_yield_3():
    """Figure 1 from Timmel, Till, Brocklehurst, McLauchlan and Hore."""

    # Unit magnet (field sweep)
    sys = {'magnet': 1}

    # Spin system
    sys['isotopes'] = ['E', 'E', '1H']

    # Basis set
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Couplings
    inter = {'zeeman': {'scalar': [2.0023, 2.0023, 0]}}
    n = 3
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][2] = gauss2mhz(20) * 1e6
    inter['coupling']['scalar'][2][2] = 0

    # Sequence parameters
    parameters = {}
    parameters['fields'] = np.linspace(0, 3 * 20 / 1e4, 200)
    parameters['rates'] = 2 * np.pi * np.array([0.005, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 2.0]) * gauss2mhz(20) * 1e6
    parameters['electrons'] = [0, 1]
    parameters['spins'] = ['E']
    parameters['needs'] = ['zeeman_op']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    M = liquid(spin_system, rydmr_exp, parameters, 'labframe')

    # Plotting
    kfigure()
    plt.plot(np.linspace(0, 3, 200), M.T)
    kgrid()
    kylabel('singlet recombination yield')
    kxlabel(r'$\omega/a$')
    plt.axis([0, 3, 0.2, 1.0])
    plt.show()

    spinach_capture(M=M)


if __name__ == '__main__':
    singlet_yield_3()
