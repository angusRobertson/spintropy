"""
Figure 3 from the paper by Till, Timmel, Brocklehurst and Hore:

       http://dx.doi.org/10.1016/S0009-2614(98)01158-0

Note: the original paper only uses electron Zeeman operators for
      the field sweep, and therefore misses the effects associa-
      ted with the rise in the nuclear Zeeman interaction on the
      high field side of the resulting plot.

Translated from singlet_yield_4.m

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


@add_citation('Till1998', 'Radical recombination in small magnetic fields')
def singlet_yield_4():
    """Figure 3 from Till, Timmel, Brocklehurst and Hore."""

    # Unit magnet (field sweep)
    sys = {'magnet': 1}

    # Spin system
    sys['isotopes'] = ['E', 'E', '1H', '1H']

    # Basis set
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Couplings
    inter = {'zeeman': {'scalar': [2.0023, 2.0044, 0, 0]}}
    n = 4
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][2] = gauss2mhz(35) * 1e6
    inter['coupling']['scalar'][0][3] = gauss2mhz(30) * 1e6
    inter['coupling']['scalar'][3][3] = 0

    # Sequence parameters
    parameters = {}
    parameters['fields'] = 1e-3 * np.power(10, np.linspace(-5, 3, 2000))
    parameters['rates'] = np.array([0.1, 1.0, 10.0, 100.0, 1000.0]) * 1e6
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
    plt.plot(np.linspace(-5, 3, 2000), M.T)
    kgrid()
    kylabel('singlet recombination yield')
    kxlabel('log(magnetic induction / mT)')
    plt.show()

    spinach_capture(M=M)


if __name__ == '__main__':
    singlet_yield_4()
