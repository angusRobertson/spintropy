"""
Redfield superoperator for the scalar relaxation of the first
kind in a two-proton system with a noisy J-coupling. This si-
tuation occurs in aziridines, where the slow nitrogen inver-
sion jitters scalar couplings on a millisecond time scale.
Set to demonstrate the effect described in:

          http://dx.doi.org/10.1002/ange.201410271

Translated from scalar_relaxation_1.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    tim.claridge@chem.ox.ac.uk
    barbara.odell@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import matplotlib.pyplot as plt

from spintropy import add_citation, basis, create, kfigure, ktitle, relaxation, spinach_capture
from spintropy.matlab.spy import spy


@add_citation('Kuprov2015', 'Scalar relaxation effects in aziridines')
def scalar_relaxation_1():
    """Scalar relaxation of the first kind spy plot."""

    # System specification
    sys = {'magnet': 11.75, 'isotopes': ['1H', '1H']}
    inter = {'zeeman': {'scalar': [0.0, 2.0]}}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation superoperator
    inter['relaxation'] = ['SRFK']
    inter['rlx_keep'] = 'kite'
    inter['equilibrium'] = 'zero'
    inter['srfk_tau_c'] = [[1.0, 1e-3]]
    inter['srfk_mdepth'] = [[None, None], [None, None]]
    inter['srfk_mdepth'][0][1] = 15.0

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # The relaxation superoperator, under the name the comparison joins on
    # DIV: 834b8d717c11c1b971cb02
    R = relaxation(spin_system)

    # Show a spy plot of R
    kfigure()
    spy(R)
    ktitle('non-zeroes in the relaxation superop.')
    plt.show()

    spinach_capture(R=R)


if __name__ == '__main__':
    scalar_relaxation_1()
