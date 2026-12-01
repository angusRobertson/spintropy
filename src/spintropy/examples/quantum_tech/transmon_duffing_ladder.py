"""
Duffing-model energy ladder of a weakly anharmonic transmon,
showing how the transition frequencies separate as anharmo-
nicity increases. Inspired by the transmon model of Koch et
al., Phys. Rev. A 76, 042319 (2007).

Translated from transmon_duffing_ladder.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    spinach_capture,
)


@add_citation('Koch2007', 'Transmon qubit model')
def transmon_duffing_ladder():
    """Duffing-model energy ladder of a weakly anharmonic transmon."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['T5']

    # Transmon mode frequency
    # DIV: cc9640c55146bd992b96bd
    inter = {'modes': {'frqs': [5.0e9]}}

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Harmonic part from the declared frequency
    # KEEP: 80629e3d24d96018facf18
    spin_system = assume(spin_system, 'labframe')
    # DIV: 509d44cfa850c368036a3b
    H0, _ = hamiltonian(spin_system)

    # Anharmonicity operator
    K = operator(spin_system, 'CCAA', 0)

    # Anharmonicity sweep range
    anharm = 2 * np.pi * np.linspace(-400e6, -50e6, 80)

    # Preallocate transition frequency array
    trans_frq = np.zeros((anharm.size, 4))

    # Sweep the Duffing anharmonicity
    for n in range(anharm.size):
        # Build the Duffing Hamiltonian
        H = H0 + (anharm[n] / 2) * K

        # Extract adjacent transition frequencies
        energies = np.sort(np.real(np.linalg.eigvals(H.toarray())))
        trans_frq[n, :] = np.diff(energies) / (2 * np.pi)

    # Plot the transition ladder
    # DIV: 395b2c528f24188343c9f7
    kfigure()
    plt.plot(-anharm / (2 * np.pi * 1e6), trans_frq / 1e9, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel(r'$-\alpha/2\pi$, MHz')
    kylabel('transition frequency, GHz')
    ktitle('Duffing transmon ladder')
    klegend(['0-1', '1-2', '2-3', '3-4'], loc='best')

    plt.show()

    spinach_capture(anharm=anharm, trans_frq=trans_frq)


if __name__ == '__main__':
    transmon_duffing_ladder()
