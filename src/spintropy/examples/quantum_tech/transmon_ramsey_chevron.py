"""
Ramsey chevron of a three-level transmon in the Duffing ap-
proximation. A nominal pi/2 pulse prepares a coherence, and
detuning during free evolution produces Ramsey fringes.

Translated from transmon_ramsey_chevron.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

import matplotlib.pyplot as plt

from spintropy import (
    assume,
    basis,
    create,
    hamiltonian,
    hdot,
    kcolourbar,
    kfigure,
    ktitle,
    kxlabel,
    kxtickfix,
    kylabel,
    kytickfix,
    operator,
    spinach_capture,
    state,
)


def transmon_ramsey_chevron():
    """Ramsey chevron of a three-level transmon in the Duffing approximation."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['T3']

    # Transmon in the rotating frame
    inter = {'modes': {'frqs': [0], 'anharms': [-260e6]}}

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Anharmonicity part from the declared interactions
    spin_system = assume(spin_system, 'cavity')
    # DIV: 756d6eebdf952f472a0243
    H0, _ = hamiltonian(spin_system, 'comm')

    # Transmon operators
    Cr = operator(spin_system, 'C', 0)
    An = operator(spin_system, 'A', 0)
    N = operator(spin_system, 'N', 0)

    # Free-evolution parameters
    detunings = np.linspace(-20e6, 20e6, 256)
    time_axis = np.linspace(0, 1.0e-6, 256)

    # Nominal pi/2 pulse propagator
    X = (Cr + An) / 2
    U90 = expm(-1j * (np.pi / 2) * X.toarray())

    # Initial density matrix
    rho = state(spin_system, 'BL1', 0)
    rho = U90 @ rho @ U90.conj().T

    # Detection state
    L2 = state(spin_system, 'BL2', 0)

    # Loop over offsets
    answer = np.zeros((detunings.size, time_axis.size))
    for n in range(detunings.size):
        # Build the evolution Hamiltonian
        H = H0 + 2 * np.pi * detunings[n] * N
        H = (H + H.conj().T) / 2

        # Propagate the Ramsey interferometer
        for k in range(time_axis.size):
            # Evolution propagator (small)
            U = expm(-1j * H.toarray() * time_axis[k])

            # Time evolution
            rho_t = U @ rho @ U.conj().T

            # Final pulse
            rho_t = U90 @ rho_t @ U90.conj().T

            # Detection
            answer[n, k] = np.real(hdot(L2, rho_t))

    # Plot the Ramsey chevron
    kfigure()
    # DIV: 10ef01fd9ad828c44fa90b
    plt.imshow(
        answer,
        aspect='auto',
        origin='upper',
        extent=[time_axis[0], time_axis[-1], detunings[-1], detunings[0]],
    )
    kxtickfix()
    kytickfix()
    kxlabel('time, s')
    kylabel('detuning, Hz')
    kcolourbar()
    ktitle('transmon Ramsey chevron')

    plt.show()

    spinach_capture(detunings=detunings, time_axis=time_axis, answer=answer)


if __name__ == '__main__':
    transmon_ramsey_chevron()
