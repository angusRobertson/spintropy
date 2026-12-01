"""
DRAG correction of a resonant Gaussian pulse on a three-level
Duffing transmon in the laboratory frame. The derivative of the
envelope, scaled by the DRAG detuning parameter, is fed into the
quadrature channel of the IQ mixer; this suppresses the leakage
into the second excited state and improves the fidelity of the
90 degree rotation on the qubit subspace. A further improvement
comes from numerical optimisation of the mixer parameters. The
rows of pulse_params are the plain Gaussian, the analytically
corrected DRAG, and the numerically optimised DRAG pulse; the
columns are the envelope amplitude, the DRAG detuning, the lo-
cal oscillator frequency, the mixer phase, and the DRAG quad-
rature switch. The propagator is taken into the frame of the
drift Hamiltonian before it is compared with the target gate,
which is specified in that frame; without this the comparison
would only be meaningful when every transmon level phase hap-
pens to close on a multiple of two pi over the pulse duration.
Model and parameters from the DRAG example of the paraqeet
package.

Translated from transmon_drag.m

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
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    scale_figure,
    spinach_capture,
)


def transmon_drag():
    """DRAG correction of a resonant Gaussian pulse on a three-level Duffing transmon."""

    # Magnet field
    sys = {'magnet': 0}

    # Particle specification
    sys['isotopes'] = ['T3']

    # Transmon frequency and anharmonicity
    # DIV: 8857962f6678a6637bd040
    frq_01 = 4.8e9
    anharm = -200e6
    inter = {'modes': {}}
    inter['modes']['frqs'] = [frq_01]
    inter['modes']['anharms'] = [anharm]

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Laboratory frame drift Hamiltonian
    # DIV: f6b5ee4a9aa49a1a3c721f
    H0, _ = hamiltonian(assume(spin_system, 'labframe'))

    # Transmon quadrature drive operator
    Cr = operator(spin_system, 'C', 0)
    An = operator(spin_system, 'A', 0)
    Dx = (Cr + An).toarray()
    H0 = H0.toarray()

    # Pulse duration and Gaussian envelope width
    t_dur = 20e-9
    sigma = t_dur / 8

    # Analytical DRAG detuning parameter for a Duffing transmon
    drag_det = 2 * (2 * np.pi) * anharm

    # Rows: plain Gaussian, analytical DRAG, optimised DRAG
    # fmt: off
    pulse_params = np.array(
        [[3.000000000000000e8,  drag_det,             2 * np.pi * frq_01,    0,                     0],
         [3.000000000000000e8,  drag_det,             2 * np.pi * frq_01,    0,                     1],
         [2.455066180403117e8, -2.492899680375753e9,  3.015929426382811e10, -1.886372179487061e-4,  1]]
    )

    # Target gate is a 90 degree rotation on the qubit subspace
    target = np.array([[np.cos(np.pi / 4),       -1j * np.sin(np.pi / 4), 0],
                       [-1j * np.sin(np.pi / 4),  np.cos(np.pi / 4),      0],
                       [0,                        0,                      1]])
    # fmt: on

    # Internal time stepping of the source calculation
    nsub = 2000
    dts = 1e-11

    # Preallocate fidelities and population trajectories
    fids = np.zeros(3)
    pops = np.zeros((3, nsub + 1, 3))

    # Loop over the three pulses
    for m in range(3):
        # Extract mixer parameters
        amp = pulse_params[m, 0]
        delta = pulse_params[m, 1]
        w_lo = pulse_params[m, 2]
        phi = pulse_params[m, 3]
        drag = pulse_params[m, 4]

        # Propagate on the internal midpoint grid
        U = np.eye(3)
        psi = np.array([1.0, 0.0, 0.0])
        pops[:, 0, m] = np.abs(psi) ** 2
        # DIV: 4ba2b93ebc45ce0cfc5d78
        for k in range(nsub):
            # Gaussian envelope and its derivative at the midpoint
            tmid = (k + 0.5) * dts
            env = amp * np.exp(-((tmid - t_dur / 2) ** 2) / (2 * sigma**2))
            denv = -env * (tmid - t_dur / 2) / sigma**2

            # IQ mixer signal with the DRAG quadrature
            sig = env * np.cos(w_lo * tmid - phi) - drag * (denv / delta) * np.sin(w_lo * tmid - phi)

            # Propagate through the slice
            # DIV: 8f43c4cbbf9a8ab3a4c479
            U = expm(-1j * (H0 + sig * Dx) * dts) @ U
            pops[:, k + 1, m] = np.abs(U[:, 0]) ** 2

        # Move the propagator into the frame of the drift Hamiltonian
        U = expm(1j * H0 * t_dur) @ U

        # Process fidelity of the gate over all three levels
        fids[m] = np.abs(np.mean(np.diag(target.conj().T @ U))) ** 2

    # Validate the fidelities against the source calculation
    # KEEP: 6300f4ceec38d19187b5c7
    if np.max(np.abs(fids - np.array([0.969588, 0.973797, 0.994239]))) > 1e-3:
        raise RuntimeError('pulse fidelities deviate from the reference values.')

    # Validate the leakage suppression by the DRAG quadrature
    if not (pops[2, -1, 1] < pops[2, -1, 0] / 2):
        raise RuntimeError('DRAG quadrature did not suppress the leakage.')

    # Plot ground state pulse response with and without DRAG
    # DIV: e08e0b6ab7f5daf094ffd0
    time_axis = 1e9 * dts * np.arange(nsub + 1)
    kfigure()
    scale_figure(np.array([2.0, 0.75]))
    plt.subplot(1, 2, 1)
    plt.plot(time_axis, pops[:, :, 0].T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('time, ns')
    kylabel('level populations')
    ktitle('plain Gaussian pulse')
    klegend([r'$|0\rangle$', r'$|1\rangle$', r'$|2\rangle$'], loc='best')
    plt.subplot(1, 2, 2)
    plt.plot(time_axis, pops[:, :, 1].T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('time, ns')
    kylabel('level populations')
    ktitle('analytical DRAG pulse')
    klegend([r'$|0\rangle$', r'$|1\rangle$', r'$|2\rangle$'], loc='best')

    plt.show()

    spinach_capture(pulse_params=pulse_params, fids=fids, pops=pops, time_axis=time_axis)


if __name__ == '__main__':
    transmon_drag()
