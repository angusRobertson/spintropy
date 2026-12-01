"""
Cross-resonance gate mechanism between two fixed-frequency
transmons in the laboratory frame. The control transmon is
driven at the frequency of the target transmon; through the
static quadrature coupling, the target then rotates about an
axis in its equatorial plane by an angle conditioned on the
state of the control. The difference between the two conditional
rotations is the ZX interaction behind the native two-qubit gate
of fixed-frequency superconducting processors; at these parameters
the unconditional part is the larger of the two, and an echo
sequence would be needed to remove it. A weak direct tone on the
target sets the gate phases. The simulation runs in the laboratory
frame, but the recorded kets are rotated into the frame of the
drive before the Bloch components are evaluated; laboratory frame
transverse components would alias at any reasonable recording
interval. Both tones run at the local oscillator frequency of
6.0002 GHz, which is 200 kHz above the declared bare frequency of
the target transmon; that offset is the calibrated cross-resonance
drive setting of the reference implementation, where it is held
fixed rather than derived or optimised. Model and parameters from
the cross-resonance example of the paraqeet package.

Translated from cross_resonance.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.special import erf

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


def cross_resonance():
    """Cross-resonance gate mechanism between two fixed-frequency transmons in the laboratory frame."""

    # Magnet field
    sys = {'magnet': 0}

    # Two transmons with three levels each
    sys['isotopes'] = ['T3', 'T3']

    # Transmon frequencies and anharmonicities
    inter = {'modes': {}}
    inter['modes']['frqs'] = [5.5e9, 6.0e9]
    inter['modes']['anharms'] = [-240e6, -200e6]

    # Quadrature coupling between the transmons
    # DIV: ddf62962643bde7e90f1f0
    inter['modes']['exchange'] = [[None, None], [None, None]]
    inter['modes']['exchange'][0][1] = 25e6

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Laboratory frame drift Hamiltonian
    H0, _ = hamiltonian(assume(spin_system, 'labframe'))
    H0 = H0.toarray()

    # Quadrature drive operators of the two transmons
    D1 = (operator(spin_system, 'C', 0) + operator(spin_system, 'A', 0)).toarray()
    D2 = (operator(spin_system, 'C', 1) + operator(spin_system, 'A', 1)).toarray()

    # Drive tone parameters, both at the calibrated local oscillator frequency
    w_lo = 2 * np.pi * 6.0002e9
    amp_one = 5.969026041820607e8
    phi_one = 0
    amp_two = 2.883982055995430e7
    phi_two = -0.39720756

    # Flat-top Gaussian envelope parameters
    t_up = 30e-9
    t_down = 120e-9
    t_ramp = 15e-9

    # Pauli observables of the target transmon qubit subspace
    # fmt: off
    Sx = np.kron(np.eye(3), np.array([[0,   1,  0],
                                      [1,   0,  0],
                                      [0,   0,  0]]))
    Sy = np.kron(np.eye(3), np.array([[0, -1j,  0],
                                      [1j,  0,  0],
                                      [0,   0,  0]]))
    Sz = np.kron(np.eye(3), np.array([[1,   0,  0],
                                      [0,  -1,  0],
                                      [0,   0,  0]]))
    # fmt: on

    # Control transmon in the ground and first excited state
    # KEEP: f96e193331ad4656023143
    unit_mat = np.eye(9)
    psi_zero = unit_mat[:, 0]
    psi_one = unit_mat[:, 3]

    # Excitation number of the target transmon in the product basis
    # DIV: 749d99529506395878e165
    n_targ = np.kron(np.ones(3), np.arange(3.0))

    # Internal time stepping of the source calculation
    nsub = 15000
    dts = 1e-11
    nrec = 75

    # Preallocate conditional Bloch trajectories
    # DIV: 026a933606cfbcc1439f76
    bloch = np.zeros((3, nsub // nrec + 1, 2))
    bloch[:, 0, 0] = [0, 0, 1]
    bloch[:, 0, 1] = [0, 0, 1]

    # Propagate on the internal midpoint grid
    for k in range(1, nsub + 1):
        # Flat-top Gaussian envelope at the midpoint
        tmid = (k - 0.5) * dts
        env = (1 + erf((tmid - t_up) / t_ramp)) * (1 + erf((t_down - tmid) / t_ramp)) / 4

        # IQ mixer signals of the two tones
        sig_one = amp_one * env * np.cos(w_lo * tmid - phi_one)
        sig_two = amp_two * env * np.cos(w_lo * tmid - phi_two)

        # Propagate through the slice
        U = expm(-1j * (H0 + sig_one * D1 + sig_two * D2) * dts)
        psi_zero = U @ psi_zero
        psi_one = U @ psi_one

        # Record the conditional Bloch vectors of the target in the drive frame
        if k % nrec == 0:
            phases = np.exp(1j * w_lo * k * dts * n_targ)
            rot_zero = phases * psi_zero
            rot_one = phases * psi_one
            bloch[:, k // nrec, 0] = np.real(
                [
                    rot_zero.conj() @ Sx @ rot_zero,
                    rot_zero.conj() @ Sy @ rot_zero,
                    rot_zero.conj() @ Sz @ rot_zero,
                ]
            )
            bloch[:, k // nrec, 1] = np.real(
                [
                    rot_one.conj() @ Sx @ rot_one,
                    rot_one.conj() @ Sy @ rot_one,
                    rot_one.conj() @ Sz @ rot_one,
                ]
            )

    # Validate the norm conservation
    if (abs(np.linalg.norm(psi_zero) - 1) > 1e-6) or (abs(np.linalg.norm(psi_one) - 1) > 1e-6):
        raise RuntimeError('propagation did not conserve the norm.')

    # Validate the signed sense of the rotation with the control in the ground state
    if not ((bloch[1, -1, 0] > 0.5) and (bloch[2, -1, 0] > 0.2)):
        raise RuntimeError('target rotation under the ground state control has the wrong sense.')

    # Validate the signed sense of the rotation with the control excited
    if not ((bloch[1, -1, 1] > 0) and (bloch[2, -1, 1] < -0.5)):
        raise RuntimeError('target rotation under the excited control has the wrong sense.')

    # Plot the conditional Bloch trajectories of the target
    time_axis = 1e9 * dts * nrec * np.arange(nsub // nrec + 1)
    kfigure()
    scale_figure(np.array([2.0, 0.75]))
    plt.subplot(1, 2, 1)
    plt.plot(time_axis, bloch[:, :, 0].T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('time, ns')
    kylabel('target Bloch vector, drive frame')
    ktitle(r'control transmon in $|0\rangle$')
    klegend([r'$\sigma_x$', r'$\sigma_y$', r'$\sigma_z$'], loc='best')
    plt.subplot(1, 2, 2)
    plt.plot(time_axis, bloch[:, :, 1].T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel('time, ns')
    kylabel('target Bloch vector, drive frame')
    ktitle(r'control transmon in $|1\rangle$')
    klegend([r'$\sigma_x$', r'$\sigma_y$', r'$\sigma_z$'], loc='best')

    plt.show()

    spinach_capture(time_axis=time_axis, bloch=bloch)


if __name__ == '__main__':
    cross_resonance()
