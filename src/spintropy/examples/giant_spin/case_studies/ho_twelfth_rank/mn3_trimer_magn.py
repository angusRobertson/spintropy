"""
Pulsed-field magnetisation of the (CH6N3)2MnCl4 molecular crystal, a
linear trimer of three S=5/2 manganese ions with isotropic exchange
between neighbours and an axial plus rhombic zero-field splitting on
every ion, at 0.6 K under a 50 T/ms sweep to 10 T with spin-phonon
relaxation in the generalised Lindblad form of Saito and Miyashita.
As in the paper, the dynamics runs in the 16-state and 26-state
effective bases of mn3_trimer_basis.py, with the Hamiltonian, the
Zeeman operator, and the observable projected onto each basis;
the thermal equilibrium magnetisation of the full 216-state space
is plotted for comparison. Reproduces Fig 6 of

                https://arxiv.org/abs/2609.16352

with the colours and axis limits of that paper.

Translated from mn3_trimer_magn.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    equilibrium,
    hamiltonian,
    hdot,
    icm2hz,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    marange,
    operator,
    orientation,
    pulsed_field,
    spinach_capture,
    zfs2mat,
)
from spintropy.examples.giant_spin.case_studies.ho_twelfth_rank.mn3_trimer_basis import mn3_trimer_basis


@add_citation('Liu2026', 'Quantum master equation magnetization simulation')
def mn3_trimer_magn():
    """Pulsed-field magnetisation of the (CH6N3)2MnCl4 trimer in its effective bases."""

    # Magnet must be 1 Tesla, the field is set by the sweep
    sys = {}
    sys['magnet'] = 1.0

    # Three S=5/2 spins with g=2,
    # phonon bath at 0.6 K
    sys['isotopes'] = ['E6', 'E6', 'E6']
    inter = {}
    inter['zeeman'] = {'scalar': [2.0, 2.0, 2.0]}
    inter['temperature'] = 0.6

    # Isotropic exchange, J=-2.42 cm^-1
    # in the H=-2*J*S1*S2 convention of the paper
    inter['coupling'] = {'matrix': [[None] * 3 for _ in range(3)]}
    inter['coupling']['matrix'][0][1] = -2 * icm2hz(-2.42) * np.eye(3)
    inter['coupling']['matrix'][1][2] = -2 * icm2hz(-2.42) * np.eye(3)

    # Zero-field splitting, D=0.167 cm^-1
    # and E=0.040 cm^-1 on every ion
    for n in range(3):
        inter['coupling']['matrix'][n][n] = zfs2mat(icm2hz(0.167), icm2hz(0.040), 0, 0, 0)

    # Formalism and basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Total S_z operator
    Sz = operator(spin_system, 'Lz', 'E6')
    Sz = Sz.toarray() if sps.issparse(Sz) else np.asarray(Sz)

    # Super-Ohmic bath, lambda^2*I0 of the paper
    # (lambda=10 cm^-1, I0=1e-14 ps/rad) in rad/s units
    parameters = {}
    parameters['phonon_alpha'] = 2
    parameters['phonon_i0'] = 1e2 * 1e-14 * 1e12 * (1e-12) ** 2 * 0.1883651568463003**2

    # Observable: total magnetic
    # moment along Z in Bohr magnetons
    coil = -2.0 * Sz

    # Sweep: 50 T/ms to 10 T in 20 ns
    # stairs, output every 100 stairs
    parameters['field_prof'] = lambda t: 5e4 * t
    parameters['timestep'] = 2e-8
    parameters['nsteps'] = int(1e4)
    parameters['nout'] = 100

    # Full Hamiltonian at 1 Tesla in the frame of the
    # zero-field splitting tensors, Zeeman operator per Tesla
    spin_system = assume(spin_system, 'labframe')
    I, Q = hamiltonian(spin_system, compute_aniso=True)
    H_full = I + orientation(Q, [0, 0, 0])
    Z, _ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'))

    # Loop over the 16-state and 26-state
    # effective bases of the paper
    nstates = [16, 26]
    answers = [None] * 2
    for n in range(2):
        # Basis states and their total S_z projections
        P, msz = mn3_trimer_basis(spin_system, nstates[n])

        # Hamiltonian, Zeeman operator, and
        # observable projected onto the basis
        H = P.conj().T @ H_full @ P
        H = (H + H.conj().T) / 2
        H = H.toarray() if sps.issparse(H) else np.asarray(H)
        Z_proj = P.conj().T @ Z @ P
        parameters['hzeeman'] = Z_proj.toarray() if sps.issparse(Z_proj) else np.asarray(Z_proj)
        parameters['hzeeman'] = (parameters['hzeeman'] + parameters['hzeeman'].conj().T) / 2
        parameters['coil'] = P.conj().T @ coil @ P
        parameters['coil'] = (parameters['coil'] + parameters['coil'].conj().T) / 2

        # Spin-phonon coupling operator: unit elements
        # between basis states with adjacent total S_z
        parameters['phonon_x'] = (np.abs(msz[:, np.newaxis] - msz[np.newaxis, :]) == 1).astype(float)

        # Run the simulation
        answers[n] = pulsed_field(spin_system, parameters, H, None, None)

    # Thermal equilibrium magnetisation of
    # the full space at the same fields
    H0 = H_full - Z
    m_eq = np.zeros(answers[0]['field'].shape)
    for k in range(m_eq.size):
        H = H0 + answers[0]['field'][k] * Z
        H = H.toarray() if sps.issparse(H) else np.asarray(H)
        rho = equilibrium(spin_system, (H + H.conj().T) / 2)
        m_eq[k] = np.real(hdot(coil, rho))

    # Equilibrium in blue, the 16-state sweep in
    # red, and the 26-state sweep in green
    kfigure()
    plt.plot(answers[0]['field'], m_eq, 'b-', linewidth=1.5)
    plt.plot(answers[0]['field'], answers[0]['obs'], 'r-', linewidth=1.5)
    plt.plot(answers[1]['field'], answers[1]['obs'], '-', color=[0, 0.6, 0], linewidth=1.5)
    kgrid()
    plt.xlim([0, 10])
    plt.xticks(marange(0, 2.5, 10))
    plt.ylim([0, 6])
    kxlabel('$B$ (T)')
    kylabel(r'Magnetisation ($\mu_B$)')
    klegend(['Equilibrium', 'QME - 16 states', 'QME - 26 states'], loc='lower right')
    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        answers_1_field=answers[0]['field'], m_eq=m_eq, answers_1_obs=answers[0]['obs'], answers_2_obs=answers[1]['obs']
    )


if __name__ == '__main__':
    mn3_trimer_magn()
