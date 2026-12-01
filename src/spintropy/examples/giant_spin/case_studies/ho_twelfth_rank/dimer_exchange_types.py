"""
Pulsed-field magnetisation of a dimer of two S=1/2 spins with four
types of exchange coupling tensor: isotropic, two anisotropic, and
antisymmetric, at 0.2 K under a 10 T/ms sweep to 1 T, with spin-
phonon relaxation in the generalised Lindblad form of Saito and
Miyashita. The out-of-equilibrium curves are compared with the
thermal equilibrium magnetisation. Reproduces Fig 4 of

                 https://arxiv.org/abs/2609.16352

with the colours, line styles, and axis limits of that paper.

Translated from dimer_exchange_types.m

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
    crystal,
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
    num2str,
    operator,
    orientation,
    pulsed_field,
    spinach_capture,
)


@add_citation('Liu2026', 'Quantum master equation magnetization simulation')
def dimer_exchange_types():
    """Pulsed-field magnetisation of an S=1/2 dimer with four exchange tensor types."""

    # Magnet must be 1 Tesla, the field is set by the sweep
    sys = {}
    sys['magnet'] = 1.0

    # Parallel pool size
    sys['parallel'] = ['processes', 4]

    # Two electron spins with g=2
    sys['isotopes'] = ['E', 'E']
    inter = {}
    inter['zeeman'] = {'scalar': [2.0, 2.0]}

    # Temperature of the phonon bath
    inter['temperature'] = 0.2

    # Formalism and basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Exchange coupling tensors of the paper, cm^-1, in its H=-2*S1*J*S2 convention
    # fmt: off
    tensors = [np.array([[0.2, 0, 0], [0, 0.2, 0], [0, 0, 0.2]]),
               np.array([[0.2, 0, 0], [0, 0,   0], [0, 0, 0  ]]),
               np.array([[0,   0, 0], [0, 0,   0], [0, 0, 0.2]]),
               np.array([[0, 0.2, 0.2], [-0.2, 0, 0.2], [-0.2, -0.2, 0]])]
    # fmt: on

    # Curve colours and legend labels of the paper
    colours = [[1, 0, 0], [0, 0, 1], [0, 0.6, 0], [1, 0.65, 0]]
    labels = [None] * 8

    # Super-Ohmic bath, lambda^2*I0 of the paper
    # (lambda=10 cm^-1, I0=1e-10 ps/rad) in rad/s units
    parameters = {}
    parameters['phonon_alpha'] = 2
    parameters['phonon_i0'] = 1e2 * 1e-10 * 1e12 * (1e-12) ** 2 * 0.1883651568463003**2

    # Sweep: 10 T/ms to 1 T in 10 ns
    # stairs, output every 10 stairs
    parameters['field_prof'] = lambda t: 1e4 * t
    parameters['timestep'] = 1e-8
    parameters['nsteps'] = int(1e4)
    parameters['nout'] = 10

    # Single crystal in the frame of the exchange tensor
    parameters['spins'] = ['E']
    parameters['orientation'] = [0, 0, 0]
    parameters['needs'] = ['zeeman_op']

    # Loop over the exchange tensors
    kfigure()
    answers = [None] * 4
    for n in range(4):
        # Spinach coupling convention is S1*A*S2 with A in Hz
        inter['coupling'] = {'matrix': [[None] * 2 for _ in range(2)]}
        inter['coupling']['matrix'][0][1] = -2 * icm2hz(tensors[n])

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Spin-phonon coupling operator: unit elements
        # between adjacent total S_z states, projections
        # rounded to exact integers
        Sz = operator(spin_system, 'Lz', 'E')
        Sz = Sz.toarray() if sps.issparse(Sz) else np.asarray(Sz)
        msz = np.round(2 * np.diag(Sz)) / 2
        parameters['phonon_x'] = (np.abs(msz[:, np.newaxis] - msz[np.newaxis, :]) == 1).astype(float)

        # Observable: total magnetic moment
        # along Z in Bohr magnetons
        parameters['coil'] = -2.0 * Sz

        # Run the simulation
        answers[n] = crystal(spin_system, pulsed_field, parameters, 'labframe')

        # Thermal equilibrium magnetisation at the same fields
        I, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
        H0 = I + orientation(Q, [0, 0, 0])
        Z, _ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'))
        H0 = H0 - Z
        m_eq = np.zeros(answers[n]['field'].shape)
        for k in range(m_eq.size):
            H = H0 + answers[n]['field'][k] * Z
            H = H.toarray() if sps.issparse(H) else np.asarray(H)
            rho = equilibrium(spin_system, (H + H.conj().T) / 2)
            m_eq[k] = np.real(hdot(parameters['coil'], rho))
        answers[n]['obs_eq'] = m_eq

        # Equilibrium as a solid line and the sweep as a
        # dashed line in the colour of the tensor
        plt.plot(answers[n]['field'], m_eq, '-', color=colours[n], linewidth=1.5)
        plt.plot(answers[n]['field'], answers[n]['obs'], '--', color=colours[n], linewidth=1.5)
        labels[2 * n] = r'$\mathbf{J}_' + num2str(n + 1) + r'^{\rm dimer}$ Equilibrium'
        labels[2 * n + 1] = r'$\mathbf{J}_' + num2str(n + 1) + r'^{\rm dimer}$ QME'
        plt.draw()

    # Axis limits and legend of the paper
    kgrid()
    plt.xlim([0, 1])
    plt.xticks(marange(0, 0.25, 1))
    plt.ylim([0, 2])
    plt.yticks(marange(0, 0.5, 2))
    kxlabel('$B$ (T)')
    kylabel(r'Magnetisation ($\mu_B$)')
    klegend(labels, loc='center right')
    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        answers_1_field=answers[0]['field'],
        answers_1_obs=answers[0]['obs'],
        answers_1_obs_eq=answers[0]['obs_eq'],
        answers_2_obs=answers[1]['obs'],
        answers_2_obs_eq=answers[1]['obs_eq'],
        answers_3_obs=answers[2]['obs'],
        answers_3_obs_eq=answers[2]['obs_eq'],
        answers_4_obs=answers[3]['obs'],
        answers_4_obs_eq=answers[3]['obs_eq'],
    )


if __name__ == '__main__':
    dimer_exchange_types()
