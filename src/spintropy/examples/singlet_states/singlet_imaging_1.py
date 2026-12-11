"""
Singlet imaging in a system with one-dimensional
diffusion and flow.

Translated from singlet_imaging_1.m

Calculation time: minutes

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    g.pileio@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    evolution,
    fpl2phan,
    imaging,
    kcolourbar,
    kfigure,
    ktitle,
    kxlabel,
    operator,
    pulse_shape,
    relaxation,
    shaped_pulse_af,
    singlet,
    spinach_capture,
    state,
    step,
)
from spintropy.kernel.backend import is_gpu


def singlet_imaging_1():
    """Singlet imaging with 1D diffusion and flow."""

    # Spin system and interactions
    sys = {'magnet': 9.4, 'isotopes': ['13C', '13C']}
    inter = {'zeeman': {'scalar': [0.03, -0.03]}}

    # Scalar coupling
    inter['coupling'] = {'scalar': [[None, None], [None, None]]}
    inter['coupling']['scalar'][0][1] = 55

    # Coordinates
    inter['coordinates'] = [np.array([0.00, 0.00, 0.00]), np.array([1.20, 0.00, 0.00])]

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [1e-9]

    # Relaxation superoperator accuracy
    sys['tols'] = {'rlx_integration': 1e-5, 'rlx_zero': 1e-5}

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sample geometry
    parameters = {}
    parameters['dims'] = [0.10, 0.015]
    parameters['npts'] = [150, 15]
    parameters['deriv'] = ['period', 7]

    # Sequence parameters
    parameters['spins'] = ['13C']
    parameters['offset'] = 0

    # Relaxation phantom
    parameters['rlx_ph'] = [np.ones(parameters['npts'])]
    parameters['rlx_op'] = [relaxation(spin_system)]

    # NMR sample tube phantom
    tube = np.zeros(parameters['npts'])
    tube[:, 5:10] = 1

    # Initial and detection state phantoms
    parameters['rho0_ph'] = [tube]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '13C')]
    parameters['coil_ph'] = [tube]
    parameters['coil_st'] = [state(spin_system, 'L+', '13C')]

    # Diffusion and flow
    parameters['u'] = -6e-2 * np.ones(parameters['npts'])
    parameters['v'] = np.zeros(parameters['npts'])
    parameters['diff'] = np.array([[3.6e-6, 0, 0], [0, 0, 0], [0, 0, 0]])

    # Define the pulse sequence as a nested function
    def tube_flow(spin_system, parameters, H, R, K, G, F):

        # Compose Liouvillian
        L = H + F + 1j * R + 1j * K

        # Get pulse operators
        Lx = operator(spin_system, 'Lx', parameters['spins'][0])
        Ly = operator(spin_system, 'Ly', parameters['spins'][0])
        spc_dim = int(np.prod(parameters['npts']))
        Lx = sps.kron(sps.eye(spc_dim), Lx)
        Ly = sps.kron(sps.eye(spc_dim), Ly)

        # Pulse phase
        rf_phi = np.pi / 2

        # Number of steps in the pulse
        pulse_nsteps = 25

        # Overall pulse duration
        pulse_time = 2e-3

        # Pulse frequency
        pulse_frq = 2000

        # Pulse amplitude table
        rf_amp_list = 2 * np.pi * 100 * pulse_shape('gaussian', pulse_nsteps)

        # Pulse block duration table
        rf_dur_list = (pulse_time / pulse_nsteps) * np.ones(pulse_nsteps)

        # Gradient amplitude, T/m
        grad_amp = 6e-3

        # Apply a pulse at a specific frequency under Gx
        rho, _, _ = shaped_pulse_af(
            spin_system,
            L + grad_amp * G[0],
            Lx,
            Ly,
            parameters['rho0'],
            pulse_frq * np.ones(pulse_nsteps),
            rf_amp_list,
            rf_dur_list,
            rf_phi,
            2,
            'expv',
        )

        # Keep magnetisation
        rho_magn = rho.copy()

        # M2S parameters
        J = 55
        delta_v = 6
        t = 1.0 / (4.0 * np.sqrt(J**2 + delta_v**2))
        m1 = int(np.floor(np.pi * J / (2 * delta_v)))
        if m1 % 2 != 0:
            m1 += 1

        # M2S sequence
        for k in range(m1):
            rho = step(spin_system, H, rho, t)
            rho = step(spin_system, Lx, rho, np.pi)
            rho = step(spin_system, H, rho, t)
        rho = step(spin_system, Lx, rho, np.pi / 2)
        rho = step(spin_system, H, rho, t)
        for k in range(m1 // 2):
            rho = step(spin_system, H, rho, t)
            rho = step(spin_system, Lx, rho, np.pi)
            rho = step(spin_system, H, rho, t)
        rho_sing = -step(spin_system, H, rho, t)

        # Ensure state vectors are 1D (step may return 2D column), a device state left on the device
        # DIV: f8c8da7dd65e1e9f98a863
        rho_sing = rho_sing.ravel() if is_gpu(rho_sing) else np.asarray(rho_sing).ravel()
        rho_magn = np.asarray(rho_magn).ravel()

        # Free evolution
        traj_sing = evolution(spin_system, L, [], rho_sing, 0.01, 100, 'trajectory')
        traj_magn = evolution(spin_system, L, [], rho_magn, 0.01, 100, 'trajectory')

        return [traj_sing, traj_magn]

    # Run the pulse sequence in the imaging context
    traj = imaging(spin_system, tube_flow, parameters)

    # Get detection states
    coil_sing = singlet(spin_system, 0, 1)
    coil_magn = state(spin_system, 'L+', 'all')

    # Show the movie
    fig = kfigure()
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    for n in range(100):
        tube_sing = fpl2phan(traj[0][:, n], coil_sing, parameters['npts'])
        tube_magn = fpl2phan(traj[1][:, n], coil_magn, parameters['npts'])

        # The first frame draws each image, at pixel centres counted from one, with its colour bar
        # DIV: 134b83ae0232d68fc8146c
        if n == 0:
            plt.sca(ax1)
            image_sing = plt.imshow(
                np.real(tube_sing),
                aspect='auto',
                extent=(0.5, tube_sing.shape[1] + 0.5, tube_sing.shape[0] + 0.5, 0.5),
                vmin=25 * (-2e-3) / 2,
                vmax=25 * 6e-3 / 2,
            )
            kcolourbar()
            ktitle('singlet state')
            kxlabel('mm')
            plt.sca(ax2)
            image_magn = plt.imshow(
                np.real(tube_magn),
                aspect='auto',
                extent=(0.5, tube_magn.shape[1] + 0.5, tube_magn.shape[0] + 0.5, 0.5),
                vmin=25 * (-2e-3),
                vmax=25 * 6e-3,
            )
            kcolourbar()
            ktitle('transv. magn.')
            kxlabel('mm')

        # Every later frame replaces the pixels of those two images
        else:
            image_sing.set_data(np.real(tube_sing))
            image_magn.set_data(np.real(tube_magn))

        plt.draw()
        plt.pause(0.01)

    plt.show()

    spinach_capture(tube_sing=tube_sing, tube_magn=tube_magn)


if __name__ == '__main__':
    singlet_imaging_1()
