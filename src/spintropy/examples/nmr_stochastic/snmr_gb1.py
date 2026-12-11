"""
A Primas-style stochastic NMR experiment on GB1 protein. The
calculation requires a terabyte of RAM and NVidia A100 GPU.

Translated from snmr_gb1.m

Calculation time: hours

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import time
import pickle

import numpy as np
import scipy.sparse as sps
import matplotlib.pyplot as plt

from spintropy import (
    create,
    basis,
    assume,
    hamiltonian,
    relaxation,
    state,
    equilibrium,
    operator,
    step,
    report,
    scale_figure,
    protein,
    num2str,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
)
from spintropy.demodata import demodata_path
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


def snmr_gb1():
    """Primas-style stochastic NMR experiment on GB1 protein."""

    # Protein data import
    options = {'pdb_mol': 1, 'noshift': 'delete', 'select': 'all'}
    sys, inter, _ = protein(demodata_path('pdb', '2N9K.pdb'), demodata_path('bmrb', '2N9K.bmrb'), options)

    # Magnet field
    sys['magnet'] = 18.79

    # Tolerances
    sys['tols'] = {'inter_cutoff': 2.0, 'prox_cutoff': 4.0}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-1'
    bas['connectivity'] = 'scalar_couplings'
    bas['inter_level'] = 4
    bas['prox_level'] = 3

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['rlx_keep'] = 'kite'
    inter['equilibrium'] = 'IME'
    inter['tau_c'] = [5e-9]
    inter['temperature'] = 298

    # Optional GPU arithmetic

    # sys['enable'] = ['gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get the Hamiltonian
    H0, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Get the relaxation superoperator
    R = relaxation(spin_system)

    # Save the workspace
    with open('gb1_workspace.pkl', 'wb') as f:
        pickle.dump({'spin_system': spin_system, 'H0': H0, 'R': R}, f)

    # Control operators
    Hx = operator(spin_system, 'Lx', '1H')
    Hy = operator(spin_system, 'Ly', '1H')
    Cx = operator(spin_system, 'Lx', '13C')
    Cy = operator(spin_system, 'Ly', '13C')
    Nx = operator(spin_system, 'Lx', '15N')
    Ny = operator(spin_system, 'Ly', '15N')

    # Observables
    coils = sps.hstack(
        [
            state(spin_system, 'Lx', '1H'),
            state(spin_system, 'Ly', '1H'),
            state(spin_system, 'Lx', '13C'),
            state(spin_system, 'Ly', '13C'),
            state(spin_system, 'Lx', '15N'),
            state(spin_system, 'Ly', '15N'),
        ],
        format='csc',
    )

    # Isotropic thermal equilibrium
    rho = equilibrium(spin_system)

    # Re-save the workspace
    with open('gb1_workspace.pkl', 'wb') as f:
        pickle.dump(
            {
                'spin_system': spin_system,
                'H0': H0,
                'R': R,
                'Hx': Hx,
                'Hy': Hy,
                'Cx': Cx,
                'Cy': Cy,
                'Nx': Nx,
                'Ny': Ny,
                'coils': coils,
                'rho': rho,
            },
            f,
        )

    # Stochastic process parameters: time step in seconds, noise sigma of 100 Hz
    dt = 1e-5
    sig_omega = 2 * np.pi * 100
    nsteps = int(1e6)

    # Control noise tracks
    cHx = sig_omega * np.random.randn(nsteps)
    cHy = sig_omega * np.random.randn(nsteps)
    cCx = sig_omega * np.random.randn(nsteps)
    cCy = sig_omega * np.random.randn(nsteps)
    cNx = sig_omega * np.random.randn(nsteps)
    cNy = sig_omega * np.random.randn(nsteps)

    # Static part of evolution generator
    L0 = H0 + 1j * R

    # GPU uploads, when the spin system asks for the device
    # DIV: 5a511421b38e5fcf7ce9cc
    if 'gpu' in spin_system['sys']['enable']:
        L0 = to_gpu(L0)
        Hx, Hy, Cx, Cy, Nx, Ny = to_gpu([Hx, Hy, Cx, Cy, Nx, Ny])
        rho = to_gpu(rho)
        coils = to_gpu(coils)

    # Trajectory calculation
    report(spin_system, 'computing trajectory...')
    fids = np.zeros((6, nsteps), dtype=complex)
    t_start = time.time()
    for n in range(nsteps):
        # Get observables, computed where the state is and gathered into the host buffer
        # DIV: 7ea3a5a9cef23599188cbb
        if hasattr(rho, 'toarray'):
            rho_dense = rho.toarray()
        elif is_gpu(rho):
            rho_dense = rho
        else:
            rho_dense = np.asarray(rho)
        fids[:, n] = to_cpu(coils.conj().T @ rho_dense).ravel()

        # Make evolution generator
        G = L0 + cHx[n] * Hx + cHy[n] * Hy + cCx[n] * Cx + cCy[n] * Cy + cNx[n] * Nx + cNy[n] * Ny

        # Take a time step
        rho = step(spin_system, G, rho, dt)

        # Save checkpoints
        if (n + 1) % 1000 == 0:
            with open('gb1_workspace.pkl', 'wb') as f:
                pickle.dump({'fids': fids, 'n': n + 1, 'rho': rho}, f)
            print(num2str(n + 1) + ' trajectory points done.')

    # Performance report
    elapsed = time.time() - t_start
    print('steps per second: ' + num2str(nsteps / elapsed))

    # Re-save the workspace
    with open('gb1_workspace.pkl', 'wb') as f:
        pickle.dump(
            {'fids': fids, 'rho': rho, 'cHx': cHx, 'cHy': cHy, 'cCx': cCx, 'cCy': cCy, 'cNx': cNx, 'cNy': cNy}, f
        )

    # Plotting - control sequences
    kfigure()
    scale_figure(np.array([2.0, 3.0]))
    time_axis = np.linspace(0, nsteps * dt, nsteps)

    ctrl_labels = ['Hx', 'Hy', 'Cx', 'Cy', 'Nx', 'Ny']
    ctrl_data = [cHx, cHy, cCx, cCy, cNx, cNy]

    # Control sequence plots (left column)
    for k in range(6):
        ax = plt.subplot(6, 2, 2 * k + 1)
        ax.plot(time_axis, ctrl_data[k] / (2 * np.pi))
        if k == 0:
            ktitle('controls', ax=ax)
        ax.set_xlim([time_axis[0], time_axis[-1]])
        ax.set_ymargin(0.0)
        kgrid(ax=ax)
        klegend([ctrl_labels[k]], loc='best', ax=ax)
        kxlabel('time, seconds', ax=ax)
        kylabel('nut. freq., Hz', ax=ax)

    # Plotting - trajectories (right column)
    for k in range(6):
        ax = plt.subplot(6, 2, 2 * k + 2)
        ax.plot(time_axis, np.real(fids[k, :]))
        if k == 0:
            ktitle('observables', ax=ax)
        ax.set_xlim([time_axis[0], time_axis[-1]])
        ax.set_ymargin(0.0)
        kgrid(ax=ax)
        klegend([ctrl_labels[k]], loc='best', ax=ax)
        kxlabel('time, seconds', ax=ax)
        kylabel('expect. value', ax=ax)

    plt.show()


if __name__ == '__main__':
    snmr_gb1()
