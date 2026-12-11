"""
A Primas-style stochastic NMR experiment on strychnine. The calculation
requires an NVidia Titan V GPU at a minimum.

Translated from snmr_strychnine.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import time

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    create,
    basis,
    assume,
    hamiltonian,
    relaxation,
    equilibrium,
    state,
    operator,
    step,
    num2str,
    report,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    scale_figure,
    strychnine,
)
from spintropy.kernel.backend import get_backend, to_gpu, to_cpu


def snmr_strychnine():
    """Primas-style stochastic NMR experiment on strychnine."""

    # Read the spin system properties
    sys, inter = strychnine(['1H'])

    # Magnet field
    sys['magnet'] = 5.9

    # Algorithmic options
    sys['tols'] = {'prox_cutoff': 4.0}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'IME'
    inter['temperature'] = 298
    inter['rlx_keep'] = 'kite'
    inter['tau_c'] = [200e-12]

    # Optional GPU arithmetic

    # DIV: 8b2971ad7295c23918e971
    sys['enable'] = ['gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get the Hamiltonian
    H0, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Get the relaxation superoperator
    R = relaxation(spin_system)

    # Stochastic process parameters: time step in seconds, noise ceiling in rad/s
    dt = 1e-5
    omega_max = 1e2
    nsteps = 10000

    # Control operators
    Hx = operator(spin_system, 'Lx', '1H')
    Hy = operator(spin_system, 'Ly', '1H')

    # Uniformly distributed noise
    Cx = omega_max * (2 * np.random.rand(nsteps) - 1)
    Cy = omega_max * (2 * np.random.rand(nsteps) - 1)

    # Isotropic thermal equilibrium
    rho_eq = equilibrium(spin_system)

    # GPU uploads
    want_gpu = 'gpu' in spin_system['sys']['enable']
    if want_gpu:
        H0 = to_gpu(H0)
        R = to_gpu(R)
        Hx = to_gpu(Hx)
        Hy = to_gpu(Hy)

    # Trajectory calculation
    report(spin_system, 'Computing trajectory...')
    npts = rho_eq.shape[0]
    if want_gpu:
        traj = get_backend().xp.zeros((npts, nsteps + 1), dtype=complex)
        traj[:, 0] = to_gpu(rho_eq.ravel())
    else:
        traj = np.zeros((npts, nsteps + 1), dtype=complex)
        traj[:, 0] = rho_eq.ravel()
    t_start = time.time()
    for n in range(nsteps):
        # Evolution generator
        G = H0 + 1j * R + Cx[n] * Hx + Cy[n] * Hy

        # Time step
        traj[:, n + 1] = step(spin_system, G, traj[:, n], dt).ravel()

    # Performance report
    elapsed = time.time() - t_start
    print('Steps per second: ' + num2str(nsteps / elapsed))

    # GPU download
    traj = to_cpu(traj)

    # Observables
    coil = state(spin_system, 'L+', '1H')
    fid = coil.conj().T @ traj

    # Plotting - control sequence
    fig = kfigure()
    ax1, ax2 = fig.subplots(1, 2)
    scale_figure(np.array([1.5, 1.0]))
    time_axis = np.linspace(0, nsteps * dt, nsteps)
    ax1.plot(time_axis, Cx, label='Cx')
    ax1.plot(time_axis, Cy, label='Cy')
    ax1.set_xlim([time_axis[0], time_axis[-1]])
    ax1.set_ymargin(0.0)
    kgrid(ax1)
    ax1.set_title('controls')
    ax1.legend(loc='best')
    kxlabel('time, seconds', ax=ax1)
    kylabel('nutation frequency, rad/s', ax=ax1)

    # Plotting - trajectory
    time_axis_full = np.linspace(0, nsteps * dt, nsteps + 1)
    fid_flat = fid.A.ravel() if hasattr(fid, 'A') else np.asarray(fid).ravel()
    ax2.plot(time_axis_full, np.real(fid_flat), label='Hx')
    ax2.plot(time_axis_full, np.imag(fid_flat), label='Hy')
    ax2.set_xlim([time_axis_full[0], time_axis_full[-1]])
    ax2.set_ymargin(0.0)
    kgrid(ax2)
    ax2.set_title('trajectory')
    ax2.legend(loc='best')
    kxlabel('time, seconds', ax=ax2)
    kylabel('absolute polarisation', ax=ax2)

    plt.show()


if __name__ == '__main__':
    snmr_strychnine()
