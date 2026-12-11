"""
Lucio Frydman's water exchange based spin-lock pump, Figure 9
from https://doi.org/10.1016/j.jmr.2021.107083

Translated from frydman_pump_b.m

Calculation time: seconds

MATLAB implementation author(s):

    mihajlo.novakovic@weizmann.ac.il
    lucio.frydman@weizmann.ac.il
    ilya.kuprov@weizmann.ac.il
    mariagrazia.concilio@sjtu.edu.cn

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import (
    add_citation,
    basis,
    create,
    dictum,
    equilibrium,
    evolution,
    hamiltonian,
    homospoil,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    liquid,
    operator,
    scale_figure,
    spinach_capture,
    state,
    step,
)

import matplotlib.pyplot as plt


def frydman_pump(spin_system, parameters, H, R, K):
    """Flip-lock-backflip-lock-backflip pumping sequence."""

    # Get pulse operators
    Hy = operator(spin_system, 'Ly', parameters['spins'][0])
    Ny = operator(spin_system, 'Ly', parameters['spins'][1])
    Cy = operator(spin_system, 'Ly', parameters['spins'][2])

    # Isotropic thermal equilibrium
    rho = equilibrium(spin_system)

    # Effective DIPSI Hamiltonian, CP stage 1: kill Zeeman on H, N and C,
    # and make the H-N, N-C and H-C J-couplings strong
    spin_system = dictum(spin_system, ['1H'], 'ignore')
    spin_system = dictum(spin_system, ['15N'], 'ignore')
    spin_system = dictum(spin_system, ['13C'], 'ignore')
    spin_system = dictum(spin_system, ['1H', '15N'], 'strong')
    spin_system = dictum(spin_system, ['15N', '13C'], 'strong')
    spin_system = dictum(spin_system, ['1H', '13C'], 'strong')
    H_CP1, _ = hamiltonian(spin_system)
    L_CP1 = H_CP1 + 1j * R + 1j * K

    # Effective DIPSI Hamiltonian, CP stage 2: return Zeeman on H,
    # and disconnect the H-N and H-C J-couplings
    spin_system = dictum(spin_system, ['1H'], 'secular')
    spin_system = dictum(spin_system, ['1H', '15N'], 'ignore')
    spin_system = dictum(spin_system, ['1H', '13C'], 'ignore')
    H_CP2, _ = hamiltonian(spin_system)
    L_CP2 = H_CP2 + 1j * R + 1j * K

    # Time steps for each CP stage
    time_step = [parameters['cp_dur'][0] / parameters['cp_npt'][0], parameters['cp_dur'][1] / parameters['cp_npt'][1]]
    traj = None

    # N,C flip and crush
    rho = step(spin_system, Ny, rho, +np.pi / 2)
    rho = step(spin_system, Cy, rho, +np.pi / 2)
    rho = homospoil(spin_system, rho, 'destroy')

    # Sequence loop
    for _ in range(parameters['nloops']):
        # Forward flips
        rho = step(spin_system, Hy, rho, +np.pi / 2)
        rho = step(spin_system, Cy, rho, +np.pi / 2)
        rho = step(spin_system, Ny, rho, +np.pi / 2)

        # First CP period
        rho_stack = evolution(spin_system, L_CP1, None, rho, time_step[0], parameters['cp_npt'][0] - 1, 'trajectory')
        if traj is None:
            traj = rho_stack
        else:
            traj = np.hstack([traj, rho_stack])
        rho = rho_stack[:, -1:]

        # Proton back-flip
        rho = step(spin_system, Hy, rho, -np.pi / 2)

        # Second CP period
        rho_stack = evolution(spin_system, L_CP2, None, rho, time_step[1], parameters['cp_npt'][1] - 1, 'trajectory')
        traj = np.hstack([traj, rho_stack])
        rho = rho_stack[:, -1:]

        # Carbon and nitrogen back-flips
        rho = step(spin_system, Cy, rho, -np.pi / 2)
        rho = step(spin_system, Ny, rho, -np.pi / 2)

        # Crusher gradient
        rho = homospoil(spin_system, rho, 'destroy')

    return traj


@add_citation('Novakovic2021', 'Heteronuclear transfers from labile protons')
def frydman_pump_b():
    """Frydman water exchange spin-lock pump, looped version."""

    # Number of water protons
    n_water_protons = 100

    # Magnet field
    sys = {'magnet': 11.7}

    # Core spin system
    sys['isotopes'] = ['1H', '15N', '13C', '13C']

    # Add water protons
    sys['isotopes'] += ['1H'] * n_water_protons

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [0.0, 0.0, 0.0, 0.0] + [0.0] * n_water_protons}

    # Scalar couplings, H-N and N-CO
    n_spins = n_water_protons + 4
    inter['coupling'] = {'scalar': [[None] * n_spins for _ in range(n_spins)]}
    inter['coupling']['scalar'][0][1] = -45
    inter['coupling']['scalar'][1][3] = 8

    # Estimated relaxation times, seconds
    T1H = 0.2722
    T1N = 0.8
    T1Ca = 2
    T1CO = 2
    T1W = 0.2994
    T2H = 0.2722
    T2N = 0.8
    T2Ca = 2
    T2CO = 2
    T2W = 0.2994

    # Relaxation theory
    inter['relaxation'] = ['t1_t2']
    inter['r1_rates'] = [1.0 / T1H, 1.0 / T1N, 1.0 / T1Ca, 1.0 / T1CO] + [1.0 / T1W] * n_water_protons
    inter['r2_rates'] = [1.0 / T2H, 1.0 / T2N, 1.0 / T2Ca, 1.0 / T2CO] + [1.0 / T2W] * n_water_protons
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'IME'
    inter['temperature'] = 298

    # Basis set
    bas = {
        'formalism': 'sphten-liouv',
        'approximation': 'IK-1',
        'connectivity': 'scalar_couplings',
        'inter_level': 4,
        'prox_level': 1,
    }

    # Exchange rates, between NH and the nearest water, and between all water protons
    nh_wt_exch_rate = 1000
    wt_wt_exch_rate = 1e4

    # Exchange rate matrix
    inter['chem'] = {}
    inter['chem']['flux_rate'] = np.zeros((n_spins, n_spins))
    inter['chem']['flux_rate'][0, 4] = nh_wt_exch_rate
    inter['chem']['flux_rate'][4, 0] = nh_wt_exch_rate
    inter['chem']['flux_rate'][4 : 4 + n_water_protons, 4 : 4 + n_water_protons] = wt_wt_exch_rate
    inter['chem']['flux_type'] = 'intermolecular'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation parameters
    parameters = {}
    parameters['spins'] = ['1H', '15N', '13C']
    parameters['cp_dur'] = [11e-3, 53e-3]
    parameters['cp_npt'] = [11, 53]
    parameters['nloops'] = 10

    # Get system trajectory (sequence is above)
    traj = liquid(spin_system, frydman_pump, parameters, 'nmr')

    # Observables: peptide bond spins
    Hz = state(spin_system, ['Lz'], [0])
    Hx = state(spin_system, ['Lx'], [0])
    Nz = state(spin_system, ['Lz'], [1])
    Nx = state(spin_system, ['Lx'], [1])
    COz = state(spin_system, ['Lz'], [3])
    COx = state(spin_system, ['Lx'], [3])

    # Project out the observables
    Hz_traj = np.real(Hz.conj().T @ traj)
    Hx_traj = np.real(Hx.conj().T @ traj)
    Nz_traj = np.real(Nz.conj().T @ traj)
    Nx_traj = np.real(Nx.conj().T @ traj)
    COz_traj = np.real(COz.conj().T @ traj)
    COx_traj = np.real(COx.conj().T @ traj)

    # Sample index, counted from one
    time_index = np.arange(1, Hz_traj.size + 1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.0, 2.0]))

    plt.subplot(3, 1, 1)
    plt.plot(time_index, np.real(Hz_traj).flatten())
    plt.plot(time_index, np.real(Hx_traj).flatten())
    klegend([r'H$_{\rm{Z}}$', r'H$_{\rm{X}}$'], loc='best')
    plt.gca().set_xmargin(0.0)
    kgrid()
    kylabel('expectation value')
    kxlabel('time, ms')

    plt.subplot(3, 1, 2)
    plt.plot(time_index, np.real(Nz_traj).flatten())
    plt.plot(time_index, np.real(Nx_traj).flatten())
    klegend([r'N$_{\rm{Z}}$', r'N$_{\rm{X}}$'], loc='best')
    plt.gca().set_xmargin(0.0)
    kgrid()
    kylabel('expectation value')
    kxlabel('time, ms')

    plt.subplot(3, 1, 3)
    plt.plot(time_index, np.real(COz_traj).flatten())
    plt.plot(time_index, np.real(COx_traj).flatten())
    klegend([r'C$^{(\rm{O})}_{\rm{Z}}$', r'C$^{(\rm{O})}_{\rm{X}}$'], loc='best')
    plt.gca().set_xmargin(0.0)
    kgrid()
    kylabel('expectation value')
    kxlabel('time, ms')

    plt.show()

    spinach_capture(Hz=Hz_traj, Hx=Hx_traj, Nz=Nz_traj, Nx=Nx_traj, COz=COz_traj, COx=COx_traj)


if __name__ == '__main__':
    frydman_pump_b()
