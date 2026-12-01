"""
Lucio Frydman's water exchange based spin-lock pump, Figure 2
from https://doi.org/10.1016/j.jmr.2021.107083

Translated from frydman_pump_a.m

Calculation time: seconds.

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
    hamiltonian,
    homospoil,
    kfigure,
    kgrid,
    klegend,
    krylov,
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
    """Flip-and-lock basic version of the pump."""

    # Get pulse operators
    Hy = operator(spin_system, 'Ly', parameters['spins'][0])
    Ny = operator(spin_system, 'Ly', parameters['spins'][1])

    # Isotropic thermal equilibrium
    rho = equilibrium(spin_system)

    # Effective spin-lock Hamiltonian: kill Zeeman on H, N and C,
    # and make the H-N, N-C and H-C J-couplings strong
    spin_system = dictum(spin_system, ['1H'], 'ignore')
    spin_system = dictum(spin_system, ['15N'], 'ignore')
    spin_system = dictum(spin_system, ['13C'], 'ignore')
    spin_system = dictum(spin_system, ['1H', '15N'], 'strong')
    spin_system = dictum(spin_system, ['15N', '13C'], 'strong')
    spin_system = dictum(spin_system, ['1H', '13C'], 'strong')
    H_CP1, _ = hamiltonian(spin_system)
    L_CP1 = H_CP1 + 1j * R + 1j * K

    # Time step for CP period
    time_step = parameters['cp_dur'] / parameters['cp_npt']

    # Nitrogen crusher
    rho = step(spin_system, Ny, rho, +np.pi / 2)
    rho = homospoil(spin_system, rho, 'destroy')

    # Forward flip
    rho = step(spin_system, Hy, rho, +np.pi / 2)
    rho = step(spin_system, Ny, rho, +np.pi / 2)

    # CP period
    traj = krylov(spin_system, L_CP1, None, rho, time_step, parameters['cp_npt'] - 1, 'trajectory')

    return traj


@add_citation('Novakovic2021', 'Heteronuclear transfers from labile protons')
def frydman_pump_a():
    """Frydman water exchange spin-lock pump, basic version."""

    # Number of water protons
    n_water_protons = 20

    # Magnet field
    sys = {'magnet': 11.7}

    # Core spin system
    sys['isotopes'] = ['1H', '15N', '13C', '13C']

    # Add water protons
    sys['isotopes'] += ['1H'] * n_water_protons

    # Chemical shifts
    inter = {}
    inter['zeeman'] = {'scalar': [0.0, 0.0, 0.0, 0.0] + [0.0] * n_water_protons}

    # Scalar couplings, Hz
    n_spins = n_water_protons + 4
    inter['coupling'] = {'scalar': [[None] * n_spins for _ in range(n_spins)]}
    # H-N coupling
    inter['coupling']['scalar'][0][1] = -45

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

    # Exchange rates, Hz, between NH and the nearest water
    # and between all water protons
    nh_wt_exch_rate = 10
    wt_wt_exch_rate = 1e4

    # Exchange rate matrix
    inter['chem'] = {}
    inter['chem']['flux_rate'] = np.zeros((n_spins, n_spins))
    inter['chem']['flux_rate'][0, 4] = nh_wt_exch_rate
    inter['chem']['flux_rate'][4, 0] = nh_wt_exch_rate
    inter['chem']['flux_rate'][4 : 4 + n_water_protons, 4 : 4 + n_water_protons] = wt_wt_exch_rate
    inter['chem']['flux_type'] = 'intermolecular'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation parameters
    parameters = {}
    parameters['spins'] = ['1H', '15N', '13C']
    parameters['cp_dur'] = 100e-3
    parameters['cp_npt'] = 100

    # Get system trajectory (sequence is above)
    traj = liquid(spin_system, frydman_pump, parameters, 'nmr')

    # Observables: peptide bond N-H
    Hz = state(spin_system, ['Lz'], [0])
    Hx = state(spin_system, ['Lx'], [0])
    Nz = state(spin_system, ['Lz'], [1])
    Nx = state(spin_system, ['Lx'], [1])

    # Project out the observables
    Hz_traj = np.real(Hz.conj().T @ traj)
    Hx_traj = np.real(Hx.conj().T @ traj)
    Nz_traj = np.real(Nz.conj().T @ traj)
    Nx_traj = np.real(Nx.conj().T @ traj)

    # Sample index, counted from one
    time_index = np.arange(1, Hz_traj.size + 1)

    # Plotting
    kfigure()
    scale_figure(np.array([1.0, 1.5]))

    # Proton panel, x limits on the data
    plt.subplot(2, 1, 1)
    plt.plot(time_index, np.real(Hz_traj).flatten())
    plt.plot(time_index, np.real(Hx_traj).flatten())
    klegend([r'H$_{\rm{Z}}$', r'H$_{\rm{X}}$'])
    plt.gca().set_xmargin(0.0)
    kgrid()
    kylabel('expectation value')
    kxlabel('time, ms')

    # Nitrogen panel, x limits on the data
    plt.subplot(2, 1, 2)
    plt.plot(time_index, np.real(Nz_traj).flatten())
    plt.plot(time_index, np.real(Nx_traj).flatten())
    klegend([r'N$_{\rm{Z}}$', r'N$_{\rm{X}}$'])
    plt.gca().set_xmargin(0.0)
    kgrid()
    kylabel('expectation value')
    kxlabel('time, ms')

    plt.show()

    # The projections, under the names the comparison joins on
    spinach_capture(Hz=Hz_traj, Hx=Hx_traj, Nz=Nz_traj, Nx=Nx_traj)


if __name__ == '__main__':
    frydman_pump_a()
