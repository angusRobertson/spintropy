"""
Nuclear relaxation rates using the adiabatic elimination method
for a rapidly relaxing Dy(III) ion with a user-specified ZFS.

Translated from nuclear_relaxation_1.m

Calculation time: minutes

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import operator
import os
import numpy as np
from scipy.sparse.linalg import norm as spnorm

from spintropy import (
    assume,
    basis,
    create,
    dcm2euler,
    hamiltonian,
    icm2hz,
    matload,
    num2str,
    parfor,
    relaxation,
    spinach_capture,
    state,
    stev2sph,
    wigner,
)
from spintropy.examples.giant_spin.orientation_adelim_rate import orientation_adelim_rate


def nuclear_relaxation_1():
    """Nuclear relaxation rates via adiabatic elimination for Dy(III)."""

    # Magnetic field
    sys = {}
    sys['magnet'] = 14.1

    # Dy(III) ion and a proton
    sys['isotopes'] = ['E16', '1H']

    # Electron g-tensor
    D = np.array([1.325781, 1.322640, 1.317917])
    V = np.array([[-0.507708, 0.520032, 0.686877], [-0.589399, 0.371842, -0.717177], [-0.628364, -0.768961, 0.117719]])
    inter = {}
    inter['zeeman'] = {'matrix': [None, None]}
    inter['zeeman']['matrix'][0] = V.T @ np.diag(D) @ V

    # Spin-orbit corrections
    # to the DD couplings
    sys['enable'] = ['sodd']

    # Nuclear shift tensor
    inter['zeeman']['matrix'][1] = np.zeros((3, 3))

    # Rotate the ligand field into the molecular frame
    R = np.array(
        [
            [-0.00244652355382, 0.10885648156199, 0.99405446578366],
            [-0.90442270078080, 0.42385563577788, -0.04864132329304],
            [-0.42663051090478, -0.89916442681040, 0.09741530025544],
        ]
    )
    alp, bet, gam = dcm2euler(R.T)

    # Liza - this needs more decimal places
    rkd = np.array([[-0.2821, 0.7292, 0.6234], [0.2751, -0.5610, 0.7807], [0.9191, 0.3918, -0.0423]])
    a, b, g = dcm2euler(rkd.T)

    # Ligand field parameters (MOLCAS)
    Bkq = {}
    Bkq[2] = np.array(
        [0.10326442519536e01, 0.87708188068863e00, -0.18677405749006e01, 0.91671003105747e-01, 0.21762357826531e00]
    )
    Bkq[4] = np.array(
        [
            0.11295055284297e-01,
            -0.10066233934224e-01,
            -0.13233111716614e-01,
            -0.71197744039963e-02,
            0.96641829711565e-03,
            -0.35617075647864e-02,
            0.17555195686494e-01,
            -0.14706928649860e-01,
            0.83452445804378e-02,
        ]
    )
    Bkq[6] = np.array(
        [
            -0.21293172047501e-03,
            0.40418140640703e-03,
            -0.31028761183788e-04,
            -0.53546889849400e-04,
            0.10980961975085e-03,
            0.16627815256680e-03,
            -0.64316087884035e-05,
            0.10520043927213e-03,
            -0.16007101746115e-03,
            -0.24045075061691e-04,
            -0.24385297781429e-03,
            0.10725179140414e-03,
            -0.15569612484251e-03,
        ]
    )

    # Convert to irreducible spherical tensors
    SBkq = {}
    for k in [2, 4, 6]:
        Bkq[k] = icm2hz(Bkq[k])
        SBkq[k] = wigner(k, a, b, g) @ wigner(k, alp, bet, gam) @ stev2sph(k, Bkq[k])

    # Supply to Spinach (first spin gets giant, second spin is empty)
    inter['giant'] = {}
    inter['giant']['coeff'] = [
        [[0, 0, 0], SBkq[2], [0, 0, 0, 0, 0, 0, 0], SBkq[4], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], SBkq[6]],
        [],
    ]
    inter['giant']['euler'] = [[[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], []]

    # Cartesian coordinates
    inter['coordinates'] = [np.array([0.00, 0.00, 0.00]), np.array([0.00, 5.00, 7.00])]

    # Separate spin relaxation times, T1e = T2e = 50 fs
    inter['relaxation'] = ['t1_t2']
    inter['r1_rates'] = [1 / 50e-15, 0]
    inter['r2_rates'] = [1 / 50e-15, 0]
    inter['rlx_keep'] = 'labframe'
    inter['equilibrium'] = 'zero'

    # Formalism specification
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Slow and fast subspace indices: the first four states
    # are pure nuclear, the other states involve the electron
    slow_idx = list(range(0, 4))
    fast_idx = list(range(4, 1024))

    # Hamiltonian
    spin_system_lf = assume(spin_system, 'labframe')
    I, Q = hamiltonian(spin_system_lf, compute_aniso=True)

    # Non-interacting relaxation
    R_ni = relaxation(spin_system)

    # Get spherical averaging grid as a structure
    grid_path = os.path.join(spin_system['sys']['root_dir'], 'kernel', 'grids', 'leb_2ang_rank_11.mat')
    sph_grid = matload(grid_path)
    alphas = sph_grid['alphas'].ravel()
    betas = sph_grid['betas'].ravel()
    gammas = sph_grid['gammas'].ravel()
    weights = sph_grid['weights'].ravel()

    # Orientation average (3 angles)
    R_rlx = np.zeros((4, 4), dtype=complex)
    R_rlx = parfor(
        orientation_adelim_rate,
        range(len(weights)),
        (I, Q, alphas, betas, gammas, R_ni, spin_system, fast_idx, slow_idx, weights),
        reduction=operator.add,
        initial=R_rlx,
    )

    # Get the observables in the nuclear subspace
    Nz = state(spin_system, ['Lz'], [1])
    Nz = Nz[slow_idx]
    Np = state(spin_system, ['L+'], [1])
    Np = Np[slow_idx]
    Nz = Nz / spnorm(Nz)
    Np = Np / spnorm(Np)

    # Report relaxation rates
    print('1H R1:  ' + num2str(np.real(-Nz.conj().T @ R_rlx @ Nz)[0, 0]) + ' Hz')
    print('1H R2:  ' + num2str(np.real(-Np.conj().T @ R_rlx @ Np)[0, 0]) + ' Hz')
    print('1H DFS: ' + num2str(np.imag(-Np.conj().T @ R_rlx @ Np)[0, 0]) + ' Hz')

    spinach_capture(Nz=Nz, Np=Np, R_rlx=R_rlx)


if __name__ == '__main__':
    nuclear_relaxation_1()
