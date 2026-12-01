"""
Directional derivative test for Cartesian GRAPE with Bloch-Siegert
corrections.

Translated from difdiff_bs_rect.m

MATLAB implementation author(s):

    aditya.dev@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import norm as spnorm

from spintropy import (
    create,
    basis,
    singlet,
    state,
    operator,
    hamiltonian,
    assume,
    optimcon,
    grape_xy,
    GrapeOutputs,
    int2str,
)


def difdiff_bs_rect():
    """Directional derivative test for Cartesian GRAPE with Bloch-Siegert corrections."""

    # Set the magnetic field
    sys = {}
    sys['magnet'] = 10.2

    # Set isotopes
    sys['isotopes'] = ['1H', '1H', '13C', '13C']

    # Set interactions
    inter = {}
    inter['zeeman'] = {'scalar': [1.5, 2.0, 30.0, 40.0]}
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    inter['coupling']['scalar'][0][1] = 7.0
    inter['coupling']['scalar'][0][2] = 150
    inter['coupling']['scalar'][1][3] = 150
    inter['coupling']['scalar'][2][3] = 50

    # Set basis
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Build and normalise initial state
    rho_init = singlet(spin_system, 0, 1)
    rho_init = rho_init / spnorm(rho_init)

    # Build and normalise target state
    rho_targ = state(spin_system, ['Lz'], [3])
    rho_targ = rho_targ / spnorm(rho_targ)

    # Get control operators
    LxH = operator(spin_system, 'Lx', '1H')
    LyH = operator(spin_system, 'Ly', '1H')
    LxC = operator(spin_system, 'Lx', '13C')
    LyC = operator(spin_system, 'Ly', '13C')

    # Get offset and shift operators
    LzH = operator(spin_system, 'Lz', '1H')
    LzC = operator(spin_system, 'Lz', '13C')

    # Build drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Define control structure
    control = {}
    control['drifts'] = [[H]]
    control['operators'] = [LxH, LyH, LxC, LyC]
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]
    control['pwr_levels'] = 2 * np.pi * 500
    control['max_iter'] = 1000
    control['plotting'] = []
    control['integrator'] = 'rectangle'
    control['pulse_dt'] = 1.5e-4 * np.ones(100)

    # Define transmitter offsets for both isotopes
    control['offsets'] = [np.array([1050.0]), np.array([5285.0])]
    control['off_ops'] = [LzH, LzC]

    # Enable Bloch-Siegert corrections
    control['bsiegert'] = True
    control['isotopes'] = ['1H', '13C']
    control['channels'] = [1, 1, 2, 2]

    # Run Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Build random guess and finite difference increment
    guess = np.random.randn(len(control['operators']), control['pulse_dt'].size) / 10
    h = np.finfo(float).eps ** (1 / 3)
    fail_count = 0

    # Request analytical gradient
    _, _, grad_anl, _ = grape_xy(guess, spin_system, n_outputs=GrapeOutputs.GRADIENT)
    grad_anl = np.squeeze(grad_anl[:, :, 0])

    # Left waveform edge
    wave_forw = guess.copy()
    wave_forw[0, 0] = wave_forw[0, 0] + h
    wave_back = guess.copy()
    wave_back[0, 0] = wave_back[0, 0] - h
    _, fid_forw, _, _ = grape_xy(wave_forw, spin_system)
    _, fid_back, _, _ = grape_xy(wave_back, spin_system)
    grad_num = (fid_forw[0] - fid_back[0]) / (2 * h)
    rel_err = abs(grad_anl[0, 0] - grad_num) / max(abs(grad_num), np.finfo(float).eps)
    if rel_err < 5e-6:
        print('left edge test passed')
    else:
        print(
            f'left edge test failed, grad_anl={grad_anl[0, 0]:.12e}, grad_num={grad_num:.12e}, rel_err={rel_err:.12e}'
        )
        fail_count = fail_count + 1

    # Right waveform edge
    wave_forw = guess.copy()
    wave_forw[-1, -1] = wave_forw[-1, -1] + h
    wave_back = guess.copy()
    wave_back[-1, -1] = wave_back[-1, -1] - h
    _, fid_forw, _, _ = grape_xy(wave_forw, spin_system)
    _, fid_back, _, _ = grape_xy(wave_back, spin_system)
    grad_num = (fid_forw[0] - fid_back[0]) / (2 * h)
    rel_err = abs(grad_anl[-1, -1] - grad_num) / max(abs(grad_num), np.finfo(float).eps)
    if rel_err < 5e-6:
        print('right edge test passed')
    else:
        print(
            f'right edge test failed, grad_anl={grad_anl[-1, -1]:.12e}, '
            f'grad_num={grad_num:.12e}, rel_err={rel_err:.12e}'
        )
        fail_count = fail_count + 1

    # Waveform midpoint
    n_rows = guess.shape[0]
    n_cols = guess.shape[1]
    mid_row = int(np.ceil(n_rows / 2)) - 1
    mid_col = int(np.ceil(n_cols / 2)) - 1
    wave_forw = guess.copy()
    wave_forw[mid_row, mid_col] = wave_forw[mid_row, mid_col] + h
    wave_back = guess.copy()
    wave_back[mid_row, mid_col] = wave_back[mid_row, mid_col] - h
    _, fid_forw, _, _ = grape_xy(wave_forw, spin_system)
    _, fid_back, _, _ = grape_xy(wave_back, spin_system)
    grad_num = (fid_forw[0] - fid_back[0]) / (2 * h)
    rel_err = abs(grad_anl[mid_row, mid_col] - grad_num) / max(abs(grad_num), np.finfo(float).eps)
    if rel_err < 5e-6:
        print('midpoint test passed')
    else:
        print(
            f'midpoint test failed, grad_anl={grad_anl[mid_row, mid_col]:.12e}, '
            f'grad_num={grad_num:.12e}, rel_err={rel_err:.12e}'
        )
        fail_count = fail_count + 1

    # Print final summary
    if fail_count == 0:
        print('all derivative tests passed')
    else:
        raise RuntimeError(f'{int2str(fail_count)} derivative test(s) failed')


if __name__ == '__main__':
    difdiff_bs_rect()
