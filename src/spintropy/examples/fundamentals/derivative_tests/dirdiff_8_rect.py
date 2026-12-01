"""
GRAPE phase Hessian test against finite-differenced gradients,
rectangles integrator.

Translated from dirdiff_8_rect.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    u.rasulov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.linalg import norm as npnorm

from spintropy import grape_phase, GrapeOutputs, optimcon
from spintropy.examples.fundamentals.derivative_tests.dirdiff_test_system import dirdiff_test_system


def dirdiff_8_rect():
    """GRAPE phase Hessian test against finite-differenced gradients, rectangles integrator."""

    # Formalisms to test
    formalisms = ['sphten-liouv', 'zeeman-liouv', 'zeeman-hilb']

    # Loop over formalisms
    for formalism in formalisms:
        # Build the derivative-test system
        spin_system, Sx, Sy, Sz, Lx, Ly, H = dirdiff_test_system(formalism)

        # Define control parameters
        control = {}
        control['isotopes'] = ['13C']
        control['channels'] = [1, 1, 1, 1]
        control['drifts'] = [[H]]
        control['operators'] = [Lx, Ly, 0.4 * Lx + 0.2 * Ly, 0.7 * Ly - 0.1 * Lx]

        # Starting and target states
        control['rho_init'] = [Sx, Sy, Sz]
        control['rho_targ'] = [-Sz, Sy, Sx]

        # Power levels, optimiser and integrator
        control['pwr_levels'] = 2 * np.pi * np.linspace(50e3, 70e3, 10)
        control['method'] = 'newton'
        control['max_iter'] = 1000
        control['plotting'] = []
        control['integrator'] = 'rectangle'

        # Set the interval grid
        control['pulse_dt'] = 12.8e-6 * np.ones(5)
        control['amplitudes'] = np.vstack([np.ones(5), 0.8 + 0.1 * np.arange(1, 6)])

        # Spinach housekeeping
        spin_system = optimcon(spin_system, control)

        # Random phases and finite diff increment
        guess = np.random.randn(2, 5) / 3
        h = np.finfo(float).eps ** (1 / 3)

        # Call GRAPE and request analytical Hessian
        _, _, _, hess_anl = grape_phase(guess, spin_system, n_outputs=GrapeOutputs.HESSIAN)
        hess_anl = np.squeeze(hess_anl[:, :, 0])

        # Leftmost Hessian column, column-major flat index 0
        wave_forw = _perturb(guess, 0, +h)
        wave_back = _perturb(guess, 0, -h)
        _, _, grad_forw, _ = grape_phase(wave_forw, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        _, _, grad_back, _ = grape_phase(wave_back, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        grad_forw = np.squeeze(grad_forw[:, :, 0]).ravel(order='F')
        grad_back = np.squeeze(grad_back[:, :, 0]).ravel(order='F')
        hess_num = (grad_forw - grad_back) / (2 * h)
        if npnorm(hess_anl[:, 0] - hess_num, 1) < 1e-5 * npnorm(hess_num, 1):
            print(f'{formalism} leftmost column test passed')
        else:
            raise RuntimeError(f'{formalism} leftmost column test failed')

        # Rightmost Hessian column, the last column-major flat index
        wave_forw = _perturb(guess, -1, +h)
        wave_back = _perturb(guess, -1, -h)
        _, _, grad_forw, _ = grape_phase(wave_forw, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        _, _, grad_back, _ = grape_phase(wave_back, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        grad_forw = np.squeeze(grad_forw[:, :, 0]).ravel(order='F')
        grad_back = np.squeeze(grad_back[:, :, 0]).ravel(order='F')
        hess_num = (grad_forw - grad_back) / (2 * h)
        if npnorm(hess_anl[:, -1] - hess_num, 1) < 1e-5 * npnorm(hess_num, 1):
            print(f'{formalism} rightmost column test passed')
        else:
            raise RuntimeError(f'{formalism} rightmost column test failed')

        # Middle Hessian column, column-major flat index 4
        wave_forw = _perturb(guess, 4, +h)
        wave_back = _perturb(guess, 4, -h)
        _, _, grad_forw, _ = grape_phase(wave_forw, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        _, _, grad_back, _ = grape_phase(wave_back, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        grad_forw = np.squeeze(grad_forw[:, :, 0]).ravel(order='F')
        grad_back = np.squeeze(grad_back[:, :, 0]).ravel(order='F')
        hess_num = (grad_forw - grad_back) / (2 * h)
        if npnorm(hess_anl[:, 4] - hess_num, 1) < 1e-5 * npnorm(hess_num, 1):
            print(f'{formalism} middle column test passed')
        else:
            raise RuntimeError(f'{formalism} middle column test failed')


def _perturb(
    waveform: np.ndarray,
    flat_idx: int,
    delta: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Return a copy of the waveform with one element shifted by delta."""

    # The linear index runs down the columns, so flatten in Fortran order
    # DIV: 62ce5208c0a7c33376ee08
    flat = waveform.ravel(order='F').copy()

    # Apply the finite difference increment to the requested element
    flat[flat_idx] = flat[flat_idx] + delta

    # Fold the vector back into the original waveform shape
    return flat.reshape(waveform.shape, order='F')


if __name__ == '__main__':
    dirdiff_8_rect()
