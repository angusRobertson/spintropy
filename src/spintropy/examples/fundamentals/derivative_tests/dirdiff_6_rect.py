"""
GRAPE Hessian test against finite-differenced gradients.

Translated from dirdiff_6_rect.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    david.goodwin@inano.au.dk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.linalg import norm as npnorm

from spintropy import grape_xy, GrapeOutputs, optimcon
from spintropy.examples.fundamentals.derivative_tests.dirdiff_test_system import dirdiff_test_system


def _perturb(guess, k, delta):
    """Perturb element k of guess, k a column-major linear index."""

    # DIV: 2ebfeee7aba2dc4fd91f57
    flat_F = guess.ravel(order='F').copy()
    flat_F[k] += delta
    return flat_F.reshape(guess.shape, order='F')


def dirdiff_6_rect():
    """GRAPE Hessian test against finite-differenced gradients."""

    # Formalisms to test
    formalisms = ['sphten-liouv', 'zeeman-liouv', 'zeeman-hilb']

    # Loop over formalisms
    for formalism in formalisms:
        # Build the derivative-test system
        spin_system, Sx, Sy, Sz, Lx, Ly, H = dirdiff_test_system(formalism)

        # Define control parameters
        control = {}
        control['isotopes'] = ['13C']
        control['channels'] = [1, 1]
        control['drifts'] = [[H]]
        control['operators'] = [Lx, Ly]

        # Starting and target states
        control['rho_init'] = [Sx, Sy, Sz]
        control['rho_targ'] = [-Sz, Sy, Sx]

        # Power levels, integrator, time interval grid and optimiser
        control['pwr_levels'] = 2 * np.pi * np.linspace(50e3, 70e3, 10)
        control['max_iter'] = 1000
        control['plotting'] = []
        control['integrator'] = 'rectangle'
        control['pulse_dt'] = 12.8e-6 * np.ones(5)
        control['method'] = 'newton'

        # Spinach housekeeping
        spin_system = optimcon(spin_system, control)

        # Random guess and finite diff increment
        guess = np.random.randn(2, 5) / 3
        h = np.finfo(float).eps ** (1 / 3)

        # Call GRAPE and request analytical Hessian
        _, _, _, hess_anl = grape_xy(guess, spin_system, n_outputs=GrapeOutputs.HESSIAN)
        hess_anl = np.squeeze(hess_anl[:, :, 0])

        # Leftmost Hessian column
        wave_forw = _perturb(guess, 0, +h)
        wave_back = _perturb(guess, 0, -h)
        _, _, grad_forw, _ = grape_xy(wave_forw, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        _, _, grad_back, _ = grape_xy(wave_back, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        grad_forw = np.squeeze(grad_forw[:, :, 0]).ravel(order='F')
        grad_back = np.squeeze(grad_back[:, :, 0]).ravel(order='F')
        hess_num = (grad_forw - grad_back) / (2 * h)
        if npnorm(hess_anl[:, 0] - hess_num, 1) < 1e-6 * npnorm(hess_num, 1):
            print(f'{formalism} leftmost column test passed')
        else:
            raise RuntimeError(f'{formalism} leftmost column test failed')

        # Rightmost Hessian column
        wave_forw = _perturb(guess, -1, +h)
        wave_back = _perturb(guess, -1, -h)
        _, _, grad_forw, _ = grape_xy(wave_forw, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        _, _, grad_back, _ = grape_xy(wave_back, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        grad_forw = np.squeeze(grad_forw[:, :, 0]).ravel(order='F')
        grad_back = np.squeeze(grad_back[:, :, 0]).ravel(order='F')
        hess_num = (grad_forw - grad_back) / (2 * h)
        if npnorm(hess_anl[:, -1] - hess_num, 1) < 1e-6 * npnorm(hess_num, 1):
            print(f'{formalism} rightmost column test passed')
        else:
            raise RuntimeError(f'{formalism} rightmost column test failed')

        # Middle Hessian column
        wave_forw = _perturb(guess, 2, +h)
        wave_back = _perturb(guess, 2, -h)
        _, _, grad_forw, _ = grape_xy(wave_forw, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        _, _, grad_back, _ = grape_xy(wave_back, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        grad_forw = np.squeeze(grad_forw[:, :, 0]).ravel(order='F')
        grad_back = np.squeeze(grad_back[:, :, 0]).ravel(order='F')
        hess_num = (grad_forw - grad_back) / (2 * h)
        if npnorm(hess_anl[:, 2] - hess_num, 1) < 1e-6 * npnorm(hess_num, 1):
            print(f'{formalism} middle column test passed')
        else:
            raise RuntimeError(f'{formalism} middle column test failed')


if __name__ == '__main__':
    dirdiff_6_rect()
