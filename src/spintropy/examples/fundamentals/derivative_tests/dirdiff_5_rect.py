"""
GRAPE Hessian internal consistency test: Newton
against Goodwin algorithm.

Translated from dirdiff_5_rect.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    david.goodwin@inano.au.dk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.linalg import norm as npnorm

from spintropy import grape_phase, grape_xy, GrapeOutputs, optimcon
from spintropy.examples.fundamentals.derivative_tests.dirdiff_test_system import dirdiff_test_system


def dirdiff_5_rect():
    """GRAPE Hessian internal consistency test: Newton vs Goodwin."""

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

        # Power levels, integrator and time interval grid
        control['pwr_levels'] = 2 * np.pi * np.linspace(50e3, 70e3, 10)
        control['max_iter'] = 1000
        control['plotting'] = []
        control['integrator'] = 'rectangle'
        control['pulse_dt'] = 12.8e-6 * np.ones(5)

        # Pick initial guess, phase-modulated GRAPE
        control['amplitudes'] = np.ones(5)
        guess_ph = np.random.randn(1, 5) / 3

        # Get Newton Hessian
        control['method'] = 'newton'
        spin_system = optimcon(spin_system, control)
        _, _, _, newton_hess_ph = grape_phase(guess_ph, spin_system, n_outputs=GrapeOutputs.HESSIAN)

        # Get Goodwin Hessian
        control['method'] = 'goodwin'
        spin_system = optimcon(spin_system, control)
        _, _, _, goodwin_hess_ph = grape_phase(guess_ph, spin_system, n_outputs=GrapeOutputs.HESSIAN)

        # Pick initial guess, XY-modulated GRAPE
        guess_xy = np.random.randn(2, 5) / 3

        # Get Newton Hessian
        control['method'] = 'newton'
        spin_system = optimcon(spin_system, control)
        _, _, _, newton_hess_xy = grape_xy(guess_xy, spin_system, n_outputs=GrapeOutputs.HESSIAN)

        # Get Goodwin Hessian
        control['method'] = 'goodwin'
        spin_system = optimcon(spin_system, control)
        _, _, _, goodwin_hess_xy = grape_xy(guess_xy, spin_system, n_outputs=GrapeOutputs.HESSIAN)

        # Run the comparisons
        newton_ph_flat = newton_hess_ph.ravel()
        goodwin_ph_flat = goodwin_hess_ph.ravel()
        if npnorm(newton_ph_flat - goodwin_ph_flat, 1) > 1e-6 * npnorm(newton_ph_flat, 1):
            raise RuntimeError(f'{formalism} phase Hessian internal consistency test failed.')
        else:
            print(f'{formalism} phase Hessian internal consistency test passed.')

        newton_xy_flat = newton_hess_xy.ravel()
        goodwin_xy_flat = goodwin_hess_xy.ravel()
        if npnorm(newton_xy_flat - goodwin_xy_flat, 1) > 1e-6 * npnorm(newton_xy_flat, 1):
            raise RuntimeError(f'{formalism} Cartesian Hessian internal consistency test failed.')
        else:
            print(f'{formalism} Cartesian Hessian internal consistency test passed.')


if __name__ == '__main__':
    dirdiff_5_rect()
