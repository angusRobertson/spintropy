"""
Directional derivative test for the phase-modulated GRAPE
module, rectangles integrator.

Translated from dirdiff_4_rect.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    u.rasulov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import grape_phase, GrapeOutputs, optimcon
from spintropy.examples.fundamentals.derivative_tests.dirdiff_test_system import dirdiff_test_system


def dirdiff_4_rect():
    """GRAPE phase-modulated gradient test, rectangle integrator."""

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

        # Power levels, optimiser and integrator
        control['pwr_levels'] = 2 * np.pi * np.linspace(50e3, 70e3, 10)
        control['method'] = 'lbfgs'
        control['max_iter'] = 1000
        control['plotting'] = []
        control['integrator'] = 'rectangle'

        # Set the interval grid
        control['pulse_dt'] = 12.8e-6 * np.ones(5)
        control['amplitudes'] = np.ones(5)

        # Spinach housekeeping
        spin_system = optimcon(spin_system, control)

        # Random phases and finite diff increment
        guess = np.random.randn(1, 5) / 3
        h = np.finfo(float).eps ** (1 / 3)

        # Call GRAPE and request analytical gradient
        _, _, grad_anl, _ = grape_phase(guess, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        grad_anl = np.squeeze(grad_anl[:, :, 0])

        # Left waveform edge
        wave_forw = guess.copy()
        wave_forw.flat[0] = wave_forw.flat[0] + h
        wave_back = guess.copy()
        wave_back.flat[0] = wave_back.flat[0] - h
        _, fid_forw, _, _ = grape_phase(wave_forw, spin_system)
        _, fid_back, _, _ = grape_phase(wave_back, spin_system)
        grad_num = (fid_forw[0] - fid_back[0]) / (2 * h)
        if abs(grad_anl.flat[0] - grad_num) / abs(grad_num) < 1e-6:
            print(f'{formalism} left edge test passed')
        else:
            raise RuntimeError(f'{formalism} left edge test failed')

        # Right waveform edge
        wave_forw = guess.copy()
        wave_forw.flat[-1] = wave_forw.flat[-1] + h
        wave_back = guess.copy()
        wave_back.flat[-1] = wave_back.flat[-1] - h
        _, fid_forw, _, _ = grape_phase(wave_forw, spin_system)
        _, fid_back, _, _ = grape_phase(wave_back, spin_system)
        grad_num = (fid_forw[0] - fid_back[0]) / (2 * h)
        if abs(grad_anl.flat[-1] - grad_num) / abs(grad_num) < 1e-6:
            print(f'{formalism} right edge test passed')
        else:
            raise RuntimeError(f'{formalism} right edge test failed')

        # Waveform midpoint
        wave_forw = guess.copy()
        wave_forw.flat[2] = wave_forw.flat[2] + h
        wave_back = guess.copy()
        wave_back.flat[2] = wave_back.flat[2] - h
        _, fid_forw, _, _ = grape_phase(wave_forw, spin_system)
        _, fid_back, _, _ = grape_phase(wave_back, spin_system)
        grad_num = (fid_forw[0] - fid_back[0]) / (2 * h)
        if abs(grad_anl.flat[2] - grad_num) / abs(grad_num) < 1e-6:
            print(f'{formalism} midpoint test passed')
        else:
            raise RuntimeError(f'{formalism} midpoint test failed')


if __name__ == '__main__':
    dirdiff_4_rect()
