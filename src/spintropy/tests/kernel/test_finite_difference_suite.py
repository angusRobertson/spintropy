"""
Tests finite-difference and spectral differentiation helpers. Syntax:

    test_finite_difference_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks finite-difference weights, finite-difference matrices,
Fourier differentiation, Laplacians, FFT differentiation kernels,
pseudomodulation, and matrix-exponential directional derivatives
against exact simple cases.

Translated from test_finite_difference_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from spintropy import (
    dirdiff,
    fdkup,
    fdlap,
    fdmat,
    fdvec,
    fdweights,
    fftdiff,
    fourdif,
    fourlap,
    pseudomodulation,
    sgolaydiff,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_finite_difference_suite():
    """differentiation and pseudomodulation helpers must reproduce exact limiting cases."""

    # Three-point centred finite-difference weights at zero are exact and familiar
    w = fdweights(0, np.array([-1, 0, 1]), 2)
    test_close(
        'fdweights interpolation',
        w[0, :],
        np.array([0, 1, 0]),
        1e-14,
        1e-14,
        'zeroth-order finite-difference weights interpolate the centre point',
    )
    test_close(
        'fdweights first derivative',
        w[1, :],
        np.array([-1 / 2, 0, 1 / 2]),
        1e-14,
        1e-14,
        'three-point centred first derivative is [-1/2,0,1/2]',
    )
    test_close(
        'fdweights second derivative',
        w[2, :],
        np.array([1, -2, 1]),
        1e-14,
        1e-14,
        'three-point centred second derivative is [1,-2,1]',
    )

    # Five-point wall finite-difference matrix differentiates quadratics exactly on a unit grid
    # DIV: 158f9e54b49346dfab4af7
    x = np.arange(1, 8, dtype=float)
    f = x**2
    D = fdmat(7, 5, 1, 'wall')
    test_close(
        'fdmat wall quadratic derivative',
        D @ f,
        2 * x,
        1e-12,
        1e-12,
        'finite-difference matrix with sufficient stencil differentiates x^2 exactly on a unit grid',
    )
    test_close(
        'fdvec quadratic derivative',
        fdvec(f, 5, 1),
        2 * x,
        1e-12,
        1e-12,
        'fdvec applies the same finite-difference derivative to a vector',
    )

    # Savitzky-Golay differentiation recovers a cubic exactly on a uniform grid
    xg = np.arange(-5, 6, dtype=float)
    f = 2 * xg**3 - xg**2 + 3 * xg - 1
    df = 6 * xg**2 - 2 * xg + 3
    sg_der = sgolaydiff(f, 1, 7, 3)
    test_close(
        'sgolaydiff cubic derivative',
        sg_der,
        df,
        1e-12,
        1e-12,
        'local cubic least-squares differentiation must recover the exact cubic derivative',
    )

    # Matrix signal columns must be processed independently
    sg_mat = sgolaydiff(np.column_stack([f, 2 * f]), 1, 7, 3)
    test_close(
        'sgolaydiff matrix derivative',
        sg_mat,
        np.column_stack([df, 2 * df]),
        1e-12,
        1e-12,
        'local least-squares differentiation must process matrix columns independently',
    )

    # Savitzky-Golay differentiation requires samples down the rows
    # DIV: 247c49d2a95eac00a2f30c
    try:
        sgolaydiff(f.reshape(1, -1), 1, 7, 3)
        raise RuntimeError('FAILED: sgolaydiff() accepted a row-vector signal.')
    except Exception as err:
        test_true(
            'sgolaydiff row rejection',
            'sample rows' in str(err),
            'sgolaydiff() must reject inputs without enough sample rows',
        )

    # Savitzky-Golay differentiation requires an odd window length
    try:
        sgolaydiff(f, 1, 6, 3)
        raise RuntimeError('FAILED: sgolaydiff() accepted an even window length.')
    except Exception as err:
        test_true(
            'sgolaydiff odd window',
            'npoints must be an odd integer' in str(err),
            'sgolaydiff() must reject even local least-squares windows',
        )

    # Savitzky-Golay differentiation suppresses deterministic high-frequency noise
    grid = np.arange(0, 101, dtype=float) * (2 * np.pi / 100)
    clean = np.sin(grid)
    noisy = clean + 0.03 * np.sin(37 * grid) + 0.02 * np.cos(29 * grid)
    raw_der = fdvec(noisy, 3, 1) / (grid[1] - grid[0])
    sg_der = sgolaydiff(noisy, 1, 15, 3) / (grid[1] - grid[0])
    raw_err = np.linalg.norm(raw_der - np.cos(grid), 2)
    sg_err = np.linalg.norm(sg_der - np.cos(grid), 2)
    test_true(
        'sgolaydiff noise suppression',
        sg_err < raw_err,
        'local least-squares differentiation should reduce high-frequency noise amplification',
    )

    # Periodic finite-difference and Laplacian matrices annihilate constants
    Dp = fdmat(8, 5, 1, 'pbc')
    test_close(
        'fdmat pbc constant derivative',
        Dp @ np.ones(8),
        np.zeros(8),
        1e-14,
        1e-14,
        'periodic first derivative of a constant is zero',
    )
    Lfd = fdlap(np.array([5, 4]), np.array([1, 2]), 3)
    test_close(
        'fdlap constant',
        Lfd @ np.ones(20),
        np.zeros(20),
        1e-12,
        1e-12,
        'periodic finite-difference Laplacian annihilates constants in multiple dimensions',
    )
    Kfd = fdkup(np.array([4, 4, 4]), np.array([4, 4, 4]), np.eye(3), 3)
    L3 = fdlap(np.array([4, 4, 4]), np.array([4, 4, 4]), 3)
    test_close(
        'fdkup isotropic identity',
        Kfd,
        -L3 / 3,
        1e-13,
        1e-13,
        'with an isotropic tensor, fdkup is minus one third of the finite-difference Laplacian',
    )

    # Fourier spectral differentiation is exact for a represented sine wave
    spin_system: dict = {'sys': {}}
    spin_system['sys']['enable'] = []
    N = 16
    grid, D1 = fourdif(spin_system, N, 1)
    _, D2 = fourdif(spin_system, N, 2)
    s = np.sin(grid)
    test_close(
        'fourdif first derivative',
        D1 @ s,
        np.cos(grid),
        1e-12,
        1e-12,
        'Fourier differentiation exactly differentiates sin(x) to cos(x) on the spectral grid',
    )
    test_close(
        'fourdif second derivative',
        D2 @ s,
        -np.sin(grid),
        1e-12,
        1e-12,
        'second Fourier differentiation exactly differentiates sin(x) to -sin(x)',
    )
    Lf = fourlap(N, 2 * np.pi)
    test_close(
        'fourlap sine eigenfunction',
        Lf @ s,
        -s,
        1e-12,
        1e-12,
        'sin(x) is a Laplacian eigenfunction with eigenvalue -1 on a 2*pi periodic interval',
    )

    # FFT differentiation kernel must reproduce the same spectral derivative
    # DIV: 090f9ffabcd5e512daae61
    kern = fftdiff(1, N, 2 * np.pi / N)
    kern = kern.ravel(order='F')
    test_close(
        'fftdiff sine derivative',
        np.real(np.fft.ifft(np.fft.fft(s) * kern)),
        np.cos(grid),
        1e-12,
        1e-12,
        'fftdiff kernel differentiates periodic signals through Fourier multipliers',
    )

    # Pseudomodulation zeroth harmonic with zero amplitude is the input spectrum
    pm_field = np.arange(0, 32, dtype=float) * (2 * np.pi / 32)
    pm_spec = np.column_stack([np.sin(2 * pm_field), np.cos(3 * pm_field)])
    pm_zero = pseudomodulation(pm_field, pm_spec, 0, 0)
    test_close(
        'pseudomodulation zero amplitude',
        pm_zero,
        pm_spec,
        1e-14,
        1e-14,
        'zero-amplitude zeroth harmonic must return the input spectrum',
    )

    # Pseudomodulation first harmonic tends to half the modulation amplitude times the derivative
    pm_amp = 1e-4
    pm_first = pseudomodulation(pm_field, np.sin(2 * pm_field), pm_amp, 1)
    pm_first_ref = pm_amp * np.cos(2 * pm_field)
    test_close(
        'pseudomodulation first derivative limit',
        pm_first,
        pm_first_ref,
        1e-9,
        1e-12,
        'small-amplitude first harmonic must match the Hyde derivative limit',
    )

    # Pseudomodulation second harmonic tends to minus one sixteenth of amplitude squared times the second derivative
    pm_second = pseudomodulation(pm_field, np.sin(2 * pm_field), pm_amp, 2)
    pm_second_ref = (pm_amp**2 / 4) * np.sin(2 * pm_field)
    test_close(
        'pseudomodulation second derivative limit',
        pm_second,
        pm_second_ref,
        1e-13,
        1e-14,
        'small-amplitude second harmonic must match the Hyde derivative limit',
    )

    # Pseudomodulation requires spectra down the rows
    try:
        pseudomodulation(pm_field, pm_spec.T, pm_amp, 1)
        raise RuntimeError('FAILED: pseudomodulation() accepted spectra across columns.')
    except Exception as err:
        test_true(
            'pseudomodulation row convention',
            'same number of rows' in str(err),
            'pseudomodulation() must follow the sgolaydiff() row convention',
        )

    # Pseudomodulation requires a column field axis
    # DIV: 80ce5473ca5e05cf4ff70d
    try:
        pseudomodulation(pm_field.reshape(1, -1), pm_spec, pm_amp, 1)
        raise RuntimeError('FAILED: pseudomodulation() accepted a row-vector field axis.')
    except Exception as err:
        test_true(
            'pseudomodulation field convention',
            'column vector' in str(err),
            'pseudomodulation() must require a column field axis',
        )

    # Directional derivative of a commuting matrix exponential has a closed form
    spin_system['sys']['output'] = 'hush'
    spin_system['sys']['enable'] = []
    spin_system['sys']['disable'] = []
    spin_system['tols'] = {}
    spin_system['tols']['small_matrix'] = 10
    spin_system['tols']['prop_chop'] = 1e-14
    A = np.diag([1.0, 2.0])
    B = np.diag([3.0, 4.0])
    Tstep = 0.125
    D = dirdiff(spin_system, A, B, Tstep, 2)
    P = sla.expm(-1j * A * Tstep)
    dP = (-1j * Tstep) * (B @ P)
    test_close(
        'dirdiff propagator',
        D[0],
        P,
        1e-14,
        1e-14,
        'zeroth directional derivative is the unperturbed propagator',
    )
    test_close(
        'dirdiff commuting derivative',
        D[1],
        dP,
        1e-14,
        1e-14,
        'for commuting A and B, the first derivative is -i*T*B*exp(-i*A*T)',
    )
