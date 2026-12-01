"""
Tests Shinnar-Le Roux selective excitation pulse design. Syntax:

    test_slr_pulse()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks waveform units and shape, independent two-level
propagation, excitation profile selectivity, production-path shaped
pulse propagation, and representative input validation failures.

Translated from test_slr_pulse.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import scipy.linalg as sla

from spintropy import operator, shaped_pulse_xy, slr_pulse, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_slr_pulse():
    """an SLR waveform must produce the requested flip and a selective excitation profile."""

    # Define a representative selective excitation design
    npts = 64
    dur = 4e-3
    tbw = 4
    flip_angle = np.pi / 2
    pass_rip = 0.01
    stop_rip = 0.01

    # Generate the production waveform
    Cx, Cy, durs, amps, phis = slr_pulse(npts, dur, tbw, flip_angle, pass_rip, stop_rip)

    # Check the output dimensions and finiteness
    # DIV: 8a75258e5fe9665b221c6a
    test_true(
        'SLR output dimensions',
        Cx.shape == (npts,)
        and Cy.shape == (npts,)
        and durs.shape == (npts,)
        and amps.shape == (npts,)
        and phis.shape == (npts,),
        'all waveform outputs must be 1 x npts row vectors',
    )
    test_true(
        'SLR finite outputs',
        np.all(np.isfinite(np.concatenate([Cx, Cy, durs, amps, phis]))),
        'all generated waveform coordinates must be finite',
    )
    test_close(
        'SLR duration sum',
        np.sum(durs),
        dur,
        1e-15,
        1e-14,
        'uniform pulse slice durations must sum to the requested total duration',
    )

    # Check Cartesian and polar coordinate consistency
    test_close(
        'SLR polar X consistency',
        amps * np.cos(phis),
        Cx,
        1e-10,
        1e-14,
        'polar amplitude and phase must reproduce the Cartesian X control',
    )
    test_close(
        'SLR polar Y consistency',
        amps * np.sin(phis),
        Cy,
        1e-10,
        1e-14,
        'polar amplitude and phase must reproduce the Cartesian Y control',
    )

    # Build independent spin-half matrices
    Lx = np.array([[0, 1], [1, 0]]) / 2
    Ly = np.array([[0, -1j], [1j, 0]]) / 2
    Lz = np.array([[1, 0], [0, -1]]) / 2

    # Propagate the waveform directly at zero offset
    rho = Lz
    for slice_idx in range(npts):
        U = sla.expm(-1j * (Cx[slice_idx] * Lx + Cy[slice_idx] * Ly) * durs[slice_idx])
        rho = U @ rho @ U.conj().T

    # Check the requested flip and Spinach phase convention
    test_close(
        'SLR direct centre flip',
        rho,
        -Ly,
        1e-11,
        1e-11,
        'a positive-X pi/2 control under exp(-1i*H*t) rotates Lz to -Ly',
    )

    # Check an interior value of the documented flip-angle interval
    check_flip = np.pi / 6
    small_x, small_y, small_durs, _, _ = slr_pulse(npts, dur, tbw, check_flip, pass_rip, stop_rip)
    rho = Lz
    for slice_idx in range(npts):
        U = sla.expm(-1j * (small_x[slice_idx] * Lx + small_y[slice_idx] * Ly) * small_durs[slice_idx])
        rho = U @ rho @ U.conj().T
    flip_ref = np.cos(check_flip) * Lz - np.sin(check_flip) * Ly

    # The label carries num2str() of the flip fraction, which is five
    # significant figures for a number of this magnitude
    # DIV: 6db19eec17b366b11ca8b5
    test_close(
        f'SLR centre flip {check_flip / np.pi:.5g} pi',
        rho,
        flip_ref,
        1e-11,
        1e-11,
        'the beta-polynomial target must produce the documented interior flip',
    )

    # Build a dense independent Cayley-Klein frequency sweep
    freq_grid = np.linspace(-0.5, 0.5, 16385)
    transverse, longitudinal, unit_err = ck_profile(Cx, Cy, durs, freq_grid)

    # Reconstruct the documented transition edges independently
    beta_pass = np.sqrt(pass_rip / 2)
    beta_stop = stop_rip / np.sqrt(2)
    log_pass = np.log10(beta_pass)
    log_stop = np.log10(beta_stop)
    trans_measure = (5.309e-3 * log_pass**2 + 7.114e-2 * log_pass - 4.761e-1) * log_stop + (
        -2.66e-3 * log_pass**2 - 5.941e-1 * log_pass - 4.278e-1
    )
    pass_edge = (tbw - trans_measure) / (2 * npts)
    stop_edge = (tbw + trans_measure) / (2 * npts)
    pass_mask = np.abs(freq_grid) <= 0.8 * pass_edge
    stop_mask = np.abs(freq_grid) >= 1.2 * stop_edge

    # Check unitarity and the selective excitation profile
    test_true(
        'SLR Cayley-Klein unitarity',
        unit_err < 2e-12,
        'every frequency response must remain unitary throughout propagation',
    )
    test_true(
        'SLR passband excitation',
        np.nanmin(transverse[pass_mask]) > 0.99 and np.nanmax(np.abs(longitudinal[pass_mask])) < 0.10,
        'the interior passband must produce near-complete transverse excitation',
    )
    test_true(
        'SLR stopband suppression',
        np.nanmax(transverse[stop_mask]) < 0.03 and np.nanmax(np.abs(longitudinal[stop_mask] - 1)) < 1e-3,
        'the exterior stopband must retain longitudinal magnetisation',
    )

    # Check that a smaller flip is designed before the nonlinear inverse transform
    small_trans, small_long, small_unit = ck_profile(small_x, small_y, small_durs, freq_grid)
    test_true(
        'SLR small-flip unitarity',
        small_unit < 2e-12,
        'the smaller-flip frequency response must remain unitary',
    )
    test_true(
        'SLR small-flip passband',
        np.nanmax(np.abs(small_trans[pass_mask] - np.sin(check_flip))) < 0.025
        and np.nanmax(np.abs(small_long[pass_mask] - np.cos(check_flip))) < 0.015,
        'the smaller flip must retain its requested selective passband response',
    )
    test_true(
        'SLR small-flip stopband',
        np.nanmax(small_trans[stop_mask]) < 0.01 and np.nanmax(np.abs(small_long[stop_mask] - 1)) < 5e-5,
        'the smaller flip must retain stopband suppression',
    )

    # Build a one-proton Hilbert-space spin system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Apply the generated controls through the production shaped-pulse path
    # DIV: c9fa6081d2a5096dffc839
    Lx_op = operator(spin_system, 'Lx', 0)
    Ly_op = operator(spin_system, 'Ly', 0)
    Lz_state = state(spin_system, 'Lz', 0)
    Ly_state = state(spin_system, 'Ly', 0)
    rho_obs, _, _ = shaped_pulse_xy(spin_system, 0 * Lx_op, [Lx_op, Ly_op], [Cx, Cy], durs, Lz_state, 'expm-pwc')

    # Check production-path sign and units
    test_close(
        'SLR shaped-pulse centre flip',
        rho_obs,
        -Ly_state,
        1e-10,
        1e-10,
        'the generated rad/s controls and second durations must produce the requested flip',
    )

    # Check representative consistency failures
    test_true(
        'SLR odd sample count rejected',
        throws_with(lambda: slr_pulse(63, dur, tbw, flip_angle, pass_rip, stop_rip), 'even'),
        'the linear-phase design requires an even sample count',
    )
    test_true(
        'SLR nonpositive duration rejected',
        throws_with(lambda: slr_pulse(npts, 0, tbw, flip_angle, pass_rip, stop_rip), 'positive'),
        'pulse duration must be strictly positive',
    )
    test_true(
        'SLR invalid ripple rejected',
        throws_with(lambda: slr_pulse(npts, dur, tbw, flip_angle, 1, stop_rip), 'strictly between'),
        'ripple targets must lie strictly between zero and one',
    )
    test_true(
        'SLR excessive flip rejected',
        throws_with(lambda: slr_pulse(npts, dur, tbw, np.pi, pass_rip, stop_rip), 'pi/2'),
        'selective excitation flip angles must not exceed pi/2',
    )
    test_true(
        'SLR infeasible transition rejected',
        throws_with(lambda: slr_pulse(8, dur, 0.1, flip_angle, pass_rip, stop_rip), 'transition band'),
        'sampling and bandwidth must accommodate the requested transition',
    )


# Check that a function call throws an expected error
def throws_with(fun_handle: Callable[[], Any], message_text: str) -> bool:
    """Check that a function call throws an expected error."""

    # Catch every error class, and match the message text case-sensitively
    try:
        fun_handle()
        verdict = False
    except Exception as err:
        verdict = message_text in str(err)

    return verdict


# Evaluate a waveform with an independent Cayley-Klein propagator
def ck_profile(
    Cx: np.ndarray, Cy: np.ndarray, durs: np.ndarray, freq_grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Evaluate a waveform with an independent Cayley-Klein propagator."""

    # Convert the normalised frequency grid into offsets in rad/s
    offsets = 2 * np.pi * freq_grid / durs[0]

    # Start every offset from the identity Cayley-Klein pair
    alpha = np.ones(freq_grid.shape)
    beta = np.zeros(freq_grid.shape)
    unit_err = 0.0

    # Apply one piecewise-constant slice rotation at a time
    for slice_idx in range(Cx.size):
        # Rotation rate and its half-angle sinc, regularised at zero rate
        # DIV: 119c02be4b4da56e3b068f
        rot_rate = np.sqrt(Cx[slice_idx] ** 2 + Cy[slice_idx] ** 2 + offsets**2)
        with np.errstate(divide='ignore', invalid='ignore'):
            sine_term = np.sin(rot_rate * durs[slice_idx] / 2) / rot_rate
        sine_term[rot_rate == 0] = durs[slice_idx] / 2

        # Cayley-Klein parameters of this slice on its own
        step_alpha = np.cos(rot_rate * durs[slice_idx] / 2) - 1j * offsets * sine_term
        step_beta = -1j * (Cx[slice_idx] + 1j * Cy[slice_idx]) * sine_term

        # Compose the slice rotation onto the accumulated one
        old_alpha = alpha
        alpha = step_alpha * alpha - np.conj(step_beta) * beta
        beta = step_beta * old_alpha + np.conj(step_alpha) * beta

        # Track the worst departure from the unitarity constraint
        unit_err = max(unit_err, float(np.nanmax(np.abs(np.abs(alpha) ** 2 + np.abs(beta) ** 2 - 1))))

    # Convert the Cayley-Klein pair into magnetisation components
    transverse = np.abs(2 * np.conj(alpha) * beta)
    longitudinal = np.abs(alpha) ** 2 - np.abs(beta) ** 2

    return transverse, longitudinal, unit_err
