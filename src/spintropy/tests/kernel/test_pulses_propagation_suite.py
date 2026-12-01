"""
Tests pulse-coordinate and propagation helpers. Syntax:

    test_pulses_propagation_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks RF coordinate Hessian round-trips, Iserles generators,
Lie-step methods on a constant generator, and R-sequence phase/compiler
invariants.

Translated from test_pulses_propagation_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import (
    cartesian2polar,
    isergen,
    iserstep,
    operator,
    pauli,
    polar2cartesian,
    rseq_compiler,
    rsequence,
    state,
    step,
    num2str,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_pulses_propagation_suite():
    """pulse propagation helpers must preserve analytic coordinate and propagator identities."""

    # Choose non-zero amplitudes away from the polar singularity
    r = np.array([1.2, 2.3, 3.4])
    p = np.array([0.2, -0.7, 1.1])

    # Use f=sum(r.^2)=sum(x.^2+y.^2), whose Cartesian Hessian is exactly 2I
    Dr = 2 * r
    Dp = np.zeros(r.shape)
    Drr = 2 * np.eye(r.size)
    Drp = np.zeros((r.size, r.size))
    Dpr = np.zeros((r.size, r.size))
    Dpp = np.zeros((r.size, r.size))

    # Convert polar coordinates, gradients, and Hessians to Cartesian and back
    x, y, Dx, Dy, Dxx, Dxy, Dyx, Dyy = polar2cartesian(r, p, Dr, Dp, Drr, Drp, Dpr, Dpp)
    r_back, p_back, Dr_back, Dp_back, Drr_back, Drp_back, Dpr_back, Dpp_back = cartesian2polar(
        x, y, Dx, Dy, Dxx, Dxy, Dyx, Dyy
    )
    test_close(
        'polar-cartesian amplitude Hessian round-trip',
        r_back,
        r,
        1e-12,
        1e-12,
        'non-zero RF amplitudes survive polar-Cartesian coordinate round-trip',
    )
    test_close(
        'polar-cartesian phase Hessian round-trip',
        p_back,
        p,
        1e-12,
        1e-12,
        'RF phases away from branch cuts survive polar-Cartesian coordinate round-trip',
    )
    test_close(
        'polar-cartesian X gradient',
        Dx,
        2 * x,
        1e-12,
        1e-12,
        'the gradient of RF power with respect to X is 2X',
    )
    test_close(
        'polar-cartesian Y gradient',
        Dy,
        2 * y,
        1e-12,
        1e-12,
        'the gradient of RF power with respect to Y is 2Y',
    )
    test_close(
        'polar-cartesian Dxx Hessian',
        Dxx,
        2 * np.eye(r.size),
        1e-12,
        1e-12,
        'the X-X Hessian block of RF power is 2I',
    )
    test_close(
        'polar-cartesian Dyy Hessian',
        Dyy,
        2 * np.eye(r.size),
        1e-12,
        1e-12,
        'the Y-Y Hessian block of RF power is 2I',
    )
    test_close(
        'polar-cartesian Dxy Hessian',
        Dxy,
        np.zeros((r.size, r.size)),
        1e-12,
        1e-12,
        'the X-Y Hessian block of RF power is zero',
    )
    test_close(
        'polar-cartesian Dyx Hessian',
        Dyx,
        np.zeros((r.size, r.size)),
        1e-12,
        1e-12,
        'the Y-X Hessian block of RF power is zero',
    )
    test_close(
        'polar-cartesian amplitude-gradient round-trip',
        Dr_back,
        Dr,
        1e-10,
        1e-10,
        'amplitude gradients transform back by the chain rule',
    )
    test_close(
        'polar-cartesian phase-gradient round-trip',
        Dp_back,
        Dp,
        1e-10,
        1e-10,
        'phase gradients transform back by the chain rule',
    )
    test_close(
        'polar-cartesian Drr round-trip',
        Drr_back,
        Drr,
        1e-9,
        1e-9,
        'amplitude-amplitude Hessian blocks transform back by the second-order chain rule',
    )
    test_close(
        'polar-cartesian Drp round-trip',
        Drp_back,
        Drp,
        1e-9,
        1e-9,
        'amplitude-phase Hessian blocks transform back by the second-order chain rule',
    )
    test_close(
        'polar-cartesian Dpr round-trip',
        Dpr_back,
        Dpr,
        1e-9,
        1e-9,
        'phase-amplitude Hessian blocks transform back by the second-order chain rule',
    )
    test_close(
        'polar-cartesian Dpp round-trip',
        Dpp_back,
        Dpp,
        1e-9,
        1e-9,
        'phase-phase Hessian blocks transform back by the second-order chain rule',
    )

    # Check Iserles second-order and fourth-order product quadrature formulae
    HL = np.array([[0, 1], [1, 0]])
    HM = np.array([[0, -1j], [1j, 0]])
    HR = np.array([[1, 0], [0, -1]])
    dt = 0.125
    H_ref = (HL + HR) / 2 + (1j * dt / 6) * (HL @ HR - HR @ HL)
    test_close(
        'isergen second order',
        isergen(HL, None, HR, dt),
        H_ref,
        1e-15,
        1e-15,
        'second-order Iserles quadrature uses the endpoint average and commutator correction',
    )
    H_ref = (HL + 4 * HM + HR) / 6 + (1j * dt / 12) * (HL @ HR - HR @ HL)
    test_close(
        'isergen fourth order',
        isergen(HL, HM, HR, dt),
        H_ref,
        1e-15,
        1e-15,
        'fourth-order Iserles quadrature uses Simpson weights and a smaller commutator correction',
    )

    # Build a one-proton Hilbert-space spin system for Lie-step checks
    sys = {}
    sys['magnet'] = 0.0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0.0]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)
    # DIV: a4272efd77efcfbd4fa216
    L = operator(spin_system, 'Lx', 0)
    rho = state(spin_system, 'Lz', 0)
    dt = 0.25
    exact = step(spin_system, L, rho, dt)
    Lfun = lambda time, rho_in: L

    # Constant generators should reduce all low-order Lie methods to the exact exponential step
    methods = ['PWCL', 'LG2', 'LG4', 'RKMK4', 'LG4A']
    for n in range(len(methods)):
        rho_obs = iserstep(spin_system, [Lfun, 0, methods[n]], rho, dt)
        test_close(
            'iserstep constant ' + methods[n],
            rho_obs,
            exact,
            1e-12,
            1e-12,
            'a state-independent generator has no time-ordering correction beyond the exact step',
        )

    # Check R-sequence phase construction and nutation calibration
    phases, pulse_amp, pulse_dur = rsequence(1, 4, 1, 1, 1000, '180_pulse', 'homo_double_quantum_nucycle')
    # DIV: 825b8c04e4f7481eab93a5
    base = np.array([np.pi / 4, -np.pi / 4, np.pi / 4, -np.pi / 4])
    phase_ref = np.concatenate([base, -base])
    test_close(
        'rsequence phases',
        phases,
        phase_ref,
        1e-15,
        1e-15,
        'R4_1 phase alternation is +/-pi*nu/N and the nucycle appends the inverted block',
    )
    test_close(
        'rsequence pulse amplitude',
        pulse_amp,
        4000 * np.pi,
        1e-12,
        1e-12,
        'a 180-degree pulse over one quarter rotor period has nutation pi/duration',
    )
    # DIV: 44fc7b0ad4c993e0bdad2e
    test_close(
        'rsequence pulse duration',
        pulse_dur,
        np.array([1 / (4 * 1000)]),
        1e-15,
        1e-15,
        'the R element duration is n rotor periods divided by N blocks',
    )

    # Check R-sequence compiler indexing when the RF amplitude is zero
    S = pauli(2)
    Sx = S['x']
    Sy = S['y']
    P, T = rseq_compiler(spin_system, np.zeros((2, 2)), Sx, Sy, np.array([0.0, np.pi, 0.0]), 0, 0.1, '180_pulse')
    # DIV: 0be001356d755ac479cdf0
    test_close(
        'rseq_compiler index map',
        T,
        np.array([0, 1, 0]),
        1e-15,
        1e-15,
        'unique phases are compiled once and reused by their index map',
    )
    for n in range(len(P)):
        test_close(
            'rseq_compiler zero-amplitude propagator ' + num2str(n + 1),
            P[n],
            sps.eye(2, format='csc'),
            1e-15,
            1e-15,
            'with zero RF amplitude and zero drift each compiled propagator is the identity',
        )
