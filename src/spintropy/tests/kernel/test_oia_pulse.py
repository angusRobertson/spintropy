"""
Tests offset-independent adiabaticity pulses. Syntax:

    test_oia_pulse()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that oia_pulse() reproduces chirp_pulse() for a
constant amplitude function, that its numerically integrated fre-
quency sweeps match the closed-form sweeps in Table 1 of Tannus
and Garwood (JMR A 120, 133 (1996)), and that every amplitude
function from that table, as well as an arbitrary smooth one,
inverts a single spin to better than 98% at 17 offsets across
the central 80% of the sweep bandwidth and leaves it at least
90% longitudinal at offsets 30% beyond the sweep edges; the
transition bands are not tested.

Translated from test_oia_pulse.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps
import scipy.special as spspecial

from spintropy import chirp_pulse, mlinspace, oia_pulse, operator, shaped_pulse_xy, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_oia_pulse():
    """the frequency sweep that follows the squared amplitude must invert uniformly inside the bandwidth."""

    # Pulse parameters from the paper: 50 kHz sweep in 2 ms
    npts = 1000
    dur = 2e-3
    bwidth = 50e3

    # Constant amplitude must reproduce the square chirp
    Cx_oia, Cy_oia, _, _, _, _, _ = oia_pulse(npts, dur, bwidth, lambda tau: np.ones(np.shape(tau)))
    Cx_chirp, Cy_chirp, _, _, _, _, _ = chirp_pulse(npts, dur, bwidth, 0, 'smoothed')
    test_close(
        'square chirp coincidence',
        np.vstack([Cx_oia, Cy_oia]),
        np.vstack([Cx_chirp, Cy_chirp]),
        1e-9,
        1e-9,
        'a constant amplitude function must give the square envelope chirp of chirp_pulse()',
    )

    # Closed-form sweeps from Table 1 of the paper, 1% edge truncation
    # DIV: 0c73755376742c7705a6d5
    beta_hs = np.arccosh(1 / 0.01)
    beta_gs = np.sqrt(2 * np.log(100))
    beta_lz = 99
    am_funs = [
        lambda tau: 1 / np.cosh(beta_hs * tau),
        lambda tau: np.exp(-(beta_gs**2) * tau**2 / 2),
        lambda tau: 1 / (1 + beta_lz * tau**2),
        lambda tau: (1 + np.cos(np.pi * tau)) / 2,
    ]
    fm_funs = [
        lambda tau: np.tanh(beta_hs * tau) / np.tanh(beta_hs),
        lambda tau: spspecial.erf(beta_gs * tau) / spspecial.erf(beta_gs),
        lambda tau: (
            (tau / (1 + beta_lz * tau**2) + np.arctan(np.sqrt(beta_lz) * tau) / np.sqrt(beta_lz))
            / (1 / (1 + beta_lz) + np.arctan(np.sqrt(beta_lz)) / np.sqrt(beta_lz))
        ),
        lambda tau: tau + (4 / (3 * np.pi)) * np.sin(np.pi * tau) * (1 + np.cos(np.pi * tau) / 4),
    ]
    fm_names = ['HS', 'Gauss', 'Lorentz', 'Hanning']
    tau = mlinspace(-1, 1, 20001)
    for n in range(len(am_funs)):
        # DIV: 73e9b163376515c560e7df
        _, _, _, _, _, _, frqs = oia_pulse(np.size(tau), dur, bwidth, am_funs[n], cartesian_only=False)
        test_close(
            fm_names[n] + ' sweep closed form',
            2 * frqs / bwidth,
            fm_funs[n](tau),
            1e-6,
            1e-6,
            'the integral of the squared amplitude must match the analytical sweep in Table 1',
        )

    # Single proton in Liouville space
    sys: dict[str, Any] = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0.0]}
    bas: dict[str, Any] = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Operators and the initial state
    Lx = operator(spin_system, 'Lx', '1H')
    Ly = operator(spin_system, 'Ly', '1H')
    Lz = operator(spin_system, 'Lz', '1H')
    rho0 = state(spin_system, 'Lz', '1H')
    rho0 = rho0 / np.linalg.norm(local_full(rho0), 2)

    # Amplitude functions from Table 1 and an arbitrary smooth one
    am_funs = [
        lambda tau: 1 / (1 + 99 * tau**2),
        lambda tau: 1 / np.cosh(np.arccosh(1 / 0.01) * tau),
        lambda tau: np.exp(-np.log(100) * tau**2),
        lambda tau: (1 + np.cos(np.pi * tau)) / 2,
        lambda tau: 1 / np.cosh(np.arccosh(1 / 0.01) * tau**8),
        lambda tau: 1 - np.abs(np.sin(np.pi * tau / 2)) ** 40,
        lambda tau: (1 - tau**2) * (1.3 + np.sin(2 * tau)),
    ]
    am_names = ['Lorentz', 'HS', 'Gauss', 'Hanning', 'HS8', 'Sin40', 'hand drawn']

    # Offsets inside and outside the sweep bandwidth
    offs_in = mlinspace(-0.8, 0.8, 17) * bwidth / 2
    offs_out = np.array([-1.3, 1.3]) * bwidth / 2
    for n in range(len(am_funs)):
        # Make the pulse
        Cx, Cy, durs, _, _, _, _ = oia_pulse(npts, dur, bwidth, am_funs[n])

        # Inversion profile inside the bandwidth
        # DIV: 8ccdcb6425fd4d9b82171b
        mz_in = np.zeros(np.shape(offs_in))
        for k in range(np.size(offs_in)):
            rho, _, _ = shaped_pulse_xy(
                spin_system, 2 * np.pi * offs_in[k] * Lz, [Lx, Ly], [Cx, Cy], durs, rho0, 'expv-pwc'
            )
            mz_in[k] = np.real(local_full(rho0.conj().T @ rho).item())
        test_true(
            am_names[n] + ' inversion inside the bandwidth',
            np.all(mz_in < -0.98),
            'every offset inside 80% of the sweep must be inverted to better than 98%',
        )

        # Magnetisation outside the bandwidth
        mz_out = np.zeros(np.shape(offs_out))
        for k in range(np.size(offs_out)):
            rho, _, _ = shaped_pulse_xy(
                spin_system, 2 * np.pi * offs_out[k] * Lz, [Lx, Ly], [Cx, Cy], durs, rho0, 'expv-pwc'
            )
            mz_out[k] = np.real(local_full(rho0.conj().T @ rho).item())
        test_true(
            am_names[n] + ' no inversion outside the bandwidth',
            np.all(mz_out > 0.9),
            'offsets 30% beyond the sweep edge must retain at least 90% of the longitudinal magnetisation',
        )


def local_full(value: Any) -> np.ndarray:
    """MATLAB's full(): a dense array of a sparse or dense value.

    Parameters
    ----------
    value : scipy sparse matrix or array
        The product of a state and its overlap partner.

    Returns
    -------
    dense : np.ndarray
        The same values, densely stored.
    """

    # Sparse storage is expanded, anything else is read as an array
    if sps.issparse(value):
        return value.toarray()
    return np.asarray(value)
