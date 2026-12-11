"""
Tests switch-aware periodic Fourier Laplacians. Syntax:

    test_fourlap_poly()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test runs Laplacian, adjoint, Nyquist, and diffusion checks.

Translated from test_fourlap_poly.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import Polyadic, fourlap, fourlap_poly, step
from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose as poly_ctranspose
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_fourlap_poly() -> None:
    """Periodic Laplacian actions must preserve the original explicit operator."""

    # Exercise unequal periods and odd/even axes in one to three dimensions
    spin_system: dict[str, Any] = {'sys': {}}
    for points in [1, 8, 9, [4, 5], [3, 4, 5]]:
        periods = 2 + np.arange(1, np.size(points) + 1)
        reference = fourlap(points, periods)
        nvoxels = int(np.prod(points))
        spin_system['sys']['enable'] = []
        explicit = fourlap_poly(spin_system, points, periods)
        test_close(
            'disabled route',
            explicit,
            reference,
            0,
            0,
            'the switch-aware disabled route calls the original fourlap',
        )
        spin_system['sys']['enable'] = ['polyadic']
        implicit = fourlap_poly(spin_system, points, periods)
        rhs = np.reshape(
            np.sin(np.arange(1, 2 * nvoxels + 1)) + 1j * np.cos(np.arange(1, 2 * nvoxels + 1)),
            (nvoxels, 2),
            order='F',
        )
        test_close(
            'Laplacian action',
            implicit @ rhs,
            reference @ rhs,
            1e-10,
            1e-11,
            'every axis uses its physical period and tensor ordering',
        )
        # DIV: d7ff8b93934e62da12ddb0
        test_close(
            'Laplacian adjoint',
            local_ctranspose(implicit) @ rhs,
            reference.conj().T @ rhs,
            1e-10,
            1e-11,
            'the spectral Laplacian is Hermitian',
        )
        test_close(
            'constant mode',
            implicit @ np.ones((nvoxels, 1)),
            np.zeros((nvoxels, 1)),
            1e-10,
            1e-11,
            'constants have zero periodic Laplacian',
        )

        # Check composed dissipative propagation against an explicit exponential
        spin_system['sys']['disable'] = []
        spin_system['sys']['output'] = 'hush'
        spin_system['bas'] = {}
        spin_system['bas']['formalism'] = 'zeeman-liouv'
        spin_system['tols'] = {}
        spin_system['tols']['prop_chop'] = 1e-12
        spin_system['tols']['small_matrix'] = 200
        spin_system['tols']['dense_matrix'] = 0.5
        observed = step(spin_system, 1j * implicit, rhs, 0.01)
        test_close(
            'diffusion propagation',
            observed,
            sla.expm(0.01 * local_full(reference)) @ rhs,
            1e-10,
            1e-10,
            'the implicit Laplacian retains diffusion decay',
        )

    # Preserve the even-grid second derivative of the Nyquist mode
    spin_system['sys']['enable'] = ['polyadic']
    nyquist = ((-1.0) ** np.arange(8)).reshape(-1, 1)
    implicit = fourlap_poly(spin_system, 8, 2 * np.pi)
    test_close(
        'Nyquist second derivative',
        implicit @ nyquist,
        -16 * nyquist,
        1e-12,
        1e-12,
        'the second derivative retains the Nyquist eigenvalue',
    )


# MATLAB's ' of a polyadic or of a matrix
def local_ctranspose(value: Any) -> Any:
    """The conjugate transpose of a polyadic or a matrix, as MATLAB's ' dispatches on class."""

    # A polyadic answers through its own method, a matrix through numpy's
    if isinstance(value, Polyadic):
        return poly_ctranspose(value)
    return value.conj().T


# MATLAB's full() of a dense or sparse matrix
def local_full(value: Any) -> np.ndarray:
    """A dense or sparse matrix as a dense array."""

    # A sparse matrix opens, a dense one is taken as it is
    if sps.issparse(value):
        return value.toarray()
    return np.asarray(value)
