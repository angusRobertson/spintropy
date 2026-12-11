"""Tests for experiments/imaging/dpfgse_suppress.py.

dpfgse_suppress.m checks ``rho0`` and ``coil`` with ``isnumeric``, which MATLAB answers true for a
sparse double, and ``imaging.m`` builds both as ``kron(phantom(:), sparse state)``. The dtype of
``np.asarray(x)`` cannot answer the question: for a scipy sparse matrix it is a 0-d object array, so a
check through it would refuse a sparse state or coil as "must be numeric".

The claims pinned here, run through the real ``imaging()`` context on a one-proton sample:

- **A sparse rho0 and a sparse coil are accepted**, and the FID is the dense FID: the sequence's own
  ``step`` and ``evolution`` take the sparse column.
- **What MATLAB calls non-numeric is still refused**: logical data, dense or sparse, and characters.

Coverage: the two numeric clauses and one run of the sequence.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, dpfgse_suppress, imaging, pulse_shape, state

NPTS = 12
PULSE_NSTEPS = 4


@pytest.fixture(scope='module')
def spin_system() -> dict:
    """One 1H in the spherical-tensor Liouville space formalism."""
    sys = {'magnet': 5.9, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [3.0]}}
    return basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})


def _parameters(spin_system: dict) -> dict:
    """The sequence's parameters at dpfgse_signal_suppress's values, on a small sample."""
    return {
        'spins': ['1H'],
        'decouple': [],
        'offset': 800,
        'sweep': 1200,
        'npoints': 6,
        'g_amp': [1e-3, 1.5e-3],
        'g_dur': 1e-3,
        'max_rank': 2,
        'rf_phi': 0,
        'rf_frq_list': 1220 * np.ones(PULSE_NSTEPS),
        'rf_amp_list': 2 * np.pi * 1700 * pulse_shape('gaussian', PULSE_NSTEPS),
        'rf_dur_list': (2e-3 / PULSE_NSTEPS) * np.ones(PULSE_NSTEPS),
        'dims': 0.30,
        'npts': NPTS,
        'deriv': ['period', 3],
        'rlx_ph': [],
        'rlx_op': [],
        'rho0_ph': [np.ones((NPTS, 1))],
        'rho0_st': [state(spin_system, 'Lz', '1H')],
        'coil_ph': [np.ones((NPTS, 1))],
        'coil_st': [state(spin_system, 'L+', '1H')],
        'u': np.zeros((NPTS, 1)),
        'diff': 0,
    }


def _fid(spin_system: dict, sparse_state: bool) -> np.ndarray:
    """Run the sequence through imaging(), handing rho0 and coil on as sparse columns when asked."""

    # A stand-in that hands the sequence its state and coil in the requested storage
    def sequence(spin_system, parameters, H, R, K, G, F):
        parameters = dict(parameters)
        if sparse_state:
            for name in ('rho0', 'coil'):
                parameters[name] = sps.csc_matrix(np.asarray(parameters[name]).reshape(-1, 1))
        return dpfgse_suppress(spin_system, parameters, H, R, K, G, F)

    return imaging(spin_system, sequence, _parameters(spin_system))


@pytest.fixture(scope='module')
def dense_fid(spin_system) -> np.ndarray:
    return _fid(spin_system, sparse_state=False)


def test_a_sparse_state_and_coil_are_accepted_and_give_the_dense_fid(spin_system, dense_fid):
    fid = _fid(spin_system, sparse_state=True)

    # The dense run carries signal, and the sparse run agrees with it to rounding
    scale = np.abs(dense_fid).max()
    assert np.isfinite(scale) and scale > 0
    np.testing.assert_allclose(np.ravel(fid), np.ravel(dense_fid), rtol=0, atol=1e-12 * scale)


@pytest.mark.parametrize('field', ['rho0', 'coil'])
@pytest.mark.parametrize(
    'value',
    [
        pytest.param(sps.csc_matrix(np.ones((3, 1), dtype=bool)), id='sparse-logical'),
        pytest.param(np.ones(3, dtype=bool), id='dense-logical'),
        pytest.param('abc', id='character'),
    ],
)
def test_what_matlab_calls_non_numeric_is_still_refused(spin_system, field, value):
    parameters = _parameters(spin_system)
    parameters['rho0'] = np.ones(3)
    parameters['coil'] = np.ones(3)
    parameters[field] = value
    matrix = sps.csc_matrix((3, 3))
    with pytest.raises(ValueError, match=f"parameters\\['{field}'\\] must be numeric"):
        dpfgse_suppress(spin_system, parameters, matrix, matrix, matrix, [matrix], matrix)


def test_a_sparse_state_and_coil_handed_to_imaging_give_matlabs_fid(spin_system):
    """MATLAB R2025b, dpfgse_suppress.m with sparse rho0 and coil: its sum of moduli and its second point, below."""
    parameters = _parameters(spin_system)

    # The caller's own states, as kron(sparse phantom, state), in place of the phantoms
    phantom = sps.csc_matrix(np.ones((NPTS, 1)))
    parameters['rho0'] = sps.kron(phantom, state(spin_system, 'Lz', '1H'), format='csc')
    parameters['coil'] = sps.kron(phantom, state(spin_system, 'L+', '1H'), format='csc')
    fid = np.ravel(imaging(spin_system, dpfgse_suppress, parameters))
    np.testing.assert_allclose(np.abs(fid).sum(), 11.983113804875236, rtol=1e-10)
    np.testing.assert_allclose(fid[1], 1.9522219228597444 - 0.42140244558433027j, rtol=1e-9)
