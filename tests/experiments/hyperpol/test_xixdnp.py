"""Tests for experiments/hyperpol/xixdnp.py. SCOPE31-PARTIAL

MATLAB numbers are doubles by default, so xixdnp.m's grumbler admits ``nloops`` written as
``80.0``, and ``zeros(1,nloops+1)`` and ``1:nloops`` then run. xixdnp()'s grumbler admits
the same whole-number floats, and its body must run them too: numpy's ``zeros`` and
``range`` refuse a float.

The claims pinned here, in the Hilbert space and the Liouville space loops alike:

- **A whole-number float loop count gives exactly the integer count's answer.** Float,
  numpy float and 0-d array spellings return the same contact curve as the int spelling,
  element for element.
- **The contact curve has one point more than the loops.** The first is the detection
  state's overlap with the initial state.
- **The caller's parameters are left alone.** A float count is still a float afterwards.

Coverage: the loop count. The pulse propagation is not pinned here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, hamiltonian, hdot, state, xixdnp

NLOOPS = 4


def _electron_proton_system(formalism):
    """An electron and a proton 3.5 angstrom apart, the background, and the unchanged parameters."""
    sys = {'magnet': 1.2142, 'isotopes': ['E', '1H'], 'output': 'hush'}
    inter = {
        'zeeman': {'scalar': [0.0, 0.0]},
        'coordinates': [np.array([0.0, 0.0, 0.0]), np.array([0.0, 3.5, 0.0])],
        'temperature': 80,
    }
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, {'formalism': formalism, 'approximation': 'none'})
    H, _ = hamiltonian(assume(spin_system, 'labframe'))
    zero = sps.csc_matrix(H.shape)
    parameters = {
        'coil': state(spin_system, 'Lz', '1H'),
        'rho0': state(spin_system, 'Lz', 'E'),
        'irr_powers': 1e6,
        'pulse_dur': 1e-8,
        'phase': 0.3,
    }
    return spin_system, H, zero, parameters


@pytest.fixture(scope='module', params=['zeeman-hilb', 'sphten-liouv'])
def system(request):
    return _electron_proton_system(request.param)


def _run(system, nloops):
    """Run xixdnp on a fresh copy of the parameters."""
    spin_system, H, zero, parameters = system
    parameters = dict(parameters, nloops=nloops)
    return np.asarray(xixdnp(spin_system, parameters, H, zero, zero)), parameters


def test_the_contact_curve_has_one_point_more_than_the_loops(system):
    curve, parameters = _run(system, NLOOPS)
    assert curve.shape == (NLOOPS + 1,)
    assert curve[0] == hdot(parameters['coil'], parameters['rho0'])


@pytest.mark.parametrize(
    'nloops',
    [
        pytest.param(float(NLOOPS), id='float'),
        pytest.param(np.float64(NLOOPS), id='numpy-float'),
        pytest.param(np.array(float(NLOOPS)), id='zero-d-float-array'),
        pytest.param(np.int64(NLOOPS), id='numpy-int'),
    ],
)
def test_a_whole_number_float_loop_count_gives_the_integer_answer(system, nloops):
    reference, _ = _run(system, NLOOPS)
    curve, _ = _run(system, nloops)
    np.testing.assert_array_equal(curve, reference)


def test_the_callers_loop_count_is_left_as_given(system):
    _, parameters = _run(system, float(NLOOPS))
    assert isinstance(parameters['nloops'], float)


def test_a_fractional_loop_count_is_still_refused(system):
    with pytest.raises(ValueError, match='nloops'):
        _run(system, NLOOPS + 0.5)
