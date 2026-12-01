"""Tests for experiments/cpmg.py. SCOPE31-PARTIAL

MATLAB has one numeric type, so cpmg.m's grumbler admits ``nloops`` and ``npoints`` written
as ``10.0``, and ``1:parameters.nloops`` and ``parameters.npoints-1`` then run. cpmg's
grumbler admits the same whole-number floats, and its body must run them too: numpy's
``range`` and the step count of ``evolution()`` refuse a float.

The claims pinned here:

- **A whole-number float count gives exactly the integer count's answer.** Float, numpy
  float and 0-d array spellings of ``nloops`` and ``npoints`` return the same array as the
  int spelling, element for element.
- **The answer has the shape the sequence defines.** One half-echo of ``npoints`` points
  and ``nloops`` echoes of ``2*npoints`` points each, in one row for a single coil state.
- **The caller's parameters are left alone.** A float count is still a float afterwards.

Coverage: the loop and step counts. The pulses and the evolution are not pinned here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, cpmg, create, hamiltonian, operator, state

NLOOPS = 3
NPOINTS = 4


@pytest.fixture(scope='module')
def system():
    """One 1H in sphten-liouv with a Larmor offset, the background, and the unchanged parameters."""
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [1.0]}})
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    zero = sps.csc_matrix(H.shape)
    parameters = {
        'rho0': state(spin_system, 'L+', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
        'pulse_op': operator(spin_system, 'Lx', '1H'),
        'spc_dim': 1,
        'timestep': 1e-5,
    }
    return spin_system, H, zero, parameters


def _run(system, nloops, npoints):
    """Run cpmg on a fresh copy of the parameters."""
    spin_system, H, zero, parameters = system
    parameters = dict(parameters, nloops=nloops, npoints=npoints)
    return np.asarray(cpmg(spin_system, parameters, H, zero, zero)), parameters


def test_an_integer_count_gives_the_defined_shape(system):
    fid, _ = _run(system, NLOOPS, NPOINTS)
    assert fid.shape == (1, NPOINTS + NLOOPS * 2 * NPOINTS)


@pytest.mark.parametrize(
    'nloops, npoints',
    [
        pytest.param(float(NLOOPS), NPOINTS, id='float-nloops'),
        pytest.param(NLOOPS, float(NPOINTS), id='float-npoints'),
        pytest.param(float(NLOOPS), float(NPOINTS), id='both-float'),
        pytest.param(np.float64(NLOOPS), np.float64(NPOINTS), id='numpy-float'),
        pytest.param(np.array(float(NLOOPS)), np.array(float(NPOINTS)), id='zero-d-float-array'),
        pytest.param(np.int64(NLOOPS), np.int64(NPOINTS), id='numpy-int'),
    ],
)
def test_a_whole_number_float_count_gives_the_integer_answer(system, nloops, npoints):
    reference, _ = _run(system, NLOOPS, NPOINTS)
    fid, _ = _run(system, nloops, npoints)
    np.testing.assert_array_equal(fid, reference)


def test_the_callers_counts_are_left_as_given(system):
    _, parameters = _run(system, float(NLOOPS), float(NPOINTS))
    assert isinstance(parameters['nloops'], float)
    assert isinstance(parameters['npoints'], float)


def test_a_fractional_count_is_still_refused(system):
    with pytest.raises(ValueError, match='nloops'):
        _run(system, 2.5, NPOINTS)
    with pytest.raises(ValueError, match='npoints'):
        _run(system, NLOOPS, 3.5)


def test_the_caller_keeps_its_pulse_operator(system):
    """cpmg.m projects the pulse operator on its own copy of the structure."""
    spin_system, H, zero, shared = system
    parameters = dict(shared, nloops=NLOOPS, npoints=NPOINTS)
    before = dict(parameters)
    cpmg(spin_system, parameters, H, zero, zero)
    assert parameters.keys() == before.keys()
    assert parameters['pulse_op'] is before['pulse_op']
