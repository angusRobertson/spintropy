"""Tests for experiments/hyperpol/topdnp.py. SCOPE31-PARTIAL

MATLAB numbers are doubles by default, so topdnp.m's grumbler admits ``nloops`` written as
``300.0``, and ``zeros(1,nloops+1)`` and ``1:nloops`` then run. topdnp()'s grumbler admits
the same whole-number floats, and its body must run them too: numpy's ``zeros`` and
``range`` refuse a float.

The claims pinned here, in the Hilbert space and the Liouville space loops alike:

- **A whole-number float loop count gives exactly the integer count's answer.** Float,
  numpy float and 0-d array spellings return the same contact curve as the int spelling,
  element for element.
- **The contact curve has one point more than the loops.** The first is the detection
  state's overlap with the initial state.
- **The caller's parameters are left alone.** A float count is still a float afterwards.

Coverage: the loop count. The pulse and delay propagation is not pinned here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from _device_standin import device_step, install_device_backend
from spintropy import assume, basis, create, hamiltonian, hdot, state, topdnp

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
        'delay_dur': 2e-8,
    }
    return spin_system, H, zero, parameters


@pytest.fixture(scope='module', params=['zeeman-hilb', 'sphten-liouv'])
def system(request):
    return _electron_proton_system(request.param)


def _run(system, nloops):
    """Run topdnp on a fresh copy of the parameters."""
    spin_system, H, zero, parameters = system
    parameters = dict(parameters, nloops=nloops)
    return np.asarray(topdnp(spin_system, parameters, H, zero, zero)), parameters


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


def test_a_device_state_gives_the_host_contact_curve(system, monkeypatch):
    """In the Liouville-space loop `step()` returns a device state, `hdot` returns a device 0-d, as `hdot.m` returns
    a gpuArray, and the store into the host curve gathers it. NumPy takes a device 0-d into a host slot through its
    scalar conversion, as it takes CuPy's, so the gather is explicit rather than needed; the curve must equal the
    host curve exactly."""
    import spintropy.experiments.hyperpol.topdnp as topdnp_module

    host, _ = _run(system, 3)
    install_device_backend(monkeypatch)
    monkeypatch.setattr(topdnp_module, 'step', device_step(topdnp_module.step))
    device, _ = _run(system, 3)
    assert type(device) is np.ndarray
    np.testing.assert_array_equal(device, host)
