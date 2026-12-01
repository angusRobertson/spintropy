"""Tests for experiments/nmr_solids/dante.py. SCOPE31-PARTIAL

MATLAB has one numeric type, so dante.m's grumbler admits ``n_periods``, ``pulse_num`` and
``npoints`` written as ``2.0``, and the ``1:parameters.n_periods`` loops and
``parameters.npoints-1`` then run. dante.py's grumbler admits the same whole-number
floats, and its body must run them too: numpy's ``range`` and the step count of
``evolution()`` refuse a float.

The claims pinned here:

- **A whole-number float count gives exactly the integer count's answer.** Each of the
  three counts, as a float, a numpy float or a 0-d array, returns the same array as the
  int spelling, element for element.
- **The answer has the shape the sequence defines.** ``npoints`` points of the coil state.
- **The caller's parameters are left alone.** A float count is still a float afterwards.

Coverage: the three counts. The pulse and delay evolution is not pinned here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, dante, hamiltonian, state

COUNTS = {'n_periods': 2, 'pulse_num': 3, 'npoints': 8}


@pytest.fixture(scope='module')
def system():
    """One 1H in sphten-liouv with a Larmor offset, the background, and the unchanged parameters."""
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [1.0]}})
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    zero = sps.csc_matrix(H.shape)
    parameters = {
        'spins': ['1H'],
        'decouple': [],
        'spc_dim': 1,
        'rate': 1e3,
        'pulse_dur': 1e-6,
        'pulse_amp': 1e3,
        'sweep': 1e4,
        'rho0': state(spin_system, 'Lz', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
    }
    return spin_system, H, zero, parameters


def _run(system, **counts):
    """Run dante on a fresh copy of the parameters, with the given counts over the integer ones."""
    spin_system, H, zero, parameters = system
    parameters = dict(parameters, **dict(COUNTS, **counts))
    return np.asarray(dante(spin_system, parameters, H, zero, zero)), parameters


def test_an_integer_count_gives_the_defined_shape(system):
    fid, _ = _run(system)
    assert fid.shape == (COUNTS['npoints'],)


@pytest.mark.parametrize('name', sorted(COUNTS))
@pytest.mark.parametrize(
    'spell',
    [float, np.float64, lambda value: np.array(float(value)), np.int64],
    ids=['float', 'numpy-float', 'zero-d-float-array', 'numpy-int'],
)
def test_a_whole_number_float_count_gives_the_integer_answer(system, name, spell):
    reference, _ = _run(system)
    fid, _ = _run(system, **{name: spell(COUNTS[name])})
    np.testing.assert_array_equal(fid, reference)


def test_the_callers_counts_are_left_as_given(system):
    _, parameters = _run(system, **{name: float(value) for name, value in COUNTS.items()})
    assert all(isinstance(parameters[name], float) for name in COUNTS)


def test_a_fractional_count_is_still_refused(system):
    for name in COUNTS:
        with pytest.raises(ValueError, match=name):
            _run(system, **{name: COUNTS[name] + 0.5})
