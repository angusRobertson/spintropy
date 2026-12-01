"""Tests for experiments/nmr_solids/fslghetcor.py: the column helper and what the validation refuses.

The reference fills each column of its host trajectory buffers by assignment, whatever form the state is in.
fslghetcor.py goes through a helper that must give one flat column for every host form a state can take. The refusals
below are the reference's clauses, in fslghetcor.py's spelling of parameters['x'].

Coverage: PARTIAL -- the helper and the validation. The simulation is run by the example that calls this function, not
here.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import scipy.sparse as sps

fslghetcor_module = importlib.import_module('spintropy.experiments.nmr_solids.fslghetcor')

STATE = np.array([1 + 2j, 0, 3j, 0, 0, -1, 2], dtype=complex)


def _spin_system():
    """The two entries of a spin system that the validation reads."""
    return {'bas': {'formalism': 'sphten-liouv'}, 'comp': {'isotopes': ['1H', '13C']}}


def _parameters():
    """A parameter set the validation accepts."""
    return {
        'hi_pwr': 1e5,
        'cp_pwr': [5e4, 5e4],
        'cp_dur': 1e-3,
        'offset': [0.0, 0.0],
        'nblocks': 1,
        'spc_dim': 1,
        'rho0': np.ones((4, 1)),
        'coil': np.ones((4, 1)),
        'sweep': [1e4, 1e4],
        'spins': ['1H', '13C'],
        'npoints': [4, 4],
    }


def _validate(spin_system, parameters):
    """Run the validation on four-dimensional operands."""
    operand = np.zeros((4, 4))
    fslghetcor_module._grumble(spin_system, parameters, operand, operand, operand)


@pytest.mark.parametrize(
    'state',
    [STATE.reshape(-1, 1), sps.csc_matrix(STATE.reshape(-1, 1)), STATE],
    ids=['dense column', 'sparse column', 'one-dimensional'],
)
def test_every_host_form_gives_the_same_flat_column(state):
    column = fslghetcor_module._to_col(state)
    assert column.shape == (7,)
    assert column.dtype == complex
    np.testing.assert_array_equal(column, STATE)


def test_the_parameter_set_of_these_tests_is_accepted():
    _validate(_spin_system(), _parameters())


def test_only_sphten_liouv_is_accepted():
    spin_system = _spin_system()
    spin_system['bas']['formalism'] = 'zeeman-liouv'
    with pytest.raises(ValueError, match='only available for sphten-liouv'):
        _validate(spin_system, _parameters())


@pytest.mark.parametrize(
    'name, value, message',
    [
        ('hi_pwr', 0.0, 'must be a positive real scalar'),
        ('cp_pwr', [5e4], 'must be a two-element vector of positive real numbers'),
        ('cp_dur', 1e-3 + 0j, 'must be a positive real scalar'),
        ('offset', [0.0], 'must be a two-element vector of real numbers'),
        ('nblocks', 1.5, 'must be a positive integer'),
        ('spc_dim', 0, 'should be a positive integer'),
        ('sweep', [1e4, -1e4], 'must be a two-element vector of positive real numbers'),
        ('npoints', [4, 4.5], 'must be a two-element vector of positive integers'),
        ('spins', ['1H'], 'should have exactly two elements'),
        ('spins', ['1H', 13], 'must be strings'),
        ('spins', ['1H', '15N'], 'not present in the system'),
    ],
)
def test_a_value_the_reference_refuses_is_refused(name, value, message):
    parameters = _parameters()
    parameters[name] = value
    with pytest.raises(ValueError, match=message):
        _validate(_spin_system(), parameters)


@pytest.mark.parametrize('name', sorted(_parameters()))
def test_each_parameter_is_required(name):
    parameters = _parameters()
    del parameters[name]
    with pytest.raises(ValueError, match='specified in'):
        _validate(_spin_system(), parameters)
