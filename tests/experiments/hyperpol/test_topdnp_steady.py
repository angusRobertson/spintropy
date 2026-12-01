"""Tests for experiments/hyperpol/topdnp_steady.py: the header's account of nloops is what the checks do.

The reference's header documents nloops as a positive count of TOP DNP blocks, of which a power of two is
only marginally faster. These tests hold topdnp_steady()'s header and its validation to that sentence.

Coverage: PARTIAL -- this pins the nloops entry of the header and the nloops clause of the validation. The
simulation itself is run by the examples that call this function, not here.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

topdnp_module = importlib.import_module('spintropy.experiments.hyperpol.topdnp_steady')

NLOOPS_MESSAGE = 'must be a positive integer'


def _parameters(nloops):
    """A parameter set the validation accepts, with the block count under test."""
    return {
        'irr_powers': 1e6,
        'coil': np.ones((4, 1)),
        'pulse_dur': 1e-8,
        'delay_dur': 1e-8,
        'nloops': nloops,
        'shot_spacing': 1e-3,
        'addshift': 0.0,
        'el_offs': np.array([0.0]),
    }


def _validate(nloops):
    """Run the validation on four-dimensional operands."""
    operand = np.zeros((4, 4))
    topdnp_module._grumble(_parameters(nloops), operand, operand, operand)


def test_the_header_documents_nloops_as_the_reference_does():
    """The header once said XiX/TPPM blocks and a power of two that nothing requires."""
    header = ' '.join(topdnp_module.__doc__.split())
    assert 'number of TOP DNP blocks, a positive integer; powers of 2 are marginally faster' in header
    assert 'XiX/TPPM' not in header
    assert 'must be an integer power' not in header


@pytest.mark.parametrize('nloops', [1, 2, 3, 7, 12, 3.0])
def test_a_count_that_is_no_power_of_two_is_accepted(nloops):
    """Any positive whole number passes, as the sentence says, a whole float among them."""
    _validate(nloops)


@pytest.mark.parametrize('nloops', [0, -1, 1.5, 2 + 0j, np.array([1, 2])])
def test_anything_else_is_refused(nloops):
    """Zero, a negative, a fraction, a complex and a vector are not a positive integer."""
    with pytest.raises(ValueError, match=NLOOPS_MESSAGE):
        _validate(nloops)
