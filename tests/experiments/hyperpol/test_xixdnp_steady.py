"""Tests for experiments/hyperpol/xixdnp_steady.py: nloops is a positive count that need not be a power of two.

The reference raises the block propagator to nloops with ppower, and its header says only that a power of two is
faster. These tests hold xixdnp_steady()'s validation and its call to that.

Coverage: PARTIAL -- the nloops clause of the validation. The simulation itself is run by the examples that call this
function, not here.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

xixdnp_module = importlib.import_module('spintropy.experiments.hyperpol.xixdnp_steady')

NLOOPS_MESSAGE = 'must be a positive integer'


def _parameters(nloops):
    """A parameter set the validation accepts, with the block count under test."""
    return {
        'irr_powers': 1e6,
        'coil': np.ones((4, 1)),
        'pulse_dur': 1e-8,
        'phase': np.pi,
        'nloops': nloops,
        'shot_spacing': 1e-3,
        'addshift': 0.0,
        'el_offs': np.array([0.0]),
    }


def _validate(nloops):
    """Run the validation on four-dimensional operands."""
    operand = np.zeros((4, 4))
    xixdnp_module._grumble(_parameters(nloops), operand, operand, operand)


@pytest.mark.parametrize('nloops', [1, 2, 3, 7, 12, 3.0])
def test_a_count_that_is_no_power_of_two_is_accepted(nloops):
    _validate(nloops)


@pytest.mark.parametrize('nloops', [0, -1, 1.5, 2 + 0j, np.array([1, 2])])
def test_anything_else_is_refused(nloops):
    with pytest.raises(ValueError, match=NLOOPS_MESSAGE):
        _validate(nloops)
