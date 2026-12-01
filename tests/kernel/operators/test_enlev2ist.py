"""Tests for kernel/operators/enlev2ist.py, and for how human2opspec calls it.

Target: src/spintropy/kernel/operators/enlev2ist.py

The third argument says which projector is meant: 'S' for a Zeeman level of a
spin and 'B' for a level of a bosonic mode. `human2opspec.m` passes it on both of
its routes, so a two-argument call on either route would be a TypeError here.

The reconstruction below is an identity that holds whatever `enlev2ist` does: the
weighted irreducible spherical tensors must sum to the projector on one level.

Coverage: the argument the two routes pass and the reconstruction on a
three-level particle. The grumble and the larger multiplicities are not covered.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest

from spintropy import enlev2ist, human2opspec, irr_sph_ten


def _spy(monkeypatch):
    """Record every call human2opspec makes to enlev2ist, and let it through."""

    module = importlib.import_module('spintropy.kernel.utilities.human2opspec')
    calls = []

    def recording_enlev2ist(*args):
        calls.append(args)
        return enlev2ist(*args)

    monkeypatch.setattr(module, 'enlev2ist', recording_enlev2ist)
    return calls


@pytest.mark.parametrize(
    'particle_type, operator, expected',
    [
        ('S', 'ZL1', (3, 1, 'S')),
        ('S', 'ZL3', (3, 3, 'S')),
        ('C', 'BL1', (3, 1, 'B')),
        ('C', 'BL2', (3, 2, 'B')),
    ],
)
def test_human2opspec_names_the_particle(monkeypatch, particle_type, operator, expected):
    """Each route passes three arguments, as human2opspec.m does."""

    calls = _spy(monkeypatch)
    isotope = '14N' if particle_type == 'S' else 'C3'
    spin_system = {'comp': {'nspins': 1, 'types': [particle_type], 'mults': np.array([3]), 'isotopes': [isotope]}}
    human2opspec(spin_system, [operator], [0])
    assert [tuple(call) for call in calls] == [expected]


@pytest.mark.parametrize('level_number', [1, 2, 3])
def test_a_spin_level_projector_is_reconstructed(level_number):
    """Sum of coefficient times tensor is the projector on one Zeeman level."""

    tensors = irr_sph_ten(3)
    states, coeffs = enlev2ist(3, level_number, 'S')
    total = np.zeros((3, 3), dtype=complex)
    for n in range(len(states)):
        total = total + coeffs[n] * tensors[int(states[n])].toarray()

    # The diagonal holds one 1 and two 0s, and nothing lies off it
    assert np.allclose(total, np.diag(np.diag(total)), rtol=0, atol=1e-12)
    assert np.allclose(np.sort(np.real(np.diag(total))), [0.0, 0.0, 1.0], rtol=0, atol=1e-12)


def test_a_two_argument_call_is_refused():
    """The particle type has no default, so a caller left behind fails loudly."""

    # Through Any, since the missing argument is what this asks about
    two_arguments: Any = enlev2ist
    with pytest.raises(TypeError):
        two_arguments(3, 1)
