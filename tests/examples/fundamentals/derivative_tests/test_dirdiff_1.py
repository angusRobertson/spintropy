"""Contract test for examples/fundamentals/derivative_tests/dirdiff_1.py.

The example compares `dirdiff`'s first and second directional derivatives of the
propagator with centred finite differences. The first derivative's stencil has a
truncation error that goes as h^2 and a round-off that goes as eps/h, so it steps
by h = eps^(1/3). The mixed second derivative's stencil keeps its fixed 1e-3.

The propagator and `dirdiff` are replaced by the matrix square and its exact
derivatives. A centred difference of a quadratic has no truncation error, so the
example's own checks pass when each quotient divides by the step it took. A
recorder keeps every generator the example passes, so the steps are read from
what the example did.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.examples.fundamentals.derivative_tests import dirdiff_1 as example_module


def test_the_first_derivative_steps_by_the_centred_stencil_increment(monkeypatch):
    """The first derivative moves by eps^(1/3) along its direction, the second by 1e-3 along both."""

    # Stand in for the spin system
    monkeypatch.setattr(example_module, 'dirdiff_test_system', lambda formalism: (None,))

    # Stand in for the propagator, recording every generator it receives
    generators = []

    def squaring_propagator(spin_system, generator, time_step):
        generators.append(generator)
        return generator @ generator

    # Stand in for the derivatives, recording every direction they receive
    directions = []

    def squaring_dirdiff(spin_system, generator, direction, time_step, n_terms):
        directions.append(direction)
        if n_terms == 2:
            return None, generator @ direction + direction @ generator
        return None, None, direction[0] @ direction[1] + direction[1] @ direction[0]

    monkeypatch.setattr(example_module, 'propagator', squaring_propagator)
    monkeypatch.setattr(example_module, 'dirdiff', squaring_dirdiff)

    # A fixed draw, since the example's matrices are random
    np.random.seed(20261104)
    example_module.dirdiff_1()

    # Six generators and three directions per formalism
    increment = np.finfo(float).eps ** (1 / 3)
    assert len(generators) == 3 * 6
    assert len(directions) == 3 * 3
    for formalism_idx in range(3):
        first_stencil_forw, first_stencil_back = generators[6 * formalism_idx : 6 * formalism_idx + 2]
        second_stencil_forw = generators[6 * formalism_idx + 2]
        second_stencil_back = generators[6 * formalism_idx + 5]
        first_direction, second_direction = directions[3 * formalism_idx + 1]

        # The first derivative's two points lie one increment either side of the generator
        first_span = np.linalg.norm(first_stencil_forw - first_stencil_back)
        first_step = first_span / (2 * np.linalg.norm(first_direction))
        assert first_step == pytest.approx(increment, rel=1e-6)

        # The second derivative's outermost points lie 1e-3 along both directions
        second_span = np.linalg.norm(second_stencil_forw - second_stencil_back)
        second_step = second_span / (2 * np.linalg.norm(first_direction + second_direction))
        assert second_step == pytest.approx(1e-3, rel=1e-6)
