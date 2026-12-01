"""Contract test for examples/fundamentals/derivative_tests/dirdiff_2.py.

The example compares `trapdiff`'s derivatives with centred finite differences of
`expm`. A centred stencil's truncation error goes as h^2 and its round-off as
eps/h, so its error is smallest at dc = eps^(1/3).

The real `trapdiff` and the real `expm` run, on the cheapest of the three test
systems, so the example's own acceptance test is the real one. Recorders keep
what reaches them, so the step is read from what the example did.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from spintropy.examples.fundamentals.derivative_tests import dirdiff_2 as example_module


def test_both_edges_step_by_the_centred_stencil_increment(monkeypatch):
    """Both edges' stencils move the generator by eps^(1/3) along their own direction."""

    # Use the cheapest test system for every formalism, the derivative test is formalism-blind
    real_test_system = example_module.dirdiff_test_system
    monkeypatch.setattr(example_module, 'dirdiff_test_system', lambda formalism: real_test_system('zeeman-hilb'))

    # Record what the analytical derivatives are given
    trapdiff_arguments = []
    real_trapdiff = example_module.trapdiff

    def recording_trapdiff(spin_system, Hd, Hc, dt, cL, cR):
        trapdiff_arguments.append((Hd, Hc, dt))
        return real_trapdiff(spin_system, Hd, Hc, dt, cL, cR)

    monkeypatch.setattr(example_module, 'trapdiff', recording_trapdiff)

    # Record every matrix the example exponentiates
    exponentiated = []

    def recording_expm(matrix):
        exponentiated.append(matrix)
        return expm(matrix)

    monkeypatch.setattr(example_module, 'expm', recording_expm)

    # A fixed draw, since the example's matrices are random
    np.random.seed(20261104)
    example_module.dirdiff_2()

    # Each formalism exponentiates a forward and a backward point per edge
    increment = np.finfo(float).eps ** (1 / 3)
    assert len(trapdiff_arguments) == 3
    assert len(exponentiated) == 3 * 4
    for formalism_idx, (Hd, Hc, dt) in enumerate(trapdiff_arguments):
        left_forw, left_back, right_forw, right_back = exponentiated[4 * formalism_idx : 4 * formalism_idx + 4]

        # The two edge directions of the trapezium generator
        H_dir_L = (1 / 2) * Hc + 1j * dt * (np.sqrt(3) / 12) * (Hc @ Hd[1] - Hd[1] @ Hc)
        H_dir_R = (1 / 2) * Hc + 1j * dt * (np.sqrt(3) / 12) * (Hd[0] @ Hc - Hc @ Hd[0])

        # The points lie one increment either side of the generator, in units of -1i*dt
        left_step = np.linalg.norm(left_forw - left_back) / (2 * dt * np.linalg.norm(H_dir_L))
        right_step = np.linalg.norm(right_forw - right_back) / (2 * dt * np.linalg.norm(H_dir_R))
        assert left_step == pytest.approx(increment, rel=1e-6)
        assert right_step == pytest.approx(increment, rel=1e-6)


def test_the_stencil_error_sits_at_the_floor_of_the_centred_increment(monkeypatch):
    """The real derivatives agree to far better than the eps/h = 1.5e-8 of a step of sqrt(eps)."""

    # Use the cheapest test system for every formalism, the derivative test is formalism-blind
    real_test_system = example_module.dirdiff_test_system
    monkeypatch.setattr(example_module, 'dirdiff_test_system', lambda formalism: real_test_system('zeeman-hilb'))

    # Record every matrix norm the example takes
    norms = []

    def recording_norm(matrix, order):
        norms.append(np.linalg.norm(matrix, order))
        return norms[-1]

    monkeypatch.setattr(example_module, 'norm', recording_norm)

    # A fixed draw: the worst error reads 1e-10 at eps^(1/3) and 4e-8 at sqrt(eps)
    np.random.seed(20261104)
    example_module.dirdiff_2()

    # Each formalism's last two norms are the two edges' errors
    edge_errors = norms[-2:] + norms[-8:-6] + norms[-14:-12]
    assert len(norms) == 18
    assert max(edge_errors) < 2e-9
