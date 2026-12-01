"""Tests for kernel/kinetics/flow_gen.py.

`flow_gen.m` sets its zero diffusion default on its own copy of `parameters`. `flow_gen` must not
write it into the dict its caller still holds.

What is asserted here:

- **The caller's dict gets no `diff`.**
- **The numbers do not move**: the default gives what `diff=0` gives when it is passed in.

Coverage: SCOPE31-PARTIAL -- this pins the caller's dict and the one default. It does not pin the
generator against MATLAB.
"""

from __future__ import annotations

import numpy as np

from spintropy import flow_gen


def _two_cell_system():
    """A two-cell Voronoi mesh with zero flow, all the generator reads."""
    return {
        'sys': {'output': 'hush'},
        'mesh': {
            'idx': {'active': np.array([0, 1]), 'triangles': np.array([[0, 1, 2]])},
            'vor': {
                'ncells': 2,
                'weights': np.array([1.0, 1.0]),
                'cells': [[0, 1, 2], [1, 0, 3]],
                'vertices': np.array([[0.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]]),
            },
            'x': np.array([0.0, 1.0]),
            'y': np.array([0.0, 0.0]),
            'u': np.array([0.0, 0.0]),
            'v': np.array([0.0, 0.0]),
        },
    }


def test_the_caller_gets_no_diffusion_coefficient():
    parameters: dict = {}
    flow_gen(_two_cell_system(), parameters)
    assert parameters == {}


def test_the_default_gives_what_zero_gives_when_passed_in():
    by_default = flow_gen(_two_cell_system(), {})
    passed_in = flow_gen(_two_cell_system(), {'diff': 0})
    np.testing.assert_array_equal(by_default.toarray(), passed_in.toarray())
