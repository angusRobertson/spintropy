"""Tests for kernel/utilities/path_trace.py.

Path tracing splits the state space into its non-interacting subspaces and reports the dimension of each merged batch
as 'working subspace N, dim D'.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import path_trace

path_trace_module = importlib.import_module('spintropy.kernel.utilities.path_trace')


def _spin_system(merge_dim: int) -> dict:
    """The fields path_trace reads, for a silent system."""
    return {
        'sys': {'output': 'hush', 'disable': []},
        'tols': {'merge_dim': merge_dim, 'liouv_zero': 1e-10, 'subs_drop': 1e-10},
        'bas': {'formalism': 'sphten-liouv'},
    }


def _two_blocks() -> sps.csc_matrix:
    """A 5-dimensional generator made of a 3 x 3 block and a 2 x 2 block, which share no state."""
    return sps.csc_matrix(sps.block_diag([np.ones((3, 3)), np.ones((2, 2))]))


def _reports(monkeypatch, merge_dim: int) -> tuple[list, list[str]]:
    """Run path_trace on the two blocks and return the projectors and the reports."""
    lines: list[str] = []
    monkeypatch.setattr(path_trace_module, 'report', lambda _spin_system, message: lines.append(message))
    projectors = path_trace(_spin_system(merge_dim), _two_blocks(), None)
    return projectors, lines


def test_each_merged_subspace_is_reported_as_dim(monkeypatch):
    """Each merged subspace is reported with ', dim ', as the `.m` prints it."""
    projectors, lines = _reports(monkeypatch, 3)
    working = [line for line in lines if line.startswith('working subspace')]
    assert working == [
        'working subspace %d, dim %d' % (n + 1, projector.shape[1]) for n, projector in enumerate(projectors)
    ]
    assert len(working) == len(projectors) >= 2
    assert not any('dimension' in line and line.startswith('working') for line in lines)


def test_the_projectors_cover_the_whole_space(monkeypatch):
    """The projectors are orthonormal column selectors that together span all five states."""
    projectors, _ = _reports(monkeypatch, 3)
    assert sum(projector.shape[1] for projector in projectors) == 5
    combined = sps.hstack(projectors).toarray()
    np.testing.assert_array_equal(combined.sum(axis=1), np.ones(5))


def test_a_small_space_returns_the_scalar_unit_projector(monkeypatch):
    """Below merge_dim the .m returns the cell holding the scalar 1, not an identity matrix."""
    monkeypatch.setattr(path_trace_module, 'report', lambda _spin_system, message: None)
    assert path_trace(_spin_system(10), _two_blocks(), None) == [1]


def test_a_non_square_generator_is_refused():
    """The grumble refuses a generator that is not square."""
    with pytest.raises(ValueError, match='L must be square'):
        path_trace(_spin_system(3), np.ones((3, 2)), None)
