"""Tests for kernel/overloads/polyadic/gpuArray.py.

Target: src/spintropy/kernel/overloads/polyadic/gpuArray.py

`gpuArray.m` uploads every matrix core, prefix and suffix to the GPU and leaves
an implicit core, a function handle, where it is. The port's polyadic stays on
the host: `gpu_array` warns and returns the object it was given, so an implicit
core is left alone here as well, with its stored dimensions and adjoint.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.gpuArray import gpu_array

A = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])


def test_the_polyadic_comes_back_as_it_was_with_a_warning():
    """The same object, and a warning that nothing was uploaded."""
    polyadic = Polyadic([[np.eye(2), Opium(3, 1)]])

    with pytest.warns(UserWarning, match='no-op'):
        result = gpu_array(polyadic)

    assert result is polyadic
    assert isinstance(result.cores[0][0], np.ndarray)


def test_an_implicit_core_is_left_where_it_is():
    """The action, its adjoint and its dimensions are untouched."""
    polyadic = Polyadic([[{'action': lambda x: A @ x, 'adjoint': lambda x: A.conj().T @ x, 'dims': [2, 3]}, np.eye(2)]])
    action, adjoint = polyadic.cores[0][0], polyadic.core_adj[0][0]

    with pytest.warns(UserWarning):
        result = gpu_array(polyadic)

    assert result.cores[0][0] is action
    assert result.core_adj[0][0] is adjoint
    assert result.core_dims[0] == [[2, 3], None]


def test_anything_else_is_refused():
    """The grumble of the `.m`."""
    with pytest.raises(ValueError, match='p must be a Polyadic'):
        gpu_array(np.eye(2))
