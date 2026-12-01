"""Tests for kernel/overloads/opium/full.py, pinning the coefficient in the
dense conversion.

`@opium/full.m` is `M=M.coeff*eye(M.dim);`: the constructor, the multiplication
paths and the dense conversion all treat an OPIUM object as coeff times the
unit matrix.

Three separate questions:

**The coefficient survives.** `full(Opium(dim, c))` must be `c * eye(dim)`, for
a real coefficient and for a complex one. A test that only used `coeff=1` would
pass against an unscaled identity too, and the one landed call site,
`src/spintropy/tests/kernel/test_dynamic_overload_sparse_polyadic_suite.py`,
builds `Opium(3, 1)`.

**`coeff == 1` is the bare identity.** The overwhelmingly common case must stay
the bare identity, bit for bit.

**The function agrees with `Opium.to_dense`.** `opium.py` carries
`self.coeff * np.eye(self.dim)` too. Nothing but this assertion keeps the class
and the free function in step.

The dtype is a fourth, deliberate consequence: `coeff * np.eye(dim)` is complex
whenever `coeff` is.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import Opium
from spintropy.kernel.overloads.opium.full import full

DIM = 4


@pytest.mark.parametrize('coeff', [1, -1, 2.5, -3, 0, 1j, -1j, 2 - 3j])
def test_full_is_the_coefficient_times_the_identity(coeff):
    """`M=M.coeff*eye(M.dim)` -- the coefficient is part of the value."""
    assert np.allclose(full(Opium(DIM, coeff)), coeff * np.eye(DIM))


def test_a_unit_coefficient_still_gives_the_bare_identity():
    """The common case is unchanged, and is checked exactly rather than closely."""
    assert np.array_equal(full(Opium(DIM, 1)), np.eye(DIM))


def test_a_scaled_opium_is_not_the_identity():
    """The mutation pin: this is the assertion an unscaled identity fails."""
    assert not np.allclose(full(Opium(DIM, -1j)), np.eye(DIM))


def test_full_agrees_with_the_class_method():
    """The free function matches `Opium.to_dense`."""
    for coeff in (1, -4, 7.5j):
        op = Opium(DIM, coeff)
        assert np.array_equal(full(op), op.to_dense())


def test_a_complex_coefficient_gives_a_complex_result():
    """The dtype follows the coefficient, and is recorded rather than avoided."""
    assert np.iscomplexobj(full(Opium(DIM, 1j)))
    assert not np.iscomplexobj(full(Opium(DIM, 2.0)))


def test_full_rejects_a_non_opium():
    """full()'s own type guard."""
    with pytest.raises(ValueError, match='input must be an Opium object.'):
        full(np.eye(DIM))
