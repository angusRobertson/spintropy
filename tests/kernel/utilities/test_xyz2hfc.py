"""Tests for kernel/utilities/xyz2hfc.py.

Target: src/spintropy/kernel/utilities/xyz2hfc.py

The `.m`'s grumbler pins both coordinate arguments to a literal `1x3`:

```
if (~isnumeric(exyz))||(~isreal(exyz))||(~isequal(size(exyz),[1 3]))
    error('exyz must be a 1x3 real row vector.');
```

The pin defends a bug in the `.m` body:
`D=3*(nxyz'*nxyz)/norm(nxyz,2)^5-eye(3)/norm(nxyz,2)^3` collapses to a scalar
when `nxyz` is `3x1`. **`xyz2hfc` cannot have that bug** — it ravels both
arguments and builds the tensor with `np.outer` — so the guard is a contract
statement rather than a numerical necessity, and its numpy spelling is
`(1, 3)` only.

The two questions kept separate here are the guard and the arithmetic. The
shape clauses are asserted directly, including the `(3,)` spelling that the
guard rejects and that a lax reading would admit. The tensor itself is checked
against the closed-form point-dipole answer, which stands whatever the guard.

Nothing here has been compared against MATLAB.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import spin
from spintropy.kernel.utilities.xyz2hfc import xyz2hfc

E = np.array([[0.0, 0.0, 0.0]])
N = np.array([[0.0, 0.0, 1.0]])


def test_row_vectors_are_accepted():
    """`np.array([[0, 0, 1]])` is numpy's spelling of the `.m`'s `[0 0 1]`."""

    A = xyz2hfc(E, N, '1H')
    assert A.shape == (3, 3)


@pytest.mark.parametrize(
    'bad',
    [
        pytest.param(np.array([0.0, 0.0, 0.0]), id='shape-(3,)'),
        pytest.param(np.zeros((3, 1)), id='shape-(3,1)'),
        pytest.param(np.zeros((1, 4)), id='shape-(1,4)'),
        pytest.param(np.zeros((3, 3)), id='shape-(3,3)'),
    ],
)
def test_electron_coordinates_must_be_one_by_three(bad):
    """Every shape but `(1, 3)` is refused, `(3,)` included: the rule is literal."""

    with pytest.raises(ValueError, match='exyz must be a 1x3 real row vector.'):
        xyz2hfc(bad, N, '1H')


@pytest.mark.parametrize(
    'bad',
    [
        pytest.param(np.array([0.0, 0.0, 1.0]), id='shape-(3,)'),
        pytest.param(np.array([[0.0], [0.0], [1.0]]), id='shape-(3,1)'),
        pytest.param(np.zeros((1, 4)), id='shape-(1,4)'),
    ],
)
def test_nuclear_coordinates_must_be_one_by_three(bad):
    """The nuclear clause carries its own message, naming `nxyz`."""

    with pytest.raises(ValueError, match='nxyz must be a 1x3 real row vector.'):
        xyz2hfc(E, bad, '1H')


def test_complex_coordinates_are_rejected():
    """The `~isreal(exyz)` half of the same clause."""

    with pytest.raises(ValueError, match='exyz must be a 1x3 real row vector.'):
        xyz2hfc(E.astype(complex) + 1j, N, '1H')


def test_coincident_coordinates_are_rejected():
    """The third clause: the two coordinates must differ."""

    with pytest.raises(ValueError, match='coordinates must be different.'):
        xyz2hfc(E, E.copy(), '1H')


def test_point_dipole_tensor_is_unchanged_by_the_pin():
    """A 1 Angstrom z displacement gives diag(-C, -C, 2C)."""

    hbar = 1.054571730e-34
    mu0 = 4.0 * np.pi * 1e-7
    C = 1e4 * spin('1H')[1] * hbar * mu0 / (4.0 * np.pi * (1e-10) ** 3)

    A = xyz2hfc(E, N, '1H')
    assert np.allclose(A, C * np.diag([-1.0, -1.0, 2.0]), rtol=1e-12, atol=1e-12)
    assert np.allclose(A, A.T, rtol=1e-12, atol=1e-12)
    assert abs(np.trace(A)) < 1e-12 * abs(C)
