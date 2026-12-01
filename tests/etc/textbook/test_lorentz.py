"""Tests for src/spintropy/etc/textbook/lorentz.py.

`lorentz` always returns three outputs, `J`, `K` and `Kil`, and computes the
Killing form `Kil` only when `compute_killing` asks for it, so these tests pin
both halves of that: the arity never varies, and `Kil` is None exactly when
declined.

The enabled path is checked against an independent oracle rather than a
frozen blob. Expanding the two Kronecker adjoints in the `.m` collapses the
Killing form to `Kil[n, k] = 4 * D * trace(g_n @ g_k)`, which closes on the
diagonal to `+/- 8 * D**2 * L * (L + 1) / 3` -- plus for the three rotation
generators, minus for the three boosts. Both constants follow from the
adjoint identity being sized to the generators (`2*D`): the identity is
`2*m*tr(AB)` for traceless generators and an `m`-by-`m` identity.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import lorentz, pauli

RANKS = [0.5, 1.0, 1.5, 2.0]


def _killing_reference(J: dict, K: dict, D: int) -> np.ndarray:
    """Killing form from the collapsed Kronecker identity, independent of the function."""
    gens = [J['x'], J['y'], J['z'], K['x'], K['y'], K['z']]
    return np.array([[4 * D * np.trace(a @ b) for b in gens] for a in gens])


# --- Fixed arity: three on every path ---------------------------------------


@pytest.mark.parametrize('compute_killing', [False, True])
def test_arity_is_three_on_both_paths(compute_killing):
    """Both branches return exactly three values -- the arity is not a function of the flag."""
    result = lorentz(1.0, compute_killing=compute_killing)
    assert isinstance(result, tuple)
    assert len(result) == 3


def test_default_declines_the_killing_form():
    """The default follows the callers: none under src/spintropy/ wants it, so it is False."""
    J, K, Kil = lorentz(1.0)
    assert Kil is None
    assert set(J) == {'x', 'y', 'z'}
    assert set(K) == {'x', 'y', 'z'}


def test_killing_is_none_exactly_when_declined():
    """None on the declined path, an array on the enabled one -- and nothing else changes."""
    J_off, K_off, Kil_off = lorentz(1.0, compute_killing=False)
    J_on, K_on, Kil_on = lorentz(1.0, compute_killing=True)

    assert Kil_off is None
    assert isinstance(Kil_on, np.ndarray)

    # The flag gates the Killing form and nothing else
    for comp in 'xyz':
        assert np.array_equal(J_off[comp], J_on[comp])
        assert np.array_equal(K_off[comp], K_on[comp])


# --- the generators themselves ----------------------------------------------


@pytest.mark.parametrize('L', RANKS)
def test_generators_are_the_block_pauli_construction(L):
    """J = blkdiag(s, s) and K = blkdiag(1i*s, -1i*s), verbatim from the .m."""
    D = int(2 * L + 1)
    s = pauli(D)
    J, K, _ = lorentz(L)

    for comp in 'xyz':
        block = s[comp].toarray()
        assert J[comp].shape == (2 * D, 2 * D)
        assert np.allclose(J[comp][:D, :D], block)
        assert np.allclose(J[comp][D:, D:], block)
        assert np.allclose(J[comp][:D, D:], 0.0)
        assert np.allclose(J[comp][D:, :D], 0.0)

        assert np.allclose(K[comp][:D, :D], 1j * block)
        assert np.allclose(K[comp][D:, D:], -1j * block)
        assert np.allclose(K[comp][:D, D:], 0.0)
        assert np.allclose(K[comp][D:, :D], 0.0)


@pytest.mark.parametrize('L', RANKS)
def test_rotation_generators_obey_su2_commutators(L):
    """[J_x, J_y] = 1i*J_z, so the rotation block really is an su(2) representation."""
    J, _, _ = lorentz(L)
    assert np.allclose(J['x'] @ J['y'] - J['y'] @ J['x'], 1j * J['z'])
    assert np.allclose(J['y'] @ J['z'] - J['z'] @ J['y'], 1j * J['x'])
    assert np.allclose(J['z'] @ J['x'] - J['x'] @ J['z'], 1j * J['y'])


# --- the enabled path returns what it always returned -----------------------


@pytest.mark.parametrize('L', RANKS)
def test_killing_form_matches_independent_oracle(L):
    """The enabled path is unchanged: it still equals 2*D*trace(g_n @ g_k)."""
    D = int(2 * L + 1)
    J, K, Kil = lorentz(L, compute_killing=True)

    assert Kil.shape == (6, 6)
    assert np.allclose(Kil, _killing_reference(J, K, D), atol=1e-12)


@pytest.mark.parametrize('L', RANKS)
def test_killing_form_is_the_closed_form_diagonal(L):
    """diag(+c, +c, +c, -c, -c, -c) with c = 8*D**2*L*(L+1)/3, imaginary part zero."""
    D = int(2 * L + 1)
    _, _, Kil = lorentz(L, compute_killing=True)

    c = 8 * D**2 * L * (L + 1) / 3
    expected = np.diag(np.array([c, c, c, -c, -c, -c], dtype=complex))

    assert np.allclose(Kil, expected, atol=1e-12)
    assert np.allclose(Kil.imag, 0.0, atol=1e-12)


def test_killing_form_pins_the_spin_half_values():
    """L=1/2 in full, so a change of construction cannot pass the oracles unnoticed.

    A derived oracle can be updated together with the construction it checks,
    which is why a frozen value sits beside the two above. The values are
    +/-8.0 under the `eye(2*D)` adjoint.
    """
    _, _, Kil = lorentz(0.5, compute_killing=True)
    assert np.allclose(Kil, np.diag([8.0, 8.0, 8.0, -8.0, -8.0, -8.0]), atol=1e-12)


# --- grumble ----------------------------------------------------------------


@pytest.mark.parametrize('bad', [0.0, 0.25, -1.0, 1.25])
def test_grumble_rejects_non_half_integer_or_too_small(bad):
    with pytest.raises(ValueError, match='positive integer or half-integer'):
        lorentz(bad)


@pytest.mark.parametrize('bad', ['1', None, [1.0], np.array([1.0, 2.0])])
def test_grumble_rejects_non_numeric_scalars(bad):
    with pytest.raises(ValueError, match='positive integer or half-integer'):
        lorentz(bad)
