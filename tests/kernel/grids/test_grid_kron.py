"""Tests for kernel/grids/grid_kron.py, and for its angle convention.

`grid_kron` converts the angles with Spinach's own `euler2qter` and back
with `qter2euler`. The quaternion algebra -- the Hamilton product and the
`kron` tiling -- does not depend on that choice, but the angle EXTRACTION
does, and it is observable:

* a folding extraction such as `scipy.spatial.transform.Rotation.as_euler`
  puts `alpha` and `gamma` in `[-pi, pi]`; `qter2euler` is bare `atan2`
  arithmetic and does not fold.
* at gimbal lock a folding extraction puts the whole rotation in `alpha`
  and returns `(theta, 0, 0)`; `qter2euler` reaches `atan2(0, 0) = 0` for
  `dif_ga`, so `alpha == gamma` and it returns `(theta/2, 0, theta/2)`.

Spinach's own grid geometry test asserts only the point count and the
weights, so it cannot see the difference; the tests below can.
"""

from __future__ import annotations

import numpy as np

from spintropy import euler2dcm, grid_kron

# The inputs of Spinach's own grid geometry test
# fmt: off
ANGLES1 = np.array([[0.0,       0.0, 0.0],
                    [np.pi / 2, 0.0, 0.0]])
ANGLES2 = np.array([[0.0, 0.0,       0.0],
                    [0.0, np.pi / 2, 0.0]])
# fmt: on
WEIGHTS1 = np.array([0.25, 0.75])
WEIGHTS2 = np.array([0.4, 0.6])


def test_cardinality_and_weights():
    """The point count and the `kron` weights, the two assertions Spinach's own test makes."""
    angles, weights = grid_kron(ANGLES1, WEIGHTS1, ANGLES2, WEIGHTS2)
    assert angles.shape == (4, 3)
    assert np.allclose(weights, np.kron(WEIGHTS1, WEIGHTS2), rtol=1e-15, atol=1e-15)


def test_each_product_row_is_the_matrix_product_in_that_order():
    """The direct product is `R1 @ R2`, and the row order is `n1`-major.

    `grid_kron.m` tiles grid 1 with `kron(q1, ones(n2,1))` and
    grid 2 with `kron(ones(n1,1), q2)`, so row `r` pairs grid-1 point
    `r // n2` with grid-2 point `r % n2`. This checks the rotation
    itself rather than its Euler parametrisation, so it holds under
    either extraction convention — what it pins is the operand order,
    which a change to the tiling could flip silently.
    """
    angles, _ = grid_kron(ANGLES1, WEIGHTS1, ANGLES2, WEIGHTS2)
    n2 = ANGLES2.shape[0]
    reversed_ever_differs = False
    for row in range(angles.shape[0]):
        first, second = divmod(row, n2)
        product = euler2dcm(*ANGLES1[first]) @ euler2dcm(*ANGLES2[second])
        assert np.allclose(euler2dcm(*angles[row]), product, rtol=0.0, atol=1e-14)
        opposite = euler2dcm(*ANGLES2[second]) @ euler2dcm(*ANGLES1[first])
        reversed_ever_differs |= not np.allclose(product, opposite, rtol=0.0, atol=1e-14)
    assert reversed_ever_differs, 'fixture must contain a non-commuting pair for the order to be pinned'


def test_gimbal_lock_row_is_split_evenly_between_alpha_and_gamma():
    """The gimbal-lock row, pinned to the value `qter2euler` gives.

    Row 2 pairs `(pi/2, 0, 0)` with the identity, so the product is a
    `pi/2` rotation about z with `beta == 0`. There `q.i == q.j == 0`,
    `qter2euler`'s `dif_ga` is `2*atan2(0, 0) == 0`, and therefore
    `alpha == gamma == pi/4`. A folding extraction such as
    `Rotation.as_euler` returns `(pi/2, 0, 0)` instead. This assertion
    is the difference between the two.
    """
    angles, _ = grid_kron(ANGLES1, WEIGHTS1, ANGLES2, WEIGHTS2)
    alpha, beta, gamma = angles[2]
    assert np.isclose(beta, 0.0, rtol=0.0, atol=1e-14)
    assert np.isclose(alpha, gamma, rtol=0.0, atol=1e-14), 'gimbal lock must split evenly, not load alpha'
    assert np.isclose(alpha + gamma, np.pi / 2, rtol=0.0, atol=1e-14)
    assert np.isclose(alpha, np.pi / 4, rtol=0.0, atol=1e-14)


def test_alpha_and_gamma_are_not_folded_into_minus_pi_to_pi():
    """`qter2euler` returns half-sums of two `atan2` values in `(-2*pi, 2*pi]`.

    Anything that folds, such as `Rotation.as_euler`, cannot
    produce an angle outside `[-pi, pi]`, so a single such value is
    proof that the native extraction is the one in use.
    """
    rng = np.random.default_rng(11)
    angles1 = rng.uniform(-np.pi, np.pi, size=(5, 3))
    angles2 = rng.uniform(-np.pi, np.pi, size=(4, 3))
    angles, _ = grid_kron(angles1, np.ones(5) / 5, angles2, np.ones(4) / 4)
    assert np.any(np.abs(angles[:, 0]) > np.pi), 'alpha must not be folded into [-pi, pi]'
    assert np.any(np.abs(angles[:, 2]) > np.pi), 'gamma must not be folded into [-pi, pi]'
    # The rotations they parametrise are still the direct products
    for row in range(angles.shape[0]):
        first, second = divmod(row, 4)
        product = euler2dcm(*angles1[first]) @ euler2dcm(*angles2[second])
        assert np.allclose(euler2dcm(*angles[row]), product, rtol=0.0, atol=1e-14)
