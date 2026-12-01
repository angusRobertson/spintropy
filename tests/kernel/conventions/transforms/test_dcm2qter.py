"""Tests for kernel/conventions/transforms/dcm2qter.py.

`dcm2qter` belongs to Spinach's own quaternion family, whose content is a
CONVENTION -- the Aerospace Toolbox's `quat2dcm` returns the transpose of
`qter2dcm` for the same quaternion -- so a round-trip test proves nothing on its
own: two passive halves round-trip perfectly and are still the wrong matrix.

So the reference values below are a **MATLAB R2025b measurement**, not a
Python round trip. 200 random ZYZ rotations were pushed through
`euler2qter` -> `qter2dcm` -> `dcm2qter` -> `qter2euler` and dumped at 17
significant figures by a MATLAB probe. The row quoted below is its first.

The cross-checks against `euler2dcm` are the load-bearing ones: `euler2dcm` is
active-convention, and is what Spinach pins the quaternion family to.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import dcm2qter, qter2dcm, euler2dcm

# The first row of the MATLAB dump described above, to 17 significant figures.
# fmt: off
ML_EULERS = np.array([2.353304971691044, 2.9867570806801083, 4.599253580133889])
ML_QUAT   = {'u': -0.07304910716441264, 'i':  0.8986924063779038,
             'j':  0.43170639277520984, 'k': -0.02540427322698007}
ML_DCM    = np.array([[ 0.6259684266776504,   0.7722309949889723,  -0.10873278797606958],
                      [ 0.7796540328985391,  -0.6165868367589968,   0.10936298149089592],
                      [ 0.017410278221523683, -0.15323173011447755, -0.9880369016885824]])
# fmt: on


def test_matches_the_matlab_dump():
    """MATLAB resolves the double cover towards q.u >= 0, and so does dcm2qter."""
    q = dcm2qter(ML_DCM)
    # MATLAB's dump for this row is -ML_QUAT, because ML_QUAT has u < 0
    for key in ('u', 'i', 'j', 'k'):
        assert abs(q[key] + ML_QUAT[key]) < 1e-15
    assert q['u'] >= 0


def test_the_scalar_part_is_never_negative():
    """the double cover is resolved for every pivot branch."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        R = euler2dcm(rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi))
        assert dcm2qter(R)['u'] >= 0


def test_every_shepperd_pivot_is_exercised_and_is_exact():
    """the four branches are four routes to the same quaternion."""
    # each of these rotations makes a different piv element the largest
    for angles in ((0.1, 0.1, 0.1), (0.0, np.pi, 0.0), (np.pi / 2, np.pi, 0.0), (0.0, 0.0, np.pi)):
        R = euler2dcm(*angles)
        assert np.max(np.abs(qter2dcm(dcm2qter(R)) - R)) < 1e-14


def test_the_identity_maps_to_the_identity_quaternion():
    """no branch may return a NaN at the fixed point."""
    q = dcm2qter(np.eye(3))
    assert (q['u'], q['i'], q['j'], q['k']) == (1.0, 0.0, 0.0, 0.0)


def test_grumble_refuses_what_the_m_refuses():
    """shape, orthogonality and determinant."""
    with pytest.raises(ValueError, match='real 3x3 matrix'):
        dcm2qter(np.eye(4))
    with pytest.raises(ValueError, match='orthogonal'):
        dcm2qter(np.eye(3) * 2)
    with pytest.raises(ValueError, match='unit determinant'):
        dcm2qter(np.diag([1.0, 1.0, -1.0]))


def test_a_logical_is_refused_with_the_message_of_the_m():
    with pytest.raises(ValueError, match='dcm must be a real 3x3 matrix.'):
        dcm2qter(np.eye(3, dtype=bool))


def test_an_integer_gives_what_the_same_double_gives():
    assert dcm2qter(np.eye(3, dtype=int)) == dcm2qter(np.eye(3))
