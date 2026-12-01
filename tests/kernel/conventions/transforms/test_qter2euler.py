"""Tests for kernel/conventions/transforms/qter2euler.py.

`qter2euler` belongs to Spinach's own quaternion family, whose content is a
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

from spintropy import qter2euler, euler2qter, euler2dcm, dcm2qter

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
    """alpha, beta and gamma must match MATLAB, unwrapped."""
    alpha, beta, gamma = qter2euler(ML_QUAT)
    ml = np.array([-3.9298803354885417, 2.9867570806801083, -1.6839317270456966])
    assert np.max(np.abs(np.array([float(alpha), float(beta), float(gamma)]) - ml)) < 1e-14


def test_recovers_the_rotation_rather_than_the_angles():
    """Euler angles are not unique; the reconstructed DCM is."""
    R = euler2dcm(*ML_EULERS)
    alpha, beta, gamma = qter2euler(euler2qter(*ML_EULERS))
    assert np.max(np.abs(euler2dcm(float(alpha), float(beta), float(gamma)) - R)) < 1e-14


@pytest.mark.parametrize('bet', [0.0, np.pi])
def test_the_gimbal_poles_are_exact(bet):
    """the half-angle atan2 form never divides by a vanishing sine."""
    R = euler2dcm(0.4, bet, 1.1)
    alpha, beta, gamma = qter2euler(dcm2qter(R))
    assert np.max(np.abs(euler2dcm(float(alpha), float(beta), float(gamma)) - R)) < 1e-14
    assert abs(float(beta) - bet) < 1e-14


def test_beta_stays_in_the_documented_interval():
    """the docstring promises beta in [0, pi]."""
    rng = np.random.default_rng(2)
    for _ in range(200):
        q = euler2qter(rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi))
        _, beta, _ = qter2euler(q)
        assert -1e-15 <= float(beta) <= np.pi + 1e-15


def test_is_elementwise_over_columns():
    """equal-length column inputs convert one row at a time."""
    alp = np.array([0.3, 1.2, 2.5])
    bet = np.array([0.4, 1.1, 2.9])
    gam = np.array([0.5, 1.0, 3.3])
    a, b, g = qter2euler(euler2qter(alp, bet, gam))
    for n in range(3):
        a1, b1, g1 = qter2euler(euler2qter(alp[n], bet[n], gam[n]))
        assert abs(a[n] - a1) < 1e-14 and abs(b[n] - b1) < 1e-14 and abs(g[n] - g1) < 1e-14


def test_grumble_refuses_what_the_m_refuses():
    """missing fields, mismatched lengths and a vanishing norm."""
    with pytest.raises(ValueError, match='must contain u, i, j, and k'):
        qter2euler({'u': 1.0, 'i': 0.0, 'j': 0.0})
    with pytest.raises(ValueError, match='same number of elements'):
        qter2euler({'u': np.array([1.0, 2.0]), 'i': np.array([0.0]), 'j': np.array([0.0]), 'k': np.array([0.0])})
    with pytest.raises(ValueError, match='significantly non-zero'):
        qter2euler({'u': 0.0, 'i': 0.0, 'j': 0.0, 'k': 0.0})
