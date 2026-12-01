"""Tests for kernel/conventions/transforms/euler2qter.py.

`euler2qter` belongs to Spinach's own quaternion family, whose content is a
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

from spintropy import euler2qter, euler2dcm, qter2dcm

# The first row of the MATLAB dump described above, to 17 significant figures.
# fmt: off
ML_EULERS = np.array([2.353304971691044, 2.9867570806801083, 4.599253580133889])
ML_QUAT   = {'u': -0.07304910716441264, 'i':  0.8986924063779038,
             'j':  0.43170639277520984, 'k': -0.02540427322698007}
ML_DCM    = np.array([[ 0.6259684266776504,   0.7722309949889723,  -0.10873278797606958],
                      [ 0.7796540328985391,  -0.6165868367589968,   0.10936298149089592],
                      [ 0.017410278221523683, -0.15323173011447755, -0.9880369016885824]])
MIXED_ANGLES  = (np.zeros(3), np.array([0.1, 0.2, 0.3]), np.zeros(3))
ML_MIXED_QUAT = {'u': np.array([0.99875026039496628, 0.99500416527802571, 0.98877107793604224]),
                 'i': np.zeros(3),
                 'j': np.array([0.049979169270678331, 0.099833416646828155, 0.14943813247359922]),
                 'k': np.zeros(3)}
# fmt: on


def test_matches_the_matlab_dump():
    """the quaternion must match MATLAB component for component."""
    q = euler2qter(*ML_EULERS)
    for key in ('u', 'i', 'j', 'k'):
        assert abs(q[key] - ML_QUAT[key]) < 1e-15


def test_single_argument_and_three_argument_forms_agree():
    """a 3-vector and three scalars are the same call."""
    one = euler2qter(ML_EULERS)
    three = euler2qter(*ML_EULERS)
    assert all(one[k] == three[k] for k in ('u', 'i', 'j', 'k'))


def test_pins_the_active_euler2dcm_convention():
    """qter2dcm(euler2qter(angles)) must BE euler2dcm(angles), not its transpose."""
    R = euler2dcm(*ML_EULERS)
    assert np.max(np.abs(qter2dcm(euler2qter(*ML_EULERS)) - R)) < 1e-14
    # the transpose is the Aerospace Toolbox answer, and must NOT match
    assert np.max(np.abs(qter2dcm(euler2qter(*ML_EULERS)) - R.T)) > 1e-3


def test_is_elementwise_over_columns():
    """equal-length column inputs convert one row at a time."""
    alp = np.array([0.3, 1.2, 2.5])
    bet = np.array([0.4, 1.1, 2.9])
    gam = np.array([0.5, 1.0, 3.3])
    q = euler2qter(alp, bet, gam)
    for n in range(3):
        one = euler2qter(alp[n], bet[n], gam[n])
        for key in ('u', 'i', 'j', 'k'):
            assert abs(q[key][n] - one[key]) < 1e-15


@pytest.mark.parametrize(
    'shapes',
    [
        ((3, 1), (3,), (3, 1)),
        ((3,), (3, 1), (3,)),
        ((3, 1), (3, 1), (3,)),
    ],
    ids=['column-1d-column', '1d-column-1d', 'column-column-1d'],
)
def test_a_1d_angle_beside_a_column_pairs_element_by_element(shapes):
    """Each accepted spelling is one MATLAB column, so three angles give three quaternions, not nine.

    The reference is euler2qter.m on zeros(3,1), [0.1;0.2;0.3], zeros(3,1),
    printed by MATLAB R2025b: every field is 3x1.
    """
    alp, bet, gam = (values.reshape(shape) for values, shape in zip(MIXED_ANGLES, shapes))
    q = euler2qter(alp, bet, gam)
    for key in ('u', 'i', 'j', 'k'):
        assert q[key].shape == (3, 1)
        assert np.max(np.abs(q[key].ravel() - ML_MIXED_QUAT[key])) < 1e-15


def test_a_mix_of_spellings_is_the_quaternion_of_each_row():
    """All three angles nonzero, each with its own spelling; the values are euler2qter.m's, by MATLAB R2025b."""
    # fmt: off
    alp, bet, gam = np.array([0.3, -0.5, 1.2]), np.array([0.1, 0.2, 0.3]), np.array([0.7, 0.9, -0.4])
    ml_quat = {'u': [0.87648581220609145, 0.97517032720181585, 0.91071847188507526],
               'i': [0.0099293281126987508, 0.064314452781256443, -0.10720035454258617],
               'j': [0.048982913390461853, 0.07635680875224371, 0.10411454952666709],
               'k': [0.4788263815209447, 0.19767681165408385, 0.38504559409259098]}
    # fmt: on
    q = euler2qter(alp.reshape(3, 1), bet, gam.reshape(3, 1))
    for key in ml_quat:
        assert q[key].shape == (3, 1)
        np.testing.assert_allclose(q[key].ravel(), ml_quat[key], rtol=0, atol=1e-15)
    for n in range(3):
        one_row = euler2qter(alp[n], bet[n], gam[n])
        assert all(q[key][n, 0] == pytest.approx(one_row[key], abs=1e-15) for key in ml_quat)


def test_equal_shapes_keep_their_shape():
    """Only a mix is respelled: three 1-D angles and three columns come back as they went in."""
    assert euler2qter(*MIXED_ANGLES)['u'].shape == (3,)
    assert euler2qter(*(values.reshape(3, 1) for values in MIXED_ANGLES))['u'].shape == (3, 1)


def test_the_unit_norm_is_not_an_accident():
    """every quaternion this returns is a unit quaternion."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = euler2qter(rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi))
        assert abs(np.linalg.norm([q['u'], q['i'], q['j'], q['k']]) - 1) < 1e-15


def test_grumble_refuses_what_the_m_refuses():
    """the argument count and the angle shapes are checked."""
    with pytest.raises(ValueError, match='incorrect number of input arguments'):
        euler2qter(0.1, 0.2)
    with pytest.raises(ValueError, match='same number of elements'):
        euler2qter(np.array([0.1, 0.2]), np.array([0.3]), np.array([0.4]))
    with pytest.raises(ValueError, match='real scalars or column vectors'):
        euler2qter(np.ones((2, 2)), np.ones((2, 2)), np.ones((2, 2)))
