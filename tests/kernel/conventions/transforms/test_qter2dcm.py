"""Tests for kernel/conventions/transforms/qter2dcm.py.

`qter2dcm` belongs to Spinach's own quaternion family, whose content is a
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

from typing import Any

import numpy as np
import pytest

from spintropy import qter2dcm, euler2dcm, euler2qter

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
    """the DCM must match MATLAB element for element."""
    assert np.max(np.abs(qter2dcm(ML_QUAT) - ML_DCM)) < 1e-15


def test_is_the_active_convention_and_not_its_transpose():
    """the Aerospace Toolbox answer is the transpose, and is the wrong one."""
    R = euler2dcm(*ML_EULERS)
    assert np.max(np.abs(qter2dcm(euler2qter(*ML_EULERS)) - R)) < 1e-14


def test_a_z_rotation_is_a_z_rotation():
    """a quaternion about Z must give the euler2dcm Z rotation."""
    gam = 0.31
    q = {'u': np.cos(gam / 2), 'i': 0.0, 'j': 0.0, 'k': np.sin(gam / 2)}
    assert np.max(np.abs(qter2dcm(q) - euler2dcm(0, 0, gam))) < 1e-14


def test_the_output_is_a_proper_rotation():
    """orthogonal, with unit determinant."""
    R = qter2dcm(ML_QUAT)
    assert np.max(np.abs(R.T @ R - np.eye(3))) < 1e-14
    assert abs(np.linalg.det(R) - 1) < 1e-14


def test_the_input_is_normalised_rather_than_refused():
    """a non-unit quaternion is scaled, exactly as the .m does."""
    scaled = {k: 3.7 * v for k, v in ML_QUAT.items()}
    assert np.max(np.abs(qter2dcm(scaled) - qter2dcm(ML_QUAT))) < 1e-14


def test_a_general_quaternion_matches_a_second_matlab_measurement():
    """qter2dcm.m on u=0.3, i=-0.2, j=0.7, k=0.1, R2025b, to 17 significant figures."""
    # fmt: off
    expected = np.array([[-0.58730158730158699, -0.53968253968253965,  0.60317460317460303],
                         [-0.34920634920634919,  0.84126984126984128,  0.41269841269841268],
                         [-0.73015873015873001,  0.031746031746031744, -0.68253968253968211]])
    # fmt: on
    assert np.max(np.abs(qter2dcm({'u': 0.3, 'i': -0.2, 'j': 0.7, 'k': 0.1}) - expected)) < 1e-15


@pytest.mark.parametrize(
    'spell',
    [
        lambda value: np.array([value]),
        lambda value: np.array([[value]]),
        lambda value: np.array([[[value]]]),
        lambda value: np.array(value),
    ],
    ids=['1', '1x1', '1x1x1', '0d'],
)
def test_a_size_1_component_gives_the_scalar_answer(spell):
    """MATLAB's scalar is a 1x1 array, and its DCM is 3x3: the numpy spellings of it must be too."""
    scalars = {'u': 0.3, 'i': -0.2, 'j': 0.7, 'k': 0.1}
    reference = qter2dcm(scalars)
    arrays: dict[str, Any] = {key: spell(value) for key, value in scalars.items()}
    answer = qter2dcm(arrays)
    assert answer.shape == (3, 3)
    assert np.array_equal(answer, reference)


@pytest.mark.parametrize('key', ['u', 'i', 'j', 'k'])
def test_one_size_1_component_among_scalars(key):
    """A mixture is one quaternion in MATLAB, and must not stop the norm or the matrix."""
    scalars = {'u': 0.3, 'i': -0.2, 'j': 0.7, 'k': 0.1}
    mixed: dict[str, Any] = dict(scalars)
    mixed[key] = np.array([[scalars[key]]])
    answer = qter2dcm(mixed)
    assert answer.shape == (3, 3)
    assert np.array_equal(answer, qter2dcm(scalars))


def test_a_size_1_vanishing_norm_is_still_refused():
    """The norm check of the .m sees the same four numbers."""
    with pytest.raises(ValueError, match='significantly non-zero'):
        qter2dcm({'u': np.array([0.0]), 'i': 0.0, 'j': np.array([[0.0]]), 'k': 0.0})


def test_single_precision_components_stay_single():
    """The class of the input carries through, as it does in MATLAB."""
    singles = {key: np.float32(value) for key, value in {'u': 0.3, 'i': -0.2, 'j': 0.7, 'k': 0.1}.items()}
    assert qter2dcm(singles).dtype == np.float32
    assert qter2dcm({key: np.array([value]) for key, value in singles.items()}).dtype == np.float32


def test_grumble_refuses_what_the_m_refuses():
    """missing fields, non-scalars and a vanishing norm."""
    with pytest.raises(ValueError, match='must contain u, i, j, and k'):
        qter2dcm({'u': 1.0, 'i': 0.0, 'j': 0.0})
    with pytest.raises(ValueError, match='real scalars'):
        # deliberately malformed, so the annotation has to be the wide one
        not_scalar: dict[str, Any] = {'u': np.array([1.0, 2.0]), 'i': 0.0, 'j': 0.0, 'k': 0.0}
        qter2dcm(not_scalar)
    with pytest.raises(ValueError, match='significantly non-zero'):
        qter2dcm({'u': 0.0, 'i': 0.0, 'j': 0.0, 'k': 0.0})
