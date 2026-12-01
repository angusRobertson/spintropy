"""Tests for kernel/conventions/transforms/tsm2param.py.

tsm2param.m calls eig on a matrix that is always exactly symmetric: the
five-element form is assembled symmetric, and grumble refuses a nine-element
M unless issymmetric holds exactly. On T0 below, a degenerate symmetric case,
MATLAB's eig gives an orthonormal V, so V*det(V) is a proper rotation.
tsm2param diagonalises with np.linalg.eigh, which promises an orthonormal V:
the general solver np.linalg.eig makes no such promise inside a degenerate
eigenspace, so for an axial tensor (rh = 0) away from its principal frame its
V*det(V) is not a rotation and dcm2euler raises. The grumble tests exact
symmetry, as MATLAB's issymmetric does, not np.allclose(M, M.T), and does not
reshape a flat nine-element vector into a matrix that MATLAB's issymmetric
never sees as square.

Ground truth is MATLAB R2026a, running the live
kernel/conventions/transforms/tsm2param.m directly, in a probe
that makes no create() call:

    T0  eig([0 1 1;1 0 1;1 1 0])  -> D = [-1 -1 2] ascending, norm(V'*V-eye(3),1) = 8.0e-16
    T1  tsm2param of the same     -> ax = 6, rh = 4.44e-16,
                                     angles = [0.785398163397449 0.955316618124509 2.59771412444245],
                                     reconstruction error 1.0e-15, R(:,3) = [1 1 1]/sqrt(3)
    T2  [0 1 1;1+1e-12 0 1;1 1 0] -> 'M must be symmetric.'
    T3  [0 1 1 1 0 1 1 1 0]       -> 'M must be symmetric.' (issymmetric(1:9) = 0)
    T4  [1 0 0;0 1 0;0 0 -1]      -> 'M must be traceless.'
    T5  [1 2 3 4]                 -> 'M must have either nine or five elements.'
    T6  [1i 0 0 0 0]              -> 'M must be a real numeric array.'
    T7  {1}                       -> 'M must be a real numeric array.'
    T8  R*diag([-2 1 1])*R', R=euler2dcm(0.3,1.1,2.0), five-element form -> ax = 3, rh = 3
    T9  [-2 0 0 -1 0]             -> ax = 9, rh = 1

The Euler angles of a degenerate tensor are not unique: any rotation about the
unique axis is as good as any other, and which one comes back depends on the
LAPACK eigenvector basis. So the tests pin the invariants, not MATLAB's angles.
They check ax, rh, and the identity R*diag(dX,dY,dZ)*R' == M, where
R = euler2dcm(angles) and the Mehring principal values are recovered from ax and
rh alone (dZ = ax/3, dY = (rh-dZ)/2, dX = (-rh-dZ)/2 for a traceless tensor).
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import euler2dcm, tsm2param


def _principal_values(ax: float, rh: float) -> np.ndarray:
    """Mehring-ordered principal values [dX, dY, dZ] of a traceless tensor from its ax and rh."""

    dZ = ax / 3
    return np.array([(-rh - dZ) / 2, (rh - dZ) / 2, dZ])


def _five(M: np.ndarray) -> np.ndarray:
    """The five independent elements [Mxx, Mxy, Mxz, Myy, Myz]."""

    return np.array([M[0, 0], M[0, 1], M[0, 2], M[1, 1], M[1, 2]])


def _assert_reconstructs(M: np.ndarray, ax: float, rh: float, angles: np.ndarray) -> np.ndarray:
    """R*diag(dX,dY,dZ)*R' must give back M, with R a proper rotation."""

    R = euler2dcm(angles)
    np.testing.assert_allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(R @ np.diag(_principal_values(ax, rh)) @ R.T, M, rtol=0, atol=1e-12)
    return R


def test_axial_tensor_away_from_its_principal_frame():
    """MATLAB T1: eigenvalues 2,-1,-1, unique axis along [1,1,1]."""

    M = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    ax, rh, angles = tsm2param(M)
    assert ax == pytest.approx(6.0, abs=1e-12)
    assert rh == pytest.approx(0.0, abs=1e-12)
    R = _assert_reconstructs(M, ax, rh, angles)
    np.testing.assert_allclose(np.abs(R[:, 2]), np.ones(3) / np.sqrt(3), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    'principal, ax_ref, rh_ref',
    [((-1.0, -1.0, 2.0), 6.0, 0.0), ((-2.0, 1.0, 1.0), 3.0, 3.0), ((-3.0, 1.0, 2.0), 6.0, 4.0)],
    ids=['axial-prolate', 'axial-oblate', 'rhombic'],
)
def test_random_orientations_of_axial_and_rhombic_tensors(principal, ax_ref, rh_ref):
    """MATLAB T8 for one orientation of diag(-2,1,1); here 200 seeded orientations of each."""

    rng = np.random.default_rng(55381)
    for _ in range(200):
        R0 = euler2dcm(rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi))
        M = R0 @ np.diag(principal) @ R0.T
        M5 = _five(M)
        ax, rh, angles = tsm2param(M5)
        assert ax == pytest.approx(ax_ref, abs=1e-12)
        assert rh == pytest.approx(rh_ref, abs=1e-12)
        M_sym = np.array([[M5[0], M5[1], M5[2]], [M5[1], M5[3], M5[4]], [M5[2], M5[4], -M5[0] - M5[3]]])
        _assert_reconstructs(M_sym, ax, rh, angles)


def test_matlab_t8_orientation():
    """MATLAB T8: R*diag([-2 1 1])*R' at R = euler2dcm(0.3,1.1,2.0) gives ax = 3, rh = 3."""

    R0 = euler2dcm(0.3, 1.1, 2.0)
    M = R0 @ np.diag([-2.0, 1.0, 1.0]) @ R0.T
    ax, rh, angles = tsm2param(_five(M))
    assert ax == pytest.approx(3.0, abs=1e-12)
    assert rh == pytest.approx(3.0, abs=1e-12)


def test_five_element_form_of_a_principal_frame_tensor():
    """MATLAB T9: [-2 0 0 -1 0] is diag(-2,-1,3), so ax = 9 and rh = 1."""

    ax, rh, angles = tsm2param(np.array([-2.0, 0.0, 0.0, -1.0, 0.0]))
    assert ax == pytest.approx(9.0, abs=1e-12)
    assert rh == pytest.approx(1.0, abs=1e-12)
    _assert_reconstructs(np.diag([-2.0, -1.0, 3.0]), ax, rh, angles)


@pytest.mark.parametrize(
    'M, message',
    [
        (np.array([[0.0, 1.0, 1.0], [1.0 + 1e-12, 0.0, 1.0], [1.0, 1.0, 0.0]]), 'M must be symmetric.'),
        (np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]), 'M must be symmetric.'),
        (np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]), 'M must be traceless.'),
        (np.array([1.0, 2.0, 3.0, 4.0]), 'M must have either nine or five elements.'),
        (np.array([1j, 0, 0, 0, 0]), 'M must be a real numeric array.'),
        (np.array(['a'] * 5), 'M must be a real numeric array.'),
    ],
    ids=['T2-nearly-symmetric', 'T3-flat-nine', 'T4-trace', 'T5-numel', 'T6-complex', 'T7-non-numeric'],
)
def test_grumble_raises_matlab_messages(M, message):
    """MATLAB T2-T7: each grumble clause, with upstream's message verbatim."""

    with pytest.raises(ValueError) as caught:
        tsm2param(M)
    assert str(caught.value) == message
