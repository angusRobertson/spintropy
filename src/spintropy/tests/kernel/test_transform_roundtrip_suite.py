"""
Tests deterministic coordinate and tensor transforms. Syntax:

    test_transform_roundtrip_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks transformation functions by using exact geometrical
identities, algebraic inverses, and known tensor decompositions.

Translated from test_transform_roundtrip_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import (
    anax2dcm,
    anax2qter,
    axrh2mat,
    dcm2euler,
    euler2dcm,
    frac2cart,
    mat2axrh,
    mat2sphten,
    qter2anax,
    sphten2mat,
    xyz2sph,
)
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_transform_roundtrip_suite():
    """transform helpers must preserve rotations, coordinates, and tensor decompositions."""

    # Direction-cosine matrices must be orthogonal proper rotations
    R = anax2dcm(np.array([0, 0, 2]), np.pi / 3)
    test_close(
        'anax2dcm orthogonality',
        R.conj().T @ R,
        np.eye(3),
        1e-14,
        1e-14,
        'angle-axis conversion must return an orthogonal rotation matrix',
    )
    test_close(
        'anax2dcm determinant',
        np.linalg.det(R),
        1,
        1e-14,
        1e-14,
        'proper rotations have determinant +1',
    )

    # Quaternion and angle-axis representations must describe the same rotation
    axis = np.array([1, 2, 3])
    angle = 0.37 * np.pi
    q = anax2qter(axis, angle)
    axis_back, angle_back = qter2anax(q)
    R_from_axis = anax2dcm(axis, angle)
    R_from_quat = anax2dcm(axis_back, angle_back)
    test_close(
        'anax2qter/qter2anax rotation',
        R_from_quat,
        R_from_axis,
        1e-14,
        1e-14,
        'quaternion round-trip must preserve the represented rotation',
    )

    # Euler conversion is ill-conditioned in angles, but DCM reconstruction is unique
    angles = np.array([0.21 * np.pi, 0.37 * np.pi, 0.43 * np.pi])
    R = euler2dcm(angles)
    angles_back = dcm2euler(R)
    test_close(
        'dcm2euler/euler2dcm rotation',
        euler2dcm(angles_back),
        R,
        1e-14,
        1e-14,
        'Euler-angle recovery must reconstruct the original active ZYZ rotation to machine precision',
    )

    # Axiality/rhombicity to matrix with zero Euler angles gives the Mehring-order eigenvalues
    iso = 4
    ax = 6
    rh = 2
    M = axrh2mat(iso, ax, rh, 0, 0, 0)
    M_ref = np.diag([iso - (ax + 3 * rh) / 6, iso - (ax - 3 * rh) / 6, iso + ax / 3])
    test_close(
        'axrh2mat principal values',
        M,
        M_ref,
        1e-14,
        1e-14,
        'zero-angle axiality/rhombicity conversion must place principal values on the diagonal',
    )
    iso_back, ax_back, rh_back, eigvals = mat2axrh(M_ref)
    test_close(
        'mat2axrh isotropic part',
        iso_back,
        np.mean(np.diag(M_ref)),
        1e-14,
        1e-14,
        'the isotropic part is the mean principal value',
    )
    test_close(
        'mat2axrh axiality',
        ax_back,
        2 * eigvals[2] - (eigvals[0] + eigvals[1]),
        1e-14,
        1e-14,
        'mat2axrh axiality is 2*zz-(xx+yy) in Mehring order',
    )
    test_close(
        'mat2axrh rhombicity',
        rh_back,
        eigvals[1] - eigvals[0],
        1e-14,
        1e-14,
        'mat2axrh rhombicity is yy-xx in Mehring order',
    )

    # Cartesian and irreducible spherical tensor representations are algebraic inverses
    T = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
    r0, r1, r2 = mat2sphten(T)
    T_back = sphten2mat(r0, r1, r2)
    test_close(
        'mat2sphten/sphten2mat',
        T_back,
        T,
        1e-13,
        1e-13,
        'the nine spherical tensor components span all 3x3 Cartesian tensors',
    )

    # Fractional crystallographic coordinates in an orthorhombic cell scale by cell edges
    ABC = np.array([[0, 0, 0], [1 / 2, 1 / 3, 1 / 4], [1, 1, 1]])
    XYZ, va, vb, vc = frac2cart(2, 3, 4, 90, 90, 90, ABC)
    test_close(
        'frac2cart orthorhombic coordinates',
        XYZ,
        ABC @ np.diag([2, 3, 4]),
        1e-14,
        1e-14,
        'orthorhombic fractional coordinates scale independently along a, b, and c',
    )
    # DIV: 855fc249a280ed3b1c033d
    test_close(
        'frac2cart primitive vectors',
        np.column_stack((va, vb, vc)),
        np.diag([2, 3, 4]),
        1e-14,
        1e-14,
        'orthorhombic primitive vectors are the Cartesian unit-cell edges',
    )

    # Spherical coordinates use ISO radius/inclination/azimuth convention
    # DIV: 567c26c5532143f050c901
    r, theta, phi = xyz2sph(np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1]))
    test_close(
        'xyz2sph radius',
        r,
        np.array([1, 1, 1]),
        1e-14,
        1e-14,
        'unit Cartesian basis vectors have unit radius',
    )
    test_close(
        'xyz2sph inclination',
        theta,
        np.array([np.pi / 2, np.pi / 2, 0]),
        1e-14,
        1e-14,
        'inclination is measured down from the positive z axis',
    )
    test_close(
        'xyz2sph azimuth',
        phi,
        np.array([0, np.pi / 2, 0]),
        1e-14,
        1e-14,
        'azimuth is measured in the xy plane from the positive x axis',
    )
