"""
Tests tensor transform helpers. Syntax:

    test_transform_tensor_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks interaction tensor parametrisations, spherical tensor
round-trips, quadrupolar conversions, axial symmetrisation, and simple
Hamiltonian decomposition.

Translated from test_transform_tensor_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import (
    anas2mat,
    axis_tsymm,
    axrh2mat,
    castep2nqi,
    eeqq2nqi,
    euler2dcm,
    ham2nqi,
    ias2mat,
    mat2axrh,
    mat2ias,
    mat2sphten,
    pauli,
    qform2sph,
    sphten2mat,
    spsk2mat,
    stev2sph,
    tsm2param,
    weblab2nqi,
    zfs2mat,
)
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_transform_tensor_suite():
    """tensor transforms must preserve their algebraic definitions and round-trips."""

    # Check Haeberlen anisotropy and asymmetry at zero Euler angles
    iso = 10
    aniso = 6
    asym = 0.25
    red_aniso = 2 * aniso / 3
    M_ref = np.diag([iso - red_aniso * (1 + asym) / 2, iso - red_aniso * (1 - asym) / 2, iso + red_aniso])
    M = anas2mat(iso, aniso, asym, 0, 0, 0)
    test_close(
        'anas2mat principal values',
        M,
        M_ref,
        1e-15,
        1e-15,
        'zero Euler angles must return the Haeberlen principal-axis tensor',
    )

    # Check axiality and rhombicity matrix construction
    iso = 4
    ax = 6
    rh = 2
    M_ref = np.diag([2.0, 4.0, 6.0])
    M = axrh2mat(iso, ax, rh, 0, 0, 0)
    test_close(
        'axrh2mat principal values',
        M,
        M_ref,
        1e-15,
        1e-15,
        'axiality 2*zz-(xx+yy) and rhombicity yy-xx define the principal values',
    )
    iso_obs, ax_obs, rh_obs, eigs_obs = mat2axrh(M_ref)
    test_close(
        'mat2axrh isotropic part',
        iso_obs,
        4,
        1e-15,
        1e-15,
        'the isotropic part is the average of the three eigenvalues',
    )
    test_close(
        'mat2axrh axiality',
        ax_obs,
        6,
        1e-15,
        1e-15,
        'mat2axrh reports 2*zz-(xx+yy) for Mehring-ordered eigenvalues',
    )
    test_close(
        'mat2axrh rhombicity',
        rh_obs,
        2,
        1e-15,
        1e-15,
        'mat2axrh reports yy-xx for Mehring-ordered eigenvalues',
    )
    test_close(
        'mat2axrh eigenvalue order',
        eigs_obs,
        np.array([2.0, 4.0, 6.0]),
        1e-15,
        1e-15,
        'Mehring order sorts the principal values as xx<=yy<=zz',
    )

    # Check span and skew construction in the Herzfeld-Berger convention
    iso = 5
    span = 6
    skew = 0.5
    M_ref = np.diag([1.5, 6.0, 7.5])
    M = spsk2mat(iso, span, skew, 0, 0, 0)
    test_close(
        'spsk2mat principal values',
        M,
        M_ref,
        1e-15,
        1e-15,
        'span is zz-xx, and skew fixes the middle eigenvalue displacement from isotropy',
    )

    # Check zero-field splitting tensor construction
    D = 9
    E = 2
    M_ref = np.diag([-1.0, -5.0, 6.0])
    M = zfs2mat(D, E, 0, 0, 0)
    test_close(
        'zfs2mat principal values',
        M,
        M_ref,
        1e-15,
        1e-15,
        'D and E define [-D/3+E,-D/3-E,2D/3] in the principal frame',
    )
    test_close(
        'zfs2mat tracelessness',
        np.trace(M),
        0,
        1e-15,
        1e-15,
        'zero-field splitting tensors are traceless by definition',
    )

    # Check isotropic-antisymmetric-symmetric decomposition and reconstruction
    C = np.array([[1.0, 2.0, -3.0], [4.0, -5.0, 6.0], [7.0, 8.0, 9.0]])
    a, d, A = mat2ias(C)
    C_obs = ias2mat(a, d, A)
    test_close(
        'mat2ias isotropic scalar',
        a,
        np.trace(C) / 3,
        1e-15,
        1e-15,
        'the isotropic scalar is one third of the Cartesian trace',
    )
    test_close(
        'mat2ias symmetric traceless part',
        np.trace(A),
        0,
        1e-15,
        1e-15,
        'the symmetric residual must be traceless after removing the isotropic part',
    )
    test_close(
        'mat2ias symmetric part',
        A,
        A.T,
        1e-15,
        1e-15,
        'the rank-two residual of the IAS decomposition is symmetric',
    )
    test_close(
        'ias2mat round-trip',
        C_obs,
        C,
        1e-15,
        1e-15,
        'IAS reconstruction must recover every element of the original 3x3 matrix',
    )

    # Round-trip the Cartesian tensor through irreducible spherical components
    rank0, rank1, rank2 = mat2sphten(C)
    C_obs = sphten2mat(rank0, rank1, rank2)
    test_close(
        'mat2sphten sphten2mat round-trip',
        C_obs,
        C,
        1e-15,
        1e-15,
        'the nine spherical tensor coefficients form a complete Cartesian tensor basis',
    )

    # Check spherical harmonic coefficients of an isotropic quadratic form
    r0, r1, r2 = qform2sph(3 * np.eye(3))
    test_close(
        'qform2sph isotropic rank zero',
        r0,
        6 * np.sqrt(np.pi),
        1e-15,
        1e-15,
        'an isotropic quadratic form contributes only to Y00 with coefficient 2*sqrt(pi)*a',
    )
    test_close(
        'qform2sph isotropic rank one',
        r1,
        np.zeros(3),
        1e-15,
        1e-15,
        'a symmetric quadratic form has no vector spherical harmonic component',
    )
    test_close(
        'qform2sph isotropic rank two',
        r2,
        np.zeros(5),
        1e-15,
        1e-15,
        'an isotropic quadratic form has no rank-two anisotropy',
    )

    # Check the axial Stevens q=0 component through the rank-one transform
    Bkq = stev2sph(1, np.array([0.0, 1.0, 0.0]))
    test_close(
        'stev2sph rank-one axial component',
        Bkq,
        np.array([0.0, 1.0, 0.0]),
        1e-15,
        1e-15,
        'the q=0 rank-one Stevens component is already the axial spherical component',
    )

    # Check traceless symmetric matrix parameter extraction
    T = np.diag([-2.0, -1.0, 3.0])
    ax_obs, rh_obs, angles_obs = tsm2param(T)
    test_close(
        'tsm2param axiality',
        ax_obs,
        9,
        1e-12,
        1e-12,
        'Mehring axiality for [-2,-1,3] is 2*3-(-2-1)',
    )
    test_close(
        'tsm2param rhombicity',
        rh_obs,
        1,
        1e-12,
        1e-12,
        'Mehring rhombicity for [-2,-1,3] is yy-xx',
    )
    test_close(
        'tsm2param orientation reconstruction',
        euler2dcm(angles_obs) @ T @ euler2dcm(angles_obs).T,
        T,
        1e-7,
        1e-7,
        'the returned Euler angles must reconstruct the principal-frame tensor to optimiser tolerance',
    )

    # Check quadrupolar tensor construction at zero Euler angles
    Cq = 1200
    eta = 0.2
    spin_q = 1
    Q_ref = np.diag([-240.0, -360.0, 600.0])
    Q = eeqq2nqi(Cq, eta, spin_q, np.array([0.0, 0.0, 0.0]))
    test_close(
        'eeqq2nqi principal values',
        Q,
        Q_ref,
        1e-12,
        1e-15,
        'Cq and eta define a traceless quadrupolar tensor with principal values XX, YY, and ZZ',
    )

    # Check CASTEP electric-field-gradient scaling convention
    V = np.diag([-1.0, -2.0, 3.0])
    quad_moment = 0.2
    scale = 9.717362e21 * (quad_moment * 1e-28) * 1.60217657e-19 / (6.62606957e-34 * 2 * spin_q * (2 * spin_q - 1))
    Q = castep2nqi(V, quad_moment, spin_q)
    test_close(
        'castep2nqi scaling',
        Q,
        scale * V,
        1e-9,
        1e-15,
        'CASTEP atomic-unit EFG tensors are scaled by e*q*Q/h/[2I(2I-1)]',
    )

    # Check WebLab cone convention delegation for two sites
    alpha = 0.11
    theta = 0.42
    phi = 0.73
    Q1, Q2 = weblab2nqi(Cq, eta, spin_q, alpha, theta, phi)
    test_close(
        'weblab2nqi first two-site tensor',
        Q1,
        eeqq2nqi(Cq, eta, spin_q, np.array([-phi / 2, theta, alpha])),
        1e-12,
        1e-15,
        'the first two-site WebLab tensor uses Euler angles [-phi/2 theta alpha]',
    )
    test_close(
        'weblab2nqi second two-site tensor',
        Q2,
        eeqq2nqi(Cq, eta, spin_q, np.array([+phi / 2, theta, alpha])),
        1e-12,
        1e-15,
        'the second two-site WebLab tensor uses Euler angles [+phi/2 theta alpha]',
    )

    # Check rotational averaging around the z axis
    T = np.diag([1.0, 3.0, 5.0])
    T_obs = axis_tsymm(T, np.array([0.0, 0.0, 1.0]))
    T_ref = np.diag([2.0, 2.0, 5.0])
    test_close(
        'axis_tsymm z-axis average',
        T_obs,
        T_ref,
        1e-12,
        1e-12,
        'full rotation around z averages xx and yy while preserving zz',
    )

    # Check spin-half Hamiltonian decomposition into Zeeman terms
    S = pauli(2)
    omega = np.array([11.0, -7.0, 5.0])
    H = (omega[0] * S['x'] + omega[1] * S['y'] + omega[2] * S['z']).toarray()
    omega_obs, Q_obs = ham2nqi(H)
    test_close(
        'ham2nqi spin-half Zeeman vector',
        omega_obs,
        omega,
        1e-12,
        1e-12,
        'a spin-half traceless Hermitian Hamiltonian is fully described by its Zeeman vector',
    )
    test_close(
        'ham2nqi spin-half quadrupole zero',
        Q_obs,
        np.zeros((3, 3)),
        1e-15,
        1e-15,
        'spin one half has no independent quadrupolar tensor term',
    )
