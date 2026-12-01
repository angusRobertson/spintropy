"""
Tests linear-algebra, angular-momentum, and perturbation utilities. Syntax:

    test_linear_perturbation_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks spin-addition projectors, Rayleigh-Schrodinger
and Van Vleck perturbation theory, analytical Tikhonov inversion,
transfer matrices, and finite-difference Jacobian estimation.

Translated from test_linear_perturbation_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import add_spins, jacobianest, rspert, tikhoind, transfermat, vvpert
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_linear_perturbation_suite():
    """Small analytical linear-algebra cases must match exact matrix and perturbation references."""

    # Check spin-half addition into singlet and triplet irreducible blocks
    multiplicities, projectors = add_spins(1 / 2, 1 / 2)
    test_close(
        'add_spins multiplicities',
        multiplicities,
        np.array([1, 3]),
        1e-14,
        1e-14,
        'two spin-half irreps reduce into one singlet and one triplet',
    )
    projector_sum = projectors[0] @ projectors[0].conj().T + projectors[1] @ projectors[1].conj().T
    test_close(
        'add_spins projector completeness',
        projector_sum,
        np.eye(4),
        1e-13,
        1e-13,
        'singlet and triplet projectors resolve the full product space',
    )
    test_close(
        'add_spins singlet orthonormality',
        projectors[0].conj().T @ projectors[0],
        np.eye(1),
        1e-13,
        1e-13,
        'the singlet projector columns are orthonormal',
    )
    test_close(
        'add_spins triplet orthonormality',
        projectors[1].conj().T @ projectors[1],
        np.eye(3),
        1e-13,
        1e-13,
        'the triplet projector columns are orthonormal',
    )

    # Check second-order perturbation energy shifts for a two-level system
    # DIV: 9fb327f9ea4c25f56cddd6
    base_energy = np.array([0.0, 10.0])
    pert_strength = 0.01
    pert_mat = np.array([[0.0, pert_strength], [pert_strength, 0.0]])
    pert_ref = np.array([-(pert_strength**2) / 10, 10 + pert_strength**2 / 10])
    rs_energy, rs_vectors = rspert(base_energy, pert_mat, 2)
    test_close(
        'rspert two-level energy shifts',
        rs_energy,
        pert_ref,
        1e-13,
        1e-13,
        'second-order RSPT gives the textbook avoided-crossing energy shifts',
    )
    test_close(
        'rspert vector normalisation',
        np.sum(np.abs(rs_vectors) ** 2, axis=0),
        np.ones(2),
        1e-14,
        1e-14,
        'RSPT eigenvectors are column-normalised',
    )

    # Check Van Vleck perturbation theory on the same two-level system
    vv_energy, vv_gen = vvpert(base_energy, pert_mat, 2)
    test_close(
        'vvpert two-level energy shifts',
        vv_energy,
        pert_ref,
        1e-13,
        1e-13,
        'second-order Van Vleck perturbation theory gives the same energy shifts',
    )
    test_close(
        'vvpert anti-Hermitian generator',
        vv_gen + vv_gen.conj().T,
        np.zeros((2, 2)),
        1e-14,
        1e-14,
        'the real Van Vleck generator is antisymmetric for a Hermitian perturbation',
    )

    # Check higher-order Van Vleck perturbation theory against diagonalisation
    base_energy = np.array([-3.0, -1.0, 2.0, 5.0])
    # fmt: off
    pert_mat = np.array([[ 0.0100,           0.0020 + 0.0010j, -0.0010,           0.0005 - 0.0004j],
                         [ 0.0020 - 0.0010j, -0.0070,           0.0012 + 0.0006j, -0.0008],
                         [-0.0010,           0.0012 - 0.0006j,  0.0040,           0.0015 + 0.0007j],
                         [ 0.0005 + 0.0004j, -0.0008,           0.0015 - 0.0007j, -0.0020]])
    # fmt: on
    vv_energy, vv_gen = vvpert(base_energy, pert_mat, 8)
    exact_energy = np.sort(np.real(np.linalg.eigvals(np.diag(base_energy) + pert_mat)))
    test_close(
        'vvpert eighth-order energy shifts',
        np.sort(vv_energy),
        exact_energy,
        1e-12,
        1e-12,
        'eighth-order Van Vleck perturbation theory tracks exact diagonalisation',
    )
    test_close(
        'vvpert higher-order anti-Hermitian generator',
        vv_gen + vv_gen.conj().T,
        np.zeros((4, 4)),
        1e-13,
        1e-13,
        'the higher-order generator remains anti-Hermitian for a Hermitian perturbation',
    )

    # Check the analytical indefinite Tikhonov solution for identity operators
    fit_mat = np.eye(2)
    reg_mat = np.eye(2)
    fit_rhs = np.array([3.0, 6.0])
    reg_param = 1 / 2
    tikh_x, tikh_err, tikh_reg = tikhoind(fit_mat, reg_mat, fit_rhs, reg_param)
    tikh_ref = fit_rhs / (1 + reg_param)
    test_close(
        'tikhoind identity solution',
        tikh_x,
        tikh_ref,
        1e-14,
        1e-14,
        'identity data and regularisation matrices shrink the right-hand side by 1+lambda',
    )
    test_close(
        'tikhoind error signal',
        tikh_err,
        np.linalg.norm(tikh_ref - fit_rhs, 2) ** 2,
        1e-14,
        1e-14,
        'the reported fit error is norm(K*x-y)^2',
    )
    test_close(
        'tikhoind regularisation signal',
        tikh_reg,
        np.linalg.norm(tikh_ref, 2) ** 2,
        1e-14,
        1e-14,
        'the reported regularisation signal is norm(D*x)^2',
    )

    # Check transfer matrix recovery from more vector pairs than dimensions
    amp_inputs = np.array([[1.0, 0.0, 1.0, 2.0], [0.0, 1.0, 1.0, -1.0]])
    transfer_ref = np.array([[2.0, -1.0], [1 / 2, 3.0]])
    amp_outputs = transfer_ref @ amp_inputs
    transfer_obs = transfermat(amp_inputs, amp_outputs)
    test_close(
        'transfermat exact recovery',
        transfer_obs,
        transfer_ref,
        1e-13,
        1e-13,
        'a full-row-rank input stack recovers the exact linear transfer matrix',
    )

    # Check finite-difference Jacobian estimation against analytical derivatives
    jac_fun = lambda x: np.array([x[0] ** 2 + 3 * x[1], np.sin(x[0] * x[1])])
    jac_point = np.array([2.0, 0.3])
    jac_obs, jac_err = jacobianest(jac_fun, jac_point)
    jac_ref = np.array([[4.0, 3.0], [0.3 * np.cos(0.6), 2 * np.cos(0.6)]])
    test_close(
        'jacobianest analytical Jacobian',
        jac_obs,
        jac_ref,
        1e-6,
        1e-6,
        'the finite-difference Jacobian matches the analytical derivative matrix',
    )
    test_true(
        'jacobianest finite error estimates',
        np.all(np.isfinite(jac_err)) and np.all(jac_err >= 0),
        'Jacobian error estimates are finite and non-negative',
    )
