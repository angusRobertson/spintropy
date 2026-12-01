"""
Detailed unit test for ttclass/amensolve against dense references.

The test builds structured positive-definite tensor-train linear systems,
solves them with AMEn, and compares the result against dense direct solves
and dense residuals. The cases include exact small systems, a dense-reference
case of dimension 2000, a zero-enrichment regression, and a nonsymmetric
finite-output smoke.

Translated from amensolve_test_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.amensolve import amensolve
from spintropy.kernel.overloads.ttclass.ctranspose import ctranspose
from spintropy.kernel.overloads.ttclass.ranks import ranks
from spintropy.kernel.overloads.ttclass.shrink import shrink
from spintropy.kernel.overloads.ttclass.sizes import sizes
from spintropy.kernel.overloads.ttclass.unit_like import unit_like


def amensolve_test_1():
    """Detailed unit test for ttclass/amensolve against dense references."""

    # Initialise the random number generator
    # DIV: db0f94bf1938b46ad2cae0
    np.random.seed(1)

    # Build the main accuracy test cases
    cases = [
        {
            'name': 'small_exact',
            'dims': [5, 4, 3, 2],
            'nterms_A': 3,
            'nterms_y': 2,
            'diag_shift': 5e-2,
            'tol': 1e-10,
            'opts': {
                'nswp': 80,
                'init_guess_rank': 2,
                'enrichment_rank': 4,
                'rmax': 24,
                'max_full_size': 600,
                'local_iters': 150,
                'verb': 0,
            },
            'err_factor': 200,
            'res_factor': 50,
        },
        {
            'name': 'medium_balanced',
            'dims': [10, 10, 10],
            'nterms_A': 3,
            'nterms_y': 2,
            'diag_shift': 8e-2,
            'tol': 1e-8,
            'opts': {
                'nswp': 120,
                'init_guess_rank': 2,
                'enrichment_rank': 6,
                'rmax': 32,
                'max_full_size': 500,
                'local_iters': 220,
                'verb': 0,
            },
            'err_factor': 500,
            'res_factor': 80,
        },
        {
            'name': 'large_2000',
            'dims': [20, 10, 10],
            'nterms_A': 2,
            'nterms_y': 2,
            'diag_shift': 1e-1,
            'tol': 2e-8,
            'opts': {
                'nswp': 140,
                'init_guess_rank': 2,
                'enrichment_rank': 6,
                'rmax': 24,
                'max_full_size': 450,
                'local_iters': 260,
                'verb': 0,
            },
            'err_factor': 600,
            'res_factor': 100,
        },
    ]

    # Run the main dense-reference tests
    # DIV: 4222e931a40c4efdeb920a
    for n in range(1, len(cases) + 1):
        # Pull out the current case
        case_data = cases[n - 1]

        # Build the operator, right-hand side, and dense references
        A_tt, y_tt, A_dense, y_dense, x_dense, norm_x = _build_spd_case(
            case_data['dims'], case_data['nterms_A'], case_data['nterms_y'], case_data['diag_shift'], n
        )

        # Run the AMEn solve
        x_tt = amensolve(A_tt, y_tt, case_data['tol'], case_data['opts'])
        x_amen = x_tt.full()

        # Compute the achieved relative solution error
        rel_err = np.linalg.norm(x_amen - x_dense, 2) / max(norm_x, np.finfo(float).eps)

        # Check the residual against the dense system
        rel_res = np.linalg.norm(A_dense @ x_amen - y_dense, 2) / max(np.linalg.norm(y_dense, 2), np.finfo(float).eps)

        # Practical acceptance thresholds for an iterative approximate solver
        err_lim = max(case_data['err_factor'] * case_data['tol'], 1e-10)
        res_lim = max(case_data['res_factor'] * case_data['tol'], 1e-10)

        # Check the dense-reference agreement
        if rel_err > err_lim:
            raise RuntimeError(
                f'amensolve_test_1({case_data["name"]}): relative solution error {rel_err:.3e} exceeds {err_lim:.3e}.'
            )

        # Check the residual contract
        if rel_res > res_lim:
            raise RuntimeError(
                f'amensolve_test_1({case_data["name"]}): relative residual {rel_res:.3e} exceeds {res_lim:.3e}.'
            )

        # Check that the result is a single tensor train
        if x_tt.ntrains != 1:
            raise RuntimeError(f'amensolve_test_1({case_data["name"]}): amensolve output is not a single tensor train.')

        # Check that the physical dimensions are preserved
        # DIV: 83332a2624d8c057bf2ba4
        if np.any(sizes(x_tt)[:, 1] != 1) or np.any(sizes(x_tt)[:, 0] != sizes(A_tt)[:, 1]):
            raise RuntimeError(
                f'amensolve_test_1({case_data["name"]}): output mode sizes do not match the linear system.'
            )

        # Check that no non-finite numbers appeared
        if not np.all(np.isfinite(x_amen)):
            raise RuntimeError(f'amensolve_test_1({case_data["name"]}): non-finite values detected in the result.')

        # Report progress
        print(
            f'amensolve_test_1: {case_data["name"]} passed, dim={x_dense.size}, '
            f'relerr={rel_err:3.3e}, relres={rel_res:3.3e}, maxrank={int(np.max(ranks(x_tt)))}'
        )

    # Reproducibility check on a medium problem
    A_rep, y_rep, _, _, x_rep, norm_rep = _build_spd_case([10, 10, 10], 3, 2, 8e-2, 99)
    opts_rep = {
        'nswp': 120,
        'init_guess_rank': 2,
        'enrichment_rank': 6,
        'rmax': 32,
        'max_full_size': 500,
        'local_iters': 220,
        'verb': 0,
    }
    np.random.seed(12345)
    x_one = amensolve(A_rep, y_rep, 1e-8, opts_rep)
    np.random.seed(12345)
    x_two = amensolve(A_rep, y_rep, 1e-8, opts_rep)
    err_one = np.linalg.norm(x_one.full() - x_rep, 2) / max(norm_rep, np.finfo(float).eps)
    err_two = np.linalg.norm(x_two.full() - x_rep, 2) / max(norm_rep, np.finfo(float).eps)
    if abs(err_one - err_two) > 1e-11:
        raise RuntimeError('amensolve_test_1: reproducibility check failed, relative errors differ.')
    print(f'amensolve_test_1: reproducibility passed, relerr={err_one:3.3e}')

    # Zero-enrichment regression on a dense-reference system
    A_zero, y_zero, A_zero_dense, y_zero_dense, x_zero_dense, norm_zero = _build_spd_case([8, 10, 10], 3, 2, 8e-2, 77)
    x_zero = amensolve(
        A_zero,
        y_zero,
        1e-8,
        {
            'nswp': 140,
            'init_guess_rank': 2,
            'enrichment_rank': 0,
            'rmax': 32,
            'max_full_size': 400,
            'local_iters': 220,
            'verb': 0,
        },
    )
    x_zero_full = x_zero.full()
    err_zero = np.linalg.norm(x_zero_full - x_zero_dense, 2) / max(norm_zero, np.finfo(float).eps)
    res_zero = np.linalg.norm(A_zero_dense @ x_zero_full - y_zero_dense, 2) / max(
        np.linalg.norm(y_zero_dense, 2), np.finfo(float).eps
    )
    if (not np.isfinite(err_zero)) or (not np.isfinite(res_zero)):
        raise RuntimeError('amensolve_test_1: zero-enrichment regression produced non-finite output.')
    print(
        f'amensolve_test_1: zero_enrichment passed, dim={x_zero_dense.size}, '
        f'relerr={err_zero:3.3e}, relres={res_zero:3.3e}, maxrank={int(np.max(ranks(x_zero)))}'
    )

    # Nonsymmetric smoke test: this path is not the main contract of amensolve,
    # but it should still return a finite answer on a modest dense-reference case.
    A_ns_tt, y_ns_tt, A_ns_dense, y_ns_dense, _, _ = _build_nonsym_case([6, 6, 5], 4, 4, 123)
    x_ns = amensolve(
        A_ns_tt,
        y_ns_tt,
        1e-8,
        {
            'nswp': 80,
            'init_guess_rank': 2,
            'enrichment_rank': 2,
            'rmax': 32,
            'max_full_size': 300,
            'local_iters': 120,
            'verb': 0,
        },
    )
    x_ns_full = x_ns.full()
    res_ns = np.linalg.norm(A_ns_dense @ x_ns_full - y_ns_dense, 2) / max(
        np.linalg.norm(y_ns_dense, 2), np.finfo(float).eps
    )
    if (not np.all(np.isfinite(x_ns_full))) or (not np.isfinite(res_ns)):
        raise RuntimeError('amensolve_test_1: nonsymmetric smoke test produced a non-finite result.')
    print(
        f'amensolve_test_1: nonsymmetric smoke passed, dim={x_ns_full.size}, '
        f'relres={res_ns:3.3e}, maxrank={int(np.max(ranks(x_ns)))}'
    )

    # Final report
    print('amensolve_test_1: all tests passed.')


def _build_spd_case(dims, nterms_A, nterms_y, diag_shift, seed):
    """Build a Hermitian positive-definite tensor train system with dense references."""

    # Reset the random number generator for this case
    np.random.seed(seed)

    # Build a buffered operator factor B and a buffered exact solution x
    B_terms = _build_rectangular_terms(dims, nterms_A)
    x_terms = _build_vector_terms(dims, nterms_y)

    # Instantiate tensor trains
    B_tt = TtClass(np.ones(nterms_A), B_terms, np.zeros(nterms_A))
    x_exact_tt = TtClass(np.ones(nterms_y), x_terms, np.zeros(nterms_y))

    # Form a Hermitian positive-definite system and the right-hand side
    A_tt = shrink(ctranspose(B_tt) @ B_tt + diag_shift * unit_like(ctranspose(B_tt) @ B_tt))
    y_tt = shrink(A_tt @ x_exact_tt)

    # Dense references
    A_dense = A_tt.full()
    x_dense = x_exact_tt.full()
    y_dense = A_dense @ x_dense
    norm_x = np.linalg.norm(x_dense, 2)

    return A_tt, y_tt, A_dense, y_dense, x_dense, norm_x


def _build_nonsym_case(dims, nterms_A, nterms_y, seed):
    """Build a nonsymmetric tensor train system with dense references."""

    # Reset the random number generator for this case
    np.random.seed(seed)

    # Build operator and exact solution factors
    A_terms = _build_rectangular_terms(dims, nterms_A)
    x_terms = _build_vector_terms(dims, nterms_y)

    # Instantiate tensor trains
    A_base = TtClass(np.ones(nterms_A), A_terms, np.zeros(nterms_A))
    x_exact_tt = TtClass(np.ones(nterms_y), x_terms, np.zeros(nterms_y))

    # Add a small identity component to keep the matrix well-conditioned enough
    A_tt = shrink(A_base + 0.5 * unit_like(A_base))
    y_tt = shrink(A_tt @ x_exact_tt)

    # Dense references
    A_dense = A_tt.full()
    x_dense = x_exact_tt.full()
    y_dense = A_dense @ x_dense
    norm_x = np.linalg.norm(x_dense, 2)

    return A_tt, y_tt, A_dense, y_dense, x_dense, norm_x


def _build_rectangular_terms(dims, nterms):
    """Build random square Kronecker factors for the operator trains."""

    # Read the number of cores
    ncores = len(dims)

    # Preallocate storage
    terms = [[None] * nterms for _ in range(ncores)]

    # Build all Kronecker factors
    for n in range(nterms):
        for k in range(ncores):
            # Random complex matrix with controlled spectral scale
            current_factor = np.random.randn(dims[k], dims[k]) + 1j * np.random.randn(dims[k], dims[k])
            current_factor = current_factor / np.sqrt(dims[k])
            if n == k:
                current_factor = current_factor + np.eye(dims[k])
            terms[k][n] = current_factor

    return terms


def _build_vector_terms(dims, nterms):
    """Build random column-vector Kronecker factors for the solution trains."""

    # Read the number of cores
    ncores = len(dims)

    # Preallocate storage
    terms = [[None] * nterms for _ in range(ncores)]

    # Build all Kronecker factors
    for n in range(nterms):
        for k in range(ncores):
            # Random complex vector factor with controlled norm
            current_factor = np.random.randn(dims[k], 1) + 1j * np.random.randn(dims[k], 1)
            current_factor = current_factor / max(np.linalg.norm(current_factor, 2), np.finfo(float).eps)
            terms[k][n] = current_factor

    return terms


if __name__ == '__main__':
    amensolve_test_1()
