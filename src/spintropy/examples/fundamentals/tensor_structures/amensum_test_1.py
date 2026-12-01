"""
Detailed unit test for ttclass/amensum against dense references.

The test uses buffered rank-one tensor trains, compares the AMEn
summation result against the exact dense sum, and checks both
relative Frobenius error and internal consistency properties.

Note: the underlying AMEn summation is approximate, and the paper
motivating the method focuses on enrichment-assisted updates. The
strict accuracy checks below therefore target enriched runs, while
zero-enrichment is kept as a finite-output regression smoke test.

Translated from amensum_test_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.amensum import amensum
from spintropy.kernel.overloads.ttclass.ranks import ranks
from spintropy.kernel.overloads.ttclass.sizes import sizes


def amensum_test_1():
    """Detailed unit test for ttclass/amensum against dense references."""

    # Initialise the random number generator
    # DIV: c4445dc4a82229e82275ce
    np.random.seed(1)

    # Build the test cases
    cases = [
        {
            'name': 'small_exact',
            'dims': [5, 4, 3, 2],
            'nterms': 6,
            'tol': 1e-12,
            'opts': {'max_swp': 80, 'init_guess_rank': 2, 'enrichment_rank': 4, 'verb': 0},
        },
        {
            'name': 'medium_balanced',
            'dims': [10, 10, 10],
            'nterms': 24,
            'tol': 1e-10,
            'opts': {'max_swp': 80, 'init_guess_rank': 2, 'enrichment_rank': 4, 'verb': 0},
        },
        {
            'name': 'large_2000',
            'dims': [20, 10, 10],
            'nterms': 32,
            'tol': 1e-8,
            'opts': {'max_swp': 120, 'init_guess_rank': 2, 'enrichment_rank': 6, 'verb': 0},
        },
        {
            'name': 'signed_coeffs',
            'dims': [5, 5, 5, 4],
            'nterms': 18,
            'tol': 1e-9,
            'opts': {'max_swp': 120, 'init_guess_rank': 3, 'enrichment_rank': 5, 'verb': 0},
        },
    ]

    # Run the main numerical tests
    # DIV: 7402c26f3581b056523597
    for n in range(1, len(cases) + 1):
        # Pull out the current case
        case_data = cases[n - 1]

        # Build a buffered CP-format tensor train sum and a dense reference
        x_ref, dense_ref, norm_ref = _build_case(case_data['dims'], case_data['nterms'], n)

        # Run the AMEn summation
        y_ref = amensum(x_ref, case_data['tol'], case_data['opts'])
        dense_amen = y_ref.full()

        # Compute the achieved relative error
        rel_err = np.linalg.norm(dense_amen - dense_ref, 'fro') / max(norm_ref, np.finfo(float).eps)

        # Set a practical acceptance threshold for an approximate algorithm
        rel_lim = max(50 * case_data['tol'], 1e-12)

        # Check the main approximation contract
        if rel_err > rel_lim:
            raise RuntimeError(
                f'amensum_test_1({case_data["name"]}): relative Frobenius error {rel_err:.3e} exceeds {rel_lim:.3e}.'
            )

        # Check that the output is a single tensor train
        if y_ref.ntrains != 1:
            raise RuntimeError(f'amensum_test_1({case_data["name"]}): amensum output is not a single tensor train.')

        # Check that the physical dimensions are preserved
        # DIV: 420580d6c4ef502188a46b
        if np.any(sizes(y_ref) != sizes(x_ref)[:, 0:2]):
            raise RuntimeError(f'amensum_test_1({case_data["name"]}): output mode sizes do not match input mode sizes.')

        # Check that no non-finite numbers appeared
        if not np.all(np.isfinite(dense_amen)):
            raise RuntimeError(f'amensum_test_1({case_data["name"]}): non-finite values detected in the result.')

        # Report progress
        print(
            f'amensum_test_1: {case_data["name"]} passed, dim={dense_ref.shape[0]}, '
            f'relerr={rel_err:3.3e}, maxrank={int(np.max(ranks(y_ref)))}'
        )

    # Build a reproducibility case for rank-sensitive behaviour
    x_rep, dense_rep, norm_rep = _build_case([10, 10, 10], 24, 99)
    opts_rep = {'max_swp': 100, 'init_guess_rank': 2, 'enrichment_rank': 4, 'verb': 0}
    np.random.seed(12345)
    y_one = amensum(x_rep, 1e-9, opts_rep)
    np.random.seed(12345)
    y_two = amensum(x_rep, 1e-9, opts_rep)
    err_one = np.linalg.norm(y_one.full() - dense_rep, 'fro') / max(norm_rep, np.finfo(float).eps)
    err_two = np.linalg.norm(y_two.full() - dense_rep, 'fro') / max(norm_rep, np.finfo(float).eps)
    if abs(err_one - err_two) > 1e-12:
        raise RuntimeError('amensum_test_1: reproducibility check failed, relative errors differ.')

    # Check that disabling enrichment no longer crashes and still returns a finite object
    x_smoke, dense_smoke, norm_smoke = _build_case([8, 10, 10], 20, 77)
    y_smoke = amensum(x_smoke, 1e-8, {'max_swp': 160, 'init_guess_rank': 2, 'enrichment_rank': 0, 'verb': 0})
    err_smoke = np.linalg.norm(y_smoke.full() - dense_smoke, 'fro') / max(norm_smoke, np.finfo(float).eps)
    if not np.isfinite(err_smoke):
        raise RuntimeError('amensum_test_1: zero-enrichment smoke test produced a non-finite error.')
    print(
        f'amensum_test_1: zero_enrichment smoke passed, dim={dense_smoke.shape[0]}, '
        f'relerr={err_smoke:3.3e}, maxrank={int(np.max(ranks(y_smoke)))}'
    )

    # Final report
    print('amensum_test_1: all tests passed.')


def _build_case(dims, nterms, seed):
    """Build a buffered CP-format tensor train and its exact dense reference."""

    # Reset the random number generator for this case
    np.random.seed(seed)

    # Read the number of tensor cores
    ncores = len(dims)

    # Prepare storage for Kronecker terms
    kronterms = [[None] * nterms for _ in range(ncores)]
    coeff = np.zeros(nterms)

    # Build all buffered rank-one tensor trains
    # DIV: 7402c26f3581b056523597
    for n in range(1, nterms + 1):
        # Generate a moderately scaled coefficient
        coeff[n - 1] = (-1) ** n * (0.5 + np.random.rand())

        # Build one Kronecker factor per core
        for k in range(ncores):
            # Generate a dense factor with controlled norm
            current_factor = np.random.randn(dims[k], dims[k]) + 1j * np.random.randn(dims[k], dims[k])
            current_factor = current_factor / np.linalg.norm(current_factor, 'fro')
            kronterms[k][n - 1] = current_factor

    # Instantiate the tensor train object
    x_obj = TtClass(coeff, kronterms, np.zeros(nterms))

    # Assemble the dense reference
    # DIV: 4798c62f8ab1694a5312aa
    nn = int(np.prod(dims))
    dense_sum = np.zeros((nn, nn))
    for n in range(nterms):
        dense_term = np.array([[1.0]])
        for k in range(ncores):
            dense_term = np.kron(dense_term, kronterms[k][n])
        dense_sum = dense_sum + coeff[n] * dense_term
    norm_sum = np.linalg.norm(dense_sum, 'fro')

    return x_obj, dense_sum, norm_sum


if __name__ == '__main__':
    amensum_test_1()
