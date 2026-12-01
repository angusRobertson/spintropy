"""
A benchmark for the polyadic object.

Translated from polyadic_bench.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import time

import numpy as np
from scipy import sparse

from spintropy import Polyadic, num2str
from spintropy.kernel.overloads.polyadic.full import full as polyadic_full
from spintropy.kernel.overloads.polyadic.inflate import inflate as polyadic_inflate
from spintropy.kernel.overloads.polyadic.size import size as polyadic_size


def polyadic_bench():
    """Benchmark for polyadic object: full and sparse matrix multiplication."""

    # Statistics parameters: number of matrices in the polyadic, max dimension
    # of each matrix, statistics sample size, nnz per column for sparse matrices
    n_mats = 3
    max_dim = 32
    n_stats = 100
    nnz_per_col = 5

    # ---- Full matrix benchmark ----

    # Result arrays
    runtimes_full_poly = np.zeros(n_stats)
    runtimes_full_flat = np.zeros(n_stats)

    # Full matrix statistics loop
    for n in range(n_stats):
        # Update the user
        print(f'stat loop instance {num2str(n + 1)}/{num2str(n_stats)}...')

        # Get random full complex matrices
        terms = [None] * n_mats
        for k in range(n_mats):
            dim = np.random.randint(1, max_dim + 1)
            terms[k] = 1j * np.random.randn(dim, dim) + np.random.randn(dim, dim)

        # Form a polyadic
        P = Polyadic([terms])

        # Get a random full complex vector
        ncols = polyadic_size(P, 1)
        v = 1j * np.random.randn(ncols, 1) + np.random.randn(ncols, 1)

        # Time polyadic multiplication
        t0 = time.perf_counter()
        _ = P @ v
        runtimes_full_poly[n] = 1000 * (time.perf_counter() - t0)

        # Inflate the polyadic to a full matrix
        P_full = polyadic_full(P)

        # Time flat multiplication
        t0 = time.perf_counter()
        _ = P_full @ v
        runtimes_full_flat[n] = 1000 * (time.perf_counter() - t0)

    # ---- Sparse matrix benchmark ----

    # Result arrays
    runtimes_sparse_poly = np.zeros(n_stats)
    runtimes_sparse_flat = np.zeros(n_stats)

    # Sparse matrix statistics loop
    for n in range(n_stats):
        # Update the user
        print(f'stat loop instance {num2str(n + 1)}/{num2str(n_stats)}...')

        # Get random sparse complex matrices
        terms = [None] * n_mats
        for k in range(n_mats):
            dim = np.random.randint(1, max_dim + 1)
            density = min(nnz_per_col / dim, 1.0)
            # DIV: 77b6ed8102fe26c4d5da75
            terms[k] = np.exp(1j / 3) * sparse.random(dim, dim, density=density, format='csr', data_rvs=np.random.randn)

        # Form a polyadic
        P = Polyadic([terms])

        # Get a random full complex vector
        ncols = polyadic_size(P, 1)
        v = 1j * np.random.randn(ncols, 1) + np.random.randn(ncols, 1)

        # Time polyadic multiplication
        t0 = time.perf_counter()
        _ = P @ v
        runtimes_sparse_poly[n] = 1000 * (time.perf_counter() - t0)

        # Inflate the polyadic to a sparse matrix
        P_sparse = polyadic_inflate(P)

        # Time flat multiplication
        t0 = time.perf_counter()
        _ = P_sparse @ v
        runtimes_sparse_flat[n] = 1000 * (time.perf_counter() - t0)

    # ---- Print statistics ----

    print(
        f'Average polyadic, full: {num2str(np.mean(runtimes_full_poly))}, '
        f'stdev: {num2str(np.std(runtimes_full_poly, ddof=1) / np.sqrt(n_stats))}'
    )
    print(
        f'Average standard, full: {num2str(np.mean(runtimes_full_flat))}, '
        f'stdev: {num2str(np.std(runtimes_full_flat, ddof=1) / np.sqrt(n_stats))}'
    )
    print(
        f'Average polyadic, sparse: {num2str(np.mean(runtimes_sparse_poly))}, '
        f'stdev: {num2str(np.std(runtimes_sparse_poly, ddof=1) / np.sqrt(n_stats))}'
    )
    print(
        f'Average standard, sparse: {num2str(np.mean(runtimes_sparse_flat))}, '
        f'stdev: {num2str(np.std(runtimes_sparse_flat, ddof=1) / np.sqrt(n_stats))}'
    )


if __name__ == '__main__':
    polyadic_bench()
