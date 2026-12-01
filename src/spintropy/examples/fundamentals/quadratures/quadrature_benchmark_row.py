"""
One row of the product-quadrature accuracy table: the parfor loop body of
the benchmarking loop in product_quadratures_1.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

One item is one time-grid size, and the body runs all four integrators --
left point, midpoint, two-point and three-point -- to completion over that
grid, then returns the four relative deviations from the reference state as
a ROW of four numbers, in that order. The call site slice-assigns the row
into the preallocated bench array.

This body is not a sibling of the four aht_benchmark bodies, although both
examples plot four curves labelled LP / MP / LG-2 / LG-4. aht_benchmark
parallelises the INNER slice loop and folds propagators; this one
parallelises the OUTER grid-size loop and each item propagates states with
step() four times over. Different loop, different level, different
reduction, different callees.

Syntax:

    bench_k = quadrature_benchmark_row(k, spin_system, npi, duration, H,
                                       Lx, rho_ref)

Parameters:

    k           - zero-based index into npi,
                  the loop item; the body reads
                  its point count as npi[k],
                  so npi is a broadcast vari-
                  able here

    spin_system - spin system description

    npi         - the point counts to bench-
                  mark, 100:100:1000

    duration    - pulse duration, seconds

    H           - Hamiltonian superoperator

    Lx          - control operator

    rho_ref     - the accurate reference state
                  every deviation is measured
                  against

Outputs:

    bench_k     - four relative deviations,
                  in the order left point,
                  midpoint, two-point, three-
                  point

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import state, step, vg_pulse
from spintropy.kernel.backend import to_cpu


def quadrature_benchmark_row(k, spin_system, npi, duration, H, Lx, rho_ref):
    """
    One row of the product-quadrature accuracy table.

    Parameters
    ----------
    k : int
        Zero-based index into ``npi``.

    spin_system : dict
        Spin system description.

    npi : ndarray
        Point counts to benchmark.

    duration : float
        Pulse duration in seconds.

    H : ndarray or sparse matrix
        Hamiltonian superoperator.

    Lx : ndarray or sparse matrix
        Control operator.

    rho_ref : ndarray
        Accurate reference state.

    Returns
    -------
    bench_k : ndarray
        Four relative deviations, in the order left point, midpoint,
        two-point, three-point.
    """

    # Left point integrator
    rho_left = state(spin_system, 'Lz', '1H')
    npts_k = npi[k]
    # DIV: 756a43c4c5f05ca5f47498
    dt_k = duration / (npts_k - 1)
    amps_k = vg_pulse('E1000B', npts_k, duration)
    for n in range(npts_k - 1):
        rho_left = step(spin_system, H + amps_k[n] * Lx, rho_left, dt_k)

    # Midpoint integrator
    rho_mid = state(spin_system, 'Lz', '1H')
    for n in range(npts_k - 1):
        rho_mid = step(spin_system, H + 0.5 * (amps_k[n] + amps_k[n + 1]) * Lx, rho_mid, dt_k)

    # Two-point integrator
    rho_two = state(spin_system, 'Lz', '1H')
    for n in range(npts_k - 1):
        rho_two = step(spin_system, [H + amps_k[n] * Lx, H + amps_k[n + 1] * Lx], rho_two, dt_k)

    # Three-point integrator
    rho_thr = state(spin_system, 'Lz', '1H')
    # KEEP: ccf0fc4062a9313641a4eb
    amps_thr = vg_pulse('E1000B', 2 * npts_k - 1, duration)
    for n in range(0, len(amps_thr) - 2, 2):
        rho_thr = step(
            spin_system,
            [H + amps_thr[n + 0] * Lx, H + amps_thr[n + 1] * Lx, H + amps_thr[n + 2] * Lx],
            rho_thr,
            dt_k,
        )

    # Benchmarks, gathered from the device where step() leaves the states
    # DIV: 8db2ba6994c1b4bf23f179
    return np.array(
        [
            to_cpu(np.linalg.norm(rho_ref - rho_left) / np.linalg.norm(rho_ref)),
            to_cpu(np.linalg.norm(rho_ref - rho_mid) / np.linalg.norm(rho_ref)),
            to_cpu(np.linalg.norm(rho_ref - rho_two) / np.linalg.norm(rho_ref)),
            to_cpu(np.linalg.norm(rho_ref - rho_thr) / np.linalg.norm(rho_ref)),
        ]
    )
