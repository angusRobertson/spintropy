"""
One slice propagator of the left edge quadrature: the parfor loop body of
the first of the four quadrature loops in aht_benchmark.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

The body returns the slice propagator alone. The non-commutative product
PL = propagator(...) @ PL of aht_benchmark is folded at the call site,
where parfor's item-ordered left fold reproduces it operation for
operation. The new factor goes on the LEFT of the accumulator.

This is one of four sibling bodies, and the four are deliberately separate
files rather than one body with a quadrature argument. aht_benchmark
carries four distinct parfor loops, and the thing that differs between
the first two is a single numeric literal in the sample point -- (n-1.0)
here, (n-0.5) in aht_midpoint_propagator. Hoisting that literal into an
argument the example never passes would let a wrong value turn error[:,1]
into a silent duplicate of error[:,0].

Syntax:

    P_n = aht_left_edge_propagator(n_idx, H0, omega, slice_dur, Hp, Hm,
                                   spin_system)

Parameters:

    n_idx       - one-based index of the slice
                  within the rotating frame
                  period, as aht_benchmark
                  passes it: n enters the
                  arithmetic as (n-1.0)

    H0          - static part of the Hamil-
                  tonian, from singlerot

    omega       - pulse frequency, rad/s

    slice_dur   - duration of one slice of
                  the rotating frame period,
                  seconds

    Hp, Hm      - the two rotating components
                  of the pulse Hamiltonian

    spin_system - spin system description

Outputs:

    P_n         - propagator across this slice

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import propagator


def aht_left_edge_propagator(n_idx, H0, omega, slice_dur, Hp, Hm, spin_system):
    """
    Left edge quadrature propagator across one slice of the period.

    Parameters
    ----------
    n_idx : int
        One-based slice index, entering the sample point as
        ``n_idx - 1.0``.

    H0 : ndarray or sparse matrix
        Static part of the Hamiltonian.

    omega : float
        Pulse frequency in rad/s.

    slice_dur : float
        Slice duration in seconds.

    Hp, Hm : ndarray or sparse matrix
        The two rotating components of the pulse Hamiltonian.

    spin_system : dict
        Spin system description.

    Returns
    -------
    P_n : ndarray or sparse matrix
        Propagator across this slice.
    """

    # Left edge quadrature
    # KEEP: 055fa1a5308b288e25ea99
    HL = (
        H0 + np.exp(+1j * omega * slice_dur * (n_idx - 1.0)) * Hp + np.exp(-1j * omega * slice_dur * (n_idx - 1.0)) * Hm
    )

    # Slice propagator
    return propagator(spin_system, HL, slice_dur)
