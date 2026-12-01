"""
One slice propagator of the second order Lie quadrature: the parfor loop
body of the third of the four quadrature loops in aht_benchmark.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

The body returns the slice propagator alone. The non-commutative product
P2 = propagator(...) @ P2 of aht_benchmark is folded at the call site,
where parfor's item-ordered left fold reproduces it operation for
operation. The new factor goes on the LEFT of the accumulator.

This is one of four sibling bodies, and the four are deliberately separate
files rather than one body with a quadrature argument. aht_benchmark
carries four distinct parfor loops, and what separates this one from
aht_lie4_propagator is the third argument of isergen: this body passes
None where aht_lie4_propagator passes HM, and isergen branches on it to
compute two different quadratures. A merged body would
need an HM-or-None switch driven by a call-site flag, and a wrong flag
would swap the LG-2 and LG-4 curves silently.

Syntax:

    P_n = aht_lie2_propagator(n_idx, H0, omega, slice_dur, Hp, Hm,
                              spin_system)

Parameters:

    n_idx       - one-based index of the slice
                  within the rotating frame
                  period, as aht_benchmark
                  passes it: n enters the
                  arithmetic as (n-1.0) and
                  (n-0.0)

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

from spintropy import isergen, propagator


def aht_lie2_propagator(n_idx, H0, omega, slice_dur, Hp, Hm, spin_system):
    """
    Second order Lie quadrature propagator across one slice of the period.

    Parameters
    ----------
    n_idx : int
        One-based slice index, entering the two sample points as
        ``n_idx - 1.0`` and ``n_idx - 0.0``.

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

    # Second order Lie quadrature
    # KEEP: a19a86d3a7de0b40be7ee4
    HL = (
        H0 + np.exp(+1j * omega * slice_dur * (n_idx - 1.0)) * Hp + np.exp(-1j * omega * slice_dur * (n_idx - 1.0)) * Hm
    )
    HR = (
        H0 + np.exp(+1j * omega * slice_dur * (n_idx - 0.0)) * Hp + np.exp(-1j * omega * slice_dur * (n_idx - 0.0)) * Hm
    )

    # Slice propagator
    # KEEP: b2efe6344d01049743bdb6
    return propagator(spin_system, isergen(HL, None, HR, slice_dur), slice_dur)
