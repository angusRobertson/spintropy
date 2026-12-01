"""
The deviation of one two-spin singlet-plus-triplet state sum from the unit
state: the parfor loop body of the two-spin consistency check in
state_consistency_1.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

The body returns the deviation; the caller applies the threshold. The
comparison against 1e-6 and the error message belong to the example. That
keeps the formalism name, which only the message needs, out of the
broadcast, and it keeps the failure in the client, where the traceback
still has its own frames and the session pool is still alive.

four_spin_state_deviation() in this directory takes the SAME four arguments
in the same order and returns the same kind of number, and the two are not
interchangeable: this one checks a spin PAIR drawn from a 12-element list of
pairs, that one checks a permutation of all four spins drawn from a
24-element list of 4-tuples. Nothing in either signature would catch a swap,
so the names have to do that work.

Syntax:

    nrm = singlet_triplet_deviation(k, spin_system, combos, U)

Parameters:

    k           - index of the spin pair in
                  the combos list

    spin_system - spin system object, the
                  same one at every item

    combos      - list of two-element spin
                  index pairs

    U           - unit state of the whole
                  system, from state()

Outputs:

    nrm         - 1-norm of S+TU+T0+TD-U,
                  which the caller compares
                  against 1e-6

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import norm as spnorm

from spintropy import singlet, triplet


def singlet_triplet_deviation(k, spin_system, combos, U):
    """
    How far one spin pair's singlet-plus-triplet sum is from the unit state.

    Parameters
    ----------
    k : int
        Index of the spin pair in ``combos``.

    spin_system : dict
        Spin system object, broadcast unchanged to every item.

    combos : list
        Two-element spin index pairs, zero-based.

    U : ndarray or sparse matrix
        Unit state of the whole system, as returned by ``state()``.

    Returns
    -------
    nrm : float
        1-norm of ``S + TU + T0 + TD - U``. The caller raises when
        this exceeds 1e-6; the body itself never raises on it.
    """

    # Spin pair for this item
    combo = combos[k]

    # Singlet and triplet states of the pair
    S = singlet(spin_system, combo[0], combo[1])
    TU, T0, TD = triplet(spin_system, combo[0], combo[1])

    # Deviation of the state sum from the unit state
    # KEEP: 4272acd830d701b795ce9c
    diff = S + TU + T0 + TD - U

    # One-norm of the deviation
    # DIV: db0bfd936ba71b04c7ee94
    # KEEP: 6db879a7f344bdf3f67ce4
    return spnorm(diff, 1) if sparse.issparse(diff) else np.linalg.norm(diff, 1)
