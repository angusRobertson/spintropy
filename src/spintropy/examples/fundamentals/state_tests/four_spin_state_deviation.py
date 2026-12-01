"""
The deviation of one four-spin singlet-triplet product state sum from the
unit state: the parfor loop body of the four-spin consistency check in
state_consistency_1.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

The sixteen terms are the two-pair singlet-triplet products, written out in
a fixed order: the FIRST factor varies fastest within each block of three,
and the singlet-containing terms come first. Their order is load-bearing
rather than cosmetic, because floating point addition does not associate
and the sum is then compared against 1e-6.

The body returns the deviation; the caller applies the threshold. The
comparison against 1e-6 and the error message belong to the example. That
keeps the formalism name, which only the message needs, out of the
broadcast, and it keeps the failure in the client, where the traceback
still has its own frames and the session pool is still alive.

singlet_triplet_deviation() in this directory takes the SAME four arguments
in the same order and returns the same kind of number, and the two are not
interchangeable: this one checks a permutation of all four spins drawn from a
24-element list of 4-tuples, that one checks a spin PAIR drawn from a
12-element list of pairs. Nothing in either signature would catch a swap, so
the names have to do that work.

Syntax:

    nrm = four_spin_state_deviation(k, spin_system, combos, U)

Parameters:

    k           - index of the spin permuta-
                  tion in the combos list

    spin_system - spin system object, the
                  same one at every item

    combos      - list of four-element spin
                  index permutations

    U           - unit state of the whole
                  system, from state()

Outputs:

    nrm         - 1-norm of S-U, which the
                  caller compares against
                  1e-6

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import norm as spnorm

from spintropy import four_spin_states


def four_spin_state_deviation(k, spin_system, combos, U):
    """
    How far one permutation's sixteen-term state sum is from the unit state.

    Parameters
    ----------
    k : int
        Index of the spin permutation in ``combos``.

    spin_system : dict
        Spin system object, broadcast unchanged to every item.

    combos : list
        Four-element spin index permutations, zero-based. Tuples are
        accepted and converted.

    U : ndarray or sparse matrix
        Unit state of the whole system, as returned by ``state()``.

    Returns
    -------
    nrm : float
        1-norm of ``S - U``, with ``S`` the sixteen-term sum. The caller
        raises when this exceeds 1e-6; the body itself never raises on it.
    """

    # Spin permutation for this item
    # KEEP: 7b199658da8de7dde7a3bd
    combo_list = list(combos[k])

    # Sum of the sixteen two-pair singlet-triplet product states
    # KEEP: ec481e94fa7adcbf4f4a1b
    S = (
        four_spin_states(spin_system, combo_list, 'S(x)S')
        + four_spin_states(spin_system, combo_list, 'S(x)TU')
        + four_spin_states(spin_system, combo_list, 'S(x)T0')
        + four_spin_states(spin_system, combo_list, 'S(x)TD')
        + four_spin_states(spin_system, combo_list, 'TU(x)S')
        + four_spin_states(spin_system, combo_list, 'T0(x)S')
        + four_spin_states(spin_system, combo_list, 'TD(x)S')
        + four_spin_states(spin_system, combo_list, 'TU(x)TU')
        + four_spin_states(spin_system, combo_list, 'T0(x)TU')
        + four_spin_states(spin_system, combo_list, 'TD(x)TU')
        + four_spin_states(spin_system, combo_list, 'TU(x)T0')
        + four_spin_states(spin_system, combo_list, 'T0(x)T0')
        + four_spin_states(spin_system, combo_list, 'TD(x)T0')
        + four_spin_states(spin_system, combo_list, 'TU(x)TD')
        + four_spin_states(spin_system, combo_list, 'T0(x)TD')
        + four_spin_states(spin_system, combo_list, 'TD(x)TD')
    )

    # Deviation of the state sum from the unit state
    diff = S - U

    # One-norm of the deviation
    # DIV: 477b605c3f5467a33fa940
    # KEEP: 30106615a7f8c2ca13ede7
    return spnorm(diff, 1) if sparse.issparse(diff) else np.linalg.norm(diff, 1)
