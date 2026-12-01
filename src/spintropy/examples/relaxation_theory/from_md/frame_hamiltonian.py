"""
The anisotropic Hamiltonian at one step of a rotational random walk: the parfor
loop body of the Hamiltonian-trajectory loop in ngce_test.

The example cannot hold this function itself. A runner may exec an example
into a bare dict that never enters sys.modules, so a def in it has no
importable qualified name and parfor() cannot pickle it out to a worker.

This function is the whole loop body, and the loop assigns each result into
one element of the preallocated list H1, so the call site takes neither
reduction= nor initial=, and slice-assigns the returned list into its own
preallocation.

Item order is load-bearing here beyond bookkeeping. H1 is a TIME SERIES, fed to
ngce(), so a permuted list is a plausible-looking wrong correlation function
rather than an error. parfor collects through pool.imap and returns in item
order on both paths, which is the order of the random-walk steps.

The whole eulers array is broadcast rather than sliced per item, because the
body reads eulers[n, :] and the loop item is n.

Syntax:

    H1_n = frame_hamiltonian(n, Q, eulers)

Parameters:

    n      - index of the random-walk step, a row
             index into eulers

    Q      - rotational basis, the second output
             of hamiltonian()

    eulers - (nsteps, 3) array of Euler angles
             returned by rwalk()

Outputs:

    H1_n   - anisotropic part of the Hamiltonian
             at step n

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from spintropy import orientation


def frame_hamiltonian(n, Q, eulers):
    """The anisotropic Hamiltonian at one step of a rotational random walk.

    Parameters
    ----------
    n : int
        Index of the random-walk step; a row index into
        ``eulers``.

    Q : list
        Rotational basis, as returned by ``hamiltonian()``.

    eulers : ndarray
        ``(nsteps, 3)`` array of Euler angles returned by
        ``rwalk()``.

    Returns
    -------
    H1_n : ndarray or sparse matrix
        Anisotropic part of the Hamiltonian at step ``n``.
    """

    # KEEP: 1502d82b3369eba668f44d
    return orientation(Q, eulers[n, :])
