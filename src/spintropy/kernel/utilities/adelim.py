"""
Adiabatic elimination in Liouville space, implements
Section 6.1 of Kuprov's book. Syntax:

    L, R = adelim(spin_system, L, fast_idx, slow_idx)

Parameters:

    L        - Liouvillian in a Liouville space formalism,
               fast subsystem must be dissipative

    fast_idx - a 1D array of integers specifying which
               states in the basis involve the fast
               subsystem in any way

    slow_idx - a 1D array of integers specifying which
               states in the basis only involve the
               slow subsystem

Outputs:

    L        - projection of the original Liouvillian
               into the slow subspace, inheriting any
               coherent and dissipative dynamics that
               the user previously had there

    R        - the extra relaxation superoperator on-
               ce the fast subspace is adiabatically
               eliminated

Note: in sphten-liouv the basis states are attributable to
      individual spins; in zeeman-liouv the caller must
      supply index sets that are meaningful in the Zeeman
      basis of Liouville space.

Translated from adelim.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=adelim.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import add_citation, unit_oper


@add_citation('Kuprov2023', 'Spin dynamics textbook')
def adelim(
    spin_system: dict, L: np.ndarray | sps.spmatrix, fast_idx: np.ndarray, slow_idx: np.ndarray
) -> tuple[np.ndarray | sps.spmatrix, np.ndarray | sps.spmatrix]:
    """Adiabatic elimination in Liouville space.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object.

    L : np.ndarray or sps.spmatrix
        Liouvillian in a Liouville space formalism; the fast
        subsystem must be dissipative.

    fast_idx : np.ndarray
        1D integer array of indices for the fast subsystem
        (0-based).

    slow_idx : np.ndarray
        1D integer array of indices for the slow subsystem
        (0-based).

    Returns
    -------
    L : np.ndarray or sps.spmatrix
        Projection of the original Liouvillian into the
        slow subspace.

    R : np.ndarray or sps.spmatrix
        Extra relaxation superoperator from adiabatic
        elimination of the fast subspace.
    """

    # Check consistency
    _grumble(spin_system, L, fast_idx, slow_idx)

    # Get unit operator
    U = unit_oper(spin_system)

    # Get projectors (faster than indexing)
    P_slow = U[slow_idx, :]
    P_fast = U[fast_idx, :]

    # Get projections (faster than indexing)
    L01 = P_slow @ L @ P_fast.T
    L10 = P_fast @ L @ P_slow.T
    L11 = P_fast @ L @ P_fast.T
    L00 = P_slow @ L @ P_slow.T

    # Eq 6.2 in Kuprov's book
    if sps.issparse(L11):
        R = 1j * L01 @ spla.spsolve(L11, L10)
    else:
        R = 1j * L01 @ np.linalg.solve(L11, L10)

    L = L00

    return L, R


def _grumble(spin_system: dict, L: np.ndarray | sps.spmatrix, fast_idx: np.ndarray, slow_idx: np.ndarray) -> None:
    """Consistency enforcement for adelim inputs."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('adiabatic elimination is only available for sphten-liouv and zeeman-liouv formalisms.')

    if not isinstance(L, (np.ndarray, sps.spmatrix)):
        raise ValueError('L must be a square matrix.')
    if L.ndim != 2 or L.shape[0] != L.shape[1]:
        raise ValueError('L must be a square matrix.')

    fast_idx = np.asarray(fast_idx)
    slow_idx = np.asarray(slow_idx)

    if fast_idx.ndim != 1 or slow_idx.ndim != 1:
        raise ValueError('fast_idx and slow_idx must be vectors.')
    if not np.issubdtype(fast_idx.dtype, np.integer):
        raise ValueError('fast_idx and slow_idx must be vectors.')
    if not np.issubdtype(slow_idx.dtype, np.integer):
        raise ValueError('fast_idx and slow_idx must be vectors.')

    if len(np.intersect1d(fast_idx, slow_idx)) > 0:
        raise ValueError('fast_idx and slow_idx cannot have common elements.')

    if (len(fast_idx) + len(slow_idx)) != L.shape[0]:
        raise ValueError('dimensions or indices internally inconsistent.')


# I have a foreboding of an America in my children's or grand-
# children's time, when the United States is a service and in-
# formation economy; when nearly all the manufacturing indust-
# ries have slipped away to other countries; when awesome tech-
# nological powers are in the hands of very few, and no one
# representing the public interest can even grasp the issues;
# when the people have lost the ability to set their own agen-
# das or knowledgeably question those in authority; when, clut-
# ching our crystals and nervously consulting our horoscopes,
# our critical faculties in decline, unable to distinguish bet-
# ween what feels good and what's true, we slide, almost with-
# out noticing, back into superstition and darkness. The dumb-
# ing down of America is most evident in the slow decay of sub-
# stantive content in the enormously influential media, the 30
# second sound bites (now down to 10 seconds or less), lowest
# common denominator programming, credulous presentations on
# pseudoscience and superstition, but especially a kind of ce-
# lebration of ignorance.
#
# Carl Sagan, 1995
