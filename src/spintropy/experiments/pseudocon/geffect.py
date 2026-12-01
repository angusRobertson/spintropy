"""
Effective g-tensor for the user-specified Kramers
doublet, computed as described in

       http://dx.doi.org/10.1063/1.4793736

Syntax:

    g = geffect(spin_system, states)

Parameters:

    states - the numbers of the two states to use,
             as a list (numbered sequentially from
             the lowest to the highest energy,
             starting at 0)

Outputs:

    g      - 3x3 g-tensor matrix in Bohr mag-
             neton units

Translated from geffect.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=geffect.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg

from spintropy import add_citation, hamiltonian, operator, orientation, assume, gtensorof


@add_citation('Ganyushin2013', 'Effective g-tensor of Kramers doublets')
def geffect(spin_system: dict, states: list[int]) -> np.ndarray:
    """Computes the effective g-tensor for a Kramers doublet.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.
    states : list[int]
        Two-element list of state indices (0-based).

    Returns
    -------
    g : np.ndarray
        3x3 g-tensor matrix in Bohr magneton units.
    """

    # Check consistency
    _grumble(spin_system, states)

    nspins = spin_system['comp']['nspins']

    # Get the g-tensor for each spin
    g_tensors = []
    for n in range(nspins):
        g_tensors.append(gtensorof(spin_system, n))

    # Get Sx, Sy, Sz operators for each spin
    Sx_list = []
    Sy_list = []
    Sz_list = []
    for n in range(nspins):
        Lp = operator(spin_system, ['L+'], [n])
        Lm = operator(spin_system, ['L-'], [n])
        Sx_list.append((Lp + Lm) / 2)
        Sy_list.append((Lp - Lm) / 2j)
        Sz_list.append(operator(spin_system, ['Lz'], [n]))

    # Get magnetic moment operators
    dim = Sx_list[0].shape[0]
    Mx = np.zeros((dim, dim), dtype=complex)
    My = np.zeros((dim, dim), dtype=complex)
    Mz = np.zeros((dim, dim), dtype=complex)
    for n in range(nspins):
        gt = g_tensors[n]
        Mx = Mx - gt[0, 0] * Sx_list[n] - gt[0, 1] * Sy_list[n] - gt[0, 2] * Sz_list[n]
        My = My - gt[1, 0] * Sx_list[n] - gt[1, 1] * Sy_list[n] - gt[1, 2] * Sz_list[n]
        Mz = Mz - gt[2, 0] * Sx_list[n] - gt[2, 1] * Sy_list[n] - gt[2, 2] * Sz_list[n]

    # Get the complete Hamiltonian
    H, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
    H = H + orientation(Q, np.array([0.0, 0.0, 0.0]))
    H = (H + H.conj().T) / 2

    # Find the eigenstates
    if hasattr(H, 'toarray'):
        H = H.toarray()
    D, V = np.linalg.eigh(H)

    # Sort the eigenstates (eigh sorts by ascending eigenvalue)
    idx = np.argsort(D)
    V = V[:, idx]

    # Pick out the states
    V = V[:, states]

    # Equation 62 in http://dx.doi.org/10.1063/1.4793736
    phi = [V.conj().T @ Mx @ V, V.conj().T @ My @ V, V.conj().T @ Mz @ V]

    # Equation 61 in http://dx.doi.org/10.1063/1.4793736
    G = np.zeros((3, 3), dtype=complex)
    for n in range(3):
        for k in range(3):
            G[n, k] = (
                (phi[n][0, 0] - phi[n][1, 1]) * (phi[k][0, 0] - phi[k][1, 1])
                + 2 * phi[n][0, 1] * phi[k][1, 0]
                + 2 * phi[k][0, 1] * phi[n][1, 0]
            )

    # Matrix square root
    g = np.real(scipy.linalg.sqrtm(G))

    return g


def _grumble(spin_system: dict, states: list[int]) -> None:
    """Consistency enforcement for geffect."""
    if spin_system['bas']['formalism'] != 'zeeman-hilb':
        raise ValueError('this function is only available in Hilbert space.')
    if (not isinstance(states, (list, np.ndarray))) or (len(states) != 2):
        raise ValueError('the two elements of states argument must be positive integers.')
    for s in states:
        if not isinstance(s, (int, np.integer)) or s < 0:
            raise ValueError('the two elements of states argument must be non-negative integers.')
    if any(s >= spin_system['bas']['basis'].shape[0] for s in states):
        raise ValueError('the requested state number exceeds the number of states in the system.')
    if states[0] == states[1]:
        raise ValueError('the two states must be distinct.')
