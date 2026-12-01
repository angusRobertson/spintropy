"""
Wigner D function basis set and rotation generators required by
the SLE module. Syntax:

    Lx, Ly, Lz, D, space_basis = sle_operators(max_rank, int_ranks)

Parameters:

    max_rank   - maximum L rank for Wigner D functions

    int_ranks  - sequence of interaction ranks for which
                 product superoperators are required; may
                 be empty if only rotation generators are
                 needed

Outputs:

    space_basis  -   lab space basis set descriptor, in
                     [L M N] format, giving indices of
                     each Wigner function in the basis.

    Lx,Ly,Lz  - representations of lab space rotation
                generators in the Wigner function basis,
                to be used in the building of the lab
                space diffusion operator.

    D         - a list with one element per interaction
                rank r in int_ranks, each a list of lists
                of Wigner function product superoperators,
                corresponding to multiplication by D[r,M,N]
                of the basis Wigner functions, to be used
                in the building of the spin Hamiltonian
                operator; D[r-1] has dimensions (2r+1)x(2r+1)

Automatic caching is implemented - the function would not re-
compute operator sets that it can find on disk.

Note: building product superoperators for interaction ranks other
      than 2 calls clebsch_gordan(), which is exact but slow;
      cached operator sets load without it.

Translated from sle_operators.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sle_operators.m

"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import os
import warnings

import numpy as np

from spintropy import clebsch_gordan
from spintropy._paths import cache_record
import scipy.sparse as sps

#: The `D` return: one entry per interaction rank at index r-1, holding a
#: (2r+1)x(2r+1) grid of Wigner product superoperators -- or `None` where that
#: rank was not asked for.
SleProductTable = list[list[list[sps.spmatrix]] | None]

#: The same table while it is being filled, when every leaf is still `None`.
_SleProductTableUnderConstruction = list[list[list[sps.spmatrix | None]] | None]


def sle_operators(
    max_rank: int,
    int_ranks: Sequence[int] | np.ndarray,
) -> tuple[sps.spmatrix, sps.spmatrix, sps.spmatrix, SleProductTable, np.ndarray]:
    """Computes the Wigner D function basis set and rotation generators
    for the SLE (stochastic Liouville equation) module.

    Parameters
    ----------
    max_rank : int
        Maximum L rank for Wigner D functions (positive integer).
    int_ranks : sequence of int
        Interaction ranks for which product superoperators are
        required; may be empty if only rotation generators are
        needed. Distinct positive integers.

    Returns
    -------
    Lx : sparse matrix
        Lab space rotation generator around x-axis.
    Ly : sparse matrix
        Lab space rotation generator around y-axis.
    Lz : sparse matrix
        Lab space rotation generator around z-axis.
    D : SleProductTable
        One element per interaction rank, at index r-1: a
        (2r+1)x(2r+1) list of lists of Wigner function product
        superoperators. D[r-1][m][n] corresponds to multiplication
        by D^r_{M,N} where M = r - m and N = r - n. Ranks not in
        int_ranks are None.
    space_basis : ndarray, shape (basis_dim, 3)
        Lab space basis descriptor in [L, M, N] format.
    """

    # Check consistency
    _grumble(max_rank, int_ranks)
    max_rank = int(max_rank)
    int_ranks = [int(r) for r in np.atleast_1d(np.asarray(int_ranks)).ravel()]

    # Generate cache record name
    rank_suffix = ''.join(f'_{r}' for r in int_ranks)
    cache_file, cache_file_out = cache_record(f'sle_operators_rank_{max_rank}_int{rank_suffix}.npz', __file__)

    # Check the cache
    if os.path.isfile(cache_file):
        # Lift data from the cache
        data = np.load(cache_file, allow_pickle=True)
        space_basis = data['space_basis']
        Lx = _dict_to_sparse(data['Lx'].item())
        Ly = _dict_to_sparse(data['Ly'].item())
        Lz = _dict_to_sparse(data['Lz'].item())
        D_flat = data['D_flat'].item()
        D: _SleProductTableUnderConstruction = [None] * max(int_ranks + [0])
        for int_rank in int_ranks:
            n_prj = 2 * int_rank + 1
            D[int_rank - 1] = [[None] * n_prj for _ in range(n_prj)]
            for m in range(n_prj):
                for n in range(n_prj):
                    D[int_rank - 1][m][n] = _dict_to_sparse(D_flat[(int_rank, m, n)])

    else:
        # Determine the spatial problem dimension
        basis_dim = ((1 + max_rank) * (1 + 2 * max_rank) * (3 + 2 * max_rank)) // 3

        # Preallocate the spatial basis descriptor
        space_basis = np.zeros((basis_dim, 3), dtype=int)

        # Populate the spatial basis descriptor
        for rank in range(max_rank + 1):
            # Determine the index extents
            extents_upper = (rank * (2 * rank - 1) * (2 * rank + 1)) // 3
            extents_lower = ((1 + rank) * (1 + 2 * rank) * (3 + 2 * rank)) // 3

            # Assign Wigner function ranks
            space_basis[extents_upper:extents_lower, 0] = rank

            # Assign Wigner function left projection indices
            m_vals = np.arange(rank, -rank - 1, -1)
            n_vals = np.arange(rank, -rank - 1, -1)
            space_basis[extents_upper:extents_lower, 1] = np.repeat(m_vals, 2 * rank + 1)

            # Assign Wigner function right projection indices
            space_basis[extents_upper:extents_lower, 2] = np.tile(n_vals, 2 * rank + 1)

        # Build spatial L+ generator: pick the states that can be raised
        can_raise = space_basis[:, 1] < space_basis[:, 0]
        source_states = space_basis[can_raise, :]

        # Build spatial L+ generator: find out what they are raised into
        destin_states = source_states.copy()
        destin_states[:, 1] += 1

        # Build spatial L+ generator: compute the matrix elements
        L_src = source_states[:, 0].astype(float)
        M_src = source_states[:, 1].astype(float)
        matrix_elements = np.sqrt(L_src * (L_src + 1) - M_src * (M_src + 1))

        # Build spatial L+ generator: determine linear indices as
        # L*(4*L^2+6*(L-M)+5)/3-M-N
        def _linear_index(L: np.ndarray, M: np.ndarray, N: np.ndarray) -> np.ndarray:
            """Convert (L, M, N) to 0-based linear index."""
            return (L * (4 * L**2 + 6 * (L - M) + 5)) // 3 - M - N

        L_s = source_states[:, 0]
        M_s = source_states[:, 1]
        N_s = source_states[:, 2]
        source_state_indices = _linear_index(L_s, M_s, N_s)

        L_d = destin_states[:, 0]
        M_d = destin_states[:, 1]
        N_d = destin_states[:, 2]
        destin_state_indices = _linear_index(L_d, M_d, N_d)

        # Build spatial L+ generator: form the L+ matrix
        Lp = sps.csc_matrix(
            (matrix_elements, (destin_state_indices, source_state_indices)), shape=(basis_dim, basis_dim)
        )

        # Build Lx and Ly rotation generators from L+
        Lx = (Lp + Lp.conj().T) / 2.0
        Ly = (Lp - Lp.conj().T) / 2j

        # Build Lz rotation generator
        Lz = sps.diags(space_basis[:, 1].astype(float), 0, shape=(basis_dim, basis_dim), format='csc')

        # Preallocate product action matrices
        D = [None] * max(int_ranks + [0])

        # Loop over the requested interaction ranks
        for int_rank in int_ranks:
            # Preallocate the current rank
            n_prj = 2 * int_rank + 1
            D[int_rank - 1] = [[None] * n_prj for _ in range(n_prj)]

            # Build the source state list (each basis state repeated n_prj times)
            sources = np.repeat(space_basis, n_prj, axis=0)

            # Loop over the left projection index
            for m_idx in range(n_prj):
                # Loop over the right projection index
                for n_idx in range(n_prj):
                    # Get the indices of the acting Wigner function
                    L1 = int_rank
                    M1 = int_rank - m_idx
                    N1 = int_rank - n_idx

                    # Preallocate destination state list
                    destinations = np.zeros((n_prj * basis_dim, 3), dtype=int)

                    # Loop over the basis set
                    for k in range(basis_dim):
                        # Get the source indices
                        L2 = int(space_basis[k, 0])
                        M2 = int(space_basis[k, 1])
                        N2 = int(space_basis[k, 2])

                        # Determine destination indices
                        ranks = np.arange(L2 - L1, L2 + L1 + 1)
                        prj_m = np.full_like(ranks, M1 + M2)
                        prj_n = np.full_like(ranks, N1 + N2)

                        # Build the destination state list
                        destinations[n_prj * k : n_prj * (k + 1), :] = np.column_stack([ranks, prj_m, prj_n])

                    # Screen source and destination lists
                    L = destinations[:, 0]
                    L2_arr = sources[:, 0]
                    M = destinations[:, 1]
                    N = destinations[:, 2]
                    M2_arr = sources[:, 1]
                    N2_arr = sources[:, 2]

                    hit_list = (
                        (L >= np.maximum(0, np.abs(L2_arr - L1)))
                        & (np.abs(M) <= L)
                        & (np.abs(N) <= L)
                        & (L <= max_rank)
                    )

                    # Quantum numbers of the pairs that survive the screen
                    L_hit = L[hit_list].astype(float)
                    L2_hit = L2_arr[hit_list].astype(float)
                    M_hit = M[hit_list].astype(float)
                    M2_hit = M2_arr[hit_list].astype(float)
                    N_hit = N[hit_list].astype(float)
                    N2_hit = N2_arr[hit_list].astype(float)

                    L1_arr = np.full_like(L_hit, float(L1))
                    M1_arr = np.full_like(M_hit, float(M1))
                    N1_arr = np.full_like(N_hit, float(N1))

                    # Scaling factor for the structure coefficients
                    normalization_factor = np.sqrt((2 * L2_hit + 1) / (2 * L_hit + 1))

                    # Compute the structure coefficients of the Wigner D functions
                    if int_rank == 2:
                        matrix_elements_D = (
                            _clebsch_gordan_bypass(L_hit, M_hit, L1_arr, M1_arr, L2_hit, M2_hit)
                            * _clebsch_gordan_bypass(L_hit, N_hit, L1_arr, N1_arr, L2_hit, N2_hit)
                            * normalization_factor
                        )
                    else:
                        matrix_elements_D = (
                            _clebsch_gordan_general(L_hit, M_hit, L1_arr, M1_arr, L2_hit, M2_hit)
                            * _clebsch_gordan_general(L_hit, N_hit, L1_arr, N1_arr, L2_hit, N2_hit)
                            * normalization_factor
                        )

                    # Assign matrix elements
                    L_int = L_hit.astype(int)
                    M_int = M_hit.astype(int)
                    N_int = N_hit.astype(int)
                    L2_int = L2_hit.astype(int)
                    M2_int = M2_hit.astype(int)
                    N2_int = N2_hit.astype(int)

                    destin_idx = _linear_index(L_int, M_int, N_int)
                    source_idx = _linear_index(L2_int, M2_int, N2_int)

                    D[int_rank - 1][m_idx][n_idx] = sps.csc_matrix(
                        (matrix_elements_D, (destin_idx, source_idx)), shape=(basis_dim, basis_dim)
                    )

        # Try to save a cache record, but don't insist
        try:
            D_flat = {}
            for int_rank in int_ranks:
                n_prj = 2 * int_rank + 1
                for m_idx in range(n_prj):
                    for n_idx in range(n_prj):
                        D_flat[(int_rank, m_idx, n_idx)] = _sparse_to_dict(D[int_rank - 1][m_idx][n_idx])
            # DIV: 9e24b7c1f5a0386d2b4c10
            # Write under a name no other process uses, then rename it onto the record
            temp_file_out = f'{cache_file_out}.{os.getpid()}.tmp.npz'
            try:
                np.savez(
                    temp_file_out,
                    space_basis=space_basis,
                    Lx=_sparse_to_dict(Lx),
                    Ly=_sparse_to_dict(Ly),
                    Lz=_sparse_to_dict(Lz),
                    D_flat=D_flat,
                )
                os.replace(temp_file_out, cache_file_out)
            except BaseException:
                # A failed write leaves no temporary behind
                if os.path.exists(temp_file_out):
                    os.remove(temp_file_out)
                raise
        except OSError:
            warnings.warn('Spinach installation appears to be write-protected')

    return Lx, Ly, Lz, cast(SleProductTable, D), space_basis


def _sparse_to_dict(mat: sps.spmatrix) -> dict:
    """Convert a sparse matrix to a dictionary for serialization."""
    mat_coo = mat.tocoo()
    return {
        'row': mat_coo.row,
        'col': mat_coo.col,
        'data': mat_coo.data,
        'shape': mat_coo.shape,
    }


def _dict_to_sparse(d: dict) -> sps.spmatrix:
    """Reconstruct a sparse matrix from its dictionary representation."""
    return sps.csc_matrix((d['data'], (d['row'], d['col'])), shape=d['shape'])


def _clebsch_gordan_bypass(
    L_array: np.ndarray,
    M_unused: np.ndarray,
    L1_unused: np.ndarray,
    M1_array: np.ndarray,
    L2_array: np.ndarray,
    M2_array: np.ndarray,
) -> np.ndarray:
    """Hard-coded Clebsch-Gordan formulae for the L1=2 case.

    Parameters
    ----------
    L_array : ndarray
        Total angular momentum quantum numbers.
    M_unused : ndarray
        Total projection (not used in computation, kept for interface).
    L1_unused : ndarray
        Fixed at 2 (not used in computation, kept for interface).
    M1_array : ndarray
        Projection quantum number of the L1=2 function.
    L2_array : ndarray
        Angular momentum of the source state.
    M2_array : ndarray
        Projection of the source state.

    Returns
    -------
    cg : ndarray
        Array of Clebsch-Gordan coefficients.
    """

    # Preallocate the answer
    cg = np.zeros(L_array.shape)

    for idx in range(len(L_array)):
        # Get local variables
        L = L_array[idx]
        M1 = M1_array[idx]
        L2 = L2_array[idx]
        M2 = M2_array[idx]

        # Enumerate all cases explicitly
        if M1 == -2:
            if L == L2 - 2:
                cg[idx] = (
                    np.sqrt(
                        ((-3 + L2 + M2) * (-2 + L2 + M2) * (-1 + L2 + M2) * (L2 + M2))
                        / (L2 * (1 - L2 - 4 * L2**2 + 4 * L2**3))
                    )
                    / 2
                )
            elif L == L2 - 1:
                cg[idx] = -(
                    np.sqrt(
                        ((1 + L2 - M2) * (-2 + L2 + M2) * (-1 + L2 + M2) * (L2 + M2))
                        / (L2 * (-1 - 2 * L2 + L2**2 + 2 * L2**3))
                    )
                    / np.sqrt(2)
                )
            elif L == L2:
                cg[idx] = np.sqrt(1.5) * np.sqrt(
                    ((1 + L2 - M2) * (2 + L2 - M2) * (-1 + L2 + M2) * (L2 + M2))
                    / (L2 * (-3 + L2 * (1 + 4 * L2 * (2 + L2))))
                )
            elif L == L2 + 1:
                cg[idx] = -(
                    np.sqrt(
                        ((1 + L2 - M2) * (2 + L2 - M2) * (3 + L2 - M2) * (L2 + M2))
                        / (L2 * (2 + 7 * L2 + 7 * L2**2 + 2 * L2**3))
                    )
                    / np.sqrt(2)
                )
            elif L == L2 + 2:
                cg[idx] = (
                    (-1) ** (-2 * L2 + 2 * M2)
                    * np.sqrt(
                        ((1 + L2 - M2) * (2 + L2 - M2) * (3 + L2 - M2) * (4 + L2 - M2))
                        / (6 + 25 * L2 + 35 * L2**2 + 20 * L2**3 + 4 * L2**4)
                    )
                    / 2
                )

        elif M1 == -1:
            if L == L2 - 2:
                cg[idx] = -np.sqrt(
                    ((L2 - M2) * (-2 + L2 + M2) * (-1 + L2 + M2) * (L2 + M2)) / (L2 * (1 - L2 - 4 * L2**2 + 4 * L2**3))
                )
            elif L == L2 - 1:
                cg[idx] = (
                    (1 + L2 - 2 * M2)
                    * np.sqrt(((-1 + L2 + M2) * (L2 + M2)) / (L2 * (-1 - 2 * L2 + L2**2 + 2 * L2**3)))
                    / np.sqrt(2)
                )
            elif L == L2:
                cg[idx] = (
                    np.sqrt(1.5)
                    * np.sqrt(((1 + L2 - M2) * (L2 + M2)) / (L2 * (-3 + L2 * (1 + 4 * L2 * (2 + L2)))))
                    * (-1 + 2 * M2)
                )
            elif L == L2 + 1:
                cg[idx] = -(
                    (-1) ** (-2 * L2 + 2 * M2)
                    * np.sqrt(((1 + L2 - M2) * (2 + L2 - M2)) / (L2 * (1 + L2) * (2 + L2) * (1 + 2 * L2)))
                    * (L2 + 2 * M2)
                    / np.sqrt(2)
                )
            elif L == L2 + 2:
                cg[idx] = (-1) ** (-2 * L2 + 2 * M2) * np.sqrt(
                    ((1 + L2 - M2) * (2 + L2 - M2) * (3 + L2 - M2) * (1 + L2 + M2))
                    / (6 + 25 * L2 + 35 * L2**2 + 20 * L2**3 + 4 * L2**4)
                )

        elif M1 == 0:
            if L == L2 - 2:
                cg[idx] = np.sqrt(1.5) * np.sqrt(
                    ((-1 + L2 - M2) * (L2 - M2) * (-1 + L2 + M2) * (L2 + M2)) / (L2 * (1 - L2 - 4 * L2**2 + 4 * L2**3))
                )
            elif L == L2 - 1:
                cg[idx] = np.sqrt(3) * M2 * np.sqrt((L2**2 - M2**2) / (L2 * (-1 - 2 * L2 + L2**2 + 2 * L2**3)))
            elif L == L2:
                cg[idx] = (-(L2 * (1 + L2)) + 3 * M2**2) / np.sqrt(L2 * (-3 + L2 * (1 + 4 * L2 * (2 + L2))))
            elif L == L2 + 1:
                cg[idx] = -(
                    (-1) ** (-2 * L2 + 2 * M2)
                    * np.sqrt(3)
                    * M2
                    * np.sqrt(((1 + L2 - M2) * (1 + L2 + M2)) / (L2 * (1 + L2) * (2 + L2) * (1 + 2 * L2)))
                )
            elif L == L2 + 2:
                cg[idx] = (
                    (-1) ** (-2 * L2 + 2 * M2)
                    * np.sqrt(3)
                    * np.sqrt(
                        ((1 + L2 - M2) * (2 + L2 - M2) * (1 + L2 + M2) * (2 + L2 + M2))
                        / (12 + 50 * L2 + 70 * L2**2 + 40 * L2**3 + 8 * L2**4)
                    )
                )

        elif M1 == 1:
            if L == L2 - 2:
                cg[idx] = -np.sqrt(
                    ((-2 + L2 - M2) * (-1 + L2 - M2) * (L2 - M2) * (L2 + M2)) / (L2 * (1 - L2 - 4 * L2**2 + 4 * L2**3))
                )
            elif L == L2 - 1:
                cg[idx] = -(
                    np.sqrt(((-1 + L2 - M2) * (L2 - M2)) / ((-1 + L2) * L2 * (1 + L2) * (1 + 2 * L2)))
                    * (1 + L2 + 2 * M2)
                    / np.sqrt(2)
                )
            elif L == L2:
                cg[idx] = -(
                    (-1) ** (-2 * L2 + 2 * M2)
                    * np.sqrt(1.5)
                    * np.sqrt(((L2 - M2) * (1 + L2 + M2)) / (L2 * (-3 + L2 * (1 + 4 * L2 * (2 + L2)))))
                    * (1 + 2 * M2)
                )
            elif L == L2 + 1:
                cg[idx] = (
                    (-1) ** (-2 * L2 + 2 * M2)
                    * (L2 - 2 * M2)
                    * np.sqrt(((1 + L2 + M2) * (2 + L2 + M2)) / (L2 * (2 + 7 * L2 + 7 * L2**2 + 2 * L2**3)))
                    / np.sqrt(2)
                )
            elif L == L2 + 2:
                cg[idx] = (-1) ** (-2 * L2 + 2 * M2) * np.sqrt(
                    ((1 + L2 - M2) * (1 + L2 + M2) * (2 + L2 + M2) * (3 + L2 + M2))
                    / (6 + 25 * L2 + 35 * L2**2 + 20 * L2**3 + 4 * L2**4)
                )

        elif M1 == 2:
            if L == L2 - 2:
                cg[idx] = (
                    np.sqrt(
                        ((-3 + L2 - M2) * (-2 + L2 - M2) * (-1 + L2 - M2) * (L2 - M2))
                        / (L2 * (1 - L2 - 4 * L2**2 + 4 * L2**3))
                    )
                    / 2
                )
            elif L == L2 - 1:
                cg[idx] = (
                    (-1) ** (-2 * L2 + 2 * M2)
                    * np.sqrt(
                        ((-2 + L2 - M2) * (-1 + L2 - M2) * (L2 - M2) * (1 + L2 + M2))
                        / (L2 * (-1 - 2 * L2 + L2**2 + 2 * L2**3))
                    )
                    / np.sqrt(2)
                )
            elif L == L2:
                cg[idx] = (
                    (-1) ** (-2 * L2 + 2 * M2)
                    * np.sqrt(1.5)
                    * np.sqrt(
                        ((-1 + L2 - M2) * (L2 - M2) * (1 + L2 + M2) * (2 + L2 + M2))
                        / (L2 * (-3 + L2 * (1 + 4 * L2 * (2 + L2))))
                    )
                )
            elif L == L2 + 1:
                cg[idx] = (
                    (-1) ** (-2 * L2 + 2 * M2)
                    * np.sqrt(
                        ((L2 - M2) * (1 + L2 + M2) * (2 + L2 + M2) * (3 + L2 + M2))
                        / (L2 * (2 + 7 * L2 + 7 * L2**2 + 2 * L2**3))
                    )
                    / np.sqrt(2)
                )
            elif L == L2 + 2:
                cg[idx] = (
                    (-1) ** (-2 * L2 + 2 * M2)
                    * np.sqrt(
                        ((1 + L2 + M2) * (2 + L2 + M2) * (3 + L2 + M2) * (4 + L2 + M2))
                        / (6 + 25 * L2 + 35 * L2**2 + 20 * L2**3 + 4 * L2**4)
                    )
                    / 2
                )

    return cg


def _clebsch_gordan_general(
    L_array: np.ndarray,
    M_array: np.ndarray,
    L1_array: np.ndarray,
    M1_array: np.ndarray,
    L2_array: np.ndarray,
    M2_array: np.ndarray,
) -> np.ndarray:
    """General Clebsch-Gordan coefficients for arbitrary acting rank.

    Parameters
    ----------
    L_array, M_array : ndarray
        Total angular momentum and projection quantum numbers.
    L1_array, M1_array : ndarray
        Rank and projection of the acting Wigner function.
    L2_array, M2_array : ndarray
        Rank and projection of the source state.

    Returns
    -------
    cg : ndarray
        Array of Clebsch-Gordan coefficients.
    """

    # Preallocate the answer
    cg = np.zeros(L_array.shape)

    # Compute the coefficients
    for idx in range(len(L_array)):
        cg[idx] = clebsch_gordan(L_array[idx], M_array[idx], L1_array[idx], M1_array[idx], L2_array[idx], M2_array[idx])

    return cg


def _grumble(max_rank: int, int_ranks: Sequence[int] | np.ndarray) -> None:
    """Consistency enforcement for sle_operators.

    Parameters
    ----------
    max_rank : int
        Must be a real positive integer.
    int_ranks : sequence of int
        Must be a row vector of distinct positive integers.
    """
    if (
        not np.isscalar(max_rank)
        or not isinstance(max_rank, (int, float, np.integer, np.floating))
        or not np.isreal(max_rank)
        or max_rank < 1
        or max_rank != int(max_rank)
    ):
        raise ValueError('max_rank must be a real positive integer.')
    ranks = np.atleast_1d(np.asarray(int_ranks))
    if (
        not np.issubdtype(ranks.dtype, np.number)
        or not np.isrealobj(ranks)
        or (ranks.size > 0 and ranks.ndim != 1)
        or np.any(np.mod(ranks, 1) != 0)
        or np.any(ranks < 1)
        or np.unique(ranks).size != ranks.size
    ):
        raise ValueError('int_ranks must be a row vector of distinct positive integers.')
