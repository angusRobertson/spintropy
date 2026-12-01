"""
Sided product superoperator in the spherical tensor basis set. Returns
superoperators corresponding to right or left multiplication of a den-
sity matrix by a user-specified operator. Syntax:

    A = superop(spin_system, opspec, side)

Arguments:

    opspec - Spinach operator specification described in Sections 2.1
             and 3.3 of the following paper:

                    http://dx.doi.org/10.1016/j.jmr.2010.11.008

    side   - 'left' or 'right' causes the function to return a product
             superoperator corresponding to a product from that side;
             'comm' or 'acomm' results in commutation and anticommuta-
             tion superoperator respectively.

Outputs:

         A - a three-column numpy array of row indices (first column),
             column indices (second column) and values (third column).
             Indices are 0-based.

Note: this is a very general function to which direct calls are not
      usually required - please use the (much friendlier) operator()
      function.

Note: the superoperator is returned in XYZ sparse format (COO-like),
      which is different from scipy's CSC format.

Translated from superop.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    hannah.hogben@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=superop.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, unit_oper


@add_citation('Hogben2011', 'The original Spinach citation')
def superop(spin_system: dict, opspec: np.ndarray, side: str) -> np.ndarray:
    """
    Constructs sided product superoperators in the spherical tensor
    basis set.

    Parameters
    ----------
    spin_system : dict
        Spinach system description dictionary. Must contain basis
        set information in spin_system['bas'].

    opspec : numpy.ndarray
        Row vector of integers specifying which operator enters the
        Kronecker product for each spin. Length must equal
        spin_system['comp']['nspins'].

    side : str
        One of 'left', 'right', 'comm', 'acomm', 'leftofcomm',
        'rightofcomm'.

    Returns
    -------
    A : numpy.ndarray
        Three-column array where first column is row indices (0-based),
        second column is column indices (0-based), and third column is
        values.
    """

    # Issue a recursive call if appropriate
    if side == 'comm':
        a = superop(spin_system, opspec, 'leftofcomm')
        b = superop(spin_system, opspec, 'rightofcomm')
        # Negate values column of B
        b[:, 2] = -b[:, 2]
        result = np.vstack([a, b])
        return result
    elif side == 'acomm':
        a = superop(spin_system, opspec, 'left')
        b = superop(spin_system, opspec, 'right')
        result = np.vstack([a, b])
        return result

    # Validate the input
    _grumble(spin_system, opspec)

    # Convert opspec to numpy array if needed
    opspec = np.asarray(opspec, dtype=int).ravel()

    # Determine the relevant spins, where opspec is nonzero
    active_spins = np.nonzero(opspec)[0]

    # For unit operator use a shortcut
    if len(active_spins) == 0:
        a = unit_oper(spin_system)
        # Extract COO triplets from the sparse matrix
        from scipy.sparse import issparse, coo_matrix

        if issparse(a):
            a_coo = coo_matrix(a)
            rows = a_coo.row
            cols = a_coo.col
            vals = a_coo.data
        else:
            rows, cols = np.nonzero(a)
            vals = a[rows, cols]
        result = np.column_stack([rows, cols, vals])
        return result

    # Preallocate source state index, destination state index,
    # and structure coefficients table
    source = [None] * len(active_spins)
    destin = [None] * len(active_spins)
    struct_coeffs = [None] * len(active_spins)

    # Loop over the relevant spins
    for n in range(len(active_spins)):
        # Current spin multiplicity and state index
        # DIV: cb5dbdb0954183eb97e268
        mult = int(spin_system['comp']['mults'][active_spins[n]])
        table_idx = int(opspec[active_spins[n]])

        # Extract pages corresponding to the current state
        if side in ('left', 'leftofcomm'):
            # Extract left product pages from Lie structure tables
            pt = spin_system['bas']['lpst'][mult][table_idx, :, :]

        elif side in ('right', 'rightofcomm'):
            # Extract right product pages from Lie structure tables
            pt = spin_system['bas']['rpst'][mult][table_idx, :, :]

        else:
            # Complain and bomb out
            raise ValueError('invalid side specification.')

        # Convert product action table to indices
        nonzero_rows, nonzero_cols = np.nonzero(pt)

        # Spinach uses 0 index for the unit matrix
        # DIV: fbc41019f381bab9aa2f6c
        destin[n] = nonzero_rows
        source[n] = nonzero_cols
        struct_coeffs[n] = pt[nonzero_rows, nonzero_cols]

    # Compute the structure coefficients for the relevant sub-algebra
    from_idx = source[0].reshape(-1, 1)
    to_idx = destin[0].reshape(-1, 1)
    coeff = struct_coeffs[0].ravel()

    for n in range(1, len(active_spins)):
        src_n = source[n].reshape(-1, 1)
        dst_n = destin[n].reshape(-1, 1)

        # Kronecker product expansion of indices
        from_idx = np.hstack(
            [
                np.kron(from_idx, np.ones((len(src_n), 1), dtype=int)),
                np.kron(np.ones((len(from_idx), 1), dtype=int), src_n),
            ]
        )
        to_idx = np.hstack(
            [np.kron(to_idx, np.ones((len(dst_n), 1), dtype=int)), np.kron(np.ones((len(to_idx), 1), dtype=int), dst_n)]
        )
        coeff = np.kron(coeff, struct_coeffs[n])

    # Lift the basis columns corresponding to the relevant spins
    basis = spin_system['bas']['basis']
    basis_cols = np.asarray(basis[:, active_spins].toarray()) if sps.issparse(basis) else basis[:, active_spins]

    # For commutation superoperators remove commuting paths
    if side in ('leftofcomm', 'rightofcomm'):
        kill_mask = (np.sum(from_idx, axis=1) == 0) | (np.sum(to_idx, axis=1) == 0)
        keep_mask = ~kill_mask
        from_idx = from_idx[keep_mask, :]
        to_idx = to_idx[keep_mask, :]
        coeff = coeff[keep_mask]

    # Columns of the spins the operator does not act on
    passive_cols = np.ones(basis.shape[1], dtype=bool)
    passive_cols[active_spins] = False

    # Retrieve, once, every subspace a path leaves or enters
    # DIV: 046bf40b2cef5bc548f0a0
    subsp_slices = {}
    subsp_rows = [np.zeros(0, dtype=np.intp)]
    n_lifted = 0
    for active_states in np.unique(np.vstack([from_idx, to_idx]), axis=0):
        rows = np.flatnonzero(np.all(basis_cols == active_states, axis=1))
        subsp_slices[tuple(active_states.tolist())] = slice(n_lifted, n_lifted + len(rows))
        subsp_rows.append(rows)
        n_lifted += len(rows)
    lifted_idx = np.concatenate(subsp_rows)

    # Remove active spin columns to get the passive part of every retrieved row
    lifted_passive = basis[lifted_idx, :][:, passive_cols]

    # Densify if sparse (np.array_equal and row comparisons need dense arrays)
    if sps.issparse(lifted_passive):
        lifted_passive = np.asarray(lifted_passive.toarray())

    # Get the index array going
    a_parts = []

    # Loop over source states
    for n in range(from_idx.shape[0]):
        # Retrieve the source subspace
        source_rows = subsp_slices[tuple(from_idx[n].tolist())]
        source_subsp_idx = lifted_idx[source_rows]
        source_subsp_passive = lifted_passive[source_rows, :]

        # Get source subspace dimension
        subsp_dim = source_subsp_passive.shape[0]

        # Skip empty subspaces
        if subsp_dim > 0:
            # Retrieve the destination subspace
            destin_rows = subsp_slices[tuple(to_idx[n].tolist())]
            destin_subsp_idx = lifted_idx[destin_rows]
            destin_subsp_passive = lifted_passive[destin_rows, :]

            # Fill the operator
            if np.array_equal(source_subsp_passive, destin_subsp_passive):
                # If the subspaces fully match, use the raw indices
                a_parts.append(np.column_stack([source_subsp_idx, destin_subsp_idx, coeff[n] * np.ones(subsp_dim)]))

            else:
                # Otherwise, use brute-force state-by-state matching
                does_it_go, where_it_goes = _ismember_rows(source_subsp_passive, destin_subsp_passive)

                if np.any(does_it_go):
                    a_parts.append(
                        np.column_stack(
                            [
                                source_subsp_idx[does_it_go],
                                destin_subsp_idx[where_it_goes[does_it_go]],
                                coeff[n] * np.ones(np.sum(does_it_go)),
                            ]
                        )
                    )

    # Merge parts
    if len(a_parts) == 0:
        # Return a zero entry at position (0, 0)
        result = np.array([[0, 0, 0]], dtype=float)
    else:
        result = np.vstack(a_parts)

    return result


def _ismember_rows(
    a: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each row in A, check if it exists in B and return where.

    Parameters
    ----------
    a : numpy.ndarray
        Source array, shape (n, m).

    b : numpy.ndarray
        Target array, shape (p, m).

    Returns
    -------
    is_member : numpy.ndarray of bool
        Boolean array of length n, True where row of A is found in B.

    indices : numpy.ndarray of int
        Array of length n with the index in B of the FIRST row equal
        to that row of A, the lowest such index. Values are only
        meaningful where is_member is True; elsewhere they are set
        to 0.
    """

    # One label per distinct row, shared by the rows of both arrays
    distinct_rows, row_labels = np.unique(np.vstack([b, a]), axis=0, return_inverse=True)
    row_labels = row_labels.reshape(-1)
    b_labels = row_labels[: b.shape[0]]
    a_labels = row_labels[b.shape[0] :]

    # The first row of B carrying each label, or the row count of B where no row does
    # KEEP: 8237a564478d303b02c3ba
    first_in_b = np.full(distinct_rows.shape[0], b.shape[0], dtype=int)
    np.minimum.at(first_in_b, b_labels, np.arange(b.shape[0]))

    # Membership, and where in B; 0 where a row of A is not in B
    is_member = first_in_b[a_labels] < b.shape[0]
    indices = np.where(is_member, first_in_b[a_labels], 0)

    return is_member, indices


def _grumble(spin_system: dict, opspec: np.ndarray) -> None:
    """Consistency enforcement for superop."""

    if 'bas' not in spin_system:
        raise ValueError('basis set information is missing, run basis() before calling this function.')
    if spin_system['bas']['formalism'] not in ('sphten-liouv',):
        raise ValueError('this function only supports sphten-liouv formalism.')

    opspec_arr = np.asarray(opspec).ravel()
    if not np.issubdtype(opspec_arr.dtype, np.integer) and not (
        np.issubdtype(opspec_arr.dtype, np.floating) and np.all(opspec_arr == np.floor(opspec_arr))
    ):
        raise ValueError('opspec must be a row vector of integers.')
    if opspec_arr.ndim != 1:
        raise ValueError('opspec must be a row vector of integers.')
    if len(opspec_arr) != spin_system['comp']['nspins']:
        raise ValueError('the number of elements in the opspec array must be equal to the number of spins.')
    mults = np.asarray(spin_system['comp']['mults'])
    if np.any((opspec_arr + 1) > mults**2):
        raise ValueError('physically impossible state requested in opspec.')
    if np.any(opspec_arr < 0):
        raise ValueError('physically impossible state requested in opspec.')


# My philosophy, in essence, is the concept of man as a heroic being,
# with his own happiness as the moral purpose of his life, with pro-
# ductive achievement as his noblest activity, and reason as his only
# absolute.
#
# Ayn Rand
