"""
Permutation symmetry treatment.

Compiles character tables of composite symmetry groups, builds
the permutation table for each spin state in the basis, and
builds projectors into the irreducible representations of the
direct product symmetry group. Syntax:

    spin_system = symmetry(spin_system, bas)

Parameters:

    spin_system  -  Spinach spin system description object
                    produced as described in the spin system
                    and basis specification sections of the
                    online manual.

    bas          -  basis input structure described in the
                    basis specification section of the manual

Outputs:

    spin_system['bas']['irrep'] - list of dicts, each with:
        'projector' - projector matrix into this irreducible
                      representation
        'dimension' - dimension of this irreducible
                      representation

Note: this is a service function of the Spinach kernel that
      should not be called directly; it is called by basis.

Note: non-Abelian groups and multi-dimensional irreps are sup-
      ported - edit perm_group to add your own groups.

Translated from symmetry.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    hannah.hogben@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=symmetry.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
import scipy.linalg as sla

from spintropy import report, summary_symmetry, perm_group, scomponents, clean_up, validate_sym, num2str, spunicols


def symmetry(spin_system: dict, bas: dict) -> dict:
    """Permutation symmetry treatment for the spin system.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object.
    bas : dict
        Basis input structure with optional keys 'sym_group',
        'sym_spins', and 'sym_a1g_only'.

    Returns
    -------
    spin_system : dict
        Updated spin system with symmetry information in
        spin_system['bas']['irrep'].
    """

    # Check consistency
    _grumble(spin_system, bas)

    # Check the disable switch
    if 'symmetry' in spin_system.get('sys', {}).get('disable', []):
        # Issue a reminder to the user
        report(spin_system, 'WARNING - symmetry factorization disabled by the user.')

        # Write empty lists
        spin_system['comp']['sym_group'] = []
        spin_system['comp']['sym_spins'] = []
        spin_system['comp']['sym_a1g_only'] = True

    else:
        # Symmetry group
        if 'sym_group' in bas:
            spin_system['comp']['sym_group'] = bas['sym_group']
        else:
            spin_system['comp']['sym_group'] = []

        # Symmetry-related spins
        if 'sym_spins' in bas:
            spin_system['comp']['sym_spins'] = bas['sym_spins']
        else:
            spin_system['comp']['sym_spins'] = []

        # Irreducible representation composition
        if 'sym_a1g_only' in bas:
            spin_system['comp']['sym_a1g_only'] = bas['sym_a1g_only']
        elif spin_system['bas']['formalism'] in ('zeeman-hilb', 'zeeman-wavef'):
            spin_system['comp']['sym_a1g_only'] = False
        else:
            spin_system['comp']['sym_a1g_only'] = True

        # Report back to the user
        if len(spin_system['comp']['sym_group']) > 0:
            summary_symmetry(spin_system, 'permutation symmetry summary')

        # Validate that the interactions respect the declared symmetry
        validate_sym(spin_system, bas)

        # Compute group direct product if necessary
        group = None
        spins = None
        if len(spin_system['comp']['sym_group']) > 1:
            # Lift constituent groups from the database
            ngroups = len(spin_system['comp']['sym_group'])
            groups = [None] * ngroups
            for n in range(ngroups):
                groups[n] = perm_group(spin_system['comp']['sym_group'][n])

            # Compute direct product character table
            characters = np.array([[1.0]])
            for n in range(ngroups):
                characters = np.kron(characters, groups[n]['characters'])
            group = {}
            group['characters'] = characters
            group['irrep_dims'] = characters[:, 0].astype(int).tolist()
            group['n_irreps'] = characters.shape[0]
            report(spin_system, num2str(group['n_irreps']) + ' irreps in the group direct product.')
            report(spin_system, 'dimensions of the irreps ' + num2str(np.asarray(group['irrep_dims'])))

            # Compute direct product element list
            group['elements'] = groups[0]['elements'].copy()
            group['order'] = groups[0]['order']
            for n in range(1, ngroups):
                # Repeat each element so far once per element of the next group, beside that
                # group's elements offset by the number of spins already covered
                left = np.kron(
                    group['elements'],
                    np.ones(
                        (groups[n]['order'], 1),
                        dtype=np.int_,
                    ),
                )
                ncols_existing = group['elements'].shape[1]
                right = np.kron(
                    np.ones((group['order'], 1), dtype=int),
                    groups[n]['elements'] + ncols_existing,
                )
                group['elements'] = np.hstack([left, right])
                group['order'] = group['order'] * groups[n]['order']
            report(
                spin_system, num2str(group['elements'].shape[0]) + ' symmetry operations in the group direct product.'
            )

            # Concatenate spin lists
            spins = []
            for s in spin_system['comp']['sym_spins']:
                spins.extend(s)
            spins = np.array(spins, dtype=int)

        elif len(spin_system['comp']['sym_group']) == 1:
            # Lift the group from the database
            spins = np.array(spin_system['comp']['sym_spins'][0], dtype=int)
            group = perm_group(spin_system['comp']['sym_group'][0])
            report(spin_system, num2str(group['n_irreps']) + ' irreps in the symmetry group.')
            report(spin_system, 'dimensions of the irreps ' + num2str(np.asarray(group['irrep_dims'])))

        else:
            # Remind the user that symmetry is not operational
            report(spin_system, 'no symmetry information available.')

        # Run the SALC procedure
        if group is not None:
            # Get basis array
            basis = spin_system['bas']['basis']
            basis_dim = basis.shape[0]
            nspins = spin_system['comp']['nspins']

            # Densify the basis once, ahead of the permutation loop
            basis_dense = np.asarray(basis.toarray()) if sps.issparse(basis) else np.asarray(basis)

            # Preallocate the permutation table
            permutation_table = np.zeros((basis_dim, group['order']), dtype=int)

            # Compute the permutation table
            for n in range(group['order']):
                # Build the permutation for the full spin system
                # Start with identity: [0, 1, ..., nspins-1]
                group_element = np.arange(nspins, dtype=int)

                # Apply the group operation to the symmetry spins, each group element
                # being a permutation of the positions in spins
                group_element[spins] = group_element[spins[group['elements'][n, :]]]

                # The zeeman-liouv table carries ket and bra columns, and the
                # same permutation applies to both halves
                if spin_system['bas']['formalism'] == 'zeeman-liouv':
                    group_element = np.concatenate([group_element, group_element + nspins])

                # Apply the permutation to the basis
                permuted_basis = basis_dense[:, group_element]

                # Sort rows lexicographically, first column first, and record the sort
                # index; np.lexsort sorts by its last key first, so the columns are reversed
                sort_keys = permuted_basis[:, ::-1].T
                index = np.lexsort(sort_keys)
                permutation_table[:, n] = index

            # Compute irreducible representations
            if spin_system['comp']['sym_a1g_only']:
                # Inform the user
                report(spin_system, 'Liouville space mode - fully symmetric irrep only.')

                # Prune the permutation table
                # Sort each row, then find unique rows
                sorted_perm = np.sort(permutation_table, axis=1)
                symmetry_related_states = np.unique(sorted_perm, axis=0)
                dimension = symmetry_related_states.shape[0]

                # Populate the coefficient matrix
                # Build COO data for the sparse matrix
                rows_list = []
                cols_list = []
                vals_list = []
                for i in range(dimension):
                    for j in range(group['order']):
                        rows_list.append(i)
                        cols_list.append(symmetry_related_states[i, j])
                        vals_list.append(1.0)

                # Remove duplicate (row, col) entries by taking the unique triplets
                triplets = np.column_stack([rows_list, cols_list, vals_list])
                triplets_unique = np.unique(triplets, axis=0).astype(float)
                coeff_matrix = sps.csc_matrix(
                    (triplets_unique[:, 2], (triplets_unique[:, 0].astype(int), triplets_unique[:, 1].astype(int))),
                    shape=(dimension, basis_dim),
                )

                # Normalize the coefficient matrix
                norms = np.sqrt(np.array(coeff_matrix.power(2).sum(axis=1)).flatten())
                norms_inv = sps.diags(1.0 / norms, 0, shape=(dimension, dimension), format='csc')
                coeff_matrix = norms_inv @ coeff_matrix

                # Report back to the user
                report(spin_system, 'A1g irrep, ' + num2str(dimension) + ' states.')

                # Return the projector and dimension
                spin_system['bas']['irrep'] = [{'projector': coeff_matrix.T.tocsc(), 'dimension': dimension}]

            else:
                # Inform the user
                report(spin_system, 'full symmetry treatment - all irreps will be included.')
                report(spin_system, 'processing irreducible representations...')

                # Loop over irreducible representations
                irrep_list = []
                for n in range(group['n_irreps']):
                    # Build the transformation matrix, skipping zero characters
                    rows = permutation_table.flatten(order='F')
                    cols = np.tile(np.arange(basis_dim), group['order'])
                    vals = np.repeat(group['characters'][n, :], basis_dim)
                    nonzero = vals != 0
                    coeff_matrix = sps.csc_matrix(
                        (vals[nonzero], (rows[nonzero], cols[nonzero])), shape=(basis_dim, basis_dim)
                    )

                    # Remove sign ambiguity and clean up
                    # KEEP: 01797b4abb7da27cdf91f7
                    coeff_matrix.sum_duplicates()
                    # KEEP: 7f046defcad38ee2103c46
                    coeff_matrix.eliminate_zeros()
                    col_filled = np.diff(coeff_matrix.indptr) > 0
                    first_nz = coeff_matrix.indptr[:-1][col_filled]
                    col_signs = np.zeros(basis_dim)
                    col_signs[col_filled] = np.sign(coeff_matrix.data[first_nz])
                    coeff_matrix = coeff_matrix @ sps.diags(col_signs, format='csc')
                    coeff_matrix = clean_up(spin_system, coeff_matrix, spin_system['tols']['liouv_zero'])

                    # Ensure coeff_matrix is sparse
                    if not sps.issparse(coeff_matrix):
                        coeff_matrix = sps.csc_matrix(coeff_matrix)

                    # Remove zero columns
                    col_sums = np.array(abs(coeff_matrix).sum(axis=0)).flatten()
                    nonzero_cols = np.where(col_sums > 0)[0]
                    coeff_matrix = coeff_matrix[:, nonzero_cols]

                    # Remove identical columns
                    coeff_matrix = spunicols(sps.csc_matrix(coeff_matrix))

                    # Decide how to proceed
                    if coeff_matrix.shape[1] == 0:
                        # Do nothing -- empty irrep
                        irrep_list.append({'projector': sps.csc_matrix((basis_dim, 0)), 'dimension': 0})

                    elif group['irrep_dims'][n] > 1:
                        # Get the overlap matrix
                        overlap = abs(coeff_matrix.T @ coeff_matrix) > spin_system['tols']['liouv_zero']

                        # Find non-orthogonal subspaces
                        member_states = scomponents(overlap)
                        n_subspaces = int(np.max(member_states))

                        # Preallocate the result
                        orth_coeff_matrix_parts = []

                        # Orthogonalise, keeping the sign of single-vector subspaces
                        for k_sub in range(1, n_subspaces + 1):
                            mask = member_states == k_sub
                            if np.count_nonzero(mask) == 1:
                                vector = coeff_matrix[:, mask]
                                # KEEP: 6a352201f0b2412675cb51
                                normalised = (vector.data / spla.norm(vector), vector.indices, vector.indptr)
                                orth_coeff_matrix_parts.append(sps.csc_matrix(normalised, shape=vector.shape))
                            else:
                                vectors = coeff_matrix[:, mask].toarray()
                                vectors = clean_up(spin_system, sla.orth(vectors), spin_system['tols']['liouv_zero'])
                                if sps.issparse(vectors):
                                    orth_coeff_matrix_parts.append(vectors)
                                else:
                                    orth_coeff_matrix_parts.append(sps.csc_matrix(vectors))

                        # Build the matrix
                        if len(orth_coeff_matrix_parts) > 0:
                            coeff_matrix = sps.hstack(orth_coeff_matrix_parts, format='csc')
                        else:
                            coeff_matrix = sps.csc_matrix((basis_dim, 0))

                    else:
                        # Just normalize the SALCs
                        col_norms = np.sqrt(np.array(coeff_matrix.power(2).sum(axis=0)).flatten())
                        stored_norms = np.repeat(col_norms, np.diff(coeff_matrix.indptr))
                        # KEEP: 29cc7d86be346cf32c0608
                        normalised = (coeff_matrix.data / stored_norms, coeff_matrix.indices, coeff_matrix.indptr)
                        coeff_matrix = sps.csc_matrix(normalised, shape=coeff_matrix.shape)

                    # Inform the user and write the irrep
                    ncols = coeff_matrix.shape[1]
                    report(
                        spin_system,
                        'irreducible representation #'
                        + num2str(n + 1)
                        + ', '
                        + num2str(group['irrep_dims'][n])
                        + '-dimensional, '
                        + num2str(ncols)
                        + ' states.',
                    )
                    irrep_list.append({'projector': coeff_matrix, 'dimension': ncols})

                # Remove zero-dimensional irreps
                kill_count = sum(1 for ir in irrep_list if ir['dimension'] == 0)
                irrep_list = [ir for ir in irrep_list if ir['dimension'] > 0]
                if kill_count > 0:
                    report(spin_system, 'zero-dimensional irreps removed.')

                # Store the result
                spin_system['bas']['irrep'] = irrep_list

    return spin_system


def _grumble(spin_system: dict, bas: dict) -> None:
    """Consistency enforcement for symmetry."""

    # Check symmetry parameters
    if 'sym_group' in bas:
        # Check the type
        if not isinstance(bas['sym_group'], list):
            raise ValueError("bas['sym_group'] must be a list of strings.")
        if not all(isinstance(g, str) for g in bas['sym_group']):
            raise ValueError("bas['sym_group'] must be a list of strings.")

        # Check that bas['sym_spins'] exists
        if 'sym_spins' not in bas:
            raise ValueError("bas['sym_spins'] must be specified alongside bas['sym_group'].")

        # Check the type
        if not isinstance(bas['sym_spins'], list):
            raise ValueError("bas['sym_spins'] must be a list of arrays.")
        for spins_group in bas['sym_spins']:
            if not hasattr(spins_group, '__len__'):
                raise ValueError("bas['sym_spins'] must be a list of arrays.")

        # Check the dimensions
        if len(bas['sym_spins']) != len(bas['sym_group']):
            raise ValueError("bas['sym_group'] and bas['sym_spins'] arrays must have the same number of elements.")

        # Check the spin indices
        nspins = spin_system['comp']['nspins']
        for m in range(len(bas['sym_spins'])):
            # Check for sense
            spins_m = np.asarray(bas['sym_spins'][m])
            if np.any(spins_m >= nspins) or np.any(spins_m < 0) or np.any(np.mod(spins_m, 1) != 0) or len(spins_m) < 2:
                raise ValueError("incorrect spin labels in bas['sym_spins'].")

            # Check for intersections
            for n_check in range(len(bas['sym_spins'])):
                if n_check != m:
                    spins_n = np.asarray(bas['sym_spins'][n_check])
                    if len(np.intersect1d(spins_m, spins_n)) > 0:
                        raise ValueError("same spin is listed in multiple symmetry groups in bas['sym_spins'].")

            # Check for chemical substance boundary crossings
            for part in spin_system['chem']['parts']:
                n_common = len(np.intersect1d(spins_m, part))
                if (n_common > 0) and (n_common < len(spins_m)):
                    raise ValueError("a symmetry group in bas['sym_spins'] crosses chemical substance boundaries.")

        # Check the group names
        valid_groups = {'S2', 'S3', 'S4', 'S4A', 'S5', 'S6', 'S6A', 'S8A'}
        for g in bas['sym_group']:
            if g not in valid_groups:
                raise ValueError("the group requested in bas['sym_group'] is not available.")

        # Check the irrep switch
        if 'sym_a1g_only' in bas:
            val = bas['sym_a1g_only']
            if not isinstance(val, (bool, int, np.bool_, np.integer)):
                raise ValueError("the allowed values for bas['sym_a1g_only'] are True and False.")

    else:
        # Enforce no sym_spins without sym_group
        if 'sym_spins' in bas:
            raise ValueError("bas['sym_group'] must be specified alongside bas['sym_spins'].")

        # Enforce no sym_a1g_only without sym_group
        if 'sym_a1g_only' in bas:
            raise ValueError("bas['sym_group'] must be specified alongside bas['sym_a1g_only'].")
