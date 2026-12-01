"""
Chemical reaction generator builder.

Syntax:

    G = react_gen(spin_system, reaction)

Parameters:

    reaction['reactants'] - a list of integers specifying which
                            parts declared in the input (chem.parts)
                            are reactants

    reaction['products']  - a list of integers specifying which
                            parts declared in the input (chem.parts)
                            are products

    reaction['matching']  - a 2D array with two columns, specifying
                            which spin in the reactants list (left
                            column) becomes which spin in the product
                            list (right column). 0-based indexing.

Outputs:

    G - a list of matrices, one per reactant, mapping each state of
        the reactant state space into its destination in the product
        state space

Translated from react_gen.m

MATLAB implementation author(s):

    i.kuproprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=react_gen.m

"""

from __future__ import annotations

import time
import numpy as np
import scipy.sparse as sps

from spintropy import num2str, report


def react_gen(spin_system: dict, reaction: dict) -> list[sps.spmatrix]:
    """Build reaction generator matrices.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.

    reaction : dict
        Must contain 'reactants', 'products', 'matching'.

    Returns
    -------
    list of scipy.sparse.csc_matrix
        One matrix per reactant mapping each reactant state into
        its destination in the product state space.
    """

    # Check consistency
    _grumble(spin_system, reaction)

    # Inform the user and get the timer going
    report(spin_system, 'building reaction generators...')
    timer_react_gen = time.time()

    # Get the basis
    basis = spin_system['bas']['basis']
    if sps.issparse(basis):
        basis_dense = basis.toarray()
    else:
        basis_dense = np.array(basis)
    nstates = basis_dense.shape[0]

    # Preallocate reaction generator arrays
    # Each row: [reactant_idx, destin, source, coeff]
    drain_gen_list = []
    fill_gen_list = []

    # Loop over the basis set
    for n in range(nstates):
        # Extract the state
        source_state = basis_dense[n, :]

        # Find participating spins
        spins_involved = np.where(source_state != 0)[0]

        # Build reaction generators
        if len(spins_involved) > 0:
            # Determine the host substance
            host_mask = np.array([all(s in part for s in spins_involved) for part in spin_system['chem']['parts']])
            host_subst = np.where(host_mask)[0]

            # Double-check basis state indexing
            if len(host_subst) != 1:
                raise ValueError('basis set indexing problem.')
            host_subst = host_subst[0]

            # Determine host substance type
            this_is_reactants = host_subst in np.atleast_1d(reaction['reactants'])
            this_is_products = host_subst in np.atleast_1d(reaction['products'])

            # Double-check indexing
            if this_is_reactants and this_is_products:
                raise ValueError('reactant/product indexing problem.')

            # Only reactants react
            if this_is_reactants:
                # Add to reactant drain generator
                idx = list(np.atleast_1d(reaction['reactants'])).index(host_subst)
                drain_gen_list.append([idx, n, n, -1])

                # Build the destination state
                matching = np.array(reaction['matching'])
                destin_state = np.zeros(len(source_state))
                destin_state[matching[:, 1]] = source_state[matching[:, 0]]

                # Look for the destination state in the basis set
                diffs = np.abs(basis_dense - destin_state)
                row_sums = diffs.sum(axis=1)
                matches = np.where(row_sums == 0)[0]

                if len(matches) > 1:
                    raise ValueError('invalid basis set specification')

                destin_exists = len(matches) == 1

                # Build product fill generator
                if destin_exists:
                    destin_index = matches[0]

                    # Find participating spins
                    d_spins = np.where(destin_state != 0)[0]

                    # Determine the host substance
                    d_host_mask = np.array([all(s in part for s in d_spins) for part in spin_system['chem']['parts']])
                    d_host_subst = np.where(d_host_mask)[0]

                    # Double-check indexing
                    if len(d_host_subst) != 1:
                        raise ValueError('basis set indexing problem.')

                    # Add to product fill generator
                    fill_gen_list.append([idx, destin_index, n, 1])

    # Merge and trim generator indices
    gen_idx_list = drain_gen_list + fill_gen_list

    if len(gen_idx_list) == 0:
        gen_idx = np.empty((0, 4), dtype=float)
    else:
        gen_idx = np.array(gen_idx_list, dtype=float)
        # Remove zero-coefficient rows (should not normally occur)
        gen_idx = gen_idx[gen_idx[:, 3] != 0, :]

    # Convert to complex sparse matrices
    n_reactants = len(np.atleast_1d(reaction['reactants']))
    G = [None] * n_reactants
    for r in range(n_reactants):
        mask = gen_idx[:, 0] == r
        if np.any(mask):
            rows = gen_idx[mask, 1].astype(int)
            cols = gen_idx[mask, 2].astype(int)
            vals = gen_idx[mask, 3].astype(complex)
            G[r] = sps.csc_matrix((vals, (rows, cols)), shape=(nstates, nstates), dtype=complex)
        else:
            G[r] = sps.csc_matrix((nstates, nstates), dtype=complex)

    # Report the time taken
    elapsed = time.time() - timer_react_gen
    report(spin_system, 'reaction generator build time: ' + num2str(elapsed) + ' seconds')

    return G


def _grumble(spin_system: dict, reaction: dict) -> None:
    """Input validation for react_gen."""

    reactants = set(np.atleast_1d(reaction['reactants']))
    products = set(np.atleast_1d(reaction['products']))

    if len(reactants & products) > 0:
        raise ValueError('reactants and products must contain different substances.')

    # Collect all spins in reactants and products
    reactant_spins = []
    for r in np.atleast_1d(reaction['reactants']):
        reactant_spins.extend(spin_system['chem']['parts'][r])
    product_spins = []
    for p in np.atleast_1d(reaction['products']):
        product_spins.extend(spin_system['chem']['parts'][p])

    if len(reactant_spins) != len(product_spins):
        raise ValueError('number of spins not the same either side of the reaction arrow.')

    matching = np.array(reaction['matching'])
    if len(np.setdiff1d(matching[:, 0], reactant_spins)) > 0 or len(np.setdiff1d(matching[:, 1], product_spins)) > 0:
        raise ValueError('matching map and part specification are not consistent.')


# "Once, years ago, making small talk with Elizabeth II, I asked
#  her if it was true that many peers attending her coronation in
#  1953 had taken sandwiches into Westminster Abbey hidden inside
#  their coronets. 'Oh, yes' - she said. 'They were in the Abbey
#  for something like six hours, you know. The Archbishop of Can-
#  terbury even had a flask of brandy tucked inside his cassock.'
#  Apparently, His Grace offered Her Majesty a discreet nip, but
#  she declined."
#
# Gyles Brandreth
