"""
Combinatorial PCS fitting function. Takes into account potential am-
biguities in diamagnetic and paramagnetic NMR assignments. Syntax:

    d_shifts, p_shifts, pcs_theo, pcs_expt, chi, total_theo = pcs_combi_fit(parameters)

Parameters:

    parameters['hfcs']        - list of 3x3 hyperfine tensors,
                                in Gauss, usually out of gparse() or
                                something similar

    parameters['isotopes']    - list of isotope specificati-
                                ons, e.g. ['1H', '1H']

    parameters['spin_groups'] - list of integer arrays
                                specifying the numbers of spins
                                that have each of the chemical
                                shifts specified, e.g.
                                [[27, 21, 29], [24, 32, 80]]

    parameters['d_shifts']    - an array of unique diamagnetic che-
                                mical shifts, in ppm

    parameters['p_shifts']    - an array of unique paramagnetic
                                chemical shifts, in ppm

    parameters['d_ambig']     - a list of integer arrays spe-
                                cifying the spins for which the dia-
                                magnetic assignment can potentially
                                be swapped around.

    parameters['p_ambig']     - a list of integer arrays spe-
                                cifying the spins for which the para-
                                magnetic assignment can potentially
                                be swapped around.

Outputs:

    d_shifts   - diamagnetic chemical shifts, optimally permuted

    p_shifts   - paramagnetic chemical shifts, optimally permuted

    pcs_theo   - theoretical pseudocontact shifts

    pcs_expt   - experimental pseudocontact shifts from optimally
                 permuted assignments

    chi        - rank 2 part of the magnetic susceptibility tensor,
                 in cubic Angstrom

    total_theo - theoretical total NMR chemcial shifts, computed
                 as a sum of d_shifts and pcs_theo

Translated from pcs_combi_fit.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=pcs_combi_fit.m

"""

from __future__ import annotations

import itertools
import numpy as np

from spintropy import pcs2chi, hfc2pcs, parfor


def _pcs_combi_fit_algorithm(n, N, diamag_shift_perms, paramag_shift_perms, parameters):
    """One diamagnetic/paramagnetic assignment pair."""

    # Disentangle indices
    d_index = n % N
    p_index = n // N

    # Compute pseudocontact shifts
    pcs = paramag_shift_perms[p_index] - diamag_shift_perms[d_index]

    # Build the input arrays
    hfcs_list = []
    pcs_expt_list = []
    for k, group in enumerate(parameters['spin_groups']):
        for spin_idx in group:
            hfcs_list.append(parameters['hfcs'][spin_idx])
            pcs_expt_list.append(pcs[k])
    pcs_expt_arr = np.array(pcs_expt_list)

    # Get the assignment score
    _, score = pcs2chi(hfcs_list, pcs_expt_arr, parameters['isotopes'])
    return score


def pcs_combi_fit(parameters: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combinatorial PCS fitting with assignment ambiguities.

    Parameters
    ----------
    parameters : dict
        Problem parameters (see module docstring for required fields).

    Returns
    -------
    d_shifts : np.ndarray
        Optimally permuted diamagnetic chemical shifts.
    p_shifts : np.ndarray
        Optimally permuted paramagnetic chemical shifts.
    pcs_theo : np.ndarray
        Theoretical pseudocontact shifts.
    pcs_expt : np.ndarray
        Experimental PCS from optimal permutation.
    chi : np.ndarray
        Rank 2 susceptibility tensor, cubic Angstroms.
    total_theo : np.ndarray
        Theoretical total NMR chemical shifts.
    """

    # Check consistency
    _grumble(parameters)

    d_shifts_orig = np.asarray(parameters['d_shifts'], dtype=float).ravel()
    p_shifts_orig = np.asarray(parameters['p_shifts'], dtype=float).ravel()

    # Build diamagnetic shift permutation table
    d_ambig_indices = []
    for group in parameters['d_ambig']:
        d_ambig_indices.extend(group)

    # Generate all permutations of diamagnetic ambiguous groups
    d_perm_lists = [list(itertools.permutations(group)) for group in parameters['d_ambig']]
    d_combined = list(itertools.product(*d_perm_lists))

    diamag_shift_perms = []
    for combo in d_combined:
        d_perm = d_shifts_orig.copy()
        # Flatten the combination into a single permutation of indices
        perm_indices: list = []
        for group_perm in combo:
            perm_indices.extend(group_perm)
        for orig_idx, perm_idx in zip(d_ambig_indices, perm_indices):
            d_perm[orig_idx] = d_shifts_orig[perm_idx]
        diamag_shift_perms.append(d_perm)
    diamag_shift_perms = np.array(diamag_shift_perms)
    print(f'{diamag_shift_perms.shape[0]} diamagnetic shift permutations')

    # Build paramagnetic shift permutation table
    p_ambig_indices = []
    for group in parameters['p_ambig']:
        p_ambig_indices.extend(group)

    p_perm_lists = [list(itertools.permutations(group)) for group in parameters['p_ambig']]
    p_combined = list(itertools.product(*p_perm_lists))

    paramag_shift_perms = []
    for combo in p_combined:
        p_perm = p_shifts_orig.copy()
        perm_indices = []
        for group_perm in combo:
            perm_indices.extend(group_perm)
        for orig_idx, perm_idx in zip(p_ambig_indices, perm_indices):
            p_perm[orig_idx] = p_shifts_orig[perm_idx]
        paramag_shift_perms.append(p_perm)
    paramag_shift_perms = np.array(paramag_shift_perms)
    print(f'{paramag_shift_perms.shape[0]} paramagnetic shift permutations')

    # Compute permutation scores
    N = diamag_shift_perms.shape[0]
    M = paramag_shift_perms.shape[0]
    print(f'Evaluating a total of {N * M} permutations...')
    scores = parfor(
        _pcs_combi_fit_algorithm,
        range(N * M),
        (N, diamag_shift_perms, paramag_shift_perms, parameters),
    )

    # Find the shift permutations that led to the best score
    best_idx = int(np.argmin(scores))
    min_score = scores[best_idx]
    d_index = best_idx % N
    p_index = best_idx // N
    d_shifts = diamag_shift_perms[d_index]
    p_shifts = paramag_shift_perms[p_index]
    print(f'Minimum score: {min_score}')

    # Build the input arrays for best permutation
    hfcs_list = []
    pcs_expt_list = []
    for k, group in enumerate(parameters['spin_groups']):
        for spin_idx in group:
            hfcs_list.append(parameters['hfcs'][spin_idx])
            pcs_expt_list.append(p_shifts[k] - d_shifts[k])
    pcs_expt = np.array(pcs_expt_list)

    # Recover the susceptibility
    chi, _ = pcs2chi(hfcs_list, pcs_expt, parameters['isotopes'])

    # Compute the predicted pseudocontact shifts
    pcs_theo = np.zeros(len(hfcs_list))
    for k in range(len(hfcs_list)):
        pcs_theo[k], _ = hfc2pcs(hfcs_list[k], chi, parameters['isotopes'][k])

    # Compute the predicted total shifts
    total_theo_list = []
    for k, group in enumerate(parameters['spin_groups']):
        for _ in group:
            total_theo_list.append(d_shifts[k])
    total_theo = pcs_theo + np.array(total_theo_list)

    # Report to the user
    print('Best permuted diamagnetic shifts:')
    print(d_shifts)
    print('Best permuted paramagnetic shifts:')
    print(p_shifts)
    print('PCS (theory, experiment):')
    print(np.column_stack([pcs_theo, pcs_expt]))
    print('Susceptibility tensor anisotropy (cubic Angstroms):')
    print(chi)
    print('Expected experimental chemical shifts:')
    print(total_theo)

    return d_shifts, p_shifts, pcs_theo, pcs_expt, chi, total_theo


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for pcs_combi_fit."""
    if 'hfcs' not in parameters:
        raise ValueError("parameters['hfcs'] field is missing.")
    if 'isotopes' not in parameters:
        raise ValueError("parameters['isotopes'] field is missing.")
    if 'spin_groups' not in parameters:
        raise ValueError("parameters['spin_groups'] field is missing.")
    if 'nel' in parameters:
        raise ValueError(
            "parameters['nel'] is obsolete: hyperfine tensors are now normalised "
            'per unpaired electron, remove the field.'
        )
    if 'd_shifts' not in parameters:
        raise ValueError("parameters['d_shifts'] field is missing.")
    if 'p_shifts' not in parameters:
        raise ValueError("parameters['p_shifts'] field is missing.")
    if 'd_ambig' not in parameters:
        raise ValueError("parameters['d_ambig'] field is missing.")
    if 'p_ambig' not in parameters:
        raise ValueError("parameters['p_ambig'] field is missing.")
