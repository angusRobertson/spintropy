"""
Removes specified particles (spins or bosonic modes) from the
spin_system structure and updates dependent data. Syntax:

    spin_system = kill_spin(spin_system, hit_list)

Parameters:

    spin_system   - primary Spinach data structure (dict)

    hit_list      - a list of integers or a boolean list
                    giving particle indices (0-based) in the
                    unified isotope list to be removed

Outputs:

    spin_system   - the data structure with the indicated
                    particles and dependent information
                    (basis, assumptions) removed

Notes: basis, connectivity, symmetry, and assumption information
       is destroyed by this function; you would need to call the
       basis() and assume() functions again. Mode strengths are
       cleared; the mode container is removed when no bosonic
       particles remain.

Translated from kill_spin.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kill_spin.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import report, md5_hash


def kill_spin(spin_system: dict, hit_list: list | np.ndarray) -> dict:
    """Removes the specified particles from spin_system.

    Parameters
    ----------
    spin_system : dict
        Primary Spinach data structure.
    hit_list : list or np.ndarray
        Particle indices (0-based) or boolean mask of particles to remove.

    Returns
    -------
    dict
        Updated spin_system with indicated particles removed.
    """

    # Check consistency
    _grumble(spin_system, hit_list)

    # Work on a copy of every level written below, which the caller's spin_system never sees
    spin_system = dict(spin_system)
    spin_system['comp'] = dict(spin_system['comp'])
    spin_system['inter'] = dict(spin_system['inter'])
    spin_system['inter']['zeeman'] = dict(spin_system['inter']['zeeman'])
    spin_system['inter']['giant'] = dict(spin_system['inter']['giant'])
    spin_system['inter']['coupling'] = dict(spin_system['inter']['coupling'])
    if 'modes' in spin_system['inter']:
        spin_system['inter']['modes'] = dict(spin_system['inter']['modes'])
    spin_system['rlx'] = dict(spin_system['rlx'])
    spin_system['chem'] = dict(spin_system['chem'])
    spin_system['chem']['parts'] = list(spin_system['chem']['parts'])

    hit_list = np.atleast_1d(np.asarray(hit_list))

    # Catch logical indexing
    if hit_list.dtype == bool:
        hit_list = np.where(hit_list)[0]
    else:
        hit_list = hit_list.astype(int)

    # Sort into ascending order so that row and column deletions are stable
    hit_list_sorted = np.sort(hit_list)

    # Inform the user
    report(spin_system, f'removing {len(hit_list)} particles from the system...')

    # KEEP: fdbc9bd8544e3606bd4043
    nspins = spin_system['comp']['nspins']

    # Helper: delete indices from a list
    def del_from_list(lst, indices):
        return [v for i, v in enumerate(lst) if i not in indices]

    # Helper: delete rows and/or cols from a 2D list-of-lists
    def del_rows_cols(mat, row_idx, col_idx):
        result = []
        for i in range(len(mat)):
            if i in row_idx:
                continue
            row = []
            for j in range(len(mat[i])):
                if j in col_idx:
                    continue
                row.append(mat[i][j])
            result.append(row)
        return result

    # Helper: delete rows and/or cols from a numpy 2D array
    def del_np_rows_cols(arr, row_idx, col_idx):
        was_sparse = sps.issparse(arr)
        if was_sparse:
            arr = arr.toarray()
        arr = np.atleast_2d(np.asarray(arr))
        arr = np.delete(arr, list(row_idx), axis=0)
        arr = np.delete(arr, list(col_idx), axis=1)
        if was_sparse:
            arr = sps.csc_matrix(arr)
        return arr

    # Helper: ~isempty of a field that may be absent; the shape counts, as a sparse .size counts only what is stored
    def has_elements(field):
        return field is not None and np.prod(np.shape(field)) > 0

    hit_set = set(hit_list_sorted.tolist())

    # Update isotope and particle type lists
    spin_system['comp']['isotopes'] = del_from_list(spin_system['comp']['isotopes'], hit_set)
    spin_system['comp']['types'] = del_from_list(spin_system['comp']['types'], hit_set)

    # Update the isotope list hash
    if 'iso_hash' in spin_system['comp']:
        spin_system['comp']['iso_hash'] = md5_hash(spin_system['comp']['isotopes'])

    # Update spin numbers
    spin_system['comp']['nspins'] = nspins - len(hit_list)

    # Update labels list
    spin_system['comp']['labels'] = del_from_list(spin_system['comp']['labels'], hit_set)

    # Update multiplicities and magnetogyric ratios
    spin_system['comp']['mults'] = del_from_list(spin_system['comp']['mults'], hit_set)
    spin_system['inter']['gammas'] = del_from_list(spin_system['inter']['gammas'], hit_set)

    # Update base frequencies
    spin_system['inter']['basefrqs'] = del_from_list(spin_system['inter']['basefrqs'], hit_set)

    # Update Zeeman tensor array
    spin_system['inter']['zeeman']['matrix'] = del_from_list(spin_system['inter']['zeeman']['matrix'], hit_set)

    # Update DD scaling multipliers
    spin_system['inter']['zeeman']['ddscal'] = del_from_list(spin_system['inter']['zeeman']['ddscal'], hit_set)

    # Update giant spin Hamiltonian terms
    spin_system['inter']['giant']['coeff'] = del_from_list(spin_system['inter']['giant']['coeff'], hit_set)

    # Update coupling tensor array (2D list-of-lists)
    spin_system['inter']['coupling']['matrix'] = del_rows_cols(
        spin_system['inter']['coupling']['matrix'], hit_set, hit_set
    )

    # Update coordinates
    spin_system['inter']['coordinates'] = del_from_list(spin_system['inter']['coordinates'], hit_set)

    # Update proximity matrix (numpy 2D array or sparse)
    spin_system['inter']['proxmatrix'] = del_np_rows_cols(
        spin_system['inter']['proxmatrix'], hit_list_sorted, hit_list_sorted
    )

    # Update particle-indexed bosonic mode data
    if 'modes' in spin_system['inter']:
        # DIV: a9d41e8295c936d8650980
        modes = spin_system['inter']['modes']

        # Remove particle coordinates from scalar mode parameters
        fields = ['frqs', 'carriers', 'anharms', 'damp', 'dephase']
        for n in range(len(fields)):
            modes[fields[n]] = np.delete(modes[fields[n]], hit_list_sorted)

        # Remove particle coordinates from mode pair channels
        fields = ['exchange', 'kerr', 'longitudinal', 'dispersive', 'coupling_mod', 'zeeman_mod']
        for n in range(len(fields)):
            pairs = del_rows_cols(modes[fields[n]], hit_set, hit_set)

            # Reindex spin leaves inside retained modulation derivative orders
            if fields[n] in ('coupling_mod', 'zeeman_mod'):
                nrows = len(pairs)
                ncols = len(pairs[0]) if nrows > 0 else 0
                nonempty = [k for k in range(nrows * ncols) if pairs[k % nrows][k // nrows] is not None]
                for k in nonempty:
                    orders = list(pairs[k % nrows][k // nrows])
                    for p in range(len(orders)):
                        if orders[p] is None:
                            continue
                        if fields[n] == 'coupling_mod':
                            orders[p] = del_rows_cols(orders[p], hit_set, hit_set)
                        else:
                            orders[p] = del_from_list(orders[p], hit_set)
                    pairs[k % nrows][k // nrows] = orders
            modes[fields[n]] = pairs

        # Discard inapplicable mode data and stale mode assumptions
        if not any(t in ('C', 'V', 'T') for t in spin_system['comp']['types']):
            del spin_system['inter']['modes']
        elif 'strength' in modes:
            del modes['strength']

    # Update relaxation parameters
    rlx = spin_system['rlx']
    if rlx.get('r1_rates') is not None and len(rlx['r1_rates']) > 0:
        rlx['r1_rates'] = del_from_list(rlx['r1_rates'], hit_set)
    if rlx.get('r2_rates') is not None and len(rlx['r2_rates']) > 0:
        rlx['r2_rates'] = del_from_list(rlx['r2_rates'], hit_set)
    if rlx.get('lind_r1_rates') is not None and len(rlx['lind_r1_rates']) > 0:
        rlx['lind_r1_rates'] = del_from_list(rlx['lind_r1_rates'], hit_set)
    if rlx.get('lind_r2_rates') is not None and len(rlx['lind_r2_rates']) > 0:
        rlx['lind_r2_rates'] = del_from_list(rlx['lind_r2_rates'], hit_set)
    if has_elements(rlx.get('srfk_mdepth')):
        rlx['srfk_mdepth'] = del_np_rows_cols(rlx['srfk_mdepth'], hit_list_sorted, hit_list_sorted)
    if has_elements(rlx.get('weiz_r1d')):
        rlx['weiz_r1d'] = del_np_rows_cols(rlx['weiz_r1d'], hit_list_sorted, hit_list_sorted)
    if has_elements(rlx.get('weiz_r2d')):
        rlx['weiz_r2d'] = del_np_rows_cols(rlx['weiz_r2d'], hit_list_sorted, hit_list_sorted)

    # Update scalar relaxation source spins
    if rlx.get('srsk_sources') is not None and len(rlx['srsk_sources']) > 0:
        srsk_spins = np.zeros(nspins, dtype=int)
        for idx in rlx['srsk_sources']:
            srsk_spins[idx] = 1
        srsk_spins = np.delete(srsk_spins, hit_list_sorted)
        rlx['srsk_sources'] = list(np.where(srsk_spins == 1)[0])

    # Update kinetics parameters
    for p in range(len(spin_system['chem']['parts'])):
        subsystem_idx = np.zeros(nspins, dtype=bool)
        for s in spin_system['chem']['parts'][p]:
            subsystem_idx[s] = True
        subsystem_idx = np.delete(subsystem_idx, hit_list_sorted)
        spin_system['chem']['parts'][p] = list(np.where(subsystem_idx)[0])

    if has_elements(spin_system['chem'].get('flux_rate')):
        spin_system['chem']['flux_rate'] = del_np_rows_cols(
            spin_system['chem']['flux_rate'], hit_list_sorted, hit_list_sorted
        )

    # Update radical recombination parameters
    if spin_system['chem'].get('rp_electrons') is not None and len(spin_system['chem']['rp_electrons']) > 0:
        reacting_spins = np.zeros(nspins, dtype=int)
        for idx in spin_system['chem']['rp_electrons']:
            reacting_spins[idx] = 1
        reacting_spins = np.delete(reacting_spins, hit_list_sorted)
        spin_system['chem']['rp_electrons'] = list(np.where(reacting_spins == 1)[0])
    if (
        spin_system['chem'].get('rp_rates') is not None
        and len(spin_system['chem']['rp_rates']) > 0
        and len(spin_system['chem'].get('rp_electrons', [])) < 2
    ):
        raise ValueError('cannot destroy an essential electron in a radical pair system.')

    # If any basis set information is found, destroy it
    if 'bas' in spin_system:
        del spin_system['bas']
        report(spin_system, 'WARNING - basis set information must be re-created.')

    # If any connectivity information is found, destroy it
    if 'conmatrix' in spin_system['inter']:
        del spin_system['inter']['conmatrix']

    # If any symmetry information is found, destroy it
    # KEEP: 61b0b60f5f0a9aa360a2e2
    if 'sym_group' in spin_system['comp']:
        del spin_system['comp']['sym_group']
        del spin_system['comp']['sym_spins']
        del spin_system['comp']['sym_a1g_only']

    # If any assumption information is found, destroy it
    if 'assumptions' in spin_system['inter']:
        del spin_system['inter']['assumptions']
        report(spin_system, 'WARNING - assumption information must be re-created.')
    if 'strength' in spin_system['inter']['zeeman']:
        del spin_system['inter']['zeeman']['strength']
        report(spin_system, 'WARNING - assumption information must be re-created.')
    if 'strength' in spin_system['inter']['giant']:
        del spin_system['inter']['giant']['strength']
        report(spin_system, 'WARNING - assumption information must be re-created.')
    if 'strength' in spin_system['inter']['coupling']:
        del spin_system['inter']['coupling']['strength']
        report(spin_system, 'WARNING - assumption information must be re-created.')

    return spin_system


def _grumble(spin_system: dict, hit_list: list | np.ndarray) -> None:
    """Consistency enforcement for kill_spin inputs."""
    hit_arr = np.atleast_1d(np.asarray(hit_list))
    if hit_arr.dtype == bool:
        if len(hit_arr) != spin_system['comp']['nspins']:
            raise ValueError('the size of the hit mask does not match the number of spins in the system.')
    else:
        if not np.issubdtype(hit_arr.dtype, np.number) or np.any(hit_arr < 0) or np.any(np.mod(hit_arr, 1) != 0):
            raise ValueError('hit_list must be a boolean mask or an array of non-negative integers.')
        if np.any(hit_arr >= spin_system['comp']['nspins']):
            raise ValueError('at least one number in hit_list exceeds the number of spins.')
