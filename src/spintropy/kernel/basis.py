"""
Basis set control.

This is the second mandatory function (after create) that must be
called to build the spin_system data structure.

Syntax:

    spin_system = basis(spin_system, bas)

Parameters:

    spin_system  - primary Spinach data structure, the output
                   of the create function

    bas          - basis set specification dictionary described
                   in detail in the online manual

Outputs:

    spin_system  - primary Spinach data structure, updated with
                   the basis set and related information

Note: it is important to understand the factors that influence
      basis set selection in spin dynamics simulations - see

            http://link.aip.org/link/doi/10.1063/1.3624564

      for further information on this subject.

Translated from basis.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=basis.m

"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import numpy as np
import scipy.sparse as sps

from spintropy import (
    add_citation,
    report,
    banner,
    summary_basis,
    summary_basis_opts,
    symmetry,
    iselectron,
    isnucleus,
    scomponents,
    dfpt,
    prune_subgraphs,
    lin2lm,
    md5_hash,
    ist_product_table,
    int2str,
    num2str,
)


@add_citation('Karabanov2011', 'State space restriction accuracy analysis')
def basis(spin_system: dict, bas: dict) -> dict:
    """Basis set specification and construction.

    Parameters
    ----------
    spin_system : dict
        Primary Spinach data structure from create().
    bas : dict
        Basis set specification dictionary with keys such as
        'formalism', 'approximation', 'inter_level', etc.

    Returns
    -------
    dict
        Updated spin_system with basis set information in
        spin_system['bas'].
    """

    # Show the banner
    banner(spin_system, 'basis_banner')

    # Check the input
    _grumble(spin_system, bas)

    # Store the settings
    # DIV: 88a23090ff45a305aef725
    spin_system['bas'] = dict(bas)

    # Find electrons and nuclei
    e_idx = np.array([iselectron(iso) for iso in spin_system['comp']['isotopes']], dtype=bool)
    n_idx = np.array([isnucleus(iso) for iso in spin_system['comp']['isotopes']], dtype=bool)

    # Find bosonic modes
    b_idx = np.array([t in ('C', 'V', 'T') for t in spin_system['comp']['types']], dtype=bool)

    # Report back to the user
    summary_basis_opts(spin_system)

    # Remind the user about the amplitude cut-off
    report(
        spin_system,
        'coupling tensors with norm below ' + num2str(spin_system['tols']['inter_cutoff']) + ' Hz will be ignored.',
    )

    # Process spherical tensor basis sets
    if spin_system['bas']['formalism'] == 'sphten-liouv':
        # Disallow spherical tensor basis sets for large multiplicities
        if np.any(np.asarray(spin_system['comp']['mults']) > 16):
            raise ValueError('multiplicities above 16 are not supported by sphten-liouv formalism.')

        # Count chemical substances
        nsubst = len(spin_system['chem']['parts'])

        # Run connectivity analysis for IK-DNP basis set
        if spin_system['bas']['approximation'] == 'IK-DNP':
            # Make sure there are only electrons and nuclei
            if np.count_nonzero(e_idx) == 0 or np.count_nonzero(n_idx) == 0:
                raise ValueError('IK-DNP approximation requires both electrons and nuclei.')
            if not np.all(e_idx | n_idx):
                raise ValueError('IK-DNP approximation can only handle electrons and nuclei.')

            # Isolate inter-electron interactions
            nspins = spin_system['comp']['nspins']
            coupling = spin_system['inter']['coupling']['matrix']
            ee_couplings = [[None] * nspins for _ in range(nspins)]
            for n in range(nspins):
                for k in range(nspins):
                    if e_idx[n] and e_idx[k]:
                        ee_couplings[n][k] = coupling[n][k]

            # Isolate electron-nuclear interactions
            en_couplings = [[None] * nspins for _ in range(nspins)]
            for n in range(nspins):
                for k in range(nspins):
                    if (e_idx[n] and n_idx[k]) or (n_idx[n] and e_idx[k]):
                        en_couplings[n][k] = coupling[n][k]

            # Isolate inter-nuclear interactions
            nn_couplings = [[None] * nspins for _ in range(nspins)]
            for n in range(nspins):
                for k in range(nspins):
                    if n_idx[n] and n_idx[k]:
                        nn_couplings[n][k] = coupling[n][k]

            # Remind the user about the amplitude cut-off
            report(
                spin_system,
                'coupling tensors with norm below '
                + num2str(spin_system['tols']['inter_cutoff'])
                + ' Hz will be ignored.',
            )

            # Generate three types of connectivity graphs (e-e, e-n, n-n)
            cutoff = 2 * np.pi * spin_system['tols']['inter_cutoff']
            ee_conmatrix = _cell_norm_matrix(ee_couplings, _full_norm) > cutoff
            en_conmatrix = _cell_norm_matrix(en_couplings, _full_norm) > cutoff
            nn_conmatrix = _cell_norm_matrix(nn_couplings, _full_norm) > cutoff

            # Make sure each spin is connected to itself
            ee_conmatrix = ee_conmatrix | np.eye(nspins, dtype=bool)
            en_conmatrix = en_conmatrix | np.eye(nspins, dtype=bool)
            nn_conmatrix = nn_conmatrix | np.eye(nspins, dtype=bool)

            # Make sure connectivity is reciprocal
            ee_conmatrix = ee_conmatrix | ee_conmatrix.T
            en_conmatrix = en_conmatrix | en_conmatrix.T
            nn_conmatrix = nn_conmatrix | nn_conmatrix.T

        # Coupling tensor norm for the connectivity analysis
        if spin_system['bas']['approximation'] in ('IK-1', 'IK-2', 'IK-SBS'):
            if bas['connectivity'] == 'scalar_couplings':
                # Update the user
                report(spin_system, 'scalar couplings will be used to build the coupling graph.')

                # Norm of the isotropic part of an interaction tensor
                tensor_norm = _scalar_norm

            elif bas['connectivity'] == 'full_tensors':
                # Update the user
                report(spin_system, 'full coupling tensors will be used to build the coupling graph.')

                # Full norm of an interaction tensor
                tensor_norm = _full_norm

        # Run connectivity analysis for IK-1,2 basis sets
        if spin_system['bas']['approximation'] in ('IK-1', 'IK-2'):
            # Build the spin-spin coupling graph connectivity matrix
            # DIV: 5e47b20c501021ec97f943
            nspins = spin_system['comp']['nspins']
            inter_norm = _cell_norm_matrix(spin_system['inter']['coupling']['matrix'], tensor_norm)
            conmatrix = inter_norm > 2 * np.pi * spin_system['tols']['inter_cutoff']
            proxmatrix = spin_system['inter']['proxmatrix']
            proxmatrix = (proxmatrix.toarray() if sps.issparse(proxmatrix) else np.asarray(proxmatrix)) != 0

            # Make sure each spin is connected and proximate to itself
            conmatrix = conmatrix | np.eye(nspins, dtype=bool)
            proxmatrix = proxmatrix | np.eye(nspins, dtype=bool)

            # Make sure connectivity and proximity are reciprocal
            conmatrix = conmatrix | conmatrix.T
            proxmatrix = proxmatrix | proxmatrix.T
            spin_system['inter']['conmatrix'] = sps.csc_matrix(conmatrix)
            spin_system['inter']['proxmatrix'] = sps.csc_matrix(proxmatrix)

            # Issue a report to the user
            report(
                spin_system,
                'connectivity matrix density ' + num2str(100 * np.count_nonzero(conmatrix) / conmatrix.size) + '%',
            )
            report(
                spin_system,
                'proximity matrix density ' + num2str(100 * np.count_nonzero(proxmatrix) / proxmatrix.size) + '%',
            )

            # Determine the number of independent subsystems
            n_subsystems = int(np.max(scomponents(sps.csc_matrix(conmatrix | proxmatrix))))

            # Print a notice to the user
            if n_subsystems > 1:
                report(
                    spin_system,
                    'WARNING - there are ' + num2str(n_subsystems) + ' subsystems that are not coupled to each other.',
                )

        # Run connectivity analysis for IK-SBS basis set
        if spin_system['bas']['approximation'] == 'IK-SBS':
            # Make sure there are both spins and bosonic modes
            # KEEP: 139c3a3c0e424b9755d239
            if np.count_nonzero(b_idx) == 0 or (
                np.count_nonzero((~b_idx) & (np.asarray(spin_system['comp']['mults']) > 1)) == 0
            ):
                raise ValueError('IK-SBS approximation requires both spins and bosonic modes.')

            # Build the spin-spin coupling graph connectivity matrix
            # DIV: 505e058f4eed25fd1d59b9
            nspins = spin_system['comp']['nspins']
            cutoff = 2 * np.pi * spin_system['tols']['inter_cutoff']
            inter_norm = _cell_norm_matrix(spin_system['inter']['coupling']['matrix'], tensor_norm)
            conmatrix = inter_norm > cutoff

            # Bosonic mode connectivity
            if 'modes' in spin_system['inter']:
                # Pairwise bosonic interaction fields list
                chan_flds = ('exchange', 'dispersive', 'kerr', 'longitudinal')

                # Largest pairwise coupling norm between modes and between modes and spins
                mode_norm = np.zeros((nspins, nspins))
                for name in chan_flds:
                    mode_norm = np.maximum(
                        mode_norm, _cell_norm_matrix(spin_system['inter']['modes'][name], _full_norm)
                    )

                # Build the mode connectivity matrix
                mode_conmat = mode_norm > cutoff

                # Over coupling tensor derivatives with respect to mode coordinates
                mode_rows, mode_cols = _find_nonempty(spin_system['inter']['modes']['coupling_mod'])
                for n in range(len(mode_rows)):
                    # Over derivative orders
                    derivs = spin_system['inter']['modes']['coupling_mod'][mode_rows[n]][mode_cols[n]]
                    for m in range(len(derivs)):
                        # Skip empty derivative orders
                        if derivs[m] is None:
                            continue

                        # Spin pairs whose coupling derivative is above the cut-off
                        spin_rows, spin_cols = np.nonzero(_cell_norm_matrix(derivs[m], tensor_norm) > cutoff)

                        # Connect the modes and the spin pair
                        for k in range(spin_rows.size):
                            particles = [mode_rows[n], mode_cols[n], int(spin_rows[k]), int(spin_cols[k])]
                            mode_conmat[np.ix_(particles, particles)] = True

                # Over effective field derivatives with respect to mode coordinates
                mode_rows, mode_cols = _find_nonempty(spin_system['inter']['modes']['zeeman_mod'])
                for n in range(len(mode_rows)):
                    # Over derivative orders
                    derivs = spin_system['inter']['modes']['zeeman_mod'][mode_rows[n]][mode_cols[n]]
                    for m in range(len(derivs)):
                        # Skip empty derivative orders
                        if derivs[m] is None:
                            continue

                        # Spins whose field derivative is above the cut-off
                        _, field_spins = np.nonzero(_cell_norm_matrix([derivs[m]], _full_norm) > cutoff)

                        # Connect the modes and the spin
                        for k in range(field_spins.size):
                            particles = [mode_rows[n], mode_cols[n], int(field_spins[k])]
                            mode_conmat[np.ix_(particles, particles)] = True

                # Merge spin and bosonic mode connectivity matrices
                conmatrix = conmatrix | mode_conmat

                # Update the user
                report(spin_system, 'bosonic mode couplings above the cut-off added to the coupling graph.')

            # Make sure connectivity is reciprocal
            conmatrix = conmatrix | conmatrix.T
            spin_system['inter']['conmatrix'] = sps.csc_matrix(conmatrix)

            # Isolate boson-boson connectivity
            bb_conmatrix = conmatrix.copy()
            bb_conmatrix[~b_idx, :] = False
            bb_conmatrix[:, ~b_idx] = False

            # Isolate spin-boson connectivity
            sb_conmatrix = conmatrix.copy()
            sb_conmatrix[np.ix_(b_idx, b_idx)] = False
            sb_conmatrix[np.ix_(~b_idx, ~b_idx)] = False

            # Isolate spin-spin connectivity
            ss_conmatrix = conmatrix.copy()
            ss_conmatrix[b_idx, :] = False
            ss_conmatrix[:, b_idx] = False

            # Make sure each particle is connected to itself
            bb_conmatrix = bb_conmatrix | np.eye(nspins, dtype=bool)
            sb_conmatrix = sb_conmatrix | np.eye(nspins, dtype=bool)
            ss_conmatrix = ss_conmatrix | np.eye(nspins, dtype=bool)

            # Issue a report to the user
            report(
                spin_system,
                'boson-boson connectivity matrix density '
                + num2str(100 * np.count_nonzero(bb_conmatrix) / bb_conmatrix.size)
                + '%',
            )
            report(
                spin_system,
                'spin-boson connectivity matrix density '
                + num2str(100 * np.count_nonzero(sb_conmatrix) / sb_conmatrix.size)
                + '%',
            )
            report(
                spin_system,
                'spin-spin connectivity matrix density '
                + num2str(100 * np.count_nonzero(ss_conmatrix) / ss_conmatrix.size)
                + '%',
            )

        # Build state lists for individual spins
        nspins = spin_system['comp']['nspins']
        spin_state_lists = []
        for n in range(nspins):
            spin_state_lists.append(np.arange(spin_system['comp']['mults'][n] ** 2))

        # Apply longitudinal filters
        if 'longitudinal' in bas:
            for s in range(nsubst):
                for entry in bas['longitudinal'][s]:
                    # Find the specified spins within the current substance
                    if not isinstance(entry, str):
                        spins_in_question = np.asarray(entry).ravel(order='F').astype(int)
                        if not np.all(np.isin(spins_in_question, spin_system['chem']['parts'][s])):
                            # DIV: 336e231d0cdd6d32c9f401
                            raise ValueError(
                                "bas['longitudinal']["
                                + int2str(s)
                                + '] refers to spins outside substance '
                                + int2str(s + 1)
                                + '.'
                            )
                    else:
                        # DIV: 1e2de9e54129ebfd7a6079
                        part = np.asarray(spin_system['chem']['parts'][s], dtype=int).ravel(order='F')
                        isotope_match = np.array(
                            [spin_system['comp']['isotopes'][p] == entry for p in part], dtype=bool
                        )
                        spins_in_question = part[isotope_match]
                        if spins_in_question.size == 0:
                            raise ValueError('no ' + entry + ' spins in substance ' + int2str(s + 1) + '.')

                    # Kill unwanted states
                    for n in spins_in_question:
                        report(spin_system, 'keeping only longitudinal states on spin ' + num2str(n + 1) + '...')
                        _, M = lin2lm(spin_state_lists[n])
                        spin_state_lists[n] = spin_state_lists[n][M == 0]

        # Compute subspace dimensions for individual spins
        spin_dims = np.array([len(x) for x in spin_state_lists])

        # Preallocate subgraph lists and their substance indices
        subgraph_blocks = []
        subgraph_subst_blocks = []

        # Loop over chemical substances
        for s in range(nsubst):
            # Spins of the current substance
            spins_in_subst = np.asarray(spin_system['chem']['parts'][s], dtype=int).ravel(order='F')
            nspins_in_subst = spins_in_subst.size
            report(spin_system, 'chemical substance ' + int2str(s + 1) + ', ' + int2str(nspins_in_subst) + ' spins:')
            subst_block = np.ix_(spins_in_subst, spins_in_subst)

            # Generate subgraphs in the spin index of the substance
            approximation = spin_system['bas']['approximation']
            if approximation == 'none':
                # Single subgraph with all spins of the substance
                coupling_subgraphs = np.ones((1, nspins_in_subst), dtype=bool)

                # Do not run proximity analysis
                proximity_subgraphs = np.zeros((0, nspins_in_subst), dtype=bool)

            elif approximation == 'IK-0':
                # Clip the correlation level to the substance size
                inter_level = min(nspins_in_subst, int(bas['inter_level']))

                # Find all possible groups of inter_level spins
                col_index = list(combinations(range(nspins_in_subst), inter_level))

                # Get the number of groups
                ngroups = len(col_index)

                # Generate the subgraph list
                coupling_subgraphs = np.zeros((ngroups, nspins_in_subst), dtype=bool)
                for g in range(ngroups):
                    coupling_subgraphs[g, list(col_index[g])] = True
                report(spin_system, '    ' + num2str(ngroups) + ' subgraphs generated by combinatorial analysis.')

                # Do not run proximity analysis
                proximity_subgraphs = np.zeros((0, nspins_in_subst), dtype=bool)

            elif approximation == 'IK-1':
                # Clip the correlation levels to the substance size
                inter_level = min(nspins_in_subst, int(bas['inter_level']))
                prox_level = min(nspins_in_subst, int(bas['prox_level']))

                # Run connectivity analysis
                coupling_subgraphs = dfpt(conmatrix[subst_block], inter_level)
                report(
                    spin_system,
                    '    ' + num2str(coupling_subgraphs.shape[0]) + ' subgraphs generated from coupling data.',
                )

                # Run proximity analysis
                proximity_subgraphs = dfpt(proxmatrix[subst_block], prox_level)
                report(
                    spin_system,
                    '    ' + num2str(proximity_subgraphs.shape[0]) + ' subgraphs generated from proximity data.',
                )

            elif approximation == 'IK-2':
                # Clip the proximity level to the substance size
                prox_level = min(nspins_in_subst, int(bas['prox_level']))

                # Run connectivity analysis
                coupling_subgraphs = np.unique(conmatrix[subst_block], axis=0)
                report(
                    spin_system,
                    '    ' + num2str(coupling_subgraphs.shape[0]) + ' subgraphs generated from coupling data.',
                )

                # Run proximity analysis
                proximity_subgraphs = dfpt(proxmatrix[subst_block], prox_level)
                report(
                    spin_system,
                    '    ' + num2str(proximity_subgraphs.shape[0]) + ' subgraphs generated from proximity data.',
                )

            elif approximation == 'IK-DNP':
                # Clip the correlation levels to the substance size
                inter_level = np.minimum(nspins_in_subst, np.asarray(bas['inter_level']))

                # Inter-electron connectivity analysis
                ee_subgraphs = dfpt(ee_conmatrix[subst_block], int(inter_level[0]))
                report(
                    spin_system,
                    '    generated '
                    + num2str(ee_subgraphs.shape[0] - np.count_nonzero(n_idx[spins_in_subst]))
                    + ' inter-electron subgraphs.',
                )

                # Electron-nuclear connectivity analysis
                en_subgraphs = dfpt(en_conmatrix[subst_block], int(inter_level[1]))
                report(spin_system, '    generated ' + num2str(en_subgraphs.shape[0]) + ' electron-nuclear subgraphs.')

                # Inter-nuclear connectivity analysis
                nn_subgraphs = dfpt(nn_conmatrix[subst_block], int(inter_level[2]))
                report(
                    spin_system,
                    '    generated '
                    + num2str(nn_subgraphs.shape[0] - np.count_nonzero(e_idx[spins_in_subst]))
                    + ' inter-nuclear subgraphs.',
                )

                # Merge coupling subgraph lists
                coupling_subgraphs = sps.vstack([ee_subgraphs, en_subgraphs, nn_subgraphs], format='csc')

                # Do not run proximity analysis
                proximity_subgraphs = np.zeros((0, nspins_in_subst), dtype=bool)

            elif approximation == 'IK-SBS':
                # Clip the correlation levels to the substance size
                inter_level = np.minimum(nspins_in_subst, np.asarray(bas['inter_level']))

                # Boson-boson connectivity analysis
                bb_subgraphs = dfpt(bb_conmatrix[subst_block], int(inter_level[0]))
                report(
                    spin_system,
                    '    generated '
                    + num2str(bb_subgraphs.shape[0] - np.count_nonzero(~b_idx[spins_in_subst]))
                    + ' boson-boson subgraphs.',
                )

                # Spin-boson connectivity analysis
                sb_subgraphs = dfpt(sb_conmatrix[subst_block], int(inter_level[1]))
                report(spin_system, '    generated ' + num2str(sb_subgraphs.shape[0]) + ' spin-boson subgraphs.')

                # Spin-spin connectivity analysis
                ss_subgraphs = dfpt(ss_conmatrix[subst_block], int(inter_level[2]))
                report(
                    spin_system,
                    '    generated '
                    + num2str(ss_subgraphs.shape[0] - np.count_nonzero(b_idx[spins_in_subst]))
                    + ' spin-spin subgraphs.',
                )

                # Merge coupling subgraph lists
                coupling_subgraphs = sps.vstack([bb_subgraphs, sb_subgraphs, ss_subgraphs], format='csc')

                # Do not run proximity analysis
                proximity_subgraphs = np.zeros((0, nspins_in_subst), dtype=bool)

            else:
                # Complain and bomb out
                raise ValueError('unrecognised basis set.')

            # Include user-specified subgraphs that belong to the substance
            manual_subgraphs = np.zeros((0, nspins_in_subst), dtype=bool)
            # DIV: a37481c7d170c27cdfbe8f
            if 'manual' in bas and bas['manual'] is not None:
                manual = bas['manual'].toarray() if sps.issparse(bas['manual']) else np.asarray(bas['manual'])
                for n in range(manual.shape[0]):
                    if np.count_nonzero(manual[n, spins_in_subst]) == np.count_nonzero(manual[n, :]):
                        manual_subgraphs = np.vstack([manual_subgraphs, manual[n, spins_in_subst].astype(bool)])
                    elif np.count_nonzero(manual[n, spins_in_subst]) > 0:
                        raise ValueError(
                            'row ' + int2str(n + 1) + " of bas['manual'] crosses chemical substance boundaries."
                        )
                report(
                    spin_system, '    added ' + num2str(manual_subgraphs.shape[0]) + ' subgraphs specified by the user.'
                )

            # Assemble the subgraph list
            # DIV: 6f49b63f480b0231aaf436
            subgraphs_in_subst = np.vstack(
                [
                    x.toarray() if sps.issparse(x) else np.asarray(x)
                    for x in (coupling_subgraphs, proximity_subgraphs, manual_subgraphs)
                ]
            ).astype(bool)

            # Prune subgraphs involving spin zero particles
            subgraphs_in_subst[:, np.asarray(spin_system['comp']['mults'])[spins_in_subst] == 1] = False

            # Remove empty, identical, and enclosed subgraphs
            subgraphs_in_subst = subgraphs_in_subst[subgraphs_in_subst.any(axis=1), :]
            subgraphs_in_subst = prune_subgraphs(np.unique(subgraphs_in_subst, axis=0))

            # Report back to the user
            subgraph_sizes = subgraphs_in_subst.sum(axis=1)
            if subgraph_sizes.size > 0:
                for n in range(int(np.min(subgraph_sizes)), int(np.max(subgraph_sizes)) + 1):
                    if np.count_nonzero(subgraph_sizes == n) > 0:
                        report(
                            spin_system,
                            '    keeping '
                            + num2str(np.count_nonzero(subgraph_sizes == n))
                            + ' subgraphs with '
                            + num2str(n)
                            + ' spins each.',
                        )
            if 'projections' in bas and np.size(bas['projections'][s]) > 0:
                report(
                    spin_system,
                    '    keeping only coherence orders with M=['
                    + num2str(np.asarray(bas['projections'][s]).ravel(order='F'))
                    + ']...',
                )

            # Embed the subgraphs into the full spin index
            subgraph_block = np.zeros((subgraphs_in_subst.shape[0], nspins), dtype=bool)
            subgraph_block[:, spins_in_subst] = subgraphs_in_subst
            subgraph_blocks.append(subgraph_block)
            subgraph_subst_blocks.append(np.full(subgraphs_in_subst.shape[0], s, dtype=int))

        # Merge the subgraph lists of all substances
        subgraphs = np.vstack(subgraph_blocks)
        subgraph_subst = np.concatenate(subgraph_subst_blocks)

        # Resolve zero-quantum filter spins for each substance
        zq_spins = np.zeros((nsubst, nspins), dtype=bool)
        if 'zero_quantum' in bas:
            for s in range(nsubst):
                for entry in bas['zero_quantum'][s]:
                    # Find the specified spins within the current substance
                    if not isinstance(entry, str):
                        spins_in_question = np.asarray(entry).ravel(order='F').astype(int)
                        if not np.all(np.isin(spins_in_question, spin_system['chem']['parts'][s])):
                            # DIV: 4c103aeb0da2d034212dd4
                            raise ValueError(
                                "bas['zero_quantum']["
                                + int2str(s)
                                + '] refers to spins outside substance '
                                + int2str(s + 1)
                                + '.'
                            )
                    else:
                        part = np.asarray(spin_system['chem']['parts'][s], dtype=int).ravel(order='F')
                        isotope_match = np.array(
                            [spin_system['comp']['isotopes'][p] == entry for p in part], dtype=bool
                        )
                        spins_in_question = part[isotope_match]
                        if spins_in_question.size == 0:
                            raise ValueError('no ' + entry + ' spins in substance ' + int2str(s + 1) + '.')

                    # Add to the zero-quantum spin set of the substance
                    zq_spins[s, spins_in_question] = True

                if np.any(zq_spins[s, :]):
                    report(
                        spin_system,
                        'keeping only the zero-quantum states on spins '
                        + num2str(np.flatnonzero(zq_spins[s, :]) + 1)
                        + '...',
                    )

        # Balance the subgraph list
        shuffle = np.random.permutation(subgraphs.shape[0])
        subgraphs = subgraphs[shuffle, :]
        subgraph_subst = subgraph_subst[shuffle]

        # Populate the basis descriptor array
        report(spin_system, 'building basis set descriptor...')
        basis_spec_parts = []
        for n in range(subgraphs.shape[0]):
            # Determine which spins belong to the current subgraph
            spins_involved = np.flatnonzero(subgraphs[n, :])
            nspins_involved = spins_involved.size

            # Determine the total number of states in the current subgraph
            nstates = int(np.prod(spin_dims[spins_involved]))

            # Preallocate the local descriptor array
            # DIV: 1f56d6f03e4acf61592cce
            local_basis_spec = np.zeros((nstates, nspins_involved), dtype=np.uint8)

            # Populate the local descriptor array
            for k in range(nspins_involved):
                # Compute preceding dimension
                dim_before = int(np.prod(spin_dims[spins_involved[:k]]))

                # Get the current spin states
                current_states = spin_state_lists[spins_involved[k]]

                # Compute following dimension
                dim_after = int(np.prod(spin_dims[spins_involved[k + 1 :]]))

                # Replicate the state list into the direct product order
                local_basis_spec[:, k] = np.tile(np.repeat(current_states, dim_after), dim_before)

            # Apply coherence order filter, always keeping the unit state
            if 'projections' in bas and np.size(bas['projections'][subgraph_subst[n]]) > 0:
                _, M = lin2lm(local_basis_spec)
                state_mask = np.isin(
                    np.sum(M, axis=1), np.asarray(bas['projections'][subgraph_subst[n]]).ravel(order='F')
                )
                state_mask[0] = True
                local_basis_spec = local_basis_spec[state_mask, :]

            # Apply zero-quantum filter over the specified spins of the substance
            if np.any(zq_spins[subgraph_subst[n], spins_involved]):
                _, M = lin2lm(local_basis_spec[:, zq_spins[subgraph_subst[n], spins_involved]])
                local_basis_spec = local_basis_spec[np.sum(M, axis=1) == 0, :]

            # Drop excessive inter-nuclear correlations
            if spin_system['bas']['approximation'] == 'IK-DNP':
                # Identify inter-nuclear correlations
                # DIV: 8ea4558ef159e9f7bb6d0d
                corr_order = np.count_nonzero(local_basis_spec, axis=1)
                nn_corr_order = np.count_nonzero(local_basis_spec[:, n_idx[spins_involved]], axis=1)
                pure_nn_state = corr_order == nn_corr_order
                pure_nn_state[0] = False

                # Build the drop mask
                state_mask = pure_nn_state & (nn_corr_order > bas['inter_level'][2])

                # Kill the states
                local_basis_spec = local_basis_spec[~state_mask, :]

            # Drop excessive pure boson-boson and pure spin-spin correlations
            if spin_system['bas']['approximation'] == 'IK-SBS':
                # Identify pure boson-boson and pure spin-spin correlations
                corr_order = np.count_nonzero(local_basis_spec, axis=1)
                bb_corr_order = np.count_nonzero(local_basis_spec[:, b_idx[spins_involved]], axis=1)
                ss_corr_order = corr_order - bb_corr_order
                pure_bb_state = corr_order == bb_corr_order
                pure_ss_state = corr_order == ss_corr_order
                pure_bb_state[0] = False
                pure_ss_state[0] = False

                # Build the drop mask
                state_mask = (pure_bb_state & (bb_corr_order > bas['inter_level'][0])) | (
                    pure_ss_state & (ss_corr_order > bas['inter_level'][2])
                )

                # Kill the states
                local_basis_spec = local_basis_spec[~state_mask, :]

            # Embed the descriptor into the full spin index
            rows, cols = np.nonzero(local_basis_spec)
            basis_spec_parts.append(
                sps.csr_matrix(
                    (local_basis_spec[rows, cols], (rows, spins_involved[cols])),
                    shape=(local_basis_spec.shape[0], nspins),
                    dtype=np.uint8,
                )
            )

        # Pull basis descriptor from the nodes, unit state first
        basis_spec = sps.vstack([sps.csr_matrix((1, nspins), dtype=np.uint8)] + basis_spec_parts, format='csr')

        # Eliminate redundant states using a hash table
        report(spin_system, 'eliminating redundant states...')
        # DIV: f9a9b70a0c10986dbd753d
        basis_spec = basis_spec.toarray()
        _, first_occurrence = np.unique(basis_spec, axis=0, return_index=True)
        basis_spec = basis_spec[np.sort(first_occurrence), :]

        # Sort the basis explicitly
        report(spin_system, 'sorting the basis...')
        sort_order = np.lexsort(basis_spec[:, ::-1].T)
        # KEEP: e015fe6f27548938b7d6c6
        spin_system['bas']['basis'] = sps.csc_matrix(basis_spec[sort_order, :]).astype(np.int64)

        # Total projection quantum number and correlation order of each state
        # DIV: c84b21fb4462d31618b91e
        basis_csr = spin_system['bas']['basis'].tocsr()
        rank_data, proj_data = lin2lm(basis_csr.data)
        state_of_entry = np.repeat(np.arange(basis_csr.shape[0]), np.diff(basis_csr.indptr))
        spin_system['bas']['tot_proj'] = np.zeros(basis_csr.shape[0], dtype=np.int64)
        np.add.at(spin_system['bas']['tot_proj'], state_of_entry, proj_data)
        spin_system['bas']['tot_cord'] = np.zeros(basis_csr.shape[0], dtype=np.int64)
        np.add.at(spin_system['bas']['tot_cord'], state_of_entry, (rank_data != 0).astype(np.int64))

        # Report on chemical species
        for s in range(nsubst):
            nstates = np.count_nonzero(
                np.asarray(spin_system['bas']['basis'][:, spin_system['chem']['parts'][s]].sum(axis=1)).ravel()
            )
            report(spin_system, 'chemical substance ' + int2str(s + 1) + ': ' + num2str(nstates) + ' states.')

        # Print the summary
        summary_basis(spin_system)

        # Run the symmetry treatment
        spin_system = symmetry(spin_system, bas)

    # Process Hilbert space Zeeman basis
    if spin_system['bas']['formalism'] in ('zeeman-hilb', 'zeeman-wavef'):
        # Preallocate and fill basis set array
        mults = spin_system['comp']['mults']
        nspins = spin_system['comp']['nspins']
        total_dim = int(np.prod(mults))
        basis_array = _zeeman_index_table(mults, nspins)

        # Store the basis
        spin_system['bas']['basis'] = sps.csc_matrix(basis_array)

        # Report to the user
        report(spin_system, 'matrix dimension for all operators and states: ' + num2str(total_dim))

        # Run the symmetry treatment
        spin_system = symmetry(spin_system, bas)

    # Process Liouville space Zeeman basis
    if spin_system['bas']['formalism'] == 'zeeman-liouv':
        # Build the Hilbert space Zeeman index table
        mults = spin_system['comp']['mults']
        nspins = spin_system['comp']['nspins']
        dim = int(np.prod(mults))
        zbas = _zeeman_index_table(mults, nspins)

        # Ket and bra index tables in the vectorisation order
        basis_array = np.hstack([np.tile(zbas, (dim, 1)), np.kron(zbas, np.ones((dim, 1), dtype=int))])

        # Store the basis
        spin_system['bas']['basis'] = sps.csc_matrix(basis_array)

        # Report to the user
        report(spin_system, 'matrix dimension for all superoperators and state vectors: ' + num2str(dim**2))

        # Run the symmetry treatment
        spin_system = symmetry(spin_system, bas)

    # Preload Lie algebra structure tables
    if spin_system['bas']['formalism'] == 'sphten-liouv':
        # Inform the user
        report(spin_system, 'caching Lie structure tables...')

        # Find the spin multiplicities present
        unique_mults = np.unique(np.asarray(spin_system['comp']['mults'], dtype=int))

        # Create the structure table dictionaries
        # DIV: 619c7381cf6543a31f10d3
        spin_system['bas']['lpst'] = {}
        spin_system['bas']['rpst'] = {}

        # Fill the dictionaries
        for n in unique_mults[unique_mults != 1]:
            # Load from disk or compute
            lpst, rpst = ist_product_table(int(n))

            # Left product structure table
            spin_system['bas']['lpst'][int(n)] = lpst

            # Right product structure table
            spin_system['bas']['rpst'][int(n)] = rpst

    # Hash the basis descriptor for caching tools later
    enable_list = spin_system.get('sys', {}).get('enable', [])
    if 'op_cache' in enable_list or 'ham_cache' in enable_list:
        spin_system['bas']['basis_hash'] = md5_hash(spin_system['bas']['basis'])

    return spin_system


def _zeeman_index_table(mults, nspins: int) -> np.ndarray:
    """The Hilbert space Zeeman index table: one column per spin, one row per state.

    Column n runs over spin n's projections and is constant along every other
    spin, so the LAST spin's index varies fastest.
    """

    table = np.zeros((int(np.prod(mults)), nspins), dtype=int)
    for n in range(nspins):
        current_column = np.array([1])
        for k in range(nspins):
            if n == k:
                current_column = np.kron(current_column, np.arange(1, mults[k] + 1))
            else:
                current_column = np.kron(current_column, np.ones(mults[k], dtype=int))
        table[:, n] = current_column
    return table


def _cell_norm_matrix(cells: list, norm_function: Callable[[object], float]) -> np.ndarray:
    """The norm of every entry of a two-dimensional nested list.

    Parameters
    ----------
    cells : list of lists
        Rectangular nested list whose entries are None, the empty
        cell, or a numeric scalar, vector or matrix.
    norm_function : callable
        Maps one non-empty entry to a non-negative float.

    Returns
    -------
    numpy.ndarray
        Dense array of the norms, zero wherever a cell is empty.
    """

    # Preallocate the norm array
    norms = np.zeros((len(cells), len(cells[0]) if len(cells) > 0 else 0))

    # Fill the norm array
    # DIV: 2251da4b0599e8f0fd6a9f
    for n in range(len(cells)):
        for k in range(len(cells[n])):
            if cells[n][k] is not None and np.size(cells[n][k]) > 0:
                norms[n, k] = norm_function(cells[n][k])
    return norms


def _full_norm(tensor: object) -> float:
    """The 2-norm of a tensor: its largest singular value, which is abs(x) for a scalar."""

    return float(np.linalg.norm(np.atleast_2d(np.asarray(tensor)), 2))


def _scalar_norm(tensor: object) -> float:
    """abs(trace(x)/3): the norm of the isotropic part of an interaction tensor."""

    return float(abs(np.trace(np.asarray(tensor)) / 3))


def _find_nonempty(cells: list) -> tuple[list[int], list[int]]:
    """Row and column indices of the non-empty entries of a nested list, in column-major order."""

    # Walk the columns in the outer loop, so that the indices come out column-major
    rows = []
    cols = []
    ncols = len(cells[0]) if len(cells) > 0 else 0
    for k in range(ncols):
        for n in range(len(cells)):
            if cells[n][k] is not None:
                rows.append(n)
                cols.append(k)
    return rows, cols


def _grumble(spin_system: dict, bas: dict) -> None:
    """Input validation for basis.

    Parameters
    ----------
    spin_system : dict
        Primary Spinach data structure.
    bas : dict
        Basis set specification dictionary.
    """

    # Check bas['formalism']
    if 'formalism' not in bas:
        raise ValueError("basis specification in bas['formalism'] is required.")
    if not isinstance(bas['formalism'], str):
        raise ValueError("bas['formalism'] must be a string.")
    if bas['formalism'] not in ('zeeman-hilb', 'zeeman-liouv', 'sphten-liouv', 'zeeman-wavef'):
        raise ValueError('unrecognized formalism - see the basis preparation section of the manual.')

    # Check zeeman-hilb formalism options
    if bas['formalism'] == 'zeeman-hilb':
        # Check bas['approximation']
        if 'approximation' not in bas:
            raise ValueError("approximation level must be specified in bas['approximation'] for zeeman-hilb formalism.")
        if not isinstance(bas['approximation'], str):
            raise ValueError("bas['approximation'] must be a string.")
        if bas['approximation'] not in ('none',):
            raise ValueError("bas['approximation'] should be set to 'none' in zeeman-hilb formalism.")

    # Check zeeman-liouv formalism options
    if bas['formalism'] == 'zeeman-liouv':
        # Check bas['approximation']
        if 'approximation' not in bas:
            raise ValueError(
                "approximation level must be specified in bas['approximation'] for zeeman-liouv formalism."
            )
        if not isinstance(bas['approximation'], str):
            raise ValueError("bas['approximation'] must be a string.")
        if bas['approximation'] not in ('none',):
            raise ValueError("bas['approximation'] should be set to 'none' in zeeman-liouv formalism.")

    # Check sphten-liouv formalism options
    if bas['formalism'] == 'sphten-liouv':
        # Check bas['approximation']
        if 'approximation' not in bas:
            raise ValueError(
                "approximation level must be specified in bas['approximation'] for sphten-liouv formalism."
            )
        if not isinstance(bas['approximation'], str):
            raise ValueError("bas['approximation'] must be a string.")
        if bas['approximation'] not in ('IK-0', 'IK-1', 'IK-2', 'IK-DNP', 'IK-SBS', 'none'):
            raise ValueError('unrecognized approximation - see the basis preparation section of the manual.')

        # Disallow bosonic modes in IK-1,2 basis sets
        if bas['approximation'] in ('IK-1', 'IK-2') and any(t in ('C', 'V', 'T') for t in spin_system['comp']['types']):
            raise ValueError(
                'IK-1 and IK-2 basis sets are for spin-only systems, use IK-SBS when bosonic modes are present.'
            )

        # Check bas['connectivity']
        if bas['approximation'] in ('IK-1', 'IK-2', 'IK-SBS'):
            if 'connectivity' not in bas:
                raise ValueError("connectivity type must be specified in bas['connectivity'] variable.")
            if not isinstance(bas['connectivity'], str):
                raise ValueError("bas['connectivity'] must be a string.")
            if bas['connectivity'] not in ('scalar_couplings', 'full_tensors'):
                raise ValueError('unknown connectivity type - see the basis preparation section of the manual.')

        # Check bas['inter_level']
        if bas['approximation'] in ('IK-0', 'IK-1', 'IK-DNP', 'IK-SBS') and 'inter_level' not in bas:
            raise ValueError("connectivity tracing depth must be specified in bas['inter_level'] variable.")
        if bas['approximation'] in ('IK-0', 'IK-1'):
            inter_level = bas['inter_level']
            if not isinstance(inter_level, (int, np.integer)) or inter_level < 1:
                raise ValueError("bas['inter_level'] must be a positive integer.")
            if inter_level > len(spin_system['comp']['isotopes']):
                raise ValueError("bas['inter_level'] cannot be greater than the number of spins in the system.")
        if bas['approximation'] == 'IK-DNP':
            # DIV: 2f4f4773edf9a8bae7fd26
            level_arr = np.asarray(bas['inter_level'])
            if (
                not np.issubdtype(level_arr.dtype, np.number)
                or np.iscomplexobj(level_arr)
                or level_arr.ndim != 1
                or level_arr.size != 3
                or np.any(np.mod(level_arr, 1) != 0)
                or np.any(level_arr < 1)
            ):
                raise ValueError("bas['inter_level'] must be a vector with three positive integers.")
            n_electrons = sum(1 for iso in spin_system['comp']['isotopes'] if iselectron(iso))
            n_nuclei = sum(1 for iso in spin_system['comp']['isotopes'] if isnucleus(iso))
            n_spins = len(spin_system['comp']['isotopes'])
            if level_arr[0] > n_electrons:
                raise ValueError("bas['inter_level'][0] cannot exceed the number of electrons in the system.")
            if level_arr[1] > n_spins:
                raise ValueError("bas['inter_level'][1] cannot exceed the number of spins in the system.")
            if level_arr[2] > n_nuclei:
                raise ValueError("bas['inter_level'][2] cannot exceed the number of nuclei in the system.")
        if bas['approximation'] == 'IK-SBS':
            # DIV: fae77db166a46bebfff9c9
            level_arr = np.asarray(bas['inter_level'])
            if (
                not np.issubdtype(level_arr.dtype, np.number)
                or np.iscomplexobj(level_arr)
                or level_arr.ndim != 1
                or level_arr.size != 3
                or np.any(np.mod(level_arr, 1) != 0)
                or np.any(level_arr < 1)
            ):
                raise ValueError("bas['inter_level'] must be a vector with three positive integers.")
            mode_mask = np.array([t in ('C', 'V', 'T') for t in spin_system['comp']['types']], dtype=bool)
            n_modes = int(np.count_nonzero(mode_mask))
            n_spins = int(np.count_nonzero((~mode_mask) & (np.asarray(spin_system['comp']['mults']) > 1)))
            if level_arr[0] > n_modes:
                raise ValueError("bas['inter_level'][0] cannot exceed the number of bosonic modes in the system.")
            if level_arr[1] > n_modes + n_spins:
                raise ValueError("bas['inter_level'][1] cannot exceed the number of particles in the system.")
            if level_arr[2] > n_spins:
                raise ValueError("bas['inter_level'][2] cannot exceed the number of spins in the system.")

        # Check bas['prox_level']
        if bas['approximation'] in ('IK-1', 'IK-2') and 'prox_level' not in bas:
            raise ValueError("proximity tracing depth must be specified in bas['prox_level'] variable.")
        if 'prox_level' in bas:
            prox_level = bas['prox_level']
            if not isinstance(prox_level, (int, np.integer)) or prox_level < 1:
                raise ValueError("bas['prox_level'] must be a positive integer.")
            if prox_level > len(spin_system['comp']['isotopes']):
                raise ValueError("bas['prox_level'] cannot be greater than the number of spins in the system.")

        # Check bas['manual']
        if 'manual' in bas:
            manual = bas['manual']
            if manual is not None:
                if isinstance(manual, np.ndarray):
                    if manual.ndim != 2:
                        raise ValueError("bas['manual'] must be a logical matrix.")
                    if manual.shape[1] != spin_system['comp']['nspins']:
                        raise ValueError(
                            "the number of columns in bas['manual'] must be equal to the number of spins in the system."
                        )
                elif sps.issparse(manual):
                    if manual.shape[1] != spin_system['comp']['nspins']:
                        raise ValueError(
                            "the number of columns in bas['manual'] must be equal to the number of spins in the system."
                        )
                else:
                    raise ValueError("bas['manual'] must be a logical matrix.")

        # Check bas['projections']
        if 'projections' in bas:
            # DIV: 3cdd600d1a371cfd120271
            if not isinstance(bas['projections'], list) or len(bas['projections']) != len(spin_system['chem']['parts']):
                raise ValueError("bas['projections'] must be a list with one element per chemical substance.")
            for entry in bas['projections']:
                # DIV: d14a46ed9bec31ac395f1b
                entry_arr = np.asarray(entry)
                if (
                    not np.issubdtype(entry_arr.dtype, np.number)
                    or np.iscomplexobj(entry_arr)
                    or (
                        entry_arr.size > 0
                        and not (entry_arr.ndim <= 1 or (entry_arr.ndim == 2 and entry_arr.shape[0] == 1))
                    )
                    or np.any(np.mod(entry_arr, 1) != 0)
                ):
                    raise ValueError("elements of bas['projections'] must be empty or row vectors of integers.")

        # Check bas['longitudinal']
        if 'longitudinal' in bas:
            if not isinstance(bas['longitudinal'], list) or len(bas['longitudinal']) != len(
                spin_system['chem']['parts']
            ):
                raise ValueError("bas['longitudinal'] must be a list with one element per chemical substance.")
            for subst_entries in bas['longitudinal']:
                if not isinstance(subst_entries, list):
                    raise ValueError("elements of bas['longitudinal'] must be lists.")
                for entry in subst_entries:
                    if isinstance(entry, str):
                        # Isotope name entries must name a spin that is present
                        if entry not in spin_system['comp']['isotopes']:
                            raise ValueError("bas['longitudinal'] refers to spins that are not present in the system.")
                    else:
                        # Everything else must be a real integer spin index within bounds
                        # DIV: c31a4fcf04a9059d2b6515
                        entry_arr = np.atleast_1d(np.asarray(entry))
                        if not np.issubdtype(entry_arr.dtype, np.number) or np.iscomplexobj(entry_arr):
                            raise ValueError(
                                "bas['longitudinal'] must contain isotope strings or vectors of spin numbers."
                            )
                        if (
                            np.any(np.mod(entry_arr, 1) != 0)
                            or np.any(entry_arr < 0)
                            or np.any(entry_arr > spin_system['comp']['nspins'] - 1)
                        ):
                            raise ValueError(
                                "numeric entries in bas['longitudinal'] must be non-negative integers "
                                'within the system bounds.'
                            )

        # Check bas['zero_quantum']
        if 'zero_quantum' in bas:
            # DIV: 45bdd011a5123e951ea7b7
            if not isinstance(bas['zero_quantum'], list) or len(bas['zero_quantum']) != len(
                spin_system['chem']['parts']
            ):
                raise ValueError("bas['zero_quantum'] must be a list with one element per chemical substance.")
            for subst_entries in bas['zero_quantum']:
                if not isinstance(subst_entries, list):
                    raise ValueError("elements of bas['zero_quantum'] must be lists.")
                for entry in subst_entries:
                    if isinstance(entry, str):
                        # Isotope name entries must name a spin that is present
                        if entry not in spin_system['comp']['isotopes']:
                            raise ValueError("bas['zero_quantum'] refers to spins that are not present in the system.")
                    else:
                        # Everything else must be a real integer spin index within bounds
                        # DIV: 01bee0479bdbe00bbb2e74
                        entry_arr = np.atleast_1d(np.asarray(entry))
                        if not np.issubdtype(entry_arr.dtype, np.number) or np.iscomplexobj(entry_arr):
                            raise ValueError(
                                "bas['zero_quantum'] must contain isotope strings or vectors of spin numbers."
                            )
                        if (
                            np.any(np.mod(entry_arr, 1) != 0)
                            or np.any(entry_arr < 0)
                            or np.any(entry_arr > spin_system['comp']['nspins'] - 1)
                        ):
                            raise ValueError(
                                "numeric entries in bas['zero_quantum'] must be non-negative integers "
                                'within the system bounds.'
                            )

    # Catch retired field names
    if 'level' in bas:
        raise ValueError("bas['level'] has been renamed bas['inter_level'].")
    if 'space_level' in bas:
        raise ValueError("bas['space_level'] has been renamed bas['prox_level'].")
    if 'longitudinals' in bas:
        raise ValueError(
            "bas['longitudinals'] has been renamed bas['longitudinal'], with one list per chemical substance."
        )

    # Disallow inapplicable approximations
    if 'inter_level' in bas:
        if bas.get('approximation', '') not in ('IK-0', 'IK-1', 'IK-2', 'IK-DNP', 'IK-SBS'):
            raise ValueError("bas['inter_level'] is only applicable to IK-0,1,2,DNP,SBS basis sets.")
    if 'prox_level' in bas:
        if bas.get('approximation', '') not in ('IK-1', 'IK-2'):
            raise ValueError("bas['prox_level'] is only applicable to IK-1,2 basis sets.")
    if 'connectivity' in bas:
        if bas.get('approximation', '') not in ('IK-1', 'IK-2', 'IK-SBS'):
            raise ValueError("bas['connectivity'] is only applicable to IK-1,2,SBS basis sets.")

    # Enforce sphten-liouv with state filters
    if 'projections' in bas and bas['formalism'] != 'sphten-liouv':
        raise ValueError("bas['projections'] option is only available for sphten-liouv formalism.")
    if 'longitudinal' in bas and bas['formalism'] != 'sphten-liouv':
        raise ValueError("bas['longitudinal'] option is only available for sphten-liouv formalism.")
    if 'zero_quantum' in bas and bas['formalism'] != 'sphten-liouv':
        raise ValueError("bas['zero_quantum'] option is only available for sphten-liouv formalism.")

    # Enforce sphten-liouv when any kind of chemistry is present
    chem = spin_system.get('chem', {})
    n_parts = len(chem.get('parts', []))
    flux_rate = chem.get('flux_rate', None)
    if n_parts > 1 or (flux_rate is not None):
        if bas['formalism'] != 'sphten-liouv':
            raise ValueError('chemical reaction modelling is only available for sphten-liouv formalism.')

    # Refuse chemical substance parts that leave a spin out
    # DIV: 872905aa3c8cd19a5fce5f
    if sum(np.size(part) for part in spin_system['chem']['parts']) != spin_system['comp']['nspins']:
        raise ValueError('chemical substance parts must include every spin exactly once.')
