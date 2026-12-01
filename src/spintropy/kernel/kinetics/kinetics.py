"""
Chemical kinetics superoperator.

Syntax:

    K = kinetics(spin_system)

Parameters:

    spin_system - Spinach spin system description dictionary produced
                  as described in the spin system and basis specification
                  sections of the online manual. All adjustable parameters
                  are described in the chemical kinetics parameters section.

Outputs:

    K - kinetics superoperator. If a Liouvillian is assembled
        manually, this dissipative superoperator must enter as
        1j*K, for example L = H + 1j*R + 1j*K

Note: a large variety of chemical reaction models is supported,
      see the chemical kinetics parameters section of the online
      manual.

Note: Spinach context functions include relaxation and kinetics
      superoperators into the total Liouvillian automatically.

Translated from kinetics.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de
    hannah.hogben@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kinetics.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import report, mprealloc, unit_oper, operator


def kinetics(spin_system: dict) -> sps.spmatrix:
    """Build the chemical kinetics superoperator.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary. Must contain
        spin_system['chem']['rates'] and related fields.

    Returns
    -------
    scipy.sparse.csc_matrix
        Kinetics superoperator.
    """

    # Preallocate the answer
    K = mprealloc(spin_system, 0)

    # Find chemical reactions (sparse matrix: sources, destins, rates)
    rates_mat = spin_system['chem']['rates']
    if rates_mat is None:
        rates_vals = np.array([])
    elif sps.issparse(rates_mat):
        # A stored zero is not a reaction: find() returns only what is nonzero
        rates_coo = rates_mat.tocoo()
        nonzero_rates = rates_coo.data != 0
        sources = rates_coo.row[nonzero_rates]
        destins = rates_coo.col[nonzero_rates]
        rates_vals = rates_coo.data[nonzero_rates]
    else:
        rates_coo = sps.coo_matrix(np.asarray(rates_mat, dtype=float))
        sources = rates_coo.row
        destins = rates_coo.col
        rates_vals = rates_coo.data

    # Loop over chemical reactions
    for n_idx in range(len(rates_vals)):
        # Catch incorrect calls
        if spin_system['bas']['formalism'] != 'sphten-liouv':
            raise ValueError('chemical reaction treatment is only available for sphten-liouv formalism.')

        # Get the spins involved
        source_spins = spin_system['chem']['parts'][sources[n_idx]]
        destin_spins = spin_system['chem']['parts'][destins[n_idx]]

        # Get the states involved
        basis = spin_system['bas']['basis']
        source_states = np.asarray(basis[:, source_spins].sum(axis=1)).ravel().astype(bool)
        destin_states = np.asarray(basis[:, destin_spins].sum(axis=1)).ravel().astype(bool)

        # Make sure basis tables match
        source_basis = basis[np.ix_(source_states, source_spins)]
        destin_basis = basis[np.ix_(destin_states, destin_spins)]
        if sps.issparse(source_basis):
            source_basis = source_basis.toarray()
        if sps.issparse(destin_basis):
            destin_basis = destin_basis.toarray()
        if not np.array_equal(source_basis, destin_basis):
            raise ValueError(
                'spin systems on either side of the reaction arrow have different topologies or basis sets.'
            )

        # Move to integer indexing
        source_idx = np.where(source_states)[0]
        destin_idx = np.where(destin_states)[0]

        # Update the kinetics superoperator
        K = K + rates_vals[n_idx] * sps.csc_matrix(
            (np.ones(len(source_idx)), (source_idx, destin_idx)), shape=(K.shape[0], K.shape[1])
        )

    # Find magnetization fluxes
    flux_rate_mat = spin_system['chem']['flux_rate']
    if flux_rate_mat is None:
        flux_rate_vals = np.array([])
    elif sps.issparse(flux_rate_mat):
        # A stored zero is not a flux: find() returns only what is nonzero
        flux_coo = flux_rate_mat.tocoo()
        nonzero_fluxes = flux_coo.data != 0
        source_spins_arr = flux_coo.row[nonzero_fluxes]
        destin_spins_arr = flux_coo.col[nonzero_fluxes]
        flux_rate_vals = flux_coo.data[nonzero_fluxes]
    else:
        flux_coo = sps.coo_matrix(np.asarray(flux_rate_mat, dtype=float))
        source_spins_arr = flux_coo.row
        destin_spins_arr = flux_coo.col
        flux_rate_vals = flux_coo.data

    # Process magnetization fluxes
    if len(flux_rate_vals) > 0:
        # Catch incorrect calls
        if spin_system['bas']['formalism'] != 'sphten-liouv':
            raise ValueError('magnetization flux treatment is only available for sphten-liouv formalism.')

        basis = spin_system['bas']['basis']
        if sps.issparse(basis):
            basis_dense = basis.toarray()
        else:
            basis_dense = np.array(basis)

        # Index single- and multi-spin orders
        spin_order = np.sum(basis_dense.astype(bool), axis=1)
        sso_state_mask = spin_order == 1
        mso_state_mask = spin_order > 1

        # Decide how to proceed
        flux_type = spin_system['chem']['flux_type']
        if flux_type == 'intramolecular':
            report(spin_system, 'intramolecular magnetization flux, correlations will be kept.')
        elif flux_type == 'intermolecular':
            report(spin_system, 'intermolecular magnetization flux, correlations will be damped.')
        else:
            raise ValueError('unrecognized magnetization flux type.')

        # Loop over the fluxes
        for n_idx in range(len(flux_rate_vals)):
            src_spin = source_spins_arr[n_idx]
            dst_spin = destin_spins_arr[n_idx]

            # Find single-spin sources and destinations
            sso_source = sso_state_mask & (basis_dense[:, src_spin] != 0)
            sso_destin = sso_state_mask & (basis_dense[:, dst_spin] != 0)

            # Identify stationary states
            sso_static = sso_source & sso_destin
            sso_source = np.logical_xor(sso_source, sso_static)
            sso_destin = np.logical_xor(sso_destin, sso_static)

            # Make sure subspaces match
            if not np.array_equal(basis_dense[sso_source][:, src_spin], basis_dense[sso_destin][:, dst_spin]):
                raise ValueError(
                    'spin systems on either side of the reaction arrow have different topology or basis sets.'
                )

            # Move to integer indexing
            sso_source_idx = np.where(sso_source)[0]
            sso_destin_idx = np.where(sso_destin)[0]
            n_sso = len(sso_source_idx)

            # Update the kinetics superoperator
            K = K + flux_rate_vals[n_idx] * sps.csc_matrix(
                (np.ones(n_sso), (sso_destin_idx, sso_source_idx)), shape=K.shape
            )
            K = K - flux_rate_vals[n_idx] * sps.csc_matrix(
                (np.ones(n_sso), (sso_source_idx, sso_source_idx)), shape=K.shape
            )

            # Decide the fate of multi-spin orders
            if flux_type == 'intramolecular':
                # Find multi-spin sources and destinations
                mso_source = mso_state_mask & (basis_dense[:, src_spin] != 0)
                mso_destin = mso_state_mask & (basis_dense[:, dst_spin] != 0)

                # Identify stationary states
                mso_static = mso_source & mso_destin
                mso_source = np.logical_xor(mso_source, mso_static)
                mso_destin = np.logical_xor(mso_destin, mso_static)

                # Make sure subspaces match
                if not np.array_equal(basis_dense[mso_source][:, src_spin], basis_dense[mso_destin][:, dst_spin]):
                    raise ValueError(
                        'spin systems on either side of the reaction arrow have different topology or basis sets.'
                    )

                # Move to integer indexing
                mso_source_idx = np.where(mso_source)[0]
                mso_destin_idx = np.where(mso_destin)[0]
                n_mso = len(mso_source_idx)

                # Update the kinetics superoperator
                K = K + flux_rate_vals[n_idx] * sps.csc_matrix(
                    (np.ones(n_mso), (mso_destin_idx, mso_source_idx)), shape=K.shape
                )
                K = K - flux_rate_vals[n_idx] * sps.csc_matrix(
                    (np.ones(n_mso), (mso_source_idx, mso_source_idx)), shape=K.shape
                )

            elif flux_type == 'intermolecular':
                # Find multi-spin sources
                mso_source = mso_state_mask & (basis_dense[:, src_spin] != 0)

                # Generate indices
                mso_source_idx = np.where(mso_source)[0]
                n_mso = len(mso_source_idx)

                # Update the kinetics superoperator
                K = K - flux_rate_vals[n_idx] * sps.csc_matrix(
                    (np.ones(n_mso), (mso_source_idx, mso_source_idx)), shape=K.shape
                )

            else:
                # Complain and bomb out
                raise ValueError('unrecognized type of magnetization flux.')

    # Process radical pair recombination
    rp_theory = spin_system['chem'].get('rp_theory', None)
    if rp_theory and rp_theory != 'off':
        # Catch incorrect calls
        if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
            raise ValueError('magnetization flux treatment is only available for sphten-liouv formalism.')

        # Report to the user
        report(spin_system, 'generating kinetics superoperator using the ' + rp_theory + ' model...')

        # Get the singlet and triplet projector product superoperators
        unit = unit_oper(spin_system)
        rp_elec = spin_system['chem']['rp_electrons']

        LzSz_l = operator(spin_system, ['Lz', 'Lz'], [rp_elec[0], rp_elec[1]], 'left')
        LzSz_r = operator(spin_system, ['Lz', 'Lz'], [rp_elec[0], rp_elec[1]], 'right')
        LpSm_l = operator(spin_system, ['L+', 'L-'], [rp_elec[0], rp_elec[1]], 'left')
        LpSm_r = operator(spin_system, ['L+', 'L-'], [rp_elec[0], rp_elec[1]], 'right')
        LmSp_l = operator(spin_system, ['L-', 'L+'], [rp_elec[0], rp_elec[1]], 'left')
        LmSp_r = operator(spin_system, ['L-', 'L+'], [rp_elec[0], rp_elec[1]], 'right')

        singlet_l = unit / 4 - (LzSz_l + 0.5 * (LpSm_l + LmSp_l))
        triplet_l = unit - singlet_l
        singlet_r = unit / 4 - (LzSz_r + 0.5 * (LpSm_r + LmSp_r))
        triplet_r = unit - singlet_r

        # Assemble the recombination kinetics superoperator
        rp_rates = spin_system['chem']['rp_rates']

        if rp_theory == 'exponential':
            K = K - sum(rp_rates) * sps.eye(K.shape[0], format='csc')

        elif rp_theory == 'haberkorn':
            K = K - 0.5 * (rp_rates[0] * (singlet_l + singlet_r) + rp_rates[1] * (triplet_l + triplet_r))

        elif rp_theory == 'jones-hore':
            K = K - sum(rp_rates) * unit + rp_rates[0] * triplet_l @ triplet_r + rp_rates[1] * singlet_l @ singlet_r

        else:
            raise ValueError('unknown radical pair kinetics model.')

    # Warn if no kinetics
    if K.nnz == 0:
        report(spin_system, 'no significant kinetics specified.')
        report(spin_system, 'kinetics superoperator set to zero.')

    return K


# The egoist is the absolute sense is not the man who sacrifices others. He
# is the man who stands above the need of using others in any manner. He do-
# es not function through them. He is not concerned with them in any primary
# matter. Not in his aim, not in his motive, not in his thinking, not in his
# desires, not in the source of his energy. He does not exist for any other
# man - and he asks no other man to exist for him. This is the only form of
# brotherhood and mutual respect possible between men.
#
# Ayn Rand, "The Fountainhead"
