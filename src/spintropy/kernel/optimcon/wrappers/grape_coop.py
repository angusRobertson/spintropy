"""
Pairs of cooperative pulses that may be used as components of a phase
cycle. The pulses are designed to produce as much of the destination
state as they can, and to have impurities of opposite sign. Adding the
outcomes of the two experiments then destroys the impurities.

Syntax:

    traj_data, fidelity, gradient, _ = grape_coop(
        phi_profile, spin_system, n_outputs=GrapeOutputs.FIDELITY)

Parameters:

    phi_profile  - phase profiles of the two pulses,
                   stacked in two row blocks.

Outputs:

    traj_data    - trajectory information for both pulses.

    fidelity     - cooperative fidelity measure.

    gradient     - cooperative fidelity gradient. Always computed, so
                   never None, whatever level was asked for.

Note: only phase-modulated point-to-point transformations are supported.
      The control.freeze mask uses the same two row blocks as phi_profile;
      each pulse freezes its own phase coordinates. An empty mask freezes
      none.

Note: the fourth output slot exists only so that every GRAPE objective
      handle returns the same width. This function offers no Hessian
      and rejects a HESSIAN request outright, so that slot is always
      None.

Translated from grape_coop.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grape_coop.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy.kernel.optimcon.output_levels import GrapeOutputs


def grape_coop(
    phi_profile: np.ndarray,
    spin_system: dict,
    n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY,
) -> tuple[list, np.ndarray, np.ndarray, None]:
    """Cooperative pulse GRAPE cost function.

    Parameters
    ----------
    phi_profile : np.ndarray
        Phase profiles of the two pulses, stacked in two row blocks,
        shape (2 * n_channels, nsteps). A non-empty
        ``spin_system['control']['freeze']`` has the same shape and
        the same two row blocks.
    spin_system : dict
        Spinach data object with control parameters.
    n_outputs : GrapeOutputs
        FIDELITY or GRADIENT. HESSIAN is rejected: this function
        offers no Hessian.

    Returns
    -------
    traj_data : list
        List of [traj_data_a, traj_data_b].
    fidelity : np.ndarray
        Cooperative fidelity array.
    gradient : np.ndarray
        Cooperative fidelity gradient. Computed on every path, so
        never None.
    hessian : None
        Always None; kept so that every GRAPE handle is arity 4.
    """
    # Check consistency
    _grumble(spin_system, n_outputs)

    # Lazy imports
    from spintropy import ens_catalog, grape_phase, hdot

    # Save the original control settings, which the calls below change in place
    orig_rho_targ = spin_system['control']['rho_targ']
    orig_rho_init = spin_system['control']['rho_init']
    orig_ens_corrs = spin_system['control'].get('ens_corrs')
    orig_return_traj = spin_system['control'].get('return_traj')
    orig_catalog = spin_system['control'].get('catalog')
    orig_ens_sizes = spin_system['control'].get('ens_sizes')
    orig_fidelity = spin_system['control'].get('fidelity')
    orig_freeze = spin_system['control'].get('freeze')

    # Hilbert space keeps density matrices, Liouville space keeps vectors
    hilb = spin_system['bas']['formalism'] == 'zeeman-hilb'

    try:
        # Extract phase profiles
        n_channels = spin_system['control']['ncontrols'] // 2
        profile_a = phi_profile[:n_channels, :]
        profile_b = phi_profile[n_channels:, :]

        # Split the input-coordinate freeze mask between the two pulses
        freeze_a = spin_system['control']['freeze']
        freeze_b = freeze_a
        if np.size(freeze_a) > 0:
            freeze_a = freeze_a[:n_channels, :]
            freeze_b = freeze_b[n_channels:, :]

        # Get target and impurity projectors
        rho_targ = spin_system['control']['rho_targ'][0]
        if hilb:
            targ_norm = hdot(rho_targ, rho_targ)
        else:
            # Ensure dense 1D for the outer product
            if sps.issparse(rho_targ):
                rho_targ = np.asarray(rho_targ.toarray()).ravel()
            else:
                rho_targ = np.asarray(rho_targ).ravel()
            targ_norm = np.vdot(rho_targ, rho_targ)
            P_dirt = np.eye(rho_targ.size) - np.outer(rho_targ, rho_targ.conj()) / targ_norm

        # Make sure final states are available
        spin_system['control']['return_traj'] = True

        # Run both experiments
        spin_system['control']['freeze'] = freeze_a
        traj_data_a, fidelity_a, gradient_a, _ = grape_phase(profile_a, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        spin_system['control']['freeze'] = freeze_b
        traj_data_b, fidelity_b, gradient_b, _ = grape_phase(profile_b, spin_system, n_outputs=GrapeOutputs.GRADIENT)

        # Project out the impurities
        dirt_a = []
        for n in range(len(traj_data_a)):
            if hilb:
                rho_a = traj_data_a[n]['forward'][-1]
                dirt_a.append(rho_a - rho_targ * hdot(rho_targ, rho_a) / targ_norm)
            else:
                dirt_a.append(P_dirt @ traj_data_a[n]['forward'][:, -1])
        dirt_b = []
        for n in range(len(traj_data_b)):
            if hilb:
                rho_b = traj_data_b[n]['forward'][-1]
                dirt_b.append(rho_b - rho_targ * hdot(rho_targ, rho_b) / targ_norm)
            else:
                dirt_b.append(P_dirt @ traj_data_b[n]['forward'][:, -1])
        dirt_sum = [dirt_a[n] + dirt_b[n] for n in range(len(dirt_a))]

        # Set new targets as impurity sums
        spin_system['control']['rho_targ'] = dirt_sum

        # Replicate the initial state
        rho = spin_system['control']['rho_init'][0]
        spin_system['control']['rho_init'] = [rho for _ in range(len(spin_system['control']['rho_targ']))]

        # The squared impurity norm requires a real linear overlap
        spin_system['control']['fidelity'] = 'real'

        # Impurity cancellation gradients
        spin_system['control']['ens_corrs'] = ['rho_ens']
        spin_system['control']['catalog'], spin_system['control']['ens_sizes'] = ens_catalog(spin_system['control'])
        spin_system['control']['freeze'] = freeze_a
        _, _, gradient_c, _ = grape_phase(profile_a, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        spin_system['control']['freeze'] = freeze_b
        _, _, gradient_d, _ = grape_phase(profile_b, spin_system, n_outputs=GrapeOutputs.GRADIENT)

        # Average fidelity of the two pulses
        fidelity = (fidelity_a + fidelity_b) / 2

        # Penalty on the squared norm of the dirt
        if hilb:
            fidelity[0] = fidelity[0] - np.mean([np.real(hdot(d, d)) for d in dirt_sum])
        else:
            fidelity[0] = fidelity[0] - np.mean([np.linalg.norm(d, 2) ** 2 for d in dirt_sum])

        # Assemble the gradient, impurity term only enters the fidelity slice
        gradient = np.concatenate([gradient_a, gradient_b], axis=0) / 2
        gradient[:, :, 0] = gradient[:, :, 0] - 2 * np.concatenate([gradient_c[:, :, 0], gradient_d[:, :, 0]], axis=0)

        # Return both trajectories
        traj_data = [traj_data_a, traj_data_b]

    finally:
        # Restore original control settings
        spin_system['control']['rho_targ'] = orig_rho_targ
        spin_system['control']['rho_init'] = orig_rho_init
        if orig_ens_corrs is not None:
            spin_system['control']['ens_corrs'] = orig_ens_corrs
        elif 'ens_corrs' in spin_system['control']:
            del spin_system['control']['ens_corrs']
        if orig_return_traj is not None:
            spin_system['control']['return_traj'] = orig_return_traj
        elif 'return_traj' in spin_system['control']:
            del spin_system['control']['return_traj']
        if orig_catalog is not None:
            spin_system['control']['catalog'] = orig_catalog
        elif 'catalog' in spin_system['control']:
            del spin_system['control']['catalog']
        if orig_ens_sizes is not None:
            spin_system['control']['ens_sizes'] = orig_ens_sizes
        elif 'ens_sizes' in spin_system['control']:
            del spin_system['control']['ens_sizes']
        if orig_fidelity is not None:
            spin_system['control']['fidelity'] = orig_fidelity
        elif 'fidelity' in spin_system['control']:
            del spin_system['control']['fidelity']
        if orig_freeze is not None:
            spin_system['control']['freeze'] = orig_freeze
        elif 'freeze' in spin_system['control']:
            del spin_system['control']['freeze']

    # Hand the fixed-arity answer back to the client
    return traj_data, fidelity, gradient, None


def _grumble(spin_system: dict, n_outputs: GrapeOutputs) -> None:
    """Consistency enforcement."""
    if len(spin_system['control']['rho_targ']) != 1 or len(spin_system['control']['rho_init']) != 1:
        raise ValueError('this function only supports point-to-point transformations.')

    # The impurity projection divides by the squared target norm
    rho_targ = spin_system['control']['rho_targ'][0]
    rho_targ_entries = rho_targ.toarray().ravel() if sps.issparse(rho_targ) else np.asarray(rho_targ).ravel()
    # KEEP: 15eb7411a44140affd7d86
    if sla.norm(rho_targ_entries, 2, check_finite=False) == 0:
        raise ValueError('target state has zero norm.')
    if spin_system['control']['ncontrols'] % 2 != 0:
        raise ValueError('grape_coop is phase-modulated, number of controls must be even.')
    if spin_system['control']['fid_type'] == 'average' or len(spin_system['control']['traj_pen']) > 0:
        raise ValueError('trajectory cost terms are not available in grape_coop.')

    # The fourth output slot is structural, not a Hessian on offer
    # DIV: 39af82073bf012bcec577d
    if n_outputs >= GrapeOutputs.HESSIAN:
        raise ValueError('grape_coop does not provide a Hessian: n_outputs must be FIDELITY or GRADIENT.')
