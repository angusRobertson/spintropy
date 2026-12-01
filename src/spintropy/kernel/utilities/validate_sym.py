"""
Extended validation of user-declared permutation symmetry.

Confirms that the Zeeman, coupling, and giant-spin interactions stored
in the spin system object are strictly invariant under every operation
of each declared permutation group, so that the irreducible representa-
tion projectors built by symmetry correspond to a symmetry that the in-
teractions actually possess. The declared symmetry is a permutation of
spin labels, not a spatial rotation; interaction tensors related by a
rotation rather than being identical are not accepted. When no symmetry
is declared, the function returns without performing any checks. Syntax:

    validate_sym(spin_system, bas)

Parameters:

    spin_system  - Spinach spin system description object, with the
                   interaction arrays already processed by create

    bas          - basis specification structure; the fields used
                   here are bas['sym_group'] (list of group names)
                   and bas['sym_spins'] (list of spin index vec-
                   tors), as described in the basis specification
                   section of the online manual

Outputs:

    this function returns nothing; it raises a descriptive error when
    the interaction data does not obey a declared symmetry

Note: this is a service function of the Spinach kernel that should
      not be called directly; it is called by symmetry.

Note: spin indices in bas['sym_spins'] are zero-based; the error
      messages number the spins from one, as Spinach does, so each
      spin is printed as its index plus one.

Translated from validate_sym.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=validate_sym.m

"""

from __future__ import annotations

import numpy as np

from spintropy import get_coupling, num2str, perm_group, report


def validate_sym(spin_system: dict, bas: dict) -> None:
    """Extended validation of user-declared permutation symmetry.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object, with the interaction arrays
        already processed by create.
    bas : dict
        Basis specification structure. The keys used here are
        'sym_group' (list of group names) and 'sym_spins' (list of
        0-based spin index vectors).

    Returns
    -------
    None
        Nothing is returned; a ValueError is raised when the
        interaction data does not obey a declared symmetry.
    """

    # Check consistency
    _grumble(spin_system, bas)

    # Skip validation when symmetry is switched off
    if 'symmetry' in spin_system['sys']['disable']:
        return

    # Skip validation when no symmetry group is declared
    if ('sym_group' not in bas) or (len(bas['sym_group']) == 0):
        return

    # Interaction agreement tolerance, rad/s
    # TODO: 01f1982a6dcd0d3d572e99
    tol = 2 * np.pi * spin_system['tols']['inter_cutoff']

    # Number of spins in the system
    nspins = spin_system['comp']['nspins']

    # Zeeman and giant-spin interaction arrays
    zeeman = spin_system['inter']['zeeman']['matrix']
    giant = spin_system['inter']['giant']['coeff']

    # Loop over declared symmetry groups
    for m in range(len(bas['sym_group'])):
        # Spins in the current symmetry group
        # DIV: e4e8c0a3a748dd0e5bce0e
        spins = np.asarray(bas['sym_spins'][m], dtype=int).ravel()

        # All spins in a symmetry group must be the same isotope
        isotopes = [spin_system['comp']['isotopes'][s] for s in spins]
        if any(isotope != isotopes[0] for isotope in isotopes):
            raise ValueError(
                'spins declared symmetric under ' + bas['sym_group'][m] + ' are not all of the same isotope.'
            )

        # Permutation elements of the declared group
        group = perm_group(bas['sym_group'][m])

        # Loop over symmetry operations
        for n in range(group['order']):
            # Global spin permutation for this operation
            perm = np.arange(nspins, dtype=int)
            perm[spins] = spins[group['elements'][n, :]]

            # Loop over spins in the symmetry group
            for k in range(len(spins)):
                # Index of the spin and of its image under the permutation
                spin_a = int(spins[k])
                spin_b = int(perm[spins[k]])

                # Check Zeeman tensor invariance
                zeeman_diff = np.asarray(zeeman[spin_b]) - np.asarray(zeeman[spin_a])
                if np.linalg.norm(zeeman_diff, 2) > tol:
                    raise ValueError(
                        'spins '
                        + num2str(spin_a + 1)
                        + ' and '
                        + num2str(spin_b + 1)
                        + ' are declared symmetric under '
                        + bas['sym_group'][m]
                        + ', but their Zeeman interaction tensors are not identical.'
                    )

                # Check giant-spin coefficient invariance across all ranks
                # DIV: e5186e0e79764a5a42b2cf
                coeff_a = giant[spin_a] if giant[spin_a] is not None else []
                coeff_b = giant[spin_b] if giant[spin_b] is not None else []
                giant_mismatch = len(coeff_a) != len(coeff_b)
                for r in range(len(coeff_a)):
                    if (not giant_mismatch) and (
                        np.linalg.norm(np.asarray(coeff_b[r]) - np.asarray(coeff_a[r]), 2) > tol
                    ):
                        giant_mismatch = True
                if giant_mismatch:
                    raise ValueError(
                        'spins '
                        + num2str(spin_a + 1)
                        + ' and '
                        + num2str(spin_b + 1)
                        + ' are declared symmetric under '
                        + bas['sym_group'][m]
                        + ', but their giant-spin interactions are not identical.'
                    )

                # Check coupling tensor invariance against every spin
                for q in range(nspins):
                    coupling_diff = get_coupling(spin_system, spin_b, int(perm[q])) - get_coupling(
                        spin_system, spin_a, q
                    )
                    if np.linalg.norm(coupling_diff, 2) > tol:
                        raise ValueError(
                            'the interaction between spins '
                            + num2str(spin_a + 1)
                            + ' and '
                            + num2str(q + 1)
                            + ' is not preserved by the '
                            + bas['sym_group'][m]
                            + ' symmetry; it differs from the interaction between spins '
                            + num2str(spin_b + 1)
                            + ' and '
                            + num2str(int(perm[q]) + 1)
                            + '; the condition enforced is componentwise identity in the laboratory frame, '
                            + 'because symmetry.m permutes spin labels without rotating it.'
                        )

    # Confirm success to the user
    report(spin_system, 'declared permutation symmetry is consistent with the interaction data.')


def _grumble(spin_system: dict, bas: dict) -> None:
    """Consistency enforcement for validate_sym."""

    # Symmetry declarations are optional, and everything below is
    # conditional on a symmetry group having been requested
    if 'sym_group' in bas:
        # Check the type of the group name list
        if not isinstance(bas['sym_group'], list):
            raise ValueError("bas['sym_group'] must be a list of strings.")
        if not all(isinstance(g, str) for g in bas['sym_group']):
            raise ValueError("bas['sym_group'] must be a list of strings.")

        # Check that bas['sym_spins'] exists
        if 'sym_spins' not in bas:
            raise ValueError("bas['sym_spins'] must be specified alongside bas['sym_group'].")

        # Check the type of the spin index list
        if not isinstance(bas['sym_spins'], list):
            raise ValueError("bas['sym_spins'] must be a list of arrays.")
        for spins_group in bas['sym_spins']:
            if not hasattr(spins_group, '__len__'):
                raise ValueError("bas['sym_spins'] must be a list of arrays.")

        # Check the dimensions
        if len(bas['sym_spins']) != len(bas['sym_group']):
            raise ValueError("bas['sym_group'] and bas['sym_spins'] arrays must have the same number of elements.")

        # Check the spin indices
        # DIV: 5a5de16314bb6e177949bd
        nspins = spin_system['comp']['nspins']
        for n in range(len(bas['sym_spins'])):
            spins_n = np.asarray(bas['sym_spins'][n])
            if np.any(spins_n >= nspins) or np.any(spins_n < 0) or (spins_n.size < 2):
                raise ValueError("incorrect spin labels in bas['sym_spins'].")
