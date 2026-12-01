"""
Spherical tensor to Zeeman basis conversion.

Returns a matrix that converts state vectors written in the
spherical tensor basis set used by Spinach into state vectors
written in the Zeeman basis set in Liouville space. Syntax:

    P = sphten2zeeman(spin_system)

Parameters:

    spin_system - main Spinach data structure using
                  sphten-liouv formalism and inclu-
                  ding basis set information

Outputs:

    P - projector matrix that is to be used in the fol-
        lowing way:

                   rho_zeeman = P @ rho_sphten

Note: the projector need not be square and may be huge.

Translated from sphten2zeeman.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    enu.jamila@proton.me

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sphten2zeeman.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import irr_sph_ten


def sphten2zeeman(spin_system: dict) -> sps.spmatrix:
    """Returns the spherical tensor to Zeeman basis projector matrix.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object. Must contain
        spin_system['comp']['mults'] and
        spin_system['bas']['basis'] with formalism 'sphten-liouv'.

    Returns
    -------
    P : scipy.sparse.csc_matrix
        Projector matrix from sphten-liouv to zeeman-liouv basis.
    """

    # Check consistency
    _grumble(spin_system)

    # Get dimensions
    mults = np.asarray(spin_system['comp']['mults'])
    basis = spin_system['bas']['basis']
    nrows_basis = basis.shape[0]
    ncols_basis = basis.shape[1]

    # Preallocate the answer
    nrows_P = int(np.prod(mults**2))
    P = sps.lil_matrix((nrows_P, nrows_basis), dtype=complex)

    # Destination basis is not normalised
    destin_norm = np.sqrt(np.prod(mults, dtype=float))

    # Loop over the basis set
    for n in range(nrows_basis):
        # Get the state going
        rho = sps.csc_matrix(np.array([[1.0 + 0j]]))

        # Loop over the elements
        for k in range(ncols_basis):
            # Get the spherical tensors for the current spin
            ists = irr_sph_ten(int(mults[k]))

            # Multiply into the state
            rho = sps.kron(rho, ists[int(basis[n, k])], format='csc')

        # Vectorise the state in column-major order
        rho_vec = rho.toarray().flatten(order='F')

        # Source basis is not normalised
        source_norm = np.linalg.norm(rho_vec, 2)

        # Write a column into the projector
        col = destin_norm * rho_vec / source_norm
        P[:, n] = col.reshape(-1, 1)

    # Convert to CSC for efficiency
    P = P.tocsc()

    return P


def _grumble(spin_system: dict) -> None:
    """Consistency enforcement for sphten2zeeman."""
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available for sphten-liouv formalism.')
