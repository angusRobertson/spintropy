"""
Returns the unit state vector or matrix in the current
formalism and basis.

Syntax:

    rho = unit_state(spin_system)

Parameters:

    spin_system  - Spinach data object containing basis
                   information (call basis() first)

Outputs:

    rho          - vector or matrix representation of
                   the unit state

Translated from unit_state.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=unit_state.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def unit_state(spin_system: dict) -> np.ndarray | sps.spmatrix:
    """Returns the unit state vector or matrix in the current formalism
    and basis."""

    # Check consistency
    _grumble(spin_system)

    # Decide how to proceed
    if spin_system['bas']['formalism'] == 'sphten-liouv':
        # Unit population of T(0,0) state
        rho = sps.csc_matrix(([1.0], ([0], [0])), shape=(spin_system['bas']['basis'].shape[0], 1))

    elif spin_system['bas']['formalism'] == 'zeeman-liouv':
        # Normalized stretched unit matrix
        dim = int(np.prod(spin_system['comp']['mults']))
        rho = sps.eye(dim, format='csc')
        rho = rho.reshape((dim**2, 1), order='F').tocsc()
        rho = rho / np.linalg.norm(rho.data, 2)

    elif spin_system['bas']['formalism'] == 'zeeman-hilb':
        # Sparse unit matrix
        dim = int(np.prod(spin_system['comp']['mults']))
        rho = sps.eye(dim, format='csc')

    else:
        # Complain and bomb out
        raise ValueError('unknown formalism specification.')

    return rho


def _grumble(spin_system: dict) -> None:
    """Input validation for unit_state."""
    if ('bas' not in spin_system) or ('formalism' not in spin_system['bas']):
        raise ValueError('the spin_system object does not contain the required information.')


# There used to be a simple story about Russian literature, that we
# thought the good writers were the ones who opposed the regime. Once
# we don't have that story about Russia as a competitor, or an enemy,
# it was much less clear to us what we should be interested in.
#
# Edwin Frank, the editor of NYRB Classics
