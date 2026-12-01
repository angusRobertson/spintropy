"""
Pauli spin operators (sparse, see below for normalisation
conventions) for a spin of a user-specified energy level
multiplicity. Syntax:

    S = pauli(mult)

Parameters:

    mult - an integer specifying the
           multiplicity of the spin

Outputs:

    S['u'] - unit operator

    S['p'] - raising operator

    S['m'] - lowering operator

    S['x'] - Sx observable operator

    S['y'] - Sy observable operator

    S['z'] - Sz observable operator

Note: the matrices are normalised to obey the following
      commutation relations for all multiplicities:

                     [S['x'],S['y']] = 1j*S['z']
                     [S['y'],S['z']] = 1j*S['x']
                     [S['z'],S['x']] = 1j*S['y']

Note: raising and lowering operators are defined as:

                     S['p'] = S['x'] + 1j*S['y']
                     S['m'] = S['x'] - 1j*S['y']

Note: arrays are declared complex at creation to avoid
      expensive reallocation operations later on.

Translated from pauli.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=pauli.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def pauli(mult: int) -> dict:
    """
    Pauli spin operators for a spin of the given multiplicity.

    Returns a dict with keys 'u', 'p', 'm', 'x', 'y', 'z'
    containing sparse complex matrices.

    Parameters
    ----------
    mult : int
        Multiplicity of the spin (positive integer).

    Returns
    -------
    s : dict
        Dictionary with sparse complex matrices for unit ('u'),
        raising ('p'), lowering ('m'), x, y, z operators.
    """

    # Ensure internal consistency
    _grumble(mult)
    mult = int(mult)

    # Preallocate the output dict
    s = {}

    # Get Pauli matrices
    if mult == 2:
        # Spin-half matrices are hard-coded for speed
        s['u'] = sps.csc_matrix(np.array([[1, 0], [0, 1]], dtype=complex))
        s['p'] = sps.csc_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
        s['m'] = sps.csc_matrix(np.array([[0, 0], [1, 0]], dtype=complex))
        s['z'] = sps.csc_matrix(np.array([[0.5, 0], [0, -0.5]], dtype=complex))

    elif mult == 3:
        # Spin-one matrices are hard-coded for speed
        s['u'] = sps.csc_matrix(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=complex))
        s['p'] = sps.csc_matrix(np.array([[0, np.sqrt(2), 0], [0, 0, np.sqrt(2)], [0, 0, 0]], dtype=complex))
        s['m'] = sps.csc_matrix(np.array([[0, 0, 0], [np.sqrt(2), 0, 0], [0, np.sqrt(2), 0]], dtype=complex))
        s['z'] = sps.csc_matrix(np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]], dtype=complex))

    else:
        # Everything else gets generated
        spin_val = (mult - 1) / 2
        prjs = np.arange(mult - 1, -1, -1) - spin_val

        # Raising operator: superdiagonal (+1), the formula evaluated at prjs[1:]
        raising_diag = np.sqrt(spin_val * (spin_val + 1) - prjs[1:] * (prjs[1:] + 1))
        s['p'] = sps.diags(raising_diag, 1, shape=(mult, mult), dtype=complex, format='csc')

        # Lowering operator: subdiagonal (-1), the formula evaluated at prjs[:-1]
        lowering_diag = np.sqrt(spin_val * (spin_val + 1) - prjs[:-1] * (prjs[:-1] - 1))
        s['m'] = sps.diags(lowering_diag, -1, shape=(mult, mult), dtype=complex, format='csc')

        # Sz operator: main diagonal (0)
        s['z'] = sps.diags(prjs, 0, shape=(mult, mult), dtype=complex, format='csc')

        # Unit operator
        s['u'] = sps.eye(mult, dtype=complex, format='csc')

    # X and Y operators are combinations
    s['x'] = (s['p'] + s['m']) / 2
    s['y'] = (s['p'] - s['m']) / (2j)

    return s


def _grumble(mult: int | float) -> None:
    """Consistency enforcement for pauli function inputs."""
    if not isinstance(mult, (int, float, np.integer, np.floating)):
        raise ValueError('mult must be a positive real integer.')
    if np.iscomplex(mult):
        raise ValueError('mult must be a positive real integer.')
    if not np.isscalar(mult):
        raise ValueError('mult must be a positive real integer.')
    if mult != int(mult) or mult < 1:
        raise ValueError('mult must be a positive real integer.')
