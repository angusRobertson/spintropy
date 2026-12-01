"""
Returns the "carrier" Hamiltonian - the part of the Zeeman
interaction Hamiltonian that corresponds to all particles having the
Zeeman frequency prescribed by their isotropic free-particle magneto-
gyric ratio and Z axis magnet field specified by the user. This
Hamiltonian is used in rotating frame transforms and average
Hamiltonian theories.

Syntax:

    H = carrier(spin_system, spins, operator_type)

Parameters:

    spins          - a string specifying the isotope, e.g. '1H';
                     to select all spins, use 'all'.

    operator_type  - in Liouville space, can be set to:

                       'left'  - produces left side product superoperator
                       'right' - produces right side product superoperator
                       'comm'  - produces commutation superoperator (default)
                       'acomm' - produces anticommutation superoperator

                     in Hilbert space this parameter is ignored.

Outputs:

    H - a Hamiltonian (Hilbert space) or its superoperator
        of the specified type (Liouville space).

Translated from carrier.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=carrier.m

"""

from __future__ import annotations

import scipy.sparse as sps

from spintropy import operator, clean_up, mprealloc


def carrier(spin_system: dict, spins: str, operator_type: str = 'comm') -> sps.spmatrix:
    """Returns the carrier Hamiltonian for the specified spins."""

    # Check consistency
    _grumble(spin_system, spins, operator_type)

    # Preallocate the answer
    H = mprealloc(spin_system, 1)

    # Find the spins
    if spins == 'all':
        spin_index = list(range(spin_system['comp']['nspins']))
    else:
        spin_index = [n for n in range(spin_system['comp']['nspins']) if spin_system['comp']['isotopes'][n] == spins]

    # Compute the answer
    for n in range(len(spin_index)):
        if abs(spin_system['inter']['basefrqs'][spin_index[n]]) > 0:
            H = H + spin_system['inter']['basefrqs'][spin_index[n]] * operator(
                spin_system, ['Lz'], [spin_index[n]], operator_type
            )

    # Clean up the answer
    H = clean_up(spin_system, (H + H.conj().T) / 2, spin_system['tols']['liouv_zero'])

    return H


def _grumble(spin_system: dict, spins: str, operator_type: str) -> None:
    """Input validation for carrier."""

    if not isinstance(spins, str):
        raise ValueError('spins argument must be a character array')

    if (spins != 'all') and (spins not in spin_system['comp']['isotopes']):
        raise ValueError('no such spins in the system.')

    if not isinstance(operator_type, str):
        raise ValueError('operator_type argument must be a character array')

    if operator_type not in ('left', 'right', 'comm', 'acomm'):
        raise ValueError("operator_type must be 'left', 'right', 'comm', or 'acomm'.")


# Atelophobia - (n.) fear of imperfection
