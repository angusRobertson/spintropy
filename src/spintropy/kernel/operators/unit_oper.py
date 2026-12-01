"""
Returns a unit operator in the current formalism and basis. The
operator has dimension equal to the basis size in sphten-liouv
formalism, the dimension equal to the product of all spin multi-
plicities in zeeman-hilb and zeeman-wavef formalisms, and the
dimension of square of the product of all spin multiplicities in
zeeman-liouv formalism. Syntax:

    a = unit_oper(spin_system)

Parameters:

    spin_system  - Spinach data object containing basis
                   information (call basis first)

Outputs:

    a            - a sparse unit matrix of appropriate
                   dimension

Translated from unit_oper.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=unit_oper.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def unit_oper(spin_system: dict) -> sps.spmatrix:
    """Returns a sparse identity operator of the appropriate dimension
    for the current formalism and basis.

    Parameters
    ----------
    spin_system : dict
        Spinach data object. Must contain spin_system['bas']['formalism']
        and the associated basis or multiplicity information.

    Returns
    -------
    scipy.sparse.csc_matrix
        A sparse identity matrix with dimension determined by the
        formalism.
    """

    # Check consistency
    _grumble(spin_system)

    # Decide how to proceed
    formalism = spin_system['bas']['formalism']

    if formalism == 'sphten-liouv':
        # Unit matrix with dimension equal to number of basis states
        dim = spin_system['bas']['basis'].shape[0]
        a = sps.eye(dim, format='csc')

    elif formalism == 'zeeman-liouv':
        # Unit matrix with dimension equal to product of mults squared
        mults = np.asarray(spin_system['comp']['mults'])
        dim = int(np.prod(mults**2))
        a = sps.eye(dim, format='csc')

    elif formalism in ('zeeman-hilb', 'zeeman-wavef'):
        # Unit matrix with dimension equal to product of mults
        mults = np.asarray(spin_system['comp']['mults'])
        dim = int(np.prod(mults))
        a = sps.eye(dim, format='csc')

    else:
        # Complain and bomb out
        raise ValueError('unknown formalism specification.')

    return a


def _grumble(spin_system: dict) -> None:
    """Consistency enforcement for unit_oper inputs.

    Parameters
    ----------
    spin_system : dict
        Must contain spin_system['bas']['formalism'].
    """

    # Check that the required fields exist
    if 'bas' not in spin_system or 'formalism' not in spin_system.get('bas', {}):
        raise ValueError('the spin_system object does not contain the required information.')
