"""
Preallocates an operator in the current basis. Syntax:

    A = mprealloc(spin_system, nnzpc)

Parameters:

    nnzpc  -  expected number of non-zeros per column. It is
              accepted for interface compatibility but does not
              affect allocation (scipy sparse matrices do not
              support preallocation of nonzero slots).

Outputs:

    A      -  all-zero sparse matrix (csc_matrix) of the appropriate
              dimension for the current formalism and basis

Translated from mprealloc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mprealloc.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def mprealloc(spin_system: dict, nnzpc: int) -> sps.csc_matrix:
    """Return a zero sparse matrix of the appropriate dimension for
    the current formalism and basis.

    scipy sparse matrices are constructed from COO/CSC data and have
    no room for non-zeros to preallocate, so this function returns a
    zero csc_matrix of the correct problem dimension and nnzpc is
    accepted for interface compatibility only.

    Parameters
    ----------
    spin_system : dict
        Primary Spinach data structure. Must contain
        spin_system['bas']['formalism'] and the associated
        basis or multiplicity information.

    nnzpc : int
        Expected number of non-zeros per column. Accepted for
        interface compatibility; not used in the Python version.

    Returns
    -------
    scipy.sparse.csc_matrix
        A zero sparse matrix of shape (problem_dim, problem_dim).
    """

    # Check consistency
    _grumble(spin_system, nnzpc)

    # Determine the problem dimension based on formalism
    formalism = spin_system['bas']['formalism']

    if formalism == 'sphten-liouv':
        # Liouville space: dimension equals number of basis states
        problem_dim = spin_system['bas']['basis'].shape[0]

    elif formalism in ('zeeman-wavef', 'zeeman-hilb'):
        # Hilbert space: dimension equals product of multiplicities
        problem_dim = int(np.prod(spin_system['comp']['mults']))

    elif formalism == 'zeeman-liouv':
        # Liouville space: dimension equals product of mults squared
        mults = np.asarray(spin_system['comp']['mults'])
        problem_dim = int(np.prod(mults**2))

    else:
        # Complain and bomb out
        raise ValueError('unknown formalism specification.')

    # Create a zero sparse matrix of the appropriate dimension
    A = sps.csc_matrix((problem_dim, problem_dim), dtype=complex)

    return A


def _grumble(spin_system: dict, nnzpc: int) -> None:
    """Consistency enforcement for mprealloc inputs.

    Parameters
    ----------
    spin_system : dict
        Must contain spin_system['bas']['formalism'].

    nnzpc : int
        Must be a non-negative real integer.
    """

    # Check nnzpc parameter
    if not isinstance(nnzpc, (int, np.integer)):
        raise ValueError('nnzpc parameter must be a positive real integer.')
    if not np.isreal(nnzpc) or nnzpc < 0 or nnzpc != int(nnzpc):
        raise ValueError('nnzpc parameter must be a positive real integer.')

    # Check that the spin_system contains the necessary data
    if 'bas' not in spin_system:
        raise ValueError('the spin_system object does not contain the necessary data.')
    if 'formalism' not in spin_system.get('bas', {}):
        raise ValueError('the spin_system object does not contain the necessary data.')


# In 2006, Oxford's Magdalen College, where Erwin Schrodinger was a Fellow
# between 1933 and 1936, received a sum of money from a benefactor towards
# "increasing the art content of the College". A number of works were pre-
# sented for competition, among them a beautiful stone obelisk, called "Mo-
# nument to Knowledge", with Schrodinger's equation inscribed on it. The
# obelisk was rejected - the inscriber had missed the bar off Planck's con-
# stant. As the College Governing Body put it, the equation, as written,
# "would have exploded the stone it was inscribed upon".
