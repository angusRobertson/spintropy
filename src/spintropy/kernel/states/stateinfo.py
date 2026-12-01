"""
Prints the state vector norm and the list of the most
populated basis states in the order of decreasing population.

Syntax:

    stateinfo(spin_system, rho, npops)

Parameters:

    rho     - state vector

    npops   - number of largest populations to print

Outputs:

    This function prints a summary of the state composition to the
    console in the following format:

         (L1,M1) (L2,M2) ... (Ln,Mn)     coefficient     number

    This corresponds to the direct product of single-spin irreducible
    spherical tensors with the specified indices, its coefficient in
    the linear combination, and the number of the corresponding state
    in the basis set.

Note: this function requires a spherical tensor basis set.

Translated from stateinfo.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    kpervushin@ntu.edu.sg

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=stateinfo.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import report, lin2lm, num2str


def stateinfo(spin_system: dict, rho: np.ndarray | sps.spmatrix, npops: int) -> None:
    """Prints the most populated basis states in the state vector."""

    # Check consistency
    _grumble(spin_system, rho, npops)

    # Convert sparse to dense for norm calculation
    if sps.issparse(rho):
        rho_dense = np.asarray(rho.toarray()).flatten()
    else:
        rho_dense = np.asarray(rho).flatten()

    # Report the state vector norm
    report(spin_system, 'state vector 2-norm: ' + num2str(np.linalg.norm(rho_dense, 2)))

    # Locate npops most populated states and sort by amplitude
    sorting_index = np.argsort(np.abs(rho_dense))[::-1]
    largest_elemts = rho_dense[sorting_index[:npops]]
    largest_states = spin_system['bas']['basis'][sorting_index[:npops], :]

    # Print the states and their populations
    report(spin_system, num2str(npops) + ' most populated basis states (state, coeff, number)')
    for n in range(npops):
        # Build the state description string
        state_string_parts = []
        for k in range(spin_system['comp']['nspins']):
            # Convert linear index to (L, M) quantum numbers
            ang_mom, proj = lin2lm(int(largest_states[n, k]))
            if ang_mom == 0:
                state_string_parts.append('  ....  ')
            else:
                state_string_parts.append(' (%d,%+d) ' % (ang_mom, proj))

        # Assemble and print the line
        state_string = ''.join(state_string_parts)
        coeff_string = _coefficient_string(largest_elemts[n])

        # Report the line, with the state number counted from one
        report(spin_system, state_string + '    ' + coeff_string + '    ' + num2str(sorting_index[n] + 1))


def _coefficient_string(coefficient: complex | float) -> str:
    """Format a coefficient as num2str(x,'%+5.3e') does.

    A complex value prints its real and imaginary parts in that format with a
    trailing 'i'; a complex value whose imaginary part is zero prints as real.
    """

    # The real part gains 0.0, which clears a negative zero as num2str's 0+x does
    real_string = '%+5.3e' % (np.real(coefficient) + 0.0)

    # A real value, or a complex one with no imaginary part, prints as a real number
    if np.imag(coefficient) == 0:
        return real_string

    # A complex value appends its imaginary part
    return real_string + '%+5.3e' % np.imag(coefficient) + 'i'


def _grumble(spin_system: dict, rho: np.ndarray | sps.spmatrix, npops: int) -> None:
    """Input validation for stateinfo."""
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('state analysis is only available for sphten-liouv formalism.')
    if sps.issparse(rho):
        if rho.shape[1] != 1:
            raise ValueError('rho parameter must be a column vector.')
    else:
        rho_arr = np.asarray(rho)
        if rho_arr.ndim > 1 and rho_arr.shape[1] != 1:
            raise ValueError('rho parameter must be a column vector.')
    if not isinstance(npops, (int, np.integer)) or npops < 1:
        raise ValueError('pops parameter must be a positive real integer.')
    if sps.issparse(rho):
        state_dim = rho.shape[0]
    else:
        state_dim = np.asarray(rho).shape[0]
    if npops > state_dim:
        raise ValueError('number of populations exceeds state space dimension.')


# "One man with a dream will beat a hundred men with a grudge."
#
# A Russian saying
