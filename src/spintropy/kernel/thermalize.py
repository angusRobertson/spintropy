"""
Modifies the relaxation superoperator to drive the system to the user-
specified target state (inhomogeneous master equation formalism) or to
the equilibrium state of the lab frame Hamiltonian at the temperature
provided by the user (DiBari-Levitt formalism). Syntax:

    R = thermalize(spin_system, R, HLSPS, T, rho_eq, method)

Parameters:

    R       - symmetric negative definite relaxation superoperator
              that drives the system towards the zero state vector;
              this may be obtained from relaxation() if
              inter['equilibrium'] is 'zero'

    HLSPS   - lab frame Hamiltonian left side product superoperator,
              available from hamiltonian() (also call orientation()
              if necessary); this is not required for IME formalism
              (pass None)

    T       - absolute temperature, not required for the IME
              formalism (pass None)

    rho_eq  - thermal equilibrium state, not required for the
              DiBari-Levitt formalism (pass None)

    method  - 'dibari' for DiBari-Levitt thermalisation,
              'IME' for the inhomogeneous master equation

Outputs:

    R       - thermalized relaxation superoperator

Note: to work correctly, IME requires the population of the unit state
      in the state vector to be exactly 1. Spinach has no way of check-
      ing or enforcing this requirement - take due care.

Note: DiBari-Levitt method is computationally expensive, but tends to
      work better than IME, particularly in exotic regimes.

Translated from thermalize.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    fije@inano.au.dk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=thermalize.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import unit_state, propagator


def thermalize(
    spin_system: dict,
    R: np.ndarray | sps.spmatrix,
    HLSPS: np.ndarray | sps.spmatrix | None,
    T: float | None,
    rho_eq: np.ndarray | sps.spmatrix | None,
    method: str,
) -> np.ndarray | sps.spmatrix:
    """Thermalizes the relaxation superoperator."""

    # Check consistency
    _grumble(spin_system, R, HLSPS, T, rho_eq, method)

    # Choose the method
    if method == 'IME':
        # This is formalism-dependent
        if spin_system['bas']['formalism'] == 'sphten-liouv':
            # Unit state has unit population of T(0,0) state
            U = sps.csc_matrix(([1.0], ([0], [0])), shape=(R.shape[1], 1))

        elif spin_system['bas']['formalism'] == 'zeeman-liouv':
            # Unit state is a stretched unit matrix
            dim = int(np.prod(spin_system['comp']['mults']))
            U = sps.eye(dim, format='csc')
            U = sps.csc_matrix(U.toarray().flatten(order='F').reshape(-1, 1))

        else:
            # Complain and bomb out
            raise ValueError('this function is only available in Liouville space.')

        # A 1-D state stands for the column vector the kron needs
        if rho_eq.ndim == 1:
            rho_eq = rho_eq.reshape(-1, 1)

        # Apply the IME correction, subtracting the Kronecker product of U^dagger and R rho_eq
        R = R - sps.kron(U.conj().T, R @ rho_eq, format='csc')

        # A dense array minus a sparse matrix is an np.matrix, and the result is a plain array
        if isinstance(R, np.matrix):
            R = np.asarray(R)

    elif method == 'dibari':
        # Get the temperature factor
        beta = spin_system['tols']['hbar'] / (spin_system['tols']['kbol'] * T)

        # Modify the relaxation superoperator
        R = R @ propagator(spin_system, HLSPS, 1j * beta)

    else:
        # Complain and bomb out
        raise ValueError('unknown thermalization method.')

    return R


def _grumble(
    spin_system: dict,
    R: np.ndarray | sps.spmatrix,
    HLSPS: np.ndarray | sps.spmatrix | None,
    T: float | None,
    rho_eq: np.ndarray | sps.spmatrix | None,
    method: str,
) -> None:
    """Input validation for thermalize."""

    if not (isinstance(R, np.ndarray) or sps.issparse(R)):
        raise ValueError('R must be a square matrix.')
    if R.shape[0] != R.shape[1]:
        raise ValueError('R must be a square matrix.')

    # Check that R is not already thermalized
    unit = unit_state(spin_system)
    if sps.issparse(unit):
        unit = unit.toarray()
    if sps.issparse(R):
        R_unit = R @ unit
    else:
        R_unit = R @ unit
    if np.linalg.norm(R_unit, 2) > 1e-10:
        raise ValueError('R appears to be thermalized already.')

    if not isinstance(method, str):
        raise ValueError('method must be a character string.')

    if method not in ('IME', 'dibari'):
        raise ValueError("method must be 'IME' or 'dibari'.")

    if method == 'IME':
        if rho_eq is None:
            raise ValueError('rho_eq cannot be empty for IME formalism.')
        if not (isinstance(rho_eq, np.ndarray) or sps.issparse(rho_eq)):
            raise ValueError('rho_eq must be a column vector.')
        if rho_eq.ndim == 1:
            pass
        elif rho_eq.ndim == 2 and rho_eq.shape[1] != 1:
            raise ValueError('rho_eq must be a column vector.')

    if method == 'dibari':
        if HLSPS is None:
            raise ValueError('HLSPS cannot be empty for DiBari-Levitt formalism.')
        if not (isinstance(HLSPS, np.ndarray) or sps.issparse(HLSPS)):
            raise ValueError('HLSPS must be a square matrix.')
        if HLSPS.shape[0] != HLSPS.shape[1]:
            raise ValueError('HLSPS must be a square matrix.')

        # Check that HLSPS is not a commutation superoperator
        if sps.issparse(HLSPS):
            HLSPS_unit = HLSPS @ unit
        else:
            HLSPS_unit = HLSPS @ unit
        if np.linalg.norm(HLSPS_unit, 2) < 1e-8:
            raise ValueError('HLSPS appears to be a commutation superoperator.')

        if T is None:
            raise ValueError('T cannot be empty for DiBari-Levitt formalism.')
        if not np.isscalar(T):
            raise ValueError('T must be a positive real scalar.')
        if not np.isreal(T) or T <= 0:
            raise ValueError('T must be a positive real scalar.')


# Tretyakov, the owner of the famous picture gallery in St Petersburg, had
# ordered the guards not to let Ilya Repin, a famous painter, into the
# gallery after Repin was repeatedly seen turning up with brushes and
# paints, and making small fixes to his works that the gallery had bought.
