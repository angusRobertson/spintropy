"""
Extended T1/T2 relaxation model returning the relaxation
superoperators separately for the longitudinal and the transverse
states.

Syntax:

    R1Op, R2Op = rlx_t1_t2(spin_system, euler_angles=None)

Parameters:

    euler_angles  - three Euler angles (ZYZ active convention
                    in radians) specifying system orientation
                    relative to the input orientation; requi-
                    red when R1 and/or R2 rates had been spe-
                    cified as 3x3 tensor or a function handle,
                    this argument has no effect for R1 and R2
                    rates specified as scalars.

Outputs:

    R1Op - relaxation superoperator containing
           all longitudinal relaxation terms

    R2Op - relaxation superoperator containing
           all transverse relaxation terms

Note: multi-spin orders relax at the sum of the rates of
      their constituent single-spin orders.

Translated from rlx_t1_t2.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rlx_t1_t2.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import lin2lm, euler2dcm


def rlx_t1_t2(spin_system: dict, euler_angles: np.ndarray | list | None = None) -> tuple[sps.spmatrix, sps.spmatrix]:
    """Extended T1/T2 relaxation model returning R1 and R2
    superoperators separately."""

    # Check consistency
    _grumble(spin_system)

    # Compute ranks and projections
    L, M = lin2lm(spin_system['bas']['basis'])

    # Preallocate relaxation rates
    nspins = len(spin_system['comp']['isotopes'])
    r1_rates = np.zeros(nspins, dtype=complex)
    r2_rates = np.zeros(nspins, dtype=complex)

    # Fill in R1 relaxation rates
    for n in range(nspins):
        # Get the specification
        current_r1_rate = spin_system['rlx']['r1_rates'][n]

        # Scalar relaxation rate
        if isinstance(current_r1_rate, (int, float, complex, np.number)) and np.isscalar(current_r1_rate):
            # Simply assign the rate
            r1_rates[n] = current_r1_rate

        # 3x3 tensor specification
        elif isinstance(current_r1_rate, np.ndarray) and current_r1_rate.shape == (3, 3):
            # Make sure the angles are specified
            if euler_angles is None:
                raise ValueError('Euler angles must be specified with anisotropic T1/T2 relaxation theory.')

            # Compute orientation ort (matches alphas=0 of two-angle grids)
            ort = np.array([0, 0, 1]) @ euler2dcm(euler_angles[0], euler_angles[1], euler_angles[2])

            # Get the rate at the current orientation
            r1_rates[n] = ort @ current_r1_rate @ ort.conj()

        # Function handle specification
        elif callable(current_r1_rate):
            # Make sure the angles are specified
            if euler_angles is None:
                raise ValueError('Euler angles must be specified with anisotropic T1/T2 relaxation theory.')

            # Call the function handle
            r1_rates[n] = current_r1_rate(euler_angles[0], euler_angles[1], euler_angles[2])

        else:
            # Complain and bomb out
            raise ValueError('unknown R1 rate specification.')

    # Fill in R2 relaxation rates
    for n in range(nspins):
        # Get the specification
        current_r2_rate = spin_system['rlx']['r2_rates'][n]

        # Scalar relaxation rate
        if isinstance(current_r2_rate, (int, float, complex, np.number)) and np.isscalar(current_r2_rate):
            # Simply assign the rate
            r2_rates[n] = current_r2_rate

        # 3x3 tensor specification
        elif isinstance(current_r2_rate, np.ndarray) and current_r2_rate.shape == (3, 3):
            # Make sure the angles are specified
            if euler_angles is None:
                raise ValueError('Euler angles must be specified with anisotropic T1/T2 relaxation theory.')

            # Compute orientation ort (matches alphas=0 of two-angle grids)
            ort = np.array([0, 0, 1]) @ euler2dcm(euler_angles[0], euler_angles[1], euler_angles[2])

            # Get the rate at the current orientation
            r2_rates[n] = ort @ current_r2_rate @ ort.conj()

        # Function handle specification
        elif callable(current_r2_rate):
            # Make sure the angles are specified
            if euler_angles is None:
                raise ValueError('Euler angles must be specified with anisotropic T1/T2 relaxation theory.')

            # Call the function handle
            r2_rates[n] = current_r2_rate(euler_angles[0], euler_angles[1], euler_angles[2])

        else:
            # Complain and bomb out
            raise ValueError('unknown R2 rate specification.')

    # Make sure the rates make sense
    if np.any(~np.isreal(r1_rates)) or np.any(~np.isreal(r2_rates)):
        raise ValueError('all R1 and R2 relaxation rates must be real numbers.')

    # The imaginary parts are now known to be zero
    r1_rates = r1_rates.real
    r2_rates = r2_rates.real

    # Preallocate superoperator diagonals
    matrix_dim = spin_system['bas']['basis'].shape[0]
    r1_diagonal = np.zeros(matrix_dim)
    r2_diagonal = np.zeros(matrix_dim)

    # Inspect every state and assign its relaxation rate
    for n in range(matrix_dim):
        # Spins in unit state do not contribute
        mask = L[n, :] != 0

        # Spins in longitudinal states contribute their R1
        r1_spins = (~M[n, :].astype(bool)) & mask
        r1_sum = np.sum(r1_rates[r1_spins])

        # Spins in transverse states contribute their R2
        r2_spins = (M[n, :].astype(bool)) & mask
        r2_sum = np.sum(r2_rates[r2_spins])

        # Total relaxation rate for the state
        r1_diagonal[n] = r1_sum
        r2_diagonal[n] = r2_sum

    # Build relaxation superoperators
    R1Op = -sps.diags(r1_diagonal, 0, shape=(matrix_dim, matrix_dim), format='csc')
    R2Op = -sps.diags(r2_diagonal, 0, shape=(matrix_dim, matrix_dim), format='csc')

    return R1Op, R2Op


def _grumble(spin_system: dict) -> None:
    """Input validation for rlx_t1_t2."""

    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available in sphten-liouv formalism.')


# The state that separates its scholars from its warriors will
# have its thinking done by cowards and its fighting by fools.
#
# Sir William Francis Bacon
