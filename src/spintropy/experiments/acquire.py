"""
Simple forward time evolution with signal acquisition.

Syntax:

    fid = acquire(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']           - sweep width, Hz

    parameters['npoints']         - number of points in the FID

    parameters['rho0']            - initial state

    parameters['coil']            - detection state

    parameters['decouple']        - spins to decouple, e.g. ['15N', '13C']

    parameters['homodec_oper']    - operator to add to the Liouvillian at
                                    the detection stage

    parameters['homodec_pwr']     - power coefficient for the operator, Hz

    parameters['dead_time']       - the system will be evolved for this
                                    time (seconds) before the signal
                                    acquisition begins

    H     - Hamiltonian matrix, received from context function

    R     - relaxation superoperator, received from context function

    K     - kinetics superoperator, received from context function

Outputs:

    fid   - free induction decay as seen by the state specified
            in parameters['coil']

Translated from acquire.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=acquire.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps

from spintropy import decouple, step, evolution

if TYPE_CHECKING:
    from spintropy import Polyadic


def acquire(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix | Polyadic,
    R: np.ndarray | sps.spmatrix | Polyadic,
    K: np.ndarray | sps.spmatrix | Polyadic,
) -> np.ndarray:
    """Simple forward time evolution with signal acquisition.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.
    parameters : dict
        Experiment parameters dictionary (see module docstring).
    H : ndarray, sparse matrix or Polyadic
        Hamiltonian matrix, received from context function.
    R : ndarray, sparse matrix or Polyadic
        Relaxation superoperator, received from context function.
    K : ndarray, sparse matrix or Polyadic
        Kinetics superoperator, received from context function.

    Returns
    -------
    fid : ndarray
        Free induction decay as seen by the detection state.
    """
    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Localise the parameters dict before writing into it
    parameters = dict(parameters)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Apply the decoupling
    L, parameters['rho0'] = decouple(spin_system, L, parameters['rho0'], parameters['decouple'])

    # Apply the homodecoupling
    if 'homodec_oper' in parameters:
        # Project into FP space
        parameters['homodec_oper'] = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), parameters['homodec_oper'])

        # Add to the Liouvillian
        L = L + 2 * np.pi * parameters['homodec_pwr'] * parameters['homodec_oper']

    # Run the dead time
    if 'dead_time' in parameters:
        parameters['rho0'] = step(spin_system, L, parameters['rho0'], parameters['dead_time'])

    # Run the evolution and watch the coil state
    fid = evolution(
        spin_system,
        L,
        parameters['coil'],
        parameters['rho0'],
        1.0 / parameters['sweep'],
        parameters['npoints'] - 1,
        'observable',
    )

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix | Polyadic,
    R: np.ndarray | sps.spmatrix | Polyadic,
    K: np.ndarray | sps.spmatrix | Polyadic,
) -> None:
    """Input validation for acquire."""
    if not (_is_numeric_matrix(H) and _is_numeric_matrix(R) and _is_numeric_matrix(K)):
        raise ValueError('H, R and K arguments must be matrices.')
    if not np.all(np.shape(H) == np.shape(R)) or not np.all(np.shape(R) == np.shape(K)):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or np.size(parameters['sweep']) != 1
        or not np.isrealobj(parameters['sweep'])
        or np.asarray(parameters['sweep']) <= 0
    ):
        raise ValueError("parameters['sweep'] should be a positive real number.")
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not (np.size(parameters['npoints']) == 1)
        or not np.isrealobj(parameters['npoints'])
        or np.asarray(parameters['npoints']) < 1
        or np.mod(parameters['npoints'], 1) != 0
    ):
        raise ValueError("parameters['npoints'] should be a positive integer.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'decouple' not in parameters:
        raise ValueError(
            "list of decoupled spins (or an empty list) should be supplied in parameters['decouple'] variable."
        )
    if not isinstance(parameters['decouple'], list):
        raise ValueError("parameters['decouple'] must be a list of strings.")
    if len(parameters['decouple']) > 0:
        if np.any(np.logical_not([isinstance(x, str) for x in parameters['decouple']])):
            raise ValueError("elements of parameters['decouple'] list must be strings.")
        if np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['decouple']])):
            raise ValueError("parameters['decouple'] contains isotopes that are not present in the system.")
        if spin_system['bas']['formalism'] not in ('sphten-liouv',):
            raise ValueError('analytical decoupling is only available for sphten-liouv formalism.')
    if 'homodec_oper' in parameters:
        if not (isinstance(parameters['homodec_oper'], np.ndarray) or sps.issparse(parameters['homodec_oper'])) or not (
            np.ndim(parameters['homodec_oper']) <= 2
        ):
            raise ValueError("parameters['homodec_oper'] must be a numeric matrix.")
        if np.shape(parameters['homodec_oper'])[0] != np.shape(parameters['homodec_oper'])[1]:
            raise ValueError("parameters['homodec_oper'] must be a square matrix.")
        if 'homodec_pwr' not in parameters:
            raise ValueError("homodecoupling power must be specified in parameters['homodec_pwr'] field.")
        if (
            not np.issubdtype(np.asarray(parameters['homodec_pwr']).dtype, np.number)
            or not np.isrealobj(parameters['homodec_pwr'])
            or not (np.size(parameters['homodec_pwr']) == 1)
        ):
            raise ValueError("parameters['homodec_pwr'] must be a real scalar.")
    if 'homodec_pwr' in parameters:
        if 'homodec_oper' not in parameters:
            raise ValueError("homodecoupling operator must be specified in parameters['homodec_oper'] field.")
    if 'dead_time' in parameters:
        if (
            not np.issubdtype(np.asarray(parameters['dead_time']).dtype, np.number)
            or not np.isrealobj(parameters['dead_time'])
            or not (np.size(parameters['dead_time']) == 1)
            or np.asarray(parameters['dead_time']) < 0
        ):
            raise ValueError("parameters['dead_time'] must be a non-negative real scalar.")


def _is_numeric_matrix(a: object) -> bool:
    """True for a numeric matrix: a scalar, a sparse matrix or an array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: 33053e5a4c29a558b0f289
    if hasattr(a, 'isnumeric') and hasattr(a, 'ismatrix'):
        return bool(a.isnumeric()) and bool(a.ismatrix())

    # Sparse matrices are numeric and are always two-dimensional
    if sps.issparse(a):
        return bool(np.issubdtype(a.dtype, np.number))

    # Numeric scalars count as matrices, strings and booleans do not
    if np.isscalar(a):
        return not isinstance(a, (str, bytes, bool, np.bool_))

    # Dense arrays must carry a numeric dtype and at most two dimensions
    return isinstance(a, np.ndarray) and bool(np.issubdtype(a.dtype, np.number)) and a.ndim <= 2
