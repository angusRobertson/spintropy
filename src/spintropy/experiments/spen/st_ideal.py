"""
The ideal Stejskal-Tanner pulse sequence using the notation from
Figure 1 in http://dx.doi.org/0.1002/cmr.a.21241 with no gaps
between pulse sequence events.

Syntax:

    inten = st_ideal(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F.

Parameters:

    parameters['spins']      - working spin

    parameters['g_amp']      - gradient amplitude, T/m

    parameters['delta_sml']  - the small delta parameter
                               (see the figure)

    parameters['delta_big']  - the big delta parameter
                               (see the figure)

Outputs:

    inten  - the absolute value of the first point in
             the free induction decay; this number is
             proportional to the integral of the real
             part of the correctly phased spectrum

Translated from st_ideal.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=st_ideal.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, step, evolution


def st_ideal(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> float:
    """Ideal Stejskal-Tanner pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, F, G)

    # Compose Liouvillian
    L = H + F + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)

    # Apply the excitation pulse
    rho = step(spin_system, Ly, parameters['rho0'], np.pi / 2)

    # Evolve under the first gradient
    rho = evolution(spin_system, L + parameters['g_amp'] * G[0], None, rho, parameters['delta_sml'], 1, 'final')

    # Diffusion delay
    rho = step(spin_system, L, rho, (parameters['delta_big'] - parameters['delta_sml']) / 2)

    # Apply the refocusing pulse
    rho = step(spin_system, Ly, rho, np.pi)

    # Evolve to the second gradient
    rho = step(spin_system, L, rho, (parameters['delta_big'] - parameters['delta_sml']) / 2)

    # Evolve under the second gradient
    rho = evolution(spin_system, L + parameters['g_amp'] * G[0], None, rho, parameters['delta_sml'], 1, 'final')

    # Densify the state vector
    if sps.issparse(rho):
        rho = rho.toarray()
    rho = np.asarray(rho, dtype=complex)

    # Intensity is the first point in the FID
    inten = np.asarray(parameters['coil'].conj().T @ rho).item()

    return abs(inten)


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    F: np.ndarray | sps.spmatrix,
    G: list,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv',):
        raise ValueError('this function is only available for sphten-liouv formalism.')
    if not all(_is_numeric_matrix(mat) for mat in [H, R, K, F]):
        raise ValueError('H, R, K and F must be matrices.')
    if (
        not np.all(np.shape(H) == np.shape(R))
        or not np.all(np.shape(R) == np.shape(K))
        or not np.all(np.shape(K) == np.shape(F))
    ):
        raise ValueError('H, R, K and F matrices must have the same dimension.')
    if not isinstance(G, list):
        raise ValueError('G must be a list.')
    if 'rho0' not in parameters:
        raise ValueError("the initial state should be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("the detection state should be specified in parameters['coil'] variable.")
    if 'npts' not in parameters:
        raise ValueError("number of spin packets should be specified in parameters['npts'] variable.")
    elif np.size(parameters['npts']) != 1:
        raise ValueError("parameters['npts'] array should have exactly one element.")
    if 'g_amp' not in parameters:
        raise ValueError("the gradient amplitude should be specified in parameters['g_amp'] variable.")
    elif np.size(parameters['g_amp']) != 1:
        raise ValueError("parameters['g_amp'] array should have exactly one element.")
    if 'delta_sml' not in parameters:
        raise ValueError("the gradient duration should be specified in parameters['delta_sml'] variable.")
    elif (not _is_float_scalar(parameters['delta_sml'])) or (parameters['delta_sml'] <= 0):
        raise ValueError("parameters['delta_sml'] must be a positive finite real floating-point scalar.")
    if 'delta_big' not in parameters:
        raise ValueError("the diffusion delay should be specified in parameters['delta_big'] variable.")
    elif (not _is_float_scalar(parameters['delta_big'])) or (parameters['delta_big'] <= 0):
        raise ValueError("parameters['delta_big'] must be a positive finite real floating-point scalar.")
    elif parameters['delta_big'] < parameters['delta_sml'] - 4 * np.spacing(parameters['delta_sml']):
        raise ValueError("parameters['delta_big'] must not be smaller than parameters['delta_sml'].")
    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    elif np.size(parameters['spins']) != 1:
        raise ValueError("parameters['spins'] list should have exactly one element.")


def _is_numeric_matrix(value: object) -> bool:
    """True for a numeric scalar, sparse matrix or array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: 24fc5c23388659a036b30d
    if hasattr(value, 'isnumeric') and hasattr(value, 'ismatrix'):
        return bool(value.isnumeric()) and bool(value.ismatrix())

    # Sparse matrices are numeric when their entries are, and are always two-dimensional
    if sps.issparse(value):
        return bool(np.issubdtype(value.dtype, np.number))

    # Numeric scalars are 1x1 matrices, strings and booleans are neither
    if np.isscalar(value):
        return not isinstance(value, (str, bytes, bool, np.bool_))

    # Dense arrays must carry a numeric dtype and at most two dimensions
    return isinstance(value, np.ndarray) and bool(np.issubdtype(value.dtype, np.number)) and value.ndim <= 2


def _is_float_scalar(a: object) -> bool:
    """True for a single finite value of real floating-point dtype."""

    # One element, of real floating-point dtype
    # DIV: 23489e1868a32aedb9eb21
    arr = np.asarray(a)
    if (arr.size != 1) or (not np.issubdtype(arr.dtype, np.floating)):
        return False

    # Finiteness is a property of the value
    return bool(np.isfinite(arr).all())
