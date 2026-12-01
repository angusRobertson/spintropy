"""
One-shot DOSY pulse sequence.

Syntax:

    fid = dosy_oneshot(spin_system, parameters, H, R, K, G, F)

Parameters:

    parameters['rho0']           initial state

    parameters['coil']           detection state

    parameters['spins']          nuclei on which the sequence runs

    parameters['g_amp']          gradient amplitude for diffusion
                                 encoding (T/m)

    parameters['g_dur']          pulse width of the gradient for diffusion
                                 encoding (s)

    parameters['kappa']          unbalancing factor to unbalance the bipolar
                                 gradients in the ratio (1+kappa):(1-kappa)

    parameters['g_stab_del']     gradient stabilization delay (s)

    parameters['del']            diffusion delay, seconds

    parameters['dims']           size of the sample (m)

    parameters['npts']           number of discretization points in the grid

    parameters['diff']           spatially uniform diffusion coefficient
                                 or tensor (m^2/s), finite, with a
                                 positive element

    parameters['dxx']            voxel-wise diffusion coefficients along
                                 the sample axis (m^2/s), finite, with a
                                 positive element; supply this or
                                 parameters['diff'], but not both

    parameters['npoints']        number of points in the acquired signal

    parameters['sweep']          acquisition sweep width, Hz

    H                            Fokker-Planck Hamiltonian

    R                            Fokker-Planck relaxation superoperator

    K                            Fokker-Planck kinetics superoperator

    G                            Fokker-Planck gradient superoperators

    F                            Fokker-Planck diffusion and flow
                                 superoperator

Outputs:

    fid  - free induction decay

Translated from dosy_oneshot.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dosy_oneshot.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, step, evolution, coherence


def dosy_oneshot(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """One-shot DOSY pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, F, G)

    # Compose Liouvillian
    L = H + F + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)

    # Apply the first 90 degree pulse
    rho = step(spin_system, Ly, parameters['rho0'], np.pi / 2)

    # Select coherence -1
    rho = coherence(spin_system, rho, [[parameters['spins'][0], -1]])

    # Evolve under a positive gradient
    rho = evolution(
        spin_system,
        L + (1 + parameters['kappa']) * parameters['g_amp'] * G[0],
        None,
        rho,
        parameters['g_dur'] / 2,
        1,
        'final',
    )

    # Evolve under the first gradient stabilization delay
    rho = evolution(spin_system, L, None, rho, parameters['g_stab_del'], 1, 'final')

    # Apply the second 180 degree pulse
    rho = step(spin_system, Ly, rho, np.pi)

    # Select coherence +1
    rho = coherence(spin_system, rho, [[parameters['spins'][0], +1]])

    # Evolve under a negative gradient
    rho = evolution(
        spin_system,
        L - (1 - parameters['kappa']) * parameters['g_amp'] * G[0],
        None,
        rho,
        parameters['g_dur'] / 2,
        1,
        'final',
    )

    # Evolve under the second gradient stabilization delay
    rho = evolution(spin_system, L, None, rho, parameters['g_stab_del'], 1, 'final')

    # Apply the third 90 degree pulse
    rho = step(spin_system, Ly, rho, np.pi / 2)

    # Select coherence 0
    rho = coherence(spin_system, rho, [[parameters['spins'][0], 0]])

    # Evolve under a positive gradient
    rho = evolution(
        spin_system,
        L - (2 * parameters['kappa']) * parameters['g_amp'] * G[0],
        None,
        rho,
        parameters['g_dur'] / 2,
        1,
        'final',
    )

    # Evolve under the second gradient stabilization delay
    rho = evolution(spin_system, L, None, rho, parameters['g_stab_del'], 1, 'final')

    # Run the diffusion time evolution
    rho = evolution(
        spin_system,
        L,
        None,
        rho,
        parameters['del'] - 4 * (parameters['g_dur'] / 2) - 4 * parameters['g_stab_del'],
        1,
        'final',
    )

    # Evolve under a negative gradient
    rho = evolution(
        spin_system,
        L - (2 * parameters['kappa']) * parameters['g_amp'] * G[0],
        None,
        rho,
        parameters['g_dur'] / 2,
        1,
        'final',
    )

    # Evolve under the second gradient stabilization delay
    rho = evolution(spin_system, L, None, rho, parameters['g_stab_del'], 1, 'final')

    # Apply the second 90 degree pulse
    rho = step(spin_system, Ly, rho, np.pi / 2)

    # Evolve under a positive gradient
    rho = evolution(
        spin_system,
        L + (1 + parameters['kappa']) * parameters['g_amp'] * G[0],
        None,
        rho,
        parameters['g_dur'] / 2,
        1,
        'final',
    )

    # Evolve under the third gradient stabilization delay
    rho = evolution(spin_system, L, None, rho, parameters['g_stab_del'], 1, 'final')

    # Apply the fifth 180 degree pulse
    rho = step(spin_system, Ly, rho, np.pi)

    # Evolve under a negative gradient
    rho = evolution(
        spin_system,
        L - (1 - parameters['kappa']) * parameters['g_amp'] * G[0],
        None,
        rho,
        parameters['g_dur'] / 2,
        1,
        'final',
    )

    # Evolve under the third gradient stabilization delay
    rho = evolution(spin_system, L, None, rho, parameters['g_stab_del'], 1, 'final')

    # Run the F2 evolution
    fid = evolution(
        spin_system, L, parameters['coil'], rho, 1 / parameters['sweep'], parameters['npoints'] - 1, 'observable'
    )

    return fid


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
        raise ValueError('the G must be a 1x3 list.')
    if 'rho0' not in parameters:
        raise ValueError("initial state should be specified in parameters['rho0'].")
    if 'coil' not in parameters:
        raise ValueError("detection state should be specified in parameters['coil'].")
    if 'g_amp' not in parameters:
        raise ValueError("the gradient amplitude should be specified in parameters['g_amp'].")
    elif (
        not np.issubdtype(np.asarray(parameters['g_amp']).dtype, np.number)
        or not np.isrealobj(parameters['g_amp'])
        or np.size(parameters['g_amp']) != 1
    ):
        raise ValueError("parameters['g_amp'] array should have exactly one real element.")
    if 'g_dur' not in parameters:
        raise ValueError("the gradient pulse width should be specified in parameters['g_dur'].")
    elif (
        not np.issubdtype(np.asarray(parameters['g_dur']).dtype, np.number)
        or not np.isrealobj(parameters['g_dur'])
        or np.size(parameters['g_dur']) != 1
        or np.asarray(parameters['g_dur']) <= 0
    ):
        raise ValueError("parameters['g_dur'] should be a positive real scalar.")
    if 'kappa' not in parameters:
        raise ValueError("the parameter kappa should be specified in parameters['kappa'].")
    elif (
        not np.issubdtype(np.asarray(parameters['kappa']).dtype, np.number)
        or not np.isrealobj(parameters['kappa'])
        or np.size(parameters['kappa']) != 1
    ):
        raise ValueError("parameters['kappa'] array should have exactly one real element.")
    if 'g_stab_del' not in parameters:
        raise ValueError("the gradient stabilization delay should be specified in parameters['g_stab_del'].")
    elif (
        not np.issubdtype(np.asarray(parameters['g_stab_del']).dtype, np.number)
        or not np.isrealobj(parameters['g_stab_del'])
        or np.size(parameters['g_stab_del']) != 1
        or np.asarray(parameters['g_stab_del']) < 0
    ):
        raise ValueError("parameters['g_stab_del'] should be a non-negative real scalar.")
    if 'del' not in parameters:
        raise ValueError("the diffusion delay should be specified in parameters['del'].")
    elif (
        not np.issubdtype(np.asarray(parameters['del']).dtype, np.number)
        or not np.isrealobj(parameters['del'])
        or np.size(parameters['del']) != 1
        or np.asarray(parameters['del']) <= 0
    ):
        raise ValueError("parameters['del'] should be a positive real scalar.")
    if parameters['del'] < 2 * parameters['g_dur'] + 4 * parameters['g_stab_del']:
        raise ValueError("parameters['del'] should exceed 2*parameters['g_dur']+4*parameters['g_stab_del'].")
    if 'dims' not in parameters:
        raise ValueError("sample dimension should be specified in parameters['dims'].")
    elif np.size(parameters['dims']) != 1:
        raise ValueError("parameters['dims'] array should have exactly one element.")
    if 'npts' not in parameters:
        raise ValueError("number of spin packets should be specified in parameters['npts'].")
    elif np.size(parameters['npts']) != 1:
        raise ValueError("parameters['npts'] array should have exactly one element.")
    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'].")
    elif np.size(parameters['spins']) != 1:
        raise ValueError("parameters['spins'] list should have exactly one element.")
    if 'sweep' not in parameters:
        raise ValueError("the spectral range should be specified in parameters['sweep'].")
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or np.size(parameters['sweep']) != 1
        or np.asarray(parameters['sweep']) <= 0
    ):
        raise ValueError("parameters['sweep'] should be a positive real scalar.")
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'].")
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.size(parameters['npoints']) != 1
        or np.asarray(parameters['npoints']) < 1
        or np.mod(parameters['npoints'], 1) != 0
    ):
        raise ValueError("parameters['npoints'] should be a positive integer.")
    # DIV: 5beb50f200798fea93e185
    if 'diff' in parameters:
        diff_data = np.asarray(parameters['diff'])
    elif 'dxx' in parameters:
        diff_data = np.asarray(parameters['dxx'])
    else:
        raise ValueError("diffusion should be specified in parameters['diff'] or parameters['dxx'].")
    if (
        not np.issubdtype(diff_data.dtype, np.number)
        or not np.isrealobj(diff_data)
        or bool(np.any(~np.isfinite(diff_data)))
        or not bool(np.any(diff_data > 0))
    ):
        raise ValueError('diffusion data should be finite, real, and have a positive element.')


def _is_numeric_matrix(value: object) -> bool:
    """True for a numeric scalar, sparse matrix or array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: 56f51579c6129c2f3ae423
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
