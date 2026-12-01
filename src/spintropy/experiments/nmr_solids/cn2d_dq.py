"""
Double-quantum version of the 13C-detected 14N-13C MAS 2D correlation
experiment described by Jarvis, Haies, Williamson and Carravetta in

                http://dx.doi.org/10.1039/c3cp50787d

Syntax:

    fid = cn2d_dq(spin_system, parameters, H, R, K)

Parameters:

    parameters['spins']    - isotopes to which the sequence is
                             applied, specified as a list
                             with 14N first, and 13C second

    parameters['spc_dim']  - Fokker-Planck spatial dimension

    parameters['sweep']    - sweep widths in the two dimensions, Hz

    parameters['npoints']  - numbers of points in the two dimensions

    parameters['rho0']     - initial state

    parameters['coil']     - detection state

    parameters['rf_pwr']   - RF power on 14N, Hz

    parameters['rf_dur']   - RF pulse duration on 14N, seconds

Outputs:

    fid['sin']
    fid['cos']             - sine and cosine components
                             of the States quadrature

Translated from cn2d_dq.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    p.t.williamson@soton.ac.uk
    m.carravetta@soton.ac.uk
    j.jarvis@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cn2d_dq.m

"""

from __future__ import annotations


import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, operator, coherence, step, evolution


@add_citation('Jarvis2013', '14N-13C indirect detection MAS correlation')
def cn2d_dq(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> dict:
    """Double-quantum 14N-13C MAS 2D correlation experiment.

    Returns a dict with 'cos' and 'sin' keys for States quadrature.
    """

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose the Liouvillian
    L = H + 1j * R + 1j * K

    # Get evolution timesteps
    timestep = [1.0 / s for s in parameters['sweep']]

    # Get pulse operators
    Cp = operator(spin_system, 'L+', parameters['spins'][1])
    Np = operator(spin_system, 'L+', parameters['spins'][0])
    Cx = (Cp + Cp.conj().T) / 2
    Cx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Cx)
    Nx = (Np + Np.conj().T) / 2
    Nx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Nx)
    Ny = (Np - Np.conj().T) / 2j
    Ny = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Ny)

    # Apply 14N pulse
    rho_cos = evolution(
        spin_system,
        L + 2 * np.pi * parameters['rf_pwr'] * Nx,
        None,
        parameters['rho0'],
        parameters['rf_dur'],
        1,
        'final',
    )
    rho_sin = evolution(
        spin_system,
        L + 2 * np.pi * parameters['rf_pwr'] * (Nx + Ny) / np.sqrt(2),
        None,
        parameters['rho0'],
        parameters['rf_dur'],
        1,
        'final',
    )

    # Apply coherence selection
    rho_cos = coherence(spin_system, rho_cos, [[parameters['spins'][1], [-1, 1]], [parameters['spins'][0], [-2, 2]]])
    rho_sin = coherence(spin_system, rho_sin, [[parameters['spins'][1], [-1, 1]], [parameters['spins'][0], [-2, 2]]])

    # Run F1 evolution and 13C pulse
    rho_stack_cos = evolution(
        spin_system, L, None, rho_cos, timestep[0] / 2, parameters['npoints'][0] - 1, 'trajectory'
    )
    rho_stack_sin = evolution(
        spin_system, L, None, rho_sin, timestep[0] / 2, parameters['npoints'][0] - 1, 'trajectory'
    )
    rho_stack_cos = step(spin_system, Cx, rho_stack_cos, np.pi)
    rho_stack_sin = step(spin_system, Cx, rho_stack_sin, np.pi)
    rho_stack_cos = evolution(
        spin_system, L, None, rho_stack_cos, timestep[0] / 2, parameters['npoints'][0] - 1, 'refocus'
    )
    rho_stack_sin = evolution(
        spin_system, L, None, rho_stack_sin, timestep[0] / 2, parameters['npoints'][0] - 1, 'refocus'
    )

    # Apply 14N pulse
    rho_stack_cos = evolution(
        spin_system, L + 2 * np.pi * parameters['rf_pwr'] * Nx, None, rho_stack_cos, parameters['rf_dur'], 1, 'final'
    )
    rho_stack_sin = evolution(
        spin_system, L + 2 * np.pi * parameters['rf_pwr'] * Nx, None, rho_stack_sin, parameters['rf_dur'], 1, 'final'
    )

    # Run F2 evolution
    fid = {}
    fid['cos'] = evolution(
        spin_system, L, parameters['coil'], rho_stack_cos, timestep[1], parameters['npoints'][1] - 1, 'observable'
    )
    fid['sin'] = evolution(
        spin_system, L, parameters['coil'], rho_stack_sin, timestep[1], parameters['npoints'][1] - 1, 'observable'
    )

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> None:
    """Input validation for cn2d_dq."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv',):
        raise ValueError('this function is only available for sphten-liouv formalism.')
    if (
        not (isinstance(H, np.ndarray) or sps.issparse(H))
        or not (isinstance(R, np.ndarray) or sps.issparse(R))
        or not (isinstance(K, np.ndarray) or sps.issparse(K))
        or not (np.ndim(H) <= 2)
        or not (np.ndim(R) <= 2)
        or not (np.ndim(K) <= 2)
    ):
        raise ValueError('H, R and K arguments must be matrices.')
    if not np.all(np.shape(H) == np.shape(R)) or not np.all(np.shape(R) == np.shape(K)):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    elif np.size(parameters['sweep']) != 2:
        raise ValueError("parameters['sweep'] array should have exactly two elements.")
    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    elif np.size(parameters['spins']) != 2:
        raise ValueError("parameters['spins'] list should have exactly two elements.")
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    elif np.size(parameters['npoints']) != 2:
        raise ValueError("parameters['npoints'] array should have exactly two elements.")
    if 'spc_dim' not in parameters:
        raise ValueError("Fokker-Planck dimension should be specified in parameters['spc_dim'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['spc_dim']).dtype, np.number)
        or not np.isrealobj(parameters['spc_dim'])
        or np.size(parameters['spc_dim']) != 1
        or np.asarray(parameters['spc_dim']) < 1
        or np.mod(parameters['spc_dim'], 1) != 0
    ):
        raise ValueError("parameters['spc_dim'] should be a positive integer.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'rf_pwr' not in parameters:
        raise ValueError("RF power must be specified in parameters['rf_pwr'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['rf_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['rf_pwr'])
        or np.size(parameters['rf_pwr']) != 1
    ):
        raise ValueError("parameters['rf_pwr'] should be a real scalar.")
    if 'rf_dur' not in parameters:
        raise ValueError("RF pulse duration must be specified in parameters['rf_dur'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['rf_dur']).dtype, np.number)
        or not np.isrealobj(parameters['rf_dur'])
        or np.size(parameters['rf_dur']) != 1
        or np.asarray(parameters['rf_dur']) <= 0
    ):
        raise ValueError("parameters['rf_dur'] should be a positive real scalar.")


# It takes a great deal of expertise to distinguish between the
# three "I"s: innovators, imitators, and idiots.
#
# Warren Buffett
