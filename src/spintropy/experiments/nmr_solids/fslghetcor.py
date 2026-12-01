"""
Heteronuclear correlation MAS NMR experiment with frequency-switched
Lee-Goldburg homonuclear decoupling. Further details in:

   https://doi.org/10.1103/PhysRev.140.A1261
   https://doi.org/10.1016/0009-2614(89)87166-0
   https://doi.org/10.1006/jmre.1996.1089 (Figure 1)

Syntax:

    fid = fslghetcor(spin_system, parameters, H, R, K)

Parameters:

    parameters['spins']        - working spins, e.g. ['1H', '13C']

    parameters['hi_pwr']       - amplitude of high power pulses
                                 on the high-gamma channel, Hz

    parameters['cp_pwr']       - amplitude of CP pulse on each
                                 channel during the CP contact
                                 time, Hz

    parameters['cp_dur']       - CP contact time duration, s

    parameters['offset']       - transmitter offsets on the
                                 two channels, Hz

    parameters['nblocks']      - number of FSLG blocks per
                                 indirect-dimension point

    parameters['spc_dim']      - Fokker-Planck spatial dimension

    parameters['rho0']         - initial state

    parameters['coil']         - detection state

    parameters['sweep']        - [F1, F2] sweep widths, Hz; the
                                 F1 element is not used (the F1
                                 dwell time is set by the FSLG
                                 block duration) and may be set
                                 to NaN

    parameters['npoints']      - number of points in F1, F2

    H - Hamiltonian superoperator, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Outputs:

    fid['sin'], fid['cos']     - sine and cosine components
                                 of the States quadrature

Translated from fslghetcor.m

MATLAB implementation author(s):

    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fslghetcor.m

"""

from __future__ import annotations


import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, operator, step, evolution, decouple
from spintropy.kernel.backend import to_gpu, to_cpu, is_gpu


def _to_col(A: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Convert to a 1D column for assignment to array columns."""
    if is_gpu(A):
        A = to_cpu(A)
    if sps.issparse(A):
        return np.asarray(A.toarray()).ravel()
    return np.asarray(A).ravel()


@add_citation('Lee1965', 'Frequency-switched Lee-Goldburg decoupling')
@add_citation('Bielecki1989', 'Frequency-switched homonuclear decoupling')
@add_citation('VanRossum1997', 'FSLG heteronuclear correlation in solids')
def fslghetcor(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> dict:
    """FSLG-HETCOR MAS NMR experiment.

    Returns a dict with 'cos' and 'sin' keys for States quadrature.
    """

    # Consistency enforcement
    _grumble(spin_system, parameters, H, R, K)

    # Build 1H and 13C control operators
    Hx = operator(spin_system, 'Lx', parameters['spins'][0])
    Hx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Hx)
    Hy = operator(spin_system, 'Ly', parameters['spins'][0])
    Hy = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Hy)
    Hz = operator(spin_system, 'Lz', parameters['spins'][0])
    Hz = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Hz)
    Cx = operator(spin_system, 'Lx', parameters['spins'][1])
    Cx = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Cx)

    # Liouvillian
    L = H + 1j * R + 1j * K

    # Proton pulse evolution generators
    L_HPx = L + 2 * np.pi * parameters['hi_pwr'] * Hx
    L_HPy = L + 2 * np.pi * parameters['hi_pwr'] * Hy
    L_HMx = L - 2 * np.pi * parameters['hi_pwr'] * Hx
    L_HMy = L - 2 * np.pi * parameters['hi_pwr'] * Hy

    # FSLG pulse evolution generators
    L_FSLG_p = L - 2 * np.pi * parameters['offset'][0] * Hz + 2 * np.pi * (parameters['hi_pwr'] / np.sqrt(2)) * Hz
    L_FSLG_m = L - 2 * np.pi * parameters['offset'][0] * Hz - 2 * np.pi * (parameters['hi_pwr'] / np.sqrt(2)) * Hz
    L1_cos = L_FSLG_m + 2 * np.pi * parameters['hi_pwr'] * Hy
    L2_cos = L_FSLG_p - 2 * np.pi * parameters['hi_pwr'] * Hy
    L1_sin = L_FSLG_p + 2 * np.pi * parameters['hi_pwr'] * Hx
    L2_sin = L_FSLG_m - 2 * np.pi * parameters['hi_pwr'] * Hx

    # CP period evolution generator
    L_c = L - 2 * np.pi * parameters['cp_pwr'][0] * Hy + 2 * np.pi * parameters['cp_pwr'][1] * Cx

    # Sequence timing shorthands
    hi_pwr_90deg = 1.0 / (4 * parameters['hi_pwr'])
    hi_pwr_magic = np.arccos(1.0 / np.sqrt(3)) / (2 * np.pi) / parameters['hi_pwr']
    dwell_times = [1.0 / s for s in parameters['sweep']]

    # Flip by 90 degrees + magic angle
    rho_cos = step(spin_system, L_HPx, parameters['rho0'], hi_pwr_90deg + hi_pwr_magic)
    rho_sin = step(spin_system, L_HPy, parameters['rho0'], hi_pwr_90deg + hi_pwr_magic)

    # Preallocate and start the F1 trajectories
    n_dim = len(rho_cos) if hasattr(rho_cos, '__len__') else rho_cos.shape[0]
    traj_cos = np.zeros((n_dim, parameters['npoints'][0]), dtype=complex)
    traj_sin = np.zeros((n_dim, parameters['npoints'][0]), dtype=complex)
    traj_cos[:, 0] = _to_col(rho_cos)
    traj_sin[:, 0] = _to_col(rho_sin)

    # Compute the F1 trajectory, cos part
    if 'gpu' in spin_system['sys']['enable']:
        L1_cos = to_gpu(L1_cos)
        L2_cos = to_gpu(L2_cos)
    for k in range(1, parameters['npoints'][0]):
        for n in range(parameters['nblocks']):
            rho_cos = step(spin_system, L1_cos, rho_cos, np.sqrt(2.0 / 3) / parameters['hi_pwr'])
            rho_cos = step(spin_system, L2_cos, rho_cos, np.sqrt(2.0 / 3) / parameters['hi_pwr'])
        traj_cos[:, k] = _to_col(rho_cos)

    # Compute the F1 trajectory, sin part
    if 'gpu' in spin_system['sys']['enable']:
        L1_sin = to_gpu(L1_sin)
        L2_sin = to_gpu(L2_sin)
    for k in range(1, parameters['npoints'][0]):
        for n in range(parameters['nblocks']):
            rho_sin = step(spin_system, L1_sin, rho_sin, np.sqrt(2.0 / 3) / parameters['hi_pwr'])
            rho_sin = step(spin_system, L2_sin, rho_sin, np.sqrt(2.0 / 3) / parameters['hi_pwr'])
        traj_sin[:, k] = _to_col(rho_sin)

    # Flip the 1H back from the magic angle to the x,y-plane
    traj_cos = step(spin_system, L_HMx, traj_cos, hi_pwr_magic)
    traj_sin = step(spin_system, L_HMy, traj_sin, hi_pwr_magic)

    # Save work by stacking cos and sin parts
    traj_cos_sin = np.hstack([traj_cos, traj_sin])

    # Run the CP contact period
    traj_cos_sin = step(
        spin_system,
        L_c,
        traj_cos_sin,
        parameters['cp_dur'],
    )

    # Decouple 1H for the acquisition period
    L_dec, traj_cos_sin = decouple(
        spin_system,
        L,
        traj_cos_sin,
        [parameters['spins'][0]],
    )

    # Run the F2 evolution
    fid_cos_sin = evolution(
        spin_system, L_dec, parameters['coil'], traj_cos_sin, dwell_times[1], parameters['npoints'][1] - 1, 'observable'
    )

    # Unstack cos and sin parts
    n_f1 = parameters['npoints'][0]
    fid = {}
    fid['cos'] = fid_cos_sin[:, :n_f1]
    fid['sin'] = fid_cos_sin[:, n_f1:]

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> None:
    """Input validation for fslghetcor."""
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
    if 'hi_pwr' not in parameters:
        raise ValueError("high RF amplitude must be specified in parameters['hi_pwr'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['hi_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['hi_pwr'])
        or np.size(parameters['hi_pwr']) != 1
        or np.asarray(parameters['hi_pwr']) <= 0
    ):
        raise ValueError("parameters['hi_pwr'] must be a positive real scalar.")
    if 'cp_pwr' not in parameters:
        raise ValueError("RF amplitude during CP must be specified in parameters['cp_pwr'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['cp_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['cp_pwr'])
        or np.size(parameters['cp_pwr']) != 2
        or np.any(np.asarray(parameters['cp_pwr']) <= 0)
    ):
        raise ValueError("parameters['cp_pwr'] must be a two-element vector of positive real numbers.")
    if 'cp_dur' not in parameters:
        raise ValueError("CP contact time must be specified in parameters['cp_dur'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['cp_dur']).dtype, np.number)
        or not np.isrealobj(parameters['cp_dur'])
        or np.size(parameters['cp_dur']) != 1
        or np.asarray(parameters['cp_dur']) <= 0
    ):
        raise ValueError("parameters['cp_dur'] must be a positive real scalar.")
    if 'offset' not in parameters:
        raise ValueError("transmitter offsets must be specified in parameters['offset'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['offset']).dtype, np.number)
        or not np.isrealobj(parameters['offset'])
        or np.size(parameters['offset']) != 2
    ):
        raise ValueError("parameters['offset'] must be a two-element vector of real numbers.")
    if 'nblocks' not in parameters:
        raise ValueError("the number of FSLG blocks must be specified in parameters['nblocks'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['nblocks']).dtype, np.number)
        or not np.isrealobj(parameters['nblocks'])
        or np.size(parameters['nblocks']) != 1
        or np.asarray(parameters['nblocks']) < 1
        or np.mod(parameters['nblocks'], 1) != 0
    ):
        raise ValueError("parameters['nblocks'] must be a positive integer.")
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
    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or np.size(parameters['sweep']) != 2
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError("parameters['sweep'] must be a two-element vector of positive real numbers.")
    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    elif not isinstance(parameters['spins'], list) or len(parameters['spins']) != 2:
        raise ValueError("parameters['spins'] list should have exactly two elements.")
    elif np.any(np.logical_not([isinstance(x, str) for x in parameters['spins']])):
        raise ValueError("elements of parameters['spins'] list must be strings.")
    elif np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['spins']])):
        raise ValueError("parameters['spins'] contains isotopes that are not present in the system.")
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.size(parameters['npoints']) != 2
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError("parameters['npoints'] must be a two-element vector of positive integers.")


# The early bird may get the worm, but the
# second mouse gets the cheese.
#
# Steven Wright
