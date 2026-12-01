"""
Fast approximate simulation of isotropic continuous-wave ENDOR
pulse sequence - essentially an NMR spectrum weighted by hyper-
fine couplings is recorded.

Syntax:

    fid = endor_cw(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']      - nuclear frequency sweep width, Hz
    parameters['npoints']    - number of FID points to be computed

    H  - Hamiltonian matrix, received from context function
    R  - relaxation superoperator, received from context function
    K  - kinetics superoperator, received from context function

Outputs:

    fid  - free induction decay whose Fourier transform
           approximates a CW ENDOR spectrum

Translated from endor_cw.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=endor_cw.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import evolution, operator, sim2liouv, state, step


def endor_cw(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Fast approximate CW ENDOR simulation."""

    # Move into adjoint representation if needed
    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Nuclear pulse operator
    Sp = operator(spin_system, 'L+', 'nuclei')
    Sy = (Sp - Sp.conj().T) / 2j

    # The initial state is a sum of nuclear Lz states weighted by HFCs
    dim = L.shape[0]
    rho = np.zeros((dim, 1), dtype=complex)
    isotopes = spin_system['comp']['isotopes']
    for n in range(len(isotopes)):
        if isotopes[n].startswith('E'):
            for k in range(len(isotopes)):
                if not isotopes[k].startswith('E'):
                    coupling_nk = spin_system['inter']['coupling']['matrix'][n][k]
                    coupling_kn = spin_system['inter']['coupling']['matrix'][k][n]
                    # A missing coupling, None, contributes a zero trace
                    tr_nk = np.trace(np.atleast_2d(coupling_nk)) if coupling_nk is not None else 0.0
                    tr_kn = np.trace(np.atleast_2d(coupling_kn)) if coupling_kn is not None else 0.0
                    amplitude = tr_nk / 3 + tr_kn / 3
                    rho = rho + abs(amplitude) * state(spin_system, ['Lz'], [k])

    rho = rho / np.linalg.norm(
        rho.toarray().ravel() if sps.issparse(rho) else np.asarray(rho).ravel(),
        2,
    )

    # Detect the nuclei
    coil = state(spin_system, 'L+', 'nuclei', 'cheap')

    # Evolution time step
    timestep = 1 / parameters['sweep']

    # Pulse the nuclei
    rho = step(spin_system, Sy, rho, np.pi / 2)

    # Acquire on the nuclei
    fid = evolution(spin_system, L, coil, rho, timestep, parameters['npoints'] - 1, 'observable')

    # Frequency symmetrization
    fid = np.real(fid)

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""

    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available for sphten-liouv and zeeman-liouv formalisms.')
    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
    if H.shape != R.shape or R.shape != K.shape:
        raise ValueError('H, R and K matrices must have the same dimension.')

    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    if np.size(parameters['sweep']) != 1:
        raise ValueError("parameters['sweep'] array should have exactly one element.")

    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    if np.size(parameters['npoints']) != 1:
        raise ValueError("parameters['npoints'] array should have exactly one element.")
