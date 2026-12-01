"""
RESPIRATION cross-polarisation method described in the paper from
the Aarhus group (http://dx.doi.org/10.1021/jz3000905).

Syntax:

    fid = respiration(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']     - sweep width, Hz

    parameters['npoints']   - number of points in the FID

    parameters['rho0']      - initial state

    parameters['coil']      - detection state

    parameters['nloops']    - number of RESPIRATION loops

    parameters['theta']     - the angle of the ideal pulse at the
                              end of each loop

    parameters['spins']     - working spins, e.g. ['1H', '13C']

    parameters['rate']      - RESPIRATION irradiation rate, Hz

    H - Hamiltonian matrix, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Outputs:

    fid - free induction decay as seen by the state specified
          in parameters['coil']

Translated from respiration.m

MATLAB implementation author(s):

    venkata-subbarao.redrouthu@uni-konstanz.de
    guinevere.mathies@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=respiration.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, operator, report, decouple, step, evolution, num2str


@add_citation('Jain2012', 'RESPIRATION heteronuclear cross-polarisation')
def respiration(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """RESPIRATION cross-polarisation experiment.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.
    parameters : dict
        Experiment parameters dictionary (see module docstring).
    H : ndarray or sparse matrix
        Hamiltonian matrix.
    R : ndarray or sparse matrix
        Relaxation superoperator.
    K : ndarray or sparse matrix
        Kinetics superoperator.

    Returns
    -------
    fid : ndarray
        Free induction decay as seen by the detection state.
    """
    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Generate and project pulse operators
    Hp = operator(spin_system, 'L+', parameters['spins'][0])
    Cp = operator(spin_system, 'L+', parameters['spins'][1])
    spc_eye = sps.eye(parameters['spc_dim'], format='csc')
    Hp = sps.kron(spc_eye, Hp)
    Cp = sps.kron(spc_eye, Cp)
    Hx = (Hp + Hp.conj().T) / 2
    Cx = (Cp + Cp.conj().T) / 2

    # Build the Liouvillian
    L = H + 1j * R + 1j * K

    # Initial condition
    rho = parameters['rho0']

    # RESPIRATION loop
    rate = parameters['rate']
    for n in range(parameters['nloops']):
        # Update the user
        report(spin_system, 'RESPIRATION loop ' + num2str(n + 1) + '/' + num2str(parameters['nloops']) + '...')

        # +X pulse on protons
        rho = step(spin_system, L + 2 * np.pi * 2 * rate * Hx, rho, 1.0 / (2 * rate))

        # -X pulse on protons
        rho = step(spin_system, L - 2 * np.pi * 2 * rate * Hx, rho, 1.0 / (2 * rate))

        # Ideal theta pulse on both
        rho = step(spin_system, Cx + Hx, rho, parameters['theta'])

    # Acquisition
    L, rho = decouple(spin_system, L, rho, [parameters['spins'][0]])
    fid = evolution(
        spin_system, L, parameters['coil'], rho, 1.0 / parameters['sweep'], parameters['npoints'] - 1, 'observable'
    )

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Input validation for respiration."""
    # Validate H, R, K
    for name, mat in [('H', H), ('R', R), ('K', K)]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
        if mat.ndim != 2:
            raise ValueError('H, R and K arguments must be matrices.')
    if not np.all(np.shape(H) == np.shape(R)) or not np.all(np.shape(R) == np.shape(K)):
        raise ValueError('H, R and K matrices must have the same dimension.')

    # Validate sweep
    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    sweep = parameters['sweep']
    if not (isinstance(sweep, (int, float)) and np.isreal(sweep) and sweep > 0):
        raise ValueError("parameters['sweep'] should be a positive real number.")

    # Validate npoints
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    npoints = parameters['npoints']
    if not (isinstance(npoints, (int, np.integer)) and int(npoints) >= 1 and int(npoints) == npoints):
        raise ValueError("parameters['npoints'] should be a positive integer.")

    # Validate rho0
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")

    # Validate coil
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")

    # Validate nloops
    if 'nloops' not in parameters:
        raise ValueError("the number of loops must be specified in parameters['nloops'] variable.")
    nloops = parameters['nloops']
    if not (isinstance(nloops, (int, np.integer)) and int(nloops) == nloops and int(nloops) >= 1):
        raise ValueError("parameters['nloops'] should be a positive integer.")

    # Validate theta
    if 'theta' not in parameters:
        raise ValueError("short pulse angle must be specified in parameters['theta'] variable.")
    theta = parameters['theta']
    if not (np.isscalar(theta) and np.isreal(theta)):
        raise ValueError("parameters['theta'] should be a real scalar.")

    # Validate rate
    if 'rate' not in parameters:
        raise ValueError("RESPIRATION rate must be specified in parameters['rate'] variable.")
    rate = parameters['rate']
    if not (np.isscalar(rate) and np.isreal(rate) and rate > 0):
        raise ValueError("parameters['rate'] should be a positive real number.")

    # Validate spins
    if 'spins' not in parameters:
        raise ValueError("working spins must be specified in parameters['spins'] variable.")
    spins = parameters['spins']
    if not (isinstance(spins, list) and len(spins) == 2 and all(isinstance(s, str) for s in spins)):
        raise ValueError("parameters['spins'] must be a two-element cell array of character strings.")

    # Validate that every working spin is present in the system
    if any(s not in spin_system['comp']['isotopes'] for s in spins):
        raise ValueError("parameters['spins'] contains isotopes that are not present in the system.")
