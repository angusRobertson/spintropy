"""
HYSCORE experiment, implemented as described in Szosenfogel and
Goldfarb (http://dx.doi.org/10.1080/00268979809483260).

Syntax:

    fid = hyscore(spin_system, parameters, H, R, K)

Parameters:

    parameters['nsteps']  - number of points to be computed in each
                            dimension (list of two integers)
    parameters['sweep']   - sweep width, Hz
    parameters['tau']     - tau delay, seconds
    parameters['rho0']    - initial state
    parameters['coil']    - detection state

    H  - Hamiltonian matrix, received from context function
    R  - relaxation superoperator, received from context function
    K  - kinetics superoperator, received from context function

Outputs:

    fid  - two-dimensional free induction decay that Fourier
           transforms into a HYSCORE spectrum

Note: the sequence uses ideal pulses, replace with shaped_pulse_af()
      to have soft pulses instead.

Translated from hyscore.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hyscore.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, operator, step, evolution, coherence


@add_citation('Szosenfogel1998', 'HYSCORE with ideal and non-ideal pulses')
def hyscore(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """HYSCORE experiment with ideal pulses."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Get the pulse operators
    Lp = operator(spin_system, 'L+', 'E')
    Lm = operator(spin_system, 'L-', 'E')
    Lx = (Lp + Lm) / 2

    # Apply the first pulse
    rho = step(spin_system, Lx, parameters['rho0'], np.pi / 2)

    # Run the tau evolution
    rho = evolution(spin_system, L, None, rho, parameters['tau'], 1, 'final')

    # Apply the second pulse
    rho = step(spin_system, Lx, rho, np.pi / 2)

    # Apply coherence filter
    rho = coherence(spin_system, rho, [['E', 0]])

    # Run the indirect dimension evolution
    nsteps = parameters['nsteps']
    rho_stack = evolution(spin_system, L, None, rho, 1 / parameters['sweep'], nsteps[0] - 1, 'trajectory')

    # Apply the third pulse
    rho_stack = step(spin_system, Lx, rho_stack, np.pi)

    # Propagate coil state backwards in time
    coil = evolution(spin_system, L.conj().T, None, parameters['coil'], -parameters['tau'], 1, 'final')

    # Apply a backwards pulse on the coil
    coil = step(spin_system, -Lx, coil, np.pi / 2)

    # Detect on new coil state in the direct dimension
    fid = evolution(spin_system, L, coil, rho_stack, 1 / parameters['sweep'], nsteps[1] - 1, 'observable')

    return fid


def _grumble(
    parameters: dict, H: np.ndarray | sps.spmatrix, R: np.ndarray | sps.spmatrix, K: np.ndarray | sps.spmatrix
) -> None:
    """Consistency enforcement."""

    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
    if H.shape != R.shape or R.shape != K.shape:
        raise ValueError('H, R and K matrices must have the same dimension.')

    if 'nsteps' not in parameters:
        raise ValueError("number of time steps should be specified in parameters['nsteps'] variable.")
    ns = np.asarray(parameters['nsteps'])
    if ns.size != 2:
        raise ValueError("parameters['nsteps'] array should have two elements.")

    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    if np.size(parameters['sweep']) != 1:
        raise ValueError("parameters['sweep'] array should have exactly one element.")

    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    rho0 = parameters['rho0']
    rho0_rows = rho0.shape[0] if hasattr(rho0, 'shape') else len(rho0)
    if rho0_rows != H.shape[1]:
        raise ValueError("dimensions of parameters['rho0'] and Hamiltonian must be consistent.")

    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    coil = parameters['coil']
    coil_rows = coil.shape[0] if hasattr(coil, 'shape') else len(coil)
    if coil_rows != H.shape[1]:
        raise ValueError("dimensions of parameters['coil'] and Hamiltonian must be consistent.")

    if 'tau' not in parameters:
        raise ValueError("tau delay should be specified in parameters['tau'] variable.")
    if np.size(parameters['tau']) != 1:
        raise ValueError("parameters['tau'] array should have exactly one element.")
