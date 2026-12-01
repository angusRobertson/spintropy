"""
Time-domain rapid field scan ESR experiment, Eatons style. Syntax:

    b_axis, spectrum = rapidscan(spin_system, parameters)

Parameters:

    parameters['mw_pwr']    - microwave power, rad/s

    parameters['sweep']     - magnetic field sweep extents,
                              around the centre field specified
                              in sys['magnet'], a two-element vector
                              in Tesla

    parameters['nsteps']    - number of steps in the magnetic
                              field sweep

    parameters['timestep']  - duration of each time step, seconds

Outputs:

    b_axis                  - magnetic field axis, Tesla

    spectrum                - L+ observable amplitude at each
                              magnetic field

Note: this experiment should be called directly without a context.

Translated from rapidscan.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rapidscan.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, hamiltonian, assume, equilibrium, relaxation, carrier, rotframe, state, step, mlinspace
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


def rapidscan(spin_system: dict, parameters: dict) -> tuple[np.ndarray, np.ndarray]:
    """Time-domain rapid field scan ESR experiment.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.
    parameters : dict
        Experiment parameters dictionary (see module docstring).

    Returns
    -------
    b_axis : ndarray
        Magnetic field axis in Tesla, shape (nsteps,).
    spectrum : ndarray
        L+ observable amplitude at each magnetic field, shape (nsteps,).
    """
    # Check consistency
    _grumble(parameters)

    # Get the microwave Hamiltonian
    Ep = operator(spin_system, 'L+', 'E')
    H_mw = -parameters['mw_pwr'] * (Ep - Ep.conj().T) / 2j

    # Isotropic thermal equilibrium
    rho = equilibrium(spin_system)

    # Relevant operators
    Hz, _ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'))
    Hc, _ = hamiltonian(assume(spin_system, 'labframe', 'couplings'))
    R = relaxation(spin_system)

    # Put the drift Liouvillian together
    L = Hz + Hc
    L = (L + L.conj().T) / 2

    # Go into the microwave rotating frame
    spin_system_rf = assume(spin_system, 'labframe')
    C = carrier(spin_system_rf, 'E')
    L = rotframe(spin_system_rf, C, L, 'E', 1)

    # Add microwave and relaxation terms
    L = L + H_mw + 1j * R

    # Get the detection state
    coil = state(spin_system, 'L+', 'E')

    # Compute the waveform and the axis
    waveform = mlinspace(parameters['sweep'][0], parameters['sweep'][1], parameters['nsteps'])
    b_axis = waveform + spin_system['inter']['magnet']

    # Normalize the Zeeman Hamiltonian
    Hz = Hz / spin_system['inter']['magnet']

    # Preallocate the answer
    spectrum = np.zeros(parameters['nsteps'], dtype=complex)

    # Propagate the system
    for n in range(parameters['nsteps']):
        # The coil follows the state onto the device once, and each point is gathered
        # DIV: a8f93f0639a114ab9b09cc
        if is_gpu(rho):
            coil = to_gpu(coil)
        result = to_cpu(coil.conj().T @ rho)
        if sps.issparse(result):
            result = result.toarray()
        spectrum[n] = np.asarray(result).ravel()[0]
        rho = step(spin_system, L + waveform[n] * Hz, rho, parameters['timestep'])

    return b_axis, spectrum


def _grumble(parameters: dict) -> None:
    """Input validation for rapidscan."""
    if 'mw_pwr' not in parameters:
        raise ValueError("microwave power must be specified in parameters['mw_pwr'] field.")
    mw_pwr = parameters['mw_pwr']
    if not (isinstance(mw_pwr, (int, float)) and np.isreal(mw_pwr) and mw_pwr >= 0):
        raise ValueError("parameters['mw_pwr'] must be a non-negative real scalar.")

    if 'sweep' not in parameters:
        raise ValueError("sweep extents must be specified in parameters['sweep'] field.")
    sweep = parameters['sweep']
    if not isinstance(sweep, (list, np.ndarray)) or len(sweep) != 2 or sweep[0] >= sweep[1]:
        raise ValueError("parameters['sweep'] must have two real elements in ascending order.")

    if 'nsteps' not in parameters:
        raise ValueError("number of steps must be specified in parameters['nsteps'] field.")
    nsteps = parameters['nsteps']
    if not (isinstance(nsteps, (int, np.integer)) and int(nsteps) >= 1 and int(nsteps) == nsteps):
        raise ValueError("parameters['nsteps'] must be a positive integer.")

    if 'timestep' not in parameters:
        raise ValueError("time step must be specified in parameters['timestep'] field.")
    timestep = parameters['timestep']
    if not (isinstance(timestep, (int, float)) and np.isreal(timestep) and timestep > 0):
        raise ValueError("parameters['timestep'] must be a positive real scalar.")
