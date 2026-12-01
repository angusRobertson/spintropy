"""
The effect of Uhrig Dynamic Decoupling (UDD) pulse sequence on
the MRI phantom. The function runs the UDD and then projects out
the user-specified spin state, returning the corresponding image.

Syntax:

    mri = udd_dec(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F.

Parameters:

    parameters['dec_time']     - total duration of the sequence

    parameters['npulses']      - number of pulses in the sequence,
                                 excluding the first pi/2 pulse

    parameters['spins']        - nuclei on which the sequence
                                 is to act, e.g. ['1H']

Outputs:

    mri  - amplitude of the detection state at each point of the
           sample

Note: the spin state to be observed should be specified in
      parameters['coil_st'], the coil phantom is ignored.

Translated from udd_dec.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=udd_dec.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import report, operator, step, uhrig_times, fpl2phan, num2str
from spintropy.kernel.backend import to_cpu


def udd_dec(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Uhrig Dynamic Decoupling (UDD) pulse sequence for MRI."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Assemble the background
    B = H + F + 1j * R + 1j * K

    # Make pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)
    Lx = sps.kron(sps.eye(npts_prod, format='csc'), (Lp + Lp.conj().T) / 2)

    # Apply 90-degree pulse
    rho = step(spin_system, Ly, parameters['rho0'], np.pi / 2)

    # Get UDD delays
    udd_delays = uhrig_times(parameters['dec_time'], parameters['npulses'])

    # Run UDD echo train
    for n in range(len(udd_delays) - 1):
        # Apply the delay
        rho = step(spin_system, B, rho, udd_delays[n])

        # Apply the pulse
        rho = step(spin_system, Lx, rho, np.pi)

        # Inform the user
        report(spin_system, 'UDD pi pulse ' + num2str(n + 1) + ' out of ' + num2str(len(udd_delays) - 1) + ' done.')

    # Apply the last delay
    rho = step(spin_system, B, rho, udd_delays[-1])

    # Project out the spin state and get its phantom, which leaves on the host
    # DIV: f40cd7486668b485f2296b
    mri = to_cpu(fpl2phan(rho, parameters['coil_st'][0], parameters['npts']))

    return mri


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available in sphten-liouv and zeeman-liouv formalisms.')
    for mat in [H, R, K, F]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R, K, F arguments must be matrices.')
    if not (H.shape == R.shape == K.shape == F.shape):
        raise ValueError('H, R, K, F matrices must have the same dimension.')
    if not isinstance(G, list):
        raise ValueError('the G argument must be a list.')
    if 'dec_time' not in parameters:
        raise ValueError('sequence duration must be specified in parameters["dec_time"] field.')
    if not (np.isreal(parameters['dec_time']) and np.isscalar(parameters['dec_time']) and parameters['dec_time'] > 0):
        raise ValueError('parameters["dec_time"] must be a positive real number.')
    if 'npulses' not in parameters:
        raise ValueError('number of pi pulses must be specified in parameters["npulses"] field.')
    if not (
        np.isreal(parameters['npulses'])
        and np.isscalar(parameters['npulses'])
        and parameters['npulses'] >= 1
        and parameters['npulses'] == int(parameters['npulses'])
    ):
        raise ValueError('parameters["npulses"] must be a positive real integer.')
