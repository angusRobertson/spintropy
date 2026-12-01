"""
The effect of Carr-Purcell-Meiboom-Gill (CPMG) pulse sequence on the
MRI phantom. The function runs the CPMG and then projects out the
user-specified spin state, returning the corresponding image.

Syntax:

    mri = cpmg_dec(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F. Parameters:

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

Translated from cpmg_dec.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cpmg_dec.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import report, isnumeric, operator, step, fpl2phan, num2str
from spintropy.kernel.backend import to_cpu


def cpmg_dec(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """CPMG decoupling imaging experiment."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Take the pulse count as an integer, which a whole-number float passes the check as
    npulses = int(parameters['npulses'])

    # Assemble the background
    B = H + F + 1j * R + 1j * K

    # Make pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)
    Lx = sps.kron(sps.eye(npts_prod, format='csc'), (Lp + Lp.conj().T) / 2)

    # Get CPMG delay
    cpmg_delay = parameters['dec_time'] / npulses

    # Apply the first pulse
    rho = step(spin_system, Ly, parameters['rho0'], np.pi / 2)

    # Apply the first delay
    rho = step(spin_system, B, rho, cpmg_delay / 2)

    # Run CPMG echo train
    for n in range(npulses - 1):
        # Apply the pulse
        rho = step(spin_system, Lx, rho, np.pi)

        # Apply the delay
        rho = step(spin_system, B, rho, cpmg_delay)

        # Inform the user
        report(
            spin_system,
            'CPMG pi pulse ' + num2str(n + 1) + ' out of ' + num2str(npulses) + ' done.',
        )

    # Apply the last pulse
    rho = step(spin_system, Lx, rho, np.pi)

    # Apply the last delay
    rho = step(spin_system, B, rho, cpmg_delay / 2)

    # Project out the spin state and get its phantom, which leaves on the host
    # DIV: 57464ef63afb0a836a42b5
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
    if (
        not (isinstance(H, np.ndarray) or sps.issparse(H))
        or not (isinstance(R, np.ndarray) or sps.issparse(R))
        or not (isinstance(K, np.ndarray) or sps.issparse(K))
        or not (isinstance(F, np.ndarray) or sps.issparse(F))
        or not (np.ndim(H) <= 2)
        or not (np.ndim(R) <= 2)
        or not (np.ndim(K) <= 2)
        or not (np.ndim(F) <= 2)
    ):
        raise ValueError('H,R,K,F arguments must be matrices.')
    if (
        not np.all(np.shape(H) == np.shape(R))
        or not np.all(np.shape(R) == np.shape(K))
        or not np.all(np.shape(K) == np.shape(F))
    ):
        raise ValueError('H,R,K,F matrices must have the same dimension.')
    if not isinstance(G, list) or len(G) < 1:
        raise ValueError('the G argument must be a list with at least one gradient operator.')
    if 'spins' not in parameters:
        raise ValueError("parameters['spins'] field must be present.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) == 0
        or any(not isinstance(name, str) for name in parameters['spins'])
    ):
        raise ValueError("parameters['spins'] must be a nonempty list of character strings.")
    if 'npts' not in parameters:
        raise ValueError("parameters['npts'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['npts']).dtype, np.number)
        or not np.isrealobj(parameters['npts'])
        or not (np.ndim(parameters['npts']) <= 1)
        or np.any(np.asarray(parameters['npts']) < 1)
        or np.any(np.mod(parameters['npts'], 1) != 0)
    ):
        raise ValueError("parameters['npts'] must be a vector of positive integers.")
    if 'rho0' not in parameters:
        raise ValueError("parameters['rho0'] field must be present.")
    if not isnumeric(parameters['rho0']):
        raise ValueError("parameters['rho0'] must be numeric.")
    if 'coil_st' not in parameters:
        raise ValueError("parameters['coil_st'] field must be present.")
    if not isinstance(parameters['coil_st'], list):
        raise ValueError("parameters['coil_st'] must be a list.")
    if 'dec_time' not in parameters:
        raise ValueError("sequence duration must be specfied in parameters['dec_time'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['dec_time']).dtype, np.number)
        or not np.isrealobj(parameters['dec_time'])
        or not (np.size(parameters['dec_time']) == 1)
        or np.asarray(parameters['dec_time']) <= 0
    ):
        raise ValueError("parameters['dec_time'] must be a positive real number.")
    if 'npulses' not in parameters:
        raise ValueError("number of pi pulses must be specfied in parameters['npulses'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['npulses']).dtype, np.number)
        or not np.isrealobj(parameters['npulses'])
        or not (np.size(parameters['npulses']) == 1)
        or np.asarray(parameters['npulses']) < 1
        or np.mod(parameters['npulses'], 1) != 0
    ):
        raise ValueError("parameters['npulses'] must be a positive real integer.")
