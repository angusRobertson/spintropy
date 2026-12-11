"""
Pulse sequence of the Fokker-Planck route in mas_fplanck_slices: adds the
same transverse RF operator at every Fokker-Planck rotor collocation point,
propagates the single-crystal phase state for one rotor period, and returns
the normalised signal.

The example cannot hold this function itself. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it
has no importable qualified name, and singlerot() hands its pulse se-
quence to parfor(), which pickles it by name, on the serial path too.

Syntax:

    signal = fp_signal(spin_system, parameters, generator, R, K)

Parameters:

    spin_system            - Spinach spin system object, not used

    parameters['rf_amp']   - RF amplitude, rad/s

    parameters['rf_op']    - RF operator in the spin space

    parameters['spc_dim']  - number of rotor phase collocation
                             points, supplied by singlerot()

    parameters['duration'] - propagation time, seconds, one ro-
                             tor period

    parameters['rho0']     - initial state in the Fokker-Planck
                             space, supplied by singlerot()

    parameters['coil']     - detection state in the Fokker-Planck
                             space, supplied by singlerot()

    parameters['ref_norm'] - normalisation of the signal

    generator              - Fokker-Planck evolution generator,
                             received from singlerot()

    R                      - relaxation superoperator, not used

    K                      - kinetics superoperator, not used

Outputs:

    signal                 - the normalised complex signal at
                             the end of the rotor period

Translated from mas_fplanck_slices.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.linalg import expm


def fp_signal(spin_system, parameters, generator, R, K):
    """Transverse RF at every rotor phase, one rotor period, the normalised signal."""

    # Add the RF operator at every rotor collocation point
    generator = generator + parameters['rf_amp'] * sps.kron(sps.eye(parameters['spc_dim']), parameters['rf_op'])

    # Propagate the single-crystal phase state for one period
    # DIV: d8b2d3fe753021161f59b5
    generator = generator.toarray() if sps.issparse(generator) else np.asarray(generator)
    rho = expm(-1j * generator * parameters['duration']) @ parameters['rho0']

    # Detect and normalise the signal
    # DIV: 25475598247bd3349d41d5
    signal = (parameters['coil'].conj().T @ rho)[0, 0] / parameters['ref_norm']

    return signal
