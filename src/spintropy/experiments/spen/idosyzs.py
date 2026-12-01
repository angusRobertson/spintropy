"""
A simplified model sequence of the ZS iDOSY pulse sequence.

Syntax:

    inten = idosyzs(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G and F.

Parameters:

    parameters['rho0']           - initial state

    parameters['coil']           - detection state

    parameters['spins']          - nuclei on which the sequence runs

    parameters['g_amp']          - gradient amplitude for diffusion
                                   encoding (T/m)

    parameters['sel_g_amp']      - gradient amplitude during the
                                   selective pulse (T/m)

    parameters['rf_phi']         - phase of the inversion pulse (rad/s)

    parameters['delta_big']      - length of the diffusion delay (s)

    parameters['delta_sml']      - pulse width of the gradient for
                                   diffusion encoding (s)

    parameters['rf_dur']         - length of the selective 180
                                   degree pulse (s)

    parameters['filename']       - a character string specifying the
                                   pulse shape

    parameters['pulse_npoints']  - number of points in the soft pulse

    parameters['diff']           - diffusion constant (m^2/s)

Outputs:

    inten  - the absolute value of the first point in
             the free induction decay; this number is
             proportional to the integral of the real
             part of the correctly phased spectrum

Translated from idosyzs.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    gareth.morris@manchester.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=idosyzs.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, step, evolution, coherence, report, read_wave, polar2cartesian, shaped_pulse_xy, num2str
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


def idosyzs(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Simplified model sequence of the ZS iDOSY pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, F, G)

    # Compose Liouvillian
    L = H + F + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)
    Lx = sps.kron(sps.eye(npts_prod, format='csc'), (Lp + Lp.conj().T) / 2)

    # Diffusion time evolution delay
    delta = parameters['delta_big'] - parameters['delta_sml'] - parameters['rf_dur']

    # Shaped pulse setup
    amps, phases, _, _, scaling_factor = read_wave(parameters['filename'], parameters['pulse_npoints'])
    time_grid = parameters['rf_dur'] * np.ones(parameters['pulse_npoints']) / parameters['pulse_npoints']

    # Gradient amplitudes for the gradient during the selective pulse
    gradient_amplitudes = parameters['sel_g_amp'] * np.ones(parameters['pulse_npoints'])

    # Calculate the maximum RF field strength and calibrate the amplitude of
    # the soft pulse (this calibration is the same as in BRUKER TopSpin)
    gamma_B1 = parameters['rf_phi'] / parameters['rf_dur']
    gamma_B1_max = gamma_B1 / scaling_factor
    amps = gamma_B1_max * amps

    # Pulse transformation from (amplitude, phase) to (X,Y)
    Cx, Cy, _, _, _, _, _, _ = polar2cartesian(amps, phases)

    # Apply the first pulse
    rho = step(spin_system, Ly, parameters['rho0'], np.pi / 2)

    # Select coherence -1
    rho = coherence(spin_system, rho, [[parameters['spins'][0], -1]])

    # Evolve under the first positive gradient
    rho = evolution(spin_system, L + parameters['g_amp'] * G[0], None, rho, parameters['delta_sml'], 1, 'final')

    # Run the diffusion time evolution
    rho = evolution(spin_system, L, None, rho, delta, 1, 'final')

    # Execution of the 180 degree shaped pulse
    rho, _, _ = shaped_pulse_xy(
        spin_system, L, [Lx, Ly, G[0]], [Cx, Cy, +gradient_amplitudes], time_grid, rho, 'expv-pwc'
    )

    # Select coherence +1
    rho = coherence(spin_system, rho, [[parameters['spins'][0], +1]])

    # Evolve under second positive gradient
    rho = evolution(spin_system, L + parameters['g_amp'] * G[0], None, rho, parameters['delta_sml'], 1, 'final')

    # Evolve under delay to obtain complete refocus of the signal
    rho = step(spin_system, L, rho, delta)

    # The coil follows the state onto the device, and only the intensity is gathered
    # DIV: 6fc688355d12ea20d9cf09
    coil = to_gpu(parameters['coil']) if is_gpu(rho) else parameters['coil']

    # Intensity is the first point in the FID
    # KEEP: 98e6398cc1bc092ef8f84a
    inten = np.asarray(to_cpu(np.abs(coil.conj().T @ rho))).squeeze()

    # Inform the user
    report(
        spin_system,
        'the scaling factor is '
        + num2str(scaling_factor)
        + ', the gamma B1 max is '
        + num2str(gamma_B1_max / (2 * np.pi))
        + ' Hz ',
    )

    return inten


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
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available for sphten-liouv formalism.')
    for mat in [H, R, K, F]:
        if not _is_numeric_matrix(mat):
            raise ValueError('H, R, K and F arguments must be matrices.')
    if not (np.shape(H) == np.shape(R) == np.shape(K) == np.shape(F)):
        raise ValueError('H, R, K and F matrices must have the same dimension.')
    if not isinstance(G, list):
        raise ValueError('the G must be a 1x3 cell array.')
    if 'rho0' not in parameters:
        raise ValueError('the initial state should be specified in parameters["rho0"] variable.')
    if 'coil' not in parameters:
        raise ValueError('the detection state should be specified in parameters["coil"] variable.')
    if 'dims' not in parameters:
        raise ValueError('sample dimension should be specified in parameters["dims"] variable.')
    elif np.size(parameters['dims']) != 1:
        raise ValueError('parameters["dims"] array should have exactly one element.')
    if 'npts' not in parameters:
        raise ValueError('number of spin packets should be specified in parameters["npts"] variable.')
    elif np.size(parameters['npts']) != 1:
        raise ValueError('parameters["npts"] array should have exactly one element.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 1:
        raise ValueError('parameters["spins"] cell array should have exactly one element.')
    if 'filename' not in parameters:
        raise ValueError('the pulse shape should be specified in parameters["filename"] variable.')
    elif not isinstance(parameters['filename'], str):
        raise ValueError('parameters["filename"] must be a character string.')
    if 'pulse_npoints' not in parameters:
        raise ValueError('soft pulse point count should be specified in parameters["pulse_npoints"] variable.')
    elif np.size(parameters['pulse_npoints']) != 1:
        raise ValueError('parameters["pulse_npoints"] array should have exactly one element.')
    if 'diff' not in parameters:
        raise ValueError('the diffusion coefficient should be specified in parameters["diff"] variable.')
    elif np.size(parameters['diff']) != 1:
        raise ValueError('parameters["diff"] array should have exactly one element.')
    if 'g_amp' not in parameters:
        raise ValueError('the gradient amplitude should be specified in parameters["g_amp"] variable.')
    elif np.size(parameters['g_amp']) != 1:
        raise ValueError('parameters["g_amp"] array should have exactly one element.')
    if 'sel_g_amp' not in parameters:
        raise ValueError(
            'the amplitude of the gradient during the selective 180 degree pulse '
            'should be specified in parameters["sel_g_amp"] variable.'
        )
    elif np.size(parameters['sel_g_amp']) != 1:
        raise ValueError('parameters["sel_g_amp"] array should have exactly one element.')
    if 'rf_dur' not in parameters:
        raise ValueError('the length of the selective 180 pulse should be specified in parameters["rf_dur"] variable.')
    elif np.size(parameters['rf_dur']) != 1:
        raise ValueError('parameters["rf_dur"] array should have exactly one element.')
    if 'rf_phi' not in parameters:
        raise ValueError('the phase of the selective pulse has to be specified in parameters["rf_phi"] variable.')
    elif np.size(parameters['rf_phi']) != 1:
        raise ValueError('parameters["rf_phi"] array should have exactly one element.')
    if 'delta_big' not in parameters:
        raise ValueError('the diffusion delay should be specified in parameters["delta_big"] variable.')
    elif np.size(parameters['delta_big']) != 1:
        raise ValueError('parameters["delta_big"] array should have exactly one element.')
    if 'delta_sml' not in parameters:
        raise ValueError('the gradient pulse width should be specified in parameters["delta_sml"] variable.')
    elif np.size(parameters['delta_sml']) != 1:
        raise ValueError('parameters["delta_sml"] array should have exactly one element.')
    if np.asarray(parameters['delta_big']) <= np.asarray(parameters['delta_sml']) + np.asarray(parameters['rf_dur']):
        raise ValueError('parameters["delta_big"] must exceed parameters["delta_sml"]+parameters["rf_dur"].')


def _is_numeric_matrix(value: object) -> bool:
    """True for a numeric scalar, sparse matrix or array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: edf62b79d014215a39aebe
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
