"""
Diffusion weighted echo planar 2D imaging pulse sequence with
variable diffusion encoding direction.

Syntax:

    mri = epi_2d(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F. Parameters:

    parameters['pe_grad_dur']  - the duration of the phase encoding
                                 gradient (X), seconds

    parameters['ro_grad_dur']  - the duration of the readout
                                 gradient (Y), seconds

    parameters['image_size']   - number of points in each dimension
                                 of the resulting image

    parameters['diff_g_amp']   - [optional] a vector of diffusion
                                 gradient amplitudes in X,Y (T/m)

    parameters['diff_g_dur']   - [optional] the duration of the
                                 diffusion gradient, seconds

Outputs:

    mri - MRI image with square sinebell apodisation.

Translated from epi_2d.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=epi_2d.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, step, evolution, propagator, apodisation


def epi_2d(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Diffusion weighted echo planar 2D imaging pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Assemble the background
    B = H + F + 1j * R + 1j * K

    # Make pulse operators
    Lx = operator(spin_system, 'Lx', parameters['spins'][0])
    Ly = operator(spin_system, 'Ly', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Lx = sps.kron(sps.eye(npts_prod, format='csc'), Lx)
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), Ly)

    # Apply an ideal 90-degree pulse
    rho = step(spin_system, Ly, parameters['rho0'], np.pi / 2)

    # Apply diffusion gradient
    if 'diff_g_amp' in parameters:
        rho = step(
            spin_system,
            B + parameters['diff_g_amp'][0] * G[0] + parameters['diff_g_amp'][1] * G[1],
            rho,
            parameters['diff_g_dur'],
        )

    # Apply an ideal 180-degree pulse
    rho = step(spin_system, Lx, rho, np.pi)

    # Apply diffusion gradient
    if 'diff_g_amp' in parameters:
        rho = step(
            spin_system,
            B + parameters['diff_g_amp'][0] * G[0] + parameters['diff_g_amp'][1] * G[1],
            rho,
            parameters['diff_g_dur'],
        )

    # Preroll both gradients together for the duration of the shorter prephaser
    rho = evolution(
        spin_system,
        B - parameters['pe_grad_amp'] * G[0] - parameters['ro_grad_amp'] * G[1],
        None,
        rho,
        min(parameters['pe_grad_dur'], parameters['ro_grad_dur']) / 2,
        1,
        'final',
    )

    # Finish the longer prephaser on its own
    if parameters['pe_grad_dur'] > parameters['ro_grad_dur']:
        # Evolution under the remaining G{1} duration
        rho = evolution(
            spin_system,
            B - parameters['pe_grad_amp'] * G[0],
            None,
            rho,
            (parameters['pe_grad_dur'] - parameters['ro_grad_dur']) / 2,
            1,
            'final',
        )

    elif parameters['ro_grad_dur'] > parameters['pe_grad_dur']:
        # Evolution under the remaining G{2} duration
        rho = evolution(
            spin_system,
            B - parameters['ro_grad_amp'] * G[1],
            None,
            rho,
            (parameters['ro_grad_dur'] - parameters['pe_grad_dur']) / 2,
            1,
            'final',
        )

    # Densify state vector for propagation loop
    if sps.issparse(rho):
        rho = rho.toarray()
    rho = np.asarray(rho, dtype=complex)

    # Preallocate k-space image
    image_size = parameters['image_size']
    fid = np.zeros(image_size, dtype=complex)

    # Precompute propagators
    P_ro_p = propagator(
        spin_system, B + parameters['ro_grad_amp'] * G[1], parameters['ro_grad_dur'] / (image_size[1] - 1)
    )
    P_ro_m = propagator(
        spin_system, B - parameters['ro_grad_amp'] * G[1], parameters['ro_grad_dur'] / (image_size[1] - 1)
    )
    P_pe_p = propagator(
        spin_system, B + parameters['pe_grad_amp'] * G[0], parameters['pe_grad_dur'] / (image_size[0] - 1)
    )

    # Phase encoding loop
    for n in range(image_size[0]):
        # Determine readout gradient sign, positive on the first rung and alternating
        ro_grad_sign = 2 * ((n + 1) % 2) - 1

        # Readout loop
        for k in range(image_size[1]):
            # Detect under readout gradient
            if ro_grad_sign > 0:
                det = parameters['coil'].conj().T @ rho
                det = det.toarray() if hasattr(det, 'toarray') else np.asarray(det)
                fid[n, k] = det.flat[0]
                rho = P_ro_p @ rho
            else:
                rho = P_ro_m @ rho
                det = parameters['coil'].conj().T @ rho
                det = det.toarray() if hasattr(det, 'toarray') else np.asarray(det)
                fid[n, image_size[1] - k - 1] = det.flat[0]

        # Propagate under encoding gradient
        rho = P_pe_p @ rho

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqsin'], ['sqsin']])

    # Fourier transform
    mri = np.real(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(fid))))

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
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available in sphten-liouv formalism.')
    for mat in [H, R, K, F]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R, K, F arguments must be matrices.')
    if not (H.shape == R.shape == K.shape == F.shape):
        raise ValueError('H, R, K, F matrices must have the same dimension.')
    if not isinstance(G, list):
        raise ValueError('the G argument must be a list.')
    if 'ro_grad_dur' not in parameters:
        raise ValueError(
            'the frequency encoding gradient duration must be specified in parameters["ro_grad_dur"] field.'
        )
    if not (
        np.isreal(parameters['ro_grad_dur'])
        and np.isscalar(parameters['ro_grad_dur'])
        and parameters['ro_grad_dur'] > 0
    ):
        raise ValueError('parameters["ro_grad_dur"] must be a positive real scalar.')
    if 'pe_grad_dur' not in parameters:
        raise ValueError('the phase encoding gradient duration must be specified in parameters["pe_grad_dur"] field.')
    if not (
        np.isreal(parameters['pe_grad_dur'])
        and np.isscalar(parameters['pe_grad_dur'])
        and parameters['pe_grad_dur'] > 0
    ):
        raise ValueError('parameters["pe_grad_dur"] must be a positive real scalar.')
    if 'ro_grad_amp' not in parameters:
        raise ValueError('readout gradient amplitude must be specified in parameters["ro_grad_amp"] field.')
    if not (np.isreal(parameters['ro_grad_amp']) and np.isscalar(parameters['ro_grad_amp'])):
        raise ValueError('parameters["ro_grad_amp"] must be a real scalar.')
    if 'pe_grad_amp' not in parameters:
        raise ValueError('phase encoding gradient amplitude must be specified in parameters["pe_grad_amp"] field.')
    if not (np.isreal(parameters['pe_grad_amp']) and np.isscalar(parameters['pe_grad_amp'])):
        raise ValueError('parameters["pe_grad_amp"] must be a real scalar.')
