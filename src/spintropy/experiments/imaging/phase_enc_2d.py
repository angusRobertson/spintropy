"""
2D phase encoding imaging pulse sequence with optional diffusion
weighting during the echo time.

Syntax:

    mri = phase_enc_2d(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F.

Parameters:

    parameters['t_echo']        - echo time, seconds

    parameters['diff_g_amp']    - [optional] a vector of diffusion gra-
                                  dient pair amplitudes in X,Y (T/m) to
                                  be active during the echo time

    parameters['pe_grad_amp']   - phase encoding gradient amplitude, T/m

    parameters['ro_grad_amp']   - readout gradient amplitude, T/m

    parameters['pe_grad_dur']   - the duration of the phase encoding
                                  gradient, seconds

    parameters['ro_grad_dur']   - the duration of the readout gradient,
                                  seconds

    parameters['image_size']    - number of points in each dimension of
                                  the resulting image

Outputs:

    mri - MRI image with square sinebell apodisation

Translated from phase_enc_2d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=phase_enc_2d.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, step, evolution, apodisation, parfor


def _phase_enc_2d_algorithm(n, pe_grad_amps, spin_system, parameters, B, G, F_preroll, F_readout, step_length, nsteps):
    """One phase encoding step."""

    # Phase encoding gradient
    rho = evolution(
        spin_system, B + pe_grad_amps[n] * G[0], None, parameters['rho0'], parameters['pe_grad_dur'], 1, 'final'
    )

    # Run the pre-roll gradient
    rho = evolution(spin_system, F_preroll, None, rho, step_length / 2, nsteps, 'final')

    # Detect under the readout gradient
    return evolution(spin_system, F_readout, parameters['coil'], rho, step_length, nsteps, 'observable')


def phase_enc_2d(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """2D phase encoding imaging pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Localise the parameters dict before writing into it
    parameters = dict(parameters)

    # Take the image size as integers, which whole-number floats pass the check as
    image_size = [int(size) for size in parameters['image_size']]

    # Assemble the background
    B = H + F + 1j * R + 1j * K

    # Make pulse operators
    Hy = operator(spin_system, 'Ly', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Hy = sps.kron(sps.eye(npts_prod, format='csc'), Hy)

    # Apply ideal 90-degree pulse
    parameters['rho0'] = step(spin_system, Hy, parameters['rho0'], np.pi / 2)

    # Optional diffusion encoding
    if 'diff_g_amp' in parameters:
        # Evolve for the echo time under a diffusion gradient
        parameters['rho0'] = step(
            spin_system,
            B + parameters['diff_g_amp'][0] * G[0] + parameters['diff_g_amp'][1] * G[1],
            parameters['rho0'],
            parameters['t_echo'],
        )
    else:
        # Just evolve for the echo time
        parameters['rho0'] = step(spin_system, B, parameters['rho0'], parameters['t_echo'])

    # Apply 180-degree pulse
    parameters['rho0'] = step(spin_system, Hy, parameters['rho0'], np.pi)

    # Optional diffusion encoding
    if 'diff_g_amp' in parameters:
        # Evolve for the echo time under a diffusion gradient
        parameters['rho0'] = step(
            spin_system,
            B + parameters['diff_g_amp'][0] * G[0] + parameters['diff_g_amp'][1] * G[1],
            parameters['rho0'],
            parameters['t_echo'],
        )
    else:
        # Just evolve for the echo time
        parameters['rho0'] = step(spin_system, B, parameters['rho0'], parameters['t_echo'])

    # Get PE gradient range
    pe_grad_amps = np.linspace(-parameters['pe_grad_amp'], parameters['pe_grad_amp'], image_size[0])

    # Preallocate the image
    fid = np.zeros(image_size, dtype=complex)

    # Precompute timing parameters (constant across iterations)
    nsteps = image_size[1] - 1
    step_length = parameters['ro_grad_dur'] / nsteps

    # Precompute evolution generators
    F_preroll = B - parameters['ro_grad_amp'] * G[1]
    F_readout = B + parameters['ro_grad_amp'] * G[1]

    # Phase encoding loop
    fid_rows = parfor(
        _phase_enc_2d_algorithm,
        range(image_size[0]),
        (pe_grad_amps, spin_system, parameters, B, G, F_preroll, F_readout, step_length, nsteps),
    )

    # Collect the k-space rows into the image
    for n in range(image_size[0]):
        fid[n, :] = fid_rows[n]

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
    if not isinstance(G, list) or len(G) < 2:
        raise ValueError('the G argument must be a list with at least two gradient operators.')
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
    if 'spins' not in parameters:
        raise ValueError("parameters['spins'] field must be present.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) == 0
        or any(not isinstance(name, str) for name in parameters['spins'])
    ):
        raise ValueError("parameters['spins'] must be a nonempty list of character strings.")
    if 'rho0' not in parameters:
        raise ValueError("parameters['rho0'] field must be present.")
    if not np.issubdtype(np.asarray(parameters['rho0']).dtype, np.number):
        raise ValueError("parameters['rho0'] must be numeric.")
    if 'coil' not in parameters:
        raise ValueError("parameters['coil'] field must be present.")
    if not np.issubdtype(np.asarray(parameters['coil']).dtype, np.number):
        raise ValueError("parameters['coil'] must be numeric.")
    if 'image_size' not in parameters:
        raise ValueError("parameters['image_size'] field must be present.")
    if (
        not np.issubdtype(np.asarray(parameters['image_size']).dtype, np.number)
        or not np.isrealobj(parameters['image_size'])
        or not (np.ndim(parameters['image_size']) <= 1)
        or np.size(parameters['image_size']) != 2
        or np.any(np.asarray(parameters['image_size']) < 2)
        or np.any(np.mod(parameters['image_size'], 1) != 0)
    ):
        raise ValueError("parameters['image_size'] must be a vector of two integers greater than one.")
    if 't_echo' not in parameters:
        raise ValueError("echo time must be specified in parameters['t_echo'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['t_echo']).dtype, np.number)
        or not np.isrealobj(parameters['t_echo'])
        or not (np.size(parameters['t_echo']) == 1)
        or np.asarray(parameters['t_echo']) <= 0
    ):
        raise ValueError("parameters['t_echo'] must be a positive real scalar.")
    if 'ro_grad_dur' not in parameters:
        raise ValueError("readout gradient duration must be specified in parameters['ro_grad_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['ro_grad_dur']).dtype, np.number)
        or not np.isrealobj(parameters['ro_grad_dur'])
        or not (np.size(parameters['ro_grad_dur']) == 1)
        or np.asarray(parameters['ro_grad_dur']) <= 0
    ):
        raise ValueError("parameters['ro_grad_dur'] must be a positive real scalar.")
    if 'pe_grad_dur' not in parameters:
        raise ValueError("phase encoding gradient duration must be specified in parameters['pe_grad_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pe_grad_dur']).dtype, np.number)
        or not np.isrealobj(parameters['pe_grad_dur'])
        or not (np.size(parameters['pe_grad_dur']) == 1)
        or np.asarray(parameters['pe_grad_dur']) <= 0
    ):
        raise ValueError("parameters['pe_grad_dur'] must be a positive real scalar.")
    if 'ro_grad_amp' not in parameters:
        raise ValueError("readout gradient amplitude must be specified in parameters['ro_grad_amp'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['ro_grad_amp']).dtype, np.number)
        or not np.isrealobj(parameters['ro_grad_amp'])
        or not (np.size(parameters['ro_grad_amp']) == 1)
    ):
        raise ValueError("parameters['ro_grad_amp'] must be a real scalar.")
    if 'pe_grad_amp' not in parameters:
        raise ValueError("phase encoding gradient amplitude must be specified in parameters['pe_grad_amp'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['pe_grad_amp']).dtype, np.number)
        or not np.isrealobj(parameters['pe_grad_amp'])
        or not (np.size(parameters['pe_grad_amp']) == 1)
    ):
        raise ValueError("parameters['pe_grad_amp'] must be a real scalar.")
    if 'diff_g_amp' in parameters and (
        not (np.issubdtype(np.asarray(parameters['diff_g_amp']).dtype, np.number))
        or not (np.isrealobj(parameters['diff_g_amp']))
        or not (np.ndim(parameters['diff_g_amp']) <= 1)
        or np.size(parameters['diff_g_amp']) != 2
    ):
        raise ValueError("parameters['diff_g_amp'] must be a vector with two real numbers.")
