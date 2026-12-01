"""
Fast spin echo (FSE) pulse sequence.

Syntax:

    mri = fse(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F.

Parameters:

    parameters['pe_grad_amp']   - phase encoding gradient amplitude, T/m

    parameters['ro_grad_amp']   - readout gradient amplitude, T/m

    parameters['pe_grad_dur']   - the duration of the phase encoding
                                  gradient, seconds

    parameters['ro_grad_dur']   - the duration of the readout gradient,
                                  seconds

    parameters['image_size']    - number of points in each dimension of
                                  the resulting image

Outputs:

    mri - MRI image with square sinebell apodisation.

Translated from fse.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fse.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, step, krylov, apodisation


def fse(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Fast spin echo (FSE) pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Assemble the background
    B = H + F + 1j * R + 1j * K

    # Make pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)

    # Apply 90-degree pulse
    rho = step(spin_system, Ly, parameters['rho0'], np.pi / 2)

    # Move to left edge of k-space
    rho = step(spin_system, B + parameters['ro_grad_amp'] * G[1], rho, parameters['ro_grad_dur'] / 2)

    # Preallocate k-space image
    # BUG: e7321446805235aa38089f
    image_size = parameters['image_size']
    fid = np.zeros(image_size, dtype=complex)

    # Phase encoding gradient amplitudes
    pe_grad_amps = np.linspace(-parameters['pe_grad_amp'], parameters['pe_grad_amp'], image_size[0])

    # Get readout timing
    timestep_val = parameters['ro_grad_dur'] / (image_size[1] - 1)

    # Phase encoding loop
    for n in range(image_size[0]):
        # 180-degree pulse
        rho = step(spin_system, Ly, rho, np.pi)

        # Kick up the k-space
        rho = step(spin_system, B + pe_grad_amps[n] * G[0], rho, parameters['pe_grad_dur'])

        # Get trajectory using Krylov propagation
        rho_stack = krylov(
            spin_system,
            B + parameters['ro_grad_amp'] * G[1],
            parameters['coil'],
            rho,
            timestep_val,
            image_size[1] - 1,
            'trajectory',
        )
        rho = rho_stack[:, -1]
        fid[n, :] = (parameters['coil'].conj().T @ rho_stack).conj().flatten()

        # Kick down the k-space
        rho = step(spin_system, B - pe_grad_amps[n] * G[0], rho, parameters['pe_grad_dur'])

    # Apodisation
    fid = apodisation(spin_system, fid, [['sqsin'], ['sqsin']])

    # Fourier transform
    mri = -np.real(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(fid)), axes=1))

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
    if not isinstance(G, list) or len(G) < 2:
        raise ValueError('the G argument must be a list with at least two gradient operators.')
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
