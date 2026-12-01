"""
Diffusion weighted 3D echo planar imaging pulse sequence.

Syntax:

    fid = epi_3d(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F. Parameters:

    parameters['image_size']    - number of points in each dimension of
                                  the resulting image

    parameters['ss_grad_amp']   - the amplitude of slice selection
                                  gradient, T/m

    parameters['pe_grad_amp']   - phase encoding gradient amplitude, T/m

    parameters['pe_grad_dur']   - phase encoding gradient duration, s

    parameters['ro_grad_amp']   - readout gradient amplitude, T/m

    parameters['ro_grad_dur']   - readout gradient duration, s

    parameters['diff_g_amp']    - [optional] a vector of diffusion gra-
                                  dient pair amplitudes in X,Y (T/m) to
                                  be active during the echo time

    parameters['t_echo']        - echo time after slice selection, seconds

Outputs:

    fid - k-space representation of the image

Translated from epi_3d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ahmed.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=epi_3d.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import matplotlib.pyplot as plt

from spintropy import (
    report,
    hdot,
    operator,
    state,
    step,
    evolution,
    propagator,
    shaped_pulse_af,
    fpl2phan,
    volplot,
    kfigure,
    ktitle,
)
from spintropy.kernel.backend import get_backend, to_gpu, to_cpu


def epi_3d(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Diffusion weighted 3D echo planar imaging pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Assemble the background
    B = H + F + 1j * R + 1j * K

    # Make pulse operators
    Hx = operator(spin_system, 'Lx', '1H')
    Hy = operator(spin_system, 'Ly', '1H')
    npts_prod = int(np.prod(parameters['npts']))
    Hx = sps.kron(sps.eye(npts_prod, format='csc'), Hx)
    Hy = sps.kron(sps.eye(npts_prod, format='csc'), Hy)

    # Apply the slice selection pulse
    rho, _, _ = shaped_pulse_af(
        spin_system,
        B + parameters['ss_grad_amp'] * G[0],
        Hx,
        Hy,
        parameters['rho0'],
        parameters['rf_frq_list'],
        parameters['rf_amp_list'],
        parameters['rf_dur_list'],
        parameters['rf_phi'],
        2,
        'expv',
    )

    # Run the rollback gradient
    rho = evolution(
        spin_system,
        B - parameters['ss_grad_amp'] * G[0],
        None,
        rho,
        np.sum(parameters['rf_dur_list']) / 2,
        1,
        'final',
    )

    # Optional diffusion gradient
    if 'diff_g_amp' in parameters:
        # Evolve for the echo time in the presence of diffusion gradient
        rho = step(
            spin_system,
            B
            + parameters['diff_g_amp'][0] * G[0]
            + parameters['diff_g_amp'][1] * G[1]
            + parameters['diff_g_amp'][2] * G[2],
            rho,
            parameters['t_echo'],
        )

    else:
        # Simply evolve for the echo time
        rho = evolution(
            spin_system,
            B,
            None,
            rho,
            parameters['t_echo'],
            1,
            'final',
        )

    # Apply an ideal 180-degree pulse
    rho = step(spin_system, Hy, rho, np.pi)

    # Optional diffusion gradient
    if 'diff_g_amp' in parameters:
        # Evolve for the echo time in the presence of diffusion gradient
        rho = step(
            spin_system,
            B
            + parameters['diff_g_amp'][0] * G[0]
            + parameters['diff_g_amp'][1] * G[1]
            + parameters['diff_g_amp'][2] * G[2],
            rho,
            parameters['t_echo'],
        )

    else:
        # Simply evolve for the echo time
        rho = evolution(
            spin_system,
            B,
            None,
            rho,
            parameters['t_echo'],
            1,
            'final',
        )

    # Project out Hx+1i*Hy in every voxel
    mri_slice = fpl2phan(rho, state(spin_system, 'L+', '1H'), parameters['npts'])

    # Get sample dimension information
    dims = np.zeros(6)
    dims[[0, 2, 4]] = -np.asarray(parameters['dims']) / 2
    dims[[1, 3, 5]] = +np.asarray(parameters['dims']) / 2

    # Draw the slice in three dimensions, its modulus gathered for the plot
    kfigure()
    # DIV: d7f1cedae4d66260cc1baa
    volplot(to_cpu(np.abs(mri_slice)), dims)
    ktitle('after slice sel. and echo')
    plt.draw()

    # Preroll both gradients together for the duration of the shorter prephaser
    rho = evolution(
        spin_system,
        B - parameters['pe_grad_amp'] * G[1] - parameters['ro_grad_amp'] * G[2],
        None,
        rho,
        min(parameters['pe_grad_dur'], parameters['ro_grad_dur']) / 2,
        1,
        'final',
    )

    # Finish the longer prephaser on its own
    if parameters['pe_grad_dur'] > parameters['ro_grad_dur']:
        # Evolution under the remaining G{2} duration
        rho = evolution(
            spin_system,
            B - parameters['pe_grad_amp'] * G[1],
            None,
            rho,
            (parameters['pe_grad_dur'] - parameters['ro_grad_dur']) / 2,
            1,
            'final',
        )

    elif parameters['ro_grad_dur'] > parameters['pe_grad_dur']:
        # Evolution under the remaining G{3} duration
        rho = evolution(
            spin_system,
            B - parameters['ro_grad_amp'] * G[2],
            None,
            rho,
            (parameters['ro_grad_dur'] - parameters['pe_grad_dur']) / 2,
            1,
            'final',
        )

    # Precompute propagators
    image_size = parameters['image_size']
    P_ro_p = propagator(
        spin_system, B + parameters['ro_grad_amp'] * G[2], parameters['ro_grad_dur'] / (image_size[1] - 1)
    )
    P_ro_m = propagator(
        spin_system, B - parameters['ro_grad_amp'] * G[2], parameters['ro_grad_dur'] / (image_size[1] - 1)
    )
    P_pe_p = propagator(
        spin_system, B + parameters['pe_grad_amp'] * G[1], parameters['pe_grad_dur'] / (image_size[0] - 1)
    )

    # Move to GPU if necessary
    if 'gpu' in spin_system['sys']['enable']:
        # Upload relevant objects
        rho = to_gpu(rho)
        P_ro_p = to_gpu(P_ro_p)
        P_ro_m = to_gpu(P_ro_m)
        P_pe_p = to_gpu(P_pe_p)
        coil = to_gpu(parameters['coil'].reshape(-1, 1))

        # Preallocate k-space image
        fid = get_backend().xp.zeros(image_size, dtype=complex)

        # Inform the user
        report(spin_system, 'running the EPI loop on GPU...')

    else:
        # Preallocate k-space image
        fid = np.zeros(image_size, dtype=complex)

        # Get the coil
        # DIV: bc9be46baca95fd923467a
        coil = parameters['coil'].reshape(-1, 1)

        # Inform the user
        report(spin_system, 'running the EPI loop on CPU...')

    # Phase encoding loop
    for n in range(image_size[0]):
        # Inform the user
        report(spin_system, f'phase encoding rung {n + 1}/{image_size[0]}')

        # Determine readout gradient sign
        ro_grad_sign = 2 * ((n + 1) % 2) - 1

        # Readout loop
        for k in range(image_size[1]):
            # Detect under readout gradient
            if ro_grad_sign > 0:
                fid[n, k] = hdot(coil, rho)
                rho = P_ro_p @ rho
            else:
                rho = P_ro_m @ rho
                fid[n, image_size[1] - k - 1] = hdot(coil, rho)

        # Propagate under encoding gradient
        rho = P_pe_p @ rho

    # Retrieve the fid
    fid = to_cpu(fid)

    return fid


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
        if not _is_numeric_matrix(mat):
            raise ValueError('H, R, K, F arguments must be matrices.')
    if not (H.shape == R.shape == K.shape == F.shape):
        raise ValueError('H, R, K, F matrices must have the same dimension.')
    if not isinstance(G, list) or len(G) < 3:
        raise ValueError('the G argument must be a cell array with at least three gradient operators.')
    for grad_op in [G[0], G[1], G[2]]:
        if not _is_numeric_matrix(grad_op):
            raise ValueError('gradient operators must be numeric matrices.')
    for grad_op in [G[0], G[1], G[2]]:
        if not np.all(np.shape(grad_op) == np.shape(H)):
            raise ValueError('gradient operators must have the same dimension as H.')
    if 'rho0' not in parameters:
        raise ValueError('parameters["rho0"] field must be present.')
    if (
        not (isinstance(parameters['rho0'], np.ndarray) or sps.issparse(parameters['rho0']))
        or not (
            np.ndim(parameters['rho0']) == 1
            or (np.ndim(parameters['rho0']) == 2 and np.shape(parameters['rho0'])[1] == 1)
        )
        or np.shape(parameters['rho0'])[0] != np.shape(H)[0]
    ):
        raise ValueError('parameters["rho0"] must be a state vector of the same dimension as H.')
    if 'coil' not in parameters:
        raise ValueError('parameters["coil"] field must be present.')
    if (
        not (isinstance(parameters['coil'], np.ndarray) or sps.issparse(parameters['coil']))
        or not (
            np.ndim(parameters['coil']) == 1
            or (np.ndim(parameters['coil']) == 2 and np.shape(parameters['coil'])[1] == 1)
        )
        or np.shape(parameters['coil'])[0] != np.shape(H)[0]
    ):
        raise ValueError('parameters["coil"] must be a state vector of the same dimension as H.')
    if 'npts' not in parameters:
        raise ValueError('parameters["npts"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['npts']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['npts']))
        or np.ndim(np.asarray(parameters['npts'])) > 1
        or np.size(parameters['npts']) != 3
        or np.any(np.logical_not(np.isfinite(np.asarray(parameters['npts']))))
        or np.any(np.asarray(parameters['npts']) < 1)
        or np.any(np.mod(np.asarray(parameters['npts']), 1) != 0)
    ):
        raise ValueError('parameters["npts"] must be a vector of three finite positive real integers.')
    if 'dims' not in parameters:
        raise ValueError('parameters["dims"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['dims']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['dims']))
        or np.ndim(np.asarray(parameters['dims'])) > 1
        or np.size(parameters['dims']) != 3
        or np.any(np.logical_not(np.isfinite(np.asarray(parameters['dims']))))
        or np.any(np.asarray(parameters['dims']) <= 0)
    ):
        raise ValueError('parameters["dims"] must be a vector with three finite positive real numbers.')
    if 'image_size' not in parameters:
        raise ValueError('parameters["image_size"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['image_size']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['image_size']))
        or np.ndim(np.asarray(parameters['image_size'])) > 1
        or np.size(parameters['image_size']) != 2
        or np.any(np.logical_not(np.isfinite(np.asarray(parameters['image_size']))))
        or np.any(np.asarray(parameters['image_size']) < 2)
        or np.any(np.mod(np.asarray(parameters['image_size']), 1) != 0)
    ):
        raise ValueError('parameters["image_size"] must be a vector of two finite real integers greater than one.')
    if 'rf_frq_list' not in parameters:
        raise ValueError('parameters["rf_frq_list"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['rf_frq_list']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['rf_frq_list']))
        or np.ndim(np.asarray(parameters['rf_frq_list'])) > 1
        or np.any(np.logical_not(np.isfinite(np.asarray(parameters['rf_frq_list']))))
    ):
        raise ValueError('parameters["rf_frq_list"] must be a finite real vector.')
    if 'rf_amp_list' not in parameters:
        raise ValueError('parameters["rf_amp_list"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['rf_amp_list']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['rf_amp_list']))
        or np.ndim(np.asarray(parameters['rf_amp_list'])) > 1
        or np.any(np.logical_not(np.isfinite(np.asarray(parameters['rf_amp_list']))))
    ):
        raise ValueError('parameters["rf_amp_list"] must be a finite real vector.')
    if 'rf_dur_list' not in parameters:
        raise ValueError('parameters["rf_dur_list"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['rf_dur_list']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['rf_dur_list']))
        or np.ndim(np.asarray(parameters['rf_dur_list'])) > 1
        or np.any(np.logical_not(np.isfinite(np.asarray(parameters['rf_dur_list']))))
        or np.any(np.asarray(parameters['rf_dur_list']) <= 0)
    ):
        raise ValueError('parameters["rf_dur_list"] must be a finite positive real vector.')
    if 'rf_phi' not in parameters:
        raise ValueError('parameters["rf_phi"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['rf_phi']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['rf_phi']))
        or np.size(parameters['rf_phi']) != 1
        or not np.isfinite(parameters['rf_phi'])
    ):
        raise ValueError('parameters["rf_phi"] must be a finite real scalar.')
    if np.size(parameters['rf_frq_list']) != np.size(parameters['rf_amp_list']) or np.size(
        parameters['rf_amp_list']
    ) != np.size(parameters['rf_dur_list']):
        raise ValueError(
            'parameters["rf_frq_list"], parameters["rf_amp_list"], and parameters["rf_dur_list"] '
            'must have the same number of elements.'
        )
    if 't_echo' not in parameters:
        raise ValueError('echo time must be specified in parameters["t_echo"] field.')
    if (
        not np.issubdtype(np.asarray(parameters['t_echo']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['t_echo']))
        or np.size(parameters['t_echo']) != 1
        or not np.isfinite(parameters['t_echo'])
        or parameters['t_echo'] <= 0
    ):
        raise ValueError('parameters["t_echo"] must be a finite positive real scalar.')
    if 'ro_grad_dur' not in parameters:
        raise ValueError(
            'the frequency encoding gradient duration must be specified in parameters["ro_grad_dur"] field.'
        )
    if (
        not np.issubdtype(np.asarray(parameters['ro_grad_dur']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['ro_grad_dur']))
        or np.size(parameters['ro_grad_dur']) != 1
        or not np.isfinite(parameters['ro_grad_dur'])
        or parameters['ro_grad_dur'] <= 0
    ):
        raise ValueError('parameters["ro_grad_dur"] must be a finite positive real scalar.')
    if 'pe_grad_dur' not in parameters:
        raise ValueError('the phase encoding gradient duration must be specified in parameters["pe_grad_dur"] field.')
    if (
        not np.issubdtype(np.asarray(parameters['pe_grad_dur']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['pe_grad_dur']))
        or np.size(parameters['pe_grad_dur']) != 1
        or not np.isfinite(parameters['pe_grad_dur'])
        or parameters['pe_grad_dur'] <= 0
    ):
        raise ValueError('parameters["pe_grad_dur"] must be a finite positive real scalar.')
    if 'ro_grad_amp' not in parameters:
        raise ValueError('readout gradient amplitude must be specified in parameters["ro_grad_amp"] field.')
    if (
        not np.issubdtype(np.asarray(parameters['ro_grad_amp']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['ro_grad_amp']))
        or np.size(parameters['ro_grad_amp']) != 1
        or not np.isfinite(parameters['ro_grad_amp'])
    ):
        raise ValueError('parameters["ro_grad_amp"] must be a finite real scalar.')
    if 'pe_grad_amp' not in parameters:
        raise ValueError('phase encoding gradient amplitude must be specified in parameters["pe_grad_amp"] field.')
    if (
        not np.issubdtype(np.asarray(parameters['pe_grad_amp']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['pe_grad_amp']))
        or np.size(parameters['pe_grad_amp']) != 1
        or not np.isfinite(parameters['pe_grad_amp'])
    ):
        raise ValueError('parameters["pe_grad_amp"] must be a finite real scalar.')
    if 'ss_grad_amp' not in parameters:
        raise ValueError('slice selection gradient amplitude must be specified in parameters["ss_grad_amp"] field.')
    if (
        not np.issubdtype(np.asarray(parameters['ss_grad_amp']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['ss_grad_amp']))
        or np.size(parameters['ss_grad_amp']) != 1
        or not np.isfinite(parameters['ss_grad_amp'])
    ):
        raise ValueError('parameters["ss_grad_amp"] must be a finite real scalar.')
    if 'diff_g_amp' in parameters and (
        not np.issubdtype(np.asarray(parameters['diff_g_amp']).dtype, np.number)
        or not np.isrealobj(np.asarray(parameters['diff_g_amp']))
        or np.ndim(np.asarray(parameters['diff_g_amp'])) > 1
        or np.size(parameters['diff_g_amp']) != 3
        or np.any(np.logical_not(np.isfinite(np.asarray(parameters['diff_g_amp']))))
    ):
        raise ValueError('parameters["diff_g_amp"] must be a vector with three finite real numbers.')


def _is_numeric_matrix(a: object) -> bool:
    """True for a numeric matrix: a scalar, a sparse matrix or an array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: e5ff7b21881d134dc739e7
    if hasattr(a, 'isnumeric') and hasattr(a, 'ismatrix'):
        return bool(a.isnumeric()) and bool(a.ismatrix())

    # Sparse matrices are numeric and are always two-dimensional
    if sps.issparse(a):
        return bool(np.issubdtype(a.dtype, np.number))

    # Numeric scalars count as matrices, strings and booleans do not
    if np.isscalar(a):
        return not isinstance(a, (str, bytes, bool, np.bool_))

    # Dense arrays must carry a numeric dtype and at most two dimensions
    return isinstance(a, np.ndarray) and bool(np.issubdtype(a.dtype, np.number)) and a.ndim <= 2
