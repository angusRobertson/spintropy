"""
3D MRI pulse sequence, with a slice selection stage followed by
phase-encoded acquisition of the slice.

Syntax:

    fid = phase_enc_3d(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F.

Parameters:

    parameters['ss_grad_amp']   - the amplitude of slice selection
                                  gradient, T/m

    parameters['pe_grad_amp']   - phase encoding gradient amplitude, T/m

    parameters['ro_grad_amp']   - readout gradient amplitude, T/m

    parameters['rf_frq_list']   - a vector of RF frequencies at each
                                  pulse slice, Hz

    parameters['rf_amp_list']   - a vector of RF amplitudes at each
                                  pulse slice, rad/s

    parameters['rf_dur_list']   - a vector of pulse slice durations,
                                  seconds

    parameters['rf_phi']        - pulse phase at time zero, radians

    parameters['pe_grad_dur']   - the duration of the phase encoding
                                  gradient, seconds

    parameters['ro_grad_dur']   - the duration of the readout gradient,
                                  seconds

    parameters['image_size']    - number of points in each dimension of
                                  the resulting image

Outputs:

    fid - k-space representation of the image

Translated from phase_enc_3d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ahmed.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=phase_enc_3d.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import matplotlib.pyplot as plt

from spintropy import (
    Opium,
    Polyadic,
    operator,
    state,
    step,
    evolution,
    shaped_pulse_af,
    fpl2phan,
    volplot,
    parfor,
    kfigure,
    ktitle,
)


def _phase_enc_3d_algorithm(n, pe_grad_amps, spin_system, parameters, B, G, F_preroll, F_readout, step_length, nsteps):
    """One phase encoding step."""

    # Run the phase encoding gradient
    rho = evolution(
        spin_system, B + pe_grad_amps[n] * G[1], None, parameters['rho0'], parameters['pe_grad_dur'], 1, 'final'
    )

    # Run the pre-roll gradient
    rho = evolution(spin_system, F_preroll, None, rho, parameters['ro_grad_dur'] / 2, 1, 'final')

    # Detect under the readout gradient
    return evolution(spin_system, F_readout, parameters['coil'], rho, step_length, nsteps, 'observable')


def phase_enc_3d(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """3D MRI pulse sequence with slice selection and phase encoding."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Localise the parameters dict before writing into it
    parameters = dict(parameters)

    # Take the image size as integers, which whole-number floats pass the check as
    image_size = [int(size) for size in parameters['image_size']]

    # Assemble the background
    B = H + F + 1j * R + 1j * K

    # Make pulse operators and kron them up into Fokker-Planck space
    Sx = operator(spin_system, 'Lx', '1H')
    Sy = operator(spin_system, 'Ly', '1H')

    # Make and inflate polyadics
    spc_dim = int(np.prod(parameters['npts']))
    Sx = Polyadic([[Opium(spc_dim, 1), Sx]])
    Sy = Polyadic([[Opium(spc_dim, 1), Sy]])
    if 'polyadic' not in spin_system['sys']['enable']:
        Sx = Sx.inflate()
        Sy = Sy.inflate()

    # Slice selection operator
    L = B + parameters['ss_grad_amp'] * G[0]

    # Apply the slice selection pulse
    parameters['rho0'], _, _ = shaped_pulse_af(
        spin_system,
        L,
        Sx,
        Sy,
        parameters['rho0'],
        parameters['rf_frq_list'],
        parameters['rf_amp_list'],
        parameters['rf_dur_list'],
        parameters['rf_phi'],
        2,
        'expv',
    )

    # Rollback operator
    L = B - parameters['ss_grad_amp'] * G[0]

    # Run the rollback gradient
    parameters['rho0'] = evolution(
        spin_system, L, None, parameters['rho0'], np.sum(parameters['rf_dur_list']) / 2, 1, 'final'
    )

    # Evolve for the echo time
    parameters['rho0'] = evolution(spin_system, B, None, parameters['rho0'], parameters['t_echo'], 1, 'final')

    # Apply 180-degree pulse
    parameters['rho0'] = step(spin_system, Sy, parameters['rho0'], np.pi)

    # Evolve for the echo time
    parameters['rho0'] = evolution(spin_system, B, None, parameters['rho0'], parameters['t_echo'], 1, 'final')

    # Project out Hx+1i*Hy in every voxel
    mri_slice = fpl2phan(parameters['rho0'], state(spin_system, 'L+', '1H'), parameters['npts'])

    # Get sample dimension information
    dims = np.zeros(6)
    dims[[0, 2, 4]] = -np.asarray(parameters['dims']) / 2
    dims[[1, 3, 5]] = +np.asarray(parameters['dims']) / 2

    # Draw the slice in three dimensions
    kfigure()
    volplot(np.abs(mri_slice), dims)
    ktitle('after slice sel. and echo')
    plt.draw()

    # Get phase encoding gradient range
    pe_grad_amps = np.linspace(-parameters['pe_grad_amp'], parameters['pe_grad_amp'], image_size[0])

    # Get k-space sampling parameters
    nsteps = image_size[1] - 1
    step_length = parameters['ro_grad_dur'] / nsteps

    # Preallocate the image
    fid = np.zeros(image_size, dtype=complex)

    # Precompute evolution generators
    F_preroll = B - parameters['ro_grad_amp'] * G[2]
    F_readout = B + parameters['ro_grad_amp'] * G[2]

    # Loop over frequencies
    fid_rows = parfor(
        _phase_enc_3d_algorithm,
        range(image_size[0]),
        (pe_grad_amps, spin_system, parameters, B, G, F_preroll, F_readout, step_length, nsteps),
    )

    # Collect the k-space rows into the image
    for n in range(image_size[0]):
        fid[n, :] = fid_rows[n]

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
    if 'rho0' not in parameters:
        raise ValueError('parameters["rho0"] field must be present.')
    if not (isinstance(parameters['rho0'], np.ndarray) or sps.issparse(parameters['rho0'])):
        raise ValueError('parameters["rho0"] must be numeric.')
    if 'coil' not in parameters:
        raise ValueError('parameters["coil"] field must be present.')
    if not (isinstance(parameters['coil'], np.ndarray) or sps.issparse(parameters['coil'])):
        raise ValueError('parameters["coil"] must be numeric.')
    if 'npts' not in parameters:
        raise ValueError('parameters["npts"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['npts']).dtype, np.number)
        or not np.isrealobj(parameters['npts'])
        or not (np.ndim(parameters['npts']) <= 1)
        or np.any(np.asarray(parameters['npts']) < 1)
        or np.any(np.mod(parameters['npts'], 1) != 0)
    ):
        raise ValueError('parameters["npts"] must be a vector of positive integers.')
    if 'dims' not in parameters:
        raise ValueError('parameters["dims"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['dims']).dtype, np.number)
        or not np.isrealobj(parameters['dims'])
        or not (np.ndim(parameters['dims']) <= 1)
        or np.size(parameters['dims']) != 3
    ):
        raise ValueError('parameters["dims"] must be a vector with three real numbers.')
    if 'image_size' not in parameters:
        raise ValueError('parameters["image_size"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['image_size']).dtype, np.number)
        or not np.isrealobj(parameters['image_size'])
        or not (np.ndim(parameters['image_size']) <= 1)
        or np.size(parameters['image_size']) != 2
        or np.any(np.asarray(parameters['image_size']) < 2)
        or np.any(np.mod(parameters['image_size'], 1) != 0)
    ):
        raise ValueError('parameters["image_size"] must be a vector of two integers greater than one.')
    if 'rf_frq_list' not in parameters:
        raise ValueError('parameters["rf_frq_list"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['rf_frq_list']).dtype, np.number)
        or not np.isrealobj(parameters['rf_frq_list'])
        or not (np.ndim(parameters['rf_frq_list']) <= 1)
    ):
        raise ValueError('parameters["rf_frq_list"] must be a real vector.')
    if 'rf_amp_list' not in parameters:
        raise ValueError('parameters["rf_amp_list"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['rf_amp_list']).dtype, np.number)
        or not np.isrealobj(parameters['rf_amp_list'])
        or not (np.ndim(parameters['rf_amp_list']) <= 1)
    ):
        raise ValueError('parameters["rf_amp_list"] must be a real vector.')
    if 'rf_dur_list' not in parameters:
        raise ValueError('parameters["rf_dur_list"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['rf_dur_list']).dtype, np.number)
        or not np.isrealobj(parameters['rf_dur_list'])
        or not (np.ndim(parameters['rf_dur_list']) <= 1)
        or np.any(np.asarray(parameters['rf_dur_list']) <= 0)
    ):
        raise ValueError('parameters["rf_dur_list"] must be a positive real vector.')
    if 'rf_phi' not in parameters:
        raise ValueError('parameters["rf_phi"] field must be present.')
    if (
        not np.issubdtype(np.asarray(parameters['rf_phi']).dtype, np.number)
        or not np.isrealobj(parameters['rf_phi'])
        or not (np.size(parameters['rf_phi']) == 1)
    ):
        raise ValueError('parameters["rf_phi"] must be a real scalar.')
    if 't_echo' not in parameters:
        raise ValueError('echo time must be specified in parameters["t_echo"] field.')
    if not (np.isreal(parameters['t_echo']) and np.isscalar(parameters['t_echo']) and parameters['t_echo'] > 0):
        raise ValueError('parameters["t_echo"] must be a positive real scalar.')
    if 'ro_grad_dur' not in parameters:
        raise ValueError('readout gradient duration must be specified in parameters["ro_grad_dur"] field.')
    if not (
        np.isreal(parameters['ro_grad_dur'])
        and np.isscalar(parameters['ro_grad_dur'])
        and parameters['ro_grad_dur'] > 0
    ):
        raise ValueError('parameters["ro_grad_dur"] must be a positive real scalar.')
    if 'pe_grad_dur' not in parameters:
        raise ValueError('phase encoding gradient duration must be specified in parameters["pe_grad_dur"] field.')
    if not (
        np.isreal(parameters['pe_grad_dur'])
        and np.isscalar(parameters['pe_grad_dur'])
        and parameters['pe_grad_dur'] > 0
    ):
        raise ValueError('parameters["pe_grad_dur"] must be a positive real scalar.')
    if 'ss_grad_amp' not in parameters:
        raise ValueError('slice selection gradient amplitude must be specified in parameters["ss_grad_amp"] field.')
    if not (np.isreal(parameters['ss_grad_amp']) and np.isscalar(parameters['ss_grad_amp'])):
        raise ValueError('parameters["ss_grad_amp"] must be a real scalar.')
    if 'ro_grad_amp' not in parameters:
        raise ValueError('readout gradient amplitude must be specified in parameters["ro_grad_amp"] field.')
    if not (np.isreal(parameters['ro_grad_amp']) and np.isscalar(parameters['ro_grad_amp'])):
        raise ValueError('parameters["ro_grad_amp"] must be a real scalar.')
    if 'pe_grad_amp' not in parameters:
        raise ValueError('phase encoding gradient amplitude must be specified in parameters["pe_grad_amp"] field.')
    if not (np.isreal(parameters['pe_grad_amp']) and np.isscalar(parameters['pe_grad_amp'])):
        raise ValueError('parameters["pe_grad_amp"] must be a real scalar.')
    if (np.size(parameters['rf_frq_list']) != np.size(parameters['rf_amp_list'])) or (
        np.size(parameters['rf_amp_list']) != np.size(parameters['rf_dur_list'])
    ):
        raise ValueError(
            'parameters["rf_frq_list"], parameters["rf_amp_list"], and parameters["rf_dur_list"] '
            'must have the same number of elements.'
        )


def _is_numeric_matrix(a: object) -> bool:
    """True for a numeric matrix: a scalar, a sparse matrix or an array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: efa650f53c4cbca115eb4b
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
