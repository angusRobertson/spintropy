"""
2D imaging sequence with spiral sampling of the k-space.

Syntax:

    mri = spiral(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F.

Parameters:

    parameters['t_echo']     - echo time, seconds

    parameters['spiral_frq'] - angular frequency of the spiral, rad/s

    parameters['spiral_dur'] - duration of the spiral, seconds

    parameters['grad_amp']   - gradient amplitude at the end
                               of the spiral, T/m

Outputs:

    mri - MRI image with square sinebell apodisation

Prior to being Fourier transformed, the spiral is resampled onto
a suitable square k-space grid - change the sequence to output
spiral_kx, spiral_ky and spiral_z variables if you plan to
process the data in a different way.

Translated from spiral.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spiral.m

"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sps
import scipy.interpolate as spi
import matplotlib.pyplot as plt

from spintropy import report, operator, step, evolution, apodisation, kfigure, num2str, spin, kxlabel, kylabel
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


def spiral(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """2D imaging with spiral k-space sampling."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Compose Liouvillian
    L = H + F + 1j * R + 1j * K

    # Make pulse operators
    Hp = operator(spin_system, 'L+', '1H')
    npts_prod = int(np.prod(parameters['npts']))
    Hy = sps.kron(sps.eye(npts_prod, format='csc'), (Hp - Hp.conj().T) / 2j)

    # Apply 90-degree pulse
    rho = step(spin_system, Hy, parameters['rho0'], np.pi / 2)

    # Evolve for the echo time
    rho = evolution(spin_system, L, None, rho, parameters['t_echo'], 1, 'final')

    # Apply 180-degree pulse
    rho = step(spin_system, Hy, rho, np.pi)

    # Evolve for the echo time
    rho = evolution(spin_system, L, None, rho, parameters['t_echo'], 1, 'final')

    # Densify state vector for propagation loop
    if sps.issparse(rho):
        rho = rho.toarray()
    rho = np.asarray(rho, dtype=complex)

    # Build the spiral
    time_grid = np.arange(parameters['spiral_npts']) * (parameters['spiral_dur'] / parameters['spiral_npts'])
    spiral_x = (
        time_grid * (parameters['grad_amp'] / parameters['spiral_dur']) * np.cos(parameters['spiral_frq'] * time_grid)
    )
    spiral_y = (
        time_grid * (parameters['grad_amp'] / parameters['spiral_dur']) * np.sin(parameters['spiral_frq'] * time_grid)
    )

    # Get the time step
    time_step = parameters['spiral_dur'] / parameters['spiral_npts']

    # Accumulate the k-space trajectory in cycles per metre
    _, gam, _ = spin(parameters['spins'][0])
    spiral_kx = (gam / (2 * np.pi)) * time_step * np.concatenate(([0.0], np.cumsum(spiral_x[:-1])))
    spiral_ky = (gam / (2 * np.pi)) * time_step * np.concatenate(([0.0], np.cumsum(spiral_y[:-1])))

    # Report the sampling spiral to the user
    # DIV: db89f7ee16cdced173aef8
    kfigure()
    plt.plot(spiral_kx, spiral_ky, 'b-')
    plt.title('$k$-space sampling spiral')
    kxlabel('$k_x$, cycles per metre')
    kylabel('$k_y$, cycles per metre')
    plt.grid(True)
    plt.axis('equal')
    plt.draw()

    # Preallocate the spiral trajectory array
    spiral_z = np.zeros(parameters['spiral_npts'], dtype=complex)

    # Get the coil for the trajectory points
    coil = parameters['coil']

    # Start feedback timer
    feedback = time.time()

    # Propagate through the spiral
    for n in range(parameters['spiral_npts']):
        # The coil follows the state onto the device once
        # DIV: 75e4b0939ebc1fc8aaab88
        if is_gpu(rho):
            coil = to_gpu(coil)

        # Record trajectory point, gathering only the point
        spiral_z[n] = np.asarray(to_cpu(coil.conj().T @ rho)).ravel()[0]

        # Take a step forward
        rho = step(spin_system, L + spiral_x[n] * G[0] + spiral_y[n] * G[1], rho, time_step)

        # Inform the user
        if (n == parameters['spiral_npts'] - 1) or (time.time() - feedback > 1):
            report(
                spin_system,
                'spiral trajectory step ' + num2str(n + 1) + '/' + num2str(parameters['spiral_npts']) + '...',
            )
            feedback = time.time()

    # Resample onto square grid
    k_max = np.max(np.hypot(spiral_kx, spiral_ky))
    grid_size = int(np.sqrt(parameters['spiral_npts']) / 2)
    x_grid = np.linspace(-k_max, k_max, grid_size)
    y_grid = np.linspace(-k_max, k_max, grid_size)
    X, Y = np.meshgrid(x_grid, y_grid, indexing='ij')
    sample_points = np.column_stack([spiral_kx, spiral_ky])

    # Average the values of coinciding samples, real and imaginary parts apart, keeping first-appearance order
    _, first_idx, group_idx, group_sizes = np.unique(
        sample_points, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    group_idx = group_idx.ravel()
    appearance_order = np.argsort(first_idx)
    group_real = np.bincount(group_idx, weights=spiral_z.real) / group_sizes
    group_imag = np.bincount(group_idx, weights=spiral_z.imag) / group_sizes
    merged_points = sample_points[first_idx[appearance_order]]
    merged_values = (group_real + 1j * group_imag)[appearance_order]

    # Regrid the merged samples onto the square grid
    fid = spi.griddata(merged_points, merged_values, (X, Y), method='cubic')

    # Replace NaN values with zeros
    fid[np.isnan(fid)] = 0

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
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available in sphten-liouv and zeeman-liouv formalisms.')
    for mat in [H, R, K, F]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R, K, F arguments must be matrices.')
    if not (H.shape == R.shape == K.shape == F.shape):
        raise ValueError('H, R, K, F matrices must have the same dimension.')
    if not isinstance(G, list):
        raise ValueError('the G argument must be a list.')
    if 't_echo' not in parameters:
        raise ValueError('echo time must be specified in parameters["t_echo"] field.')
    if not (np.isreal(parameters['t_echo']) and np.isscalar(parameters['t_echo']) and parameters['t_echo'] > 0):
        raise ValueError('parameters["t_echo"] must be a positive real scalar.')
    if 'spiral_frq' not in parameters:
        raise ValueError('spiral frequency must be specified in parameters["spiral_frq"] field.')
    if not (np.isreal(parameters['spiral_frq']) and np.isscalar(parameters['spiral_frq'])):
        raise ValueError('parameters["spiral_frq"] must be a real scalar.')
    if 'spiral_dur' not in parameters:
        raise ValueError('spiral duration must be specified in parameters["spiral_dur"] field.')
    if not (
        np.isreal(parameters['spiral_dur']) and np.isscalar(parameters['spiral_dur']) and parameters['spiral_dur'] > 0
    ):
        raise ValueError('parameters["spiral_dur"] must be a positive real scalar.')
    if 'grad_amp' not in parameters:
        raise ValueError('gradient amplitude must be specified in parameters["grad_amp"] field.')
    if not (np.isreal(parameters['grad_amp']) and np.isscalar(parameters['grad_amp'])):
        raise ValueError('parameters["grad_amp"] must be a real scalar.')
