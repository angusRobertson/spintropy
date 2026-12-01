"""
Checks if a Fokker-Planck state vector has any spatial frequencies
that its spatial grid is dangerously close to misrepresenting due
to insufficient point count. Syntax:

    overwound(rho, spc_dim, spn_dim)

Parameters:

    rho      - Fokker-Planck state vector or a bookshelf
               stack thereof (as columns of a 2D array)

    spc_dim  - spatial dimensions of the Fokker-Planck
               problem, [X, Y, Z]

    spn_dim  - spin dimension of the Fokker-Planck problem

Output:

    figures and diagnostic messages to the console

Note: if you are running spatial dynamics, such as diffusion and
      flow, with finite difference derivative operators, the
      spatial grid point count should be set to several times the
      minimum Nyquist value.

Translated from overwound.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=overwound.m

"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import matplotlib.pyplot as plt
from spintropy import kfigure, kxlabel, kylabel


def overwound(
    rho: np.ndarray,
    spc_dim: Sequence[int | float | np.integer | np.floating] | np.ndarray,
    spn_dim: int | float | np.integer | np.floating,
) -> None:
    """Checks for overwound spatial frequencies in a Fokker-Planck state vector.

    Parameters
    ----------
    rho : numpy.ndarray
        Fokker-Planck state vector (1D or 2D with columns as stack).
    spc_dim : list or array of int or integer-valued float
        Spatial dimensions [X, Y, Z].
    spn_dim : int or integer-valued float
        Spin dimension.
    """

    # Check consistency
    _grumble(rho, spc_dim, spn_dim)

    # Take the grid and spin dimensions as Python integers, which reshape requires
    spc_dim = [int(extent) for extent in np.asarray(spc_dim).ravel()]
    spn_dim = int(spn_dim)

    # Find out the stack size
    if rho.ndim == 1:
        rho = rho.reshape(-1, 1)
    stack_size = rho.shape[1]

    # Fold the state vector: [spn_dim, spc_dim[0], spc_dim[1], spc_dim[2], stack_size]
    rho = rho.reshape([spn_dim] + list(spc_dim) + [stack_size], order='F')

    # Get spin dimensions out of the way: [spc_dim[0], spc_dim[1], spc_dim[2], spn_dim, stack_size]
    rho = np.transpose(rho, (1, 2, 3, 0, 4))

    # Check X dimension
    if spc_dim[0] > 1:
        # Few points are not good
        if spc_dim[0] < 10:
            raise ValueError('you must increase point count in X dimension.')

        # Run Fourier transform
        rho_kx = np.fft.fftshift(np.fft.fft(rho, axis=0), axes=0)

        # Pull X dimension forward and flatten other dims
        rho_kx = rho_kx.reshape(rho_kx.shape[0], -1)

        # Draw the plot
        freq_axis = np.linspace(-1, 1, rho_kx.shape[0])
        kfigure()
        plt.plot(freq_axis, np.sum(np.abs(rho_kx), axis=1))
        kxlabel('X spatial freq. relative to Nyquist limit')
        kylabel('population density, a.u.')
        plt.grid(True)

    # Check Y dimension
    if spc_dim[1] > 1:
        # Few points are not good
        if spc_dim[1] < 10:
            raise ValueError('you must increase point count in Y dimension.')

        # Run Fourier transform
        rho_ky = np.fft.fftshift(np.fft.fft(rho, axis=1), axes=1)

        # Pull Y dimension forward and flatten other dims
        rho_ky = np.transpose(rho_ky, (1, 0, 2, 3, 4))
        rho_ky = rho_ky.reshape(rho_ky.shape[0], -1)

        # Draw the plot
        freq_axis = np.linspace(-1, 1, rho_ky.shape[0])
        kfigure()
        plt.plot(freq_axis, np.sum(np.abs(rho_ky), axis=1))
        kxlabel('Y spatial freq. relative to Nyquist limit')
        kylabel('population density, a.u.')
        plt.grid(True)

    # Check Z dimension
    if spc_dim[2] > 1:
        # Few points are not good
        if spc_dim[2] < 10:
            raise ValueError('you must increase point count in Z dimension.')

        # Run Fourier transform
        rho_kz = np.fft.fftshift(np.fft.fft(rho, axis=2), axes=2)

        # Pull Z dimension forward and flatten other dims
        rho_kz = np.transpose(rho_kz, (2, 1, 0, 3, 4))
        rho_kz = rho_kz.reshape(rho_kz.shape[0], -1)

        # Draw the plot
        freq_axis = np.linspace(-1, 1, rho_kz.shape[0])
        kfigure()
        plt.plot(freq_axis, np.sum(np.abs(rho_kz), axis=1))
        kxlabel('Z spatial freq. relative to Nyquist limit')
        kylabel('population density, a.u.')
        plt.grid(True)


def _grumble(
    rho: np.ndarray,
    spc_dim: Sequence[int | float | np.integer | np.floating] | np.ndarray,
    spn_dim: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for overwound inputs."""

    if not isinstance(rho, np.ndarray):
        raise ValueError('rho must be a numeric array.')

    spc_dim = np.asarray(spc_dim)
    if (
        not np.isrealobj(spc_dim)
        or spc_dim.ndim != 1
        or spc_dim.size != 3
        or np.any(spc_dim < 1)
        or np.any(spc_dim != spc_dim.astype(int))
    ):
        raise ValueError('spc_dim must be a vector of three positive integers.')

    if not (np.isscalar(spn_dim) and np.isreal(spn_dim) and spn_dim >= 1 and spn_dim == int(spn_dim)):
        raise ValueError('spn_dim must be a positive integer.')

    expected_rows = int(spn_dim * np.prod(spc_dim))
    actual_rows = rho.shape[0] if rho.ndim >= 1 else 1
    if actual_rows != expected_rows:
        raise ValueError('the number of rows in rho is not consistent with dimensions specified.')


# "Why quantum mechanics? And why turbulence?" - the two questions
# Werner Heisenberg wanted to ask God. He was quite sure God could
# answer the first one.
