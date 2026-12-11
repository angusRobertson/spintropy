"""
Switch-aware periodic Fourier Laplacian. Syntax:

    L = fourlap_poly(spin_system, npoints, extents)

Parameters:

    spin_system - Spinach system with the sys['enable'] option list
    npoints     - row vector of grid sizes in one to three dimensions
    extents     - row vector of positive periods in matching order

Outputs:

    L           - Fourier Laplacian on vectorised X, Y, Z grid data

With polyadics enabled, each second derivative uses inverse FFT,
a numeric CPU multiplier, and FFT factors. Otherwise, fourlap
supplies its existing explicit matrix. The two-argument fourlap
API is unchanged. Periodic boundary conditions are required.
Upload an implicit result once with gpu_array for GPU actions.

Translated from fourlap_poly.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import Opium, Polyadic, fourdif, fourlap


def fourlap_poly(
    spin_system: dict,
    npoints: int | float | np.integer | np.floating | list | tuple | np.ndarray,
    extents: int | float | np.integer | np.floating | list | tuple | np.ndarray,
) -> Polyadic | sps.spmatrix | np.ndarray:
    """Returns a Fourier spectral Laplacian, implicit when polyadics are enabled."""

    # Check consistency
    _grumble(spin_system, npoints, extents)

    # Retain the existing explicit matrix when polyadics are disabled
    if 'polyadic' not in spin_system['sys']['enable']:
        return fourlap(npoints, extents)

    # Lay the grid sizes and the periods out flat
    grid_sizes = [int(npts) for npts in np.ravel(np.real(npoints))]
    periods = [float(period) for period in np.ravel(np.real(extents))]

    # Build a sum of second derivatives in reverse tensor order
    terms = []
    for axis in range(len(grid_sizes)):
        cores: list = []
        for dim in range(len(grid_sizes)):
            if dim == axis:
                _, second_derivative = fourdif(spin_system, grid_sizes[dim], 2)
                cores.append((2 * np.pi / periods[dim]) ** 2 * second_derivative)
            else:
                cores.append(Opium(grid_sizes[dim], 1))
        terms.append(cores[::-1])
    L = Polyadic(terms)

    return L


def _grumble(
    spin_system: dict,
    npoints: int | float | np.integer | np.floating | list | tuple | np.ndarray,
    extents: int | float | np.integer | np.floating | list | tuple | np.ndarray,
) -> None:
    """Consistency enforcement for fourlap_poly inputs."""

    # The option list
    if (
        not isinstance(spin_system, dict)
        or 'sys' not in spin_system
        or not isinstance(spin_system['sys'], dict)
        or 'enable' not in spin_system['sys']
        or not isinstance(spin_system['sys']['enable'], list)
    ):
        raise ValueError('spin_system.sys.enable must be a list of option names.')

    # Grid sizes: a row of one to three finite positive whole numbers, a bare scalar being a row of one
    grid_sizes = np.asarray(npoints)
    if (
        grid_sizes.dtype.kind not in 'iufc'
        or not np.all(np.isreal(grid_sizes))
        or (grid_sizes.ndim > 1 and (grid_sizes.ndim != 2 or grid_sizes.shape[0] != 1))
        or grid_sizes.size < 1
        or grid_sizes.size > 3
        or np.any(~np.isfinite(grid_sizes))
        or np.any(np.real(grid_sizes) < 1)
        or np.any(np.mod(np.real(grid_sizes), 1) != 0)
    ):
        raise ValueError('npoints must be a row of one to three finite positive integers.')

    # Periods: a matching row of finite positive real numbers
    periods = np.asarray(extents)
    if (
        periods.dtype.kind not in 'iufc'
        or not np.all(np.isreal(periods))
        or (periods.ndim > 1 and (periods.ndim != 2 or periods.shape[0] != 1))
        or periods.size != grid_sizes.size
        or np.any(~np.isfinite(periods))
        or np.any(np.real(periods) <= 0)
    ):
        raise ValueError('extents must be a matching row of finite positive real periods.')
