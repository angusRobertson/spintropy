"""
A basic hydrodynamics infrastructure provider, returns first
derivative operators with respect to the three sample coordi-
nates. Syntax:

    Fx, Fy, Fz = hydrodynamics(spin_system, parameters)

Parameters:

    parameters['dims']    - dimensions of the sample (meters),
                            one, two, or three-element list or
                            row array

    parameters['npts']    - number of points in each dimension
                            of the sample, one, two, or three-
                            element list or row array

    parameters['deriv']   - ['fourier'] requests Fourier diffe-
                            rentiation matrices; ['period', n]
                            requests n-point central finite-
                            difference matrices with periodic
                            boundary conditions

Outputs:

    Fx, Fy, Fz           - derivative matrices, SI units

Note: the direct product order is Z(x)Y(x)X(x)Spin, this cor-
      responds to a column-wise vectorization of a 3D array
      with dimensions ordered as [X Y Z].

Note: polyadic objects are returned. Fourier derivatives with
      polyadics enabled are action-only and cannot be inflated;
      disable polyadics to retain materialisable numeric cores.

Translated from hydrodynamics.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.j.allami@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hydrodynamics.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import Opium, Polyadic, fdmat, fourdif
from spintropy.kernel.overloads.polyadic.inflate import inflate


def hydrodynamics(
    spin_system: dict,
    parameters: dict,
) -> tuple[
    Polyadic | sps.spmatrix | np.ndarray | None,
    Polyadic | sps.spmatrix | np.ndarray | None,
    Polyadic | sps.spmatrix | np.ndarray | None,
]:
    """Returns spatial derivative operators for hydrodynamics.

    Parameters
    ----------
    spin_system : dict
        Primary Spinach data structure.
    parameters : dict
        Must contain 'dims', 'npts', and 'deriv' keys.

    Returns
    -------
    Fx : Polyadic, sparse matrix, ndarray or None
        Derivative operator along x. For a two- or three-dimensional
        sample it is a Polyadic when 'polyadic' is in
        spin_system['sys']['enable'], and a sparse matrix when it is
        not. For a one-dimensional sample it is -1j times the
        derivative matrix itself either way: sparse for finite
        differences, full for Fourier differentiation with polyadics
        disabled, and an action-only Polyadic for Fourier
        differentiation with polyadics enabled.
    Fy : Polyadic, sparse matrix or None
        Derivative operator along y, None for a one-dimensional sample.
    Fz : Polyadic, sparse matrix or None
        Derivative operator along z, None for a sample of fewer than
        three dimensions.
    """

    # Check consistency
    _grumble(parameters)

    # Lay dims and npts out flat: a bare scalar is the 1-D case, and a 1-by-n array is a row
    dims = np.ravel(np.real(parameters['dims']))
    npts = np.ravel(np.real(parameters['npts']))
    deriv = parameters['deriv']
    ndim = npts.size

    # Build derivative operators
    if deriv[0] == 'period':
        # Finite-difference derivatives
        stencil = deriv[1]
        Dx = fdmat(npts[0], stencil, 1) / (dims[0] / npts[0])
        if ndim >= 2:
            Dy = fdmat(npts[1], stencil, 1) / (dims[1] / npts[1])
        if ndim >= 3:
            Dz = fdmat(npts[2], stencil, 1) / (dims[2] / npts[2])

    elif deriv[0] == 'fourier':
        # Fourier derivatives
        _, Dx = fourdif(spin_system, npts[0], 1)
        Dx = (2 * np.pi / dims[0]) * Dx
        if ndim >= 2:
            _, Dy = fourdif(spin_system, npts[1], 1)
            Dy = (2 * np.pi / dims[1]) * Dy
        if ndim >= 3:
            _, Dz = fourdif(spin_system, npts[2], 1)
            Dz = (2 * np.pi / dims[2]) * Dz

    else:
        # Complain and bomb out
        raise ValueError('unrecognized derivative operator type.')

    # Kron up derivative operators
    Fx = None
    Fy = None
    Fz = None

    if ndim == 1:
        Fx = -1j * Polyadic([[Dx]])

    elif ndim == 2:
        Fx = -1j * Polyadic([[Opium(npts[1], 1), Dx]])
        Fy = -1j * Polyadic([[Dy, Opium(npts[0], 1)]])

    elif ndim == 3:
        Fx = -1j * Polyadic([[Opium(npts[2], 1), Opium(npts[1], 1), Dx]])
        Fy = -1j * Polyadic([[Opium(npts[2], 1), Dy, Opium(npts[0], 1)]])
        Fz = -1j * Polyadic([[Dz, Opium(npts[1], 1), Opium(npts[0], 1)]])

    # Inflate derivative operators, a plain matrix or an absent axis passing through unchanged
    # DIV: d91b20a6e694ff65194085
    if 'polyadic' not in spin_system['sys'].get('enable', []):
        Fx = inflate(Fx) if isinstance(Fx, Polyadic) else Fx
        Fy = inflate(Fy) if isinstance(Fy, Polyadic) else Fy
        Fz = inflate(Fz) if isinstance(Fz, Polyadic) else Fz

    return Fx, Fy, Fz


def _grumble(
    parameters: dict,
) -> None:
    """Consistency enforcement for hydrodynamics inputs."""

    # Sample dimensions: a 1, 2 or 3-element row of positive reals, a bare scalar being the 1-D case
    if 'dims' not in parameters:
        raise ValueError("sample dimensions must be specified in parameters['dims'] variable.")
    dims = np.asarray(parameters['dims'])
    if (
        dims.dtype.kind not in 'iufc'
        or not np.all(np.isreal(dims))
        or np.any(np.real(dims) <= 0)
        or dims.size < 1
        or dims.size > 3
        or (dims.ndim > 1 and dims.shape[0] != 1)
    ):
        raise ValueError("parameters['dims'] must be a 1, 2, or 3-element list of positive real numbers.")

    # Grid sizes: a 1, 2 or 3-element row of whole numbers, a bare scalar being the 1-D case
    if 'npts' not in parameters:
        raise ValueError("grid sizes must be specified in parameters['npts'] variable.")
    npts = np.asarray(parameters['npts'])
    if (
        npts.dtype.kind not in 'iufc'
        or not np.all(np.isreal(npts))
        or npts.size < 1
        or npts.size > 3
        or (npts.ndim > 1 and npts.shape[0] != 1)
        or np.any(np.real(npts) % 1 != 0)
    ):
        raise ValueError("parameters['npts'] must be a 1, 2, or 3-element row vector of real integers.")

    # One extent for each grid size
    if npts.size != dims.size:
        raise ValueError("parameters['dims'] and parameters['npts'] must have the same number of elements.")

    # Differentiation method
    if 'deriv' not in parameters:
        raise ValueError("differentiation method must be specified in parameters['deriv'] variable.")
    deriv = parameters['deriv']
    if not isinstance(deriv, (list, tuple)) or len(deriv) < 1 or len(deriv) > 2:
        raise ValueError("parameters['deriv'] must be a list with one or two elements.")
    if not isinstance(deriv[0], str) or deriv[0] not in ('period', 'fourier'):
        raise ValueError("the first element of parameters['deriv'] must be 'period' or 'fourier'.")

    # Finite differences need a numeric whole stencil size of at most 7, which a bool is not
    if deriv[0] == 'period':
        if len(deriv) != 2:
            raise ValueError(
                "periodic differentiation requires a stencil size in the second element of parameters['deriv']."
            )
        stencil = deriv[1]
        if (
            isinstance(stencil, bool)
            or not isinstance(stencil, (int, float, np.integer, np.floating))
            or stencil % 1 != 0
            or stencil < 1
        ):
            raise ValueError("stencil size in the second element of parameters['deriv'] must be a positive integer.")
        if stencil > 7:
            raise ValueError('differentiation stencil size greater than 7 is not a good idea - use a bigger grid.')

    # Fourier differentiation takes no stencil
    if deriv[0] == 'fourier':
        if len(deriv) > 1:
            raise ValueError('stencil size parameter does not apply to Fourier differentiation.')

    # A grid must have at least 10 points on every axis
    if np.any(np.real(npts) < 10):
        raise ValueError('a spatial grid with fewer than 10 points is not a good idea - use a bigger grid.')
