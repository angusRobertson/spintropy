"""
Computes the three-dimensional distribution of pseudocontact shift field
by solving Kuprov equation for PCS. Syntax:

    pcs_vals, pcs_cube = kpcs(probden, chi, ranges, nxyz, method)

Parameters:

    probden - unpaired electron probability density (not spin density) cube

    chi     - electron magnetic susceptibility tensor in cubic Angstroms

    ranges  - Cartesian axis extents for the unpaired electron probability
              density cube as [xmin xmax ymin ymax zmin zmax] in Angstroms

    nxyz    - nuclear coordinates as [x y z] with multiple rows) at which
              PCS is to be evaluated, in Angstroms

    method  - 'fft' to solve the Kuprov equation in Fourier space, or
              'fdiff' for finite difference operators and a conjugate
              gradient solve; 'fft' is the default

Output:

    pcs_vals - pseudocontact shift in ppm at each nucleus

    pcs_cube - pseudocontact shift field on the same grid as the unpaired
               electron probability density supplied

Note: minimal three-point schemes are used for the finite difference
      operators. Increase stencil size if you have enough memory.

Note: for further information on the equations and algorithms used in this
      function see http://dx.doi.org/10.1039/C4CP03106G

Translated from kpcs.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kpcs.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import add_citation, isnumeric, mat2sphten, sphten2mat, fdlap, fdkup


@add_citation('Charnock2014', 'Pseudocontact shift partial differential equation')
def kpcs(
    probden: np.ndarray, chi: np.ndarray, ranges: np.ndarray, nxyz: np.ndarray, method: str = 'fft'
) -> tuple[np.ndarray, np.ndarray]:
    """Solves Kuprov equation for pseudocontact shift.

    Parameters
    ----------
    probden : np.ndarray
        Electron probability density cube (3D).
    chi : np.ndarray
        3x3 magnetic susceptibility tensor in cubic Angstroms.
    ranges : np.ndarray
        Six-element array [xmin, xmax, ymin, ymax, zmin, zmax].
    nxyz : np.ndarray
        Nuclear coordinates as Nx3 array, in Angstroms.
    method : str
        Solver method: 'fft' (default) or 'fdiff'.

    Returns
    -------
    pcs_vals : np.ndarray
        PCS values in ppm at each nucleus.
    pcs_cube : np.ndarray
        PCS field on the same grid as the density.
    """

    # Narrow a complex-dtype chi whose imaginary part is all zero to real, and leave any other for the check
    chi = np.asarray(chi)
    if np.iscomplexobj(chi) and not np.any(chi.imag):
        chi = chi.real

    # Check consistency
    _grumble(probden, chi, ranges, nxyz)

    # Isolate rank 2 component of chi
    _, _, rank2 = mat2sphten(chi)
    chi = sphten2mat(None, None, rank2)

    # Compute axis extents
    extents = np.array([ranges[1] - ranges[0], ranges[3] - ranges[2], ranges[5] - ranges[4]])

    # Decide the method
    if method == 'fft':
        # Generate Fourier derivative multipliers
        nx, ny, nz = probden.shape
        kx = _fftdiff(1, nx, extents[0] / nx)
        ky = _fftdiff(1, ny, extents[1] / ny)
        kz = _fftdiff(1, nz, extents[2] / nz)
        X, Y, Z = np.meshgrid(kx, ky, kz, indexing='ij')

        # Get Laplace operator in Fourier space
        L = X**2 + Y**2 + Z**2
        L[L == 0] = 1.0

        # Get Kuprov operator in Fourier space
        K = -(1.0 / 3.0) * (
            chi[0, 0] * X * X
            + chi[0, 1] * X * Y
            + chi[0, 2] * X * Z
            + chi[1, 0] * Y * X
            + chi[1, 1] * Y * Y
            + chi[1, 2] * Y * Z
            + chi[2, 0] * Z * X
            + chi[2, 1] * Z * Y
            + chi[2, 2] * Z * Z
        )

        # Solve Kuprov equation (in ppm)
        pcs_cube = 1e6 * np.real(np.fft.ifftn(K * np.fft.fftn(probden) / L))

    elif method == 'fdiff':
        # Get 3-point Laplace operator
        L = fdlap(probden.shape, extents, 3)

        # Get 3-point Kuprov operator, with a zero imaginary part narrowed away
        K = fdkup(probden.shape, extents, chi.real if not np.any(chi.imag) else chi, 3)

        # Solve Kuprov equation (in ppm)
        solution = _cgs_one_output(L, K @ probden.ravel(order='F'), 1e-10, 1000)
        pcs_cube = 1e6 * solution.reshape(probden.shape, order='F')
    else:
        raise ValueError('unknown solver.')

    # Compute PCS values at the nuclei using interpolation
    x_grid = np.linspace(ranges[0], ranges[1], pcs_cube.shape[0])
    y_grid = np.linspace(ranges[2], ranges[3], pcs_cube.shape[1])
    z_grid = np.linspace(ranges[4], ranges[5], pcs_cube.shape[2])

    pcs_vals = _interpn_cubic((x_grid, y_grid, z_grid), pcs_cube, nxyz)

    return pcs_vals, pcs_cube


def _cgs_one_output(
    L: sps.spmatrix, rhs: np.ndarray, tol: int | float | np.integer | np.floating, maxiter: int
) -> np.ndarray:
    """Conjugate gradients squared, answering as MATLAB's x=cgs(L,rhs,tol,maxiter) does.

    A solve that stops short of tol is no failure: it prints why and returns
    the iterate with the smallest residual, not the last one.
    KEEP: fa56b6d0685ca73901fc40
    """
    rhs_norm = np.linalg.norm(rhs)

    # A zero right-hand side has the zero solution, and no iterations
    if rhs_norm == 0:
        print('The right hand side vector is all zero so cgs\nreturned an all zero solution without iterating.')
        return np.zeros_like(rhs)

    # The start is the zero vector, which any iterate has to beat
    best_iterate = np.zeros_like(rhs)
    best_residual = rhs_norm
    best_number = 0
    iterations = 0

    # Keep the iterate with the smallest residual as the solver goes along
    def track_the_best(iterate: np.ndarray) -> None:
        nonlocal best_iterate, best_residual, best_number, iterations
        iterations += 1
        residual = np.linalg.norm(rhs - L @ iterate)
        if residual < best_residual:
            best_iterate, best_residual, best_number = iterate.copy(), residual, iterations

    # Run the solver from the zero vector, with the tolerance relative to the right-hand side
    solution, info = spla.cgs(L, rhs, rtol=tol, atol=0.0, maxiter=maxiter, callback=track_the_best)

    # Converged: the last iterate is the answer
    if info == 0:
        relres = np.linalg.norm(rhs - L @ solution) / rhs_norm
        print(f'cgs converged at iteration {iterations} to a solution with relative residual {relres:.2g}.')
        return solution

    # Not converged: say why and answer with the best iterate
    reason = (
        'because the maximum number of iterations was reached.'
        if info > 0
        else 'because a scalar quantity became too small or too large to continue computing.'
    )
    print(
        f'cgs stopped at iteration {iterations} without converging to the desired tolerance {tol:g}\n{reason}\n'
        f'The iterate returned (number {best_number}) has relative residual {best_residual / rhs_norm:.2g}.'
    )
    return best_iterate


def _keys_weights(
    t: np.ndarray | int | float | np.integer | np.floating, a: int | float | np.integer | np.floating = -0.5
) -> np.ndarray:
    """Cubic convolution kernel at the four offsets -1, 0, 1, 2.

    Keys' kernel with a = -1/2. MATLAB's interpn documentation calls its
    'cubic' method a cubic convolution, and away from the grid edge this
    kernel matched MATLAB R2025b's values to 5.1e-16.
    Returns shape (4, len(t)). KEEP: 6d2c8b41f0a7e39d5c8261
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    distance = np.stack([t + 1.0, t, 1.0 - t, 2.0 - t])
    weights = np.zeros_like(distance)
    near = distance <= 1.0
    far = (distance > 1.0) & (distance < 2.0)
    weights[near] = (a + 2) * distance[near] ** 3 - (a + 3) * distance[near] ** 2 + 1
    weights[far] = a * distance[far] ** 3 - 5 * a * distance[far] ** 2 + 8 * a * distance[far] - 4 * a
    return weights


def _interpn_cubic(grids: tuple, values: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Three-dimensional cubic-convolution interpolation on a uniform grid.

    Matches MATLAB `interpn(X,Y,Z,V,px,py,pz,'cubic')`, including its refusal
    to extrapolate: points outside the grid come back NaN rather than being
    continued. It is not exact in one place. KEEP: 6d2c8b41f0a7e39d5c8261
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    starts = np.array([grid[0] for grid in grids])
    sizes = np.array([len(grid) for grid in grids])
    steps = np.array([(grid[-1] - grid[0]) / (size - 1) for grid, size in zip(grids, sizes)])

    # Outside the grid is NaN, not an extrapolation
    ends = starts + (sizes - 1) * steps
    inside = np.all((points >= starts - 1e-12) & (points <= ends + 1e-12), axis=1)

    out = np.full(points.shape[0], np.nan)
    if not np.any(inside):
        return out

    # Cell index and fractional position within it
    fractional = (points[inside] - starts) / steps
    base = np.clip(np.floor(fractional).astype(int), 0, sizes - 2)
    offset = fractional - base

    # Separable weights, one (4, npts) block per axis
    weights = [_keys_weights(offset[:, axis]) for axis in range(3)]

    total = np.zeros(base.shape[0])
    for i in range(4):
        ii = np.clip(base[:, 0] - 1 + i, 0, sizes[0] - 1)
        for j in range(4):
            jj = np.clip(base[:, 1] - 1 + j, 0, sizes[1] - 1)
            for k in range(4):
                kk = np.clip(base[:, 2] - 1 + k, 0, sizes[2] - 1)
                total += weights[0][i] * weights[1][j] * weights[2][k] * values[ii, jj, kk]

    out[inside] = total
    return out


def _fftdiff(order: int, npoints: int, dx: int | float | np.integer | np.floating) -> np.ndarray:
    """Generates Fourier differentiation multipliers.

    Parameters
    ----------
    order : int
        Derivative order.
    npoints : int
        Number of grid points.
    dx : float
        Grid spacing.

    Returns
    -------
    k : np.ndarray
        Fourier space multipliers.
    """
    k = np.fft.fftfreq(npoints, d=dx / (2 * np.pi))
    return (1j * k) ** order


def _grumble(probden: np.ndarray, chi: np.ndarray, ranges: np.ndarray, nxyz: np.ndarray) -> None:
    """Consistency enforcement for kpcs."""
    if (not np.isrealobj(nxyz)) or (nxyz.ndim != 2) or (nxyz.shape[1] != 3):
        raise ValueError('nxyz parameter should be a real matrix with three columns.')
    if (not isnumeric(chi)) or (not np.isrealobj(chi)) or (chi.shape != (3, 3)):
        raise ValueError('chi parameter should be a real 3x3 matrix.')
    if (not np.isrealobj(probden)) or (probden.ndim != 3):
        raise ValueError('probden parameter should be a real non-negative 3D array.')
    ranges = np.asarray(ranges).ravel()
    if (not np.isrealobj(ranges)) or (ranges.size != 6):
        raise ValueError('ranges must be a six-element array of reals.')
    if (ranges[0] >= ranges[1]) or (ranges[2] >= ranges[3]) or (ranges[4] >= ranges[5]):
        raise ValueError('ranges must have elements 1,3,5 smaller than 2,4,6 respectively.')
