"""
Solves the inverse problem for pseudocontact shift by recovering the
source term in the Kuprov equation using Tikhonov regularisation
procedure. Syntax:

    source_cube, ranges, pred_pcs, err_ls, reg_a, reg_b = ipcs(parameters, npoints, lam)

Parameters:

    parameters['xyz']      - nuclear coordinates as [x y z] with
                             multiple rows at which PCS has been
                             measured, in Angstroms

    parameters['expt_pcs'] - pseudocontact shift in ppm at each
                             nucleus, a real column vector

    parameters['xyz_all']  - coordinates of all atoms in the mo-
                             lecule as [x y z] with multiple rows
                             in Angstroms, used for source confi-
                             nement and for the molecule plots

    parameters['chi']      - electron magnetic susceptibility
                             tensor, in units of Angstrom^3

    parameters['equation'] - 'poisson' to recover the right hand
                             side of the Poisson's equation, or
                             'kuprov' to recover the unpaired
                             electron probability density

    parameters['box_cent'] - a three-element vector in Angstrom
                             specifying the centre of the box

    parameters['box_size'] - a three-element vector in Angstrom
                             specifying the size of the box

    parameters['margins']  - a six-element vector specifying mar-
                             gins to take around the bounding box
                             of the nuclear coordinates supplied,
                             to account for the possibility that
                             some unpaired electron may be loca-
                             ted on the periphery and require
                             adequate margins

    parameters['confine']  - two non-negative radii in Angstrom;
                             source density is rejected within
                             the first radius of any atom, and
                             accepted within the second

    parameters['sharpen']  - weight of the contrast penalty term,
                             a real scalar

    parameters['plot']     - list of visualisation options,
                             a subset of 'diagnostics', 'densi-
                             ty', 'molecule', 'tightzoom', and
                             'box' (checked, and not drawn in
                             Python)

    parameters['gpu']      - set to True to enable GPU processing
                             (much faster), False to run on CPU

    parameters['guess']    - initial guess cube (optional)

    npoints                - number of points in each dimension
                             of the source cube, a positive in-
                             teger greater than 10

    lam                    - regularisation parameter, a real
                             scalar, the coefficient in front of
                             the Tikhonov term (the weight of the
                             contrast term is parameters['sharpen'])

Outputs:

    source_cube - source term cube with dimensions ordered as
                  [X Y Z]

    ranges      - Cartesian axis extents for the source cube as
                  [xmin xmax ymin ymax zmin zmax] in Angstroms

    pred_pcs    - pseudocontact shifts produced by the source
                  cube returned in the first parameter

    err_ls      - least squares error in ppm^2

    reg_a       - contrast penalty term

    reg_b       - Tikhonov penalty term

Note: for further information on the equations and algorithms used
      in this function see http://dx.doi.org/10.1039/C4CP03106G

Translated from ipcs.m

MATLAB implementation author(s):

    gareth.charnock@oerc.ox.ac.uk
    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ipcs.m

"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import scipy.fft
from scipy.linalg import LinAlgError, LinAlgWarning, cho_factor, cho_solve, lu_factor, lu_solve, solve_triangular
from scipy.optimize import Bounds, minimize, nnls
from scipy.sparse.linalg import LinearOperator, gmres

from spintropy import add_citation, mat2sphten, sphten2mat, interpmat, is_serial, parfor, poolsize, report
from spintropy.experiments.pseudocon.kpcs import _interpn_cubic
from spintropy.kernel.backend import get_backend, set_backend, to_gpu, to_cpu, backend_is_gpu
from spintropy.kernel.utilities.poolsize import _cpu_count

# Largest active space whose Hessian is formed as a matrix, 0.8 GB of doubles
_MAX_EXPLICIT_HESSIAN_POINTS = 10000

# Newton steps to the root of the natural residual under the contrast term, at most
_ROOT_STEP_LIMIT = 100

# Rounding of the root's stopping tests, in units of the machine epsilon
_ROOT_ROUNDING = 64

# Krylov basis between restarts, and Hessian products of one Newton step, at most
_KRYLOV_RESTART = 200
_KRYLOV_PRODUCT_LIMIT = 4000

# Relative tolerance of a GMRES solve of a Newton step, against the right side of the reduced system
_KRYLOV_TOLERANCE = 1e-10

# Rise of the objective, relative to its value at the optimiser's answer, beyond which a root is refused
_ROOT_OBJECTIVE_RISE = 1.0


class _ProductNotFinite(Exception):
    """A Jacobian product that is not finite, which ends a GMRES solve at the product that gave it."""


def _ipcs_algorithm(m, X, Y, Z, xyz_all, confine):
    """One atom of the molecule."""

    # Distance from this atom to every point of the coordinate grid
    distance = np.sqrt((X - xyz_all[m, 0]) ** 2 + (Y - xyz_all[m, 1]) ** 2 + (Z - xyz_all[m, 2]) ** 2)

    # Rejection and acceptance shells around this atom
    return distance < confine[0], distance < confine[1]


def _fft_workers() -> int:
    """Threads for a transform in this process: one when is_serial() holds, else every CPU it may run on."""

    # In a pool worker, under SPINTROPY_SERIAL=1, or on one CPU, one thread
    if is_serial():
        return 1

    # The pool's worker count does not size the threads of this process
    return max(1, _cpu_count())


def _fftn(array):
    """N-dimensional discrete Fourier transform of a cube."""

    # A device array keeps its own library's transform
    if not isinstance(array, np.ndarray):
        return np.fft.fftn(array)

    # SciPy's transform in threads, whose result does not depend on their number
    # DIV: 41cec57b966314c8f39153
    return scipy.fft.fftn(array, workers=_fft_workers())


def _ifftn(array):
    """N-dimensional inverse discrete Fourier transform of a cube."""

    # A device array keeps its own library's transform
    if not isinstance(array, np.ndarray):
        return np.fft.ifftn(array)

    # SciPy's transform in threads, whose result does not depend on their number
    # DIV: 41cec57b966314c8f39153
    return scipy.fft.ifftn(array, workers=_fft_workers())


def _ipcs_shells(atom_batch, X, Y, Z, xyz_all, confine):
    """The union of the shells of a batch of atoms of the molecule."""

    # Union the rejection and acceptance shells of every atom in the batch
    reject_region = np.zeros(X.shape, dtype=bool)
    accept_region = np.zeros(X.shape, dtype=bool)
    for m in atom_batch:
        reject_shell, accept_shell = _ipcs_algorithm(m, X, Y, Z, xyz_all, confine)
        reject_region |= reject_shell
        accept_region |= accept_shell
    return reject_region, accept_region


@add_citation('Charnock2014', 'Pseudocontact shift partial differential equation')
def ipcs(
    parameters: dict, npoints: int, lam: int | float | np.integer | np.floating
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Solves inverse PCS problem using Tikhonov regularization.

    Parameters
    ----------
    parameters : dict
        Problem parameters (see module docstring for required fields).
    npoints : int
        Number of grid points per dimension (must be > 10).
    lam : float
        Tikhonov regularization parameter.

    Returns
    -------
    source_cube : np.ndarray
        Recovered source term cube with dimensions [npoints, npoints, npoints].
    ranges : np.ndarray
        Axis extents [xmin, xmax, ymin, ymax, zmin, zmax].
    pred_pcs : np.ndarray
        Predicted PCS values at nuclear positions.
    err_ls : float
        Least squares error.
    reg_a : float
        Contrast penalty term.
    reg_b : float
        Tikhonov penalty term.
    """

    # Check consistency
    _grumble(parameters, npoints, lam)

    # Validate the GPU option
    # DIV: 816a6ee0d15582321bde85
    gpu_active = bool(parameters.get('gpu', False)) and _start_gpu()

    # Set internal scaling parameters
    equation = parameters['equation']
    if equation == 'kuprov':
        probdens_scaling = 1.0e3
        tikhonov_scaling = 0.640 / npoints
        contrast_scaling = 1.0e3 / npoints**3
    elif equation == 'poisson':
        probdens_scaling = 1.0e4
        tikhonov_scaling = 0.640 / npoints
        contrast_scaling = 1.0e3 / npoints**3
    else:
        raise ValueError("parameters['equation'] may be 'kuprov' or 'poisson'.")

    # Choose appropriate axis ranges
    xyz = parameters['xyz']
    margins = np.asarray(parameters['margins']).ravel()
    ranges = np.array(
        [
            np.min(xyz[:, 0]) - margins[0],
            np.max(xyz[:, 0]) + margins[1],
            np.min(xyz[:, 1]) - margins[2],
            np.max(xyz[:, 1]) + margins[3],
            np.min(xyz[:, 2]) - margins[4],
            np.max(xyz[:, 2]) + margins[5],
        ]
    )

    # Report to the user
    print(f'X axis extents: {ranges[0]:.4f} {ranges[1]:.4f} Angstrom.')
    print(f'Y axis extents: {ranges[2]:.4f} {ranges[3]:.4f} Angstrom.')
    print(f'Z axis extents: {ranges[4]:.4f} {ranges[5]:.4f} Angstrom.')
    print(f'Cube dimension: {npoints} {npoints} {npoints} points.')

    # Get the nuclear point sampling matrix
    print('Building nuclear sampling matrix...')
    P = interpmat([npoints, npoints, npoints], ranges, xyz)

    # Get the coordinate grid
    X, Y, Z = np.meshgrid(
        np.linspace(ranges[0], ranges[1], npoints),
        np.linspace(ranges[2], ranges[3], npoints),
        np.linspace(ranges[4], ranges[5], npoints),
        indexing='ij',
    )

    # Get the solution box and apply distance cutoffs
    box_cent = np.asarray(parameters['box_cent']).ravel()
    box_size = np.asarray(parameters['box_size']).ravel()
    soln_box = (
        (X > (box_cent[0] - box_size[0] / 2))
        & (X < (box_cent[0] + box_size[0] / 2))
        & (Y > (box_cent[1] - box_size[1] / 2))
        & (Y < (box_cent[1] + box_size[1] / 2))
        & (Z > (box_cent[2] - box_size[2] / 2))
        & (Z < (box_cent[2] + box_size[2] / 2))
    )

    # Confine the solution to the relevant layer
    if 'confine' in parameters:
        print('Building the variational volume...')
        xyz_all = parameters['xyz_all']
        confine = parameters['confine']

        # Preallocate the two shell unions
        reject_region = np.zeros_like(soln_box, dtype=bool)
        accept_region = np.zeros_like(soln_box, dtype=bool)

        # Union the per-atom shells over every atom in the molecule, one batch of atoms per worker
        # DIV: 810cd8680ceceb7540e70c
        n_batches = max(1, min(poolsize(), xyz_all.shape[0]))
        atom_batches = np.array_split(np.arange(xyz_all.shape[0]), n_batches)
        reject_region, accept_region = parfor(
            _ipcs_shells,
            atom_batches,
            (X, Y, Z, xyz_all, confine),
            reduction=lambda a, b: (a[0] | b[0], a[1] | b[1]),
            initial=(reject_region, accept_region),
        )
        soln_box = soln_box & (~reject_region) & accept_region

    # Index the active space
    active_point_index = soln_box.ravel(order='F').astype(bool)
    n_active = int(np.sum(active_point_index))

    # Report to the user
    print(f'{n_active} points in the probability density')

    # Get the initial guess
    if 'guess' in parameters:
        # If a guess is provided, resample onto the current grid
        print('Interpolating the guess onto the current grid...')
        guess_cube = parameters['guess']
        x0_grid = np.linspace(ranges[0], ranges[1], guess_cube.shape[0])
        y0_grid = np.linspace(ranges[2], ranges[3], guess_cube.shape[1])
        z0_grid = np.linspace(ranges[4], ranges[5], guess_cube.shape[2])
        pts = np.column_stack([X.ravel(order='F'), Y.ravel(order='F'), Z.ravel(order='F')])
        guess = probdens_scaling * _interpn_cubic((x0_grid, y0_grid, z0_grid), guess_cube, pts).reshape(
            X.shape, order='F'
        )

        # Eliminate resampling artefacts
        if equation == 'kuprov':
            guess[guess < 0] = 0

        # Extract relevant points
        guess = guess.ravel(order='F')[active_point_index]

    else:
        # Compute normalization multiplier
        normint = (
            (ranges[1] - ranges[0])
            * (ranges[3] - ranges[2])
            * (ranges[5] - ranges[4])
            * n_active
            / probdens_scaling
            / npoints**3
        )

        if equation == 'kuprov':
            # Uniform positive initial guess for Kuprov equation
            print('Uniform initial guess...')
            guess = np.ones(n_active) / normint

        elif equation == 'poisson':
            # Random initial guess for Poisson equation
            print('Random initial guess...')
            guess = np.random.rand(n_active) / normint

    # Refuse a zero starting density under the contrast term
    if (parameters['sharpen'] > 0) and (not np.any(guess)):
        raise ValueError('the initial density is identically zero, the contrast functional is undefined there.')

    # Generate Fourier derivative multipliers
    kx = _fftdiff(1, npoints, 1)
    ky = _fftdiff(1, npoints, 1)
    kz = _fftdiff(1, npoints, 1)
    Kx, Ky, Kz = np.meshgrid(kx, ky, kz, indexing='ij')

    # Get Laplace operator in Fourier space
    L = Kx**2 + Ky**2 + Kz**2

    # Decide the working operator
    if equation == 'kuprov':
        # Isolate rank 2 component of chi
        _, _, rank2 = mat2sphten(parameters['chi'])
        chi = sphten2mat(0, np.array([0, 0, 0]), rank2)

        # Get Kuprov operator in Fourier space
        K = -(1.0 / 3.0) * (
            chi[0, 0] * Kx * Kx
            + chi[0, 1] * Kx * Ky
            + chi[0, 2] * Kx * Kz
            + chi[1, 0] * Ky * Kx
            + chi[1, 1] * Ky * Ky
            + chi[1, 2] * Ky * Kz
            + chi[2, 0] * Kz * Kx
            + chi[2, 1] * Kz * Ky
            + chi[2, 2] * Kz * Kz
        )

        # Get Suturina operator in Fourier space
        S = np.zeros_like(K)
        mask = L != 0
        S[mask] = K[mask] / L[mask]

    elif equation == 'poisson':
        # Get the inverse Laplacian in Fourier space
        S = np.zeros_like(L, dtype=complex)
        mask = L != 0
        S[mask] = 1.0 / L[mask]

    # Grid indices of the active points, in the column-major order of the cube
    active_flat = np.flatnonzero(active_point_index)
    active_grid = np.unravel_index(active_flat, (npoints, npoints, npoints), order='F')

    # Form the density-independent part of the Hessian as a matrix where it fits
    # DIV: 83a82f54f57bd9c237f01e
    explicit_hessian = n_active <= _MAX_EXPLICIT_HESSIAN_POINTS
    if explicit_hessian:
        # Impulse response of the working operator
        operator_kernel = np.real(_ifftn(S))

        # Jacobian of the predicted PCS with respect to the active density, one nucleus at a time
        pcs_jacobian = np.zeros((P.shape[0], n_active))
        for nucleus in range(P.shape[0]):
            entries = slice(P.indptr[nucleus], P.indptr[nucleus + 1])
            nucleus_grid = np.unravel_index(P.indices[entries], (npoints, npoints, npoints), order='F')
            offsets = tuple((nucleus_grid[k][:, None] - active_grid[k][None, :]) % npoints for k in range(3))
            pcs_jacobian[nucleus, :] = P.data[entries] @ operator_kernel[offsets]
        pcs_jacobian = 1e6 * pcs_jacobian / probdens_scaling

        # Least squares curvature
        constant_hessian = 2 * (pcs_jacobian.T @ pcs_jacobian)

        # Tikhonov curvature, gathered from the impulse response of the squared Laplacian in blocks of rows
        if lam > 0:
            tikhonov_kernel = np.real(_ifftn(L * L))
            for first_row in range(0, n_active, 256):
                rows = slice(first_row, min(first_row + 256, n_active))
                offsets = tuple((active_grid[k][rows, None] - active_grid[k][None, :]) % npoints for k in range(3))
                constant_hessian[rows, :] += 2 * tikhonov_scaling * lam * tikhonov_kernel[offsets]

    # Move operators to the GPU, along with the index that addresses them
    if gpu_active:
        S = to_gpu(S)
        P = to_gpu(P)
        L = to_gpu(L)
        expt_pcs_arr = to_gpu(np.asarray(parameters['expt_pcs']).ravel())
        active_index = to_gpu(active_point_index)
    else:
        expt_pcs_arr = np.asarray(parameters['expt_pcs']).ravel()
        active_index = active_point_index

    # Shared mutable state for diagnostics
    err_ls_val = [0.0]
    reg_a_val = [0.0]
    reg_b_val = [0.0]

    # Objective function
    def myobj(x: np.ndarray) -> tuple[float, np.ndarray]:

        # Embed the active region
        if gpu_active:
            den = get_backend().xp.zeros(npoints**3)
            den[active_index] = to_gpu(x)
        else:
            den = np.zeros(npoints**3)
            den[active_index] = x

        # Fourier transform the density
        fft_den = _fftn(den.reshape((npoints, npoints, npoints), order='F'))

        # Compute the PCS cube in ppm
        pcs_cube = 1e6 * np.real(_ifftn(S * fft_den)) / probdens_scaling

        # Project out values at the nuclei
        theo_pcs = P @ pcs_cube.ravel(order='F')

        # Compute the least squares error
        expt_pcs = expt_pcs_arr
        err = float(to_cpu(np.sum((theo_pcs - expt_pcs) ** 2)))
        err_ls_val[0] = err

        # Compute contrast functional
        sharpen = parameters.get('sharpen', 0)
        if sharpen > 0:
            if not np.any(den):
                raise ValueError('density is identically zero, the contrast functional is undefined.')
            pivot = np.max(np.abs(den)) / 2
            pden = den / pivot
            reg_a = float(to_cpu(contrast_scaling * sharpen * np.sum(pden**2 * np.exp(-(pden**2)))))
            err += reg_a
            reg_a_val[0] = reg_a
        else:
            reg_a_val[0] = 0.0

        # Compute Tikhonov functional
        if lam > 0:
            reg_b = float(to_cpu(tikhonov_scaling * lam * np.sum(np.real(_ifftn(L * fft_den)) ** 2)))
            err += reg_b
            reg_b_val[0] = reg_b
        else:
            reg_b_val[0] = 0.0

        # Compute error gradient
        # DIV: 316ca66d1f535d66b80f7e

        # Fourier transform the density variation
        residual = theo_pcs - expt_pcs
        fftn_dx = _fftn((P.T @ residual).reshape((npoints, npoints, npoints), order='F'))

        # Get the error gradient
        grad_err = 2 * 1e6 * np.real(_ifftn(S * fftn_dx)).ravel(order='F') / probdens_scaling

        # Add contrast gradient
        if sharpen > 0:
            if not np.any(den):
                raise ValueError('density is identically zero, the contrast functional is undefined.')
            pivot = np.max(np.abs(den)) / 2
            pden = den / pivot
            grad_cont = 2 * contrast_scaling * sharpen * np.exp(-(pden**2)) * pden * (1 - pden**2) / pivot
            # Interpolation over the singularity at max
            # DIV: eef3aca09efff0124a85d0
            where = int(np.argmax(np.abs(den)))
            if where == 0:
                grad_cont[where] = grad_cont[where + 1]
            elif where == len(grad_cont) - 1:
                grad_cont[where] = grad_cont[where - 1]
            else:
                grad_cont[where] = (grad_cont[where + 1] + grad_cont[where - 1]) / 2
            grad_err += grad_cont

        # Add Tikhonov gradient
        if lam > 0:
            grad_err += 2 * tikhonov_scaling * lam * np.real(_ifftn(L * L * fft_den)).ravel(order='F')

        # Pick out the active region
        grad_err = grad_err[active_index]

        # Return the gradient to the CPU
        grad_err = to_cpu(grad_err)

        return err, grad_err

    # Hessian-times-vector function
    def myhess(x: np.ndarray, v: np.ndarray) -> np.ndarray:

        # Embed the active region
        if gpu_active:
            bk = get_backend()
            den_v = bk.xp.zeros(npoints**3)
            den_x = bk.xp.zeros(npoints**3)
            den_v[active_index] = to_gpu(v)
            den_x[active_index] = to_gpu(x)
        else:
            den_v = np.zeros(npoints**3)
            den_x = np.zeros(npoints**3)
            den_v[active_index] = v
            den_x[active_index] = x

        # Run the first FFT
        fftn_probden = _fftn(den_v.reshape((npoints, npoints, npoints), order='F'))
        theo_pcs = 1e6 * np.real(_ifftn(S * fftn_probden)) / probdens_scaling

        # Filter through nuclear positions
        probden = (P.T @ (P @ theo_pcs.ravel(order='F'))).reshape((npoints, npoints, npoints), order='F')

        # Run the second FFT
        y = 2 * 1e6 * np.real(_ifftn(S * _fftn(probden))).ravel(order='F') / probdens_scaling

        # Add contrast Hessian (ugly interpolation over the singularity)
        sharpen = parameters.get('sharpen', 0)
        if sharpen > 0:
            if not np.any(den_x):
                raise ValueError('density is identically zero, the contrast functional is undefined.')
            where = int(np.argmax(np.abs(den_x)))
            pivot = np.abs(den_x[where]) / 2
            pden_x = den_x / pivot
            hess_cont = (
                2
                * contrast_scaling
                * sharpen
                * (1 / pivot**2)
                * np.exp(-(pden_x**2))
                * (1 - 5 * pden_x**2 + 2 * pden_x**4)
                * den_v
            )
            if where == 0:
                hess_cont[where] = hess_cont[where + 1]
            elif where == len(hess_cont) - 1:
                hess_cont[where] = hess_cont[where - 1]
            else:
                hess_cont[where] = (hess_cont[where + 1] + hess_cont[where - 1]) / 2
            y = y + hess_cont

        # Add Tikhonov Hessian
        if lam > 0:
            y = y + 2 * tikhonov_scaling * lam * np.real(_ifftn(L * L * fftn_probden)).ravel(order='F')

        # Pick out the active region
        y = y[active_index]

        # Return to the CPU
        return to_cpu(y)

    # Hessian matrix, whose product with a vector is myhess
    def myhess_matrix(x: np.ndarray) -> np.ndarray:

        # Without the contrast term the Hessian does not depend on the density
        sharpen = parameters.get('sharpen', 0)
        if not sharpen > 0:
            return constant_hessian

        # Embed the active region
        den_x = np.zeros(npoints**3)
        den_x[active_point_index] = x

        # Contrast curvature at every point of the cube
        if not np.any(den_x):
            raise ValueError('density is identically zero, the contrast functional is undefined.')
        where = int(np.argmax(np.abs(den_x)))
        pivot = np.abs(den_x[where]) / 2
        pden_x = den_x / pivot
        hess_diag = (
            2 * contrast_scaling * sharpen * (1 / pivot**2) * np.exp(-(pden_x**2)) * (1 - 5 * pden_x**2 + 2 * pden_x**4)
        )

        # Add it on the diagonal, except in the row of the maximum
        where_row = int(np.searchsorted(active_flat, where))
        contrast_diag = hess_diag[active_point_index]
        contrast_diag[where_row] = 0.0
        hessian = constant_hessian.copy()
        hessian[np.diag_indices(n_active)] += contrast_diag

        # Interpolate over the singularity: that row takes its neighbours' entries
        if where == 0:
            neighbours = [(where + 1, 1.0)]
        elif where == npoints**3 - 1:
            neighbours = [(where - 1, 1.0)]
        else:
            neighbours = [(where + 1, 0.5), (where - 1, 0.5)]
        for neighbour, weight in neighbours:
            if active_point_index[neighbour]:
                hessian[where_row, int(np.searchsorted(active_flat, neighbour))] += weight * hess_diag[neighbour]

        return hessian

    # Stopping tolerances of the optimiser options
    function_tolerance = 1e-12
    optimality_tolerance = 1e-12
    step_tolerance = 1e-12

    # The iterate the stopping tests saw last
    last_iterate: dict = {}

    # Function and step tolerance tests, after every step the optimiser takes
    # DIV: 518edfc7f5d6f815660c46
    def mystop(x: np.ndarray, state) -> bool:

        # The first call reports the initial guess
        if not last_iterate:
            last_iterate['x'] = np.copy(x)
            last_iterate['fun'] = state.fun
            return False

        # A rejected step leaves the iterate where it was
        if np.array_equal(x, last_iterate['x']):
            return False

        # Change in the objective and length of the step, each relative to the iterate before
        function_stop = abs(last_iterate['fun'] - state.fun) < function_tolerance * (1 + abs(last_iterate['fun']))
        step_stop = np.linalg.norm(x - last_iterate['x']) < step_tolerance * (1 + np.linalg.norm(last_iterate['x']))

        # Remember this iterate for the next test
        last_iterate['x'] = np.copy(x)
        last_iterate['fun'] = state.fun

        return bool(function_stop or step_stop)

    # Decide the boundaries
    if equation == 'kuprov':
        # Bounded from below, if anything is left to bound
        # DIV: 4908ba88403b73e0962acf
        bounds = Bounds(np.zeros(n_active), np.full(n_active, np.inf)) if n_active > 0 else None
    elif equation == 'poisson':
        # Unbounded
        bounds = None

    # Supply the Hessian matrix where it was formed, and its products otherwise
    hess_callable = myhess_matrix if explicit_hessian else None
    hessp_callable = None if explicit_hessian else myhess

    # Run the error minimization
    result = minimize(
        myobj,
        guess,
        jac=True,
        hess=hess_callable,
        hessp=hessp_callable,
        method='trust-constr',
        bounds=bounds,
        callback=mystop,
        options={'verbose': 2, 'maxiter': 10000, 'gtol': optimality_tolerance, 'xtol': step_tolerance},
    )

    # Column of the returned gradient's Jacobian that the held pivot of the contrast term leaves out of the Hessian
    def pivot_column(x: np.ndarray) -> tuple[int, np.ndarray]:
        return _held_pivot_column(x, active_flat, npoints**3, contrast_scaling * parameters['sharpen'])

    # Continue from the optimiser's answer
    if parameters.get('sharpen', 0) > 0:
        # Under the contrast term, to the root of the natural residual of the gradient the objective returns
        # DIV: 36290bb12fd84fe9fb7877
        answer = _finish_contrast_solve(
            myobj, result.x, hess_callable, hessp_callable, pivot_column, bounds is not None
        )
    elif hess_callable is not None:
        # Where the objective is quadratic and its Hessian is a matrix, by Newton steps on the objective
        # DIV: b5d0cace2b1a1d70ee91bd
        answer = _finish_solve(myobj, result.x, hess_callable, bounds is not None, function_tolerance, step_tolerance)
    else:
        answer = result.x

    # Embed the active region, in the column-major order the active-point mask was flattened in
    source_cube = np.zeros((npoints, npoints, npoints), order='F')
    source_cube.ravel(order='F')[active_point_index] = answer / probdens_scaling

    # Back-calculate pseudocontact shifts, promoting the transform onto the device
    fft_source = _fftn(source_cube)
    if gpu_active:
        fft_source = to_gpu(fft_source)
    pcs_cube = 1e6 * np.real(_ifftn(S * fft_source))
    pred_pcs = to_cpu(P @ pcs_cube.ravel(order='F'))

    return source_cube, ranges, pred_pcs, err_ls_val[0], reg_a_val[0], reg_b_val[0]


def _finish_solve(
    objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
    start: np.ndarray,
    hessian: Callable[[np.ndarray], np.ndarray],
    bounded: bool,
    function_tolerance: float,
    step_tolerance: float,
) -> np.ndarray:
    """Continues a solve from the optimiser's answer by Newton steps inside the bound.

    Each step goes towards the minimiser of the quadratic model of the
    objective at the current point, and is taken only if it lowers the
    objective. The steps end when the model's step falls below the step
    tolerance, or when a step changes the objective by less than the
    function tolerance, each relative to the point the step starts from.

    Parameters
    ----------
    objective : callable
        Returns the objective and its gradient at a point.
    start : np.ndarray
        The point the optimiser returned.
    hessian : callable
        Returns the Hessian matrix at a point.
    bounded : bool
        True when the point is bounded below by zero.
    function_tolerance : float
        Relative change in the objective that ends the steps.
    step_tolerance : float
        Relative length of a model step that ends the steps.

    Returns
    -------
    answer : np.ndarray
        The point the steps ended at, where the objective was evaluated last.
    """

    # An empty problem has nothing to continue
    if np.size(start) == 0:
        return start

    # Start inside the bound
    point = np.maximum(np.asarray(start, dtype=float), 0.0) if bounded else np.array(start, dtype=float)
    value, gradient = objective(point)
    value, gradient = float(value), np.asarray(gradient, dtype=float)
    first_value = value

    # Take Newton steps
    steps_taken = 0
    ended_by = 'the iteration limit'
    for _ in range(10000):
        # Step to the minimiser of the quadratic model at this point, inside the bound
        direction, settled = _model_step(hessian(point), gradient, point, bounded)

        # A model whose minimiser was not found, and that no visited point lowers, ends the steps
        if not settled and not np.any(direction):
            ended_by = 'a model whose minimiser was not found'
            break

        # Step tolerance test on the model's step, relative to this point
        if np.linalg.norm(direction) < step_tolerance * (1 + np.linalg.norm(point)):
            ended_by = 'the step tolerance'
            break

        # A model step that does not descend leaves nothing to search along
        slope = float(gradient @ direction)
        if not slope < 0:
            ended_by = 'a model step that does not descend'
            break

        # Search the segment to the model's minimiser for a sufficient decrease of the objective
        segment_step = 1.0
        while True:
            trial = np.maximum(point + segment_step * direction, 0.0) if bounded else point + segment_step * direction
            trial_value, trial_gradient = objective(trial)
            trial_value = float(trial_value)
            if trial_value <= value + 1e-4 * segment_step * slope or segment_step < 1e-14:
                break
            segment_step *= 0.5

        # Keep the point when no trial lowers the objective
        if not trial_value < value:
            ended_by = 'a step that does not lower the objective'
            break

        # Function tolerance test on this step, relative to the point it starts from
        function_stop = abs(value - trial_value) < function_tolerance * (1 + abs(value))

        # Take the step
        point, value, gradient = trial, trial_value, np.asarray(trial_gradient, dtype=float)
        steps_taken += 1
        if function_stop:
            ended_by = 'the function tolerance'
            break

    # Evaluate the objective at the answer, so that its terms are the answer's
    value, gradient = objective(point)
    value, gradient = float(value), np.asarray(gradient, dtype=float)

    # Report the steps, and how far the answer is from a stationary point of the bounded problem
    if bounded:
        natural_residual = float(np.linalg.norm(point - np.maximum(point - gradient, 0.0), np.inf))
    else:
        natural_residual = float(np.linalg.norm(gradient, np.inf))
    print(
        f"Newton steps from the optimiser's answer: {steps_taken}, ended by {ended_by}, "
        f'objective {first_value:.12e} to {value:.12e}, natural residual {natural_residual:.3e}.'
    )

    return point


def _model_step(matrix: np.ndarray, gradient: np.ndarray, point: np.ndarray, bounded: bool) -> tuple[np.ndarray, bool]:
    """Step from a point to the minimiser of a quadratic model, bounded below by zero or not at all.

    The model of the step is gradient'step + step'matrix step/2. With the
    bound, the set of points held at zero is found by primal-dual active set
    iterations: solve on the points not held, hold those that came out
    negative, and release those the model's gradient pushes inwards, until
    the set stops changing. If the sets repeat instead, or have not settled
    in 100 passes, the minimiser comes from non-negative least squares on a
    factor of the matrix.

    Parameters
    ----------
    matrix : np.ndarray
        Hessian of the model.
    gradient : np.ndarray
        Gradient of the model at the point.
    point : np.ndarray
        The point the model was built at, inside the bound.
    bounded : bool
        True when the minimiser is bounded below by zero.

    Returns
    -------
    step : np.ndarray
        The step to the model's minimiser inside the bound, or to the lowest
        point of the model that was visited if neither method found it.
    settled : bool
        True when the step leads to the model's minimiser.
    """

    # Without a bound the minimiser is one solve away
    if not bounded:
        return cho_solve(_shifted_factor(matrix.copy()), -gradient), True

    # Start by holding the points at the bound that the gradient pushes outwards
    held = (point <= 0) & (gradient > 0)
    best, best_value = np.zeros(point.size), 0.0
    visited = set()
    for _ in range(100):
        # Held points step onto the bound, and the rest solve the model with them there
        released = ~held
        step = np.zeros(point.size)
        step[held] = -point[held]
        if np.any(released):
            right_side = -gradient[released] - matrix[np.ix_(released, held)] @ step[held]
            step[released] = cho_solve(_shifted_factor(matrix[np.ix_(released, released)]), right_side)

        # Hold the points that came out negative, release those the model's gradient pushes inwards
        model_gradient = gradient + matrix @ step
        next_held = (released & (point + step < 0)) | (held & (model_gradient > 0))

        # A set that does not change is the minimiser's
        if np.array_equal(next_held, held):
            return step, True

        # Keep the lowest point visited, moved inside the bound
        inside = np.maximum(point + step, 0.0) - point
        inside_value = float(gradient @ inside + 0.5 * inside @ (matrix @ inside))
        if inside_value < best_value:
            best, best_value = inside, inside_value

        # A set seen before means the iterations cycle
        key = next_held.tobytes()
        if key in visited:
            break
        visited.add(key)
        held = next_held

    # Sets that repeat, or that have not settled in 100 passes, give way to non-negative least squares,
    # which ends in a finite number of passes
    lower_factor = np.tril(_shifted_factor(matrix.copy())[0])
    target = solve_triangular(lower_factor, matrix @ point - gradient, lower=True)
    try:
        minimiser = nnls(lower_factor.T, target, maxiter=10 * point.size)[0]
    except RuntimeError:
        return best, False

    return minimiser - point, True


def _shifted_factor(block: np.ndarray) -> tuple[np.ndarray, bool]:
    """Cholesky factor of a symmetric matrix, its diagonal shifted until it is positive definite.

    Parameters
    ----------
    block : np.ndarray
        The matrix, which is overwritten by its shifted copy.

    Returns
    -------
    factor : tuple
        The factor of the shifted matrix, as scipy's cho_factor returns it
        and its cho_solve takes it, with the factor in the lower triangle.
    """

    # First shift, relative to the largest element, or to one where the matrix is zero or empty
    largest = float(np.max(np.abs(block))) if block.size else 0.0
    first_shift = 1e-10 * largest if largest > 0 else 1e-10

    # Factorise, with ten times the shift after each failure
    diagonal = np.diag_indices(block.shape[0])
    shift = 0.0
    for _ in range(40):
        try:
            return cho_factor(block, lower=True)
        except LinAlgError:
            next_shift = first_shift if shift == 0.0 else 10.0 * shift
            block[diagonal] += next_shift - shift
            shift = next_shift

    raise ValueError('the Hessian could not be made positive definite.')


def _finish_contrast_solve(
    objective: Callable[[np.ndarray], tuple[float, np.ndarray]],
    start: np.ndarray,
    hessian: Callable[[np.ndarray], np.ndarray] | None,
    hessian_product: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
    pivot_column: Callable[[np.ndarray], tuple[int, np.ndarray]],
    bounded: bool,
) -> np.ndarray:
    """Continues a solve under the contrast term from the optimiser's answer to a root of the natural residual.

    The natural residual of the gradient g that the objective returns is
    x - max(x - g, 0) with the bound x >= 0, and g without it. Its Jacobian
    is the Hessian the objective comes with plus the column that the held
    pivot of the contrast term leaves out (_held_pivot_column). Each step is a
    semismooth Newton step: the points where x <= g step onto the bound, and
    the rest solve the reduced Newton system, directly where the Hessian is a
    matrix, and by restarted GMRES where it is a product, to _KRYLOV_TOLERANCE
    of the right side or to half the residual test's rounding, whichever is
    reached first, so that both take the same steps. The step taken is the
    first of 1, 1/2, ..., 2^-19 of the Newton step, moved inside the bound,
    that lowers the 2-norm of the residual by 1e-4 of that fraction. A trial
    that is identically zero, where the objective refuses the density, or at
    which a value is not finite, is not taken.

    The steps end at a root when the largest entry of the residual is at
    rounding, at most _ROOT_ROUNDING machine epsilons of the larger of the
    largest entries of the point and of the Jacobian times the point at the
    free points, or when a Newton step is at rounding, its largest entry at
    most _ROOT_ROUNDING machine epsilons of the point's. They end short of a
    root on a reduced system that does not solve, on a step that no fraction
    lets lower the residual, or after _ROOT_STEP_LIMIT steps. The answer is
    the last point taken when the steps end at a root, the largest entry of
    its natural residual is no larger than at the optimiser's answer, and its
    objective is above the optimiser's by at most _ROOT_OBJECTIVE_RISE of
    that; otherwise it is the optimiser's answer, as it is where the density
    is zero or a value is not finite there.

    Parameters
    ----------
    objective : callable
        Returns the objective and its gradient at a point; raises ValueError
        where the density is identically zero.
    start : np.ndarray
        The point the optimiser returned.
    hessian : callable or None
        Returns the Hessian matrix at a point, or None where the Hessian is
        a product.
    hessian_product : callable or None
        Returns the Hessian at a point times a vector, used where hessian is
        None.
    pivot_column : callable
        Returns, at a point, the position of its largest entry and the column
        of the Jacobian of the gradient that the Hessian leaves out there.
    bounded : bool
        True when the point is bounded below by zero.

    Returns
    -------
    answer : np.ndarray
        The root the steps ended at, or the optimiser's answer, as above; the
        objective was evaluated last there.
    """

    # An empty problem has nothing to continue
    if np.size(start) == 0:
        return start

    # The natural residual at the optimiser's answer, which the answer returned may not exceed
    start = np.asarray(start, dtype=float)
    start_evaluation = _root_evaluation(objective, start, bounded)
    if start_evaluation is None:
        print("Newton steps to the root from the optimiser's answer: none, the density is zero or not finite there.")
        return start
    start_residual = float(np.linalg.norm(start_evaluation[2], np.inf))

    # Start inside the bound
    point = np.maximum(start, 0.0) if bounded else start.copy()
    evaluation = start_evaluation if np.array_equal(point, start) else _root_evaluation(objective, point, bounded)
    if evaluation is None:
        point, evaluation = start, start_evaluation
    value, gradient, residual = evaluation
    first_value = start_evaluation[0]
    rounding = _ROOT_ROUNDING * np.finfo(float).eps

    # Take Newton steps on the natural residual
    steps_taken, solves, limited_solves = 0, 0, 0
    ended_by, at_root = 'the iteration limit', False
    for _ in range(_ROOT_STEP_LIMIT):
        # The Jacobian of the gradient at this point: the Hessian and the column the held pivot leaves out
        row, column = pivot_column(point)
        hessian_matrix = None if hessian is None else hessian(point)

        # Its product, bound to this point, which later steps move
        def jacobian_product(
            vector: np.ndarray,
            point: np.ndarray = point,
            row: int = row,
            column: np.ndarray = column,
            hessian_matrix: np.ndarray | None = hessian_matrix,
        ) -> np.ndarray:
            if hessian_matrix is not None:
                return hessian_matrix @ vector + column * vector[row]
            assert hessian_product is not None
            return np.asarray(hessian_product(point, vector), dtype=float) + column * vector[row]

        # Held points, which the residual takes onto the bound, and free points, whose residual is the gradient
        held = (point - gradient <= 0) if bounded else np.zeros(point.size, dtype=bool)

        # The Jacobian times the point at the free points, the size of the terms of the gradient that cancel there
        jacobian_point = jacobian_product(point)[~held]
        if hessian_matrix is None:
            solves += 1

        # Residual test, against the rounding of the point and of those terms
        merit = float(np.linalg.norm(residual))
        point_size = float(np.linalg.norm(point, np.inf))
        term_size = float(np.max(np.abs(jacobian_point))) if jacobian_point.size else 0.0
        residual_rounding = rounding * max(point_size, term_size)
        if np.linalg.norm(residual, np.inf) <= residual_rounding:
            ended_by, at_root = 'the residual test', True
            break

        # The held points step onto the bound, and the free points solve the reduced Newton system
        if hessian_matrix is not None:
            direction = _root_step_direct(hessian_matrix, row, column, point, gradient, held)
            solves += 1
        else:
            # Near enough the direct solve to take its steps: to _KRYLOV_TOLERANCE of the right side, or to half the
            # residual test's rounding, which is all the next step can use
            direction, products, limited = _root_step_krylov(
                jacobian_product, point, gradient, held, _KRYLOV_TOLERANCE, 0.5 * residual_rounding
            )
            solves += products
            limited_solves += int(limited)
        if direction is None:
            ended_by = 'a reduced system that does not solve'
            break

        # Step test on the Newton step, relative to this point
        if np.linalg.norm(direction, np.inf) <= rounding * point_size:
            ended_by, at_root = 'the step test', True
            break

        # Search the Newton step for a sufficient decrease of the residual, inside the bound
        fraction = 1.0
        trial_evaluation = None
        for _ in range(20):
            trial = np.maximum(point + fraction * direction, 0.0) if bounded else point + fraction * direction
            trial_evaluation = _root_evaluation(objective, trial, bounded)
            if trial_evaluation is not None and np.linalg.norm(trial_evaluation[2]) <= (1 - 1e-4 * fraction) * merit:
                break
            trial_evaluation = None
            fraction *= 0.5

        # A step that no fraction lets lower the residual ends the steps short of a root
        if trial_evaluation is None:
            ended_by = 'a step that does not lower the natural residual'
            break

        # Take the step
        point = trial
        value, gradient, residual = trial_evaluation
        steps_taken += 1

    # Return the optimiser's answer unless the steps ended at a root whose residual's largest entry is no larger,
    # and whose objective is above the optimiser's by at most _ROOT_OBJECTIVE_RISE of it
    if not at_root:
        point = start
        ended_by += ", short of a root, so the optimiser's answer is returned"
    elif float(np.linalg.norm(residual, np.inf)) > start_residual:
        point = start
        ended_by += ", above the optimiser's natural residual, so its answer is returned"
    elif float(value) > first_value + _ROOT_OBJECTIVE_RISE * abs(first_value):
        point = start
        ended_by += ", at an objective above the optimiser's, so its answer is returned"

    # Evaluate the objective at the answer, so that its terms are the answer's
    value, gradient = objective(point)
    final_residual = _root_residual(point, np.asarray(gradient, dtype=float), bounded)

    # Report the steps, how far the answer is from the root, and what the linear solves cost
    if hessian is not None:
        cost = f'{solves} factorisations'
    else:
        cost = f'{solves} Hessian products, {limited_solves} solves stopped at the product limit'
    print(
        f"Newton steps to the root from the optimiser's answer: {steps_taken}, ended by {ended_by}, "
        f'objective {first_value:.12e} to {float(value):.12e}, '
        f'natural residual {start_residual:.3e} to {float(np.linalg.norm(final_residual, np.inf)):.3e}, {cost}.'
    )

    return point


def _root_evaluation(
    objective: Callable[[np.ndarray], tuple[float, np.ndarray]], point: np.ndarray, bounded: bool
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Objective, gradient and natural residual at a point, or None where they are not defined.

    Parameters
    ----------
    objective : callable
        Returns the objective and its gradient at a point; raises ValueError
        where the density is identically zero.
    point : np.ndarray
        The point.
    bounded : bool
        True when the point is bounded below by zero.

    Returns
    -------
    evaluation : tuple or None
        The objective, its gradient and the natural residual, or None where
        the density is identically zero or a value is not finite.
    """

    # The objective refuses an identically zero density, so it is not asked
    if not np.any(point):
        return None
    value, gradient = objective(point)

    # Values that are not finite define no residual
    value, gradient = float(value), np.asarray(gradient, dtype=float)
    if not (np.isfinite(value) and np.all(np.isfinite(gradient))):
        return None

    return value, gradient, _root_residual(point, gradient, bounded)


def _root_residual(point: np.ndarray, gradient: np.ndarray, bounded: bool) -> np.ndarray:
    """Natural residual of a gradient at a point, bounded below by zero or not at all.

    Parameters
    ----------
    point : np.ndarray
        The point.
    gradient : np.ndarray
        The gradient at the point.
    bounded : bool
        True when the point is bounded below by zero.

    Returns
    -------
    residual : np.ndarray
        point - max(point - gradient, 0) with the bound, the gradient without.
    """

    # Zero exactly where the point satisfies the first-order conditions the gradient states
    return point - np.maximum(point - gradient, 0.0) if bounded else gradient


def _root_step_direct(
    hessian_matrix: np.ndarray, row: int, column: np.ndarray, point: np.ndarray, gradient: np.ndarray, held: np.ndarray
) -> np.ndarray | None:
    """Semismooth Newton step on the natural residual, the reduced system solved by LU factorisation.

    The Jacobian is the Hessian matrix with a column added in one place; the
    matrix itself is not changed.

    Parameters
    ----------
    hessian_matrix : np.ndarray
        Hessian of the objective at the point, as a matrix.
    row : int
        Position of the column the Jacobian adds to the Hessian.
    column : np.ndarray
        The column it adds there.
    point : np.ndarray
        The point.
    gradient : np.ndarray
        The gradient at the point.
    held : np.ndarray
        True at the points that step onto the bound.

    Returns
    -------
    step : np.ndarray or None
        The Newton step, or None where the reduced system is singular or its
        solution is not finite.
    """

    # Held points step onto the bound
    step = np.zeros(point.size)
    step[held] = -point[held]
    free_index = np.flatnonzero(~held)
    if free_index.size == 0:
        return step

    # The free points solve the reduced system, less what the held points' steps contribute
    right_side = -gradient[free_index] - (hessian_matrix @ step + column * step[row])[free_index]
    block = hessian_matrix[np.ix_(free_index, free_index)]
    if not held[row]:
        block[:, int(np.searchsorted(free_index, row))] += column[free_index]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', LinAlgWarning)
            step[free_index] = lu_solve(lu_factor(block, overwrite_a=True), right_side)
    except (LinAlgError, LinAlgWarning, ValueError):
        return None

    # A solution that is not finite is no step
    if not np.all(np.isfinite(step)):
        return None

    return step


def _root_step_krylov(
    jacobian_product: Callable[[np.ndarray], np.ndarray],
    point: np.ndarray,
    gradient: np.ndarray,
    held: np.ndarray,
    relative_tolerance: float,
    absolute_tolerance: float = 0.0,
) -> tuple[np.ndarray | None, int, bool]:
    """Semismooth Newton step on the natural residual, the reduced system solved by restarted GMRES.

    GMRES starts from zero, restarts after _KRYLOV_RESTART products, and
    stops when the 2-norm of the linear residual is at most the larger of
    the relative tolerance times that of the right side and the absolute
    tolerance, or after about _KRYLOV_PRODUCT_LIMIT products with its best
    iterate, which the search of the step then judges. A product that is
    not finite ends the solve at once.

    Parameters
    ----------
    jacobian_product : callable
        Returns the Jacobian of the gradient at the point times a vector.
    point : np.ndarray
        The point.
    gradient : np.ndarray
        The gradient at the point.
    held : np.ndarray
        True at the points that step onto the bound.
    relative_tolerance : float
        Tolerance of the linear residual, relative to the right side.
    absolute_tolerance : float
        Tolerance of the linear residual, in its own units.

    Returns
    -------
    step : np.ndarray or None
        The Newton step, or None where GMRES breaks down, a product is not
        finite or its solution is not finite.
    products : int
        Jacobian products taken.
    limited : bool
        True when GMRES stopped at the product limit, short of the tolerance.
    """

    # Held points step onto the bound
    step = np.zeros(point.size)
    step[held] = -point[held]
    free_index = np.flatnonzero(~held)
    products = [0]
    if free_index.size == 0:
        return step, 0, False

    # Right side of the reduced system, less what the held points' steps contribute
    right_side = -gradient[free_index]
    if np.any(step):
        right_side = right_side - jacobian_product(step)[free_index]
        products[0] += 1
    if not np.all(np.isfinite(right_side)):
        return None, products[0], False

    # The reduced Jacobian, as a product on the free points, which stops the solve where it is not finite
    def reduced_product(free_part: np.ndarray) -> np.ndarray:
        full = np.zeros(point.size)
        full[free_index] = np.ravel(free_part)
        products[0] += 1
        reduced = jacobian_product(full)[free_index]
        if not np.all(np.isfinite(reduced)):
            raise _ProductNotFinite()
        return reduced

    # Restarted GMRES from zero, its cost bounded by the product limit
    restart = min(free_index.size, _KRYLOV_RESTART)
    operator = LinearOperator((free_index.size, free_index.size), matvec=reduced_product, dtype=float)
    try:
        solution, info = gmres(
            operator,
            right_side,
            rtol=relative_tolerance,
            atol=absolute_tolerance,
            restart=restart,
            maxiter=max(1, _KRYLOV_PRODUCT_LIMIT // restart),
        )
    except _ProductNotFinite:
        return None, products[0], False

    # A breakdown, or a solution that is not finite, is no step
    if info < 0 or not np.all(np.isfinite(solution)):
        return None, products[0], False
    step[free_index] = solution

    return step, products[0], info > 0


def _held_pivot_column(
    point: np.ndarray, active_flat: np.ndarray, cube_size: int, contrast_weight: int | float | np.integer | np.floating
) -> tuple[int, np.ndarray]:
    """Column of the Jacobian of the contrast gradient that holding its pivot fixed leaves out.

    At an active point j off the maximum the contrast gradient is
    contrast_weight*first(u_j)/pivot, with pivot half the largest |x|,
    u_j = x_j/pivot and first(u) = 2u*exp(-u^2)*(1 - u^2); the Hessian holds
    the pivot fixed. Through the pivot, the entry also depends on the density
    at the maximum, with the derivative
    -contrast_weight*sign(x_max)*(u_j*second(u_j) + first(u_j))/(2*pivot^2),
    where second(u) = 2*exp(-u^2)*(1 - 5u^2 + 2u^4). At the maximum the
    gradient is interpolated from its neighbours in the column-major
    flattened cube, the one after it at the first point, the one before it
    at the last, and the mean of both elsewhere, and so is this column's
    entry. A neighbour outside the active space has zero density, so it
    contributes zero.

    Parameters
    ----------
    point : np.ndarray
        Density at the active points, not identically zero.
    active_flat : np.ndarray
        Indices of the active points in the column-major flattened cube,
        ascending.
    cube_size : int
        Number of points in the cube.
    contrast_weight : float
        Coefficient of the contrast functional, contrast_scaling*sharpen.

    Returns
    -------
    row : int
        Position of the largest |density| among the active points, the first
        of equals, as the objective finds it.
    column : np.ndarray
        Derivative of the returned gradient with respect to the density
        there, through the pivot alone.
    """

    # The maximum and the pivot, as the objective finds them
    row = int(np.argmax(np.abs(point)))
    pivot = abs(float(point[row])) / 2
    scaled = point / pivot

    # Derivative of the contrast gradient through the pivot
    gaussian = np.exp(-(scaled**2))
    first = 2 * scaled * gaussian * (1 - scaled**2)
    second = 2 * gaussian * (1 - 5 * scaled**2 + 2 * scaled**4)
    column = -contrast_weight * float(np.sign(point[row])) * (scaled * second + first) / (2 * pivot**2)

    # Neighbours of the maximum in the flattened cube, with their weights in the interpolation
    where = int(active_flat[row])
    if where == 0:
        neighbours = [(where + 1, 1.0)]
    elif where == cube_size - 1:
        neighbours = [(where - 1, 1.0)]
    else:
        neighbours = [(where + 1, 0.5), (where - 1, 0.5)]

    # The row of the maximum takes its active neighbours' entries
    interpolated = 0.0
    for neighbour, weight in neighbours:
        position = int(np.searchsorted(active_flat, neighbour))
        if position < active_flat.size and active_flat[position] == neighbour:
            interpolated += weight * float(column[position])
    column[row] = interpolated

    return row, column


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


def _start_gpu() -> bool:
    """Makes the GPU backend the active one, unless it already is or no GPU answers.

    Returns
    -------
    started : bool
        True when the GPU backend is active on return, and False when
        no usable GPU was found and the caller is to run on CPU.
    """

    # A GPU backend that is already active needs no start-up
    if backend_is_gpu():
        return True

    # Look for a GPU that answers
    # TODO: fc603ae29b3ca8d752f2e8
    try:
        # Check CuPy availability
        import cupy

        # Detect GPU devices
        if cupy.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError('no CUDA capable GPUs found')

        # Get the name and the memory of the current device
        device = cupy.cuda.Device()
        device_name = cupy.cuda.runtime.getDeviceProperties(device.id)['name']
        if isinstance(device_name, bytes):
            device_name = device_name.decode('utf-8')
        total_mem = device.mem_info[1]

        # Activate GPU backend
        set_backend('gpu')

    except (ImportError, RuntimeError):
        # Fall back to CPU
        report(None, "parameters['gpu'] is set but the GPU backend is not active - running on CPU...")
        return False

    # Report GPU device
    report(None, f'GPU initialized: {device_name}, {total_mem / (1024**3):.1f} GB')

    return True


def _grumble(parameters: dict, npoints: int, lam: int | float | np.integer | np.floating) -> None:
    """Consistency enforcement for ipcs."""
    if 'gpu' not in parameters:
        raise ValueError("GPU execution flag must be specified in parameters['gpu'] field.")
    if not isinstance(parameters['gpu'], (bool, np.bool_)) or np.size(parameters['gpu']) != 1:
        raise ValueError("parameters['gpu'] must be a logical scalar.")

    if 'equation' not in parameters:
        raise ValueError("working equation must be specified in parameters['equation'] field.")
    if parameters['equation'] not in ('kuprov', 'poisson'):
        raise ValueError("parameters['equation'] may be 'kuprov' or 'poisson'.")
    if 'xyz' not in parameters:
        raise ValueError("coordinates of PCS active nuclei must be provided in parameters['xyz'] field.")
    xyz = np.asarray(parameters['xyz'])
    if (not np.isrealobj(xyz)) or (xyz.ndim != 2) or (xyz.shape[1] != 3):
        raise ValueError("parameters['xyz'] must be an Nx3 array of atomic coordinates.")
    if 'expt_pcs' not in parameters:
        raise ValueError("experimental PCS values must be provided in parameters['expt_pcs'] field.")
    expt_pcs = np.asarray(parameters['expt_pcs'])
    if (not np.isrealobj(expt_pcs)) or (expt_pcs.ndim > 1 and expt_pcs.shape[1] != 1):
        raise ValueError("parameters['expt_pcs'] must be a real column vector.")
    if 'xyz_all' not in parameters:
        raise ValueError("coordinates of all atoms must be provided in parameters['xyz_all'] field.")
    xyz_all = np.asarray(parameters['xyz_all'])
    if (not np.isrealobj(xyz_all)) or (xyz_all.ndim != 2) or (xyz_all.shape[1] != 3):
        raise ValueError("parameters['xyz_all'] must be an Nx3 array of atomic coordinates.")
    if xyz.shape[0] != expt_pcs.size:
        raise ValueError("the number of rows in parameters['xyz'] and parameters['expt_pcs'] must be the same.")
    if 'plot' not in parameters:
        raise ValueError("visualisation options must be supplied in parameters['plot'] field.")
    if not isinstance(parameters['plot'], list) or not all(isinstance(option, str) for option in parameters['plot']):
        raise ValueError("all elements of parameters['plot'] list must be character strings.")
    if set(parameters['plot']) - {'diagnostics', 'density', 'molecule', 'tightzoom', 'box'}:
        raise ValueError(
            "valid elements of parameters['plot'] are 'diagnostics', 'density', 'molecule', 'tightzoom', and 'box'."
        )
    if 'box_cent' not in parameters:
        raise ValueError("source box centre coordinates must be supplied in parameters['box_cent'] field.")
    box_cent = np.asarray(parameters['box_cent']).ravel()
    if (not np.isrealobj(box_cent)) or (box_cent.size != 3):
        raise ValueError("parameters['box_cent'] must be a real vector with three elements.")
    if 'box_size' not in parameters:
        raise ValueError("source box sizes must be supplied in parameters['box_size'] field.")
    box_size = np.asarray(parameters['box_size']).ravel()
    if (not np.isrealobj(box_size)) or (box_size.size != 3):
        raise ValueError("parameters['box_size'] must be a real vector with three elements.")
    if 'margins' not in parameters:
        raise ValueError("solution box margin widths must be supplied in parameters['margins'] field.")
    margins = np.asarray(parameters['margins']).ravel()
    if (not np.isrealobj(margins)) or (margins.size != 6):
        raise ValueError("parameters['margins'] must be a real vector with six elements.")
    if 'confine' not in parameters:
        raise ValueError("source confinement radii must be supplied in parameters['confine'] field.")
    confine = np.asarray(parameters['confine']).ravel()
    if (not np.isrealobj(confine)) or (confine.size != 2) or np.any(confine < 0):
        raise ValueError("parameters['confine'] must be a real vector with two non-negative elements.")
    if 'sharpen' not in parameters:
        raise ValueError("contrast parameter must be supplied in parameters['sharpen'] field.")
    if 'chi' not in parameters:
        raise ValueError("effective susceptibility tensor must be supplied in parameters['chi'] field.")
    chi = np.asarray(parameters['chi'])
    if (not np.isrealobj(chi)) or (chi.shape != (3, 3)):
        raise ValueError("parameters['chi'] must be a real symmetric 3x3 matrix.")
    if (not isinstance(npoints, (int, np.integer))) or (npoints <= 10):
        raise ValueError('npoints must be a positive integer greater than 10.')
    if not np.isreal(lam):
        raise ValueError('lambda must be a real number.')
