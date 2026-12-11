"""
Translates a stationary 3D velocity field and a diffusion tensor
field into a Fokker-Planck evolution generator. Syntax:

    F = v2fplanck(spin_system, parameters)

Parameters:

    parameters['u']       - X components of the velocity vectors
                            for each voxel in the sample, m/s;
                            a scalar specifies spatially uni-
                            form flow along X

    parameters['v']       - Y components of the velocity vectors
                            for each voxel in the sample, m/s;
                            a scalar specifies spatially uni-
                            form flow along Y

    parameters['w']       - Z components of the velocity vectors
                            for each voxel in the sample, m/s;
                            a scalar specifies spatially uni-
                            form flow along Z

    parameters['diff']    - diffusion coefficient or 3x3 tensor, m^2/s
                            for situations when this parameter is the
                            same in every voxel

    parameters['dxx']     - Cartesian components of the diffusion
    parameters['dxy']       tensor for each voxel of the sample
         ...
    parameters['dzz']

    parameters['dims']    - dimensions of the 3D box, meters

    parameters['npts']    - number of points in each dimension
                            of the 3D box

    parameters['deriv']   - ['fourier'] uses Fourier diffe-
                            rentiation matrices; ['period', n]
                            requests n-point central finite-
                            difference matrices with periodic
                            boundary conditions

Outputs:

    F - spatial dynamics generator

Note: the direct product order is Z(x)Y(x)X(x)Spin, this cor-
      responds to a column-wise vectorization of a 3D array
      with dimensions ordered as [X Y Z].

Note: Fourier/polyadic output is action-only and cannot be
      inflated. Disable polyadics to obtain a sparse matrix;
      finite-difference polyadics remain materialisable.

Translated from v2fplanck.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=v2fplanck.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import hydrodynamics, clean_up, isnumeric, Opium, Polyadic
from spintropy.kernel.overloads.polyadic.kron import kron as polyadic_kron


def v2fplanck(spin_system: dict, parameters: dict) -> sps.spmatrix | Polyadic:
    """
    Convert velocity field and diffusion tensors into a Fokker-Planck
    spatial dynamics generator.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object.

    parameters : dict
        Dictionary containing velocity fields, diffusion coefficients,
        spatial dimensions, grid points, and differentiation method.

    Returns
    -------
    F : sparse matrix or Polyadic
        Spatial dynamics generator, Kronecker product with spin
        identity included: a Polyadic when 'polyadic' is enabled
        and the sample has two or three dimensions, unless the
        generator simplifies to a matrix, as a zero one does;
        otherwise a sparse matrix in CSC format.
    """

    # Lay dims out as a 1-D array, since a one-dimensional sample may give a bare scalar
    if 'dims' in parameters:
        parameters['dims'] = np.atleast_1d(np.asarray(parameters['dims'], dtype=float))

    # Check consistency, which also lays npts out as an integer array once it has passed
    _grumble(parameters)

    # Get translation generators
    Fx, Fy, Fz = hydrodynamics(spin_system, parameters)

    # Count voxels
    nvoxels = int(np.prod(parameters['npts']))

    # Default is no flow on X
    if 'u' not in parameters:
        parameters['u'] = 0

    # Flow in X direction
    if np.size(parameters['u']) == 1:
        # Uniform flow on X
        F = np.asarray(parameters['u']).item() * Fx

    else:
        # Non-uniform flow on X
        u_vec = np.asarray(parameters['u']).ravel(order='F')
        F = (
            sps.diags(Fx @ u_vec, 0, shape=(nvoxels, nvoxels), format='csc')
            + sps.diags(u_vec, 0, shape=(nvoxels, nvoxels), format='csc') @ Fx
        )

    # Uniform X diffusion
    if 'diff' in parameters:
        # Diffusion type
        if np.isscalar(parameters['diff']):
            # Add isotropic diffusion on X
            F = F - 1j * parameters['diff'] * Fx @ Fx

        else:
            # Add anisotropic diffusion on X
            diff = np.asarray(parameters['diff'])
            F = F - 1j * diff[0, 0] * Fx @ Fx

    # Non-uniform X diffusion
    if 'dxx' in parameters:
        # Add non-uniform diffusion on X
        dxx_vec = np.asarray(parameters['dxx']).ravel(order='F')
        F = (
            F
            - 1j
            * Fx
            @ sps.diags(
                dxx_vec,
                0,
                shape=(nvoxels, nvoxels),
                format='csc',
            )
            @ Fx
        )

    # When sample has Y dimension
    npts = parameters['npts']
    if len(npts) > 1:
        # Default is no flow on Y
        if 'v' not in parameters:
            parameters['v'] = 0

        # Flow in Y direction
        if np.size(parameters['v']) == 1:
            # Add uniform flow on Y
            F = F + np.asarray(parameters['v']).item() * Fy

        else:
            # Add non-uniform flow on Y
            v_vec = np.asarray(parameters['v']).ravel(order='F')
            F = F + (
                sps.diags(Fy @ v_vec, 0, shape=(nvoxels, nvoxels), format='csc')
                + sps.diags(v_vec, 0, shape=(nvoxels, nvoxels), format='csc') @ Fy
            )

        # Uniform diffusion in XY
        if 'diff' in parameters:
            # Diffusion type
            if np.isscalar(parameters['diff']):
                # Add isotropic diffusion on Y
                F = F - 1j * parameters['diff'] * Fy @ Fy

            else:
                # Update anisotropic diffusion to XY
                diff = np.asarray(parameters['diff'])
                F = F - 1j * diff[0, 1] * Fx @ Fy
                F = F - 1j * diff[1, 0] * Fy @ Fx
                F = F - 1j * diff[1, 1] * Fy @ Fy

        # Non-uniform diffusion in XY
        if all(k in parameters for k in ['dxx', 'dxy', 'dyx', 'dyy']):
            # Update non-uniform diffusion to XY
            dxy_vec = np.asarray(parameters['dxy']).ravel(order='F')
            dyx_vec = np.asarray(parameters['dyx']).ravel(order='F')
            dyy_vec = np.asarray(parameters['dyy']).ravel(order='F')
            F = F - 1j * (
                Fx @ sps.diags(dxy_vec, 0, shape=(nvoxels, nvoxels), format='csc') @ Fy
                + Fy @ sps.diags(dyx_vec, 0, shape=(nvoxels, nvoxels), format='csc') @ Fx
                + Fy @ sps.diags(dyy_vec, 0, shape=(nvoxels, nvoxels), format='csc') @ Fy
            )

    # When sample has Z dimension
    if len(npts) > 2:
        # Default is no flow on Z
        if 'w' not in parameters:
            parameters['w'] = 0

        # Flow in Z direction
        if np.size(parameters['w']) == 1:
            # Add uniform flow on Z
            F = F + np.asarray(parameters['w']).item() * Fz

        else:
            # Add non-uniform flow on Z
            w_vec = np.asarray(parameters['w']).ravel(order='F')
            F = F + (
                sps.diags(Fz @ w_vec, 0, shape=(nvoxels, nvoxels), format='csc')
                + sps.diags(w_vec, 0, shape=(nvoxels, nvoxels), format='csc') @ Fz
            )

        # Uniform diffusion in XYZ
        if 'diff' in parameters:
            # Diffusion type
            if np.isscalar(parameters['diff']):
                # Add isotropic diffusion on Z
                F = F - 1j * parameters['diff'] * Fz @ Fz

            else:
                # Update anisotropic diffusion to XYZ
                diff = np.asarray(parameters['diff'])
                F = F - 1j * diff[0, 2] * Fx @ Fz
                F = F - 1j * diff[1, 2] * Fy @ Fz
                F = F - 1j * diff[2, 2] * Fz @ Fz
                F = F - 1j * diff[2, 1] * Fz @ Fy
                F = F - 1j * diff[2, 0] * Fz @ Fx

        # Non-uniform diffusion in XYZ
        all_diff_keys = ['dxx', 'dxy', 'dxz', 'dyx', 'dyy', 'dyz', 'dzx', 'dzy', 'dzz']
        if all(k in parameters for k in all_diff_keys):
            # Update non-uniform diffusion to XYZ
            dxz_vec = np.asarray(parameters['dxz']).ravel(order='F')
            dyz_vec = np.asarray(parameters['dyz']).ravel(order='F')
            dzx_vec = np.asarray(parameters['dzx']).ravel(order='F')
            dzy_vec = np.asarray(parameters['dzy']).ravel(order='F')
            dzz_vec = np.asarray(parameters['dzz']).ravel(order='F')
            F = F - 1j * (
                Fx @ sps.diags(dxz_vec, 0, shape=(nvoxels, nvoxels), format='csc') @ Fz
                + Fy @ sps.diags(dyz_vec, 0, shape=(nvoxels, nvoxels), format='csc') @ Fz
                + Fz @ sps.diags(dzx_vec, 0, shape=(nvoxels, nvoxels), format='csc') @ Fx
                + Fz @ sps.diags(dzy_vec, 0, shape=(nvoxels, nvoxels), format='csc') @ Fy
                + Fz @ sps.diags(dzz_vec, 0, shape=(nvoxels, nvoxels), format='csc') @ Fz
            )

    # Clean up the array
    F = clean_up(spin_system, F, spin_system['tols']['liouv_zero'])

    # Kron up with the spin dimension
    spn_dim = spin_system['bas']['basis'].shape[0]
    # DIV: 62b9dbbe7feb8472f25e76
    if isinstance(F, Polyadic):
        F = polyadic_kron(F, Opium(spn_dim, 1))
    else:
        F = sps.kron(F, sps.eye(spn_dim, dtype=complex, format='csc'), format='csc')

    return F


def _grumble_tensor_fields(parameters: dict, names: list[str], npts: object) -> None:
    """Each supplied diffusion tensor component is real, finite, and shaped like the grid."""
    from spintropy import num2str

    grid = tuple(int(n) for n in np.asarray(npts).ravel())
    for name in names:
        if name not in parameters:
            continue
        field = np.asarray(parameters[name])
        if (
            field.dtype == bool
            or not np.issubdtype(field.dtype, np.number)
            or np.issubdtype(field.dtype, np.complexfloating)
            or field.shape != grid
            or not np.all(np.isfinite(field))
        ):
            raise ValueError(f"parameters['{name}'] must be a real array of dimension {num2str(np.asarray(npts))}")


def _double_precision_array(field: object) -> np.ndarray | None:
    """The field as a float64 array if it is a real and finite double-precision value; otherwise None."""
    if isinstance(field, bool):
        return None
    if isinstance(field, (int, float)):
        field = float(field)

    # A list is the array a caller wrote, and its whole numbers count as doubles; an integer array is refused
    if isinstance(field, (list, tuple)):
        written = np.asarray(field)
        field = written.astype(np.float64) if written.dtype.kind in 'iu' else written
    field = np.asarray(field)
    if field.dtype != np.float64 or not np.all(np.isfinite(field)):
        return None
    return field


def _grumble_velocity_fields(parameters: dict, names: list[str], npts: object) -> None:
    """Each supplied velocity component is a finite real double scalar or an array shaped like the grid."""
    from spintropy import num2str

    grid = tuple(int(n) for n in np.asarray(npts).ravel())
    for name in names:
        if name not in parameters:
            continue
        field = _double_precision_array(parameters[name])
        if field is None or (field.size != 1 and field.shape != grid):
            raise ValueError(
                f"parameters['{name}'] must be a finite real double-precision scalar or array of dimension "
                f'{num2str(np.asarray(npts))}'
            )


def _grumble_velocity_column(parameters: dict, npts: object) -> None:
    """The one-dimensional velocity is a finite real double column vector, or a scalar."""
    if 'u' not in parameters:
        return
    field = _double_precision_array(parameters['u'])
    is_column = field is not None and (field.ndim <= 1 or (field.ndim == 2 and field.shape[1] == 1))
    if field is None or not is_column:
        raise ValueError("parameters['u'] must be a real double-precision column vector.")
    if field.size != 1 and field.size != int(np.asarray(npts).ravel()[0]):
        raise ValueError("the number of elements in parameters['u'] must be equal to parameters['npts']")


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for v2fplanck inputs."""
    if 'npts' not in parameters:
        raise ValueError("the number of points in the spatial grid must be specified in parameters['npts'] field.")

    # Test npts as it was passed, before any cast can truncate a fraction or drop an imaginary part
    npts_raw = np.atleast_1d(np.asarray(parameters['npts'])) if isnumeric(parameters['npts']) else None
    if (
        npts_raw is None
        or (np.iscomplexobj(npts_raw) and np.any(npts_raw.imag != 0))
        or len(npts_raw) < 1
        or len(npts_raw) > 3
        or np.any(np.real(npts_raw) < 1)
        or np.any(np.mod(np.real(npts_raw), 1) != 0)
    ):
        raise ValueError("parameters['npts'] must be a 1, 2 or 3-element row vector of positive integers.")

    # Lay npts out as an integer array
    parameters['npts'] = np.real(npts_raw).astype(int)
    npts = parameters['npts']

    # Check mutual exclusivity of diff and d** fields
    diff_components = ['dxx', 'dxy', 'dxz', 'dyx', 'dyy', 'dyz', 'dzx', 'dzy', 'dzz']
    if 'diff' in parameters and any(k in parameters for k in diff_components):
        raise ValueError("specify either parameters['diff'], or parameters['d**'], but not both.")

    # 1D checks
    if len(npts) == 1:
        if 'v' in parameters or 'w' in parameters:
            raise ValueError("parameters['v'], ['w'] do not apply to one-dimensional samples.")
        extra_keys = ['dxy', 'dxz', 'dyx', 'dyy', 'dyz', 'dzx', 'dzy', 'dzz']
        if any(k in parameters for k in extra_keys):
            raise ValueError('parameters dxy,dxz,dyx,dyy,dyz,dzx,dzy,dzz do not apply to one-dimensional samples.')
        _grumble_velocity_column(parameters, npts)
        if 'dxx' in parameters:
            dxx = np.asarray(parameters['dxx'])
            is_column = dxx.ndim == 1 or (dxx.ndim == 2 and dxx.shape[1] == 1)
            if (
                not np.issubdtype(dxx.dtype, np.number)
                or np.iscomplexobj(dxx)
                or not is_column
                or not np.all(np.isfinite(dxx))
                or np.any(dxx < 0)
            ):
                raise ValueError("parameters['dxx'] must be a non-negative real column vector.")

    # 2D checks
    if len(npts) == 2:
        if 'w' in parameters:
            raise ValueError("parameters['w'] does not apply to two-dimensional samples.")
        extra_keys = ['dxz', 'dyz', 'dzx', 'dzy', 'dzz']
        if any(k in parameters for k in extra_keys):
            raise ValueError('parameters dxz,dyz,dzx,dzy,dzz do not apply to two-dimensional samples.')
        _grumble_velocity_fields(parameters, ['u', 'v'], npts)
        xy_keys = ['dxx', 'dxy', 'dyx', 'dyy']
        _grumble_tensor_fields(parameters, xy_keys, npts)
        if any(k in parameters for k in xy_keys):
            if not all(k in parameters for k in xy_keys):
                raise ValueError('parameters dxx,dxy,dyx,dyy must be specified simultaneously.')

        # The tensor field must be symmetric and positive semidefinite at every voxel
        if all(k in parameters for k in xy_keys):
            dxx = np.asarray(parameters['dxx'], dtype=float)
            dxy = np.asarray(parameters['dxy'], dtype=float)
            dyx = np.asarray(parameters['dyx'], dtype=float)
            dyy = np.asarray(parameters['dyy'], dtype=float)
            sym_scl = max(np.max(np.abs(dxy)), np.max(np.abs(dyx)))
            if np.max(np.abs(dxy - dyx)) > 1e-10 * max(sym_scl, np.finfo(float).eps):
                raise ValueError('the diffusion tensor field must be symmetric at every voxel.')
            d_off = (dxy + dyx) / 2
            # Stack the per-voxel 2x2 tensors and test the spectrum
            d_ten = np.empty((d_off.size, 2, 2))
            d_ten[:, 0, 0] = dxx.ravel(order='F')
            d_ten[:, 0, 1] = d_off.ravel(order='F')
            d_ten[:, 1, 0] = d_off.ravel(order='F')
            d_ten[:, 1, 1] = dyy.ravel(order='F')
            d_eig = np.linalg.eigvalsh(d_ten)
            if np.any(np.min(d_eig, axis=-1) < -20 * np.finfo(float).eps * np.max(np.abs(d_eig), axis=-1)):
                raise ValueError('the diffusion tensor field must be positive semidefinite at every voxel.')

    # 3D checks
    if len(npts) == 3:
        _grumble_velocity_fields(parameters, ['u', 'v', 'w'], npts)
        all_keys = ['dxx', 'dxy', 'dxz', 'dyx', 'dyy', 'dyz', 'dzx', 'dzy', 'dzz']
        _grumble_tensor_fields(parameters, all_keys, npts)
        if any(k in parameters for k in all_keys):
            if not all(k in parameters for k in all_keys):
                raise ValueError('parameters dxx,dxy,dxz,dyx,dyy,dyz,dzx,dzy,dzz must be specified simultaneously.')

        # The tensor field must be symmetric and positive semidefinite at every voxel
        if all(k in parameters for k in all_keys):
            dxx = np.asarray(parameters['dxx'], dtype=float)
            dxy = np.asarray(parameters['dxy'], dtype=float)
            dxz = np.asarray(parameters['dxz'], dtype=float)
            dyx = np.asarray(parameters['dyx'], dtype=float)
            dyy = np.asarray(parameters['dyy'], dtype=float)
            dyz = np.asarray(parameters['dyz'], dtype=float)
            dzx = np.asarray(parameters['dzx'], dtype=float)
            dzy = np.asarray(parameters['dzy'], dtype=float)
            dzz = np.asarray(parameters['dzz'], dtype=float)
            sym_scl = max(
                np.max(np.abs(dxy)),
                np.max(np.abs(dyx)),
                np.max(np.abs(dxz)),
                np.max(np.abs(dzx)),
                np.max(np.abs(dyz)),
                np.max(np.abs(dzy)),
            )
            sym_gap = max(
                np.max(np.abs(dxy - dyx)),
                np.max(np.abs(dxz - dzx)),
                np.max(np.abs(dyz - dzy)),
            )
            if sym_gap > 1e-10 * max(sym_scl, np.finfo(float).eps):
                raise ValueError('the diffusion tensor field must be symmetric at every voxel.')
            s12 = (dxy + dyx) / 2
            m11 = dxx
            s13 = (dxz + dzx) / 2
            m22 = dyy
            s23 = (dyz + dzy) / 2
            m33 = dzz
            # Stack the per-voxel 3x3 tensors and test the spectrum
            d_ten = np.empty((m11.size, 3, 3))
            d_ten[:, 0, 0] = m11.ravel(order='F')
            d_ten[:, 0, 1] = s12.ravel(order='F')
            d_ten[:, 0, 2] = s13.ravel(order='F')
            d_ten[:, 1, 0] = s12.ravel(order='F')
            d_ten[:, 1, 1] = m22.ravel(order='F')
            d_ten[:, 1, 2] = s23.ravel(order='F')
            d_ten[:, 2, 0] = s13.ravel(order='F')
            d_ten[:, 2, 1] = s23.ravel(order='F')
            d_ten[:, 2, 2] = m33.ravel(order='F')
            d_eig = np.linalg.eigvalsh(d_ten)
            if np.any(np.min(d_eig, axis=-1) < -20 * np.finfo(float).eps * np.max(np.abs(d_eig), axis=-1)):
                raise ValueError('the diffusion tensor field must be positive semidefinite at every voxel.')

    # Check diff field
    if 'diff' in parameters:
        diff = parameters['diff']
        if not isinstance(diff, (int, float, np.integer, np.floating, np.ndarray)) or not np.all(
            np.isfinite(np.asarray(diff, dtype=float))
        ):
            raise ValueError("parameters['diff'] must be a finite real scalar or matrix.")
        if np.isscalar(diff) or np.asarray(diff).ndim == 0:
            if diff < 0:
                raise ValueError("parameters['diff'] must be non-negative.")
        else:
            diff = np.asarray(diff, dtype=float)
            if np.linalg.norm(diff - diff.T, 'fro') > 1e-10 * np.linalg.norm(diff, 'fro'):
                raise ValueError("parameters['diff'] matrix must be symmetric.")
            if np.any(np.linalg.eigvals(diff) < 0):
                raise ValueError("parameters['diff'] matrix must have non-negative eigenvalues.")

    # Check dims field
    if 'dims' not in parameters:
        raise ValueError("sample dimensions must be specified in parameters['dims'] field.")

    # Lay a scalar dims out as an array
    parameters['dims'] = np.atleast_1d(np.asarray(parameters['dims'], dtype=float))

    dims = parameters['dims']
    if not isinstance(dims, (list, tuple, np.ndarray)) or any(d <= 0 for d in dims) or not np.all(np.isfinite(dims)):
        raise ValueError("parameters['dims'] must be a row vector of finite positive real numbers.")
    if len(dims) != len(npts):
        raise ValueError("the number of elements in parameters['dims'] and parameters['npts'] must be the same.")

    # Check deriv field
    if 'deriv' not in parameters:
        raise ValueError("differentiation method must be specified in parameters['deriv'] variable.")
    deriv = parameters['deriv']
    if not isinstance(deriv, (list, tuple)) or len(deriv) < 1 or len(deriv) > 2:
        raise ValueError("parameters['deriv'] must be a list with one or two elements.")
    if not isinstance(deriv[0], str) or deriv[0] not in ['period', 'fourier']:
        raise ValueError("the first element of parameters['deriv'] must be 'period' or 'fourier'.")
    if deriv[0] == 'period':
        if len(deriv) != 2:
            raise ValueError(
                "periodic differentiation requires a stencil size in the second element of parameters['deriv']."
            )
        if not isinstance(deriv[1], (int, np.integer)) or deriv[1] != int(deriv[1]) or deriv[1] < 1:
            raise ValueError("stencil size in the second element of parameters['deriv'] must be a positive integer.")
        if deriv[1] > 7:
            raise ValueError('differentiation stencil size greater than 7 is not a good idea - use a bigger grid.')
    if deriv[0] == 'fourier':
        if len(deriv) > 1:
            raise ValueError('stencil size parameter does not apply to Fourier differentiation.')

    # Minimum grid size
    if any(n < 10 for n in npts):
        raise ValueError('a spatial grid with fewer than 10 points is not a good idea - use a bigger grid.')
