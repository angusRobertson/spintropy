"""
Returns gradient operators within the Fokker-Planck formalism
used in the imaging module of Spinach. Syntax:

    G = g2fplanck(spin_system, parameters)

Parameters:

    parameters['dims']    - a list with one, two or three
                            elements giving the dimensions
                            of the box, metres

    parameters['npts']    - a list with one, two or three
                            elements giving number of points
                            in each dimension of the box

Outputs:

    G - a list with the three gradient operators ordered
        as [Gx, Gy, Gz], normalised to 1 T/m. None for
        non-existent dimensions.

Note: gradients are assumed to be linear and centered on the
      middle of the sample.

Note: the direct product order is Z(x)Y(x)X(x)Spin, this cor-
      responds to a column-wise vectorization of a 3D array
      with dimensions ordered as [X Y Z].

Note: polyadic objects are returned, use inflate() to get the
      corresponding sparse matrix.

Translated from g2fplanck.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il
    mariagrazia.concilio@sjtu.edu.cn

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=g2fplanck.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import hamiltonian, assume, mlinspace, Polyadic, Opium, euler2dcm


def g2fplanck(
    spin_system: dict,
    parameters: dict,
) -> list:
    """
    Returns gradient operators within the Fokker-Planck formalism.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object.

    parameters : dict
        Must contain 'dims' and 'npts' keys. Optionally
        contains 'grad_angles' for gradient rotation.

    Returns
    -------
    G : list
        A list [Gx, Gy, Gz] of gradient operators normalised
        to 1 T/m. None for non-existent dimensions.
    """

    # Check consistency
    _grumble(spin_system, parameters)

    # Call Spinach to build magnet Zeeman Hamiltonian (per Tesla)
    H, _ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'))
    magnet = spin_system['inter']['magnet']

    # Divide the real and imaginary parts of the stored elements by the magnet apart, each in one rounding
    # KEEP: 443e219c7e36df39603204
    elements = H.data if sps.issparse(H) else np.asarray(H)
    if np.iscomplexobj(elements):
        per_tesla = np.empty_like(elements)
        per_tesla.real = elements.real / magnet
        per_tesla.imag = elements.imag / magnet
    else:
        per_tesla = elements / magnet
    if sps.issparse(H):
        H = H.copy()
        H.data = per_tesla
    else:
        H = per_tesla

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Empty arrays as default
    # DIV: 5ac7f17828481924e2ce7d
    Gx = None
    Gy = None
    Gz = None

    # Determine number of spatial dimensions and ensure list access
    npts_arr = np.atleast_1d(np.asarray(parameters['npts']))
    ndims = npts_arr.size
    if not isinstance(parameters['npts'], (list, np.ndarray)):
        parameters['npts'] = npts_arr.tolist()
    if not isinstance(parameters['dims'], (list, np.ndarray)):
        parameters['dims'] = np.atleast_1d(np.asarray(parameters['dims'])).tolist()

    # Build gradient operators
    if ndims == 1:
        # Generate normalized gradient operators in 1D
        gx_diag = mlinspace(-0.5, 0.5, parameters['npts'][0])
        Gx_sp = sps.diags(gx_diag, 0, shape=(parameters['npts'][0], parameters['npts'][0]), format='csc')
        Gx = parameters['dims'][0] * Polyadic([[Gx_sp, H]])

    elif ndims == 2:
        # Generate normalized gradient operators in 2D
        gx_diag = parameters['dims'][0] * mlinspace(-0.5, 0.5, parameters['npts'][0])
        gy_diag = parameters['dims'][1] * mlinspace(-0.5, 0.5, parameters['npts'][1])
        Gx_sp = sps.diags(gx_diag, 0, shape=(parameters['npts'][0], parameters['npts'][0]), format='csc')
        Gy_sp = sps.diags(gy_diag, 0, shape=(parameters['npts'][1], parameters['npts'][1]), format='csc')
        Gx = Polyadic([[Opium(parameters['npts'][1], 1), Gx_sp, H]])
        Gy = Polyadic([[Gy_sp, Opium(parameters['npts'][0], 1), H]])

        # Rotate gradients if necessary
        if 'grad_angles' in parameters:
            theta = parameters['grad_angles']
            R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            Gx_new = Gx * R[0, 0] + Gy * R[0, 1]
            Gy_new = Gx * R[1, 0] + Gy * R[1, 1]
            Gx = Gx_new
            Gy = Gy_new

    elif ndims == 3:
        # Generate normalized gradient operators in 3D
        gx_diag = parameters['dims'][0] * mlinspace(-0.5, 0.5, parameters['npts'][0])
        gy_diag = parameters['dims'][1] * mlinspace(-0.5, 0.5, parameters['npts'][1])
        gz_diag = parameters['dims'][2] * mlinspace(-0.5, 0.5, parameters['npts'][2])
        Gx_sp = sps.diags(gx_diag, 0, shape=(parameters['npts'][0], parameters['npts'][0]), format='csc')
        Gy_sp = sps.diags(gy_diag, 0, shape=(parameters['npts'][1], parameters['npts'][1]), format='csc')
        Gz_sp = sps.diags(gz_diag, 0, shape=(parameters['npts'][2], parameters['npts'][2]), format='csc')
        Gx = Polyadic([[Opium(parameters['npts'][2], 1), Opium(parameters['npts'][1], 1), Gx_sp, H]])
        Gy = Polyadic([[Opium(parameters['npts'][2], 1), Gy_sp, Opium(parameters['npts'][0], 1), H]])
        Gz = Polyadic([[Gz_sp, Opium(parameters['npts'][1], 1), Opium(parameters['npts'][0], 1), H]])

        # Rotate gradients if necessary
        if 'grad_angles' in parameters:
            R = euler2dcm(parameters['grad_angles'])
            Gx_new = Gx * R[0, 0] + Gy * R[0, 1] + Gz * R[0, 2]
            Gy_new = Gx * R[1, 0] + Gy * R[1, 1] + Gz * R[1, 2]
            Gz_new = Gx * R[2, 0] + Gy * R[2, 1] + Gz * R[2, 2]
            Gx = Gx_new
            Gy = Gy_new
            Gz = Gz_new

    else:
        # Complain and bomb out
        raise ValueError('incorrect number of spatial dimensions.')

    # Pack the operators
    G = [Gx, Gy, Gz]

    return G


def _grumble(
    spin_system: dict,
    parameters: dict,
) -> None:
    """Consistency enforcement for g2fplanck inputs."""
    if spin_system['inter']['magnet'] == 0:
        raise ValueError('the primary magnet field must be non-zero.')

    if 'dims' not in parameters:
        raise ValueError("sample dimensions must be specified in parameters['dims'] field.")
    dims = np.atleast_1d(np.asarray(parameters['dims']))
    if not np.isrealobj(dims) or np.any(dims <= 0) or dims.size < 1 or dims.size > 3:
        raise ValueError("parameters['dims'] must be a vector with one, two or three positive real elements.")

    if 'npts' not in parameters:
        raise ValueError("grid point counts must be specified in parameters['npts'] field.")
    npts = np.atleast_1d(np.asarray(parameters['npts']))
    if not np.isrealobj(npts) or np.any(npts < 1) or np.any(np.mod(npts, 1) != 0) or npts.size < 1 or npts.size > 3:
        raise ValueError("parameters['npts'] must be a vector with one, two or three positive integer elements.")

    if dims.size != npts.size:
        raise ValueError("parameters['dims'] and parameters['npts'] must have the same number of elements.")
