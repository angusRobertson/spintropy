"""
Field swept powder EPR spectra. A rough implementation with ex-
pensive eigenfields algorithm, an explicit spherical grid, and
a hard-coded Lorentzian line shape.

Syntax:

    spec = fieldsweep(spin_system, parameters)

Parameters:

    parameters['grid']       - initial spherical grid, ideally
                               a non-symmetric one to avoid
                               transition degeneracies, a good
                               start is
                               'rep_2ang_100pts_sph'

    parameters['spins']      - a one-element list specifying
                               the spin that is coupled to
                               the microwave field, e.g. ['E']

    parameters['mw_freq']    - microwave frequency, Hz

    parameters['fwhm']       - Lorentzian line FWHM, Tesla

    parameters['window']     - field sweep window in Tesla,
                               as a vector [Bmin, Bmax]

    parameters['npoints']    - number of points in the sweep

    parameters['tm_tol']     - relative transition moment to-
                               lerance, 0.01 is a good start

    parameters['rspt_order'] - perturbation theory order for
                               eigenfields calculation, 2 is
                               a good start; specify inf for
                               exact diagonalisation

    parameters['int_tol']    - powder integration tolerance,
                               a balance between speed and
                               integration accuracy

Outputs:

    spec       - field-swept EPR spectrum

    parameters - not returned: the two fields the function
                 adds, 'b_axis' and 'pp_tol', are written back
                 into the caller's dictionary

Note: irrespective of the actual sweep extents, the magnetic field
      in sys['magnet'] should be set to 1 Tesla.

Note: this experiment should be called directly without a context.

Translated from fieldsweep.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fieldsweep.m

"""

from __future__ import annotations

import operator
import os

import numpy as np

from spintropy import matload
from spintropy import (
    assume,
    eigenfields,
    get_hull,
    hamiltonian,
    mlinspace,
    orientation,
    parfor,
    state,
    voitlander,
)


def _fieldsweep_vertex(n, betas, gammas, spin_system, parameters, Ic, Qc, Iz, Qz, Hmw):
    """One grid vertex of the eigenfields method."""

    # Create a local copy and specify system orientation
    localpar = dict(parameters)
    localpar['orientation'] = [0, betas[n], gammas[n]]

    # Assemble Zeeman and coupling Hamiltonians
    Hz = Iz + orientation(Qz, localpar['orientation'])
    Hc = Ic + orientation(Qc, localpar['orientation'])

    # Submit asynchronous eigenfields calculation job for this vertex
    return eigenfields(spin_system, localpar, Hz, Hc, Hmw)


def _fieldsweep_triangle(triangle, spin_system, parameters, Ic, Iz, Qc, Qz, Hmw):
    """One convex hull triangle of the Voitlander method, given as its three vertex eigensets."""

    # Localise the parameters dictionary, so that the integrator is handed one of its own
    # DIV: 130980ab03bbcd73360427
    localpar = dict(parameters)

    # Call recursive Voitlander integrator
    return voitlander(spin_system, localpar, triangle, Ic, Iz, Qc, Qz, Hmw)


def fieldsweep(spin_system: dict, parameters: dict) -> np.ndarray:
    """Field swept powder EPR spectrum calculation.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.

    parameters : dict
        Experiment parameters dictionary (see module docstring).
        Updated in place with 'b_axis' and 'pp_tol'.

    Returns
    -------
    spec : numpy.ndarray
        Field-swept EPR spectrum, shape (npoints,).
    """

    # Check consistency
    _grumble(spin_system, parameters)

    # Keep a reference to the caller's dictionary, which receives the added fields
    # DIV: 94f8682205e90197b3b04b
    caller_parameters = parameters

    # Shallow copy to avoid mutating the caller's dict
    parameters = dict(parameters)

    # Read a size-one point count as a scalar and a column window as a vector
    # DIV: 5ad0a5f88a4f6e63d0e07f
    window = np.asarray(parameters['window'], dtype=float).ravel(order='F')
    npoints = int(np.asarray(parameters['npoints']).ravel(order='F')[0])

    # Peak position tolerance is quarter a grid pixel
    window_size = np.max(window) - np.min(window)
    parameters['pp_tol'] = 0.25 * window_size / (npoints - 1)

    # Get the Hamiltonians and tidy up their isotropic parts
    Ic, Qc = hamiltonian(assume(spin_system, 'labframe', 'couplings'), compute_aniso=True)
    Iz, Qz = hamiltonian(assume(spin_system, 'labframe', 'zeeman'), compute_aniso=True)
    Ic = (Ic + Ic.conj().T) / 2
    Iz = (Iz + Iz.conj().T) / 2

    # Get the microwave operator (state in Liouville space)
    Hmw = state(spin_system, 'Lx', parameters['spins'][0])

    # Get the initial grid and compute its convex hull
    grid_file = os.path.join(spin_system['sys']['root_dir'], 'kernel', 'grids', parameters['grid'])
    sph_grid = matload(grid_file)
    betas = sph_grid['betas'].ravel()
    gammas = sph_grid['gammas'].ravel()
    hull, _ = get_hull(betas, gammas)
    grid_size = betas.size

    # Make the magnetic field axis
    parameters['b_axis'] = mlinspace(window[0], window[1], npoints)

    # Schedule work
    # DIV: 261f09349e6ac3967857d5
    eigensets = parfor(
        _fieldsweep_vertex,
        range(grid_size),
        (betas, gammas, spin_system, parameters, Ic, Qc, Iz, Qz, Hmw),
    )

    # Add coordinates
    for n in range(grid_size):
        eigensets[n]['xyz'] = np.array(
            [
                np.sin(betas[n]) * np.cos(gammas[n]),
                np.sin(betas[n]) * np.sin(gammas[n]),
                np.cos(betas[n]),
            ]
        )

    # Collect the three vertex eigensets of every convex hull triangle
    triangles = []
    for n in range(hull.shape[0]):
        # Extract triangle vertex indices
        a = hull[n, 0]
        b = hull[n, 1]
        c = hull[n, 2]

        # Extract vertex eigensets
        triangles.append([eigensets[a], eigensets[b], eigensets[c]])

    # Schedule work, then retrieve and sum up cell integrals
    # KEEP: b3162417de4b6aa311ac11
    spec = parfor(
        _fieldsweep_triangle,
        triangles,
        (spin_system, parameters, Ic, Iz, Qc, Qz, Hmw),
        reduction=operator.add,
    )

    # Hand the added fields back through the caller's dictionary
    caller_parameters['pp_tol'] = parameters['pp_tol']
    caller_parameters['b_axis'] = parameters['b_axis']

    return spec


def _grumble(spin_system: dict, parameters: dict) -> None:
    """Consistency enforcement for fieldsweep inputs."""

    if spin_system['inter']['magnet'] != 1:
        raise ValueError('field swept experiment, set sys.magnet=1')

    if 'grid' not in parameters:
        raise ValueError("grid must be specified in parameters['grid'] variable.")
    if not isinstance(parameters['grid'], str):
        raise ValueError("parameters['grid'] must be character string.")

    if 'spins' not in parameters:
        raise ValueError("spin to couple to the microwave field must be specified in parameters['spins'] variable.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 1
        or not isinstance(parameters['spins'][0], str)
    ):
        raise ValueError("parameters['spins'] must be a one-element list of character strings.")

    if 'mw_freq' not in parameters:
        raise ValueError("MW frequency should be specified in parameters['mw_freq'] variable.")
    mw_freq = np.asarray(parameters['mw_freq'])
    if not np.issubdtype(mw_freq.dtype, np.number) or not np.isrealobj(mw_freq) or mw_freq.size != 1:
        raise ValueError("parameters['mw_freq'] must be a real scalar.")

    if 'fwhm' not in parameters:
        raise ValueError("line width should be specified in parameters['fwhm'] variable.")
    fwhm = np.asarray(parameters['fwhm'])
    if not np.issubdtype(fwhm.dtype, np.number) or not np.isrealobj(fwhm) or fwhm.size != 1 or fwhm <= 0:
        raise ValueError("parameters['fwhm'] must be a positive real scalar.")

    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    npoints = np.asarray(parameters['npoints'])
    if (
        not np.issubdtype(npoints.dtype, np.number)
        or not np.isrealobj(npoints)
        or npoints.size != 1
        or npoints <= 1
        or not np.isfinite(npoints)
        or np.mod(npoints, 1) != 0
    ):
        raise ValueError("parameters['npoints'] must be a real integer greater than one.")

    if 'window' not in parameters:
        raise ValueError("sweep window should be specified in parameters['window'] variable.")
    window = np.asarray(parameters['window'])
    if (
        not np.issubdtype(window.dtype, np.number)
        or not np.isrealobj(window)
        or window.size != 2
        or window.ravel(order='F')[1] <= window.ravel(order='F')[0]
    ):
        raise ValueError("parameters['window'] must contain two ascending numbers.")

    if 'tm_tol' not in parameters:
        raise ValueError("transition moment tolerance must be specified in parameters['tm_tol'] variable.")
    tm_tol = np.asarray(parameters['tm_tol'])
    if not np.issubdtype(tm_tol.dtype, np.number) or not np.isrealobj(tm_tol) or tm_tol.size != 1 or tm_tol < 0:
        raise ValueError("parameters['tm_tol'] must be a non-negative real scalar.")

    if 'rspt_order' not in parameters:
        raise ValueError("perturbation theory order must be specified in parameters['rspt_order'] variable.")
    rspt_order = np.asarray(parameters['rspt_order'])
    # DIV: 72fc614b541a83e7b4c41e
    if (
        not np.issubdtype(rspt_order.dtype, np.number)
        or not np.isrealobj(rspt_order)
        or rspt_order.size != 1
        or (not np.isinf(rspt_order) and np.mod(rspt_order, 1) != 0)
        or rspt_order < 0
    ):
        raise ValueError("parameters['rspt_order'] must be a non-negative integer or Inf.")

    if 'int_tol' not in parameters:
        raise ValueError("integration tolerance must be specified in parameters['int_tol'] variable.")
    int_tol = np.asarray(parameters['int_tol'])
    if not np.issubdtype(int_tol.dtype, np.number) or not np.isrealobj(int_tol) or int_tol.size != 1 or int_tol <= 0:
        raise ValueError("parameters['int_tol'] must be a positive real scalar.")
