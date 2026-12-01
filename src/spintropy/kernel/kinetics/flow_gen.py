"""
Hydrodynamic flow generator on a mesh. Builds diffusion and flow
generator using the mesh parameters in the spin_system dictionary.

Syntax:

    F = flow_gen(spin_system, parameters)

Parameters:

    spin_system    - Spinach system descriptor dictionary containing
                     mesh subfields produced by COMSOL import functions

    parameters['diff'] - diffusion coefficient, m^2/s

Outputs:

    F - spatial motion generator matrix with the dimension equal
        to the number of Voronoi cells of the mesh

Translated from flow_gen.m

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=flow_gen.m

"""

from __future__ import annotations

import time
import numpy as np
import scipy.sparse as sps

from spintropy import num2str, report


def flow_gen(spin_system: dict, parameters: dict) -> sps.spmatrix:
    """Build the diffusion and flow generator matrix on the mesh
    described in spin_system['mesh'].

    Parameters
    ----------
    spin_system : dict
        Must contain spin_system['mesh'] with Voronoi tessellation
        information.

    parameters : dict
        Must contain parameters['diff'] (diffusion coefficient in
        m^2/s). Defaults to 0 if not supplied.

    Returns
    -------
    scipy.sparse.csc_matrix
        Spatial motion generator matrix.
    """

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Default is zero diffusion coefficient
    if 'diff' not in parameters:
        parameters['diff'] = 0

    # Check consistency
    _grumble(spin_system, parameters)

    # Update the user and get the timer going
    report(spin_system, 'building diffusion and flow generator...')
    timer_diff_flow = time.time()

    # Substructure pull
    mesh = spin_system['mesh']
    ncells = mesh['vor']['ncells']

    # Take Voronoi cell areas into account
    weights = np.asarray(mesh['vor']['weights']).ravel()
    A_forw = sps.diags(weights, 0, shape=(ncells, ncells), format='csc')
    A_back = sps.diags(1.0 / weights, 0, shape=(ncells, ncells), format='csc')

    # Build flow index (accumulate triplets)
    all_rows = []
    all_cols = []
    all_vals = []

    for k in range(ncells):
        # Pull out cell area
        A_k = weights[k]

        # Find the parent vertex
        parent_vertex = mesh['idx']['active'][k]

        # Find triangles containing parent vertex
        triangles = mesh['idx']['triangles']
        nearby_mask = np.any(triangles == parent_vertex, axis=1)
        nearby_triangles = triangles[nearby_mask, :]

        # Collect all nearby vertices
        nearby_vertices = np.setdiff1d(nearby_triangles.ravel(), [parent_vertex])

        # Find the Voronoi cells they are parenting
        active = np.asarray(mesh['idx']['active'])
        nearby_cells = np.where(np.isin(active, nearby_vertices))[0]

        # Loop over nearby cells
        for m in nearby_cells:
            # See if they share a boundary
            shared_pts = np.intersect1d(mesh['vor']['cells'][k], mesh['vor']['cells'][m])

            if len(shared_pts) == 2:
                # Determine boundary length
                v1 = mesh['vor']['vertices'][shared_pts[0], :]
                v2 = mesh['vor']['vertices'][shared_pts[1], :]
                b_km = np.linalg.norm(v1 - v2, 2)

                # Distance vector between Voronoi cell centres
                r_km = np.array(
                    [mesh['x'][active[m]] - mesh['x'][active[k]], mesh['y'][active[m]] - mesh['y'][active[k]]]
                )

                # Velocity in the current and the adjacent cell
                v_m = np.array([mesh['u'][active[m]], mesh['v'][active[m]]])
                v_k = np.array([mesh['u'][active[k]], mesh['v'][active[k]]])

                # Flow contribution to the off-diag part
                r_km_norm = np.linalg.norm(r_km, 2)
                F_km = -(1.0 / A_k) * (b_km / r_km_norm) * np.dot((v_m + v_k) / 2.0, r_km) / 2.0

                # Flow goes one way
                if F_km > 0:
                    all_rows.append(k)
                    all_cols.append(m)
                    all_vals.append(F_km)
                else:
                    all_rows.append(m)
                    all_cols.append(k)
                    all_vals.append(-F_km)

                # Diffusion into the neighbour, its own iteration adds the reverse
                D_km = (1.0 / A_k) * (b_km / r_km_norm) * parameters['diff']
                all_rows.append(m)
                all_cols.append(k)
                all_vals.append(D_km)

    # Build and balance the flow generator
    rows = np.array(all_rows, dtype=int)
    cols = np.array(all_cols, dtype=int)
    vals = np.array(all_vals, dtype=float)
    F = sps.csc_matrix((vals, (rows, cols)), shape=(ncells, ncells))
    F = F - sps.diags(np.asarray(F.sum(axis=0)).ravel(), 0, shape=(ncells, ncells), format='csc')
    F = A_back @ F @ A_forw

    # Report the time taken
    elapsed = time.time() - timer_diff_flow
    report(spin_system, 'diffusion and flow generator build time: ' + num2str(elapsed) + ' seconds')

    return F


def _grumble(spin_system: dict, parameters: dict) -> None:
    """Input validation for flow_gen."""

    if 'mesh' not in spin_system:
        raise ValueError('mesh information is missing from the spin_system structure.')

    if 'idx' not in spin_system['mesh']:
        raise ValueError('indexing information is missing from spin_system.mesh structure.')

    if 'vor' not in spin_system['mesh']:
        raise ValueError('Voronoi tessellation information is missing from spin_system.mesh structure.')

    if 'diff' not in parameters:
        raise ValueError('diffusion coefficient must be specified in parameters.diff variable.')

    if (
        not isinstance(parameters['diff'], (int, float, np.integer, np.floating))
        or not np.isreal(parameters['diff'])
        or not np.isscalar(parameters['diff'])
        or not np.isfinite(parameters['diff'])
        or parameters['diff'] < 0
    ):
        raise ValueError('parameters.diff must be a finite non-negative real scalar.')


# A disbelieving production team on a BBC Radio 4 arts programme
# once heard one of their contributors use a c-word during enthu-
# siastic praise for a video installation which -- in their view
# -- symbolised a part of the female anatomy. Nervously checking
# the call log later, the team were amazed to find a total lack
# of response. Until, that is, they reached the listener who had
# been "absolutely disgusted to hear someone on the programme
# use a split infinitive".
#
# https://www.spectator.co.uk/article/the-art-of-swearing/
