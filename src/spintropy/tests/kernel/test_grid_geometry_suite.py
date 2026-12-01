"""
Tests grid and spherical geometry helpers. Syntax:

    test_grid_geometry_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks spherical arc and area formulae, Gauss-Legendre exactness,
polar-grid structure, spherical quadrature weights, Voronoi solid angles,
grid products, SHREWD weights, and seeded repulsion-grid invariants.

Translated from test_grid_geometry_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import (
    arclength,
    gaussleg,
    get_hull,
    grid_fibon,
    grid_igloo,
    grid_kron,
    grid_polar,
    grid_test,
    grid_trian,
    ngridpts,
    one_vcell_solidangle,
    repulsion,
    shrewd,
    sphtarea,
    sphtrsubd,
    spin,
    vcell_solidangle,
    voronoisphere,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_grid_geometry_suite():
    """grid helpers must return unit vectors, positive normalised weights, and exact low-order geometry."""

    # Define Cartesian basis vectors on the unit sphere
    # DIV: e39b271bdd231ef1d60334
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.array([0.0, 0.0, 1.0])

    # Check spherical arc lengths between orthogonal and opposite points
    test_close(
        'arclength orthogonal axes',
        arclength(ex, ey),
        np.pi / 2,
        1e-15,
        1e-15,
        'orthogonal unit vectors subtend a quarter great circle',
    )
    test_close(
        'arclength antipodal axes',
        arclength(ex, -ex),
        np.pi,
        1e-15,
        1e-15,
        'antipodal unit vectors subtend half of a great circle',
    )

    # Check the area of the positive-octant spherical triangle
    test_close(
        'sphtarea octant unsigned',
        sphtarea(ex, ey, ez, 'unsigned'),
        np.pi / 2,
        1e-15,
        1e-15,
        'the triangle bounded by three coordinate great circles occupies one eighth of the sphere',
    )
    test_close(
        'sphtarea octant signed orientation',
        sphtarea(ex, ez, ey, 'signed'),
        -np.pi / 2,
        1e-15,
        1e-15,
        'reversing vertex orientation changes the sign of the signed spherical area',
    )

    # Check spherical midpoint subdivision
    rxy, ryz, rzx = sphtrsubd(ex, ey, ez)
    test_close(
        'sphtrsubd xy midpoint',
        rxy,
        (ex + ey) / np.sqrt(2),
        1e-15,
        1e-15,
        'the midpoint of a quadrant arc lies along the normalised chord sum',
    )
    test_close(
        'sphtrsubd unit norms',
        np.array([np.linalg.norm(rxy, 2), np.linalg.norm(ryz, 2), np.linalg.norm(rzx, 2)]),
        np.ones(3),
        1e-15,
        1e-15,
        'subdivision points must stay on the unit sphere',
    )

    # Check Gauss-Legendre quadrature on low-degree polynomials
    xg, wg = gaussleg(-1, 1, 4)
    test_true(
        'gaussleg positive weights',
        np.all(wg > 0),
        'Gauss-Legendre quadrature weights on a finite interval are positive',
    )
    test_true(
        'gaussleg sorted nodes',
        np.all(np.diff(xg) > 0),
        'the returned nodes are sorted in ascending order',
    )
    test_close('gaussleg constant integral', np.sum(wg), 2, 1e-14, 1e-14, 'the integral of one over [-1,1] is two')
    test_close(
        'gaussleg odd integral',
        np.sum(wg * xg),
        0,
        1e-14,
        1e-14,
        'odd functions integrate to zero on a symmetric interval',
    )
    test_close(
        'gaussleg quadratic integral',
        np.sum(wg * xg**2),
        2 / 3,
        1e-14,
        1e-14,
        'the integral of x^2 over [-1,1] is two thirds',
    )

    # Check polar grid point count, radial bounds, and Laplacian nullspace
    _, r_pol, L_pol = grid_polar(4, 2)
    npnts = 3 * (4 - 1) ** 2 + 2 * (4 - 1) + 1
    test_close(
        'grid_polar point count',
        r_pol.size,
        npnts,
        0,
        0,
        'the balanced polar grid has 3*(n-1)^2+2*(n-1)+1 points',
    )
    test_close('grid_polar origin radius', r_pol[0], 0, 1e-15, 1e-15, 'the first polar grid point is the origin')
    test_true(
        'grid_polar radial bounds',
        np.all(r_pol >= 0) and np.max(r_pol) <= 2,
        'all polar grid radii must lie between zero and rmax',
    )
    test_close(
        'grid_polar Laplacian size',
        np.array(L_pol.shape),
        np.array([npnts, npnts]),
        0,
        0,
        'the polar-grid Laplacian acts on one scalar per grid point',
    )
    test_close(
        'grid_polar constant nullspace',
        L_pol @ np.ones((npnts, 1)),
        np.zeros((npnts, 1)),
        1e-12,
        1e-12,
        'the discrete Laplacian of a constant function should vanish',
    )

    # Check Fibonacci grid unit vectors and normalised Voronoi weights
    # DIV: d19102f3667b21f3f57d9c
    alps, bets, gams, whts, _ = grid_fibon('fib', 3)
    xyz = np.column_stack([np.sin(bets) * np.cos(gams), np.sin(bets) * np.sin(gams), np.cos(bets)])
    test_close('grid_fibon point count', whts.size, 7, 0, 0, 'the fib parameter n produces 2*n+1 spherical points')
    test_close(
        'grid_fibon zero alphas',
        alps,
        np.zeros(alps.shape),
        1e-15,
        1e-15,
        'Fibonacci grids are two-angle grids with zero alpha angles',
    )
    test_close(
        'grid_fibon unit vectors',
        np.sqrt(np.sum(xyz**2, axis=1)),
        np.ones(whts.size),
        1e-14,
        1e-14,
        'spherical angles generated by the grid must lie on the unit sphere',
    )
    test_true(
        'grid_fibon positive weights',
        np.all(whts > 0),
        'Voronoi cell weights for a non-degenerate spherical grid are positive',
    )
    test_close(
        'grid_fibon normalised weights',
        np.sum(whts),
        1,
        1e-12,
        1e-12,
        'Spinach stores two-angle spherical quadrature weights normalised to one',
    )

    # Check igloo grid weights on a small deterministic grid
    alps, bets, gams, whts, _ = grid_igloo(4)
    xyz = np.column_stack([np.sin(bets) * np.cos(gams), np.sin(bets) * np.sin(gams), np.cos(bets)])
    test_close(
        'grid_igloo zero alphas',
        alps,
        np.zeros(alps.shape),
        1e-15,
        1e-15,
        'Igloo grids are two-angle grids with zero alpha angles',
    )
    test_close(
        'grid_igloo unit vectors',
        np.sqrt(np.sum(xyz**2, axis=1)),
        np.ones(whts.size),
        1e-14,
        1e-14,
        'igloo grid angles must describe unit vectors',
    )
    test_true(
        'grid_igloo positive weights',
        np.all(whts > 0),
        'Voronoi weights of the igloo grid must be positive',
    )
    test_close(
        'grid_igloo normalised weights',
        np.sum(whts),
        1,
        1e-12,
        1e-12,
        'normalised two-angle spherical grid weights must sum to one',
    )

    # Check a triangular grid without invoking the expensive Voronoi weights
    # DIV: ebeacde4c875e7c5f8c6f4
    alps, bets, gams, _, _ = grid_trian('asg', 2, compute_weights=False)
    xyz = np.column_stack([np.sin(bets) * np.cos(gams), np.sin(bets) * np.sin(gams), np.cos(bets)])
    test_close(
        'grid_trian zero alphas',
        alps,
        np.zeros(alps.shape),
        1e-15,
        1e-15,
        'triangular grids are two-angle grids with zero alpha angles',
    )
    test_close(
        'grid_trian unit vectors',
        np.sqrt(np.sum(xyz**2, axis=1)),
        np.ones(bets.size),
        1e-14,
        1e-14,
        'triangular grid angles must describe unit vectors',
    )

    # Check convex hull facets and directed edge list on a tetrahedron
    # fmt: off
    xyz_tet = np.array([[1.0,  1.0, -1.0, -1.0],
                        [1.0, -1.0,  1.0, -1.0],
                        [1.0, -1.0, -1.0,  1.0]])
    # fmt: on
    xyz_tet = xyz_tet / np.sqrt(np.sum(xyz_tet**2, axis=0))
    theta = np.arccos(xyz_tet[2, :])
    phi = np.arctan2(xyz_tet[1, :], xyz_tet[0, :])
    hull, edges = get_hull(theta, phi, compute_edges=True)
    test_close('get_hull tetrahedron facets', hull.shape[0], 4, 0, 0, 'a tetrahedron has four triangular hull facets')
    test_close(
        'get_hull directed edges',
        edges.shape[0],
        12,
        0,
        0,
        'six undirected tetrahedron edges appear in both directions for plotting',
    )

    # Check Voronoi solid angles on a regular tetrahedron
    vertices, indices, _, sangles = voronoisphere(xyz_tet)
    test_true(
        'voronoisphere positive cells',
        np.all(sangles > 0),
        'regular tetrahedron Voronoi cells must have positive solid angle',
    )
    test_close(
        'voronoisphere total solid angle',
        np.sum(sangles),
        4 * np.pi,
        1e-12,
        1e-12,
        'Voronoi cells tile the whole unit sphere',
    )
    test_close(
        'voronoisphere equal tetrahedron cells',
        sangles,
        np.pi * np.ones(4),
        1e-12,
        1e-12,
        'symmetry gives four equal cells of area pi steradians',
    )
    S_cell = one_vcell_solidangle(vertices[:, indices[0]], xyz_tet[:, 0])
    test_close(
        'one_vcell_solidangle guided cell',
        S_cell,
        sangles[0],
        1e-12,
        1e-12,
        'guided single-cell solid angle must match the Voronoi tessellation result',
    )
    test_close(
        'vcell_solidangle guided cells',
        vcell_solidangle(vertices, indices, xyz_tet),
        sangles,
        1e-12,
        1e-12,
        'guided multi-cell solid angles must match the Voronoi tessellation result',
    )

    # Check direct-product grid weights and cardinality
    # fmt: off
    angles1 = np.array([[0.0,       0.0, 0.0],
                        [np.pi / 2, 0.0, 0.0]])
    angles2 = np.array([[0.0, 0.0,       0.0],
                        [0.0, np.pi / 2, 0.0]])
    # fmt: on
    weights1 = np.array([0.25, 0.75])
    weights2 = np.array([0.4, 0.6])
    angles, weights = grid_kron(angles1, weights1, angles2, weights2)
    test_close(
        'grid_kron point count',
        angles.shape[0],
        4,
        0,
        0,
        'the direct-product grid cardinality is the product of input cardinalities',
    )
    test_close(
        'grid_kron weights',
        weights,
        np.kron(weights1, weights2),
        1e-15,
        1e-15,
        'direct-product quadrature weights are Kronecker products of input weights',
    )

    # Check SHREWD and grid-test invariants at rank zero and one
    weights = shrewd(np.zeros(4), theta, phi, 1, 1e-8)
    test_true(
        'shrewd positive weights',
        np.all(weights > 0),
        'SHREWD weights should remain positive for a symmetric rank-one tetrahedral grid',
    )
    test_close(
        'shrewd normalisation',
        np.sum(weights),
        1,
        1e-12,
        1e-12,
        'SHREWD weights are normalised after solving the spherical-function system',
    )
    # DIV: 07b3442044cd58c16c40f8
    profile = grid_test(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([1.0]), np.array([0]), 'D_lmn')
    test_close(
        'grid_test rank zero residual',
        profile,
        np.zeros(1),
        1e-15,
        1e-15,
        'a single unit-weight point integrates the constant Wigner function exactly',
    )

    # Pin the spatial-grid point estimate as a change detector for the implemented formula
    amps = np.array([0.01, -0.02])
    durs = np.array([1e-3, 2e-3])
    coh_order = 2
    sample_size = 0.01
    # DIV: d7ff8d86c211f44cbf62db
    n_ref = np.ceil(abs(coh_order * spin('1H')[1] * np.sum(np.abs(amps * durs))) * sample_size / np.pi)
    test_close(
        'ngridpts change detector',
        ngridpts(amps, durs, '1H', coh_order, sample_size),
        n_ref,
        0,
        0,
        'change detector: the reference mirrors the implemented worst-case spiral formula, '
        'not an independent derivation',
    )

    # Check seeded repulsion grid invariants without relying on a particular random cloud
    # DIV: de8dd175c2273a0d546c7f
    rng_state = np.random.get_state()
    np.random.seed(1)
    _, bets, gams, whts = repulsion(5, 3, 1)
    np.random.set_state(rng_state)
    xyz = np.column_stack([np.sin(bets) * np.cos(gams), np.sin(bets) * np.sin(gams), np.cos(bets)])
    test_close(
        'repulsion uniform weights',
        whts,
        np.ones(5) / 5,
        1e-15,
        1e-15,
        'repulsion currently assigns uniform quadrature weights',
    )
    test_close(
        'repulsion unit vectors',
        np.sqrt(np.sum(xyz**2, axis=1)),
        np.ones(5),
        1e-14,
        1e-14,
        'repulsion grid angles must describe points on a unit sphere',
    )
