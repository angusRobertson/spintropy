"""
Tests graph, geometry, lattice, and coordinate utilities. Syntax:

    test_graph_geometry_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks small graph decompositions, lattice generation,
dihedral angles, coordinate density binning, nearest-spin lookup,
substance and label lookup helpers, and coordinate-derived dipolar
tensor identities.

Translated from test_graph_geometry_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import (
    cubic_lattice,
    dfpt,
    dihedral,
    idxof,
    nearest_spin,
    scomponents,
    which_subst,
    xyz2dd,
    xyz2hfc,
    xyz2pd,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_graph_geometry_suite():
    """Small graph and geometry helpers must reproduce exact combinatorial and tensor references."""

    # Check a two-period cubic lattice coordinate and periodic-cell layout
    sys, inter = cubic_lattice('13C', 1.5, 2)
    coord_obs = _sortrows(np.vstack(inter['coordinates']))
    # fmt: off
    coord_ref = _sortrows(1.5 * np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                                          [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=float))
    # fmt: on
    test_true(
        'cubic_lattice isotope count',
        len(sys['isotopes']) == 8,
        'a two-period cubic lattice contains 2^3 isotope entries',
    )
    test_close(
        'cubic_lattice coordinates',
        coord_obs,
        coord_ref,
        1e-15,
        1e-15,
        'coordinates enumerate all corners of the requested cubic grid',
    )
    test_close(
        'cubic_lattice first pbc vector',
        inter['pbc'][0],
        np.array([3.0, 0.0, 0.0]),
        1e-15,
        1e-15,
        'the first periodic translation is spacing*n_periods along x',
    )

    # Check a right-handed coordinate set with a ninety-degree dihedral
    phi = dihedral(
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 1.0, 1.0]),
    )
    test_close(
        'dihedral right angle magnitude',
        abs(phi),
        90,
        1e-13,
        1e-13,
        'orthogonal adjacent planes give a ninety-degree dihedral magnitude',
    )

    # Check depth-first partitioning on a three-node path graph
    path_graph = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
    subgraphs = dfpt(path_graph, 2)
    subgraph_ref = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
    test_true(
        'dfpt path graph pairs',
        np.array_equal(subgraphs.toarray(), subgraph_ref),
        'size-two connected subgraphs of a three-node path are its two edges',
    )

    # Check strongly connected components on two disconnected two-cycles
    strong_graph = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=bool)
    component_idx = scomponents(strong_graph)
    component_ok = (
        (component_idx[0] == component_idx[1])
        and (component_idx[2] == component_idx[3])
        and (component_idx[0] != component_idx[2])
    )
    test_true(
        'scomponents two cycles',
        component_ok,
        'two disconnected two-cycles form two distinct strongly connected components',
    )

    # Check three-dimensional point-density binning with one discarded point
    points = np.array([[0.25, 0.25, 0.25], [0.75, 0.75, 0.75], [1.25, 0.25, 0.25]])
    density_obs = xyz2pd(points, np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0]), 2, 2, 2)
    density_ref = np.zeros((2, 2, 2))
    # DIV: ced9b6967499b5482ce5a7
    density_ref[0, 0, 0] = 1
    density_ref[1, 1, 1] = 1
    test_close(
        'xyz2pd grid counts',
        density_obs,
        density_ref,
        1e-15,
        1e-15,
        'points inside the grid are counted in their cells and outside points are discarded',
    )

    # Check nearest-spin lookup from Cartesian coordinates
    spin_system = local_geometry_system()
    # DIV: b76600f17ddfd6540bba7b
    near_idx, near_dist = nearest_spin(spin_system, 0)
    test_close(
        'nearest_spin index',
        near_idx,
        2,
        1e-15,
        1e-15,
        'the closest coordinate to spin one is spin three',
    )
    test_close(
        'nearest_spin distance',
        near_dist,
        0.5,
        1e-15,
        1e-15,
        'the nearest-spin distance is the Euclidean coordinate separation',
    )

    # Check label and chemical-substance lookup helpers
    sys['labels'] = ['ha', 'ca', 'hb']
    sys['isotopes'] = ['1H', '13C', '1H']
    # DIV: e6ecc20ffd4dfe6e42f123
    test_close(
        'idxof label lookup',
        idxof(sys, 'ca'),
        1,
        1e-15,
        1e-15,
        'a unique spin label resolves to its isotope-list index',
    )
    # DIV: 6af3936e012819b37a6f1d
    test_close(
        'which_subst same substance',
        which_subst(spin_system, [0, 2]),
        0,
        1e-15,
        1e-15,
        'spins one and three belong to the first chemical substance',
    )

    # Check coordinate-derived dipolar coupling tensor identities on the z axis
    # DIV: f054fbfc22396b24793299
    dip_coupling, alpha, beta, gamma, dip_mat = xyz2dd(
        np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), '1H', '1H', compute_matrix=True
    )
    test_close(
        'xyz2dd z-axis Euler angles',
        np.array([alpha, beta, gamma]),
        np.array([0.0, 0.0, 0.0]),
        1e-13,
        1e-13,
        'a z-axis dipolar vector has zero alpha, beta, and gamma in this convention',
    )
    test_close(
        'xyz2dd axial tensor',
        dip_mat,
        dip_coupling * np.diag([1.0, 1.0, -2.0]),
        1e-10,
        1e-12,
        'a z-axis point dipole gives the axial traceless dipolar tensor',
    )
    dip_half, _, _, _, _ = xyz2dd(
        np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 2.0]), '1H', '1H', compute_matrix=False
    )
    test_close(
        'xyz2dd inverse-cube scaling',
        dip_half,
        dip_coupling / 8,
        1e-8,
        1e-12,
        'doubling the internuclear distance divides the dipolar coupling by eight',
    )

    # Check coordinate-derived hyperfine tensor symmetry and tracelessness
    hfc_one = xyz2hfc(np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]), '1H')
    test_close(
        'xyz2hfc symmetry',
        hfc_one,
        hfc_one.conj().T,
        1e-12,
        1e-12,
        'the point-dipole hyperfine tensor is symmetric',
    )
    test_close(
        'xyz2hfc tracelessness',
        np.trace(hfc_one),
        0,
        1e-12,
        1e-12,
        'the point-dipole hyperfine tensor is traceless',
    )


# Minimal spin_system for geometry and chemical-substance helpers
def local_geometry_system() -> dict:
    """Build a minimal spin_system for the geometry and chemical-substance helpers."""

    # Define spin identities
    spin_system: dict = {'comp': {}, 'chem': {}, 'inter': {}}
    spin_system['comp']['nspins'] = 3
    spin_system['comp']['isotopes'] = ['1H', '13C', '1H']

    # Define the chemical partition
    # DIV: c1142abc6a3a5b67a54ae9
    spin_system['chem']['parts'] = [[0, 2], [1]]

    # Define Cartesian coordinates
    spin_system['inter']['coordinates'] = [
        np.array([0.0, 0.0, 0.0]),
        np.array([2.0, 0.0, 0.0]),
        np.array([0.5, 0.0, 0.0]),
    ]

    return spin_system


def _sortrows(matrix: np.ndarray) -> np.ndarray:
    """Sort the rows of a matrix ascending, by the first column, then the second, and so on."""

    # lexsort takes its primary key last, so the column order is reversed
    # DIV: 6f997d9b6c4853d94fd8b6
    return matrix[np.lexsort(matrix.T[::-1])]
