"""
Tests compact imaging() and meshflow() context hand-off paths. Syntax:

    test_dynamic_fp_contexts()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that both contexts assemble finite, correctly sized
generators and phantom-derived initial and detection states.

Translated from test_dynamic_fp_contexts.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import imaging, meshflow, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_fp_contexts():
    """imaging() and meshflow() must assemble context generators and phantom states with conserved spatial flow."""

    # Exercise the Cartesian-grid imaging context
    local_test_imaging()

    # Exercise the unstructured-mesh flow context
    local_test_meshflow()


def local_test_imaging() -> None:
    """Exercise the Cartesian-grid imaging context."""

    # Build a one-spin spherical-tensor Liouville-space system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0.0]}
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)
    spn_dim = spin_system['bas']['basis'].shape[0]

    # Set a minimal one-dimensional imaging grid
    parameters: dict[str, Any] = {}
    parameters['spins'] = ['1H']
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['dims'] = 0.01
    parameters['npts'] = 10
    parameters['deriv'] = ['period', 3]
    parameters['u'] = 1e-3 * np.ones((parameters['npts'], 1))
    parameters['diff'] = 1e-9

    # Supply relaxation, initial-state, and coil phantoms
    parameters['rlx_ph'] = [np.zeros((parameters['npts'], 1))]
    parameters['rlx_op'] = [sps.csc_matrix((spn_dim, spn_dim))]
    parameters['rho0_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones((parameters['npts'], 1))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]

    # Run the production context into a probe pulse sequence
    answer = imaging(spin_system, local_context_probe, parameters)
    problem_dim = parameters['npts'] * spn_dim

    # Check dimensions of all assembled generators
    test_close(
        'imaging spin dimension',
        answer['spn_dim'],
        spn_dim,
        0,
        0,
        'the context must pass the basis dimension to the pulse sequence',
    )
    test_close(
        'imaging problem dimension',
        answer['problem_dim'],
        problem_dim,
        0,
        0,
        'the Cartesian spatial dimension times spin dimension gives the Fokker-Planck size',
    )
    local_test_square('imaging H size', answer['H'], problem_dim)
    local_test_square('imaging R size', answer['R'], problem_dim)
    local_test_square('imaging K size', answer['K'], problem_dim)
    local_test_square('imaging Fx size', answer['F'], problem_dim)
    local_test_square('imaging Gx size', answer['G'][0], problem_dim)
    # DIV: 3884e7a8d8f7d8880f4037
    test_true(
        'imaging transverse gradients',
        _isempty(answer['G'][1]) and _isempty(answer['G'][2]),
        'one-dimensional imaging grids must leave transverse gradient operators empty',
    )

    # Check phantom state construction and flow conservation
    test_close(
        'imaging rho0 length',
        _numel(answer['rho0']),
        problem_dim,
        0,
        0,
        'one spin state must be placed in every imaging voxel',
    )
    test_close(
        'imaging coil length',
        _numel(answer['coil']),
        problem_dim,
        0,
        0,
        'one detection state must be placed in every imaging voxel',
    )
    # DIV: d9131424b1cc8e8718619b
    test_close(
        'imaging flow conservation',
        np.sum(_full(answer['F']), axis=0),
        np.zeros(problem_dim),
        1e-10,
        1e-10,
        'periodic one-dimensional flow and diffusion must conserve total spatial mass',
    )


def local_test_meshflow() -> None:
    """Exercise the unstructured-mesh flow context."""

    # Build a one-spin spherical-tensor Liouville-space system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0.0]}
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)
    spn_dim = spin_system['bas']['basis'].shape[0]

    # Attach a two-cell Voronoi mesh with one shared boundary
    spin_system['mesh'] = local_two_cell_mesh()
    spc_dim = spin_system['mesh']['vor']['ncells']
    problem_dim = spc_dim * spn_dim

    # Supply operator phantoms and state phantoms
    parameters = {}
    parameters['H_ph'] = [np.ones((spc_dim, 1))]
    parameters['H_op'] = [sps.csc_matrix((spn_dim, spn_dim))]
    parameters['R_ph'] = [np.zeros((spc_dim, 1))]
    parameters['R_op'] = [sps.csc_matrix((spn_dim, spn_dim))]
    parameters['K_ph'] = [np.zeros((spc_dim, 1))]
    parameters['K_op'] = [sps.eye(spn_dim, format='csc')]
    parameters['rho0_ph'] = [np.ones((spc_dim, 1))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones((spc_dim, 1))]
    parameters['coil_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['diff'] = 1e-8

    # Run the production meshflow context into a probe pulse sequence
    answer = meshflow(spin_system, local_context_probe, parameters)

    # Check dimensions of assembled unstructured-mesh generators
    test_close(
        'meshflow spin dimension',
        answer['spn_dim'],
        spn_dim,
        0,
        0,
        'meshflow() must pass the basis dimension to the pulse sequence',
    )
    test_close(
        'meshflow problem dimension',
        answer['problem_dim'],
        problem_dim,
        0,
        0,
        'the mesh cell count times spin dimension gives the Fokker-Planck size',
    )
    local_test_square('meshflow H size', answer['H'], problem_dim)
    local_test_square('meshflow R size', answer['R'], problem_dim)
    local_test_square('meshflow K size', answer['K'], problem_dim)
    local_test_square('meshflow F size', answer['F'], problem_dim)
    test_close(
        'meshflow rho0 length',
        _numel(answer['rho0']),
        problem_dim,
        0,
        0,
        'one spin state must be placed in every active Voronoi cell',
    )
    test_close(
        'meshflow coil length',
        _numel(answer['coil']),
        problem_dim,
        0,
        0,
        'one detection state must be placed in every active Voronoi cell',
    )
    # DIV: d9131424b1cc8e8718619b
    test_close(
        'meshflow flow conservation',
        np.sum(_full(answer['F']), axis=0),
        np.zeros(problem_dim),
        1e-15,
        1e-15,
        'finite-volume mesh diffusion with closed boundaries must conserve total mass',
    )


def local_context_probe(
    _spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list | np.ndarray | sps.spmatrix,
    F: np.ndarray | sps.spmatrix,
) -> dict:
    """Return context products for regression checks."""

    # Return context products for regression checks
    answer = {}
    answer['spc_dim'] = parameters['spc_dim']
    answer['spn_dim'] = parameters['spn_dim']
    answer['problem_dim'] = parameters['spc_dim'] * parameters['spn_dim']
    answer['rho0'] = parameters['rho0']
    answer['coil'] = parameters['coil']
    answer['H'] = H
    answer['R'] = R
    answer['K'] = K
    answer['G'] = G
    answer['F'] = F

    return answer


def local_test_square(label: str, A: np.ndarray | sps.spmatrix, matrix_dim: int) -> None:
    """Check that a context object is a square matrix of the expected size."""

    # Check that a context object is a square matrix of the expected size
    test_close(
        label,
        np.asarray(A.shape),
        np.array([matrix_dim, matrix_dim]),
        0,
        0,
        'context generators must act on the full Fokker-Planck state vector',
    )
    test_true(
        label + ' finite',
        np.all(np.isfinite(_full(A))),
        'assembled context generators must not contain NaN or Inf values',
    )


def local_two_cell_mesh() -> dict:
    """Build the two-cell Voronoi mesh that the meshflow context runs on."""

    # Active mesh vertices are the parents of the two finite-volume cells
    # DIV: 10ded147f2f0a4422143b6
    mesh: dict[str, Any] = {}
    mesh['idx'] = {}
    mesh['idx']['active'] = np.array([0, 1])
    mesh['idx']['triangles'] = np.array([[0, 1, 2]])

    # Voronoi cells share the boundary between vertices one and two
    mesh['vor'] = {}
    mesh['vor']['ncells'] = 2
    mesh['vor']['weights'] = np.array([1.0, 1.0])
    mesh['vor']['cells'] = [[0, 1, 2], [1, 0, 3]]
    mesh['vor']['vertices'] = np.array([[0.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]])

    # Cell-centre coordinates and zero velocity field
    mesh['x'] = np.array([0.0, 1.0])
    mesh['y'] = np.array([0.0, 0.0])
    mesh['u'] = np.array([0.0, 0.0])
    mesh['v'] = np.array([0.0, 0.0])

    return mesh


def _full(a: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Densify a sparse matrix, leave anything else alone."""

    # Sparse matrices carry their dense form behind toarray()
    if sps.issparse(a):
        return a.toarray()

    return np.asarray(a)


def _numel(a: object) -> int:
    """The number of elements: the product of the extents.

    KEEP: 046c3b4395e4e49eb7bbb8
    """

    # scipy sparse .size counts STORED elements, so only .shape gives the element count
    return int(np.prod(np.shape(a)))


def _isempty(a: object) -> bool:
    """True when the value is None or any extent is zero.

    KEEP: 8ead2b43c30d7c2c8245bf
    """

    # An absent value is None here, and np.shape(None) is ()
    if a is None:
        return True

    return int(np.prod(np.shape(a))) == 0
