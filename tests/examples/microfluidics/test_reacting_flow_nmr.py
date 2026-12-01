"""Tests for examples/microfluidics/reacting_flow_nmr.py.

Two hazards, both upstream of any spin dynamics.

``reacting_flow_nmr.m`` hands ``comsol_import`` a list of 34 vertices to switch
off, numbered the way MATLAB numbers the cropped mesh: from 1, because
``comsol_mesh.m`` adds one to every index in the file and ``mesh_crop.m``
renumbers through ``ismember`` positions. ``comsol_import`` is 0-based from end
to end, so the same vertex is one lower there, and the list has to be rebased
on the way in. Copied verbatim, it switches off each intended vertex's
neighbour; two of the vertices it then leaves on have unbounded Voronoi cells,
and ``mesh_vorn`` refuses them before anything is simulated. The active set
also decides which cells the RF coil phantom covers.

In ``reacting_flow_nmr.m``, ``mesh.x`` is ``nan(npts,1)``, so
``coil_ph`` is an ncells x 1 COLUMN and ``kron(coil_ph, coil)`` stacks one copy
of the (N,1) detection state per cell into an (ncells*N) x 1 column -- the same
cell-major layout as the ``cell2mat`` initial condition that
``hdot(coil,eta)`` reads out against. The example's ``coil_ph`` is 1-D, which
``sps.kron`` reads as a 1 x ncells ROW, giving an N x ncells matrix that
``hdot`` refuses on its shape check, so the example reshapes it into a column
before the product.

The example as written is in the hours tier and runs a parfor, so it is not run
here. What is run is the example's OWN code, read out of its source: its
``comsol`` construction fed to the real ``comsol_import``, its coil-phantom
statements on the resulting mesh, and its ``coil = sps.kron(...)`` expression on
a stand-in state. Ground truth:

- MATLAB R2026a, ``comsol_import`` alone on the same input:
  ``ncells=2659``, 2693 first-guess active vertices, 34 removed, and
  ``mesh.idx.active`` equal to ``comsol_import``'s plus one, element for
  element, with a 1-based index sum of 4585757. With the list shifted UP by
  one, MATLAB raises ``vertices 3372  3386 have unbounded Voronoi cells``,
  ``comsol_import``'s ``3371 3385`` plus one;
- MATLAB R2026a, the ``.m``'s coil phantom on that mesh:
  ``coil_ph`` is 2659 x 1 with 143 nonzeros at 1-based positions summing to
  241416, the first at 1520 and the last at 1857;
- MATLAB R2026a: ``kron`` of a 5 x 1 column with a 3 x 1 sparse column is
  15 x 1.

Coverage: SCOPE31-PARTIAL -- the inactivated vertex list, the coil phantom, the
detection-state orientation and the interpolants. The simulation itself is
covered only by the corpus run.
"""

from __future__ import annotations

import ast
import inspect

import matplotlib

matplotlib.use('Agg')

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.interpolate import Akima1DInterpolator

from spintropy import comsol_import, hdot
from spintropy.examples.microfluidics import reacting_flow_nmr as module

# MATLAB R2026a, comsol_import on the same comsol structure
MATLAB_NCELLS = 2659
MATLAB_ACTIVE_INDEX_SUM = 4585757

# MATLAB R2026a, the .m's coil phantom on that mesh
MATLAB_COIL_CELLS = 143
MATLAB_COIL_POSITION_SUM = 241416
MATLAB_COIL_FIRST = 1520
MATLAB_COIL_LAST = 1857

# A stand-in for the example's coil phantom and 1H L+ state: deliberately five
# cells against three states, so that a transposed result cannot hide behind a
# square shape
PHANTOM = np.array([0.0, 1.0, 1.0, 0.0, 1.0])
SINGLE_CELL_STATE = sps.csc_matrix(np.array([[1.0], [2.0j], [3.0]]))

# griddedInterpolant(GRID,VALUES,'makima','none') at QUERY, MATLAB R2025b
GRID = np.array([0.0, 1.0, 2.0, 3.5, 4.0, 6.0, 7.0, 8.5, 10.0])
VALUES = np.array([0.0, 0.0, 0.0, 1.0, 3.0, 3.0, 2.0, 2.5, 2.5])
QUERY = np.array([0.5, 1.5, 2.75, 3.75, 5.0, 6.5, 7.75, 9.25])
MATLAB_MAKIMA = np.array(
    [
        0.0,
        0.0,
        0.2857142857142857,
        2.0191029900332227,
        3.4049544994944387,
        2.4021739130434785,
        2.2355769230769234,
        2.5378605769230766,
    ]
)


def _example_function() -> ast.FunctionDef:
    """The parsed body of reacting_flow_nmr()."""
    tree = ast.parse(inspect.getsource(module))
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'reacting_flow_nmr')


def _assigns(statement: ast.stmt, names: set[str]) -> bool:
    """True for `name = ...` and `name[...] = ...` with name in `names`."""
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
        return False
    target = statement.targets[0]
    if isinstance(target, ast.Subscript):
        target = target.value
    return isinstance(target, ast.Name) and target.id in names


def _run_example_statements(names: set[str], namespace: dict) -> dict:
    """Run the top-level statements of reacting_flow_nmr() that assign `names` -- and only those."""
    statements = [s for s in _example_function().body if _assigns(s, names)]
    exec(compile(ast.Module(body=statements, type_ignores=[]), module.__file__, 'exec'), namespace)
    return namespace


def _example_coil(coil_ph: np.ndarray, coil: sps.spmatrix) -> sps.spmatrix:
    """Evaluate the example's own `coil = sps.kron(...)` right-hand side on the given inputs."""
    values = [
        node.value
        for node in ast.walk(_example_function())
        if _assigns(node, {'coil'}) and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == 'sps.kron'
    ]
    assert len(values) == 1
    expression = compile(ast.Expression(body=values[0]), module.__file__, 'eval')
    return eval(expression, {'np': np, 'sps': sps, 'coil_ph': coil_ph, 'coil': coil})


def _example_interpolants(chem_time_grid: np.ndarray, chem_traj: np.ndarray) -> dict:
    """Run the example's own loop over cells that fills `A_interp` to `D_interp`, on the given trajectory."""
    loops = [s for s in _example_function().body if isinstance(s, ast.For) and 'Akima1DInterpolator' in ast.unparse(s)]
    assert len(loops) == 1
    namespace = dict(vars(module))
    namespace.update(chem_time_grid=chem_time_grid, chem_traj=chem_traj, ncells=chem_traj.shape[1])
    namespace.update(A_interp=[], B_interp=[], C_interp=[], D_interp=[])
    exec(compile(ast.Module(body=loops, type_ignores=[]), module.__file__, 'exec'), namespace)
    return namespace


@pytest.fixture(scope='module')
def comsol() -> dict:
    """The example's comsol structure, exactly as reacting_flow_nmr() builds it."""
    built = _run_example_statements({'comsol'}, dict(vars(module)))['comsol']
    assert set(built) == {'mesh_file', 'velo_file', 'crop', 'inactivate'}
    return built


@pytest.fixture(scope='module')
def mesh(comsol) -> dict:
    """The mesh reacting_flow_nmr() gets back from comsol_import."""
    return comsol_import(dict(comsol))


def test_each_interpolant_is_griddedinterpolants_makima_of_its_own_row_and_cell():
    """`griddedInterpolant(chem_time_grid,squeeze(chem_traj(k,n,:)),'makima','none')` for A to D and every cell.

    The example's loop runs on a grid where original Akima differs from MATLAB's
    values, which are the reference. makima scales with its data, so a different
    multiple of VALUES in each row and cell shows that each interpolant reads its
    own. Outside the grid `'none'` is NaN, measured on the same grid.
    """
    assert np.max(np.abs(Akima1DInterpolator(GRID, VALUES)(QUERY) - MATLAB_MAKIMA)) > 1e-3
    ncells = 2
    multiples = np.array([[(row + 1.0) * (10.0**cell) for cell in range(ncells)] for row in range(5)])
    interpolants = _example_interpolants(GRID, multiples[:, :, np.newaxis] * VALUES)
    for row, name in enumerate(('A_interp', 'B_interp', 'C_interp', 'D_interp')):
        assert len(interpolants[name]) == ncells
        for cell, interpolant in enumerate(interpolants[name]):
            expected = multiples[row, cell] * MATLAB_MAKIMA
            np.testing.assert_allclose(interpolant(QUERY), expected, rtol=1e-13, atol=1e-14)
            assert np.all(np.isnan(interpolant([GRID[0] - 0.5, GRID[-1] + 0.5])))


def test_the_last_row_of_the_last_cell_gives_the_modified_akima_value_worked_by_hand():
    """D of the last cell holds VALUES and everything else is zero, as a cell a substance never reaches is.

    The secants of GRID and VALUES are 0, 0, 2/3, 4, 0, -1, 1/3, 0. A breakpoint's
    slope is (w1*s[k-1] + w2*s[k])/(w1 + w2), with w1 = |s[k+1] - s[k]| + |s[k+1] + s[k]|/2
    and w2 = |s[k-1] - s[k-2]| + |s[k-1] + s[k-2]|/2. That gives 8/7 at 3.5, 36/43 at 4
    and -18/23 at 6. A cubic's midpoint is the mean of its ends plus h*(left - right)/8,
    so 2 + 23/1204 at 3.75 and 3 + 801/1978 at 5. Original Akima gives 2 + 5/364 at 3.75.
    Every weight of an all-zero curve is zero, and its value stays zero, not NaN, as
    `griddedInterpolant` measured on zeros.
    """
    chem_traj = np.zeros((4, 2, GRID.size))
    chem_traj[3, 1, :] = VALUES
    interpolants = _example_interpolants(GRID, chem_traj)
    assert interpolants['D_interp'][1](3.75) == pytest.approx(2 + 23 / 1204, rel=1e-14)
    assert interpolants['D_interp'][1](5.0) == pytest.approx(3 + 801 / 1978, rel=1e-14)
    for name, cell in (('A_interp', 0), ('B_interp', 1), ('C_interp', 0), ('D_interp', 0)):
        assert np.array_equal(interpolants[name][cell](QUERY), np.zeros(QUERY.size))


def test_the_mesh_keeps_matlabs_2659_active_cells(mesh):
    """MATLAB R2026a: mesh.vor.ncells is 2659 on this input."""
    assert mesh['vor']['ncells'] == MATLAB_NCELLS
    assert mesh['idx']['active'].size == MATLAB_NCELLS


def test_the_active_set_is_matlabs_minus_one(mesh):
    """MATLAB mesh.idx.active == comsol_import's active + 1, checked through its 1-based index sum."""
    assert int(np.sum(mesh['idx']['active'] + 1)) == MATLAB_ACTIVE_INDEX_SUM


def test_the_coil_phantom_covers_matlabs_cells(mesh):
    """The .m's coil phantom on the example's own mesh: the same 143 cells as MATLAB."""
    coil_ph = _run_example_statements({'active_idx', 'coil_ph'}, {'spin_system': {'mesh': mesh}})['coil_ph']
    positions = np.flatnonzero(coil_ph) + 1

    assert coil_ph.shape == (MATLAB_NCELLS,)
    assert positions.size == MATLAB_COIL_CELLS
    assert int(positions.sum()) == MATLAB_COIL_POSITION_SUM
    assert (positions[0], positions[-1]) == (MATLAB_COIL_FIRST, MATLAB_COIL_LAST)


def test_the_detection_state_is_one_column_of_ncells_times_n_rows():
    """The .m's kron(coil_ph, coil) of two columns is a column."""
    coil = _example_coil(PHANTOM, SINGLE_CELL_STATE)

    assert coil.shape == (PHANTOM.size * SINGLE_CELL_STATE.shape[0], 1)


def test_the_detection_state_is_laid_out_cell_by_cell():
    """The .m stacks eta one cell's state after another; the coil must match."""
    coil = _example_coil(PHANTOM, SINGLE_CELL_STATE)
    expected = np.concatenate([weight * SINGLE_CELL_STATE.toarray() for weight in PHANTOM])

    np.testing.assert_array_equal(sps.csr_matrix(coil).toarray(), expected)


def test_hdot_reads_the_detection_state_against_a_stacked_state_as_a_scalar():
    """The .m's current_fid(1)=hdot(coil,eta) -- a number, not a shape error."""
    coil = _example_coil(PHANTOM, SINGLE_CELL_STATE)
    eta = np.arange(1.0, PHANTOM.size * SINGLE_CELL_STATE.shape[0] + 1.0).reshape(-1, 1)
    expected = np.sum(np.conj(np.kron(PHANTOM.reshape(-1, 1), SINGLE_CELL_STATE.toarray())) * eta)

    assert complex(hdot(coil, eta)) == pytest.approx(complex(expected), rel=1e-15)
