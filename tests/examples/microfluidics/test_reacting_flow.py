"""Tests for examples/microfluidics/reacting_flow.py.

``reacting_flow.m`` hands ``comsol_import`` a list of 34 vertices to
switch off, numbered the way MATLAB numbers the cropped mesh: from 1, because
``comsol_mesh.m`` adds one to every index in the file and ``mesh_crop.m``
renumbers through ``ismember`` positions. ``comsol_import`` is 0-based
from end to end, so the same vertex is one lower there, and the list has to be
rebased on the way in. Copied verbatim, it switches off each intended vertex's
neighbour; two of the vertices it then leaves on have unbounded Voronoi cells,
and ``mesh_vorn`` refuses them before anything is simulated.

The example as written runs 280 chemistry steps over every cell, so it is not
run here. What is run is the example's OWN ``comsol`` construction, read out of
its source, fed to the real ``comsol_import``. Ground truth:

- MATLAB R2026a, ``comsol_import`` alone on the same input:
  ``ncells=2659``, 2693 first-guess active vertices, 34 removed, and
  ``mesh.idx.active`` equal to ``comsol_import``'s plus one, element for
  element, with a 1-based index sum of 4585757. With the list shifted UP by
  one -- what the list copied verbatim amounts to -- MATLAB raises
  ``vertices 3372  3386 have unbounded Voronoi cells``, ``comsol_import``'s
  ``3371 3385`` plus one. The same 2659 is hard-coded in the sibling
  ``plain_diff.m`` and ``plain_flow.m``, which carry the identical list.

Coverage: SCOPE31-PARTIAL -- the inactivated vertex list only. The reacting
flow simulation itself is covered only by the corpus run.
"""

from __future__ import annotations

import ast
import inspect

import matplotlib

matplotlib.use('Agg')

import numpy as np
import pytest

from spintropy import comsol_import
from spintropy.examples.microfluidics import reacting_flow as module

# MATLAB R2026a, comsol_import on the same comsol structure
MATLAB_NCELLS = 2659
MATLAB_ACTIVE_INDEX_SUM = 4585757


def _builds_comsol(statement: ast.stmt) -> bool:
    """True for `comsol = ...` and `comsol[...] = ...`."""
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
        return False
    target = statement.targets[0]
    if isinstance(target, ast.Subscript):
        target = target.value
    return isinstance(target, ast.Name) and target.id == 'comsol'


def _example_comsol() -> dict:
    """Run the statements of reacting_flow() that build `comsol` -- and only those -- and return it."""
    tree = ast.parse(inspect.getsource(module))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'reacting_flow')
    statements = [s for s in function.body if _builds_comsol(s)]
    namespace = dict(vars(module))
    exec(compile(ast.Module(body=statements, type_ignores=[]), module.__file__, 'exec'), namespace)
    return namespace['comsol']


@pytest.fixture(scope='module')
def comsol() -> dict:
    """The example's comsol structure, exactly as reacting_flow() builds it."""
    built = _example_comsol()
    assert set(built) == {'mesh_file', 'velo_file', 'crop', 'inactivate'}
    return built


@pytest.fixture(scope='module')
def mesh(comsol) -> dict:
    """The mesh reacting_flow() gets back from comsol_import."""
    return comsol_import(dict(comsol))


def test_the_mesh_keeps_matlabs_2659_active_cells(mesh):
    """MATLAB R2026a: mesh.vor.ncells is 2659 on this input."""
    assert mesh['vor']['ncells'] == MATLAB_NCELLS
    assert mesh['idx']['active'].size == MATLAB_NCELLS


def test_the_active_set_is_matlabs_minus_one(mesh):
    """MATLAB mesh.idx.active == comsol_import's active + 1, checked through its 1-based index sum."""
    assert int(np.sum(mesh['idx']['active'] + 1)) == MATLAB_ACTIVE_INDEX_SUM
