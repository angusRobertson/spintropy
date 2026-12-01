"""Tests for interfaces/comsol/comsol_mesh.py.

comsol_mesh.m reads with fgetl, which returns -1 at the end of the file, and contains(-1,...) raises, so a mesh
with a missing section stops with an error. Python's readline returns '' for ever, so each scroll needs a test
of its own. COMSOL writes only the element types a mesh has, so a triangle-only export has no quad section.

The file object here counts the reads past the end of the file and fails the test on the thousandth, so a loop
that never ends shows as a failure and not as a hung suite.

The .m fills its index arrays with NaN before it reads them, and every row is then read or the read stops with
an error, so no consumer sees what they were filled with. NaN has no integer value: an integer array filled
with it makes numpy warn ('invalid value encountered in cast') on every read of a mesh.
"""

from __future__ import annotations

import importlib
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

comsol_mesh_module = importlib.import_module('spintropy.interfaces.comsol.comsol_mesh')
comsol_mesh = comsol_mesh_module.comsol_mesh

#: The repository scratch tier. `tmp_path` resolves under `/tmp`, which this repository forbids.
REPO_TMP = Path(__file__).resolve().parents[3] / 'tmp'

POINTS = '4 # number of mesh points\n\n# Mesh point coordinates\n0 0\n1 0\n0 1\n1 1\n\n'
EDGES = '3 edg # type name\n\n1 # number of elements\n# Elements\n0 1\n\n'
TRIANGLES = '3 tri # type name\n\n1 # number of elements\n# Elements\n0 1 2\n\n'
RECTANGLES = '4 quad # type name\n\n1 # number of elements\n# Elements\n0 1 2 3\n'
WHOLE_MESH = POINTS + EDGES + TRIANGLES + RECTANGLES


class _CountedFile:
    """A text file that fails the test once a loop has read far past its end."""

    def __init__(self, path: str) -> None:
        self.handle = open(path)
        self.empty_reads = 0

    def __enter__(self) -> _CountedFile:
        return self

    def __exit__(self, *exception: object) -> None:
        self.handle.close()

    def readline(self) -> str:
        line = self.handle.readline()
        if not line:
            self.empty_reads += 1
            assert self.empty_reads < 1000, 'a loop reads past the end of the file without stopping'
        return line


@pytest.fixture
def write_mesh(monkeypatch):
    """Writes a mesh file under the repository's tmp/, and has comsol_mesh open it through the counted file."""

    monkeypatch.setattr(comsol_mesh_module, 'open', lambda path, mode: _CountedFile(path), raising=False)
    REPO_TMP.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='comsol-mesh-', dir=REPO_TMP) as scratch:

        def write(text: str) -> str:
            path = Path(scratch) / 'mesh.mphtxt'
            path.write_text(text)
            return str(path)

        yield write


def test_a_whole_mesh_reads_as_before(write_mesh):
    """Every section present: the arrays keep the file's zero-based vertex indices."""

    mesh = comsol_mesh(write_mesh(WHOLE_MESH))
    np.testing.assert_array_equal(mesh['x'], [0, 1, 0, 1])
    np.testing.assert_array_equal(mesh['y'], [0, 0, 1, 1])
    np.testing.assert_array_equal(mesh['idx']['edges'], [[0, 1]])
    np.testing.assert_array_equal(mesh['idx']['triangles'], [[0, 1, 2]])
    np.testing.assert_array_equal(mesh['idx']['rectangles'], [[0, 1, 2, 3]])


@pytest.mark.parametrize(
    ('text', 'marker'),
    [
        ('4 # number of mesh points\n', 'Mesh point coordinates'),
        (POINTS, 'edg # type name'),
        (POINTS + '3 edg # type name\n', 'number of elements'),
        (POINTS + EDGES, 'tri # type name'),
        (POINTS + EDGES + '3 tri # type name\n', 'number of elements'),
        (POINTS + EDGES + TRIANGLES, 'quad # type name'),
        (POINTS + EDGES + TRIANGLES + '4 quad # type name\n', 'number of elements'),
    ],
)
def test_the_end_of_the_file_stops_each_scroll(write_mesh, text, marker):
    """A file that ends before a section raises, where the .m's contains(-1,...) raises."""

    with pytest.raises(ValueError, match=f"unexpected end of file while looking for '{marker}'"):
        comsol_mesh(write_mesh(text))


def test_a_file_with_no_point_count_keeps_its_message(write_mesh):
    """The one scroll that already stopped at the end of the file."""

    with pytest.raises(ValueError, match='unexpected end of file while looking for mesh points'):
        comsol_mesh(write_mesh('nothing here\n'))


def test_a_whole_mesh_reads_into_integer_arrays_without_a_cast_warning(write_mesh):
    """The index arrays are integers from the start, so reading them casts no NaN and raises no RuntimeWarning."""

    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        mesh = comsol_mesh(write_mesh(WHOLE_MESH))
    for field in ('edges', 'triangles', 'rectangles'):
        assert np.issubdtype(mesh['idx'][field].dtype, np.integer)


def test_an_element_count_above_the_rows_in_the_file_stops_the_read(write_mesh):
    """Two edges counted and one written: the read stops on the blank line, so no row is left as it was filled."""

    short_edges = '3 edg # type name\n\n2 # number of elements\n# Elements\n0 1\n\n'
    with pytest.raises(IndexError):
        comsol_mesh(write_mesh(POINTS + short_edges + TRIANGLES + RECTANGLES))
