"""Tests for src/spintropy/experiments/pseudocon/interpmat.py.

**Serial-vs-parallel equivalence for the point-sampling loop.**
Spinach's ``interpmat.m`` samples in a bare ``parfor n=1:size(xyz,1)`` -- no
worker limit, no site condition -- one nuclear position per iteration.
``interpmat`` runs it through the house ``parfor()`` motif with one module-level
body, ``_interpmat_algorithm``, and that body is what these tests exercise directly.

The claims pinned here:

- **The two paths give bit-identical answers.** The same body object runs
  serially and on the pool, and the three sliced outputs are collected
  client-side in item order on both, so anything but exact equality would mean
  the motif has leaked state. Asserted with ``np.array_equal``, not
  ``allclose``.
- **The call site reproduces the hand-rolled serial loop.** A plain ``for``
  with three growing lists is written out here, independently of the body, and
  ``interpmat()`` must reproduce it exactly. It keeps the dense ``np.kron`` the
  module does not use, so it is also the cross-check on the sparse Kronecker
  product: the two routes multiply the same numbers in the same order and must
  agree bit for bit.
- **The weights are ``fdweights``, not a private re-implementation.**
  ``interpmat.m`` calls ``fdweights(...,0)``, and so does ``interpmat``. The
  independent Lagrange product formula ``_lagrange_weights`` agrees with it to
  about one ULP, so it is kept here as a cross-check with ``allclose`` while
  the ``fdweights`` route is asserted exactly.
- **The body writes through to nothing.** ``xyz``, ``cube_dims``, the three
  axis grids and the six scalars ride the broadcast tuple. The serial path
  hands the body the live objects, so a write-through would be invisible on the
  parallel path and destructive on the serial one -- the exact class of bug the
  motif abolishes. ``ipcs()`` does not touch ``xyz`` again after the
  ``interpmat()`` call, but its callers do: ``s166c_lcurve.py`` puts one
  ``xyz`` array through thirty ``ipcs()`` calls, and ``s166c_kuprov.py``
  through three cube refinements and then ``chi_eff()``.
- **The parallel path really forks, and really runs this module's code.** A
  stand-in for the module's ``fdweights`` -- returning a unit weight tagged by
  the running process -- turns each stored value into a "was this the client
  process" flag, so a silent serial fallback cannot pass as a green tick.
- **The matrix does what it claims.** Rows sum to one, and the operator
  reproduces a tensor-product cubic exactly, which is the defining property of
  the tricubic interpolation the docstring advertises.

There is no reduction variable at this site: the loop writes three sliced
outputs, ``cols{n}``, ``vals{n}`` and ``rows{n}``, so no ``reduction=`` or
``initial=`` is passed and the ``initial``-not-mutated assertions of the
sibling ``test_ipcs.py`` do not apply here.

Coverage: SCOPE31-PARTIAL. The parfor loop, the weight source, the sparse
Kronecker product and the assembled operator's defining properties.
``_grumble``'s rejection messages are not swept, and neither is the body's
transient allocation.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from conftest import needs_a_pool as _needs_a_pool, worker_cannot_see_a_patch

from spintropy import fdweights, interpmat, parfor
from spintropy.experiments.pseudocon import interpmat as interpmat_module
from spintropy.experiments.pseudocon.interpmat import _interpmat_algorithm, _stencil

# The parallel path needs a real pool: under `taskset -c 0` or SPINTROPY_SERIAL
# a serial fallback would pass without exercising anything. Imported from
# tests/conftest.py, which owns the one definition, so it cannot drift
needs_a_pool = _needs_a_pool

# Smallest operand set that still exercises the loop: nine nuclei in a cube
# whose three axes have different lengths and different extents, so that an
# x/z transposition anywhere in the Kronecker product cannot pass
CUBE_DIMS = [6, 7, 8]
RANGES = np.array([-5.0, 5.0, -4.0, 6.0, -3.0, 7.0])
NATOMS = 9

# The client process, captured at import so that a forked worker sees a
# different answer from os.getpid()
_CLIENT_PID = os.getpid()


def _coordinates():
    """Nine nuclear positions strictly inside the cube, as interpmat() receives them."""
    rng = np.random.default_rng(20260728)
    return np.column_stack(
        [
            rng.uniform(RANGES[0] + 0.3, RANGES[1] - 0.3, NATOMS),
            rng.uniform(RANGES[2] + 0.3, RANGES[3] - 0.3, NATOMS),
            rng.uniform(RANGES[4] + 0.3, RANGES[5] - 0.3, NATOMS),
        ]
    )


def _operands(xyz):
    """The broadcast tuple, assembled exactly as interpmat() assembles it."""
    cube_dims = np.asarray(CUBE_DIMS, dtype=int)
    xmin, xmax, ymin, ymax, zmin, zmax = RANGES
    x_grid = np.linspace(xmin, xmax, cube_dims[0])
    y_grid = np.linspace(ymin, ymax, cube_dims[1])
    z_grid = np.linspace(zmin, zmax, cube_dims[2])
    x_gi = (xmax - xmin) / (cube_dims[0] - 1)
    y_gi = (ymax - ymin) / (cube_dims[1] - 1)
    z_gi = (zmax - zmin) / (cube_dims[2] - 1)
    return (xyz, cube_dims, x_grid, y_grid, z_grid, xmin, ymin, zmin, x_gi, y_gi, z_gi)


def _sampling_loop(serial, operands):
    """The parfor call of interpmat.py, with the gate placed under test control."""
    return parfor(_interpmat_algorithm, range(operands[0].shape[0]), operands, serial=serial)


def _lagrange_weights(x0, x_nodes):
    """An independent Lagrange weight formula, kept as a cross-check.

    Textbook Lagrange product formula, independent of Fornberg's recursion in
    fdweights. Agreement between the two is what licenses using fdweights.
    """
    n = len(x_nodes)
    w = np.ones(n)
    for i in range(n):
        for j in range(n):
            if i != j:
                w[i] *= (x0 - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
    return w


def _hand_rolled(xyz, weights=fdweights):
    """The serial sampling loop and triplet assembly, written out independently of the body.

    Keep the dense ``np.kron``. The module builds the same 64 products from the
    stencil alone, and this loop is what proves the two routes are bit-identical
    rather than merely close; making it match the module would delete the check.
    """
    _, cube_dims, x_grid, y_grid, z_grid, xmin, ymin, zmin, x_gi, y_gi, z_gi = _operands(xyz)
    rows_list, cols_list, vals_list = [], [], []
    for n in range(xyz.shape[0]):
        x_stencil = _stencil((xyz[n, 0] - xmin) / x_gi, cube_dims[0])
        y_stencil = _stencil((xyz[n, 1] - ymin) / y_gi, cube_dims[1])
        z_stencil = _stencil((xyz[n, 2] - zmin) / z_gi, cube_dims[2])
        x_intvec = np.zeros(cube_dims[0])
        y_intvec = np.zeros(cube_dims[1])
        z_intvec = np.zeros(cube_dims[2])
        if weights is fdweights:
            x_intvec[x_stencil] = fdweights(xyz[n, 0], x_grid[x_stencil], 0).ravel()
            y_intvec[y_stencil] = fdweights(xyz[n, 1], y_grid[y_stencil], 0).ravel()
            z_intvec[z_stencil] = fdweights(xyz[n, 2], z_grid[z_stencil], 0).ravel()
        else:
            x_intvec[x_stencil] = weights(xyz[n, 0], x_grid[x_stencil])
            y_intvec[y_stencil] = weights(xyz[n, 1], y_grid[y_stencil])
            z_intvec[z_stencil] = weights(xyz[n, 2], z_grid[z_stencil])
        kron_vec = np.kron(z_intvec, np.kron(y_intvec, x_intvec))
        nz_idx = np.nonzero(kron_vec)[0]
        rows_list.append(n * np.ones(len(nz_idx), dtype=int))
        cols_list.append(nz_idx)
        vals_list.append(kron_vec[nz_idx])
    return np.concatenate(rows_list), np.concatenate(cols_list), np.concatenate(vals_list)


def _pid_reporting_weights(target_point, grid_points, max_order):
    """Stand-in for the module's fdweights, tagging the process that ran the body.

    One unit weight on the first stencil node and structural zeros elsewhere, so
    each nuclear position stores exactly one value: the cube of the tag, which
    is 1.0 when the client process ran the body and 8.0 when a worker did.
    """
    tag = 1.0 if os.getpid() == _CLIENT_PID else 2.0
    return np.array([[tag, 0.0, 0.0, 0.0]])


class TestTheTwoPathsAgree:
    """The same body object, run either way, gives the same answer."""

    def test_serial_and_parallel_results_are_identical(self):
        operands = _operands(_coordinates())
        serial = _sampling_loop(False, operands)
        concurrent = _sampling_loop(True, operands)
        assert len(serial) == len(concurrent) == NATOMS
        for n, (item_serial, item_concurrent) in enumerate(zip(serial, concurrent, strict=True)):
            rows, cols, vals = item_serial
            assert np.array_equal(rows, n * np.ones(len(cols), dtype=int))
            for array_serial, array_concurrent in zip(item_serial, item_concurrent, strict=True):
                assert np.array_equal(array_serial, array_concurrent)

    def test_the_results_are_not_degenerate(self):
        """Guard the equivalence test above: two empty result lists would pass it trivially."""
        rows, cols, vals = _sampling_loop(False, _operands(_coordinates()))[0]
        assert len(cols) == 64
        assert np.all(np.diff(cols) > 0)
        assert np.all(np.abs(vals) > 0)
        assert not np.allclose(vals, vals[0])

    @pytest.mark.parametrize('serial', [True, False])
    def test_one_nucleus_still_runs(self, serial):
        """A single item: the range parfor() cannot split across workers."""
        xyz = _coordinates()[:1, :]
        results = _sampling_loop(serial, _operands(xyz))
        assert len(results) == 1
        assert np.array_equal(results[0][0], np.zeros(64, dtype=int))


class TestTheCallSiteMatchesTheHandRolledLoop:
    """interpmat() reproduces the plain `for` loop of `_hand_rolled`."""

    def test_the_merged_triplets_match(self):
        xyz = _coordinates()
        rows, cols, vals = _hand_rolled(xyz)
        P = interpmat(CUBE_DIMS, RANGES, xyz)
        assert P.shape == (NATOMS, int(np.prod(CUBE_DIMS)))
        coo = P.tocoo()
        assert np.array_equal(coo.row, rows)
        assert np.array_equal(coo.col, cols)
        assert np.array_equal(coo.data, vals)

    @pytest.mark.parametrize('serial', [True, False])
    def test_both_paths_match_the_hand_rolled_loop(self, serial):
        xyz = _coordinates()
        rows, cols, vals = _hand_rolled(xyz)
        results = _sampling_loop(serial, _operands(xyz))
        assert np.array_equal(np.concatenate([result[0] for result in results]), rows)
        assert np.array_equal(np.concatenate([result[1] for result in results]), cols)
        assert np.array_equal(np.concatenate([result[2] for result in results]), vals)


class TestTheWeightsComeFromFdweights:
    """The weights are fdweights(...,0), as interpmat.m computes them."""

    def test_the_stored_values_are_exactly_the_fdweights_route(self):
        xyz = _coordinates()
        _, _, vals = _hand_rolled(xyz, weights=fdweights)
        assert np.array_equal(interpmat(CUBE_DIMS, RANGES, xyz).tocoo().data, vals)

    def test_the_independent_lagrange_formula_agrees_to_a_few_ulp(self):
        """Fornberg's recursion and the product formula are the same function of the nodes."""
        xyz = _coordinates()
        _, _, from_recursion = _hand_rolled(xyz, weights=fdweights)
        _, _, from_product = _hand_rolled(xyz, weights=_lagrange_weights)
        assert not np.array_equal(from_recursion, from_product)
        assert np.max(np.abs(from_recursion - from_product)) < 1e-14
        assert np.allclose(from_recursion, from_product, rtol=1e-12, atol=0.0)

    def test_the_body_reads_the_module_level_name(self):
        """Patching the module attribute must change the answer, or the fork test proves nothing."""
        assert interpmat_module.fdweights is fdweights


class TestTheBodyDoesNotWriteThrough:
    """Broadcast operands survive the call unchanged, on both paths."""

    @pytest.mark.parametrize('serial', [True, False])
    def test_broadcast_operands_are_unchanged(self, serial):
        operands = _operands(_coordinates())

        # Snapshot everything the body can reach before the call
        before = [np.array(operand, copy=True) for operand in operands]

        _sampling_loop(serial, operands)

        # Nothing the caller owns may have moved
        for operand, snapshot in zip(operands, before, strict=True):
            assert np.array_equal(np.asarray(operand), snapshot)

    def test_interpmat_does_not_write_into_the_callers_arrays(self):
        """s166c_lcurve.py puts one `xyz` array through thirty ipcs() calls."""
        xyz = _coordinates()
        xyz_before = xyz.copy()
        ranges_before = RANGES.copy()
        cube_dims = list(CUBE_DIMS)
        interpmat(cube_dims, RANGES, xyz)
        assert np.array_equal(xyz, xyz_before)
        assert np.array_equal(RANGES, ranges_before)
        assert cube_dims == CUBE_DIMS


class TestTheParallelPathReallyForks:
    """A serial fallback must not be able to pass as a green tick."""

    @staticmethod
    def _tags(monkeypatch, serial):
        """Run the body with a pid-reporting fdweights; 1.0 where the client ran it."""
        monkeypatch.setattr(interpmat_module, 'fdweights', _pid_reporting_weights)
        results = _sampling_loop(serial, _operands(_coordinates()))
        return np.concatenate([result[2] for result in results])

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_the_body_runs_in_other_processes(self, monkeypatch):
        tags = self._tags(monkeypatch, serial=False)
        assert len(tags) == NATOMS
        assert np.all(tags == 8.0)

    def test_gate_false_runs_the_body_here(self, monkeypatch):
        tags = self._tags(monkeypatch, serial=True)
        assert len(tags) == NATOMS
        assert np.all(tags == 1.0)


class TestTheStencilTransliteratesTheMatlab:
    """The .m's stencil expressions, converted from one-based to zero-based indices."""

    @staticmethod
    def _matlab_stencil(frac_coord, dim):
        """The .m expression verbatim, one-based, then shifted down by one."""
        c = int(np.ceil(frac_coord))
        one_based = [
            min(max(1, c - 1), dim - 3),
            min(max(2, c - 0), dim - 2),
            min(max(3, c + 1), dim - 1),
            min(max(4, c + 2), dim - 0),
        ]
        return np.array(one_based) - 1

    @pytest.mark.parametrize('dim', [4, 5, 6, 12])
    def test_every_fractional_coordinate_in_range(self, dim):
        for frac_coord in np.linspace(0.0, dim - 1, 97):
            assert np.array_equal(_stencil(frac_coord, dim), self._matlab_stencil(frac_coord, dim))

    @pytest.mark.parametrize('dim', [4, 5, 6, 12])
    def test_the_stencil_is_four_ascending_in_range_nodes(self, dim):
        for frac_coord in np.linspace(0.0, dim - 1, 97):
            stencil = _stencil(frac_coord, dim)
            assert len(stencil) == 4
            assert np.all(np.diff(stencil) == 1)
            assert stencil[0] >= 0 and stencil[-1] <= dim - 1


class TestTheOperatorDoesWhatItClaims:
    """Row sums and tricubic exactness, on the assembled matrix."""

    def test_rows_are_a_partition_of_unity(self):
        P = interpmat(CUBE_DIMS, RANGES, _coordinates())
        assert np.allclose(np.asarray(P.sum(axis=1)).ravel(), 1.0, rtol=0.0, atol=1e-13)

    def test_a_tensor_product_cubic_is_reproduced_exactly(self):
        """Tricubic interpolation on four-node stencils is exact for cubics per axis."""
        xyz = _coordinates()
        cube_dims = np.asarray(CUBE_DIMS, dtype=int)
        x_grid = np.linspace(RANGES[0], RANGES[1], cube_dims[0])
        y_grid = np.linspace(RANGES[2], RANGES[3], cube_dims[1])
        z_grid = np.linspace(RANGES[4], RANGES[5], cube_dims[2])

        def field(x, y, z):
            return (
                (1.0 + 0.10 * x - 0.02 * x**2 + 0.003 * x**3)
                * (0.7 - 0.05 * y + 0.011 * y**2 - 0.002 * y**3)
                * (1.3 + 0.08 * z + 0.004 * z**2 - 0.001 * z**3)
            )

        X, Y, Z = np.meshgrid(x_grid, y_grid, z_grid, indexing='ij')
        stretched_cube = field(X, Y, Z).ravel(order='F')
        sampled = interpmat(CUBE_DIMS, RANGES, xyz) @ stretched_cube
        expected = field(xyz[:, 0], xyz[:, 1], xyz[:, 2])
        assert np.allclose(sampled, expected, rtol=1e-11, atol=1e-11)

    def test_a_nucleus_on_a_grid_node_reads_that_node(self):
        """The degenerate case: three weights collapse to exact zeros and drop out."""
        cube_dims = np.asarray(CUBE_DIMS, dtype=int)
        node = np.array(
            [
                [
                    np.linspace(RANGES[0], RANGES[1], cube_dims[0])[2],
                    np.linspace(RANGES[2], RANGES[3], cube_dims[1])[3],
                    np.linspace(RANGES[4], RANGES[5], cube_dims[2])[4],
                ]
            ]
        )
        P = interpmat(CUBE_DIMS, RANGES, node)
        assert P.nnz == 1
        column = 4 * cube_dims[0] * cube_dims[1] + 3 * cube_dims[0] + 2
        assert P.tocoo().col[0] == column
        assert P.tocoo().data[0] == pytest.approx(1.0, abs=1e-14)
