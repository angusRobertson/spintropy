"""Parity tests for the interpolation in experiments/pseudocon/kpcs.py.

Spinach's `kpcs.m` samples the PCS cube at the nuclear positions with

    pcs_vals=interpn(X,Y,Z,pcs_cube,nxyz(:,1),nxyz(:,2),nxyz(:,3),'cubic');

and scipy's nearest stand-in,

    RegularGridInterpolator(..., method='cubic', bounds_error=False,
                            fill_value=None)

differs from `interpn` in two ways, one small and one not.

**The small one: a different cubic.** scipy's `'cubic'` is a tensor-product
cubic **spline**. Measured against the golden's MATLAB R2025b values on eight
interior points, the spline was 1.8e-3 out on a scale of 0.458 -- 0.4%.
`_interpn_cubic` implements Keys cubic **convolution** (a = -1/2) and is exact
to 5.1e-16 at the seven points away from the grid edge.

**The large one: `fill_value=None` extrapolates, and `interpn` does not.**
MATLAB returns NaN outside the grid. On the golden's two exterior query
points MATLAB gives `[NaN, NaN]` and the extrapolating interpolator gives
`[5.6e-16, -1.55e+01]` -- a value thirty-four times the largest interior
value in the cube, presented as a pseudocontact shift in ppm. In `kpcs` a
nucleus falling outside the density cube produces NaN, which propagates,
rather than a plausible-looking number.

The one place this is not exact is the **outermost cell**, where neither
replication (2.9e-3 -> 4.0e-4) nor linear extrapolation of the end values
(6.2e-4) reproduces the golden's value. Replication is used, and the residual is
4.0e-4 on a scale of 0.458, i.e. 0.09% -- against 0.4% for the spline, but not
zero. `test_the_outermost_cell_is_not_exact` pins the size of it.
"""

from __future__ import annotations

import numpy as np
import pytest

from _reference import load_reference
from spintropy import fdkup, fdlap, mat2sphten, sphten2mat
from spintropy.experiments.pseudocon import kpcs as kpcs_module
from spintropy.experiments.pseudocon.kpcs import _interpn_cubic, _keys_weights, kpcs


@pytest.fixture(scope='module')
def ref():
    return load_reference('convention_reference')['kpcs']


@pytest.fixture(scope='module')
def setup(ref):
    n = ref['npoints']
    cube = np.asarray(ref['cube'], dtype=float).reshape((n, n, n), order='F')
    grids = tuple(np.asarray(ref[f'{axis}_grid'], dtype=float) for axis in 'xyz')
    return grids, cube, np.asarray(ref['pts'], dtype=float)


def _strict_interior(points, limit=2.8):
    """Query rows that are not in the outermost cell of a +/-3 grid."""
    return [row for row in range(points.shape[0]) if np.all(np.abs(points[row]) < limit)]


class TestTheCubicKernelIsMatlabs:
    """`_interpn_cubic`'s Keys cubic convolution, a = -1/2, against the golden's MATLAB R2025b values."""

    def test_it_is_exact_away_from_the_grid_edge(self, ref, setup):
        grids, cube, pts = setup
        got = _interpn_cubic(grids, cube, pts)
        want = np.asarray(ref['interpn_cubic'], dtype=float)
        rows = _strict_interior(pts[: ref['n_inside']])
        assert len(rows) == 7
        assert np.max(np.abs(got[rows] - want[rows])) < 1e-13

    def test_the_outermost_cell_is_not_exact(self, ref, setup):
        """Bounded rather than asserted away. Neither candidate boundary rule
        reproduces MATLAB's value in the outermost cell; this pins how much
        that costs so a regression cannot hide behind 'it was never exact'."""
        grids, cube, pts = setup
        got = _interpn_cubic(grids, cube, pts)
        want = np.asarray(ref['interpn_cubic'], dtype=float)
        edge = [row for row in range(ref['n_inside']) if row not in _strict_interior(pts[: ref['n_inside']])]
        assert len(edge) == 1
        residual = np.max(np.abs(got[edge] - want[edge]))
        scale = np.max(np.abs(want[: ref['n_inside']]))
        assert 1e-13 < residual < 1e-3
        assert residual / scale < 1e-3

    def test_a_cubic_spline_is_measurably_not_this(self, ref, setup):
        """Negative control: the substitution this replaced."""
        from scipy.interpolate import RegularGridInterpolator

        grids, cube, pts = setup
        want = np.asarray(ref['interpn_cubic'], dtype=float)
        spline = RegularGridInterpolator(grids, cube, method='cubic', bounds_error=False, fill_value=np.nan)
        rows = _strict_interior(pts[: ref['n_inside']])
        assert np.max(np.abs(spline(pts[rows]) - want[rows])) > 1e-6

    def test_the_kernel_is_a_partition_of_unity(self, ref):
        """Independent of the golden: Keys weights sum to 1 at every offset,
        or a constant field would not interpolate to itself."""
        for t in np.linspace(0.0, 1.0, 11):
            assert _keys_weights(t).sum() == pytest.approx(1.0, abs=1e-14)

    def test_it_reproduces_a_constant_field(self, setup):
        """The consequence of the above, through the full 3-D routine."""
        grids, _, pts = setup
        flat = np.full((len(grids[0]),) * 3, 2.5)
        got = _interpn_cubic(grids, flat, pts[:8])
        assert np.allclose(got, 2.5, atol=1e-13)

    def test_it_reproduces_the_grid_values_at_the_nodes(self, setup):
        """At a node the kernel is a delta, so interpolation is a lookup."""
        grids, cube, _ = setup
        nodes = np.array([[grids[0][4], grids[1][6], grids[2][3]], [grids[0][2], grids[1][2], grids[2][9]]])
        got = _interpn_cubic(grids, cube, nodes)
        assert got[0] == pytest.approx(cube[4, 6, 3], abs=1e-13)
        assert got[1] == pytest.approx(cube[2, 2, 9], abs=1e-13)


class TestItRefusesToExtrapolate:
    """`interpn` returns NaN outside the grid; `fill_value=None` did not."""

    def test_exterior_points_come_back_nan(self, ref, setup):
        grids, cube, pts = setup
        got = _interpn_cubic(grids, cube, pts)
        want = np.asarray(ref['interpn_cubic'], dtype=float)
        outside = slice(ref['n_inside'], None)
        assert np.all(~np.isfinite(got[outside]))
        assert np.all(~np.isfinite(want[outside]))
        assert int(np.sum(~np.isfinite(got))) == ref['n_nan'] == 2

    def test_the_old_setting_produced_a_number_instead(self, ref, setup):
        """Negative control, and the reason this matters: -15.5 ppm where
        MATLAB says NaN, against an interior scale of 0.46."""
        from scipy.interpolate import RegularGridInterpolator

        grids, cube, pts = setup
        extrapolating = RegularGridInterpolator(grids, cube, method='cubic', bounds_error=False, fill_value=None)
        outside = extrapolating(pts[ref['n_inside'] :])
        assert np.all(np.isfinite(outside))
        assert np.max(np.abs(outside)) > 10.0 * np.max(
            np.abs(np.asarray(ref['interpn_cubic'], dtype=float)[: ref['n_inside']])
        )

    def test_a_point_exactly_on_the_boundary_is_inside(self, setup):
        """The tolerance in the containment test exists for this: a nucleus
        landing on the last grid plane must not be rejected by rounding."""
        grids, cube, _ = setup
        corner = np.array([[grids[0][-1], grids[1][0], grids[2][-1]]])
        assert np.isfinite(_interpn_cubic(grids, cube, corner)[0])

    def test_an_all_exterior_query_returns_all_nan(self, setup):
        """The early-return branch, which no other test reaches."""
        grids, cube, _ = setup
        far = np.array([[99.0, 0.0, 0.0], [0.0, -99.0, 0.0]])
        got = _interpn_cubic(grids, cube, far)
        assert got.shape == (2,)
        assert np.all(~np.isfinite(got))


class TestTheGridMappingIsRight:
    """A control on everything above: if the axes or the storage order were
    transposed, `linear` would disagree too."""

    def test_linear_interpolation_agrees_with_matlab_exactly(self, ref, setup):
        from scipy.interpolate import RegularGridInterpolator

        grids, cube, pts = setup
        want = np.asarray(ref['interpn_linear'], dtype=float)
        linear = RegularGridInterpolator(grids, cube, method='linear', bounds_error=False, fill_value=np.nan)
        got = linear(pts)
        finite = np.isfinite(want)
        assert np.array_equal(np.isfinite(got), finite)
        assert np.max(np.abs(got[finite] - want[finite])) < 1e-15


CHI = np.array([[3.0, 1.0, 0.0], [1.0, -1.0, 0.5], [0.0, 0.5, -2.0]])
RANGES = [-3.0, 3.0, -3.0, 3.0, -3.0, 3.0]
NUCLEI = np.array([[0.5, 0.5, 0.5], [1.0, -1.0, 0.5]])
EXTENTS = np.array([6.0, 6.0, 6.0])

# What the .m returns on the cube below under R2025b, by the number of points on its side
MATLAB_FDIFF_VALUES = {8: [88727.893919903931, 7324.5874693835021], 12: [98783.671647990865, -20082.598234372152]}
MATLAB_FDIFF_CUBE_NORM = {8: 487727.65378632152, 12: 1043789.5543104892}
MATLAB_FDIFF_CUBE_POINT = {8: 26888.149461316731, 12: 6616.0672514231019}
MATLAB_FFT_VALUES = {8: [115158.42785906635, -3562.6049996834495], 12: [117765.69041992105, -27273.619542942939]}

# What the .m's [x,flag,relres,iter]=cgs(L,b,1e-10,7) returns on the same cubes: which iterate, its relative
# residual, and the first three elements of x
MATLAB_CUT_SHORT = {
    8: (3, 0.08822369210612184, [5.61362276661326e-06, 4.1084794528455609e-05, -6.0745626856954609e-06]),
    12: (3, 0.20551195657020802, [5.106761972521433e-10, 5.0384220822715375e-09, 2.8713695450536564e-08]),
    20: (1, 0.47837222823489184, [-3.1408724556548349e-20, -1.8848149819369633e-19, -9.3916935078234741e-19]),
}


def _cube(npoints):
    """A Gaussian density on a cube of this side, off centre so that nothing cancels."""
    grid = np.linspace(-3.0, 3.0, npoints)
    x_grid, y_grid, z_grid = np.meshgrid(grid, grid, grid, indexing='ij')
    return np.exp(-(x_grid**2 + 2 * y_grid**2 + 3 * (z_grid - 0.2) ** 2))


def _system(npoints):
    """The Laplace operator and the right-hand side of the fdiff solve for this cube."""
    _, _, rank2 = mat2sphten(CHI)
    chi = sphten2mat(None, None, rank2)
    return fdlap((npoints,) * 3, EXTENTS, 3), fdkup((npoints,) * 3, EXTENTS, chi.real, 3) @ _cube(npoints).ravel(
        order='F'
    )


class TestTheFiniteDifferenceSolver:
    """`cgs(L,K*probden(:),1e-10,1000)`, which raised on a complex chi and then on the removed `tol`."""

    @pytest.mark.parametrize('npoints', [8, 12])
    def test_it_gives_what_the_m_gives(self, npoints):
        values, cube = kpcs(_cube(npoints), CHI, RANGES, NUCLEI, 'fdiff')
        assert values.shape == (2,)
        assert cube.shape == (npoints,) * 3
        np.testing.assert_allclose(values, MATLAB_FDIFF_VALUES[npoints], rtol=1e-8)
        assert np.linalg.norm(cube.ravel()) == pytest.approx(MATLAB_FDIFF_CUBE_NORM[npoints], rel=1e-8)
        assert cube[1, 2, 3] == pytest.approx(MATLAB_FDIFF_CUBE_POINT[npoints], rel=1e-8)

    def test_it_says_that_it_converged_as_the_m_does(self, capsys):
        kpcs(_cube(8), CHI, RANGES, NUCLEI, 'fdiff')
        assert 'cgs converged at iteration 17 to a solution with relative residual 6.1e-11.' in capsys.readouterr().out

    def test_a_solve_that_does_not_converge_returns_instead_of_raising(self, capsys):
        """The .m's one-output cgs prints and answers on this cube. Past the first dozen iterations
        the residual history is rounding, on both sides, so the iterate cannot be compared: the .m
        keeps its number 49 at 0.24 and this one its number 1 at 0.48. What holds is that the
        answer is no worse than the first iterate, whose residual both sides share."""
        _, cube = kpcs(_cube(20), CHI, RANGES, NUCLEI, 'fdiff')
        printed = capsys.readouterr().out
        assert 'cgs stopped at iteration 1000 without converging to the desired tolerance 1e-10\n' in printed
        assert 'because the maximum number of iterations was reached.\n' in printed
        assert 'The iterate returned (number ' in printed
        L, rhs = _system(20)
        residual = np.linalg.norm(rhs - L @ (cube.ravel(order='F') / 1e6)) / np.linalg.norm(rhs)
        assert residual <= MATLAB_CUT_SHORT[20][1] * (1 + 1e-10)

    def test_an_isotropic_susceptibility_is_the_zero_solution(self, capsys):
        """It has no rank 2 part, so the right-hand side is zero, and the .m says so."""
        values, cube = kpcs(_cube(8), np.eye(3), RANGES, NUCLEI, 'fdiff')
        assert np.array_equal(values, [0.0, 0.0])
        assert not np.any(cube)
        assert capsys.readouterr().out == (
            'The right hand side vector is all zero so cgs\nreturned an all zero solution without iterating.\n'
        )

    def test_an_imaginary_rounding_error_in_chi_is_refused(self, monkeypatch):
        """The .m's isreal is true only on an exact zero, so fdkup's grumble refuses anything else."""
        monkeypatch.setattr(kpcs_module, 'sphten2mat', lambda *_: CHI + 1e-14j)
        with pytest.raises(ValueError, match='real symmetric'):
            kpcs(_cube(8), CHI, RANGES, NUCLEI, 'fdiff')


class TestTheIterateThatComesBack:
    """Pinned below kpcs, which fixes maxit at 1000, where the history is still not rounding."""

    @pytest.mark.parametrize('npoints', [8, 12, 20])
    def test_it_is_the_one_with_the_smallest_residual(self, npoints, capsys):
        number, relres, first_elements = MATLAB_CUT_SHORT[npoints]
        L, rhs = _system(npoints)
        solution = kpcs_module._cgs_one_output(L, rhs, 1e-10, 7)
        np.testing.assert_allclose(solution[:3], first_elements, rtol=1e-10)
        assert np.linalg.norm(rhs - L @ solution) / np.linalg.norm(rhs) == pytest.approx(relres, rel=1e-12)
        assert capsys.readouterr().out == (
            'cgs stopped at iteration 7 without converging to the desired tolerance 1e-10\n'
            'because the maximum number of iterations was reached.\n'
            f'The iterate returned (number {number}) has relative residual {relres:.2g}.\n'
        )

    def test_a_breakdown_says_so_and_answers_too(self, monkeypatch, capsys):
        """A negative info is the solver stopping by itself, which is not raised either."""

        # A stand-in that makes one iterate, then breaks down on a worse one
        def stand_in(L, rhs, rtol, atol, maxiter, callback):
            callback(np.array([0.5]))
            callback(np.array([7.0]))
            return np.array([7.0]), -10

        monkeypatch.setattr(kpcs_module.spla, 'cgs', stand_in)
        solution = kpcs_module._cgs_one_output(np.eye(1), np.array([1.0]), 1e-10, 7)
        assert solution.tolist() == [0.5]
        printed = capsys.readouterr().out
        assert 'cgs stopped at iteration 2 without' in printed
        assert 'became too small or too large' in printed
        assert 'number 1' in printed

    def test_no_iterate_beats_the_start_then_the_start_comes_back(self, monkeypatch):
        """The start is the zero vector, and its residual is the norm of the right-hand side."""

        def stand_in(L, rhs, rtol, atol, maxiter, callback):
            callback(np.array([7.0]))
            return np.array([7.0]), maxiter

        monkeypatch.setattr(kpcs_module.spla, 'cgs', stand_in)
        assert kpcs_module._cgs_one_output(np.eye(1), np.array([1.0]), 1e-10, 1).tolist() == [0.0]


class TestTheFourierSolverIsUntouched:
    @pytest.mark.parametrize('npoints', [8, 12])
    def test_it_gives_what_the_m_gives_and_calls_no_iterative_solver(self, npoints, monkeypatch):
        monkeypatch.setattr(kpcs_module, '_cgs_one_output', None)
        values, _ = kpcs(_cube(npoints), CHI, RANGES, NUCLEI, 'fft')
        np.testing.assert_allclose(values, MATLAB_FFT_VALUES[npoints], rtol=1e-10)


class TestChiIsCheckedAsPassed:
    """`chi` must reach the check with any imaginary part it carries."""

    CHI_MESSAGE = 'chi parameter should be a real 3x3 matrix.'

    def test_a_genuinely_complex_chi_is_refused_instead_of_truncated(self):
        """Taking np.real first would return the field of the real part; the grumbler refuses instead."""

        complex_chi = np.array(CHI, dtype=complex)
        complex_chi[0, 1] += 1e-3j
        complex_chi[1, 0] -= 1e-3j
        with pytest.raises(ValueError, match=self.CHI_MESSAGE):
            kpcs(_cube(8), complex_chi, RANGES, NUCLEI, 'fft')

    def test_a_complex_list_is_refused_with_the_same_message(self):
        with pytest.raises(ValueError, match=self.CHI_MESSAGE):
            kpcs(_cube(8), [[1, 1e-3j, 0], [-1e-3j, 2, 0], [0, 0, -3]], RANGES, NUCLEI, 'fft')

    def test_a_complex_dtype_with_a_zero_imaginary_part_gives_the_real_answer(self):
        """MATLAB narrows a complex result with no imaginary part, so this input gives the real answer."""

        real_values, real_cube = kpcs(_cube(8), CHI, RANGES, NUCLEI, 'fft')
        complex_values, complex_cube = kpcs(_cube(8), np.asarray(CHI, dtype=complex), RANGES, NUCLEI, 'fft')
        assert np.array_equal(complex_values, real_values, equal_nan=True)
        assert np.array_equal(complex_cube, real_cube)

    def test_a_boolean_chi_is_refused_as_it_is_not_numeric_to_matlab(self):
        with pytest.raises(ValueError, match=self.CHI_MESSAGE):
            kpcs(_cube(8), np.ones((3, 3), dtype=bool), RANGES, NUCLEI, 'fft')

    def test_the_output_of_sphten2mat_still_passes(self):
        """What in-tree callers hand in: sphten2mat's complex128 answer, whose imaginary part is exactly zero."""

        _, _, rank2 = mat2sphten(CHI)
        rank2_chi = sphten2mat(None, None, rank2)
        assert np.iscomplexobj(rank2_chi)
        values, _ = kpcs(_cube(8), rank2_chi, RANGES, NUCLEI, 'fft')
        assert values.shape == (NUCLEI.shape[0],)

    @pytest.mark.parametrize('imaginary_part', [1e-300, 1e-20, complex(0, np.nan).imag])
    def test_any_imaginary_part_is_refused_however_small(self, imaginary_part):
        """MATLAB's isreal has no tolerance, so narrowing within one would hide what it refuses."""

        small_imaginary_chi = np.array(CHI, dtype=complex)
        small_imaginary_chi[0, 1] += complex(0, imaginary_part)
        with pytest.raises(ValueError, match=self.CHI_MESSAGE):
            kpcs(_cube(8), small_imaginary_chi, RANGES, NUCLEI, 'fft')

    def test_the_round_trip_through_spherical_tensors_never_leaves_an_imaginary_part(self):
        """Every caller that hands in sphten2mat's answer relies on this; a stray one would now be refused."""

        rng = np.random.default_rng(20261106)
        for draw in range(500):
            tensor = rng.normal(size=(3, 3)) * 10.0 ** rng.integers(-6, 7)
            if draw % 2:
                tensor = tensor + tensor.T
            _, _, rank2 = mat2sphten(tensor)
            assert not np.any(sphten2mat(None, None, rank2).imag)

    def test_the_round_trip_gives_the_field_of_the_tensor_it_came_from(self):
        """kpcs keeps only the rank 2 part of chi, so the tensor and its rank 2 part give one field."""

        _, _, rank2 = mat2sphten(CHI)
        direct_values, _ = kpcs(_cube(8), CHI, RANGES, NUCLEI, 'fft')
        round_trip_values, _ = kpcs(_cube(8), sphten2mat(None, None, rank2), RANGES, NUCLEI, 'fft')
        np.testing.assert_allclose(round_trip_values, direct_values, rtol=1e-12)
