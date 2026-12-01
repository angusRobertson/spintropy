"""Tests for examples/fundamentals/quadratures/grid_diagrams.py.

grid_diagrams.m assigns betas and gammas three times: from
icos_2ang_642pts.mat for the icosahedral panel, by
[~,betas,gammas]=repulsion(620,3,200) for the repulsion panel, and last from
leb_2ang_rank_41.mat for the Lebedev panel. What the function holds at its end,
and what the parity capture records there, is the 590-point Lebedev grid.

A port that renamed the later two pairs betas_rep, gammas_rep, betas_leb and
gammas_leb would still hold the 642-point icosahedral grid in betas and gammas
when spinach_capture() records them: 642 points where MATLAB's capture has
590.

The grid generators and the plotter are replaced by recorders. grid_fibon(),
grid_trian() and grid_igloo() have tests of their own; repulsion() returns a
fixed five-point grid in place of 200 iterations on 620 points; grid_plot()
records the Cartesian points it is handed instead of drawing their Voronoi
cells. The two .mat files the example loads are the real ones.

Coverage: SCOPE31-PARTIAL -- what the example captures, and the points it
hands to each of its three grid_plot() panels. The figure is not checked.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.io import loadmat

from spintropy.examples.fundamentals.quadratures import grid_diagrams as module

# The directory the shipped spherical grids are read from
GRID_DIRECTORY = Path(importlib.import_module('spintropy.kernel.grids').__file__).parent

# A fixed stand-in for the angles repulsion(620,3,200) returns
REPULSION_BETAS = np.array([0.3, 0.9, 1.4, 2.0, 2.7])
REPULSION_GAMMAS = np.array([0.0, 1.1, 2.5, 3.9, 5.2])


def _grid_angles(name: str) -> tuple[np.ndarray, np.ndarray]:
    """The beta and gamma angles a shipped grid file holds, as flat arrays."""
    grid = loadmat(GRID_DIRECTORY / f'{name}.mat')
    return grid['betas'].ravel(), grid['gammas'].ravel()


def _cartesian(betas: np.ndarray, gammas: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The unit vectors grid_diagrams.m hands to grid_plot for one grid."""
    return np.sin(betas) * np.cos(gammas), np.sin(betas) * np.sin(gammas), np.cos(betas)


@pytest.fixture(scope='module')
def example_run():
    """Run grid_diagrams() once with the grid generators and the plotter replaced by recorders."""
    record: dict = {'generators': [], 'grid_plot': [], 'capture': {}}

    def fake_generator(name):
        def generator(*args, **kwargs):
            record['generators'].append((name, args))

        return generator

    def fake_repulsion(npoints, ndims, niter):
        record['generators'].append(('repulsion', (npoints, ndims, niter)))
        return np.zeros(5), REPULSION_BETAS.copy(), REPULSION_GAMMAS.copy(), np.full(5, 0.2)

    def fake_grid_plot(x, y, z, ax=None):
        record['grid_plot'].append((np.array(x), np.array(y), np.array(z)))

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'grid_fibon', fake_generator('grid_fibon'))
    patch.setattr(module, 'grid_trian', fake_generator('grid_trian'))
    patch.setattr(module, 'grid_igloo', fake_generator('grid_igloo'))
    patch.setattr(module, 'repulsion', fake_repulsion)
    patch.setattr(module, 'grid_plot', fake_grid_plot)
    patch.setattr(module, 'spinach_capture', lambda **outputs: record['capture'].update(outputs))
    patch.setattr(module.plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    try:
        module.grid_diagrams()
    finally:
        plt.close('all')
        patch.undo()
    return record


def test_the_capture_holds_the_rank_41_lebedev_grid(example_run):
    """betas and gammas are last assigned by load('.../leb_2ang_rank_41.mat','betas','gammas')."""
    lebedev_betas, lebedev_gammas = _grid_angles('leb_2ang_rank_41')

    assert set(example_run['capture']) == {'betas', 'gammas'}
    assert lebedev_betas.shape == (590,)
    np.testing.assert_array_equal(example_run['capture']['betas'], lebedev_betas)
    np.testing.assert_array_equal(example_run['capture']['gammas'], lebedev_gammas)


def test_the_captured_grid_has_the_octahedral_symmetry_of_a_lebedev_grid(example_run):
    """A Lebedev grid is a union of orbits of the octahedral group; the icosahedral grid is not.

    The captured angles must give 590 distinct unit vectors (the panel's own
    label) whose set is unchanged by a reflection through a coordinate plane
    and by a cyclic permutation of the axes. This holds for the rank-41
    Lebedev grid whatever file it is read from, and fails for the 642-point
    icosahedral grid on its point count.
    """
    x_coords, y_coords, z_coords = _cartesian(example_run['capture']['betas'], example_run['capture']['gammas'])
    points = np.column_stack([x_coords, y_coords, z_coords])

    def as_set(vectors: np.ndarray) -> set:
        return {tuple(row) for row in np.round(vectors, 9) + 0.0}

    assert points.shape == (590, 3)
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1.0, rtol=0, atol=1e-12)
    assert len(as_set(points)) == 590
    reflected = points * np.array([-1.0, 1.0, 1.0])
    permuted = points[:, [1, 2, 0]]
    assert as_set(reflected) == as_set(points)
    assert as_set(permuted) == as_set(points)


def test_the_generated_grids_are_requested_as_the_m_file_requests_them(example_run):
    """grid_fibon('fib',321), grid_trian('stoll',13), repulsion(620,3,200), grid_igloo(23), in that order."""
    assert example_run['generators'] == [
        ('grid_fibon', ('fib', 321)),
        ('grid_trian', ('stoll', 13)),
        ('repulsion', (620, 3, 200)),
        ('grid_igloo', (23,)),
    ]


def test_each_grid_plot_panel_draws_its_own_grid(example_run):
    """The icosahedral, repulsion and Lebedev panels, in that order, each from its own angles."""
    expected = [
        _cartesian(*_grid_angles('icos_2ang_642pts')),
        _cartesian(REPULSION_BETAS, REPULSION_GAMMAS),
        _cartesian(*_grid_angles('leb_2ang_rank_41')),
    ]

    assert len(example_run['grid_plot']) == 3
    for drawn, wanted in zip(example_run['grid_plot'], expected):
        for drawn_coordinate, wanted_coordinate in zip(drawn, wanted):
            np.testing.assert_array_equal(drawn_coordinate, wanted_coordinate)


def test_the_example_reads_its_grids_through_matload_and_not_scipy():
    """The two grids it loads come back as float64 columns, as MATLAB's load returns them, and loadmat is not used."""
    import inspect

    from spintropy import matload

    assert module.matload is matload
    assert 'loadmat' not in inspect.getsource(module)
    for name in ('icos_2ang_642pts', 'leb_2ang_rank_41'):
        grid = matload(str(GRID_DIRECTORY / f'{name}.mat'))
        stored = loadmat(GRID_DIRECTORY / f'{name}.mat')
        for column in ('alphas', 'betas', 'gammas', 'weights'):
            assert grid[column].dtype == np.float64
            assert np.array_equal(grid[column], stored[column].astype(np.float64))
