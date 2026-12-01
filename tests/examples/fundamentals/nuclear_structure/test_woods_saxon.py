"""Tests for examples/fundamentals/nuclear_structure/woods_saxon.py.

The potential sits on the grid that ``fdlap`` actually differentiates on.
``fdlap`` normalises its stencils by ``(npts/extent)**2``, which is a periodic
grid with spacing ``extent/npts``: the point after the last one is the first
one again. A potential sampled on ``linspace(xmin, xmax, npts)``, spacing
``extent/(npts-1)``, would make the kinetic and potential parts of the
Hamiltonian describe two different grids. The potential sits at
``xmin + i*extent/npts``, and the two volume plots end at the last grid point,
``xmax - extent/npts``, rather than at ``xmax``.

The grid test replaces the eigensolver with a stand-in, so that it checks the
grid and the plot extents alone in about 0.1 s. The energy test runs the real
5-state solve on the 125000-point grid. That solve took 4.6 to 7.8 s on two
cores. The energies it gives match the numbers Spinach quotes for the periodic
grid, to the two decimals it quotes, and the linspace grid gives the numbers
it quotes for that grid instead.

Both tests replace volplot with a recorder that leaves the figure as volplot
leaves it, cleared and holding one three-dimensional axes, so that the labels
the .m puts on each plot, its kzlabel among them, have the axes they label.

Coverage: SCOPE31-PARTIAL -- the potential grid, the plot extents, the energies
and which eigenstate is plotted.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy.examples.fundamentals.nuclear_structure import woods_saxon as module


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every figure after each test."""
    yield
    plt.close('all')


def _volplot_axes():
    """The axes volplot draws into: the current figure, cleared, with one three-dimensional axes."""
    figure = plt.gcf()
    figure.clf()
    figure.add_subplot(111, projection='3d')


def test_woods_saxon_periodic_grid_and_plot_extents(monkeypatch):
    """V is sampled on the periodic fdlap grid, and both plots end at its last point."""
    plots = []
    captures = {}

    def volplot_recorder(data_cube, axis_ranges):
        plots.append((data_cube, np.array(axis_ranges, dtype=float)))
        _volplot_axes()

    def eigsh_stand_in(H, k, which):
        return np.arange(float(k)), np.zeros((H.shape[0], k))

    monkeypatch.setattr(module, 'volplot', volplot_recorder)
    monkeypatch.setattr(module, 'eigsh', eigsh_stand_in)
    monkeypatch.setattr(module, 'spinach_capture', lambda **kw: captures.update(kw))
    monkeypatch.setattr(module.plt, 'show', lambda *a, **k: None)
    module.woods_saxon()

    # The example's defaults: mass number 20, box of three radii each way, 50 points
    r_nuc = 1.25 * 20 ** (1 / 3)
    V0, a, npts = 50, 0.5, 50
    lo, size = -3 * r_nuc, 6 * r_nuc

    # Both plots end one grid spacing short of the box edge
    expected_ranges = np.array([lo, lo + size - size / npts] * 3)
    assert len(plots) == 2
    for _, axis_ranges in plots:
        np.testing.assert_allclose(axis_ranges, expected_ranges, rtol=0, atol=1e-12)

    # The potential on the periodic grid, written out from the .m formula
    x = lo + np.arange(npts) * size / npts
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    V_expected = -V0 / (1 + np.exp((np.sqrt(X**2 + Y**2 + Z**2) - r_nuc) / a))
    np.testing.assert_allclose(captures['V'], V_expected, rtol=0, atol=1e-12)
    assert plots[0][0] is captures['V']

    # The periodic grid contains the origin, and linspace(-3r, 3r, 50) does not
    assert captures['V'][25, 25, 25] == -V0 / (1 + np.exp(-r_nuc / a))


def test_woods_saxon_energies_match_upstream(monkeypatch):
    """The real eigensolve reproduces Spinach's energies on the periodic grid.

    Spinach's commit 9c2126a1 gives -33.77 / -20.19 / -5.85 MeV at npts = 50 on
    the periodic grid, measured in MATLAB, and -33.35 / -19.45 / -4.88 on the
    linspace grid. The middle value is the p-triplet, three degenerate states.
    The tolerance is half a unit in the last digit Spinach quotes. The second
    plot must show the eigenvector of the fifth energy, which is psi(:,5) in
    the .m.
    """
    plots = []
    captures = {}
    solved = {}
    real_eigsh = module.eigsh

    def eigsh_recorder(H, k, which):
        E, psi = real_eigsh(H, k=k, which=which)
        solved.update({'H': H, 'E': E})
        return E, psi

    def volplot_recorder(data_cube, axis_ranges):
        plots.append(data_cube)
        _volplot_axes()

    monkeypatch.setattr(module, 'volplot', volplot_recorder)
    monkeypatch.setattr(module, 'eigsh', eigsh_recorder)
    monkeypatch.setattr(module, 'spinach_capture', lambda **kw: captures.update(kw))
    monkeypatch.setattr(module.plt, 'show', lambda *a, **k: None)
    module.woods_saxon()

    # Spinach's energies on the periodic grid, to the two decimals it quotes
    E = captures['E']
    assert E is solved['E']
    assert np.all(np.diff(E) >= 0)
    np.testing.assert_allclose(E[[0, 1, 4]], [-33.77, -20.19, -5.85], rtol=0, atol=0.005)
    assert E[1:4].max() - E[1:4].min() <= 1e-9 * abs(E[1])

    # The plotted state is the eigenvector of the fifth energy
    v = plots[1].ravel(order='F')
    residual = np.linalg.norm(solved['H'] @ v - E[4] * v)
    assert residual <= 1e-9 * abs(E[4]) * np.linalg.norm(v)
