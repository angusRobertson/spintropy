"""Tests for experiments/esr_dipolar/deer_3p_soft_diag.py: the DEER traces of the SVD step.

deer_3p_soft_diag.m forms the DEER traces as
deer_traces*deer_sigmas'/deer_traces(1). With [U,S,V]=svd(X) on an m-by-n echo
stack, S is m-by-n, so V*S is conformable only when the stack is square; V*S'
is n-by-m and its column k is v_k*sigma_k.

The two powder() calls are replaced by stand-ins that return a synthetic FID
set and a synthetic echo stack, so the test reaches the SVD and the four
figures with a spin system that holds only what plot_1d reads. Only the DEER
traces are compared with the .m's formula: built from numpy's V^H, the
experiment's quotient conj(V)*S'/conj(V(1,1)) is the complex conjugate of the
.m's V*S'/V(1,1), because S is real, so the plotted real part is the same.
The echo components carry a separate conjugation, tracked as a known parity
gap, and are not compared value by value; on a two-row stack their column
count is compared with MATLAB's.

The figures are checked against what the .m draws: four plot_1d panels in a
figure scaled by [2.0 1.5], laid out as kfigure lays out a new figure, since
the .m calls no tight layout; a surface seen from MATLAB's default view,
orthographically, in MATLAB's automatic box, a cube whose image fills the
axes, fitted to the data (axis tight); and two line plots fitted to their
data, with the .m's legend and label text.

Coverage: SCOPE31-PARTIAL -- the SVD step and the four figures. _grumble and
the values of the pulse and echo diagnostics are not covered.
"""

from __future__ import annotations

import importlib

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from mpl_toolkits.mplot3d import proj3d

from spintropy import deer_3p_soft_diag, kfigure
from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES

MODULE = importlib.import_module('spintropy.experiments.esr_dipolar.deer_3p_soft_diag')

# The examples' magnet, tesla
MAGNET = 0.3451805


def _spin_system():
    """The fields plot_1d reads: the isotope list and the magnet, plus a silent output."""
    return {'sys': {'output': 'hush'}, 'comp': {'isotopes': ['E', 'E']}, 'inter': {'magnet': MAGNET}}


def _parameters(echo_npts, p2_nsteps):
    return {
        'spins': ['E'],
        'axis_units': 'GHz-labframe',
        'derivative': 0,
        'invert_axis': 1,
        'pulse_frq': [0.0, 1e8, 0.0],
        'pulse_pwr': [1e7, 1e7, 1e7],
        'pulse_dur': [1e-8, 1e-8, 1e-8],
        'pulse_phi': [0.0, 0.0, 0.0],
        'pulse_rnk': [1, 1, 1],
        'offset': 0.0,
        'sweep': 1e9,
        'npoints': 16,
        'zerofill': 32,
        'rho0': None,
        'coil': None,
        'p1_p3_gap': 1e-6,
        'p2_nsteps': p2_nsteps,
        'echo_time': 1e-7,
        'echo_npts': echo_npts,
        'method': 'expm',
        'assumptions': 'deer',
    }


def _run(monkeypatch, echo_stack, parameters):
    """Run the diagnostics with powder() returning the FIDs, then the given echo stack."""
    rng = np.random.default_rng(43)
    fids = rng.standard_normal((parameters['npoints'], 4)) + 1j * rng.standard_normal((parameters['npoints'], 4))
    returns = iter([fids, echo_stack])
    monkeypatch.setattr(MODULE, 'powder', lambda *args, **kwargs: next(returns))
    plt.close('all')
    deer_3p_soft_diag(_spin_system(), parameters)
    figures = [plt.figure(n) for n in plt.get_fignums()]
    assert len(figures) == 4
    return figures


@pytest.mark.parametrize(
    ('echo_npts', 'p2_nsteps'),
    [
        # 11-by-7: taller than wide
        (10, 6),
        # 7-by-11: wider than tall
        (6, 10),
        # 9-by-9: square, where V*S without the transpose is conformable too
        (8, 8),
    ],
)
def test_deer_traces_are_v_times_s_transposed(monkeypatch, echo_npts, p2_nsteps):
    """Figure 4 plots real(V*S'/V(1,1)) in its first three columns, whatever the stack's shape."""
    rng = np.random.default_rng(85)
    shape = (echo_npts + 1, p2_nsteps + 1)
    echo_stack = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    try:
        figures = _run(monkeypatch, echo_stack, _parameters(echo_npts, p2_nsteps))

        # The .m's formula, with MATLAB's V rebuilt from numpy's V^H
        _, sigma, Vh = np.linalg.svd(echo_stack)
        V = Vh.conj().T
        S = np.zeros(shape)
        S[: sigma.size, : sigma.size] = np.diag(sigma)
        expected = np.real(V @ S.T / V[0, 0])[:, 0:3]

        traces = figures[3].axes[0].get_lines()
        assert len(traces) == 3
        for k, line in enumerate(traces):
            assert line.get_xdata().size == shape[1]
            assert line.get_ydata() == pytest.approx(expected[:, k], rel=1e-9, abs=1e-12)

        echoes = figures[2].axes[0].get_lines()
        assert len(echoes) == 3
        assert all(line.get_ydata().size == shape[0] for line in echoes)
    finally:
        plt.close('all')


def test_two_row_stack_gives_three_echo_components_like_matlab(monkeypatch):
    """A 2-by-7 stack: MATLAB's U*S is 2-by-7, so figure 3 has three lines, the third all zero.

    MATLAB R2026a, same three lines on a 2-by-7 stack: deer_echoes(:,1:3) is
    2-by-3 with a zero third column, and deer_traces(:,1:3) then errors
    ('Index in position 2 exceeds array bounds'). deer_3p_soft_diag does not
    error there, because numpy slicing clips; only figure 3 has a MATLAB
    answer to match.
    """
    rng = np.random.default_rng(7)
    echo_stack = rng.standard_normal((2, 7)) + 1j * rng.standard_normal((2, 7))
    try:
        figures = _run(monkeypatch, echo_stack, _parameters(1, 6))

        echoes = figures[2].axes[0].get_lines()
        assert len(echoes) == 3
        assert np.all(echoes[2].get_ydata() == 0.0)
        assert not np.all(echoes[1].get_ydata() == 0.0)
    finally:
        plt.close('all')


def test_deer_echoes_are_u_times_s_over_matlabs_v11(monkeypatch):
    """Figure 3 plots real(U*S/V(1,1)), and numpy's Vh[0,0] is conj(V(1,1)), which turns the phase the other way."""
    rng = np.random.default_rng(1)
    echo_stack = rng.standard_normal((7, 11)) + 1j * rng.standard_normal((7, 11))
    try:
        figures = _run(monkeypatch, echo_stack, _parameters(6, 10))

        # The .m's formula, with MATLAB's V rebuilt from numpy's V^H
        U, sigma, Vh = np.linalg.svd(echo_stack)
        V = Vh.conj().T
        S = np.zeros(echo_stack.shape)
        S[: sigma.size, : sigma.size] = np.diag(sigma)
        expected = np.real(U @ S / V[0, 0])[:, 0:3]

        # The two phases differ on this stack, or the test could not tell them apart
        assert not np.allclose(expected, np.real(U @ S / Vh[0, 0])[:, 0:3])

        echoes = figures[2].axes[0].get_lines()
        for k, line in enumerate(echoes):
            assert line.get_ydata() == pytest.approx(expected[:, k], rel=1e-9, abs=1e-12)
    finally:
        plt.close('all')


def test_the_echoes_do_not_depend_on_the_svds_phase(monkeypatch):
    """An identity: U*S/V(1,1) is unchanged when a column pair of the SVD turns by a phase, whatever LAPACK chooses."""
    rng = np.random.default_rng(2)
    echo_stack = rng.standard_normal((9, 9)) + 1j * rng.standard_normal((9, 9))
    U, sigma, Vh = np.linalg.svd(echo_stack)
    first_echo = U[:, 0] * sigma[0] / np.conj(Vh[0, 0])
    phase = np.exp(0.7j)
    turned_first_echo = (U[:, 0] * phase) * sigma[0] / np.conj(Vh[0, 0] * np.conj(phase))
    assert turned_first_echo == pytest.approx(first_echo, rel=1e-12)
    try:
        figures = _run(monkeypatch, echo_stack, _parameters(8, 8))
        assert figures[2].axes[0].get_lines()[0].get_ydata() == pytest.approx(np.real(first_echo), rel=1e-9, abs=1e-12)
    finally:
        plt.close('all')


def test_the_first_echo_is_the_stack_times_its_top_right_singular_vector_over_its_first_element(monkeypatch):
    """An identity free of numpy's svd: A*V=U*S, so U*S(:,1)/V(1,1) is A*v/v(1), v the top eigenvector of A'*A."""
    rng = np.random.default_rng(5)
    echo_stack = rng.standard_normal((7, 11)) + 1j * rng.standard_normal((7, 11))
    top_vector = np.linalg.eigh(echo_stack.conj().T @ echo_stack)[1][:, -1]
    first_echo = echo_stack @ top_vector / top_vector[0]
    try:
        figures = _run(monkeypatch, echo_stack, _parameters(6, 10))
        assert figures[2].axes[0].get_lines()[0].get_ydata() == pytest.approx(np.real(first_echo), rel=1e-9, abs=1e-11)
    finally:
        plt.close('all')


def test_the_pulse_diagnostics_are_four_plot_1d_panels_in_a_scaled_figure(monkeypatch):
    """kfigure(); scale_figure([2.0 1.5]); subplot(2,2,k); plot_1d(...); ktitle(...): kfigure's layout, GHz reversed."""
    parameters = _parameters(8, 8)
    rng = np.random.default_rng(3)
    echo_stack = rng.standard_normal((9, 9)) + 1j * rng.standard_normal((9, 9))

    # The free electron's Larmor frequency at the magnet, from CODATA constants, GHz
    free_electron_g = 2.00231930436
    bohr_magneton = 9.2740100783e-24
    planck = 6.62607015e-34
    carrier = 1e-9 * free_electron_g * bohr_magneton * MAGNET / planck
    step = 1e-9 * parameters['sweep'] / parameters['zerofill']
    try:
        figure = _run(monkeypatch, echo_stack, parameters)[0]

        # The figure is the default size scaled by [2.0 1.5]
        default_size = np.asarray(_MATLAB_FIGURE_INCHES)
        np.testing.assert_allclose(figure.get_size_inches(), default_size * [2.0, 1.5])

        # The .m has no tight layout: the figure keeps the layout kfigure() gives a new figure
        fresh_figure = kfigure()
        assert type(figure.get_layout_engine()) is type(fresh_figure.get_layout_engine())

        # The margins kfigure() gives a new figure, read before anything is drawn in it
        default_margins = {name: getattr(fresh_figure.subplotpars, name) for name in ('left', 'bottom', 'right', 'top')}

        # Laid out, its margins are those defaults or wider, never the tight layout's narrower ones
        figure.canvas.draw()
        margins = figure.subplotpars
        assert margins.left >= default_margins['left'] - 1e-9
        assert margins.bottom >= default_margins['bottom'] - 1e-9
        assert margins.right <= default_margins['right'] + 1e-9
        assert margins.top <= default_margins['top'] + 1e-9

        # Four panels on a 2-by-2 grid, in subplot order, each titled as in the .m
        titles = ['frequency sweep epr', 'first pulse', 'second pulse', 'third pulse']
        assert len(figure.axes) == 4
        for k, axes in enumerate(figure.axes):
            assert axes.get_subplotspec().get_geometry() == (2, 2, k, k)
            assert axes.get_title() == titles[k]

            # One spectrum on plot_1d's lab-frame axis: GHz around the carrier, one sweep wide, high frequency left
            lines = axes.get_lines()
            assert len(lines) == 1
            frequencies = lines[0].get_xdata()
            assert frequencies.size == parameters['zerofill']
            assert abs(np.mean(frequencies) - carrier) < step
            assert np.ptp(frequencies) == pytest.approx(1e-9 * parameters['sweep'], rel=2 / parameters['zerofill'])
            assert axes.get_xlabel() == 'E frequency / GHz'
            assert axes.xaxis_inverted()
    finally:
        plt.close('all')


def test_the_echo_stack_is_a_surface_seen_from_matlabs_default_view(monkeypatch):
    """surf(...); axis tight; no view() and no box: every cell coloured by height, azimuth -37.5, elevation 30.

    MATLAB's 3-D axes default to azimuth -37.5, elevation 30, an orthographic
    projection and an automatic plot box, whose image is a cube's stretched
    across and down until it fills the axes. Seen so, the corner at the low ends
    of x and y is the lowest drawn, the x edge from it rises to the right and the
    y edge to the left, and the upright edges are drawn the same length. The
    stretches leave the ratios of lengths across the screen, and those of rises
    up it, as a cube's: across, the x edge spans cot(37.5 deg) times the y edge;
    up, the x edge rises tan(37.5 deg) times the y edge, and an upright edge is
    cot(30 deg) over sin(37.5 deg) + cos(37.5 deg) of the floor's rise. The box's
    image spans the axes' box across and down, centred on it.
    """
    echo_npts, p2_nsteps = 100, 100
    shape = (echo_npts + 1, p2_nsteps + 1)
    rng = np.random.default_rng(4)
    echo_stack = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    parameters = _parameters(echo_npts, p2_nsteps)
    try:
        figure = _run(monkeypatch, echo_stack, parameters)[1]
        figure.canvas.draw()
        axes = figure.axes[0]
        assert axes.name == '3d'

        # One face per grid cell, every cell drawn
        assert len(axes.collections) == 1
        surface = axes.collections[0]
        assert len(surface.get_paths()) == (shape[0] - 1) * (shape[1] - 1)

        # Each face coloured by the height at its first corner, over all heights (drawing sorts the faces)
        heights = echo_stack.real
        scaled = (heights[:-1, :-1] - heights.min()) / (heights.max() - heights.min())
        expected_colours = matplotlib.colormaps['viridis'](scaled).reshape(-1, 4)
        drawn_colours = np.asarray(surface.get_facecolor())
        assert drawn_colours.shape == expected_colours.shape
        np.testing.assert_allclose(
            drawn_colours[np.lexsort(drawn_colours.T)], expected_colours[np.lexsort(expected_colours.T)], atol=1e-12
        )

        # axis tight: each limit on the data
        half_window = 1e9 * parameters['echo_time'] / 2
        assert axes.get_xlim3d() == pytest.approx((0.0, 1e6 * parameters['p1_p3_gap']))
        assert axes.get_ylim3d() == pytest.approx((-half_window, half_window))
        assert axes.get_zlim3d() == pytest.approx((np.min(echo_stack.real), np.max(echo_stack.real)))

        # The box's corners as drawn: the one at ix + 2*iy + 4*iz lies at the high end of each axis whose index is 1
        limits = [axes.get_xlim3d(), axes.get_ylim3d(), axes.get_zlim3d()]
        box_corners = np.array(
            [[limits[0][ix], limits[1][iy], limits[2][iz]] for iz in (0, 1) for iy in (0, 1) for ix in (0, 1)]
        )
        projected_x, projected_y, _ = proj3d.proj_transform(
            box_corners[:, 0], box_corners[:, 1], box_corners[:, 2], axes.get_proj()
        )
        corners = axes.transData.transform(np.column_stack([projected_x, projected_y]))
        near_corner = corners[0]
        x_edge = corners[1] - near_corner
        y_edge = corners[2] - near_corner

        # The near corner is the lowest on the screen; x rises to the right and y to the left
        assert near_corner[1] == corners[:, 1].min()
        assert x_edge[0] > 0 and x_edge[1] > 0
        assert y_edge[0] < 0 and y_edge[1] > 0

        # Parallel upright edges, and the azimuth across the screen and up it
        upright_edges = corners[4:] - corners[:4]
        np.testing.assert_allclose(upright_edges[:, 0], 0.0, atol=1e-6)
        np.testing.assert_allclose(upright_edges[:, 1], upright_edges[0, 1], rtol=1e-9)
        assert x_edge[0] / -y_edge[0] == pytest.approx(1 / np.tan(np.radians(37.5)), rel=1e-3)
        assert x_edge[1] / y_edge[1] == pytest.approx(np.tan(np.radians(37.5)), rel=1e-3)

        # The elevation, from a cube's upright edge against its floor's rise
        cube_ratio = (1 / np.tan(np.radians(30))) / (np.sin(np.radians(37.5)) + np.cos(np.radians(37.5)))
        assert upright_edges[0, 1] / (x_edge[1] + y_edge[1]) == pytest.approx(cube_ratio, rel=1e-3)

        # MATLAB's automatic box: the image spans the axes' box across and down, centred on it
        axes_box = axes.get_position(original=True).transformed(figure.transFigure)
        image_width = np.ptp(corners[:, 0])
        image_height = np.ptp(corners[:, 1])
        assert image_width == pytest.approx(axes_box.width, rel=1e-6)
        assert image_height == pytest.approx(axes_box.height, rel=1e-6)
        assert (corners[:, 0].min() + corners[:, 0].max()) / 2 == pytest.approx(
            (axes_box.x0 + axes_box.x1) / 2, abs=1e-6 * axes_box.width
        )
        assert (corners[:, 1].min() + corners[:, 1].max()) / 2 == pytest.approx(
            (axes_box.y0 + axes_box.y1) / 2, abs=1e-6 * axes_box.height
        )

        # The .m's labels
        assert axes.get_title() == 'echo stack, unphased'
        assert axes.get_xlabel() == r'2nd pulse position, $\mu$s'
        assert axes.get_ylabel() == 'echo window, ns'
    finally:
        plt.close('all')


def test_the_component_plots_fit_their_data_and_carry_the_m_files_text(monkeypatch):
    """axis tight on both line plots, and klegend's LaTeX legends and the mu-second label as the .m writes them."""
    rng = np.random.default_rng(6)
    echo_stack = rng.standard_normal((11, 7)) + 1j * rng.standard_normal((11, 7))
    legends = [
        [r'${\bf{u}}_1\cdot\sigma_1$', r'${\bf{u}}_2\cdot\sigma_2$', r'${\bf{u}}_3\cdot\sigma_3$'],
        [r'${\bf{v}}_1\cdot\sigma_1$', r'${\bf{v}}_2\cdot\sigma_2$', r'${\bf{v}}_3\cdot\sigma_3$'],
    ]
    xlabels = ['echo window, ns', r'2nd pulse insertion point, $\mu$s']
    try:
        figures = _run(monkeypatch, echo_stack, _parameters(10, 6))
        for figure, legend, xlabel in zip(figures[2:], legends, xlabels):
            # Drawing parses every label's mathtext
            figure.canvas.draw()
            axes = figure.axes[0]

            # axis tight: both axes end on the data
            lines = axes.get_lines()
            abscissae = np.concatenate([line.get_xdata() for line in lines])
            ordinates = np.concatenate([line.get_ydata() for line in lines])
            assert axes.get_xlim() == pytest.approx((abscissae.min(), abscissae.max()))
            assert axes.get_ylim() == pytest.approx((ordinates.min(), ordinates.max()))

            # The .m's text
            assert [text.get_text() for text in axes.get_legend().get_texts()] == legend
            assert axes.get_xlabel() == xlabel
            assert axes.get_ylabel() == 'echo, real channel'
            assert axes.get_title() == 'principal components of the echo stack'
    finally:
        plt.close('all')
