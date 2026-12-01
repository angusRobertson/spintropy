"""Tests for experiments/esr_dipolar/deer_4p_soft_diag.py: the SVD phasing of the echo stack, and the figures.

deer_4p_soft_diag.m reads

    [deer_echoes,deer_sigmas,deer_traces]=svd(echo_stack);
    deer_echoes=deer_echoes(:,1:3).*deer_sigmas/deer_traces(1);

so the echo components are divided by V(1,1). numpy returns V^H, and a division
by Vt[0, 0] would divide by conj(V(1,1)) instead. The first echo component
u1*sigma1/V(1,1) does not change when LAPACK rotates the phase of the singular
pair (u1, v1); u1*sigma1/conj(V(1,1)) is that times V(1,1)/conj(V(1,1)), so it
does. LAPACK returns a real V(1,1) for a tall stack, where the two agree, and
a complex one for a wide stack (echo_npts < p3_nsteps), where the plotted real
part of figure 3 would be wrong by O(1).

Ground truth, MATLAB R2026a, the .m's four lines on the 5-by-10 stack built by
_matlab_stack(), no spin system involved:

    V(1,1) = -0.0085354533310463832 - 0.034221443506952998i
    real(deer_echoes(:,1))   = 29.811970602488572  -145.43356401235755
                               -63.690228542789413  -35.370325112581106
                               -116.3973338524289
    real(deer_traces(1:3,1)) = 15.84848569745596  -10.617861449970713
                               -50.677396778577524

Only the first component of each is compared: the second and third are
divided by V(1,1) but multiplied by their own singular vectors, whose phase
LAPACK chooses, and in this probe MATLAB's came out with the opposite sign to
numpy's.

The two powder() calls are replaced by stand-ins that return a synthetic FID
set and the given echo stack, so the test reaches the SVD and the four figures
with a spin system that holds only what plot_1d reads.

The figures are checked against what the .m draws: four plot_1d panels in a
figure of the default size, laid out by kfigure with no tight layout; a surface seen from MATLAB's default view,
orthographically, in MATLAB's automatic box, a cube whose image fills the axes, fitted to the data (axis tight);
and two line plots fitted to their data, with the .m's legend and label text.

Coverage: SCOPE31-PARTIAL -- the SVD phasing and the four figures. _grumble and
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

from spintropy import deer_4p_soft_diag, kfigure
from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES

MODULE = importlib.import_module('spintropy.experiments.esr_dipolar.deer_4p_soft_diag')

# fmt: off
MATLAB_ECHO_1 = np.array([29.811970602488572, -145.43356401235755, -63.690228542789413,
                          -35.370325112581106, -116.3973338524289])
MATLAB_TRACE_1 = np.array([15.84848569745596, -10.617861449970713, -50.677396778577524])
# fmt: on

# The examples' magnet, tesla
MAGNET = 0.3451805


def _matlab_stack(m, n):
    """exp(1i*(0.3*j.*k+0.5*j.^2)).*(1+0.1*j+0.2*k)+0.05*j.*k with [j,k]=ndgrid(1:m,1:n)."""
    j = np.arange(1, m + 1)[:, None]
    k = np.arange(1, n + 1)[None, :]
    return np.exp(1j * (0.3 * j * k + 0.5 * j**2)) * (1 + 0.1 * j + 0.2 * k) + 0.05 * j * k


def _spin_system():
    """The fields plot_1d reads: the isotope list and the magnet, plus a silent output."""
    return {'sys': {'output': 'hush'}, 'comp': {'isotopes': ['E', 'E']}, 'inter': {'magnet': MAGNET}}


def _parameters(echo_npts, p3_nsteps):
    return {
        'spins': ['E'],
        'axis_units': 'GHz-labframe',
        'derivative': 0,
        'invert_axis': 1,
        'pulse_frq': [0.0, 1e8, 0.0, 0.0],
        'pulse_pwr': [1e7, 1e7, 1e7, 1e7],
        'pulse_dur': [1e-8, 1e-8, 1e-8, 1e-8],
        'pulse_phi': [0.0, 0.0, 0.0, 0.0],
        'pulse_rnk': [1, 1, 1, 1],
        'offset': 0.0,
        'sweep': 1e9,
        'npoints': 16,
        'zerofill': 32,
        'rho0': None,
        'coil': None,
        'p1_p2_gap': 1e-7,
        'p2_p4_gap': 1e-6,
        'p3_nsteps': p3_nsteps,
        'echo_time': 1e-7,
        'echo_npts': echo_npts,
        'method': 'expm',
        'assumptions': 'deer',
    }


def _figures(monkeypatch, echo_stack):
    """Run the diagnostics with powder() returning the FIDs, then the echo stack; return the four figures."""
    parameters = _parameters(echo_stack.shape[0] - 1, echo_stack.shape[1] - 1)
    rng = np.random.default_rng(44)
    fids = rng.standard_normal((parameters['npoints'], 4)) + 1j * rng.standard_normal((parameters['npoints'], 4))
    returns = iter([fids, echo_stack])
    monkeypatch.setattr(MODULE, 'powder', lambda *args, **kwargs: next(returns))
    plt.close('all')
    deer_4p_soft_diag(_spin_system(), parameters)
    figures = [plt.figure(n) for n in plt.get_fignums()]
    assert len(figures) == 4
    return figures


def _run(monkeypatch, echo_stack):
    """The lines of figures 3 and 4: the echo components and the DEER components."""
    figures = _figures(monkeypatch, echo_stack)
    echoes = figures[2].axes[0].get_lines()
    traces = figures[3].axes[0].get_lines()
    assert len(echoes) == 3 and len(traces) == 3
    return echoes, traces


def test_first_components_match_matlab_on_a_wide_stack(monkeypatch):
    """5-by-10 stack, where numpy's V(1,1) is complex: figure 3 and 4 match MATLAB R2026a."""
    echo_stack = _matlab_stack(5, 10)
    try:
        echoes, traces = _run(monkeypatch, echo_stack)
        assert echoes[0].get_ydata() == pytest.approx(MATLAB_ECHO_1, rel=1e-9, abs=1e-9)
        assert traces[0].get_ydata()[:3] == pytest.approx(MATLAB_TRACE_1, rel=1e-9, abs=1e-9)
    finally:
        plt.close('all')


@pytest.mark.parametrize(
    'shape',
    [
        # Wider than tall: LAPACK leaves V(1,1) complex
        (5, 10),
        # echo_npts=2, p3_nsteps=100: the widest the floors allow at that trace length
        (3, 101),
        # Taller than wide: V(1,1) comes back real
        (11, 7),
        # Square
        (8, 8),
    ],
)
def test_first_components_are_independent_of_the_svd_phase(monkeypatch, shape):
    """u1*sigma1/V(1,1) = A*v1/v1(1), and v1*sigma1/V(1,1) = sigma1*v1/v1(1), for any phase of v1.

    v1 is taken from the Hermitian eigenproblem A'*A, which fixes it only up to
    a phase, and the quotients by its first element remove that phase.
    """
    rng = np.random.default_rng(229)
    echo_stack = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    eigvals, eigvecs = np.linalg.eigh(echo_stack.conj().T @ echo_stack)
    v1 = eigvecs[:, -1] / eigvecs[0, -1]
    expected_echo = echo_stack @ v1
    expected_trace = np.sqrt(eigvals[-1]) * v1
    try:
        echoes, traces = _run(monkeypatch, echo_stack)
        scale = np.max(np.abs(expected_echo))
        assert echoes[0].get_ydata() == pytest.approx(np.real(expected_echo), rel=0.0, abs=1e-9 * scale)
        scale = np.max(np.abs(expected_trace))
        assert traces[0].get_ydata() == pytest.approx(np.real(expected_trace), rel=0.0, abs=1e-9 * scale)
    finally:
        plt.close('all')


def test_the_pulse_diagnostics_are_four_plot_1d_panels(monkeypatch):
    """kfigure(); subplot(2,2,k); plot_1d(...); ktitle(...): kfigure's size and layout, lab-frame GHz, axis reversed."""
    rng = np.random.default_rng(3)
    echo_stack = rng.standard_normal((9, 9)) + 1j * rng.standard_normal((9, 9))
    parameters = _parameters(8, 8)

    # The free electron's Larmor frequency at the magnet, from CODATA constants, GHz
    free_electron_g = 2.00231930436
    bohr_magneton = 9.2740100783e-24
    planck = 6.62607015e-34
    carrier = 1e-9 * free_electron_g * bohr_magneton * MAGNET / planck
    step = 1e-9 * parameters['sweep'] / parameters['zerofill']
    try:
        figure = _figures(monkeypatch, echo_stack)[0]

        # The .m scales nothing: the figure keeps the default size
        np.testing.assert_allclose(figure.get_size_inches(), _MATLAB_FIGURE_INCHES)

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
        titles = ['first pulse', 'second pulse', 'third pulse', 'fourth pulse']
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
    shape = (101, 101)
    rng = np.random.default_rng(4)
    echo_stack = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    parameters = _parameters(shape[0] - 1, shape[1] - 1)
    try:
        figure = _figures(monkeypatch, echo_stack)[1]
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

        # axis tight: each limit on the data, the trace axis running over the gap between the first echo and p4
        half_window = 1e9 * parameters['echo_time'] / 2
        trace_length = 1e6 * (parameters['p2_p4_gap'] - parameters['p1_p2_gap'])
        assert axes.get_xlim3d() == pytest.approx((0.0, trace_length))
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
        figures = _figures(monkeypatch, echo_stack)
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

            # kgrid: the major grid on both axes
            assert all(line.get_visible() for line in axes.get_xgridlines() + axes.get_ygridlines())

            # The .m's text
            assert [text.get_text() for text in axes.get_legend().get_texts()] == legend
            assert axes.get_xlabel() == xlabel
            assert axes.get_ylabel() == 'echo, real channel'
            assert axes.get_title() == 'principal components of the echo stack'
    finally:
        plt.close('all')
