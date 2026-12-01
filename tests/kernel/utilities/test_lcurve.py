"""Contract tests for kernel/utilities/lcurve.py.

The load-bearing claims:

- the corner of a synthetic symmetric L-curve is found near lambda=1, and the
  margin of the end bands does not move it;
- the six `grumble` refusals each fire for their own reason and no other:
  positivity of lam, err and reg, the six-element minimum, ascending lam, and
  membership of mode in {'log','linear'};
- the sweep-shape complaint is a WARNING and not an error -- upstream chose
  `warning(...)` over `error(...)` in lcurve.m and lcurve() must not upgrade it;
- a well-formed trade-off curve emits NO warning at all;
- the corner refusal fires when the curvature peaks inside the discarded end
  bands, and is a hard error rather than a returned endpoint;
- the 0-based rebasing of upstream's two 1-based edge bounds agrees with a
  literal transcription of the 1-based arithmetic, element for element, over
  every possible peak position on the 1000-point resampled grid. This is the
  one place lcurve() cannot copy the `.m` verbatim, so it is checked against
  the `.m`'s own arithmetic rather than against an expectation;
- the resampling is MATLAB's `spapi(optknt(log_lam,5),log_lam,...)`: an order-5
  (degree-4) spline on optimal-recovery knots, not a degree-5 spline on
  FITPACK's data-site knots. The knots, the resampled curve and the reported
  corner are each checked against MATLAB R2026a, which ran `optknt`, `spapi`,
  `fnbrk`, `fnval` and `lcurve.m` on the same sweeps. There,
  `fnbrk(sp_err,'order')` returned 5 for
  every sweep;
- the symmetric sweep's corner is an exact tie between two grid points, which
  float64 rounding breaks differently on different numerical stacks, so there
  the corner is checked by the `.m`'s first-maximum rule on the curvature this
  run computed, with MATLAB's answer pinned as one point of the tied pair;
- the two panels are `subplot(1,2,1)` and `subplot(1,2,2)` of the current
  figure, each `axis tight` and each with `kgrid`'s grid, and the figure keeps
  the layout it was opened with;
- with no figure open, the figure that `subplot` opens is laid out as one
  opened by `kfigure()`, as MATLAB's `subplot` opens a MATLAB figure, so the
  right panel's labels clear the left panel;
- both panels are labelled with the `.m`'s text by `kxlabel` and `kylabel`,
  which set the text sizes of the axes.
"""

from __future__ import annotations

import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from spintropy import kfigure, kxlabel, kylabel, lcurve  # noqa: E402


def _synthetic_corner(n=9):
    """A symmetric synthetic L-curve with its corner at lambda = 1."""
    lam = np.logspace(-3, 3, n)
    return lam, np.sqrt(1 + lam**2), np.sqrt(1 + lam**-2)


@pytest.fixture(autouse=True)
def _close_figures():
    """lcurve() draws into the current figure, opening one when none is open, and never closes it."""
    yield
    plt.close('all')


def test_lcurve_finds_the_synthetic_corner():
    """The maximum-curvature point of the symmetric synthetic L-curve lies near lambda=1."""
    lam, err, reg = _synthetic_corner()
    lam_opt = lcurve(lam, err, reg, 'log')
    assert 0.1 < lam_opt < 10


def test_lcurve_is_silent_on_a_well_formed_trade_off_curve():
    """A sweep where err rises and reg falls must emit no warning at all."""
    lam, err, reg = _synthetic_corner()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        lcurve(lam, err, reg, 'log')


def test_lcurve_warns_but_does_not_bomb_out_on_a_non_trade_off_sweep():
    """lcurve.m chose warning() over error() when reg fails to decrease with lam."""
    lam, err, _ = _synthetic_corner()
    reg = np.sqrt(1 + lam**2)
    with pytest.warns(UserWarning, match='err should increase and reg should decrease with lam'):
        with pytest.raises(ValueError, match='outside the regularisation parameter range'):
            lcurve(lam, err, reg, 'log')


def test_lcurve_refuses_a_corner_at_the_edge():
    """A sweep whose curvature peaks in the discarded end bands is refused, not answered."""
    lam = np.logspace(-3, 3, 9)
    err = np.sqrt(1 + (1e3 * lam) ** 2)
    reg = np.sqrt(1 + (1e3 * lam) ** -2)
    with pytest.raises(ValueError, match='outside the regularisation parameter range'):
        lcurve(lam, err, reg, 'log')


@pytest.mark.parametrize(
    'kwargs, message',
    [
        ({'lam': np.r_[-1.0, np.logspace(-3, 3, 9)[1:]]}, 'lam must be a 1D array of positive real numbers'),
        ({'err': np.r_[-1.0, np.sqrt(1 + np.logspace(-3, 3, 9) ** 2)[1:]]}, 'err must be a 1D array of positive'),
        ({'reg': np.r_[-1.0, np.sqrt(1 + np.logspace(-3, 3, 9) ** -2)[1:]]}, 'reg must be a 1D array of positive'),
        ({'slice_to': 5}, 'at least six regularisation parameter values are required'),
        ({'reverse': True}, 'lam must be in ascending order'),
        ({'mode': 'quadratic'}, "mode must be either 'log' or 'linear'"),
        ({'mode': 5}, "mode must be either 'log' or 'linear'"),
    ],
)
def test_lcurve_grumble_refusals(kwargs, message):
    """Each check the live grumble gained must fire, and for its own reason."""
    lam, err, reg = _synthetic_corner()
    mode = kwargs.pop('mode', 'log')
    if kwargs.pop('reverse', False):
        lam, err, reg = lam[::-1], err[::-1], reg[::-1]
    slice_to = kwargs.pop('slice_to', None)
    if slice_to is not None:
        lam, err, reg = lam[:slice_to], err[:slice_to], reg[:slice_to]
    lam = kwargs.pop('lam', lam)
    err = kwargs.pop('err', err)
    reg = kwargs.pop('reg', reg)
    assert not kwargs
    with pytest.raises(ValueError, match=message):
        lcurve(lam, err, reg, mode)


def test_lcurve_length_mismatch_is_still_refused():
    """Arrays of unequal length are refused, with the .m's message."""
    lam, err, reg = _synthetic_corner()
    with pytest.raises(ValueError, match='same number of elements'):
        lcurve(lam, err[:-1], reg, 'log')


def _matlab_corner(kappa):
    """Literal 1-based transcription of lcurve.m's corner search."""
    n = kappa.size
    margin = int(np.ceil(n / 40))
    window = [kappa[i - 1] for i in range(1 + margin, n - margin + 1)]
    index = int(np.argmax(np.array(window))) + 1 + margin
    refused = (index <= 2 * margin) or (index >= n - 2 * margin)
    return index, refused


def _ported_corner(kappa):
    """The 0-based form lcurve.py carries, lifted verbatim from it."""
    margin = int(np.ceil(kappa.size / 40))
    index = int(np.argmax(kappa[margin : kappa.size - margin])) + margin
    refused = (index < 2 * margin) or (index >= kappa.size - 2 * margin - 1)
    return index, refused


def test_lcurve_edge_bounds_agree_with_the_matlab_arithmetic():
    """index_ML == index_PY + 1 and the refusal verdict is identical, at every peak position."""
    size = 1000
    for peak in range(size):
        kappa = np.zeros(size)
        kappa[peak] = 1.0
        ml_index, ml_refused = _matlab_corner(kappa)
        py_index, py_refused = _ported_corner(kappa)
        assert ml_index == py_index + 1, f'peak {peak}: ML {ml_index} vs PY {py_index}'
        assert ml_refused == py_refused, f'peak {peak}: refusal verdict differs'


def test_lcurve_edge_bounds_agree_on_random_arrays():
    """The same equivalence on random curvature arrays of assorted lengths, ties included."""
    rng = np.random.default_rng(20260804)
    for trial in range(2000):
        size = int(rng.integers(120, 401))
        kappa = rng.standard_normal(size)
        if trial % 7 == 0:
            kappa = np.round(kappa, 1)
        ml_index, ml_refused = _matlab_corner(kappa)
        py_index, py_refused = _ported_corner(kappa)
        assert ml_index == py_index + 1
        assert ml_refused == py_refused


def _asymmetric_sweep(n):
    """An asymmetric L-curve of n points on [1e-2, 1e2], the sweep of the MATLAB oracle probe."""
    lam = np.logspace(-2, 2, n)
    return lam, np.sqrt(1 + (lam / 0.3) ** 2) + 0.05 * lam, (1 + (lam / 3.0) ** -3) ** 0.5


@pytest.mark.parametrize(
    'sweep, lam_opt_matlab',
    [
        (_asymmetric_sweep(6), 7.1590410859648861),
        (_asymmetric_sweep(7), 7.9965545258923481),
        (_asymmetric_sweep(30), 3.8957456157755033),
    ],
    ids=['asymmetric-6', 'asymmetric-7', 'asymmetric-30'],
)
def test_lcurve_corner_matches_matlab(sweep, lam_opt_matlab):
    """lam_opt is MATLAB's lcurve() answer; adjacent grid points differ by a factor of 1.009."""
    lam, err, reg = sweep
    lam_opt = lcurve(lam, err, reg, 'log')
    np.testing.assert_allclose(lam_opt, lam_opt_matlab, rtol=1e-12, atol=0)


# MATLAB's lcurve() answer on the symmetric 9-point sweep: grid point 500
# (0-based) of the 1000-point resample, one of the two points that tie
LAM_OPT_SYMMETRIC_9_MATLAB = 1.0069386314760276


def test_lcurve_symmetric_corner_is_the_first_maximum_of_the_tied_pair():
    """The symmetric sweep's corner is an exact tie, and the first maximum breaks it.

    The sweep is unchanged by lam -> 1/lam with err and reg exchanged, so its
    log-log curvature is even about lambda = 1, which falls midway between grid
    points 499 and 500. In exact arithmetic the two tie, and the `.m`'s
    `[~,index]=max(...)` takes the first of them, point 499. In float64 the tie
    is broken by rounding in the logarithms of the data, the knots, the spline
    solve and the stencils, which differs between numerical stacks; MATLAB's run
    landed on point 500. So MATLAB's grid point is pinned, the tie is asserted,
    and the first-maximum rule is applied to the curvature this run computed.
    """
    lam, err, reg = _synthetic_corner(9)
    lam_opt = lcurve(lam, err, reg, 'log')
    lam_fine, kappa = plt.gcf().axes[1].lines[0].get_data()

    # MATLAB's answer is point 500 of the same resample
    np.testing.assert_allclose(lam_fine[500], LAM_OPT_SYMMETRIC_9_MATLAB, rtol=1e-12, atol=0)

    # The pair ties to far better than the 6e-4 a single grid step drops
    np.testing.assert_allclose(kappa[499], kappa[500], rtol=1e-9, atol=0)

    # The first maximum of the pair, as max() in lcurve.m takes it
    assert lam_opt == lam_fine[499 + int(kappa[500] > kappa[499])]


def test_lcurve_resamples_the_curve_as_matlab_does():
    """The plotted curve is MATLAB's fnval() of the spapi() interpolant, between the samples too."""
    lam, err, reg = _asymmetric_sweep(7)
    lcurve(lam, err, reg, 'log')
    curve = plt.gcf().axes[0].lines[0]
    index = [0, 56, 250, 725, 943, 999]
    # fmt: off
    log_err_matlab = [0.00045811326540289498, 0.036400320762984065, 0.0077193928914397244,
                      1.4356588237315155, 2.2984179461022567, 2.5293467129644847]
    log_reg_matlab = [3.7156818901219837, 3.3657040748751985, 2.2217346817538441,
                      -0.033043609930103697, 0.079096632721219778, 5.8628963569949716e-06]
    # fmt: on
    np.testing.assert_allclose(np.log10(curve.get_xdata())[index], log_err_matlab, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.log10(curve.get_ydata())[index], log_reg_matlab, rtol=0, atol=1e-12)


@pytest.mark.parametrize('open_figure', [plt.figure, kfigure], ids=['figure', 'kfigure'])
def test_lcurve_draws_its_two_panels_into_the_current_figure(open_figure):
    """subplot(1,2,1) and subplot(1,2,2) go into the figure the caller opened, under its own layout."""
    figure = open_figure()
    layout_engine = figure.get_layout_engine()
    lam, err, reg = _asymmetric_sweep(30)
    lcurve(lam, err, reg, 'log')
    assert plt.get_fignums() == [figure.number]
    assert [axes.get_subplotspec().get_geometry() for axes in figure.axes] == [(1, 2, 0, 0), (1, 2, 1, 1)]
    assert plt.gca() is figure.axes[1]
    assert figure.get_layout_engine() is layout_engine


def _panel_boxes(figure):
    """The two panels' boxes in figure fractions, once the figure is drawn."""
    figure.canvas.draw()
    return [axes.get_position().bounds for axes in figure.axes]


def test_lcurve_opens_one_figure_when_none_is_open():
    """With no figure open, subplot(1,2,1) makes one, and both panels are in it."""
    lam, err, reg = _asymmetric_sweep(30)
    lcurve(lam, err, reg, 'log')
    assert len(plt.get_fignums()) == 1
    assert len(plt.gcf().axes) == 2


def test_lcurve_lays_the_figure_it_opens_out_as_kfigure_does():
    """The figure MATLAB's subplot opens is a MATLAB figure, so the panels sit as they do after kfigure()."""
    kfigure()
    lam, err, reg = _asymmetric_sweep(30)
    lcurve(lam, err, reg, 'log')
    boxes_after_kfigure = _panel_boxes(plt.gcf())
    plt.close('all')

    # The same sweep with no figure open
    lam, err, reg = _asymmetric_sweep(30)
    lcurve(lam, err, reg, 'log')
    figure = plt.gcf()
    np.testing.assert_allclose(_panel_boxes(figure), boxes_after_kfigure, rtol=0, atol=1e-12)

    # MATLAB's default margins, widened only where the labels need it
    curve_axes, curvature_axes = figure.axes
    assert curve_axes.get_position().x0 >= 0.13 - 1e-9
    assert curvature_axes.get_position().x1 <= 0.905 + 1e-9

    # The right panel's labels and tick labels clear the left panel's box
    renderer = figure.canvas.get_renderer()
    assert curvature_axes.get_tightbbox(renderer).x0 > curve_axes.get_window_extent(renderer).x1


def _drawn_figure(mode):
    """The figure lcurve() drew the 30-point asymmetric sweep into, opened first as the .m's callers open it."""
    kfigure()
    try:
        lam, err, reg = _asymmetric_sweep(30)
        lcurve(lam, err, reg, mode)
    except ValueError as error:
        # Both panels are drawn before the corner search, so a refused corner still leaves them
        assert 'outside the regularisation parameter range' in str(error)
    figure = plt.gcf()
    assert len(figure.axes) == 2
    return figure


@pytest.mark.parametrize('mode', ['log', 'linear'])
def test_lcurve_panels_are_tight_to_their_curves(mode):
    """axis tight in both panels: each axis runs from the curve's smallest value to its largest."""
    for axes in _drawn_figure(mode).axes:
        x_values, y_values = axes.lines[0].get_data()
        assert axes.get_xlim() == pytest.approx((np.min(x_values), np.max(x_values)), rel=1e-12)
        assert axes.get_ylim() == pytest.approx((np.min(y_values), np.max(y_values)), rel=1e-12)


@pytest.mark.parametrize('mode', ['log', 'linear'])
def test_lcurve_panels_carry_the_grid_of_kgrid(mode):
    """kgrid in both panels: major grid lines on every axis, minor ones where a log scale makes minor ticks."""
    figure = _drawn_figure(mode)
    figure.canvas.draw()
    curve_axes, curvature_axes = figure.axes
    assert (curve_axes.get_xscale(), curve_axes.get_yscale(), curvature_axes.get_xscale()) == (mode, mode, 'log')
    for axes in figure.axes:
        assert all(line.get_visible() for line in axes.get_xgridlines() + axes.get_ygridlines())
    log_axes = [curvature_axes.xaxis] + ([curve_axes.xaxis, curve_axes.yaxis] if mode == 'log' else [])
    minor = [tick.gridline.get_visible() for axis in log_axes for tick in axis.get_minor_ticks()]
    assert all(minor)

    # matplotlib drops the minor ticks of a log axis too short for them, so only the log-log panel is sure to have some
    if mode == 'log':
        assert minor


# matplotlib's own text sizes, whatever an earlier test left in rcParams
MATPLOTLIB_TEXT_SIZES = {
    'font.size': 10.0,
    'xtick.labelsize': 'medium',
    'ytick.labelsize': 'medium',
    'axes.labelsize': 'medium',
}

# The text of the .m's kxlabel and kylabel calls, panel by panel
AXIS_LABELS = [('least squares error', 'regularisation error'), ('regularisation parameter', 'L-curve curvature')]


def _text_sizes(axes):
    """The sizes, in points, of a drawn axes' x tick labels, its y tick labels and its two axis labels."""

    axes.figure.canvas.draw()
    return (
        {label.get_fontsize() for label in axes.get_xticklabels()},
        {label.get_fontsize() for label in axes.get_yticklabels()},
        axes.xaxis.label.get_fontsize(),
        axes.yaxis.label.get_fontsize(),
    )


def _labelled_reference(by_the_helpers):
    """The text sizes of a fresh axes holding one line, labelled by kxlabel and kylabel or by matplotlib."""

    # One line on a fresh axes
    figure = plt.figure()
    axes = figure.add_subplot()
    axes.plot([0.0, 1.0], [0.0, 1.0])

    # Its labels, through the helpers or through matplotlib's own setters
    if by_the_helpers:
        kxlabel('x', ax=axes)
        kylabel('y', ax=axes)
    else:
        axes.set_xlabel('x')
        axes.set_ylabel('y')

    # The sizes once drawn
    sizes = _text_sizes(axes)
    plt.close(figure)
    return sizes


@pytest.mark.parametrize('mode', ['log', 'linear'])
def test_lcurve_panels_are_labelled_by_kxlabel_and_kylabel(mode):
    """kxlabel and kylabel in both panels: the .m's text, at the sizes the helpers give the axes."""

    # The two ways of labelling, and lcurve's panels, all from matplotlib's own sizes
    with matplotlib.rc_context(MATPLOTLIB_TEXT_SIZES):
        by_the_helpers = _labelled_reference(True)
        by_matplotlib = _labelled_reference(False)
        panels = _drawn_figure(mode).axes
        drawn = [_text_sizes(axes) for axes in panels]

    # The helpers set sizes of their own, so the two ways of labelling can be told apart
    assert by_the_helpers != by_matplotlib

    # The .m's text in panel order, each panel labelled as the helpers label an axes
    assert [(axes.get_xlabel(), axes.get_ylabel()) for axes in panels] == AXIS_LABELS
    assert drawn == [by_the_helpers, by_the_helpers]


# fmt: off
_ASYMMETRIC_30_INTERIOR_KNOTS_MATLAB = [
    -1.6712356495667136, -1.5224102498357674, -1.3811142811235582,
    -1.2420234361162703, -1.1036800443796502, -0.96560086199718476,
    -0.82761640583516394, -0.68966608202258617, -0.55172807874546037,
    -0.41379452463384303, -0.27586257486522398, -0.13793119617309346,
    1.1408457004934368e-17, 0.13793119617309343, 0.27586257486522398,
    0.41379452463384303, 0.55172807874546037, 0.68966608202258606,
    0.82761640583516394, 0.96560086199718476, 1.1036800443796502,
    1.2420234361162703, 1.3811142811235582, 1.5224102498357672,
    1.6712356495667138,
]
# fmt: on


@pytest.mark.parametrize(
    'sweep, interior_matlab',
    [
        (_synthetic_corner(9), [-1.2089474441222532, -0.39332452241212174, 0.39332452241212151, 1.2089474441222534]),
        (_asymmetric_sweep(6), [-1.4828717963689046e-16]),
        (_asymmetric_sweep(7), [-0.38645388340418019, 0.38645388340418019]),
        (_asymmetric_sweep(30), _ASYMMETRIC_30_INTERIOR_KNOTS_MATLAB),
    ],
    ids=['symmetric-9', 'asymmetric-6', 'asymmetric-7', 'asymmetric-30'],
)
def test_optknt_knots_match_matlab(sweep, interior_matlab):
    """k-fold end knots around the n-k Newton-refined interior knots, so spapi() infers order 5."""
    from spintropy.kernel.utilities.lcurve import _optknt

    log_lam = np.log10(sweep[0])
    knots = _optknt(log_lam, 5)
    assert knots.size - log_lam.size == 5
    np.testing.assert_array_equal(knots[:5], np.full(5, log_lam[0]))
    np.testing.assert_array_equal(knots[-5:], np.full(5, log_lam[-1]))
    np.testing.assert_allclose(knots[5:-5], interior_matlab, rtol=0, atol=1e-14)
