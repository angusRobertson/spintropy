"""Tests for examples/fundamentals/correlation_function_4.py.

The example's .m builds the Monte-Carlo correlation function as

    [cf_mc,lags]=xcorr(squeeze(W(k,m,:)),squeeze(W(p,q,:)),nlags,'normalized');
    cf_mc=(1/(2*L+1))*ifftshift(cf_mc); lags=ifftshift(lags);

With a second signal supplied, ``'normalized'`` divides the raw cross-correlation
by ``sqrt(sum(abs(x).^2)*sum(abs(y).^2))``. The example correlates one Wigner
element with itself (k=p, m=q), so lag 0 is 1 and ``cf_mc(1)`` is ``1/(2L+1)``,
which is where the analytical curve from ``corrfun`` starts. Dividing by
``N-|lag|`` instead, which is xcorr's ``'unbiased'`` option, would put lag 0 at
``mean(abs(x).^2)/(2L+1)``, about 1/81 where MATLAB has 1/9, and the Monte-Carlo
curve about nine times below the analytical one. MATLAB keeps all ``2*nlags+1``
lags, in ifftshift order.

The example as written is a 1e6-step Monte-Carlo run with a ``parfor`` over
every step, and no test tier runs it. Here it is run through its public
function, with three changes to its surroundings and none to its text:

- ``npoints`` is cut to ``NPOINTS``: ``int`` is bound, in the example module's
  globals only, to a function that shrinks the literal ``1e6`` and passes
  everything else to the builtin;
- ``parfor`` is bound to its serial path;
- ``sys.setprofile`` copies the function's locals as it returns, which is the
  set of variables ``spinach_capture`` would record.

Every assertion is an identity or a MATLAB measurement, so none of them needs
the short trajectory to be ergodic:

- the yardstick below reproduces ``xcorr(...,'normalized')`` followed by
  ``ifftshift``, as measured in MATLAB R2026a on a fixed complex signal;
- ``cf_mc`` is that yardstick applied to the example's own ``W(k,m,:)`` and
  ``W(p,q,:)``, times ``1/(2L+1)``: all ``2*nlags+1`` lags, in ifftshift order;
- ``lags`` is MATLAB's ``ifftshift(-nlags:nlags)``;
- ``cf_mc[0]`` is ``1/(2L+1)``, and so equals ``cf_an[0]``;
- the plot shows the first ``nlags`` entries of each, as the .m does.

Coverage: SCOPE31-PARTIAL -- the Monte-Carlo normalisation, the lag window and
the plotted slice. The trajectory and the analytical curve are covered only by
the corpus run; the ``parfor`` body is covered by ``test_dcm_to_wigner.py``.
"""

from __future__ import annotations

import functools
import sys

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.fft import ifftshift

from spintropy import parfor
from spintropy.examples.fundamentals import correlation_function_4 as module

# Monte-Carlo steps for the test run, in place of the example's 1e6. It only
# has to exceed nlags, so that every lag MATLAB keeps is a real lag.
NPOINTS = 2000

# Seed for the example's global-RNG angle track, restored afterwards.
SEED = 20260927

# xcorr(x,x,3,'normalized') and its lags after ifftshift, as MATLAB R2026a prints them with %.17g.
# MATLAB's lag 0 is 1 to rounding, not bit-exact
MATLAB_X = np.array([0.3 + 0.7j, -1.2 + 0.4j, 0.5 - 0.9j, 1.1 + 0.2j, -0.6 - 0.8j, 0.9 + 1.3j])
MATLAB_LAGS = np.array([0, 1, 2, 3, -3, -2, -1])
MATLAB_XCORR = np.array(
    [
        1.0000000000000002 + 0.0j,
        -0.38423028785982477 + 0.26408010012515637j,
        -0.0062578222778472865 - 0.12390488110137669j,
        0.018773466833541971 + 0.24405506883604505j,
        0.018773466833541971 - 0.24405506883604505j,
        -0.0062578222778472865 + 0.12390488110137669j,
        -0.38423028785982477 - 0.26408010012515637j,
    ]
)


def _xcorr_normalized(x, y, maxlag):
    """``xcorr(x,y,maxlag,'normalized')`` by direct summation, lags -maxlag..maxlag.

    R_xy(m) = sum_n x(n+m)*conj(y(n)), divided by sqrt(sum|x|^2*sum|y|^2). Written
    out here as a sum rather than through a correlate call, so that a slip in
    the example's library call cannot be reproduced by the yardstick.
    """
    n = len(x)
    raw = [
        np.sum(x[max(lag, 0) : n + min(lag, 0)] * np.conj(y[max(-lag, 0) : n - max(lag, 0)]))
        for lag in range(-maxlag, maxlag + 1)
    ]
    return np.array(raw) / np.sqrt(np.sum(np.abs(x) ** 2) * np.sum(np.abs(y) ** 2))


@pytest.fixture(scope='module')
def run():
    """Run the example at NPOINTS steps; return its final locals and its plotted lines."""
    shrunk = []

    def short_int(value):
        if value == 1e6:
            shrunk.append(value)
            return NPOINTS
        return int(value)

    captured = {}

    def keep_locals(frame, event, arg):
        if event == 'return' and frame.f_code is module.correlation_function_4.__code__:
            captured.update(frame.f_locals)

    figures_before = set(plt.get_fignums())
    rng_state = np.random.get_state()
    previous_profile = sys.getprofile()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, 'int', short_int, raising=False)
        mp.setattr(module, 'parfor', functools.partial(parfor, serial=True))
        np.random.seed(SEED)
        sys.setprofile(keep_locals)
        try:
            module.correlation_function_4()
        finally:
            sys.setprofile(previous_profile)
            np.random.set_state(rng_state)

    new_figures = set(plt.get_fignums()) - figures_before
    assert len(new_figures) == 1
    figure = plt.figure(new_figures.pop())
    lines = [(np.asarray(line.get_xdata()), np.asarray(line.get_ydata())) for line in figure.axes[0].lines]
    plt.close(figure)

    assert shrunk == [1e6]
    assert captured['npoints'] == NPOINTS
    return captured, lines


def test_the_yardstick_is_matlab_s_xcorr_normalized():
    """Guard on the yardstick: it reproduces MATLAB's numbers, lag order and conjugation included."""
    assert np.array_equal(ifftshift(np.arange(-3, 4)), MATLAB_LAGS)
    np.testing.assert_allclose(ifftshift(_xcorr_normalized(MATLAB_X, MATLAB_X, 3)), MATLAB_XCORR, rtol=0, atol=1e-14)


def test_cf_mc_keeps_all_2_nlags_plus_1_lags(run):
    """xcorr(...,nlags,...) returns lags -nlags..nlags, and the .m keeps every one."""
    captured, _ = run
    assert captured['cf_mc'].shape == (2 * captured['nlags'] + 1,)
    assert captured['lags'].shape == (2 * captured['nlags'] + 1,)


def test_lags_are_matlab_s_ifftshift_order(run):
    """lags=ifftshift(lags): 0..nlags first, then -nlags..-1."""
    captured, _ = run
    nlags = captured['nlags']
    assert np.array_equal(captured['lags'], np.r_[0 : nlags + 1, -nlags:0])


def test_lag_zero_is_one_over_2L_plus_1(run):
    """'normalized' makes an autocorrelation exactly 1 at lag 0, before the 1/(2L+1) factor."""
    captured, _ = run
    L = captured['L']
    assert (captured['k'], captured['m']) == (captured['p'], captured['q'])
    assert captured['cf_mc'][0].real == pytest.approx(1 / (2 * L + 1), rel=1e-12)
    assert abs(captured['cf_mc'][0].imag) < 1e-15


def test_cf_mc_is_xcorr_normalized_of_the_example_s_own_signals(run):
    """Every one of the 2*nlags+1 entries, against the MATLAB-checked yardstick."""
    captured, _ = run
    W, L, nlags = captured['W'], captured['L'], captured['nlags']
    x = W[captured['k'], captured['m'], :]
    y = W[captured['p'], captured['q'], :]
    expected = (1 / (2 * L + 1)) * ifftshift(_xcorr_normalized(x, y, nlags))
    assert captured['cf_mc'].shape == expected.shape
    np.testing.assert_allclose(captured['cf_mc'], expected, rtol=0, atol=1e-13)


def test_the_monte_carlo_curve_starts_where_the_analytical_curve_starts(run):
    """The point of the example: at lag 0 the red points sit on the blue line."""
    captured, _ = run
    assert captured['cf_mc'][0].real == pytest.approx(captured['cf_an'][0], rel=1e-12)


def test_the_plot_shows_the_first_nlags_entries(run):
    """plot(lags(1:nlags),real(cf_mc(1:nlags)),'ro') and plot(lags(1:nlags),cf_an,'b-')."""
    captured, lines = run
    nlags = captured['nlags']
    assert len(lines) == 2
    (mc_x, mc_y), (an_x, an_y) = lines
    assert np.array_equal(mc_x, captured['lags'][:nlags])
    assert np.array_equal(mc_y, np.real(captured['cf_mc'][:nlags]))
    assert np.array_equal(an_x, captured['lags'][:nlags])
    assert np.array_equal(an_y, captured['cf_an'])
