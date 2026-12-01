"""Tests for kernel/line_shapes/dhofun.py.

Target: src/spintropy/kernel/line_shapes/dhofun.py

`dhofun.m` evaluates the response in reduced frequency units, checks that
the two scalars are finite, and gives the output the class of the argument
array.

Every assertion below is anchored on an analytic property of the response
function rather than on a value transcribed from the code under test, so none of them
would survive a sign, a factor or a power being wrong:

    peak position      exactly at nat_freq, of height 2/(pi*fwhm)
    width              the half-maximum crossings sit exactly fwhm apart,
                       at any damping, which is what makes `fwhm` the name
                       of the third argument
    normalisation      unit integral over the positive half-line
    small-argument     y -> 2*fwhm*x^2/(pi*nat_freq^4), quadratically
    weak damping       tends to a unit-area Lorentzian of the same width

`test_reduced_units_survive_single_precision` is the reason for the reduced
units, and fails against the unreduced formula.

One grid has been compared against MATLAB: dhofun.m on linspace(0,3,7) with
nat_freq=1 and fwhm=0.3, R2025b, is the 1x7 row in
`test_the_answer_on_one_grid_is_the_one_matlab_returned`.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.integrate import quad

from spintropy.kernel.line_shapes.dhofun import dhofun


def _unscaled(x, nat_freq, fwhm):
    """The same response written in unreduced frequency units, as a negative control."""

    x = np.asarray(x)
    y = np.zeros(x.shape, dtype=x.dtype)
    pos_args = x > 0
    arg = x[pos_args]
    nat_freq = x.dtype.type(nat_freq)
    fwhm = x.dtype.type(fwhm)
    y[pos_args] = (2 * fwhm / np.pi) * (arg**2) / ((arg**2 - nat_freq**2) ** 2 + (fwhm * arg) ** 2)
    return y


def test_zero_at_non_positive_arguments():
    """`x>0` gates the whole function; everything else stays at zero."""

    x = np.array([-10.0, -1.0, -1e-30, 0.0])
    assert np.array_equal(dhofun(x, 1.0, 0.3), np.zeros(4))

    # The gate is strict rather than a threshold: an ordinary small positive
    # argument still returns a positive value, six orders below the peak width
    assert dhofun(np.array([1e-30]), 1.0, 0.3)[0] > 0.0

    # Far enough down, the quadratic numerator underflows the double range and
    # the result is zero for that reason rather than for the gate's
    assert dhofun(np.array([np.finfo(float).tiny]), 1.0, 0.3)[0] == 0.0


def test_shape_is_preserved():
    """Same size as x, for a 2-D array and for a bare scalar."""

    x = np.linspace(-1.0, 4.0, 12).reshape(3, 4)
    assert dhofun(x, 2.0, 0.5).shape == (3, 4)
    assert dhofun(np.array(2.0), 2.0, 0.5).shape == ()


@pytest.mark.parametrize('fwhm', [0.01, 0.3, 1.0, 3.0])
def test_maximum_sits_at_nat_freq(fwhm):
    """The maximum is exactly at nat_freq and is exactly 2/(pi*fwhm).

    At `rel_freq == 1` the denominator collapses to `rel_fwhm**2` and the
    prefactor `2*rel_fwhm/(pi*nat_freq)` divided by it leaves `2/(pi*fwhm)`,
    with nat_freq cancelling out entirely.
    """

    nat_freq = 2.5
    assert dhofun(np.array([nat_freq]), nat_freq, fwhm)[0] == pytest.approx(2 / (np.pi * fwhm), rel=1e-14)

    # And it really is a maximum: a dense sweep finds nothing above it
    x = np.linspace(1e-6, 20 * nat_freq, 200001)
    y = dhofun(x, nat_freq, fwhm)
    assert y.max() <= 2 / (np.pi * fwhm) * (1 + 1e-12)
    assert x[np.argmax(y)] == pytest.approx(nat_freq, rel=1e-3)


@pytest.mark.parametrize(('nat_freq', 'fwhm'), [(1.0, 0.01), (1.0, 0.3), (2.0, 4.0), (10.0, 40.0)])
def test_fwhm_is_the_full_width_at_half_maximum(nat_freq, fwhm):
    """Exactly, at any damping -- including damping far above the frequency.

    Setting the function to half its peak gives `u**2 -/+ g*u - 1 == 0` with
    `u = x/nat_freq` and `g = fwhm/nat_freq`, whose two positive roots differ
    by exactly `g`. That is `fwhm` back in the units of x.
    """

    g = fwhm / nat_freq
    lower = nat_freq * (-g + np.sqrt(g * g + 4)) / 2
    upper = nat_freq * (g + np.sqrt(g * g + 4)) / 2

    half = dhofun(np.array([nat_freq]), nat_freq, fwhm)[0] / 2
    assert dhofun(np.array([lower, upper]), nat_freq, fwhm) == pytest.approx([half, half], rel=1e-12)
    assert upper - lower == pytest.approx(fwhm, rel=1e-12)


@pytest.mark.parametrize(('nat_freq', 'fwhm'), [(1.0, 0.3), (2.5, 1.7), (10.0, 0.05)])
def test_unit_integral_over_positive_arguments(nat_freq, fwhm):
    """The documented normalisation, by quadrature rather than by algebra."""

    def f(t):
        return dhofun(np.array([t]), nat_freq, fwhm)[0]

    head = quad(f, 0.0, 10 * nat_freq, limit=800, points=[nat_freq])[0]
    tail = quad(f, 10 * nat_freq, np.inf, limit=800)[0]
    assert head + tail == pytest.approx(1.0, rel=1e-8)


def test_vanishes_quadratically_at_the_origin():
    """A Lorentzian centred at nat_freq does not do this, which is the point.

    As `x -> 0` the denominator tends to 1 and the numerator to `(x/w0)**2`,
    leaving `y/x**2 -> 2*fwhm/(pi*nat_freq**4)`.
    """

    nat_freq, fwhm = 3.0, 0.5
    limit = 2 * fwhm / (np.pi * nat_freq**4)
    for x in (1e-3, 1e-4, 1e-5):
        assert dhofun(np.array([x]), nat_freq, fwhm)[0] / x**2 == pytest.approx(limit, rel=1e-6)

    # A unit-area Lorentzian of the same width and centre is nowhere near zero there
    gam = fwhm / 2
    assert (1 / (np.pi * gam)) / (1 + (nat_freq / gam) ** 2) > 1e-3


def test_weak_damping_tends_to_a_lorentzian():
    """The docstring's limit, over a window five widths wide either side."""

    nat_freq = 1.0

    errors = []
    for fwhm in (1e-2, 1e-3, 1e-4):
        x = nat_freq + np.linspace(-5.0, 5.0, 21) * fwhm
        lorentzian = (2 * fwhm / np.pi) / (4 * (x - nat_freq) ** 2 + fwhm**2)
        errors.append(np.max(np.abs(dhofun(x, nat_freq, fwhm) - lorentzian) / lorentzian))

    assert errors[-1] < 1e-3

    # And it is a limit, not a coincidence: the error falls with the damping
    assert errors[0] > errors[1] > errors[2]


def test_output_takes_the_class_of_the_argument():
    """`zeros(size(x),'like',x)` in the `.m`."""

    assert dhofun(np.linspace(0.0, 3.0, 7, dtype=np.float32), 1.0, 0.3).dtype == np.float32
    assert dhofun(np.linspace(0.0, 3.0, 7, dtype=np.float64), 1.0, 0.3).dtype == np.float64

    # A double scalar does not widen a single array back to double
    assert dhofun(np.linspace(0.0, 3.0, 7, dtype=np.float32), np.float64(1.0), np.float64(0.3)).dtype == np.float32

    # An integer argument array is promoted rather than truncated to zeros
    y = dhofun(np.array([1, 2, 3]), 1.0, 0.3)
    assert y.dtype == np.float64
    assert y[0] == pytest.approx(2 / (np.pi * 0.3), rel=1e-14)


def test_reduced_units_survive_single_precision():
    """The reason for the reduced units, measured against the unreduced formula.

    At a phonon frequency of 1e11 the unreduced form squares `x**2 - nat_freq**2`
    into ~1e42, which is Inf in single precision, so every value it returns is
    a silent zero.
    """

    nat_freq, fwhm = 1e11, 1e9
    x32 = np.array([0.9e11, 1.0e11, 1.1e11], dtype=np.float32)

    y32 = dhofun(x32, nat_freq, fwhm)
    assert np.all(np.isfinite(y32))
    assert np.all(y32 > 0.0)

    # Agreement with the same points evaluated in double precision
    y64 = dhofun(x32.astype(np.float64), nat_freq, fwhm)
    assert y32 == pytest.approx(y64, rel=1e-5)

    # The unreduced formula returns zeros here
    with np.errstate(over='ignore', invalid='ignore'):
        assert np.all(_unscaled(x32, nat_freq, fwhm) == 0.0)

    # ...and it is only the precision that breaks it, not the algebra
    assert _unscaled(x32.astype(np.float64), nat_freq, fwhm) == pytest.approx(y64, rel=1e-12)


def test_the_answer_on_one_grid_is_the_one_matlab_returned():
    """dhofun(linspace(0,3,7),1,0.3), printed by dhofun.m to 17 significant figures."""

    # fmt: off
    expected = np.array([0.0, 0.081617919534305305, 2.1220659078919377, 0.24346648518306935,
                         0.081617919534305305, 0.042441318157838755, 0.026521730988928707])
    # fmt: on
    np.testing.assert_allclose(dhofun(np.linspace(0, 3, 7), 1.0, 0.3), expected, rtol=1e-15, atol=0)


@pytest.mark.parametrize(
    'spell',
    [lambda value: np.array(value), lambda value: np.array([value]), lambda value: np.array([[value]])],
    ids=['0d', '1', '1x1'],
)
def test_a_size_1_scalar_parameter_gives_the_scalar_answer(spell):
    """numel(1)==1 in MATLAB, and scipy.io.loadmat hands a MATLAB scalar back as a 1x1 array.

    A plain cast of such a parameter to a scalar type depends on numpy's version.
    On 2.3.2, casting a 1x1 array to a scalar type gives a scalar and warns that
    it will stop. On 2.4.2 the cast stays an array, and the call raises TypeError
    at the mask assignment (both measured). So the test turns the warning into an
    error, to see the fault on either.
    """

    x = np.linspace(0, 3, 7)
    reference = dhofun(x, 1.0, 0.3)
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        np.testing.assert_array_equal(dhofun(x, spell(1.0), 0.3), reference)
        np.testing.assert_array_equal(dhofun(x, 1.0, spell(0.3)), reference)
        np.testing.assert_array_equal(dhofun(x, spell(1.0), spell(0.3)), reference)


def test_a_size_1_scalar_parameter_leaves_the_shape_and_class_of_x():
    """The output has the size and type of x, whatever the shape of the scalars."""

    grid = np.linspace(0, 3, 12).reshape(3, 4)
    nat_freq = np.array([[1.0]])
    assert dhofun(grid, nat_freq, 0.3).shape == (3, 4)
    assert dhofun(grid[0:1, :], nat_freq, 0.3).shape == (1, 4)
    assert dhofun(np.array(1.0), nat_freq, 0.3).shape == ()
    assert dhofun(grid.astype(np.float32), nat_freq, 0.3).dtype == np.float32


def test_grumble_rejects_bad_arguments():
    """The three checks of the `.m`'s grumble."""

    x = np.linspace(0.0, 3.0, 7)

    with pytest.raises(ValueError, match='x must be an array of real numbers'):
        dhofun(x.astype(complex), 1.0, 0.3)

    for bad in (0.0, -1.0, np.inf, np.nan, np.array([1.0, 2.0])):
        with pytest.raises(ValueError, match='nat_freq must be a finite positive real scalar'):
            dhofun(x, bad, 0.3)
        with pytest.raises(ValueError, match='fwhm must be a finite positive real scalar'):
            dhofun(x, 1.0, bad)


def test_non_finite_arguments_are_not_rejected():
    """MATLAB's grumble checks x for realness only, so these reach the body.

    NaN fails `x>0` and leaves the zero underneath it; +Inf passes the gate and
    divides Inf by Inf. Both are the `.m`'s behaviour and neither is smoothed.
    """

    with np.errstate(invalid='ignore'):
        y = dhofun(np.array([np.nan, -np.inf, np.inf, 1.0]), 1.0, 0.3)
    assert y[0] == 0.0
    assert y[1] == 0.0
    assert np.isnan(y[2])
    assert y[3] == pytest.approx(2 / (np.pi * 0.3), rel=1e-14)
