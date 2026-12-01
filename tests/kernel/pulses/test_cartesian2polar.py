"""Arity tests for kernel/pulses/cartesian2polar.py, plus a MATLAB golden.

`cartesian2polar.m` declares eight outputs and gates two of its three
computation blocks on `nargout` as well as `nargin`. The function returns
eight values on every path, with `None` in the slots the input level could
not fill. `nargin` is carried by the default arguments and `nargout` by the
`None`s, so no `compute_*` flag is needed.

Coverage: the arity and the identity of the `None` slots at all three input
levels, the loud failure a stale short unpack gets, the coordinate transform
itself, the round trip through `polar2cartesian` on the filled slots at each
level, and a MATLAB golden for all eight outputs.

The golden is the output of `kernel/pulses/cartesian2polar.m` under MATLAB
R2025b for the inputs below.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from spintropy.kernel.pulses.cartesian2polar import cartesian2polar
from spintropy.kernel.pulses.polar2cartesian import polar2cartesian

# The Cartesian waveform every test in this file starts from, chosen away from
# the origin so that the polar phase is unambiguous
X = np.array([1.25, -0.75, 2.5])
Y = np.array([0.5, 1.75, -1.25])

# An arbitrary gradient and Hessian in Cartesian coordinates, with Dyx = Dxy.T
DX = np.array([0.3, -1.1, 0.9])
DY = np.array([-0.4, 0.6, 1.3])
DXX = np.array([[1.0, 2.0, 3.0], [2.0, 5.0, -1.0], [3.0, -1.0, 4.0]])
DXY = np.array([[0.5, -0.5, 1.0], [2.0, 1.0, -3.0], [0.25, 0.75, -1.25]])
DYX = DXY.T
DYY = np.array([[2.0, -1.0, 0.5], [-1.0, 3.0, 1.5], [0.5, 1.5, -2.0]])

# MATLAB R2025b, printed at %.17g
GOLDEN = {
    'r': np.array([1.3462912017836259, 1.9039432764659772, 2.7950849718747373]),
    'p': np.array([0.3805063771123649, 1.9756881130799802, -0.46364760900080609]),
    'Dr': np.array([0.12998673672393629, 0.98479824644791925, 0.22360679774997894]),
    'Dp': np.array([-0.65000000000000002, 1.4750000000000003, 4.375]),
    'Drr': np.array(
        [
            [1.4827586206896548, -1.7921499454210776, 2.0761369963434992],
            [-1.7921499454210776, 2.5862068965517238, -0.17616606585441114],
            [2.0761369963434988, -0.17616606585441108, 3.7999999999999998],
        ]
    ),
    'Drp': np.array(
        [
            [0.4688807288970559, -3.9228140189902208, 6.3832772498361576],
            [-1.5100239778868096, 0.84036117030222612, 7.7552861907773645],
            [-1.1180339887498949, -0.78262379212492594, 6.1771377878431695],
        ]
    ),
    'Dpr': np.array(
        [
            [0.4688807288970559, -1.5100239778868096, -1.1180339887498949],
            [-3.9228140189902208, 0.84036117030222601, -0.78262379212492594],
            [6.3832772498361576, 7.7552861907773645, 6.1771377878431695],
        ]
    ),
    'Dpp': np.array(
        [
            [2.5750000000000002, -1.875, -1.171875],
            [-1.875, 17.75, 11.796875],
            [-1.171875, 11.796875, -14.6875],
        ]
    ),
}

SLOTS = ('r', 'p', 'Dr', 'Dp', 'Drr', 'Drp', 'Dpr', 'Dpp')


class TestTheArityIsEightWhateverTheInputLevelWas:
    """Fixed arity: one return shape on every path, `None` for what was not computed."""

    def test_two_arguments_still_return_eight_values(self):
        out = cartesian2polar(X, Y)
        assert len(out) == 8

    def test_two_arguments_fill_the_coordinates_and_leave_the_other_six_none(self):
        r, p, *rest = cartesian2polar(X, Y)
        assert isinstance(r, np.ndarray)
        assert isinstance(p, np.ndarray)
        assert rest == [None] * 6

    def test_four_arguments_still_return_eight_values(self):
        out = cartesian2polar(X, Y, DX, DY)
        assert len(out) == 8

    def test_four_arguments_fill_the_first_derivatives_and_leave_the_second_four_none(self):
        out = cartesian2polar(X, Y, DX, DY)
        assert all(isinstance(v, np.ndarray) for v in out[:4])
        assert list(out[4:]) == [None] * 4

    def test_eight_arguments_still_return_eight_values(self):
        out = cartesian2polar(X, Y, DX, DY, DXX, DXY, DYX, DYY)
        assert len(out) == 8

    def test_eight_arguments_leave_no_slot_none(self):
        out = cartesian2polar(X, Y, DX, DY, DXX, DXY, DYX, DYY)
        assert all(isinstance(v, np.ndarray) for v in out)

    def test_the_second_derivative_slots_are_square_and_match_the_waveform_length(self):
        out = cartesian2polar(X, Y, DX, DY, DXX, DXY, DYX, DYY)
        for block in out[4:]:
            assert block.shape == (X.size, X.size)

    def test_a_partial_derivative_group_is_ignored_rather_than_rejected(self):
        """DIV: b1c9922715eebe7e2334da -- pinned, not endorsed.

        The `.m`'s `nargin` ladder raises `incorrect number of arguments` for
        `nargin==3`. `cartesian2polar` asks for the whole pair instead, so a lone `Dx`
        degrades to the two-argument path. No caller in the tree does this;
        the behaviour is pinned here so a future repair is a visible change.
        """
        out = cartesian2polar(X, Y, DX)
        assert list(out[2:]) == [None] * 6


class TestAStaleShortUnpackFailsLoudly:
    """The hazard the fixed arity exists to close, checked on the safe side of it."""

    def test_two_names_against_the_eight_tuple_raise_valueerror(self):
        """The stale two-name call site fails at the call, and loudly.

        Routed through an untyped alias on purpose. Written directly it is
        a *static* error as well -- mypy says `Too many values to unpack
        (2 expected, 8 provided)` -- which is the fixed arity earning its
        keep, and is checked by the gate at the type-checked call sites
        rather than by a test that would have to fail to make the point.
        """
        untyped: Callable[..., Any] = cartesian2polar
        with pytest.raises(ValueError, match='too many values to unpack'):
            _r, _p = untyped(X, Y)

    def test_the_return_is_a_tuple_and_never_a_stackable_array(self):
        """A short unpack can only bind rows silently if the return is an array.

        Every path returns a tuple, so no call site can bind rows silently.
        """
        out = cartesian2polar(X, Y)
        assert isinstance(out, tuple)
        assert not isinstance(out, np.ndarray)


class TestTheCoordinateTransform:
    """The coordinate transform, `r = hypot(x, y)` and `p = atan2(y, x)`."""

    def test_the_amplitude_is_the_hypotenuse(self):
        r, _, _, _, _, _, _, _ = cartesian2polar(X, Y)
        assert np.allclose(r, np.sqrt(X**2 + Y**2), rtol=0.0, atol=1e-15)

    def test_the_phase_is_the_four_quadrant_arctangent(self):
        """`atan2(y, x)`, not `atan(y/x)` -- the second point has x < 0."""
        _, p, _, _, _, _, _, _ = cartesian2polar(X, Y)
        assert np.allclose(p, np.arctan2(Y, X), rtol=0.0, atol=1e-15)
        assert p[1] > np.pi / 2

    def test_the_amplitude_is_never_negative(self):
        r, _, _, _, _, _, _, _ = cartesian2polar(X, Y)
        assert np.all(r >= 0)


class TestTheRoundTripHoldsOnTheFilledSlots:
    """cartesian -> polar -> cartesian, at each of the three input levels."""

    def test_the_coordinates_come_back_from_the_two_argument_call(self):
        r, p, *_ = cartesian2polar(X, Y)
        x_back, y_back, *rest = polar2cartesian(r, p)
        assert np.allclose(x_back, X, rtol=0.0, atol=1e-14)
        assert np.allclose(y_back, Y, rtol=0.0, atol=1e-14)
        assert rest == [None] * 6

    def test_the_first_derivatives_come_back_from_the_four_argument_call(self):
        r, p, Dr, Dp, *_ = cartesian2polar(X, Y, DX, DY)
        x_back, y_back, Dx_back, Dy_back, *rest = polar2cartesian(r, p, Dr, Dp)
        assert np.allclose(x_back, X, rtol=0.0, atol=1e-14)
        assert np.allclose(y_back, Y, rtol=0.0, atol=1e-14)
        assert np.allclose(Dx_back, DX, rtol=0.0, atol=1e-13)
        assert np.allclose(Dy_back, DY, rtol=0.0, atol=1e-13)
        assert rest == [None] * 4

    def test_the_second_derivatives_come_back_for_a_consistent_gradient_and_hessian(self):
        """`f = sum(r^2)`, whose Cartesian Hessian is exactly `2I`.

        This is the construction
        `src/spintropy/tests/kernel/test_pulses_propagation_suite.py` uses, and
        it is the case in which the eight-argument round trip closes. It does
        not close for an arbitrary quartet -- and MATLAB's does not either.
        """
        n = X.size
        Dx = 2 * X
        Dy = 2 * Y
        Dxx = 2 * np.eye(n)
        Dyy = 2 * np.eye(n)
        Z = np.zeros((n, n))

        r, p, Dr, Dp, Drr, Drp, Dpr, Dpp = cartesian2polar(X, Y, Dx, Dy, Dxx, Z, Z, Dyy)
        back = polar2cartesian(r, p, Dr, Dp, Drr, Drp, Dpr, Dpp)

        for got, want in zip(back, (X, Y, Dx, Dy, Dxx, Z, Z, Dyy), strict=True):
            assert np.allclose(got, want, rtol=0.0, atol=1e-12)


class TestItStillAgreesWithMatlab:
    """All eight outputs agree with the MATLAB golden, and the gates leave the coordinates alone."""

    @pytest.fixture(scope='class')
    def out(self):
        return cartesian2polar(X, Y, DX, DY, DXX, DXY, DYX, DYY)

    @pytest.mark.parametrize('slot', SLOTS)
    def test_every_output_matches_the_r2025b_golden(self, out, slot):
        got = out[SLOTS.index(slot)]
        assert np.allclose(got, GOLDEN[slot], rtol=0.0, atol=1e-13)

    def test_drp_and_dpr_are_not_each_others_transpose_by_accident(self):
        """Both are `n x n`, so a swap is invisible to every shape check."""
        assert not np.allclose(GOLDEN['Drp'], GOLDEN['Dpr'])

    def test_the_two_argument_path_agrees_with_the_eight_argument_one(self, out):
        """The gates change what is computed, never what the coordinates are."""
        r, p, *_ = cartesian2polar(X, Y)
        assert np.array_equal(r, out[0])
        assert np.array_equal(p, out[1])


class TestGrumble:
    """The two-argument rung of `_grumble`."""

    def test_mismatched_x_and_y_lengths_are_refused(self):
        with pytest.raises(ValueError, match='same dimension'):
            cartesian2polar(np.array([1.0, 2.0]), np.array([0.0]))

    def test_a_complex_x_is_refused(self):
        with pytest.raises(ValueError, match='x parameter'):
            cartesian2polar(np.array([1.0 + 1.0j]), np.array([1.0]))

    def test_a_complex_y_is_refused(self):
        with pytest.raises(ValueError, match='y parameter'):
            cartesian2polar(np.array([1.0]), np.array([1.0 + 1.0j]))
