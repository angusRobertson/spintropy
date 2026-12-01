"""Arity tests for kernel/pulses/polar2cartesian.py, plus a MATLAB golden.

`polar2cartesian.m` declares eight outputs and gates two of its three
computation blocks on `nargout` as well as `nargin`. The function returns
eight values on every path, with `None` in the slots the input level could
not fill. `nargin` is carried by the default arguments and `nargout` by the
`None`s, so no `compute_*` flag is needed.

Coverage: the arity and the identity of the `None` slots at all three input
levels, the loud failure a stale short unpack gets, the coordinate transform
itself, the round trip through `cartesian2polar` on the filled slots at each
level, and a MATLAB golden for all eight outputs.

The golden is the output of `kernel/pulses/polar2cartesian.m` under MATLAB
R2025b for the inputs below.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from spintropy.kernel.pulses.cartesian2polar import cartesian2polar
from spintropy.kernel.pulses.polar2cartesian import polar2cartesian

# The polar waveform every test in this file starts from, chosen away from the
# r == 0 singularity of the first-derivative block and away from the phase wrap
R = np.array([1.2, 2.3, 3.4])
P = np.array([0.2, -0.7, 1.1])

# An arbitrary gradient and Hessian in polar coordinates, with Dpr = Drp.T
DR = np.array([0.5, -1.5, 2.25])
DP = np.array([-0.75, 0.25, 1.75])
DRR = np.array([[1.0, 2.0, 3.0], [2.0, 5.0, -1.0], [3.0, -1.0, 4.0]])
DRP = np.array([[0.5, -0.5, 1.0], [2.0, 1.0, -3.0], [0.25, 0.75, -1.25]])
DPR = DRP.T
DPP = np.array([[2.0, -1.0, 0.5], [-1.0, 3.0, 1.5], [0.5, 1.5, -2.0]])

# MATLAB R2025b, printed at %.17g
GOLDEN = {
    'x': np.array([1.1760798934094898, 1.7591370307543235, 1.5422268128469627]),
    'y': np.array([0.23840319695407344, -1.4817006806466892, 3.0301050242088805]),
    'Dx': np.array([0.61420162066753403, -1.0772396192704619, 0.5618816025876926]),
    'Dy': np.array([-0.51320694575324555, 1.0494615512135461, 2.2386851520484536]),
    'Dxx': np.array(
        [
            [0.66671518150114473, 2.1578999660401186, 1.2160411001988363],
            [2.1578999660401186, 3.2714990583146664, -0.98856673739151169],
            [1.2160411001988363, -0.9885667373915118, 1.6308259730294377],
        ]
    ),
    'Dxy': np.array(
        [
            [0.70664562733672054, -0.12589747557628111, 0.52075059260952683],
            [-0.60920263650213813, -2.439672254328789, -0.16440338031494994],
            [2.4944255747210664, -1.2979202609243181, 1.7248651573573233],
        ]
    ),
    'Dyx': np.array(
        [
            [0.70664562733672054, -0.60920263650213824, 2.4944255747210664],
            [-0.12589747557628111, -2.439672254328789, -1.2979202609243181],
            [0.52075059260952683, -0.16440338031494994, 1.7248651573573233],
        ]
    ),
    'Dyy': np.array(
        [
            [2.1388403740544106, -0.13236098569194105, 1.3201413546083853],
            [-0.13236098569194105, 1.643434779114445, -0.31286750298728228],
            [1.3201413546083851, -0.31286750298728228, 2.8579283522300791],
        ]
    ),
}

SLOTS = ('x', 'y', 'Dx', 'Dy', 'Dxx', 'Dxy', 'Dyx', 'Dyy')


class TestTheArityIsEightWhateverTheInputLevelWas:
    """Fixed arity: one return shape on every path, `None` for what was not computed."""

    def test_two_arguments_still_return_eight_values(self):
        out = polar2cartesian(R, P)
        assert len(out) == 8

    def test_two_arguments_fill_the_coordinates_and_leave_the_other_six_none(self):
        x, y, *rest = polar2cartesian(R, P)
        assert isinstance(x, np.ndarray)
        assert isinstance(y, np.ndarray)
        assert rest == [None] * 6

    def test_four_arguments_still_return_eight_values(self):
        out = polar2cartesian(R, P, DR, DP)
        assert len(out) == 8

    def test_four_arguments_fill_the_first_derivatives_and_leave_the_second_four_none(self):
        out = polar2cartesian(R, P, DR, DP)
        assert all(isinstance(v, np.ndarray) for v in out[:4])
        assert list(out[4:]) == [None] * 4

    def test_eight_arguments_still_return_eight_values(self):
        out = polar2cartesian(R, P, DR, DP, DRR, DRP, DPR, DPP)
        assert len(out) == 8

    def test_eight_arguments_leave_no_slot_none(self):
        out = polar2cartesian(R, P, DR, DP, DRR, DRP, DPR, DPP)
        assert all(isinstance(v, np.ndarray) for v in out)

    def test_the_second_derivative_slots_are_square_and_match_the_waveform_length(self):
        out = polar2cartesian(R, P, DR, DP, DRR, DRP, DPR, DPP)
        for block in out[4:]:
            assert block.shape == (R.size, R.size)

    def test_a_partial_derivative_group_is_ignored_rather_than_rejected(self):
        """DIV: e50c19b29aea0c5390fe1c -- pinned, not endorsed.

        The `.m`'s `nargin` ladder raises `incorrect number of arguments` for
        `nargin==3`. `polar2cartesian` asks for the whole pair instead, so a lone `Dr`
        degrades to the two-argument path. No caller in the tree does this;
        the behaviour is pinned here so a future repair is a visible change.
        """
        out = polar2cartesian(R, P, DR)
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
        untyped: Callable[..., Any] = polar2cartesian
        with pytest.raises(ValueError, match='too many values to unpack'):
            _x, _y = untyped(R, P)

    def test_the_return_is_a_tuple_and_never_a_stackable_array(self):
        """A short unpack can only bind rows silently if the return is an array.

        Every path returns a tuple, so no call site can bind rows silently.
        """
        out = polar2cartesian(R, P)
        assert isinstance(out, tuple)
        assert not isinstance(out, np.ndarray)


class TestTheCoordinateTransform:
    """The coordinate transform, `x = r cos(p)` and `y = r sin(p)`."""

    def test_x_is_amplitude_times_cosine_phase(self):
        x, _, _, _, _, _, _, _ = polar2cartesian(R, P)
        assert np.allclose(x, R * np.cos(P), rtol=0.0, atol=1e-14)

    def test_y_is_amplitude_times_sine_phase(self):
        _, y, _, _, _, _, _, _ = polar2cartesian(R, P)
        assert np.allclose(y, R * np.sin(P), rtol=0.0, atol=1e-14)

    def test_the_phase_is_wrapped_first_so_a_full_turn_changes_nothing(self):
        """The phase is wrapped into [-pi, pi] before the transform, as `p=wrapToPi(p)` does in the `.m`."""
        base = polar2cartesian(R, P)
        turned = polar2cartesian(R, P + 2 * np.pi)
        assert np.allclose(turned[0], base[0], rtol=0.0, atol=1e-14)
        assert np.allclose(turned[1], base[1], rtol=0.0, atol=1e-14)

    def test_the_unconditional_wrap_perturbs_an_in_range_phase(self):
        """DIV: 6f3ab117af7ad564f9605f -- pinned, not repaired.

        `polar2cartesian` wraps every phase, in range or not, and
        `(0.2 + pi) - pi` is not `0.2`, so an in-range phase can move by up to
        about one ulp of pi.

        Asserted as a *difference*, not as agreement: changing the wrap is a
        parity decision, and when it is taken this test is what says so.
        """
        x, y, _, _, _, _, _, _ = polar2cartesian(R, P)
        assert not np.array_equal(x, R * np.cos(P))
        assert np.max(np.abs(x - R * np.cos(P))) < 1e-14
        assert np.max(np.abs(y - R * np.sin(P))) < 1e-14


class TestTheRoundTripHoldsOnTheFilledSlots:
    """polar -> cartesian -> polar, at each of the three input levels."""

    def test_the_coordinates_come_back_from_the_two_argument_call(self):
        x, y, *_ = polar2cartesian(R, P)
        r_back, p_back, *rest = cartesian2polar(x, y)
        assert np.allclose(r_back, R, rtol=0.0, atol=1e-14)
        assert np.allclose(p_back, P, rtol=0.0, atol=1e-14)
        assert rest == [None] * 6

    def test_the_first_derivatives_come_back_from_the_four_argument_call(self):
        x, y, Dx, Dy, *_ = polar2cartesian(R, P, DR, DP)
        r_back, p_back, Dr_back, Dp_back, *rest = cartesian2polar(x, y, Dx, Dy)
        assert np.allclose(r_back, R, rtol=0.0, atol=1e-14)
        assert np.allclose(p_back, P, rtol=0.0, atol=1e-14)
        assert np.allclose(Dr_back, DR, rtol=0.0, atol=1e-13)
        assert np.allclose(Dp_back, DP, rtol=0.0, atol=1e-13)
        assert rest == [None] * 4

    def test_the_second_derivatives_come_back_for_a_consistent_gradient_and_hessian(self):
        """`f = sum(r^2)`, whose Cartesian Hessian is exactly `2I`.

        This is the construction
        `src/spintropy/tests/kernel/test_pulses_propagation_suite.py` uses, and
        it is the case in which the eight-argument round trip closes. It does
        not close for an arbitrary quartet -- and MATLAB's does not either.
        """
        n = R.size
        Dr = 2 * R
        Dp = np.zeros(n)
        Drr = 2 * np.eye(n)
        Z = np.zeros((n, n))

        out = polar2cartesian(R, P, Dr, Dp, Drr, Z, Z, Z)
        back = cartesian2polar(*out)

        for got, want in zip(back, (R, P, Dr, Dp, Drr, Z, Z, Z), strict=True):
            assert np.allclose(got, want, rtol=0.0, atol=1e-13)


class TestItStillAgreesWithMatlab:
    """All eight outputs agree with the MATLAB golden, and the gates leave the coordinates alone."""

    @pytest.fixture(scope='class')
    def out(self):
        return polar2cartesian(R, P, DR, DP, DRR, DRP, DPR, DPP)

    @pytest.mark.parametrize('slot', SLOTS)
    def test_every_output_matches_the_r2025b_golden(self, out, slot):
        got = out[SLOTS.index(slot)]
        assert np.allclose(got, GOLDEN[slot], rtol=0.0, atol=1e-13)

    def test_dxy_and_dyx_are_not_each_others_transpose_by_accident(self):
        """Both are `n x n`, so a swap is invisible to every shape check."""
        assert not np.allclose(GOLDEN['Dxy'], GOLDEN['Dyx'])

    def test_the_two_argument_path_agrees_with_the_eight_argument_one(self, out):
        """The gates change what is computed, never what the coordinates are."""
        x, y, *_ = polar2cartesian(R, P)
        assert np.array_equal(x, out[0])
        assert np.array_equal(y, out[1])


class TestGrumble:
    """The two-argument rung of `_grumble`."""

    def test_a_negative_amplitude_is_refused(self):
        with pytest.raises(ValueError, match='non-negative'):
            polar2cartesian(np.array([1.0, -1.0]), np.array([0.0, 0.0]))

    def test_mismatched_amplitude_and_phase_lengths_are_refused(self):
        with pytest.raises(ValueError, match='same dimension'):
            polar2cartesian(np.array([1.0, 2.0]), np.array([0.0]))

    def test_a_complex_phase_gets_the_wrong_exception_from_the_wrap(self):
        """DIV: 6f3ab117af7ad564f9605f -- pinned, not repaired.

        The `.m` validates before it wraps; `polar2cartesian` wraps first,
        so `%` raises `TypeError` before `_grumble` can raise its
        `phase parameter must be a vector of real numbers.` Loud either way,
        but it names the wrong thing.
        """
        with pytest.raises(TypeError, match='remainder'):
            polar2cartesian(np.array([1.0]), np.array([1.0 + 1.0j]))


class TestTheAmplitudeGuardTightensOnlyOnTheDerivativePath:
    """The amplitude guard of the two derivative rungs of the `.m`'s grumble ladder.

    Both derivative rungs read

    ```
    if (~isnumeric(r))||(~isreal(r))||(~all(r>=0))||((nouts>2)&&(~all(r>0)))
        error('amplitude parameter must be a vector of positive real numbers when derivatives are requested.');
    ```

    while the two-argument rung permits `r >= 0`. The reason is the
    first-derivative transform, `Dx=+Dr.*cos(p)-Dp.*sin(p)./r`, which divides
    by `r`.

    `DIV: 84fd6e0a5b3c1927ae4d70` -- `polar2cartesian` has fixed arity 8 and
    therefore no `nargout`, so `nouts>2` cannot be read off the call. The gate
    is the presence of the `Dr`/`Dp` pair, which is exactly when the function
    performs the division.
    """

    ZERO_R = np.array([0.0, 2.3, 3.4])

    def test_a_zero_amplitude_is_refused_on_the_four_argument_path(self):
        with pytest.raises(ValueError, match='positive real numbers when derivatives are requested'):
            polar2cartesian(self.ZERO_R, P, DR, DP)

    def test_a_zero_amplitude_is_refused_on_the_eight_argument_path(self):
        with pytest.raises(ValueError, match='positive real numbers when derivatives are requested'):
            polar2cartesian(self.ZERO_R, P, DR, DP, DRR, DRP, DPR, DPP)

    def test_a_negative_amplitude_on_the_derivative_path_gets_the_new_message(self):
        """One `if` with `||` in the `.m`, so the derivative-path message covers both."""
        with pytest.raises(ValueError, match='positive real numbers when derivatives are requested'):
            polar2cartesian(np.array([-1.2, 2.3, 3.4]), P, DR, DP)

    def test_a_zero_amplitude_is_still_accepted_on_the_two_argument_path(self):
        """The gate, checked from the side that an unconditional tightening breaks.

        This is the mutation check for the gated branch: replacing the gated test
        with a bare `np.all(r > 0)` leaves every assertion above green and fails
        only here. It is not hypothetical -- `chirp_pulse.py`'s smoothed
        envelope starts at exactly `0.0` and is handed to this two-argument
        form, the form most of the call sites in the tree use.
        """
        x, y, *rest = polar2cartesian(self.ZERO_R, P)
        assert x[0] == 0.0
        assert y[0] == 0.0
        assert rest == [None] * 6

    def test_the_guard_leaves_a_strictly_positive_derivative_call_untouched(self):
        """The guard only accepts or rejects: on a strictly positive amplitude `Dx` and `Dy` are the golden's."""
        out = polar2cartesian(R, P, DR, DP)
        assert np.allclose(out[2], GOLDEN['Dx'], rtol=0.0, atol=1e-13)
        assert np.allclose(out[3], GOLDEN['Dy'], rtol=0.0, atol=1e-13)
