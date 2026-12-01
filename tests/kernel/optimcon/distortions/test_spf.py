"""spf's output-level contract.

Target: src/spintropy/kernel/optimcon/distortions/spf.py

`n_outputs` is a REQUEST for a level of output, and it does not set the ARITY.
This file pins the half that a reader cannot see from the body: the function
returns the same number of values whatever level it was asked for, and the slot
the level did not fill is `None` rather than absent.

The claims pinned here:

- **the arity is two on every path**, including at a level above the highest
  this function offers. A caller writing `w_dist, jacobian = spf(...)` is
  correct unconditionally, which is the whole point of the rule.
- **the declined slot is `None`**, not a zero, not an empty array, and not
  missing. `None` is checkable; an absent element is an unpack error at the
  caller and a wrong figure or a broadcast further downstream.
- **the distorted waveform does not depend on the level.** Asking for more must not change
  the answer to what was already asked.
- **the default is `DistortionOutputs.WAVEFORM`**, which is deliberate: an implicit
  call asks for the waveform alone.
- **the computation gate holds.** The arity is fixed, the work is
  still skipped. A `WAVEFORM` request must not pay for a Jacobian.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.optimcon.distortions import spf as spf_module
from spintropy.kernel.optimcon.distortions.spf import spf

from spintropy.kernel.optimcon.output_levels import DistortionOutputs


def _waveform() -> np.ndarray:
    """A small multi-channel waveform, deterministic across runs."""
    rng = np.random.default_rng(103)
    return rng.standard_normal((4, 5))


POLES = np.array([0.5, -0.3])


class TestTheArityIsFixed:
    """Fixed arity: same width on every path, None in the slot that was declined."""

    def test_every_level_returns_two_values(self):
        for level in DistortionOutputs:
            result = spf(_waveform(), POLES, n_outputs=level)
            assert isinstance(result, tuple), level.name
            assert len(result) == 2, level.name

    def test_the_jacobian_slot_is_none_at_waveform(self):
        _, jacobian = spf(_waveform(), POLES, n_outputs=DistortionOutputs.WAVEFORM)
        assert jacobian is None

    def test_the_jacobian_is_built_at_jacobian(self):
        _, jacobian = spf(_waveform(), POLES, n_outputs=DistortionOutputs.JACOBIAN)
        assert jacobian is not None
        assert sps.issparse(jacobian)
        n_elem = _waveform().size
        assert jacobian.shape == (n_elem, n_elem)

    def test_the_waveform_is_the_same_at_both_levels(self):
        """Asking for the Jacobian must not perturb the answer already given."""
        low, _ = spf(_waveform(), POLES, n_outputs=DistortionOutputs.WAVEFORM)
        high, _ = spf(_waveform(), POLES, n_outputs=DistortionOutputs.JACOBIAN)
        assert np.array_equal(low, high)


class TestTheLevelParameter:
    """The level is still a parameter; the arity does not follow it."""

    def test_the_default_is_waveform(self):
        default = inspect.signature(spf).parameters['n_outputs'].default
        assert default is DistortionOutputs.WAVEFORM

    def test_an_implicit_call_declines_the_jacobian(self):
        result = spf(_waveform(), POLES)
        assert len(result) == 2
        assert result[1] is None

    def test_the_parameter_is_annotated_with_the_output_level_enum(self):
        """The development tooling gates on this; so does the reader."""
        annotation = inspect.signature(spf).parameters['n_outputs'].annotation
        assert annotation == 'DistortionOutputs'

    def test_a_bare_int_still_selects_the_same_level(self):
        """`DistortionOutputs` is an IntEnum, so the threshold comparisons work on a bare int too.

        This is not an endorsement of passing an int.
        """
        by_enum = spf(_waveform(), POLES, n_outputs=DistortionOutputs.JACOBIAN)
        by_int = spf(_waveform(), POLES, n_outputs=2)
        assert np.array_equal(by_enum[0], by_int[0])
        assert (by_enum[1] - by_int[1]).nnz == 0


class TestTheComputationGateSurvived:
    """Fixed arity fixes the shape, NOT the eagerness."""

    def test_the_jacobian_is_not_built_at_waveform(self, monkeypatch):
        """`_compute_jacobian` is the expensive half and must stay behind the gate."""

        def _explode(*args, **kwargs):
            raise AssertionError('the Jacobian was computed for a WAVEFORM request')

        monkeypatch.setattr(spf_module, '_compute_jacobian', _explode)
        w_dist, jacobian = spf(_waveform(), POLES, n_outputs=DistortionOutputs.WAVEFORM)
        assert jacobian is None
        assert w_dist.shape == _waveform().shape


class TestGrumbleRefusesNonFinitePoles:
    """The p clause refuses a non-finite pole before the |p|<1 test, as Spinach's any(~isfinite(p(:))) does."""

    def test_nan_pole_rejected(self):
        # abs(nan) >= 1 is False, so the stability test alone would pass a NaN
        # pole and build the filter with NaN coefficients; abs(inf) >= 1 is True
        with pytest.raises(ValueError, match='p elements must be finite'):
            spf(_waveform(), np.array([np.nan, -0.3]), n_outputs=DistortionOutputs.WAVEFORM)

    def test_inf_pole_rejected_under_the_new_message(self):
        # The stability test would refuse it too, but under its own message
        with pytest.raises(ValueError, match='p elements must be finite'):
            spf(_waveform(), np.array([np.inf, -0.3]), n_outputs=DistortionOutputs.WAVEFORM)

    def test_unstable_pole_still_rejected(self):
        with pytest.raises(ValueError, match=r'\|p\(k\)\|<1 for causal stability'):
            spf(_waveform(), np.array([1.5, -0.3]), n_outputs=DistortionOutputs.WAVEFORM)

    def test_stable_finite_poles_still_accepted(self):
        wave, jac = spf(_waveform(), POLES, n_outputs=DistortionOutputs.JACOBIAN)
        assert np.all(np.isfinite(wave))
        assert jac is not None


class TestTheAnalyticJacobianIsTheMapOfTheFilter:
    """The filter is linear, so its Jacobian is the matrix that maps the flattened input to the output."""

    def test_jacobian_times_flattened_input_gives_flattened_output(self) -> None:
        w = _waveform()
        p = np.array([0.5 + 0.3j, -0.2 + 0.6j])
        w_dist, jacobian = spf(w, p, DistortionOutputs.JACOBIAN)
        assert jacobian is not None
        assert np.allclose(jacobian @ w.flatten(order='F'), w_dist.flatten(order='F'), rtol=0, atol=1e-13)

    def test_jacobian_is_real_and_square_in_the_flattened_waveform(self) -> None:
        w = _waveform()
        p = np.array([0.5 + 0.3j, -0.2 + 0.6j])
        _, jacobian = spf(w, p, DistortionOutputs.JACOBIAN)
        assert jacobian is not None
        assert jacobian.shape == (w.size, w.size)
        assert np.isrealobj(jacobian.toarray())

    def test_jacobian_matches_central_differences(self) -> None:
        w = _waveform()
        p = np.array([0.5 + 0.3j, -0.2 + 0.6j])
        _, jacobian = spf(w, p, DistortionOutputs.JACOBIAN)
        assert jacobian is not None
        step = 1e-3
        flat = w.flatten(order='F')
        numeric = np.zeros((w.size, w.size))
        for column in range(w.size):
            up = flat.copy()
            down = flat.copy()
            up[column] += step
            down[column] -= step
            w_up, _ = spf(up.reshape(w.shape, order='F'), p)
            w_down, _ = spf(down.reshape(w.shape, order='F'), p)
            numeric[:, column] = (w_up.flatten(order='F') - w_down.flatten(order='F')) / (2 * step)
        assert np.allclose(jacobian.toarray(), numeric, rtol=0, atol=1e-9)
