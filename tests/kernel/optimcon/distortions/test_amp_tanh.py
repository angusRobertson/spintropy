"""amp_tanh's output-level contract.

Target: src/spintropy/kernel/optimcon/distortions/amp_tanh.py

`n_outputs` is a REQUEST for a level of output, and it does not set the ARITY.
This file pins the half that a reader cannot see from the body: the function
returns the same number of values whatever level it was asked for, and the slot
the level did not fill is `None` rather than absent.

The claims pinned here:

- **the arity is two on every path**, including at a level above the highest
  this function offers. A caller writing `w_dist, jacobian = amp_tanh(...)` is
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

from spintropy.kernel.optimcon.distortions import amp_tanh as amp_tanh_module
from spintropy.kernel.optimcon.distortions.amp_tanh import amp_tanh

from spintropy.kernel.optimcon.output_levels import DistortionOutputs


def _waveform() -> np.ndarray:
    """A small multi-channel waveform, deterministic across runs."""
    rng = np.random.default_rng(102)
    return rng.standard_normal((4, 5))


SAT_LVLS = np.array([2.0, 3.0])


class TestTheArityIsFixed:
    """Fixed arity: same width on every path, None in the slot that was declined."""

    def test_every_level_returns_two_values(self):
        for level in DistortionOutputs:
            result = amp_tanh(_waveform(), SAT_LVLS, n_outputs=level)
            assert isinstance(result, tuple), level.name
            assert len(result) == 2, level.name

    def test_the_jacobian_slot_is_none_at_waveform(self):
        _, jacobian = amp_tanh(_waveform(), SAT_LVLS, n_outputs=DistortionOutputs.WAVEFORM)
        assert jacobian is None

    def test_the_jacobian_is_built_at_jacobian(self):
        _, jacobian = amp_tanh(_waveform(), SAT_LVLS, n_outputs=DistortionOutputs.JACOBIAN)
        assert jacobian is not None
        assert sps.issparse(jacobian)
        n_elem = _waveform().size
        assert jacobian.shape == (n_elem, n_elem)

    def test_the_waveform_is_the_same_at_both_levels(self):
        """Asking for the Jacobian must not perturb the answer already given."""
        low, _ = amp_tanh(_waveform(), SAT_LVLS, n_outputs=DistortionOutputs.WAVEFORM)
        high, _ = amp_tanh(_waveform(), SAT_LVLS, n_outputs=DistortionOutputs.JACOBIAN)
        assert np.array_equal(low, high)


class TestTheLevelParameter:
    """The level is still a parameter; the arity does not follow it."""

    def test_the_default_is_waveform(self):
        default = inspect.signature(amp_tanh).parameters['n_outputs'].default
        assert default is DistortionOutputs.WAVEFORM

    def test_an_implicit_call_declines_the_jacobian(self):
        result = amp_tanh(_waveform(), SAT_LVLS)
        assert len(result) == 2
        assert result[1] is None

    def test_the_parameter_is_annotated_with_the_output_level_enum(self):
        """The development tooling gates on this; so does the reader."""
        annotation = inspect.signature(amp_tanh).parameters['n_outputs'].annotation
        assert annotation == 'DistortionOutputs'

    def test_a_bare_int_still_selects_the_same_level(self):
        """`DistortionOutputs` is an IntEnum, so the threshold comparisons work on a bare int too.

        This is not an endorsement of passing an int.
        """
        by_enum = amp_tanh(_waveform(), SAT_LVLS, n_outputs=DistortionOutputs.JACOBIAN)
        by_int = amp_tanh(_waveform(), SAT_LVLS, n_outputs=2)
        assert np.array_equal(by_enum[0], by_int[0])
        assert (by_enum[1] - by_int[1]).nnz == 0


class TestTheComputationGateSurvived:
    """Fixed arity fixes the shape, NOT the eagerness."""

    def test_the_jacobian_is_not_built_at_waveform(self, monkeypatch):
        """`_compute_jacobian` is the expensive half and must stay behind the gate."""

        def _explode(*args, **kwargs):
            raise AssertionError('the Jacobian was computed for a WAVEFORM request')

        monkeypatch.setattr(amp_tanh_module, '_compute_jacobian', _explode)
        w_dist, jacobian = amp_tanh(_waveform(), SAT_LVLS, n_outputs=DistortionOutputs.WAVEFORM)
        assert jacobian is None
        assert w_dist.shape == _waveform().shape


class TestGrumbleRefusesNonFiniteSaturation:
    """The sat_lvls clause refuses a non-finite level, as Spinach's any(~isfinite(sat_lvls),'all') does."""

    @pytest.mark.parametrize('bad', [np.nan, np.inf])
    def test_non_finite_saturation_rejected(self, bad):
        # Both pass the sat_lvls<=0 limb alone, and sat*tanh(amp/sat) then makes
        # the whole distorted waveform non-finite with no error
        with pytest.raises(ValueError, match='sat_lvls must be a finite positive real array'):
            amp_tanh(_waveform(), np.array([bad, 3.0]), n_outputs=DistortionOutputs.WAVEFORM)

    def test_finite_positive_saturation_still_accepted(self):
        wave, jac = amp_tanh(_waveform(), SAT_LVLS, n_outputs=DistortionOutputs.JACOBIAN)
        assert np.all(np.isfinite(wave))
        assert jac is not None

    def test_non_positive_saturation_still_rejected(self):
        # The any(sat_lvls<=0) limb still refuses a non-positive level
        with pytest.raises(ValueError, match='sat_lvls must be a finite positive real array'):
            amp_tanh(_waveform(), np.array([0.0, 3.0]), n_outputs=DistortionOutputs.WAVEFORM)
