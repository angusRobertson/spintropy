"""no_dist's output-level contract.

Target: src/spintropy/kernel/optimcon/distortions/no_dist.py

`n_outputs` is a REQUEST for a level of output, and it does not set the ARITY.
This file pins the half that a reader cannot see from the body: the function
returns the same number of values whatever level it was asked for, and the slot
the level did not fill is `None` rather than absent.

The claims pinned here:

- **the arity is two on every path**, including at a level above the highest
  this function offers. A caller writing `w_dist, jacobian = no_dist(...)` is
  correct unconditionally, which is the whole point of the rule.
- **the declined slot is `None`**, not a zero, not an empty array, and not
  missing. `None` is checkable; an absent element is an unpack error at the
  caller and a wrong figure or a broadcast further downstream.
- **the distorted waveform does not depend on the level.** Asking for more must not change
  the answer to what was already asked.
- **the default is `DistortionOutputs.WAVEFORM`**, which is deliberate: an implicit
  call asks for the waveform alone.
"""

from __future__ import annotations

import inspect

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.optimcon.distortions.no_dist import no_dist

from spintropy.kernel.optimcon.output_levels import DistortionOutputs


def _waveform() -> np.ndarray:
    """A small multi-channel waveform, deterministic across runs."""
    rng = np.random.default_rng(107)
    return rng.standard_normal((4, 5))


class TestTheArityIsFixed:
    """Fixed arity: same width on every path, None in the slot that was declined."""

    def test_every_level_returns_two_values(self):
        for level in DistortionOutputs:
            result = no_dist(_waveform(), n_outputs=level)
            assert isinstance(result, tuple), level.name
            assert len(result) == 2, level.name

    def test_the_jacobian_slot_is_none_at_waveform(self):
        _, jacobian = no_dist(_waveform(), n_outputs=DistortionOutputs.WAVEFORM)
        assert jacobian is None

    def test_the_jacobian_is_built_at_jacobian(self):
        _, jacobian = no_dist(_waveform(), n_outputs=DistortionOutputs.JACOBIAN)
        assert jacobian is not None
        assert sps.issparse(jacobian)
        n_elem = _waveform().size
        assert jacobian.shape == (n_elem, n_elem)

    def test_the_waveform_is_the_same_at_both_levels(self):
        """Asking for the Jacobian must not perturb the answer already given."""
        low, _ = no_dist(_waveform(), n_outputs=DistortionOutputs.WAVEFORM)
        high, _ = no_dist(_waveform(), n_outputs=DistortionOutputs.JACOBIAN)
        assert np.array_equal(low, high)


class TestTheLevelParameter:
    """The level is still a parameter; the arity does not follow it."""

    def test_the_default_is_waveform(self):
        default = inspect.signature(no_dist).parameters['n_outputs'].default
        assert default is DistortionOutputs.WAVEFORM

    def test_an_implicit_call_declines_the_jacobian(self):
        result = no_dist(_waveform())
        assert len(result) == 2
        assert result[1] is None

    def test_the_parameter_is_annotated_with_the_output_level_enum(self):
        """The development tooling gates on this; so does the reader."""
        annotation = inspect.signature(no_dist).parameters['n_outputs'].annotation
        assert annotation == 'DistortionOutputs'

    def test_a_bare_int_still_selects_the_same_level(self):
        """`DistortionOutputs` is an IntEnum, so the threshold comparisons work on a bare int too.

        This is not an endorsement of passing an int.
        """
        by_enum = no_dist(_waveform(), n_outputs=DistortionOutputs.JACOBIAN)
        by_int = no_dist(_waveform(), n_outputs=2)
        assert np.array_equal(by_enum[0], by_int[0])
        assert (by_enum[1] - by_int[1]).nnz == 0


class TestTheWaveformIsNotCopied:
    """`no_dist.m` assigns nothing, so `no_dist` hands back the same object."""

    def test_the_returned_array_is_the_argument(self):
        w = _waveform()
        returned, _ = no_dist(w)
        assert returned is w

    def test_that_holds_at_the_jacobian_level_too(self):
        w = _waveform()
        returned, jacobian = no_dist(w, n_outputs=DistortionOutputs.JACOBIAN)
        assert returned is w
        assert jacobian is not None
