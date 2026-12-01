"""penalty's output-level contract.

Target: src/spintropy/kernel/optimcon/penalty.py

`penalty` takes the output level as a REQUEST and keeps its ARITY fixed: it
returns three values on every path, with `None` in the slots the requested
level did not fill.

The claims pinned here:

- **the arity is three on every path.** A caller writing
  `value, gradient, hessian = penalty(...)` is correct unconditionally. The
  site this protects is `grape_xy.py`, which asks for the value alone and puts
  it into `fidelity[n + 1]`, and getting the unpack wrong there lands a
  gradient ARRAY in a scalar slot, which numpy broadcasts without complaint.
- **the declined slots are `None`**, level by level. `WAVEFORM` fills one,
  `JACOBIAN` two, `HESSIAN` three.
- **the value does not depend on the level**, for every penalty type. Asking
  for the Hessian must not change the penalty.
- **a bound of size one is a scalar.** MATLAB's `isscalar` is `numel==1`, so a 0-d,
  `(1,)`, `(1, 1)` or one-element-list bound is accepted and gives the Python float's
  bytes, while a bound of any other size is still refused.
- **the enum is `DistortionOutputs` even though its member names do not fit.**
  `penalty` is base 1 and every threshold in the file is written against 1, 2
  and 3. The names read WAVEFORM/JACOBIAN/HESSIAN; the slots are value,
  gradient and Hessian. Moving to `GrapeOutputs` would shift every threshold by
  one. This is asserted so that anyone who "fixes" the misnomer breaks a test
  that explains why they must not.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from spintropy.kernel.optimcon.output_levels import DistortionOutputs
from spintropy.kernel.optimcon.penalty import penalty

PEN_TYPES = ['none', 'NS', 'DNS', 'SNS', 'SNSA']


def _waveform() -> np.ndarray:
    """A small two-channel waveform, deterministic across runs."""
    rng = np.random.default_rng(201)
    return rng.standard_normal((4, 6)) * 1.5


class TestTheArityIsFixed:
    """Fixed arity: same width on every path, None in the slots that were declined."""

    @pytest.mark.parametrize('pen_type', PEN_TYPES)
    def test_every_level_returns_three_values(self, pen_type):
        for level in DistortionOutputs:
            result = penalty(_waveform(), pen_type, -1.0, 1.0, n_outputs=level)
            assert isinstance(result, tuple), (pen_type, level.name)
            assert len(result) == 3, (pen_type, level.name)

    @pytest.mark.parametrize('pen_type', PEN_TYPES)
    def test_the_declined_slots_are_none(self, pen_type):
        _, grad, hess = penalty(_waveform(), pen_type, -1.0, 1.0, n_outputs=DistortionOutputs.WAVEFORM)
        assert grad is None and hess is None

        _, grad, hess = penalty(_waveform(), pen_type, -1.0, 1.0, n_outputs=DistortionOutputs.JACOBIAN)
        assert grad is not None and hess is None

        _, grad, hess = penalty(_waveform(), pen_type, -1.0, 1.0, n_outputs=DistortionOutputs.HESSIAN)
        assert grad is not None and hess is not None

    @pytest.mark.parametrize('pen_type', PEN_TYPES)
    def test_the_value_does_not_depend_on_the_level(self, pen_type):
        values = [penalty(_waveform(), pen_type, -1.0, 1.0, n_outputs=level)[0] for level in DistortionOutputs]
        assert values[0] == values[1] == values[2]

    @pytest.mark.parametrize('pen_type', PEN_TYPES)
    def test_the_gradient_does_not_depend_on_the_level(self, pen_type):
        low = penalty(_waveform(), pen_type, -1.0, 1.0, n_outputs=DistortionOutputs.JACOBIAN)[1]
        high = penalty(_waveform(), pen_type, -1.0, 1.0, n_outputs=DistortionOutputs.HESSIAN)[1]
        assert np.array_equal(low, high)

    @pytest.mark.parametrize('pen_type', PEN_TYPES)
    def test_the_filled_slots_are_shaped_as_promised(self, pen_type):
        wf = _waveform()
        value, grad, hess = penalty(wf, pen_type, -1.0, 1.0, n_outputs=DistortionOutputs.HESSIAN)
        assert np.isscalar(value) or np.ndim(value) == 0
        assert grad.shape == wf.shape
        assert hess.shape == (wf.size, wf.size)


class TestTheLevelParameter:
    """The request survives; only the arity stopped following it."""

    def test_the_default_is_waveform(self):
        default = inspect.signature(penalty).parameters['n_outputs'].default
        assert default is DistortionOutputs.WAVEFORM

    def test_an_implicit_call_declines_both_derivatives(self):
        result = penalty(_waveform(), 'NS', -1.0, 1.0)
        assert len(result) == 3
        assert result[1] is None and result[2] is None

    def test_the_parameter_is_annotated_with_the_output_level_enum(self):
        """The development tooling gates on this; so does the reader."""
        annotation = inspect.signature(penalty).parameters['n_outputs'].annotation
        assert annotation == 'DistortionOutputs'


class TestTheEnumFamilyIsDeliberate:
    """The names are a misnomer, and the numbers are the reason."""

    def test_penalty_counts_from_one(self):
        """A base-2 enum would shift every threshold in the file by one."""
        assert DistortionOutputs.WAVEFORM == 1
        assert DistortionOutputs.JACOBIAN == 2
        assert DistortionOutputs.HESSIAN == 3

    def test_the_first_slot_is_a_scalar_value_not_a_waveform(self):
        """The slot names are (value, gradient, Hessian); the enum's are not."""
        value, _, _ = penalty(_waveform(), 'NS', -1.0, 1.0, n_outputs=DistortionOutputs.WAVEFORM)
        assert np.ndim(value) == 0


class TestDnsNeedsTheStencil:
    """penalty.m refuses DNS on waveforms shorter than its five-point stencil."""

    @pytest.mark.parametrize('ncols', [1, 2, 3, 4])
    def test_short_waveform_rejected_by_name(self, ncols):
        # The DNS branch builds the five-point stencil fdmat(size(wf,2),5,2,'wall'),
        # and penalty() itself names a waveform too short for it
        with pytest.raises(ValueError, match='DNS penalty needs at least five waveform time points'):
            penalty(np.ones((2, ncols)), 'DNS', -1, 1, n_outputs=DistortionOutputs.WAVEFORM)

    def test_exactly_five_columns_is_legal(self):
        # The .m clause is size(wf,2)<5, so five is the boundary and passes.
        value, grad, hess = penalty(np.ones((2, 5)) * 0.5, 'DNS', -1, 1, n_outputs=DistortionOutputs.HESSIAN)
        assert np.isfinite(value)
        assert grad is not None and hess is not None

    @pytest.mark.parametrize('pen_type', ['none', 'NS', 'SNS', 'SNSA'])
    def test_other_penalties_are_unaffected_by_the_new_clause(self, pen_type):
        # The clause is guarded on strcmp(type,'DNS'); a four-column waveform
        # must still work for every other penalty type.
        value, _, _ = penalty(np.ones((2, 4)) * 0.5, pen_type, -1, 1, n_outputs=DistortionOutputs.WAVEFORM)
        assert np.isfinite(value)


class TestAnIntegerWaveformIsADouble:
    """A waveform written without points is an int64 in numpy and a double in MATLAB.

    The gradient buffer is double whatever the waveform's dtype. One that took the
    waveform's dtype would truncate the SNSA gradient, the only one written by
    slice, and square the norm-square branches in the waveform's own width, where
    it wraps. MATLAB's `zeros(size(wf))` is always double. MATLAB refuses its own
    integer classes in the SNSA branch, with an error that the argument must be
    double or single. The figures are MATLAB R2025b's, from running `penalty.m`.
    """

    SNSA_WAVEFORM = [[3, 0], [4, 0]]

    # [p,g,h]=penalty([3 0;4 0],'SNSA',0,1)
    MATLAB_SNSA_TERM = 8.0
    # fmt: off
    MATLAB_SNSA_GRADIENT = np.array([[2.4000000000000004, 0.0],
                                     [3.1999999999999997, 0.0]])
    MATLAB_SNSA_HESSIAN = np.array([[0.872,               0.09600000000000003, 0.0, 0.0],
                                    [0.09600000000000003, 0.92799999999999994, 0.0, 0.0],
                                    [0.0,                 0.0,                 0.0, 0.0],
                                    [0.0,                 0.0,                 0.0, 0.0]])
    # fmt: on

    @pytest.mark.parametrize('dtype', [np.float64, np.int8, np.int32, np.int64])
    def test_the_snsa_gradient_and_hessian_match_matlab(self, dtype):
        wf = np.array(self.SNSA_WAVEFORM, dtype=dtype)

        term, grad, hess = penalty(wf, 'SNSA', 0, 1, n_outputs=DistortionOutputs.HESSIAN)

        assert term == pytest.approx(self.MATLAB_SNSA_TERM, rel=1e-14)
        np.testing.assert_allclose(grad, self.MATLAB_SNSA_GRADIENT, rtol=0, atol=1e-14)
        np.testing.assert_allclose(hess, self.MATLAB_SNSA_HESSIAN, rtol=0, atol=1e-14)
        assert grad.dtype == np.float64

    def test_a_norm_square_that_wraps_in_its_own_width(self):
        """[p,g]=penalty([50000 0;0 0],'NS',0,1) is 1250000000 and [50000 0;0 0]."""

        wf = np.array([[50000, 0], [0, 0]], dtype=np.int32)

        term, grad, _ = penalty(wf, 'NS', 0, 1, n_outputs=DistortionOutputs.JACOBIAN)

        assert term == 1250000000.0
        np.testing.assert_array_equal(grad, [[50000.0, 0.0], [0.0, 0.0]])

    def test_the_gradient_buffer_is_double_as_in_the_m_file(self):
        """zeros(size(wf)) has no other class, whatever the waveform's is."""

        wf = np.array(self.SNSA_WAVEFORM, dtype=np.float32)

        _, grad, _ = penalty(wf, 'SNSA', 0, 1, n_outputs=DistortionOutputs.JACOBIAN)

        assert grad.dtype == np.float64
        np.testing.assert_allclose(grad, self.MATLAB_SNSA_GRADIENT, rtol=0, atol=1e-6)

    def test_the_no_penalty_gradient_is_double(self):
        _, grad, _ = penalty(np.array(self.SNSA_WAVEFORM), 'none', 0, 1, n_outputs=DistortionOutputs.JACOBIAN)

        assert grad.dtype == np.float64

    def test_the_callers_waveform_is_not_modified(self):
        wf = np.array(self.SNSA_WAVEFORM)
        penalty(wf, 'SNSA', 0, 1, n_outputs=DistortionOutputs.JACOBIAN)

        assert np.issubdtype(wf.dtype, np.integer)
        np.testing.assert_array_equal(wf, self.SNSA_WAVEFORM)


class TestAnIntegerGradientIsTheSlopeOfThePenalty:
    """The gradient at an integer waveform against a central difference of the double one."""

    @pytest.mark.parametrize('pen_type', ['SNSA', 'NS'])
    def test_the_central_difference(self, pen_type):
        integer_waveform = np.array([[3, 1], [4, 2]], dtype=np.int32)
        double_waveform = integer_waveform.astype(np.float64)
        step = 1e-6

        _, grad, _ = penalty(integer_waveform, pen_type, 0, 1, n_outputs=DistortionOutputs.JACOBIAN)

        expected = np.zeros(double_waveform.shape)
        for index in np.ndindex(double_waveform.shape):
            forward, backward = double_waveform.copy(), double_waveform.copy()
            forward[index] += step
            backward[index] -= step
            term_up = penalty(forward, pen_type, 0, 1)[0]
            term_down = penalty(backward, pen_type, 0, 1)[0]
            expected[index] = (term_up - term_down) / (2 * step)

        np.testing.assert_allclose(grad, expected, rtol=0, atol=1e-8)


class TestASizeOneBoundIsAScalar:
    """MATLAB's isscalar is numel == 1, and every MATLAB scalar is 1x1, so a size-one bound is a scalar bound.

    The bounds of `control['u_bound']` reach `penalty` as the caller wrote them, and the front door accepts any
    bound of size one. The same call with the bound as a Python float is the reference, and its bytes are the
    proof that nothing about the answer depends on how the bound is held.
    """

    @pytest.mark.parametrize('pen_type', ['SNS', 'SNSA'])
    @pytest.mark.parametrize(
        'wrap',
        [
            np.float64,
            np.array,
            lambda value: np.array([value]),
            lambda value: np.array([[value]]),
            lambda value: [value],
        ],
        ids=['np.float64', '0-d array', '(1,) array', '(1, 1) array', 'list'],
    )
    def test_a_size_one_bound_gives_the_python_floats_bytes(self, pen_type, wrap):
        wf = _waveform()
        reference = penalty(wf, pen_type, -0.8, 0.8, n_outputs=DistortionOutputs.HESSIAN)
        wrapped = penalty(wf, pen_type, wrap(-0.8), wrap(0.8), n_outputs=DistortionOutputs.HESSIAN)
        assert np.float64(wrapped[0]).tobytes() == np.float64(reference[0]).tobytes()
        assert wrapped[1].tobytes() == reference[1].tobytes()
        assert wrapped[2].tobytes() == reference[2].tobytes()
        assert wrapped[1].shape == wf.shape

    def test_the_penalty_is_nonzero_so_that_the_bound_was_read(self):
        value, _, _ = penalty(_waveform(), 'SNS', np.array([[-0.8]]), np.array([[0.8]]))
        assert value > 0.0

    @pytest.mark.parametrize('rank', [0, 1, 2, 3])
    def test_a_bound_of_any_rank_does_not_broadcast_the_waveform(self, rank):
        bound = np.full((1,) * rank, 0.8)
        _, gradient, _ = penalty(_waveform(), 'SNS', -bound, bound, n_outputs=DistortionOutputs.JACOBIAN)
        assert gradient.shape == _waveform().shape

    @pytest.mark.parametrize(
        'bound', [np.zeros((2, 3)), np.zeros(4), [0.1, 0.2]], ids=['wrong shape', 'vector', 'list']
    )
    def test_a_bound_of_the_wrong_size_is_still_refused(self, bound):
        with pytest.raises(ValueError, match='^floor bound must be a scalar or a numeric array matching wf shape[.]$'):
            penalty(_waveform(), 'SNS', bound, 1.0)
        with pytest.raises(
            ValueError, match='^ceiling bound must be a scalar or a numeric array matching wf shape[.]$'
        ):
            penalty(_waveform(), 'SNS', -1.0, bound)

    def test_a_bound_the_shape_of_the_waveform_still_works(self):
        wf = _waveform()
        floor = np.full(wf.shape, -0.8)
        ceiling = np.full(wf.shape, 0.8)
        full = penalty(wf, 'SNS', floor, ceiling, n_outputs=DistortionOutputs.JACOBIAN)
        scalar = penalty(wf, 'SNS', -0.8, 0.8, n_outputs=DistortionOutputs.JACOBIAN)
        assert np.float64(full[0]).tobytes() == np.float64(scalar[0]).tobytes()
        assert full[1].tobytes() == scalar[1].tobytes()


# Four ways to hold one MATLAB scalar, each a 1x1 array there
SCALAR_HOLDERS = {
    '0-d': np.array,
    '(1,)': lambda value: np.array([value]),
    '(1, 1)': lambda value: np.array([[value]]),
    '(1, 1, 1)': lambda value: np.full((1, 1, 1), value),
}


@pytest.mark.parametrize('holder', SCALAR_HOLDERS.values(), ids=SCALAR_HOLDERS.keys())
def test_a_held_bound_gives_the_hand_worked_spillout(holder):
    """1.5 is 0.5 over a ceiling of 1 and -1 is 0.5 under a floor of -0.5, so the .m's SNS is (0.25+0.25)/4."""

    wf = np.array([[1.5, 0.0, -1.0, 0.5]])
    value, gradient, _ = penalty(wf, 'SNS', holder(-0.5), holder(1.0), n_outputs=DistortionOutputs.JACOBIAN)
    assert value == 0.125
    assert gradient.tolist() == [[0.25, 0.0, -0.25, 0.0]]


@pytest.mark.parametrize(
    'bound',
    [np.array(True), np.array([True]), [True], None, {}, ['a'], [None]],
    ids=['0-d bool', '(1,) bool', 'bool list', 'None', 'dict', 'string list', 'None list'],
)
def test_a_non_numeric_bound_of_size_one_is_still_refused(bound):
    """The .m's `isnumeric` refuses each of these before its `isscalar` is asked, so size one must not admit them."""

    wf = np.array([[1.5, 0.0, -1.0, 0.5]])
    with pytest.raises(ValueError):
        penalty(wf, 'SNS', bound, 1.0)
    with pytest.raises(ValueError):
        penalty(wf, 'SNS', -1.0, bound)
