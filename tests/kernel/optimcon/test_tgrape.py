"""tgrape's output-level contract.

Target: src/spintropy/kernel/optimcon/tgrape.py

`tgrape` takes the output level as a REQUEST and keeps its ARITY fixed: it
returns two values on every path.

The claims pinned here:

- **the arity is two on every path**, so `fidelity, gradient = tgrape(...)` is
  correct unconditionally.
- **the gradient slot is `None` at `WAVEFORM`**, and the duration-gradient loop
  behind it is still skipped -- fixed arity fixes the shape, not the eagerness.
- **the fidelity does not depend on the level.**
- **the default is `WAVEFORM`, and a census of the callers must not set it.** No
  caller in the tree uses the default, so a census would read 100% and flip it
  to `JACOBIAN`. That would make `features_dt_opt.py`'s
  `scipy.optimize.minimize(..., jac=True)` contract -- which needs exactly
  `(f, g)` -- depend on a default that site currently overrides. The default is
  asserted here so the flip cannot happen quietly.
- **the enum is `DistortionOutputs` even though its member names do not fit.**
  `tgrape` is base 1; the slots are fidelity and gradient.

The gradient itself is covered too: with a non-Hermitian control the backward
generator must conjugate-transpose the controls as well as the drift, which is
pinned against `tgrape.m` on MATLAB R2026a and against a central difference of
the fidelity.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from spintropy.kernel.optimcon.output_levels import DistortionOutputs
from spintropy.kernel.optimcon.tgrape import tgrape

DRIFT = np.array([[0.20, 0.10], [-0.05, -0.10]])
CONTROLS = [np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0, -1j], [1j, 0]])]
WAVEFORM = np.array([[0.3, -0.2], [0.1, 0.25]])
DT_GRID = np.array([0.03, 0.04])
RHO_INIT = np.array([1.0, 0.2])
RHO_TARG = np.array([0.3, 1.0])


def _spin_system() -> dict:
    """Minimal quiet Spinach object, the shape the optimcon fixtures use."""
    return {
        'sys': {'output': 'hush', 'enable': [], 'disable': [], 'scratch': 'tmp'},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
        'bas': {'formalism': 'sphten-liouv'},
    }


def _call(level=None):
    """Invoke tgrape, passing the level only when one was given."""
    args = (_spin_system(), DRIFT, CONTROLS, WAVEFORM, DT_GRID, 1, RHO_INIT, RHO_TARG)
    if level is None:
        return tgrape(*args)
    return tgrape(*args, n_outputs=level)


class TestTheArityIsFixed:
    """Fixed arity: same width on every path, None in the slot that was declined."""

    def test_every_level_returns_two_values(self):
        for level in DistortionOutputs:
            result = _call(level)
            assert isinstance(result, tuple), level.name
            assert len(result) == 2, level.name

    def test_the_gradient_slot_is_none_at_waveform(self):
        _, gradient = _call(DistortionOutputs.WAVEFORM)
        assert gradient is None

    def test_the_gradient_is_computed_at_jacobian(self):
        _, gradient = _call(DistortionOutputs.JACOBIAN)
        assert gradient is not None
        assert gradient.shape == DT_GRID.shape
        assert np.all(np.isfinite(gradient))

    def test_the_fidelity_does_not_depend_on_the_level(self):
        low, _ = _call(DistortionOutputs.WAVEFORM)
        high, _ = _call(DistortionOutputs.JACOBIAN)
        assert low == high


class TestTheLevelParameter:
    """The request survives; only the arity stopped following it."""

    def test_the_default_is_waveform(self):
        """A census of the callers must NOT set this default -- see the header."""
        default = inspect.signature(tgrape).parameters['n_outputs'].default
        assert default is DistortionOutputs.WAVEFORM

    def test_an_implicit_call_declines_the_gradient(self):
        result = _call()
        assert len(result) == 2
        assert result[1] is None

    def test_the_parameter_is_annotated_with_the_output_level_enum(self):
        """The development tooling gates on this; so does the reader."""
        annotation = inspect.signature(tgrape).parameters['n_outputs'].annotation
        assert annotation == 'DistortionOutputs'

    def test_tgrape_counts_from_one(self):
        """Base 1, which is why the base-1 enum is the right family."""
        assert DistortionOutputs.WAVEFORM == 1
        assert DistortionOutputs.JACOBIAN == 2


class TestGrumbleRefusesNonFiniteDurations:
    """tgrape.m's any(~isfinite(dt_grid)) clause, and its message."""

    @pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
    def test_non_finite_slice_duration_rejected(self, bad):
        # A NaN or Inf slice duration would otherwise flow into the propagator
        # construction, giving NaN propagators and a NaN fidelity with nothing raised
        args = (_spin_system(), DRIFT, CONTROLS, WAVEFORM, np.array([0.03, bad]), 1, RHO_INIT, RHO_TARG)
        with pytest.raises(ValueError, match='dt_grid must be a finite real 1D array'):
            tgrape(*args, n_outputs=DistortionOutputs.WAVEFORM)

    def test_the_message_names_the_orientation_the_clause_tests(self):
        # The .m clause tests iscolumn() and says 'real column vector'; a MATLAB
        # column is a 1-D array here, so the wording is '1D array'
        args = (_spin_system(), DRIFT, CONTROLS, WAVEFORM, np.array([[0.03, 0.04]]), 1, RHO_INIT, RHO_TARG)
        with pytest.raises(ValueError, match='dt_grid must be a finite real 1D array'):
            tgrape(*args, n_outputs=DistortionOutputs.WAVEFORM)

    def test_a_finite_grid_still_runs(self):
        fidelity, gradient = _call(DistortionOutputs.JACOBIAN)
        assert np.isfinite(fidelity)
        assert gradient is not None and np.all(np.isfinite(gradient))


class TestGrumbleRefusesABadTimeUnit:
    """The `time_unit` clause of `tgrape.m`'s grumble.

    Without it, `dt_grid=dt_grid*time_unit` and `grad=grad*time_unit` run on
    whatever is passed. A zero silently collapses every slice duration to zero;
    a NaN makes every propagator NaN; a negative reverses time. None of them
    raises.
    """

    def _call_with(self, time_unit):
        args = (_spin_system(), DRIFT, CONTROLS, WAVEFORM, DT_GRID, time_unit, RHO_INIT, RHO_TARG)
        return tgrape(*args, n_outputs=DistortionOutputs.WAVEFORM)

    @pytest.mark.parametrize('bad', [0, -1, -1e-9, np.nan, np.inf, -np.inf])
    def test_a_non_positive_or_non_finite_unit_is_refused(self, bad):
        with pytest.raises(ValueError, match='time_unit must be a finite positive real scalar.'):
            self._call_with(bad)

    def test_a_complex_unit_is_refused(self):
        with pytest.raises(ValueError, match='time_unit must be a finite positive real scalar.'):
            self._call_with(1 + 1j)

    def test_a_non_scalar_unit_is_refused(self):
        with pytest.raises(ValueError, match='time_unit must be a finite positive real scalar.'):
            self._call_with(np.array([1.0, 2.0]))

    def test_a_non_numeric_unit_is_refused(self):
        with pytest.raises(ValueError, match='time_unit must be a finite positive real scalar.'):
            self._call_with('1')

    @pytest.mark.parametrize('good', [1, 1.0, 1e-6, np.float64(2.5)])
    def test_a_finite_positive_unit_is_allowed_through(self, good):
        assert np.isfinite(self._call_with(good)[0])

    def test_a_zero_unit_used_to_reach_the_propagators(self):
        """The behaviour the clause prevents.

        `time_unit=0` makes `dt_grid*time_unit` all zeros, so every propagator
        is the identity and the fidelity is the overlap of `rho_init` with
        `rho_targ` -- a perfectly finite number, from a physically meaningless
        run, with nothing raised.
        """

        with pytest.raises(ValueError) as excinfo:
            self._call_with(0)
        assert str(excinfo.value) == 'time_unit must be a finite positive real scalar.'


class TestTheBackwardGeneratorIsTheAdjoint:
    """The backward generator conjugate-transposes the controls too.

    `tgrape.m` builds

        L_back=drift';
        L_back=L_back+waveform(k,nsteps+1-n)*controls{k}';

    so, the waveform being real, `L_back` is the conjugate transpose of the forward
    generator at the mirrored slice and `bwd_traj` is the exact adjoint trajectory.
    Transposing the drift and adding the controls as they are is the same thing
    only for a Hermitian control. With one non-Hermitian control it leaves the
    duration gradient wrong and the fidelity, which reads only `fwd_traj`, right.

    The MATLAB figures are R2026a's, from running `tgrape.m` itself on these
    inputs (no create(), no pool).
    """

    # fmt: off
    CONTROLS = [np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0, -1j], [1j, 0]])]
    WAVEFORM = np.array([[1.3, -0.8,  0.6],
                         [0.4,  0.9, -1.1]])
    DT_GRID  = np.array([0.5, 0.7, 0.6])
    # fmt: on

    MATLAB_FIDELITY = 0.66888116029494626
    MATLAB_GRADIENT = np.array([0.40315551869171951, 0.72156386920777316, -0.87398801533723347])

    def _call(self, dt_grid, level):
        args = (_spin_system(), DRIFT, self.CONTROLS, self.WAVEFORM, dt_grid, 1, RHO_INIT, RHO_TARG)
        return tgrape(*args, n_outputs=level)

    def test_the_first_control_is_not_hermitian(self):
        """Mutation guard: with Hermitian controls the defect is invisible."""
        assert not np.array_equal(self.CONTROLS[0], self.CONTROLS[0].conj().T)

    def test_the_gradient_matches_matlab(self):
        fidelity, gradient = self._call(self.DT_GRID, DistortionOutputs.JACOBIAN)
        assert fidelity == pytest.approx(self.MATLAB_FIDELITY, rel=0, abs=1e-14)
        np.testing.assert_allclose(gradient, self.MATLAB_GRADIENT, rtol=0, atol=1e-13)

    def test_the_gradient_is_the_derivative_of_the_fidelity(self):
        """The identity, independent of MATLAB: a central difference in each slice duration."""
        _, gradient = self._call(self.DT_GRID, DistortionOutputs.JACOBIAN)
        step = 1e-6
        central = np.zeros_like(self.DT_GRID)
        for n in range(self.DT_GRID.size):
            up = self.DT_GRID.copy()
            up[n] += step
            down = self.DT_GRID.copy()
            down[n] -= step
            central[n] = (
                self._call(up, DistortionOutputs.WAVEFORM)[0] - self._call(down, DistortionOutputs.WAVEFORM)[0]
            ) / (2 * step)
        np.testing.assert_allclose(gradient, central, rtol=0, atol=1e-8)


class TestAnIntegerGridIsADouble:
    """A slice grid written without points is an int64 in numpy and a double in MATLAB.

    `grad=zeros(size(dt_grid))` is always double; a buffer of the grid's dtype
    would truncate every derivative toward zero before the time unit scaled it.
    The figures are MATLAB R2025b's, from running `tgrape.m` on this module's
    fixture.
    """

    # [f,g]=tgrape(ss,drift,controls,waveform,[30;40],0.001,rho_init,rho_targ)
    MATLAB_FIDELITY_MILLI = 0.51223410642587941
    MATLAB_GRADIENT_MILLI = np.array([9.3864536727397425e-05, 0.0002357690296732702])

    # [f,g]=tgrape(ss,drift,controls,waveform,[3;4],1,rho_init,rho_targ)
    MATLAB_FIDELITY_UNIT = 0.67725744978533731
    MATLAB_GRADIENT_UNIT = np.array([-0.31877745116053019, -0.092977068262062743])

    @staticmethod
    def _gradient_call(dt_grid, time_unit):
        args = (_spin_system(), DRIFT, CONTROLS, WAVEFORM, dt_grid, time_unit, RHO_INIT, RHO_TARG)
        return tgrape(*args, n_outputs=DistortionOutputs.JACOBIAN)

    @pytest.mark.parametrize('dtype', [np.float64, np.int16, np.int64])
    def test_a_grid_with_a_small_time_unit(self, dtype):
        fidelity, gradient = self._gradient_call(np.array([30, 40], dtype=dtype), 0.001)

        assert fidelity == pytest.approx(self.MATLAB_FIDELITY_MILLI, rel=0, abs=1e-14)
        np.testing.assert_allclose(gradient, self.MATLAB_GRADIENT_MILLI, rtol=0, atol=1e-16)
        assert gradient.dtype == np.float64

    @pytest.mark.parametrize('dtype', [np.float64, np.int64, np.uint8])
    def test_a_grid_with_a_unit_time_unit(self, dtype):
        """An integer unit keeps the product integer, and -dt must still be a backward step."""

        fidelity, gradient = self._gradient_call(np.array([3, 4], dtype=dtype), 1)

        assert fidelity == pytest.approx(self.MATLAB_FIDELITY_UNIT, rel=0, abs=1e-14)
        np.testing.assert_allclose(gradient, self.MATLAB_GRADIENT_UNIT, rtol=0, atol=1e-13)

    def test_the_gradient_buffer_is_double_as_in_the_m_file(self):
        """zeros(size(dt_grid)) has no other class, whatever the grid's is."""

        _, gradient = self._gradient_call(np.array([3, 4], dtype=np.float32), 1)

        assert gradient.dtype == np.float64

    def test_the_callers_grid_is_not_modified(self):
        dt_grid = np.array([3, 4])
        self._gradient_call(dt_grid, 1)

        assert np.issubdtype(dt_grid.dtype, np.integer)
        np.testing.assert_array_equal(dt_grid, [3, 4])


class TestAnIntegerGridGradientIsTheSlopeOfTheFidelity:
    """The gradient at an integer grid against a central difference of the double one."""

    @pytest.mark.parametrize('dtype', [np.int64, np.uint8])
    def test_the_central_difference(self, dtype):
        step = 1e-6
        grid = np.array([3, 4], dtype=dtype)
        args = (_spin_system(), DRIFT, CONTROLS, WAVEFORM)
        tail = (1, RHO_INIT, RHO_TARG)

        _, gradient = tgrape(*args, grid, *tail, n_outputs=DistortionOutputs.JACOBIAN)

        expected = np.zeros(2)
        for n in range(2):
            forward, backward = grid.astype(np.float64), grid.astype(np.float64)
            forward[n] += step
            backward[n] -= step
            fidelity_up, _ = tgrape(*args, forward, *tail)
            fidelity_down, _ = tgrape(*args, backward, *tail)
            expected[n] = (fidelity_up - fidelity_down) / (2 * step)

        np.testing.assert_allclose(gradient, expected, rtol=0, atol=1e-8)
