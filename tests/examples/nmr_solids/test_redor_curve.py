"""Contract tests for examples/nmr_solids/redor_curve.py.

The example averages a 49-point REDOR curve over a Lebedev grid in a
Fokker-Planck magic angle spinning context, which takes minutes (about 290 s on
one core), so nothing here runs the simulation. `singlerot()` is replaced by a
recorder that hands back a synthetic curve, and everything else -- `create`,
`basis`, the two `state` calls, the normalisation, the plot and the parity
capture -- runs for real on the two-spin system.

The load-bearing claims:

- `singlerot` is asked once for the `redor` sequence under `'nmr'`
  assumptions, with the `.m`'s parameters: the spinning axis is the magic
  angle, and the cycle counts run from 0 to 48;
- `rho0` and `coil` are both `Lx` on 13C;
- the plotted curve is `real(curve(3,:)./curve(1,:))`, rows 2 and 0 here,
  against the cycle counts. The three rows of the synthetic curve are
  independent of one another, so any other pair of rows, or either row order,
  gives a different curve;
- the parity capture records that curve under the `.m`'s name, `redor_diff`,
  in one call, as a real array of one value per cycle count. The MATLAB capture
  records the variable of the same name, so the two line up key for key.

Coverage: the parameters handed to `singlerot()`, the normalisation, the plot
and the capture. The simulation itself is covered only by the corpus run.
"""

from __future__ import annotations

import numpy as np
import pytest

import spintropy.examples.nmr_solids.redor_curve as module
from spintropy import redor, state

# The cycle counts of the .m, 0:48
CYCLE_COUNTS = np.arange(49)

# A synthetic answer from singlerot(): three complex rows, none of them zero
# anywhere and none a combination of the other two, so that each pair of rows
# gives its own ratio
# fmt: off
SYNTHETIC_CURVE = np.vstack([
    (1.0 + CYCLE_COUNTS) * (1.0 + 0.5j),
    (2.0 + CYCLE_COUNTS**1.5) * (1.0 - 0.25j),
    (3.0 + np.sqrt(CYCLE_COUNTS)) * (0.5 + 1.0j),
])
# fmt: on


def densify(matrix):
    """Whatever Spinach handed back, as a dense array."""
    return np.asarray(matrix.toarray() if hasattr(matrix, 'toarray') else matrix)


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def recorded():
    """Run the example once, with `singlerot()` and `spinach_capture()` replaced by recorders."""
    import matplotlib.pyplot as plt

    # What the run hands over
    seen: dict = {'singlerot': [], 'capture': []}

    # A recorder that keeps what singlerot() was asked to do and returns the synthetic curve
    def fake_singlerot(spin_system, pulse_sequence, parameters, assumptions):
        seen['singlerot'].append((spin_system, pulse_sequence, dict(parameters), assumptions))
        return SYNTHETIC_CURVE.copy()

    # The recorders and a silent show(); the capture's goes on even where the module lacks the call
    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'singlerot', fake_singlerot)
    patch.setattr(module, 'spinach_capture', lambda **outputs: seen['capture'].append(outputs), raising=False)
    patch.setattr(module.plt, 'show', lambda *args, **kwargs: None)

    # Run the example, then read every plotted line off the figure
    plt.close('all')
    try:
        module.redor_curve()
        seen['lines'] = [(np.asarray(line.get_xdata()), np.asarray(line.get_ydata())) for line in plt.gca().get_lines()]
    finally:
        plt.close('all')
        patch.undo()
    return seen


class TestWhatSinglerotIsAskedToDo:
    """`curve=singlerot(spin_system,@redor,parameters,'nmr')`."""

    def test_one_call_for_the_redor_sequence_under_nmr_assumptions(self, recorded):
        assert len(recorded['singlerot']) == 1
        _, pulse_sequence, _, assumptions = recorded['singlerot'][0]
        assert pulse_sequence is redor
        assert assumptions == 'nmr'

    @pytest.mark.parametrize(
        ('key', 'value'),
        [
            ('spins', ['13C', '15N']),
            ('rate', 10000),
            ('max_rank', 9),
            ('grid', 'leb_2ang_rank_23'),
            ('verbose', 0),
        ],
    )
    def test_the_sequence_parameters_are_the_m_literals(self, recorded, key, value):
        _, _, parameters, _ = recorded['singlerot'][0]
        assert parameters[key] == value

    def test_the_spinning_axis_is_the_magic_angle(self, recorded):
        """A unit vector at the angle where the second Legendre polynomial
        vanishes, 3*cos(theta)**2 - 1 = 0, in the xz plane."""
        _, _, parameters, _ = recorded['singlerot'][0]
        axis = np.asarray(parameters['axis'], dtype=float)
        assert axis.shape == (3,)
        assert np.linalg.norm(axis) == pytest.approx(1.0, abs=1e-15)
        assert 3 * axis[2] ** 2 - 1 == pytest.approx(0.0, abs=1e-15)
        assert axis[0] > 0
        assert axis[1] == 0

    def test_the_cycle_counts_run_from_zero_to_forty_eight(self, recorded):
        _, _, parameters, _ = recorded['singlerot'][0]
        ncycles = np.asarray(parameters['ncycles'])
        assert ncycles.ndim == 1
        np.testing.assert_array_equal(ncycles, CYCLE_COUNTS)

    @pytest.mark.parametrize('key', ['rho0', 'coil'])
    def test_rho0_and_coil_are_lx_on_carbon(self, recorded, key):
        spin_system, _, parameters, _ = recorded['singlerot'][0]
        expected = densify(state(spin_system, 'Lx', '13C'))
        assert np.abs(expected).max() > 0
        np.testing.assert_array_equal(densify(parameters[key]), expected)


class TestTheNormalisedDifference:
    """`redor_diff=real(curve(3,:)./curve(1,:))`, plotted against `parameters.ncycles`."""

    def test_the_synthetic_rows_are_told_apart(self):
        """The premise: every other ratio of two rows differs from the one the `.m` takes."""
        expected = np.real(SYNTHETIC_CURVE[2] / SYNTHETIC_CURVE[0])
        for numerator, denominator in [(0, 2), (2, 1), (1, 2), (1, 0), (0, 1)]:
            other = np.real(SYNTHETIC_CURVE[numerator] / SYNTHETIC_CURVE[denominator])
            assert np.max(np.abs(other - expected)) > 1e-3

    def test_one_curve_is_plotted(self, recorded):
        assert len(recorded['lines']) == 1

    def test_it_is_row_three_over_row_one(self, recorded):
        ((_, values),) = recorded['lines']
        np.testing.assert_allclose(values, np.real(SYNTHETIC_CURVE[2] / SYNTHETIC_CURVE[0]), rtol=1e-15, atol=0)

    def test_it_is_plotted_against_the_cycle_counts(self, recorded):
        ((cycle_counts, _),) = recorded['lines']
        np.testing.assert_array_equal(cycle_counts, CYCLE_COUNTS)


class TestTheParityCapture:
    """`spinach_capture` records the plotted curve under the `.m`'s name, `redor_diff`."""

    def test_one_call_with_the_m_name(self, recorded):
        assert len(recorded['capture']) == 1
        assert set(recorded['capture'][0]) == {'redor_diff'}

    def test_the_recorded_curve_is_the_plotted_one(self, recorded):
        captured = np.asarray(recorded['capture'][0]['redor_diff'])
        ((_, values),) = recorded['lines']
        assert captured.dtype.kind == 'f'
        assert captured.shape == CYCLE_COUNTS.shape
        np.testing.assert_array_equal(captured, values)


# A curve chosen so that the .m's normalisation has an answer worked out by
# hand: with row 1 the constant 2i and row 3 equal to k*(1 + 2i), the ratio is
# k*(1 + 2i)/(2i) = k - k*i/2, whose real part is the cycle count k itself.
# Row 1 has no real part, so real(curve(3,:))./real(curve(1,:)) would divide by
# zero, and the modulus of the ratio is k*sqrt(5)/2, not k
# fmt: off
HAND_CURVE = np.vstack([
    np.full(CYCLE_COUNTS.shape, 2.0j),
    np.full(CYCLE_COUNTS.shape, 99.0 + 0.0j),
    CYCLE_COUNTS * (1.0 + 2.0j),
])
# fmt: on


@pytest.fixture(scope='module')
def hand_recorded():
    """Run the example once more, with `singlerot()` handing back `HAND_CURVE`."""
    import matplotlib.pyplot as plt

    # What the capture is handed
    seen: dict = {'capture': []}

    # The recorders and a silent show(); the capture's goes on even where the module lacks the call
    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'singlerot', lambda *args: HAND_CURVE.copy())
    patch.setattr(module, 'spinach_capture', lambda **outputs: seen['capture'].append(outputs), raising=False)
    patch.setattr(module.plt, 'show', lambda *args, **kwargs: None)

    # Run the example
    plt.close('all')
    try:
        module.redor_curve()
    finally:
        plt.close('all')
        patch.undo()
    return seen


class TestTheCapturedCurveTakesAHandDerivedValue:
    """`redor_diff=real(curve(3,:)./curve(1,:))` on a curve whose answer is the cycle counts."""

    def test_the_premise_holds_in_floating_point(self):
        np.testing.assert_allclose(np.real(HAND_CURVE[2] / HAND_CURVE[0]), CYCLE_COUNTS, rtol=1e-15, atol=0)

    def test_the_captured_redor_diff_is_the_cycle_counts(self, hand_recorded):
        assert len(hand_recorded['capture']) == 1
        captured = np.asarray(hand_recorded['capture'][0]['redor_diff'])
        assert captured.dtype.kind == 'f'
        assert captured.shape == CYCLE_COUNTS.shape
        np.testing.assert_allclose(captured, CYCLE_COUNTS, rtol=1e-15, atol=0)
