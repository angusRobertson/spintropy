"""Contract tests for examples/esr_sol_pulsed/mas_diamond_p1.py.

The example is a two-pulse echo-detected frequency sweep after Figure 1a of
Khamrui et al., JPCL 2026 -- `zeeman-hilb`, the `echo_sweep` sequence stepping
through the Hamiltonian rotor stack, four spinning rates, and the four spectra
normalised to the static one. Its previous revision was the powder MAS
spectrum of the P1 centre, computed in `sphten-liouv` by handing `acquire` to
`singlerot` and Fourier transforming the FID. The example's own header gives
its cost as "hours on a 256-core node", so nothing here runs it. What is
tested is everything the example decides around `singlerot()` -- by replacing
`singlerot` with a recorder and letting the rest of the module, including the
plotting, run for real.

The hazards, and why each check fails if the example is wrong:

- **The previous revision is a complete, runnable example.** Every one of its
  values still produces a spectrum and raises nothing. The revision guard
  class below asserts against `acquire`, `max_rank=11`, 128 points, 512
  zerofill, `'MHz'`, the 1.234e7 offset, 35 kHz and the FFT names by name.
  `sphten-liouv`, 7.0 T and the `L+` initial state are excluded by the
  positive checks on the basis, the magnet and `rho0` in the other classes.
- **`parameters` is mutated in place between the four `singlerot` calls.** The
  recorder snapshots it at call time; the rates must arrive in order.
- **Normalisation is to the STATIC maximum**, not per trace and not an end
  point. The fake answers grow with the rate, so a per-trace normalisation
  would flatten them to one, and the static one peaks in the interior, above
  both of its end points.
- **`abs()` is taken before normalising**, and the answers handed back are
  complex with a large imaginary part, so a `real()` in its place shows.
- **`hold on` has no matplotlib counterpart**, and all four traces must still
  land on one axes, with the legend in the upper right.

Coverage: the setup handed to `singlerot` at each of the four rates, the P1
spin system and its two header claims that can be checked without a
simulation (the 10.9 MHz dipolar hyperfine part and the 193.797 GHz central
line), the rotor-rank arithmetic the header states, the states, the
normalisation and the plot. No echo is computed here; `echo_sweep` has its own
tests at `tests/experiments/test_echo_sweep.py`.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.constants

import spintropy.examples.esr_sol_pulsed.mas_diamond_p1 as module
from spintropy import acquire, echo_sweep, state

# The 14N hyperfine principal values of the P1 centre, in Hz, from diamond_p1
HYPERFINE_EIGS_HZ = [81.3e6, 81.3e6, 114.0e6]

# The four spinning rates of the .m, in Hz, in order
RATES = [0, 10e3, 25e3, 37e3]


def densify(matrix):
    """Whatever Spinach handed back, as a dense array."""
    return np.asarray(matrix.toarray() if hasattr(matrix, 'toarray') else matrix)


def fake_answer(npoints, rate):
    """Complex, growing with the rate, purely imaginary at the first point, with one interior maximum.

    Without the bump at the middle point, abs() would peak equally at both ends, and normalising by the
    first or the last point of the static column would pass for normalising by its maximum.
    """
    points = np.arange(npoints)
    bump = np.where(points == npoints // 2, float(npoints), 0.0)
    return (1 + rate / 1e4) * (points + bump + 1j * (npoints - 1 - points))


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
    """Run the example with `singlerot()` replaced by a recorder.

    Everything else -- `diamond_p1`, `create`, `basis`, the two `state` calls,
    the normalisation, `plot_1d`, `klegend` and `kylabel` -- runs for real.
    `plt.show` is replaced by a snapshot of the axes it would have shown.
    """
    import matplotlib.pyplot as plt

    seen: dict = {'calls': [], 'plotted': []}

    real_singlerot = module.singlerot
    real_plot_1d = module.plot_1d
    real_show = plt.show

    def fake_singlerot(spin_system, pulse_sequence, parameters, assumptions):
        seen['calls'].append(
            {
                'spin_system': spin_system,
                'pulse_sequence': pulse_sequence,
                'parameters': dict(parameters),
                'assumptions': assumptions,
            }
        )
        return fake_answer(parameters['npoints'], parameters['rate'])

    def fake_plot_1d(spin_system, spectrum, parameters, *args, **kwargs):
        seen['plotted'].append(np.array(spectrum))
        return real_plot_1d(spin_system, spectrum, parameters, *args, **kwargs)

    def snapshot(*args, **kwargs):
        axes = plt.gca()
        legend = axes.get_legend()
        seen['figures'] = len(plt.get_fignums())
        seen['lines'] = [np.asarray(line.get_ydata()) for line in axes.get_lines()]
        seen['legend'] = [text.get_text() for text in legend.get_texts()]
        seen['legend_loc'] = legend._loc
        seen['legend_facecolor'] = tuple(legend.get_frame().get_facecolor())
        seen['ylabel'] = axes.get_ylabel()

    module.singlerot = fake_singlerot
    module.plot_1d = fake_plot_1d
    plt.show = snapshot
    try:
        module.mas_diamond_p1()
    finally:
        module.singlerot = real_singlerot
        module.plot_1d = real_plot_1d
        plt.show = real_show
        plt.close('all')

    return seen


class TestWhatSinglerotIsAskedToDo:
    """`spectra(:,n)=abs(singlerot(spin_system,@echo_sweep,parameters,'esr'))` at four rates."""

    def test_it_is_called_once_per_rate_in_order(self, recorded):
        assert [call['parameters']['rate'] for call in recorded['calls']] == RATES

    def test_the_pulse_sequence_is_echo_sweep(self, recorded):
        assert all(call['pulse_sequence'] is echo_sweep for call in recorded['calls'])

    def test_the_assumptions_are_esr(self, recorded):
        assert all(call['assumptions'] == 'esr' for call in recorded['calls'])

    @pytest.mark.parametrize(
        ('key', 'value'),
        [
            ('max_rank', 2700),
            ('spins', ['E']),
            ('pulse_dur', 400e-9),
            ('pulse_frq', 416e3),
            ('tau', 300e-9),
            ('echo_win', 1.0e-6),
            ('timestep', 5e-9),
            ('nphases', 100),
            ('offset', 0),
            ('sweep', 3e8),
            ('npoints', 601),
            ('zerofill', 601),
            ('grid', 'rep_2ang_400pts_sph'),
            ('axis_units', 'GHz-labframe'),
            ('verbose', 0),
        ],
    )
    def test_the_parameters_are_the_m_literals(self, recorded, key, value):
        for call in recorded['calls']:
            assert call['parameters'][key] == value

    def test_the_spinning_axis_is_the_body_diagonal(self, recorded):
        for call in recorded['calls']:
            assert list(call['parameters']['axis']) == [1, 1, 1]

    def test_no_parameter_was_invented(self, recorded):
        """The `.m` sets exactly these nineteen fields, `rate` inside the loop."""
        expected = {
            'axis',
            'max_rank',
            'spins',
            'rho0',
            'coil',
            'pulse_dur',
            'pulse_frq',
            'tau',
            'echo_win',
            'timestep',
            'nphases',
            'offset',
            'sweep',
            'npoints',
            'zerofill',
            'grid',
            'axis_units',
            'verbose',
            'rate',
        }
        for call in recorded['calls']:
            assert set(call['parameters']) == expected

    def test_the_rotor_rank_matches_the_time_step_at_37_khz(self, recorded):
        """The header: max_rank about 1/(2*abs(rate)*timestep) at the fastest rate, 2702.7."""
        parameters = recorded['calls'][-1]['parameters']
        target = 1 / (2 * abs(parameters['rate']) * parameters['timestep'])
        assert abs(parameters['max_rank'] - target) / target < 1e-2


class TestItIsTheCurrentRevision:
    """Guards against porting from, or leaving behind, the previous revision."""

    def test_acquire_is_no_longer_the_sequence(self, recorded):
        assert all(call['pulse_sequence'] is not acquire for call in recorded['calls'])

    @pytest.mark.parametrize(
        ('key', 'superseded'),
        [
            ('max_rank', 11),
            ('npoints', 128),
            ('zerofill', 512),
            ('axis_units', 'MHz'),
            ('offset', 1.234e7),
        ],
    )
    def test_the_previous_values_are_gone(self, recorded, key, superseded):
        for call in recorded['calls']:
            assert call['parameters'][key] != superseded

    def test_35_khz_is_not_one_of_the_rates(self, recorded):
        assert 35000 not in [call['parameters']['rate'] for call in recorded['calls']]

    def test_the_fourier_processing_is_gone(self):
        """No FID any more, so no apodisation and no transform in the module namespace."""
        for name in ('apodisation', 'fft', 'fftshift', 'acquire'):
            assert not hasattr(module, name)


class TestTheP1SpinSystem:
    """`[sys,inter]=diamond_p1(p1_params)` with `'111'` and `'14N'`, in Hilbert space."""

    def test_the_isotopes_are_the_electron_and_nitrogen_14(self, recorded):
        assert list(recorded['calls'][0]['spin_system']['comp']['isotopes']) == ['E', '14N']

    def test_the_magnet_field(self, recorded):
        """Set on `sys` AFTER `diamond_p1` returns; the old revision used 7.0 T."""
        assert recorded['calls'][0]['spin_system']['inter']['magnet'] == pytest.approx(6.9156, rel=1e-12)

    def test_the_central_line_is_at_193_797_ghz(self):
        """The magnet comment, checked: isotropic g of the P1 centre times muB*B/h."""
        sys, inter = module.diamond_p1({'orientation': '111', 'nitrogen': '14N'})
        g_iso = np.trace(inter['zeeman']['matrix'][0]) / 3
        mu_b = scipy.constants.physical_constants['Bohr magneton'][0]
        frequency = g_iso * mu_b * 6.9156 / scipy.constants.h
        assert frequency == pytest.approx(193.797e9, abs=5e5)

    def test_the_basis_is_zeeman_hilb_without_approximation(self, recorded):
        bas = recorded['calls'][0]['spin_system']['bas']
        assert bas['formalism'] == 'zeeman-hilb'
        assert bas['approximation'] == 'none'

    def test_the_dipolar_part_of_the_hyperfine_is_10_9_mhz(self, recorded):
        """The docstring's number, recovered from the coupling `create()` stored."""
        stored = densify(recorded['calls'][0]['spin_system']['inter']['coupling']['matrix'][0][1])
        perp, perp_again, parallel = np.sort(np.linalg.eigvalsh((stored + stored.T) / 2) / (2 * np.pi))
        assert [perp, perp_again, parallel] == pytest.approx(HYPERFINE_EIGS_HZ, rel=1e-9)
        assert (parallel - perp) / 3 == pytest.approx(10.9e6, rel=1e-3)


class TestTheInitialAndDetectionStates:
    """`state(spin_system,'Lz','E')` in, `state(spin_system,'L+','E')` out."""

    def test_rho0_is_electron_lz_as_a_density_matrix(self, recorded):
        spin_system = recorded['calls'][0]['spin_system']
        rho0 = densify(recorded['calls'][0]['parameters']['rho0'])
        assert rho0.shape == (6, 6)
        assert np.allclose(rho0, densify(state(spin_system, 'Lz', 'E')), rtol=0, atol=1e-15)

    def test_the_coil_is_electron_l_plus(self, recorded):
        spin_system = recorded['calls'][0]['spin_system']
        coil = densify(recorded['calls'][0]['parameters']['coil'])
        assert np.allclose(coil, densify(state(spin_system, 'L+', 'E')), rtol=0, atol=1e-15)

    def test_rho0_is_no_longer_the_coil(self, recorded):
        """The old revision started from `L+`; the pulses now have to make the coherence."""
        rho0 = densify(recorded['calls'][0]['parameters']['rho0'])
        coil = densify(recorded['calls'][0]['parameters']['coil'])
        assert not np.allclose(rho0, coil)


class TestTheNormalisationAndThePlot:
    """`spectra=spectra/max(spectra(:,1))`, then four `plot_1d` calls on one axes."""

    def expected(self):
        static_max = np.max(np.abs(fake_answer(601, 0)))
        return [np.abs(fake_answer(601, rate)) / static_max for rate in RATES]

    def test_four_traces_are_plotted_in_rate_order(self, recorded):
        assert len(recorded['plotted']) == 4
        for plotted, expected in zip(recorded['plotted'], self.expected()):
            assert plotted == pytest.approx(expected, rel=1e-14)

    def test_the_normalisation_is_to_the_static_maximum(self, recorded):
        """The static trace peaks at one and the 37 kHz one at 4.7, as the fake answers were scaled."""
        assert np.max(recorded['plotted'][0]) == pytest.approx(1.0, rel=1e-14)
        assert np.max(recorded['plotted'][3]) == pytest.approx(4.7, rel=1e-14)

    def test_abs_not_real_is_plotted(self, recorded):
        """The fake answers are purely imaginary at their first point."""
        static_max = np.max(np.abs(fake_answer(601, 0)))
        assert recorded['plotted'][0][0] == pytest.approx(600 / static_max, rel=1e-14)
        assert np.all(recorded['plotted'][0] > 0)

    def test_the_static_maximum_is_interior(self, recorded):
        """The premise of the normalisation test: the maximum is at neither end."""
        static = np.abs(fake_answer(601, 0))
        assert np.argmax(static) == 300
        assert static[300] > 1.5 * max(static[0], static[-1])

    def test_all_four_lines_share_one_axes(self, recorded):
        """`hold on` needs no counterpart in matplotlib, and one figure is opened."""
        assert recorded['figures'] == 1
        assert len(recorded['lines']) == 4

    def test_the_legend(self, recorded):
        """`klegend({...},'Location','NorthEast')`; matplotlib's code for 'upper right' is 1."""
        assert recorded['legend'] == ['static', '10 kHz MAS', '25 kHz MAS', '37 kHz MAS']
        assert recorded['legend_loc'] == 1

    def test_the_legend_is_klegends(self, recorded):
        """klegend, not a bare legend: it sets a grey frame where matplotlib's default is white.

        Only the colour is asserted. klegend also sets alpha 0.25, but the legend's own framealpha
        (0.8 by default) wins, so the alpha read back is 0.8 either way.
        """
        assert recorded['legend_facecolor'][:3] == pytest.approx((0.784, 0.784, 0.784), abs=1e-3)

    def test_the_y_label(self, recorded):
        assert recorded['ylabel'] == 'echo intensity, a.u.'
