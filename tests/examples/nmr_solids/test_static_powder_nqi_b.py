"""Contract tests for examples/nmr_solids/static_powder_nqi_b.py.

The example itself is a 163842-orientation powder average and takes **398 s of
compute on three cores**, so nothing here runs it. What is tested is everything
the example decides BEFORE `powder()` is called -- which is where every one of
its transcription hazards lives -- by replacing `powder` with a recorder and
letting the rest of the module run untouched.

The hazards, and why each check fails if the example is wrong:

- **`state(spin_system,{'L+'},{1})` is a ONE-BASED spin index.** The three
  sites carry different weights (40, 32, 28) and different quadrupolar
  tensors, so pairing a weight with the wrong site changes the spectrum and
  raises nothing. The test projects `rho0` onto three independently built
  single-spin states and asserts which weight landed on which site; it also
  asserts that spin index 3 is out of range, which is what a literal
  transcription of `{3}` would have asked for.

- **The weight order and the tensor order have to agree.** Site 0 gets both
  the largest weight and the largest quadrupolar coupling. Reversing either
  list alone leaves all three weights present, all three tensors present and
  every shape intact.

- **The quadrupolar tensors are traceless by construction.** `-(a+b)` is the
  third eigenvalue in the `.m`; a dropped sign or a mistyped digit shows up as
  a nonzero trace long before it shows up in a lineshape.

- **`real()` is applied before plotting, not at the plot call.** `nqi_a.m`
  does the opposite, and the two examples sit in the same directory. The array
  handed to `plot_1d` is asserted to be real-dtype.

- **`ylim([-10 1000])` is part of the figure, not decoration.** The pattern's
  central transition runs off the top of that window on purpose; dropping the
  call changes what the example shows.

- **The parity capture records `spec` under the `.m`'s own name.** The MATLAB
  capture records the variable of that name, so a different name, or a
  different array under it, gives a comparison of nothing or of the wrong
  thing. `spinach_capture` is replaced by a recorder, and the array it is
  handed is asserted to be the plotted spectrum.

Differential check against MATLAB R2025b: the `.m` was run off the MATLAB
Spinach source with its grid reduced to `rep_2ang_100pts_sph` and a dump
inserted immediately before `% Simulation` -- every setup line above that
point byte-identical to upstream. `rho0` agreed to `absdiff 1.421e-14`, `coil`
to `4.441e-16`, the 10x3 basis table was `array_equal`, and the stored Zeeman
matrix to `absdiff 0.0`. The numeric literals below come from that run.

Coverage: the spin indexing, the weight-to-site pairing, the sequence
parameters, the plotting contract and the parity capture. No lineshape is
asserted.
"""

from __future__ import annotations

import numpy as np
import pytest

import spintropy.examples.nmr_solids.static_powder_nqi_b as module
from spintropy import acquire, state

# The .m's quadrupolar eigenvalue pairs, in kHz, site by site
QUADRUPOLAR_PAIRS_KHZ = [(13.7569, 1.6424), (4.0779, 4.5179), (1.5885, 0.9449)]

# The .m's rho0 weights, site by site
SITE_WEIGHTS = [40.0, 32.0, 28.0]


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
    """Run the example with `powder()` and `spinach_capture()` replaced by recorders.

    Everything else -- `create`, `basis`, the three `state` calls, the
    apodisation, the Fourier transform and the plotting -- runs for real. The
    FID handed back is `arange`, which is deliberately NOT symmetric: a real
    spectrum out of `fft` of a symmetric input would hide a missing `real()`.
    """
    import matplotlib.pyplot as plt

    seen: dict = {'ylim': [], 'apodisation': [], 'plot_1d': [], 'capture': []}

    real_apodisation = module.apodisation
    real_plot_1d = module.plot_1d

    def fake_powder(spin_system, pulse_sequence, parameters, assumptions):
        seen['spin_system'] = spin_system
        seen['pulse_sequence'] = pulse_sequence
        seen['parameters'] = dict(parameters)
        seen['assumptions'] = assumptions
        return np.arange(parameters['npoints'], dtype=complex) + 1.0

    def fake_apodisation(spin_system, fid, window):
        seen['apodisation'].append(window)
        return real_apodisation(spin_system, fid, window)

    def fake_plot_1d(spin_system, spectrum, parameters, *args, **kwargs):
        seen['plot_1d'].append(np.asarray(spectrum))
        return real_plot_1d(spin_system, spectrum, parameters, *args, **kwargs)

    # The recorders and a silent show(); the capture's goes on even where the module lacks the call
    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'powder', fake_powder)
    patch.setattr(module, 'apodisation', fake_apodisation)
    patch.setattr(module, 'plot_1d', fake_plot_1d)
    patch.setattr(module, 'spinach_capture', lambda **outputs: seen['capture'].append(outputs), raising=False)
    patch.setattr(plt, 'ylim', lambda *args, **kwargs: seen['ylim'].append(args))
    patch.setattr(plt, 'show', lambda *args, **kwargs: None)
    try:
        module.static_powder_nqi_b()
    finally:
        patch.undo()
        plt.close('all')

    return seen


class TestWhatPowderIsAskedToDo:
    """`fid=powder(spin_system,@acquire,parameters,'nmr')`."""

    def test_the_pulse_sequence_is_acquire(self, recorded):
        assert recorded['pulse_sequence'] is acquire

    def test_the_assumptions_are_nmr(self, recorded):
        assert recorded['assumptions'] == 'nmr'

    def test_the_grid_is_the_large_icosahedral_one(self, recorded):
        """163842 points is the whole cost of this example; a smaller grid
        would still produce a plausible-looking pattern."""
        assert recorded['parameters']['grid'] == 'icos_2ang_163842pts'

    @pytest.mark.parametrize(
        ('key', 'value'),
        [
            ('spins', ['79Br']),
            ('decouple', []),
            ('axis_units', 'Hz'),
            ('invert_axis', 1),
            ('offset', 6034.96),
            ('sweep', 1e5),
            ('npoints', 1024),
            ('zerofill', 4096),
        ],
    )
    def test_the_sequence_parameters_are_the_m_literals(self, recorded, key, value):
        assert recorded['parameters'][key] == value

    def test_no_parameter_was_invented(self, recorded):
        """The `.m` sets exactly these eleven fields. An extra one -- a
        `verbose` copied over from `static_powder_nqi_a.m`, say -- changes what
        the run reports and is not in the source."""
        assert set(recorded['parameters']) == {
            'grid',
            'spins',
            'decouple',
            'axis_units',
            'invert_axis',
            'offset',
            'sweep',
            'npoints',
            'zerofill',
            'rho0',
            'coil',
        }


class TestTheThreeSitesAreIndexedFromZero:
    """`{1},{2},{3}` in MATLAB are spins 0, 1 and 2 here."""

    def test_a_one_based_index_would_be_out_of_range(self, recorded):
        """The premise. Transcribing `{3}` literally asks for a fourth spin in
        a three-spin system, and `state()` refuses -- so the failure mode this
        class guards against is the SILENT one: `{1},{2},{3}` read as
        `[1],[2],[3]` would drop site 0 and blow up on site 2, whereas
        `[0],[1],[2]` in the wrong ORDER does neither."""
        with pytest.raises(Exception):
            state(recorded['spin_system'], ['L+'], [3])

    @pytest.mark.parametrize(('site', 'weight'), list(enumerate(SITE_WEIGHTS)))
    def test_each_site_carries_its_own_weight(self, recorded, site, weight):
        """`rho0` is projected onto an independently built single-spin `L+`
        state, so this reads the coefficient off the state vector rather than
        trusting the expression that built it. Permute the weights and the
        three numbers come back attached to the wrong sites."""
        single = densify(state(recorded['spin_system'], ['L+'], [site])).ravel()
        rho0 = densify(recorded['parameters']['rho0']).ravel()
        rows = np.nonzero(np.abs(single) > 1e-9)[0]
        assert rows.size > 0
        assert rho0[rows] / single[rows] == pytest.approx(weight, rel=1e-12)

    def test_the_three_sites_occupy_disjoint_basis_rows(self, recorded):
        """The premise behind the projection: if two sites shared a row the
        coefficients would add and the test above would be reading a sum."""
        rows = [
            set(np.nonzero(np.abs(densify(state(recorded['spin_system'], ['L+'], [site])).ravel()) > 1e-9)[0].tolist())
            for site in range(3)
        ]
        assert rows[0].isdisjoint(rows[1])
        assert rows[0].isdisjoint(rows[2])
        assert rows[1].isdisjoint(rows[2])

    def test_the_coil_is_the_unweighted_sum_over_the_isotope(self, recorded):
        """`state(spin_system,'L+','79Br')` -- the isotope form, so all three
        sites enter with weight one. Using the weighted `rho0` here instead
        would scale the spectrum and preserve its shape."""
        coil = densify(recorded['parameters']['coil']).ravel()
        expected = sum(densify(state(recorded['spin_system'], ['L+'], [site])).ravel() for site in range(3))
        assert coil == pytest.approx(expected, abs=1e-12)


class TestTheQuadrupolarTensors:
    """`1e3*diag([a b -(a+b)])`, one per site, in Hz on the way in."""

    @pytest.mark.parametrize(('site', 'pair'), list(enumerate(QUADRUPOLAR_PAIRS_KHZ)))
    def test_each_tensor_matches_the_m_literals_in_hz(self, recorded, site, pair):
        """`create()` stores couplings in rad/s, so the stored matrix divided
        by 2*pi must come back as the `.m`'s own `1e3*diag([...])`."""
        stored = densify(recorded['spin_system']['inter']['coupling']['matrix'][site][site])
        first, second = pair
        expected = 1e3 * np.diag([first, second, -(first + second)])
        assert stored / (2 * np.pi) == pytest.approx(expected, rel=1e-12, abs=1e-6)

    @pytest.mark.parametrize('site', [0, 1, 2])
    def test_each_tensor_is_diagonal_and_traceless(self, recorded, site):
        stored = densify(recorded['spin_system']['inter']['coupling']['matrix'][site][site])
        assert np.abs(stored - np.diag(np.diag(stored))).max() == pytest.approx(0.0, abs=1e-9)
        assert np.trace(stored) == pytest.approx(0.0, abs=1e-6)

    def test_the_largest_weight_sits_on_the_largest_coupling(self, recorded):
        """The pairing the whole example turns on: three tensors and three
        weights, both in descending order in the `.m`. Reverse either list and
        the three numbers are all still there."""
        spans = [
            np.ptp(np.diag(densify(recorded['spin_system']['inter']['coupling']['matrix'][site][site])))
            for site in range(3)
        ]
        assert spans[0] > spans[1] > spans[2]
        assert SITE_WEIGHTS[0] > SITE_WEIGHTS[1] > SITE_WEIGHTS[2]

    def test_all_three_sites_share_one_chemical_shift(self, recorded):
        """`{60.0933 60.0933 60.0933}`: the sites differ in their electric
        field gradient alone, which is the point the header makes."""
        offsets = [densify(m)[0, 0] for m in recorded['spin_system']['inter']['zeeman']['matrix']]
        assert offsets == pytest.approx([offsets[0]] * 3, rel=1e-15)


class TestTheHousekeeping:
    """`sys`, `bas` and the pieces `create()` and `basis()` were handed."""

    def test_trajectory_level_analysis_is_disabled(self, recorded):
        assert recorded['spin_system']['sys']['disable'] == ['trajlevel']

    def test_the_basis_is_ik_zero_at_level_one_with_positive_projections(self, recorded):
        basis_settings = recorded['spin_system']['bas']
        assert basis_settings['formalism'] == 'sphten-liouv'
        assert basis_settings['approximation'] == 'IK-0'
        assert basis_settings['inter_level'] == 1
        assert basis_settings['projections'] == [1]

    def test_that_basis_is_ten_states_wide(self, recorded):
        """One unit state plus three single-quantum terms per spin-3/2 site.
        MATLAB R2025b reports the same 10, and the 10x3 basis table compared
        `array_equal` against it."""
        assert densify(recorded['spin_system']['bas']['basis']).shape == (10, 3)

    def test_there_are_three_bromine_79_spins(self, recorded):
        assert recorded['spin_system']['comp']['isotopes'] == ['79Br', '79Br', '79Br']


class TestTheProcessingAndThePlot:
    """Apodisation, transform, and the two lines that make the figure."""

    def test_the_apodisation_is_a_six_hertz_exponential(self, recorded):
        assert recorded['apodisation'] == [[['exp', 6]]]

    def test_the_plotted_array_is_real_valued(self, recorded):
        """`spec=real(fftshift(fft(...)))` -- the `real()` is inside the
        assignment here, where `static_powder_nqi_a.m` leaves it to the plot
        call. Handing `plot_1d` a complex array is a different example."""
        (plotted,) = recorded['plot_1d']
        assert not np.iscomplexobj(plotted)

    def test_the_plotted_array_is_the_zerofilled_length(self, recorded):
        (plotted,) = recorded['plot_1d']
        assert plotted.shape == (4096,)

    def test_the_transform_is_the_shifted_real_part_of_the_padded_fid(self, recorded):
        """Re-derived from the `.m` text rather than read off the module, so a
        dropped `fftshift` or a zero-fill taken from `npoints` fails here."""
        fid = module.apodisation(
            recorded['spin_system'],
            np.arange(recorded['parameters']['npoints'], dtype=complex) + 1.0,
            [['exp', 6]],
        )
        expected = np.real(np.fft.fftshift(np.fft.fft(fid, 4096)))
        (plotted,) = recorded['plot_1d']
        assert plotted == pytest.approx(expected, rel=1e-12, abs=1e-12)

    def test_the_vertical_window_is_the_m_one(self, recorded):
        """`ylim([-10 1000])`. The central transition leaves the top of this
        window deliberately."""
        assert recorded['ylim'] == [([-10, 1000],)]


class TestTheParityCapture:
    """`spinach_capture` records the plotted spectrum under the `.m`'s name, `spec`.

    The MATLAB capture records the variable of the same name, so the two line
    up key for key.
    """

    def test_one_call_with_the_m_name(self, recorded):
        assert len(recorded['capture']) == 1
        assert set(recorded['capture'][0]) == {'spec'}

    def test_the_recorded_spectrum_is_the_plotted_one(self, recorded):
        """The real, zero-filled spectrum, so the test above that re-derives the
        transform from the `.m` text covers the recorded array too."""
        captured = np.asarray(recorded['capture'][0]['spec'])
        (plotted,) = recorded['plot_1d']
        assert captured.dtype.kind == 'f'
        assert captured.shape == (4096,)
        np.testing.assert_array_equal(captured, plotted)


# The spectrum the .m makes of a FID whose first two points are 1 and whose
# others are 0, worked out by hand from apodisation.m and the transform:
# apodisation halves the first point and multiplies point n (of N = 1024) by
# exp(-6*n/(N - 1)), so the apodised FID is 1/2 at n = 0 and exp(-6/1023) at
# n = 1. The Fourier transform zero-filled to M = 4096 points is then
# 1/2 + exp(-6/1023)*exp(-2*pi*i*k/M) at frequency k, and fftshift moves
# frequency k + M/2 to position k, where cos(2*pi*(k + M/2)/M) is
# -cos(2*pi*k/M). The real part at position j is therefore
# 1/2 - exp(-6/1023)*cos(2*pi*j/M)
HAND_POSITIONS = np.arange(4096)
HAND_SPECTRUM = 0.5 - np.exp(-6.0 / 1023.0) * np.cos(2.0 * np.pi * HAND_POSITIONS / 4096.0)


@pytest.fixture(scope='module')
def hand_recorded():
    """Run the example with `powder()` handing back the two-point FID, and record the capture.

    Only `powder`, `spinach_capture` and `plt.show` are replaced: the
    apodisation and the transform run as the module has them.
    """
    import matplotlib.pyplot as plt

    # What the capture is handed
    seen: dict = {'capture': []}

    # A FID of 1, 1, then zeros, at the length the parameters ask for
    def two_point_powder(spin_system, pulse_sequence, parameters, assumptions):
        fid = np.zeros(parameters['npoints'], dtype=complex)
        fid[:2] = 1.0
        return fid

    # The recorders and a silent show(); the capture's goes on even where the module lacks the call
    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'powder', two_point_powder)
    patch.setattr(module, 'spinach_capture', lambda **outputs: seen['capture'].append(outputs), raising=False)
    patch.setattr(plt, 'show', lambda *args, **kwargs: None)
    try:
        module.static_powder_nqi_b()
    finally:
        patch.undo()
        plt.close('all')

    return seen


class TestTheCapturedSpectrumTakesAHandDerivedValue:
    """`spec` for a two-point FID, from the `.m`'s first-point halving, window, zero-fill and shift."""

    def test_the_captured_spec_is_the_hand_derived_spectrum(self, hand_recorded):
        assert len(hand_recorded['capture']) == 1
        captured = np.asarray(hand_recorded['capture'][0]['spec'])
        assert captured.dtype.kind == 'f'
        assert captured.shape == HAND_SPECTRUM.shape
        np.testing.assert_allclose(captured, HAND_SPECTRUM, rtol=0, atol=1e-14)
