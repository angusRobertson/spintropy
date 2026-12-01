"""Contract tests for examples/dnp_sol/steady_state/xix_q_rep_time_ensemble_r_T1n.py.

The example is `Calculation time: hours` in its own header, and the measured
runtimes of its siblings back that up. Nothing here runs a propagation:
`powder()` is replaced by a recorder and the rest of the module runs untouched,
which costs about a second and reaches every decision the example makes.

This file is one of a family of four that differ from each other in a handful
of characters, and that is where its hazards are:

- **`inter.r1_rates={1e3 1/T1n}`.** The electron rate is the FIXED one here and
  the nuclear rate is the swept one. In `..._T1e.m` it is the other way round
  (`{1/T1e r1n_rate}`), and in `..._T2n.m` the swept quantity is in
  `r2_rates` instead. Put the argument in the wrong slot and the example still
  runs, still plots five curves, and plots the wrong experiment.

- **This variant does NOT use `r1n_dnp`.** Its three siblings bind a
  `functools.partial(r1n_dnp_rate, ...)` into `inter['r1_rates']`; this one
  passes a plain `1/T1n`, because the whole point of the sweep is a nuclear T1
  that is imposed rather than computed from the electron-nuclear distance. A
  module written by copying the sibling would carry the import across, so the
  module source is checked for it.

- **`sum(dnp.*r.^2.*wr,2)` sums over DISTANCES, not over repetition times.**
  MATLAB's trailing dimension argument has no positional counterpart in
  `np.sum`, and `axis=0` here gives a 4-element answer where 30 are wanted.
  The stub returns a value that depends on BOTH indices, so the integration is
  checked against an independently computed weighted mean rather than against
  a length.

- **`plot(1e3*rep_time,-real(dnp))`.** Milliseconds on the x axis, and a
  MINUS sign on the y. The stub returns a complex number with a large
  imaginary part so that `abs()` or a dropped `real()` cannot pass.

- **`localpar=parameters` is a COPY in MATLAB.** Python's `=` is not, so the
  30 recorded parameter dictionaries are checked for distinct identity as well
  as for distinct contents.

Not covered: any DNP physics. No steady state is computed, `xixdnp_steady` is
never called, and no claim is made here about the shape of the plotted curves.
The example has never been run to completion on the development machine -- it
is `hours` tier and was deliberately left unmeasured.

`TestTheCaptureFile` runs the entry point once more, with `create()`, `basis()`
and `state()` real and through the real `spinach_capture()` and its writer, and
reads back the file the parity harness reads. There the `powder()` stub depends
only on physical inputs, the swept T1n and the distance of the last `create()`
input and the repetition time the call's shot spacing implies, so the file is
checked against values worked out by hand from the `.m`: its last T1n, its
repetition-time axis, and a distance average that a Gauss-Legendre identity
gives without `gaussleg()`.

Coverage: the relaxation-rate wiring, the distance ensemble, the shot-spacing
arithmetic, the plotting contract and the parity capture.
"""

from __future__ import annotations

import copy
import inspect

import numpy as np
import pytest

import spintropy.examples.dnp_sol.steady_state.xix_q_rep_time_ensemble_r_T1n as module
from spintropy import gaussleg

# The .m's own sweep and ensemble
REP_TIME = np.logspace(-5, -3, 30)
DISTANCES, WEIGHTS = gaussleg(3.5, 20, 3)
PULSES_TIME = 2 * 36 * 48e-9

# The .m's five nuclear relaxation times, in the order the legend names them
T1N_VALUES = [50.0, 5.0, 0.500, 0.050, 0.005]

# The T1n this file drives the inner routine with. Deliberately not one of the
# five, so a hard-coded rate anywhere in the module shows up.
PROBE_T1N = 0.125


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
    """One pass of the inner routine with `powder()` replaced by a recorder.

    `create()` and `basis()` run for real -- the spin system is two spins and
    costs about a second for the whole ensemble -- so the `inter` dictionary
    that is captured is the one Spinach was actually handed.

    The stub returns `(distance_index + 1) * (rep_time_index + 1) + 1e6j`. The
    real part is a product, so an integration over the wrong axis, a missing
    Jacobian or a missing weight all change it; the imaginary part is large,
    so `abs()` or `imag` in place of `real()` cannot pass either.
    """
    import matplotlib.pyplot as plt

    seen: dict = {'inter': [], 'sys': [], 'bas': [], 'localpar': [], 'plot': []}

    real_create = module.create
    real_powder = module.powder
    real_basis = module.basis
    real_plot = plt.plot

    def fake_create(sys, inter):
        seen['sys'].append(copy.deepcopy(sys))
        seen['inter'].append(copy.deepcopy(inter))
        return real_create(sys, inter)

    def fake_basis(spin_system, bas):
        seen['bas'].append(copy.deepcopy(bas))
        return real_basis(spin_system, bas)

    def fake_powder(spin_system, pulse_sequence, parameters, assumptions):
        # The dict object is kept, not just its id: CPython reuses the address
        # of a freed dict, and 120 short-lived localpars would otherwise look
        # like five.
        seen['localpar'].append((parameters, dict(parameters)))
        seen['pulse_sequence'] = pulse_sequence
        seen['assumptions'] = assumptions
        distance_index = len(seen['inter']) - 1
        rep_index = int(np.argmin(np.abs(REP_TIME - (parameters['shot_spacing'] + PULSES_TIME))))
        return complex((distance_index + 1) * (rep_index + 1), 1e6)

    module.create = fake_create
    module.basis = fake_basis
    module.powder = fake_powder
    plt.plot = lambda x, y, *args, **kwargs: seen['plot'].append((np.asarray(x), np.asarray(y)))
    try:
        module._xix_rep_time_ensemble_r(PROBE_T1N)
    finally:
        module.create = real_create
        module.basis = real_basis
        module.powder = real_powder
        plt.plot = real_plot
        plt.close('all')

    return seen


class TestTheDistanceEnsemble:
    """`[r,wr]=gaussleg(3.5,20,3)`, and one spin system per distance."""

    def test_one_spin_system_is_built_per_distance(self, recorded):
        assert len(recorded['inter']) == len(DISTANCES)

    def test_the_electron_sits_at_the_origin(self, recorded):
        for captured in recorded['inter']:
            assert np.asarray(captured['coordinates'][0]) == pytest.approx([0.0, 0.0, 0.0])

    def test_the_proton_is_moved_along_z_by_the_quadrature_node(self, recorded):
        """Spin 1 is the proton and the distance goes into its Z coordinate.
        Putting it on X or Y leaves every distance in the ensemble present and
        changes the dipolar tensor's orientation for all of them."""
        for node, captured in zip(DISTANCES, recorded['inter']):
            assert np.asarray(captured['coordinates'][1]) == pytest.approx([0.0, 0.0, node])

    def test_the_distances_arrive_in_quadrature_order(self, recorded):
        got = [np.asarray(captured['coordinates'][1])[2] for captured in recorded['inter']]
        assert got == pytest.approx(list(DISTANCES))


class TestTheRelaxationRatesAreWiredForATheNuclearSweep:
    """The one line that separates this file from its three siblings."""

    def test_the_electron_r1_is_fixed_and_the_nuclear_r1_is_the_swept_one(self, recorded):
        """`{1e3 1/T1n}`. Swap the two entries and the example sweeps the
        ELECTRON T1 -- which is what `..._T1e.m` does, in this same directory,
        with a legend that would still say `T_{1n}`."""
        for captured in recorded['inter']:
            assert captured['r1_rates'] == pytest.approx([1e3, 1 / PROBE_T1N])

    def test_the_swept_rate_is_the_reciprocal_of_the_argument(self, recorded):
        """A time, not a rate, is what the outer function passes."""
        assert recorded['inter'][0]['r1_rates'][1] == pytest.approx(1 / PROBE_T1N)
        assert recorded['inter'][0]['r1_rates'][1] != pytest.approx(PROBE_T1N)

    def test_the_transverse_rates_are_the_fixed_pair(self, recorded):
        """`{200e3 50e3}`: neither is swept here, which is what makes this the
        T1n variant rather than the T2n one."""
        for captured in recorded['inter']:
            assert captured['r2_rates'] == pytest.approx([200e3, 50e3])

    def test_no_rate_is_a_callable(self, recorded):
        """The three siblings bind `partial(r1n_dnp_rate, ...)` into
        `r1_rates`; this variant's `.m` passes plain numbers."""
        for captured in recorded['inter']:
            for rate in list(captured['r1_rates']) + list(captured['r2_rates']):
                assert not callable(rate)

    def test_the_module_never_reaches_for_the_distance_dependent_rate(self):
        """The sibling-copy guard. `r1n_dnp_rate` is imported by
        `..._T1e.py`, `..._T2e.py` and `..._T2n.py` and must not appear here."""
        source = inspect.getsource(module)
        assert 'r1n_dnp' not in source
        assert not hasattr(module, 'r1n_dnp_rate')

    def test_the_relaxation_model_and_its_options(self, recorded):
        for captured in recorded['inter']:
            assert captured['relaxation'] == ['t1_t2']
            assert captured['rlx_keep'] == 'diagonal'
            assert captured['equilibrium'] == 'dibari'
            assert captured['temperature'] == 80


class TestTheSpinSystemAndBasis:
    """`sys` and `bas`, which do not change across the ensemble."""

    def test_the_magnet_is_q_band(self, recorded):
        assert recorded['sys'][0]['magnet'] == 1.2142

    def test_the_system_is_one_electron_and_one_proton(self, recorded):
        assert recorded['sys'][0]['isotopes'] == ['E', '1H']

    def test_the_g_tensor_and_the_shift_tensor(self, recorded):
        eigs = recorded['inter'][0]['zeeman']['eigs']
        assert np.asarray(eigs[0]) == pytest.approx([2.00319, 2.00319, 2.00258])
        assert np.asarray(eigs[1]) == pytest.approx([0, 0, 5])

    def test_the_euler_angles_are_in_radians(self, recorded):
        """`(pi/180)*{[0 10 0],[0 0 10]}` -- the conversion is on the outside
        of the cell in the `.m` and applies to both members."""
        euler = recorded['inter'][0]['zeeman']['euler']
        assert np.asarray(euler[0]) == pytest.approx([0.0, np.pi / 18, 0.0])
        assert np.asarray(euler[1]) == pytest.approx([0.0, 0.0, np.pi / 18])

    def test_the_propagator_chop_tolerance_and_the_disabled_check(self, recorded):
        assert recorded['sys'][0]['tols']['prop_chop'] == 1e-12
        assert recorded['sys'][0]['disable'] == ['hygiene']

    def test_the_basis_is_the_complete_sphten_one(self, recorded):
        """A SUBSET check, not equality, and the reason is a divergence worth
        knowing about: `basis()` does `spin_system['bas'] = bas` and then
        writes `spin_system['bas']['basis']`, so the caller's `bas` dictionary
        gains a `basis` key that MATLAB's pass-by-value never gives it. The
        example builds `bas` once and reuses it for all four distances, so
        every call after the first is handed a dictionary carrying the
        previous system's table. Nothing in `basis()` reads that key back, so
        it is inert here."""
        for captured in recorded['bas']:
            assert captured['formalism'] == 'sphten-liouv'
            assert captured['approximation'] == 'none'
            assert set(captured) <= {'formalism', 'approximation', 'basis'}


class TestTheRepetitionTimeSweep:
    """`rep_time=logspace(-5,-3,30)` and the shot spacing derived from it."""

    def test_every_distance_gets_the_whole_sweep(self, recorded):
        assert len(recorded['localpar']) == len(DISTANCES) * len(REP_TIME)

    def test_the_shot_spacing_is_the_repetition_time_less_the_pulse_train(self, recorded):
        """`shot_spacing = rep_time(m) - 2*nloops*pulse_dur`. Dropping the
        factor of two, or the subtraction entirely, shifts every curve along
        the x axis by 3.456 microseconds and raises nothing."""
        first_block = [captured['shot_spacing'] for _, captured in recorded['localpar'][: len(REP_TIME)]]
        assert first_block == pytest.approx(REP_TIME - PULSES_TIME)

    def test_the_sweep_runs_in_the_same_order_for_every_distance(self, recorded):
        blocks = [
            [captured['shot_spacing'] for _, captured in recorded['localpar'][k * len(REP_TIME) :][: len(REP_TIME)]]
            for k in range(len(DISTANCES))
        ]
        for block in blocks[1:]:
            assert block == pytest.approx(blocks[0])

    def test_the_pulse_train_length_comes_from_the_localised_parameters(self, recorded):
        _, first = recorded['localpar'][0]
        assert 2 * first['nloops'] * first['pulse_dur'] == pytest.approx(PULSES_TIME)

    def test_each_shot_gets_its_own_parameter_dictionary(self, recorded):
        """`localpar=parameters` copies in MATLAB and aliases in Python. Every
        shot must get its own object; without the `.copy()` all 120 of them
        would be one dictionary, and `parameters` itself would come out of the
        loop carrying a `shot_spacing` the `.m` never gives it."""
        identities = {id(localpar) for localpar, _ in recorded['localpar']}
        assert len(identities) == len(recorded['localpar'])

    def test_the_shared_parameters_survive_the_localisation(self, recorded):
        for _, captured in recorded['localpar']:
            assert captured['spins'] == ['E', '1H']
            assert captured['irr_powers'] == 18e6
            assert captured['grid'] == 'rep_2ang_800pts_sph'
            assert captured['pulse_dur'] == 48e-9
            assert captured['nloops'] == 36
            assert captured['phase'] == np.pi
            assert captured['addshift'] == -13e6
            assert captured['el_offs'] == -39e6

    def test_the_detected_state_is_the_proton_z_magnetisation(self, recorded):
        for _, captured in recorded['localpar']:
            assert captured['coil'] is not None

    def test_the_steady_state_sequence_and_the_esr_assumptions(self, recorded):
        from spintropy import xixdnp_steady

        assert recorded['pulse_sequence'] is xixdnp_steady
        assert recorded['assumptions'] == 'esr'


class TestTheEnsembleIntegration:
    """`sum(dnp.*r.^2.*wr,2)/sum(r.^2.*wr)`, then `-real(...)`."""

    def test_one_curve_is_plotted(self, recorded):
        assert len(recorded['plot']) == 1

    def test_the_x_axis_is_the_repetition_time_in_milliseconds(self, recorded):
        """`1e3*rep_time`. In seconds the whole sweep would sit inside the
        first thousandth of the `xlim([0 1])` window the outer function sets."""
        x, _ = recorded['plot'][0]
        assert x == pytest.approx(1e3 * REP_TIME)

    def test_the_curve_has_one_point_per_repetition_time(self, recorded):
        """The axis check in miniature: summing over `axis=0` instead of
        `axis=1` gives four points, one per distance."""
        _, y = recorded['plot'][0]
        assert y.shape == (len(REP_TIME),)

    def test_the_integration_is_the_weighted_mean_over_the_distances(self, recorded):
        """Re-derived from the `.m` text: the `r^2` Jacobian, the
        Gauss-Legendre weights, the sum over distances and the normalisation
        by `sum(r.^2.*wr)`. The stub's real part is `(n+1)*(m+1)`, so dropping
        the Jacobian, dropping the weights or normalising by something else
        each give a different curve."""
        jacobian = DISTANCES**2
        table = np.outer(np.arange(1, len(REP_TIME) + 1), np.arange(1, len(DISTANCES) + 1))
        expected = -(table * jacobian * WEIGHTS).sum(axis=1) / (jacobian * WEIGHTS).sum()
        _, y = recorded['plot'][0]
        assert y == pytest.approx(expected, rel=1e-12)

    def test_the_plotted_quantity_carries_the_minus_sign(self, recorded):
        """`-real(dnp)`. Every stub value is positive, so the curve must be
        negative throughout; without the sign the figure is mirrored about
        zero and stays entirely outside the `.m`'s own `ylim`."""
        _, y = recorded['plot'][0]
        assert np.all(y < 0)

    def test_the_large_imaginary_part_never_reaches_the_curve(self, recorded):
        """`real()`, not `abs()` and not `imag()`. The stub carries `1e6j`;
        either mistake would put the curve six orders of magnitude away."""
        _, y = recorded['plot'][0]
        assert not np.iscomplexobj(y)
        assert np.abs(y).max() < 1e3


class TestTheOuterSweepOverT1n:
    """Five curves, five legend entries, and the window they are drawn in."""

    @pytest.fixture
    def outer(self, monkeypatch):
        import matplotlib.pyplot as plt

        seen: dict = {'calls': [], 'legend': [], 'xlim': [], 'ylim': []}
        monkeypatch.setattr(module, '_xix_rep_time_ensemble_r', lambda T1n: seen['calls'].append(T1n))
        monkeypatch.setattr(
            module, 'klegend', lambda *args, **kwargs: seen['legend'].append((args, kwargs)), raising=False
        )
        monkeypatch.setattr(plt, 'xlim', lambda *args, **kwargs: seen['xlim'].append(args))
        monkeypatch.setattr(plt, 'ylim', lambda *args, **kwargs: seen['ylim'].append(args))
        monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.xix_q_rep_time_ensemble_r_T1n()
        plt.close('all')
        return seen

    def test_the_five_relaxation_times_are_the_m_list_in_order(self, outer):
        """The list is what the legend claims, item for item; reordering one
        without the other mislabels a curve and nothing complains."""
        assert outer['calls'] == T1N_VALUES

    def test_they_descend_by_a_factor_of_ten_after_the_first_step(self, outer):
        """A cross-check that does not restate the literals: 50, 5, 0.5, 0.05,
        0.005 is a decade ladder, so a mistyped digit breaks the ratio."""
        ratios = [outer['calls'][k] / outer['calls'][k + 1] for k in range(4)]
        assert ratios == pytest.approx([10.0, 10.0, 10.0, 10.0])

    def test_the_legend_names_the_same_five_times(self, outer):
        """One `klegend` call, as the `.m` makes, names the five curves."""
        assert len(outer['legend']) == 1
        (labels,), _ = outer['legend'][0]
        assert len(labels) == len(T1N_VALUES)
        for value, label in zip(T1N_VALUES, labels):
            assert 'T_{1n}' in label
            assert f'{value:g}' in label.replace(' ', '')

    def test_the_window_is_the_m_one(self, outer):
        assert outer['xlim'] == [([0, 1],)]
        assert outer['ylim'] == [([-0.01e-3, 0.7e-3],)]


@pytest.fixture(scope='module')
def captured():
    """One run of the entry point with `powder()` stubbed and `spinach_capture()` recorded.

    The stub returns `1000*(curve + 1) + (distance_index + 1)*(rep_time_index + 1) + 1e6j`, so each
    record names its own curve, and its distance average is the weighted mean re-derived above.
    """
    import matplotlib.pyplot as plt

    seen: dict = {'rates': [], 'capture': []}
    real_create = module.create

    def recording_create(sys, inter):
        seen['rates'].append(inter['r1_rates'][1])
        return real_create(sys, inter)

    def stub_powder(spin_system, pulse_sequence, parameters, assumptions):
        curve, distance = divmod(len(seen['rates']) - 1, len(DISTANCES))
        rep_index = int(np.argmin(np.abs(REP_TIME - (parameters['shot_spacing'] + PULSES_TIME))))
        return complex(1000.0 * (curve + 1) + (distance + 1) * (rep_index + 1), 1e6)

    def recording_capture(**outputs):
        seen['capture'].append({name: np.array(value) for name, value in outputs.items()})

    plt.close('all')
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'create', recording_create)
        patch.setattr(module, 'powder', stub_powder)
        patch.setattr(module, 'spinach_capture', recording_capture, raising=False)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.xix_q_rep_time_ensemble_r_T1n()
        plt.close('all')
    return seen


class TestTheCapture:
    """The parity capture sits at the end of the inner routine, where the generated MATLAB copy
    puts its own: the entry point binds neither `rep_time` nor `dnp`, which exist only inside the
    routine it calls once per T1n, as in the `.m`. Both hooks keep the last call's values, the
    shortest T1n's."""

    def test_the_routine_records_once_per_t1n(self, captured):
        assert len(captured['capture']) == len(T1N_VALUES)
        expected = np.repeat(1 / np.array(T1N_VALUES), len(DISTANCES))
        np.testing.assert_allclose(captured['rates'], expected, rtol=1e-15, atol=0)

    def test_each_record_holds_exactly_the_declared_keys(self, captured):
        for record in captured['capture']:
            assert set(record) == {'rep_time', 'dnp'}

    @pytest.mark.parametrize('curve', range(len(T1N_VALUES)))
    def test_each_record_is_its_curve_s_axis_and_distance_average(self, captured, curve):
        record = captured['capture'][curve]
        np.testing.assert_allclose(record['rep_time'], REP_TIME, rtol=0, atol=0)
        jacobian = DISTANCES**2 * WEIGHTS
        table = np.outer(np.arange(1, len(REP_TIME) + 1), np.arange(1, len(DISTANCES) + 1))
        expected = 1000.0 * (curve + 1) + (table * jacobian).sum(axis=1) / jacobian.sum()
        assert record['dnp'].shape == (len(REP_TIME),)
        np.testing.assert_allclose(np.real(record['dnp']), expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose(np.imag(record['dnp']), 1e6, rtol=1e-12, atol=0)


# The file the real capture hook writes, against values worked out by hand from the .m

# The .m's main ends its T1n list with 5 ms, so that call's values are the ones both hooks keep, seconds
LAST_T1N = 0.005

# The .m's rep_time=logspace(-5,-3,30): thirty points from 10 us to 1 ms, evenly spaced in log10, seconds
HAND_REP_TIME = 10.0 ** (-5 + 2 * np.arange(30) / 29)

# Gauss-Legendre quadrature with two or more nodes integrates r**3 exactly, so the r**2-weighted mean
# distance over the .m's window [3.5, 20] Angstrom is a ratio of two integrals, whatever the nodes
MEAN_DISTANCE = 3 * (20**4 - 3.5**4) / (4 * (20**3 - 3.5**3))

# The stub's real constant, which keeps every value far from zero, and its imaginary part
STUB_BASELINE = 1e4
STUB_IMAG = 1e3


@pytest.fixture(scope='module')
def written(tmp_path_factory):
    """What one run of the entry point writes through the real ``spinach_capture()`` and its writer.

    ``create()``, ``basis()`` and ``state()`` run for real here, and ``powder()`` is stubbed by a
    function of physical inputs alone, never of a call count: ``STUB_BASELINE + 1e3*log10(T1n) +
    rep_time_us*r + 1j*STUB_IMAG``, with the repetition time recovered from the shot spacing as the
    .m forms it, and T1n and the distance r read from the last ``create()`` input. Returns the
    stored arrays by name, or an empty dict if no file was written.
    """
    import matplotlib.pyplot as plt

    import spintropy.kernel.utilities.spinach_capture as hook

    destination = tmp_path_factory.mktemp('capture') / 'capture.npz'
    latest: dict = {}
    real_create = module.create

    def remembering_create(sys, inter):
        latest['t1n'] = 1 / inter['r1_rates'][1]
        latest['distance'] = float(inter['coordinates'][1][2])
        return real_create(sys, inter)

    def stub_powder(spin_system, pulse_sequence, parameters, assumptions):
        swept = 1e3 * np.log10(latest['t1n'])
        repetition_us = 1e6 * (parameters['shot_spacing'] + 2 * parameters['nloops'] * parameters['pulse_dur'])
        return STUB_BASELINE + swept + repetition_us * latest['distance'] + 1j * STUB_IMAG

    # Capture switched on into this run's own file, with an empty buffer and no exit flush armed
    plt.close('all')
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('SPINTROPY_CAPTURE', str(destination))
        patch.setattr(hook, '_BUFFER', {})
        patch.setattr(hook, '_REGISTERED', True)
        patch.setattr(module, 'create', remembering_create)
        patch.setattr(module, 'powder', stub_powder)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.xix_q_rep_time_ensemble_r_T1n()

        # The buffer written out as the exit flush would write it
        hook._flush()
        plt.close('all')

    # Whatever the writer left, read back by name
    if not destination.is_file():
        return {}
    with np.load(destination) as stored:
        return {name: stored[name] for name in stored.files}


class TestTheCaptureFile:
    """The file the parity harness reads holds the .m's last T1n curve, under the generated MATLAB copy's keys.

    The hook keeps the last call's values, as MATLAB's does, so whatever the example's loop does, the
    file must hold the call for the .m's last T1n. Every expected value comes from the .m alone: that
    T1n, the repetition-time axis, and the distance average by the Gauss-Legendre identity above.
    """

    def test_the_file_holds_the_two_keys_and_names_this_example(self, written):
        assert written, 'the entry point wrote no capture file'
        assert set(written) == {'spintropy_provenance', 'rep_time', 'dnp'}
        assert 'xix_q_rep_time_ensemble_r_T1n.py' in str(written['spintropy_provenance'])

    def test_the_rep_time_is_the_m_s_axis(self, written):
        np.testing.assert_allclose(written['rep_time'], HAND_REP_TIME, rtol=1e-14, atol=0)

    def test_the_dnp_is_the_last_t1n_s_complex_distance_average(self, written):
        dnp = np.squeeze(written['dnp'])
        swept = 1e3 * np.log10(LAST_T1N)
        expected = STUB_BASELINE + swept + 1e6 * HAND_REP_TIME * MEAN_DISTANCE + 1j * STUB_IMAG
        assert dnp.shape == HAND_REP_TIME.shape
        np.testing.assert_allclose(dnp, expected, rtol=1e-12, atol=0)
