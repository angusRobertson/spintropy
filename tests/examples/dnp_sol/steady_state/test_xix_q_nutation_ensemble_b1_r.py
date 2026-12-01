"""Tests for examples/dnp_sol/steady_state/xix_q_nutation_ensemble_b1_r.py.

Three things in the ``.m`` move numbers, and each is pinned here against it:

- the six nutation frequencies are ``1e6*[6.8 9.6 13.5 17.5 25 36]``;
- the B1 Gauss-Legendre window is ``gaussleg(0.2*nu,1.2*nu,5)`` for every
  curve;
- the offsets are ``linspace(-64e6,-52e6,13)``, ascending.

The example is ``minutes`` tier in its own header but timed out in the corpus
run, so nothing here runs a propagation. ``create()``, ``basis()``, ``state()``
and ``powder()`` are replaced by recorders and the public entry point runs
otherwise untouched, which reaches every one of those numbers.

Ground truth: the B1 nodes, the distance ensemble, the offsets and the shot
spacings were printed by MATLAB R2026a from ``kernel/grids/gaussleg.m``
and the ``.m``'s own expressions, in a probe that builds no spin system. The
camera direction of ``view([-67 11])`` was measured in the same probe:
``campos-camtarget`` normalised is ``[-0.903593 -0.383552 0.190809]``.

The recording ``powder()`` returns ``(irr_powers/1e6)*(el_offs/1e6) + 1e6j``.
Gauss-Legendre quadrature is exact on a linear function, so the B1 average of
the real part is the window's midpoint times the offset, ``0.7*nu*offset`` for
``[0.2*nu, 1.2*nu]`` -- an identity that does not go through ``gaussleg`` at
all. The value does not depend on the distance, so the normalised distance
average leaves it unchanged, and the plotted curve must be
``-0.7*nu*offset`` in MHz^2.

The parity capture sits at the end of the helper ``_xix_field_profile_b1_r``,
where the generated MATLAB copy puts its own in ``xix_field_profile_b1_r``: the
entry point binds only the nutation frequencies, and ``offsets`` and ``dnp``
exist only inside the helper, whose argument ``nu`` is the one frequency of its
call. Both hooks keep the last of the six calls' values. A recording
``spinach_capture()`` checks each call against the same identity.

``TestTheCaptureFile`` runs the entry point once more, with ``create()``,
``basis()`` and ``state()`` real and through the real ``spinach_capture()`` and
its writer, and reads back the file the parity harness reads. There the
``powder()`` stub depends only on physical inputs, the call's B1 node, offsets
and shot spacing and the distance of the last ``create()`` input, so the file is
checked against values worked out by hand from the ``.m``: its last frequency
and repetition time, its offset axis, and B1 and distance averages that
Gauss-Legendre identities give without ``gaussleg()``.

Coverage: SCOPE31-PARTIAL -- the nutation-frequency sweep, the B1 window, the
offsets, the shot spacing, the plotted curve, the parity capture and the figure
set-up. No DNP physics is computed and ``xixdnp_steady`` is never called.
"""

from __future__ import annotations

import numpy as np
import pytest

import spintropy.examples.dnp_sol.steady_state.xix_q_nutation_ensemble_b1_r as module

# The .m's nutation frequencies (Hz) and shot repetition times (s)
NU = 1e6 * np.array([6.8, 9.6, 13.5, 17.5, 25, 36])
SRT = 1e-3 * np.array([0.051, 0.051, 0.102, 0.153, 0.153, 0.306])

# fmt: off
# MATLAB R2026a: [b1,wb1]=gaussleg(0.2*nu,1.2*nu,5), one row per nutation frequency, Hz
MATLAB_B1 = np.array([
    [ 1589603.651709283, 2511888.0860147011, 3948694.7673171302,
     5571305.2326828698, 7008111.9139852999, 7930396.3482907163],
    [2244146.3318248703, 3546194.9449619306, 5574627.9068006556,
     7865372.0931993462, 9893805.0550380684, 11195853.668175131],
    [3155830.7791287238,  4986836.641352715, 7839320.4939384209,
      11060679.50606158, 13913163.358647285, 15744169.220871277],
    [4090891.7507224195, 6464417.8684201855, 10162082.121772029,
     14337917.878227975, 18035582.131579813, 20409108.249277581],
    [5844131.0724605992, 9234882.6691716947, 14517260.173960039,
     20482739.826039962, 25765117.330828305, 29155868.927539401],
    [8415548.7443432622, 13298231.043607239, 20904854.650502458,
     29495145.349497549, 37101768.956392765, 41984451.255656734],
])

# MATLAB R2026a: [r,wr]=gaussleg(3.5,20,3), Angstrom
MATLAB_R = np.array([4.6456254293490664, 8.9451563904249358, 14.554843609575064, 18.854374570650933])

# MATLAB R2026a: srt - 2*parameters.nloops*parameters.pulse_dur, seconds
MATLAB_SHOT_SPACING = np.array([4.7543999999999997e-05, 4.7543999999999997e-05, 9.8543999999999997e-05,
                                0.00014954400000000002, 0.00014954400000000002, 0.00030254400000000002])
# fmt: on

# MATLAB R2026a: offsets=linspace(-64e6,-52e6,13), Hz
MATLAB_OFFSETS = -1e6 * np.arange(64, 51, -1)

# One powder() call per curve, per distance, per B1 node
CALLS_PER_CURVE = len(MATLAB_R) * MATLAB_B1.shape[1]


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
    """One run of the public entry point with the spin dynamics replaced.

    Records every `create()` input and every `powder()` parameter set, and
    captures the figure at `plt.show()`. The figure is closed before the tests
    read it; a closed Figure keeps its axes and lines.
    """
    import matplotlib.pyplot as plt

    seen: dict = {'inter': [], 'powder': [], 'capture': [], 'figure': None}

    def fake_create(sys, inter):
        seen['inter'].append({'coordinates': [np.array(xyz, dtype=float) for xyz in inter['coordinates']]})
        return {'sys': sys, 'inter': inter}

    def fake_basis(spin_system, bas):
        return spin_system

    def fake_state(spin_system, operator, spins):
        return (operator, spins)

    def fake_powder(spin_system, pulse_sequence, parameters, assumptions):
        el_offs = np.array(parameters['el_offs'], dtype=float)
        seen['powder'].append(
            {
                'irr_powers': float(parameters['irr_powers']),
                'el_offs': el_offs,
                'shot_spacing': float(parameters['shot_spacing']),
                'pulse_sequence': pulse_sequence,
                'assumptions': assumptions,
            }
        )
        return (parameters['irr_powers'] / 1e6) * (el_offs / 1e6) + 1e6j

    def fake_show(*args, **kwargs):
        seen['figure'] = plt.gcf()

    def fake_capture(**outputs):
        seen['capture'].append({name: np.array(value) for name, value in outputs.items()})

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, 'create', fake_create)
        mp.setattr(module, 'basis', fake_basis)
        mp.setattr(module, 'state', fake_state)
        mp.setattr(module, 'powder', fake_powder)
        mp.setattr(module, 'spinach_capture', fake_capture, raising=False)
        mp.setattr(plt, 'show', fake_show)
        try:
            module.xix_q_nutation_ensemble_b1_r()
        finally:
            plt.close('all')

    return seen


def _curve_calls(recorded, curve):
    """The powder() records belonging to one nutation frequency."""
    return recorded['powder'][curve * CALLS_PER_CURVE : (curve + 1) * CALLS_PER_CURVE]


def _lines(recorded):
    """(x, y, z) of every curve drawn, in drawing order."""
    ax = recorded['figure'].axes[0]
    return [tuple(np.asarray(v, dtype=float) for v in line.get_data_3d()) for line in ax.lines]


class TestTheNutationFrequencySweep:
    """`nu=1e6*[6.8 9.6 13.5 17.5 25 36]` and the matching shot repetition times."""

    def test_every_curve_runs_the_whole_ensemble(self, recorded):
        assert len(recorded['powder']) == len(NU) * CALLS_PER_CURVE
        assert len(recorded['inter']) == len(NU) * len(MATLAB_R)

    def test_six_curves_are_drawn(self, recorded):
        assert len(_lines(recorded)) == len(NU)

    def test_each_curve_is_drawn_at_its_nutation_frequency_in_mhz(self, recorded):
        """`plot3(nu*ones(1,numel(offsets))/1e6, ...)`."""
        for (x, _, _), nu in zip(_lines(recorded), NU):
            assert x == pytest.approx(np.full(len(MATLAB_OFFSETS), nu / 1e6), rel=1e-15)

    def test_the_shot_spacing_is_the_repetition_time_less_the_pulse_train(self, recorded):
        """`srt - 2*parameters.nloops*parameters.pulse_dur`, srt in seconds."""
        for curve, expected in enumerate(MATLAB_SHOT_SPACING):
            for call in _curve_calls(recorded, curve):
                assert call['shot_spacing'] == pytest.approx(expected, rel=1e-12)

    def test_the_distance_ensemble_is_the_same_for_every_curve(self, recorded):
        """`[r,wr]=gaussleg(3.5,20,3)`, the proton on z."""
        got = np.array([inter['coordinates'][1] for inter in recorded['inter']])
        z = np.tile(MATLAB_R, len(NU))
        expected = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
        assert got == pytest.approx(expected, rel=1e-13)


class TestTheB1Window:
    """`[b1,wb1]=gaussleg(0.2*nu,1.2*nu,5)` -- one proportional window per curve."""

    @pytest.mark.parametrize('curve', range(len(NU)))
    def test_the_b1_nodes_are_matlabs(self, recorded, curve):
        """The six nodes of every distance's B1 loop, against MATLAB's gaussleg."""
        powers = np.array([call['irr_powers'] for call in _curve_calls(recorded, curve)])
        expected = np.tile(MATLAB_B1[curve], len(MATLAB_R))
        assert powers == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize('curve', range(len(NU)))
    def test_the_window_is_centred_on_seven_tenths_of_nu(self, recorded, curve):
        """Gauss-Legendre nodes are symmetric about the midpoint of [a, b], so
        their mean is `0.7*nu` for `[0.2*nu, 1.2*nu]`, independently of the
        node values."""
        powers = np.array([call['irr_powers'] for call in _curve_calls(recorded, curve)][: MATLAB_B1.shape[1]])
        assert powers.mean() == pytest.approx(0.7 * NU[curve], rel=1e-13)


class TestTheOffsets:
    """`offsets=linspace(-64e6,-52e6,13)`, handed to powder() as `el_offs`."""

    def test_powder_receives_the_ascending_offsets(self, recorded):
        for call in recorded['powder']:
            assert call['el_offs'] == pytest.approx(MATLAB_OFFSETS, rel=1e-15)

    def test_every_curve_is_drawn_against_the_ascending_offsets_in_mhz(self, recorded):
        """`parameters.el_offs/1e6` on the y axis, in the `.m`'s order."""
        for _, y, _ in _lines(recorded):
            assert y == pytest.approx(MATLAB_OFFSETS / 1e6, rel=1e-15)


class TestThePlottedCurve:
    """The B1 and distance averages, then `-real(dnp)`."""

    def test_the_curve_is_minus_the_b1_midpoint_times_the_offset(self, recorded):
        """See the module docstring: exact quadrature on a linear function makes
        the B1 average `0.7*nu*offset`, the distance average leaves it, and the
        `.m` plots `-real(dnp)`. The `1e6j` would put an `abs()` six orders of
        magnitude off."""
        for (_, y, z), nu in zip(_lines(recorded), NU):
            assert z == pytest.approx(-0.7 * (nu / 1e6) * y, rel=1e-12)

    def test_the_sequence_and_assumptions_are_the_steady_state_xix_ones(self, recorded):
        from spintropy import xixdnp_steady

        for call in recorded['powder']:
            assert call['pulse_sequence'] is xixdnp_steady
            assert call['assumptions'] == 'esr'


class TestTheCapture:
    """The helper records the three declared keys once per nutation frequency."""

    def test_the_helper_records_once_per_nutation_frequency(self, recorded):
        assert len(recorded['capture']) == len(NU)

    def test_each_record_holds_exactly_the_declared_keys(self, recorded):
        for record in recorded['capture']:
            assert set(record) == {'nu', 'offsets', 'dnp'}

    def test_each_record_holds_its_own_call_s_frequency_so_the_last_is_36_mhz(self, recorded):
        captured_nu = [float(record['nu']) for record in recorded['capture']]
        np.testing.assert_allclose(captured_nu, NU, rtol=0, atol=0)
        assert recorded['capture'][-1]['nu'].shape == ()

    @pytest.mark.parametrize('curve', range(len(NU)))
    def test_the_offsets_are_the_ascending_linspace(self, recorded, curve):
        np.testing.assert_allclose(recorded['capture'][curve]['offsets'], MATLAB_OFFSETS, rtol=0, atol=0)

    @pytest.mark.parametrize('curve', range(len(NU)))
    def test_the_dnp_is_the_b1_and_distance_average(self, recorded, curve):
        """The module docstring's identity: the averaged real part is `0.7*nu*offset` in MHz^2,
        and the `1e6j` survives both averages."""
        dnp = recorded['capture'][curve]['dnp']
        assert dnp.shape == (len(MATLAB_OFFSETS),)
        expected = 0.7 * (NU[curve] / 1e6) * (MATLAB_OFFSETS / 1e6)
        np.testing.assert_allclose(np.real(dnp), expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose(np.imag(dnp), 1e6, rtol=1e-12, atol=0)


class TestTheFigure:
    """`kfigure(); hold on; kgrid;` and the labels, view and limits of the .m's figure set-up."""

    @pytest.fixture
    def ax(self, recorded):
        return recorded['figure'].axes[0]

    def test_one_3d_axes(self, recorded, ax):
        assert len(recorded['figure'].axes) == 1
        assert ax.name == '3d'

    def test_the_labels_are_the_m_ones(self, ax):
        assert ax.get_xlabel() == r'$\nu$ (MHz)'
        assert ax.get_ylabel() == r'$\Omega/2\pi$ (MHz)'
        assert ax.get_zlabel() == r'$\langle I_Z \rangle _{\infty}$'

    def test_the_limits_are_the_m_ones(self, ax):
        assert ax.get_xlim() == pytest.approx((0, 40))
        assert ax.get_ylim() == pytest.approx((-65, -50))
        assert ax.get_zlim() == pytest.approx((0, 1.2e-3))

    def test_the_view_is_matlabs_view_minus_67_11(self, ax):
        """MATLAB measures azimuth from the negative y axis and matplotlib from
        the positive x axis, so `view([-67 11])` is `azim=-157`. MATLAB put the
        camera at `[-0.903593 -0.383552 0.190809]`; its horizontal part points at
        -157 degrees. `azim=-67` looks from the other side of the y-z plane."""
        assert ax.elev == pytest.approx(11)
        assert ax.azim == pytest.approx(-157)
        assert np.degrees(np.arctan2(-0.383552, -0.903593)) == pytest.approx(-157, abs=1e-3)

    def test_there_is_no_legend(self, ax):
        """The `.m` draws no legend."""
        assert ax.get_legend() is None


# The file the real capture hook writes, against values worked out by hand from the .m

# The .m's main ends its lists with nu=36 MHz and srt=0.306 ms, so that call's values are the ones both
# hooks keep: the frequency in Hz, the repetition time in seconds
LAST_NU = 36e6
LAST_SRT = 0.306e-3

# The .m's offsets=linspace(-64e6,-52e6,13): a 1 MHz step from -64 MHz to -52 MHz, Hz
HAND_OFFSETS = 1e6 * np.arange(-64, -51)

# Gauss-Legendre quadrature integrates a linear function exactly, so the mean B1 over the .m's window
# gaussleg(0.2*nu,1.2*nu,5) is its midpoint, 0.7*nu, whatever the nodes, Hz
LAST_MEAN_B1 = 0.7 * LAST_NU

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
    function of physical inputs alone, never of a call count: ``STUB_BASELINE + srt_us +
    b1_MHz*offset_MHz*r + 1j*STUB_IMAG``, with srt recovered from the shot spacing as the .m forms it,
    b1 the call's ``irr_powers`` and r the distance of the last ``create()`` input. Returns the
    stored arrays by name, or an empty dict if no file was written.
    """
    import matplotlib.pyplot as plt

    import spintropy.kernel.utilities.spinach_capture as hook

    destination = tmp_path_factory.mktemp('capture') / 'capture.npz'
    latest: dict = {}
    real_create = module.create

    def remembering_create(sys, inter):
        latest['distance'] = float(inter['coordinates'][1][2])
        return real_create(sys, inter)

    def stub_powder(spin_system, pulse_sequence, parameters, assumptions):
        repetition_us = 1e6 * (parameters['shot_spacing'] + 2 * parameters['nloops'] * parameters['pulse_dur'])
        b1_mhz = parameters['irr_powers'] / 1e6
        offsets_mhz = np.asarray(parameters['el_offs']) / 1e6
        return STUB_BASELINE + repetition_us + b1_mhz * offsets_mhz * latest['distance'] + 1j * STUB_IMAG

    # Capture switched on into this run's own file, with an empty buffer and no exit flush armed
    plt.close('all')
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('SPINTROPY_CAPTURE', str(destination))
        patch.setattr(hook, '_BUFFER', {})
        patch.setattr(hook, '_REGISTERED', True)
        patch.setattr(module, 'create', remembering_create)
        patch.setattr(module, 'powder', stub_powder)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.xix_q_nutation_ensemble_b1_r()

        # The buffer written out as the exit flush would write it
        hook._flush()
        plt.close('all')

    # Whatever the writer left, read back by name
    if not destination.is_file():
        return {}
    with np.load(destination) as stored:
        return {name: stored[name] for name in stored.files}


class TestTheCaptureFile:
    """The file the parity harness reads holds the .m's last nutation curve, under the generated MATLAB copy's keys.

    The hook keeps the last call's values, as MATLAB's does, so whatever the example's loop does, the
    file must hold the call for the .m's last frequency and repetition time. Every expected value
    comes from the .m alone: that pair, the offset axis, and the B1 and distance averages by the
    Gauss-Legendre identities above.
    """

    def test_the_file_holds_the_three_keys_and_names_this_example(self, written):
        assert written, 'the entry point wrote no capture file'
        assert set(written) == {'spintropy_provenance', 'nu', 'offsets', 'dnp'}
        assert 'xix_q_nutation_ensemble_b1_r.py' in str(written['spintropy_provenance'])

    def test_nu_is_the_last_call_s_one_frequency_in_hz(self, written):
        assert written['nu'].size == 1
        np.testing.assert_allclose(written['nu'], LAST_NU, rtol=1e-15, atol=0)

    def test_the_offsets_are_the_m_s_axis(self, written):
        np.testing.assert_allclose(written['offsets'], HAND_OFFSETS, rtol=0, atol=1e-6)

    def test_the_dnp_is_the_last_call_s_complex_b1_and_distance_average(self, written):
        dnp = np.squeeze(written['dnp'])
        averaged = (LAST_MEAN_B1 / 1e6) * (HAND_OFFSETS / 1e6) * MEAN_DISTANCE
        expected = STUB_BASELINE + 1e6 * LAST_SRT + averaged + 1j * STUB_IMAG
        assert dnp.shape == HAND_OFFSETS.shape
        np.testing.assert_allclose(dnp, expected, rtol=1e-12, atol=0)
