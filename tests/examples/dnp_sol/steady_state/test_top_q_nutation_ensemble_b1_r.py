"""Tests for examples/dnp_sol/steady_state/top_q_nutation_ensemble_b1_r.py.

Two properties of the ``.m`` are what these tests pin:

- **The B1 window.** The ``.m`` has ``nu=1e6*[6.8 9.6 13.5 17.5 25 36]`` in Hz and
  one proportional window, ``[b1,wb1]=gaussleg(0.2*nu,1.2*nu,5)``. An older ``.m``
  had a two-branch window with ``nu`` in MHz, ``gaussleg(1e6,(nu+2)*1e6,5)`` for
  ``nu == 6.8`` and ``gaussleg((nu-8)*1e6,(nu+2)*1e6,5)`` otherwise. The unit and
  the window go together: with ``nu`` in Hz, ``nu == 6.8`` never fires.
- **The parity capture.** The generated MATLAB copy captures ``nu`` at the end of
  the local function ``top_field_profile_b1_r``, where it is the helper's argument
  in Hz. So the capture sits at the end of ``_top_field_profile_b1_r`` and records
  ``nu``, ``offsets`` and ``dnp``, the keys the parity capture list declares; in
  the driver the only declared key in scope would be the leftover loop scalar.

The example is in the minutes tier, so no propagation is run. ``powder()`` is
replaced by a recorder and ``spinach_capture()`` by a list; ``create()``, ``basis()``,
``state()`` and ``gaussleg()`` run for real.

Ground truth:

- ``B1_NODES`` were measured in MATLAB R2026a by running
  ``gaussleg(0.2*nu,1.2*nu,5)`` from MATLAB Spinach's ``kernel/grids`` for each
  of the six ``nu`` of the ``.m``.
- The B1 average is checked against an identity rather than against ``gaussleg``:
  six Gauss-Legendre points integrate a polynomial of degree 11 or less exactly, so
  the weighted mean of ``b1**2`` over ``[a, b]`` is ``(b**3 - a**3) / (3 * (b - a))``.
- ``MATLAB_CAMERA`` was measured in MATLAB R2026a with plain axes set up as the
  ``.m`` sets them (``hold on``, ``view([-67 11])``, the three limits,
  perspective), no Spinach call: ``(campos-camtarget)./daspect``, normalised. It is
  the camera the example's ``view_init`` has to reproduce.

Coverage: SCOPE31-PARTIAL -- the nutation sweep and its units, the B1 window, the
B1 and distance averages, the capture, and the figure. No DNP physics is computed
here; ``topdnp_steady`` is never called.
"""

from __future__ import annotations

import numpy as np
import pytest

import spintropy.examples.dnp_sol.steady_state.top_q_nutation_ensemble_b1_r as module
from spintropy import topdnp_steady

# Nutation frequencies, Hz, as in the .m
NU = 1e6 * np.array([6.8, 9.6, 13.5, 17.5, 25, 36])

# Microwave resonance offsets, Hz, as in the .m
OFFSETS = np.linspace(88e6, 97e6, 10)

# Distance ensemble size: gaussleg(3.5,20,3) returns n+1 = 4 points
N_DISTANCES = 4

# B1 ensemble size: gaussleg(...,5) returns n+1 = 6 points
N_B1 = 6

# fmt: off
# MATLAB R2026a: [b1,wb1]=gaussleg(0.2*nu,1.2*nu,5) for each nu of the .m, Hz
B1_NODES = {
    6.8e6:  [1589603.651709283,  2511888.0860147011, 3948694.7673171302,
             5571305.2326828698, 7008111.9139852999, 7930396.3482907163],
    9.6e6:  [2244146.3318248703, 3546194.9449619306, 5574627.9068006556,
             7865372.0931993462, 9893805.0550380684, 11195853.668175131],
    13.5e6: [3155830.7791287238, 4986836.641352715,  7839320.4939384209,
             11060679.50606158,  13913163.358647285, 15744169.220871277],
    17.5e6: [4090891.7507224195, 6464417.8684201855, 10162082.121772029,
             14337917.878227975, 18035582.131579813, 20409108.249277581],
    25e6:   [5844131.0724605992, 9234882.6691716947, 14517260.173960039,
             20482739.826039962, 25765117.330828305, 29155868.927539401],
    36e6:   [8415548.7443432622, 13298231.043607239, 20904854.650502458,
             29495145.349497549, 37101768.956392765, 41984451.255656734],
}

# MATLAB R2026a: the older .m's window for nu=6.8, gaussleg(1e6,(6.8+2)*1e6,5), Hz
OLD_B1_NODES_6_8 = [1263368.8946077069, 2321283.3927815687, 3969385.1742755319,
                    5830614.8257244676, 7478716.6072184313, 8536631.1053922921]
# fmt: on

# MATLAB R2026a: the camera direction after the .m's figure set-up on this example's limits and
# projection, (campos-camtarget)./daspect normalised, printed to six decimals
MATLAB_CAMERA = np.array([-0.903593, -0.383552, 0.190809])

# Imaginary part the powder stub returns, so a dropped real() cannot pass
IMAG = 1e3


def _stub_value(parameters):
    """What the powder stub returns: (b1 in MHz)**2 + offsets in MHz + i*IMAG."""
    b1_mhz = parameters['irr_powers'] / 1e6
    return b1_mhz**2 + np.asarray(parameters['el_offs']) / 1e6 + 1j * IMAG


def _expected_dnp(nu):
    """The B1- and distance-averaged stub value, from the Gauss-Legendre identity."""
    a, b = 0.2 * nu / 1e6, 1.2 * nu / 1e6
    return (b**3 - a**3) / (3 * (b - a)) + OFFSETS / 1e6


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
    """One run of the example with powder() and spinach_capture() replaced by recorders."""
    import matplotlib.pyplot as plt

    seen: dict = {'powder': [], 'capture': []}

    def fake_powder(spin_system, pulse_sequence, parameters, assumptions):
        seen['powder'].append(
            {
                'irr_powers': float(parameters['irr_powers']),
                'el_offs': np.array(parameters['el_offs'], dtype=float),
                'grid': parameters['grid'],
                'pulse_sequence': pulse_sequence,
                'assumptions': assumptions,
            }
        )
        return _stub_value(parameters)

    def fake_capture(**outputs):
        seen['capture'].append({name: np.array(value) for name, value in outputs.items()})

    plt.close('all')
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, 'powder', fake_powder)
        mp.setattr(module, 'spinach_capture', fake_capture)
        mp.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.top_q_nutation_ensemble_b1_r()
        fig = plt.gcf()
        ax = fig.axes[0]
        seen['lines'] = [line.get_data_3d() for line in ax.lines]
        seen['legend'] = ax.get_legend()
        seen['labels'] = (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel())
        seen['limits'] = (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())
        seen['view'] = (ax.elev, ax.azim)
        plt.close('all')

    return seen


class TestTheNutationSweep:
    """The .m's nu and its plotting loop: six curves, nu in Hz, one helper call each."""

    def test_the_helper_runs_once_per_nutation_frequency_in_hz(self, recorded):
        captured_nu = [float(call['nu']) for call in recorded['capture']]
        np.testing.assert_allclose(captured_nu, NU, rtol=1e-15, atol=0)

    def test_every_curve_runs_the_full_distance_and_b1_ensemble(self, recorded):
        assert len(recorded['powder']) == len(NU) * N_DISTANCES * N_B1

    def test_powder_is_handed_the_topdnp_steady_experiment(self, recorded):
        for call in recorded['powder']:
            assert call['pulse_sequence'] is topdnp_steady
            assert call['assumptions'] == 'esr'
            assert call['grid'] == 'rep_2ang_800pts_sph'


class TestTheB1Window:
    """The .m's [b1,wb1]=gaussleg(0.2*nu,1.2*nu,5), with no special case at 6.8 MHz."""

    @pytest.mark.parametrize('curve', range(len(NU)))
    def test_the_b1_nodes_are_matlabs(self, recorded, curve):
        nu = NU[curve]
        per_curve = N_DISTANCES * N_B1
        calls = recorded['powder'][curve * per_curve : (curve + 1) * per_curve]
        b1 = np.array([call['irr_powers'] for call in calls]).reshape(N_DISTANCES, N_B1)
        for row in b1:
            np.testing.assert_allclose(row, B1_NODES[round(nu, -5)], rtol=1e-13, atol=0)

    def test_the_lowest_curve_does_not_take_the_old_window(self, recorded):
        b1 = np.array([call['irr_powers'] for call in recorded['powder'][:N_B1]])
        assert not np.allclose(b1, OLD_B1_NODES_6_8, rtol=1e-3, atol=0)
        assert b1.min() > 0.2 * NU[0]
        assert b1.max() < 1.2 * NU[0]

    def test_the_offsets_are_the_live_linspace(self, recorded):
        for call in recorded['powder']:
            np.testing.assert_allclose(call['el_offs'], OFFSETS, rtol=0, atol=0)


class TestTheCapture:
    """The capture sits where the generated MATLAB copy puts its own: in the helper."""

    def test_each_call_records_the_three_declared_keys(self, recorded):
        assert len(recorded['capture']) == len(NU)
        for call in recorded['capture']:
            assert set(call) == {'nu', 'offsets', 'dnp'}

    def test_the_last_call_holds_matlabs_final_nu(self, recorded):
        last = recorded['capture'][-1]
        assert last['nu'].shape == ()
        assert float(last['nu']) == 36e6

    @pytest.mark.parametrize('curve', range(len(NU)))
    def test_the_captured_dnp_is_the_b1_and_distance_average(self, recorded, curve):
        call = recorded['capture'][curve]
        np.testing.assert_allclose(call['offsets'], OFFSETS, rtol=0, atol=0)
        assert call['dnp'].shape == (len(OFFSETS),)
        np.testing.assert_allclose(np.real(call['dnp']), _expected_dnp(NU[curve]), rtol=1e-12, atol=0)
        np.testing.assert_allclose(np.imag(call['dnp']), IMAG, rtol=1e-12, atol=0)


class TestTheFigure:
    """The .m's figure set-up and its plot3 call: the axes and the six curves."""

    def test_one_curve_per_nutation_frequency_plotted_in_mhz(self, recorded):
        assert len(recorded['lines']) == len(NU)
        for curve, (x, y, z) in enumerate(recorded['lines']):
            np.testing.assert_allclose(x, NU[curve] / 1e6 * np.ones(len(OFFSETS)), rtol=1e-15, atol=0)
            np.testing.assert_allclose(y, OFFSETS / 1e6, rtol=1e-15, atol=0)
            np.testing.assert_allclose(z, _expected_dnp(NU[curve]), rtol=1e-12, atol=0)

    def test_there_is_no_legend(self, recorded):
        assert recorded['legend'] is None

    def test_the_axis_labels_are_the_live_ones(self, recorded):
        assert recorded['labels'] == (
            r'$\nu$ (MHz)',
            r'$\Omega/2\pi$ (MHz)',
            r'$\langle I_Z \rangle _{\infty}$',
        )

    def test_the_camera_is_where_matlabs_view_puts_it(self, recorded):
        """The .m's `view([-67 11])` measures the azimuth from the negative y axis;
        matplotlib's `view_init` measures it from the positive x axis. Both turn
        counterclockwise seen from above, and matplotlib's `get_proj` puts the eye in the
        direction `[cos(elev)cos(azim), cos(elev)sin(azim), sin(elev)]` from the box centre. That
        vector must be the one MATLAB measured, which is `azim=-157`: `azim=-67`
        looks from the other side of the y-z plane."""
        elev, azim = np.radians(recorded['view'])
        camera = np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])
        np.testing.assert_allclose(camera, MATLAB_CAMERA, rtol=0, atol=5e-7)

    def test_the_limits(self, recorded):
        xlim, ylim, zlim = recorded['limits']
        assert tuple(xlim) == (0, 40)
        assert tuple(ylim) == (85, 100)
        assert tuple(zlim) == (0, 1.2e-3)
