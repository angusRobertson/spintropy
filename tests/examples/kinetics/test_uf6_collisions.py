"""Tests for examples/kinetics/uf6_collisions.py.

The example builds a two-substance 19F-235U model eight times, once for each forward
collision rate, computes the laboratory-frame slow-passage 19F spectrum of each with
Redfield relaxation and chemical kinetics, normalises each spectrum to its own maximum
and draws the eight as a waterfall against the logarithm of the rate. Each spin system
has a 512-state basis and each spectrum 4801 linear solves, which is the example corpus's
job; here create(), basis(), state() and liquid() are stand-ins that record what the
example hands them and return marked values, spinach_capture() is a recorder and
plt.show() keeps the figure.

What each check fails on:

- **The kinetics are the .m's**: eight forward rates in order against a fixed reverse rate
  of 1e12 per second, each rate matrix conserving its columns, and the stationary
  populations, which sum to one, in its null space. These are properties of a two-state
  exchange, not outputs of the port.
- **The spin system is the .m's**: two 19F-235U pairs in two substances, 213 Hz in each
  pair, a zero and a 400 MHz uranium quadrupolar tensor, laboratory-frame Redfield
  relaxation with 10 fs correlation times, the full basis, four worker processes, and no
  zero-track elimination switch.
- **The spectrum is slowpass in the laboratory frame over 4801 points of 2.4 kHz about the
  19F resonance at 0.1 T**, whose frequency is MATLAB's (R2025b, 2026-11-27), from the
  population-weighted excitation and the unweighted detection state of each pass.
- **Each spectrum is divided by its own maximum, which skips NaN** as MATLAB's max does.
- **The waterfall draws one line for each rate**, against the offset and the logarithm of
  the rate, seen from MATLAB's view(-25,45) in an orthographic projection.
- **One capture, of the normalised spectra.**
"""

from __future__ import annotations

import copy

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from mpl_toolkits.mplot3d.axes3d import Axes3D

from spintropy import eeqq2nqi, slowpass
from spintropy.examples.kinetics import uf6_collisions as module

# The forward collision rates of the .m, in Hz, and its reverse rate
RATES = np.array([1e10, 3e10, 1e11, 3e11, 1e12, 3e12, 1e13, 3e13])
REVERSE_RATE = 1e12

# The 19F resonance at 0.1 T that MATLAB R2025b computed on the Spinach version ported, Hz
MATLAB_FREQ_CENTRE = 4006924.3663110682

# The pass whose stand-in spectrum carries a NaN, and where
NAN_PASS = 2
NAN_INDEX = 10


@pytest.fixture(scope='module')
def run():
    """One run of the example with the spin system and the spectra replaced by stand-ins."""
    record: dict = {
        'create': [],
        'basis': [],
        'state': [],
        'liquid': [],
        'raw': [],
        'captures': [],
        'wireframe': [],
        'proj_type': [],
    }
    real_wireframe = Axes3D.plot_wireframe
    real_set_proj_type = Axes3D.set_proj_type

    def fake_create(sys, inter):
        record['create'].append((copy.deepcopy(sys), copy.deepcopy(inter)))
        return {'pass': len(record['create']) - 1}

    def fake_basis(spin_system, bas):
        record['basis'].append(copy.deepcopy(bas))
        return spin_system

    def fake_state(spin_system, states, spins, method='exact'):
        record['state'].append((spin_system['pass'], states, spins, method))
        return ('state', spin_system['pass'], method)

    def fake_liquid(spin_system, sequence, parameters, assumptions):
        # A Lorentzian scaled and moved by the pass, with an imaginary part, and one NaN in one pass
        n = len(record['liquid'])
        record['liquid'].append(
            {
                'pass': spin_system['pass'],
                'sequence': sequence,
                'parameters': dict(parameters),
                'assumptions': assumptions,
            }
        )
        x = np.linspace(-1200, 1200, parameters['npoints'])
        spectrum = (n + 1) / (1 + ((x - 100 * n) / 50) ** 2) + 1j * x
        if n == NAN_PASS:
            spectrum[NAN_INDEX] = np.nan
        record['raw'].append(np.real(spectrum))
        return spectrum

    def recording_wireframe(self, X, Y, Z, *args, **kwargs):
        record['wireframe'].append({'X': X, 'Y': Y, 'Z': Z, 'kwargs': kwargs, 'axes': self})
        return real_wireframe(self, X, Y, Z, *args, **kwargs)

    def recording_set_proj_type(self, proj_type, *args, **kwargs):
        record['proj_type'].append(proj_type)
        return real_set_proj_type(self, proj_type, *args, **kwargs)

    def recorder(**outputs):
        record['captures'].append(dict(outputs))

    def recording_show(*args, **kwargs):
        record['figure'] = plt.gcf()

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'create', fake_create)
        patcher.setattr(module, 'basis', fake_basis)
        patcher.setattr(module, 'state', fake_state)
        patcher.setattr(module, 'liquid', fake_liquid)
        patcher.setattr(module, 'spinach_capture', recorder)
        patcher.setattr(Axes3D, 'plot_wireframe', recording_wireframe)
        patcher.setattr(Axes3D, 'set_proj_type', recording_set_proj_type)
        patcher.setattr(plt, 'show', recording_show)
        module.uf6_collisions()
    yield record
    plt.close('all')


def test_the_kinetics_are_a_conserving_two_state_exchange(run):
    """Eight forward rates in order, columns that sum to zero, stationary populations."""
    assert len(run['create']) == RATES.size
    for n, (_, inter) in enumerate(run['create']):
        rates = inter['chem']['rates']
        concs = inter['chem']['concs']
        np.testing.assert_array_equal(rates, [[-RATES[n], REVERSE_RATE], [RATES[n], -REVERSE_RATE]])
        np.testing.assert_array_equal(np.sum(rates, axis=0), [0, 0])
        assert np.sum(concs) == pytest.approx(1.0, rel=1e-15)
        np.testing.assert_allclose(rates @ concs, [0, 0], rtol=0, atol=1e-16 * np.max(np.abs(rates)))
        assert concs[0] == pytest.approx(REVERSE_RATE / (RATES[n] + REVERSE_RATE), rel=1e-15)


def test_the_spin_system_is_the_ms(run):
    """Two 19F-235U pairs, 213 Hz, a zero and a 400 MHz quadrupolar tensor, lab-frame Redfield."""
    for sys, inter in run['create']:
        assert sys['magnet'] == 0.1
        assert sys['isotopes'] == ['19F', '235U', '19F', '235U']
        assert sys['parallel'] == ['processes', 4]
        assert 'zte' not in sys.get('enable', []) and 'zte' not in sys.get('disable', [])
        assert inter['chem']['parts'] == [[0, 1], [2, 3]]
        couplings = {(n, k): v for n, row in enumerate(inter['coupling']['scalar']) for k, v in enumerate(row) if v}
        assert couplings == {(0, 1): 213, (2, 3): 213}
        matrices = {
            (n, k) for n, row in enumerate(inter['coupling']['matrix']) for k, v in enumerate(row) if v is not None
        }
        assert matrices == {(1, 1), (3, 3)}
        np.testing.assert_array_equal(inter['coupling']['matrix'][1][1], np.zeros((3, 3)))
        np.testing.assert_allclose(inter['coupling']['matrix'][3][3], eeqq2nqi(400e6, 0, 7 / 2, [0, 0, 0]), rtol=1e-15)
        assert inter['relaxation'] == ['redfield']
        assert inter['equilibrium'] == 'zero'
        assert inter['rlx_keep'] == 'labframe'
        assert inter['rlx_dfs'] == 'ignore'
        assert inter['tau_c'] == [1e-14, 1e-14]
    assert run['basis'] == [{'formalism': 'sphten-liouv', 'approximation': 'none'}] * RATES.size


def test_the_spectrum_is_lab_frame_slowpass_about_the_fluorine_resonance(run):
    """slowpass, labframe, 4801 points of +/-1200 Hz about MATLAB's 19F frequency."""
    assert len(run['liquid']) == RATES.size
    for n, call in enumerate(run['liquid']):
        parameters = call['parameters']
        assert call['sequence'] is slowpass
        assert call['assumptions'] == 'labframe'
        assert parameters['spins'] == ['19F'] and parameters['offset'] == 0 and parameters['decouple'] == []
        assert parameters['npoints'] == 4801
        np.testing.assert_allclose(
            parameters['sweep'], MATLAB_FREQ_CENTRE + np.array([-1200, 1200]), rtol=1e-15, atol=0
        )
        assert parameters['rho0'] == ('state', n, 'chem')
        assert parameters['coil'] == ('state', n, 'exact')
    assert all(states == 'L+' and spins == '19F' for _, states, spins, _ in run['state'])


def test_each_spectrum_is_divided_by_its_own_maximum_skipping_nan(run):
    """Every row peaks at one, and the NaN of one pass does not spread over its row."""
    (capture,) = run['captures']
    spectra = capture['spectra']
    assert spectra.shape == (RATES.size, 4801)
    for n, raw in enumerate(run['raw']):
        np.testing.assert_allclose(spectra[n], raw / np.nanmax(raw), rtol=1e-15, equal_nan=True)
        assert np.nanmax(spectra[n]) == 1.0
    assert np.isnan(spectra).sum() == 1 and np.isnan(spectra[NAN_PASS, NAN_INDEX])


def test_the_waterfall_draws_one_line_for_each_rate(run):
    """Rows against the offset and log10 of the rate, no column lines, black."""
    (call,) = run['wireframe']
    offset_axis = np.linspace(-1200, 1200, 4801)
    for n in range(RATES.size):
        np.testing.assert_allclose(call['X'][n], offset_axis, rtol=0, atol=1e-9)
        np.testing.assert_allclose(call['Y'][n], np.log10(RATES[n]), rtol=1e-15)
    np.testing.assert_array_equal(call['Z'], run['captures'][0]['spectra'])
    assert {key: call['kwargs'][key] for key in ('rstride', 'cstride', 'color')} == {
        'rstride': 1,
        'cstride': 0,
        'color': 'k',
    }


def test_the_view_is_matlabs(run):
    """view(-25,45) is elevation 45 and azimuth -115, orthographic; the axis labels are the .m's."""
    ax = run['wireframe'][0]['axes']
    assert run['figure'].axes == [ax]
    assert ax.elev == 45 and ax.azim == -115
    assert run['proj_type'][-1] == 'ortho'
    assert ax.margins() == (0, 0, 0)
    assert ax.get_xlabel() == '$^{19}$F frequency offset, Hz'
    assert ax.get_ylabel() == r'$\log_{10}(k_1/\mathrm{s}^{-1})$'
    assert ax.get_zlabel() == 'intensity / spectrum maximum'
