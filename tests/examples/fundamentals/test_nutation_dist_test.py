"""Tests for examples/fundamentals/nutation_dist_test.py.

nutation_dist_test.m adds complex Gaussian noise to its nutation curve with
rng(1) and randn, and nutation_dist_test.py with np.random.seed(1) and
np.random.randn. The two generators give different deviates from the same
seed, so the curve that nutation_dist() inverts is not the same in the two
languages, and the parity comparison does not compare this example. An
example it does not compare declares no outputs, so the example makes no
spinach_capture() call.

The simulation is not run here. evolution() and nutation_dist() are replaced by
recorders, so the 201 propagations and the regularised inversion are skipped;
the spin system, its states and operators, the noise and the plot are the real
functions'. The example runs with capture switched on, into an empty buffer of
its own that nothing is armed to write out, so the buffer holds whatever the
example declared.

Coverage: SCOPE31-PARTIAL -- that the example records no capture, and what it
hands to evolution() and nutation_dist(). The simulation itself is covered only
by the corpus run.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.kernel.utilities.spinach_capture as capture_module
from _paths import ROOT
from spintropy.examples.fundamentals import nutation_dist_test as module

# A synthetic recovered distribution: 64 frequencies across the source band, in rad/s
_FREQ = 2 * np.pi * np.linspace(25e3, 65e3, 64)
_DISTR = np.ones(64)


@pytest.fixture
def example_run(monkeypatch):
    """Run nutation_dist_test() with capture on and the two expensive calls recorded; return the record."""
    record: dict = {'evolution': [], 'nutation_dist': [], 'capture': {}}

    def recording_evolution(spin_system, L, coil, rho, timestep, nsteps, output):
        record['evolution'].append((coil.shape, timestep, nsteps, output))
        return np.ones((2, nsteps + 1))

    def recording_nutation_dist(curve, dt, lam):
        record['nutation_dist'].append((np.array(curve), dt, lam))
        return _FREQ.copy(), _DISTR.copy()

    # Capture switched on, into the record's own buffer, with no exit hook armed to write it
    monkeypatch.setattr(capture_module, '_BUFFER', record['capture'])
    monkeypatch.setattr(capture_module, '_REGISTERED', True)
    monkeypatch.setenv('SPINTROPY_CAPTURE', str(ROOT / 'tmp' / 'nutation_dist_test-capture-never-written.npz'))

    # The two expensive calls recorded, and no window shown
    monkeypatch.setattr(module, 'evolution', recording_evolution)
    monkeypatch.setattr(module, 'nutation_dist', recording_nutation_dist)
    monkeypatch.setattr(module.plt, 'show', lambda *args, **kwargs: None)

    plt.close('all')
    try:
        module.nutation_dist_test()
    finally:
        plt.close('all')
    return record


def test_the_example_records_no_capture(example_run):
    """The example declares no outputs: run with capture switched on, it records nothing."""
    assert example_run['nutation_dist'], 'the example never reached nutation_dist(), so it never reached its end'
    assert example_run['capture'] == {}, f'the example captured {sorted(example_run["capture"])}'


def test_each_rf_amplitude_is_propagated_once_on_both_coils(example_run):
    """traj=evolution(...,[coil_x coil_y],rho,dt,npts-1,'multichannel') for each of the 201 amplitudes."""
    assert example_run['evolution'] == [((4, 2), 2e-6, 255, 'multichannel')] * 201


def test_nutation_dist_is_handed_the_noisy_curve_at_dt_and_lambda(example_run):
    """[freq,distr]=nutation_dist(curve,dt,lambda) with dt=2e-6 and lambda=3e2, once.

    The recorder's trajectories are all ones, so every point of the normalised
    curve is exp(1.9i)*(1+1i)/sqrt(2) before the noise. The noise is NumPy's
    stream after a seed of 1, the real block of 256 deviates drawn first and
    the imaginary block second, as rng(1) followed by
    randn(npts,1)+1i*randn(npts,1) orders them; the deviates themselves are
    NumPy's, which is why the example is not compared.
    """
    assert len(example_run['nutation_dist']) == 1
    curve, dt, lam = example_run['nutation_dist'][0]

    # The time step and the regularisation parameter of the .m
    assert dt == 2e-6
    assert lam == 3e2

    # The seeded noise, drawn here in the same order
    np.random.seed(1)
    noise = 2e-3 * (np.random.randn(256) + 1j * np.random.randn(256))

    # A complex curve of 256 points: the normalised accumulation plus that noise
    assert curve.shape == (256,)
    assert np.iscomplexobj(curve)
    noiseless = np.exp(1.9j) * (1 + 1j) / np.sqrt(2)
    np.testing.assert_allclose(curve, noiseless + noise, rtol=0, atol=1e-14)
