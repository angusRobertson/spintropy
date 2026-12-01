"""Tests for examples/nmr_liquids/ct_cosy_2spins.py.

Two lines of ``examples/nmr_liquids/ct_cosy_2spins.m`` set the proton shifts
and the window:

    inter.zeeman.scalar={2.00 5.00};
    fid=apodisation(spin_system,fid,{{'sqcos'},{'sqcos'}});

The example is in the minutes tier and its pulse sequence dispatches through
``parfor``, so the simulation is not run here. ``create``, ``basis`` and
``liquid`` are replaced by stand-ins, and the example's own processing chain
runs on a FID of ones. That makes the captured spectrum's inverse transform
equal to the apodisation weights themselves, which are checked against the
window apodisation.m defines:

    sqcos:  x=linspace(0,pi/2,npts); wf=cos(x(:)).^2;
    first points of every non-singleton dimension divided by 2

Coverage: SCOPE31-PARTIAL -- the spin-system definition handed to create()
and the apodisation window. The simulation itself is covered only by the
corpus run.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.fft import ifft2, ifftshift

from spintropy import apodisation
from spintropy.examples.nmr_liquids import ct_cosy_2spins as module

# The .m's parameters.npoints=[512 512] and parameters.zerofill=[2048 2048]
NPOINTS = 512
ZEROFILL = 2048


def _matlab_sqcos(npts: int) -> np.ndarray:
    """One dimension of apodisation.m's sqcos window, first point halved."""
    x = np.linspace(0, np.pi / 2, npts)
    wf = np.cos(x) ** 2
    wf[0] = wf[0] / 2
    return wf


@pytest.fixture(scope='module')
def example_run():
    """Run ct_cosy_2spins() on stand-ins; return what create() and apodisation() were handed and the capture."""
    handed: dict = {}
    captured: dict = {}
    stand_in = {'sys': {'output': 'hush'}}

    def fake_create(sys, inter):
        handed['sys'] = sys
        handed['inter'] = inter
        return stand_in

    def spy_apodisation(spin_system, fid, winfuns):
        handed['winfuns'] = winfuns
        return apodisation(spin_system, fid, winfuns)

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'create', fake_create)
    patch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    patch.setattr(module, 'liquid', lambda *args: np.ones((NPOINTS, NPOINTS), dtype=complex))
    patch.setattr(module, 'apodisation', spy_apodisation)
    patch.setattr(module, 'plot_2d', lambda *args: None)
    patch.setattr(module, 'spinach_capture', lambda **outputs: captured.update(outputs))
    patch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    try:
        module.ct_cosy_2spins()
    finally:
        plt.close('all')
        patch.undo()
    return handed, captured


def test_the_proton_shifts_are_the_live_ones(example_run):
    """The .m's inter.zeeman.scalar={2.00 5.00};"""
    handed, _ = example_run

    assert handed['inter']['zeeman']['scalar'] == [2.00, 5.00]


def test_the_rest_of_the_spin_system_is_unchanged(example_run):
    """The .m's spin system: two protons at 5.9 T, J(1,2)=7.0 Hz, {2,2}=0 placeholder."""
    handed, _ = example_run

    assert handed['sys']['isotopes'] == ['1H', '1H']
    assert handed['sys']['magnet'] == 5.9
    assert handed['inter']['coupling']['scalar'] == [[None, 7.0], [None, 0]]


def test_the_window_requested_is_sqcos_in_both_dimensions(example_run):
    """The .m's apodisation(spin_system,fid,{{'sqcos'},{'sqcos'}})."""
    handed, _ = example_run

    assert handed['winfuns'] == [['sqcos'], ['sqcos']]


def test_the_captured_spectrum_carries_the_sqcos_weights(example_run):
    """The spectrum of a FID of ones inverts to apodisation.m's sqcos x sqcos weights.

    At the midpoint pair the two windows differ by a factor of about two
    (sqcos ~0.25, cos ~0.50), so an atol of 1e-12 cannot mistake one for the
    other; it is sized to the round trip through a 2048x2048 FFT.
    """
    _, captured = example_run
    spectrum = captured['spectrum']

    assert spectrum.shape == (ZEROFILL, ZEROFILL)
    weights = ifft2(ifftshift(spectrum))
    expected = np.outer(_matlab_sqcos(NPOINTS), _matlab_sqcos(NPOINTS))
    np.testing.assert_allclose(weights[:NPOINTS, :NPOINTS], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(weights[NPOINTS:, :], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(weights[:, NPOINTS:], 0, rtol=0, atol=1e-12)
