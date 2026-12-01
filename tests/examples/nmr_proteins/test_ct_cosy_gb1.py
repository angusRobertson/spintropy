"""Tests for examples/nmr_proteins/ct_cosy_gb1.py.

ct_cosy_gb1.m apodises with the sqcos window in both dimensions:

    fid=apodisation(spin_system,fid,{{'sqcos'},{'sqcos'}});

The example is a GB1 backbone simulation whose pulse sequence dispatches
through ``parfor``, so nothing is simulated here. ``protein``, ``create``,
``kill_spin``, ``basis`` and ``liquid`` are replaced by stand-ins, and the
example's own processing chain runs on a FID of ones. The captured spectrum's
inverse transform is then the apodisation weights themselves, which are
checked against the window apodisation.m defines:

    sqcos:  x=linspace(0,pi/2,npts); wf=cos(x(:)).^2;
    first points of every non-singleton dimension divided by 2

Coverage: SCOPE31-PARTIAL -- the apodisation window. The simulation itself is
covered only by the corpus run.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.fft import ifftn, ifftshift

from spintropy import apodisation
from spintropy.examples.nmr_proteins import ct_cosy_gb1 as module

# ct_cosy_gb1.m's parameters.npoints=[256 256] and parameters.zerofill=[512 512]
NPOINTS = 256
ZEROFILL = 512


def _matlab_sqcos(npts: int) -> np.ndarray:
    """One dimension of apodisation.m's sqcos window, first point halved."""
    x = np.linspace(0, np.pi / 2, npts)
    wf = np.cos(x) ** 2
    wf[0] = wf[0] / 2
    return wf


@pytest.fixture(scope='module')
def example_run():
    """Run ct_cosy_gb1() on stand-ins; return the window apodisation() was handed and the capture."""
    handed: dict = {}
    captured: dict = {}
    stand_in = {'sys': {'output': 'hush'}, 'comp': {'isotopes': ['1H', '13C', '15N']}}

    def spy_apodisation(spin_system, fid, winfuns):
        handed['winfuns'] = winfuns
        return apodisation(spin_system, fid, winfuns)

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'protein', lambda *args: ({}, {}, None))
    patch.setattr(module, 'create', lambda sys, inter: stand_in)
    patch.setattr(module, 'kill_spin', lambda spin_system, mask: spin_system)
    patch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    patch.setattr(module, 'liquid', lambda *args: np.ones((NPOINTS, NPOINTS), dtype=complex))
    patch.setattr(module, 'apodisation', spy_apodisation)
    patch.setattr(module, 'plot_2d', lambda *args: None)
    patch.setattr(module, 'spinach_capture', lambda **outputs: captured.update(outputs))
    patch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    try:
        module.ct_cosy_gb1()
    finally:
        plt.close('all')
        patch.undo()
    return handed, captured


def test_the_window_requested_is_sqcos_in_both_dimensions(example_run):
    """ct_cosy_gb1.m calls apodisation(spin_system,fid,{{'sqcos'},{'sqcos'}})."""
    handed, _ = example_run

    assert handed['winfuns'] == [['sqcos'], ['sqcos']]


def test_the_captured_spectrum_carries_the_sqcos_weights(example_run):
    """The spectrum of a FID of ones inverts to apodisation.m's sqcos x sqcos weights.

    At the midpoint pair the two windows differ by a factor of about two
    (sqcos ~0.25, cos ~0.50), so an atol of 1e-12 cannot mistake one for the
    other; it is sized to the round trip through a 512x512 FFT.
    """
    _, captured = example_run
    spectrum = captured['spectrum']

    assert spectrum.shape == (ZEROFILL, ZEROFILL)
    weights = ifftn(ifftshift(spectrum))
    expected = np.outer(_matlab_sqcos(NPOINTS), _matlab_sqcos(NPOINTS))
    np.testing.assert_allclose(weights[:NPOINTS, :NPOINTS], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(weights[NPOINTS:, :], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(weights[:, NPOINTS:], 0, rtol=0, atol=1e-12)
