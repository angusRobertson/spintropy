"""Tests for examples/nmr_liquids/noe_four_spin.py: the direction of the frequency axis.

`plot_1d.m` reverses the axis with `set(gca,'XDir','reverse')`, a direction that
survives the `xlim([0.8 4.2])` after it, so 4.2 ppm is drawn on the left. In
matplotlib the direction lives only in the order of the limits, so an ascending
`plt.xlim` undoes it. The simulation is replaced by stand-ins on a one-spin
system, and the axis the example leaves is read.

Coverage: PARTIAL -- the direction and limits of the plotted axis.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.examples.nmr_liquids.noe_four_spin as module
from spintropy import basis, create


@pytest.fixture
def axes(monkeypatch):
    """Run the example on stand-ins over a real one-spin system; return the axes it draws."""

    def one_spin_system(sys, inter):
        return basis(
            create(
                {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'},
                {'zeeman': {'scalar': [1.0]}},
            ),
            {'formalism': 'sphten-liouv', 'approximation': 'none'},
        )

    monkeypatch.setattr(module, 'create', one_spin_system)
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'relaxation', lambda spin_system: np.ones((1, 1)))
    monkeypatch.setattr(module, 'assume', lambda spin_system, label: spin_system)
    monkeypatch.setattr(module, 'hamiltonian', lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(module, 'equilibrium', lambda *args: np.ones((1, 1)))
    monkeypatch.setattr(module, 'state', lambda *args: sps.csr_matrix(np.ones((1, 1))))
    monkeypatch.setattr(module, 'operator', lambda *args: None)
    monkeypatch.setattr(module, 'evolution', lambda spin_system, L, coil, rho, *args: rho)
    monkeypatch.setattr(module, 'liquid', lambda *args: np.ones(8192, dtype=complex))
    monkeypatch.setattr(module, 'apodisation', lambda spin_system, fid, window: fid)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.noe_four_spin()
    yield plt.gcf().axes[0]
    plt.close('all')


def test_the_limits_are_those_of_the_xlim_call(axes):
    assert sorted(axes.get_xlim()) == pytest.approx([0.8, 4.2])


def test_the_axis_stays_reversed_so_that_4_2_ppm_is_on_the_left(axes):
    assert axes.xaxis_inverted()
    assert axes.get_xlim() == pytest.approx((4.2, 0.8))
