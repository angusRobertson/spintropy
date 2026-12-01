"""Tests for the thermal equilibrium of fig_2_tau_and_field_traject.py.

The .m builds `rho_eq=equilibrium(spin_system)`, under '% Isotropic thermal
equilibrium'. The example is stopped there, at its first field and correlation
time, so nothing is simulated.

Coverage: PARTIAL -- this pins the equilibrium's call and the state it gives. It
is not full coverage of the example, which the corpus runs.
"""

from __future__ import annotations

import importlib

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, equilibrium, hamiltonian

module = importlib.import_module('spintropy.examples.dnp_liq.jdnp.fig_2_tau_and_field_traject')


class _ReachedTheEquilibrium(Exception):
    """Raised by the recording equilibrium: nothing after the state is needed here."""


@pytest.fixture
def recorded(monkeypatch):
    """Records what basis() returned and what equilibrium() received, and stops the example there."""
    seen: dict = {'based': [], 'equilibrium': []}
    real_basis = module.basis

    def recording_basis(*args):
        seen['based'].append(real_basis(*args))
        return seen['based'][-1]

    def recording_equilibrium(*args, **kwargs):
        seen['equilibrium'].append((args, kwargs))
        raise _ReachedTheEquilibrium()

    monkeypatch.setattr(module, 'basis', recording_basis)
    monkeypatch.setattr(module, 'equilibrium', recording_equilibrium)
    yield seen
    plt.close('all')


def _dense(state: np.ndarray | sps.spmatrix) -> np.ndarray:
    """The state as a plain array, whichever storage it came in."""
    return state.toarray() if sps.issparse(state) else state


class TestTheEquilibriumIsTheIsotropicOne:
    """`rho_eq=equilibrium(spin_system)`, under '% Isotropic thermal equilibrium'."""

    def test_equilibrium_is_handed_the_spin_system_alone(self, recorded):
        """One argument, the spin system `basis()` returned, and no keywords:
        a lab-frame Hamiltonian passed in is the older form of the .m."""
        with pytest.raises(_ReachedTheEquilibrium):
            module.fig_2_tau_and_field_traject()
        args, kwargs = recorded['equilibrium'][0]
        assert len(args) == 1
        assert args[0] is recorded['based'][-1]
        assert kwargs == {}

    def test_the_older_two_argument_form_gives_the_same_state(self, recorded):
        """Identity, on the example's own spin system: `equilibrium(spin_system)`
        builds the lab-frame left-side Hamiltonian itself, so its state is the one
        built from an `H0` passed in, to the last bit."""
        with pytest.raises(_ReachedTheEquilibrium):
            module.fig_2_tau_and_field_traject()
        spin_system = recorded['based'][-1]
        one_argument = _dense(equilibrium(spin_system))
        H0, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
        two_argument = _dense(equilibrium(spin_system, H0))
        assert np.array_equal(one_argument, two_argument)
        assert np.max(np.abs(one_argument)) > 0
