"""Tests for kernel/reduce.py.

Target: src/spintropy/kernel/reduce.py

reduce() calls zte() on every path through its Liouville space branch: once
where permutation symmetry is disabled, once where no symmetry was given, and
once for each irreducible representation it keeps. Whether that call eliminates
anything is zte()'s own switch, 'zte' among the spin system's enabled switches.
The claims pinned here:

- **The elimination happens only when it is enabled.** For a three-spin system
  reduce() returns the one 64 by 8 projector MATLAB R2025b's reduce returned
  with sys.enable={'zte'}, and the scalar 1, the unit projector placeholder,
  MATLAB's returned by default.
- **zte() is called on all three paths, with the switch on or off**, and
  reduce() announces the attempt either way, as reduce.m does.
- **In a symmetry-adapted basis the elimination acts inside each
  representation.** The total Lz of two equivalent protons commutes with their
  generator, so its trajectory never leaves it: with the switch on the
  symmetric representation is reduced to that one state, and with it off the
  representation's own states all come back.
- **The switch changes the state space and not the answer**: the signal
  evolution() detects is the same with the elimination on and off.

Coverage: SCOPE31-PARTIAL -- the zero track elimination switch as reduce() sees
it, in the Liouville space branch. The Hilbert space and wavefunction branches,
the dropping of representations, path tracing and the blanket ban are not
tested here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, evolution, hamiltonian, operator, state
from spintropy.kernel import reduce as module

# The real zte(), captured before any test patches the module
REAL_ZTE = module.zte

# The states MATLAB R2025b's reduce kept for L+ on the first proton of the three-spin
# system below, with sys.enable={'zte'}: one subspace of 8 of the 64 states, 1-based
MATLAB_THREE_SPIN_KEPT = [5, 7, 17, 19, 25, 27, 37, 39]


def _three_spin_problem(enable, disable=(), output='hush'):
    """Two coupled protons and a carbon, their 'nmr' Hamiltonian, and L+ on the first proton."""
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H', '13C'], 'output': output}
    sys.update({'enable': list(enable), 'disable': list(disable)})
    inter = {
        'zeeman': {'scalar': [1.0, 1.2, 50.0]},
        'coupling': {'scalar': [[None, 7.0, 140.0], [None, None, 5.0], [None, None, None]]},
    }
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    spin_system = assume(spin_system, 'nmr')
    generator, _ = hamiltonian(spin_system)
    return spin_system, generator, state(spin_system, ['L+'], [0])


def _symmetric_pair_problem(enable):
    """Two equivalent protons in an S2-adapted basis, an isotropic generator, and their total Lz."""
    sys = {'magnet': 14.1, 'isotopes': ['1H', '1H'], 'output': 'hush', 'enable': list(enable)}
    inter = {'zeeman': {'scalar': [1.0, 1.0]}, 'coupling': {'scalar': [[None, 7.0], [None, None]]}}
    spin_system = create(sys, inter)
    bas: dict[str, Any] = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    bas.update({'sym_spins': [[0, 1]], 'sym_group': ['S2'], 'sym_a1g_only': False})
    spin_system = basis(spin_system, bas)

    # Total Lz and the scalar product of the two spins, both of which commute with total Lz
    generator = 600.0 * operator(spin_system, 'Lz', '1H')
    for pair in (['Lx', 'Lx'], ['Ly', 'Ly'], ['Lz', 'Lz']):
        generator = generator + 44.0 * operator(spin_system, pair, [0, 1])
    return spin_system, generator, state(spin_system, 'Lz', '1H')


def _zte_spy(monkeypatch):
    """Record what each zte() call inside reduce() returned, and let the real one answer."""
    returned: list = []

    def spy(spin_system, L, rho):
        projector = REAL_ZTE(spin_system, L, rho)
        returned.append(projector)
        return projector

    monkeypatch.setattr(module, 'zte', spy)
    return returned


def _is_unit_placeholder(projector):
    """True for the scalar 1 that stands for 'no reduction'."""
    return isinstance(projector, int) and projector == 1


def test_reduce_eliminates_zero_tracks_when_zte_is_enabled():
    """With the switch on: the one subspace MATLAB's reduce returned, 8 of the 64 states."""
    spin_system, generator, rho = _three_spin_problem(['zte'])
    projectors = module.reduce(spin_system, generator, rho)
    kept = [state_index - 1 for state_index in MATLAB_THREE_SPIN_KEPT]
    assert len(projectors) == 1
    assert projectors[0].shape == (64, 8)
    assert (projectors[0] != sps.eye(64, format='csc')[:, kept]).nnz == 0


def test_reduce_leaves_the_basis_alone_by_default():
    """With the switch off, as MATLAB's reduce for the same system: one unit projector placeholder."""
    spin_system, generator, rho = _three_spin_problem([])
    projectors = module.reduce(spin_system, generator, rho)
    assert len(projectors) == 1
    assert _is_unit_placeholder(projectors[0])


@pytest.mark.parametrize('disable', [(), ('symmetry',)], ids=['no-symmetry-given', 'symmetry-disabled'])
@pytest.mark.parametrize('enable', [(), ('zte',)], ids=['zte-off', 'zte-on'])
def test_reduce_calls_zte_once_where_there_is_no_symmetry_to_use(monkeypatch, enable, disable):
    """Both symmetry-free paths hand the whole problem to zte(), whose switch decides what comes back."""
    returned = _zte_spy(monkeypatch)
    spin_system, generator, rho = _three_spin_problem(enable, disable)
    module.reduce(spin_system, generator, rho)
    assert len(returned) == 1
    if enable:
        assert returned[0].shape == (64, 8)
    else:
        assert _is_unit_placeholder(returned[0])


@pytest.mark.parametrize('enable', [(), ('zte',)], ids=['zte-off', 'zte-on'])
def test_reduce_announces_the_attempt_whether_or_not_zte_is_enabled(capsys, enable):
    """reduce.m reports the attempt before it calls zte(), which then says whether it was enabled."""
    spin_system, generator, rho = _three_spin_problem(enable, output='console')
    capsys.readouterr()
    module.reduce(spin_system, generator, rho)
    messages = [line.split(']  ', 1)[-1] for line in capsys.readouterr().out.splitlines()]
    assert messages[:2] == [
        'no permutation symmetry information has been supplied.',
        'attempting zero track elimination...',
    ]
    not_enabled = 'zero track elimination not enabled, basis left unchanged.'
    assert (messages[2] == not_enabled) is (not enable)
    assert ('state space dimension reduced from 64 to 8' in messages) is bool(enable)


def test_reduce_eliminates_inside_a_symmetry_representation_when_zte_is_enabled(monkeypatch):
    """Total Lz never leaves itself, so the symmetric representation is reduced to that one state."""
    returned = _zte_spy(monkeypatch)
    spin_system, generator, rho = _symmetric_pair_problem(['zte'])
    projectors = module.reduce(spin_system, generator, rho)

    # One representation holds the state, and zte() reduced it to one track
    assert len(returned) == 1
    assert returned[0].shape[1] == 1
    assert len(projectors) == 1
    assert projectors[0].shape == (16, 1)

    # That track is the state itself: projecting there and back returns it
    rebuilt = projectors[0] @ (projectors[0].conj().T @ rho)
    np.testing.assert_allclose(rebuilt.toarray(), rho.toarray(), rtol=0, atol=1e-14)


def test_reduce_returns_every_state_of_the_symmetry_representation_by_default(monkeypatch):
    """With the switch off zte() answers 1 inside the representation, and none of its states is dropped."""
    returned = _zte_spy(monkeypatch)
    spin_system, generator, rho = _symmetric_pair_problem([])
    projectors = module.reduce(spin_system, generator, rho)
    assert len(returned) == 1
    assert _is_unit_placeholder(returned[0])

    # The one representation that holds the state has more than one state in it
    kept = [irrep for irrep in spin_system['bas']['irrep'] if abs(irrep['projector'].conj().T @ rho).sum() > 0]
    assert len(kept) == 1
    assert kept[0]['projector'].shape[1] > 1

    # Path tracing can only split or drop what it is given, and the state stays inside what is returned
    assert all(projector.shape[0] == 16 for projector in projectors)
    assert max(projector.shape[1] for projector in projectors) > 1 or len(projectors) > 1
    rebuilt = sum(projector @ (projector.conj().T @ rho) for projector in projectors)
    np.testing.assert_allclose(rebuilt.toarray(), rho.toarray(), rtol=0, atol=1e-14)


def test_the_detected_signal_is_the_same_with_zte_on_and_off():
    """Zero track elimination drops states the trajectory never reaches, so no observable can move."""
    signals = []
    for enable in ([], ['zte']):
        spin_system, generator, rho = _three_spin_problem(enable)
        signals.append(np.asarray(evolution(spin_system, generator, rho, rho, 1e-3, 15, 'observable')).ravel())

    # Sixteen points of an oscillating signal that starts at one half
    assert signals[0].shape == (16,)
    assert abs(signals[0][0] - 0.5) < 1e-12
    assert np.abs(signals[0][1:] - signals[0][0]).max() > 0.1
    np.testing.assert_allclose(signals[1], signals[0], rtol=1e-10, atol=1e-12)
