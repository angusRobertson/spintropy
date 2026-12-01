"""Tests for kernel/utilities/zte.py.

zte.m keeps the sampled trajectory in a numel(rho) x zte_nsteps array, which
MATLAB stores column-major, so trajectory(:,n) is one contiguous block. zte()
allocates the trajectory column-major too: each column it writes, and each one
it hands step(), is one contiguous block, and a column the loop never reaches
is never written. A row-major array would spread the first column over every
page of the whole array.

The values are checked without reference to the layout: each column zte()
hands step() is the state step() returned one step earlier, and the states it
keeps are the ones a generator's couplings can reach. A state that no coupling
joins to a populated one stays exactly zero and is dropped, and one that a
coupling joins to a populated one is kept.

Coverage: SCOPE31-PARTIAL -- the trajectory's layout and values, and the states
kept for a diagonal and for a block-coupled generator, and the nstates argument
given as an integer-valued float, which must give what the integer gives. The
early exits are not tested here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.utilities import zte as module
from spintropy.tests.lib.test_spin_system import test_spin_system

# The real step(), captured before any test patches the module
REAL_STEP = module.step

# The size of the state space, and of its populated part
DIMENSION = 40
POPULATED = 10


def _spin_system():
    """A quiet Liouville space spin system, which supplies zte()'s tolerances and step()'s settings."""
    sys = {'magnet': 14.1, 'isotopes': ['1H']}
    inter = {'zeeman': {'scalar': [0.0]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return test_spin_system(sys, inter, bas)


def _populated_state(rng):
    """A state with POPULATED of its DIMENSION entries nonzero, and the sorted indices of those entries."""
    populated = np.sort(rng.choice(DIMENSION, size=POPULATED, replace=False))
    rho = np.zeros(DIMENSION, dtype=complex)
    rho[populated] = rng.uniform(0.5, 1.5, size=POPULATED)
    return rho, populated


def _diagonal_problem():
    """A diagonal generator, which moves no amplitude between states, and a populated state."""
    rng = np.random.default_rng(11)
    diagonal = rng.uniform(1.0, 2.0, size=DIMENSION) + 1j * rng.uniform(0.1, 0.2, size=DIMENSION)
    generator = sps.diags(diagonal, format='csc')
    rho, populated = _populated_state(rng)
    return generator, rho, populated


def _coupled_problem():
    """A generator that couples each populated state to one unpopulated partner, and nothing else.

    Returns the generator, the state, and the sorted indices of the populated
    states with their partners.
    """
    rng = np.random.default_rng(23)
    rho, populated = _populated_state(rng)
    unpopulated = np.setdiff1d(np.arange(DIMENSION), populated)
    partners = rng.choice(unpopulated, size=POPULATED, replace=False)

    # Each populated state and its partner form a block, every other state is alone
    generator = sps.lil_matrix((DIMENSION, DIMENSION), dtype=complex)
    generator.setdiag(rng.uniform(1.0, 2.0, size=DIMENSION))
    for populated_index, partner_index in zip(populated, partners):
        coupling = rng.uniform(0.5, 1.0)
        generator[populated_index, partner_index] = coupling
        generator[partner_index, populated_index] = coupling
    reachable = np.sort(np.concatenate([populated, partners]))
    return generator.tocsc(), rho, reachable


def _recording_step(records):
    """A step() that records each column it is handed, and what it returns, then steps as the real one does."""

    def recorder(spin_system, L, column, timestep):
        handed = column.copy()
        returned = REAL_STEP(spin_system, L, column, timestep)
        records.append({'column': column, 'buffer': column.base, 'handed': handed, 'returned': np.array(returned)})
        return returned

    return recorder


def test_zte_hands_step_columns_of_a_column_major_trajectory(monkeypatch):
    """Each column zte() hands step() is a contiguous column of one column-major array, as trajectory(:,n-1) is."""
    spin_system = _spin_system()
    generator, rho, _ = _coupled_problem()
    records: list[dict] = []
    monkeypatch.setattr(module, 'step', _recording_step(records))
    module.zte(spin_system, generator, rho)

    # The coupled generator takes two steps before the active space stops growing
    assert len(records) == 2
    for record in records:
        column = record['column']
        buffer = record['buffer']
        assert column.shape == (DIMENSION, 1)
        assert column.flags['C_CONTIGUOUS'] and column.flags['F_CONTIGUOUS']
        assert buffer is not None and buffer.shape == (DIMENSION, spin_system['tols']['zte_nsteps'])
        assert buffer.flags['F_CONTIGUOUS']


def test_zte_hands_step_the_state_it_returned_one_step_earlier(monkeypatch):
    """The first column is the state given, and each later column is exactly what step() returned for the one before."""
    spin_system = _spin_system()
    generator, rho, _ = _coupled_problem()
    records: list[dict] = []
    monkeypatch.setattr(module, 'step', _recording_step(records))
    module.zte(spin_system, generator, rho)
    assert len(records) == 2
    assert np.array_equal(records[0]['handed'].ravel(), rho)
    assert np.array_equal(records[1]['handed'].ravel(), np.asarray(records[0]['returned']).ravel())


def test_zte_keeps_exactly_the_populated_states_of_a_diagonal_generator():
    """A diagonal generator moves no amplitude between states, so the kept states are the populated ones."""
    spin_system = _spin_system()
    generator, rho, populated = _diagonal_problem()
    projector = module.zte(spin_system, generator, rho)
    expected = sps.eye(DIMENSION, format='csc')[:, populated]
    assert projector.shape == (DIMENSION, POPULATED)
    assert (projector != expected).nnz == 0


def test_zte_keeps_exactly_the_states_a_coupled_generator_reaches():
    """The populated states and their partners are kept, and the states no coupling reaches are dropped."""
    spin_system = _spin_system()
    generator, rho, reachable = _coupled_problem()
    projector = module.zte(spin_system, generator, rho)
    expected = sps.eye(DIMENSION, format='csc')[:, reachable]
    assert projector.shape == (DIMENSION, 2 * POPULATED)
    assert (projector != expected).nnz == 0


def test_zte_keeps_the_nstates_most_populated_states_for_an_integer_valued_float():
    """nstates=10.0 on the diagonal problem keeps exactly the ten populated states, as nstates=10 does."""
    spin_system = _spin_system()
    generator, rho, populated = _diagonal_problem()
    expected = sps.eye(DIMENSION, format='csc')[:, populated]
    for nstates in (POPULATED, float(POPULATED), np.float64(POPULATED), np.int64(POPULATED)):
        projector = module.zte(spin_system, generator, rho, nstates)
        assert projector.shape == (DIMENSION, POPULATED)
        assert (projector != expected).nnz == 0


def _kept_states(rho, nstates):
    """The 0-based indices zte() keeps for a diagonal unitary generator, on which the amplitudes are |rho|."""
    generator = sps.diags(1j * np.arange(1.0, rho.size + 1.0), format='csc')
    projector = module.zte(_spin_system(), generator, rho, nstates)
    return list(np.flatnonzero(np.asarray(abs(projector).sum(axis=1)).ravel()))


def test_zte_breaks_amplitude_ties_across_the_nstates_cut_in_ascending_index_order():
    """MATLAB's stable sort(...,'descend') keeps the first of the tied states: its zte kept 1 2 3 and 2 (1-based)."""
    assert _kept_states(np.array([0.9, 0, 0.3, 0, 0]), 3) == [0, 1, 2]

    # A zero generator, on which two equal nonzero amplitudes stay exactly equal
    zero_generator = sps.csc_matrix((5, 5), dtype=complex)
    projector = module.zte(_spin_system(), zero_generator, np.array([0, 0.5, 0, 0.5, 0]), 1)
    assert list(np.flatnonzero(np.asarray(abs(projector).sum(axis=1)).ravel())) == [1]


def test_zte_breaks_ties_stably_on_more_than_sixteen_states():
    """Past sixteen elements numpy's default sort is not stable either: the zero tail stays in index order."""
    rho = np.zeros(DIMENSION)
    rho[[3, 17, 30]] = [0.9, 0.5, 0.1]
    generator = sps.diags(1j * np.arange(1.0, DIMENSION + 1.0), format='csc')
    projector = module.zte(_spin_system(), generator, rho, 6)
    assert list(np.flatnonzero(np.asarray(abs(projector).sum(axis=1)).ravel())) == [0, 1, 2, 3, 17, 30]


def test_zte_keeps_the_same_states_when_no_amplitude_ties_across_the_cut():
    """Distinct amplitudes have one descending order, which the tie-break cannot change."""
    assert _kept_states(np.array([0.1, 0.5, 0.3, 0, 0, 0, 0]), 2) == [1, 2]


def test_zte_sorts_a_nan_amplitude_first_as_matlab_descending_does():
    """sort(...,'descend') puts NaN first, in index order, so a NaN state is kept ahead of every finite one."""
    records: list[np.ndarray] = []

    def stub_step(spin_system, L, column, timestep):
        records.append(column)
        return column

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'step', stub_step)
        generator = sps.diags(1j * np.arange(1.0, 6.0), format='csc')
        rho = np.array([0.3, np.nan, 0.9, np.nan, 0.3])
        spin_system = _spin_system()
        spin_system['tols'] = {**spin_system['tols'], 'zte_maxden': 1.0}
        projector = module.zte(spin_system, generator, rho, 3)
    assert list(np.flatnonzero(np.asarray(abs(projector).sum(axis=1)).ravel())) == [1, 2, 3]


# Amplitudes with ties and NaN, past sixteen elements, and what MATLAB R2025b's
# sort(amplitudes,'descend') returned for them, 1-based
# fmt: off
TIED_AMPLITUDES = np.array([0, .5, np.nan, 0, .5, .25, np.nan, 0, .25, .5, 0,
                            0, 1, .25, np.nan, .5, 0, 1, 0, .25, .75, 0])
MATLAB_DESCENDING_SORT = [3, 7, 15, 13, 18, 21, 2, 5, 10, 16, 6, 9, 14, 20, 1, 4, 8, 11, 12, 17, 19, 22]
# fmt: on


def test_zte_keeps_the_head_of_matlab_descending_sort_at_every_cut():
    """At each nstates the states kept are the first nstates of the order MATLAB's own sort gave these amplitudes."""
    generator = sps.diags(1j * np.arange(1.0, TIED_AMPLITUDES.size + 1.0), format='csc')
    spin_system = _spin_system()
    spin_system['tols'] = {**spin_system['tols'], 'zte_maxden': 1.0}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'step', lambda spin_system, L, column, timestep: column)
        for nstates in range(1, TIED_AMPLITUDES.size + 1):
            projector = module.zte(spin_system, generator, TIED_AMPLITUDES, nstates)
            kept = np.flatnonzero(np.asarray(abs(projector).sum(axis=1)).ravel())
            assert list(kept) == sorted(state - 1 for state in MATLAB_DESCENDING_SORT[:nstates])


def test_zte_gives_the_same_projector_for_a_float_nstates_as_for_the_integer():
    """On the coupled problem, nstates=14.0 and np.float64(14) give the projector that nstates=14 gives."""
    spin_system = _spin_system()
    generator, rho, _ = _coupled_problem()
    expected = module.zte(spin_system, generator, rho, 14)
    assert expected.shape == (DIMENSION, 14)
    for nstates in (14.0, np.float64(14.0)):
        projector = module.zte(spin_system, generator, rho, nstates)
        assert projector.shape == expected.shape
        assert (projector != expected).nnz == 0


def test_zte_does_not_change_the_nstates_the_caller_holds():
    """A float nstates is converted in the function's own scope."""
    spin_system = _spin_system()
    generator, rho, _ = _diagonal_problem()
    nstates = np.float64(POPULATED)
    module.zte(spin_system, generator, rho, nstates)
    assert isinstance(nstates, np.float64) and nstates == POPULATED


def test_zte_still_rejects_a_fractional_nstates():
    """nstates=2.5 raises the validation error, as before."""
    spin_system = _spin_system()
    generator, rho, _ = _diagonal_problem()
    with pytest.raises(ValueError, match='nstates must be a positive integer'):
        module.zte(spin_system, generator, rho, 2.5)
