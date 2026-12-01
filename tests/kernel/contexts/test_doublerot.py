"""Integral float ranks run, and a dense stack of states keeps its columns.

Target: src/spintropy/kernel/contexts/doublerot.py

A MATLAB number literal is a double, so `parameters.rank_outer=1` is a
double there, and `kron(ones(spc_dim,1),coil)` of an N-by-k coil is
(spc_dim*N)-by-k. doublerot's `_grumble` admits an integral float in the
same way, so the point counts must become integers before they size an
array, and a dense multi-column `rho0` or `coil` must keep its columns
through the `kron`: flattened row by row into one column, it would raise at
the first product with the Fokker-Planck generator.

What is asserted here:

- **Integral float ranks give what the integers give**, and a fractional rank is
  still refused.
- **A stack reaches the pulse sequence with its columns.**
- **The numbers are MATLAB's.** The reference values were read from MATLAB
  R2025b running `doublerot.m` on this input.
- **Nothing moves for a single column**, in any of the spellings that worked.

Coverage: SCOPE31-PARTIAL -- this pins the behaviours above. It is not full
coverage of src/spintropy/kernel/contexts/doublerot.py.
"""

from __future__ import annotations

import importlib
import io
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, doublerot, evolution, impound, matload, report, state

SPC_DIM = 9

# fmt: off
MATLAB_COIL_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 7.500000000000000e-01+0.000000000000000e+00j,
    2.188226561295323e-01+3.754593594040384e-03j, 6.876453122590648e-01+7.509187188080768e-03j,
    1.464895660818320e-01+2.392945047544633e-02j, 5.429791321636641e-01+4.785890095089265e-02j,
    7.755816922754399e-02+5.433284339882560e-02j, 4.051163384550882e-01+1.086656867976512e-01j,
])
MATLAB_RHO_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 2.188226561295323e-01+3.754593594040386e-03j,
    1.464895660818320e-01+2.392945047544633e-02j, 7.755816922754401e-02+5.433284339882558e-02j,
    1.250000000000000e-01-2.500000000000001e-01j, 1.131659216588065e-01-2.169453593325121e-01j,
    9.717423351636237e-02-1.345248408441089e-01j, 9.311192801259761e-02-5.039174752813123e-02j,
])
MATLAB_CRYSTAL_RHO_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 2.480496971186658e-01-3.061281967566029e-02j,
    2.425027705803323e-01-5.644989934389552e-02j, 2.342237857646298e-01-7.346331582182140e-02j,
    1.250000000000000e-01-2.500000000000001e-01j, 9.341202888367263e-02-2.633561069564960e-01j,
    6.480148594627066e-02-2.707277202522801e-01j, 4.364857706049349e-02-2.709554436755405e-01j,
])
# fmt: on


@pytest.fixture(autouse=True)
def _isolated_cache(isolated_cache: Path) -> None:
    """Nothing here writes a cache record, but keep any that appears out of /tmp."""


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def _proton():
    """One proton with an anisotropic shielding tensor, in the full Liouville space."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'matrix': [np.diag([10.0, 20.0, -30.0])]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return basis(create(sys_spec, inter), bas)


def _states(spin_system):
    """The fixture's states, as dense columns, and the two stacks built from them."""
    Lz = _dense(state(spin_system, 'Lz', '1H'))
    Lp = _dense(state(spin_system, 'L+', '1H'))
    Lx = _dense(state(spin_system, 'Lx', '1H'))
    Ly = _dense(state(spin_system, 'Ly', '1H'))
    return {
        'rho': Lz + Lx,
        'coil': Lp,
        'rho_stack': np.hstack([Lx, Ly + 0.5 * Lx]),
        'coil_stack': np.hstack([Lp, Lz + 2 * Lp]),
    }


def _parameters(**extra):
    parameters = {
        'spins': ['1H'],
        'offset': [0.0],
        'grid': 'icos_2ang_12pts',
        'verbose': 0,
        'serial': True,
        'sum_up': True,
        'rank_outer': 1,
        'rank_inner': 1,
        'rate_outer': 1000.0,
        'rate_inner': 5000.0,
        'axis_outer': [1, 1, 1],
        'axis_inner': [0, 0, 1],
    }
    parameters.update(extra)
    return parameters


def _received(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: hands back the states the context projected."""
    return {'rho0': _dense(parameters['rho0']), 'coil': _dense(parameters['coil'])}


def _multichannel(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: one trajectory per column of the coil."""
    L = H + 1j * R + 1j * K
    return evolution(spin_system, L, parameters['coil'], parameters['rho0'], 1e-5, 3, 'multichannel')


def _observable(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: one trajectory per column of rho0."""
    L = H + 1j * R + 1j * K
    return evolution(spin_system, L, parameters['coil'], parameters['rho0'], 1e-5, 3, 'observable')


def _matlab_order(answer) -> np.ndarray:
    return np.asarray(answer).ravel(order='F')


class TestIntegralFloatRanks:
    """F(1.0) equals F(1), and only an integral float gets through."""

    @pytest.mark.parametrize(
        'ranks',
        [
            {'rank_outer': 1.0, 'rank_inner': 1.0},
            {'rank_outer': 1.0, 'rank_inner': 1},
            {'rank_outer': 1, 'rank_inner': 1.0},
            {'rank_outer': np.int64(1), 'rank_inner': np.int64(1)},
        ],
        ids=['both_float', 'outer_float', 'inner_float', 'numpy_integers'],
    )
    def test_they_give_what_the_integers_give(self, ranks):
        spin_system = _proton()
        states = _states(spin_system)
        common = {'rho0': states['rho'], 'coil': states['coil']}
        expected = doublerot(spin_system, _observable, _parameters(**common), 'nmr')
        answer = doublerot(spin_system, _observable, _parameters(**ranks, **common), 'nmr')
        assert np.array_equal(answer, expected)

    def test_the_caller_keeps_the_ranks_it_passed(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rank_outer=1.0, rank_inner=1.0, rho0=states['rho'], coil=states['coil'])
        doublerot(spin_system, _observable, parameters, 'nmr')
        assert isinstance(parameters['rank_outer'], float)
        assert isinstance(parameters['rank_inner'], float)

    @pytest.mark.parametrize('name', ['rank_outer', 'rank_inner'])
    def test_a_fractional_rank_is_still_refused(self, name):
        spin_system = _proton()
        with pytest.raises(ValueError, match=name + ' must be a positive real integer'):
            doublerot(spin_system, _observable, _parameters(**{name: 1.5}), 'nmr')


class TestADenseStack:
    """kron(space_part,stack) keeps the columns; the single-column shape does not move."""

    def test_a_coil_stack_keeps_its_columns(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho'], coil=states['coil_stack'], sum_up=False)
        coil = doublerot(spin_system, _received, parameters, 'nmr')[0]['coil']
        assert coil.shape == (SPC_DIM * 4, 2)
        assert np.array_equal(coil, np.kron(np.ones((SPC_DIM, 1)), states['coil_stack']))

    def test_a_powder_rho0_stack_keeps_its_columns(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho_stack'], coil=states['coil'], sum_up=False)
        rho0 = doublerot(spin_system, _received, parameters, 'nmr')[0]['rho0']
        assert rho0.shape == (SPC_DIM * 4, 2)
        assert np.array_equal(rho0, np.kron(np.ones((SPC_DIM, 1)) / SPC_DIM, states['rho_stack']))

    def test_a_single_crystal_rho0_stack_starts_at_twelve_o_clock(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho_stack'], coil=states['coil'], grid='single_crystal', sum_up=False)
        rho0 = doublerot(spin_system, _received, parameters, 'nmr')[0]['rho0']
        assert rho0.shape == (SPC_DIM * 4, 2)
        assert np.array_equal(rho0[:4, :], states['rho_stack'])
        assert np.count_nonzero(rho0[4:, :]) == 0

    def test_a_coil_stack_gives_matlab_s_trajectories(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho'], coil=states['coil_stack'])
        answer = doublerot(spin_system, _multichannel, parameters, 'nmr')
        assert np.allclose(_matlab_order(answer), MATLAB_COIL_STACK, rtol=0.0, atol=1e-12)

    def test_a_rho0_stack_gives_matlab_s_trajectories(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho_stack'], coil=states['coil'])
        answer = doublerot(spin_system, _observable, parameters, 'nmr')
        assert np.allclose(_matlab_order(answer), MATLAB_RHO_STACK, rtol=0.0, atol=1e-12)

    def test_a_single_crystal_rho0_stack_gives_matlab_s_trajectories(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho_stack'], coil=states['coil'], grid='single_crystal')
        answer = doublerot(spin_system, _observable, parameters, 'nmr')
        assert np.allclose(_matlab_order(answer), MATLAB_CRYSTAL_RHO_STACK, rtol=0.0, atol=1e-12)


class TestASingleColumnDoesNotMove:
    """The spellings that worked before all reach the sequence as the same one column."""

    @pytest.mark.parametrize(
        'spell',
        [
            lambda column: column,
            lambda column: column.ravel(),
            lambda column: column.T,
            lambda column: sps.csc_matrix(column),
        ],
        ids=['column', 'one_dimensional', 'row', 'sparse'],
    )
    def test_each_spelling_gives_the_same_column(self, spell):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=spell(states['rho']), coil=spell(states['coil']), sum_up=False)
        received = doublerot(spin_system, _received, parameters, 'nmr')[0]
        assert np.array_equal(received['rho0'], np.kron(np.ones((SPC_DIM, 1)) / SPC_DIM, states['rho']))
        assert np.array_equal(received['coil'], np.kron(np.ones((SPC_DIM, 1)), states['coil']))


class _GridLoaded(Exception):
    """Raised by the recording stand-in for matload, once the grid has been read."""


def test_the_grid_is_loaded_through_matload_as_float64_columns(monkeypatch):
    """The grid columns are doubles, as MATLAB's load returns them, and keep the stored values."""
    import importlib

    import scipy.io

    from spintropy import matload

    module = importlib.import_module('spintropy.kernel.contexts.doublerot')
    loaded = []

    def recording_matload(path):
        loaded.append((path, matload(path)))
        raise _GridLoaded

    monkeypatch.setattr(module, 'matload', recording_matload)
    spin_system = _proton()
    states = _states(spin_system)
    parameters = _parameters(rho0=states['rho'], coil=states['coil'])
    with pytest.raises(_GridLoaded):
        doublerot(spin_system, _received, parameters, 'nmr')
    path, grid = loaded[0]
    stored = scipy.io.loadmat(path)
    for name in ('alphas', 'betas', 'gammas', 'weights'):
        assert grid[name].dtype == np.float64
        assert np.array_equal(grid[name], stored[name].astype(np.float64))


def _generator(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: hands back the generator, through the dict branch of the sum."""
    return {'H': H}


def _returning(value, spin_system, parameters, H, R, K):
    """Pulse sequence stand-in, bound with functools.partial because parfor refuses a closure: hands back the value."""
    return value


def _grid_with_weights(weights):
    """A stand-in for matload: a grid at one orientation, repeated, with the weights given."""
    count = len(weights)
    zeros = np.zeros((count, 1))
    return lambda path: {'alphas': zeros, 'betas': zeros, 'gammas': zeros, 'weights': np.array(weights).reshape(-1, 1)}


class TestAListAnswer:
    """A pulse sequence that returns a list, as impound does; MATLAB scales a cell by element."""

    def test_impound_comes_through_one_orientation_of_unit_weight(self):
        spin_system = _proton()
        states = _states(spin_system)
        answer = doublerot(
            spin_system, impound, _parameters(rho0=states['rho'], coil=states['coil'], grid='single_crystal'), 'nmr'
        )
        assert isinstance(answer, list)
        assert len(answer) == 5
        seen = doublerot(
            spin_system, _generator, _parameters(rho0=states['rho'], coil=states['coil'], grid='single_crystal'), 'nmr'
        )
        assert np.array_equal(_dense(answer[2]), _dense(seen['H']))

    def test_every_element_comes_back_as_the_sequence_returned_it(self):
        # Objects that compare only by identity, so that no element can pass for another
        elements = [object() for _ in range(5)]
        spin_system = _proton()
        states = _states(spin_system)
        answer = doublerot(
            spin_system,
            partial(_returning, elements),
            _parameters(rho0=states['rho'], coil=states['coil'], grid='single_crystal'),
            'nmr',
        )
        assert [id(element) for element in answer] == [id(element) for element in elements]

    def test_an_array_answer_still_goes_through_the_product(self):
        # Only a list skips the weight, and numpy's product with an array makes a new one
        returned = np.array([1.0, 2.0])
        spin_system = _proton()
        states = _states(spin_system)
        answer = doublerot(
            spin_system,
            partial(_returning, returned),
            _parameters(rho0=states['rho'], coil=states['coil'], grid='single_crystal'),
            'nmr',
        )
        assert answer is not returned
        assert np.array_equal(answer, returned)

    @pytest.mark.parametrize('weights', [[0.5], [1.0, 0.0]], ids=['another_weight', 'two_orientations'])
    def test_any_other_grid_still_raises_where_the_m_would_sum_it(self, weights, monkeypatch):
        module = importlib.import_module('spintropy.kernel.contexts.doublerot')
        monkeypatch.setattr(module, 'matload', _grid_with_weights(weights))
        spin_system = _proton()
        states = _states(spin_system)
        with pytest.raises(TypeError, match='multiply sequence'):
            doublerot(spin_system, impound, _parameters(rho0=states['rho'], coil=states['coil']), 'nmr')


def test_the_grid_of_the_second_output_reaches_the_caller():
    """[answer,sph_grid]=doublerot(...) returns the grid; doublerot leaves it in the caller's parameters."""
    spin_system = _proton()
    states = _states(spin_system)
    parameters = _parameters(rho0=states['rho'], coil=states['coil'])
    doublerot(spin_system, _observable, parameters, 'nmr')
    assert set(parameters['sph_grid']) >= {'alphas', 'betas', 'gammas', 'weights'}
    assert parameters['sph_grid']['weights'].size == 12


def test_the_grid_left_with_the_caller_is_the_named_file_and_follows_the_next_call():
    """The .m's second output is the structure it loaded: a later call with another grid replaces the first."""
    spin_system = _proton()
    states = _states(spin_system)
    parameters = _parameters(rho0=states['rho'], coil=states['coil'])
    doublerot(spin_system, _observable, parameters, 'nmr')
    grid_file = Path(spin_system['sys']['root_dir'], 'kernel', 'grids', parameters['grid'] + '.mat')
    expected = matload(str(grid_file))
    for name in ('alphas', 'betas', 'gammas', 'weights'):
        np.testing.assert_array_equal(parameters['sph_grid'][name], expected[name])
    parameters['grid'] = 'icos_2ang_42pts'
    doublerot(spin_system, _observable, parameters, 'nmr')
    assert parameters['sph_grid']['weights'].size == 42


def _raising(spin_system, parameters, H, R, K):
    raise ValueError('the sequence refused')


def test_a_report_after_a_sequence_that_raises_still_reaches_the_output():
    """The .m silences its own copy of the system, so a raise in the loop leaves the caller's able to print."""
    spin_system = _proton()
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    states = _states(spin_system)
    parameters = _parameters(rho0=states['rho'], coil=states['coil'])
    with pytest.raises(ValueError, match='the sequence refused'):
        doublerot(spin_system, _raising, parameters, 'nmr')
    report(spin_system, 'after the refusal')
    assert 'after the refusal' in sink.getvalue()


def test_no_timing_line_is_reported_after_the_orientations():
    """The .m prints no 'orientations completed in' line; its other reports are still there."""
    spin_system = _proton()
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    states = _states(spin_system)
    parameters = _parameters(rho0=states['rho'], coil=states['coil'], verbose=1)
    doublerot(spin_system, _observable, parameters, 'nmr')
    assert 'powder simulation with 12 orientations.' in sink.getvalue()
    assert 'orientations completed' not in sink.getvalue()
