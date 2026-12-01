"""An integral float rank runs, and a dense stack of states keeps its columns.

Target: src/spintropy/kernel/contexts/singlerot.py

A MATLAB number literal is a double, so `parameters.max_rank=2` is a double
there, and `kron(ones(spc_dim,1),coil)` of an N-by-k coil is
(spc_dim*N)-by-k. singlerot's `_grumble` admits an integral float in the
same way, so `spc_dim` must become an integer before it sizes an array, and
a dense multi-column `rho0` or `coil` must keep its columns through the
`kron`: flattened row by row into one column, it would raise at the first
product with the Fokker-Planck generator.

What is asserted here:

- **An integral float gives what the integer gives**, and a fractional rank is
  still refused.
- **A stack reaches the pulse sequence with its columns**, each of them the
  `kron` of its own state.
- **The numbers are MATLAB's.** The reference values were read from MATLAB
  R2025b running `singlerot.m` on this input.
- **Nothing moves for a single column**, in any of the spellings that worked.

Coverage: SCOPE31-PARTIAL -- this pins the behaviours above. It is not full
coverage of src/spintropy/kernel/contexts/singlerot.py.
"""

from __future__ import annotations

import importlib
import io
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import acquire, basis, create, evolution, impound, matload, report, singlerot, state

MAX_RANK = 2
SPC_DIM = 2 * MAX_RANK + 1

# fmt: off
MATLAB_COIL_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 7.500000000000000e-01+0.000000000000000e+00j,
    2.183149776678538e-01+2.933834294378239e-03j, 6.866299553357076e-01+5.867668588756478e-03j,
    1.395500227949583e-01+1.929830972528801e-02j, 5.291000455899167e-01+3.859661945057601e-02j,
    5.059469075890905e-02+4.639109464004972e-02j, 3.511893815178182e-01+9.278218928009944e-02j,
])
MATLAB_RHO_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 2.183149776678538e-01+2.933834294378240e-03j,
    1.395500227949583e-01+1.929830972528801e-02j, 5.059469075890907e-02+4.639109464004973e-02j,
    1.250000000000000e-01-2.500000000000001e-01j, 1.120913231283051e-01-2.168480605206647e-01j,
    8.907332112276720e-02-1.299008679323143e-01j, 7.168844001950428e-02-2.739914343888419e-02j,
])
MATLAB_CRYSTAL_RHO_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 2.480355014386539e-01-3.102170774235913e-02j,
    2.422807242465374e-01-5.960859607679504e-02j, 2.331414846675210e-01-8.351311195730095e-02j,
    1.250000000000000e-01-2.500000000000001e-01j, 9.299604297696783e-02-2.635463553098335e-01j,
    6.153176604647363e-02-2.720850222849349e-01j, 3.305763037645953e-02-2.748980406461714e-01j,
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
        'max_rank': MAX_RANK,
        'rate': 2000.0,
        'axis': [1, 1, 1],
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


class TestAnIntegralFloatRank:
    """F(2.0) equals F(2), and only an integral float gets through."""

    @pytest.mark.parametrize('rank', [2.0, np.float64(2.0), np.int64(2)])
    def test_it_gives_what_the_integer_gives(self, rank):
        spin_system = _proton()
        states = _states(spin_system)
        common = {'rho0': states['rho'], 'coil': states['coil']}
        expected = singlerot(spin_system, _observable, _parameters(**common), 'nmr')
        answer = singlerot(spin_system, _observable, _parameters(max_rank=rank, **common), 'nmr')
        assert np.array_equal(answer, expected)

    def test_the_caller_keeps_the_rank_it_passed(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(max_rank=2.0, rho0=states['rho'], coil=states['coil'])
        singlerot(spin_system, _observable, parameters, 'nmr')
        assert isinstance(parameters['max_rank'], float)

    def test_a_fractional_rank_is_still_refused(self):
        spin_system = _proton()
        with pytest.raises(ValueError, match='max_rank must be a positive real integer'):
            singlerot(spin_system, _observable, _parameters(max_rank=2.5), 'nmr')


class TestADenseStack:
    """kron(space_part,stack) keeps the columns; the single-column shape does not move."""

    def test_a_coil_stack_keeps_its_columns(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho'], coil=states['coil_stack'], sum_up=False)
        coil = singlerot(spin_system, _received, parameters, 'nmr')[0]['coil']
        assert coil.shape == (SPC_DIM * 4, 2)
        assert np.array_equal(coil, np.kron(np.ones((SPC_DIM, 1)), states['coil_stack']))

    def test_a_powder_rho0_stack_keeps_its_columns(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho_stack'], coil=states['coil'], sum_up=False)
        rho0 = singlerot(spin_system, _received, parameters, 'nmr')[0]['rho0']
        assert rho0.shape == (SPC_DIM * 4, 2)
        assert np.array_equal(rho0, np.kron(np.ones((SPC_DIM, 1)) / SPC_DIM, states['rho_stack']))

    def test_a_single_crystal_rho0_stack_starts_at_twelve_o_clock(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho_stack'], coil=states['coil'], grid='single_crystal', sum_up=False)
        rho0 = singlerot(spin_system, _received, parameters, 'nmr')[0]['rho0']
        assert rho0.shape == (SPC_DIM * 4, 2)
        assert np.array_equal(rho0[:4, :], states['rho_stack'])
        assert np.count_nonzero(rho0[4:, :]) == 0

    def test_dense_and_sparse_stacks_agree(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho'], sum_up=False)
        dense = singlerot(spin_system, _received, {**parameters, 'coil': states['coil_stack']}, 'nmr')
        stored = singlerot(spin_system, _received, {**parameters, 'coil': sps.csc_matrix(states['coil_stack'])}, 'nmr')
        assert np.array_equal(dense[0]['coil'], stored[0]['coil'])

    def test_a_coil_stack_gives_matlab_s_trajectories(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho'], coil=states['coil_stack'])
        answer = singlerot(spin_system, _multichannel, parameters, 'nmr')
        assert np.allclose(_matlab_order(answer), MATLAB_COIL_STACK, rtol=0.0, atol=1e-12)

    def test_a_rho0_stack_gives_matlab_s_trajectories(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho_stack'], coil=states['coil'])
        answer = singlerot(spin_system, _observable, parameters, 'nmr')
        assert np.allclose(_matlab_order(answer), MATLAB_RHO_STACK, rtol=0.0, atol=1e-12)

    def test_a_single_crystal_rho0_stack_gives_matlab_s_trajectories(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(rho0=states['rho_stack'], coil=states['coil'], grid='single_crystal')
        answer = singlerot(spin_system, _observable, parameters, 'nmr')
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
        received = singlerot(spin_system, _received, parameters, 'nmr')[0]
        assert np.array_equal(received['rho0'], np.kron(np.ones((SPC_DIM, 1)) / SPC_DIM, states['rho']))
        assert np.array_equal(received['coil'], np.kron(np.ones((SPC_DIM, 1)), states['coil']))


class _GridLoaded(Exception):
    """Raised by the recording stand-in for matload, once the grid has been read."""


def test_the_grid_is_loaded_through_matload_as_float64_columns(monkeypatch):
    """The grid columns are doubles, as MATLAB's load returns them, and keep the stored values."""
    import importlib

    import scipy.io

    from spintropy import matload

    module = importlib.import_module('spintropy.kernel.contexts.singlerot')
    loaded = []

    def recording_matload(path):
        loaded.append((path, matload(path)))
        raise _GridLoaded

    monkeypatch.setattr(module, 'matload', recording_matload)
    spin_system = _proton()
    states = _states(spin_system)
    parameters = _parameters(rho0=states['rho'], coil=states['coil'])
    with pytest.raises(_GridLoaded):
        singlerot(spin_system, _received, parameters, 'nmr')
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
        answer = singlerot(
            spin_system, impound, _parameters(rho0=states['rho'], coil=states['coil'], grid='single_crystal'), 'nmr'
        )
        assert isinstance(answer, list)
        assert len(answer) == 5
        seen = singlerot(
            spin_system, _generator, _parameters(rho0=states['rho'], coil=states['coil'], grid='single_crystal'), 'nmr'
        )
        assert np.array_equal(_dense(answer[2]), _dense(seen['H']))

    def test_every_element_comes_back_as_the_sequence_returned_it(self):
        # Objects that compare only by identity, so that no element can pass for another
        elements = [object() for _ in range(5)]
        spin_system = _proton()
        states = _states(spin_system)
        answer = singlerot(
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
        answer = singlerot(
            spin_system,
            partial(_returning, returned),
            _parameters(rho0=states['rho'], coil=states['coil'], grid='single_crystal'),
            'nmr',
        )
        assert answer is not returned
        assert np.array_equal(answer, returned)

    @pytest.mark.parametrize('weights', [[0.5], [1.0, 0.0]], ids=['another_weight', 'two_orientations'])
    def test_any_other_grid_still_raises_where_the_m_would_sum_it(self, weights, monkeypatch):
        module = importlib.import_module('spintropy.kernel.contexts.singlerot')
        monkeypatch.setattr(module, 'matload', _grid_with_weights(weights))
        spin_system = _proton()
        states = _states(spin_system)
        with pytest.raises(TypeError, match='multiply sequence'):
            singlerot(spin_system, impound, _parameters(rho0=states['rho'], coil=states['coil']), 'nmr')


class _FromTheSequence(Exception):
    """Raised by the pulse sequence, out of the orientation loop."""


def _raising(spin_system, parameters, H, R, K):
    raise _FromTheSequence


def _output_setting(spin_system, parameters, H, R, K):
    return spin_system['sys']['output']


def test_the_callers_output_setting_survives_an_error_in_the_loop():
    """singlerot.m silences its own copy of the struct, so an error leaves the caller's as it was."""
    spin_system = _proton()
    states = _states(spin_system)
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    with pytest.raises(_FromTheSequence):
        singlerot(spin_system, _raising, _parameters(rho0=states['rho'], coil=states['coil']), 'nmr')
    assert spin_system['sys']['output'] is sink


def test_the_pulse_sequence_is_still_silenced():
    """The silencing itself does not move: the sequence reads a hushed system."""
    spin_system = _proton()
    states = _states(spin_system)
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    parameters = _parameters(rho0=states['rho'], coil=states['coil'], sum_up=False)
    seen = singlerot(spin_system, _output_setting, parameters, 'nmr')
    assert set(seen) == {'hush'}
    assert spin_system['sys']['output'] is sink


def test_a_report_after_an_acquire_that_refuses_still_reaches_the_output():
    """Acquire without a coil raises in the loop, as singlerot.m's does, and later reports still print."""
    spin_system = _proton()
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    parameters = _parameters(rho0=_states(spin_system)['rho'], sweep=1000.0, npoints=8)
    with pytest.raises(ValueError, match='coil'):
        singlerot(spin_system, acquire, parameters, 'nmr')
    report(spin_system, 'after the refusal')
    assert 'after the refusal' in sink.getvalue()


def test_the_grid_left_with_the_caller_is_the_named_file_and_follows_the_next_call():
    """The .m's second output is the structure it loaded: a later call with another grid replaces the first."""
    spin_system = _proton()
    states = _states(spin_system)
    parameters = _parameters(rho0=states['rho'], coil=states['coil'])
    singlerot(spin_system, _observable, parameters, 'nmr')
    grid_file = Path(spin_system['sys']['root_dir'], 'kernel', 'grids', parameters['grid'])
    expected = matload(str(grid_file))
    for name in ('alphas', 'betas', 'gammas', 'weights'):
        np.testing.assert_array_equal(parameters['sph_grid'][name], expected[name])
    parameters['grid'] = 'icos_2ang_42pts'
    singlerot(spin_system, _observable, parameters, 'nmr')
    assert parameters['sph_grid']['weights'].size == 42


def test_the_run_time_line_is_reported_after_the_output_is_unsilenced():
    """singlerot.m reports 'powder average run time' last, so it prints at the default verbose setting."""
    spin_system = _proton()
    states = _states(spin_system)
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    parameters = _parameters(rho0=states['rho'], coil=states['coil'])
    singlerot(spin_system, _observable, parameters, 'nmr')
    printed = sink.getvalue()
    assert 'powder average run time: ' in printed
    assert printed.rstrip().endswith(' seconds')
    assert printed.index('returning powder averaged pulse sequence output') < printed.index('powder average run time')
    assert 'orientations completed in' not in printed


def test_the_progress_and_run_time_lines_read_as_num2str_prints_them(monkeypatch):
    """With a clock that reads 3 s, num2str(12/3) is '4' and num2str(3) is '3', where '{:.2f}' would print '4.00'."""
    import itertools
    import types

    # The clock reads zero once, for the start, and three seconds from then on
    ticks = itertools.chain([0.0], itertools.repeat(3.0))
    singlerot_module = importlib.import_module('spintropy.kernel.contexts.singlerot')
    monkeypatch.setattr(singlerot_module, 'time', types.SimpleNamespace(time=lambda: next(ticks)))

    # A console spin system with the default verbose setting
    spin_system = _proton()
    states = _states(spin_system)
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    singlerot(spin_system, _observable, _parameters(rho0=states['rho'], coil=states['coil']), 'nmr')
    printed = sink.getvalue().splitlines()

    # The two lines, in the words of singlerot.m, the run time last
    assert any(line.endswith(' 12/12 orientations done, 4 orientations per second.') for line in printed)
    assert printed[-1].endswith(' powder average run time: 3 seconds')
