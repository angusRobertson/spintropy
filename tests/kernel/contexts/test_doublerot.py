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
- **A rotor axis is a real numeric row of three**, as the .m's grumble requires:
  a column, text, booleans, a complex axis, a wrong count, a scalar and a
  three-dimensional array are refused with the .m's message, and a list, a
  tuple, a flat array and a (1, 3) array give the same answer.

Coverage: SCOPE31-PARTIAL -- this pins the behaviours above. It is not full
coverage of src/spintropy/kernel/contexts/doublerot.py.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Polyadic, acquire, basis, create, doublerot, evolution, impound, matload, report, state

SPC_DIM = 9

# fmt: off
MATLAB_COIL_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 7.500000000000000e-01+0.000000000000000e+00j,
    2.188226562091531e-01+3.754593580607854e-03j, 6.876453124183062e-01+7.509187161215707e-03j,
    1.464895663054944e-01+2.392945039822341e-02j, 5.429791326109888e-01+4.785890079644683e-02j,
    7.755816950085817e-02+5.433284327858353e-02j, 4.051163390017164e-01+1.086656865571671e-01j,
])
MATLAB_RHO_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 2.188226562091531e-01+3.754593580607854e-03j,
    1.464895663054944e-01+2.392945039822341e-02j, 7.755816950085817e-02+5.433284327858353e-02j,
    1.250000000000000e-01-2.500000000000001e-01j, 1.131659216851844e-01-2.169453594188491e-01j,
    9.717423355097063e-02-1.345248411063827e-01j, 9.311192802901261e-02-5.039174786156639e-02j,
])
MATLAB_CRYSTAL_RHO_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 2.480496971240315e-01-3.061281963367618e-02j,
    2.425027706008558e-01-5.644989926762017e-02j, 2.342237858074463e-01-7.346331572530508e-02j,
    1.250000000000000e-01-2.500000000000001e-01j, 9.341202892833958e-02-2.633561069408697e-01j,
    6.480148603280775e-02-2.707277202346659e-01j, 4.364857717841810e-02-2.709554436700989e-01j,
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


class TestTheRotorAxes:
    """Each axis must be numeric, real, a row and three elements long, as isnumeric, isreal, isrow and numel test it."""

    @pytest.mark.parametrize('name', ['axis_outer', 'axis_inner'])
    @pytest.mark.parametrize(
        'axis',
        [
            np.array([[0.0], [0.0], [1.0]]),
            np.array(['0', '0', '1']),
            ['0', '0', '1'],
            np.array([False, False, True]),
            [False, False, True],
            np.array([0.0, 0.0, 1j]),
            [0.0, 1.0],
            np.zeros((1, 1, 3)),
            1.0,
        ],
        ids=[
            'column',
            'text_array',
            'text_list',
            'boolean_array',
            'boolean_list',
            'complex',
            'two_elements',
            'three_dimensional',
            'scalar',
        ],
    )
    def test_anything_but_a_real_numeric_row_of_three_is_refused(self, name, axis):
        spin_system = _proton()
        message = '^' + re.escape('parameters.' + name + ' must be a row vector of three real numbers.') + '$'
        with pytest.raises(ValueError, match=message):
            doublerot(spin_system, _observable, _parameters(**{name: axis}), 'nmr')

    @pytest.mark.parametrize(
        'spell',
        [list, tuple, np.array, lambda axis: np.array([axis])],
        ids=['list', 'tuple', 'flat_array', 'row_array'],
    )
    def test_each_spelling_of_a_row_gives_the_same_answer(self, spell):
        spin_system = _proton()
        states = _states(spin_system)
        common = {'rho0': states['rho'], 'coil': states['coil']}
        expected = doublerot(spin_system, _observable, _parameters(**common), 'nmr')
        axes = {'axis_outer': spell([1, 1, 1]), 'axis_inner': spell([0, 0, 1])}
        answer = doublerot(spin_system, _observable, _parameters(**axes, **common), 'nmr')
        assert np.array_equal(answer, expected)


class TestTheRotorAxesAsMatlabConcatenatesThem:
    """MATLAB's [0;0;1] is a column and isrow refuses it; [false 0 true] is a double row and int32 is numeric."""

    @pytest.mark.parametrize('name', ['axis_outer', 'axis_inner'])
    def test_a_column_written_as_nested_lists_is_refused(self, name):
        message = '^' + re.escape('parameters.' + name + ' must be a row vector of three real numbers.') + '$'
        with pytest.raises(ValueError, match=message):
            doublerot(_proton(), _observable, _parameters(**{name: [[0.0], [0.0], [1.0]]}), 'nmr')

    def test_a_nested_row_a_mixed_boolean_row_and_an_integer_row_give_the_list_answer(self):
        spin_system = _proton()
        states = _states(spin_system)
        common = {'rho0': states['rho'], 'coil': states['coil']}
        expected = doublerot(spin_system, _observable, _parameters(**common), 'nmr')
        axes = {'axis_outer': [[1, 1, 1]], 'axis_inner': [False, 0, True]}
        assert np.array_equal(doublerot(spin_system, _observable, _parameters(**axes, **common), 'nmr'), expected)
        axes = {'axis_outer': np.array([1, 1, 1], dtype=np.int32), 'axis_inner': np.array([[0, 0, 1]], dtype=np.int8)}
        assert np.array_equal(doublerot(spin_system, _observable, _parameters(**axes, **common), 'nmr'), expected)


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


# ------------------------------------------- the FFT double-rotation route --
# With 'polyadic' in sys.enable, in a Liouville formalism, the two rotor derivatives are applied by FFT and the
# Hamiltonian blocks, relaxation and kinetics stay as factors: the sequence is handed three polyadics.


LIOUVILLE_FORMALISMS = ['sphten-liouv', 'zeeman-liouv']


def _anisotropic_proton(formalism, relaxing=False):
    """One proton with an axial shielding tensor, and T1/T2 relaxation when asked."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    inter: dict = {'zeeman': {'eigs': [[-2.0, -2.0, 4.0]], 'euler': [[0.0, 0.0, 0.0]]}}
    if relaxing:
        inter.update(relaxation=['t1_t2'], equilibrium='zero', rlx_keep='secular', r1_rates=[13.0], r2_rates=[7.0])
    return basis(create(sys_spec, inter), {'formalism': formalism, 'approximation': 'none'})


def _with_enable(spin_system, enable):
    """The system with sys.enable replaced."""
    return {**spin_system, 'sys': {**spin_system['sys'], 'enable': list(enable)}}


def _handed_over(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: hands back what the context handed it."""
    return {'H': H, 'R': R, 'K': K, 'enable': list(spin_system['sys']['enable'])}


def _rotor_parameters(spin_system, **extra):
    parameters = {
        'spins': ['1H'],
        'offset': [0.0],
        'sweep': 2000.0,
        'npoints': 8,
        'rank_outer': 1,
        'rank_inner': 2,
        'rate_outer': 800.0,
        'rate_inner': 2400.0,
        'axis_outer': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'axis_inner': [np.sqrt(20 - 2 * np.sqrt(30)), 0, np.sqrt(15 + 2 * np.sqrt(30))],
        'grid': 'single_crystal',
        'serial': True,
        'verbose': 0,
        'decouple': [],
    }
    if spin_system['bas']['formalism'] in LIOUVILLE_FORMALISMS:
        parameters['rho0'] = state(spin_system, 'L+', '1H')
        parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters.update(extra)
    return parameters


def _complex_columns(dimension):
    """Two complex columns with no symmetry."""
    ramp = np.arange(1, 2 * dimension + 1)
    return (np.sin(ramp) + 1j * np.cos(ramp)).reshape(dimension, 2, order='F')


def _opened(operator) -> np.ndarray:
    """The dense matrix of a sparse matrix, an array, or a polyadic with numeric cores."""
    return operator.inflate().toarray() if isinstance(operator, Polyadic) else _dense(operator)


# fmt: off
# MATLAB R2025b, doublerot.m with @acquire and sys.enable={'polyadic'}: the anisotropic proton with T1/T2 relaxation
# in sphten-liouv, ranks 1 (outer) and 2 (inner), rates 800 and 2400 Hz, grid single_crystal, 8 points
MATLAB_FFT_FID = np.array([
    5.000000000000001e-01+0.000000000000000e+00j, 6.880009021652261e-02+5.315512595960656e-01j,
    -3.632950179381194e-01-1.046914555607707e-01j, 1.925096270934402e-01-4.678893456153031e-02j,
    -1.940634147985505e-02+2.937127605226849e-01j, -5.545969181512599e-01-6.124949121773168e-02j,
    1.718043179792065e-01-5.659561398564735e-01j, 3.842447307190249e-01+7.711207558359993e-02j,
])
# fmt: on


class TestTheFftDoubleRotationRoute:
    """'polyadic' in sys.enable keeps the generator, relaxation and kinetics as polyadics, in Liouville space."""

    @pytest.mark.parametrize('formalism', LIOUVILLE_FORMALISMS)
    def test_polyadic_hands_the_sequence_three_polyadics(self, formalism):
        spin_system = _with_enable(_anisotropic_proton(formalism), ['polyadic'])
        handed = doublerot(spin_system, _handed_over, _rotor_parameters(spin_system, sum_up=False), 'nmr')[0]
        assert isinstance(handed['H'], Polyadic)
        assert isinstance(handed['R'], Polyadic)
        assert isinstance(handed['K'], Polyadic)
        with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
            handed['H'].inflate()

    @pytest.mark.parametrize('formalism', LIOUVILLE_FORMALISMS)
    @pytest.mark.parametrize('enable', [[], ['greedy']])
    def test_without_polyadic_the_sequence_gets_three_matrices(self, formalism, enable):
        spin_system = _with_enable(_anisotropic_proton(formalism), enable)
        handed = doublerot(spin_system, _handed_over, _rotor_parameters(spin_system, sum_up=False), 'nmr')[0]
        dimension = 15 * spin_system['bas']['basis'].shape[0]
        for name in ('H', 'R', 'K'):
            assert not isinstance(handed[name], Polyadic)
            assert handed[name].shape == (dimension, dimension)

    @pytest.mark.parametrize('formalism', LIOUVILLE_FORMALISMS)
    @pytest.mark.parametrize(
        'rate_outer, rate_inner, rank_outer, rank_inner',
        [(800.0, 2400.0, 1, 2), (-800.0, 1300.0, 2, 1), (0.0, -1100.0, 1, 2), (700.0, 0.0, 1, 1)],
    )
    def test_the_implicit_generator_acts_as_the_explicit_one(
        self, formalism, rate_outer, rate_inner, rank_outer, rank_inner
    ):
        spin_system = _anisotropic_proton(formalism)
        parameters = _rotor_parameters(
            spin_system,
            sum_up=False,
            rate_outer=rate_outer,
            rate_inner=rate_inner,
            rank_outer=rank_outer,
            rank_inner=rank_inner,
        )
        explicit = doublerot(_with_enable(spin_system, []), _handed_over, dict(parameters), 'nmr')[0]['H']
        implicit = doublerot(_with_enable(spin_system, ['polyadic']), _handed_over, dict(parameters), 'nmr')[0]['H']
        explicit = _dense(explicit)
        columns = _complex_columns(explicit.shape[0])
        reference = explicit @ columns
        tolerance = 1e-12 * np.abs(reference).max()
        np.testing.assert_allclose(implicit @ columns, reference, rtol=0, atol=tolerance)
        np.testing.assert_allclose(implicit.conj().T @ columns, explicit.conj().T @ columns, rtol=0, atol=tolerance)

    def test_the_outer_and_inner_rotors_are_not_interchanged(self):
        # Unequal ranks and rates: swapping the two derivative factors changes the generator
        spin_system = _anisotropic_proton('sphten-liouv')
        parameters = _rotor_parameters(spin_system, sum_up=False)
        swapped = {
            **parameters,
            'rate_outer': parameters['rate_inner'],
            'rate_inner': parameters['rate_outer'],
        }
        system = _with_enable(spin_system, ['polyadic'])
        generator = doublerot(system, _handed_over, dict(parameters), 'nmr')[0]['H']
        other = doublerot(system, _handed_over, dict(swapped), 'nmr')[0]['H']
        columns = _complex_columns(generator.shape[0])
        assert np.abs(generator @ columns - other @ columns).max() > 1.0

    def test_relaxation_and_kinetics_are_the_projected_superoperators(self):
        spin_system = _anisotropic_proton('sphten-liouv', relaxing=True)
        parameters = _rotor_parameters(spin_system, sum_up=False)
        explicit = doublerot(_with_enable(spin_system, []), _handed_over, dict(parameters), 'nmr')[0]
        implicit = doublerot(_with_enable(spin_system, ['polyadic']), _handed_over, dict(parameters), 'nmr')[0]
        for name in ('R', 'K'):
            np.testing.assert_array_equal(_opened(implicit[name]), _dense(explicit[name]))
        assert np.abs(_dense(explicit['R'])).max() > 0

    @pytest.mark.parametrize('formalism', ['zeeman-hilb', 'zeeman-wavef'])
    def test_hilbert_space_keeps_its_explicit_route(self, formalism):
        spin_system = _anisotropic_proton(formalism)
        parameters = _rotor_parameters(spin_system, sum_up=False)
        explicit = doublerot(_with_enable(spin_system, []), _handed_over, dict(parameters), 'nmr')[0]
        implicit = doublerot(_with_enable(spin_system, ['polyadic']), _handed_over, dict(parameters), 'nmr')[0]
        assert isinstance(implicit['H'], list) and len(implicit['H']) == len(explicit['H']) == 15
        for implicit_block, explicit_block in zip(implicit['H'], explicit['H']):
            np.testing.assert_array_equal(_dense(implicit_block), _dense(explicit_block))
        assert not isinstance(implicit['R'], Polyadic) and not isinstance(implicit['K'], Polyadic)

    @pytest.mark.parametrize('formalism', ['zeeman-hilb', 'sphten-liouv'])
    def test_the_sequence_still_sees_the_callers_option_list(self, formalism):
        # The explicit derivative is asked of a copy of the system, so 'polyadic' stays where the caller put it
        spin_system = _with_enable(_anisotropic_proton(formalism), ['greedy', 'polyadic'])
        handed = doublerot(spin_system, _handed_over, _rotor_parameters(spin_system, sum_up=False), 'nmr')[0]
        assert handed['enable'] == ['greedy', 'polyadic']
        assert spin_system['sys']['enable'] == ['greedy', 'polyadic']

    @pytest.mark.parametrize(
        'formalism, rate_outer, rate_inner, grid, rank_outer',
        [
            ('sphten-liouv', 800.0, 2400.0, 'single_crystal', 1),
            ('zeeman-liouv', 800.0, 2400.0, 'single_crystal', 1),
            ('sphten-liouv', 800.0, 2400.0, 'icos_2ang_12pts', 1),
            ('sphten-liouv', -800.0, 1300.0, 'single_crystal', 1),
            ('zeeman-liouv', -800.0, 1300.0, 'single_crystal', 1),
            ('sphten-liouv', 0.0, -1100.0, 'single_crystal', 1),
            ('zeeman-liouv', 0.0, -1100.0, 'single_crystal', 1),
            ('sphten-liouv', 800.0, 2400.0, 'single_crystal', 0),
            ('zeeman-liouv', 800.0, 2400.0, 'single_crystal', 0),
        ],
    )
    def test_acquisition_gives_the_explicit_fid(self, formalism, rate_outer, rate_inner, grid, rank_outer):
        spin_system = _anisotropic_proton(formalism, relaxing=(formalism == 'sphten-liouv'))
        parameters = _rotor_parameters(
            spin_system, rate_outer=rate_outer, rate_inner=rate_inner, grid=grid, rank_outer=rank_outer
        )
        explicit = np.asarray(doublerot(_with_enable(spin_system, []), acquire, dict(parameters), 'nmr'))
        implicit = np.asarray(doublerot(_with_enable(spin_system, ['polyadic']), acquire, dict(parameters), 'nmr'))
        assert implicit.shape == explicit.shape
        np.testing.assert_allclose(implicit, explicit, rtol=0, atol=1e-8 * np.linalg.norm(explicit))

    def test_the_fid_is_the_one_matlab_computes(self):
        spin_system = _with_enable(_anisotropic_proton('sphten-liouv', relaxing=True), ['polyadic'])
        parameters = _rotor_parameters(spin_system)
        fid = _matlab_order(doublerot(spin_system, acquire, parameters, 'nmr'))
        np.testing.assert_allclose(fid, MATLAB_FFT_FID, rtol=0, atol=1e-12 * np.linalg.norm(MATLAB_FFT_FID))

    @pytest.mark.parametrize('enable, uploads', [(['polyadic', 'gpu'], 3), (['polyadic'], 0), (['gpu'], 0), ([], 0)])
    def test_the_three_polyadics_are_uploaded_only_with_gpu(self, monkeypatch, enable, uploads):
        doublerot_module = importlib.import_module('spintropy.kernel.contexts.doublerot')
        uploaded = []

        def recording_upload(operator):
            uploaded.append(operator)
            return operator

        monkeypatch.setattr(doublerot_module, 'gpu_array', recording_upload)
        spin_system = _with_enable(_anisotropic_proton('sphten-liouv'), enable)
        handed = doublerot(spin_system, _handed_over, _rotor_parameters(spin_system, sum_up=False), 'nmr')[0]
        assert len(uploaded) == uploads
        if uploads:
            assert uploaded[0] is handed['H'] and uploaded[1] is handed['R'] and uploaded[2] is handed['K']


class TestTheExplicitRouteIsUnchanged:
    """Without 'polyadic' the generator is the block-diagonal Hamiltonian plus the two rotor turning terms."""

    def test_the_generator_is_the_hand_built_kronecker_sum(self):
        from spintropy import fourdif

        spin_system = _with_enable(_anisotropic_proton('sphten-liouv'), [])
        parameters = _rotor_parameters(spin_system, sum_up=False)
        handed = doublerot(spin_system, _handed_over, dict(parameters), 'nmr')[0]
        generator = _dense(handed['H'])

        # The rotor turning part is anti-Hermitian times i, and the Hamiltonian part is block-diagonal
        explicit_system: dict = {'sys': {'enable': []}}
        _, d_inner = fourdif(explicit_system, 5, 1)
        _, d_outer = fourdif(explicit_system, 3, 1)
        spn_dim = spin_system['bas']['basis'].shape[0]
        turning = (
            2
            * np.pi
            * np.kron(
                parameters['rate_outer'] * np.kron(d_outer, np.eye(5))
                + parameters['rate_inner'] * np.kron(np.eye(3), d_inner),
                np.eye(spn_dim),
            )
        )
        blocks = generator - 1j * turning
        for row in range(15):
            for column in range(15):
                if row != column:
                    block = blocks[row * spn_dim : (row + 1) * spn_dim, column * spn_dim : (column + 1) * spn_dim]
                    assert np.abs(block).max() <= 1e-9 * np.abs(turning).max()
