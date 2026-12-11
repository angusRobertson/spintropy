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

from spintropy import Polyadic, acquire, basis, create, evolution, impound, matload, report, singlerot, state

MAX_RANK = 2
SPC_DIM = 2 * MAX_RANK + 1

# fmt: off
MATLAB_COIL_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 7.500000000000000e-01+0.000000000000000e+00j,
    2.183149777493562e-01+2.933834284051272e-03j, 6.866299554987126e-01+5.867668568102545e-03j,
    1.395500230412647e-01+1.929830966158317e-02j, 5.291000460825295e-01+3.859661932316633e-02j,
    5.059469109970875e-02+4.639109452671959e-02j, 3.511893821994176e-01+9.278218905343918e-02j,
])
MATLAB_RHO_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 2.183149777493562e-01+2.933834284051272e-03j,
    1.395500230412647e-01+1.929830966158317e-02j, 5.059469109970875e-02+4.639109452671959e-02j,
    1.250000000000000e-01-2.500000000000001e-01j, 1.120913231587294e-01-2.168480606073306e-01j,
    8.907332118221552e-02-1.299008682104731e-01j, 7.168844007657396e-02-2.739914383634895e-02j,
])
MATLAB_CRYSTAL_RHO_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 2.480355014440596e-01-3.102170769982860e-02j,
    2.422807242676834e-01-5.960859599633381e-02j, 2.331414847133534e-01-8.351311184765893e-02j,
    1.250000000000000e-01-2.500000000000001e-01j, 9.299604302220121e-02-2.635463552939739e-01j,
    6.153176613750789e-02-2.720850222658504e-01j, 3.305763050901782e-02-2.748980406371830e-01j,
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


# ------------------------------------------------ the FFT rotor derivative --
# With 'polyadic' in sys.enable the Liouville rotor turning generator is applied by FFT: the sequence is handed a
# polyadic generator that acts as the sparse one does and has no matrix behind it.


LIOUVILLE_FORMALISMS = ['sphten-liouv', 'zeeman-liouv']


def _anisotropic_proton(formalism, relaxing=False):
    """One proton with an axial shielding tensor, and T1/T2 relaxation when asked."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    inter: dict = {'zeeman': {'eigs': [[-2.0, -2.0, 4.0]], 'euler': [[0.0, 0.0, 0.0]]}}
    if relaxing:
        inter.update(relaxation=['t1_t2'], equilibrium='zero', rlx_keep='secular', r1_rates=[13.0], r2_rates=[7.0])
    return basis(create(sys_spec, inter), {'formalism': formalism, 'approximation': 'none'})


def _proton_carbon_pair(formalism):
    """A coupled proton and carbon, the proton with an anisotropic shift."""
    sys_spec = {'magnet': 1.0, 'isotopes': ['1H', '13C'], 'output': 'hush'}
    inter = {
        'zeeman': {
            'scalar': [1.0, 2.0],
            'eigs': [[0.0, 10.0, 20.0], [0.0, 0.0, 0.0]],
            'euler': [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
        'coupling': {'scalar': [[0.0, 100.0], [100.0, 0.0]]},
    }
    return basis(create(sys_spec, inter), {'formalism': formalism, 'approximation': 'none'})


def _with_enable(spin_system, enable):
    """The system with sys.enable replaced."""
    return {**spin_system, 'sys': {**spin_system['sys'], 'enable': list(enable)}}


def _handed_over(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: hands back what the context handed it."""
    return {'H': H, 'R': R, 'K': K}


def _rotor_parameters(spin_system, **extra):
    parameters = {
        'spins': ['1H'],
        'offset': [0.0],
        'sweep': 2000.0,
        'npoints': 8,
        'max_rank': 2,
        'rate': 800.0,
        'axis': [1, 1, 1],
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


# fmt: off
# MATLAB R2025b, singlerot.m with @acquire and sys.enable={'polyadic'}: the anisotropic proton with T1/T2 relaxation
# in sphten-liouv, max_rank 2, rate 800 Hz, axis [1 1 1], grid leb_2ang_rank_5, sweep 2000 Hz, 8 points
MATLAB_FFT_FID = np.array([
    5.000000000000009e-01+0.000000000000000e+00j, 1.010732848787909e-01+6.151796077347722e-02j,
    2.270083311146620e-01-1.326365083648648e-01j, 2.587419849861607e-01-5.838996993758269e-03j,
    4.911572257794464e-02-1.655703739451134e-02j, 1.405859014872327e-01+7.158016358151495e-02j,
    8.642330910023227e-02-7.606257446396876e-04j, 1.056191863948852e-01+2.278377247003500e-01j,
])
# fmt: on


class TestTheFftRotorDerivative:
    """'polyadic' in sys.enable switches the rotor derivative to an FFT action, in the Liouville formalisms."""

    @pytest.mark.parametrize('formalism', LIOUVILLE_FORMALISMS)
    def test_polyadic_hands_the_sequence_an_action_only_generator(self, formalism):
        spin_system = _with_enable(_anisotropic_proton(formalism), ['polyadic'])
        handed = singlerot(spin_system, _handed_over, _rotor_parameters(spin_system, sum_up=False), 'nmr')[0]
        assert isinstance(handed['H'], Polyadic)
        with pytest.raises(ValueError, match='function handle cores cannot be materialised'):
            handed['H'].inflate()

    @pytest.mark.parametrize('formalism', LIOUVILLE_FORMALISMS)
    @pytest.mark.parametrize('enable', [[], ['greedy']])
    def test_without_polyadic_the_generator_is_a_matrix(self, formalism, enable):
        spin_system = _with_enable(_anisotropic_proton(formalism), enable)
        handed = singlerot(spin_system, _handed_over, _rotor_parameters(spin_system, sum_up=False), 'nmr')[0]
        assert not isinstance(handed['H'], Polyadic)
        assert handed['H'].shape == (5 * spin_system['bas']['basis'].shape[0],) * 2

    @pytest.mark.parametrize('formalism', LIOUVILLE_FORMALISMS)
    @pytest.mark.parametrize('max_rank, rate', [(1, 500.0), (2, -800.0), (3, 12345.0)])
    def test_the_implicit_generator_acts_as_the_explicit_one(self, formalism, max_rank, rate):
        spin_system = _anisotropic_proton(formalism)
        parameters = _rotor_parameters(spin_system, sum_up=False, max_rank=max_rank, rate=rate)
        explicit = singlerot(_with_enable(spin_system, []), _handed_over, dict(parameters), 'nmr')[0]['H']
        implicit = singlerot(_with_enable(spin_system, ['polyadic']), _handed_over, dict(parameters), 'nmr')[0]['H']
        explicit = _dense(explicit)
        columns = _complex_columns(explicit.shape[0])
        reference = explicit @ columns
        tolerance = 1e-12 * np.abs(reference).max()
        np.testing.assert_allclose(implicit @ columns, reference, rtol=0, atol=tolerance)
        np.testing.assert_allclose(implicit.conj().T @ columns, explicit.conj().T @ columns, rtol=0, atol=tolerance)

    def test_relaxation_and_kinetics_stay_kronecker_products(self):
        spin_system = _anisotropic_proton('sphten-liouv', relaxing=True)
        parameters = _rotor_parameters(spin_system, sum_up=False)
        explicit = singlerot(_with_enable(spin_system, []), _handed_over, dict(parameters), 'nmr')[0]
        implicit = singlerot(_with_enable(spin_system, ['polyadic']), _handed_over, dict(parameters), 'nmr')[0]
        for name in ('R', 'K'):
            assert sps.issparse(implicit[name])
            assert abs(implicit[name] - explicit[name]).nnz == 0
        assert explicit['R'].nnz > 0

    @pytest.mark.parametrize('formalism', LIOUVILLE_FORMALISMS)
    def test_a_rotor_of_rank_zero_has_one_point_and_no_derivative(self, formalism):
        spin_system = _anisotropic_proton(formalism)
        parameters = _rotor_parameters(spin_system, sum_up=False, max_rank=0)
        explicit = singlerot(_with_enable(spin_system, []), _handed_over, dict(parameters), 'nmr')[0]['H']
        implicit = singlerot(_with_enable(spin_system, ['polyadic']), _handed_over, dict(parameters), 'nmr')[0]['H']
        assert not isinstance(implicit, Polyadic)
        np.testing.assert_array_equal(_dense(implicit), _dense(explicit))

    @pytest.mark.parametrize('formalism', ['zeeman-hilb', 'zeeman-wavef'])
    def test_hilbert_space_gets_the_same_hamiltonian_stack(self, formalism):
        spin_system = _anisotropic_proton(formalism)
        parameters = _rotor_parameters(spin_system, sum_up=False)
        explicit = singlerot(_with_enable(spin_system, []), _handed_over, dict(parameters), 'nmr')[0]['H']
        implicit = singlerot(_with_enable(spin_system, ['polyadic']), _handed_over, dict(parameters), 'nmr')[0]['H']
        assert isinstance(implicit, list) and len(implicit) == len(explicit) == 5
        for implicit_block, explicit_block in zip(implicit, explicit):
            np.testing.assert_array_equal(_dense(implicit_block), _dense(explicit_block))

    @pytest.mark.parametrize('formalism', LIOUVILLE_FORMALISMS)
    @pytest.mark.parametrize(
        'max_rank, rate, grid',
        [(0, 500.0, 'single_crystal'), (1, -500.0, 'single_crystal'), (2, 800.0, 'leb_2ang_rank_5')],
    )
    def test_acquisition_gives_the_explicit_fid(self, formalism, max_rank, rate, grid):
        spin_system = _anisotropic_proton(formalism, relaxing=(formalism == 'sphten-liouv'))
        parameters = _rotor_parameters(spin_system, max_rank=max_rank, rate=rate, grid=grid)
        explicit = np.asarray(singlerot(_with_enable(spin_system, []), acquire, dict(parameters), 'nmr'))
        implicit = np.asarray(singlerot(_with_enable(spin_system, ['polyadic']), acquire, dict(parameters), 'nmr'))
        assert implicit.shape == explicit.shape
        np.testing.assert_allclose(implicit, explicit, rtol=0, atol=1e-10 * np.linalg.norm(explicit))

    def test_decoupled_acquisition_gives_the_explicit_fid(self):
        spin_system = _proton_carbon_pair('sphten-liouv')
        parameters = _rotor_parameters(spin_system, max_rank=1, rate=500.0, sweep=1000.0, npoints=4, decouple=['13C'])
        explicit = np.asarray(singlerot(_with_enable(spin_system, []), acquire, dict(parameters), 'nmr'))
        implicit = np.asarray(singlerot(_with_enable(spin_system, ['polyadic']), acquire, dict(parameters), 'nmr'))
        coupled = np.asarray(
            singlerot(_with_enable(spin_system, ['polyadic']), acquire, {**parameters, 'decouple': []}, 'nmr')
        )
        np.testing.assert_allclose(implicit, explicit, rtol=0, atol=1e-10 * np.linalg.norm(explicit))
        assert np.linalg.norm(coupled - explicit) > 1e-3 * np.linalg.norm(explicit)

    def test_the_fid_is_the_one_matlab_computes(self):
        spin_system = _with_enable(_anisotropic_proton('sphten-liouv', relaxing=True), ['polyadic'])
        parameters = _rotor_parameters(spin_system, grid='leb_2ang_rank_5')
        fid = _matlab_order(singlerot(spin_system, acquire, parameters, 'nmr'))
        np.testing.assert_allclose(fid, MATLAB_FFT_FID, rtol=0, atol=1e-12 * np.linalg.norm(MATLAB_FFT_FID))

    @pytest.mark.parametrize('enable, uploads', [(['polyadic', 'gpu'], 1), (['polyadic'], 0), (['gpu'], 0), ([], 0)])
    def test_only_a_polyadic_generator_is_uploaded_and_only_with_gpu(self, monkeypatch, enable, uploads):
        singlerot_module = importlib.import_module('spintropy.kernel.contexts.singlerot')
        uploaded = []

        def recording_upload(generator):
            uploaded.append(generator)
            return generator

        monkeypatch.setattr(singlerot_module, 'gpu_array', recording_upload)
        spin_system = _with_enable(_anisotropic_proton('sphten-liouv'), enable)
        handed = singlerot(spin_system, _handed_over, _rotor_parameters(spin_system, sum_up=False), 'nmr')
        assert len(uploaded) == uploads
        assert all(isinstance(generator, Polyadic) for generator in uploaded)
        assert all(generator is handed[0]['H'] for generator in uploaded)
