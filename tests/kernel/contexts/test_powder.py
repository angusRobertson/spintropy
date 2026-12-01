"""The powder context reads its averaging grid as MATLAB's load does.

Target: src/spintropy/kernel/contexts/powder.py

The grid file stores integer-valued columns, such as an all-zero alphas
column, in a narrow integer type. MATLAB's load returns every one of them as a
double, and the context must too: the cosine of a uint8 array is a float16.
"""

from __future__ import annotations

import importlib
import io
import types
from functools import partial

import numpy as np
import pytest
import scipy.io
import scipy.sparse as sps

from spintropy import acquire, basis, create, impound, matload, powder, report, state

GRID = 'icos_2ang_12pts'


class _GridLoaded(Exception):
    """Raised by the recording stand-in for matload, once the grid has been read."""


def _proton():
    """One proton with an anisotropic shielding tensor, in the full Liouville space."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'matrix': [np.diag([10.0, 20.0, -30.0])]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return basis(create(sys_spec, inter), bas)


def _pulse_sequence(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: never reached, the grid load stops the run first."""
    return None


def test_the_grid_is_loaded_through_matload_as_float64_columns(monkeypatch):
    """The grid columns are doubles, as MATLAB's load returns them, and keep the stored values."""
    module = importlib.import_module('spintropy.kernel.contexts.powder')
    loaded = []

    def recording_matload(path):
        loaded.append((path, matload(path)))
        raise _GridLoaded

    monkeypatch.setattr(module, 'matload', recording_matload)
    spin_system = _proton()
    parameters = {
        'spins': ['1H'],
        'offset': [0.0],
        'grid': GRID,
        'verbose': 0,
        'serial': True,
        'sum_up': True,
        'rho0': state(spin_system, 'Lz', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
    }
    with pytest.raises(_GridLoaded):
        powder(spin_system, _pulse_sequence, parameters, 'nmr')
    path, grid = loaded[0]
    stored = scipy.io.loadmat(path)
    for name in ('alphas', 'betas', 'gammas', 'weights'):
        assert grid[name].dtype == np.float64
        assert np.array_equal(grid[name], stored[name].astype(np.float64))


def _parameters(spin_system, **extra):
    """A run on the proton of this module, serial and silent."""
    parameters = {
        'spins': ['1H'],
        'offset': [0.0],
        'grid': GRID,
        'verbose': 0,
        'serial': True,
        'sum_up': True,
        'rho0': state(spin_system, 'Lz', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
    }
    parameters.update(extra)
    return parameters


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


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
        answer = powder(spin_system, impound, _parameters(spin_system, grid='single_crystal'), 'nmr')
        assert isinstance(answer, list)
        assert len(answer) == 5
        seen = powder(spin_system, _generator, _parameters(spin_system, grid='single_crystal'), 'nmr')
        assert np.array_equal(_dense(answer[2]), _dense(seen['H']))

    def test_every_element_comes_back_as_the_sequence_returned_it(self):
        # Objects that compare only by identity, so that no element can pass for another
        elements = [object() for _ in range(5)]
        spin_system = _proton()
        answer = powder(
            spin_system, partial(_returning, elements), _parameters(spin_system, grid='single_crystal'), 'nmr'
        )
        assert [id(element) for element in answer] == [id(element) for element in elements]

    def test_an_array_answer_still_goes_through_the_product(self):
        # Only a list skips the weight, and numpy's product with an array makes a new one
        returned = np.array([1.0, 2.0])
        spin_system = _proton()
        answer = powder(
            spin_system, partial(_returning, returned), _parameters(spin_system, grid='single_crystal'), 'nmr'
        )
        assert answer is not returned
        assert np.array_equal(answer, returned)

    @pytest.mark.parametrize('weights', [[0.5], [1.0, 0.0]], ids=['another_weight', 'two_orientations'])
    def test_any_other_grid_still_raises_where_the_m_would_sum_it(self, weights, monkeypatch):
        module = importlib.import_module('spintropy.kernel.contexts.powder')
        monkeypatch.setattr(module, 'matload', _grid_with_weights(weights))
        spin_system = _proton()
        with pytest.raises(TypeError, match='multiply sequence'):
            powder(spin_system, impound, _parameters(spin_system), 'nmr')


class _FromTheSequence(Exception):
    """Raised by the pulse sequence, out of the orientation loop."""


def _raising(spin_system, parameters, H, R, K):
    raise _FromTheSequence


def _output_setting(spin_system, parameters, H, R, K):
    return spin_system['sys']['output']


def test_the_callers_output_setting_survives_an_error_in_the_loop():
    """powder.m silences its own copy of the struct, so an error leaves the caller's as it was."""
    spin_system = _proton()
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    with pytest.raises(_FromTheSequence):
        powder(spin_system, _raising, _parameters(spin_system), 'nmr')
    assert spin_system['sys']['output'] is sink


def test_the_pulse_sequence_is_still_silenced():
    """The silencing itself does not move: the sequence reads a hushed system."""
    spin_system = _proton()
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    seen = powder(spin_system, _output_setting, _parameters(spin_system, sum_up=False), 'nmr')
    assert set(seen) == {'hush'}
    assert spin_system['sys']['output'] is sink


def test_a_report_after_an_acquire_that_refuses_still_reaches_the_output():
    """Acquire without a coil raises in the loop, as powder.m's does, and later reports still print."""
    spin_system = _proton()
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    parameters = _parameters(spin_system, sweep=1000.0, npoints=8)
    del parameters['coil']
    with pytest.raises(ValueError, match='coil'):
        powder(spin_system, acquire, parameters, 'nmr')
    report(spin_system, 'after the refusal')
    assert 'after the refusal' in sink.getvalue()


def _clocked_run(monkeypatch, verbose_field, on_worker=False):
    """One orientation of a silent run on a clock that reads 0, then pi, then 12.3456789: what it prints."""
    module = importlib.import_module('spintropy.kernel.contexts.powder')
    monkeypatch.setattr(module, 'matload', _grid_with_weights([1.0]))
    readings = iter([0.0, np.pi, 12.3456789])
    monkeypatch.setattr(module, 'time', types.SimpleNamespace(time=lambda: next(readings)))
    monkeypatch.setattr(module, 'isworkernode', lambda: on_worker, raising=False)
    spin_system = _proton()
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    parameters = _parameters(spin_system)
    if verbose_field is None:
        del parameters['verbose']
    powder(spin_system, _generator, parameters, 'nmr')
    return sink.getvalue()


@pytest.mark.parametrize('verbose_field', [None, 0])
def test_the_run_time_prints_after_the_unsilencing_as_the_m_words_it(monkeypatch, verbose_field):
    """powder.m's last line: 'powder average run time: ' num2str(walltime) ' seconds', with verbose at its default."""
    lines = _clocked_run(monkeypatch, verbose_field).splitlines()
    assert lines[-1].endswith(' ]  powder average run time: 12.3457 seconds')
    assert lines[-2].endswith(' ]  returning powder averaged pulse sequence output...')
    assert not any('orientations completed' in line for line in lines)


def test_the_rate_prints_through_num2str(monkeypatch):
    """num2str(orients_done/toc): 1/pi prints four decimal places' worth of significance, not two."""
    text = _clocked_run(monkeypatch, 0)
    assert '1/1 orientations done, 0.31831 orientations per second.' in text


def test_a_worker_node_does_not_report_the_run_time(monkeypatch):
    """if ~isworkernode: a powder run inside a parallel worker stays quiet about it."""
    assert 'powder average run time' not in _clocked_run(monkeypatch, 0, on_worker=True)
