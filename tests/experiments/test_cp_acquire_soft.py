"""Tests for experiments/cp_acquire_soft.py: the sweep width and point count are checked as the .m checks them.

Target: src/spintropy/experiments/cp_acquire_soft.py

The .m accepts a sweep width and a point count of any numeric class, as a size-one
array: `isnumeric`, `numel==1`, `isreal` and the bound, and for the count also
`mod(n,1)==0`. A MATLAB scalar is a 1x1 array of any class, so a numpy scalar, a
0-d array and a one-element array are all scalars. The tests check three things:

- the checks refuse what the `.m` refuses (a bool, a vector, a complex value, a
  string, a bound or a fraction), each with the `.m`'s message;
- they accept what the `.m` accepts, for the sweep width an integer or
  single-precision value, and for the count a whole float;
- the acquisition receives the same time step and step count from a Python
  number, a numpy scalar and a size-one array, which is the identity that
  settles a reduction of the argument. The four collaborators that need a
  real spin system are replaced by recorders, so the test reads what the
  function hands to `evolution`.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.experiments.cp_acquire_soft as cp_module
from spintropy import cp_acquire_soft

# The refusal messages of the .m's sweep and npoints clauses, in Python subscript syntax
SWEEP_MESSAGE = "parameters['sweep'] should be a positive real number."
NPOINTS_MESSAGE = "parameters['npoints'] should be a positive integer."


def make_parameters(sweep: Any = 5e4, npoints: Any = 8) -> dict[str, Any]:
    """The smallest parameters dictionary that every clause of the .m's grumble accepts."""

    return {
        'spins': ['1H', '13C'],
        'hi_pwr': 5e4,
        'cp_pwr': [4e4, 4e4],
        'cp_dur': 1e-3,
        'rho0': np.ones(2),
        'coil': np.ones(2),
        'sweep': sweep,
        'npoints': npoints,
        'spc_dim': 1,
    }


@pytest.fixture
def recorded_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Replace the calls that need a real spin system with recorders, and keep what `evolution` receives."""

    calls: list[tuple[Any, ...]] = []

    def fake_decouple(spin_system: Any, liouvillian: Any, rho: Any, spins: Any) -> tuple[Any, Any]:
        return liouvillian, rho

    def fake_operator(spin_system: Any, operator_name: Any, spin_name: Any) -> sps.spmatrix:
        return sps.eye(2, format='csc')

    def fake_step(spin_system: Any, liouvillian: Any, rho: Any, time_step: Any) -> Any:
        return rho

    def fake_evolution(
        spin_system: Any,
        liouvillian: Any,
        coil: Any,
        rho: Any,
        time_step: Any,
        step_count: Any,
        output: Any = 'final',
    ) -> np.ndarray:
        # Only the acquisition is recorded, not the contact time before it
        if output == 'observable':
            calls.append((time_step, step_count, output))
        return np.zeros(2)

    monkeypatch.setattr(cp_module, 'decouple', fake_decouple)
    monkeypatch.setattr(cp_module, 'operator', fake_operator)
    monkeypatch.setattr(cp_module, 'step', fake_step)
    monkeypatch.setattr(cp_module, 'evolution', fake_evolution)
    return calls


def run(parameters: dict[str, Any]) -> None:
    """Call the experiment on a two-by-two system whose isotopes are the working spins."""

    spin_system = {'comp': {'isotopes': ['1H', '13C']}}
    matrix = np.eye(2)
    cp_acquire_soft(spin_system, parameters, matrix, matrix, matrix)


@pytest.mark.parametrize(
    'wrap',
    [np.int64, np.float64, np.array, lambda value: np.array([value]), lambda value: np.array([[value]])],
    ids=['np.int64', 'np.float64', '0-d array', '(1,) array', '(1, 1) array'],
)
def test_a_numpy_sweep_gives_the_pythons_time_step_exactly(recorded_calls: list[tuple[Any, ...]], wrap: Any) -> None:
    """`1/sweep` is what the acquisition receives, whatever holds the sweep width."""

    run(make_parameters(sweep=50000))
    run(make_parameters(sweep=wrap(50000)))
    python_call, wrapped_call = recorded_calls
    assert np.asarray(wrapped_call[0]).tobytes() == np.asarray(python_call[0]).tobytes()
    assert wrapped_call == python_call
    assert np.ndim(wrapped_call[0]) == 0


def test_a_single_precision_sweep_is_accepted(recorded_calls: list[tuple[Any, ...]]) -> None:
    """`cp_acquire_soft` with `single(5e4)` passes the .m's grumble, and so does `np.float32(5e4)`."""

    run(make_parameters(sweep=np.float32(5e4)))
    assert len(recorded_calls) == 1
    assert np.isclose(recorded_calls[0][0], 1 / 5e4, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    'wrap',
    [np.int64, np.array, lambda value: np.array([value]), float, np.float32],
    ids=['np.int64', '0-d array', '(1,) array', 'float', 'np.float32'],
)
def test_a_numpy_or_whole_float_npoints_gives_the_pythons_step_count(
    recorded_calls: list[tuple[Any, ...]], wrap: Any
) -> None:
    """The `.m` accepts `npoints` of any numeric class whose value is whole, and the step count is `npoints-1`."""

    run(make_parameters(npoints=8))
    run(make_parameters(npoints=wrap(8)))
    python_call, wrapped_call = recorded_calls
    assert wrapped_call == python_call
    assert wrapped_call[1] == 7
    assert type(wrapped_call[1]) is int


@pytest.mark.parametrize(
    'sweep',
    [
        pytest.param(True, id='bool'),
        pytest.param(np.bool_(True), id='numpy bool'),
        pytest.param(np.array([5e4, 6e4]), id='two elements'),
        pytest.param(np.array([]), id='empty'),
        pytest.param(5e4 + 0j, id='complex'),
        pytest.param('5e4', id='string'),
        pytest.param(0, id='zero'),
        pytest.param(-1.0, id='negative'),
        pytest.param(np.int64(0), id='numpy zero'),
    ],
)
def test_a_sweep_that_is_not_a_positive_numeric_real_scalar_is_refused(sweep: Any) -> None:
    """The `.m` refuses each of these on `isnumeric`, `numel`, `isreal` or the bound, with one message."""

    with pytest.raises(ValueError, match='^' + re.escape(SWEEP_MESSAGE) + '$'):
        run(make_parameters(sweep=sweep))


@pytest.mark.parametrize(
    'npoints',
    [
        pytest.param(True, id='bool'),
        pytest.param(np.array([8, 9]), id='two elements'),
        pytest.param(8 + 0j, id='complex'),
        pytest.param('8', id='string'),
        pytest.param(0, id='zero'),
        pytest.param(0.5, id='below one'),
        pytest.param(8.5, id='fraction'),
        pytest.param(np.float64(8.5), id='numpy fraction'),
    ],
)
def test_an_npoints_that_is_not_a_positive_whole_numeric_scalar_is_refused(npoints: Any) -> None:
    """The `.m` refuses each of these on `isnumeric`, `numel`, `isreal`, `npoints<1` or `mod(npoints,1)`."""

    with pytest.raises(ValueError, match='^' + re.escape(NPOINTS_MESSAGE) + '$'):
        run(make_parameters(npoints=npoints))
