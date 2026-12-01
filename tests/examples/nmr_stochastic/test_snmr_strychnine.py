"""Tests for examples/nmr_stochastic/snmr_strychnine.py (SCOPE31-PARTIAL).

`snmr_strychnine.m` moves its operators and its trajectory to the GPU with no
condition:

    % sys.enable={'gpu'};                              a comment
    H0=gpuArray(H0); R=gpuArray(R); Hx=gpuArray(Hx); Hy=gpuArray(Hy);
    traj=gpuArray.zeros(numel(rho_eq),nsteps+1); traj(:,1)=gpuArray(rho_eq);
    traj=gather(traj);

The example has one way to ask for a device, `'gpu'` in `sys['enable']`, from
which `create()` chooses the backend of the process, so it asks there, and its
upload bracket runs when the spin system `create()` returns still holds the
request. On a machine with no device `create()` reports that and takes `'gpu'`
out, where the `.m` stops at its first `gpuArray`.

The tests run the example's OWN text. For the request, `create` records what it
is handed and stops the run. For the bracket, `create` returns a spin system
that does or does not hold the request, the kernel calls after it return small
arrays, and `to_gpu`, `to_cpu` and the backend's `zeros` record what reaches
them.

Coverage: SCOPE31-PARTIAL -- the request for the GPU, what `create()` makes of
it with no device, and which operands the bracket uploads. The trajectory is
not checked: the controls are random.
"""

from __future__ import annotations

import copy
import sys

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import create
from spintropy.examples.nmr_stochastic import snmr_strychnine as module
from spintropy.kernel.backend import backend_is_gpu

# snmr_strychnine.m's `nsteps=10000`, and the state space of the stand-in
NSTEPS = 10000
DIMENSION = 4


class _CreateReached(Exception):
    """Raised by the recording create() to stop the example once its inputs are known."""


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def handed_to_create():
    """The `sys` and `inter` the example hands create(), copied before create() can change them."""
    seen: dict = {}

    def recording_create(system_input, interactions):
        seen['sys'] = copy.deepcopy(system_input)
        seen['inter'] = copy.deepcopy(interactions)
        raise _CreateReached

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'create', recording_create)
        with pytest.raises(_CreateReached):
            module.snmr_strychnine()

    return seen


def _run_on_a_stand_in(enable):
    """Run the example on small arrays, with create() returning a spin system whose `enable` is the one given."""
    import matplotlib.pyplot as plt

    hamiltonian_matrix = np.zeros((DIMENSION, DIMENSION), dtype=complex)
    relaxation_matrix = np.zeros((DIMENSION, DIMENSION), dtype=complex)
    control_operators = {'Lx': np.zeros((DIMENSION, DIMENSION)), 'Ly': np.zeros((DIMENSION, DIMENSION))}
    thermal_state = np.arange(1, DIMENSION + 1, dtype=complex).reshape(DIMENSION, 1)
    seen: dict = {'uploads': [], 'downloads': [], 'device_zeros': []}
    seen['operands'] = {
        'H0': hamiltonian_matrix,
        'R': relaxation_matrix,
        'Hx': control_operators['Lx'],
        'Hy': control_operators['Ly'],
        'rho_eq': thermal_state,
    }

    class _RecordingArrayModule:
        """Stand-in for the backend's array module: its zeros are NumPy's, recorded."""

        @staticmethod
        def zeros(shape, dtype=float):
            seen['device_zeros'].append((shape, dtype))
            return np.zeros(shape, dtype=dtype)

    class _RecordingBackend:
        """Stand-in for the active backend, of which the example reads `xp` alone."""

        xp = _RecordingArrayModule

    def recording_to_gpu(operand):
        seen['uploads'].append(operand)
        return operand

    def recording_to_cpu(operand):
        seen['downloads'].append(operand)
        return operand

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'create', lambda system_input, interactions: {'sys': {'enable': list(enable)}})
        patch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
        patch.setattr(module, 'assume', lambda spin_system, assumptions: spin_system)
        patch.setattr(module, 'hamiltonian', lambda spin_system: (hamiltonian_matrix, None))
        patch.setattr(module, 'relaxation', lambda spin_system: relaxation_matrix)
        patch.setattr(module, 'operator', lambda spin_system, name, spins: control_operators[name])
        patch.setattr(module, 'equilibrium', lambda spin_system: thermal_state)
        patch.setattr(module, 'state', lambda spin_system, name, spins: sps.csc_matrix(np.ones((DIMENSION, 1))))
        patch.setattr(module, 'step', lambda spin_system, generator, rho, time_step: rho)
        patch.setattr(module, 'report', lambda spin_system, message: None)
        patch.setattr(module, 'scale_figure', lambda scaling: None)
        patch.setattr(module, 'to_gpu', recording_to_gpu)
        patch.setattr(module, 'to_cpu', recording_to_cpu)
        patch.setattr(module, 'get_backend', lambda: _RecordingBackend)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        try:
            module.snmr_strychnine()
        finally:
            plt.close('all')

    return seen


def _create_with_no_device(system_input, interactions, monkeypatch):
    """The real create() on copies of the inputs, quietly, on a machine whose CuPy does not import."""
    monkeypatch.setitem(sys.modules, 'cupy', None)
    monkeypatch.delenv('SPINTROPY_FORCE_GPU', raising=False)
    monkeypatch.delenv('SPINTROPY_DISABLE_GPU', raising=False)
    return create({**copy.deepcopy(system_input), 'output': 'hush'}, copy.deepcopy(interactions))


def _clock_fields(spin_system, rebuilt):
    """The fields of `sys` that a second build of the same inputs gives differently, which come from the clock."""
    return {
        key
        for key, value in spin_system['sys'].items()
        if key not in rebuilt['sys'] or not _same(value, rebuilt['sys'][key])
    }


def _less_fields(spin_system, fields):
    """The spin system without the named fields of `sys`."""
    return {**spin_system, 'sys': {key: value for key, value in spin_system['sys'].items() if key not in fields}}


def _same(left, right):
    """Whether two spin system objects hold the same types and the same values throughout."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if isinstance(left, np.ndarray):
        if left.dtype != right.dtype or left.shape != right.shape:
            return False
        if left.dtype == object:
            return _same(left.tolist(), right.tolist())
        return bool(np.array_equal(left, right, equal_nan=True))
    if sps.issparse(left):
        return left.shape == right.shape and (left != right).nnz == 0
    if isinstance(left, float) and left != left:
        return right != right
    return bool(np.all(left == right))


def test_the_example_asks_for_the_gpu(handed_to_create):
    """The GPU that the .m's uploads take with no condition, asked for in the `sys` that `create()` reads.

    The request has to be there: the device is the backend of the process, and
    `create()` is where it is chosen.
    """
    assert handed_to_create['sys']['enable'] == ['gpu']


def test_the_request_is_the_only_switch_and_the_rest_of_sys_is_the_m(handed_to_create):
    """The .m's `sys.magnet=5.9` and `sys.tols.prox_cutoff=4.0` reach `create()` beside the request."""
    assert handed_to_create['sys']['magnet'] == 5.9
    assert handed_to_create['sys']['tols'] == {'prox_cutoff': 4.0}
    assert 'disable' not in handed_to_create['sys']


def test_with_no_device_the_spin_system_is_the_one_built_without_the_request(handed_to_create, monkeypatch):
    """create() reports that no device was found and takes `'gpu'` out, where the .m stops at its first `gpuArray`.

    This is the example's own `sys` and `inter`, as it hands them to
    `create()`. What is left is, value for value and apart from the job
    identifier, the spin system the same inputs give with no `enable` set.
    Every later call reads that object, so the example takes the path it takes
    without the request.
    """
    assert handed_to_create['sys']['enable'] == ['gpu']
    unasked = {key: value for key, value in handed_to_create['sys'].items() if key != 'enable'}

    with_request = _create_with_no_device(handed_to_create['sys'], handed_to_create['inter'], monkeypatch)
    without_request = _create_with_no_device(unasked, handed_to_create['inter'], monkeypatch)
    rebuilt = _create_with_no_device(unasked, handed_to_create['inter'], monkeypatch)
    clock_fields = _clock_fields(without_request, rebuilt)

    assert with_request['sys']['enable'] == []
    assert 'gpu_info' not in with_request['sys']
    assert not backend_is_gpu()
    assert len(clock_fields) <= 1
    assert _same(_less_fields(with_request, clock_fields), _less_fields(without_request, clock_fields))


def test_the_comparison_sees_a_request_that_was_kept(handed_to_create, monkeypatch):
    """The comparison above is not vacuous: a spin system that still asked would differ."""
    built = _create_with_no_device(handed_to_create['sys'], handed_to_create['inter'], monkeypatch)
    still_asking = {**built, 'sys': {**built['sys'], 'enable': ['gpu']}}
    assert not _same(built, still_asking)
    assert _same(built, copy.deepcopy(built))


def test_a_spin_system_that_lost_the_request_uploads_nothing():
    """With `'gpu'` taken out by `create()`, the example allocates on the host and no operand is uploaded."""
    seen = _run_on_a_stand_in(enable=[])
    assert seen['uploads'] == []
    assert seen['device_zeros'] == []
    assert len(seen['downloads']) == 1
    assert isinstance(seen['downloads'][0], np.ndarray)
    assert seen['downloads'][0].shape == (DIMENSION, NSTEPS + 1)


def test_a_spin_system_that_kept_the_request_uploads_what_the_m_uploads():
    """The .m uploads `H0`, `R`, `Hx` and `Hy`, allocates the trajectory on the device and uploads `rho_eq`."""
    seen = _run_on_a_stand_in(enable=['gpu'])
    operands = seen['operands']

    assert len(seen['uploads']) == 5
    for uploaded, name in zip(seen['uploads'][:4], ['H0', 'R', 'Hx', 'Hy']):
        assert uploaded is operands[name]
    assert np.shares_memory(seen['uploads'][4], operands['rho_eq'])
    assert seen['uploads'][4].shape == (DIMENSION,)

    assert seen['device_zeros'] == [((DIMENSION, NSTEPS + 1), complex)]


def test_the_trajectory_is_gathered_once_whatever_the_request():
    """The .m's `traj=gather(traj);` has no condition, and the example's `to_cpu` has none."""
    for enable in ([], ['gpu']):
        seen = _run_on_a_stand_in(enable=enable)
        assert len(seen['downloads']) == 1
        assert seen['downloads'][0].shape == (DIMENSION, NSTEPS + 1)
        np.testing.assert_array_equal(seen['downloads'][0][:, 0], np.arange(1, DIMENSION + 1))
