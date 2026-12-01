"""Tests for kernel/utilities/stitch.py.

Target: src/spintropy/kernel/utilities/stitch.py

The last clause of the `.m`'s `grumble()` subfunction refuses midpoint lists of
different lengths:

```
if numel(mec_oper)~=numel(mec_time)
    error('mec_oper and mec_time must have the same number of elements.');
end
```

It is a defensive guard rather than a repair. The `.m` body loops
`for n=1:numel(mec_oper)`, so without the guard it drops surplus durations
silently, as the body here does too.

Only `_grumble` is exercised for that guard. It is the last clause there, so
reaching it means every earlier clause has already passed, and a test that drove
the whole of `stitch()` would need a propagator and a spin system to prove a
three-line length comparison.

The device tests at the end need no device: a stand-in for the GPU backend hands
out arrays that refuse numpy's implicit conversion and a host operand, as CuPy's
do.

Nothing here has been compared against MATLAB.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from spintropy.kernel.backend._numpy_backend import NumpyBackend
from spintropy.kernel.utilities import stitch as stitch_module
from spintropy.kernel.utilities.stitch import _grumble

DIM = 2
NSTEPS = 1
L = np.zeros((DIM, DIM))
T: dict = {'nsteps': NSTEPS, 'timestep': 1.0}


def _call(mec_oper, mec_time):
    """`_grumble` with everything except the two midpoint lists held fixed and valid."""

    rho_stack = np.zeros((DIM, NSTEPS), dtype=np.complex128)
    coil_stack = np.zeros((DIM, NSTEPS), dtype=np.complex128)
    return _grumble(L, rho_stack, coil_stack, mec_oper, mec_time, T, T, T)


def _op():
    return np.zeros((DIM, DIM))


def test_matching_counts_are_accepted():
    """The shape every in-tree caller supplies: one duration per operator."""

    assert _call([_op(), _op()], [1.0, 2.0]) is None


def test_empty_chain_is_accepted():
    """`numel([])==numel([])`, so an empty midpoint event chain still passes."""

    assert _call([], []) is None


def test_surplus_operators_are_rejected():
    """More operators than durations: the `.m` body would have indexed past the end."""

    with pytest.raises(ValueError, match='mec_oper and mec_time must have the same number of elements.'):
        _call([_op(), _op()], [1.0])


def test_surplus_durations_are_rejected():
    """More durations than operators: without the guard the `.m` body drops them silently."""

    with pytest.raises(ValueError, match='mec_oper and mec_time must have the same number of elements.'):
        _call([_op()], [1.0, 2.0])


def test_the_earlier_element_clauses_still_run_first():
    """A negative duration is caught by the pre-existing element loop, not by the new clause."""

    with pytest.raises(ValueError, match='elements of mec_time must be positive real scalars.'):
        _call([_op()], [-1.0])


class _DeviceArray:
    """Stands in for a cupy.ndarray: numpy's implicit conversion raises, and so does a product with a host operand."""

    def __init__(self, array):
        self.array = np.asarray(array)
        self.shape = self.array.shape
        self.ndim = self.array.ndim

    def __array__(self, *args, **kwargs):
        raise TypeError('Implicit conversion to a NumPy array is not allowed.')

    def __matmul__(self, other):
        if not isinstance(other, _DeviceArray):
            raise TypeError('a host operand reached a device product')
        return _DeviceArray(self.array @ other.array)

    def conj(self):
        return _DeviceArray(self.array.conj())

    @property
    def T(self):
        return _DeviceArray(self.array.T)


class _DeviceBackend(NumpyBackend):
    """Stands in for the GPU backend, for the three functions `stitch` takes from it."""

    def to_gpu(self, x):
        if isinstance(x, _DeviceArray):
            return x
        return _DeviceArray(x)

    def to_cpu(self, x):
        return x.array if isinstance(x, _DeviceArray) else x

    def is_gpu(self, x):
        return isinstance(x, _DeviceArray)


@pytest.fixture
def device_backend(monkeypatch):
    monkeypatch.setattr('spintropy.kernel.backend._active_backend', _DeviceBackend())


class TestDeviceStacks:
    """`stitch.m` reads a gpuArray stack with `isnumeric` and `size`, and neither moves it. In every experiment the
    coil stack comes from `step` and `coherence`, so it reaches `stitch` already on the device."""

    def test_a_device_coil_stack_is_inspected_where_it_lives(self, device_backend):
        rho_stack = np.zeros((DIM, NSTEPS), dtype=np.complex128)
        coil_stack = _DeviceArray(np.zeros((DIM, NSTEPS), dtype=np.complex128))
        _grumble(L, rho_stack, coil_stack, [_op()], [1.0], T, T, T)

    def test_two_device_stacks_are_inspected_where_they_live(self, device_backend):
        rho_stack = _DeviceArray(np.zeros((DIM, NSTEPS), dtype=np.complex128))
        coil_stack = _DeviceArray(np.zeros((DIM, NSTEPS), dtype=np.complex128))
        _grumble(L, rho_stack, coil_stack, [_op()], [1.0], T, T, T)

    def test_a_device_coil_stack_of_the_wrong_size_is_refused(self, device_backend):
        rho_stack = np.zeros((DIM, NSTEPS), dtype=np.complex128)
        coil_stack = _DeviceArray(np.zeros((DIM + 1, NSTEPS), dtype=np.complex128))
        with pytest.raises(ValueError, match='coil_stack must be'):
            _grumble(L, rho_stack, coil_stack, [_op()], [1.0], T, T, T)

    def test_a_host_list_is_still_coerced(self):
        rho_stack = np.zeros((DIM, NSTEPS), dtype=np.complex128)
        _grumble(L, rho_stack, [[0.0j], [0.0j]], [_op()], [1.0], T, T, T)

    @pytest.mark.parametrize('tdir', ['++', '+-', '-+', '--'])
    def test_the_device_path_gives_the_host_answer(self, monkeypatch, tdir):
        """The whole of `stitch`, on a two-level rotation: the stacks and propagators live on the stand-in device."""
        monkeypatch.setattr(
            stitch_module, 'propagator', lambda spin_system, generator, time: sla.expm(-1j * generator * time)
        )
        monkeypatch.setattr(stitch_module, 'clean_up', lambda spin_system, array, tolerance: array)
        monkeypatch.setattr(stitch_module, 'report', lambda spin_system, message: None)
        generator = np.array([[0.0, 0.3], [0.3, 0.1]], dtype=complex)
        rho_stack = np.array([[1.0, 0.8], [0.2, -0.1j]], dtype=complex)
        coil_stack = np.array([[0.0, 1.0, 0.5], [1.0, 0.0, 0.5j]], dtype=complex)
        mec_oper = [np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)]
        grids = ({'nsteps': 2}, {'nsteps': 3, 'timestep': 0.4}, {'nsteps': 3})

        def run(enable, rho_here, coil_here):
            spin_system = {'sys': {'enable': enable}, 'tols': {'prop_chop': 1e-14}}
            return stitch_module.stitch(spin_system, generator, rho_here, coil_here, mec_oper, [0.2], *grids, tdir)

        host = run([], rho_stack, coil_stack)
        assert np.max(np.abs(host)) > 0.1
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', _DeviceBackend())
        device = run(['gpu'], rho_stack, _DeviceArray(coil_stack))
        np.testing.assert_array_equal(device, host)
