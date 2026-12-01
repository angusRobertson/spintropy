"""Tests for kernel/ppower.py, a propagator raised to an integer power by binary expansion.

Target: src/spintropy/kernel/ppower.py

The device tests need no device. A stand-in for the GPU backend hands out arrays
that behave as CuPy's do where it matters here: numpy's implicit conversion
raises, and a product with a host operand raises, as a product of numpy and CuPy
arrays does. What is pinned is where each operand lives, and the value is checked
against numpy's own matrix power.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.ppower as module
from spintropy import ppower
from spintropy.kernel.backend._numpy_backend import NumpyBackend

SPIN_SYSTEM = {'tols': {'prop_chop': 1e-14, 'small_matrix': 1, 'dense_matrix': 0.99}, 'sys': {}}

# fmt: off
PROPAGATOR = np.array([[0.8, 0.1j, 0.0],
                       [0.1j, 0.7, 0.2],
                       [0.0, 0.2, 0.9]])
# fmt: on


class _DeviceArray:
    """Stands in for a cupy.ndarray."""

    def __init__(self, array):
        self.array = np.asarray(array)
        self.shape = self.array.shape
        self.dtype = self.array.dtype
        self.ndim = self.array.ndim

    def __array__(self, *args, **kwargs):
        raise TypeError('Implicit conversion to a NumPy array is not allowed.')

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return _DeviceArray(getattr(ufunc, method)(*(operand.array for operand in inputs), **kwargs))

    def __array_function__(self, func, types, args, kwargs):
        return _DeviceArray(func(*(operand.array for operand in args), **kwargs))

    def __bool__(self):
        return bool(self.array)

    def __matmul__(self, other):
        if not isinstance(other, _DeviceArray):
            raise TypeError('a host operand reached a device product')
        return _DeviceArray(self.array @ other.array)


class _DeviceSparse:
    """Stands in for a cupyx sparse matrix, which scipy's issparse does not recognise."""

    ndim = 2

    def __init__(self, matrix):
        self.matrix = sps.csc_matrix(matrix)
        self.shape = self.matrix.shape
        self.dtype = self.matrix.dtype
        self.data = _DeviceArray(self.matrix.data)

    def __matmul__(self, other):
        if not isinstance(other, _DeviceSparse):
            raise TypeError('a host operand reached a device product')
        return _DeviceSparse(self.matrix @ other.matrix)


class _DeviceBackend(NumpyBackend):
    """Stands in for the GPU backend."""

    def to_gpu(self, x):
        if sps.issparse(x):
            return _DeviceSparse(x)
        return _DeviceArray(x) if isinstance(x, np.ndarray) else x

    def is_gpu(self, x):
        return isinstance(x, (_DeviceArray, _DeviceSparse))

    def issparse_any(self, x):
        return sps.issparse(x) or isinstance(x, _DeviceSparse)


@pytest.fixture
def device_backend(monkeypatch):
    """The stand-in as the active backend, and a clean-up that passes its arrays through."""

    monkeypatch.setattr('spintropy.kernel.backend._active_backend', _DeviceBackend())
    monkeypatch.setattr(module, 'clean_up', lambda spin_system, array, tolerance: array)


class TestADevicePropagator:
    """`topdnp_steady` and `xixdnp_steady` send `P` to the GPU and call `ppower` on it, as their `.m` files do."""

    @pytest.mark.parametrize('power', [2, 3, 10, 1024])
    def test_a_dense_power_stays_on_the_device_and_is_the_power(self, device_backend, power):
        result = ppower(SPIN_SYSTEM, _DeviceArray(PROPAGATOR), power)
        assert isinstance(result, _DeviceArray)
        np.testing.assert_allclose(result.array, np.linalg.matrix_power(PROPAGATOR, power), rtol=1e-13, atol=1e-13)

    @pytest.mark.parametrize('power', [2, 3, 10, 1024])
    def test_a_sparse_power_stays_on_the_device_and_is_the_power(self, device_backend, power):
        result = ppower(SPIN_SYSTEM, _DeviceSparse(PROPAGATOR), power)
        assert isinstance(result, _DeviceSparse)
        np.testing.assert_allclose(
            result.matrix.toarray(), np.linalg.matrix_power(PROPAGATOR, power), rtol=1e-13, atol=1e-13
        )

    def test_the_first_power_is_the_callers_object(self, device_backend):
        propagator = _DeviceArray(PROPAGATOR)
        assert ppower(SPIN_SYSTEM, propagator, 1) is propagator

    def test_the_zero_power_of_a_dense_propagator_is_a_device_identity(self, device_backend):
        """`eye(size(P,1),'like',P)` is a gpuArray for a gpuArray `P`."""
        result = ppower(SPIN_SYSTEM, _DeviceArray(PROPAGATOR), 0)
        assert isinstance(result, _DeviceArray)
        np.testing.assert_array_equal(result.array, np.eye(3))
        assert result.dtype == PROPAGATOR.dtype

    def test_the_zero_power_of_a_sparse_propagator_is_a_host_identity(self, device_backend):
        """`speye(size(P,1))` knows nothing of the device."""
        result = ppower(SPIN_SYSTEM, _DeviceSparse(PROPAGATOR), 0)
        assert sps.issparse(result)
        np.testing.assert_array_equal(result.toarray(), np.eye(3))

    def test_a_host_propagator_stays_on_the_host_under_the_device_backend(self, device_backend):
        result = ppower(SPIN_SYSTEM, PROPAGATOR, 10)
        assert isinstance(result, np.ndarray)
        np.testing.assert_allclose(result, np.linalg.matrix_power(PROPAGATOR, 10), rtol=1e-13, atol=1e-13)

    @pytest.mark.parametrize('to_device', [_DeviceArray, _DeviceSparse], ids=['dense', 'sparse'])
    def test_a_device_propagator_is_still_checked(self, device_backend, to_device):
        infinite = PROPAGATOR.copy()
        infinite[0, 0] = np.inf
        with pytest.raises(ValueError, match='P must be finite'):
            ppower(SPIN_SYSTEM, to_device(infinite), 2)

    def test_a_rectangular_device_propagator_is_still_refused(self, device_backend):
        with pytest.raises(ValueError, match='P must be a square matrix'):
            ppower(SPIN_SYSTEM, _DeviceArray(np.ones((2, 3))), 2)


class TestAHostPropagator:
    @pytest.mark.parametrize('power', [2, 3, 7, 10, 64])
    @pytest.mark.parametrize('to_storage', [np.array, sps.csc_matrix], ids=['dense', 'sparse'])
    def test_it_is_numpys_matrix_power(self, power, to_storage):
        result = ppower(SPIN_SYSTEM, to_storage(PROPAGATOR), power)
        dense = result.toarray() if sps.issparse(result) else result
        np.testing.assert_allclose(dense, np.linalg.matrix_power(PROPAGATOR, power), rtol=0, atol=1e-12)

    def test_the_zero_power_is_an_identity_of_the_same_kind(self):
        dense = ppower(SPIN_SYSTEM, PROPAGATOR, 0)
        np.testing.assert_array_equal(dense, np.eye(3))
        assert dense.dtype == PROPAGATOR.dtype
        sparse = ppower(SPIN_SYSTEM, sps.csc_matrix(PROPAGATOR), 0)
        assert sps.issparse(sparse)
        np.testing.assert_array_equal(sparse.toarray(), np.eye(3))

    def test_the_first_power_is_the_callers_object(self):
        assert ppower(SPIN_SYSTEM, PROPAGATOR, 1) is PROPAGATOR

    @pytest.mark.parametrize('power', [3, 3.0, np.int64(3), np.float64(3.0), np.array([3]), np.array([[3.0]])])
    def test_every_spelling_of_the_power_gives_one_answer(self, power):
        np.testing.assert_array_equal(ppower(SPIN_SYSTEM, PROPAGATOR, power), ppower(SPIN_SYSTEM, PROPAGATOR, 3))


class TestTheGrumble:
    @pytest.mark.parametrize(
        'spin_system, P, N, message',
        [
            pytest.param({}, PROPAGATOR, 2, 'prop_chop must exist', id='no tolerance'),
            pytest.param({'tols': {'prop_chop': -1.0}}, PROPAGATOR, 2, 'non-negative real', id='negative tolerance'),
            pytest.param(SPIN_SYSTEM, 5.0, 2, 'square matrix', id='a bare scalar'),
            pytest.param(SPIN_SYSTEM, np.ones(3), 2, 'square matrix', id='a 1-D array'),
            pytest.param(SPIN_SYSTEM, np.ones((2, 3)), 2, 'square matrix', id='rectangular'),
            pytest.param(SPIN_SYSTEM, np.eye(2, dtype=bool), 2, 'square matrix', id='logical'),
            pytest.param(SPIN_SYSTEM, PROPAGATOR, True, 'non-negative real integer', id='a logical power'),
            pytest.param(SPIN_SYSTEM, PROPAGATOR, -1, 'non-negative real integer', id='negative power'),
            pytest.param(SPIN_SYSTEM, PROPAGATOR, 1.5, 'flintmax', id='fractional power'),
            pytest.param(SPIN_SYSTEM, PROPAGATOR, np.inf, 'flintmax', id='infinite power'),
            pytest.param(SPIN_SYSTEM, PROPAGATOR, 2.0**54, 'flintmax', id='power past flintmax'),
            pytest.param(SPIN_SYSTEM, np.array([[np.nan]]), 2, 'P must be finite', id='NaN in P'),
        ],
    )
    def test_a_bad_argument_is_refused(self, spin_system, P, N, message):
        with pytest.raises(ValueError, match=message):
            ppower(spin_system, P, N)
