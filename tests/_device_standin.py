"""Stand-ins for CuPy's device arrays and for the GPU backend, so that a test can drive a device path on a host
that has no GPU and no CuPy, and two helpers that install a backend for one test.

A stand-in fails where CuPy fails, and for CuPy's reason:

- numpy's implicit conversion of a device array raises TypeError('Implicit conversion to a NumPy array is not
  allowed'), as cupy.ndarray.__array__ does, so a NumPy function or a SciPy product handed a device array fails as
  it does on a GPU;
- arithmetic, a ufunc or an array function that meets a host array raises TypeError, as CuPy's refuse a
  numpy.ndarray operand;
- an indexed store of a non-scalar host array raises CuPy's ValueError('non-scalar numpy.ndarray cannot be used for
  fill');
- a device 0-d converts to a Python scalar through float() and complex(), as CuPy's does, so NumPy takes one into a
  host scalar slot, as it takes CuPy's.

Every computation runs in NumPy on the wrapped host array, so a device path computes exactly what the host path
computes, operation for operation, and a test can ask for equality rather than closeness.

install_cupy_backend() skips the test unless CuPy imports and sees a CUDA device, so that the same test runs on a GPU
node and skips elsewhere.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.backend._numpy_backend import NumpyBackend


def _on_device(operand):
    """The host value behind a device stand-in; a host array beside a device one is refused, as CuPy refuses it."""

    if isinstance(operand, DeviceArray):
        return operand.array
    if isinstance(operand, (list, tuple)):
        return type(operand)(_on_device(element) for element in operand)
    if (isinstance(operand, np.ndarray) and operand.ndim > 0) or sps.issparse(operand):
        raise TypeError(f'Unsupported type {type(operand)}')
    return operand


def _to_device(result):
    """A host result put back on the stand-in device, as CuPy returns its arrays and its 0-d reductions."""

    if isinstance(result, (np.ndarray, np.generic)):
        return DeviceArray(result)
    if isinstance(result, tuple):
        return tuple(_to_device(element) for element in result)
    return result


class DeviceArray:
    """Stands in for a cupy.ndarray: numpy's implicit conversion raises TypeError, and so does any arithmetic, ufunc or
    array function that meets a host array, as CuPy's do. A device 0-d converts to a Python scalar, as CuPy's does."""

    __array_priority__ = 101

    def __init__(self, array):
        self.array = np.asarray(array)

    shape = property(lambda self: self.array.shape)
    ndim = property(lambda self: self.array.ndim)
    dtype = property(lambda self: self.array.dtype)
    size = property(lambda self: self.array.size)
    T = property(lambda self: DeviceArray(self.array.T))
    real = property(lambda self: DeviceArray(self.array.real))
    imag = property(lambda self: DeviceArray(self.array.imag))

    def __array__(self, *args, **kwargs):
        raise TypeError('Implicit conversion to a NumPy array is not allowed')

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if 'out' in kwargs:
            raise TypeError('the stand-in takes no out=')
        return _to_device(getattr(ufunc, method)(*(_on_device(operand) for operand in inputs), **kwargs))

    def __array_function__(self, func, types, args, kwargs):
        return _to_device(func(*_on_device(args), **{key: _on_device(value) for key, value in kwargs.items()}))

    def __repr__(self):
        return f'DeviceArray({self.array!r})'

    def __len__(self):
        return len(self.array)

    def __bool__(self):
        return bool(self.array)

    def __float__(self):
        return float(self.array.reshape(()))

    def __complex__(self):
        return complex(self.array.reshape(()))

    def __int__(self):
        return int(self.array.reshape(()))

    def __getitem__(self, key):
        return DeviceArray(self.array[_index(key)])

    def __setitem__(self, key, value):
        if isinstance(value, np.ndarray) and value.ndim > 0:
            raise ValueError('non-scalar numpy.ndarray cannot be used for fill')
        if sps.issparse(value) or isinstance(value, DeviceSparse):
            raise TypeError(f'Unsupported type {type(value)}')
        self.array[_index(key)] = value.array if isinstance(value, DeviceArray) else value

    def __matmul__(self, other):
        if isinstance(other, DeviceSparse):
            return DeviceArray(self.array @ other.matrix)
        return DeviceArray(self.array @ _on_device(other))

    def __rmatmul__(self, other):
        return DeviceArray(_on_device(other) @ self.array)

    def __add__(self, other):
        return DeviceArray(self.array + _on_device(other))

    def __radd__(self, other):
        return DeviceArray(_on_device(other) + self.array)

    def __sub__(self, other):
        return DeviceArray(self.array - _on_device(other))

    def __rsub__(self, other):
        return DeviceArray(_on_device(other) - self.array)

    def __mul__(self, other):
        return DeviceArray(self.array * _on_device(other))

    def __rmul__(self, other):
        return DeviceArray(_on_device(other) * self.array)

    def __truediv__(self, other):
        return DeviceArray(self.array / _on_device(other))

    def __rtruediv__(self, other):
        return DeviceArray(_on_device(other) / self.array)

    def __neg__(self):
        return DeviceArray(-self.array)

    def __abs__(self):
        return DeviceArray(abs(self.array))

    def __lt__(self, other):
        return DeviceArray(self.array < _on_device(other))

    def __gt__(self, other):
        return DeviceArray(self.array > _on_device(other))

    def copy(self, order='C'):
        return DeviceArray(self.array.copy(order=order))

    def reshape(self, *shape, order='C'):
        return DeviceArray(self.array.reshape(*shape, order=order))

    def ravel(self, order='C'):
        return DeviceArray(self.array.ravel(order=order))

    def flatten(self, order='C'):
        return DeviceArray(self.array.flatten(order=order))

    def squeeze(self, *args):
        return DeviceArray(self.array.squeeze(*args))

    def transpose(self, *axes):
        return DeviceArray(self.array.transpose(*axes))

    def conj(self):
        return DeviceArray(self.array.conj())

    def conjugate(self):
        return DeviceArray(self.array.conjugate())

    def sum(self, *args, **kwargs):
        return DeviceArray(self.array.sum(*args, **kwargs))

    def astype(self, dtype, **kwargs):
        return DeviceArray(self.array.astype(dtype, **kwargs))

    def item(self):
        return self.array.item()

    def get(self):
        return self.array.copy()


def _index(key):
    """An index with its device parts read on the device, as CuPy reads index arrays of either kind."""

    if isinstance(key, tuple):
        return tuple(_index(part) for part in key)
    return key.array if isinstance(key, DeviceArray) else key


class DeviceSparse:
    """Stands in for a cupyx.scipy.sparse CSR matrix, which scipy's issparse does not recognise."""

    ndim = 2
    format = 'csr'

    def __init__(self, matrix):
        self.matrix = sps.csr_matrix(matrix)

    shape = property(lambda self: self.matrix.shape)
    dtype = property(lambda self: self.matrix.dtype)
    nnz = property(lambda self: self.matrix.nnz)
    data = property(lambda self: DeviceArray(self.matrix.data))
    T = property(lambda self: DeviceSparse(self.matrix.T))

    def __array__(self, *args, **kwargs):
        raise TypeError('Implicit conversion to a NumPy array is not allowed')

    def tocoo(self):
        return DeviceCoo(self.matrix.tocoo())

    def toarray(self):
        return DeviceArray(self.matrix.toarray())

    def get(self):
        return self.matrix.copy()

    def conj(self):
        return DeviceSparse(self.matrix.conj())

    def __matmul__(self, other):
        if isinstance(other, DeviceSparse):
            return DeviceSparse(self.matrix @ other.matrix)
        if isinstance(other, DeviceArray):
            return DeviceArray(self.matrix @ other.array)
        raise TypeError(f'Unsupported type {type(other)}')

    def __mul__(self, other):
        if not np.isscalar(other):
            raise TypeError(f'Unsupported type {type(other)}')
        return DeviceSparse(self.matrix * other)

    __rmul__ = __mul__


class DeviceCoo:
    """Stands in for the coo_matrix a cupyx CSR matrix converts into: its index and value arrays live on the device."""

    def __init__(self, matrix):
        self.matrix = matrix

    shape = property(lambda self: self.matrix.shape)
    nnz = property(lambda self: self.matrix.nnz)
    row = property(lambda self: DeviceArray(self.matrix.row))
    col = property(lambda self: DeviceArray(self.matrix.col))
    data = property(lambda self: DeviceArray(self.matrix.data))


class DeviceBackend(NumpyBackend):
    """Stands in for the GPU backend's four array functions, with the stand-in arrays above as its device arrays."""

    def to_gpu(self, x):
        if isinstance(x, (DeviceArray, DeviceSparse)):
            return x
        if sps.issparse(x):
            return DeviceSparse(x)
        if isinstance(x, np.ndarray):
            return DeviceArray(x)
        if isinstance(x, list):
            return [self.to_gpu(element) for element in x]
        return x

    def to_cpu(self, x):
        if isinstance(x, (DeviceArray, DeviceSparse)):
            return x.get()
        if isinstance(x, list):
            return [self.to_cpu(element) for element in x]
        return x

    def is_gpu(self, x):
        return isinstance(x, (DeviceArray, DeviceSparse))

    def issparse_any(self, x):
        return sps.issparse(x) or isinstance(x, DeviceSparse)


def install_device_backend(monkeypatch) -> DeviceBackend:
    """Make the stand-in the active backend for one test, and return it."""

    backend = DeviceBackend()
    monkeypatch.setattr('spintropy.kernel.backend._active_backend', backend)
    return backend


def install_cupy_backend(monkeypatch):
    """Make CuPy's own backend the active one for one test, and return the cupy module; skip the test unless CuPy
    imports and sees a CUDA device."""

    cupy = pytest.importorskip('cupy')
    try:
        device_count = cupy.cuda.runtime.getDeviceCount()
    except Exception as error:
        pytest.skip(f'no CUDA device: {error}')
    if device_count < 1:
        pytest.skip('no CUDA device')
    from spintropy.kernel.backend._cupy_backend import CupyBackend

    monkeypatch.setattr('spintropy.kernel.backend._active_backend', CupyBackend())
    return cupy


def to_host(value):
    """The host value behind a stand-in, element by element through a list; anything else unchanged."""

    if isinstance(value, DeviceArray):
        return value.array
    if isinstance(value, DeviceSparse):
        return value.matrix
    if isinstance(value, list):
        return [to_host(element) for element in value]
    return value


def on_device(value):
    """A host array or sparse matrix put on the stand-in device; anything else unchanged."""

    if sps.issparse(value):
        return DeviceSparse(value)
    if isinstance(value, np.ndarray):
        return DeviceArray(value)
    return value


def device_step(host_step):
    """`step()` as it is under the GPU backend, which returns device arrays: the host step's answer, from host or
    device inputs, put on the stand-in device."""

    def stepped(spin_system, generator, rho, time_step, *args, **kwargs):
        return on_device(host_step(spin_system, to_host(generator), to_host(rho), time_step, *args, **kwargs))

    return stepped
