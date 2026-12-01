"""Tests for kernel/utilities/fpl2phan.py.

Target: src/spintropy/kernel/utilities/fpl2phan.py

A state that is an image times a spin state, written as the Kronecker product
with the spin index fastest, paints the image times the overlap of the coil
with the spin state. That identity holds without MATLAB and is what the working
calls below are compared with.

The input check must look at dims as it was passed. A cast to int first
truncates 2.5 to 2 and drops an imaginary part, and the check for real positive
integers then has nothing left to find.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from _device_standin import DeviceArray, install_cupy_backend, install_device_backend
from spintropy import fpl2phan

DIMS_MESSAGE = 'dims must be a row vector of real positive integers.'


def _painted_state(image, spin_state):
    """The Kronecker product of the flattened image with a spin state, spin index fastest."""
    return np.kron(image.ravel(order='F'), spin_state)


def test_a_state_paints_its_image_times_the_coil_overlap():
    image = np.arange(8.0).reshape((2, 4), order='F')
    spin_state = np.array([1.0, 0.0])
    coil = np.array([0.5, 0.0])

    got = fpl2phan(_painted_state(image, spin_state), coil, np.array([2, 4]))

    assert got.shape == (2, 4)
    assert np.max(np.abs(got - 0.5 * image)) < 1e-15


def test_dims_as_a_list_of_integers_still_works():
    image = np.arange(8.0).reshape((2, 4), order='F')
    got = fpl2phan(_painted_state(image, np.array([1.0])), np.array([1.0]), [2, 4])
    assert np.array_equal(got, image)


def test_dims_as_whole_floats_still_works():
    image = np.arange(8.0).reshape((2, 4), order='F')
    got = fpl2phan(_painted_state(image, np.array([1.0])), np.array([1.0]), [2.0, 4.0])
    assert np.array_equal(got, image)


def test_a_fractional_dim_is_refused_instead_of_truncated():
    """A truncation would read [2.5, 4] as [2, 4], and 8 == 2 * 4 * 1 would let it through."""

    with pytest.raises(ValueError, match=DIMS_MESSAGE):
        fpl2phan(np.ones(8), np.array([1.0]), [2.5, 4])


def test_a_fractional_dim_in_an_array_is_refused_instead_of_truncated():
    with pytest.raises(ValueError, match=DIMS_MESSAGE):
        fpl2phan(np.ones(8), np.array([1.0]), np.array([2.5, 4.0]))


def test_a_complex_dim_is_refused_instead_of_truncated():
    with pytest.raises(ValueError, match=DIMS_MESSAGE):
        fpl2phan(np.ones(8), np.array([1.0]), np.array([2.0 + 1e-3j, 4.0]))


def test_a_complex_dtype_with_zero_imaginary_parts_still_works():
    """MATLAB narrows a complex value with no imaginary part, so this input has always worked and still does."""

    image = np.arange(8.0).reshape((2, 4), order='F')
    got = fpl2phan(_painted_state(image, np.array([1.0])), np.array([1.0]), np.array([2.0, 4.0], dtype=complex))
    assert np.array_equal(got, image)


def test_a_boolean_dims_is_refused_as_it_is_not_numeric_to_matlab():
    with pytest.raises(ValueError, match=DIMS_MESSAGE):
        fpl2phan(np.ones(1), np.array([1.0]), np.array([True]))


def test_a_dim_below_one_is_still_refused():
    with pytest.raises(ValueError, match=DIMS_MESSAGE):
        fpl2phan(np.ones(4), np.array([1.0]), [0, 4])


def test_a_state_of_the_wrong_length_is_still_refused():
    with pytest.raises(ValueError, match='numel'):
        fpl2phan(np.ones(7), np.array([1.0]), [2, 4])


@pytest.mark.parametrize(
    'bad',
    [
        pytest.param([2.0 + 1e-3j, 4], id='complex-list'),
        pytest.param((2.5, 4), id='fractional-tuple'),
        pytest.param([np.nan, 4], id='nan-list'),
        pytest.param(np.array([np.nan, 4.0]), id='nan-array'),
        pytest.param(['2', '4'], id='strings'),
    ],
)
def test_what_matlab_refuses_is_refused_with_its_message_in_every_container(bad):
    """Each spelling of dims has its own branch; MATLAB's isnumeric, isreal and mod refuse all of them."""

    with pytest.raises(ValueError, match=DIMS_MESSAGE):
        fpl2phan(np.ones(8), np.array([1.0]), bad)


@pytest.mark.parametrize(
    'good',
    [
        pytest.param((2, 4), id='tuple'),
        pytest.param([np.float64(2), np.int64(4)], id='numpy-scalars'),
        pytest.param([np.array([2]), np.array([4])], id='one-element-arrays'),
        pytest.param(np.array([[2], [4]]), id='column'),
    ],
)
def test_every_spelling_of_working_dims_paints_the_same_image(good):
    image = np.arange(8.0).reshape((2, 4), order='F')
    got = fpl2phan(_painted_state(image, np.array([1.0])), np.array([1.0]), good)
    assert np.array_equal(got, image)


def test_a_zero_imaginary_part_reaches_no_cast_that_would_discard_one():
    """The check and the body take the real part before their casts, so numpy has nothing to warn about."""

    image = np.arange(8.0).reshape((2, 4), order='F')
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*[Cc]asting complex.*')
        got = fpl2phan(_painted_state(image, np.array([1.0])), np.array([1.0]), np.array([2.0, 4.0], dtype=complex))
    assert np.array_equal(got, image)


@pytest.fixture
def device_backend(monkeypatch):
    """The device stand-in as the active backend."""
    return install_device_backend(monkeypatch)


def _imaging_problem():
    """A two-spin-state image of 3 x 4 voxels, with a complex coil, as `fpl2phan` meets it after `step()`."""
    image = (np.arange(12.0) - 4.0).reshape((3, 4), order='F') + 0.5j
    spin_state = np.array([1.0 - 0.5j, 0.25 + 2.0j])
    coil = np.array([0.5 + 0.1j, -0.2j])
    return _painted_state(image, spin_state), coil, np.array([3, 4])


class TestADeviceState:
    """`fpl2phan.m` folds the state, takes coil' * rho and reshapes it, all where the state is, so a gpuArray state
    gives a gpuArray image. fpl2phan() moves the one-column coil to the device, and the image returns on the device,
    equal to the host image: the stand-in computes in NumPy."""

    def test_a_device_state_paints_a_device_image(self, device_backend):
        rho, coil, dims = _imaging_problem()
        image = fpl2phan(DeviceArray(rho), coil, dims)
        assert isinstance(image, DeviceArray)
        np.testing.assert_array_equal(image.array, fpl2phan(rho, coil, dims))

    def test_a_device_state_with_dims_as_a_list(self, device_backend):
        rho, coil, _ = _imaging_problem()
        image = fpl2phan(DeviceArray(rho), coil, [3, 4])
        assert isinstance(image, DeviceArray) and image.shape == (3, 4)
        np.testing.assert_array_equal(image.array, fpl2phan(rho, coil, [3, 4]))

    def test_a_device_state_of_the_wrong_length_is_still_refused(self, device_backend):
        rho, coil, dims = _imaging_problem()
        with pytest.raises(ValueError, match='numel'):
            fpl2phan(DeviceArray(rho[:-2]), coil, dims)


class TestOnCuPy:
    """The same on CuPy, where the reshape takes a NumPy shape array. Skipped where CuPy or a device is absent."""

    def test_a_cupy_state_paints_a_cupy_image(self, monkeypatch):
        cupy = install_cupy_backend(monkeypatch)
        rho, coil, dims = _imaging_problem()
        image = fpl2phan(cupy.asarray(rho), coil, dims)
        assert isinstance(image, cupy.ndarray) and image.shape == (3, 4)
        np.testing.assert_allclose(cupy.asnumpy(image), fpl2phan(rho, coil, dims), rtol=1e-14, atol=1e-14)
