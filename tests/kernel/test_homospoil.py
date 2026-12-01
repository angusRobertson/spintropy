"""Parity tests for kernel/homospoil.py.

MATLAB passes ``rho`` by value, so ``homospoil.m``'s zeeman-liouv branch

    problem_dims=size(rho); rho=reshape(rho,[spn_dim spc_dim]);
    ...
    rho(offdiag_mask,:)=0; rho=reshape(rho,problem_dims); return;

filters its own copy and never touches the caller's array. ``np.asarray`` is
the same object for an ndarray and an F-order ``reshape`` is a view for every
state shape reaching it, so without a copy ``rho[offdiag_mask, :] = 0`` would
zero the off-diagonal Liouville entries in the caller's buffer and return an
array sharing its memory. Both Liouville branches of ``homospoil()`` filter a
copy (the sphten-liouv one is ``DIV: 9a67f30cd1be24580ef7b2``).

The same branch computes ``spc_dim`` from the element count. ``np.size(rho)``
on a scipy sparse matrix is the STORED-element count, not MATLAB's ``numel``,
so a sparse state with a zero on the diagonal -- ``state(spin_system, 'Lz',
'1H')`` in zeeman-liouv, two stored elements out of four -- would die in the
reshape with ``cannot reshape array of size 4 into shape (4,0)``. Both
branches count with ``_numel`` (``DIV: c4e91a2b70d8536fa1bc84``).

Ground truth is MATLAB R2026a, with
only ``kernel/``, ``kernel/utilities/`` and ``kernel/includes/`` on the path, on
a hand-built object (``bas.formalism='zeeman-liouv'``, ``bas.basis=zeros(4,2)``):
no ``create()``, no ``basis()``. The transcript::

    HS out    = [0.5;0;0;-0.5]
    HS rho    = [0.5;0.3;0.3;-0.5]
    HS stack  = [0.5 1;0 0;0 0;-0.5 -1] ; rho2 = [0.5 1;0.3 0.6;0.3 0.6;-0.5 -1]
    HS sparse in: out=[0.5;0;0;-0.5] issparse=1
    HS sparse in (offdiag): out=[0.5;0;0;-0.5] issparse=1

MATLAB returns a sparse answer for a sparse input and ``homospoil()`` returns
a dense one. That is a known divergence, so the tests below compare values,
never storage.

Coverage: SCOPE31-PARTIAL -- this pins the by-value contract of both Liouville
branches and the zeeman-liouv sparse fold. Two parts of the function are
untested. The zeeman-hilb branch is run by no test: apart from this file,
every test that reaches ``homospoil()`` builds a sphten-liouv system. The
all-magnetization-destroyed warning is checked by no test, and no test file
contains its text. The 'keep' flag is covered only in sphten-liouv, by
``local_test_homospoil`` in
``spintropy/tests/kernel/test_dynamic_filter_frontends.py``.

``test_dynamic_filter_frontends.py`` calls ``homospoil()`` four times, all
sphten-liouv: one 'keep' and three 'destroy' (one direct, two through
``spinlock()``). ``test_nmr_liquids_alignment_suite.py`` calls it four times
through ``noesyhsqc()``, all sphten-liouv 'destroy'. None of the eight leaves a
zero state, so the warning never fires in either. The one other test module
that reaches ``homospoil()``, ``tests/experiments/nmr_liquids/test_noesyhsqc.py``,
does so through ``noesyhsqc()``, whose grumble admits sphten-liouv only.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from _device_standin import DeviceArray, install_cupy_backend, install_device_backend
from spintropy import basis, create, homospoil, state

# The filter only zeroes entries, so every surviving value is copied exactly
RTOL = 0.0
ATOL = 0.0

# MATLAB's zeeman-liouv input and output columns, from the transcript above
MATLAB_RHO = np.array([0.5, 0.3, 0.3, -0.5])
MATLAB_OUT = np.array([0.5, 0.0, 0.0, -0.5])


def _dense(x):
    """Densify a sparse or dense array."""
    return x.toarray() if sps.issparse(x) else np.asarray(x)


def _system(formalism):
    """A hushed one-proton system in the requested formalism."""
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [0.0]}})
    return basis(spin_system, {'formalism': formalism, 'approximation': 'none'})


@pytest.fixture(scope='module')
def zeeman_liouv_system():
    """The zeeman-liouv formalism, whose branch folds and filters a copy of the state."""
    return _system('zeeman-liouv')


@pytest.fixture(scope='module')
def sphten_liouv_system():
    """The sphten-liouv formalism, whose branch also filters a copy, as the control."""
    return _system('sphten-liouv')


def _zeeman_liouv_state(shape, column):
    """A MATLAB column, as a vector, a column or the two-column stack [c 2*c]."""
    if shape == (4,):
        return column.copy()
    if shape == (4, 1):
        return column.reshape(4, 1).copy()
    return np.column_stack([column, 2.0 * column])


@pytest.mark.parametrize('shape', [(4,), (4, 1), (4, 2)], ids=['vector', 'column', 'stack'])
def test_zeeman_liouv_leaves_the_callers_state_alone(zeeman_liouv_system, shape):
    """homospoil.m's zeeman-liouv branch filters a by-value copy; the caller keeps [0.5;0.3;0.3;-0.5]."""

    # Filter a dense state and keep an untouched reference copy of the input
    rho = _zeeman_liouv_state(shape, MATLAB_RHO)
    before = rho.copy()
    answer = homospoil(zeeman_liouv_system, rho, 'destroy')

    # The caller's array is unchanged and shares no memory with the answer
    np.testing.assert_array_equal(rho, before)
    assert not np.shares_memory(answer, rho)

    # And the answer is MATLAB's, column by column
    expected = _zeeman_liouv_state(shape, MATLAB_OUT)
    np.testing.assert_allclose(_dense(answer), expected, rtol=RTOL, atol=ATOL)
    assert answer.shape == rho.shape


def test_zeeman_liouv_folds_a_sparse_state_by_numel(zeeman_liouv_system):
    """numel(sparse([0.5;0;0;-0.5])) is 4, not the two elements scipy stores."""

    # The state() output itself: two stored elements in a 4 x 1 column
    rho = state(zeeman_liouv_system, 'Lz', '1H')
    assert sps.issparse(rho) and rho.nnz == 2 and rho.shape == (4, 1)
    answer = homospoil(zeeman_liouv_system, rho, 'destroy')

    # The populations pass through unchanged, whatever their last bit is
    np.testing.assert_array_equal(_dense(answer), _dense(rho))
    assert answer.shape == (4, 1)

    # MATLAB was fed the literal column: out=[0.5;0;0;-0.5]
    literal = sps.csc_matrix(MATLAB_OUT.reshape(4, 1))
    assert literal.nnz == 2
    answer = homospoil(zeeman_liouv_system, literal, 'destroy')
    np.testing.assert_allclose(_dense(answer), MATLAB_OUT.reshape(4, 1), rtol=RTOL, atol=ATOL)
    assert answer.shape == (4, 1)


def test_zeeman_liouv_leaves_a_sparse_callers_state_alone(zeeman_liouv_system):
    """The sparse input is not rewritten either, whatever the answer's storage."""

    # All four positions stored, so np.size agrees with numel here
    rho = sps.csc_matrix(MATLAB_RHO.reshape(4, 1))
    before = rho.toarray()
    answer = homospoil(zeeman_liouv_system, rho, 'destroy')

    # MATLAB: out=[0.5;0;0;-0.5], and the caller's matrix still holds 0.3
    np.testing.assert_array_equal(rho.toarray(), before)
    np.testing.assert_allclose(_dense(answer), MATLAB_OUT.reshape(4, 1), rtol=RTOL, atol=ATOL)


def test_sphten_liouv_leaves_the_callers_state_alone(sphten_liouv_system):
    """The sphten-liouv branch filters a copy too: 'destroy' keeps the M=0 states T00 and T10."""

    # The one-spin basis is [0 1 2 3] in linear indexing, so M is [0 1 0 -1]
    np.testing.assert_array_equal(_dense(sphten_liouv_system['bas']['basis']).ravel(), [0, 1, 2, 3])
    rho = np.array([[1.0], [2.0], [3.0], [4.0]])
    before = rho.copy()
    answer = homospoil(sphten_liouv_system, rho, 'destroy')

    # Only the longitudinal states survive, and the caller's column does not move
    np.testing.assert_allclose(_dense(answer), [[1.0], [0.0], [3.0], [0.0]], rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(rho, before)
    assert not np.shares_memory(answer, rho)


@pytest.fixture
def device_backend(monkeypatch):
    """The device stand-in as the active backend."""
    install_device_backend(monkeypatch)


@pytest.fixture
def cupy_backend(monkeypatch):
    """CuPy's backend, where CuPy and a device are present."""
    return install_cupy_backend(monkeypatch)


def _sphten_state(columns):
    """A one-spin sphten-liouv state of four entries, as a column or a stack of distinct columns."""
    column = np.array([1.0, 2.0 + 0.5j, 3.0, 4.0 - 1j])
    return np.column_stack([column * (k + 1) for k in range(columns)])


class TestADeviceState:
    """`homospoil.m` filters a gpuArray where it lives: host data assigned by index into a gpuArray stays a gpuArray,
    so `step()`'s device state leaves the filter on the device. The answer must be the host answer exactly, and the
    caller's device state must not change."""

    @pytest.mark.parametrize('zqc_flag', ['destroy', 'keep'])
    @pytest.mark.parametrize('columns', [1, 2])
    def test_sphten_liouv_filters_a_device_state_on_the_device(
        self, sphten_liouv_system, device_backend, zqc_flag, columns
    ):
        rho = _sphten_state(columns)
        device_rho = DeviceArray(rho.copy())
        answer = homospoil(sphten_liouv_system, device_rho, zqc_flag)
        assert isinstance(answer, DeviceArray)
        np.testing.assert_array_equal(answer.array, homospoil(sphten_liouv_system, rho, zqc_flag))
        np.testing.assert_array_equal(device_rho.array, rho)

    @pytest.mark.parametrize('shape', [(4, 1), (4, 2)], ids=['column', 'stack'])
    def test_zeeman_liouv_filters_a_device_state_on_the_device(self, zeeman_liouv_system, device_backend, shape):
        rho = _zeeman_liouv_state(shape, MATLAB_RHO)
        device_rho = DeviceArray(rho.copy())
        answer = homospoil(zeeman_liouv_system, device_rho, 'destroy')
        assert isinstance(answer, DeviceArray)
        np.testing.assert_array_equal(answer.array, _zeeman_liouv_state(shape, MATLAB_OUT))
        np.testing.assert_array_equal(device_rho.array, rho)


class TestOnCuPy:
    """The same filters on CuPy itself. Skipped where CuPy or a device is absent."""

    @pytest.mark.parametrize('zqc_flag', ['destroy', 'keep'])
    def test_sphten_liouv_filters_a_cupy_state(self, sphten_liouv_system, cupy_backend, zqc_flag):
        cupy = cupy_backend
        rho = _sphten_state(2)
        answer = homospoil(sphten_liouv_system, cupy.asarray(rho), zqc_flag)
        assert isinstance(answer, cupy.ndarray)
        np.testing.assert_array_equal(cupy.asnumpy(answer), homospoil(sphten_liouv_system, rho, zqc_flag))

    def test_zeeman_liouv_filters_a_cupy_state(self, zeeman_liouv_system, cupy_backend):
        cupy = cupy_backend
        rho = _zeeman_liouv_state((4, 2), MATLAB_RHO)
        answer = homospoil(zeeman_liouv_system, cupy.asarray(rho), 'destroy')
        assert isinstance(answer, cupy.ndarray)
        np.testing.assert_array_equal(cupy.asnumpy(answer), _zeeman_liouv_state((4, 2), MATLAB_OUT))
