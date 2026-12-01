"""Tests for src/spintropy/kernel/utilities/mtimes_fallback.py.

Sparse-sparse products on the GPU go through cuSPARSE, which refuses some inputs with
CUSPARSE_STATUS_INSUFFICIENT_RESOURCES, and asks for workspaces that do not fit on the device, which CuPy refuses with
its OutOfMemoryError. `mtimes_fallback` catches those two refusals, of a product of two sparse device matrices,
reports each with its own line, computes the product on the CPU and returns it to the device. Every other failure
propagates, and every other product is `A @ B`.

What is tested:

- a host product, dense or sparse, a polyadic and an opium are `A @ B`, and the CPU backend watches for nothing;
- under a stand-in GPU backend whose two refusal classes are stand-ins, a sparse-sparse device product refused for
  want of resources or of memory is caught, reported once with its own line, and recomputed on the CPU, exactly;
  the cuSPARSE status is read from the error's status code, not from its message; any other status, any other
  exception, a host MemoryError, and a refusal of a product that is not sparse-sparse on the device all propagate;
- the input checks;
- each call site that goes through it reaches it with its device operands;
- on CuPy itself, that the status code the fallback reads is the one cuSPARSE's error carries for that refusal, that
  both refusals are caught, that an out-of-memory error from a product that is not sparse-sparse propagates, and that
  a CuPy whose cuSPARSE binding does not import still gives a working GPU backend, whose products pass unwatched.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.utilities.mtimes_fallback as fallback_module
from _device_standin import DeviceArray, DeviceBackend, DeviceSparse, install_cupy_backend
from spintropy import Opium, Polyadic, mtimes_fallback

SPIN_SYSTEM = {'sys': {'output': 'hush', 'disable': [], 'enable': ['gpu']}}

REFUSAL = 'CUSPARSE_STATUS_INSUFFICIENT_RESOURCES: insufficient resources'

# cuSPARSE's status codes for the refusal, for an allocation failure and for an internal error; measured on an A40,
# CuPy 13.6.0's CuSparseError of each reads 'CUSPARSE_STATUS_INSUFFICIENT_RESOURCES: insufficient resources',
# 'CUSPARSE_STATUS_ALLOC_FAILED: out of memory' and 'CUSPARSE_STATUS_INTERNAL_ERROR: internal error'
INSUFFICIENT_RESOURCES = 11
ALLOC_FAILED = 2
INTERNAL_ERROR = 7

# The two lines the fallback writes, one for each refusal
RESOURCES_LINE = 'WARNING - cuSPARSE has insufficient resources for a sparse product, computing it on CPU.'
MEMORY_LINE = 'WARNING - the GPU has insufficient memory for a sparse product, computing it on CPU.'


class _CuSparseError(RuntimeError):
    """Stands in for cuSPARSE's error class: it carries its status code, and its message begins with the status name."""

    def __init__(self, status, message=REFUSAL):
        super().__init__(message)
        self.status = status


class _OutOfMemoryError(MemoryError):
    """Stands in for CuPy's out-of-memory error, which is a MemoryError."""


class _FallbackBackend(DeviceBackend):
    """The device stand-in, with the classes of the two refusals as the GPU backend names them."""

    cusparse_error = _CuSparseError
    out_of_memory_error = _OutOfMemoryError


class _RefusingHostSparse(sps.csr_matrix):
    """A host sparse matrix whose product raises cuSPARSE's refusal, which no host product can meet."""

    def __matmul__(self, other):
        raise _CuSparseError(INSUFFICIENT_RESOURCES)


class _RefusingSparse(DeviceSparse):
    """A device sparse matrix whose product with another raises, as cuSPARSE raised for phase_encoding_2d."""

    def __init__(self, matrix, failure):
        super().__init__(matrix)
        self.failure = failure

    def __matmul__(self, other):
        raise self.failure


def _matrices(seed):
    """Two sparse complex matrices that multiply."""
    rng = np.random.default_rng(seed)
    a = sps.random(6, 5, density=0.4, random_state=rng) + 1j * sps.random(6, 5, density=0.3, random_state=rng)
    b = sps.random(5, 4, density=0.4, random_state=rng) + 1j * sps.random(5, 4, density=0.3, random_state=rng)
    return sps.csr_matrix(a), sps.csr_matrix(b)


@pytest.fixture
def reports(monkeypatch):
    """Every report() line the fallback writes."""
    lines = []
    monkeypatch.setattr(fallback_module, 'report', lambda spin_system, line: lines.append(line))
    return lines


@pytest.fixture
def fallback_backend(monkeypatch):
    """The stand-in GPU backend with its cuSPARSE error class."""
    monkeypatch.setattr('spintropy.kernel.backend._active_backend', _FallbackBackend())


class TestEveryOtherProductIsTheProduct:
    def test_a_dense_host_product(self):
        a, b = (matrix.toarray() for matrix in _matrices(1))
        np.testing.assert_array_equal(mtimes_fallback(SPIN_SYSTEM, a, b), a @ b)

    def test_a_sparse_host_product_stays_sparse(self):
        a, b = _matrices(2)
        product = mtimes_fallback(SPIN_SYSTEM, a, b)
        assert sps.issparse(product)
        np.testing.assert_array_equal(product.toarray(), (a @ b).toarray())

    def test_a_polyadic_and_an_opium_multiply_by_their_own_rules(self):
        polyadic = Polyadic([[np.eye(2), np.diag([1.0, 2.0, 3.0])]])
        column = np.arange(6.0).reshape(6, 1)
        np.testing.assert_array_equal(mtimes_fallback(SPIN_SYSTEM, polyadic, column), polyadic @ column)
        np.testing.assert_array_equal(mtimes_fallback(SPIN_SYSTEM, Opium(6, 2.0), column), 2.0 * column)

    def test_the_cpu_backend_catches_nothing(self, reports):
        """Under the NumPy backend there is no cuSPARSE error class, so even its refusal propagates."""
        a, b = _matrices(3)
        with pytest.raises(_CuSparseError):
            mtimes_fallback(SPIN_SYSTEM, _RefusingHostSparse(a), b)
        assert reports == []


class TestTheRefusedProduct:
    @pytest.mark.parametrize(
        'refusal',
        [_CuSparseError(INSUFFICIENT_RESOURCES), _OutOfMemoryError('Out of memory allocating 66,136,833,536 bytes')],
        ids=['resources', 'memory'],
    )
    def test_is_computed_on_the_cpu_and_returned_to_the_device(self, fallback_backend, reports, refusal):
        a, b = _matrices(4)
        product = mtimes_fallback(SPIN_SYSTEM, _RefusingSparse(a, refusal), DeviceSparse(b))
        assert isinstance(product, DeviceSparse)
        np.testing.assert_array_equal(product.matrix.toarray(), (a @ b).toarray())

    def test_is_reported_once(self, fallback_backend, reports):
        a, b = _matrices(5)
        mtimes_fallback(SPIN_SYSTEM, _RefusingSparse(a, _CuSparseError(INSUFFICIENT_RESOURCES)), DeviceSparse(b))
        assert reports == [RESOURCES_LINE]

    def test_a_refusal_for_want_of_memory_is_reported_with_its_own_line(self, fallback_backend, reports):
        a, b = _matrices(15)
        mtimes_fallback(SPIN_SYSTEM, _RefusingSparse(a, _OutOfMemoryError('out of memory')), DeviceSparse(b))
        assert reports == [MEMORY_LINE]

    def test_the_status_code_is_read_not_the_message(self, fallback_backend, reports):
        """The refusal's code under another message is caught; another code under the refusal's message is not."""
        a, b = _matrices(16)
        caught = mtimes_fallback(
            SPIN_SYSTEM, _RefusingSparse(a, _CuSparseError(INSUFFICIENT_RESOURCES, 'reworded')), DeviceSparse(b)
        )
        np.testing.assert_array_equal(caught.matrix.toarray(), (a @ b).toarray())
        with pytest.raises(_CuSparseError):
            mtimes_fallback(SPIN_SYSTEM, _RefusingSparse(a, _CuSparseError(INTERNAL_ERROR, REFUSAL)), DeviceSparse(b))
        assert reports == [RESOURCES_LINE]

    def test_an_unrefused_device_product_stays_on_the_device(self, fallback_backend, reports):
        a, b = _matrices(6)
        product = mtimes_fallback(SPIN_SYSTEM, DeviceSparse(a), DeviceSparse(b))
        assert isinstance(product, DeviceSparse)
        np.testing.assert_array_equal(product.matrix.toarray(), (a @ b).toarray())
        assert reports == []

    @pytest.mark.parametrize(
        'failure',
        [
            _CuSparseError(INTERNAL_ERROR, 'CUSPARSE_STATUS_INTERNAL_ERROR: internal error'),
            _CuSparseError(ALLOC_FAILED, 'CUSPARSE_STATUS_ALLOC_FAILED: out of memory'),
            MemoryError('out of memory'),
            ValueError('dimension mismatch'),
        ],
        ids=['internal error', 'alloc failed', 'memory error', 'value error'],
    )
    def test_any_other_failure_propagates(self, fallback_backend, reports, failure):
        a, b = _matrices(7)
        with pytest.raises(type(failure), match=str(failure).split(':')[0]):
            mtimes_fallback(SPIN_SYSTEM, _RefusingSparse(a, failure), DeviceSparse(b))
        assert reports == []

    @pytest.mark.parametrize(
        'refusal',
        [_CuSparseError(INSUFFICIENT_RESOURCES), _OutOfMemoryError('out of memory')],
        ids=['resources', 'memory'],
    )
    def test_a_refusal_from_a_product_that_is_not_two_device_sparse_matrices_propagates(
        self, fallback_backend, reports, refusal
    ):
        a, b = _matrices(8)
        with pytest.raises(type(refusal)):
            mtimes_fallback(SPIN_SYSTEM, _RefusingSparse(a, refusal), DeviceArray(b.toarray()))
        assert reports == []


class TestInputChecks:
    def test_the_spin_system_must_be_a_dict_or_none(self):
        a, b = _matrices(9)
        with pytest.raises(ValueError, match='spin_system must be a Spinach data object or None.'):
            mtimes_fallback('hush', a, b)
        np.testing.assert_array_equal(mtimes_fallback(None, a, b).toarray(), (a @ b).toarray())

    def test_a_non_numeric_operand_is_refused(self):
        a, _ = _matrices(10)
        with pytest.raises(ValueError, match='B must be a numeric matrix, a polyadic or an opium.'):
            mtimes_fallback(SPIN_SYSTEM, a, 'not a matrix')
        with pytest.raises(ValueError, match='A must be a numeric matrix, a polyadic or an opium.'):
            mtimes_fallback(SPIN_SYSTEM, [[1.0]], a)

    def test_the_inner_dimensions_must_agree(self):
        a, b = _matrices(11)
        with pytest.raises(ValueError, match='the inner dimensions of A and B must agree.'):
            mtimes_fallback(SPIN_SYSTEM, b, a)


class TestEveryRoutedSiteReachesIt:
    """Each product routed through the fallback reaches it, with device operands where the site has them."""

    @pytest.fixture
    def calls(self, monkeypatch):
        """A recorder in place of the fallback, in every module that calls it."""
        import spintropy.kernel.evolution as evolution_module
        import spintropy.kernel.ppower as ppower_module
        import spintropy.kernel.propagator as propagator_module
        import spintropy.kernel.pulses.shaped_pulse_af as shaped_pulse_af_module
        import spintropy.kernel.step as step_module

        recorded = []

        def recorder(spin_system, a, b):
            recorded.append((type(a).__name__, type(b).__name__))
            return a @ b

        for module in (evolution_module, ppower_module, propagator_module, shaped_pulse_af_module, step_module):
            monkeypatch.setattr(module, 'mtimes_fallback', recorder)
        return recorded

    def test_ppower_squares_and_multiplies_through_it(self, monkeypatch, calls):
        import spintropy.kernel.ppower as ppower_module

        monkeypatch.setattr('spintropy.kernel.backend._active_backend', _FallbackBackend())
        monkeypatch.setattr(ppower_module, 'clean_up', lambda spin_system, array, tolerance: array)
        spin_system = {'tols': {'prop_chop': 1e-14, 'small_matrix': 1, 'dense_matrix': 0.99}, 'sys': {}}
        propagator = sps.csr_matrix(np.array([[0.8, 0.1j, 0.0], [0.1j, 0.7, 0.2], [0.0, 0.2, 0.9]]))
        answer = ppower_module.ppower(spin_system, DeviceSparse(propagator), 5)
        assert isinstance(answer, DeviceSparse)
        assert ('DeviceSparse', 'DeviceSparse') in calls
        np.testing.assert_allclose(answer.matrix.toarray(), np.linalg.matrix_power(propagator.toarray(), 5), atol=1e-14)


class TestOnCuPy:
    """cuSPARSE's own error class. Skipped where CuPy or a device is absent."""

    def test_the_refusal_carries_the_status_code_the_fallback_reads(self, monkeypatch):
        install_cupy_backend(monkeypatch)
        from cupy_backends.cuda.libs import cusparse

        error = cusparse.CuSparseError(INSUFFICIENT_RESOURCES)
        assert error.status == fallback_module._CUSPARSE_STATUS_INSUFFICIENT_RESOURCES
        assert str(error) == REFUSAL

    def test_a_cupy_refusal_is_computed_on_the_cpu(self, monkeypatch, reports):
        cupy = install_cupy_backend(monkeypatch)
        import cupyx.scipy.sparse
        from cupy_backends.cuda.libs import cusparse

        class Refusing(cupyx.scipy.sparse.csr_matrix):
            def __matmul__(self, other):
                raise cusparse.CuSparseError(INSUFFICIENT_RESOURCES)

        a, b = _matrices(12)
        product = mtimes_fallback(SPIN_SYSTEM, Refusing(a), cupyx.scipy.sparse.csr_matrix(b))
        assert cupyx.scipy.sparse.issparse(product)
        np.testing.assert_allclose(product.get().toarray(), (a @ b).toarray(), rtol=1e-14, atol=1e-14)
        assert len(reports) == 1
        assert cupy is not None

    def test_another_cupy_status_propagates(self, monkeypatch, reports):
        install_cupy_backend(monkeypatch)
        import cupyx.scipy.sparse
        from cupy_backends.cuda.libs import cusparse

        class Failing(cupyx.scipy.sparse.csr_matrix):
            def __matmul__(self, other):
                raise cusparse.CuSparseError(INTERNAL_ERROR)

        a, b = _matrices(14)
        with pytest.raises(cusparse.CuSparseError, match='CUSPARSE_STATUS_INTERNAL_ERROR'):
            mtimes_fallback(SPIN_SYSTEM, Failing(a), cupyx.scipy.sparse.csr_matrix(b))
        assert reports == []

    def test_an_unrefused_cupy_product_stays_on_the_device(self, monkeypatch, reports):
        install_cupy_backend(monkeypatch)
        import cupyx.scipy.sparse

        a, b = _matrices(13)
        product = mtimes_fallback(SPIN_SYSTEM, cupyx.scipy.sparse.csr_matrix(a), cupyx.scipy.sparse.csr_matrix(b))
        assert cupyx.scipy.sparse.issparse(product)
        np.testing.assert_allclose(product.get().toarray(), (a @ b).toarray(), rtol=1e-14, atol=1e-14)
        assert reports == []

    def test_a_cupy_out_of_memory_refusal_is_computed_on_the_cpu(self, monkeypatch, reports):
        cupy = install_cupy_backend(monkeypatch)
        import cupyx.scipy.sparse

        class Refusing(cupyx.scipy.sparse.csr_matrix):
            def __matmul__(self, other):
                raise cupy.cuda.memory.OutOfMemoryError(66136833536, 109795840)

        a, b = _matrices(17)
        product = mtimes_fallback(SPIN_SYSTEM, Refusing(a), cupyx.scipy.sparse.csr_matrix(b))
        assert cupyx.scipy.sparse.issparse(product)
        np.testing.assert_allclose(product.get().toarray(), (a @ b).toarray(), rtol=1e-14, atol=1e-14)
        assert reports == [MEMORY_LINE]

    def test_a_cupy_out_of_memory_error_from_a_sparse_dense_product_propagates(self, monkeypatch, reports):
        cupy = install_cupy_backend(monkeypatch)
        import cupyx.scipy.sparse

        class Refusing(cupyx.scipy.sparse.csr_matrix):
            def __matmul__(self, other):
                raise cupy.cuda.memory.OutOfMemoryError(66136833536, 109795840)

        a, b = _matrices(18)
        with pytest.raises(cupy.cuda.memory.OutOfMemoryError):
            mtimes_fallback(SPIN_SYSTEM, Refusing(a), cupy.asarray(b.toarray()))
        assert reports == []

    def test_a_cupy_without_its_cusparse_binding_still_gives_a_gpu_backend(self, monkeypatch, reports):
        """A binding that does not import leaves the backend whole, names no cuSPARSE error, and the fallback then
        multiplies as `@` does."""
        install_cupy_backend(monkeypatch)
        import cupyx.cusparse

        from spintropy.kernel.backend import get_backend
        from spintropy.kernel.backend._cupy_backend import CupyBackend

        # CuPy's own sparse product module is loaded first, with the binding it holds, so that its products still run
        assert cupyx.cusparse is not None
        monkeypatch.setitem(sys.modules, 'cupy_backends.cuda.libs.cusparse', None)
        backend = CupyBackend()
        assert backend.cusparse_error is None
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', backend)
        assert get_backend() is backend
        a, b = _matrices(19)
        dense = mtimes_fallback(SPIN_SYSTEM, backend.to_gpu(a.toarray()), backend.to_gpu(b.toarray()))
        sparse = mtimes_fallback(SPIN_SYSTEM, backend.to_gpu(a), backend.to_gpu(b))
        np.testing.assert_allclose(backend.to_cpu(dense), (a @ b).toarray(), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(backend.to_cpu(sparse).toarray(), (a @ b).toarray(), rtol=1e-14, atol=1e-14)
        assert reports == []
