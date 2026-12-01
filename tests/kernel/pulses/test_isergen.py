"""Tests for src/spintropy/kernel/pulses/isergen.py.

`isergen.m` builds the effective generator of one time step from the Hamiltonians at the edges of the interval, and
at its midpoint for the fourth order quadrature: `(HL+HR)/2+(1i*dt/6)*(HL*HR-HR*HL)`, or
`(HL+4*HM+HR)/6+(1i*dt/12)*(HL*HR-HR*HL)`.

What is tested:

- identities that hold whatever the code under test computes: commuting edge Hamiltonians leave their average, a
  constant Hamiltonian is its own generator, and swapping the edges negates the commutator term and keeps the average;
- both quadratures against the expressions of the `.m`, dense and sparse, and a sparse input stays sparse;
- the two products of the commutator pass `mtimes_fallback`, with the spin system the caller gave or None, so that a
  product of two sparse device matrices that the device refuses is computed on the CPU, reported, and returned to
  the device, and the generator equals the host generator;
- the input checks;
- on CuPy itself, device sparse edges give the host generator, and a refused product is recomputed.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.pulses.isergen as isergen_module
import spintropy.kernel.utilities.mtimes_fallback as fallback_module
from _device_standin import DeviceBackend, DeviceSparse, install_cupy_backend
from spintropy import isergen

DT = 1e-3

SPIN_SYSTEM = {'sys': {'output': 'hush', 'disable': [], 'enable': ['gpu']}}

# The line mtimes_fallback writes for cuSPARSE's refusal for want of resources, and that status's code
REFUSAL_LINE = 'WARNING - cuSPARSE has insufficient resources for a sparse product, computing it on CPU.'
INSUFFICIENT_RESOURCES = 11


def _hermitian(seed, dim=5, sparse=False):
    """A random Hermitian matrix, scaled so that dt times it is small."""
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    matrix = 100.0 * (matrix + matrix.conj().T)
    return sps.csr_matrix(matrix) if sparse else matrix


class TestIdentities:
    def test_commuting_edges_give_their_average(self):
        left, right = np.diag([1.0, 2.0, 3.0]), np.diag([5.0, -1.0, 0.5])
        np.testing.assert_array_equal(isergen(left, None, right, DT), (left + right) / 2.0)

    def test_a_constant_hamiltonian_is_its_own_generator(self):
        hamiltonian = _hermitian(1)
        np.testing.assert_allclose(isergen(hamiltonian, hamiltonian, hamiltonian, DT), hamiltonian, rtol=1e-15)

    def test_swapping_the_edges_negates_the_commutator_term(self):
        left, right = _hermitian(2), _hermitian(3)
        forward, backward = isergen(left, None, right, DT), isergen(right, None, left, DT)
        commutator = left @ right - right @ left
        np.testing.assert_allclose(forward + backward, left + right, rtol=1e-14)
        np.testing.assert_allclose(forward - backward, (1j * DT / 3.0) * commutator, rtol=1e-12)


class TestTheQuadratures:
    def test_the_second_order_quadrature(self):
        left, right = _hermitian(4), _hermitian(5)
        expected = (left + right) / 2.0 + (1j * DT / 6.0) * (left @ right - right @ left)
        np.testing.assert_array_equal(isergen(left, None, right, DT), expected)

    def test_the_fourth_order_quadrature(self):
        left, middle, right = _hermitian(6), _hermitian(7), _hermitian(8)
        expected = (left + 4.0 * middle + right) / 6.0 + (1j * DT / 12.0) * (left @ right - right @ left)
        np.testing.assert_array_equal(isergen(left, middle, right, DT), expected)

    def test_a_sparse_input_stays_sparse(self):
        left, right = _hermitian(9, sparse=True), _hermitian(10, sparse=True)
        generator = isergen(left, None, right, DT)
        assert sps.issparse(generator)
        dense = isergen(left.toarray(), None, right.toarray(), DT)
        np.testing.assert_allclose(generator.toarray(), dense, rtol=0, atol=1e-15 * np.abs(dense).max())


class _ArithmeticSparse(DeviceSparse):
    """The device sparse stand-in, with the sums and the scalings that the quadratures take."""

    def __add__(self, other):
        return _ArithmeticSparse(self.matrix + other.matrix)

    def __sub__(self, other):
        return _ArithmeticSparse(self.matrix - other.matrix)

    def __truediv__(self, scalar):
        return _ArithmeticSparse(self.matrix / scalar)

    def __mul__(self, scalar):
        return _ArithmeticSparse(self.matrix * scalar)

    __rmul__ = __mul__

    def __matmul__(self, other):
        return _ArithmeticSparse(self.matrix @ other.matrix)


class _CuSparseError(RuntimeError):
    """Stands in for cuSPARSE's error class, which carries its status code."""

    def __init__(self, status):
        super().__init__(f'cuSPARSE status {status}')
        self.status = status


class _OutOfMemoryError(MemoryError):
    """Stands in for CuPy's out-of-memory error."""


class _RefusingSparse(_ArithmeticSparse):
    """A device sparse matrix whose product with another is refused for want of resources."""

    def __matmul__(self, other):
        raise _CuSparseError(INSUFFICIENT_RESOURCES)


class _FallbackBackend(DeviceBackend):
    """The device stand-in, with the classes of the two refusals the GPU backend names, and device sparse matrices
    that take the quadratures' arithmetic."""

    cusparse_error = _CuSparseError
    out_of_memory_error = _OutOfMemoryError

    def to_gpu(self, x):
        return _ArithmeticSparse(x) if sps.issparse(x) else super().to_gpu(x)


class TestTheCommutatorPassesTheFallback:
    @pytest.fixture
    def reports(self, monkeypatch):
        """Every report() line the fallback writes, with the spin system it was given."""
        lines = []
        monkeypatch.setattr(fallback_module, 'report', lambda spin_system, line: lines.append((spin_system, line)))
        return lines

    def test_both_products_reach_it_with_the_callers_spin_system(self, monkeypatch):
        calls = []

        def recorder(spin_system, a, b):
            calls.append(spin_system)
            return a @ b

        monkeypatch.setattr(isergen_module, 'mtimes_fallback', recorder, raising=False)
        left, right = _hermitian(11), _hermitian(12)
        isergen(left, None, right, DT, spin_system=SPIN_SYSTEM)
        isergen(left, left, right, DT)
        assert calls == [SPIN_SYSTEM, SPIN_SYSTEM, None, None]

    @pytest.mark.parametrize('middle', [False, True], ids=['second order', 'fourth order'])
    def test_a_refused_device_product_is_computed_on_the_cpu(self, monkeypatch, reports, middle):
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', _FallbackBackend())
        left, centre, right = (_hermitian(seed, sparse=True) for seed in (13, 14, 15))
        host = isergen(left, centre if middle else None, right, DT)
        device = isergen(
            _RefusingSparse(left),
            _ArithmeticSparse(centre) if middle else None,
            _ArithmeticSparse(right),
            DT,
            spin_system=SPIN_SYSTEM,
        )
        assert isinstance(device, _ArithmeticSparse)
        np.testing.assert_array_equal(device.matrix.toarray(), host.toarray())
        assert reports == [(SPIN_SYSTEM, REFUSAL_LINE)]


class TestInputChecks:
    def test_the_spin_system_must_be_a_dict_or_none(self):
        left = _hermitian(16)
        with pytest.raises(ValueError, match='spin_system, if given, must be a Spinach data object.'):
            isergen(left, None, left, DT, spin_system='hush')

    def test_the_spin_system_is_keyword_only(self):
        left = _hermitian(17)
        call_positionally: Callable[..., object] = isergen
        with pytest.raises(TypeError):
            call_positionally(left, None, left, DT, SPIN_SYSTEM)

    def test_the_edges_must_be_square(self):
        with pytest.raises(ValueError, match='HL must be a square matrix.'):
            isergen(np.ones((2, 3)), None, np.eye(2), DT)
        with pytest.raises(ValueError, match='HR must be a square matrix.'):
            isergen(np.eye(2), None, np.ones((2, 3)), DT)

    def test_the_step_must_be_a_real_scalar(self):
        with pytest.raises(ValueError, match='dt must be a real scalar.'):
            isergen(np.eye(2), None, np.eye(2), 1j)


class TestOnCuPy:
    """CuPy's own sparse matrices and cuSPARSE's own error class. Skipped where CuPy or a device is absent."""

    @pytest.mark.parametrize('middle', [False, True], ids=['second order', 'fourth order'])
    def test_device_sparse_edges_give_the_host_generator(self, monkeypatch, middle):
        install_cupy_backend(monkeypatch)
        import cupyx.scipy.sparse

        left, centre, right = (_hermitian(seed, sparse=True) for seed in (18, 19, 20))
        host = isergen(left, centre if middle else None, right, DT)
        device = isergen(
            cupyx.scipy.sparse.csr_matrix(left),
            cupyx.scipy.sparse.csr_matrix(centre) if middle else None,
            cupyx.scipy.sparse.csr_matrix(right),
            DT,
            spin_system=SPIN_SYSTEM,
        )
        assert cupyx.scipy.sparse.issparse(device)
        np.testing.assert_allclose(device.get().toarray(), host.toarray(), rtol=0, atol=1e-13 * abs(host).max())

    def test_a_cupy_refusal_is_computed_on_the_cpu(self, monkeypatch):
        install_cupy_backend(monkeypatch)
        import cupyx.scipy.sparse
        from cupy_backends.cuda.libs import cusparse

        lines = []
        monkeypatch.setattr(fallback_module, 'report', lambda spin_system, line: lines.append(line))

        class Refusing(cupyx.scipy.sparse.csr_matrix):
            def __matmul__(self, other):
                raise cusparse.CuSparseError(INSUFFICIENT_RESOURCES)

        left, right = _hermitian(21, sparse=True), _hermitian(22, sparse=True)
        host = isergen(left, None, right, DT)
        device = isergen(Refusing(left), None, cupyx.scipy.sparse.csr_matrix(right), DT, spin_system=SPIN_SYSTEM)
        np.testing.assert_allclose(device.get().toarray(), host.toarray(), rtol=0, atol=1e-13 * abs(host).max())
        assert lines == [REFUSAL_LINE]
