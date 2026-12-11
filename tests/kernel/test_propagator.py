"""Tests for the propagator cache of kernel/propagator.py.

The record's name is a hash of the generator, the time step and the numerical
policy: `tols.prop_chop`, `tols.small_matrix`, `tols.dense_matrix`, the
`clean-up` disable flag and the `gpu` enable flag. A propagator built under one
policy must therefore never be served to a call under another.

`propagator()`'s store is a directory, which outlives the process that wrote to it, so
a record made under the wrong key would be served to later runs as well as to
later calls.

A record is written only when the propagator took longer than 0.01 s, so these
tests give the module a clock with a known step in place of the real one. The
generator is 20 x 20 with a norm under one, and `small_matrix` is 2 unless a test
changes it, so the call passes the small-matrix bypass and neither squares nor
reaches any GPU arithmetic under the `gpu` flag.

A generator with a NaN or an infinite element is refused rather than left in a
Taylor series that never ends. Those tests stop the series if it is reached, so
that the failure they guard against is a failure and not a hung run.

A cache record serves a plain array, as the call that wrote it returned, and a
one-element time step is the scalar it holds, as MATLAB's isscalar has it.

With term chopping off, the Taylor series ends on a term whose stored elements
are all zero. Those tests count the products of the series and fail one that
passes a limit no convergent series reaches, so that a series that never ends is
a failure and not a hung run. The series of the 'gpu' flag, which runs above
dimension 500 with its terms on the device, is driven on a stand-in device
whose sparse product keeps the zeros it computes, and on CuPy where a device is
present.

Coverage: PARTIAL -- this pins the cache's key and its write gate, the record's
type, the time step's form, the refusal and the end of an unrounded series on
the host and on the device. It is not full coverage of
src/spintropy/kernel/propagator.py.
"""

from __future__ import annotations

import concurrent.futures
import copy
import glob
import importlib
import multiprocessing
import os
import pickle
from collections.abc import Callable

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from _device_standin import DeviceBackend, DeviceSparse, install_cupy_backend
from spintropy import create, propagator

TIME_STEP = 0.13

# Stands in for a propagator, so that a test can see which record was served
SENTINEL = np.full((20, 20), 7.0)


class _Clock:
    """Stands in for the time module: each reading is one step after the last."""

    def __init__(self, tick: float) -> None:
        self.now = 0.0
        self.tick = tick

    def time(self) -> float:
        self.now += self.tick
        return self.now


def _set_prop_chop(spin_system: dict) -> None:
    spin_system['tols']['prop_chop'] = 1e-3


def _set_small_matrix(spin_system: dict) -> None:
    spin_system['tols']['small_matrix'] = 3


def _set_dense_matrix(spin_system: dict) -> None:
    spin_system['tols']['dense_matrix'] = 0.25


def _disable_clean_up(spin_system: dict) -> None:
    spin_system['sys']['disable'] = ['hygiene', 'clean-up']


def _enable_gpu(spin_system: dict) -> None:
    spin_system['sys']['enable'] = ['prop_cache', 'gpu']


POLICY_CHANGES = [_set_prop_chop, _set_small_matrix, _set_dense_matrix, _disable_clean_up, _enable_gpu]


@pytest.fixture
def spin_system(tmp_path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """A spin system with the cache on, its store in a directory of the test's own."""
    monkeypatch.setattr(importlib.import_module('spintropy.kernel.propagator'), 'time', _Clock(1.0))
    sys = {
        'magnet': 1,
        'isotopes': ['1H'],
        'output': 'hush',
        'enable': ['prop_cache'],
        'disable': ['hygiene'],
        'parallel': ['processes', 1],
        'parprops': [],
        'scratch': str(tmp_path),
    }
    answer = create(sys, {'zeeman': {'scalar': [0]}})
    answer['tols']['small_matrix'] = 2
    answer['tols']['prop_chop'] = 1e-10
    answer['tols']['dense_matrix'] = 0.5
    return answer


@pytest.fixture
def generator() -> sps.csc_matrix:
    """A nonnormal generator whose first propagator terms are all distinct."""
    return sps.spdiags(np.arange(1, 21) / 20, 1, 20, 20, format='csc')


def _records(spin_system: dict) -> list[str]:
    return glob.glob(os.path.join(spin_system['sys']['scratch'], 'spinach_prop_*.pkl'))


def _overwrite_records(spin_system: dict) -> None:
    for record in _records(spin_system):
        with open(record, 'wb') as fh:
            pickle.dump(SENTINEL, fh)


@pytest.mark.parametrize('change_policy', POLICY_CHANGES)
def test_each_policy_field_takes_a_record_of_its_own(spin_system: dict, generator, change_policy: Callable) -> None:
    propagator(spin_system, generator, TIME_STEP)
    assert len(_records(spin_system)) == 1

    changed = copy.deepcopy(spin_system)
    change_policy(changed)
    propagator(changed, generator, TIME_STEP)
    assert len(_records(spin_system)) == 2


@pytest.mark.parametrize('change_policy', POLICY_CHANGES)
def test_a_record_is_never_served_to_another_policy(spin_system: dict, generator, change_policy: Callable) -> None:
    propagator(spin_system, generator, TIME_STEP)
    _overwrite_records(spin_system)

    changed = copy.deepcopy(spin_system)
    change_policy(changed)
    served = propagator(changed, generator, TIME_STEP)
    assert not np.array_equal(sps.csc_matrix(served).toarray(), SENTINEL)


def test_the_same_policy_is_served_its_own_record(spin_system: dict, generator) -> None:
    propagator(spin_system, generator, TIME_STEP)
    assert len(_records(spin_system)) == 1
    _overwrite_records(spin_system)

    # Equal policy spelled by a separate object, and an equal generator and step
    twin = copy.deepcopy(spin_system)
    assert np.array_equal(propagator(twin, generator.copy(), TIME_STEP), SENTINEL)
    assert len(_records(spin_system)) == 1


def test_a_worker_process_is_served_the_clients_record(spin_system: dict, generator) -> None:
    propagator(spin_system, generator, TIME_STEP)
    assert len(_records(spin_system)) == 1
    _overwrite_records(spin_system)

    with concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as pool:
        served = pool.submit(propagator, spin_system, generator, TIME_STEP).result()
    assert np.array_equal(served, SENTINEL)


def test_a_miss_below_the_gate_writes_no_record(spin_system: dict, generator, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.import_module('spintropy.kernel.propagator'), 'time', _Clock(0.001))
    propagator(spin_system, generator, TIME_STEP)
    assert _records(spin_system) == []


def test_the_small_matrix_bypass_writes_no_record(spin_system: dict, generator) -> None:
    spin_system['tols']['small_matrix'] = 21
    propagator(spin_system, generator, TIME_STEP)
    assert _records(spin_system) == []


@pytest.mark.parametrize('chopped_first', [True, False], ids=['chopped first', 'exact first'])
def test_each_clean_up_policy_is_served_its_own_numbers(spin_system: dict, generator, chopped_first: bool) -> None:
    """Holds whatever the key is: scipy's expm gives the exact propagator, and the chop gives the other.

    With prop_chop at 1e-3, the (0, 2) element of the exact propagator is -(0.13 * 0.10) * (0.13 * 0.15) / 2,
    which is 1.2675e-4: an element clean-up removes and only its absence tells the two policies apart.
    """
    spin_system['tols']['prop_chop'] = 1e-3
    exact = sla.expm(-1j * TIME_STEP * generator.toarray())
    assert exact[0, 2] == pytest.approx(-1.2675e-4, abs=1e-12)

    chopped_system = copy.deepcopy(spin_system)
    exact_system = copy.deepcopy(spin_system)
    exact_system['sys']['disable'] = ['hygiene', 'clean-up']
    order = [chopped_system, exact_system] if chopped_first else [exact_system, chopped_system]

    # The first pass warms both records, and the second is served from them
    for _ in range(2):
        for system in order:
            served = sps.csc_matrix(propagator(system, generator, TIME_STEP)).toarray()
            if system is exact_system:
                np.testing.assert_allclose(served, exact, rtol=0, atol=1e-13)
            else:
                assert served[0, 2] == 0
    assert len(_records(spin_system)) == 2


NAN_MESSAGE = r'^-i\*L\*dt contains NaN elements, check your L and your dt\.$'
NORM_MESSAGE = r'^norm of -i\*L\*dt exceeds 1e9, check your L and your dt\.$'

# A dimension below the default small_matrix of 200 reaches the Taylor series only with small_matrix lowered
SIZES = [(4, 2), (256, 200)]


@pytest.fixture
def plain_system(tmp_path) -> dict:
    """A spin system with no cache and the module's own clock."""
    sys = {
        'magnet': 1,
        'isotopes': ['1H'],
        'output': 'hush',
        'enable': [],
        'disable': ['hygiene'],
        'parallel': ['processes', 1],
        'parprops': [],
        'scratch': str(tmp_path),
    }
    answer = create(sys, {'zeeman': {'scalar': [0]}})
    answer['tols']['prop_chop'] = 1e-10
    answer['tols']['dense_matrix'] = 0.5
    return answer


@pytest.fixture
def series_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reaching the Taylor series is a failure here: on these generators it would hold the test for ever."""

    def refused(_term: object) -> int:
        raise AssertionError('reached the Taylor series, which never ends on a non-finite generator')

    monkeypatch.setattr(importlib.import_module('spintropy.kernel.propagator'), '_get_nnz', refused)


def _generator_of(storage: str, dimension: int, value: float | complex | None = None) -> np.ndarray | sps.csc_array:
    """A real symmetric generator with no zero on its diagonal, with one off-diagonal element replaced if asked."""
    generator = np.diag(np.linspace(0.1, 1.0, dimension))
    if storage == 'dense':
        generator = generator + 0.01
    if value is not None:
        generator = generator.astype(np.result_type(generator, value))
        generator[0, dimension - 1] = value
    return generator if storage == 'dense' else sps.csc_array(generator)


@pytest.mark.usefixtures('series_refused')
class TestANonFiniteGeneratorIsRefused:
    """On a NaN or infinite element the series below the norm never ends: nnz counts a NaN, and it never dies out."""

    @pytest.mark.parametrize('storage', ['dense', 'sparse'])
    @pytest.mark.parametrize('dimension, small_matrix', SIZES)
    @pytest.mark.parametrize('value', [np.nan, complex(0.0, np.nan)], ids=['nan', 'imaginary nan'])
    def test_a_nan_element_is_refused(self, plain_system, storage, dimension, small_matrix, value):
        """The .m hangs here, so the words are propagator()'s own, in the manner of the .m's refusal above it."""
        plain_system['tols']['small_matrix'] = small_matrix
        with pytest.raises(ValueError, match=NAN_MESSAGE):
            propagator(plain_system, _generator_of(storage, dimension, value), TIME_STEP)

    @pytest.mark.parametrize('storage', ['dense', 'sparse'])
    @pytest.mark.parametrize('dimension, small_matrix', SIZES)
    @pytest.mark.parametrize('value', [np.inf, -np.inf, complex(0.0, np.inf)], ids=['inf', '-inf', 'imaginary inf'])
    def test_an_infinite_element_meets_the_norm_refusal_of_the_m_file(
        self, plain_system, storage, dimension, small_matrix, value
    ):
        """The .m reads an infinite norm here and refuses it. The product and clean_up here lose that norm to NaN."""
        plain_system['tols']['small_matrix'] = small_matrix
        with pytest.raises(ValueError, match=NORM_MESSAGE):
            propagator(plain_system, _generator_of(storage, dimension, value), TIME_STEP)

    def test_a_product_that_overflows_meets_it_too(self, plain_system):
        """A finite generator and a finite step, whose product is infinite."""
        plain_system['tols']['small_matrix'] = 2
        with pytest.raises(ValueError, match=NORM_MESSAGE):
            propagator(plain_system, 1e308 * _generator_of('dense', 4), 1e308)

    def test_a_nan_that_would_die_out_of_a_sparse_series_is_refused_too(self, plain_system):
        """A zero first on the diagonal and a sparse product: the finite terms that carry this NaN are chopped, and
        the .m returns a propagator with one NaN element. The check reads the generator, so propagator() refuses it
        too."""
        plain_system['tols']['small_matrix'] = 200
        generator = np.diag(np.linspace(0.0, 1.0, 256))
        generator[0, 3] = np.nan
        with pytest.raises(ValueError, match=NAN_MESSAGE):
            propagator(plain_system, sps.csc_array(generator), TIME_STEP)

    @pytest.mark.parametrize('value, message', [(np.nan, NAN_MESSAGE), (np.inf, NORM_MESSAGE)], ids=['nan', 'inf'])
    def test_with_clean_up_disabled_the_answer_is_the_same(self, plain_system, value, message):
        """Without clean_up the infinity keeps its norm, and the .m's own branch answers."""
        plain_system['tols']['small_matrix'] = 2
        plain_system['sys']['disable'] = ['hygiene', 'clean-up']
        with pytest.raises(ValueError, match=message):
            propagator(plain_system, _generator_of('dense', 4, value), TIME_STEP)


class TestAFiniteGeneratorIsUntouched:
    """The check reads a number the call has already computed: finite input takes the path it always took."""

    @pytest.mark.parametrize('storage', ['dense', 'sparse'])
    @pytest.mark.parametrize('dimension, small_matrix', SIZES)
    def test_the_answer_is_the_matrix_exponential(self, plain_system, storage, dimension, small_matrix):
        """An identity that holds whatever propagator() does, to the chop's order."""
        plain_system['tols']['small_matrix'] = small_matrix
        generator = _generator_of(storage, dimension)
        answer = propagator(plain_system, generator, TIME_STEP)
        dense_generator = generator.toarray() if sps.issparse(generator) else generator
        dense_answer = answer.toarray() if sps.issparse(answer) else answer
        exact = sla.expm(-1j * TIME_STEP * dense_generator)
        np.testing.assert_allclose(dense_answer, exact, rtol=0, atol=1e-8)

    def test_a_finite_norm_above_the_limit_is_still_refused_by_the_norm(self, plain_system):
        plain_system['tols']['small_matrix'] = 2
        with pytest.raises(ValueError, match=NORM_MESSAGE):
            propagator(plain_system, 1e12 * _generator_of('dense', 4), 1.0)

    def test_the_small_matrix_bypass_never_reaches_the_check(self, plain_system, monkeypatch):
        """Below small_matrix the .m returns expm's answer at once, whatever is in the generator, and so does this."""
        answer = np.full((4, 4), 7.0)
        monkeypatch.setattr(
            importlib.import_module('spintropy.kernel.propagator').sla, 'expm', lambda _generator: answer
        )
        plain_system['tols']['small_matrix'] = 200
        assert propagator(plain_system, _generator_of('dense', 4, np.nan), TIME_STEP) is answer


# After scaling, the norm of -i*L*dt is at most one, so term n of the series is at most 1/n! in norm, which is
# below the smallest double from n = 178 on. A series still running after this many products is not going to end
PRODUCT_LIMIT = 400


@pytest.fixture
def products(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Counts the products of the Taylor series, and fails a series that passes PRODUCT_LIMIT of them.

    Without the limit the failure these tests guard against is a test that never returns.
    """
    module = importlib.import_module('spintropy.kernel.propagator')
    real_product = module.mtimes_fallback
    count = [0]

    def counted_product(*arguments: object) -> object:
        count[0] += 1
        if count[0] > PRODUCT_LIMIT:
            raise AssertionError(f'the Taylor series is still running after {PRODUCT_LIMIT} products')
        return real_product(*arguments)

    monkeypatch.setattr(module, 'mtimes_fallback', counted_product)
    return count


def _zero_prop_chop(spin_system: dict) -> None:
    spin_system['tols']['prop_chop'] = 0


def _block_sparse(generator: sps.csc_matrix) -> sps.bsr_matrix:
    """The generator in 2 x 2 blocks: a storage whose products keep a block that has become all zero."""
    return sps.bsr_matrix(generator, blocksize=(2, 2))


def _damped_generator(dimension: int = 40) -> sps.csc_matrix:
    """A nonnormal tridiagonal generator with a uniform damping term, its norm times the step under one."""
    bands = np.vstack([-0.31 * np.ones(dimension), np.arange(1, dimension + 1) / dimension, 0.73 * np.ones(dimension)])
    eye = sps.eye(dimension, format='csc')
    return sps.spdiags(bands, [-1, 0, 1], dimension, dimension, format='csc') - 0.2j * eye


@pytest.mark.parametrize('switch_chopping_off', [_disable_clean_up, _zero_prop_chop], ids=['clean-up off', 'chop 0'])
class TestAnUnroundedSeriesEndsOnNumericalZeros:
    """With chopping off nothing removes a term's stored zeros, so the count of stored elements never reaches zero.

    propagator.m ends its series on `nnz(next_term)>0`, and since upstream's 5d6fd5ed (#592) also, when no term is
    chopped, on `any(nonzeros(next_term))`. In MATLAB the terms of a sparse generator came to hold explicitly
    stored zeros, and its series did not end. scipy's CSC and CSR products drop an exact zero and its block-sparse
    product keeps a block of them, so here the series did not end for a block-sparse generator. Every answer is
    checked against scipy.linalg.expm, which shares nothing with the series.
    """

    @pytest.mark.parametrize('step', [TIME_STEP, -TIME_STEP, 1j * TIME_STEP, 0], ids=['dt', '-dt', 'i*dt', 'zero'])
    def test_a_block_sparse_generator_ends_and_gives_the_exponential(
        self, plain_system, products, switch_chopping_off, step
    ):
        plain_system['tols']['small_matrix'] = 2
        switch_chopping_off(plain_system)
        generator = _damped_generator()
        answer = propagator(plain_system, _block_sparse(generator), step)
        exact = sla.expm(-1j * step * generator.toarray())
        np.testing.assert_allclose(sps.csc_matrix(answer).toarray(), exact, rtol=0, atol=1e-12)
        assert 1 <= products[0] <= 178

    def test_a_step_that_needs_squaring_ends_too(self, plain_system, products, switch_chopping_off):
        """A norm of about seven: the series runs on the generator scaled by eight, and three squarings follow."""
        plain_system['tols']['small_matrix'] = 2
        switch_chopping_off(plain_system)
        generator = _damped_generator()
        answer = propagator(plain_system, _block_sparse(generator), 3.1)
        exact = sla.expm(-1j * 3.1 * generator.toarray())
        np.testing.assert_allclose(sps.csc_matrix(answer).toarray(), exact, rtol=0, atol=1e-11)

    def test_a_nilpotent_generator_ends_at_its_first_zero_power(
        self, plain_system, generator, products, switch_chopping_off
    ):
        """The 20 x 20 superdiagonal generator has a zero twentieth power and a nonzero nineteenth, so the series
        makes twenty products exactly: the last is the first term with no element that is not zero."""
        plain_system['tols']['small_matrix'] = 2
        switch_chopping_off(plain_system)
        dense = generator.toarray()
        assert np.linalg.matrix_power(dense, 19).any() and not np.linalg.matrix_power(dense, 20).any()
        answer = propagator(plain_system, _block_sparse(generator), TIME_STEP)
        exact = sla.expm(-1j * TIME_STEP * dense)
        np.testing.assert_allclose(sps.csc_matrix(answer).toarray(), exact, rtol=0, atol=1e-14)
        assert products[0] == 20


# A dimension above 500, where the series of the 'gpu' flag keeps its terms on the device
DEVICE_DIMENSION = 512


def _element_numbers(matrix: sps.csr_matrix) -> np.ndarray:
    """The row-major number of each stored element of a CSR matrix with sorted indices, in ascending order."""
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    return rows * matrix.shape[1] + matrix.indices


class _ZeroKeepingSparse(DeviceSparse):
    """A stand-in device sparse matrix whose product stores every element that the patterns of its two factors
    reach, a computed zero included, and whose count_nonzero() counts the stored elements that are not zero.

    That is what cuSPARSE's product and CuPy's count_nonzero() do, and what scipy's CSR product does not. Measured
    with CuPy 13.6.0 on an A40: a product with one cancelled element stored four elements where scipy's stores
    three, a product whose two elements underflow stored two where scipy's stores none, and count_nonzero() left
    each of those zeros out."""

    # What each count_nonzero() call saw: the stored elements, and those of them that are not zero
    counted: list[tuple[int, int]] = []

    def count_nonzero(self) -> int:
        nonzero = int(np.count_nonzero(self.matrix.data))
        self.counted.append((self.matrix.nnz, nonzero))
        return nonzero

    def __matmul__(self, other):
        if not isinstance(other, DeviceSparse):
            return super().__matmul__(other)

        # The pattern: a product of the two patterns in ones, none of whose sums can vanish
        left, right = self.matrix, other.matrix
        reached = sps.csr_matrix((np.ones(left.nnz), left.indices, left.indptr), shape=left.shape) @ sps.csr_matrix(
            (np.ones(right.nnz), right.indices, right.indptr), shape=right.shape
        )
        reached.sort_indices()

        # The values: scipy's product, which drops a zero, written into the pattern, which holds each of its elements
        product = left @ right
        product.sort_indices()
        values = np.zeros(reached.nnz, dtype=product.dtype)
        values[np.searchsorted(_element_numbers(reached), _element_numbers(product))] = product.data
        return _ZeroKeepingSparse(sps.csr_matrix((values, reached.indices, reached.indptr), shape=reached.shape))

    def __mul__(self, other):
        return _ZeroKeepingSparse(super().__mul__(other).matrix)

    __rmul__ = __mul__


class _ZeroKeepingBackend(DeviceBackend):
    """The stand-in backend with the sparse matrices above as its device sparse matrices. A device sparse matrix's
    count is its stored elements, as the GPU backend reads it."""

    def to_gpu(self, x):
        return _ZeroKeepingSparse(x) if sps.issparse(x) else super().to_gpu(x)

    def get_nnz(self, x):
        return x.nnz if isinstance(x, DeviceSparse) else super().get_nnz(x)


@pytest.fixture
def device_system(plain_system) -> dict:
    """A spin system with the 'gpu' flag, whose Taylor series keeps its terms on the device above dimension 500."""
    plain_system['sys']['enable'] = ['gpu']
    return plain_system


@pytest.mark.parametrize('switch_chopping_off', [_disable_clean_up, _zero_prop_chop], ids=['clean-up off', 'chop 0'])
class TestAnUnroundedSeriesEndsOnTheDeviceToo:
    """propagator.m has one series for the device and one for the host, and upstream's 5d6fd5ed (#592) changes the
    condition of both. A device sparse product that keeps the zeros it computes leaves every late term with stored
    elements, all of them zero, so the count of stored elements alone never ends the series."""

    def test_a_sparse_generator_on_the_stand_in_ends_and_gives_the_exponential(
        self, device_system, products, monkeypatch, switch_chopping_off
    ):
        switch_chopping_off(device_system)
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', _ZeroKeepingBackend())
        monkeypatch.setattr(_ZeroKeepingSparse, 'counted', [])
        generator = _damped_generator(DEVICE_DIMENSION)
        answer = propagator(device_system, generator, TIME_STEP)
        exact = sla.expm(-1j * TIME_STEP * generator.toarray())
        np.testing.assert_allclose(sps.csc_matrix(answer).toarray(), exact, rtol=0, atol=1e-12)
        assert 1 <= products[0] <= 178

        # One count for each term the series went on from, and one for the term it ended on, which is the only
        # one with no element that is not zero and which still stores elements
        counted = _ZeroKeepingSparse.counted
        assert len(counted) == products[0] + 1
        assert all(nonzero > 0 for _, nonzero in counted[:-1])
        assert counted[-1][0] > 0 and counted[-1][1] == 0

    def test_on_cupy_a_sparse_generator_ends_and_gives_the_exponential(
        self, device_system, products, monkeypatch, switch_chopping_off
    ):
        """CuPy's own sparse matrices and cuSPARSE's own product. Skipped where CuPy or a device is absent."""
        install_cupy_backend(monkeypatch)
        import cupyx.scipy.sparse

        # Record what the test of a term's elements is asked about, and what it answers
        module = importlib.import_module('spintropy.kernel.propagator')
        real_test = module._any_nonzero
        asked = []

        def recorded_test(term: object) -> bool:
            answer = real_test(term)
            asked.append((cupyx.scipy.sparse.issparse(term), answer))
            return answer

        monkeypatch.setattr(module, '_any_nonzero', recorded_test)
        switch_chopping_off(device_system)
        generator = _damped_generator(DEVICE_DIMENSION)
        answer = propagator(device_system, generator, TIME_STEP)
        exact = sla.expm(-1j * TIME_STEP * generator.toarray())
        np.testing.assert_allclose(sps.csc_matrix(answer).toarray(), exact, rtol=0, atol=1e-12)
        assert 1 <= products[0] <= 178

        # Every term the series asked about was a sparse matrix on the device, and the one it ended on is the
        # only one with no element that is not zero
        assert len(asked) == products[0] + 1
        assert all(on_device for on_device, _ in asked)
        assert [verdict for _, verdict in asked].count(False) == 1 and asked[-1][1] is False


def _dense_generator_with_a_sparse_late_term() -> np.ndarray:
    """A dense generator whose late Taylor terms are chopped to a few elements: dense P plus sparse term."""
    return np.diag(np.linspace(1, 9, 20)) + 0.1


class TestACachedPropagatorIsAPlainArray:
    """The .m's store hands back the full matrix it computed, and both of its calls agree (R2025b)."""

    def test_a_second_call_returns_what_the_first_returned(self, spin_system: dict) -> None:
        generator = _dense_generator_with_a_sparse_late_term()

        first = propagator(spin_system, generator, TIME_STEP)
        second = propagator(spin_system, generator, TIME_STEP)

        assert type(first) is np.ndarray
        assert type(second) is np.ndarray
        np.testing.assert_array_equal(first, second)

    def test_a_cached_propagator_applied_to_a_vector_gives_a_vector(self, spin_system: dict) -> None:
        generator = _dense_generator_with_a_sparse_late_term()

        propagator(spin_system, generator, TIME_STEP)
        second = propagator(spin_system, generator, TIME_STEP)

        assert (second @ np.ones(20)).shape == (20,)

    def test_the_record_holds_a_plain_array(self, spin_system: dict) -> None:
        propagator(spin_system, _dense_generator_with_a_sparse_late_term(), TIME_STEP)

        with open(_records(spin_system)[0], 'rb') as fh:
            assert type(pickle.load(fh)) is np.ndarray

    def test_a_record_left_by_an_older_run_is_served_as_a_plain_array(self, spin_system: dict) -> None:
        """A record outlives the run that wrote it, so a store can still hold an np.matrix."""
        generator = _dense_generator_with_a_sparse_late_term()
        propagator(spin_system, generator, TIME_STEP)
        for record in _records(spin_system):
            with open(record, 'wb') as fh:
                pickle.dump(np.asmatrix(SENTINEL), fh)

        answer = propagator(spin_system, generator, TIME_STEP)

        assert type(answer) is np.ndarray
        np.testing.assert_array_equal(answer, SENTINEL)

    def test_a_sparse_record_stays_sparse(self, spin_system: dict, generator) -> None:
        """An input that has always worked."""
        first = propagator(spin_system, generator, TIME_STEP)
        second = propagator(spin_system, generator, TIME_STEP)

        assert sps.issparse(first)
        assert sps.issparse(second)
        np.testing.assert_array_equal(first.toarray(), second.toarray())


class TestACachedPropagatorAgainstItsSpectralForm:
    """The exponential of a Hermitian generator, from its own eigenvectors: nothing of propagator()'s series is used."""

    @staticmethod
    def _exact(generator: np.ndarray, timestep: float) -> np.ndarray:
        eigenvalues, eigenvectors = np.linalg.eigh(generator)
        return (eigenvectors * np.exp(-1j * timestep * eigenvalues)) @ eigenvectors.conj().T

    def test_a_second_call_applied_to_a_vector_gives_the_exact_vector(self, spin_system: dict) -> None:
        """A dense generator of dimension 256, cache on: the first call writes the record, the second reads it."""
        generator = np.diag(np.linspace(1, 9, 256)) + 0.1 / 256
        vector = np.ones(256, dtype=complex)

        propagator(spin_system, generator, TIME_STEP)
        second = propagator(spin_system, generator, TIME_STEP)

        assert type(second) is np.ndarray
        answer = second @ vector
        assert answer.shape == (256,)
        np.testing.assert_allclose(answer, self._exact(generator, TIME_STEP) @ vector, rtol=0, atol=1e-7)

    def test_the_record_itself_holds_the_exact_plain_array(self, spin_system: dict) -> None:
        generator = np.diag(np.linspace(1, 9, 20)) + 0.1

        propagator(spin_system, generator, TIME_STEP)

        records = _records(spin_system)
        assert len(records) == 1
        with open(records[0], 'rb') as fh:
            stored = pickle.load(fh)
        assert type(stored) is np.ndarray
        np.testing.assert_allclose(stored, self._exact(generator, TIME_STEP), rtol=0, atol=1e-7)


class TestASizeOneTimestepAgainstTheClosedForm:
    """For a traceless 2 x 2 generator L, exp(-i t L) = cos(w t) I - i sin(w t) L / w, with w^2 = -det(L)."""

    GENERATOR = np.array([[1.0, 0.2], [0.2, -1.0]])

    @classmethod
    def _closed_form(cls, timestep: float) -> np.ndarray:
        frequency = np.sqrt(-np.linalg.det(cls.GENERATOR))
        return np.cos(frequency * timestep) * np.eye(2) - 1j * np.sin(frequency * timestep) * cls.GENERATOR / frequency

    @pytest.mark.parametrize(
        'timestep',
        [np.array(-0.25), np.array([-0.25]), np.array([[-0.25]])],
        ids=['0-d', '(1,)', '(1,1)'],
    )
    def test_the_bypass_and_the_series_give_it(
        self, plain_system: dict, spin_system: dict, timestep: np.ndarray
    ) -> None:
        np.testing.assert_allclose(
            propagator(plain_system, self.GENERATOR, timestep), self._closed_form(-0.25), atol=1e-13
        )

        # A larger direct sum takes the Taylor path, and its first block is the same exponential
        generator = np.kron(np.eye(2), self.GENERATOR)
        by_series = propagator(spin_system, generator, timestep)
        by_series = by_series.toarray() if sps.issparse(by_series) else by_series
        np.testing.assert_allclose(by_series[:2, :2], self._closed_form(-0.25), rtol=0, atol=1e-8)


class TestASizeOneTimestep:
    """MATLAB's isscalar is numel==1, so a one-element array is a scalar to propagator.m."""

    # What propagator.m returned for this generator at a time step of 1e-3, written [1e-3], R2025b
    GENERATOR = np.array([[1.0, 0.2], [0.2, -1.0]])
    # fmt: off
    MATLAB_P = np.array([[0.999999480000045 - 0.000999999826667j, 0.0 - 0.000199999965333j],
                         [0.0 - 0.000199999965333j, 0.999999480000045 + 0.000999999826667j]])
    # fmt: on

    @pytest.mark.parametrize(
        'timestep',
        [np.array(1e-3), np.array([1e-3]), np.array([[1e-3]]), np.asmatrix([[1e-3]])],
        ids=['0-d', '(1,)', '(1,1)', 'matrix'],
    )
    def test_it_gives_the_matrix_of_the_dot_m(self, plain_system: dict, timestep: np.ndarray) -> None:
        answer = propagator(plain_system, self.GENERATOR, timestep)

        assert answer.shape == (2, 2)
        np.testing.assert_allclose(answer, self.MATLAB_P, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(answer, propagator(plain_system, self.GENERATOR, 1e-3))

    def test_an_imaginary_step_is_the_scalar_it_holds(self, plain_system: dict) -> None:
        answer = propagator(plain_system, self.GENERATOR, np.array([1e-3j]))

        np.testing.assert_array_equal(answer, propagator(plain_system, self.GENERATOR, 1e-3j))

    def test_an_integer_step_is_the_scalar_it_holds(self, plain_system: dict) -> None:
        answer = propagator(plain_system, self.GENERATOR, np.array([1]))

        np.testing.assert_array_equal(answer, propagator(plain_system, self.GENERATOR, 1))

    def test_the_taylor_series_takes_it_and_it_shares_the_scalars_record(self, spin_system: dict, generator) -> None:
        by_array = propagator(spin_system, generator, np.array([TIME_STEP]))
        by_scalar = propagator(spin_system, generator, TIME_STEP)

        assert len(_records(spin_system)) == 1
        np.testing.assert_array_equal(by_array.toarray(), by_scalar.toarray())

    @pytest.mark.parametrize(
        'timestep',
        [
            np.array([1e-3, 2e-3]),
            np.array([]),
            np.array([True]),
            np.array(['a']),
            np.array([None]),
            np.array([np.inf]),
            np.array([np.nan]),
            [1e-3],
            None,
        ],
        ids=['two', 'empty', 'logical', 'text', 'object', 'infinite', 'nan', 'list', 'none'],
    )
    def test_what_the_dot_m_refuses_is_refused(self, plain_system: dict, timestep: object) -> None:
        with pytest.raises(ValueError, match='timestep must be a finite scalar'):
            propagator(plain_system, self.GENERATOR, timestep)

    @pytest.mark.parametrize('timestep', [np.inf, np.nan], ids=['infinite', 'nan'])
    def test_a_scalar_that_is_not_finite_is_still_refused(self, plain_system: dict, timestep: float) -> None:
        with pytest.raises(ValueError, match='timestep must be a finite scalar'):
            propagator(plain_system, self.GENERATOR, timestep)


def test_the_tolerance_warning_names_eps_double_as_the_m_file_does(
    spin_system: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A norm above 1024 prints the warning of propagator.m, with its literal eps('double')."""
    messages: list[str] = []
    module = importlib.import_module('spintropy.kernel.propagator')
    monkeypatch.setattr(module, 'report', lambda _spin_system, message: messages.append(message))
    spin_system['sys']['enable'] = []
    propagator(spin_system, sps.diags([2000.0] * 4, format='csc'), 1.0)
    assert "WARNING - exponentiation tolerance tightened up to eps('double')." in messages
    assert not any('machine epsilon' in message for message in messages)
