"""Finiteness-validation parity for kernel/step.py.

`step.m` validates `L` and `rho` with `allfinite`, which accepts a
`gpuArray` directly, so MATLAB checks on every path it supports:

    if isnumeric(L)
        if ~allfinite(L), error('evolution generator is not finite.'); end
    end
    if iscell(L)
        for n=1:numel(L)
            if ~allfinite(L{n}), error('evolution generator is not finite.'); end
        end
    end

NumPy has no single spelling covering dense, SciPy sparse and CuPy. A test
written against `isinstance(..., np.ndarray)` and `sps.issparse(...)` would
skip a GPU array, which is neither, so the four checks go through one
`_all_finite` helper. Its dense, sparse, Polyadic and
unrecognised-type paths are reachable without a GPU and are pinned here; the
GPU path needs CuPy and hardware, so it is not covered.

The small-matrix bypass densifies a sparse generator before its `expm`, and the
last class here pins that, with a stand-in for the device.

The Taylor series of one large CSC or CSR generator runs in row blocks, one
thread per block (`DIV: 336bef61b34d1b6561c57b`). The classes at the end of the
file hold that path to the serial loop's bytes, and hold its gate:

- the answer is the serial loop's, byte for byte and in the same layout, for
  every storage the gate admits, for 1-D states and states of 1, 3 and 32
  columns in either order, for 1 to 8 threads, and through `step` itself;
- every condition of the gate sends its problem to the serial loop: a format
  other than CSC and CSR (a COO matrix sums each row in its storage order), a
  matrix whose CSR form is not canonical, a list, a dense or device matrix, a
  device state, a state of other than one or two dimensions, zero substeps, too
  little work, `SPINTROPY_SERIAL=1`, a pool worker and one CPU. Each test of a
  condition failed against a copy of the module with that condition deleted,
  except the list's: a list is no SciPy matrix, so the sparse-matrix condition
  refuses it on its own;
- the row blocks tile the rows on 64-row boundaries
  (`KEEP: b4b7bca954553f87b8673d`), every block finishes before the term buffers
  swap (`KEEP: abe139313c093dae500f4f`), and the caller's state is not written;
- the threaded path warns of a Taylor series of more than 32 terms exactly
  where the serial loop does, with the same text, from the calling thread. The
  boundary is analytic: for `L = a*I` and a state of ones the k-th term has
  modulus `a**k/k!`, so the loop's counter ends at 32 for a = 3.75, which is
  silent, and at 33 for a = 4, which warns.

The last class holds a mixed session: the GPU backend stays selected once a
spin system with 'gpu' has selected it, and a later spin system without 'gpu'
must step its host arrays on the host, to the CPU session's answer byte for
byte, in Liouville space and in the small-matrix bypass, while the earlier spin
system's device state still steps on the device. The stand-in backend there
refuses a host array in its array module and its `expm`, as CuPy's do; the same
class runs on CuPy's own backend where a device is present.

A number is a generator or a state, as in MATLAB, where it is a 1x1 matrix, and
a logical or a character array is neither (`DIV: 09e257b43b6d522ca7e7fc`). Three
classes hold that to what MATLAB R2025b returned: a number alone, in a list and
beside a 1x1 implicit polyadic, in Liouville and in Hilbert space; one element
beside a larger matrix, which MATLAB's product spreads over every element; and
the refusals of booleans and text as a generator, a state and a time step, with
`step.m`'s messages in `step.m`'s order.

The header's two rules for L are held to what they say: a relaxation
superoperator assembled by hand as L = H + 1j*R decays a one-proton state at its
T2 and T1 rates, exp(-t/T2) and exp(-t/T1), and a list of a callable, a time
and a method goes to iserstep with every argument as it was given.

The section at the end holds the two loops over a stack of density matrices
(`KEEP: 60250694345debcd3cd37b`): each member of the stack is one item of its
loop, the broadcast holds the propagator, or the spin system, the generator and
the timing, and nothing of the stack, the bypass sends sixteen members to a
task (`KEEP: 9fe535dca7d494c8436ceb`), and the pool gives the in-process loop's
bytes.

Coverage: PARTIAL -- this pins input validation, numbers as operands, the
bypass's storage, the threaded Taylor path, the mixed session and what the
stack loops send. It is not full coverage of src/spintropy/kernel/step.py.
"""

from __future__ import annotations

import pickle
import threading
import time
import types
import warnings

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from _device_standin import DeviceArray, DeviceBackend, install_cupy_backend
from conftest import needs_a_pool
import spintropy.kernel.pulses.iserstep as iserstep_module
import spintropy.kernel.step as step_module
import spintropy.kernel.utilities.parallel as parallel_module
from spintropy import Opium, Polyadic, assume, basis, create, hamiltonian, relaxation, state, step
from spintropy.kernel.backend._numpy_backend import NumpyBackend
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.suffix import suffix
from spintropy.kernel.step import _all_finite, _grumble


class TestDenseArrays:
    def test_finite_dense_passes(self):
        assert _all_finite(np.eye(3))

    @pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
    def test_non_finite_dense_is_caught(self, bad):
        L = np.eye(3)
        L[1, 2] = bad
        assert not _all_finite(L)

    def test_complex_arrays_are_checked_in_both_parts(self):
        """np.isfinite on a complex array is False if EITHER part is not."""
        L = np.eye(3, dtype=complex)
        L[0, 0] = complex(1.0, np.nan)
        assert not _all_finite(L)


class TestSparseArrays:
    """Sparse must be tested before dense: the values live in .data."""

    def test_finite_sparse_passes(self):
        assert _all_finite(sps.eye(4, format='csr'))

    def test_non_finite_sparse_is_caught(self):
        L = sps.eye(4, format='csr').tolil()
        L[2, 3] = np.inf
        assert not _all_finite(L.tocsr())

    def test_structural_zeros_are_not_examined(self):
        """An all-zero sparse matrix has empty .data, which is vacuously finite."""
        assert _all_finite(sps.csr_matrix((4, 4)))


class TestUnrecognisedTypes:
    """An object that is no array and no polyadic is passed through unexamined."""

    def test_an_unrecognised_object_is_not_rejected(self):
        class NotAnArray:
            pass

        assert _all_finite(NotAnArray())


def _polyadic_with(bad_value: float = 1.0, place: str = 'core') -> Polyadic:
    """A 2x2 polyadic holding the value at one matrix element of its core, its prefix or its suffix."""
    core = np.eye(2)
    edge = np.eye(2)
    (core if place == 'core' else edge)[0, 0] = bad_value
    polyadic = Polyadic([[sps.csc_matrix(core)]])
    if place == 'prefix':
        return prefix(edge, polyadic)
    if place == 'suffix':
        return suffix(polyadic, edge)
    return polyadic


class TestAPolyadicIsExamined:
    """step.m's isnumeric answers true for a polyadic, and @polyadic/allfinite.m reads every core, prefix and suffix.

    MATLAB R2025b raises 'evolution generator is not finite.' for a NaN polyadic and for a cell of them.
    """

    @pytest.mark.parametrize('place', ['core', 'prefix', 'suffix'])
    @pytest.mark.parametrize('bad_value', [np.nan, np.inf])
    def test_a_non_finite_polyadic_generator_is_refused(self, place, bad_value):
        with pytest.raises(ValueError, match='evolution generator is not finite.'):
            _grumble(_polyadic_with(bad_value, place), np.ones(2), 1e-6)

    def test_a_list_holding_a_non_finite_polyadic_is_refused(self):
        with pytest.raises(ValueError, match='evolution generator is not finite.'):
            _grumble([_polyadic_with(), _polyadic_with(np.nan)], np.ones(2), 1e-6)

    def test_the_refusal_reaches_a_call_of_step_itself(self):
        spin_system = {'bas': {'formalism': 'sphten-liouv'}, 'sys': {'enable': []}}
        with pytest.raises(ValueError, match='evolution generator is not finite.'):
            step(spin_system, _polyadic_with(np.nan), np.ones(2), 1e-6)

    @pytest.mark.parametrize('place', ['core', 'prefix', 'suffix'])
    def test_a_finite_polyadic_passes(self, place):
        assert _all_finite(_polyadic_with(1.0, place))
        _grumble([_polyadic_with(), _polyadic_with(2.0)], np.ones(2), 1e-6)

    def test_a_finite_polyadic_propagates_as_its_full_matrix_does(self):
        """The check leaves the answer alone: a polyadic generator gives the step of the matrix it stands for."""
        spin_system = {'bas': {'formalism': 'sphten-liouv'}, 'sys': {'enable': []}}
        generator = np.array([[0.0, 1.0], [1.0, 0.0]])
        state = np.array([1.0, 0.0])
        through_polyadic = step(spin_system, Polyadic([[sps.csc_matrix(generator)]]), state, 0.25)
        through_matrix = step(spin_system, generator, state, 0.25)
        np.testing.assert_array_equal(through_polyadic, through_matrix)


class TestAPolyadicIsExaminedAtEveryDepth:
    """What MATLAB R2025b printed for step.m on polyadics that the class above does not build."""

    spin_system = {'bas': {'formalism': 'sphten-liouv'}, 'sys': {'enable': []}}
    swap = sps.csc_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    poisoned = sps.csc_matrix(np.array([[np.nan, 0.0], [0.0, 1.0]]))

    def test_a_non_finite_polyadic_state_is_the_state_clause(self):
        """step(spin_system,speye(2),polyadic({{N}}),0.25): 'state descriptor is not finite.'"""
        with pytest.raises(ValueError) as refusal:
            step(self.spin_system, sps.eye(2, format='csc'), Polyadic([[self.poisoned]]), 0.25)
        assert str(refusal.value) == 'state descriptor is not finite.'

    def test_a_non_finite_core_inside_a_core_is_found(self):
        """step(spin_system,polyadic({{polyadic({{N}})}}),[1;0],0.25): 'evolution generator is not finite.'"""
        with pytest.raises(ValueError) as refusal:
            step(self.spin_system, Polyadic([[Polyadic([[self.poisoned]])]]), np.array([1.0, 0.0]), 0.25)
        assert str(refusal.value) == 'evolution generator is not finite.'

    def test_a_non_finite_prefix_is_found_by_step_itself(self):
        """step(spin_system,prefix(N,polyadic({{X}})),[1;0],0.25): 'evolution generator is not finite.'"""
        with pytest.raises(ValueError) as refusal:
            step(self.spin_system, prefix(self.poisoned, Polyadic([[self.swap]])), np.array([1.0, 0.0]), 0.25)
        assert str(refusal.value) == 'evolution generator is not finite.'

    def test_a_finite_polyadic_is_the_rotation_it_stands_for(self):
        """exp(-1i*X*t)*[1;0] is [cos(t);-1i*sin(t)], which MATLAB printed for polyadic({{X}}) at t=0.25."""
        answer = step(self.spin_system, Polyadic([[self.swap]]), np.array([1.0, 0.0]), 0.25)
        np.testing.assert_allclose(answer, [np.cos(0.25), -1j * np.sin(0.25)], rtol=0, atol=1e-14)

    def test_a_finite_opium_core_is_read_and_rotates(self):
        """step(spin_system,polyadic({{opium(2,1),X}}),[1;0;0;0],0.25) returned [cos(t);-1i*sin(t);0;0] in MATLAB."""
        answer = step(self.spin_system, Polyadic([[Opium(2, 1), self.swap]]), np.array([1.0, 0.0, 0.0, 0.0]), 0.25)
        np.testing.assert_allclose(answer, [np.cos(0.25), -1j * np.sin(0.25), 0, 0], rtol=0, atol=1e-14)

    def test_a_non_finite_opium_core_is_found(self):
        """allfinite(polyadic({{opium(2,NaN),X}})) is 0 in MATLAB R2025b, and step.m's clause reads that answer."""
        with pytest.raises(ValueError) as refusal:
            step(
                self.spin_system,
                Polyadic([[Opium(2, np.nan), self.swap]]),
                np.array([1.0, 0.0, 0.0, 0.0]),
                0.25,
            )
        assert str(refusal.value) == 'evolution generator is not finite.'


class TestGrumbleUsesTheHelper:
    """End-to-end: the error text and the cell-array loop must both survive.

    These once needed the ``gripe_on`` fixture: ``GRIPE_CHECK`` defaulted to
    off, so ``_grumble`` returned before reaching the finiteness block and the
    tests passed vacuously without it. The gate is gone.
    """

    def test_non_finite_generator_is_rejected(self):
        from spintropy.kernel.step import _grumble

        L = np.eye(3)
        L[0, 0] = np.nan
        with pytest.raises(ValueError, match='evolution generator is not finite.'):
            _grumble(L, np.ones(3), 1e-6)

    def test_non_finite_generator_inside_a_list_is_rejected(self):
        from spintropy.kernel.step import _grumble

        bad = np.eye(3)
        bad[2, 2] = np.inf
        with pytest.raises(ValueError, match='evolution generator is not finite.'):
            _grumble([np.eye(3), bad], np.ones(3), 1e-6)

    def test_non_finite_state_is_rejected(self):
        from spintropy.kernel.step import _grumble

        with pytest.raises(ValueError, match='state descriptor is not finite.'):
            _grumble(np.eye(3), np.array([1.0, np.nan, 1.0]), 1e-6)


class _DeviceSparse:
    """Stands in for a sparse matrix on the device: only toarray() yields numbers."""

    def __init__(self, matrix):
        self.matrix = matrix
        self.shape = matrix.shape
        self.data = matrix.data

    def toarray(self):
        return self.matrix.toarray()

    def __matmul__(self, other):
        raise AssertionError('the device-sparse generator was used without being densified')


class _RecordingBackend:
    """Stands in for the GPU backend, and keeps what its expm was given."""

    xp = np

    def __init__(self):
        self.expm_arguments = []

    def issparse_any(self, x):
        return sps.issparse(x) or isinstance(x, _DeviceSparse)

    def is_gpu(self, x):
        return isinstance(x, _DeviceSparse)

    def expm(self, A):
        self.expm_arguments.append(A)
        return sla.expm(A)


class TestSmallMatrixBypassDensifies:
    """`step.m` writes `if isa(L,'gpuArray')&&issparse(L), L=full(L); end` before its
    `expm`, because a GPU expm needs full storage. `step()`'s branch must hold that
    for a sparse generator on the device, which needs no device to test: what is
    pinned is the storage `expm` receives."""

    @staticmethod
    def _spin_system():
        return {
            'sys': {'enable': []},
            'bas': {'formalism': 'zeeman-hilb'},
            'tols': {'small_matrix': 200},
        }

    @staticmethod
    def _generator():
        return sps.csc_matrix(np.array([[0.0, 1.0], [1.0, 0.5]]))

    def test_a_device_sparse_generator_reaches_expm_in_full_storage(self, monkeypatch):
        import spintropy.kernel.step as step_module

        backend = _RecordingBackend()
        monkeypatch.setattr(step_module, 'get_backend', lambda: backend)

        rho = np.diag([1.0, -1.0])
        generator = self._generator()
        observed = step_module.step(self._spin_system(), _DeviceSparse(generator), rho, 0.3)

        assert len(backend.expm_arguments) == 1
        assert type(backend.expm_arguments[0]) is np.ndarray
        P = sla.expm(-0.3j * generator.toarray())
        np.testing.assert_allclose(observed, P @ rho @ P.conj().T, rtol=0, atol=1e-14)

    def test_a_host_sparse_generator_gives_the_full_generators_answer(self):
        from spintropy.kernel.step import step

        rho = np.diag([1.0, -1.0])
        generator = self._generator()
        from_sparse = step(self._spin_system(), generator, rho, 0.3)
        from_full = step(self._spin_system(), generator.toarray(), rho, 0.3)
        np.testing.assert_array_equal(from_sparse, from_full)

    @pytest.mark.parametrize(
        'generator, reference',
        [
            pytest.param(
                np.array([[0, 0.5], [0.5, 0]]),
                np.cos(0.37) * np.diag([0.5, -0.5]) - np.sin(0.37) * np.array([[0, -0.5j], [0.5j, 0]]),
                id='real Lx',
            ),
            pytest.param(
                np.array([[0, -0.5j], [0.5j, 0]]),
                np.cos(0.37) * np.diag([0.5, -0.5]) + np.sin(0.37) * np.array([[0, 0.5], [0.5, 0]]),
                id='complex Ly',
            ),
        ],
    )
    def test_a_device_sparse_generator_rotates_lz_by_the_analytic_angle(self, monkeypatch, generator, reference):
        """No expm stands behind the reference: exp(-i*t*Lx)*Lz*exp(i*t*Lx) = cos(t)*Lz - sin(t)*Ly, and cyclically."""
        import spintropy.kernel.step as step_module

        monkeypatch.setattr(step_module, 'get_backend', lambda: _RecordingBackend())
        observed = step_module.step(
            self._spin_system(), _DeviceSparse(sps.csc_matrix(generator)), np.diag([0.5, -0.5]), 0.37
        )
        np.testing.assert_allclose(observed, reference, rtol=0, atol=1e-14)


def _spin_system(formalism='zeeman-hilb', small_matrix=200):
    """What `step` and its clean-up read, with `small_matrix=0` closing the small-matrix bypass."""
    return {
        'sys': {'enable': [], 'disable': [], 'output': 'hush'},
        'bas': {'formalism': formalism},
        'tols': {'small_matrix': small_matrix, 'dense_matrix': 0.25},
    }


_GENERATOR = np.array([[1.0, 0.5], [0.5, -1.0]])
_DENSITY = np.array([[1.0, 0.0], [0.0, 0.0]])
_VECTOR = np.array([1.0, 0.5])


class TestTheAnswerNarrowsAsMatlabs:
    """MATLAB holds no all-zero imaginary part, so `isreal(rho)` is true of `step.m`'s answer wherever the imaginary
    part cancels exactly: at imaginary time, as `equilibrium` calls it, and with a generator of imaginary entries. The
    numbers here are what `step.m` printed under R2025b, column by column, with `isreal` true of every one."""

    @pytest.mark.parametrize(
        'spin_system, generator, state, time_step, matlab',
        [
            pytest.param(
                _spin_system(),
                _GENERATOR,
                _DENSITY,
                -0.3j,
                [0.5641851598665153, -0.11479283714893529, -0.11479283714893529, 0.023356508462256814],
                id='small-matrix bypass',
            ),
            pytest.param(
                _spin_system(small_matrix=0),
                _GENERATOR,
                _DENSITY,
                -0.3j,
                [1.0233565084622569, -0.20821887099796266, 0.11479283714893551, -0.023356508462256897],
                id='commutator series',
            ),
            pytest.param(
                _spin_system(small_matrix=0),
                sps.csc_matrix(_GENERATOR),
                sps.csc_matrix(_DENSITY),
                -0.3j,
                [1.0233565084622569, -0.20821887099796266, 0.11479283714893551, -0.023356508462256897],
                id='commutator series, sparse arguments',
            ),
            pytest.param(
                _spin_system('sphten-liouv'),
                _GENERATOR,
                _VECTOR,
                -0.3j,
                [0.67470841838022466, 0.52838966263338372],
                id='Taylor series',
            ),
            pytest.param(
                _spin_system('sphten-liouv'),
                1j * np.array([[0.0, 1.0], [-1.0, 0.0]]),
                _VECTOR,
                0.3,
                [1.1030965924562757, 0.18214803790146342],
                id='Taylor series, generator of imaginary entries',
            ),
            pytest.param(_spin_system('sphten-liouv'), _GENERATOR, np.zeros(2), 0.3, [0.0, 0.0], id='all-zero state'),
        ],
    )
    def test_a_result_with_no_imaginary_part_is_real(self, spin_system, generator, state, time_step, matlab):
        from spintropy.kernel.step import step

        observed = step(spin_system, generator, state, time_step)
        observed = observed.toarray() if sps.issparse(observed) else np.asarray(observed)
        assert not np.iscomplexobj(observed)
        np.testing.assert_allclose(observed.ravel(order='F'), matlab, rtol=0, atol=1e-13)

    def test_a_sparse_result_stays_sparse_and_turns_real(self):
        from spintropy.kernel.step import step

        generator = sps.lil_matrix((8, 8))
        generator[:2, :2] = _GENERATOR
        state = sps.lil_matrix((8, 8))
        state[0, 0] = 1.0
        observed = step(_spin_system(small_matrix=0), generator.tocsc(), state.tocsc(), -0.3j)
        assert sps.issparse(observed)
        assert not np.iscomplexobj(observed.data)
        np.testing.assert_allclose(
            observed.toarray()[:2, :2].ravel(order='F'),
            [1.0233565084622569, -0.20821887099796266, 0.11479283714893551, -0.023356508462256897],
            rtol=0,
            atol=1e-13,
        )

    @pytest.mark.parametrize('small_matrix', [200, 0], ids=['small-matrix bypass', 'commutator series'])
    def test_every_member_of_a_stack_is_real(self, small_matrix):
        from spintropy.kernel.step import step

        stack = step(_spin_system(small_matrix=small_matrix), _GENERATOR, [_DENSITY, np.diag([0.0, 1.0])], -0.3j)
        assert isinstance(stack, list) and len(stack) == 2
        assert not np.iscomplexobj(stack[0])
        assert not np.iscomplexobj(stack[1])


class TestAnAnswerWithAnImaginaryPartIsLeftAlone:
    """Real-time propagation of the same inputs, where `isreal` was false in `step.m`'s answer."""

    @pytest.mark.parametrize(
        'spin_system, state, matlab',
        [
            pytest.param(
                _spin_system(),
                _DENSITY,
                [
                    0.97833119494522824,
                    0.043337610109543657 - 0.1390004298276207j,
                    0.043337610109543657 + 0.1390004298276207j,
                    0.021668805054771829,
                ],
                id='small-matrix bypass',
            ),
            pytest.param(
                _spin_system(small_matrix=0),
                _DENSITY,
                [
                    0.97833119494522824,
                    0.043337610109543734 - 0.13900042982762062j,
                    0.043337610109543734 + 0.13900042982762062j,
                    0.021668805054771756,
                ],
                id='commutator series',
            ),
            pytest.param(
                _spin_system('sphten-liouv'),
                _VECTOR,
                [0.94427537017871044 - 0.36800819500701876j, 0.47213768508935522],
                id='Taylor series',
            ),
        ],
    )
    def test_the_complex_answer_is_matlabs(self, spin_system, state, matlab):
        from spintropy.kernel.step import step

        observed = np.asarray(step(spin_system, _GENERATOR, state, 0.3))
        assert np.iscomplexobj(observed)
        np.testing.assert_allclose(observed.ravel(order='F'), matlab, rtol=0, atol=1e-13)

    def test_the_bypass_returns_the_similarity_transform_unchanged(self):
        from spintropy.kernel.step import step

        propagator = sla.expm(-0.3j * _GENERATOR)
        np.testing.assert_array_equal(
            step(_spin_system(), _GENERATOR, _DENSITY, 0.3), propagator @ _DENSITY @ propagator.conj().T
        )


class TestTheZeroTimeStepShortcut:
    """The shortcut returns the state, narrowed if `step()`'s arithmetic left it complex with no imaginary part, which
    `step.m`'s state could not be. Anything with nothing to narrow comes back as the same object."""

    def test_a_real_state_comes_back_as_itself(self):
        from spintropy.kernel.step import step

        assert step(_spin_system(), _GENERATOR, _DENSITY, 0) is _DENSITY

    def test_a_state_with_an_imaginary_part_comes_back_as_itself(self):
        from spintropy.kernel.step import step

        state = np.array([[1.0, 1.0j], [-1.0j, 0.0]])
        assert step(_spin_system(), _GENERATOR, state, 0) is state

    def test_a_sparse_state_with_an_imaginary_part_comes_back_as_itself(self):
        from spintropy.kernel.step import step

        state = sps.csc_matrix(np.array([[1.0, 1.0j], [-1.0j, 0.0]]))
        assert step(_spin_system(), _GENERATOR, state, 0) is state

    def test_a_dense_state_with_no_imaginary_part_turns_real_in_a_store_of_its_own(self):
        from spintropy.kernel.step import step

        state = _DENSITY.astype(complex)
        observed = step(_spin_system(), _GENERATOR, state, 0)
        assert not np.iscomplexobj(observed)
        assert not np.shares_memory(observed, state)
        np.testing.assert_array_equal(observed, _DENSITY)

    def test_a_sparse_state_with_no_imaginary_part_keeps_its_pattern(self):
        from spintropy.kernel.step import step

        state = sps.csc_matrix(_DENSITY.astype(complex))
        observed = step(_spin_system(), _GENERATOR, state, 0)
        assert sps.issparse(observed)
        assert not np.iscomplexobj(observed.data)
        assert observed.nnz == state.nnz
        np.testing.assert_array_equal(observed.toarray(), _DENSITY)

    def test_a_stack_narrows_member_by_member(self):
        from spintropy.kernel.step import step

        keeps_its_part = np.array([[1.0, 1.0j], [-1.0j, 0.0]])
        observed = step(_spin_system(), _GENERATOR, [_DENSITY.astype(complex), keeps_its_part], 0)
        assert not np.iscomplexobj(observed[0])
        assert observed[1] is keeps_its_part

    def test_an_object_that_is_no_array_passes_through(self):
        from spintropy.kernel.step import step

        class _NotAnArray:
            def __matmul__(self, other):
                return other

        state = _NotAnArray()
        assert step(_spin_system(), _GENERATOR, state, 0) is state


class TestImaginaryTimeIsTheRealExponential:
    """At `time_step=-0.3j` the propagator `expm(-1i*L*dt)` is `expm(-0.3*L)`, a real matrix for a real `L`. These
    answers come from real arithmetic that never meets `step`, and a real answer is what holds no imaginary part."""

    def test_the_taylor_route_acts_with_the_real_exponential(self):
        from spintropy.kernel.step import step

        observed = step(_spin_system('sphten-liouv'), _GENERATOR, _VECTOR, -0.3j)
        assert not np.iscomplexobj(observed)
        np.testing.assert_allclose(observed, sla.expm(-0.3 * _GENERATOR) @ _VECTOR, rtol=0, atol=1e-14)

    def test_the_bypass_multiplies_by_the_real_exponential_on_both_sides(self):
        from spintropy.kernel.step import step

        observed = step(_spin_system(), _GENERATOR, _DENSITY, -0.3j)
        propagator = sla.expm(-0.3 * _GENERATOR)
        assert not np.iscomplexobj(observed)
        np.testing.assert_allclose(observed, propagator @ _DENSITY @ propagator, rtol=0, atol=1e-14)

    def test_the_commutator_series_is_the_real_similarity_transform(self):
        from spintropy.kernel.step import step

        observed = step(_spin_system(small_matrix=0), _GENERATOR, _DENSITY, -0.3j)
        assert not np.iscomplexobj(observed)
        want = sla.expm(-0.3 * _GENERATOR) @ _DENSITY @ sla.expm(0.3 * _GENERATOR)
        np.testing.assert_allclose(np.asarray(observed), want, rtol=0, atol=1e-14)

    def test_a_step_and_its_inverse_stay_real_and_return_the_state(self):
        from spintropy.kernel.step import step

        spin_system = _spin_system('sphten-liouv')
        forward = step(spin_system, _GENERATOR, _VECTOR, -0.3j)
        back = step(spin_system, _GENERATOR, forward, 0.3j)
        assert not np.iscomplexobj(forward)
        assert not np.iscomplexobj(back)
        np.testing.assert_allclose(back, _VECTOR, rtol=0, atol=1e-14)


class TestNarrowingIsExactAndOfTheWholeArray:
    """What `step.m` printed under R2025b on inputs that show where its narrowing stops. MATLAB narrows an array only
    when every imaginary part is exactly zero, so one of 1e-30 survives, and one complex column keeps its neighbour."""

    def test_an_imaginary_part_of_1e_minus_30_is_still_an_imaginary_part(self):
        from spintropy.kernel.step import step

        observed = step(_spin_system('sphten-liouv'), 1e-30 * _GENERATOR, _VECTOR, 1.0)
        assert np.iscomplexobj(observed)
        np.testing.assert_array_equal(observed.real, [1.0, 0.5])
        np.testing.assert_allclose(observed.imag, [-1.2500000000000001e-30, 0.0], rtol=1e-14, atol=0)

    def test_a_column_of_zeros_stays_complex_beside_a_complex_column(self):
        from spintropy.kernel.step import step

        observed = step(_spin_system('sphten-liouv'), _GENERATOR, np.array([[1.0, 0.0], [0.5, 0.0]]), 0.3)
        assert np.iscomplexobj(observed)
        want = [0.94427537017871044 - 0.36800819500701876j, 0.47213768508935522, 0.0, 0.0]
        np.testing.assert_allclose(observed.ravel(order='F'), want, rtol=0, atol=1e-13)

    def test_a_stack_of_state_vectors_narrows_at_imaginary_time(self):
        from spintropy.kernel.step import step

        observed = step(_spin_system('sphten-liouv'), _GENERATOR, np.array([[1.0, 0.0], [0.5, 0.0]]), -0.3j)
        assert not np.iscomplexobj(observed)
        want = [0.67470841838022466, 0.52838966263338372, 0.0, 0.0]
        np.testing.assert_allclose(observed.ravel(order='F'), want, rtol=0, atol=1e-13)

    @pytest.mark.parametrize('points', [2, 3], ids=['two-point', 'three-point'])
    def test_a_product_quadrature_of_imaginary_generators_narrows(self, points):
        from spintropy.kernel.step import step

        generator = 1j * np.array([[0.0, 1.0], [-1.0, 0.0]])
        observed = step(_spin_system('sphten-liouv'), [generator] * points, _VECTOR, 0.3)
        assert not np.iscomplexobj(observed)
        np.testing.assert_allclose(observed, [1.1030965924562757, 0.18214803790146342], rtol=0, atol=1e-13)

    def test_a_two_point_quadrature_at_real_time_stays_complex(self):
        from spintropy.kernel.step import step

        observed = step(_spin_system('sphten-liouv'), [_GENERATOR, _GENERATOR], _VECTOR, 0.3)
        assert np.iscomplexobj(observed)
        want = [0.94427537017871044 - 0.36800819500701876j, 0.47213768508935522]
        np.testing.assert_allclose(observed, want, rtol=0, atol=1e-13)

    def test_the_values_of_a_stack_through_the_commutator_series(self):
        from spintropy.kernel.step import step

        stack = step(_spin_system(small_matrix=0), _GENERATOR, [_DENSITY, np.diag([0.0, 1.0])], -0.3j)
        want = [
            [1.0233565084622569, -0.20821887099796266, 0.11479283714893551, -0.023356508462256897],
            [-0.023356508462256897, 0.20821887099796266, -0.11479283714893551, 1.0233565084622569],
        ]
        for member, want_member in zip(stack, want):
            assert not np.iscomplexobj(member)
            np.testing.assert_allclose(np.asarray(member).ravel(order='F'), want_member, rtol=0, atol=1e-13)


# The storages the threaded Taylor path takes, and those it must leave to the serial loop
_THREADED_KINDS = ['csc complex', 'csc real', 'csc array', 'csr complex', 'csc unsorted rows']
_SERIAL_KINDS = ['csr unsorted columns', 'csc duplicates', 'coo shuffled', 'coo from kron', 'bsr', 'dia', 'lil']

# Every state shape the threaded path accepts: (name, columns or None for 1-D, memory order)
_STATE_SHAPES = [
    ('1-D', None, 'C'),
    ('1 column', 1, 'C'),
    ('3 columns, C order', 3, 'C'),
    ('3 columns, F order', 3, 'F'),
    ('32 columns, C order', 32, 'C'),
    ('32 columns, F order', 32, 'F'),
]

# The warning the serial loop raises after a substep of more than 32 terms
_TAYLOR_WARNING = 'loss of accuracy in the Taylor series, k={}, use evolution() here instead of step()'


def _reversed_within_each_slice(matrix):
    """The same CSC or CSR matrix with the entries of every column (CSC) or row (CSR) stored in reverse order."""

    # Reverse each compressed slice's run of entries, keeping the slice pointers
    pointers = matrix.indptr
    order = np.concatenate([np.arange(pointers[n], pointers[n + 1])[::-1] for n in range(len(pointers) - 1)])
    return type(matrix)((matrix.data[order], matrix.indices[order], pointers.copy()), shape=matrix.shape)


def _with_split_entries(matrix):
    """The same CSC matrix with every tenth stored entry split into two adjacent halves, so it holds duplicates."""

    # Each split entry is stored twice, at half its value
    entries = np.arange(matrix.nnz)
    split = entries % 10 == 0
    order = np.repeat(entries, 1 + split)
    data = matrix.data[order] * np.where(split[order], 0.5, 1.0)

    # Every column grows by the entries split in it
    split_before = np.concatenate([[0], np.cumsum(split)])
    pointers = matrix.indptr + split_before[matrix.indptr]
    return sps.csc_matrix((data, matrix.indices[order], pointers), shape=matrix.shape)


def _random_generator(n, kind, seed):
    """A random sparse generator of dimension about n, in the storage named, with uneven rows and 1-norm one."""

    # About six random entries a row, and sixty more in one row of every hundred
    rng = np.random.default_rng(seed)
    heavy_rows = np.repeat(rng.integers(0, n, max(1, n // 100)), 60)
    rows = np.concatenate([rng.integers(0, n, 6 * n), heavy_rows])
    cols = rng.integers(0, n, rows.size)
    values = rng.standard_normal(rows.size) + 1j * rng.standard_normal(rows.size)
    if kind == 'csc real':
        values = values.real.copy()

    # A canonical CSC matrix whose largest column sum is one
    generator = sps.csc_matrix((values, (rows, cols)), shape=(n, n))
    generator.sum_duplicates()
    generator = sps.csc_matrix(generator / abs(generator).sum(axis=0).max())

    # The storage asked for
    if kind in ('csc complex', 'csc real'):
        return generator
    if kind == 'csc array':
        return sps.csc_array(generator)
    if kind == 'csr complex':
        return generator.tocsr()
    if kind == 'csc unsorted rows':
        return _reversed_within_each_slice(generator)
    if kind == 'csr unsorted columns':
        return _reversed_within_each_slice(generator.tocsr())
    if kind == 'csc duplicates':
        return _with_split_entries(generator)
    if kind == 'coo shuffled':
        coo = generator.tocoo()
        shuffle = rng.permutation(coo.nnz)
        return sps.coo_matrix((coo.data[shuffle], (coo.row[shuffle], coo.col[shuffle])), shape=(n, n))
    if kind == 'coo from kron':
        block = sps.csc_matrix(generator[:16, :16]) + sps.eye(16, format='csc')
        return sps.kron(sps.eye(n // 16, format='csc'), block / 4)
    if kind == 'bsr':
        return generator.tobsr()
    if kind == 'dia':
        return sps.diags([generator.diagonal(), generator.diagonal(1)], [0, 1], shape=(n, n), format='dia')
    if kind == 'lil':
        return generator.tolil()
    raise ValueError(kind)


def _random_state(n, columns, order, seed):
    """A random complex state of n rows, 1-D when columns is None, scaled to a largest modulus of one."""

    # Random real and imaginary parts in the layout asked for
    rng = np.random.default_rng(seed)
    shape = (n,) if columns is None else (n, columns)
    state = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    state = np.asfortranarray(state) if order == 'F' else np.ascontiguousarray(state)
    return state / np.max(np.abs(state))


def _assert_same_bytes(answer, reference):
    """The same array to the byte: type, shape, layout, values and bit patterns."""
    assert type(answer) is type(reference)
    assert answer.dtype == reference.dtype
    assert answer.shape == reference.shape
    assert answer.flags['C_CONTIGUOUS'] == reference.flags['C_CONTIGUOUS']
    assert answer.flags['F_CONTIGUOUS'] == reference.flags['F_CONTIGUOUS']
    assert np.array_equal(answer, reference)
    assert answer.tobytes() == reference.tobytes()


class _ThreadedTaylorSpy:
    """Counts the calls of step's threaded Taylor helper, and keeps the thread count of each, calling through."""

    def __init__(self, monkeypatch):
        self.thread_counts: list[int] = []
        original = step_module._reordered_taylor_threaded

        def counting(generator, state, time_step, nsteps, n_threads):
            self.thread_counts.append(n_threads)
            return original(generator, state, time_step, nsteps, n_threads)

        monkeypatch.setattr(step_module, '_reordered_taylor_threaded', counting)

    @property
    def calls(self):
        return len(self.thread_counts)


def _machine(monkeypatch, n_cpus):
    """The step module and is_serial() see n_cpus CPUs, outside a pool worker, with parallel runs allowed."""
    monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
    monkeypatch.delenv('SPINTROPY_WORKER', raising=False)
    monkeypatch.setattr(step_module, '_cpu_count', lambda: n_cpus)
    monkeypatch.setattr(parallel_module, '_cpu_count', lambda: n_cpus)


def _serial_taylor(monkeypatch, generator, state, time_step, nsteps):
    """The serial loop's answer: the gate closed by SPINTROPY_SERIAL=1, and the threaded helper seen not to run."""
    with monkeypatch.context() as patch:
        patch.setenv('SPINTROPY_SERIAL', '1')
        spy = _ThreadedTaylorSpy(patch)
        answer = step_module._reordered_taylor(generator, state, time_step, nsteps)
    assert spy.calls == 0
    return answer


def _gated_taylor(monkeypatch, generator, state, time_step, nsteps, n_cpus):
    """The answer of _reordered_taylor with n_cpus CPUs and no work threshold, and the spy that saw which path ran."""
    with monkeypatch.context() as patch:
        _machine(patch, n_cpus)
        patch.setattr(step_module, '_THREADED_TAYLOR_MIN_WORK', 0)
        spy = _ThreadedTaylorSpy(patch)
        answer = step_module._reordered_taylor(generator, state, time_step, nsteps)
    return answer, spy


class TestTheThreadedTaylorSeriesIsTheSerialLoopsBytes:
    """`DIV: 336bef61b34d1b6561c57b`: every term is computed, scaled, added and tested in row blocks, in threads.

    Each output row is summed by the CSR kernel over the same stored entries in the same ascending column order as
    the CSC kernel, from zero, so the answer must be the serial loop's to the byte. The reference is the serial loop
    itself, under SPINTROPY_SERIAL=1; the work threshold is set to zero so that small problems take the path. A time
    step of 5 in 3 substeps makes `t/nsteps` inexact, so that a coefficient computed in another order would show.
    """

    @pytest.mark.parametrize('kind', _THREADED_KINDS)
    @pytest.mark.parametrize('state_name, columns, order', _STATE_SHAPES)
    def test_every_admitted_storage_and_state_gives_the_serial_bytes(
        self, monkeypatch, kind, state_name, columns, order
    ):
        generator = _random_generator(1531, kind, seed=101)
        state = _random_state(generator.shape[0], columns, order, seed=102)
        reference = _serial_taylor(monkeypatch, generator, state, 5.0, 3)

        answer, spy = _gated_taylor(monkeypatch, generator, state, 5.0, 3, n_cpus=3)

        assert spy.thread_counts == [3]
        _assert_same_bytes(answer, reference)

    @pytest.mark.parametrize('kind', _SERIAL_KINDS)
    @pytest.mark.parametrize('state_name, columns, order', [_STATE_SHAPES[0], _STATE_SHAPES[5]])
    def test_every_other_storage_takes_the_serial_loop(self, monkeypatch, kind, state_name, columns, order):
        """A COO matrix sums each row in its storage order, and a non-canonical CSR form in its own: neither may
        be handed to the row blocks, and neither is."""
        generator = _random_generator(1531, kind, seed=103)
        state = _random_state(generator.shape[0], columns, order, seed=104)
        reference = _serial_taylor(monkeypatch, generator, state, 2.7, 3)

        answer, spy = _gated_taylor(monkeypatch, generator, state, 2.7, 3, n_cpus=3)

        assert spy.calls == 0
        _assert_same_bytes(answer, reference)

    @pytest.mark.parametrize('n_cpus', [2, 3, 5, 8])
    @pytest.mark.parametrize('n', [50, 4099])
    def test_any_thread_count_gives_the_serial_bytes(self, monkeypatch, n_cpus, n):
        """50 rows make one block, short of the 64-row boundary; 4099 rows make as many blocks as threads."""
        generator = _random_generator(n, 'csc complex', seed=105)
        state = _random_state(n, 32, 'F', seed=106)
        reference = _serial_taylor(monkeypatch, generator, state, 3.1, 2)

        answer, spy = _gated_taylor(monkeypatch, generator, state, 3.1, 2, n_cpus=n_cpus)

        assert spy.thread_counts == [n_cpus]
        _assert_same_bytes(answer, reference)

    def test_the_callers_state_is_not_written(self, monkeypatch):
        """MATLAB passes the state by value, and the serial loop builds new arrays; the threaded one must copy."""
        generator = _random_generator(1531, 'csc complex', seed=107)
        state = _random_state(1531, 3, 'C', seed=108)
        untouched = state.copy()

        answer, spy = _gated_taylor(monkeypatch, generator, state, 2.7, 3, n_cpus=3)

        assert spy.calls == 1
        assert not np.shares_memory(answer, state)
        assert state.tobytes() == untouched.tobytes()

    def test_every_block_finishes_before_the_terms_swap(self, monkeypatch):
        """`KEEP: abe139313c093dae500f4f`. The first block is let through and every other is held back a little, so
        that a loop which moved on at the first block still above the tolerance would read rows not yet written."""
        generator = _random_generator(1531, 'csc complex', seed=109)
        state = _random_state(1531, 3, 'C', seed=110)
        reference = _serial_taylor(monkeypatch, generator, state, 2.7, 3)
        original_block = step_module._taylor_block

        def first_block_first(block, *arguments):
            if block[0] > 0:
                time.sleep(0.002)
            return original_block(block, *arguments)

        with monkeypatch.context() as patch:
            patch.setattr(step_module, '_taylor_block', first_block_first)
            answer, spy = _gated_taylor(patch, generator, state, 2.7, 3, n_cpus=4)

        assert spy.thread_counts == [4]
        _assert_same_bytes(answer, reference)

    def test_no_thread_outlives_the_call(self, monkeypatch):
        """The executor is opened for the call and shut down before it returns, so no idle thread is left behind."""
        generator = _random_generator(1531, 'csc complex', seed=111)
        state = _random_state(1531, 3, 'C', seed=112)
        threads_before = threading.active_count()

        _, spy = _gated_taylor(monkeypatch, generator, state, 2.7, 3, n_cpus=6)

        assert spy.thread_counts == [6]
        assert threading.active_count() <= threads_before


class TestTheThreadedPathThroughStepItself:
    """The whole of `step` on the Liouville-space route: scaling, substeps and narrowing around the threaded loop."""

    def test_step_gives_the_serial_bytes_on_the_threaded_path(self, monkeypatch):
        """A 1-norm of one and a time step of 5 make three substeps; an F-ordered real state is made complex."""
        spin_system = _spin_system('sphten-liouv')
        generator = _random_generator(1531, 'csc complex', seed=113)
        state = np.asfortranarray(np.random.default_rng(114).standard_normal((1531, 3)))
        with monkeypatch.context() as patch:
            patch.setenv('SPINTROPY_SERIAL', '1')
            reference = step(spin_system, generator, state, 5.0)

        with monkeypatch.context() as patch:
            _machine(patch, 4)
            patch.setattr(step_module, '_THREADED_TAYLOR_MIN_WORK', 0)
            spy = _ThreadedTaylorSpy(patch)
            answer = step(spin_system, generator, state, 5.0)

        assert spy.thread_counts == [4]
        _assert_same_bytes(answer, reference)

    def test_work_at_the_threshold_takes_the_threaded_path(self, monkeypatch):
        """40,000 stored entries times 25 columns is 1,000,000, the threshold itself, with nothing patched but the
        machine."""
        spin_system = _spin_system('sphten-liouv')
        generator = sps.diags(np.linspace(0.5, 1.0, 40000), 0, format='csc')
        state = np.random.default_rng(115).standard_normal((40000, 25)) + 0j
        with monkeypatch.context() as patch:
            patch.setenv('SPINTROPY_SERIAL', '1')
            reference = step(spin_system, generator, state, 1.0)

        with monkeypatch.context() as patch:
            _machine(patch, 4)
            spy = _ThreadedTaylorSpy(patch)
            answer = step(spin_system, generator, state, 1.0)

        assert generator.nnz * state.shape[1] == 1_000_000
        assert spy.thread_counts == [4]
        _assert_same_bytes(answer, reference)


class _DeviceSparseGenerator:
    """Stands in for a sparse matrix on the device: a format and a count of stored entries, as CuPy's has, and no
    SciPy matrix."""

    format = 'csr'

    def __init__(self, n, nnz):
        self.shape = (n, n)
        self.nnz = nnz


class _DeviceState:
    """Stands in for a state on the device: a shape and a dimension count, as a CuPy array has, and no NumPy array."""

    def __init__(self, shape):
        self.shape = shape
        self.ndim = len(shape)


class TestTheTaylorGate:
    """Each condition of `_taylor_thread_count` on its own sends a problem the threaded path would take to the
    serial loop. The first test is the control: with every condition met, the count is the CPU count."""

    @staticmethod
    def _diagonal(n):
        """A CSC matrix of n stored entries."""
        return sps.diags(np.linspace(0.5, 1.0, n), 0, format='csc')

    def test_with_every_condition_met_the_count_is_the_cpu_count(self, monkeypatch):
        _machine(monkeypatch, 6)
        assert step_module._taylor_thread_count(self._diagonal(40000), np.empty((40000, 25), complex), 1) == 6
        assert step_module._taylor_thread_count(self._diagonal(40000).tocsr(), np.empty((40000, 25), complex), 2) == 6

    def test_the_work_threshold_is_one_million(self, monkeypatch):
        """999,999 is 37,037 stored entries times 27 columns; 1,000,000 is 40,000 times 25. A 1-D state is one
        column."""
        _machine(monkeypatch, 6)
        assert step_module._taylor_thread_count(self._diagonal(37037), np.empty((37037, 27), complex), 1) == 0
        assert step_module._taylor_thread_count(self._diagonal(40000), np.empty((40000, 25), complex), 1) == 6
        assert step_module._taylor_thread_count(self._diagonal(999_999), np.empty(999_999, complex), 1) == 0
        assert step_module._taylor_thread_count(self._diagonal(1_000_000), np.empty(1_000_000, complex), 1) == 6

    @pytest.mark.parametrize('storage', ['coo', 'bsr', 'dia', 'lil', 'dok'])
    def test_a_storage_other_than_csc_and_csr_is_refused(self, monkeypatch, storage):
        _machine(monkeypatch, 6)
        generator = self._diagonal(40000).asformat(storage)
        assert step_module._taylor_thread_count(generator, np.empty((40000, 25), complex), 1) == 0

    def test_a_list_of_generators_is_refused(self, monkeypatch):
        _machine(monkeypatch, 6)
        generator = self._diagonal(40000)
        assert step_module._taylor_thread_count([generator, generator], np.empty((40000, 25), complex), 1) == 0

    def test_a_dense_generator_is_refused(self, monkeypatch):
        _machine(monkeypatch, 6)
        assert step_module._taylor_thread_count(np.eye(1000), np.empty((1000, 1000), complex), 1) == 0

    def test_a_generator_on_the_device_is_refused(self, monkeypatch):
        _machine(monkeypatch, 6)
        generator = _DeviceSparseGenerator(40000, 40000)
        assert step_module._taylor_thread_count(generator, np.empty((40000, 25), complex), 1) == 0

    def test_a_state_on_the_device_is_refused(self, monkeypatch):
        _machine(monkeypatch, 6)
        assert step_module._taylor_thread_count(self._diagonal(40000), _DeviceState((40000, 25)), 1) == 0

    def test_a_state_of_three_dimensions_is_refused(self, monkeypatch):
        _machine(monkeypatch, 6)
        assert step_module._taylor_thread_count(self._diagonal(40000), np.empty((40000, 25, 2), complex), 1) == 0

    def test_zero_substeps_are_refused_and_return_the_state_itself(self, monkeypatch):
        """The serial loop returns the state it was given when there is no substep; a threaded copy would not be."""
        _machine(monkeypatch, 6)
        generator = self._diagonal(40000)
        state = np.random.default_rng(116).standard_normal((40000, 25))
        assert step_module._taylor_thread_count(generator, state, 0) == 0

        spy = _ThreadedTaylorSpy(monkeypatch)
        assert step_module._reordered_taylor(generator, state, 1.0, 0) is state
        assert spy.calls == 0

    def test_serial_runs_are_honoured(self, monkeypatch):
        _machine(monkeypatch, 6)
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        assert step_module._taylor_thread_count(self._diagonal(40000), np.empty((40000, 25), complex), 1) == 0

    def test_a_pool_worker_is_refused(self, monkeypatch):
        """A worker is refused through is_serial(), which reads the worker brand."""
        monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
        monkeypatch.setenv('SPINTROPY_WORKER', '1')
        assert step_module._taylor_thread_count(self._diagonal(40000), np.empty((40000, 25), complex), 1) == 0

    @pytest.mark.parametrize('n_cpus', [0, 1])
    def test_one_cpu_or_none_is_refused(self, monkeypatch, n_cpus):
        _machine(monkeypatch, n_cpus)
        assert step_module._taylor_thread_count(self._diagonal(40000), np.empty((40000, 25), complex), 1) == 0

    def test_one_cpu_seen_by_the_gate_alone_is_refused(self, monkeypatch):
        """is_serial() sees four CPUs and the gate one: the gate's own count must refuse."""
        _machine(monkeypatch, 4)
        monkeypatch.setattr(step_module, '_cpu_count', lambda: 1)
        assert step_module._taylor_thread_count(self._diagonal(40000), np.empty((40000, 25), complex), 1) == 0

    @pytest.mark.parametrize('kind', ['csr unsorted columns', 'csc duplicates'])
    def test_a_matrix_whose_csr_form_is_not_canonical_takes_the_serial_loop(self, monkeypatch, kind):
        """The format condition passes these, so it is the canonical check after the conversion that refuses."""
        generator = _random_generator(1531, kind, seed=117)
        state = _random_state(1531, 3, 'C', seed=118)
        _machine(monkeypatch, 3)
        monkeypatch.setattr(step_module, '_THREADED_TAYLOR_MIN_WORK', 0)
        assert step_module._taylor_thread_count(generator, state, 1) == 3

        spy = _ThreadedTaylorSpy(monkeypatch)
        step_module._reordered_taylor(generator, state, 2.7, 3)
        assert spy.calls == 0


class TestTheRowBlocks:
    """`_csr_row_blocks` cuts the rows into contiguous blocks of about equal stored entries, and every cut inside the
    matrix falls on a multiple of 64 rows (`KEEP: b4b7bca954553f87b8673d`), so that numpy's elementwise loops see
    each block with the alignment and the remainder of one pass over the whole array."""

    @pytest.mark.parametrize('n_blocks', [1, 2, 3, 8, 48])
    @pytest.mark.parametrize('n', [50, 64, 1531, 4099])
    def test_the_blocks_tile_the_rows_on_64_row_boundaries(self, n, n_blocks):
        generator = _random_generator(n, 'csr complex', seed=119)

        blocks = step_module._csr_row_blocks(generator, n_blocks)

        # Contiguous, covering every row, at most one block per thread
        assert 1 <= len(blocks) <= n_blocks
        assert blocks[0][0] == 0 and blocks[-1][1] == n
        assert all(left[1] == right[0] for left, right in zip(blocks[:-1], blocks[1:]))

        # Every cut inside the matrix on a multiple of 64 rows
        assert all(row_stop % 64 == 0 for _, row_stop, _ in blocks[:-1])

        # Each block holds exactly those rows of the generator, in its storage order
        for row_start, row_stop, rows in blocks:
            first, last = generator.indptr[row_start], generator.indptr[row_stop]
            assert rows.format == 'csr'
            assert rows.shape == (row_stop - row_start, n)
            np.testing.assert_array_equal(rows.indptr, generator.indptr[row_start : row_stop + 1] - first)
            np.testing.assert_array_equal(rows.indices, generator.indices[first:last])
            assert rows.data.tobytes() == generator.data[first:last].tobytes()

    @pytest.mark.parametrize('n_blocks', [2, 3, 8])
    def test_a_large_matrix_gets_a_block_for_every_thread(self, n_blocks):
        """4099 rows give each of up to 8 threads far more than 64 rows, so no thread is left without a block."""
        blocks = step_module._csr_row_blocks(_random_generator(4099, 'csr complex', seed=120), n_blocks)
        assert len(blocks) == n_blocks


def _warnings_and_threads(call):
    """The messages and categories of the warnings a call raises, and the threads that raised them."""
    raised, threads = [], []

    def keep(message, category, *arguments, **keywords):
        raised.append((str(message), category))
        threads.append(threading.get_ident())

    with warnings.catch_warnings():
        warnings.simplefilter('always')
        warnings.showwarning = keep
        answer = call()
    return answer, raised, threads


class TestTheThreadedPathWarnsAsTheSerialLoopDoes:
    """`step.m` warns after every substep that took more than 32 terms. For `L = a*I` and a state of ones the k-th
    term has modulus `a**k/k!`, which first falls to eps at k = 31 for a = 3.75 (the loop ends at k = 32, silent) and
    at k = 32 for a = 4 (the loop ends at k = 33, and warns). Both margins are a factor of about 3."""

    @pytest.mark.parametrize('multiplier, warned_at', [(3.75, []), (4.0, [33, 33])])
    def test_the_same_warnings_from_both_paths(self, monkeypatch, multiplier, warned_at):
        """Two substeps of multiplier `a` each: two warnings or none, from either path, from the calling thread."""
        generator = multiplier * sps.eye(300, format='csc')
        state = np.ones((300, 3), dtype=complex)
        expected = [(_TAYLOR_WARNING.format(k), UserWarning) for k in warned_at]

        reference, serial_raised, _ = _warnings_and_threads(
            lambda: _serial_taylor(monkeypatch, generator, state, 2.0, 2)
        )
        (answer, spy), threaded_raised, threads = _warnings_and_threads(
            lambda: _gated_taylor(monkeypatch, generator, state, 2.0, 2, n_cpus=3)
        )

        assert spy.thread_counts == [3]
        assert serial_raised == expected
        assert threaded_raised == expected
        assert threads == [threading.get_ident()] * len(warned_at)
        _assert_same_bytes(answer, reference)

    def test_a_warning_made_an_error_stops_both_paths_alike(self, monkeypatch):
        """Under an 'error' filter the first warning is raised as an exception from either path, in the caller."""
        generator = 4.0 * sps.eye(300, format='csc')
        state = np.ones((300, 3), dtype=complex)
        threads_before = threading.active_count()

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with pytest.raises(UserWarning, match='k=33, use evolution'):
                _serial_taylor(monkeypatch, generator, state, 2.0, 2)
            with pytest.raises(UserWarning, match='k=33, use evolution'):
                _gated_taylor(monkeypatch, generator, state, 2.0, 2, n_cpus=3)

        assert threading.active_count() <= threads_before


def test_the_commutator_series_takes_both_products_through_the_cusparse_fallback(monkeypatch):
    """The commutator series multiplies a sparse density matrix by a sparse generator on both sides, which on the GPU
    is a sparse-sparse product cuSPARSE can refuse. Both products of every term go through mtimes_fallback, and the
    answer is the one the products give."""
    calls = []

    def recorder(spin_system, a, b):
        calls.append((sps.issparse(a), sps.issparse(b)))
        return a @ b

    generator = sps.lil_matrix((8, 8))
    generator[:2, :2] = _GENERATOR
    state = sps.lil_matrix((8, 8))
    state[0, 0] = 1.0
    expected = step_module.step(_spin_system(small_matrix=0), generator.tocsc(), state.tocsc(), -0.3j)
    monkeypatch.setattr(step_module, 'mtimes_fallback', recorder)
    observed = step_module.step(_spin_system(small_matrix=0), generator.tocsc(), state.tocsc(), -0.3j)
    assert calls and len(calls) % 2 == 0
    assert all(calls_pair == (True, True) for calls_pair in calls)
    np.testing.assert_array_equal(observed.toarray(), expected.toarray())


def _device_value(operand):
    """The host value behind a device stand-in; a host array is refused, as CuPy's ufuncs and reductions refuse one."""

    if isinstance(operand, DeviceArray):
        return operand.array
    if isinstance(operand, np.ndarray) or sps.issparse(operand):
        raise TypeError(f'Unsupported type {type(operand)}')
    return operand


class _DeviceModule:
    """Stands in for the cupy module and its submodules: a function computes in NumPy on the host values behind the
    device stand-ins and returns its arrays on the stand-in device, and a host array among its operands is refused."""

    def __init__(self, namespace=np):
        self.namespace = namespace

    def __getattr__(self, name):
        attribute = getattr(self.namespace, name)
        if isinstance(attribute, types.ModuleType):
            return _DeviceModule(attribute)

        def on_the_device(*args, **kwargs):
            answer = attribute(
                *(_device_value(arg) for arg in args), **{key: _device_value(value) for key, value in kwargs.items()}
            )
            return DeviceArray(answer) if isinstance(answer, (np.ndarray, np.generic)) else answer

        return on_the_device


class _HostRefusingBackend(DeviceBackend):
    """The device stand-in's backend down to its array module and its expm, which refuse a host array as CuPy's and
    cupyx's do: a step that takes the session's module for a host operand raises TypeError here, as on a GPU."""

    xp = _DeviceModule()

    @staticmethod
    def expm(generator):
        return DeviceArray(sla.expm(_device_value(generator)))


class TestAMixedSessionStepsEachSpinSystemWhereItsArraysLive:
    """`step.m` uploads by its own spin system, `ismember('gpu',sys.enable)`, and a gpuArray decides where the
    arithmetic runs, so a spin system without 'gpu' computes on the host whatever another spin system did before it.
    The package keeps one backend per process, which stays the GPU one once a spin system with 'gpu' has selected it, so
    step() must take its array module and its exponential from the operand. A spin system without 'gpu', created after
    one with 'gpu', then gets the CPU session's answer byte for byte, in Liouville space and in the small-matrix bypass,
    while the earlier spin system's device state still steps on the device."""

    @staticmethod
    def _operands(formalism):
        """A sparse host generator, a state and a time step: a Liouvillian whose Taylor series runs its serial loop over
        several substeps, or a Hamiltonian small enough for the bypass."""

        rng = np.random.default_rng(20261111)
        if formalism == 'sphten-liouv':
            liouvillian = rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16))
            liouvillian[rng.random((16, 16)) > 0.3] = 0.0
            return sps.csr_matrix(liouvillian), rng.standard_normal(16) + 1j * rng.standard_normal(16), 0.5
        root = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        coherence = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        density = np.diag([0.5, 0.25, -0.25, -0.5]) + 0.1 * (coherence + coherence.conj().T)
        return sps.csr_matrix(root + root.conj().T), density, 0.3

    def _mixed_session(self, monkeypatch, formalism):
        """Under the GPU backend the test installed: the spin system with 'gpu' steps, the one without steps, the one
        with 'gpu' steps its device state again. Then the CPU session's answers, under the CPU backend."""

        generator, state, time_step = self._operands(formalism)
        dense_generator = generator.toarray()
        gpu_system = _spin_system(formalism)
        gpu_system['sys']['enable'] = ['gpu']
        host_system = _spin_system(formalism)

        # The mixed session, under the GPU backend
        first = step(gpu_system, dense_generator, state, time_step)
        host_answer = step(host_system, generator, state, time_step)
        again = step(gpu_system, dense_generator, first, time_step)

        # The CPU session, under the CPU backend
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', NumpyBackend())
        cpu_answer = step(host_system, generator, state, time_step)
        cpu_again = step(host_system, dense_generator, step(host_system, dense_generator, state, time_step), time_step)
        return host_answer, cpu_answer, first, again, cpu_again

    @pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-hilb'])
    def test_with_the_stand_in_the_spin_system_without_gpu_gets_the_cpu_sessions_answer(self, monkeypatch, formalism):
        """The session's module or expm met the host state of the spin system without 'gpu' and raised TypeError, as
        CuPy's did on a GPU."""

        monkeypatch.setattr('spintropy.kernel.backend._active_backend', _HostRefusingBackend())
        host_answer, cpu_answer, first, again, cpu_again = self._mixed_session(monkeypatch, formalism)
        assert type(host_answer) is np.ndarray
        assert host_answer.dtype == cpu_answer.dtype
        np.testing.assert_array_equal(host_answer, cpu_answer)
        assert host_answer.tobytes() == cpu_answer.tobytes()
        assert isinstance(first, DeviceArray) and isinstance(again, DeviceArray)
        np.testing.assert_allclose(again.array, cpu_again, rtol=0, atol=1e-12 * np.abs(cpu_again).max())

    @pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-hilb'])
    def test_on_cupy_the_spin_system_without_gpu_gets_the_cpu_sessions_answer(self, monkeypatch, formalism):
        """The same on a GPU, with CuPy's own backend. Skipped where CuPy or a device is absent."""

        cupy = install_cupy_backend(monkeypatch)
        host_answer, cpu_answer, first, again, cpu_again = self._mixed_session(monkeypatch, formalism)
        assert type(host_answer) is np.ndarray
        assert host_answer.dtype == cpu_answer.dtype
        np.testing.assert_array_equal(host_answer, cpu_answer)
        assert host_answer.tobytes() == cpu_answer.tobytes()
        assert isinstance(first, cupy.ndarray) and isinstance(again, cupy.ndarray)
        np.testing.assert_allclose(again.get(), cpu_again, rtol=0, atol=1e-12 * np.abs(cpu_again).max())


def _eight_cpus_and_one_worker_asked_for(monkeypatch):
    """Eight CPUs, as os.sched_getaffinity reports them, and a create() given sys['parallel'] = ['processes', 1]
    while no pool runs, outside a worker and with parallel runs allowed."""
    import os

    from spintropy import create

    monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
    monkeypatch.delenv('SPINTROPY_WORKER', raising=False)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(8)))
    parallel_module._shutdown_pool()
    create(
        {'magnet': 5.9, 'isotopes': ['1H', '1H'], 'output': 'hush', 'parallel': ['processes', 1]},
        {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': [[None, 10.0], [None, None]]}},
    )


def test_one_worker_asked_for_narrows_the_pool_and_not_the_taylor_threads(monkeypatch):
    """create.m sets the head process to maxNumCompThreads(feature('numcores')) whatever sys.parallel asks for: the
    pool is one worker wide, and the threaded Taylor series in this process still takes all eight CPUs."""
    from spintropy import poolsize

    _eight_cpus_and_one_worker_asked_for(monkeypatch)
    generator = sps.diags(np.linspace(0.5, 1.0, 40000), 0, format='csc')

    assert poolsize() == 1
    assert step_module._taylor_thread_count(generator, np.empty((40000, 25), complex), 1) == 8


# --------------------------------------------------------------------------
# Numbers as generators and states, and what the validation refuses
# --------------------------------------------------------------------------

# cos(0.2) - 1i*sin(0.2) and cos(0.25) - 1i*sin(0.25), as MATLAB R2025b printed them for exp(-1i*2*0.1) and for the
# two-point rule over the generators 2 and 3
MATLAB_ROTATION_BY_2 = 0.98006657784124163 - 0.19866933079506124j
MATLAB_ROTATION_BY_2_AND_3 = 0.96891242171064473 - 0.24740395925452294j
MATLAB_ROTATION_BY_2_3_AND_4 = 0.95533648912560598 - 0.29552020666133955j


def _number_system(formalism='zeeman-liouv'):
    """The spin system of the upstream test of function handle cores, in either formalism."""
    return {
        'sys': {'enable': [], 'disable': [], 'output': 'hush'},
        'bas': {'formalism': formalism},
        'tols': {'prop_chop': 1e-12, 'dense_matrix': 0.5, 'small_matrix': 200},
    }


def _twice_i(x):
    return 2j * x


def _minus_twice_i(x):
    return -2j * x


def _scalar_polyadic():
    """The 1x1 polyadic of the upstream test: one implicit core that multiplies by 2i."""
    return Polyadic([[{'action': _twice_i, 'adjoint': _minus_twice_i, 'dims': [1, 1]}]])


class TestANumberIsAMatrixOfOneElement:
    """A number is a generator or a state, as in MATLAB, where it is a 1x1 matrix.

    Every expected value was returned by MATLAB R2025b for the call in the test's docstring. The validation used
    to refuse a number with 'L must be a matrix or a list of matrices.' or 'L must be a matrix, a vector, or a
    list thereof.'.
    """

    def test_a_scalar_implicit_generator_propagates_a_number(self):
        """step(spin_system,scalar_poly,1,0.1): exp(0.2), a real 1x1."""
        answer = step(_number_system(), _scalar_polyadic(), 1, 0.1)

        assert answer.shape == (1, 1) and answer.dtype == np.float64
        np.testing.assert_allclose(answer, [[1.2214027581601696]], rtol=1e-15, atol=0)

    @pytest.mark.parametrize('two', [2, 2.0, np.float64(2), np.int64(2)], ids=lambda number: type(number).__name__)
    @pytest.mark.parametrize('one', [1, 1.0, np.float64(1), np.int32(1)], ids=lambda number: type(number).__name__)
    def test_a_number_generator_and_a_number_state(self, two, one):
        """step(spin_system,2,1,0.1): exp(-0.2i), a 1x1."""
        answer = step(_number_system(), two, one, 0.1)

        assert answer.shape == (1, 1)
        np.testing.assert_allclose(answer, [[MATLAB_ROTATION_BY_2]], rtol=1e-15, atol=0)

    def test_a_complex_number_state(self):
        """step(spin_system,2,1i,0.1): 0.19866933079506124 + 0.98006657784124163i."""
        answer = step(_number_system(), 2, 1j, 0.1)

        np.testing.assert_allclose(answer, [[1j * MATLAB_ROTATION_BY_2]], rtol=1e-15, atol=0)

    def test_a_complex_number_generator(self):
        """step(spin_system,2+1i,1,0.1): 1.0831410796080632 - 0.21956356670825239i."""
        answer = step(_number_system(), 2 + 1j, 1, 0.1)

        np.testing.assert_allclose(answer, [[1.0831410796080632 - 0.21956356670825239j]], rtol=1e-15, atol=0)

    def test_a_list_of_number_generators(self):
        """step(spin_system,{2,3},1,0.1) and step(spin_system,{2,3,4},1,0.1): the two and three point rules."""
        two_point = step(_number_system(), [2, 3], 1, 0.1)
        three_point = step(_number_system(), [2, 3, 4], 1, 0.1)

        np.testing.assert_allclose(two_point, [[MATLAB_ROTATION_BY_2_AND_3]], rtol=1e-15, atol=0)
        np.testing.assert_allclose(three_point, [[MATLAB_ROTATION_BY_2_3_AND_4]], rtol=1e-15, atol=0)

    def test_a_list_of_scalar_implicit_generators(self):
        """step(spin_system,{scalar_poly,scalar_poly},1,0.1): exp(0.2)."""
        answer = step(_number_system(), [_scalar_polyadic(), _scalar_polyadic()], 1, 0.1)

        np.testing.assert_allclose(answer, [[1.2214027581601696]], rtol=1e-15, atol=0)

    def test_a_zero_time_step_gives_the_number_back_as_a_matrix(self):
        """step(spin_system,[1 0;0 2],5,0): a 1x1 holding 5."""
        answer = step(_number_system(), np.diag([1.0, 2.0]), 5, 0)

        assert isinstance(answer, np.ndarray) and answer.shape == (1, 1) and answer[0, 0] == 5

    def test_numbers_in_hilbert_space(self):
        """step(spin_system,2,1,0.1) is 1, step(spin_system,scalar_poly,1,0.1) is exp(0.4) and
        step(spin_system,{2,3},1,0.1) is 1, in zeeman-hilb."""
        hilbert = _number_system('zeeman-hilb')

        np.testing.assert_allclose(step(hilbert, 2, 1, 0.1), [[1.0]], rtol=4e-16, atol=0)
        np.testing.assert_allclose(
            step(hilbert, _scalar_polyadic(), 1, 0.1), [[1.4918246976412703]], rtol=4e-16, atol=0
        )
        np.testing.assert_allclose(step(hilbert, [2, 3], 1, 0.1), [[1.0]], rtol=4e-16, atol=0)

    def test_a_stack_of_number_states_in_hilbert_space(self):
        """step(spin_system,2,{1,2},0.1) in zeeman-hilb: a cell of the 1x1 matrices 1 and 2."""
        stack = step(_number_system('zeeman-hilb'), 2, [1, 2], 0.1)

        assert [member.shape for member in stack] == [(1, 1), (1, 1)]
        np.testing.assert_allclose([member[0, 0] for member in stack], [1.0, 2.0], rtol=4e-16, atol=0)


class TestOneElementBesideALargerMatrix:
    """MATLAB multiplies a 1x1 matrix into a larger one element by element, so a 1x1 generator acts as that multiple
    of the unit matrix, and in Hilbert space so does a 1x1 state. Every value is MATLAB R2025b's."""

    @pytest.mark.parametrize(
        'generator',
        [2, np.array([[2.0]]), sps.csc_matrix([[2.0]])],
        ids=['a number', 'a 1x1 array', 'a 1x1 sparse matrix'],
    )
    def test_a_one_element_generator_rotates_every_element_of_the_state(self, generator):
        """step(spin_system,2,[1;1],0.1), and step(spin_system,sparse(2),[1 2;3 4],0.1)."""
        column = step(_number_system(), generator, np.array([[1.0], [1.0]]), 0.1)
        block = step(_number_system(), generator, np.array([[1.0, 2.0], [3.0, 4.0]]), 0.1)

        np.testing.assert_allclose(column, MATLAB_ROTATION_BY_2 * np.ones((2, 1)), rtol=1e-15, atol=0)
        np.testing.assert_allclose(block, MATLAB_ROTATION_BY_2 * np.array([[1.0, 2.0], [3.0, 4.0]]), rtol=1e-15, atol=0)

    def test_a_list_of_number_generators_beside_a_vector(self):
        """step(spin_system,{2,3},[1;1],0.1)."""
        answer = step(_number_system(), [2, 3], np.array([[1.0], [1.0]]), 0.1)

        np.testing.assert_allclose(answer, MATLAB_ROTATION_BY_2_AND_3 * np.ones((2, 1)), rtol=1e-15, atol=0)

    def test_a_number_generator_leaves_a_density_matrix_as_it_was(self):
        """step(spin_system,2,[0 1;1 0],0.1) and step(spin_system,{2,3},[0 1;1 0],0.1) in zeeman-hilb: [0 1;1 0]."""
        hilbert, density = _number_system('zeeman-hilb'), np.array([[0.0, 1.0], [1.0, 0.0]])

        np.testing.assert_allclose(step(hilbert, 2, density, 0.1), density, rtol=4e-16, atol=1e-16)
        np.testing.assert_allclose(step(hilbert, [2, 3], density, 0.1), density, rtol=4e-16, atol=1e-16)

    def test_a_number_generator_beside_a_stack_of_density_matrices(self):
        """step(spin_system,2,{[0 1;1 0],[1 0;0 -1]},0.1) in zeeman-hilb: the two matrices."""
        members = [np.array([[0.0, 1.0], [1.0, 0.0]]), np.diag([1.0, -1.0])]
        stack = step(_number_system('zeeman-hilb'), 2, members, 0.1)

        for answer, member in zip(stack, members):
            np.testing.assert_allclose(answer, member, rtol=4e-16, atol=1e-16)

    @pytest.mark.parametrize('state', [3, np.array([[3.0]])], ids=['a number', 'a 1x1 array'])
    def test_a_one_element_state_in_hilbert_space_is_that_multiple_of_the_unit_matrix(self, state):
        """step(spin_system,[1 0;0 2],3,0.1) in zeeman-hilb: [3 0;0 3]."""
        answer = step(_number_system('zeeman-hilb'), np.diag([1.0, 2.0]), state, 0.1)

        np.testing.assert_allclose(answer, 3 * np.eye(2), rtol=4e-16, atol=1e-15)

    def test_a_matrix_generator_and_matrix_state_are_left_as_they_were(self):
        generator, state = np.diag([1.0, 2.0]), np.array([[1.0], [1.0]])
        reference = sla.expm(-0.1j * generator) @ state

        np.testing.assert_allclose(step(_number_system(), generator, state, 0.1), reference, rtol=1e-15, atol=0)
        np.testing.assert_allclose(
            step(_number_system(), sps.csc_matrix(generator), state, 0.1), reference, rtol=1e-15, atol=0
        )


class TestWhatTheValidationRefuses:
    """MATLAB's isnumeric is false for a logical and for a character array, so step.m refuses them as a generator,
    as a state and as a time step, with these messages (MATLAB R2025b; 'list' stands for its 'cell array')."""

    GENERATOR = 'L must be a matrix or a list of matrices.'
    STATE = 'L must be a matrix, a vector, or a list thereof.'
    TIME_STEP = 'time_step must be a scalar.'

    @pytest.mark.parametrize(
        'generator',
        [
            True,
            np.True_,
            np.diag([1.0, 2.0]) > 0,
            sps.csc_matrix(np.eye(2) > 0),
            'a',
            np.array(['a']),
            {'a': 1},
            np.sin,
        ],
        ids=['bool', 'numpy bool', 'bool array', 'bool sparse', 'str', 'str array', 'dict', 'function'],
    )
    def test_a_generator_that_is_not_numeric(self, generator):
        with pytest.raises(ValueError) as refusal:
            step(_number_system(), generator, np.array([[1.0], [1.0]]), 0.1)
        assert str(refusal.value) == self.GENERATOR

    @pytest.mark.parametrize(
        'state',
        [
            True,
            np.False_,
            np.array([[True], [False]]),
            sps.csc_matrix(np.eye(2) > 0),
            'a',
            np.array(['a', 'b']),
            {'a': 1},
        ],
        ids=['bool', 'numpy bool', 'bool array', 'bool sparse', 'str', 'str array', 'dict'],
    )
    def test_a_state_that_is_not_numeric(self, state):
        with pytest.raises(ValueError) as refusal:
            step(_number_system(), np.diag([1.0, 2.0]), state, 0.1)
        assert str(refusal.value) == self.STATE

    @pytest.mark.parametrize(
        'time_step',
        [True, np.True_, '1', b'1', np.array([0.1, 0.2]), [0.1]],
        ids=['bool', 'numpy bool', 'str', 'bytes', 'vector', 'list'],
    )
    def test_a_time_step_that_is_not_a_number(self, time_step):
        with pytest.raises(ValueError) as refusal:
            step(_number_system(), 2, 1, time_step)
        assert str(refusal.value) == self.TIME_STEP

    def test_a_bool_in_a_list_of_generators(self):
        with pytest.raises(ValueError) as refusal:
            step(_number_system(), [2, True], 1, 0.1)
        assert str(refusal.value) == self.GENERATOR

    def test_the_checks_run_in_the_order_of_the_m_file(self):
        """step(spin_system,NaN,'a',0.1) and step(spin_system,NaN,true,0.1) name the state, step(spin_system,'a',
        Inf,0.1) the generator, and step(spin_system,'a',1,true) the time step: the time step, then the two
        types, then finiteness."""
        with pytest.raises(ValueError) as refusal:
            step(_number_system(), np.nan, 'a', 0.1)
        assert str(refusal.value) == self.STATE
        with pytest.raises(ValueError) as refusal:
            step(_number_system(), np.nan, True, 0.1)
        assert str(refusal.value) == self.STATE
        with pytest.raises(ValueError) as refusal:
            step(_number_system(), 'a', np.inf, 0.1)
        assert str(refusal.value) == self.GENERATOR
        with pytest.raises(ValueError) as refusal:
            step(_number_system(), 'a', 1, True)
        assert str(refusal.value) == self.TIME_STEP

    def test_a_number_that_is_not_finite(self):
        """step(spin_system,NaN,1,0.1) and step(spin_system,2,Inf,0.1)."""
        with pytest.raises(ValueError) as refusal:
            step(_number_system(), np.nan, 1, 0.1)
        assert str(refusal.value) == 'evolution generator is not finite.'
        with pytest.raises(ValueError) as refusal:
            step(_number_system(), 2, np.inf, 0.1)
        assert str(refusal.value) == 'state descriptor is not finite.'
        with pytest.raises(ValueError) as refusal:
            step(_number_system(), [2, np.nan], 1, 0.1)
        assert str(refusal.value) == 'evolution generator is not finite.'

    def test_a_complex_time_step_and_numpy_numbers_are_still_taken(self):
        for time_step in (0.1, np.float64(0.1), np.float32(0.1), 1, np.int64(1), -0.3j, np.complex128(-0.3j)):
            step(_number_system(), np.diag([1.0, 2.0]), np.array([[1.0], [1.0]]), time_step)

    def test_a_number_state_beside_a_larger_generator_in_liouville_space_is_not_propagated(self):
        """MATLAB adds the number to every element of a matrix there; the port's matrix product refuses the shapes."""
        with pytest.raises(ValueError, match='matmul'):
            step(_number_system(), np.diag([1.0, 2.0]), 1, 0.1)


class TestTheTwoRulesTheHeaderGivesForL:
    """step.m's header: assemble L by hand as H+1i*R+1i*K, and a function handle first of three goes to iserstep."""

    def test_a_relaxation_superoperator_added_as_1j_r_decays_the_state(self):
        """One proton, R1 = 2/s and R2 = 5/s, L = H + 1j*R: after 0.1 s, Lx is exp(-0.5) of itself and Lz exp(-0.2)."""

        # One proton on resonance, relaxing by T1 and T2 alone
        inter = {'zeeman': {'scalar': [0.0]}, 'relaxation': ['t1_t2'], 'r1_rates': [2.0], 'r2_rates': [5.0]}
        inter |= {'rlx_keep': 'labframe', 'equilibrium': 'zero'}
        spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, inter)
        spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
        H, _ = hamiltonian(assume(spin_system, 'nmr'))
        R = relaxation(spin_system)

        # Each normalised state loses amplitude at its own rate, its length whatever the Hamiltonian's residue turns
        for name, rate in (('Lx', 5.0), ('Lz', 2.0)):
            rho = state(spin_system, name, 0).toarray()
            rho = rho / np.linalg.norm(rho)
            stepped = np.asarray(step(spin_system, H + 1j * R, rho, 0.1))
            assert np.real((rho.conj().T @ stepped)[0, 0]) == pytest.approx(np.exp(-rate * 0.1), rel=0, abs=1e-9)
            assert np.linalg.norm(stepped) == pytest.approx(np.exp(-rate * 0.1), rel=0, abs=1e-12)

    def test_a_callable_a_time_and_a_method_go_to_iserstep(self, monkeypatch):
        """step(spin_system, [L(t, rho), t, method], rho, dt) is iserstep's answer to the same four arguments."""

        # A stand-in for iserstep that records what it is handed
        handed = []

        def stand_in(spin_system, L, rho, time_step):
            handed.append((spin_system, L, rho, time_step))
            return 'iserstep answer'

        monkeypatch.setattr(iserstep_module, 'iserstep', stand_in)

        # The state-dependent generator, the current time and the method
        spin_system = _number_system()
        generator = [lambda t, rho: np.eye(2), 0.25, 'LG4']
        rho = np.array([[1.0], [0.0]])
        assert step(spin_system, generator, rho, 1e-3) == 'iserstep answer'
        assert len(handed) == 1
        assert handed[0][0] is spin_system and handed[0][1] is generator and handed[0][2] is rho
        assert handed[0][3] == 1e-3


# --------------------------------------------------------------------------
# step.m indexes rho by the loop variable in both of its loops over a stack: a worker is sent its own members
# --------------------------------------------------------------------------

# The two loops over a stack: the name, the tols.small_matrix that opens it at dimension 4, and the name of its body
_STACK_LOOPS = [
    pytest.param(200, '_bypass_algorithm', id='small-matrix bypass'),
    pytest.param(0, '_step_algorithm', id='commutator series'),
]


def _parfor_spy(monkeypatch, in_process=False):
    """Record the body, the items, the broadcast and the options of every parfor() call step() makes, and run the real
    loop: as step() asked for it, or in this process."""

    real_parfor = step_module.parfor
    calls = []

    def spy(body, items, broadcast=(), **options):
        items = list(items)
        calls.append({'body': body, 'items': items, 'broadcast': broadcast, 'options': dict(options)})
        if in_process:
            options = {**options, 'serial': True}
        return real_parfor(body, items, broadcast, **options)

    monkeypatch.setattr(step_module, 'parfor', spy)
    return calls


def _stack_problem(n_members, dim=4):
    """A Hermitian generator, a stack of Hermitian matrices and a time step. The generator and the leading members
    are the same at every stack length."""

    rng = np.random.default_rng(20261208)
    root = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    stack = []
    for n in range(n_members):
        coherence = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        stack.append(coherence + coherence.conj().T)
    return root + root.conj().T, stack, 0.05


def _wide_sparse_problem(n_members, dim):
    """A sparse tridiagonal Hermitian generator, and a stack of sparse matrices of one population and one coherence
    each, at a dimension the small-matrix bypass does not take."""

    coupling = 0.3 * np.ones(dim - 1)
    generator = sps.diags([coupling, np.linspace(-1.0, 1.0, dim), coupling], [-1, 0, 1], format='csc')
    stack = []
    for n in range(n_members):
        member = sps.lil_matrix((dim, dim))
        member[n, n] = 1.0
        member[n, n + 1] = 0.5
        member[n + 1, n] = 0.5
        stack.append(member.tocsc())
    return generator, stack, 0.25


def _rotated(generator, member, time_step):
    """expm(-1i*L*t)*rho*expm(-1i*L*t)' from scipy's expm, in full storage."""

    generator = generator.toarray() if sps.issparse(generator) else np.asarray(generator)
    member = member.toarray() if sps.issparse(member) else np.asarray(member)
    propagator = sla.expm(-1j * generator * time_step)
    return propagator @ member @ propagator.conj().T


def _assert_same_stack_bytes(answer, reference):
    """Two stacks of the same members to the byte, in the same order, dense or sparse."""

    assert isinstance(answer, list) and isinstance(reference, list) and len(answer) == len(reference)
    for member, reference_member in zip(answer, reference):
        assert type(member) is type(reference_member)
        if sps.issparse(member):
            assert member.shape == reference_member.shape
            for part in ('data', 'indices', 'indptr'):
                assert getattr(member, part).dtype == getattr(reference_member, part).dtype
                assert getattr(member, part).tobytes() == getattr(reference_member, part).tobytes()
        else:
            _assert_same_bytes(member, reference_member)


@pytest.mark.parametrize('small_matrix, body_name', _STACK_LOOPS)
def test_each_member_of_a_stack_is_an_item_and_the_broadcast_holds_no_member(monkeypatch, small_matrix, body_name):
    """Every worker is sent the broadcast, so it holds what every member needs whole: the propagator in the bypass, and
    the spin system, the generator and the timing in the commutator series. A member goes, as its item, to the one
    worker that runs it."""

    # Record the loop's items and broadcast
    calls = _parfor_spy(monkeypatch)
    spin_system = _spin_system(small_matrix=small_matrix)
    generator, stack, time_step = _stack_problem(5)
    answer = step(spin_system, generator, stack, time_step)

    # One loop, over the body of this branch
    assert len(calls) == 1
    call = calls[0]
    assert call['body'] is getattr(step_module, body_name)

    # The items: the members themselves, in the order of the stack
    assert len(call['items']) == len(stack)
    assert all(item is member for item, member in zip(call['items'], stack))

    # The broadcast: no stack and no member of one
    assert not any(isinstance(element, list) for element in call['broadcast'])
    assert not any(element is member for element in call['broadcast'] for member in stack)
    if body_name == '_bypass_algorithm':
        # The propagator alone, the loop not held back by the call, and sixteen members to a task
        assert len(call['broadcast']) == 1
        np.testing.assert_allclose(call['broadcast'][0], sla.expm(-1j * generator * time_step), rtol=0, atol=1e-13)
        assert call['options'] == {'serial': False, 'chunksize': 16}
    else:
        # The spin system, the generator, the time step and one substep, and a short stack run in this process
        assert len(call['broadcast']) == 4
        assert call['broadcast'][0] is spin_system and call['broadcast'][1] is generator
        assert call['broadcast'][2] == time_step and call['broadcast'][3] == 1
        assert call['options'] == {'serial': True}

    # The answer: every member rotated, in the order of the stack
    assert isinstance(answer, list) and len(answer) == len(stack)
    for answer_member, member in zip(answer, stack):
        np.testing.assert_allclose(answer_member, _rotated(generator, member, time_step), rtol=0, atol=1e-12)


@pytest.mark.parametrize('small_matrix, body_name', _STACK_LOOPS)
def test_what_every_worker_is_sent_does_not_grow_with_the_stack(monkeypatch, small_matrix, body_name):
    """Pickled element by element, apart from the spin system, the broadcast of a stack of eight is the bytes of the
    broadcast of a stack of two under the same generator."""

    # Record the loop's broadcast at two stack lengths
    calls = _parfor_spy(monkeypatch)
    spin_system = _spin_system(small_matrix=small_matrix)
    for n_members in (2, 8):
        generator, stack, time_step = _stack_problem(n_members)
        step(spin_system, generator, stack, time_step)
    assert [len(call['items']) for call in calls] == [2, 8]
    sent = [[pickle.dumps(element) for element in call['broadcast'] if element is not spin_system] for call in calls]

    # The same bytes at both lengths, and the members' own bytes do grow
    assert sent[0] == sent[1]
    assert len(pickle.dumps(_stack_problem(8)[1])) > 3 * len(pickle.dumps(_stack_problem(2)[1]))


def test_a_single_matrix_through_the_commutator_series_is_the_one_item(monkeypatch):
    """step.m wraps a matrix into a cell array of one for the loop and strips the cell array afterwards."""

    calls = _parfor_spy(monkeypatch)
    spin_system = _spin_system(small_matrix=0)
    generator, stack, time_step = _stack_problem(1)
    answer = step(spin_system, generator, stack[0], time_step)

    # One item, the matrix itself, and the matrix comes back bare
    assert len(calls) == 1 and len(calls[0]['items']) == 1
    assert calls[0]['items'][0] is stack[0]
    assert not any(isinstance(element, list) for element in calls[0]['broadcast'])
    assert isinstance(answer, np.ndarray)
    np.testing.assert_allclose(answer, _rotated(generator, stack[0], time_step), rtol=0, atol=1e-12)


@pytest.mark.parametrize('storage', ['dense', 'sparse'])
def test_the_body_of_the_bypass_rotates_the_member_it_is_given(storage):
    """rho{n}=P*rho{n}*P': the body takes one member and the propagator, and answers with the similarity transform."""

    generator, stack, time_step = _stack_problem(2)
    member = sps.csc_matrix(stack[1]) if storage == 'sparse' else stack[1]
    propagator = sla.expm(-1j * generator * time_step)
    answer = step_module._bypass_algorithm(member, propagator)
    np.testing.assert_allclose(
        np.asarray(answer), np.einsum('ab,bc,dc->ad', propagator, stack[1], propagator.conj()), rtol=0, atol=1e-13
    )


@pytest.mark.parametrize('storage', ['dense', 'sparse'])
def test_the_body_of_the_commutator_series_rotates_the_member_it_is_given(storage):
    """rho{k}=comm_series(spin_system,L,rho{k},time_step,nsteps): the body takes one member, then the spin system, the
    generator, the time step and the substep count, and answers with the similarity transform under scipy's expm."""

    generator, stack, time_step = _stack_problem(2)
    spin_system = _spin_system(small_matrix=0)
    operands = (sps.csc_matrix(generator), sps.csc_matrix(stack[1])) if storage == 'sparse' else (generator, stack[1])
    for nsteps in (1, 3):
        answer = step_module._step_algorithm(operands[1], spin_system, operands[0], time_step, nsteps)
        answer = answer.toarray() if sps.issparse(answer) else np.asarray(answer)
        np.testing.assert_allclose(answer, _rotated(generator, stack[1], time_step), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    'n_members, dim, held_back',
    [(33, 257, False), (32, 257, True), (33, 256, True)],
    ids=['33 members of dimension 257', '32 members', 'dimension 256'],
)
def test_the_commutator_series_holds_a_short_or_a_small_stack_back(monkeypatch, n_members, dim, held_back):
    """step.m: parfor_makes_sense=(size(rho{1},1)>256)&&(numel(rho)>32)&&..., read from the stack before the loop; the
    members are the items on either side of it."""

    calls = _parfor_spy(monkeypatch, in_process=True)
    spin_system = _spin_system()
    generator, stack, time_step = _wide_sparse_problem(n_members, dim)
    answer = step(spin_system, generator, stack, time_step)

    # The site's condition, and the same items and broadcast whichever way it falls
    assert len(calls) == 1
    call = calls[0]
    assert call['body'] is step_module._step_algorithm
    assert call['options'] == {'serial': held_back}
    assert len(call['items']) == n_members
    assert all(item is member for item, member in zip(call['items'], stack))
    assert call['broadcast'][0] is spin_system and call['broadcast'][1] is generator
    assert call['broadcast'][2:] == (time_step, 1)

    # The first and the last member, against scipy's expm
    for n in (0, n_members - 1):
        np.testing.assert_allclose(answer[n].toarray(), _rotated(generator, stack[n], time_step), rtol=0, atol=1e-12)


def test_a_stack_on_the_device_travels_as_items_on_the_device(monkeypatch):
    """Under a spin system with 'gpu' the bypass uploads the members and exponentiates on the device, so the items and
    the propagator are device arrays; with a stand-in for the device, and the loop run in this process."""

    monkeypatch.setattr('spintropy.kernel.backend._active_backend', _HostRefusingBackend())
    calls = _parfor_spy(monkeypatch, in_process=True)
    spin_system = _spin_system()
    spin_system['sys']['enable'] = ['gpu']
    generator, stack, time_step = _stack_problem(3)
    answer = step(spin_system, generator, stack, time_step)

    # Each item is its member on the device, and the broadcast is the propagator on the device
    assert len(calls) == 1
    call = calls[0]
    assert call['body'] is step_module._bypass_algorithm
    assert len(call['items']) == len(stack)
    assert all(isinstance(item, DeviceArray) and item.array is member for item, member in zip(call['items'], stack))
    assert len(call['broadcast']) == 1 and isinstance(call['broadcast'][0], DeviceArray)
    assert call['options'] == {'serial': False, 'chunksize': 16}

    # The members come back on the device, rotated
    assert isinstance(answer, list) and len(answer) == len(stack)
    for answer_member, member in zip(answer, stack):
        assert isinstance(answer_member, DeviceArray)
        np.testing.assert_allclose(answer_member.array, _rotated(generator, member, time_step), rtol=0, atol=1e-12)


@needs_a_pool
@pytest.mark.parametrize('loop', ['small-matrix bypass', 'small-matrix bypass, sparse members', 'commutator series'])
def test_the_pool_gives_the_in_process_loops_bytes(monkeypatch, loop):
    """A stack whose members travel to the workers as items comes back in the order of the stack, with the bytes the
    same loop gives in this process."""

    # A stack for the loop: 37 small matrices, which the bypass sends as two tasks of sixteen and one of five, or 33
    # sparse ones of dimension 257, which the series takes to the pool one to a task
    spin_system = _spin_system()
    if loop == 'commutator series':
        generator, stack, time_step = _wide_sparse_problem(33, 257)
    else:
        generator, stack, time_step = _stack_problem(37)
    if loop == 'small-matrix bypass, sparse members':
        stack = [sps.csc_matrix(member) for member in stack]

    # Through a pool that this call builds
    parallel_module._shutdown_pool()
    pooled = step(spin_system, generator, stack, time_step)
    assert parallel_module._running_pool_width() is not None

    # In this process
    calls = _parfor_spy(monkeypatch, in_process=True)
    in_process = step(spin_system, generator, stack, time_step)
    assert len(calls) == 1 and calls[0]['options']['serial'] is False
    assert calls[0]['options'].get('chunksize', 1) == (1 if loop == 'commutator series' else 16)
    _assert_same_stack_bytes(pooled, in_process)

    # The first and the last member, against scipy's expm
    for n in (0, len(stack) - 1):
        member = pooled[n].toarray() if sps.issparse(pooled[n]) else pooled[n]
        np.testing.assert_allclose(member, _rotated(generator, stack[n], time_step), rtol=0, atol=1e-12)
