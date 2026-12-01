"""
Performs multiplications involving polyadics. Syntax:

    C = mtimes(A, B)

Parameters:

    A, B  - a Polyadic or a numerical array

Outputs:

       C  - a Polyadic or a numerical array

Translated from @polyadic/mtimes.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/mtimes.m

"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps
import copy
import threading
import threadpoolctl

from spintropy import Opium, is_serial
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu
from spintropy.kernel.utilities.poolsize import _cpu_count

if TYPE_CHECKING:
    from spintropy import Polyadic

# State elements times core terms from which the core terms of a polyadic
# times a full matrix are computed in threads
_THREADED_CORES_MIN_WORK = 15_000_000

# Core terms in flight at once on the threaded path
_THREADED_CORES_WINDOW = 4

# One threaded core product at a time in this process, so that one BLAS call
# runs at a time among the worker threads: a product that finds it taken
# computes its terms in turn
_THREADED_CORES_LOCK = threading.Lock()


def mtimes(
    A: Polyadic | np.ndarray | sps.spmatrix | complex, B: Polyadic | np.ndarray | sps.spmatrix | complex
) -> Polyadic | np.ndarray:
    """Multiply two objects, at least one of which is a polyadic.

    Parameters
    ----------
    A : Polyadic or numeric
        Left operand.
    B : Polyadic or numeric
        Right operand.

    Returns
    -------
    Polyadic or np.ndarray
        The product.
    """
    from spintropy import Polyadic
    from spintropy.kernel.overloads.polyadic.simplify import simplify
    from spintropy.kernel.overloads.polyadic.suffix import suffix
    from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose
    from spintropy import kronm

    # A device operand meets a host polyadic: multiply on the host, and return an array product to the device
    # DIV: cd91675c8f682838281336
    if is_gpu(A) or is_gpu(B):
        product = mtimes(to_cpu(A), to_cpu(B))
        return product if isinstance(product, Polyadic) else to_gpu(product)

    # When A is a number
    # DIV: aa25f8cf9f755c4e423f08
    if not isinstance(A, Polyadic) and _is_numeric(A) and _takes_scalar_branch(A, B, 0):
        # Multiply smallest cores in the B buffer
        A = _scalar_value(A)
        B = copy.deepcopy(B)
        for n in range(len(B.cores)):
            sizes = [_element_size(B.cores[n][k]) for k in range(len(B.cores[n]))]
            smallest_core = int(np.argmin(sizes))
            B.cores[n][smallest_core] = A * B.cores[n][smallest_core]
        return simplify(B)

    # When A is a sparse matrix
    if not isinstance(A, Polyadic) and _is_numeric(A) and sps.issparse(A):
        # Attach as a prefix to B
        B = copy.deepcopy(B)
        B.prefix = [A] + B.prefix
        return simplify(B)

    # When A is a full matrix
    if not isinstance(A, Polyadic) and _is_numeric(A) and not np.isscalar(A):
        # Issue a recursive call: A*B = (B'*A')'
        return _ctranspose_mat(mtimes(ctranspose(B), _ctranspose_mat(A)))

    # When B is a number
    if not isinstance(B, Polyadic) and _is_numeric(B) and _takes_scalar_branch(B, A, 1):
        # Multiply smallest cores in the A buffer
        B = _scalar_value(B)
        A = copy.deepcopy(A)
        for n in range(len(A.cores)):
            sizes = [_element_size(A.cores[n][k]) for k in range(len(A.cores[n]))]
            smallest_core = int(np.argmin(sizes))
            A.cores[n][smallest_core] = A.cores[n][smallest_core] * B
        return simplify(A)

    # When B is a sparse matrix
    if not isinstance(B, Polyadic) and _is_numeric(B) and sps.issparse(B):
        # Attach as a suffix to A
        A = copy.deepcopy(A)
        A.suffix = A.suffix + [B]
        return simplify(A)

    # When B is a full matrix (dense ndarray)
    if not isinstance(B, Polyadic) and _is_numeric(B) and not np.isscalar(B):
        A_copy = copy.deepcopy(A)

        # Multiply by suffixes
        for n in range(len(A_copy.suffix) - 1, -1, -1):
            if sps.issparse(A_copy.suffix[n]):
                B = A_copy.suffix[n].dot(B)
            else:
                B = A_copy.suffix[n] @ B
        if sps.issparse(B):
            B = B.toarray()
        B = np.asarray(B, dtype=complex)

        # Preallocate the core product result
        # DIV: d228d0647dfc9212c2c131
        core_rows = int(np.prod([_get_shape(core)[0] for core in A_copy.cores[0]]))
        if B.ndim == 1:
            C = np.zeros(core_rows, dtype=B.dtype)
        else:
            C = np.zeros((core_rows, B.shape[1]), dtype=B.dtype)

        # Multiply by cores, the terms of a large product in threads
        # DIV: 09aa831aed66d3bdcedea3
        n_threads = _core_thread_count(A_copy.cores, B)
        if (n_threads > 1) and _THREADED_CORES_LOCK.acquire(blocking=False):
            try:
                C = _add_core_terms_threaded(A_copy.cores, B, C, n_threads)
            finally:
                _THREADED_CORES_LOCK.release()
        else:
            for n in range(len(A_copy.cores)):
                C = C + kronm(A_copy.cores[n], B)

        # Multiply by prefixes
        for n in range(len(A_copy.prefix) - 1, -1, -1):
            if sps.issparse(A_copy.prefix[n]):
                C = A_copy.prefix[n].dot(C)
            else:
                C = A_copy.prefix[n] @ C
        if sps.issparse(C):
            C = C.toarray()

        # Cast to real if appropriate
        if np.all(C.imag == 0):
            C = C.real

        return C

    # When both are polyadic
    if isinstance(A, Polyadic) and isinstance(B, Polyadic):
        # Merge threshold and green light flag
        merge_thresh = 1024
        can_proceed = True

        # Does anything get in the way?
        can_proceed = (len(A.suffix) == 0) and can_proceed
        can_proceed = (len(B.prefix) == 0) and can_proceed

        # Are these single-core polyadics?
        can_proceed = (len(A.cores) == 1) and (len(B.cores) == 1) and can_proceed

        # Does the Kronecker product term count match?
        if can_proceed:
            can_proceed = (len(A.cores[0]) == len(B.cores[0])) and can_proceed

        # Deeper check
        if can_proceed:
            # Are all dimensions OK?
            for n in range(len(A.cores[0])):
                # Inner product compatibility check
                a_shape = _get_shape(A.cores[0][n])
                b_shape = _get_shape(B.cores[0][n])
                can_proceed = (a_shape[1] == b_shape[0]) and can_proceed

                # Opia are fine in any case, but matrix dimensions
                # must be moderate for non-opium cores
                if not isinstance(A.cores[0][n], Opium) and not isinstance(B.cores[0][n], Opium):
                    can_proceed = (a_shape[0] <= merge_thresh) and can_proceed
                    can_proceed = (a_shape[1] <= merge_thresh) and can_proceed
                    can_proceed = (b_shape[0] <= merge_thresh) and can_proceed
                    can_proceed = (b_shape[1] <= merge_thresh) and can_proceed

        # Do the deed
        if can_proceed:
            # Term-by-term product of krons
            new_cores = [None] * len(A.cores[0])
            for n in range(len(A.cores[0])):
                new_cores[n] = _mat_multiply(A.cores[0][n], B.cores[0][n])

            C = Polyadic([new_cores])

            # Inherit prefix and suffix
            if len(A.prefix) > 0:
                C.prefix = copy.deepcopy(A.prefix)
            if len(B.suffix) > 0:
                C.suffix = copy.deepcopy(B.suffix)

            # Simplify and return
            return simplify(C)

        else:
            # Place B as a suffix of A
            return simplify(suffix(copy.deepcopy(A), B))

    # Complain and bomb out
    raise ValueError('operands must be either numeric or polyadic objects.')


def _core_thread_count(cores: list, B: np.ndarray) -> int:
    """Threads for the core terms of a polyadic times a full matrix, or zero
    where the terms must be computed in turn."""

    # At least two terms, every factor an array, a SciPy sparse matrix or an opium
    if len(cores) < 2:
        return 0
    for core in cores:
        for factor in core:
            if not (isinstance(factor, (np.ndarray, Opium)) or sps.issparse(factor)):
                return 0

    # Only where the measured work makes the threads pay
    if B.size * len(cores) < _THREADED_CORES_MIN_WORK:
        return 0

    # Never in a pool worker, under SPINTROPY_SERIAL=1, or on one core
    if is_serial():
        return 0
    n_threads = _cpu_count()
    if n_threads < 2:
        return 0

    return min(n_threads, _THREADED_CORES_WINDOW, len(cores))


def _add_core_terms_threaded(cores: list, B: np.ndarray, C: np.ndarray, n_threads: int) -> np.ndarray:
    """C plus the kronm product of every core term with B, the products computed
    in n_threads threads with at most n_threads of them in flight, and added to C
    strictly in term order."""
    from spintropy import kronm

    # The OpenMP thread counts this thread holds, which every worker thread takes
    # up, so that the BLAS runs in each worker at the width of the serial loop
    # KEEP: 9e2721f24500849c65e273
    libraries = threadpoolctl.ThreadpoolController().lib_controllers
    openmp_counts = [(library, library.num_threads) for library in libraries if library.user_api == 'openmp']

    # Dense factors multiply in turn, so that one BLAS call runs at a time
    # KEEP: 861442b466bb525cd18bcb
    dense_lock = threading.Lock()
    cores = [
        [_DenseFactorInTurn(factor, dense_lock) if isinstance(factor, np.ndarray) else factor for factor in core]
        for core in cores
    ]

    # At most n_threads terms in flight, each in a worker thread of this call
    with ThreadPoolExecutor(max_workers=n_threads, initializer=_take_up_counts, initargs=(openmp_counts,)) as executor:
        # The first terms go into flight together
        in_flight = {n: executor.submit(kronm, cores[n], B) for n in range(n_threads)}

        # Each term is added in order, and the next one put in flight
        for n in range(len(cores)):
            C = C + in_flight.pop(n).result()
            if n + n_threads < len(cores):
                in_flight[n + n_threads] = executor.submit(kronm, cores[n + n_threads], B)

    return C


class _DenseFactorInTurn:
    """A dense Kronecker factor of a threaded core product, whose products with a
    matrix are taken one at a time among the product's worker threads."""

    def __init__(self, matrix: np.ndarray, lock: threading.Lock) -> None:
        # The factor, its shape for kronm, and the lock its products share
        self.matrix = matrix
        self.shape = matrix.shape
        self.lock = lock

    def __matmul__(self, other: np.ndarray) -> np.ndarray:
        """The factor times other, once no other dense product of the same call is running."""

        # One BLAS call at a time, in the calling worker thread
        with self.lock:
            return self.matrix @ other


def _take_up_counts(counts: list) -> None:
    """Set each library to the thread count paired with it, as the calling thread
    sees it, where it does not read that count already."""

    # A library that already reads its count is left alone
    for library, count in counts:
        if library.num_threads != count:
            library.set_num_threads(count)


def _is_numeric(obj: object) -> bool:
    """Check if an object is numeric."""
    if isinstance(obj, (np.ndarray, np.generic)):
        return True
    if sps.issparse(obj):
        return True
    if isinstance(obj, (int, float, complex)):
        return True
    return False


def _takes_scalar_branch(x: object, other: object, other_axis: int) -> bool:
    """Return True for a number, or a one-element numeric array that no matrix product with other can take."""

    if np.isscalar(x):
        return True
    if not isinstance(x, np.ndarray) and not sps.issparse(x):
        return False
    if np.prod(x.shape) != 1 or not np.issubdtype(x.dtype, np.number):
        return False
    return x.ndim == 0 or _get_shape(other)[other_axis] != 1


def _scalar_value(x: object) -> object:
    """Return the number that a one-element numeric array holds."""

    if sps.issparse(x):
        return x.toarray().reshape(-1)[0].item()
    if isinstance(x, np.ndarray):
        return x.reshape(-1)[0].item()
    return x


def _element_size(obj: np.ndarray | sps.spmatrix | Polyadic | complex) -> int:
    """Get total number of elements in an object."""
    if hasattr(obj, 'shape'):
        s = obj.shape
        return int(np.prod(s)) if len(s) > 0 else 1
    return 1


def _get_shape(obj: np.ndarray | sps.spmatrix | Polyadic | complex) -> tuple[int, int]:
    """Get shape of a matrix-like object."""
    from spintropy import Polyadic

    if isinstance(obj, Polyadic):
        from spintropy.kernel.overloads.polyadic.size import size as psize

        return tuple(psize(obj))
    if hasattr(obj, 'shape'):
        return obj.shape
    return (1, 1)


def _mat_multiply(a: np.ndarray | sps.spmatrix, b: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Multiply two matrix-like objects."""
    if sps.issparse(a) and sps.issparse(b):
        return a.dot(b)
    if sps.issparse(a):
        return a.dot(b)
    if sps.issparse(b):
        # a @ b by the transpose trick, so that the sparse operand leads the product
        return b.T.dot(a.T).T
    return a @ b


def _ctranspose_mat(obj: np.ndarray | sps.spmatrix | complex) -> np.ndarray | sps.spmatrix | complex:
    """Conjugate-transpose a numeric matrix."""
    if sps.issparse(obj):
        return obj.conj().T
    if isinstance(obj, np.ndarray):
        return obj.conj().T
    return np.conj(obj)
