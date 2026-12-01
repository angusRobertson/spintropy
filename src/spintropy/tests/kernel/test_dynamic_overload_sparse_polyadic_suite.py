"""
Tests dynamic dispatch of sparse, polyadic, and OPIUM overloads. Syntax:

    test_dynamic_overload_sparse_polyadic_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test exercises object-operation dispatch for rcv, polyadic,
and opium objects using small deterministic dense references.

Translated from test_dynamic_overload_sparse_polyadic_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.opium.full import full as opium_full
from spintropy.kernel.overloads.opium.kron import kron as opium_kron
from spintropy.kernel.overloads.opium.size import size as opium_size
from spintropy.kernel.overloads.polyadic.allfinite import allfinite as poly_allfinite
from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose as poly_ctranspose
from spintropy.kernel.overloads.polyadic.full import full as poly_full
from spintropy.kernel.overloads.polyadic.gpuArray import gpu_array as poly_gpu_array
from spintropy.kernel.overloads.polyadic.inflate import inflate
from spintropy.kernel.overloads.polyadic.isempty import isempty
from spintropy.kernel.overloads.polyadic.kron import kron as poly_kron
from spintropy.kernel.overloads.polyadic.minus import minus as poly_minus
from spintropy.kernel.overloads.polyadic.mtimes import mtimes as poly_mtimes
from spintropy.kernel.overloads.polyadic.nnz import nnz as poly_nnz
from spintropy.kernel.overloads.polyadic.plus import plus as poly_plus
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.simplify import simplify
from spintropy.kernel.overloads.polyadic.size import size as poly_size
from spintropy.kernel.overloads.polyadic.suffix import suffix
from spintropy.kernel.overloads.polyadic.validate import validate
from spintropy.kernel.overloads.rcv.ctranspose import ctranspose as rcv_ctranspose
from spintropy.kernel.overloads.rcv.full import full as rcv_full
from spintropy.kernel.overloads.rcv.gather import gather as rcv_gather
from spintropy.kernel.overloads.rcv.gpuArray import gpu_array as rcv_gpu_array
from spintropy.kernel.overloads.rcv.horzcat import horzcat as rcv_horzcat
from spintropy.kernel.overloads.rcv.minus import minus as rcv_minus
from spintropy.kernel.overloads.rcv.mtimes import mtimes as rcv_mtimes
from spintropy.kernel.overloads.rcv.plus import plus as rcv_plus
from spintropy.kernel.overloads.rcv.rcv import Rcv
from spintropy.kernel.overloads.rcv.rdivide import rdivide as rcv_rdivide
from spintropy.kernel.overloads.rcv.size import size as rcv_size
from spintropy.kernel.overloads.rcv.sparse import sparse as rcv_sparse
from spintropy.kernel.overloads.rcv.spy import spy as rcv_spy
from spintropy.kernel.overloads.rcv.times import times as rcv_times
from spintropy.kernel.overloads.rcv.vertcat import vertcat as rcv_vertcat
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_overload_sparse_polyadic_suite():
    """RCV, polyadic, and OPIUM overloads must match explicit dense references on small deterministic objects."""

    # Build deterministic sparse operands
    A = sps.csc_matrix(np.array([[1.0, 0.0, 2.0], [0.0, -3.0, 0.0]]))
    B = sps.csc_matrix(np.array([[0.0, 4.0, -1.0], [5.0, 0.0, 6.0]]))
    ra = Rcv(A)
    rb = Rcv(B)

    # Exercise RCV construction, conversion, and size dispatch
    test_close(
        'rcv sparse conversion',
        rcv_sparse(ra),
        A,
        1e-15,
        1e-15,
        'rcv sparse conversion must reproduce the input matrix',
    )
    test_close(
        'rcv full conversion',
        rcv_full(ra),
        A.toarray(),
        1e-15,
        1e-15,
        'rcv full conversion must reproduce the dense input matrix',
    )
    test_close(
        'rcv size vector',
        np.array(rcv_size(ra), dtype=float),
        np.array(A.shape, dtype=float),
        0,
        0,
        'rcv size must match the source sparse matrix',
    )
    # Size along the first dimension
    # DIV: f6e287e47639ff04b64b05
    test_close(
        'rcv first dimension',
        float(rcv_size(ra, 0)),
        A.shape[0],
        0,
        0,
        'rcv size along the first dimension must match Matlab',
    )

    # Exercise RCV arithmetic dispatch
    test_close(
        'rcv plus rcv', rcv_full(ra + rb), (A + B).toarray(), 1e-15, 1e-15, 'rcv plus must add two RCV sparse matrices'
    )
    test_close(
        'rcv plus sparse',
        rcv_full(ra + B),
        (A + B).toarray(),
        1e-15,
        1e-15,
        'rcv plus must add an RCV sparse matrix and a Matlab sparse matrix',
    )
    test_close(
        'rcv minus',
        rcv_full(ra - rb),
        (A - B).toarray(),
        1e-15,
        1e-15,
        'rcv minus must subtract two RCV sparse matrices',
    )
    # Python has no elementwise-times operator, so times is called directly
    # DIV: 3baddf8d1f01544723af35
    test_close(
        'rcv array times',
        rcv_full(rcv_times(3, ra)),
        (3 * A).toarray(),
        1e-15,
        1e-15,
        'rcv times must scale stored values by a scalar',
    )
    test_close(
        'rcv right mtimes scalar',
        rcv_full(ra * 2),
        (A * 2).toarray(),
        1e-15,
        1e-15,
        'rcv mtimes must scale by a right scalar',
    )
    test_close(
        'rcv left mtimes scalar',
        rcv_full(2 * ra),
        (2 * A).toarray(),
        1e-15,
        1e-15,
        'rcv mtimes must scale by a left scalar',
    )
    test_close(
        'rcv rdivide scalar',
        rcv_full(ra / 2),
        (A / 2).toarray(),
        1e-15,
        1e-15,
        'rcv rdivide must divide stored values by a scalar',
    )

    # Exercise direct RCV method-name dispatch for coverage tracking
    test_close(
        'rcv direct plus',
        rcv_full(rcv_plus(ra, rb)),
        (A + B).toarray(),
        1e-15,
        1e-15,
        'direct plus() must dispatch to the RCV overload',
    )
    test_close(
        'rcv direct minus',
        rcv_full(rcv_minus(ra, rb)),
        (A - B).toarray(),
        1e-15,
        1e-15,
        'direct minus() must dispatch to the RCV overload',
    )
    test_close(
        'rcv direct times',
        rcv_full(rcv_times(3, ra)),
        (3 * A).toarray(),
        1e-15,
        1e-15,
        'direct times() must dispatch to the RCV overload',
    )
    test_close(
        'rcv direct mtimes',
        rcv_full(rcv_mtimes(ra, 2)),
        (A * 2).toarray(),
        1e-15,
        1e-15,
        'direct mtimes() must dispatch to the RCV overload',
    )
    test_close(
        'rcv direct rdivide',
        rcv_full(rcv_rdivide(ra, 2)),
        (A / 2).toarray(),
        1e-15,
        1e-15,
        'direct rdivide() must dispatch to the RCV overload',
    )

    # Exercise RCV matrix product and transposition dispatch
    C = sps.csc_matrix(np.array([[2.0, 0.0], [-1.0, 3.0], [0.0, 4.0]]))
    L = sps.csc_matrix(np.array([[2.0, 0.0], [-1.0, 3.0], [0.0, 4.0]]))
    test_close(
        'rcv mtimes sparse right',
        ra @ C,
        (A @ C).toarray(),
        1e-15,
        1e-15,
        'rcv mtimes must multiply a Matlab sparse matrix on the right',
    )
    test_close(
        'rcv mtimes sparse left',
        L @ ra,
        (L @ A).toarray(),
        1e-15,
        1e-15,
        'rcv mtimes must multiply a Matlab sparse matrix on the left',
    )
    test_close('rcv transpose', rcv_full(ra.T), A.T.toarray(), 1e-15, 1e-15, 'rcv transpose must swap rows and columns')
    complex_rcv = Rcv(A + 1j * B)
    test_close(
        'rcv ctranspose',
        rcv_full(complex_rcv.H),
        (A + 1j * B).conj().T.toarray(),
        1e-15,
        1e-15,
        'rcv ctranspose must conjugate values and swap rows and columns',
    )
    test_close(
        'rcv horizontal concatenation',
        rcv_full(rcv_horzcat(ra, rb)),
        sps.hstack([A, B]).toarray(),
        1e-15,
        1e-15,
        'rcv horzcat must concatenate columns',
    )
    test_close(
        'rcv vertical concatenation',
        rcv_full(rcv_vertcat(ra, rb)),
        sps.vstack([A, B]).toarray(),
        1e-15,
        1e-15,
        'rcv vertcat must concatenate rows',
    )
    test_close(
        'rcv direct ctranspose',
        rcv_full(rcv_ctranspose(complex_rcv)),
        (A + 1j * B).conj().T.toarray(),
        1e-15,
        1e-15,
        'direct ctranspose() must dispatch to the RCV overload',
    )
    test_close(
        'rcv direct horzcat',
        rcv_full(rcv_horzcat(ra, rb)),
        sps.hstack([A, B]).toarray(),
        1e-15,
        1e-15,
        'direct horzcat() must dispatch to the RCV overload',
    )
    test_close(
        'rcv direct vertcat',
        rcv_full(rcv_vertcat(ra, rb)),
        sps.vstack([A, B]).toarray(),
        1e-15,
        1e-15,
        'direct vertcat() must dispatch to the RCV overload',
    )
    test_close(
        'rcv gather cpu no-op',
        rcv_full(rcv_gather(ra)),
        A.toarray(),
        1e-15,
        1e-15,
        'gather on a CPU RCV object must be a no-op',
    )

    # Exercise RCV sparsity plotting dispatch offscreen
    # DIV: 3833688ad74ae557c8c618
    old_visibility = plt.isinteractive()
    plt.ioff()
    try:
        figures_before = len(plt.get_fignums())
        rcv_spy(ra)
        figures_after = len(plt.get_fignums())
        plt.close('all')
    finally:
        matplotlib.interactive(old_visibility)
    test_true(
        'rcv direct spy',
        figures_after >= figures_before + 1,
        'direct spy() must dispatch to the RCV overload and create a figure',
    )

    # Exercise guarded RCV GPU dispatch when a GPU is available
    if local_have_gpu():
        gpu_rcv = rcv_gpu_array(ra)
        if not gpu_rcv.is_gpu:
            raise RuntimeError('FAILED: rcv gpuArray did not mark the object as GPU-resident.')
        cpu_rcv = rcv_gather(gpu_rcv)
        test_close(
            'rcv gpuArray gather round-trip',
            rcv_full(cpu_rcv),
            A.toarray(),
            1e-15,
            1e-15,
            'rcv GPU upload followed by gather must preserve values',
        )

    # Build deterministic polyadic operands
    P = Polyadic(
        [
            [np.array([[1.0, 2.0], [0.0, -1.0]]), np.array([[0.0, 3.0], [4.0, 5.0]])],
            [np.array([[2.0, 0.0], [1.0, 1.0]]), np.array([[-1.0, 2.0], [3.0, 0.0]])],
        ]
    )
    Q = Polyadic([[np.array([[0.0, 1.0], [-2.0, 3.0]]), np.array([[5.0, -1.0], [0.0, 2.0]])]])
    p_ref = np.kron(np.array([[1.0, 2.0], [0.0, -1.0]]), np.array([[0.0, 3.0], [4.0, 5.0]])) + np.kron(
        np.array([[2.0, 0.0], [1.0, 1.0]]), np.array([[-1.0, 2.0], [3.0, 0.0]])
    )
    q_ref = np.kron(np.array([[0.0, 1.0], [-2.0, 3.0]]), np.array([[5.0, -1.0], [0.0, 2.0]]))

    # Exercise polyadic construction, conversion, and structural predicates
    validate(P)
    test_close('polyadic full', poly_full(P), p_ref, 1e-15, 1e-15, 'polyadic full must open the buffered Kronecker sum')
    test_close(
        'polyadic size vector',
        np.array(poly_size(P), dtype=float),
        np.array(p_ref.shape, dtype=float),
        0,
        0,
        'polyadic size must match the opened dense matrix',
    )
    if isempty(P) or (not poly_allfinite(P)) or poly_nnz(P) != 12:
        raise RuntimeError('FAILED: polyadic structural predicates returned unexpected values.')

    # Exercise polyadic arithmetic and Kronecker dispatch
    test_close(
        'polyadic plus',
        poly_full(P + Q),
        p_ref + q_ref,
        1e-15,
        1e-15,
        'polyadic plus must buffer sums without changing values',
    )
    test_close(
        'polyadic minus',
        poly_full(P - Q),
        p_ref - q_ref,
        1e-15,
        1e-15,
        'polyadic minus must buffer signed sums without changing values',
    )
    test_close(
        'polyadic scalar left mtimes',
        poly_full(2 * P),
        2 * p_ref,
        1e-15,
        1e-15,
        'left scalar multiplication must scale a polyadic',
    )
    test_close(
        'polyadic scalar right mtimes',
        poly_full(P * 3),
        3 * p_ref,
        1e-15,
        1e-15,
        'right scalar multiplication must scale a polyadic',
    )
    vec = np.array([[1.0], [-1.0], [2.0], [0.0]])
    test_close(
        'polyadic dense-vector mtimes', P @ vec, p_ref @ vec, 1e-15, 1e-15, 'polyadic mtimes must act on dense vectors'
    )
    test_close(
        'polyadic direct plus',
        poly_full(poly_plus(P, Q)),
        p_ref + q_ref,
        1e-15,
        1e-15,
        'direct plus() must dispatch to the polyadic overload',
    )
    test_close(
        'polyadic direct minus',
        poly_full(poly_minus(P, Q)),
        p_ref - q_ref,
        1e-15,
        1e-15,
        'direct minus() must dispatch to the polyadic overload',
    )
    test_close(
        'polyadic direct mtimes',
        poly_mtimes(P, vec),
        p_ref @ vec,
        1e-15,
        1e-15,
        'direct mtimes() must dispatch to the polyadic overload',
    )
    test_close(
        'polyadic sparse prefix mtimes',
        poly_full(sps.csc_matrix(np.eye(4)) @ P),
        p_ref,
        1e-15,
        1e-15,
        'sparse left multiplication must attach a value-preserving prefix',
    )
    test_close(
        'polyadic sparse suffix mtimes',
        poly_full(P @ sps.csc_matrix(np.eye(4))),
        p_ref,
        1e-15,
        1e-15,
        'sparse right multiplication must attach a value-preserving suffix',
    )
    test_close(
        'polyadic kron right numeric',
        poly_full(poly_kron(P, np.array([[1.0, 2.0], [3.0, 4.0]]))),
        np.kron(p_ref, np.array([[1.0, 2.0], [3.0, 4.0]])),
        1e-15,
        1e-15,
        'polyadic kron with a numeric right operand must match dense kron',
    )
    test_close(
        'polyadic kron left numeric',
        poly_full(poly_kron(np.array([[1.0, 0.0], [0.0, -1.0]]), Q)),
        np.kron(np.array([[1.0, 0.0], [0.0, -1.0]]), q_ref),
        1e-15,
        1e-15,
        'polyadic kron with a numeric left operand must match dense kron',
    )

    # Exercise polyadic transpose, prefix, suffix, simplify, and inflate dispatch
    test_close(
        'polyadic transpose',
        poly_full(P.T),
        p_ref.T,
        1e-15,
        1e-15,
        'polyadic transpose must transpose every represented matrix factor',
    )
    complex_poly = Polyadic([[np.array([[1.0, 1j], [0.0, 2.0]]), np.array([[3.0, 0.0], [-1j, 4.0]])]])
    test_close(
        'polyadic ctranspose',
        poly_full(poly_ctranspose(complex_poly)),
        poly_full(complex_poly).conj().T,
        1e-15,
        1e-15,
        'polyadic ctranspose must conjugate-transpose the represented matrix',
    )
    test_close(
        'polyadic direct ctranspose',
        poly_full(poly_ctranspose(complex_poly)),
        poly_full(complex_poly).conj().T,
        1e-15,
        1e-15,
        'direct ctranspose() must dispatch to the polyadic overload',
    )
    L = sps.csc_matrix(
        np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0], [0.0, 0.0, 0.0, 4.0]])
    )
    R = sps.csc_matrix(
        np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    )
    test_close(
        'polyadic prefix',
        poly_full(prefix(L, P)),
        L @ p_ref,
        1e-15,
        1e-15,
        'polyadic prefix must multiply represented values on the left',
    )
    test_close(
        'polyadic suffix',
        poly_full(suffix(P, R)),
        p_ref @ R,
        1e-15,
        1e-15,
        'polyadic suffix must multiply represented values on the right',
    )
    test_close(
        'polyadic simplify',
        poly_full(simplify(prefix(sps.eye(4), suffix(P, sps.eye(4))))),
        p_ref,
        1e-15,
        1e-15,
        'polyadic simplify must remove identity prefixes and suffixes',
    )
    test_close(
        'polyadic inflate',
        inflate(P),
        p_ref,
        1e-15,
        1e-15,
        'polyadic inflate must produce the opened dense representation',
    )

    # Exercise guarded polyadic GPU dispatch when a GPU is available
    if local_have_gpu():
        gpu_poly = poly_gpu_array(P)
        # gpu_array keeps the data on the host, so there is nothing to gather
        # DIV: 087283e732b37bbd0c8e15
        test_close(
            'polyadic gpuArray full gather',
            poly_full(gpu_poly),
            p_ref,
            1e-15,
            1e-15,
            'polyadic GPU upload followed by full and gather must preserve values',
        )

    # Exercise OPIUM construction, conversion, size, multiplication, and kron
    unit_op = Opium(3, 1)
    scaled_op = Opium(3, 2)
    other_op = Opium(3, -4)
    M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    test_close(
        'opium size vector',
        np.array(opium_size(scaled_op), dtype=float),
        np.array([3.0, 3.0]),
        0,
        0,
        'opium size must report a square matrix of its stored dimension',
    )
    test_close(
        'opium full unit',
        opium_full(unit_op),
        np.eye(3),
        1e-15,
        1e-15,
        'opium full must open a unit OPIUM as an identity matrix',
    )
    # The sparse conversion of an opium is its to_sparse() method
    # DIV: 07a199dbdd4a5ee6faf936
    test_close(
        'opium sparse scaled',
        scaled_op.to_sparse(),
        2 * sps.eye(3),
        1e-15,
        1e-15,
        'opium sparse must include the stored coefficient',
    )
    test_close(
        'opium left scalar mtimes',
        (5 * scaled_op).to_sparse(),
        10 * sps.eye(3),
        1e-15,
        1e-15,
        'left scalar multiplication must scale the OPIUM coefficient',
    )
    test_close(
        'opium right scalar mtimes',
        (scaled_op * 5).to_sparse(),
        10 * sps.eye(3),
        1e-15,
        1e-15,
        'right scalar multiplication must scale the OPIUM coefficient',
    )
    # KEEP: 72eee0474b80a9f2dd9a15
    test_close(
        'opium dense left mtimes',
        M @ scaled_op,
        2 * M,
        1e-15,
        1e-15,
        'dense left multiplication by OPIUM must scale the dense matrix',
    )
    test_close(
        'opium dense right mtimes',
        scaled_op @ M,
        2 * M,
        1e-15,
        1e-15,
        'dense right multiplication by OPIUM must scale the dense matrix',
    )
    test_close(
        'opium opium mtimes',
        (scaled_op @ other_op).to_sparse(),
        -8 * sps.eye(3),
        1e-15,
        1e-15,
        'OPIUM-by-OPIUM multiplication must multiply coefficients',
    )
    test_close(
        'opium kron opium',
        opium_kron(scaled_op, Opium(2, 3)).to_sparse(),
        6 * sps.eye(6),
        1e-15,
        1e-15,
        'OPIUM kron OPIUM must multiply dimensions and coefficients',
    )
    test_close(
        'opium kron numeric right',
        opium_kron(scaled_op, np.array([[1.0, 2.0], [3.0, 4.0]])),
        sps.kron(2 * sps.eye(3), np.array([[1.0, 2.0], [3.0, 4.0]])),
        1e-15,
        1e-15,
        'OPIUM kron numeric must match dense Kronecker expansion',
    )
    if (not scaled_op.allfinite()) or (not scaled_op.isnumeric()) or (not scaled_op.ismatrix()) or scaled_op.nnz() != 1:
        raise RuntimeError('FAILED: opium scalar predicates returned unexpected values.')


def local_have_gpu() -> bool:
    """Return True when a usable GPU is available through CuPy.

    DIV: 2f1559bc99d4b4550918ee
    """

    # Default to no GPU
    answer = False

    # Leave silently when the GPU API is absent
    try:
        import cupy
    except ImportError:
        return answer

    # Try selecting the current GPU
    try:
        if cupy.cuda.runtime.getDeviceCount() > 0:
            cupy.cuda.Device().use()
            answer = True
    except Exception:
        answer = False

    return answer
