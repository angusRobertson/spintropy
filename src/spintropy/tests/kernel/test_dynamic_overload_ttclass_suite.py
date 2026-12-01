"""
Tests dynamic dispatch of tensor-train class overloads. Syntax:

    test_dynamic_overload_ttclass_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test exercises ttclass object operations against exact dense
references on one-core and two-core tensor trains.

Translated from test_dynamic_overload_ttclass_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.save_anyway import save_anyway
from spintropy.kernel.overloads.ttclass.amensolve import amensolve
from spintropy.kernel.overloads.ttclass.amensum import amensum
from spintropy.kernel.overloads.ttclass.clearcoeff import clearcoeff
from spintropy.kernel.overloads.ttclass.conj import conj as tt_conj
from spintropy.kernel.overloads.ttclass.ctranspose import ctranspose
from spintropy.kernel.overloads.ttclass.diag import diag as tt_diag
from spintropy.kernel.overloads.ttclass.dot import dot as tt_dot
from spintropy.kernel.overloads.ttclass.full import full as tt_full
from spintropy.kernel.overloads.ttclass.hdot import hdot
from spintropy.kernel.overloads.ttclass.ismatrix import ismatrix
from spintropy.kernel.overloads.ttclass.isnumeric import isnumeric
from spintropy.kernel.overloads.ttclass.isreal import isreal as tt_isreal
from spintropy.kernel.overloads.ttclass.kron import kron as tt_kron
from spintropy.kernel.overloads.ttclass.mean import mean as tt_mean
from spintropy.kernel.overloads.ttclass.minus import minus
from spintropy.kernel.overloads.ttclass.mldivide import mldivide
from spintropy.kernel.overloads.ttclass.mrdivide import mrdivide
from spintropy.kernel.overloads.ttclass.mtimes import mtimes
from spintropy.kernel.overloads.ttclass.norm import norm as tt_norm
from spintropy.kernel.overloads.ttclass.numel import numel
from spintropy.kernel.overloads.ttclass.pack import pack
from spintropy.kernel.overloads.ttclass.plus import plus
from spintropy.kernel.overloads.ttclass.rand import rand as tt_rand
from spintropy.kernel.overloads.ttclass.ranks import ranks
from spintropy.kernel.overloads.ttclass.rdivide import rdivide
from spintropy.kernel.overloads.ttclass.revert import revert
from spintropy.kernel.overloads.ttclass.shrink import shrink
from spintropy.kernel.overloads.ttclass.size import size as tt_size
from spintropy.kernel.overloads.ttclass.sizes import sizes
from spintropy.kernel.overloads.ttclass.subsref import subsref
from spintropy.kernel.overloads.ttclass.sum import sum as tt_sum
from spintropy.kernel.overloads.ttclass.trace import trace as tt_trace
from spintropy.kernel.overloads.ttclass.transpose import transpose as tt_transpose
from spintropy.kernel.overloads.ttclass.truncate import truncate
from spintropy.kernel.overloads.ttclass.ttort import ttort
from spintropy.kernel.overloads.ttclass.unit_like import unit_like
from spintropy.kernel.overloads.ttclass.vec import vec
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_overload_ttclass_suite(tmp_path_factory: pytest.TempPathFactory) -> None:
    """ttclass overloads must match explicit dense references on small deterministic tensor trains."""

    # Locate a scratch root - this project keeps every throwaway file under
    # tmp/ at the repository root, and pytest's own temporary directory is
    # the fallback for an installed copy that has no repository around it
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        scratch_root = tmp_path_factory.mktemp('dynamic_overload_ttclass_suite')

    # Build one-core tensor trains and dense references
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[0.0, 5.0], [6.0, 1.0]])
    T = TtClass([2.0], [[A]], [0.0])
    U = TtClass([-3.0], [[B]], [0.0])
    t_ref = 2 * A
    u_ref = -3 * B

    # Exercise constructor, full, size, sizes, ranks, numel, and subsref dispatch
    test_close(
        'ttclass full one-core', tt_full(T), t_ref, 1e-15, 1e-15, 'ttclass full must open a one-core tensor train'
    )
    test_close(
        'ttclass size vector',
        np.asarray(tt_size(T), dtype=float),
        np.asarray(t_ref.shape, dtype=float),
        0,
        0,
        'ttclass size must match the dense matrix size',
    )
    # Size along the first dimension
    # DIV: 45125cf9c68e59fcab9c40
    test_close(
        'ttclass first dimension',
        tt_size(T, 0),
        t_ref.shape[0],
        0,
        0,
        'ttclass size along the first dimension must match Matlab',
    )
    # Property-style dispatch has no counterpart, so T.sizes reads sizes(T)
    # DIV: 8839716b3fad0f516bafb3
    test_close(
        'ttclass mode sizes',
        sizes(T),
        np.array([[2.0, 2.0]]),
        0,
        0,
        'ttclass sizes must report one physical row and column mode',
    )
    test_close(
        'ttclass ranks',
        ranks(T),
        np.array([[1.0], [1.0]]),
        0,
        0,
        'ttclass ranks must report unit boundary ranks for a rank-one train',
    )
    test_close(
        'ttclass direct sizes',
        sizes(T),
        np.array([[2.0, 2.0]]),
        0,
        0,
        'direct sizes() must dispatch to the ttclass overload',
    )
    test_close(
        'ttclass direct ranks',
        ranks(T),
        np.array([[1.0], [1.0]]),
        0,
        0,
        'direct ranks() must dispatch to the ttclass overload',
    )
    test_close(
        'ttclass numel',
        numel(T),
        t_ref.size,
        0,
        0,
        'ttclass numel must match the represented matrix element count',
    )
    test_close(
        'ttclass scalar subsref',
        T[1, 0],
        t_ref[1, 0],
        1e-15,
        1e-15,
        'ttclass scalar indexing must match dense indexing',
    )
    # Subscript the second row and first column
    # DIV: 14d8028326d103ce0c9b08
    idx = (1, 0)
    test_close(
        'ttclass direct subsref',
        subsref(T, idx),
        t_ref[1, 0],
        1e-15,
        1e-15,
        'direct subsref() must dispatch to the ttclass overload',
    )
    if (T.ncores != 1) or (T.ntrains != 1) or (not ismatrix(T)) or (not isnumeric(T)) or (not tt_isreal(T)):
        raise RuntimeError('FAILED: ttclass structural predicates returned unexpected values.')

    # Exercise addition, subtraction, scalar multiplication, and scalar division
    test_close(
        'ttclass plus',
        tt_full(T + U),
        t_ref + u_ref,
        1e-15,
        1e-15,
        'ttclass plus must concatenate buffered trains without changing values',
    )
    test_close(
        'ttclass minus',
        tt_full(T - U),
        t_ref - u_ref,
        1e-15,
        1e-15,
        'ttclass minus must concatenate signed buffered trains without changing values',
    )
    test_close(
        'ttclass scalar left mtimes',
        tt_full(4 * T),
        4 * t_ref,
        1e-15,
        1e-15,
        'left scalar multiplication must scale a tensor train',
    )
    test_close(
        'ttclass scalar right mtimes',
        tt_full(T * 4),
        4 * t_ref,
        1e-15,
        1e-15,
        'right scalar multiplication must scale a tensor train',
    )
    # Python routes / to mrdivide(), so rdivide is called directly
    # DIV: e47fae59c8d4882243e4f2
    test_close(
        'ttclass rdivide scalar',
        tt_full(rdivide(T, 2)),
        t_ref / 2,
        1e-15,
        1e-15,
        'element-wise scalar division must scale a tensor train',
    )
    test_close(
        'ttclass mrdivide scalar',
        tt_full(T / 2),
        t_ref / 2,
        1e-15,
        1e-15,
        'matrix scalar division must scale a tensor train',
    )
    test_close(
        'ttclass direct plus',
        tt_full(plus(T, U)),
        t_ref + u_ref,
        1e-15,
        1e-15,
        'direct plus() must dispatch to the ttclass overload',
    )
    test_close(
        'ttclass direct minus',
        tt_full(minus(T, U)),
        t_ref - u_ref,
        1e-15,
        1e-15,
        'direct minus() must dispatch to the ttclass overload',
    )
    test_close(
        'ttclass direct rdivide',
        tt_full(rdivide(T, 2)),
        t_ref / 2,
        1e-15,
        1e-15,
        'direct rdivide() must dispatch to the ttclass overload',
    )
    test_close(
        'ttclass direct mrdivide',
        tt_full(mrdivide(T, 2)),
        t_ref / 2,
        1e-15,
        1e-15,
        'direct mrdivide() must dispatch to the ttclass overload',
    )

    # Exercise matrix, vector, and tensor-train multiplication dispatch
    rhs_vec = np.array([[1.0], [-2.0]])
    test_close(
        'ttclass dense-vector mtimes',
        T @ rhs_vec,
        t_ref @ rhs_vec,
        1e-15,
        1e-15,
        'ttclass mtimes must act on dense vectors',
    )
    test_close(
        'ttclass dense-matrix mtimes',
        T @ np.array([[1.0, 0.0], [0.0, -1.0]]),
        t_ref @ np.array([[1.0, 0.0], [0.0, -1.0]]),
        1e-15,
        1e-15,
        'ttclass mtimes must act on dense matrices',
    )
    test_close(
        'ttclass tensor mtimes',
        tt_full(T @ U),
        t_ref @ u_ref,
        1e-12,
        1e-12,
        'ttclass mtimes must multiply two tensor trains',
    )
    test_close(
        'ttclass direct mtimes',
        tt_full(mtimes(T, U)),
        t_ref @ u_ref,
        1e-12,
        1e-12,
        'direct mtimes() must dispatch to the ttclass overload',
    )
    test_close(
        'ttclass dot product object',
        tt_full(tt_dot(T, U)),
        t_ref.conj().T @ u_ref,
        1e-12,
        1e-12,
        'ttclass dot must dispatch through Hermitian tensor-train multiplication',
    )
    # Both operands are flattened column-major
    # DIV: f21a9e47e5158f6d02936b
    test_close(
        'ttclass Hadamard dot',
        hdot(T, U),
        np.sum(np.conj(t_ref.ravel(order='F')) * u_ref.ravel(order='F')),
        1e-12,
        1e-12,
        'ttclass hdot must match the dense Frobenius inner product',
    )

    # Exercise conjugation, transposition, trace, diagonal, sum, and mean dispatch
    Z = TtClass([1 + 2j], [[np.array([[1.0, 2.0j], [-3.0j, 4.0]])]], [0.0])
    z_ref = tt_full(Z)
    test_close(
        'ttclass conj',
        tt_full(tt_conj(Z)),
        np.conj(z_ref),
        1e-15,
        1e-15,
        'ttclass conj must conjugate all cores and coefficients',
    )
    test_close(
        'ttclass transpose',
        tt_full(tt_transpose(Z)),
        z_ref.T,
        1e-15,
        1e-15,
        'ttclass transpose must swap physical matrix indices',
    )
    test_close(
        'ttclass ctranspose',
        tt_full(ctranspose(Z)),
        z_ref.conj().T,
        1e-15,
        1e-15,
        'ttclass ctranspose must conjugate and swap physical matrix indices',
    )
    test_close(
        'ttclass direct ctranspose',
        tt_full(ctranspose(Z)),
        z_ref.conj().T,
        1e-15,
        1e-15,
        'direct ctranspose() must dispatch to the ttclass overload',
    )
    if tt_isreal(Z):
        raise RuntimeError('FAILED: ttclass isreal returned true for a complex tensor train.')
    test_close('ttclass trace', tt_trace(T), np.trace(t_ref), 1e-15, 1e-15, 'ttclass trace must match the dense trace')
    # The diagonal of a train is a column, so the reference is reshaped
    # DIV: 30ace59e16144d859fc30e
    test_close(
        'ttclass diag matrix to vector',
        tt_full(tt_diag(T)),
        np.diag(t_ref).reshape(-1, 1),
        1e-15,
        1e-15,
        'ttclass diag must extract the represented matrix diagonal',
    )
    tt_vec = TtClass([1.0], [[np.array([[2.0], [5.0]])]], [0.0])
    test_close(
        'ttclass diag vector to matrix',
        tt_full(tt_diag(tt_vec)),
        np.diag(np.array([2.0, 5.0])),
        1e-15,
        1e-15,
        'ttclass diag must build a diagonal tensor-train matrix from a vector',
    )
    test_close(
        'ttclass sum dim one',
        tt_full(tt_sum(T, 0)),
        np.sum(t_ref, axis=0, keepdims=True),
        1e-15,
        1e-15,
        'ttclass sum along rows must match dense summation',
    )
    test_close(
        'ttclass sum dim two',
        tt_full(tt_sum(T, 1)),
        np.sum(t_ref, axis=1, keepdims=True),
        1e-15,
        1e-15,
        'ttclass sum along columns must match dense summation',
    )
    test_close(
        'ttclass mean dim one',
        tt_full(tt_mean(T, 0)),
        np.mean(t_ref, axis=0, keepdims=True),
        1e-15,
        1e-15,
        'ttclass mean along rows must match dense means',
    )
    test_close(
        'ttclass mean dim two',
        tt_full(tt_mean(T, 1)),
        np.mean(t_ref, axis=1, keepdims=True),
        1e-15,
        1e-15,
        'ttclass mean along columns must match dense means',
    )

    # Exercise coefficient clearing, packing, orthogonalisation, truncation, and shrinkage
    cleared = clearcoeff(T)
    test_close(
        'ttclass clearcoeff value',
        tt_full(cleared),
        t_ref,
        1e-15,
        1e-15,
        'clearcoeff must preserve the represented matrix',
    )
    # The coefficient buffer is a one-element array
    # DIV: ec5586d0b8682e7d46dcbe
    test_close(
        'ttclass clearcoeff coefficient',
        cleared.coeff,
        np.array([1.0]),
        1e-15,
        1e-15,
        'clearcoeff must absorb the physical coefficient into the core',
    )
    packed = pack(T + U)
    test_close(
        'ttclass pack',
        tt_full(packed),
        t_ref + u_ref,
        1e-12,
        1e-12,
        'pack must absorb the addition buffer without changing values',
    )
    ortho, _ = ttort(T, +1)
    test_close('ttclass ttort value', tt_full(ortho), t_ref, 1e-12, 1e-12, 'ttort must preserve the represented value')
    # The log-norm output is requested by keyword
    # DIV: 2e835ee99b5f9b9c59678a
    normalised, lognrm = ttort(T, +1, compute_lognrm=True)
    test_close(
        'ttclass ttort logarithmic norm',
        np.exp(lognrm) * tt_full(normalised),
        t_ref,
        1e-12,
        1e-12,
        'ttort with a log-norm output must preserve values after rescaling',
    )
    if not np.all(np.isfinite(lognrm)):
        raise RuntimeError('FAILED: ttclass ttort returned a non-finite log norm.')
    truncated = truncate(ortho)
    test_close(
        'ttclass truncate value',
        tt_full(truncated),
        t_ref,
        1e-12,
        1e-12,
        'truncate must preserve an exactly representable one-core train',
    )
    shrunk = shrink(T + U)
    test_close(
        'ttclass shrink value',
        tt_full(shrunk),
        t_ref + u_ref,
        1e-12,
        1e-12,
        'shrink must compress a one-core buffered sum without changing values',
    )
    test_close(
        'ttclass Frobenius norm',
        tt_norm(T, 'fro'),
        np.linalg.norm(t_ref, 'fro'),
        1e-12,
        1e-12,
        'ttclass Frobenius norm must match the dense Frobenius norm',
    )

    # Exercise direct AMEn summation and isolated SPMD-save wrapper dispatch
    sum_opts = {'max_swp': 10, 'init_guess_rank': 1, 'enrichment_rank': 0, 'verb': 0}
    sum_train = TtClass([2.0], [[np.array([[1.0]])], [np.array([[1.0]])]], [0.0]) + TtClass(
        [3.0], [[np.array([[1.0]])], [np.array([[1.0]])]], [0.0]
    )
    summed = amensum(sum_train, 1e-12, sum_opts)
    # full() of an all-singleton train is a 1x1 array rather than a bare scalar
    # DIV: 20b0e5c434ae986b7a90ca
    test_close(
        'ttclass direct amensum',
        tt_full(summed),
        np.array([[5.0]]),
        1e-12,
        1e-12,
        'direct amensum() must compress a buffered two-core scalar sum',
    )
    # The scratch file goes under the scratch root located above
    # DIV: ddf2626d9e2b2e5ccfeeed
    save_handle, save_file = tempfile.mkstemp(suffix='.npz', dir=scratch_root)
    os.close(save_handle)
    save_anyway(save_file, t_ref)
    with np.load(save_file) as saved_data:
        saved_variable = saved_data['variable']
    os.remove(save_file)
    test_close(
        'save_anyway round trip',
        saved_variable,
        t_ref,
        1e-15,
        1e-15,
        'save_anyway() must write the supplied variable under the documented name',
    )

    # Exercise unit_like, rand, kron, and vec on object instances
    test_close(
        'ttclass unit_like',
        tt_full(unit_like(T)),
        np.eye(2),
        1e-15,
        1e-15,
        'unit_like must build an identity tensor train with matching topology',
    )
    # Seed numpy's global generator; the checks below do not depend on the stream
    # DIV: 431faae5c215bce093ccae
    np.random.seed(20240512)
    rand_train = tt_rand(TtClass([1.0], [[A], [B]], [0.0]), 2)
    if (
        (not isinstance(rand_train, TtClass))
        or bool(np.any(ranks(rand_train) != np.array([[1], [2], [1]])))
        or (not bool(np.all(np.isfinite(tt_full(rand_train)))))
    ):
        raise RuntimeError('FAILED: ttclass rand did not produce a finite rank-two tensor train.')
    test_close(
        'ttclass kron one-core',
        tt_full(tt_kron(T, U)),
        np.kron(t_ref, u_ref),
        1e-12,
        1e-12,
        'one-core ttclass kron must match dense Kronecker multiplication',
    )
    test_close(
        'ttclass vec one-core',
        tt_full(vec(T)),
        t_ref.reshape(-1, 1, order='F'),
        1e-15,
        1e-15,
        'one-core ttclass vec must match dense column vectorisation',
    )

    # Exercise two-core full, multiplication, vectorisation, and bit-reversal paths
    C = np.array([[2.0, -1.0], [0.0, 3.0]])
    D = np.array([[1.0, 0.0], [0.0, -2.0]])
    T2 = TtClass([2.0], [[A], [B]], [0.0])
    U2 = TtClass([-1.0], [[C], [D]], [0.0])
    two_ref = 2 * np.kron(A, B)
    u_two_ref = -np.kron(C, D)
    test_close(
        'ttclass full two-core',
        tt_full(T2),
        two_ref,
        1e-15,
        1e-15,
        'ttclass full must open a two-core tensor train',
    )
    test_close(
        'ttclass two-core mtimes',
        tt_full(T2 @ U2),
        two_ref @ u_two_ref,
        1e-10,
        1e-10,
        'ttclass multiplication must handle two-core tensor trains',
    )
    test_close(
        'ttclass vec two-core',
        tt_full(vec(T2)),
        2 * np.kron(A.reshape(-1, 1, order='F'), B.reshape(-1, 1, order='F')),
        1e-15,
        1e-15,
        'two-core ttclass vec must follow tensor-train Kronecker vectorisation order',
    )
    test_close(
        'ttclass revert two-core',
        tt_full(revert(T2)),
        2 * np.kron(B, A),
        1e-15,
        1e-15,
        'ttclass revert must reverse the tensor-train core order',
    )

    # Exercise AMEn solve on the smallest deterministic tensor train system
    lhs = TtClass([2.0], [[np.array([[1.0]])]], [0.0])
    rhs = TtClass([6.0], [[np.array([[1.0]])]], [0.0])
    init = TtClass([1.0], [[np.array([[1.0]])]], [0.0])
    opts = {'nswp': 2, 'verb': 0, 'enrichment_rank': 0, 'max_full_size': 10}
    solution = amensolve(lhs, rhs, 1e-12, opts, init)
    test_close(
        'ttclass amensolve scalar system',
        tt_full(solution),
        np.array([[3.0]]),
        1e-10,
        1e-10,
        'AMEn solve must recover the exact scalar solution for a one-core system',
    )
    # A grumble that never fires leaves the FAILED text in the caught message
    # DIV: 7963ddca4c98049f8fa827
    try:
        mldivide(T, 3)
        error_message = 'FAILED: direct mldivide() accepted a non-tensor right-hand side.'
    except Exception as err:
        error_message = str(err)
    test_true(
        'ttclass direct mldivide grumbler',
        'both arguments should be tensor trains' in error_message,
        'direct mldivide() must reject non-tensor right-hand sides',
    )
