"""
Compare function handle polyadic cores with explicit matrices.
Syntax:

    test_fft_polyadic()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks FFT actions, adjoints, and propagation.

Translated from test_fft_polyadic.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import Opium, Polyadic, cheap_norm, clean_up, fftdiff, fourdif, kronm, num2str, polinfo, step
from spintropy.kernel.overloads.polyadic.allfinite import allfinite as poly_allfinite
from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose as poly_ctranspose
from spintropy.kernel.overloads.polyadic.full import full as poly_full
from spintropy.kernel.overloads.polyadic.inflate import inflate
from spintropy.kernel.overloads.polyadic.isreal import isreal as poly_isreal
from spintropy.kernel.overloads.polyadic.kron import kron as poly_kron
from spintropy.kernel.overloads.polyadic.nnz import nnz as poly_nnz
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.simplify import simplify
from spintropy.kernel.overloads.polyadic.size import size as poly_size
from spintropy.kernel.overloads.polyadic.suffix import suffix
from spintropy.kernel.overloads.polyadic.validate import validate
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_fft_polyadic(capsys: pytest.CaptureFixture[str]) -> None:
    """Function handle cores must agree with explicit Fourier differentiation and exponentiation."""

    # Exercise odd and even grids, including the zero Nyquist convention
    spin_system: dict[str, Any] = {'sys': {}}
    spin_system['sys']['enable'] = []
    for npoints in [1, 2, 3, 8, 9]:
        _, explicit = fourdif(spin_system, npoints, 1)
        core = fft_core(npoints)
        block = np.reshape(np.sin(np.arange(1, 3 * npoints + 1)), (npoints, 3), order='F') + 1j * np.reshape(
            np.cos(np.arange(1, 3 * npoints + 1)), (npoints, 3), order='F'
        )
        implicit = Polyadic([[core, Opium(2, 1)]])
        reference = np.kron(explicit, np.eye(2))
        rhs = np.vstack([block, block])
        test_close(
            'derivative ' + num2str(npoints),
            implicit @ rhs,
            reference @ rhs,
            1e-12,
            1e-12,
            'complex multiple right-hand sides match fourdif',
        )
        test_close(
            'adjoint ' + num2str(npoints),
            poly_ctranspose(implicit) @ rhs,
            reference.conj().T @ rhs,
            1e-12,
            1e-12,
            'the adjoint used in norm estimation is correct',
        )
        test_close(
            'transpose ' + num2str(npoints),
            implicit.T @ rhs,
            reference.T @ rhs,
            1e-12,
            1e-12,
            'non-conjugating transpose has the correct sign',
        )
        test_true(
            'size ' + num2str(npoints),
            local_size(implicit) == [2 * npoints, 2 * npoints],
            'handle cores report their dimensions',
        )

    # A general complex rectangular handle tests dimensions and adjoints
    matrix = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])
    core = {'action': lambda x: matrix @ x, 'adjoint': lambda x: matrix.conj().T @ x, 'dims': list(np.shape(matrix))}
    implicit = Polyadic([[core, Opium(2, 1)]])
    reference = np.kron(matrix, np.eye(2))
    rhs = np.reshape(np.arange(1.0, 13.0), (6, 2), order='F')
    test_close(
        'rectangular action',
        implicit @ rhs,
        reference @ rhs,
        1e-12,
        1e-12,
        'forward block dimensions are honoured',
    )
    test_close(
        'complex adjoint',
        poly_ctranspose(2 * 1j * implicit) @ np.reshape(np.arange(1.0, 9.0), (4, 2), order='F'),
        (2 * 1j * reference).conj().T @ np.reshape(np.arange(1.0, 9.0), (4, 2), order='F'),
        1e-12,
        1e-12,
        'scaling is absorbed by the matrix core and conjugated',
    )
    test_close(
        'complex transpose',
        implicit.T @ np.reshape(np.arange(1.0, 9.0), (4, 2), order='F'),
        reference.T @ np.reshape(np.arange(1.0, 9.0), (4, 2), order='F'),
        1e-12,
        1e-12,
        'transpose does not conjugate complex entries',
    )
    test_close(
        'double transpose',
        (implicit.T).T @ rhs,
        reference @ rhs,
        1e-12,
        1e-12,
        'transposing twice restores the action',
    )
    test_close(
        'implicit composition',
        (poly_ctranspose(implicit) @ implicit) @ rhs,
        reference.conj().T @ reference @ rhs,
        1e-12,
        1e-12,
        'composition buffers actions without multiplying cores',
    )
    test_close(
        'dense left action',
        np.ones((1, 4)) @ implicit,
        np.ones((1, 4)) @ reference,
        1e-12,
        1e-12,
        'dense left multiplication uses the adjoint route',
    )
    test_true(
        'handle structure',
        isinstance(simplify(Polyadic([[core]])), Polyadic),
        'a singleton handle core stays in the polyadic norm-estimation route',
    )

    # Arithmetic must preserve constructor metadata through core reordering
    small = Polyadic([[core]])
    test_close(
        'numeric sum',
        (small + matrix) @ np.ones((3, 1)),
        2 * matrix @ np.ones((3, 1)),
        1e-12,
        1e-12,
        'sum metadata stays aligned',
    )
    test_close(
        'implicit sum',
        (small + small) @ np.ones((3, 1)),
        2 * matrix @ np.ones((3, 1)),
        1e-12,
        1e-12,
        'two implicit terms keep metadata',
    )
    test_close(
        'left Kronecker',
        poly_kron(np.eye(2), small) @ rhs,
        np.kron(np.eye(2), matrix) @ rhs,
        1e-12,
        1e-12,
        'prepending a core keeps metadata',
    )
    test_close(
        'right Kronecker',
        poly_kron(small, np.eye(2)) @ rhs,
        reference @ rhs,
        1e-12,
        1e-12,
        'appending a core keeps metadata',
    )
    test_close(
        'zero scaling',
        (0 * small) @ np.ones((3, 1)),
        np.zeros((2, 1)),
        0,
        0,
        'zero terms and metadata are removed together',
    )
    # DIV: 98e20cfef7598f0c643374
    test_true(
        'ordinary handle',
        callable(small.cores[0][0]),
        'the stored core is an ordinary numerical action',
    )
    validate(small)
    poly_allfinite(small)
    poly_isreal(small)
    poly_nnz(small)

    # Affixes and nested flattening retain the actions and their dimensions
    test_close(
        'scalar prefix',
        prefix(2 * 1j, small) @ np.ones((3, 1)),
        2 * 1j * matrix @ np.ones((3, 1)),
        1e-12,
        1e-12,
        'scalar prefix uses buffered arithmetic',
    )
    test_close(
        'scalar suffix',
        suffix(small, 2 * 1j) @ np.ones((3, 1)),
        2 * 1j * matrix @ np.ones((3, 1)),
        1e-12,
        1e-12,
        'scalar suffix uses buffered arithmetic',
    )
    test_close(
        'nested flattening',
        simplify(Polyadic([[np.eye(2), small]])) @ rhs,
        np.kron(np.eye(2), matrix) @ rhs,
        1e-12,
        1e-12,
        'flattened metadata tracks the cores',
    )

    # Scalar affixes must preserve dimensions, even after zero scaling
    test_true(
        'scalar prefix size',
        local_size(prefix(2 * 1j, small)) == [2, 3],
        'a scalar prefix must preserve both matrix dimensions',
    )
    test_true(
        'scalar suffix size',
        local_size(suffix(small, 2 * 1j)) == [2, 3],
        'a scalar suffix must preserve both matrix dimensions',
    )
    # DIV: 3a4541052c72d7914917e1
    test_true(
        'zero prefix size',
        local_size(simplify(prefix(0, small))) == [2, 3],
        'a zero scalar prefix yields a zero matrix of the original size',
    )
    test_close(
        'prefix after scaling',
        prefix(np.array([[1.0, 2.0]]), prefix(2 * 1j, small)) @ np.ones((3, 1)),
        np.array([[1.0, 2.0]]) @ (2 * 1j * matrix) @ np.ones((3, 1)),
        1e-12,
        1e-12,
        'a subsequent matrix prefix sees the correct row dimension',
    )

    # Explicit inflation must materialise scalar boundary identities
    numeric = Polyadic([[3.0]])
    left = inflate(prefix(2, numeric))
    right = inflate(suffix(numeric, 2))
    # DIV: b54502bb00ac5d8330b6e4
    test_true(
        'scalar prefix inflation',
        _isa(left, 'double') and sps.issparse(left) and left.toarray().item() == 6,
        'a scalar prefix inflates to an explicit sparse matrix',
    )
    # DIV: b54502bb00ac5d8330b6e4
    test_true(
        'scalar suffix inflation',
        _isa(right, 'double') and sps.issparse(right) and right.toarray().item() == 6,
        'a scalar suffix inflates to an explicit sparse matrix',
    )

    # Dimensioned scalar affixes classify their numeric coefficients
    real_poly = Polyadic([[np.array([[1.0, 2.0], [3.0, 4.0]])]])
    test_true(
        'real scalar prefix',
        poly_isreal(prefix(2, real_poly)),
        'a real scalar prefix preserves real numeric data',
    )
    test_true(
        'real scalar suffix',
        poly_isreal(suffix(real_poly, 2)),
        'a real scalar suffix preserves real numeric data',
    )
    test_true(
        'complex scalar prefix',
        not poly_isreal(prefix(2 * 1j, real_poly)),
        'a complex scalar prefix is not classified as real',
    )
    test_true(
        'complex scalar suffix',
        not poly_isreal(suffix(real_poly, 2 * 1j)),
        'a complex scalar suffix is not classified as real',
    )

    # Scalar implicit operators must compose as actions, not as coefficients
    scalar_core = {'action': lambda x: 2 * 1j * x, 'adjoint': lambda x: -2 * 1j * x, 'dims': [1, 1]}
    scalar_poly = Polyadic([[scalar_core]])
    test_close(
        'scalar core composition',
        (scalar_poly @ scalar_poly) @ np.ones((1, 2)),
        -4 * np.ones((1, 2)),
        1e-12,
        1e-12,
        'scalar implicit operands are buffered',
    )
    column = np.array([[1], [2 * 1j]])
    column_core = {'action': lambda x: column @ x, 'adjoint': lambda x: column.conj().T @ x, 'dims': [2, 1]}
    test_close(
        'column scalar composition',
        (Polyadic([[column_core]]) @ scalar_poly) @ np.ones((1, 2)),
        2 * 1j * column @ np.ones((1, 2)),
        1e-12,
        1e-12,
        'rectangular implicit operators compose with scalar implicit operators',
    )

    # The scalar numerical probe used by norm estimation must not scale an object
    test_close(
        'singleton norm',
        cheap_norm(scalar_poly),
        2,
        1e-12,
        1e-12,
        'norm estimation obtains a numeric action for a scalar probe',
    )
    # DIV: db1dfdb30d353e2920c051
    test_close(
        'singleton direct action',
        scalar_poly * 1,
        np.array([[2 * 1j]]),
        1e-12,
        1e-12,
        'mtimes applies a scalar-sized numeric state through the existing product path',
    )

    # Sparse scalar states use the same numerical action as dense scalar states
    # DIV: db1dfdb30d353e2920c051
    test_close(
        'sparse singleton action',
        scalar_poly @ sps.csc_matrix(np.array([[1.0]])),
        np.array([[2 * 1j]]),
        1e-12,
        1e-12,
        'a sparse scalar state evaluates the implicit action',
    )
    test_close(
        'sparse column action',
        Polyadic([[column_core]]) @ sps.csc_matrix(np.array([[2.0]])),
        2 * column,
        1e-12,
        1e-12,
        'a sparse one-element state evaluates a column operator',
    )

    # Rectangular norm probes must also be evaluated as numeric actions
    # KEEP: 8f397c1a4fdaae3796a5b2
    test_close(
        'column implicit norm',
        cheap_norm(Polyadic([[column_core]])),
        np.linalg.norm(column.ravel(order='F'), 1),
        1e-12,
        1e-12,
        'a scalar probe of a column operator is a numerical action',
    )
    row = np.array([[1 + 2j, 3 - 4j]])
    row_core = {'action': lambda x: row @ x, 'adjoint': lambda x: row.conj().T @ x, 'dims': [1, 2]}
    row_est = cheap_norm(Polyadic([[row_core]]))
    test_close(
        'row implicit norm',
        row_est,
        cheap_norm(Polyadic([[row]])),
        1e-12,
        1e-12,
        'implicit and numeric row operators give the same estimate',
    )
    # KEEP: 8f397c1a4fdaae3796a5b2
    test_true(
        'row norm lower bound',
        np.isfinite(row_est) and (row_est > 0) and (row_est <= np.linalg.norm(row.ravel(order='F'), 1) * (1 + 1e-12)),
        'the estimate is finite and respects the lower-bound contract',
    )

    # Diagnostic output must use the represented dimensions, not handle sizes
    # DIV: a54d53e5f88f4593a72eff
    capsys.readouterr()
    polinfo(small, 0, 'implicit')
    diagram = capsys.readouterr().out
    test_true(
        'implicit diagram',
        'handle 1 [2x3]' in diagram,
        'polinfo labels the action with its stored dimensions',
    )

    # Single-precision actions preserve the state precision
    # DIV: 99d42a08b593eff95f4900
    single_rhs = rhs.astype(np.float32)
    observed = implicit @ single_rhs
    test_true(
        'single precision',
        _isa(observed, 'single'),
        'implicit action accumulation follows the input block precision',
    )
    test_close(
        'single precision action',
        _double(observed),
        _double(reference.astype(np.complex64) @ single_rhs),
        1e-5,
        1e-5,
        'single-precision action agrees with the explicit matrix',
    )

    # Direct tensor actions reject malformed construction metadata
    check_rejection(
        'core dimensions rejection',
        lambda: kronm([{'action': lambda x: x, 'dims': 2}], np.ones((2, 1))),
        'dims must be a row of two positive integers',
    )
    check_rejection(
        'missing action rejection',
        lambda: kronm([{'dims': [2, 2]}], np.ones((2, 1))),
        'implicit factors need a function handle action',
    )
    check_rejection(
        'action type rejection',
        lambda: kronm([{'dims': [2, 2], 'action': 'bad'}], np.ones((2, 1))),
        'implicit factors need a function handle action',
    )

    # Explicit materialisation must not open function handle cores
    check_rejection(
        'full rejection',
        lambda: poly_full(implicit),
        'function handle cores cannot be materialised',
    )
    check_rejection(
        'inflate rejection',
        lambda: inflate(implicit),
        'function handle cores cannot be materialised',
    )
    test_close(
        'singleton scaling',
        poly_ctranspose(Polyadic([[core]]) * 2 * 1j) @ np.ones((2, 1)),
        (matrix * 2 * 1j).conj().T @ np.ones((2, 1)),
        1e-12,
        1e-12,
        'singleton implicit cores support scalar multiplication',
    )

    # Build a small Hermitian rotor generator with a noncommuting spin term
    _, explicit = fourdif(spin_system, 9, 1)
    core = fft_core(9)
    spin_term = np.array([[1, 0.3], [0.3, -1]])
    reference = np.kron(np.diag(np.cos(2 * np.pi * np.arange(9) / 9)), spin_term) + 1j * np.kron(explicit, np.eye(2))
    implicit = Polyadic([[np.diag(np.cos(2 * np.pi * np.arange(9) / 9)), spin_term]]) + 1j * Polyadic(
        [[core, Opium(2, 1)]]
    )
    spin_system['sys']['enable'] = []
    spin_system['sys']['disable'] = []
    spin_system['bas'] = {}
    spin_system['bas']['formalism'] = 'zeeman-liouv'
    spin_system['sys']['output'] = 'hush'
    spin_system['tols'] = {}
    spin_system['tols']['prop_chop'] = 1e-12
    spin_system['tols']['dense_matrix'] = 0.5
    spin_system['tols']['small_matrix'] = 200
    rhs = np.reshape(np.sin(np.arange(1, 37)), (18, 2), order='F') + 1j * np.reshape(
        np.cos(np.arange(1, 37)), (18, 2), order='F'
    )
    test_close(
        'Taylor propagation',
        step(spin_system, implicit, rhs, 0.1),
        sla.expm(-1j * reference * 0.1) @ rhs,
        1e-11,
        1e-11,
        'the existing step algorithm handles function handle cores',
    )
    # DIV: db1dfdb30d353e2920c051
    test_close(
        'singleton propagation',
        step(spin_system, scalar_poly, 1, 0.1),
        np.array([[np.exp(0.2)]]),
        1e-12,
        1e-12,
        'a scalar implicit generator propagates a scalar state',
    )
    test_close(
        'cleanup preserves action',
        clean_up(spin_system, implicit, np.finfo(float).eps) @ rhs,
        reference @ rhs,
        1e-12,
        1e-12,
        'cleanup does not touch opaque actions',
    )
    check_rejection(
        'standalone cleanup handle rejection',
        lambda: clean_up(spin_system, np.sin, -1),
        'A must be numeric',
    )


# FFT actions with the first derivative Nyquist convention of fourdif
def fft_core(npoints: int) -> dict[str, Any]:
    """FFT actions with the first derivative Nyquist convention of fourdif."""

    # DIV: 9386b0a19f543ad7a26fc0
    kern = fftdiff(1, npoints, 2 * np.pi / npoints).reshape(-1, 1)
    if npoints % 2 == 0:
        kern[npoints // 2] = 0
    core = {
        'action': lambda x: np.fft.ifft(kern * np.fft.fft(x, axis=0), axis=0),
        'adjoint': lambda x: np.fft.ifft(np.conj(kern) * np.fft.fft(x, axis=0), axis=0),
        'dims': [npoints, npoints],
    }
    return core


# Check that an invalid operation fails with the expected message
def check_rejection(label: str, action: Callable[[], Any], expected: str) -> None:
    """Check that an invalid operation fails with the expected message."""

    # Catch every error class, and match the message text case-sensitively
    rejected = False
    try:
        action()
    except Exception as exception:
        rejected = expected in str(exception)
    test_true(label, rejected, 'the operation must reject the invalid input or request')


# MATLAB's size() of a polyadic or of a matrix
def local_size(value: Any) -> list[int]:
    """The row and column counts of a polyadic or a matrix, as MATLAB's size() dispatches on class."""

    # A polyadic answers through its own method, a matrix through its shape
    if isinstance(value, Polyadic):
        return poly_size(value)
    return [int(extent) for extent in np.shape(value)]


# MATLAB's isa() for its two floating-point classes
def _isa(value: Any, class_name: str) -> bool:
    """Whether a value is of MATLAB's class double or single, real or complex."""

    # MATLAB's class follows the precision, whatever the complexity
    dtypes = {'double': (np.float64, np.complex128), 'single': (np.float32, np.complex64)}
    return getattr(value, 'dtype', None) in dtypes[class_name]


# MATLAB's double() of a floating-point array
def _double(value: np.ndarray) -> np.ndarray:
    """A floating-point array in double precision, real or complex as it was."""

    # The complexity is kept, as MATLAB's double() keeps it
    return np.asarray(value).astype(np.complex128 if np.iscomplexobj(value) else np.float64)
