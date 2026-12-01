"""
Tests small-Hilbert sparse GPU propagation against spin rotation identities.
Syntax:

    test_step_sparse_gpu()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

Actual E8/E8 operators reproduce the ideal hard-pulse fixture. Real and
complex Hermitian generators, promoted and existing GPU input, and matrix
and list states are exercised. GPU checks explicitly skip if unavailable.

Translated from test_step_sparse_gpu.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import operator, state, step
from spintropy.kernel.backend import is_gpu, issparse_any, reset_backend, set_backend, to_cpu, to_gpu
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_step_sparse_gpu() -> None:
    """Sparse GPU storage must not prevent small Hilbert spin rotations."""

    # Build the actual two-electron Hilbert basis without interaction assumptions
    sys: dict[str, Any] = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['E8', 'E8']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [2.002319, 2.002319]}
    bas: dict[str, Any] = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)
    H = operator(spin_system, 'Lx', 'electrons')
    K = operator(spin_system, 'Ly', 'electrons')
    rho = state(spin_system, 'Lz', 'E8')
    if not (sps.issparse(H) and H.shape[0] < spin_system['tols']['small_matrix']):
        raise AssertionError('Assertion failed.')

    # Report unavailable GPU coverage without suppressing production failures
    # DIV: f78579762a39d8a128fe2a
    gpu_ok = _can_use_gpu()
    if not gpu_ok:
        print('SKIP: sparse GPU step checks require a usable GPU and Parallel Computing Toolbox.')

    # Compare both Hermitian generators with independent angular-momentum rotations
    try:
        for n in (1, 2):
            if n == 1:
                L = H
                angle = np.pi / 2
                reference = -K.toarray()
            else:
                L = H + 0.7 * K
                angle = 0.37
                omega = np.sqrt(1 + 0.7**2)
                reference = (
                    np.cos(omega * angle) * rho.toarray() + (np.sin(omega * angle) / omega) * (0.7 * H - K).toarray()
                )
            P = sla.expm(-1j * L.toarray() * angle)
            test_close(
                f'CPU analytic fixture={n}',
                P @ rho.toarray() @ P.conj().T,
                reference,
                1e-11,
                1e-11,
                'independent spin rotations fix the sign and magnitude',
            )
            for k in range(1, 2 + 4 * int(gpu_ok) + 1):
                # DIV: 64c3554088ab94c4c4fc7a
                set_backend('gpu' if k >= 3 else 'cpu')
                spin_system['sys']['enable'] = []
                if k in (3, 4):
                    spin_system['sys']['enable'] = ['gpu']
                generator = L if k % 2 == 1 else L.toarray()
                initial = rho
                if k >= 5:
                    generator = to_gpu(generator)
                    initial = to_gpu(initial)
                for cell_state in (0, 1):
                    if cell_state:
                        state_in = [initial, 2 * initial]
                        refs = [reference, 2 * reference]
                    else:
                        state_in = initial
                        refs = [reference]
                    observed = step(spin_system, generator, state_in, angle)
                    label = f'fixture={n} route={k} cell={cell_state}'
                    if not isinstance(observed, list):
                        observed = [observed]
                    for m in range(len(observed)):
                        test_close(
                            label + ' state ' + str(m + 1),
                            to_cpu(observed[m]),
                            refs[m],
                            1e-11,
                            1e-11,
                            'all storage routes retain the same two-sided spin rotation',
                        )

                # Preserve input values, storage, and device at zero duration
                zero = step(spin_system, generator, initial, 0)
                test_true(
                    f'fixture={n} route={k} zero',
                    _isequaln(zero, initial)
                    and issparse_any(zero) == issparse_any(initial)
                    and is_gpu(zero) == is_gpu(initial),
                    'zero-time propagation returns before GPU or storage conversion',
                )
    finally:
        # Return the process-global arithmetic backend to the interpreter default
        # DIV: 6f6f51203f8e9e49e95b70
        reset_backend()


def _isequaln(first: Any, second: Any) -> bool:
    """Exact equality, NaN equal to NaN, of two matrices each on either device and in either storage."""

    # Bring both to the host
    first = to_cpu(first)
    second = to_cpu(second)

    # Compare the values, whatever each one's storage is
    first = first.toarray() if sps.issparse(first) else np.asarray(first)
    second = second.toarray() if sps.issparse(second) else np.asarray(second)
    return first.shape == second.shape and bool(np.array_equal(first, second, equal_nan=True))


def _can_use_gpu() -> bool:
    """Return True when a usable GPU is available through CuPy."""

    # Default to no GPU
    answer = False

    # Leave quietly when the GPU API is absent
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
