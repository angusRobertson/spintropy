"""
Tests Hilbert shaped-pulse propagators and density-state reuse. Syntax:

    test_hilb_pulse_prop()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

Noncommuting spin-half pulses, constant pulses, and zero durations are
compared with ordered dense exponentials. Both Hilbert step algorithms
are exercised; one-sided wavefunction and Liouville calls are controls.
Dimension-512 sparse and full cases cover the large-matrix CPU and GPU
routes; GPU checks are explicitly skipped when no usable GPU is present.
Sparse GPU methods requiring scalar division are skipped only when that
operation is unavailable; dense GPU coverage remains complete.

Translated from test_hilb_pulse_prop.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import operator, pauli, shaped_pulse_xy
from spintropy.kernel.backend import is_gpu, reset_backend, set_backend
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_hilb_pulse_prop() -> None:
    """Returned propagators must reproduce two-sided density evolution."""

    # Build a quiet spin-half system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Define complex noncommuting generators and two positive density matrices
    ops = pauli(2)
    controls = [ops['x'], ops['y']]
    X, Y, Z = ops['x'].toarray(), ops['y'].toarray(), ops['z'].toarray()
    drift = 2 * np.pi * (35 * Z + 17 * np.eye(2))
    rho = np.eye(2) / 2 + 0.3 * Z + 0.2 * Y
    rho_other = np.eye(2) / 2 - 0.4 * X + 0.1 * Y
    methods = ['expv-pwc', 'expv-pwl', 'expm-pwc', 'expm-pwl', 'evol-pwc', 'evol-pwl']

    # Exercise both small-matrix and commutator-series Hilbert state paths
    for cutoff in [100, 0]:
        spin_system['tols']['small_matrix'] = cutoff
        for fixture in range(1, 4):
            for n in range(len(methods)):
                # Select noncommuting, constant, or zero-duration pulses
                amp_x = 2 * np.pi * np.array([430.0, 150.0, -100.0, 240.0])
                amp_y = 2 * np.pi * np.array([0.0, 220.0, 310.0, -70.0])
                slice_durs = np.array([0.0001, 0.0002, 0.00015])
                if fixture == 2:
                    amp_x[:] = amp_x[0]
                    amp_y[:] = amp_y[0]
                elif fixture == 3:
                    slice_durs[:] = 0
                if methods[n][5:8] == 'pwc':
                    amp_x = amp_x[:3]
                    amp_y = amp_y[:3]

                # Build the ordered reference and all trajectory points
                ref_prop = np.eye(2)
                ref_traj = [None] * 4
                ref_traj[0] = rho
                for k in range(slice_durs.size):
                    H = drift + amp_x[k] * X + amp_y[k] * Y
                    if methods[n][5:8] == 'pwl':
                        right = drift + amp_x[k + 1] * X + amp_y[k + 1] * Y
                        H = (H + right) / 2 + (1j * slice_durs[k] / 6) * (H @ right - right @ H)
                    ref_prop = sla.expm(-1j * H * slice_durs[k]) @ ref_prop
                    ref_traj[k + 1] = ref_prop @ rho @ ref_prop.conj().T

                # Request the state, trajectory, and reusable propagator
                # DIV: fe0a541cc0b3cdae9ada62
                observed, traj, P = shaped_pulse_xy(
                    spin_system,
                    drift,
                    controls,
                    [amp_x, amp_y],
                    slice_durs,
                    rho,
                    methods[n],
                    return_traj=True,
                    return_prop=True,
                )
                label = f'{methods[n]} cutoff={cutoff:g} fixture={fixture}'
                test_close(
                    label + ' operator',
                    P,
                    ref_prop,
                    1e-9,
                    1e-9,
                    'the returned operator is the ordered one-sided product',
                )
                test_close(
                    label + ' state',
                    observed,
                    ref_traj[-1],
                    1e-9,
                    1e-9,
                    'density-state evolution remains two-sided',
                )
                test_close(
                    label + ' reuse',
                    P @ rho @ P.conj().T,
                    observed,
                    1e-9,
                    1e-9,
                    'the returned propagator reproduces the returned density',
                )
                test_close(
                    label + ' unitary',
                    P.conj().T @ P,
                    np.eye(2),
                    1e-9,
                    1e-9,
                    'Hermitian spin Hamiltonians generate unitary propagators',
                )
                test_close(
                    label + ' trace',
                    observed.diagonal().sum(),
                    1,
                    1e-9,
                    1e-9,
                    'unitary evolution preserves density trace',
                )
                test_close(
                    label + ' Hermitian',
                    observed,
                    observed.conj().T,
                    1e-9,
                    1e-9,
                    'unitary evolution preserves density Hermiticity',
                )
                for k in range(len(traj)):
                    test_close(
                        label + ' trajectory ' + str(k + 1),
                        traj[k],
                        ref_traj[k],
                        1e-9,
                        1e-9,
                        'every trajectory point retains the two-sided state action',
                    )

                # Verify output-count invariance and reuse on a different density
                one_out, _, _ = shaped_pulse_xy(
                    spin_system, drift, controls, [amp_x, amp_y], slice_durs, rho, methods[n]
                )
                two_out, two_traj, _ = shaped_pulse_xy(
                    spin_system, drift, controls, [amp_x, amp_y], slice_durs, rho, methods[n], return_traj=True
                )
                other, _, Q = shaped_pulse_xy(
                    spin_system,
                    drift,
                    controls,
                    [amp_x, amp_y],
                    slice_durs,
                    rho_other,
                    methods[n],
                    return_traj=True,
                    return_prop=True,
                )
                test_close(
                    label + ' one output',
                    one_out,
                    observed,
                    0,
                    0,
                    'requesting a propagator does not change the state computation',
                )
                test_close(
                    label + ' two outputs',
                    two_out,
                    two_traj[-1],
                    0,
                    0,
                    'two-output calls retain the final trajectory state',
                )
                test_close(
                    label + ' output count',
                    two_out,
                    observed,
                    0,
                    0,
                    'three-output calls retain the same density-state algorithm',
                )
                test_close(
                    label + ' other density',
                    P @ rho_other @ P.conj().T,
                    other,
                    1e-9,
                    1e-9,
                    'the propagator is reusable on a different initial density',
                )
                test_close(
                    label + ' independent',
                    P,
                    Q,
                    0,
                    0,
                    'the propagator does not depend on the initial density',
                )

    # Preserve the one-sided formalisms across all methods and quadratures
    for formalism in ['zeeman-wavef', 'zeeman-liouv']:
        bas['formalism'] = formalism
        spin_system = test_spin_system(sys, inter, bas)
        # DIV: fbc95fd41d3dfc44ffeaaa
        controls = [operator(spin_system, 'Lx', 0), operator(spin_system, 'Ly', 0)]
        drift = 2 * np.pi * 35 * operator(spin_system, 'Lz', 0)
        initial = np.ones((drift.shape[0], 1)) / np.sqrt(drift.shape[0])
        for n in range(len(methods)):
            # Use a nonzero constant pulse as the unchanged-formalism control
            slice_durs = np.array([0.0001, 0.0002])
            count = 2 + int(methods[n][5:8] == 'pwl')
            amplitudes = [2 * np.pi * 430 * np.ones(count), 2 * np.pi * 170 * np.ones(count)]
            H = drift + 2 * np.pi * 430 * controls[0] + 2 * np.pi * 170 * controls[1]
            ref_prop = sla.expm((-1j * H * np.sum(slice_durs)).toarray())
            observed, _, P = shaped_pulse_xy(
                spin_system,
                drift,
                controls,
                amplitudes,
                slice_durs,
                initial,
                methods[n],
                return_traj=True,
                return_prop=True,
            )
            label = formalism + ' ' + methods[n]
            test_close(
                label + ' operator',
                P,
                ref_prop,
                1e-8,
                1e-8,
                'one-sided formalisms retain their effective propagator',
            )
            test_close(
                label + ' reuse',
                P @ initial,
                observed,
                1e-8,
                1e-8,
                'one-sided formalisms retain state-vector reuse',
            )

    # Report unavailable GPU coverage without suppressing production errors
    # DIV: 14e26b0276f8b1f6201f7b
    gpu_ok = _can_use_gpu()
    if not gpu_ok:
        print('SKIP: dimension-512 GPU checks require a usable GPU and Parallel Computing Toolbox.')

    # Probe the separate CuPy capability required by sparse GPU pulse methods
    sparse_div = True
    if gpu_ok:
        import cupyx.scipy.sparse

        # DIV: 1579268011547330efcd7f
        try:
            _sparse_probe = cupyx.scipy.sparse.csr_matrix(sps.eye(2, format='csr')) / 2
        except NotImplementedError:
            sparse_div = False

    # Lift the noncommuting spin-half fixture above the GPU dispatch threshold
    bas['formalism'] = 'zeeman-hilb'
    spin_system = test_spin_system(sys, inter, bas)
    spin_system['tols']['small_matrix'] = 100
    rho_small = np.eye(2) / 2 + 0.3 * Z + 0.2 * Y
    drift_small = 2 * np.pi * (35 * Z + 17 * np.eye(2))
    try:
        for use_gpu in range(int(gpu_ok) + 1):
            # DIV: d8243d1f89a5cfd9be5dcf
            if use_gpu:
                spin_system['sys']['enable'] = ['gpu']
                set_backend('gpu')
            else:
                spin_system['sys']['enable'] = []
                set_backend('cpu')
            for dense in range(2):
                # Keep sparse and full arithmetic distinct during automatic clean-up
                spin_system['tols']['dense_matrix'] = 1 - dense
                drift = sps.kron(sps.eye(256), drift_small, format='csc')
                controls = [
                    sps.kron(sps.eye(256), ops['x'], format='csc'),
                    sps.kron(sps.eye(256), ops['y'], format='csc'),
                ]
                initial = sps.kron(sps.eye(256), rho_small, format='csc') / 256
                if dense:
                    drift = drift.toarray()
                    initial = initial.toarray()
                    controls = [control.toarray() for control in controls]
                for n in range(len(methods)):
                    # Skip only methods requiring an unavailable sparse GPU operation
                    if use_gpu and (not dense) and (not sparse_div) and (methods[n] not in ['expm-pwc', 'evol-pwc']):
                        print('SKIP: sparse GPU ' + methods[n] + ' requires MATLAB sparse gpuArray scalar division.')
                        continue

                    # Build independent block-exponential references for two pulse slices
                    amp_x = 2 * np.pi * np.array([430.0, 150.0, -100.0])
                    amp_y = 2 * np.pi * np.array([0.0, 220.0, 310.0])
                    slice_durs = np.array([0.0001, 0.0002])
                    if methods[n][5:8] == 'pwc':
                        amp_x = amp_x[:2]
                        amp_y = amp_y[:2]
                    ref_prop = np.eye(2)
                    ref_traj = [None] * 3
                    ref_traj[0] = initial
                    for k in range(slice_durs.size):
                        H = drift_small + amp_x[k] * X + amp_y[k] * Y
                        if methods[n][5:8] == 'pwl':
                            right = drift_small + amp_x[k + 1] * X + amp_y[k + 1] * Y
                            H = (H + right) / 2 + (1j * slice_durs[k] / 6) * (H @ right - right @ H)
                        ref_prop = sla.expm(-1j * H * slice_durs[k]) @ ref_prop
                        ref_traj[k + 1] = (
                            sps.kron(sps.eye(256), ref_prop @ rho_small @ ref_prop.conj().T, format='csc') / 256
                        )
                    ref_prop = sps.kron(sps.eye(256), ref_prop, format='csc')

                    # Exercise the real three-output production call above dimension 500
                    observed, traj, P = shaped_pulse_xy(
                        spin_system,
                        drift,
                        controls,
                        [amp_x, amp_y],
                        slice_durs,
                        initial,
                        methods[n],
                        return_traj=True,
                        return_prop=True,
                    )
                    label = f'dimension=512 gpu={use_gpu} full={dense} {methods[n]}'
                    test_close(
                        label + ' operator',
                        P,
                        ref_prop,
                        1e-9,
                        1e-9,
                        'large-matrix propagation returns the ordered one-sided product',
                    )
                    test_close(
                        label + ' state',
                        observed,
                        ref_traj[-1],
                        1e-9,
                        1e-9,
                        'large-matrix propagation retains two-sided density evolution',
                    )
                    test_close(
                        label + ' reuse',
                        P @ initial @ P.conj().T,
                        observed,
                        1e-9,
                        1e-9,
                        'the returned operator reproduces the returned density',
                    )
                    test_close(
                        label + ' unitary',
                        P.conj().T @ P,
                        sps.eye(512),
                        1e-9,
                        1e-9,
                        'Hermitian generators retain unitary pulse propagators',
                    )
                    test_close(
                        label + ' trace',
                        observed.diagonal().sum(),
                        1,
                        1e-9,
                        1e-9,
                        'the density remains normalised',
                    )
                    test_close(
                        label + ' Hermitian',
                        observed,
                        observed.conj().T,
                        1e-9,
                        1e-9,
                        'the density remains Hermitian',
                    )
                    test_true(
                        label + ' host outputs',
                        (not is_gpu(P)) and (not is_gpu(observed)) and all(not is_gpu(state) for state in traj),
                        'all returned arrays are gathered to host memory',
                    )
                    for k in range(len(traj)):
                        test_close(
                            label + ' trajectory ' + str(k + 1),
                            traj[k],
                            ref_traj[k],
                            1e-9,
                            1e-9,
                            'all trajectory points agree with the block reference',
                        )

                    # Check that requesting the propagator does not change state evolution
                    one_out, _, _ = shaped_pulse_xy(
                        spin_system, drift, controls, [amp_x, amp_y], slice_durs, initial, methods[n]
                    )
                    test_close(
                        label + ' output count',
                        one_out,
                        observed,
                        1e-12,
                        1e-12,
                        'one-output and three-output calls retain the same state algorithm',
                    )
    finally:
        # Return the process-global arithmetic backend to the interpreter default
        # DIV: 71c65f5c1b7a1f7a143fdc
        reset_backend()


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
