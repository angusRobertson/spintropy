"""
Tests dynamic pulse utility paths. Syntax:

    test_dynamic_pulse_utilities_deep()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks gradient-pulse dynamics, heterodyne filtering, RLC
response transforms, Bruker pulse-file writing, finite-RF R-sequence
compilation, waveform basis variants, and pulse-shape variants.

Translated from test_dynamic_pulse_utilities_deep.m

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
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import (
    bruker_write,
    carrier,
    grad_pulse,
    grad_sandw,
    heterodyne,
    operator,
    pauli,
    propagator,
    pulse_shape,
    restrans,
    rseq_compiler,
    state,
    wave_basis,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_pulse_utilities_deep(tmp_path_factory: pytest.TempPathFactory) -> None:
    """pulse utilities must produce finite dynamic outputs and match direct small-matrix references."""

    # Build a one-proton Liouville-space spin system with a carrier frequency
    spin_system = local_liouv_system(1.0)
    L = 0 * operator(spin_system, 'Lz', 0)
    rho = state(spin_system, 'Lx', 0)

    # Compare grad_pulse with a direct small-matrix exponential reference
    rho_grad = grad_pulse(spin_system, L, rho, 4.0, 0.12, 1.5e-4, 0.8)
    rho_ref = grad_pulse_ref(spin_system, L, rho, 4.0, 0.12, 1.5e-4, 0.8)
    test_close(
        'grad_pulse direct exponential reference',
        rho_grad,
        rho_ref,
        1e-10,
        1e-10,
        'Edwards single-gradient propagation is the corresponding auxiliary-matrix exponential',
    )
    test_true(
        'grad_pulse non-zero response',
        np.linalg.norm(_full(rho_grad) - _full(rho), 2) > 1e-8,
        'a finite gradient changes transverse magnetisation in the one-spin carrier frame',
    )

    # Compare grad_sandw with a direct small-matrix exponential reference
    pulse_prop = propagator(spin_system, 2 * np.pi * 50 * operator(spin_system, 'Ly', 0), 2.0e-4)
    rho_sandw = grad_sandw(
        spin_system, L, rho, pulse_prop, np.array([3.0, -2.0]), 0.10, np.array([1.0e-4, 1.4e-4]), np.array([0.7, 0.9])
    )
    rho_ref = grad_sandw_ref(
        spin_system, L, rho, pulse_prop, np.array([3.0, -2.0]), 0.10, np.array([1.0e-4, 1.4e-4]), np.array([0.7, 0.9])
    )
    test_close(
        'grad_sandw direct exponential reference',
        rho_sandw,
        rho_ref,
        1e-10,
        1e-10,
        'Edwards gradient-sandwich propagation is the corresponding block auxiliary exponential',
    )
    test_true(
        'grad_sandw non-zero response',
        np.linalg.norm(_full(rho_sandw) - _full(pulse_prop @ rho), 2) > 1e-8,
        'finite sandwich gradients change the propagated transverse magnetisation',
    )

    # Heterodyne a clean wall-clock carrier into the rotating frame
    dt = 1e-4
    freq = 1000
    time_grid = dt * (np.arange(1, 4097) - 1)
    signal = np.cos(2 * np.pi * freq * time_grid)
    X_het, Y_het = heterodyne(dt, signal, freq)
    # DIV: 80629f8d2a7e151adcbbd0
    steady = slice(199, signal.size - 200)
    test_close(
        'heterodyne in-phase mean',
        np.mean(X_het[steady]),
        1,
        5e-2,
        5e-2,
        'mixing a unit cosine with its carrier leaves unit in-phase DC signal after filtering',
    )
    test_close(
        'heterodyne quadrature mean',
        np.mean(Y_het[steady]),
        0,
        5e-2,
        5e-2,
        'a pure cosine has zero quadrature DC component in the rotating frame',
    )
    test_true(
        'heterodyne finite output',
        bool(np.all(np.isfinite(np.concatenate([X_het, Y_het])))),
        'heterodyne output samples must be finite real numbers',
    )

    # Exercise piecewise-constant and piecewise-linear RLC response models
    omega = 2 * np.pi * 800
    Q = 8
    dt_user = 1e-3
    X_pwc, Y_pwc, dt_pwc = restrans(
        np.array([1.0, 2.0, 1.0, 0.0]), np.array([0.0, 0.5, 0.0, -0.5]), dt_user, omega, Q, 'pwc', 2
    )
    X_pwl, Y_pwl, dt_pwl = restrans(
        np.array([1.0, 2.0, 1.0, 0.0, -1.0]), np.array([0.0, 0.5, 0.0, -0.5, 0.0]), dt_user, omega, Q, 'pwl', 2
    )
    X_tsc, Y_tsc, dt_tsc = restrans(
        np.array([1.0, 2.0, 1.0, 0.0, -1.0]), np.array([0.0, 0.5, 0.0, -0.5, 0.0]), dt_user, omega, Q, 'pwl_tsc', 2
    )
    # DIV: 9574bdfbe49c4ff641ba60
    test_true(
        'restrans pwc finite output',
        (X_pwc.ndim == 1)
        and (Y_pwc.ndim == 1)
        and (dt_pwc > 0)
        and bool(np.all(np.isfinite(np.concatenate([X_pwc, Y_pwc])))),
        'piecewise-constant RLC response returns finite column waveforms and a positive time step',
    )
    test_true(
        'restrans pwl finite output',
        (X_pwl.ndim == 1)
        and (Y_pwl.ndim == 1)
        and (dt_pwl > 0)
        and bool(np.all(np.isfinite(np.concatenate([X_pwl, Y_pwl])))),
        'piecewise-linear RLC response returns finite column waveforms and a positive time step',
    )
    test_close(
        'restrans pwl_tsc samples',
        X_tsc + 1j * Y_tsc,
        X_pwl + 1j * Y_pwl,
        1e-12,
        1e-12,
        'time-shift compensation changes the diagnostic time grid but not returned waveform samples',
    )
    test_close(
        'restrans pwl_tsc timestep',
        dt_tsc,
        dt_pwl,
        1e-15,
        1e-15,
        'time-shift compensation leaves the returned waveform time step unchanged',
    )

    # Write a temporary Bruker pulse file and inspect stable JCAMP fields
    # DIV: 15f6ed8b6590264499c2f5
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        # Keep the pulse file under tmp/ at the repository root - the throwaway tier
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        # Fall back to pytest's temporary directory for an installed copy
        scratch_root = tmp_path_factory.mktemp('dynamic_pulse_utilities_deep')
    file_handle, file_name = tempfile.mkstemp(suffix='.txt', dir=scratch_root)
    os.close(file_handle)
    try:
        # Inspect the fields that do not depend on the wall clock
        bruker_write(np.array([1.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]), 2.5e-6, file_name)
        lines = Path(file_name).read_text().splitlines()
        test_true(
            'bruker_write file exists',
            os.path.isfile(file_name),
            'bruker_write must create the requested temporary output file',
        )
        test_true(
            'bruker_write npoints',
            any('##NPOINTS=3' in line for line in lines),
            'the Bruker file declares the number of waveform points',
        )
        test_true(
            'bruker_write shape length',
            any('##$SHAPE_LENGTH=7.5' in line for line in lines),
            'the Bruker file declares the total pulse length in microseconds',
        )
        test_true(
            'bruker_write terminator',
            any(line.strip() == '##END' for line in lines),
            'the Bruker file is terminated by the JCAMP end marker',
        )
    finally:
        # Best-effort deletion of the scratch file, whether or not the checks raised
        local_delete(file_name)

    # Check finite-RF R-sequence compiler branches against direct exponentials
    spin_system_h = local_hilb_system()
    S = pauli(2)
    Sx = S['x']
    Sy = S['y']
    pulse_amp = 7.5
    pulse_dur = 0.03
    # DIV: 398ec50b5a17f6ff79e7dd
    P, T = rseq_compiler(
        spin_system_h,
        np.zeros((2, 2)),
        Sx,
        Sy,
        np.array([0.0, np.pi / 2, 0.0]),
        pulse_amp,
        pulse_dur,
        '180_pulse',
    )
    test_close(
        'rseq_compiler finite index map',
        T,
        np.array([0, 1, 0]),
        1e-15,
        1e-15,
        'finite-RF compilation still reuses propagators for repeated phases',
    )
    test_close(
        'rseq_compiler finite x pulse',
        P[0],
        sla.expm(-1j * pulse_amp * _full(Sx) * pulse_dur),
        1e-14,
        1e-14,
        'a zero-phase finite-RF element exponentiates the X pulse Hamiltonian',
    )
    test_close(
        'rseq_compiler finite y pulse',
        P[1],
        sla.expm(-1j * pulse_amp * _full(Sy) * pulse_dur),
        1e-14,
        1e-14,
        'a pi/2 finite-RF element exponentiates the Y pulse Hamiltonian',
    )
    P, T = rseq_compiler(
        spin_system_h,
        np.zeros((2, 2)),
        Sx,
        Sy,
        np.array([0.0, np.pi / 2]),
        pulse_amp,
        np.array([0.01, 0.02]),
        '90270_pulse',
    )
    test_close(
        'rseq_compiler composite index map',
        T,
        np.array([0, 1]),
        1e-15,
        1e-15,
        'composite finite-RF elements compile the two unique phases separately',
    )
    test_close(
        'rseq_compiler composite x pulse',
        P[0],
        sla.expm(-1j * pulse_amp * _full(Sx) * 0.01),
        1e-14,
        1e-14,
        'the first composite finite-RF pulse uses the first duration',
    )
    test_close(
        'rseq_compiler composite y pulse',
        P[1],
        sla.expm(-1j * pulse_amp * _full(Sy) * 0.02),
        1e-14,
        1e-14,
        'the second composite finite-RF pulse uses the second duration',
    )

    # Check waveform basis variants on a compact odd grid
    basis_types = ['sine_waves', 'cosine_waves', 'legendre']
    for n in range(len(basis_types)):
        # Build and check each supported basis family
        basis_waves = wave_basis(basis_types[n], 3, 17)
        test_close(
            basis_types[n] + ' deep Gram matrix',
            basis_waves.conj().T @ basis_waves,
            np.eye(3),
            1e-12,
            1e-12,
            'supported waveform basis variants return orthonormal columns',
        )
        test_true(
            basis_types[n] + ' deep dimensions',
            basis_waves.shape == (17, 3),
            'basis matrices must have one row per time point and one column per function',
        )

    # Check all supported pulse-shape variants against explicit formulae
    test_close(
        'pulse_shape rectangular deep',
        pulse_shape('rectangular', 5),
        np.ones(5),
        1e-15,
        1e-15,
        'rectangular pulse-shape samples are all unity',
    )
    test_close(
        'pulse_shape sinc3 deep',
        pulse_shape('sinc3', 5),
        np.pi * np.sinc(np.linspace(-3, 3, 5)),
        1e-15,
        1e-15,
        'sinc3 pulse-shape samples follow pi*sinc over [-3,3]',
    )
    test_close(
        'pulse_shape sinc5 deep',
        pulse_shape('sinc5', 5),
        np.pi * np.sinc(np.linspace(-5, 5, 5)),
        1e-15,
        1e-15,
        'sinc5 pulse-shape samples follow pi*sinc over [-5,5]',
    )
    time_grid = np.linspace(-2, 2, 5)
    gauss_ref = np.exp(-(time_grid**2) / 2) / (np.sqrt(2 * np.pi) * np.sqrt(2))
    test_close(
        'pulse_shape gaussian deep',
        pulse_shape('gaussian', 5),
        gauss_ref,
        1e-15,
        1e-15,
        'Gaussian pulse-shape samples follow normpdf(t)/sqrt(2) over [-2,2]',
    )


def local_liouv_system(magnet: int | float | np.integer | np.floating) -> dict:
    """Local quiet one-spin Liouville-space test system."""

    # Specify the spin system
    sys = {}
    sys['magnet'] = magnet
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}

    # Specify a full Liouville basis
    bas = {}
    bas['formalism'] = 'zeeman-liouv'
    bas['approximation'] = 'none'

    # Build the quiet regression-test system
    spin_system = test_spin_system(sys, inter, bas)

    return spin_system


def local_hilb_system() -> dict:
    """Local quiet one-spin Hilbert-space test system."""

    # Specify the spin system
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}

    # Specify a full Hilbert basis
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Build the quiet regression-test system
    spin_system = test_spin_system(sys, inter, bas)

    return spin_system


def grad_pulse_ref(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    g_amp: int | float | np.integer | np.floating,
    s_len: int | float | np.integer | np.floating,
    g_dur: int | float | np.integer | np.floating,
    s_fac: int | float | np.integer | np.floating,
) -> np.ndarray:
    """Direct small-matrix reference for a single gradient pulse."""

    # Build the effective gradient operator
    G = 1e-4 * s_fac * g_amp * s_len * g_dur * carrier(spin_system, 'all') / spin_system['inter']['magnet']

    # Propagate through the single-gradient auxiliary system
    rho = sla.expm(-1j * _full(L) * g_dur) @ _full(rho)
    rho = sla.expm(1j * _full(G) / 2) @ rho
    aux_mat = sps.bmat(
        [[0 * G, 1j * sps.eye(G.shape[0], G.shape[1], format='csc')], [0 * G, G]],
        format='csc',
    )
    aux_rho = sla.expm(-1j * _full(aux_mat)) @ np.concatenate([0 * rho, rho], axis=0)
    rho = aux_rho[: aux_rho.shape[0] // 2, :]

    return rho


def grad_sandw_ref(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    P: np.ndarray | sps.spmatrix,
    g_amps: np.ndarray,
    s_len: int | float | np.integer | np.floating,
    g_durs: np.ndarray,
    s_facs: np.ndarray,
) -> np.ndarray:
    """Direct small-matrix reference for a gradient sandwich."""

    # Build the effective gradient operators
    R = carrier(spin_system, 'all') / spin_system['inter']['magnet']
    G1 = 1e-4 * s_facs[0] * g_amps[0] * s_len * g_durs[0] * R
    G2 = 1e-4 * s_facs[1] * g_amps[1] * s_len * g_durs[1] * R

    # Propagate through the gradient-sandwich auxiliary system
    rho = sla.expm(-1j * _full(L) * g_durs[0]) @ _full(rho)
    rho = sla.expm(1j * _full(G1) / 2) @ rho
    aux_mat = np.block([[-_full(G2), 1j * _full(P)], [0 * _full(G1), _full(G1)]])
    aux_rho = sla.expm(-1j * _full(aux_mat)) @ np.concatenate([0 * rho, rho], axis=0)
    rho = aux_rho[: aux_rho.shape[0] // 2, :]
    rho = sla.expm(-1j * _full(G2) / 2) @ rho
    rho = sla.expm(-1j * _full(L) * g_durs[1]) @ rho

    return rho


def local_delete(file_name: str) -> None:
    """Best-effort temporary file deletion."""

    # Delete the file if it exists
    if os.path.isfile(file_name):
        os.remove(file_name)


def _full(value: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Bring a sparse matrix or an np.matrix to a dense ndarray."""

    # DIV: f5f5ac48d2217604b14a87
    if sps.issparse(value):
        value = value.toarray()

    # np.matrix arises from dense-times-sparse products and keeps its subclass through arithmetic
    return np.asarray(value)
