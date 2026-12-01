"""Tests for examples/quantum_tech/transmon_frog.py.

transmon_frog.m declares one three-level transmon as a bosonic mode, takes its
drift H from hamiltonian() under the 'cavity' assumption, builds the FROG
initial guess pulse from two Fourier series, omega_x and omega_y, and hands
the guess to fmaxnewton. It discards fmaxnewton's result, so the quantities
both languages name are inputs: the drift, the two quadratures and the guess.
The optimisation is nearly all of the example's cost, so fmaxnewton is
replaced here by a recorder, which returns an array of its own so that an
optimiser output cannot pass for the guess. optimcon is wrapped by a recorder
that keeps the control fields it is handed and then runs the real one. create,
basis, hamiltonian, operator and state run for real.

What is checked is what the example decides for itself:

- what it captures for the parity comparison: one call, under the names the
  MATLAB side records, omega_x, omega_y, H and pulse, and no others. The .m
  has no name for the optimised waveform, so a capture of one could never be
  paired with a MATLAB value;
- that the captured pulse is the guess the optimiser is handed, and that the
  guess is the .m's two Fourier series: omega_x on the odd sine harmonics of
  the gate time and omega_y on the even ones;
- that the captured drift is the one handed to optimcon as control.drifts, and
  that it is the commutation superoperator of the Duffing ladder the .m
  declares, with level n at 2*pi*(n*frq + n*(n-1)/2*anharm) rad/s.

Coverage: SCOPE31-PARTIAL -- what the example captures, the guess it builds and
the drift it takes. The optimisation itself is covered only by the corpus run.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import grape_xy
from spintropy.examples.quantum_tech import transmon_frog as module

# transmon_frog.m: the transmon's rotating-frame frequency and anharmonicity, in Hz
FRQ = 0.5e6
ANHARM = -295.1e6

# transmon_frog.m: the slice count, the gate time, and the two series' Fourier coefficients
NSTEPS = 224
T_G = 112e-9
FA = np.array([-0.6137, -0.0247, 0.0742, 0.0507, 0.0149])
FB = np.array([-0.0106, 0.0334, 0.0579, 0.0140, -0.0416])

# The harmonics each coefficient multiplies: (2n-1)*pi*t/t_g for omega_x and 2n*pi*t/t_g for omega_y, n=1..5
ODD_HARMONICS = np.array([1, 3, 5, 7, 9])
EVEN_HARMONICS = np.array([2, 4, 6, 8, 10])

# The names the MATLAB side captures omega_x, omega_y, H and pulse under
CAPTURE_NAMES = {'omega_x', 'omega_y', 'H', 'pulse'}


def frog_quadratures() -> tuple[np.ndarray, np.ndarray]:
    """The .m's two series, as one matrix of sines per series times its coefficients."""

    # The time grid, then a column of sines per harmonic, weighted by the coefficients
    t = np.linspace(0, T_G, NSTEPS)
    omega_x = np.sin(np.pi * np.outer(t, ODD_HARMONICS) / T_G) @ FA
    omega_y = np.sin(np.pi * np.outer(t, EVEN_HARMONICS) / T_G) @ FB
    return omega_x, omega_y


def dense(matrix) -> np.ndarray:
    """A sparse or dense matrix as a dense array."""
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


@pytest.fixture(scope='module')
def recorded():
    """Run the example once, with optimcon, fmaxnewton and spinach_capture recorded."""

    # What each recorder is handed, and the problem builder the example would have called
    problems: list[dict] = []
    optimisations: list[dict] = []
    captures: list[dict] = []
    real_optimcon = module.optimcon

    # Keep the control fields the example declares, before optimcon absorbs them, then build the real problem
    def recording_optimcon(spin_system, control):
        problems.append(dict(control))
        return real_optimcon(spin_system, control)

    # Keep what the optimiser is handed, and answer with an array of its own
    def recording_fmaxnewton(spin_system, cost_function, guess):
        optimisations.append({'spin_system': spin_system, 'cost_function': cost_function, 'guess': guess})
        return guess + 1.0, {}

    # Keep every capture call's outputs, by name
    def recording_capture(**outputs):
        captures.append(outputs)

    # Run the example once with the recorders in place
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'optimcon', recording_optimcon)
        patch.setattr(module, 'fmaxnewton', recording_fmaxnewton)
        patch.setattr(module, 'spinach_capture', recording_capture)
        module.transmon_frog()

    return problems, optimisations, captures


def test_one_capture_holds_the_names_the_matlab_side_records(recorded):
    """One call of spinach_capture, under omega_x, omega_y, H and pulse and no others."""

    _, _, captures = recorded

    assert len(captures) == 1
    assert set(captures[0]) == CAPTURE_NAMES


def test_the_optimiser_is_run_once_with_grape_xy(recorded):
    """fmaxnewton(spin_system,@grape_xy,pulse), once."""

    _, optimisations, _ = recorded

    assert len(optimisations) == 1
    assert optimisations[0]['cost_function'] is grape_xy


def test_the_captured_pulse_is_the_guess_the_optimiser_is_handed(recorded):
    """pulse is [omega_x; omega_y], the .m's two Fourier series, and the very array fmaxnewton receives."""

    _, optimisations, captures = recorded
    assert len(optimisations) == 1
    assert len(captures) == 1
    outputs = captures[0]
    guess = optimisations[0]['guess']
    omega_x, omega_y = frog_quadratures()

    assert outputs['pulse'] is guess
    assert guess.shape == (2, NSTEPS)
    np.testing.assert_allclose(outputs['omega_x'], omega_x, rtol=0, atol=1e-14)
    np.testing.assert_allclose(outputs['omega_y'], omega_y, rtol=0, atol=1e-14)
    np.testing.assert_allclose(outputs['pulse'], np.vstack([omega_x, omega_y]), rtol=0, atol=1e-14)


def test_the_captured_drift_is_the_duffing_ladder_handed_to_optimcon(recorded):
    """H is control.drifts{1}{1}, the commutation superoperator of the ladder n*frq + n*(n-1)/2*anharm."""

    problems, _, captures = recorded
    assert len(problems) == 1
    assert len(captures) == 1
    drift = captures[0]['H']

    assert len(problems[0]['drifts']) == 1
    assert len(problems[0]['drifts'][0]) == 1
    assert problems[0]['drifts'][0][0] is drift

    # The ladder's energies in rad/s, then kron(1,H)-kron(H.',1) of that diagonal Hamiltonian
    levels = np.arange(3)
    energies = 2 * np.pi * (levels * FRQ + levels * (levels - 1) / 2 * ANHARM)
    ladder = np.diag(energies)
    expected = np.kron(np.eye(3), ladder) - np.kron(ladder.T, np.eye(3))
    np.testing.assert_allclose(dense(drift), expected, rtol=0, atol=1e-12 * np.max(np.abs(expected)))


@pytest.fixture(scope='module')
def optimised_once():
    """Run the example with the real optimiser, cut to one cheap iteration and no plots."""

    # What every capture call records
    captures: list[dict] = []
    real_optimcon = module.optimcon

    # One first-order iteration with no figures, so that the real fmaxnewton runs and moves its iterate
    def one_iteration_optimcon(spin_system, control):
        control = dict(control)
        control['max_iter'] = 1
        control['method'] = 'lbfgs'
        control.pop('plotting', None)
        return real_optimcon(spin_system, control)

    # Keep every capture call's outputs, by name
    def recording_capture(**outputs):
        captures.append(outputs)

    # Run the example once, with the real fmaxnewton and grape_xy
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'optimcon', one_iteration_optimcon)
        patch.setattr(module, 'spinach_capture', recording_capture)
        module.transmon_frog()

    return captures


def test_the_real_optimiser_leaves_the_captured_guess_as_the_m_file_builds_it(optimised_once):
    """MATLAB passes pulse to fmaxnewton by value, so after the optimiser has run the capture still holds the guess."""

    assert len(optimised_once) == 1
    outputs = optimised_once[0]

    assert set(outputs) == CAPTURE_NAMES
    np.testing.assert_allclose(outputs['pulse'], np.vstack(frog_quadratures()), rtol=0, atol=1e-14)


def test_the_captured_drift_has_the_ladder_transition_frequencies_as_its_spectrum(recorded):
    """The eigenvalues of a commutation superoperator are the differences of its Hamiltonian's levels, in any basis."""

    _, _, captures = recorded
    assert len(captures) == 1
    drift = dense(captures[0]['H'])

    # Every E_a - E_b of the three-level Duffing ladder, in rad/s
    levels = np.arange(3)
    energies = 2 * np.pi * (levels * FRQ + levels * (levels - 1) / 2 * ANHARM)
    differences = np.subtract.outer(energies, energies).ravel()

    np.testing.assert_allclose(
        np.sort(np.linalg.eigvals(drift).real), np.sort(differences), rtol=0, atol=1e-9 * np.max(np.abs(differences))
    )
    np.testing.assert_allclose(np.linalg.eigvals(drift).imag, 0, atol=1e-9 * np.max(np.abs(differences)))
