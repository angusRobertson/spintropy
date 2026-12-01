"""Contract tests for examples/quantum_tech/two_transmons_RL.py.

The example ends in a GRAPE optimisation over five power levels and a 5x5
offset grid, which runs for hours, so these tests replace the optimiser with
a recorder and check what the example hands to it. Everything before that
call runs for real: create, basis, the declared-mode drift, the control
operators, the states and optimcon. A second recorder wraps optimcon and
keeps the control structure the example passes in, because optimcon moves
the drifts and the control operators off spin_system['control'] before the
optimiser sees them.

The load-bearing claims:

- the optimiser is called once, with grape_xy and a two-channel guess of
  300 slices, and optimcon is called once, with two control operators;
- the iteration limit is the 5 that the last version of the .m sets, not the
  300 of the version before it, both in the control structure and in what
  optimcon hands the optimiser;
- the drift that hamiltonian() builds from the declared modes under the
  cavity assumption is the hand-assembled Duffing Hamiltonian that the
  earlier version of the .m wrote out term by term, so following the last
  version changed no physics. A positive control shows that the comparison
  can fail: leaving out the exchange coupling moves the drift by far more
  than the tolerance.

Three more claims are checked against references built here, not taken
from the code under test:

- the optimiser the example calls stops after five iterations. The real
  fmaxnewton gets the spin system and the guess the example built, with a
  cheap objective in place of grape_xy: f(x) = -sum(exp(-x)), whose Newton
  direction is a vector of ones, whose unit step passes the line search
  under its default constants (sufficient increase 1e-2, curvature 0.9) and
  whose gradient never vanishes, so only the iteration limit can stop it.
  The objective refuses a sixth Hessian, so a limit above five fails at
  once instead of running;
- the drift's eigenvalues are every difference of two energies of the
  two-transmon Duffing Hamiltonian, which is what the eigenvalues of a
  commutation superoperator must be. The Hamiltonian is built here from
  numpy ladder operators of three-level transmons and the frequencies,
  anharmonicities and exchange coupling that the .m declares, so neither
  operator() nor hamiltonian() is used for the reference;
- the spin system that the optimiser receives declares those modes: the
  Hamiltonian of its declared interactions under the cavity assumption has
  the same eigenvalues. A spin system created with no declared
  interactions, as the earlier version of the .m created it, fails this.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import issparse
from scipy.sparse.linalg import norm as spnorm

from spintropy import GrapeOutputs, assume, basis, create, fmaxnewton, grape_xy, hamiltonian, operator, optimcon
from spintropy.examples.quantum_tech import two_transmons_RL as example_module

# Relative Frobenius tolerance between two assemblies of one drift
DRIFT_RTOL = 1e-12

# Iteration limit that the last version of the .m sets
LAST_VERSION_MAX_ITER = 5

# Exchange coupling between the two transmons that the .m declares, in Hz
EXCHANGE_HZ = 2.2e6

# Tolerance on each Bohr frequency, relative to the largest one
SPECTRUM_RTOL = 1e-9


@pytest.fixture
def example_calls(monkeypatch):
    """Run the example with optimcon recorded and fmaxnewton replaced by a recorder."""

    # Record each optimcon call, then run the real one
    optimcon_calls = []

    def recording_optimcon(spin_system, control):
        optimcon_calls.append(control)
        return optimcon(spin_system, control)

    # Record each optimiser call instead of optimising
    optimiser_calls = []

    def recording_optimiser(spin_system, cost_function, guess):
        optimiser_calls.append((spin_system, cost_function, guess))

    # Run the example against the recorders
    monkeypatch.setattr(example_module, 'optimcon', recording_optimcon)
    monkeypatch.setattr(example_module, 'fmaxnewton', recording_optimiser)
    example_module.two_transmons_RL()

    # The example sets up and optimises exactly once
    assert len(optimcon_calls) == 1
    assert len(optimiser_calls) == 1
    return optimcon_calls[0], optimiser_calls[0]


def hand_assembled_drift():
    """The drift as the earlier version of the .m built it, term by term."""

    # Two three-level transmons with no declared interactions
    spin_system = create({'magnet': 0, 'isotopes': ['T3', 'T3']}, {})
    spin_system = basis(spin_system, {'formalism': 'zeeman-liouv', 'approximation': 'none'})

    # Detunings, anharmonicities and exchange coupling in rad/s
    deltas = 2 * np.pi * np.array([-86.6e6, 0.0])
    alphas = 2 * np.pi * np.array([-310.5e6, -313.9e6])
    exchange = 2 * np.pi * 2.2e6

    # Number, Duffing and flip-flop terms
    energy_terms = deltas[0] * operator(spin_system, 'N', 0) + deltas[1] * operator(spin_system, 'N', 1)
    duffing_terms = (alphas[0] / 2) * operator(spin_system, 'CCAA', 0) + (alphas[1] / 2) * operator(
        spin_system, 'CCAA', 1
    )
    flip_flop = operator(spin_system, ['C', 'A'], [0, 1]) + operator(spin_system, ['A', 'C'], [0, 1])
    return energy_terms + duffing_terms, exchange * flip_flop


def test_the_optimiser_gets_grape_xy_and_a_two_channel_guess(example_calls):
    control, (_, cost_function, guess) = example_calls
    assert cost_function is grape_xy
    assert np.shape(guess) == (2, 300)
    assert len(control['operators']) == 2


def test_the_iteration_limit_is_five(example_calls):
    control, (spin_system, _, _) = example_calls
    assert control['max_iter'] == 5
    assert spin_system['control']['max_iter'] == 5


def test_the_declared_mode_drift_is_the_hand_assembled_duffing_hamiltonian(example_calls):
    control, _ = example_calls

    # One time-independent drift
    drifts = control['drifts']
    assert len(drifts) == 1
    assert len(drifts[0]) == 1
    example_drift = drifts[0][0]

    # The same Hamiltonian, assembled by hand
    uncoupled_part, exchange_part = hand_assembled_drift()
    reference_drift = uncoupled_part + exchange_part
    assert example_drift.shape == reference_drift.shape == (81, 81)
    reference_norm = spnorm(reference_drift, 'fro')
    assert spnorm(example_drift - reference_drift, 'fro') <= DRIFT_RTOL * reference_norm

    # Positive control: dropping the exchange coupling is detected
    assert spnorm(example_drift - uncoupled_part, 'fro') > 1e6 * DRIFT_RTOL * reference_norm


def duffing_bohr_frequencies(exchange_hz):
    """Every energy difference of the two-transmon Duffing Hamiltonian, built in numpy, in rad/s."""

    # Ladder operators of one three-level transmon
    creation = np.diag(np.sqrt([1.0, 2.0]), k=-1)
    annihilation = creation.T
    identity = np.eye(3)

    # The same operators on each transmon of the pair
    creation_one = np.kron(creation, identity)
    creation_two = np.kron(identity, creation)
    annihilation_one = np.kron(annihilation, identity)
    annihilation_two = np.kron(identity, annihilation)

    # Rotating frame frequencies, anharmonicities and exchange coupling of the .m, in rad/s
    frequencies = 2 * np.pi * np.array([-86.6e6, 0.0])
    anharmonicities = 2 * np.pi * np.array([-310.5e6, -313.9e6])
    exchange = 2 * np.pi * exchange_hz

    # Number, Duffing and flip-flop terms
    hilbert_hamiltonian = (
        frequencies[0] * creation_one @ annihilation_one
        + frequencies[1] * creation_two @ annihilation_two
        + (anharmonicities[0] / 2) * creation_one @ creation_one @ annihilation_one @ annihilation_one
        + (anharmonicities[1] / 2) * creation_two @ creation_two @ annihilation_two @ annihilation_two
        + exchange * (creation_one @ annihilation_two + annihilation_one @ creation_two)
    )

    # A commutation superoperator's eigenvalues are all differences of two energies
    energies = np.linalg.eigvalsh(hilbert_hamiltonian)
    return np.sort(np.subtract.outer(energies, energies).ravel())


def assert_bohr_spectrum(superoperator, bohr_frequencies):
    """Assert that a Liouville space generator has exactly the given eigenvalues."""

    # Eigenvalues of the generator, dense at this size
    dense_superoperator = superoperator.toarray() if issparse(superoperator) else np.asarray(superoperator)
    eigenvalues = np.linalg.eigvals(dense_superoperator)

    # Real, and equal to the Bohr frequencies one for one
    tolerance = SPECTRUM_RTOL * np.max(np.abs(bohr_frequencies))
    assert np.max(np.abs(eigenvalues.imag)) <= tolerance
    np.testing.assert_allclose(np.sort(eigenvalues.real), bohr_frequencies, rtol=0, atol=tolerance)


def test_the_real_optimiser_stops_after_five_iterations(example_calls):
    _, (spin_system, _, guess) = example_calls

    # Hessians the optimiser asks for, one per Newton iteration
    hessian_requests = []

    def concave_objective(waveform, optimiser_spin_system, n_outputs):
        """f(x) = -sum(exp(-x)), whose unit Newton step always passes the line search."""

        # A Hessian beyond the limit means that the optimiser started another iteration
        if n_outputs == GrapeOutputs.HESSIAN:
            hessian_requests.append(n_outputs)
            if len(hessian_requests) > LAST_VERSION_MAX_ITER:
                raise AssertionError(f'the optimiser started iteration {len(hessian_requests)}')

        # Fidelity and one zero penalty
        decay = np.exp(-waveform)
        fidelity = np.array([-np.sum(decay), 0.0])

        # Gradient with a zero penalty slice
        gradient = None
        if n_outputs >= GrapeOutputs.GRADIENT:
            gradient = np.stack([decay, np.zeros_like(decay)], axis=2)

        # Hessian in the column-major order of the stretched waveform, with a zero penalty slice
        hessian = None
        if n_outputs >= GrapeOutputs.HESSIAN:
            curvature = np.diag(-decay.ravel(order='F'))
            hessian = np.stack([curvature, np.zeros_like(curvature)], axis=2)
        return None, fidelity, gradient, hessian

    # The example's own optimiser call, with the cheap objective in place of grape_xy
    _, optimiser_data = fmaxnewton(spin_system, concave_objective, guess)

    # The gradient never vanishes, so the iteration limit is what stopped it
    assert optimiser_data['count']['iter'] == LAST_VERSION_MAX_ITER
    assert len(hessian_requests) == LAST_VERSION_MAX_ITER


def test_the_drift_has_the_bohr_frequencies_of_the_duffing_model(example_calls):
    control, _ = example_calls

    # The Duffing model's energy differences, with and without the exchange coupling
    bohr_frequencies = duffing_bohr_frequencies(EXCHANGE_HZ)
    uncoupled_frequencies = duffing_bohr_frequencies(0.0)

    # Positive control: the tolerance can see the exchange coupling
    tolerance = SPECTRUM_RTOL * np.max(np.abs(bohr_frequencies))
    assert np.max(np.abs(uncoupled_frequencies - bohr_frequencies)) > 1e3 * tolerance

    # The one drift that the example declares has exactly those eigenvalues
    assert_bohr_spectrum(control['drifts'][0][0], bohr_frequencies)


def test_the_optimised_spin_system_declares_the_duffing_modes(example_calls):
    _, (spin_system, _, _) = example_calls

    # The Hamiltonian of the declared interactions under the cavity assumption
    declared_drift, _ = hamiltonian(assume(spin_system, 'cavity'))

    # The declared modes are the Duffing model's
    assert_bohr_spectrum(declared_drift, duffing_bohr_frequencies(EXCHANGE_HZ))
