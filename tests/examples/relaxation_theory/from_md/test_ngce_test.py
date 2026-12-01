"""Tests for examples/relaxation_theory/from_md/ngce_test.py.

The example computes the Redfield relaxation superoperator of a 1H-13C pair
twice: analytically, with `relaxation()`, and numerically, with `ngce()` over
a 100,000-step random walk on the sphere that `rwalk()` draws. Here the walk,
the parfor that turns it into a Hamiltonian trajectory, and `ngce()` are
stand-ins, so only the analytical half runs for real, and `spinach_capture`
is a recorder.

What each check fails on:

- **Only the analytical relaxation matrix, its rates and the largest rate
  are captured.** `rwalk()` draws an unseeded random walk, a different one in
  every run and in each language, so the numerical matrix, its error
  estimate, its rates and the smallest rate, which is a numerical rate, are
  two random samples of one distribution, and comparing them compares the
  samples.
- **The captured matrix is the real part of `relaxation()`'s, and the rates
  are its diagonal.**
- **The largest rate is taken over both sets of rates**, as
  `max([gce_rates; red_rates])` is, and in practice it is the unit state's
  rate, which is zero in both: every other analytical rate is negative.
- **Nothing captured follows the walk, on real walks.** The example run
  twice on two seeded, shortened real walks, with the real `ngce()`, gives
  two different numerical matrices and the same capture bit for bit; a
  captured walk-dependent value, such as the smallest rate, differs.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.examples.relaxation_theory.from_md.ngce_test as module
from spintropy import ngce, relaxation, rwalk
from spintropy.examples.relaxation_theory.from_md.frame_hamiltonian import frame_hamiltonian

# The names the example captures, as the MATLAB side captures them
CAPTURED_NAMES = {'red_rates', 'R_red', 'max_rate'}

# The names whose values follow the random walk, which are not captured
WALK_NAMES = {'gce_rates', 'gce_rates_stdm', 'min_rate', 'R_gce', 'dR_gce'}

# The length of the stand-in walk, which nothing integrates
WALK_STEPS = 4


def dense(matrix):
    """A matrix that may be sparse, as a dense array."""
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def run_example(numerical_diagonal):
    """Run the example once with the walk and ngce() replaced; ngce() returns a diagonal matrix.

    `numerical_diagonal` maps the analytical rates to the numerical ones the
    stand-in returns. The record holds the arguments of each stand-in, every
    matrix `relaxation()` returned, the stand-in's two matrices and every
    capture.
    """
    record: dict = {'rwalk': [], 'parfor': [], 'ngce': [], 'relaxation': [], 'captures': []}

    def stand_in_rwalk(nsteps, tau_c, dt):
        record['rwalk'].append((nsteps, tau_c, dt))
        return np.zeros((WALK_STEPS, 3))

    def stand_in_parfor(body, items, broadcast, **options):
        record['parfor'].append({'body': body, 'items': list(items), 'options': options})
        return [None] * len(list(items))

    def spying_relaxation(spin_system):
        matrix = relaxation(spin_system)
        record['relaxation'].append(matrix)
        return matrix

    def stand_in_ngce(spin_system, H0, H1, dt, tau_c, reg, *, calc_err):
        analytical = np.real(dense(record['relaxation'][-1]))
        R_gce = sps.csr_matrix(np.diag(numerical_diagonal(np.diag(analytical))))
        dR_gce = sps.csr_matrix(np.diag(np.full(analytical.shape[0], 0.01)))
        record['ngce'].append({'H1': H1, 'dt': dt, 'tau_c': tau_c, 'reg': reg, 'calc_err': calc_err, 'R_gce': R_gce})
        return R_gce, dR_gce

    def recording_capture(**outputs):
        record['captures'].append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'rwalk', stand_in_rwalk)
        patcher.setattr(module, 'parfor', stand_in_parfor)
        patcher.setattr(module, 'relaxation', spying_relaxation)
        patcher.setattr(module, 'ngce', stand_in_ngce)
        patcher.setattr(module, 'spinach_capture', recording_capture)
        try:
            module.ngce_test()
        finally:
            plt.close('all')
    return record


@pytest.fixture(scope='module')
def recorded():
    """A run whose numerical rates are the analytical ones scaled by 1.1, signs and the unit state kept."""
    return run_example(lambda analytical_rates: 1.1 * analytical_rates)


@pytest.fixture(scope='module')
def outlier_run():
    """A run whose numerical rates are all positive, so the largest rate is a numerical one."""
    return run_example(lambda analytical_rates: np.abs(analytical_rates) + 2.0)


class TestWhatIsCaptured:
    """The analytical matrix, its rates and the largest rate; nothing that follows the walk."""

    def test_the_capture_is_made_once(self, recorded):
        assert len(recorded['captures']) == 1

    def test_exactly_the_three_names_are_captured(self, recorded):
        assert set(recorded['captures'][0]) == CAPTURED_NAMES

    def test_nothing_that_follows_the_random_walk_is_captured(self, recorded):
        assert not WALK_NAMES & set(recorded['captures'][0])

    def test_r_red_is_the_real_part_of_the_analytical_matrix(self, recorded):
        assert len(recorded['relaxation']) == 1
        assert np.array_equal(dense(recorded['captures'][0]['R_red']), np.real(dense(recorded['relaxation'][0])))

    def test_red_rates_is_its_diagonal(self, recorded):
        captured = recorded['captures'][0]
        assert np.array_equal(captured['red_rates'], np.diag(captured['R_red']))

    def test_max_rate_is_the_largest_of_both_sets_of_rates(self, recorded, outlier_run):
        for record in (recorded, outlier_run):
            captured = record['captures'][0]
            numerical_rates = record['ngce'][0]['R_gce'].diagonal()
            assert captured['max_rate'] == max(np.max(numerical_rates), np.max(captured['red_rates']))
        assert outlier_run['captures'][0]['max_rate'] > np.max(outlier_run['captures'][0]['red_rates'])


class TestTheLargestRateIsTheUnitStates:
    """Why max_rate does not follow the walk: the unit state's rate is zero and every other rate is negative."""

    def test_the_unit_states_analytical_rate_is_zero(self, recorded):
        assert recorded['captures'][0]['red_rates'][0] == 0.0

    def test_every_other_analytical_rate_is_negative(self, recorded):
        assert np.all(recorded['captures'][0]['red_rates'][1:] < 0.0)

    def test_so_max_rate_is_zero_when_the_numerical_rates_keep_their_signs(self, recorded):
        assert recorded['captures'][0]['max_rate'] == 0.0


class TestTheNumericalRoute:
    """The walk and the trajectory reach ngce() as the .m hands them on."""

    def test_the_walk_has_100000_steps_of_a_25th_of_the_correlation_time(self, recorded):
        assert recorded['rwalk'] == [(100000, 1.0e-10, 1.0e-10 / 25)]

    def test_the_trajectory_is_one_frame_hamiltonian_per_step(self, recorded):
        assert len(recorded['parfor']) == 1
        assert recorded['parfor'][0]['body'] is frame_hamiltonian
        assert recorded['parfor'][0]['items'] == list(range(WALK_STEPS))

    def test_ngce_gets_the_trajectory_and_is_asked_for_its_error(self, recorded):
        call = recorded['ngce'][0]
        assert len(call['H1']) == WALK_STEPS
        assert (call['dt'], call['tau_c'], call['reg']) == (1.0e-10 / 25, 1.0e-10, 1e-3)
        assert call['calc_err'] is True


# The length of the real walks below: long enough for ngce() to accept the sampling, short enough for a unit test
SHORT_WALK_STEPS = 20000


def run_on_a_real_walk(seed):
    """Run the example with the real rwalk(), seeded and shortened, and the real ngce(); return R_gce and the capture.

    Only the walk's length and its seed differ from the example: the trajectory
    is built serially by the same `frame_hamiltonian`, and `ngce()`,
    `relaxation()` and the rest run as they are.
    """
    record: dict = {'ngce': [], 'captures': []}

    def seeded_rwalk(nsteps, tau_c, dt):
        np.random.seed(seed)
        return rwalk(SHORT_WALK_STEPS, tau_c, dt)

    def serial_parfor(body, items, broadcast, **options):
        return [body(n, *broadcast) for n in items]

    def spying_ngce(*args, **kwargs):
        answer = ngce(*args, **kwargs)
        record['ngce'].append(answer)
        return answer

    def recording_capture(**outputs):
        record['captures'].append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'rwalk', seeded_rwalk)
        patcher.setattr(module, 'parfor', serial_parfor)
        patcher.setattr(module, 'ngce', spying_ngce)
        patcher.setattr(module, 'spinach_capture', recording_capture)
        try:
            module.ngce_test()
        finally:
            plt.close('all')
    return record


@pytest.fixture(scope='module')
def two_real_walks():
    """Two runs of the example on two different real walks."""
    return run_on_a_real_walk(1), run_on_a_real_walk(2)


class TestTheCaptureDoesNotFollowTheWalk:
    """On two real walks the numerical matrix differs, and every captured value is bit for bit the same."""

    def test_the_two_walks_give_two_numerical_matrices(self, two_real_walks):
        first, second = two_real_walks
        assert not np.array_equal(dense(first['ngce'][0][0]), dense(second['ngce'][0][0]))

    def test_the_unit_states_numerical_rate_is_exactly_zero_on_a_real_walk(self, two_real_walks):
        for record in two_real_walks:
            assert dense(record['ngce'][0][0])[0, 0] == 0.0

    def test_every_captured_value_is_the_same_on_both_walks(self, two_real_walks):
        first, second = two_real_walks
        assert set(first['captures'][0]) == set(second['captures'][0])
        for name in first['captures'][0]:
            assert np.array_equal(dense(first['captures'][0][name]), dense(second['captures'][0][name])), name
