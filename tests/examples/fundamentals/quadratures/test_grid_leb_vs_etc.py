"""Tests for examples/fundamentals/quadratures/grid_leb_vs_etc.py.

The example scores seven spherical grids of about 300 points with
`grid_test` at ranks 4 to 60: a Lebedev grid loaded from kernel/grids, a
repulsion grid with Voronoi weights, and the ZCWn, igloo, Stoll, ASG and
SOPHE grids. Here `grid_test` is a recorder that returns a distinct profile
for each grid; `repulsion`, which grows its grid from random guess points
over 10,000 iterations, and the `voronoisphere` call that weights it are
stand-ins; the five deterministic grid generators are the real ones, watched
by spies; `matload` reads the shipped grid by its file name; and
`spinach_capture` is a recorder.

What each check fails on:

- **The six deterministic profiles are captured, and the repulsion grid's
  is not.** `repulsion` starts from random points, so its grid, and its
  profile, differ between the two languages and between runs of the example,
  and comparing them compares two random draws.
- **Each name holds its own grid's profile**: `perf_zcw` is the score of the
  ZCWn grid, `perf_esp` of the Stoll grid, and so on, matched by the grid
  each `grid_test` call received, so two swapped names read as two wrong
  profiles.
- **Every grid is scored at ranks 4:2:60 with the Y_lm functions**, as the
  .m scores it.
- **Nothing captured follows the repulsion grid's random start, on real
  grids.** With the real `repulsion` (seeded, and shortened to a few
  iterations), the real `voronoisphere` and the real generators, and a cheap
  score in place of `grid_test` (the error in integrating cos(beta)^r over
  the sphere, whose exact mean is 1/(r+1)), two seeds give two different
  repulsion grids and the same capture bit for bit.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.io import loadmat

import spintropy
import spintropy.examples.fundamentals.quadratures.grid_leb_vs_etc as module
from spintropy import grid_fibon, grid_igloo, grid_trian, matload, repulsion

# Where the package keeps its spherical grids
GRIDS = Path(spintropy.__file__).resolve().parent / 'kernel' / 'grids'

# The Lebedev grid the example loads
LEBEDEV_FILE = 'leb_2ang_rank_29.mat'

# The ranks and the function family every grid is scored at: 4:2:60 and 'Y_lm' in the .m
RANKS = list(range(4, 61, 2))
FAMILY = 'Y_lm'

# Each captured name, and the generator call whose grid it scores, as grid_leb_vs_etc.m pairs them
GENERATED = {
    'perf_zcw': ('grid_fibon', ('zcwn', 302)),
    'perf_igl': ('grid_igloo', (17,)),
    'perf_esp': ('grid_trian', ('stoll', 9)),
    'perf_asg': ('grid_trian', ('asg', 9)),
    'perf_sop': ('grid_trian', ('sophe', 9)),
}


@pytest.fixture(scope='module')
def recorded():
    """Run the example once, with grid_test recorded and the repulsion grid replaced."""

    record: dict = {
        'paths': [],
        'scores': [],
        'generated': [],
        'repulsion': [],
        'repulsion_grid': [],
        'voronoi': [],
        'captures': [],
    }

    def recording_loadmat(path):
        record['paths'].append(str(path))
        return matload(str(GRIDS / os.path.basename(path)))

    def recording_grid_test(alphas, betas, gammas, weights, ranks, family):
        profile = np.full(len(ranks), 1.0 + len(record['scores']))
        record['scores'].append(
            {
                'alphas': np.asarray(alphas),
                'betas': np.asarray(betas),
                'gammas': np.asarray(gammas),
                'weights': np.asarray(weights),
                'ranks': list(ranks),
                'family': family,
                'profile': profile,
            }
        )
        return profile

    def spy(name, generator):
        def spying_generator(*args):
            result = generator(*args)
            record['generated'].append((name, args, result))
            return result

        return spying_generator

    def stand_in_repulsion(npoints, ndims, niter):
        record['repulsion'].append((npoints, ndims, niter))
        golden = np.pi * (3 - np.sqrt(5))
        betas = np.arccos(1 - 2 * (np.arange(npoints) + 0.5) / npoints)
        gammas = np.mod(golden * np.arange(npoints), 2 * np.pi)
        grid = (np.zeros(npoints), betas, gammas, np.full(npoints, 1 / npoints))
        record['repulsion_grid'].append(grid)
        return grid

    def stand_in_voronoisphere(xyz):
        record['voronoi'].append(np.asarray(xyz))
        npoints = np.shape(xyz)[1]
        return None, None, None, np.full(npoints, 4 * np.pi / npoints)

    def recording_capture(**outputs):
        record['captures'].append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'matload', recording_loadmat)
        patcher.setattr(module, 'grid_test', recording_grid_test)
        patcher.setattr(module, 'grid_fibon', spy('grid_fibon', grid_fibon))
        patcher.setattr(module, 'grid_igloo', spy('grid_igloo', grid_igloo))
        patcher.setattr(module, 'grid_trian', spy('grid_trian', grid_trian))
        patcher.setattr(module, 'repulsion', stand_in_repulsion)
        patcher.setattr(module, 'voronoisphere', stand_in_voronoisphere)
        patcher.setattr(module, 'spinach_capture', recording_capture)
        try:
            module.grid_leb_vs_etc()
        finally:
            plt.close('all')
    return record


def score_of(record, betas, weights):
    """The one grid_test call whose grid has these beta angles and weights."""
    matches = [
        score
        for score in record['scores']
        if np.array_equal(score['betas'], np.ravel(betas)) and np.array_equal(score['weights'], np.ravel(weights))
    ]
    assert len(matches) == 1
    return matches[0]


def generated_grid(record, name, args):
    """What the spied generator returned when the example called it with these arguments."""
    matches = [result for called, called_args, result in record['generated'] if (called, called_args) == (name, args)]
    assert len(matches) == 1
    return matches[0]


class TestWhatIsCaptured:
    """The six deterministic grids' profiles, each under its own name."""

    def test_the_capture_is_made_once(self, recorded):
        assert len(recorded['captures']) == 1

    def test_exactly_the_six_deterministic_profiles_are_captured(self, recorded):
        assert set(recorded['captures'][0]) == {'perf_leb', *GENERATED}

    def test_the_repulsion_grids_profile_is_not_captured(self, recorded):
        assert 'perf_rep' not in recorded['captures'][0]

    def test_perf_leb_is_the_lebedev_grids_profile(self, recorded):
        lebedev = loadmat(str(GRIDS / LEBEDEV_FILE))
        score = score_of(recorded, lebedev['betas'], lebedev['weights'])
        assert recorded['captures'][0]['perf_leb'] is score['profile']

    @pytest.mark.parametrize('name', sorted(GENERATED))
    def test_each_generated_grids_profile_is_under_its_own_name(self, recorded, name):
        generator, args = GENERATED[name]
        _, betas, _, weights, _ = generated_grid(recorded, generator, args)
        score = score_of(recorded, betas, weights)
        assert recorded['captures'][0][name] is score['profile']


class TestWhatIsScored:
    """Seven grids, each scored the same way, the repulsion grid among them."""

    def test_the_example_loads_the_lebedev_grid_by_name(self, recorded):
        assert [os.path.basename(path) for path in recorded['paths']] == [LEBEDEV_FILE]

    def test_seven_grids_are_scored_at_the_same_ranks_and_family(self, recorded):
        assert len(recorded['scores']) == 7
        for score in recorded['scores']:
            assert score['ranks'] == RANKS
            assert score['family'] == FAMILY

    def test_the_repulsion_grid_has_as_many_points_as_the_lebedev_grid(self, recorded):
        lebedev = loadmat(str(GRIDS / LEBEDEV_FILE))
        assert recorded['repulsion'] == [(lebedev['weights'].size, 3, 10000)]

    def test_the_repulsion_grid_is_scored_with_its_voronoi_weights_over_four_pi(self, recorded):
        """Its profile is still computed and plotted; only the capture leaves it out."""
        _, betas, _, _ = recorded['repulsion_grid'][0]
        scores = [score for score in recorded['scores'] if np.array_equal(score['betas'], betas)]
        assert len(scores) == 1
        np.testing.assert_allclose(scores[0]['weights'], 1 / betas.size, rtol=1e-14, atol=0)


# The repulsion iterations of the real-grid runs below: enough to move every point, few enough for a unit test
SHORT_REPULSION_ITERATIONS = 100


def cosine_power_score(alphas, betas, gammas, weights, ranks, family):
    """The error in integrating cos(beta)^r over the sphere at each rank r: its exact mean is 1/(r+1) for even r."""
    cosines = np.cos(np.asarray(betas, dtype=float).ravel())
    weights = np.asarray(weights, dtype=float).ravel()
    return np.array([abs(np.sum(weights * cosines**rank) - 1 / (rank + 1)) for rank in ranks])


def run_on_real_grids(seed):
    """Run the example on real grids, the repulsion grid grown from a seeded start; return its betas and the capture."""
    record: dict = {'repulsion_betas': [], 'captures': []}

    def by_name_loadmat(path):
        return matload(str(GRIDS / os.path.basename(path)))

    def seeded_repulsion(npoints, ndims, niter):
        np.random.seed(seed)
        grid = repulsion(npoints, ndims, SHORT_REPULSION_ITERATIONS)
        record['repulsion_betas'].append(np.asarray(grid[1]).copy())
        return grid

    def recording_capture(**outputs):
        record['captures'].append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'matload', by_name_loadmat)
        patcher.setattr(module, 'grid_test', cosine_power_score)
        patcher.setattr(module, 'repulsion', seeded_repulsion)
        patcher.setattr(module, 'spinach_capture', recording_capture)
        try:
            module.grid_leb_vs_etc()
        finally:
            plt.close('all')
    return record


@pytest.fixture(scope='module')
def two_real_starts():
    """Two runs of the example on real grids, the repulsion grid grown from two different random starts."""
    return run_on_real_grids(1), run_on_real_grids(2)


class TestTheCaptureDoesNotFollowTheRandomStart:
    """Two random starts give two repulsion grids and one capture."""

    def test_the_two_starts_give_two_repulsion_grids(self, two_real_starts):
        first, second = two_real_starts
        assert not np.array_equal(first['repulsion_betas'][0], second['repulsion_betas'][0])

    def test_the_lebedev_grid_integrates_low_powers_exactly(self, two_real_starts):
        first, _ = two_real_starts
        profile = np.asarray(first['captures'][0]['perf_leb'])
        assert np.all(profile[: RANKS.index(28) + 1] < 1e-13)

    def test_every_captured_profile_is_the_same_from_both_starts(self, two_real_starts):
        first, second = two_real_starts
        assert set(first['captures'][0]) == set(second['captures'][0])
        for name in first['captures'][0]:
            assert np.array_equal(first['captures'][0][name], second['captures'][0][name]), name


def test_the_example_reads_its_grid_through_matload_and_not_scipy():
    """The Lebedev grid comes back as float64 columns, as MATLAB's load returns it, and loadmat is not used."""
    import inspect

    assert module.matload is matload
    assert 'loadmat' not in inspect.getsource(module)
    grid = matload(str(GRIDS / LEBEDEV_FILE))
    stored = loadmat(str(GRIDS / LEBEDEV_FILE))
    for name in ('alphas', 'betas', 'gammas', 'weights'):
        assert grid[name].dtype == np.float64
        assert np.array_equal(grid[name], stored[name].astype(np.float64))
