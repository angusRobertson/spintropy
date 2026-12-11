"""Tests for examples/parahydrogen/case_studies/hyperpolarised_deuterium/just_bubbling.py.

The `.m` projects its observables with `obs=coils'*[traj_a traj_b]`. MATLAB's
`[a b]` keeps the storage type of its blocks: full blocks give a full matrix,
and a sparse block makes the result sparse. Whether `evolution()` hands back a
sparse or a full trajectory depends on the size of the problem, because
`clean_up()` makes a small matrix full, as `clean_up.m` does. In this
four-deuteron system both trajectories come back full, and a join written as
`sps.hstack` refuses them with `ValueError: blocks must be 2-D`.

The load-bearing claims:

- `_horzcat` keeps the blocks' type: two full blocks give the full `np.hstack`
  of them, and any sparse block gives a sparse result with the same entries;
- the example runs to the end, and both trajectories it joins are full arrays,
  so the run exercises the join of two full blocks;
- it plots six curves over the two-stage time axis, 1001 points of bubbling
  from 0 to 7 s and 1001 points of free evolution from 7 to 37 s;
- every curve is continuous at 7 s. The free evolution starts from the last
  column of the bubbling, so columns 1000 and 1001 of the joined trajectory
  are the same state. A join in the wrong order, or one that dropped or
  repeated a column, breaks this;
- every curve starts at zero. The system starts in the unit state, and the
  row of the coils that projects it is zeroed, as in the `.m`;
- every curve takes MATLAB's values at six times, three in each stage. The
  values are MATLAB R2025b's `real(obs([1 2 3 5 6 7],:))`, from the `.m`'s own
  statements up to `obs`; there `issparse` was 0 for both trajectories, so
  MATLAB's `[traj_a traj_b]` joined full matrices too;
- the parity capture records `time_axis` and `obs` under the `.m`'s names, in
  one call: `obs` with all nine of its rows, of which the six plotted ones are
  the plotted curves and take MATLAB's values. The MATLAB capture records the
  same two variables.

The two identities and MATLAB's values hold whatever the example computes for
the trajectories, so they do not inherit a misreading of the `.m` from the code
under test.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.examples.parahydrogen.case_studies.hyperpolarised_deuterium import just_bubbling as module

# Steps per stage in the .m: 1000 steps each, so 1001 points each
POINTS_PER_STAGE = 1001

# Columns of [traj_a traj_b] that MATLAB_CURVES samples: 0.7, 3.5 and 7 s on
# the time axis, in the bubbling, then 9.97, 21.97 and 37 s, in the free
# evolution
MATLAB_COLUMNS = [100, 500, 1000, 1100, 1500, 2001]

# MATLAB R2025b's real(obs([1 2 3 5 6 7],:)) at MATLAB_COLUMNS, one row per
# plotted curve: S, T(+-1), T(0), Q(+-2), Q(+-1), Q(0)
# fmt: off
MATLAB_CURVES = np.array([
    [ 2.173491686552546e-03,  3.878053876952782e-03,  7.219865469779346e-03,
      6.640993946129815e-03,  3.460845161014036e-03,  7.260394777504154e-04],
    [-1.422377284783365e-02, -5.034266849555568e-02, -8.116053852098486e-02,
     -5.428639762906527e-02, -1.231277676451996e-02, -1.875757892586372e-03],
    [-5.455092454528951e-03, -3.424038409320915e-03,  1.791369746647856e-04,
      7.093684723444487e-03,  3.543548453561171e-03,  7.366072799597494e-04],
    [ 2.210716991666073e-02,  9.185086557095165e-02,  1.485350799308906e-01,
      9.872213721949280e-02,  1.946730654953339e-02,  2.668288384990961e-03],
    [-8.055660277431655e-03, -4.426547908080843e-02, -7.516044438224356e-02,
     -5.442198674225501e-02, -1.234297018512678e-02, -1.880300697534007e-03],
    [ 3.626123308649245e-03,  5.060533837350539e-03,  8.172785218862095e-03,
      6.237811357044592e-03,  3.372490267434113e-03,  7.128937295274213e-04],
])
# fmt: on

# Each curve is held to this fraction of its largest sampled value: the measured
# agreement is 4.7e-12, which leaves two decades for another BLAS, and a join with
# its stages swapped misses each curve by 0.9 of it or more
MATLAB_TOLERANCE = 1e-9

# The rows of obs the figure plots, the .m's obs([1 2 3 5 6 7],:)
PLOTTED_ROWS = [0, 1, 2, 4, 5, 6]


def as_stored(value):
    """A recorded value as the capture hook stores it: a dense array, whatever it arrived as."""
    return np.asarray(value.toarray()) if sps.issparse(value) else np.asarray(value)


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def recorded():
    """Run the example once, for real, recording what evolution() returned and what was captured.

    Nothing is replaced: `evolution()` is wrapped by a recorder that hands its
    result straight back, `spinach_capture()` by one that keeps what it was
    handed, and `plt.show` does nothing so that the figure can be read after
    the example returns.
    """
    import matplotlib.pyplot as plt

    # What the run hands back, and the original the recorder calls
    seen: dict = {'evolution': [], 'capture': []}
    real_evolution = module.evolution

    # A recorder that passes evolution()'s result through unchanged
    def recording_evolution(*args, **kwargs):
        result = real_evolution(*args, **kwargs)
        seen['evolution'].append(result)
        return result

    # The recorders and a silent show(); the capture's goes on even where the module lacks the call
    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'evolution', recording_evolution)
    patch.setattr(module, 'spinach_capture', lambda **outputs: seen['capture'].append(outputs), raising=False)
    patch.setattr(plt, 'show', lambda *args, **kwargs: None)

    # Run the example, then read every plotted line off the figure
    try:
        module.just_bubbling()
        figure = plt.gcf()
        seen['lines'] = [
            [(np.asarray(line.get_xdata()), np.asarray(line.get_ydata())) for line in axes.get_lines()]
            for axes in figure.axes
        ]
    finally:
        patch.undo()
        plt.close('all')

    return seen


class TestHorzcatKeepsTheStorageType:
    """`_horzcat` is MATLAB's `[a b]`: the result is sparse only if a block is."""

    def test_two_full_blocks_give_their_full_hstack(self):
        block_a = np.arange(6.0).reshape(3, 2)
        block_b = 10.0 + np.arange(9.0).reshape(3, 3)
        joined = module._horzcat([block_a, block_b])
        assert isinstance(joined, np.ndarray)
        np.testing.assert_array_equal(joined, np.hstack([block_a, block_b]))

    def test_two_full_blocks_of_one_shape_are_joined(self):
        # The shape that made sps.hstack raise: two full blocks of one shape
        block_a = np.arange(6.0).reshape(3, 2) + 1j
        block_b = -np.arange(6.0).reshape(3, 2)
        joined = module._horzcat([block_a, block_b])
        assert isinstance(joined, np.ndarray)
        assert joined.shape == (3, 4)
        np.testing.assert_array_equal(joined[:, :2], block_a)
        np.testing.assert_array_equal(joined[:, 2:], block_b)

    def test_a_sparse_block_makes_the_result_sparse(self):
        block_a = sps.csc_matrix(np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]]))
        block_b = np.array([[3.0], [0.0], [4.0]])
        joined = module._horzcat([block_a, block_b])
        assert sps.issparse(joined)
        np.testing.assert_array_equal(joined.toarray(), np.hstack([block_a.toarray(), block_b]))

    def test_two_sparse_blocks_stay_sparse(self):
        block_a = sps.csc_matrix(np.eye(3))
        block_b = sps.csc_matrix(2.0 * np.eye(3))
        joined = module._horzcat([block_a, block_b])
        assert sps.issparse(joined)
        np.testing.assert_array_equal(joined.toarray(), np.hstack([np.eye(3), 2.0 * np.eye(3)]))


class TestTheExampleRuns:
    """The whole example, end to end, on the path where both trajectories are full."""

    def test_both_trajectories_are_full_arrays(self, recorded):
        traj_a, traj_b = recorded['evolution']
        assert isinstance(traj_a, np.ndarray)
        assert isinstance(traj_b, np.ndarray)
        assert traj_a.shape[1] == POINTS_PER_STAGE
        assert traj_b.shape == traj_a.shape

    def test_six_curves_are_plotted_on_one_axes(self, recorded):
        assert len(recorded['lines']) == 1
        assert len(recorded['lines'][0]) == 6

    def test_the_time_axis_has_two_stages(self, recorded):
        expected = np.concatenate([np.linspace(0, 7, POINTS_PER_STAGE), np.linspace(0, 30, POINTS_PER_STAGE) + 7])
        for time_axis, values in recorded['lines'][0]:
            np.testing.assert_array_equal(time_axis, expected)
            assert values.shape == (2 * POINTS_PER_STAGE,)

    def test_every_curve_is_continuous_where_the_stages_meet(self, recorded):
        for _, values in recorded['lines'][0]:
            scale = np.max(np.abs(values))
            assert scale > 0
            last_of_bubbling = values[POINTS_PER_STAGE - 1]
            first_of_free = values[POINTS_PER_STAGE]
            assert abs(last_of_bubbling - first_of_free) <= 1e-12 * scale

    def test_every_curve_starts_at_zero(self, recorded):
        for _, values in recorded['lines'][0]:
            assert abs(values[0]) <= 1e-12 * np.max(np.abs(values))


class TestTheCurvesAreMatlabs:
    """The plotted curves against MATLAB's own, at three times in each stage.

    Columns 0 to 1000 of `[traj_a traj_b]` are the bubbling and 1001 to 2001
    the free evolution, so a join in the wrong order, one that repeats or loses
    a stage, or a free evolution started from the wrong state, misses these
    values by far more than the tolerance.
    """

    def test_six_curves_at_six_times(self, recorded):
        curves = recorded['lines'][0]
        assert len(curves) == len(MATLAB_CURVES)
        for number, ((_, values), expected) in enumerate(zip(curves, MATLAB_CURVES)):
            tolerance = MATLAB_TOLERANCE * np.max(np.abs(expected))
            np.testing.assert_allclose(
                values[MATLAB_COLUMNS], expected, rtol=0, atol=tolerance, err_msg=f'curve {number + 1} of 6'
            )


class TestTheParityCapture:
    """`spinach_capture` records `time_axis` and `obs`, under the `.m`'s names.

    `obs` holds all nine projections, S, T(+1), T(0), T(-1), Q(+2), Q(+1),
    Q(0), Q(-1) and Q(-2), of which the figure plots rows 1, 2, 3, 5, 6 and 7.
    """

    def test_one_call_with_the_m_names(self, recorded):
        assert len(recorded['capture']) == 1
        assert set(recorded['capture'][0]) == {'time_axis', 'obs'}

    def test_the_time_axis_is_the_plotted_one(self, recorded):
        captured = as_stored(recorded['capture'][0]['time_axis'])
        assert captured.dtype.kind == 'f'
        for time_axis, _ in recorded['lines'][0]:
            np.testing.assert_array_equal(captured, time_axis)

    def test_obs_holds_all_nine_projections(self, recorded):
        captured = as_stored(recorded['capture'][0]['obs'])
        assert captured.dtype.kind in 'fc'
        assert captured.shape == (9, 2 * POINTS_PER_STAGE)

    def test_the_plotted_rows_of_obs_are_the_plotted_curves(self, recorded):
        captured = as_stored(recorded['capture'][0]['obs'])
        for (_, values), row in zip(recorded['lines'][0], captured[PLOTTED_ROWS], strict=True):
            np.testing.assert_array_equal(np.real(row), values)

    def test_the_plotted_rows_of_obs_take_matlabs_values(self, recorded):
        captured = np.real(as_stored(recorded['capture'][0]['obs'])[PLOTTED_ROWS])
        for number, (row, expected) in enumerate(zip(captured, MATLAB_CURVES, strict=True)):
            tolerance = MATLAB_TOLERANCE * np.max(np.abs(expected))
            np.testing.assert_allclose(
                row[MATLAB_COLUMNS], expected, rtol=0, atol=tolerance, err_msg=f'row {PLOTTED_ROWS[number] + 1} of 9'
            )


class TestEveryCapturedRowHoldsTheTwoIdentities:
    """The two identities of the curves, on every row of the captured `obs`, imaginary parts included.

    The system starts in the unit state, which the zeroed first row of the
    coils does not see, so every projection is exactly zero at time zero. The
    free evolution starts from the bubbling's last column, so columns 1000 and
    1001 of the capture are the projections of one state. Both hold for each
    row whatever the example computes for the trajectories, including the rows
    the figure does not plot, and a capture whose stages are joined in the
    wrong order, or that dropped or repeated a column, breaks them.
    """

    def test_every_row_is_zero_at_time_zero(self, recorded):
        captured = as_stored(recorded['capture'][0]['obs'])
        for number, row in enumerate(captured):
            assert np.max(np.abs(row)) > 0, f'row {number + 1} is zero throughout'
            assert abs(row[0]) <= 1e-12 * np.max(np.abs(row)), f'row {number + 1}'

    def test_every_row_is_continuous_where_the_stages_meet(self, recorded):
        captured = as_stored(recorded['capture'][0]['obs'])
        for number, row in enumerate(captured):
            jump = abs(row[POINTS_PER_STAGE - 1] - row[POINTS_PER_STAGE])
            assert jump <= 1e-12 * np.max(np.abs(row)), f'row {number + 1}'
