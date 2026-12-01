"""Contract tests for examples/relaxation_theory/from_md/sucrose_eight_spins.py.

The example turns MD trajectory frames into lab-frame Hamiltonians one at a
time. The .m does it inside a parfor whose body opens with
`spinsys_loc=spin_system`, a value copy, and hushes that copy, so every frame
starts from the same spin system and the frame loop prints nothing.
`dipolar()` ADDS each coupling into whatever its cell already holds, so a loop
body that sets coordinates on the shared object instead makes every frame
carry the couplings of all the frames before it.

A frame of the shipped trajectory couples all 28 proton pairs, and the example
then reports 512 unique operators per frame Hamiltonian in its 1789-state
basis, which is too slow for a unit test. The tests therefore feed the example
a made-up trajectory of three frames, A, B and A again, in which one proton
pair sits under 2 Angstrom apart and the other six protons are at least 200
Angstrom from every other proton, beyond the default 100 Angstrom proximity
cutoff, so each frame has one coupling. The pair's bond points along z in
frame A and along the yz diagonal in frame B. The example is stopped at
`ngce()`, whose guard needs thousands of frames, by a stand-in that records
what the example hands it. Three claims carry the weight:

- **A frame's Hamiltonian depends on that frame alone.** The third frame repeats
  the first, so its Hamiltonian must equal the first one exactly. The first
  two are asserted different first, so the identity is not vacuous.
- **`ngce()` receives the spin system from before the loop**, as the .m's
  `ngce(spin_system,...)` does: no coordinates and no couplings, and not
  hushed, because the .m leaves the reports of `ngce()` and `relaxation()` on.
- **The frame loop is hushed.** Nothing is printed between the report that
  opens the loop and the call to `ngce()`.

One more claim is checked against a reference that owes nothing to the code
under test:

- **The analytical Redfield rates are MATLAB's.** `red_rates` depends only on
  the first frame of the shipped trajectory, the .m's `ref_frame=1`, so the
  example is run to its end on a trajectory of that one real frame, with a
  stand-in `ngce()` that returns zero matrices. Its `red_rates` must then
  equal what MATLAB Spinach captured from its own run of the full .m. A loop
  that leaves the frame's couplings on `spin_system` doubles every coupling
  that reaches `relaxation()`, and so quadruples every rate.

Coverage: the frame loop, the arguments of the `ngce()` call and the Redfield
branch. Not covered: `ngce()` itself, which needs the full 50 000-frame
trajectory, and the figure.
"""

from __future__ import annotations

import contextlib
import io

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io
import scipy.sparse as sps

from spintropy.demodata import demodata_path
from spintropy.examples.relaxation_theory.from_md import sucrose_eight_spins as example

# The shipped trajectory the example loads, dims (XYZ, spins, time)
TRAJECTORY_FILE = 'suc_eight_spin_traj.mat'

# The report that opens the frame loop
LOOP_MARKER = 'computing MD frame Hamiltonians...'

# MATLAB Spinach's red_rates for this example, as captured to ten decimals from
# its own run of sucrose_eight_spins.m: diag of the analytical Redfield
# superoperator at the trajectory's first frame, 1789 rates in basis order.
# Kept here as the first sixteen, the sum, the sum of squares and the fastest
# rate.
# fmt: off
MATLAB_RED_RATES_HEAD = np.array([
     0.0000000000, -0.0694147055, -0.0680582475, -0.0694147055, -0.0993023402, -0.1421391306,
    -0.1368158486, -0.1306712761, -0.0973630572, -0.1362358133, -0.1332005486, -0.1362358133,
    -0.0993023402, -0.1306712761, -0.1368158486, -0.1421391306,
])
# fmt: on
MATLAB_RED_RATES_COUNT = 1789
MATLAB_RED_RATES_SUM = -317.7469632188
MATLAB_RED_RATES_SUM_OF_SQUARES = 193.3845507912
MATLAB_RED_RATES_FASTEST = -1.3907092832


class _StopAtNgce(Exception):
    """Raised by the stand-in ngce() once it has recorded its inputs."""


def _made_up_trajectory() -> np.ndarray:
    """Frames A, B and A again, dims (XYZ, spins, time), with one coupled proton pair."""

    # Six protons 200 Angstrom apart along x, far from the pair and from each other
    frame_a = np.zeros((3, 8))
    frame_a[0, 2:] = 200.0 * np.arange(1, 7)

    # The pair's bond along z in frame A
    frame_a[:, 1] = [0.0, 0.0, 1.8]

    # The pair's bond along the yz diagonal in frame B
    frame_b = frame_a.copy()
    frame_b[:, 1] = [0.0, 1.3, 1.3]

    return np.stack([frame_a, frame_b, frame_a], axis=2)


def _dense(matrix) -> np.ndarray:
    """Dense array of a matrix that may be sparse."""

    if sps.issparse(matrix):
        return np.asarray(matrix.toarray())
    return np.asarray(matrix)


def _relative_difference(first, second) -> float:
    """Frobenius norm of the difference, relative to the second matrix."""

    first_dense = _dense(first)
    second_dense = _dense(second)
    return float(np.linalg.norm(first_dense - second_dense) / np.linalg.norm(second_dense))


@pytest.fixture(scope='module')
def loop_run():
    """Runs the example on frames A, B, A and returns what reached ngce() and what was printed."""

    # The made-up frames, with the shipped trajectory's time step
    shipped = scipy.io.loadmat(demodata_path('traj', TRAJECTORY_FILE), variable_names=['dt'])
    reduced = {'traj': _made_up_trajectory(), 'dt': shipped['dt']}
    real_loadmat = scipy.io.loadmat

    def reduced_loadmat(file_name, *args, **kwargs):
        """Serves the made-up frames for the trajectory file and passes every other file through."""
        if str(file_name).endswith(TRAJECTORY_FILE):
            return reduced
        return real_loadmat(file_name, *args, **kwargs)

    # What the example hands to ngce()
    recorded: dict[str, object] = {}

    def stand_in_ngce(spin_system, H0, H1, dt, tau_est, tol, calc_err=False):
        """Records the arguments and stops the example."""
        recorded.update(spin_system=spin_system, H1=list(H1), dt=dt, tau_est=tau_est, calc_err=calc_err)
        raise _StopAtNgce

    # Run the example up to its ngce() call, capturing what it prints
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(scipy.io, 'loadmat', reduced_loadmat)
        patcher.setattr(example, 'ngce', stand_in_ngce)
        with contextlib.redirect_stdout(printed), pytest.raises(_StopAtNgce):
            example.sucrose_eight_spins()

    return {'recorded': recorded, 'printed': printed.getvalue()}


class TestEveryFrameStartsFromTheSameSpinSystem:
    """The .m's `spinsys_loc=spin_system` value copy."""

    def test_one_hamiltonian_per_frame(self, loop_run):
        assert len(loop_run['recorded']['H1']) == 3

    def test_the_two_frames_differ(self, loop_run):
        """Frames A and B give different Hamiltonians, so the identity below is not vacuous."""
        first, second, _ = loop_run['recorded']['H1']
        assert _relative_difference(second, first) > 1e-3

    def test_a_repeated_frame_gives_the_same_hamiltonian(self, loop_run):
        """Frame A after frame B must not carry the couplings of the frames before it."""
        first, _, third = loop_run['recorded']['H1']
        assert _relative_difference(third, first) < 1e-12


class TestNgceReceivesTheSpinSystemFromBeforeTheLoop:
    """The .m's `ngce(spin_system,...)` sees no frame's coordinates or couplings."""

    def test_no_coordinates(self, loop_run):
        coordinates = loop_run['recorded']['spin_system']['inter']['coordinates']
        assert all(coordinate is None for coordinate in coordinates)

    def test_no_couplings(self, loop_run):
        coupling_matrix = loop_run['recorded']['spin_system']['inter']['coupling']['matrix']
        assert all(np.count_nonzero(cell) == 0 for row in coupling_matrix for cell in row)

    def test_not_hushed(self, loop_run):
        """The hush belongs to the per-frame copy; ngce() and relaxation() still report."""
        assert loop_run['recorded']['spin_system']['sys']['output'] != 'hush'

    def test_the_error_estimate_is_requested(self, loop_run):
        """The .m asks for `[R_gce,dR_gce]`, two outputs."""
        assert loop_run['recorded']['calc_err'] is True


class TestTheFrameLoopIsHushed:
    """The .m's `spinsys_loc.sys.output='hush'`."""

    def test_the_loop_is_reported(self, loop_run):
        assert LOOP_MARKER in loop_run['printed']

    def test_nothing_is_printed_inside_the_loop(self, loop_run):
        after_marker = loop_run['printed'].split(LOOP_MARKER, 1)[1]
        assert after_marker.strip() == ''


@pytest.fixture(scope='module')
def reference_frame_run():
    """Runs the example to its end on the shipped trajectory's first frame alone, and returns the captured rates."""

    # The first frame of the shipped trajectory, which is also the example's reference frame
    shipped = scipy.io.loadmat(demodata_path('traj', TRAJECTORY_FILE))
    reduced = {'traj': shipped['traj'][:, :, [0]], 'dt': shipped['dt']}
    real_loadmat = scipy.io.loadmat

    def reduced_loadmat(file_name, *args, **kwargs):
        """Serves the one frame for the trajectory file and passes every other file through."""
        if str(file_name).endswith(TRAJECTORY_FILE):
            return reduced
        return real_loadmat(file_name, *args, **kwargs)

    # What the example hands to its capture
    recorded: dict[str, object] = {}

    def stand_in_ngce(spin_system, H0, H1, dt, tau_est, tol, calc_err=False):
        """Returns zero rates and zero errors."""
        dimension = H0.shape[0]
        return sps.csr_matrix((dimension, dimension)), sps.csr_matrix((dimension, dimension))

    def recording_capture(**outputs):
        """Records what the example captures."""
        recorded.update(outputs)

    # Run the whole example, keeping its reports and figure out of the way
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(scipy.io, 'loadmat', reduced_loadmat)
        patcher.setattr(example, 'ngce', stand_in_ngce)
        patcher.setattr(example, 'spinach_capture', recording_capture)
        plt.close('all')
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                example.sucrose_eight_spins()
        finally:
            plt.close('all')

    return np.asarray(recorded['red_rates']).ravel()


class TestTheRedfieldBranchReproducesMatlab:
    """The .m's `R_red=relaxation(spin_system)` after the reference frame's coordinates are loaded."""

    def test_one_rate_per_basis_state(self, reference_frame_run):
        assert reference_frame_run.size == MATLAB_RED_RATES_COUNT

    def test_the_first_sixteen_rates_are_matlabs(self, reference_frame_run):
        np.testing.assert_allclose(reference_frame_run[:16], MATLAB_RED_RATES_HEAD, rtol=1e-6, atol=1e-9)

    def test_the_sum_and_the_sum_of_squares_are_matlabs(self, reference_frame_run):
        np.testing.assert_allclose(np.sum(reference_frame_run), MATLAB_RED_RATES_SUM, rtol=1e-6)
        np.testing.assert_allclose(np.sum(reference_frame_run**2), MATLAB_RED_RATES_SUM_OF_SQUARES, rtol=1e-6)

    def test_the_fastest_rate_is_matlabs(self, reference_frame_run):
        np.testing.assert_allclose(np.min(reference_frame_run), MATLAB_RED_RATES_FASTEST, rtol=1e-6)
