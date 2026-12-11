"""Contract tests for examples/relaxation_theory/from_md/sucrose_three_spins.py.

The example turns MD trajectory frames into lab-frame Hamiltonians one at a
time. The .m does it inside a parfor whose body opens with
`spinsys_loc=spin_system`, a value copy, and hushes that copy, so every frame
starts from the same spin system and the frame loop prints nothing.
`dipolar()` ADDS each coupling into whatever its cell already holds, so a loop
body that sets coordinates on the shared object instead makes every frame
carry the couplings of all the frames before it.

The tests run the example on three frames of the shipped trajectory, A, B and
A again, and stop it at `ngce()`, whose guard needs thousands of frames. A
stand-in `ngce()` records what the example hands it. Three claims carry the
weight:

- **A frame's Hamiltonian depends on that frame alone.** The third frame repeats
  the first, so its Hamiltonian must equal the first one exactly, and both must
  equal the one a fresh spin system builds from the same coordinates. The
  first two are asserted different first, so the identity is not vacuous.
- **`ngce()` receives the spin system from before the loop**, as the .m's
  `ngce(spin_system,...)` does: no coordinates and no couplings, and not
  hushed, because the .m leaves the reports of `ngce()` and `relaxation()` on.
- **The frame loop is hushed.** Nothing is printed between the report that
  opens the loop and the call to `ngce()`.

Two more claims are checked against references that owe nothing to the code
under test. For them the example runs to its end on the same three frames, with
a stand-in `ngce()` that returns zero matrices:

- **Each frame Hamiltonian is the dipolar Hamiltonian of that frame alone.**
  Its eigenvalues must be the differences E_i - E_j of the eigenvalues of the
  textbook three-proton dipolar Hamiltonian, written here from Pauli matrices
  and CODATA 2022 constants for that frame's coordinates. A commutation
  superoperator's spectrum is fixed by its Hamiltonian in any complete
  basis, and the example's basis (`approximation='none'`) is complete.
- **The analytical Redfield rates are MATLAB's.** `red_rates` depends only on
  the first frame, the .m's `ref_frame=1`, so it must equal what MATLAB
  Spinach captured from its own run of the full .m. A loop that leaves its
  couplings on `spin_system` sends the sum of every frame's couplings, plus
  the first frame's once more, into `relaxation()`.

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

from spintropy import assume, basis, create, hamiltonian, orientation
from spintropy.demodata import demodata_path
from spintropy.examples.relaxation_theory.from_md import sucrose_three_spins as example

# The shipped trajectory the example loads, dims (XYZ, spins, time)
TRAJECTORY_FILE = 'suc_three_spin_traj.mat'

# Frames A, B and A again, as indices into the shipped trajectory: 50 ns apart at its 2 ps step
FRAMES = [0, 25000, 0]

# The report that opens the frame loop
LOOP_MARKER = 'computing MD frame Hamiltonians...'

# MATLAB Spinach's red_rates for this example, as captured to ten decimals from
# its own run of sucrose_three_spins.m: diag of the analytical Redfield
# superoperator at the trajectory's first frame, in basis order
# fmt: off
MATLAB_RED_RATES = np.array([
     0.0000000000, -0.0596686907, -0.0585106955, -0.0596686907, -0.1791177753, -0.1866819816,
    -0.1659969456, -0.1393823702, -0.1756417594, -0.1636780226, -0.1586042674, -0.1636780226,
    -0.1791177753, -0.1393823702, -0.1659969456, -0.1866819816, -0.1272160398, -0.1584204358,
    -0.1807402881, -0.2048002431, -0.1768054134, -0.1591853190, -0.1533907402, -0.1391805345,
    -0.1444921615, -0.1184168111, -0.1224682222, -0.1360948274, -0.1008971909, -0.0632728374,
    -0.0880983169, -0.1083241707, -0.1247468359, -0.1794281771, -0.1779988818, -0.1794281771,
    -0.1454989736, -0.1418154322, -0.1271194943, -0.1070382026, -0.1333640710, -0.1164147893,
    -0.1110679294, -0.1164147893, -0.1454989736, -0.1070382026, -0.1271194943, -0.1418154322,
    -0.1272160398, -0.2048002431, -0.1807402881, -0.1584204358, -0.1008971909, -0.1083241707,
    -0.0880983169, -0.0632728374, -0.1444921615, -0.1360948274, -0.1224682222, -0.1184168111,
    -0.1768054134, -0.1391805345, -0.1533907402, -0.1591853190,
])
# fmt: on

# CODATA 2022: proton gyromagnetic ratio (rad/s/T), reduced Planck constant (J s), mu0/(4 pi) (N/A^2)
PROTON_GAMMA = 2.6752218708e8
REDUCED_PLANCK = 1.054571817e-34
MU0_OVER_FOUR_PI = 1.25663706127e-6 / (4 * np.pi)


class _StopAtNgce(Exception):
    """Raised by the stand-in ngce() once it has recorded its inputs."""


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


def _textbook_liouvillian_spectrum(coordinates: np.ndarray) -> np.ndarray:
    """Sorted E_i - E_j, in rad/s, of the dipolar Hamiltonian of protons at these coordinates (Angstrom, XYZ x spin)."""

    # Spin-1/2 operators, each embedded in the product space of all the spins
    single_spin = [
        0.5 * np.array([[0, 1], [1, 0]], dtype=complex),
        0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex),
        0.5 * np.array([[1, 0], [0, -1]], dtype=complex),
    ]
    n_spins = coordinates.shape[1]
    spin_ops = []
    for spin_idx in range(n_spins):
        embedded = []
        for component in single_spin:
            factors = [component if k == spin_idx else np.eye(2) for k in range(n_spins)]
            product = factors[0]
            for factor in factors[1:]:
                product = np.kron(product, factor)
            embedded.append(product)
        spin_ops.append(embedded)

    # H = sum over pairs of (mu0/4pi) gamma^2 hbar / r^3 * [S1.S2 - 3 (S1.n)(S2.n)]
    hamiltonian_hilbert = np.zeros((2**n_spins, 2**n_spins), dtype=complex)
    for first in range(n_spins):
        for second in range(first + 1, n_spins):
            bond = coordinates[:, second] - coordinates[:, first]
            distance = np.linalg.norm(bond)
            unit_bond = bond / distance
            prefactor = MU0_OVER_FOUR_PI * PROTON_GAMMA**2 * REDUCED_PLANCK / (distance * 1e-10) ** 3
            scalar_product = sum(spin_ops[first][axis] @ spin_ops[second][axis] for axis in range(3))
            first_along_bond = sum(unit_bond[axis] * spin_ops[first][axis] for axis in range(3))
            second_along_bond = sum(unit_bond[axis] * spin_ops[second][axis] for axis in range(3))
            hamiltonian_hilbert += prefactor * (scalar_product - 3 * first_along_bond @ second_along_bond)

    # The commutation superoperator's eigenvalues are all differences of the Hamiltonian's
    energies = np.linalg.eigvalsh(hamiltonian_hilbert)
    return np.sort((energies[:, None] - energies[None, :]).ravel())


@pytest.fixture(scope='module')
def loop_run():
    """Runs the example on frames A, B, A and returns what reached ngce() and what was printed."""

    # The three frames, cut from the shipped trajectory
    shipped = scipy.io.loadmat(demodata_path('traj', TRAJECTORY_FILE))
    reduced = {'traj': shipped['traj'][:, :, FRAMES], 'dt': shipped['dt']}
    real_loadmat = scipy.io.loadmat

    def reduced_loadmat(file_name, *args, **kwargs):
        """Serves the three frames for the trajectory file and passes every other file through."""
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
            example.sucrose_three_spins()

    return {'recorded': recorded, 'printed': printed.getvalue(), 'traj': reduced['traj']}


class TestEveryFrameStartsFromTheSameSpinSystem:
    """The .m's `spinsys_loc=spin_system` value copy."""

    def test_one_hamiltonian_per_frame(self, loop_run):
        assert len(loop_run['recorded']['H1']) == len(FRAMES)

    def test_the_two_frames_differ(self, loop_run):
        """Frames A and B give different Hamiltonians, so the identity below is not vacuous."""
        first, second, _ = loop_run['recorded']['H1']
        assert _relative_difference(second, first) > 1e-3

    def test_a_repeated_frame_gives_the_same_hamiltonian(self, loop_run):
        """Frame A after frame B must not carry the couplings of the frames before it."""
        first, _, third = loop_run['recorded']['H1']
        assert _relative_difference(third, first) < 1e-12

    def test_the_hamiltonian_is_the_one_a_fresh_spin_system_builds(self, loop_run):
        """Frame A's Hamiltonian, built independently from a new spin system at frame A's coordinates."""

        # A new spin system with frame A's coordinates, built as the example builds its own
        frame_a = loop_run['traj'][:, :, 0]
        sys = {'magnet': 14.1, 'isotopes': ['1H', '1H', '1H'], 'output': 'hush'}
        inter = {
            'relaxation': ['redfield'],
            'equilibrium': 'zero',
            'rlx_keep': 'labframe',
            'tau_c': [37e-12],
            'temperature': 298,
            'coordinates': [frame_a[:, k].astype(float) for k in range(3)],
        }
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
        spin_system = assume(spin_system, 'labframe')

        # Its anisotropic Hamiltonian at the zero orientation
        _, Q = hamiltonian(spin_system, compute_aniso=True)
        reference = orientation(Q, [0, 0, 0])

        assert _relative_difference(loop_run['recorded']['H1'][0], reference) < 1e-12
        assert _relative_difference(loop_run['recorded']['H1'][2], reference) < 1e-12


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
def full_run():
    """Runs the example to its end on frames A, B, A, and returns the frame Hamiltonians and the captured rates."""

    # The three frames, cut from the shipped trajectory
    shipped = scipy.io.loadmat(demodata_path('traj', TRAJECTORY_FILE))
    reduced = {'traj': shipped['traj'][:, :, FRAMES], 'dt': shipped['dt']}
    real_loadmat = scipy.io.loadmat

    def reduced_loadmat(file_name, *args, **kwargs):
        """Serves the three frames for the trajectory file and passes every other file through."""
        if str(file_name).endswith(TRAJECTORY_FILE):
            return reduced
        return real_loadmat(file_name, *args, **kwargs)

    # What the example hands to ngce() and to its capture
    recorded: dict[str, object] = {}

    def stand_in_ngce(spin_system, H0, H1, dt, tau_est, tol, calc_err=False):
        """Records the frame Hamiltonians and returns zero rates and zero errors."""
        recorded['H1'] = list(H1)
        dimension = H0.shape[0]
        return sps.csr_matrix((dimension, dimension)), sps.csr_matrix((dimension, dimension))

    def recording_capture(**outputs):
        """Records what the example captures."""
        recorded['capture'] = outputs

    # Run the whole example, keeping its reports and figure out of the way
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(scipy.io, 'loadmat', reduced_loadmat)
        patcher.setattr(example, 'ngce', stand_in_ngce)
        patcher.setattr(example, 'spinach_capture', recording_capture)
        plt.close('all')
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                example.sucrose_three_spins()
        finally:
            plt.close('all')

    return {'recorded': recorded, 'traj': reduced['traj']}


class TestEachFrameHamiltonianIsItsOwnFramesDipolarHamiltonian:
    """The .m's per-frame `spinsys_loc`, checked against the textbook dipolar Hamiltonian."""

    @pytest.mark.parametrize('frame_idx', range(len(FRAMES)))
    def test_the_spectrum_is_the_textbook_one(self, full_run, frame_idx):
        """A frame that carried an earlier frame's couplings would have a different spectrum."""

        # The textbook spectrum at this frame's coordinates
        coordinates = full_run['traj'][:, :, frame_idx].astype(float)
        expected = _textbook_liouvillian_spectrum(coordinates)

        # The spectrum of the frame Hamiltonian the example built
        frame_hamiltonian = _dense(full_run['recorded']['H1'][frame_idx])
        eigenvalues = np.linalg.eigvals(frame_hamiltonian)
        spectral_scale = np.max(np.abs(expected))
        assert np.max(np.abs(eigenvalues.imag)) < 1e-9 * spectral_scale
        assert np.max(np.abs(np.sort(eigenvalues.real) - expected)) < 1e-7 * spectral_scale


class TestTheRedfieldBranchReproducesMatlab:
    """The .m's `R_red=relaxation(spin_system)` after the reference frame's coordinates are loaded."""

    def test_red_rates_are_matlabs(self, full_run):
        red_rates = np.asarray(full_run['recorded']['capture']['red_rates']).ravel()
        np.testing.assert_allclose(red_rates, MATLAB_RED_RATES, rtol=1e-6, atol=1e-9)
