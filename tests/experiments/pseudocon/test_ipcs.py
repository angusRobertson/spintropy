"""Tests for src/spintropy/experiments/pseudocon/ipcs.py.

Two independent concerns live here.

**Mandatory-confine parity.** ipcs.m calls grumble() unconditionally
as its first statement, and its grumble makes ``parameters.confine``
MANDATORY. The confinement shell is therefore ALWAYS applied in MATLAB -- the
``isfield(parameters,'confine')`` guard in the body is unreachable defensive
code.

``_grumble`` refuses a missing ``confine`` as it refuses every other mandatory
field (equation, xyz, expt_pcs, xyz_all, box_cent, box_size, margins, sharpen,
chi). Without the check, omitting it would give a silent, successful run that
reconstructs a physically different UNCONFINED source density.

The body guard is kept, as the `.m` keeps its own unreachable one.

**Serial-vs-parallel equivalence for the confinement loop.**
Spinach's ``ipcs.m`` confines in a bare ``parfor m=1:size(parameters.xyz_all,1)``
whose two statements are MATLAB reduction variables under ``|``. ``ipcs`` runs it through
the house ``parfor()`` motif, one batch of atoms per worker: the module-level
body ``_ipcs_shells`` ORs the per-atom body ``_ipcs_algorithm`` over its batch,
so that each worker returns one pair of grid-sized cubes rather than one pair
per atom. The per-atom body is what the first tests exercise directly -- the
surrounding ``ipcs()`` runs a full 3D Tikhonov reconstruction and takes minutes,
which no unit test can afford.

The claims pinned here:

- **The two paths give bit-identical answers.** The same body object runs
  serially and on the pool, and the fold is client-side in item order on both,
  so anything but exact equality would mean the motif has leaked state.
  Asserted with ``np.array_equal``, not ``allclose``.
- **The fold equals the hand-rolled serial loop.** A plain ``for`` over
  ``reject_region = reject_region | (distance < confine[0])`` is written out
  here, independently of the body, and both paths must reproduce it.
- **The preallocated accumulators are not mutated.** The `.m`
  preallocates ``false(size(soln_box))`` twice and those two arrays are passed
  as ``initial``. ``|`` allocates, so the fold must leave them all-False.
- **The body writes through to nothing.** ``X``, ``Y``, ``Z``, ``xyz_all`` and
  ``confine`` ride the broadcast tuple. The serial path hands the body the live
  objects, so a write-through would be invisible on the parallel path and
  destructive on the serial one -- the exact class of bug the motif abolishes.
  ``X``, ``Y`` and ``Z`` are read again at ``ipcs.py`` after the loop, by the
  guess interpolation, so a write-through there would corrupt the initial guess.
- **The parallel path really forks, and really runs this module's code.** A
  stand-in for the module's ``np`` -- whose ``sqrt`` returns the process id
  instead of a distance -- turns the two returned shells into a "was this the
  client process" flag, so a silent serial fallback cannot pass as a green tick.
- **The real call site is wired the right way round.** Everything above drives
  ``_ipcs_algorithm`` through a ``parfor()`` call this file builds itself, which
  leaves the one in ``ipcs.py`` unguarded: transposing the reduction's two slots
  or the ``reject_region, accept_region =`` unpack would swap the rejection and
  acceptance shells -- a silent inversion of the variational volume -- and every
  test above would still pass. ``TestTheRealCallSiteIsWired`` runs ``ipcs()``
  itself, so the call site is pinned rather than re-created.
- **The batched volume is the union of every atom's shells.**
  ``TestTheVariationalVolumeIsTheUnionOfEveryAtomsShells`` runs ``ipcs()`` on
  random nuclei, atoms and radii, on grids of an odd and an even number of
  points, with one atom, none, fewer atoms than workers, and atoms whose shells
  miss the grid, and compares the two regions bit for bit with the .m's
  per-atom loop written out here, on the serial and the parallel path.
- **The pool is handed one batch per worker.**
  ``TestThePoolIsHandedOneBatchOfAtomsPerWorker`` records what ``ipcs()`` hands
  ``parfor()``: the batch body, at most one item per worker, each a
  one-dimensional array of atom indices, between them every atom once, and as
  many as there are workers while the atoms last, shared out evenly.

Coverage: SCOPE31-PARTIAL. The confine check, the parfor loop, and the
optimisation on the unit-test fixtures: ``TestARealSolve`` and
``TestARealSolveAgainstTheExactMinimiser`` run scipy's ``minimize`` for real.
Elsewhere ``ipcs()`` runs end to end with ``minimize`` and the steps after it
stubbed, so the operator construction and the PCS back-calculation execute
without being asserted on.
The corpus examples ``nmr_paramag/carb_anh/*`` and
``nmr_paramag/calbindin/tm_1igv_{distr_fit,lcurve}.py`` are what exercise those
at full size.

**The GPU option.** ``ipcs.m`` reads ``parameters.gpu`` and uses the card
directly: ``parameters.gpu=logical(gpuDeviceCount)``, then ``gpuDevice()``. Here
the device is the backend of the process, so ``ipcs()`` starts that backend
itself when the option is set and a device answers, in a pool worker as in the
client, and leaves it running. The last classes of this file pin three things.
With no device nothing changes: the report line, the backend, the loop handed
to the pool and every number are those of a run that did not ask. With a
device (a stand-in ``cupy`` module that counts one) the start-up selects the GPU
backend once, on the current device, and each way it can fail falls back with
the same line. And with the backend started, the objective, the Hessian product
and the back-calculation run on stand-in device arrays, which refuse to mix
with host arrays as CuPy's do, and give the host path's numbers bit for bit.
One test runs the same comparison on CuPy itself, on a node that has a device,
and skips elsewhere.

**The steps after the optimiser.** Where ``ipcs()`` formed the Hessian as a
matrix, it continues from ``trust-constr``'s answer with Newton steps inside
the lower bound of zero (``DIV: b5d0cace2b1a1d70ee91bd``). The classes after
``TestARealSolveAgainstTheExactMinimiser`` pin them from outside. On small
problems built by hand, whose minimisers are known from the Karush-Kuhn-Tucker
conditions or from scipy's NNLS: the step of the quadratic model, the shifted
solve under it, the search that shortens a step, the two stopping tests, and
the edges (an empty start, a start below the bound, a Hessian with no Cholesky
factor, a trial the objective cannot evaluate, a step that climbs). And in
``ipcs()`` itself: that the steps are run without the contrast term and with
the matrix, and not otherwise, what they are handed, that their answer is the
cube, that the answer of a convex solve is the exact minimiser, and that the
terms returned are the answer's.

**The root steps after the optimiser.** With the contrast term, whatever form
the Hessian takes, ``ipcs()`` continues instead to a root of the natural
residual of the gradient its objective returns (``DIV: 36290bb12fd84fe9fb7877``).
That gradient holds the contrast term's pivot fixed, so its Jacobian is the
Hessian plus one column, which ``ipcs()`` hands the steps. The classes after
``_the_terms_are_the_answers`` pin them from outside: the column, and the
Jacobian inside the steps, against central differences of the returned
gradient; the step against the semismooth Newton system, and GMRES's stop at
its absolute tolerance; the end on the known root of small hand-made problems,
and on a root of the unit-test fixtures that is the same from several starts,
measured by its natural residual; each way the steps can end short of a root;
what an end at a root returns, by either of their tests, and the optimiser's
answer in its place where the root's residual or objective is above that
answer's; their printed line; and, on a real solve,
that their answer is the cube and the terms returned are its terms. Every test
that stubs the optimiser stubs both kinds of steps with it
(``_stub_the_optimiser``), unless it says that it runs them.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import re
import signal
import sys
import types

import numpy as np
import scipy.fft
import scipy.interpolate as sps_interp
import scipy.sparse as sps
import pytest
from _device_standin import DeviceArray, DeviceBackend
from conftest import needs_a_pool as _needs_a_pool
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import Bounds, OptimizeResult, nnls
from scipy.optimize import minimize as scipy_minimize

from spintropy import parfor, poolsize
from spintropy.experiments.pseudocon import ipcs as ipcs_module
from spintropy.experiments.pseudocon.ipcs import _grumble, _ipcs_algorithm
from spintropy.kernel.backend import backend_is_gpu, get_backend
from spintropy.kernel.backend._numpy_backend import NumpyBackend


def _parameters(**overrides):
    """A parameter set that satisfies every other _grumble check."""
    parameters = {
        'gpu': False,
        'equation': 'kuprov',
        'xyz': np.zeros((4, 3)),
        'expt_pcs': np.zeros(4),
        'xyz_all': np.zeros((10, 3)),
        'plot': [],
        'box_cent': np.zeros(3),
        'box_size': np.ones(3) * 20.0,
        'margins': np.ones(6),
        'confine': np.array([1.0, 3.0]),
        'sharpen': 1.0,
        'chi': np.eye(3),
    }
    parameters.update(overrides)
    return parameters


def test_complete_parameter_set_is_accepted():
    _grumble(_parameters(), 64, 0.23)


@pytest.mark.parametrize(
    'plot', [[], ['diagnostics'], ['diagnostics', 'density', 'molecule', 'tightzoom', 'box'], ['box', 'box']]
)
def test_every_plot_option_of_the_m_is_accepted(plot):
    """The examples' two spellings, the empty list and all five, and a repeat, which setdiff ignores."""
    _grumble(_parameters(plot=plot), 64, 0.23)


def test_a_missing_plot_field_is_refused():
    """ipcs.m's grumble requires parameters.plot."""
    parameters = _parameters()
    del parameters['plot']
    with pytest.raises(ValueError, match=r"visualisation options must be supplied in parameters\['plot'\] field"):
        _grumble(parameters, 64, 0.23)


@pytest.mark.parametrize('plot', ['box', ('box',), None, ['box', 1]])
def test_a_plot_field_that_is_not_a_list_of_strings_is_refused(plot):
    """iscell and cellfun(@ischar): a bare string is not a cell array, nor is a list with a number in it one of text."""
    with pytest.raises(ValueError, match=r"all elements of parameters\['plot'\] list must be character strings"):
        _grumble(_parameters(plot=plot), 64, 0.23)


def test_an_unknown_plot_option_is_refused():
    """setdiff against the .m's five names: an option nothing would draw is not accepted silently."""
    with pytest.raises(ValueError, match=r"valid elements of parameters\['plot'\] are 'diagnostics'"):
        _grumble(_parameters(plot=['density', 'wireframe']), 64, 0.23)


def test_missing_confine_is_rejected():
    """MATLAB errors; without the check an unconfined source would be reconstructed."""
    parameters = _parameters()
    del parameters['confine']
    with pytest.raises(ValueError, match='source confinement radii must be supplied'):
        _grumble(parameters, 64, 0.23)


@pytest.mark.parametrize(
    'bad, why',
    [
        (np.array([1.0]), 'one element'),
        (np.array([1.0, 2.0, 3.0]), 'three elements'),
        (np.array([-1.0, 12.0]), 'negative radius'),
    ],
)
def test_malformed_confine_is_rejected(bad, why):
    with pytest.raises(ValueError, match='must be a real vector with two non-negative elements.'):
        _grumble(_parameters(confine=bad), 64, 0.23)


def test_docstring_no_longer_advertises_confine_as_optional():
    """The module docstring documents 'confine' and does not call it optional."""
    import spintropy.experiments.pseudocon.ipcs as ipcs_mod

    confine_lines = [line for line in (ipcs_mod.__doc__ or '').splitlines() if "'confine'" in line]
    assert confine_lines, "the module docstring should still document 'confine'"
    assert not any('optional' in line for line in confine_lines), 'confine is mandatory in MATLAB (ipcs.m:537-542)'


# The parallel path needs a real pool: under `taskset -c 0` or SPINTROPY_SERIAL
# a serial fallback would pass without exercising anything. Imported from
# tests/conftest.py, which owns the one definition, so it cannot drift
needs_a_pool = _needs_a_pool

# Smallest operand set that still exercises the loop: seven atoms scattered
# through a six-point-per-axis coordinate grid
NPOINTS = 6
NATOMS = 7


def _operands():
    """Build (X, Y, Z, xyz_all, confine) as ipcs() assembles them.

    The grid is the .m's ndgrid at NPOINTS points per axis; the
    radii are chosen so that both shells are partial -- neither empty nor the
    whole cube -- which test_the_shells_are_not_degenerate pins.
    """
    axis = np.linspace(-5.0, 5.0, NPOINTS)
    X, Y, Z = np.meshgrid(axis, axis, axis, indexing='ij')
    rng = np.random.default_rng(20260728)
    xyz_all = rng.uniform(-5.0, 5.0, size=(NATOMS, 3))
    confine = np.array([2.0, 4.0])
    return X, Y, Z, xyz_all, confine


def _preallocation():
    """The two accumulators, as ipcs() preallocates them."""
    return np.zeros((NPOINTS,) * 3, dtype=bool), np.zeros((NPOINTS,) * 3, dtype=bool)


def _confinement_loop(serial, X, Y, Z, xyz_all, confine, initial):
    """The per-atom loop of the .m through parfor(), with the gate placed under test control."""
    return parfor(
        _ipcs_algorithm,
        range(xyz_all.shape[0]),
        (X, Y, Z, xyz_all, confine),
        reduction=lambda a, b: (a[0] | b[0], a[1] | b[1]),
        initial=initial,
        serial=serial,
    )


def _hand_rolled(X, Y, Z, xyz_all, confine):
    """The serial confinement loop, written out independently of the body."""
    reject_region = np.zeros(X.shape, dtype=bool)
    accept_region = np.zeros(X.shape, dtype=bool)
    for m in range(xyz_all.shape[0]):
        distance = np.sqrt((X - xyz_all[m, 0]) ** 2 + (Y - xyz_all[m, 1]) ** 2 + (Z - xyz_all[m, 2]) ** 2)
        reject_region = reject_region | (distance < confine[0])
        accept_region = accept_region | (distance < confine[1])
    return reject_region, accept_region


class _PidReportingNumpy:
    """Stand-in for the ipcs module's `np`, whose sqrt reports the running process.

    Only `sqrt` is reached by the body; the rest of the expression uses ndarray
    operators. Installed on the module before the fork, so the workers inherit
    the patched module dictionary along with the address space.
    """

    @staticmethod
    def sqrt(x):
        return np.full(x.shape, float(os.getpid()))


class TestTheTwoPathsAgree:
    """The same body object, run either way, gives the same answer."""

    def test_serial_and_parallel_results_are_identical(self):
        X, Y, Z, xyz_all, confine = _operands()
        serial = _confinement_loop(False, X, Y, Z, xyz_all, confine, _preallocation())
        concurrent = _confinement_loop(True, X, Y, Z, xyz_all, confine, _preallocation())
        for shell_serial, shell_concurrent in zip(serial, concurrent, strict=True):
            assert shell_serial.shape == (NPOINTS,) * 3
            assert shell_serial.dtype == np.dtype(bool)
            assert np.array_equal(shell_serial, shell_concurrent)

    def test_the_shells_are_not_degenerate(self):
        """Guard the equivalence test above: two all-False cubes would pass it trivially."""
        X, Y, Z, xyz_all, confine = _operands()
        reject_region, accept_region = _confinement_loop(False, X, Y, Z, xyz_all, confine, _preallocation())
        for shell in (reject_region, accept_region):
            assert np.any(shell) and not np.all(shell)
        assert not np.array_equal(reject_region, accept_region)

    @pytest.mark.parametrize('serial', [True, False])
    def test_no_atoms_returns_the_preallocation(self, serial):
        """A zero-row xyz_all: the .m's degenerate range, answered by `initial`."""
        X, Y, Z, _, confine = _operands()
        initial = _preallocation()
        reject_region, accept_region = _confinement_loop(serial, X, Y, Z, np.zeros((0, 3)), confine, initial)
        assert not np.any(reject_region)
        assert not np.any(accept_region)


class TestTheFoldMatchesTheHandRolledLoop:
    """Both paths reproduce the plain `for` loop of `_hand_rolled`."""

    @pytest.mark.parametrize('serial', [True, False])
    def test_the_union_matches(self, serial):
        X, Y, Z, xyz_all, confine = _operands()
        expected_reject, expected_accept = _hand_rolled(X, Y, Z, xyz_all, confine)
        reject_region, accept_region = _confinement_loop(serial, X, Y, Z, xyz_all, confine, _preallocation())
        assert np.array_equal(reject_region, expected_reject)
        assert np.array_equal(accept_region, expected_accept)


class TestThePreallocationIsNotMutated:
    """`|` allocates, so the two arrays passed as `initial` must survive all-False."""

    @pytest.mark.parametrize('serial', [True, False])
    def test_initial_survives_the_fold(self, serial):
        X, Y, Z, xyz_all, confine = _operands()
        initial = _preallocation()
        reject_region, accept_region = _confinement_loop(serial, X, Y, Z, xyz_all, confine, initial)

        # The accumulators the caller preallocated are untouched
        assert not np.any(initial[0])
        assert not np.any(initial[1])

        # And the answer is a fresh pair, not those two arrays written into
        assert reject_region is not initial[0]
        assert accept_region is not initial[1]


class TestTheBodyDoesNotWriteThrough:
    """Broadcast operands survive the call unchanged, on both paths."""

    @pytest.mark.parametrize('serial', [True, False])
    def test_broadcast_operands_are_unchanged(self, serial):
        X, Y, Z, xyz_all, confine = _operands()

        # Snapshot everything the body can reach before the call
        before = [array.copy() for array in (X, Y, Z, xyz_all, confine)]

        _confinement_loop(serial, X, Y, Z, xyz_all, confine, _preallocation())

        # Nothing the caller owns may have moved
        for array, snapshot in zip((X, Y, Z, xyz_all, confine), before, strict=True):
            assert np.array_equal(array, snapshot)


class TestTheParallelPathReallyForks:
    """A serial fallback must not be able to pass as a green tick."""

    @staticmethod
    def _ran_in_this_process(monkeypatch, serial):
        """Run the body with a pid-reporting sqrt; True where the client ran it.

        With `distance` filled by the process id, the radii `[pid, pid+0.5]`
        make `accept & ~reject` true exactly where the running process is the
        client one, whichever way the two pids compare.
        """
        X, Y, Z, xyz_all, _ = _operands()
        monkeypatch.setattr(ipcs_module, 'np', _PidReportingNumpy)
        confine = np.array([float(os.getpid()), os.getpid() + 0.5])
        results = parfor(_ipcs_algorithm, range(NATOMS), (X, Y, Z, xyz_all, confine), serial=serial)
        return [accept & ~reject for reject, accept in results]

    @needs_a_pool
    def test_the_body_runs_in_other_processes(self, monkeypatch):
        for flags in self._ran_in_this_process(monkeypatch, serial=False):
            assert not np.any(flags)

    def test_gate_false_runs_the_body_here(self, monkeypatch):
        for flags in self._ran_in_this_process(monkeypatch, serial=True):
            assert np.all(flags)


# Smallest grid _grumble accepts is npoints=11; twelve keeps the cube even.
# With `minimize` stubbed the whole of ipcs() runs in well under a second at
# this size, so the real call site can be driven rather than re-created.
IPCS_NPOINTS = 12


def _ipcs_parameters(confine=(1.5, 4.0)):
    """A complete parameter set for a real ipcs() call, sized for a unit test.

    Nine PCS-active nuclei among thirty-seven atoms, with radii chosen so that
    the variational volume comes out neither empty nor the whole solution box.
    """
    rng = np.random.default_rng(20260728)
    xyz = rng.uniform(-4.0, 4.0, size=(9, 3))
    xyz_all = rng.uniform(-4.0, 4.0, size=(37, 3))
    expt_pcs = rng.normal(0.0, 1.0, size=9)
    return {
        'gpu': False,
        'equation': 'kuprov',
        'plot': [],
        'xyz': xyz,
        'xyz_all': xyz_all,
        'expt_pcs': expt_pcs,
        'chi': np.diag([1.0e-32, 1.0e-32, -2.0e-32]),
        'margins': 2.0 * np.ones(6),
        'box_cent': np.zeros(3),
        'box_size': 12.0 * np.ones(3),
        'confine': np.asarray(confine, dtype=float),
        'sharpen': 0.0,
    }


def _grid_of_the_m(parameters, npoints):
    """The coordinate grid of the .m, rebuilt without calling ipcs().

    The axis ranges and the ndgrid are transcribed from the .m, so the grid
    is independent of ipcs.py.
    """
    xyz = parameters['xyz']
    margins = parameters['margins']
    ranges = [
        np.min(xyz[:, 0]) - margins[0],
        np.max(xyz[:, 0]) + margins[1],
        np.min(xyz[:, 1]) - margins[2],
        np.max(xyz[:, 1]) + margins[3],
        np.min(xyz[:, 2]) - margins[4],
        np.max(xyz[:, 2]) + margins[5],
    ]
    return np.meshgrid(
        np.linspace(ranges[0], ranges[1], npoints),
        np.linspace(ranges[2], ranges[3], npoints),
        np.linspace(ranges[4], ranges[5], npoints),
        indexing='ij',
    )


def _expected_active_space(parameters, npoints):
    """The variational volume of the .m, rebuilt without calling ipcs().

    The coordinate grid comes from _grid_of_the_m and the solution box is
    transcribed from the .m; the two shells come from _hand_rolled above.
    Independent of ipcs.py, so it can adjudicate what ipcs.py produced.
    """
    X, Y, Z = _grid_of_the_m(parameters, npoints)
    box_cent = parameters['box_cent']
    box_size = parameters['box_size']
    soln_box = (
        (X > (box_cent[0] - box_size[0] / 2))
        & (X < (box_cent[0] + box_size[0] / 2))
        & (Y > (box_cent[1] - box_size[1] / 2))
        & (Y < (box_cent[1] + box_size[1] / 2))
        & (Z > (box_cent[2] - box_size[2] / 2))
        & (Z < (box_cent[2] + box_size[2] / 2))
    )
    reject_region, accept_region = _hand_rolled(X, Y, Z, parameters['xyz_all'], parameters['confine'])
    return soln_box & (~reject_region) & accept_region


class _RecordingMinimize:
    """Stand-in for scipy's minimize that hands back the guess it was given.

    ipcs() reads only ``result.x``. Returning ``x0`` untouched keeps the
    optimiser run out of these tests: the optimisation sits downstream of the
    loop and is not what they pin. With ``answer`` given, a function of the
    guess, what it returns is handed back instead.

    It also captures everything handed to the optimiser, so the objective,
    the gradient and the Hessian-vector product can be exercised directly --
    they are closures over ipcs()'s locals and are unreachable any other way.
    """

    def __init__(self, answer=None):
        self.answer = answer
        self.n_active = None
        self.fun = None
        self.x0 = None
        self.x = None
        self.jac = None
        self.hess = None
        self.hessp = None
        self.bounds = None
        self.method = None
        self.callback = None
        self.options = None
        self.steps = None
        self.root_steps = None

    def __call__(self, fun, x0, **kwargs):
        self.n_active = len(x0)
        self.fun = fun
        self.x0 = np.asarray(x0, dtype=float)
        self.x = self.x0 if self.answer is None else self.answer(self.x0)
        self.jac = kwargs.get('jac')
        self.hess = kwargs.get('hess')
        self.hessp = kwargs.get('hessp')
        self.bounds = kwargs.get('bounds')
        self.method = kwargs.get('method')
        self.callback = kwargs.get('callback')
        self.options = kwargs.get('options')
        return types.SimpleNamespace(x=self.x)


class _RecordingSteps:
    """Stand-in for the steps ipcs() takes after the optimiser: records what it is handed, and hands the start back.

    Without the contrast term, where ipcs() formed the Hessian as a matrix,
    it continues from the optimiser's answer with Newton steps inside the bound
    (``DIV: b5d0cace2b1a1d70ee91bd``). Run for real from the uniform guess
    that ``_RecordingMinimize`` returns, those steps would solve the problem,
    which is not what a test that stubs the optimiser pins. Handing the start
    back leaves ipcs()'s answer the optimiser's. With ``answer`` given, a
    function of the start, what it returns is handed back instead.
    """

    def __init__(self, answer=None):
        self.answer = answer
        self.calls: list[types.SimpleNamespace] = []

    def __call__(self, objective, start, hessian, bounded, function_tolerance, step_tolerance):
        self.calls.append(
            types.SimpleNamespace(
                objective=objective,
                start=start,
                hessian=hessian,
                bounded=bounded,
                function_tolerance=function_tolerance,
                step_tolerance=step_tolerance,
            )
        )
        return start if self.answer is None else self.answer(start)


class _RecordingRootSteps:
    """Stand-in for the root steps ipcs() takes under the contrast term: records what it is handed, returns the start.

    With the contrast term ipcs() continues from the optimiser's answer to a
    root of the natural residual of the gradient its objective returns
    (``DIV: 36290bb12fd84fe9fb7877``). Run for real from the guess that
    ``_RecordingMinimize`` returns, those steps would move it, which is not
    what a test that stubs the optimiser pins. With ``answer`` given, a
    function of the start, what it returns is handed back instead.
    """

    def __init__(self, answer=None):
        self.answer = answer
        self.calls: list[types.SimpleNamespace] = []

    def __call__(self, objective, start, hessian, hessian_product, pivot_column, bounded):
        self.calls.append(
            types.SimpleNamespace(
                objective=objective,
                start=start,
                hessian=hessian,
                hessian_product=hessian_product,
                pivot_column=pivot_column,
                bounded=bounded,
            )
        )
        return start if self.answer is None else self.answer(start)


def _stub_the_optimiser(monkeypatch, optimiser_answer=None, steps_answer=None, root_steps_answer=None):
    """Put recording stand-ins on minimize and on both kinds of steps after it.

    Returns minimize's, with the quadratic steps' as its `.steps` and the root
    steps' as its `.root_steps`.
    """
    recorder = _RecordingMinimize(optimiser_answer)
    recorder.steps = _RecordingSteps(steps_answer)
    recorder.root_steps = _RecordingRootSteps(root_steps_answer)
    monkeypatch.setattr(ipcs_module, 'minimize', recorder)
    monkeypatch.setattr(ipcs_module, '_finish_solve', recorder.steps)
    monkeypatch.setattr(ipcs_module, '_finish_contrast_solve', recorder.root_steps)
    return recorder


class TestTheRealCallSiteIsWired:
    """ipcs() itself is run, so its own parfor call is pinned.

    Every test above builds its own parfor() invocation, so none of them would
    notice if the real one were transposed. These do.
    """

    @pytest.mark.parametrize('force_serial', [False, True])
    def test_the_variational_volume_reaches_the_active_space(self, monkeypatch, force_serial):
        """ipcs() optimises over exactly `soln_box & ~reject_region & accept_region`.

        `force_serial` only ever ADDS a constraint: False leaves the choice to
        the environment (a pool, wherever one is available), True pins the
        serial path. The two must agree, because the answer may not depend on
        which path parfor() took.

        The optimiser's stand-in hands back the uniform Kuprov guess, which is
        strictly positive, and the stand-in for the steps after it hands that
        back in turn. So every active point of `source_cube` is non-zero, and
        the cube's support IS the active space.
        """
        if force_serial:
            monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        recorder = _stub_the_optimiser(monkeypatch)

        parameters = _ipcs_parameters()
        source_cube = ipcs_module.ipcs(parameters, IPCS_NPOINTS, 0.34)[0]
        expected = _expected_active_space(parameters, IPCS_NPOINTS)

        # Guard the assertions below: an empty or a full cube would pass trivially
        assert 0 < np.count_nonzero(expected) < IPCS_NPOINTS**3

        # Guard the premise: the guess is positive everywhere, and the steps were handed it and handed it back
        assert np.all(recorder.x0 > 0)
        assert len(recorder.steps.calls) == 1
        assert recorder.steps.calls[0].start is recorder.x

        # The space ipcs() optimised over is the variational volume, point for point
        assert recorder.n_active == np.count_nonzero(expected)
        assert np.array_equal(source_cube != 0, expected)

    def test_the_steps_after_the_optimiser_leave_everything_outside_the_active_space_zero(self, monkeypatch):
        """The same volume with the steps run for real, which put points of the active space on the bound.

        The cube's support is then inside the active space and no longer all
        of it, and the density is nowhere negative.
        """
        recorder = _RecordingMinimize()
        monkeypatch.setattr(ipcs_module, 'minimize', recorder)

        # The steps end in a second or two, so one still running after a minute fails instead of stalling the suite
        parameters = _ipcs_parameters()
        with _within(60):
            source_cube = ipcs_module.ipcs(parameters, IPCS_NPOINTS, 0.34)[0]
        expected = _expected_active_space(parameters, IPCS_NPOINTS)
        assert recorder.n_active == np.count_nonzero(expected)

        # Nothing outside the volume, something inside it, and points of it on the bound at exactly zero
        assert not np.any(source_cube[~expected])
        assert np.any(source_cube[expected] > 0)
        assert np.any(source_cube[expected] == 0)
        assert np.all(source_cube >= 0)

    def test_reversing_the_radii_empties_the_variational_volume(self, monkeypatch):
        """The signature that a transposed call site would produce.

        With confine=[4.0, 1.5] the rejection shell contains the acceptance
        shell, so `~reject_region & accept_region` is empty. Swapping the two
        shells anywhere between the body's return and the soln_box update maps
        the test above onto exactly this case -- which is what gives it teeth.
        """
        recorder = _stub_the_optimiser(monkeypatch)

        parameters = _ipcs_parameters(confine=(4.0, 1.5))
        source_cube = ipcs_module.ipcs(parameters, IPCS_NPOINTS, 0.34)[0]

        assert recorder.n_active == 0
        assert not np.any(source_cube)

    def test_an_empty_variational_volume_asks_for_no_bounds(self, monkeypatch):
        """Scipy 1.18 refuses a `Bounds` of empty arrays, so on any scipy none may be asked for."""

        def refuse(*args, **kwargs):
            raise AssertionError('a Bounds was built with nothing to bound')

        monkeypatch.setattr(ipcs_module, 'Bounds', refuse)
        recorder = _stub_the_optimiser(monkeypatch)

        ipcs_module.ipcs(_ipcs_parameters(confine=(4.0, 1.5)), IPCS_NPOINTS, 0.34)
        assert recorder.n_active == 0


# ---------------------------------------------------------------------------
# One batch of atoms per worker: ipcs() hands the pool an array of atom indices per
# worker, each worker returns the union of its batch's shells, and the client ORs those
# ---------------------------------------------------------------------------


class _RecordingParfor:
    """Stands in for ipcs()'s parfor: calls the real one, and records what it was handed and what it answered."""

    def __init__(self):
        self.calls: list[types.SimpleNamespace] = []

    def __call__(self, body, items, broadcast, **options):
        items = list(items)
        answer = parfor(body, items, broadcast, **options)
        self.calls.append(types.SimpleNamespace(body=body, items=items, broadcast=broadcast, answer=answer))
        return answer


def _a_pool_of(monkeypatch, width):
    """Make ipcs() read `width` workers from poolsize(), or leave it the real one when `width` is None.

    Returns the width ipcs() reads. Only ipcs()'s own reading is replaced:
    parfor() still sizes the session pool from the real poolsize(), so a
    width wider than the CPUs hands the pool more batches than it has workers,
    and a width of zero is what poolsize() answers inside a worker.
    """
    if width is None:
        return poolsize()
    monkeypatch.setattr(ipcs_module, 'poolsize', lambda: width, raising=False)
    return width


def _batching_parameters(n_near, n_far, seed):
    """A complete parameter set on random nuclei, margins, atoms and radii.

    The first `n_near` atoms lie among the nuclei, so their shells cut the
    grid. The last `n_far` lie at least 93 Angstrom outside it in every
    coordinate, so their shells hold no point of it, and with several workers
    whole batches are made of them.
    """
    rng = np.random.default_rng(seed)
    parameters = _ipcs_parameters()
    parameters['xyz'] = rng.uniform(-4.0, 4.0, size=(9, 3))
    parameters['margins'] = rng.uniform(1.0, 3.0, size=6)
    near_atoms = rng.uniform(-4.0, 4.0, size=(n_near, 3))
    far_atoms = rng.uniform(100.0, 200.0, size=(n_far, 3)) * rng.choice([-1.0, 1.0], size=(n_far, 3))
    parameters['xyz_all'] = np.concatenate([near_atoms, far_atoms])
    parameters['confine'] = np.array([rng.uniform(0.8, 1.5), rng.uniform(2.0, 3.0)])
    return parameters


def _the_volume_ipcs_builds(monkeypatch, parameters, npoints):
    """Run ipcs() with the optimiser stubbed; return what its one parfor() call was handed and answered."""
    _choose_curvature(monkeypatch, 'product')
    _stub_the_optimiser(monkeypatch)
    recorder = _RecordingParfor()
    monkeypatch.setattr(ipcs_module, 'parfor', recorder)
    ipcs_module.ipcs(parameters, npoints, 0.0)
    assert len(recorder.calls) == 1
    return recorder.calls[0]


# Grids of an odd and of an even number of points, from no atom to many, fewer atoms than
# workers, a pool of one and of none, and batches whose atoms have no shell inside the grid
BATCHING_CASES = [
    pytest.param(13, 37, 0, None, 1, id='odd_grid_many_atoms_the_real_pool'),
    pytest.param(12, 37, 0, 3, 2, id='even_grid_many_atoms_three_workers'),
    pytest.param(11, 1, 0, None, 3, id='one_atom'),
    pytest.param(13, 3, 0, 8, 4, id='fewer_atoms_than_workers'),
    pytest.param(11, 5, 0, 5, 5, id='as_many_workers_as_atoms'),
    pytest.param(13, 5, 6, 4, 6, id='whole_batches_with_no_shell_in_the_grid'),
    pytest.param(11, 0, 4, 2, 7, id='no_shell_in_the_grid'),
    pytest.param(11, 0, 0, 4, 8, id='no_atoms'),
    pytest.param(13, 9, 0, 1, 9, id='one_worker'),
    pytest.param(13, 9, 0, 0, 10, id='a_poolsize_of_zero'),
]


class TestTheVariationalVolumeIsTheUnionOfEveryAtomsShells:
    """The two regions ipcs() builds are the OR of every atom's two shells, bit for bit, however it batches the atoms.

    The expected regions are the .m's per-atom loop, written out in this file
    on the .m's grid, so they do not depend on how ipcs.py groups the atoms.
    Where ipcs() hands parfor() fewer than two items, parfor() runs serially
    on either path, as it does for any loop of one item.
    """

    @pytest.mark.parametrize('path', ['serial', pytest.param('parallel', marks=needs_a_pool)])
    @pytest.mark.parametrize('npoints, n_near, n_far, width, seed', BATCHING_CASES)
    def test_the_regions_are_the_or_of_every_atoms_shells(self, monkeypatch, npoints, n_near, n_far, width, seed, path):
        if path == 'serial':
            monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        _a_pool_of(monkeypatch, width)
        parameters = _batching_parameters(n_near, n_far, seed)

        # The per-atom OR of the .m, on the grid of the .m, computed without ipcs.py
        X, Y, Z = _grid_of_the_m(parameters, npoints)
        expected = _hand_rolled(X, Y, Z, parameters['xyz_all'], parameters['confine'])

        # Guard the comparison: the far atoms have no shell in the grid, and the near ones partial shells
        far_shells = _hand_rolled(X, Y, Z, parameters['xyz_all'][n_near:], parameters['confine'])
        assert not np.any(far_shells[0]) and not np.any(far_shells[1])
        for expected_region in expected:
            assert np.any(expected_region) == (n_near > 0)
            assert not np.all(expected_region)

        # The regions the pool and the client between them built
        call = _the_volume_ipcs_builds(monkeypatch, parameters, npoints)
        for region, expected_region in zip(call.answer, expected, strict=True):
            assert region.shape == (npoints,) * 3
            assert region.dtype == np.dtype(bool)
            assert np.array_equal(region, expected_region)


class TestThePoolIsHandedOneBatchOfAtomsPerWorker:
    """At most one item per worker, each an array of atom indices, between them holding every atom once.

    A pool handed one item per atom returns two grid-sized cubes per atom to
    the client, which ORs them in one at a time; a batch per worker returns
    one pair per worker.
    """

    @pytest.mark.parametrize(
        'n_atoms, width', [(37, None), (37, 1), (37, 3), (37, 64), (3, 8), (1, 4), (0, 4), (37, 0)]
    )
    def test_no_more_batches_than_workers_and_every_atom_in_one(self, monkeypatch, n_atoms, width):
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        read_width = _a_pool_of(monkeypatch, width)
        call = _the_volume_ipcs_builds(monkeypatch, _batching_parameters(n_atoms, 0, n_atoms), IPCS_NPOINTS)

        # No more items than workers; a poolsize() of zero, as inside a worker, still takes one
        assert len(call.items) <= max(1, read_width)

        # Each item is a one-dimensional array of atom indices
        for batch in call.items:
            assert isinstance(batch, np.ndarray)
            assert batch.ndim == 1
            assert np.issubdtype(batch.dtype, np.integer)

        # Between them the batches hold every atom once
        handed = np.concatenate([np.zeros(0, dtype=int), *call.items])
        assert np.array_equal(np.sort(handed), np.arange(n_atoms))

        # And each is handed to the body that unions the shells of a batch
        assert call.body is getattr(ipcs_module, '_ipcs_shells', None)

    @pytest.mark.parametrize('n_atoms, width', [(37, None), (37, 2), (37, 3), (37, 8), (9, 9), (3, 8), (1, 4)])
    def test_every_worker_has_a_batch_while_the_atoms_last_and_they_are_shared_evenly(
        self, monkeypatch, n_atoms, width
    ):
        """One batch of the whole molecule would give the right regions and leave every other worker idle."""
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        read_width = _a_pool_of(monkeypatch, width)
        call = _the_volume_ipcs_builds(monkeypatch, _batching_parameters(n_atoms, 0, n_atoms), IPCS_NPOINTS)

        # As many batches as there are workers, or atoms where those are fewer
        assert len(call.items) == min(read_width, n_atoms)

        # The atoms are shared out evenly
        batch_sizes = [np.size(batch) for batch in call.items]
        assert max(batch_sizes) - min(batch_sizes) <= 1


# The physical 1e-32 cubic Angstrom chi of _ipcs_parameters() puts the least-squares
# Hessian term at 1e-61 against a Tikhonov term of 0.75, hiding ANY error in it; a
# unit-scale chi puts it at 1.5e3, and derivative consistency ignores the physics
UNIT_CHI = np.diag([1.0, 1.0, -2.0])


def _choose_curvature(monkeypatch, curvature):
    """Make ipcs() hand the optimiser the Hessian's products, or the Hessian matrix.

    ipcs() forms the matrix whenever the active space is no larger than
    `_MAX_EXPLICIT_HESSIAN_POINTS`. A limit below zero sends every problem to
    `myhess`, and one of a whole cube at this grid sends every problem to
    `myhess_matrix`, so each can be tested on the same fixture.
    """
    limits = {'product': -1, 'matrix': IPCS_NPOINTS**3}
    monkeypatch.setattr(ipcs_module, '_MAX_EXPLICIT_HESSIAN_POINTS', limits[curvature])


def _captured(monkeypatch, sharpen=0.0, lam=0.34, equation='kuprov', chi=None, curvature='product'):
    """Run ipcs() far enough to capture what it hands the optimiser."""
    _choose_curvature(monkeypatch, curvature)
    recorder = _stub_the_optimiser(monkeypatch)
    parameters = _ipcs_parameters()
    parameters['sharpen'] = sharpen
    parameters['equation'] = equation
    if chi is not None:
        parameters['chi'] = chi
    ipcs_module.ipcs(parameters, IPCS_NPOINTS, lam)
    return recorder


def _peaked_state(size, seed=20260730):
    """A state with one unmistakable maximum, and a direction that avoids it.

    Two properties, each needed for a mutation of the Hessian to be caught.

    **The maximum must be isolated.** The contrast functional's `pivot` is
    `max(|den|)/2`, and BOTH the MATLAB gradient and the MATLAB Hessian
    differentiate with the pivot held fixed. Finite differencing can only
    reproduce them where the perturbation cannot move the maximum. The peak
    sits a whole unit above everything else, against a step of 1e-5. At the
    uniform initial guess every entry is equal, argmax is arbitrary and the
    pivot is discontinuous -- measured mismatch there is 2e-5 relative rather
    than 2e-9, for that reason and not because either derivative is wrong.

    **The other entries must reach an appreciable fraction of it.** The
    contrast Hessian goes as `1 - 5*pden^2 + 2*pden^4` with
    `pden = den/pivot = 2*den/max`, and the peak's own row is discarded by
    myhess's interpolation over the singularity. So if the remaining entries
    are small against the maximum, `pden` is near zero for all of them, the
    quartic term contributes nothing anywhere, and its coefficient is
    unfalsifiable: with a 50x spike, `2*pden^4 -> 3*pden^4` survives every
    test in this class. Spreading the rest over (0.2, 9.0] against a peak of
    10.0 puts `pden` across (0.04, 1.8] and the quartic back in play.
    """
    gen = np.random.default_rng(seed)
    state = gen.uniform(0.2, 9.0, size=size)
    peak = int(np.argmax(state))
    state[peak] = 10.0
    direction = gen.standard_normal(size)
    direction[peak] = 0.0
    return state, direction / np.linalg.norm(direction)


class TestTheAnalyticHessianIsSupplied:
    """`'HessMult',@myhess` under trust-region-reflective, as ipcs.m sets it.

    MATLAB drives a FULL NEWTON solve with an implicit Hessian: `myhess`
    is a Hessian-TIMES-VECTOR routine, so the 3D Hessian is never formed.

    `HessMult` maps onto scipy's `hessp`, and `trust-constr` is the scipy
    method that takes a Hessian-vector product alongside bounds. There is no
    MATLAB golden for ipcs() -- it needs a whole pseudocontact dataset and
    minutes of runtime -- so the product is validated against central
    differences of the analytic gradient, which is in turn validated against
    central differences of the objective. That chain is stronger than a
    golden would be for this purpose: it proves the derivative relationship
    rather than reproducing one recorded answer.
    """

    def test_a_hessian_vector_product_reaches_the_optimiser(self, monkeypatch):
        """A Hessian-vector product reaches trust-constr, beside the analytic gradient."""
        recorder = _captured(monkeypatch)
        assert recorder.method == 'trust-constr'
        assert callable(recorder.hessp)
        assert recorder.jac is True

    # Four regimes, each switching on a different subset of myhess's terms: the tolerance
    # is relative to max|Hv|, and a unit-scale chi's least-squares term (1.5e3) hides the
    # contrast term (5e-4), so 'contrast only' keeps the physical chi, where the former is 1e-61
    REGIMES = [
        ('least-squares only', 0.0, 0.0, UNIT_CHI),
        ('least-squares + tikhonov', 1e-3, 0.0, UNIT_CHI),
        ('contrast only', 0.0, 1.0, None),
        ('tikhonov only', 1e-3, 0.0, None),
        ('all three terms', 1e-3, 1.0, UNIT_CHI),
    ]
    SMOOTH_REGIMES = [regime for regime in REGIMES if regime[2] == 0.0]

    @pytest.mark.parametrize('label, lam, sharpen, chi', REGIMES)
    def test_the_gradient_matches_finite_differences_of_the_objective(self, monkeypatch, label, lam, sharpen, chi):
        """Guard on everything below: a wrong gradient would make the Hessian
        check compare two consistent wrong things."""
        recorder = _captured(monkeypatch, sharpen=sharpen, lam=lam, chi=chi)
        x, direction = _peaked_state(recorder.x0.size)

        _, grad = recorder.fun(x)
        step = 1e-5
        forward = recorder.fun(x + step * direction)[0]
        backward = recorder.fun(x - step * direction)[0]
        numeric = (forward - backward) / (2.0 * step)
        analytic = float(grad @ direction)
        assert abs(analytic) > 0
        assert abs(numeric - analytic) <= 1e-6 * abs(analytic)

    @pytest.mark.parametrize('label, lam, sharpen, chi', REGIMES)
    def test_the_product_matches_finite_differences_of_the_gradient(self, monkeypatch, label, lam, sharpen, chi):
        """`myhess(x,v)` is H*v, so it must be d(grad)/dx along v.

        The tolerance is purely relative to the product's own magnitude, with
        no absolute floor. A floor is what let a dropped factor of two in the
        least-squares term pass: at the physical chi that term is 1e-61, and
        `max(|Hv|, 1.0)` swallowed it whole.
        """
        recorder = _captured(monkeypatch, sharpen=sharpen, lam=lam, chi=chi)
        x, direction = _peaked_state(recorder.x0.size)

        step = 1e-5
        numeric = (recorder.fun(x + step * direction)[1] - recorder.fun(x - step * direction)[1]) / (2.0 * step)
        analytic = recorder.hessp(x, direction)
        assert analytic.shape == x.shape
        assert np.max(np.abs(analytic)) > 0
        assert np.max(np.abs(numeric - analytic)) <= 1e-6 * np.max(np.abs(analytic))

    @pytest.mark.parametrize('label, lam, sharpen, chi', SMOOTH_REGIMES)
    def test_the_implied_hessian_is_symmetric(self, monkeypatch, label, lam, sharpen, chi):
        """A second derivative must be. Checked without forming the matrix:
        `u . H v == v . H u` for random u and v. Only the sharpen=0
        regimes -- see the next test for why the others differ."""
        recorder = _captured(monkeypatch, sharpen=sharpen, lam=lam, chi=chi)
        x, _ = _peaked_state(recorder.x0.size)
        gen = np.random.default_rng(20260731)
        u = gen.standard_normal(x.size)
        v = gen.standard_normal(x.size)
        left = float(u @ recorder.hessp(x, v))
        right = float(v @ recorder.hessp(x, u))
        assert abs(left) > 0
        assert abs(left - right) <= 1e-10 * max(abs(left), abs(right))

    def test_the_contrast_interpolation_breaks_symmetry_in_exactly_one_row(self, monkeypatch):
        """`hess_cont(where)=(hess_cont(where+1)+hess_cont(where-1))/2`
        -- the line ipcs.m's own comment calls an "ugly interpolation over the
        singularity".

        The contrast Hessian is otherwise diagonal, hence symmetric. Replacing
        the peak row's entry with the mean of its neighbours makes that row
        depend on `v[where±1]` instead of on `v[where]`, so the operator stops
        being symmetric -- in ONE row out of 1152. The asymmetry is 1.2e-6
        relative, and it is zero when sharpen=0.

        This is MATLAB's choice, faithfully carried, and the assertion is
        two-sided so that neither making it symmetric nor letting the
        asymmetry grow can pass unnoticed.
        """
        sharp = _captured(monkeypatch, sharpen=1.0, lam=1e-3, chi=UNIT_CHI)
        flat = _captured(monkeypatch, sharpen=0.0, lam=1e-3, chi=UNIT_CHI)
        x, _ = _peaked_state(sharp.x0.size)
        gen = np.random.default_rng(20260731)
        u = gen.standard_normal(x.size)
        v = gen.standard_normal(x.size)

        def asymmetry(recorder):
            left = float(u @ recorder.hessp(x, v))
            right = float(v @ recorder.hessp(x, u))
            return abs(left - right) / max(abs(left), abs(right))

        assert asymmetry(flat) <= 1e-10
        assert 1e-12 < asymmetry(sharp) < 1e-4

    def test_the_product_is_linear_in_the_vector(self, monkeypatch):
        """With sharpen=0 the objective is a quadratic, so H is constant and
        the product is exactly linear -- which is what H*v means."""
        recorder = _captured(monkeypatch, sharpen=0.0, lam=1e-3, chi=UNIT_CHI)
        gen = np.random.default_rng(20260801)
        x = recorder.x0
        u = gen.standard_normal(x.size)
        v = gen.standard_normal(x.size)
        together = recorder.hessp(x, 3.0 * u + 2.0 * v)
        apart = 3.0 * recorder.hessp(x, u) + 2.0 * recorder.hessp(x, v)
        assert np.max(np.abs(apart)) > 0
        assert np.max(np.abs(together - apart)) <= 1e-10 * np.max(np.abs(apart))

    def test_with_sharpen_zero_the_hessian_does_not_depend_on_x(self, monkeypatch):
        """The contrast term is the only x-dependent piece of the curvature,
        so switching it off must make the Hessian constant."""
        recorder = _captured(monkeypatch, sharpen=0.0, lam=1e-3, chi=UNIT_CHI)
        gen = np.random.default_rng(20260802)
        v = gen.standard_normal(recorder.x0.size)
        here = recorder.hessp(recorder.x0, v)
        there = recorder.hessp(2.5 * recorder.x0 + 1.0, v)
        assert np.max(np.abs(here)) > 0
        assert np.max(np.abs(here - there)) <= 1e-10 * np.max(np.abs(here))

    def test_the_contrast_hessian_is_reached_when_sharpen_is_positive(self, monkeypatch):
        """The contrast branch of myhess. Without this the sharpen>0 branch is
        dead code that every other test in this class would sail past."""
        flat = _captured(monkeypatch, sharpen=0.0, lam=1e-3, chi=UNIT_CHI)
        x, _ = _peaked_state(flat.x0.size)
        v = np.random.default_rng(20260803).standard_normal(x.size)
        without = flat.hessp(x, v)

        sharp = _captured(monkeypatch, sharpen=1.0, lam=1e-3, chi=UNIT_CHI)
        assert sharp.x0.size == flat.x0.size
        assert np.max(np.abs(sharp.hessp(x, v) - without)) > 0

    def test_the_tikhonov_hessian_is_reached_when_lambda_is_positive(self, monkeypatch):
        """The Tikhonov term, the other conditional branch of myhess."""
        unregularised = _captured(monkeypatch, lam=0.0, chi=UNIT_CHI)
        x, _ = _peaked_state(unregularised.x0.size)
        v = np.random.default_rng(20260804).standard_normal(x.size)
        without = unregularised.hessp(x, v)

        regularised = _captured(monkeypatch, lam=1e-3, chi=UNIT_CHI)
        assert np.max(np.abs(regularised.hessp(x, v) - without)) > 0

    def test_the_least_squares_term_dominates_at_unit_chi(self, monkeypatch):
        """Guard on UNIT_CHI, which is the whole reason these tests bite.

        At the physical 1e-32 the least-squares curvature is ~1e-61 and any
        error in it is unobservable. Pinned so a future tidy-up that 'restores
        the physical value' fails loudly instead of silently gutting the suite.
        """
        physical = _captured(monkeypatch, sharpen=0.0, lam=0.0)
        unit = _captured(monkeypatch, sharpen=0.0, lam=0.0, chi=UNIT_CHI)
        x, _ = _peaked_state(unit.x0.size)
        v = np.random.default_rng(20260805).standard_normal(x.size)
        assert np.max(np.abs(physical.hessp(x, v))) < 1e-40
        assert np.max(np.abs(unit.hessp(x, v))) > 1.0


class TestTheOptimiserBoundaries:
    """`lower_bound=zeros(size(guess)); upper_bound=[]` for 'kuprov',
    both empty for 'poisson', as ipcs.m sets them."""

    def test_kuprov_is_bounded_below_by_zero(self, monkeypatch):
        recorder = _captured(monkeypatch, equation='kuprov')
        assert isinstance(recorder.bounds, Bounds)
        assert np.all(np.asarray(recorder.bounds.lb) == 0.0)
        assert np.all(np.isinf(np.asarray(recorder.bounds.ub)))
        assert np.asarray(recorder.bounds.lb).size == recorder.n_active

    def test_poisson_is_unbounded(self, monkeypatch):
        recorder = _captured(monkeypatch, equation='poisson')
        assert recorder.bounds is None


# ---------------------------------------------------------------------------
# The zero-density limit of the contrast functional is an ERROR, and the
# interpolation over the singularity has a defined value at the two ends of
# the cube
# ---------------------------------------------------------------------------


def _captured_with(monkeypatch, parameters, npoints=IPCS_NPOINTS, lam=1e-3, curvature='product'):
    """`_captured`, but for a parameter set the caller built."""
    _choose_curvature(monkeypatch, curvature)
    recorder = _stub_the_optimiser(monkeypatch)
    ipcs_module.ipcs(parameters, npoints, lam)
    return recorder


def _wide_open_parameters():
    """A parameter set whose variational volume is the WHOLE cube.

    `_ipcs_parameters()` leaves the first element of the flattened cube
    outside the active space, so `argmax(|den|)` can never reach index 0 and
    the `where==1` arm of the gradient interpolation is unreachable through
    it. A solution box larger than the grid and an acceptance radius larger
    than the molecule admit every point, which is what makes that arm
    testable at all.
    """
    parameters = _ipcs_parameters(confine=(0.0, 1.0e6))
    parameters['box_size'] = 1.0e6 * np.ones(3)
    parameters['chi'] = UNIT_CHI
    parameters['sharpen'] = 1.0
    return parameters


def _active_mask():
    """The boolean active-point mask of `_ipcs_parameters()`, F-order flat."""
    return _expected_active_space(_ipcs_parameters(), IPCS_NPOINTS).ravel(order='F')


class TestAZeroDensityIsRefused:
    """The four zero-density refusals of ipcs.m: the guess, the objective, its gradient and the Hessian product.

    The contrast functional divides by `pivot=max(|den|)/2`, so an identically
    zero density has no contrast term at all. Spinach refuses it rather than
    return zeros for a quantity it calls undefined.
    """

    def test_a_zero_initial_guess_under_sharpen_is_refused(self, monkeypatch):
        """`if (parameters.sharpen>0)&&(~any(guess))`."""
        _stub_the_optimiser(monkeypatch)
        parameters = _ipcs_parameters()
        parameters['sharpen'] = 1.0
        parameters['guess'] = np.zeros((IPCS_NPOINTS, IPCS_NPOINTS, IPCS_NPOINTS))
        with pytest.raises(ValueError, match='the initial density is identically zero'):
            ipcs_module.ipcs(parameters, IPCS_NPOINTS, 0.34)

    def test_a_guess_is_resampled_with_interpn_cubic_convolution(self, monkeypatch):
        """`interpn(X0,Y0,Z0,guess,X,Y,Z,'cubic')` is Keys convolution, which _interpn_cubic
        carries. A cubic spline gives other numbers on a rough cube, so this fails on one."""
        recorder = _stub_the_optimiser(monkeypatch)
        parameters = _ipcs_parameters()
        parameters['sharpen'] = 0.0

        # A rough, positive cube on a coarser grid than the run's, so every point is resampled
        cube = np.random.default_rng(20261104).uniform(1.0, 2.0, size=(7, 7, 7))
        parameters['guess'] = cube
        calls = []
        real = ipcs_module._interpn_cubic

        def spy(grids, values, points):
            result = real(grids, values, points)
            calls.append((grids, values, points, result))
            return result

        monkeypatch.setattr(ipcs_module, '_interpn_cubic', spy)
        ipcs_module.ipcs(parameters, IPCS_NPOINTS, 0.34)

        # One resampling of this cube on its own grid, and what the optimiser starts from is drawn from it
        assert len(calls) == 1
        grids, values, points, result = calls[0]
        assert values is cube
        assert all(grid.size == 7 for grid in grids)
        assert points.shape == (IPCS_NPOINTS**3, 3)
        spline = sps_interp.RegularGridInterpolator(grids, cube, method='cubic')(points)
        assert np.max(np.abs(result - spline)) > 1e-3
        assert recorder.n_active > 0

    def test_the_same_zero_guess_is_accepted_when_sharpen_is_zero(self, monkeypatch):
        """The guard is a conjunction. Without this the refusal could be
        unconditional and every assertion above would still pass."""
        recorder = _stub_the_optimiser(monkeypatch)
        parameters = _ipcs_parameters()
        parameters['sharpen'] = 0.0
        parameters['guess'] = np.zeros((IPCS_NPOINTS, IPCS_NPOINTS, IPCS_NPOINTS))
        ipcs_module.ipcs(parameters, IPCS_NPOINTS, 0.34)
        assert recorder.n_active > 0
        assert not np.any(recorder.x0)

    def test_the_objective_and_its_gradient_refuse_a_zero_density(self, monkeypatch):
        """The objective's and the gradient's refusals. Both live in `myobj`,
        which returns the value and the gradient together."""
        recorder = _captured(monkeypatch, sharpen=1.0, lam=1e-3, chi=UNIT_CHI)
        with pytest.raises(ValueError, match='density is identically zero'):
            recorder.fun(np.zeros(recorder.x0.size))

    def test_the_hessian_product_refuses_a_zero_density(self, monkeypatch):
        """The Hessian product's refusal, on `den_x` rather than on `den`."""
        recorder = _captured(monkeypatch, sharpen=1.0, lam=1e-3, chi=UNIT_CHI)
        direction = np.ones(recorder.x0.size)
        with pytest.raises(ValueError, match='density is identically zero'):
            recorder.hessp(np.zeros(recorder.x0.size), direction)

    def test_a_zero_density_is_still_computable_when_sharpen_is_zero(self, monkeypatch):
        """Guard on the two above: the refusals sit INSIDE `if sharpen>0`, so
        a zero density with no contrast term must still evaluate."""
        recorder = _captured(monkeypatch, sharpen=0.0, lam=1e-3, chi=UNIT_CHI)
        zero = np.zeros(recorder.x0.size)
        value, gradient = recorder.fun(zero)
        assert np.isfinite(value)
        assert np.all(np.isfinite(gradient))
        assert np.all(np.isfinite(recorder.hessp(zero, np.ones(zero.size))))


class TestTheContrastInterpolationAtTheEndsOfTheCube:
    """The gradient and Hessian interpolations of ipcs.m, at the ends of the cube.

    The contrast gradient is singular at the pivot, so the `.m` overwrites that
    one element by interpolation:
    `grad_cont(where)=(grad_cont(where+1)+grad_cont(where-1))/2` inside the
    cube, and the single available neighbour at `where==1` and at
    `where==numel(...)`.

    Both tests read the contrast gradient by DIFFERENCE -- the same `x` under
    `sharpen=1` and `sharpen=0` -- because the least-squares and Tikhonov terms
    are identical between the two and cancel exactly, leaving `grad_cont`
    restricted to the active space. That avoids re-deriving `contrast_scaling`
    here, which would only re-state the code under test.

    The sign is what gives them teeth. At the pivot `pden==2` exactly, so the
    singular value is `2*cs*sharpen*exp(-4)*2*(1-4)/pivot`, which is strictly
    NEGATIVE; every neighbour in these fixtures has `pden<1` and is strictly
    POSITIVE. So `> 0` alone falsifies leaving the singular value in place.
    """

    def test_the_last_point_of_the_cube_takes_its_lower_neighbour(self, monkeypatch):
        """`elseif where==numel(grad_cont), grad_cont(where)=grad_cont(where-1)`."""
        mask = _active_mask()
        last = IPCS_NPOINTS**3 - 1
        assert mask[last] and mask[last - 1]
        position = np.cumsum(mask) - 1

        sharp = _captured(monkeypatch, sharpen=1.0, lam=1e-3, chi=UNIT_CHI)
        flat = _captured(monkeypatch, sharpen=0.0, lam=1e-3, chi=UNIT_CHI)
        x = np.ones(sharp.x0.size)
        x[int(position[last])] = 10.0

        grad_cont = sharp.fun(x)[1] - flat.fun(x)[1]
        at_peak = grad_cont[int(position[last])]
        at_neighbour = grad_cont[int(position[last - 1])]
        assert at_peak == at_neighbour
        assert at_peak > 0.0

    def test_the_hessian_takes_the_same_neighbour_at_the_last_point(self, monkeypatch):
        """The Hessian's twin branch, on `den_x` rather than on `den`.

        Read by difference for the same reason, and `hessp` for `sharpen=0`
        does not depend on `x` at all, so the subtraction is exact.

        Equality is what gives this one teeth rather than the sign: at the
        pivot `pden_x==2` gives `1-5*4+2*16 = 13` under `exp(-4)`, and at the
        neighbour `pden_x==0.2` gives `0.8032` under `exp(-0.04)` -- both
        positive, and a factor of three apart.
        """
        mask = _active_mask()
        last = IPCS_NPOINTS**3 - 1
        assert mask[last] and mask[last - 1]
        position = np.cumsum(mask) - 1

        sharp = _captured(monkeypatch, sharpen=1.0, lam=1e-3, chi=UNIT_CHI)
        flat = _captured(monkeypatch, sharpen=0.0, lam=1e-3, chi=UNIT_CHI)
        x = np.ones(sharp.x0.size)
        x[int(position[last])] = 10.0
        direction = np.ones(sharp.x0.size)

        hess_cont = sharp.hessp(x, direction) - flat.hessp(x, direction)
        at_peak = hess_cont[int(position[last])]
        at_neighbour = hess_cont[int(position[last - 1])]
        assert at_peak == at_neighbour
        assert at_peak != 0.0

    def test_the_first_point_of_the_cube_takes_its_upper_neighbour(self, monkeypatch):
        """`if where==1, grad_cont(where)=grad_cont(where+1)`.

        Needs a variational volume that contains index 0; see
        `_wide_open_parameters`.
        """
        sharp = _captured_with(monkeypatch, _wide_open_parameters())
        assert sharp.n_active == IPCS_NPOINTS**3

        flat_parameters = _wide_open_parameters()
        flat_parameters['sharpen'] = 0.0
        flat = _captured_with(monkeypatch, flat_parameters)

        x = np.ones(sharp.x0.size)
        x[0] = 10.0
        grad_cont = sharp.fun(x)[1] - flat.fun(x)[1]
        assert grad_cont[0] == grad_cont[1]
        assert grad_cont[0] > 0.0


# ---------------------------------------------------------------------------
# The Hessian as a matrix: below a size, ipcs() hands the optimiser the matrix whose
# product myhess computes, saving five 3-D FFTs per CG step. It must be the same matrix
# ---------------------------------------------------------------------------


def _contrast_only(monkeypatch, parameters, curvature):
    """Capture a problem whose Hessian is the contrast term alone.

    The physical susceptibility of `_ipcs_parameters()` puts the least-squares
    curvature at 1e-61 and lam=0 removes the Tikhonov term, so the contrast
    diagonal and its interpolated row are all that a comparison sees.
    """
    parameters['chi'] = np.diag([1.0e-32, 1.0e-32, -2.0e-32])
    parameters['sharpen'] = 1.0
    return _captured_with(monkeypatch, parameters, lam=0.0, curvature=curvature)


class TestTheHessianMatrix:
    """`myhess_matrix(x) @ v` is `myhess(x, v)`, and it is used where it fits."""

    def test_a_small_active_space_hands_the_optimiser_the_matrix(self, monkeypatch):
        """At the size limit the matrix goes in; one point below it, the product does."""
        recorder = _stub_the_optimiser(monkeypatch)
        ipcs_module.ipcs(_ipcs_parameters(), IPCS_NPOINTS, 0.34)
        n_active = recorder.n_active
        assert 0 < n_active <= ipcs_module._MAX_EXPLICIT_HESSIAN_POINTS
        assert callable(recorder.hess)
        assert recorder.hessp is None

        # The limit is inclusive
        monkeypatch.setattr(ipcs_module, '_MAX_EXPLICIT_HESSIAN_POINTS', n_active)
        ipcs_module.ipcs(_ipcs_parameters(), IPCS_NPOINTS, 0.34)
        assert callable(recorder.hess)
        assert recorder.hessp is None

    def test_a_large_active_space_keeps_the_product(self, monkeypatch):
        recorder = _stub_the_optimiser(monkeypatch)
        ipcs_module.ipcs(_ipcs_parameters(), IPCS_NPOINTS, 0.34)
        monkeypatch.setattr(ipcs_module, '_MAX_EXPLICIT_HESSIAN_POINTS', recorder.n_active - 1)
        ipcs_module.ipcs(_ipcs_parameters(), IPCS_NPOINTS, 0.34)
        assert recorder.hess is None
        assert callable(recorder.hessp)

    @pytest.mark.parametrize('label, lam, sharpen, chi', TestTheAnalyticHessianIsSupplied.REGIMES)
    def test_the_matrix_times_a_vector_is_the_product(self, monkeypatch, label, lam, sharpen, chi):
        """The five term regimes of the product's own tests, each on its own."""
        matrix = _captured(monkeypatch, sharpen=sharpen, lam=lam, chi=chi, curvature='matrix')
        product = _captured(monkeypatch, sharpen=sharpen, lam=lam, chi=chi, curvature='product')
        assert callable(matrix.hess) and matrix.hessp is None
        x, _ = _peaked_state(matrix.x0.size)
        gen = np.random.default_rng(20261029)
        for _ in range(3):
            direction = gen.standard_normal(x.size)
            expected = product.hessp(x, direction)
            actual = matrix.hess(x) @ direction
            assert np.max(np.abs(expected)) > 0
            assert np.max(np.abs(actual - expected)) <= 1e-12 * np.max(np.abs(expected))

    def test_the_matrix_times_a_vector_is_the_product_for_poisson(self, monkeypatch):
        """The inverse Laplacian is the working operator there, and nothing bounds the density."""
        matrix = _captured(monkeypatch, lam=1e-3, equation='poisson', chi=UNIT_CHI, curvature='matrix')
        product = _captured(monkeypatch, lam=1e-3, equation='poisson', chi=UNIT_CHI, curvature='product')
        x, direction = _peaked_state(matrix.x0.size)
        expected = product.hessp(x, direction)
        assert np.max(np.abs(expected)) > 0
        assert np.max(np.abs(matrix.hess(x) @ direction - expected)) <= 1e-12 * np.max(np.abs(expected))

    @pytest.mark.parametrize('label, lam, sharpen, chi', TestTheAnalyticHessianIsSupplied.REGIMES)
    def test_the_matrix_matches_finite_differences_of_the_gradient(self, monkeypatch, label, lam, sharpen, chi):
        """The derivative identity, checked on the matrix without going through myhess."""
        recorder = _captured(monkeypatch, sharpen=sharpen, lam=lam, chi=chi, curvature='matrix')
        x, direction = _peaked_state(recorder.x0.size)
        step = 1e-5
        numeric = (recorder.fun(x + step * direction)[1] - recorder.fun(x - step * direction)[1]) / (2.0 * step)
        analytic = recorder.hess(x) @ direction
        assert np.max(np.abs(analytic)) > 0
        assert np.max(np.abs(numeric - analytic)) <= 1e-6 * np.max(np.abs(analytic))

    def test_without_the_contrast_term_the_matrix_does_not_depend_on_x(self, monkeypatch):
        recorder = _captured(monkeypatch, sharpen=0.0, lam=1e-3, chi=UNIT_CHI, curvature='matrix')
        here = recorder.hess(recorder.x0)
        there = recorder.hess(2.5 * recorder.x0 + 1.0)
        assert np.array_equal(here, there)

    def test_the_matrix_refuses_a_zero_density(self, monkeypatch):
        """The product's refusal, on `den_x`, carried by the matrix too."""
        recorder = _captured(monkeypatch, sharpen=1.0, lam=1e-3, chi=UNIT_CHI, curvature='matrix')
        with pytest.raises(ValueError, match='density is identically zero'):
            recorder.hess(np.zeros(recorder.x0.size))

    def test_the_row_of_the_maximum_at_the_last_point(self, monkeypatch):
        """`elseif where==numel(hess_cont)`: the row takes its lower neighbour."""
        mask = _active_mask()
        last = IPCS_NPOINTS**3 - 1
        assert mask[last] and mask[last - 1]
        position = np.cumsum(mask) - 1
        matrix = _contrast_only(monkeypatch, _ipcs_parameters(), 'matrix')
        product = _contrast_only(monkeypatch, _ipcs_parameters(), 'product')
        x = np.ones(matrix.x0.size)
        x[int(position[last])] = 10.0
        direction = np.random.default_rng(20261030).standard_normal(x.size)
        expected = product.hessp(x, direction)
        actual = matrix.hess(x) @ direction
        row = int(position[last])
        assert expected[row] != 0.0
        assert np.max(np.abs(actual - expected)) <= 1e-12 * np.max(np.abs(expected))

    @pytest.mark.parametrize('peak', [0, IPCS_NPOINTS**3 // 2 + 3])
    def test_the_row_of_the_maximum_inside_a_wide_open_cube(self, monkeypatch, peak):
        """`if where==1`, and the two-neighbour mean in the middle of the cube.

        Every point is active here, so both neighbours of a middle peak are in
        the matrix and the mean of two columns is what the row must hold.
        """
        matrix = _contrast_only(monkeypatch, _wide_open_parameters(), 'matrix')
        product = _contrast_only(monkeypatch, _wide_open_parameters(), 'product')
        assert matrix.n_active == IPCS_NPOINTS**3
        x = np.ones(matrix.x0.size)
        x[peak] = 10.0
        direction = np.random.default_rng(20261031).standard_normal(x.size)
        expected = product.hessp(x, direction)
        actual = matrix.hess(x) @ direction
        assert expected[peak] != 0.0
        assert np.max(np.abs(actual - expected)) <= 1e-12 * np.max(np.abs(expected))
        assert abs(actual[peak] - expected[peak]) <= 1e-12 * abs(expected[peak])


# ---------------------------------------------------------------------------
# The relative stopping tests of MATLAB's 'Tolerances and Stopping Criteria' page, at ipcs.m's tolerances of 1e-12:
# |f(x_i) - f(x_i+1)| < FunctionTolerance*(1+|f(x_i)|) or |x_i - x_i+1| < StepTolerance*(1+|x_i|).
# trust-constr tests neither, so ipcs() hands it a callback that does, after every step
# ---------------------------------------------------------------------------

FUNCTION_TOLERANCE = 1e-12
STEP_TOLERANCE = 1e-12


def _stopping_test(monkeypatch):
    """The callback a fresh ipcs() call hands the optimiser."""
    recorder = _stub_the_optimiser(monkeypatch)
    ipcs_module.ipcs(_ipcs_parameters(), IPCS_NPOINTS, 0.34)
    return recorder.callback


def _state(fun):
    """The optimiser's state, as much of it as the callback reads."""
    return OptimizeResult(fun=fun)


class TestTheDocumentedStoppingTests:
    """The callback stops where the two relative tests above would."""

    def test_a_stopping_test_reaches_the_optimiser(self, monkeypatch):
        recorder = _stub_the_optimiser(monkeypatch)
        ipcs_module.ipcs(_ipcs_parameters(), IPCS_NPOINTS, 0.34)
        assert callable(recorder.callback)
        assert recorder.options['gtol'] == 1e-12
        assert recorder.options['xtol'] == 1e-12

    def test_the_initial_guess_never_stops(self, monkeypatch):
        stop = _stopping_test(monkeypatch)
        assert stop(np.ones(5), _state(3.0)) is False

    @pytest.mark.parametrize('factor, stops', [(0.5, True), (2.0, False)])
    def test_the_function_tolerance_is_relative_to_the_objective(self, monkeypatch, factor, stops):
        """At f=1e6 the bound is 1e-6, so an absolute test of 1e-12 could not stop here.

        The step is long, so only the function test can decide.
        """
        stop = _stopping_test(monkeypatch)
        x_before = np.ones(5)
        fun_before = 1.0e6
        assert stop(x_before, _state(fun_before)) is False
        change = factor * FUNCTION_TOLERANCE * (1 + abs(fun_before))
        assert stop(x_before + 1.0, _state(fun_before - change)) is stops

    @pytest.mark.parametrize('factor, stops', [(0.5, True), (2.0, False)])
    def test_the_step_tolerance_is_relative_to_the_iterate(self, monkeypatch, factor, stops):
        """`|x_i - x_i+1| < StepTolerance*(1+|x_i|)`, with the Euclidean norm.

        The objective changes by a whole unit, so only the step test can decide.
        """
        stop = _stopping_test(monkeypatch)
        x_before = np.full(16, 3.0)
        assert stop(x_before, _state(10.0)) is False
        direction = np.zeros(16)
        direction[[2, 7]] = np.sqrt(0.5)
        step = factor * STEP_TOLERANCE * (1 + np.linalg.norm(x_before))
        assert stop(x_before + step * direction, _state(9.0)) is stops

    def test_a_rejected_step_is_not_a_step(self, monkeypatch):
        """trust-constr reports the same iterate after a rejected step and
        between its barrier stages. Neither moved anything, and a zero change
        must not read as convergence."""
        stop = _stopping_test(monkeypatch)
        x_before = np.ones(5)
        assert stop(x_before, _state(4.0)) is False
        assert stop(x_before.copy(), _state(4.0)) is False
        assert stop(x_before + 1.0, _state(2.0)) is False

    def test_each_step_is_measured_from_the_iterate_before_it(self, monkeypatch):
        """A tiny change after a large one stops; measured from the first
        iterate instead, it would not."""
        stop = _stopping_test(monkeypatch)
        assert stop(np.ones(5), _state(8.0)) is False
        assert stop(np.full(5, 2.0), _state(4.0)) is False
        assert stop(np.full(5, 2.0), _state(4.0)) is False
        assert stop(np.full(5, 3.0), _state(4.0 - 1e-13)) is True


class _SpyingMinimize:
    """scipy's minimize, run for real, with every answer of the stopping test kept.

    The callback ipcs() hands over is wrapped, not replaced: each call is
    passed through to it, and the iterate, the objective and the answer are
    recorded, so that the test can re-derive every answer from the trajectory.
    """

    def __init__(self):
        self.kwargs = None
        self.result = None
        self.calls = []

    def __call__(self, fun, x0, **kwargs):
        stop = kwargs['callback']

        def recording_stop(x, state):
            answer = stop(x, state)
            self.calls.append((np.copy(x), float(state.fun), answer))
            return answer

        self.kwargs = dict(kwargs, callback=recording_stop)
        self.result = scipy_minimize(fun, x0, **self.kwargs)
        return self.result


def _documented_answers(calls):
    """What the two relative tests above say at each call, re-derived from the trajectory.

    The first call is the initial guess, and a call that repeats the iterate
    before it reports a rejected step or a new barrier stage, so neither is a
    step. Every other call is the step from the last distinct iterate.
    """
    answers = [False]
    x_before, fun_before = calls[0][0], calls[0][1]
    for x, fun, _ in calls[1:]:
        if np.array_equal(x, x_before):
            answers.append(False)
            continue
        function_test = abs(fun_before - fun) < FUNCTION_TOLERANCE * (1 + abs(fun_before))
        step_test = np.linalg.norm(x - x_before) < STEP_TOLERANCE * (1 + np.linalg.norm(x_before))
        answers.append(bool(function_test or step_test))
        x_before, fun_before = x, fun
    return answers


class TestARealSolve:
    """trust-constr calls the stopping test, and its first True ends the solve.

    Two of the unit-test fixtures whose solves end this way: the bounded
    Kuprov problem under the contrast term, where the optimiser runs its
    barrier stages and calls the Hessian matrix at every iterate, and the
    unbounded Poisson problem, where it runs no barrier.
    """

    @pytest.mark.parametrize(
        'equation, sharpen, lam',
        [('kuprov', 1.0, 0.0), ('poisson', 0.0, 1e-3)],
    )
    def test_the_solve_ends_where_the_documented_tests_say(self, monkeypatch, equation, sharpen, lam):
        monkeypatch.setattr(np.random, 'rand', lambda n: np.random.default_rng(20261029).random(n))
        spy = _SpyingMinimize()
        monkeypatch.setattr(ipcs_module, 'minimize', spy)
        parameters = _ipcs_parameters()
        parameters['chi'] = UNIT_CHI
        parameters['equation'] = equation
        parameters['sharpen'] = sharpen
        ipcs_module.ipcs(parameters, IPCS_NPOINTS, lam)
        assert callable(spy.kwargs['hess'])
        assert spy.kwargs['hessp'] is None

        # Status 3 is trust-constr's "callback function requested termination"
        assert spy.result.status == 3
        assert spy.result.nit < spy.kwargs['options']['maxiter']

        # Every answer is the one _documented_answers re-derives, so the stop is the first step that meets either test
        answers = [answer for _, _, answer in spy.calls]
        assert answers == _documented_answers(spy.calls)
        assert answers[-1] is True and not any(answers[:-1])
        assert len(spy.calls) > 2


# ---------------------------------------------------------------------------
# The matrix Hessian and the stopping test, checked against the problem itself: with sharpen=0 the
# objective is a quadratic, whose Hessian is a difference of two gradients and whose minimiser is a
# linear solve, or NNLS under the Kuprov bound. Neither oracle reads myhess, the matrix or the stopping test
# ---------------------------------------------------------------------------


def _exact_quadratic(objective, size):
    """The value, the gradient and the Hessian at zero of a quadratic objective.

    For a quadratic, `g(e_j) - g(0) = H e_j` holds exactly, so each column of
    the Hessian is one difference of two gradients: no truncation error, only
    rounding. The Hessian is returned as assembled, unsymmetrised.
    """
    # The value and the gradient at zero
    value_at_zero, gradient_at_zero = objective(np.zeros(size))

    # One column per unit vector, each a difference of two gradients
    hessian = np.empty((size, size))
    for column in range(size):
        unit_vector = np.zeros(size)
        unit_vector[column] = 1.0
        hessian[:, column] = objective(unit_vector)[1] - gradient_at_zero
    return value_at_zero, gradient_at_zero, hessian


def _exact_minimiser(gradient_at_zero, hessian, bounded):
    """The minimiser of `x'Hx/2 + g'x`, over `x >= 0` when `bounded`.

    Unbounded, it solves `H x = -g`. Bounded, it is non-negative least squares
    on the Cholesky factor: with `R'R = H` and `R'd = -g`, the objective is
    `|R x - d|^2/2` less a constant, and NNLS minimises that exactly.
    """
    # The symmetric part, which is all that the quadratic form sees
    symmetric = 0.5 * (hessian + hessian.T)

    # Unbounded, the stationary point
    if not bounded:
        return np.linalg.solve(symmetric, -gradient_at_zero)

    # Bounded below by zero, non-negative least squares on the Cholesky factor
    factor = cholesky(symmetric)
    target = solve_triangular(factor, -gradient_at_zero, trans='T')
    return nnls(factor, target, maxiter=50 * gradient_at_zero.size)[0]


class TestTheMatrixIsTheExactHessian:
    """Every entry of the matrix, against the Hessian of the objective itself.

    The product tests above compare the matrix with `myhess` along a few
    directions. These compare it with the Hessian assembled from the
    objective's own gradient, entry by entry, in each quadratic regime, so a
    misplaced or missing entry cannot hide in a weighted sum. The fixture's
    1152 active points are under the size limit, which is left as it ships.
    """

    QUADRATIC_REGIMES = [
        ('least squares only', 'kuprov', 0.0, UNIT_CHI),
        ('tikhonov only', 'kuprov', 1e-3, None),
        ('least squares + tikhonov', 'kuprov', 1e-3, UNIT_CHI),
        ('poisson', 'poisson', 1e-3, UNIT_CHI),
    ]

    @pytest.mark.parametrize('label, equation, lam, chi', QUADRATIC_REGIMES)
    def test_every_entry_is_a_difference_of_two_gradients(self, monkeypatch, label, equation, lam, chi):
        # Capture what ipcs() hands the optimiser, with the size limit as it ships
        recorder = _stub_the_optimiser(monkeypatch)
        parameters = _ipcs_parameters()
        parameters['equation'] = equation
        if chi is not None:
            parameters['chi'] = chi
        ipcs_module.ipcs(parameters, IPCS_NPOINTS, lam)
        assert callable(recorder.hess), 'the optimiser was not handed the Hessian as a matrix'

        # The matrix, entry by entry, against the Hessian of the objective
        _, _, hessian = _exact_quadratic(recorder.fun, recorder.x0.size)
        matrix = recorder.hess(recorder.x0)
        assert matrix.shape == hessian.shape
        assert np.max(np.abs(hessian)) > 0
        assert np.max(np.abs(matrix - hessian)) <= 1e-12 * np.max(np.abs(hessian))


class _TransformRefusingMinimize:
    """scipy's minimize, run for real, refusing every 3-D FFT made outside the objective.

    The objective is the one place a solve has to transform: it predicts the
    PCS of a density. A Hessian handed over as a matrix needs no transform,
    so an FFT made while the optimiser runs, anywhere but inside the
    objective, is curvature being recomputed the expensive way -- up to five
    FFTs per conjugate-gradient step, which is what made the L-curve solves slow.
    The refusal is raised at the first such FFT, so a solve that makes them
    fails at once instead of running for as long as they cost.

    The calls of the Hessian and of the stopping test are counted, and a
    solve still running after `iteration_budget` calls of the stopping test
    is refused too.

    Its `steps` stands in for the steps ipcs() takes after the optimiser. It
    runs them for real under the same refusal, and keeps their answer.
    """

    def __init__(self, monkeypatch, iteration_budget=500):
        self.iteration_budget = iteration_budget
        self.inside_objective = 0
        self.solving = False
        self.hessian_calls = 0
        self.stopping_calls = 0
        self.objective = None
        self.result = None
        self.real_steps = ipcs_module._finish_solve
        self.steps_hessian_calls = 0
        self.answer = None
        for name in ('fftn', 'ifftn'):
            monkeypatch.setattr(np.fft, name, self._refusing(getattr(np.fft, name)))

    def _refusing(self, transform):
        # The transform, refused while the optimiser runs outside the objective
        def refusing_transform(*args, **kwargs):
            if self.solving and not self.inside_objective:
                raise AssertionError('a 3-D FFT outside the objective while the optimiser runs')
            return transform(*args, **kwargs)

        return refusing_transform

    def __call__(self, fun, x0, **kwargs):
        self.objective = fun

        # Mark the objective's own transforms as allowed
        def marked_objective(x):
            self.inside_objective += 1
            try:
                return fun(x)
            finally:
                self.inside_objective -= 1

        # Count the Hessian's evaluations
        hessian = kwargs.get('hess')
        if callable(hessian):

            def counted_hessian(x):
                self.hessian_calls += 1
                return hessian(x)

            kwargs['hess'] = counted_hessian

        # Pass every call through to the stopping test, if one was given, within the budget
        stop = kwargs.get('callback')

        def budgeted_stop(x, state):
            self.stopping_calls += 1
            if self.stopping_calls > self.iteration_budget:
                raise AssertionError(f'the solve was still running after {self.iteration_budget} iterations')
            return bool(stop(x, state)) if callable(stop) else False

        kwargs['callback'] = budgeted_stop

        # Run scipy's minimize, with the refusal armed only while it runs
        self.solving = True
        try:
            self.result = scipy_minimize(marked_objective, x0, **kwargs)
        finally:
            self.solving = False
        return self.result

    def steps(self, objective, start, hessian, bounded, function_tolerance, step_tolerance):
        # Mark the objective's own transforms as allowed
        def marked_objective(x):
            self.inside_objective += 1
            try:
                return objective(x)
            finally:
                self.inside_objective -= 1

        # Count the Hessian's evaluations
        def counted_hessian(x):
            self.steps_hessian_calls += 1
            return hessian(x)

        # Run the steps, with the refusal armed only while they run
        self.solving = True
        try:
            with _within(120):
                self.answer = self.real_steps(
                    marked_objective, start, counted_hessian, bounded, function_tolerance, step_tolerance
                )
        finally:
            self.solving = False
        return self.answer


def _refuse_the_root_steps(*arguments):
    """Stands in for the root steps in a solve without the contrast term, which must not reach them."""
    raise AssertionError('the root steps were run on a solve without the contrast term')


class TestARealSolveAgainstTheExactMinimiser:
    """The fixture's convex problems, solved for real, and solved exactly.

    Three claims, each from outside the code under test. The solve spends no
    FFT on curvature: every transform it makes is inside the objective, in
    the optimiser and in the steps after it, and the matrix is what both call
    instead. Where the optimiser stops, the objective is as low as the exact
    minimiser allows, in the documented relative measure
    `(f - f*)/(1 + |f*|)`: within the documented tolerance when nothing bounds
    the density, where the optimiser takes Newton steps on a quadratic, and
    within a millionth when the Kuprov equation bounds it, where the optimiser
    is an interior-point one. And where the steps after it end, which is the
    answer ipcs() returns, the objective is within the documented tolerance of
    the minimum in every case, and the answer meets the conditions of a
    minimum under the bound: no point below zero, a gradient that does not
    push a point at zero inwards, and no gradient at the others.

    In that measure the optimiser leaves the unbounded solves 5e-14 and 1e-14
    above the minimum (lam 1e-3 and 0.34), and the bounded ones 3.3e-8 and
    1.6e-7 above it (lam 1e-3 and 0.01). The steps end all four within 1e-17
    of it, with a gradient on the points off the bound below 2e-13, against a
    gradient at the zero density of 66 and of 463.

    The terms ipcs() returns are checked on the same solves: they are those
    of the density it returns (`_the_terms_are_the_answers`).
    """

    @pytest.mark.parametrize(
        'equation, lam, bounded, optimiser_tolerance',
        [
            ('poisson', 1e-3, False, 1e-12),
            ('poisson', 0.34, False, 1e-12),
            ('kuprov', 1e-3, True, 1e-6),
            ('kuprov', 0.01, True, None),
        ],
    )
    def test_the_solve_spends_no_transform_on_curvature_and_ends_at_the_minimum(
        self, monkeypatch, equation, lam, bounded, optimiser_tolerance
    ):
        # Solve the fixture for real, refusing any transform outside the objective
        monkeypatch.setattr(np.random, 'rand', lambda n: np.random.default_rng(20261029).random(n))
        solve = _TransformRefusingMinimize(monkeypatch)
        monkeypatch.setattr(ipcs_module, 'minimize', solve)
        monkeypatch.setattr(ipcs_module, '_finish_solve', solve.steps)
        monkeypatch.setattr(ipcs_module, '_finish_contrast_solve', _refuse_the_root_steps)
        parameters = _ipcs_parameters()
        parameters['chi'] = UNIT_CHI
        parameters['equation'] = equation
        parameters['sharpen'] = 0.0
        source_cube, _, pred_pcs, err_ls, reg_a, reg_b = ipcs_module.ipcs(parameters, IPCS_NPOINTS, lam)

        # The matrix stood in for the transforms, in the optimiser and in the steps after it
        objective = solve.objective
        assert solve.result is not None and callable(objective)
        assert solve.hessian_calls > 0
        assert solve.answer is not None
        assert solve.steps_hessian_calls > 0

        # A failure, not an abort: scipy 1.16.1's nnls frees twice on an empty problem and kills the interpreter
        assert solve.result.x.size > 0

        # The exact minimiser of the same objective
        _, gradient_at_zero, hessian = _exact_quadratic(objective, solve.result.x.size)
        minimiser = _exact_minimiser(gradient_at_zero, hessian, bounded)
        if bounded:
            assert np.min(minimiser) == 0.0 and np.max(minimiser) > 0.0
        else:
            assert np.min(minimiser) < 0.0
        least = objective(minimiser)[0]

        # The optimiser's own answer: no lower than the minimum, and no further above it than its tolerance
        if optimiser_tolerance is not None:
            reached_by_the_optimiser = objective(solve.result.x)[0]
            assert reached_by_the_optimiser - least >= -1e-15 * (1 + abs(least))
            assert reached_by_the_optimiser - least <= optimiser_tolerance * (1 + abs(least))

        # The answer of the steps is the density ipcs() returns, and the terms it returns are that density's
        answer = solve.answer
        _the_terms_are_the_answers(solve, parameters, source_cube, pred_pcs, err_ls, reg_a, reg_b)
        assert reg_a == 0.0 and reg_b > 0.0

        # It is no lower than the minimum, and no further above it than the documented tolerance
        reached, gradient = objective(answer)
        assert reached - least >= -1e-15 * (1 + abs(least))
        assert reached - least <= FUNCTION_TOLERANCE * (1 + abs(least))
        assert np.max(np.abs(answer - minimiser)) <= 1e-6 * np.max(np.abs(minimiser))

        # It meets the conditions of a minimum, to rounding against the gradient at the zero density
        rounding = 1e-12 * np.max(np.abs(gradient_at_zero))
        if bounded:
            on_the_bound = answer == 0.0
            assert np.all(answer >= 0.0)
            assert np.any(on_the_bound) and not np.all(on_the_bound)
            assert np.min(gradient[on_the_bound]) >= -rounding
            assert np.max(np.abs(gradient[~on_the_bound])) <= rounding
        else:
            assert np.max(np.abs(gradient)) <= rounding


# ---------------------------------------------------------------------------
# The steps after the optimiser: without the contrast term, where ipcs() formed the Hessian as a matrix, it
# continues from trust-constr's answer with Newton steps inside the lower bound of zero, on the same objective and
# Hessian, until a step meets either documented stopping test or no longer lowers the objective
# DIV: b5d0cace2b1a1d70ee91bd
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _within(seconds):
    """Fail the test if its block is still running after `seconds`, so that a loop with no end cannot hang the suite."""

    def expired(signal_number, frame):
        raise AssertionError(f'still running after {seconds} s')

    # Arm a timer for the block, and put back the handler that was there
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class _WatchedSteps:
    """The steps after the optimiser, run for real, with every call of the objective and of the Hessian kept.

    The Hessian is asked once at each point a step starts from, so the points
    it was asked at, followed by the answer, are the points the steps took.
    """

    def __init__(self):
        self.real_steps = ipcs_module._finish_solve
        self.objective = None
        self.bounded = None
        self.answer = None
        self.asked: list[tuple[np.ndarray, float]] = []
        self.stepped_from: list[np.ndarray] = []

    def __call__(self, objective, start, hessian, bounded, function_tolerance=1e-12, step_tolerance=1e-12):
        # Keep each point the objective is asked at, and what it answered
        def watched_objective(point):
            value, gradient = objective(point)
            self.asked.append((np.array(point, dtype=float), float(value)))
            return value, gradient

        # Keep each point the Hessian is asked at
        def watched_hessian(point):
            self.stepped_from.append(np.array(point, dtype=float))
            return hessian(point)

        self.objective = objective
        self.bounded = bounded
        with _within(60):
            self.answer = self.real_steps(
                watched_objective, start, watched_hessian, bounded, function_tolerance, step_tolerance
            )
        return self.answer

    def value_at(self, point):
        """What the objective answered at a point it was asked at."""
        answers = [value for asked_point, value in self.asked if np.array_equal(asked_point, point)]
        assert answers, 'the objective was never asked at this point'
        return answers[-1]

    def values_at_the_points_taken(self):
        """The objective at each point the steps took, in order: the start, each point stepped to, the answer."""
        points = [*self.stepped_from, self.answer]
        taken = [points[0]]
        for point in points[1:]:
            if not np.array_equal(point, taken[-1]):
                taken.append(point)
        return [self.value_at(point) for point in taken]


def _a_quadratic(matrix, linear):
    """The objective `x'Hx/2 + c'x` with its gradient, and its Hessian."""

    def objective(point):
        return float(0.5 * point @ matrix @ point + linear @ point), matrix @ point + linear

    return objective, lambda point: matrix


# A positive definite Hessian with couplings of both signs
KNOWN_HESSIAN = np.array([[4.0, 1.0, -2.0, 0.5], [1.0, 3.0, 0.5, -1.0], [-2.0, 0.5, 5.0, 1.0], [0.5, -1.0, 1.0, 2.0]])

# A point with two coordinates on the bound, and multipliers that are positive exactly there
KNOWN_MINIMISER = np.array([0.0, 2.0, 0.0, 1.0])
KNOWN_MULTIPLIERS = np.array([3.0, 0.0, 0.5, 0.0])

# The linear term that makes them a Karush-Kuhn-Tucker pair of x'Hx/2 + c'x over x >= 0: H x* + c = mu
KNOWN_LINEAR = KNOWN_MULTIPLIERS - KNOWN_HESSIAN @ KNOWN_MINIMISER

# Starts inside the bound, on the wrong face of it, at its corner, at the minimiser, and outside it
KNOWN_STARTS = [
    pytest.param([1.0, 1.0, 1.0, 1.0], id='inside'),
    pytest.param([2.0, 0.0, 3.0, 0.0], id='the_wrong_face'),
    pytest.param([0.0, 0.0, 0.0, 0.0], id='the_corner'),
    pytest.param([0.0, 2.0, 0.0, 1.0], id='the_minimiser'),
    pytest.param([-1.0, 5.0, -2.0, 0.5], id='outside'),
]


# A second positive definite Hessian, F'F for a matrix F of small integers, of condition 457
CYCLING_FACTOR = np.array(
    [[1.0, 2.0, 3.0, -2.0], [-1.0, -1.0, 0.0, -3.0], [0.0, -1.0, -1.0, 2.0], [0.0, -3.0, -2.0, 1.0]]
)
CYCLING_HESSIAN = CYCLING_FACTOR.T @ CYCLING_FACTOR

# Its Karush-Kuhn-Tucker pair, chosen as the first was, with one coordinate on the bound
CYCLING_MINIMISER = np.array([3.0, 1.0, 0.0, 3.0])
CYCLING_MULTIPLIERS = np.array([0.0, 0.0, 3.0, 0.0])
CYCLING_LINEAR = CYCLING_MULTIPLIERS - CYCLING_HESSIAN @ CYCLING_MINIMISER


def _natural_residual(point, gradient, bounded):
    """Distance from a stationary point: `max|x - max(x - g, 0)|` under the bound, `max|g|` without it."""
    if bounded:
        return float(np.max(np.abs(point - np.maximum(point - gradient, 0.0))))
    return float(np.max(np.abs(gradient)))


class TestTheKnownMinimiserIsOne:
    """Guard on the fixture above: it is convex, the bound matters, and no coordinate is degenerate."""

    def test_the_fixture_is_a_strict_kkt_pair_of_a_convex_problem(self):
        assert np.min(np.linalg.eigvalsh(KNOWN_HESSIAN)) > 0
        assert np.array_equal(KNOWN_HESSIAN, KNOWN_HESSIAN.T)
        assert np.all(KNOWN_MINIMISER >= 0) and np.all(KNOWN_MULTIPLIERS >= 0)
        assert np.array_equal(KNOWN_MINIMISER == 0, KNOWN_MULTIPLIERS > 0)

        # Without the bound the minimiser is elsewhere, with coordinates below zero
        assert np.min(np.linalg.solve(KNOWN_HESSIAN, -KNOWN_LINEAR)) < -1.0


class TestTheModelStep:
    """`_model_step` steps to the minimiser of `g'p + p'Hp/2` over `point + p >= 0`, or over every `p` with no bound."""

    @pytest.mark.parametrize('point', KNOWN_STARTS[:4])
    def test_with_the_bound_it_lands_on_the_known_minimiser(self, point):
        point = np.array(point)
        gradient = KNOWN_HESSIAN @ point + KNOWN_LINEAR
        with _within(20):
            step, settled = ipcs_module._model_step(KNOWN_HESSIAN.copy(), gradient, point, True)
        assert settled is True
        assert np.max(np.abs(point + step - KNOWN_MINIMISER)) <= 1e-13

        # The coordinates held at the bound are on it exactly
        assert np.all((point + step)[KNOWN_MINIMISER == 0] == 0.0)

    def test_without_the_bound_it_lands_on_the_stationary_point(self):
        point = np.array([1.0, 1.0, 1.0, 1.0])
        gradient = KNOWN_HESSIAN @ point + KNOWN_LINEAR
        step, settled = ipcs_module._model_step(KNOWN_HESSIAN.copy(), gradient, point, False)
        assert settled is True
        assert np.max(np.abs(point + step - np.linalg.solve(KNOWN_HESSIAN, -KNOWN_LINEAR))) <= 1e-13

    def test_the_arguments_are_left_as_they_were(self):
        point = np.array([1.0, 1.0, 1.0, 1.0])
        gradient = KNOWN_HESSIAN @ point + KNOWN_LINEAR
        matrix = KNOWN_HESSIAN.copy()
        for bounded in (True, False):
            ipcs_module._model_step(matrix, gradient, point, bounded)
            assert np.array_equal(matrix, KNOWN_HESSIAN)
            assert np.array_equal(gradient, KNOWN_HESSIAN @ point + KNOWN_LINEAR)
            assert np.array_equal(point, np.ones(4))

    @pytest.mark.parametrize('point', [[1.0, 1.0, 1.0, 1.0], [3.001, 1.001, 0.001, 3.001], [5.0, 0.0, 2.0, 0.0]])
    def test_it_lands_on_the_minimiser_where_the_sets_of_held_points_repeat(self, point):
        """The convex problem of `CYCLING_HESSIAN`, on which holding and releasing every point at once goes round."""
        point = np.array(point)
        gradient = CYCLING_HESSIAN @ point + CYCLING_LINEAR
        with _within(20):
            step, settled = ipcs_module._model_step(CYCLING_HESSIAN.copy(), gradient, point, True)
        assert settled is True
        assert np.max(np.abs(point + step - CYCLING_MINIMISER)) <= 1e-12

    @pytest.mark.parametrize('seed', range(8))
    def test_it_lands_on_the_non_negative_least_squares_solution(self, seed):
        """Thirty unknowns with a Hessian of condition 1e8, against scipy's NNLS on the least squares problem itself."""
        design, target = _a_least_squares_problem(seed)
        point = np.ones(design.shape[1])
        gradient = design.T @ (design @ point - target)
        with _within(20):
            step, settled = ipcs_module._model_step(design.T @ design, gradient, point, True)
        exact = nnls(design, target, maxiter=50 * point.size)[0]

        # Guard the comparison: the bound holds some coordinates of the exact solution and not others
        assert 0 < np.count_nonzero(exact == 0) < exact.size

        # Inside the bound, and the same objective to rounding
        assert settled is True
        landed = point + step
        assert np.min(landed) >= -1e-15
        least = 0.5 * np.sum((design @ exact - target) ** 2)
        reached = 0.5 * np.sum((design @ landed - target) ** 2)
        assert abs(reached - least) <= 1e-12 * (1 + abs(least))
        assert abs(reached - least) <= 1e-9 * abs(least)


def _a_least_squares_problem(seed):
    """A 40 by 30 design matrix with singular values from 1 down to 1e-4, and a target of size 1e-3."""
    rng = np.random.default_rng(seed)
    left, _ = np.linalg.qr(rng.standard_normal((40, 30)))
    right, _ = np.linalg.qr(rng.standard_normal((30, 30)))
    design = left @ np.diag(np.logspace(0, -4, 30)) @ right.T
    return design, 1e-3 * rng.standard_normal(40)


def _the_shift(matrix):
    """The multiple of the identity that `_shifted_factor` added to a matrix, read back from the factor it returned."""
    with _within(20):
        factor, lower = ipcs_module._shifted_factor(matrix.copy())
    assert lower
    triangle = np.tril(factor)
    difference = triangle @ triangle.T - matrix
    shift = float(np.mean(np.diag(difference)))

    # The factor is that of the matrix plus the shift on its diagonal, and of nothing else
    scale = max(float(np.max(np.abs(matrix))), shift, 1e-300)
    assert np.max(np.abs(difference - shift * np.eye(matrix.shape[0]))) <= 1e-12 * scale
    return shift


# Matrices with no Cholesky factor as they stand, none of them singular at a power of ten times its first shift
UNFACTORABLE = [
    pytest.param(np.zeros((2, 2)), id='zero'),
    pytest.param(np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]]), id='zero_diagonal'),
    pytest.param(np.array([[-2.0, 0.5], [0.5, -1.0]]), id='negative_definite'),
    pytest.param(np.array([[1.0, 2.0], [2.0, 1.0]]), id='indefinite'),
    pytest.param(np.array([[1.0, 1.0], [1.0, 1.0]]), id='singular'),
    pytest.param(1.0e6 * np.array([[1.0, 2.0], [2.0, 1.0]]), id='indefinite_and_large'),
]


class TestTheShiftedFactor:
    """`_shifted_factor` factorises a positive definite matrix as it stands, and any other after shifting its diagonal.

    The first shift is 1e-10 of the largest element, or 1e-10 where the
    matrix is zero, and each one after it is ten times the one before.
    """

    def test_a_positive_definite_matrix_is_not_shifted(self):
        assert abs(_the_shift(KNOWN_HESSIAN)) <= 1e-14
        right_side = np.array([1.0, -2.0, 0.5, 3.0])
        solution = cho_solve(ipcs_module._shifted_factor(KNOWN_HESSIAN.copy()), right_side)
        assert np.max(np.abs(KNOWN_HESSIAN @ solution - right_side)) <= 1e-13

    def test_an_empty_matrix_has_an_empty_factor(self):
        factor, _ = ipcs_module._shifted_factor(np.zeros((0, 0)))
        assert factor.shape == (0, 0)

    @pytest.mark.parametrize('matrix', UNFACTORABLE)
    def test_the_shift_is_the_first_power_of_ten_of_the_first_shift_that_gives_a_factor(self, matrix):
        # Guard the premise: the matrix has no Cholesky factor as it stands
        with pytest.raises(np.linalg.LinAlgError):
            np.linalg.cholesky(matrix)

        # The shift is the first shift times a whole power of ten
        largest = float(np.max(np.abs(matrix)))
        first_shift = 1e-10 * largest if largest > 0 else 1e-10
        shift = _the_shift(matrix)
        power = np.log10(shift / first_shift)
        assert power >= -1e-6
        assert abs(power - round(power)) <= 1e-6

        # And the power of ten before it gave no factor
        if round(power) > 0:
            with pytest.raises(np.linalg.LinAlgError):
                np.linalg.cholesky(matrix + 0.1 * shift * np.eye(matrix.shape[0]))

    @pytest.mark.parametrize('matrix', UNFACTORABLE)
    def test_the_solve_with_it_gives_a_finite_solution_along_the_right_side(self, matrix):
        """The inverse of a positive definite matrix is one, so the solution has a positive product with the right side.

        That is what makes the step built from it a descent direction.
        """
        right_side = np.array([1.0, -3.0, 2.0])[: matrix.shape[0]]
        solution = cho_solve(ipcs_module._shifted_factor(matrix.copy()), right_side)
        assert np.all(np.isfinite(solution))
        assert right_side @ solution > 0


class TestTheStepsOnAQuadratic:
    """On a convex quadratic the model is the objective, so the first step lands on the minimiser inside the bound."""

    @pytest.mark.parametrize('start', KNOWN_STARTS)
    def test_with_the_bound_they_end_at_the_known_minimiser(self, start):
        objective, hessian = _a_quadratic(KNOWN_HESSIAN, KNOWN_LINEAR)
        steps = _WatchedSteps()
        answer = steps(objective, np.array(start), hessian, True)
        assert np.max(np.abs(answer - KNOWN_MINIMISER)) <= 1e-13

        # The points on the bound are at exactly zero, and the rest are stationary
        assert np.all(answer[KNOWN_MINIMISER == 0] == 0.0)
        assert _natural_residual(answer, objective(answer)[1], True) <= 1e-13

        # One step: the first point tried after the start is already the minimiser
        if not np.array_equal(np.maximum(start, 0.0), KNOWN_MINIMISER):
            assert np.max(np.abs(steps.asked[1][0] - KNOWN_MINIMISER)) <= 1e-13

    @pytest.mark.parametrize(
        'start',
        [
            pytest.param([1.0, 1.0, 1.0, 1.0], id='inside'),
            pytest.param([3.001, 1.001, 0.001, 3.001], id='inside_beside_the_minimiser'),
            pytest.param([3.000001, 1.000001, 0.000001, 3.000001], id='inside_a_millionth_from_the_minimiser'),
            pytest.param([5.0, 0.0, 2.0, 0.0], id='the_wrong_face'),
            pytest.param([0.0, 0.0, 0.0, 0.0], id='the_corner'),
        ],
    )
    def test_they_end_at_the_minimiser_where_holding_and_releasing_every_point_at_once_goes_in_a_circle(self, start):
        """A convex problem with one minimiser, on which the sets of held points repeat with period three.

        From no point held, the unbounded minimiser has its last two
        coordinates below zero. Holding those two sends the second below zero
        and asks for the last back. Holding the second and third asks for both
        back. None of the three sets is the minimiser's, which holds the third
        coordinate alone. The objective is convex, so the minimiser is still
        where the steps have to end.
        """
        objective, hessian = _a_quadratic(CYCLING_HESSIAN, CYCLING_LINEAR)

        # Guard the fixture: convex, a strict pair, and the three sets as described
        assert np.min(np.linalg.eigvalsh(CYCLING_HESSIAN)) > 0
        assert np.array_equal(CYCLING_MINIMISER == 0, CYCLING_MULTIPLIERS > 0)
        unbounded = np.linalg.solve(CYCLING_HESSIAN, -CYCLING_LINEAR)
        assert np.array_equal(unbounded < 0, [False, False, True, True])

        answer = _WatchedSteps()(objective, np.array(start), hessian, True)
        assert objective(answer)[0] - objective(CYCLING_MINIMISER)[0] <= 1e-12 * (1 + 97.5)
        assert np.max(np.abs(answer - CYCLING_MINIMISER)) <= 1e-9
        assert _natural_residual(answer, objective(answer)[1], True) <= 1e-9

    def test_without_the_bound_they_end_at_the_stationary_point(self):
        objective, hessian = _a_quadratic(KNOWN_HESSIAN, KNOWN_LINEAR)
        stationary = np.linalg.solve(KNOWN_HESSIAN, -KNOWN_LINEAR)
        answer = _WatchedSteps()(objective, np.ones(4), hessian, False)
        assert np.min(stationary) < 0
        assert np.max(np.abs(answer - stationary)) <= 1e-13

    def test_a_newton_step_clipped_at_the_bound_would_not_descend(self):
        """Two coupled unknowns, on which the step to the unbounded minimiser, clipped at the bound, climbs.

        The minimiser over the bound is (0, 1), with a multiplier of 2 on the
        first coordinate. From (0, 3) the unbounded minimiser lies at about
        (-10.5, 10.5): clipped, the step moves the second coordinate away from
        1 and raises the objective, so steps built that way end where they start.
        """
        matrix = np.array([[1.0, 0.9], [0.9, 1.0]])
        minimiser = np.array([0.0, 1.0])
        linear = np.array([2.0, 0.0]) - matrix @ minimiser
        objective, hessian = _a_quadratic(matrix, linear)
        start = np.array([0.0, 3.0])

        # Guard the premise: the clipped Newton step climbs
        clipped = np.maximum(np.linalg.solve(matrix, -linear), 0.0)
        assert objective(clipped)[0] > objective(start)[0]

        answer = _WatchedSteps()(objective, start, hessian, True)
        assert np.max(np.abs(answer - minimiser)) <= 1e-13

    @pytest.mark.parametrize('seed', range(6))
    def test_they_end_at_the_non_negative_least_squares_solution(self, seed):
        """The exact minimum within the documented tolerance, which `1 + |f|` makes an absolute 1e-12 on f of 1e-5."""
        design, target = _a_least_squares_problem(seed)

        def objective(point):
            residual = design @ point - target
            return float(0.5 * residual @ residual), design.T @ residual

        exact = nnls(design, target, maxiter=50 * design.shape[1])[0]
        least = objective(exact)[0]
        answer = _WatchedSteps()(objective, np.ones(design.shape[1]), lambda point: design.T @ design, True)
        reached, gradient = objective(answer)
        assert np.all(answer >= 0)
        assert abs(reached - least) <= 1e-12 * (1 + abs(least))
        assert abs(reached - least) <= 1e-9 * abs(least)
        assert _natural_residual(answer, gradient, True) <= 1e-12


def _no_least_squares(*arguments, **options):
    """Stands in for scipy's nnls as one that does not finish, which it reports with a RuntimeError."""
    raise RuntimeError('Maximum number of iterations reached.')


# The lowest point the repeating sets of the cycling problem visit: its second and third coordinates held at zero,
# and the other two solved for with them there
CYCLING_LOWEST_VISITED = np.zeros(4)
CYCLING_LOWEST_VISITED[[0, 3]] = np.linalg.solve(CYCLING_HESSIAN[np.ix_([0, 3], [0, 3])], -CYCLING_LINEAR[[0, 3]])

# A start inside the bound beside the minimiser, where the objective is lower than at any point the sets visit
CYCLING_START_BESIDE_THE_MINIMISER = np.array([3.001, 1.001, 0.001, 3.001])


class TestTheModelWhoseMinimiserIsNotFound:
    """Where the sets of held points repeat and non-negative least squares does not finish either.

    `_model_step` then answers that it did not settle, with the step to the
    lowest point the sets visited, moved inside the bound, or with no step
    when none of them is lower than the point it started from. The steps
    take the first, and end on the second where they are.
    """

    def test_the_fixture_is_as_described(self):
        objective, _ = _a_quadratic(CYCLING_HESSIAN, CYCLING_LINEAR)
        lowest_visited = objective(CYCLING_LOWEST_VISITED)[0]
        assert np.all(CYCLING_LOWEST_VISITED >= 0)
        assert objective(CYCLING_MINIMISER)[0] < objective(CYCLING_START_BESIDE_THE_MINIMISER)[0] < lowest_visited
        assert lowest_visited < objective(np.ones(4))[0]

    def test_the_model_step_is_to_the_lowest_point_visited_and_is_not_settled(self, monkeypatch):
        monkeypatch.setattr(ipcs_module, 'nnls', _no_least_squares)
        point = np.ones(4)
        gradient = CYCLING_HESSIAN @ point + CYCLING_LINEAR
        with _within(20):
            step, settled = ipcs_module._model_step(CYCLING_HESSIAN.copy(), gradient, point, True)
        assert settled is False
        assert np.max(np.abs(point + step - CYCLING_LOWEST_VISITED)) <= 1e-12

    def test_the_model_step_is_no_step_where_no_point_visited_is_lower(self, monkeypatch):
        monkeypatch.setattr(ipcs_module, 'nnls', _no_least_squares)
        point = CYCLING_START_BESIDE_THE_MINIMISER.copy()
        gradient = CYCLING_HESSIAN @ point + CYCLING_LINEAR
        with _within(20):
            step, settled = ipcs_module._model_step(CYCLING_HESSIAN.copy(), gradient, point, True)
        assert settled is False
        assert not np.any(step)

    def test_the_steps_take_the_lowest_point_visited(self, monkeypatch):
        monkeypatch.setattr(ipcs_module, 'nnls', _no_least_squares)
        objective, hessian = _a_quadratic(CYCLING_HESSIAN, CYCLING_LINEAR)
        steps = _WatchedSteps()
        answer = steps(objective, np.ones(4), hessian, True)
        assert np.max(np.abs(answer - CYCLING_LOWEST_VISITED)) <= 1e-12
        values = steps.values_at_the_points_taken()
        assert len(values) == 2 and values[1] < values[0]

    def test_the_steps_end_where_they_are_and_say_why_where_no_point_visited_is_lower(self, monkeypatch, capsys):
        monkeypatch.setattr(ipcs_module, 'nnls', _no_least_squares)
        objective, hessian = _a_quadratic(CYCLING_HESSIAN, CYCLING_LINEAR)
        steps = _WatchedSteps()
        capsys.readouterr()
        answer = steps(objective, CYCLING_START_BESIDE_THE_MINIMISER.copy(), hessian, True)
        printed = capsys.readouterr().out

        # The start comes back, the objective was asked nowhere else, and the line names the end
        assert np.array_equal(answer, CYCLING_START_BESIDE_THE_MINIMISER)
        assert all(np.array_equal(point, answer) for point, _ in steps.asked)
        assert 'ended by a model whose minimiser was not found' in printed


class TestTheModelStepThatDoesNotDescend:
    """A model step along which the objective's slope is not negative leaves nothing to search, and ends the steps."""

    @pytest.mark.parametrize('bounded', [True, False])
    @pytest.mark.parametrize('kind', ['uphill', 'level'])
    def test_the_start_comes_back_and_the_objective_is_not_asked_along_the_step(
        self, monkeypatch, capsys, kind, bounded
    ):
        def a_step_that_does_not_descend(matrix, gradient, point, bounded):
            # Along the gradient, or across it: the first two coordinates of the gradient swapped, one negated
            if kind == 'uphill':
                return gradient.copy(), True
            return np.array([gradient[1], -gradient[0], 0.0, 0.0]), True

        monkeypatch.setattr(ipcs_module, '_model_step', a_step_that_does_not_descend)
        objective, hessian = _a_quadratic(KNOWN_HESSIAN, KNOWN_LINEAR)
        start = np.array([1.0, 2.0, 3.0, 4.0])

        # Guard the premise: the step is not zero, and the slope along it is positive or zero
        gradient = objective(start)[1]
        step, _ = a_step_that_does_not_descend(KNOWN_HESSIAN, gradient, start, bounded)
        assert np.linalg.norm(step) > 1.0
        assert (gradient @ step > 0) if kind == 'uphill' else (gradient @ step == 0)

        steps = _WatchedSteps()
        capsys.readouterr()
        answer = steps(objective, start.copy(), hessian, bounded)
        printed = capsys.readouterr().out

        # The start comes back, the objective was asked nowhere else, and the line names the end
        assert np.array_equal(answer, start)
        assert all(np.array_equal(point, start) for point, _ in steps.asked)
        assert 'ended by a model step that does not descend' in printed


def _a_double_well(point):
    """`sum((x^2 - 1)^2)/4 + x1*x2/10`, whose Hessian has two negative eigenvalues near the origin."""
    return float(np.sum(0.25 * (point**2 - 1) ** 2) + 0.1 * point[0] * point[1]), point**3 - point + 0.1 * point[::-1]


def _the_double_wells_hessian(point):
    return np.diag(3 * point**2 - 1) + np.array([[0.0, 0.1], [0.1, 0.0]])


def _a_logarithmic_well(point):
    """`sum(x - log(x))`, least at one everywhere, answering infinity at and below zero, where it is undefined."""
    if np.any(point <= 0):
        return np.inf, np.zeros(point.size)
    return float(np.sum(point - np.log(point))), 1.0 - 1.0 / point


def _a_root_well(point):
    """`sum(x - 2*sqrt(x))`, least at one everywhere, answering NaN below zero."""
    with np.errstate(invalid='ignore', divide='ignore'):
        return float(np.sum(point - 2.0 * np.sqrt(point))), 1.0 - 1.0 / np.sqrt(point)


def _a_misreported_bowl(point):
    """`|x|^2/2` with the sign of its gradient reversed, so that every model step climbs the objective."""
    return float(0.5 * point @ point), -point


# Objectives that are not quadratics, each with its Hessian, a start, the bound, and the minimiser the steps reach
CURVED_PROBLEMS = [
    pytest.param(
        _a_double_well, _the_double_wells_hessian, [0.1, 0.2], False, np.sqrt(0.9) * np.ones(2), id='double_well'
    ),
    pytest.param(
        _a_double_well, _the_double_wells_hessian, [0.1, 0.2], True, np.sqrt(0.9) * np.ones(2), id='bounded_double_well'
    ),
    pytest.param(
        _a_logarithmic_well, lambda point: np.diag(1.0 / point**2), [3.0, 0.2, 7.0], True, np.ones(3), id='logarithmic'
    ),
    pytest.param(_a_root_well, lambda point: np.diag(0.5 * point**-1.5), [5.0, 0.3], False, np.ones(2), id='root'),
]


class TestTheStepsOnACurvedObjective:
    """Where the model is not the objective the step is shortened until the objective is lower, or it is not taken."""

    @pytest.mark.parametrize('objective, hessian, start, bounded, minimiser', CURVED_PROBLEMS)
    def test_every_step_taken_lowers_the_objective_and_they_end_at_a_minimiser(
        self, objective, hessian, start, bounded, minimiser
    ):
        steps = _WatchedSteps()
        answer = steps(objective, np.array(start), hessian, bounded)

        # Each point taken is strictly lower than the one before it, and several were taken
        values = steps.values_at_the_points_taken()
        assert len(values) > 3
        assert all(later < earlier for earlier, later in zip(values, values[1:]))

        # Guard the claim: some trial was refused, so the search did shorten a step
        assert len(steps.asked) > len(values) + 1

        # The end is the minimiser, which is a stationary point with positive curvature
        assert np.max(np.abs(answer - minimiser)) <= 1e-6
        assert np.max(np.abs(objective(minimiser)[1])) <= 1e-12
        assert np.min(np.linalg.eigvalsh(hessian(minimiser))) > 0

    def test_a_hessian_with_negative_curvature_is_shifted_and_the_step_still_descends(self):
        """At the double well's start no Cholesky factor exists, and the first step taken is already lower."""
        start = np.array([0.1, 0.2])
        assert np.max(np.linalg.eigvalsh(_the_double_wells_hessian(start))) < 0
        steps = _WatchedSteps()
        steps(_a_double_well, start, _the_double_wells_hessian, False)
        values = steps.values_at_the_points_taken()
        assert values[1] < values[0]

    @pytest.mark.parametrize('curved', ['logarithmic', 'root'])
    def test_a_trial_the_objective_cannot_evaluate_is_shortened_past(self, curved):
        """From 3 the full step of `x - log(x)` and its half both land on zero, where the objective is infinite.

        From 5 the full step of `x - 2*sqrt(x)` lands below -7, where it is NaN.
        Either is a trial refused, not a point taken and not an error.
        """
        if curved == 'logarithmic':
            objective, hessian, start, bounded = _a_logarithmic_well, lambda point: np.diag(1.0 / point**2), 3.0, True
        else:
            objective, hessian, start, bounded = _a_root_well, lambda point: np.diag(0.5 * point**-1.5), 5.0, False
        steps = _WatchedSteps()
        answer = steps(objective, np.array([start]), hessian, bounded)

        # Guard the premise: the objective was asked where it has no finite value
        assert any(not np.isfinite(value) for _, value in steps.asked)

        # No such point was taken, and the steps went on to the minimiser
        assert all(np.isfinite(value) for value in steps.values_at_the_points_taken())
        assert abs(answer[0] - 1.0) <= 1e-6


class TestTheStepsThatCannotLowerTheObjective:
    """Where no trial lowers the objective the steps end at the point they hold, and ask the objective there last."""

    @pytest.mark.parametrize('bounded', [True, False])
    def test_a_step_that_climbs_is_not_taken(self, bounded):
        """The model of the misreported bowl points uphill, a thousand times the distance to the origin."""
        start = np.array([1.0, 2.0])
        steps = _WatchedSteps()
        answer = steps(_a_misreported_bowl, start.copy(), lambda point: 1e-3 * np.eye(2), bounded)

        # Guard the premise: trials were made, each higher than the start, the last of them a different point
        trials = steps.asked[1:-1]
        assert len(trials) > 10
        assert all(value > steps.asked[0][1] for _, value in trials)
        assert not np.array_equal(trials[-1][0], start)

        # The start is handed back, bit for bit
        assert np.array_equal(answer, start)

    @pytest.mark.parametrize('bounded', [True, False])
    def test_the_objective_is_asked_last_at_the_answer(self, bounded):
        """ipcs() returns the terms of the objective's last call, so that call has to be the answer's."""
        steps = _WatchedSteps()
        answer = steps(_a_misreported_bowl, np.array([1.0, 2.0]), lambda point: 1e-3 * np.eye(2), bounded)
        assert not np.array_equal(steps.asked[-2][0], answer)
        assert np.array_equal(steps.asked[-1][0], answer)

    @pytest.mark.parametrize('objective, hessian, start, bounded, minimiser', CURVED_PROBLEMS)
    def test_the_objective_is_asked_last_at_the_answer_of_a_solve_that_moved(
        self, objective, hessian, start, bounded, minimiser
    ):
        steps = _WatchedSteps()
        answer = steps(objective, np.array(start), hessian, bounded)
        assert not np.array_equal(answer, np.array(start))
        assert np.array_equal(steps.asked[-1][0], answer)


def _a_constant_objective(point):
    """An objective with no slope: the same value everywhere, and a zero gradient."""
    return 3.0, np.zeros(point.size)


class TestTheStepsEndWhereNothingSlopesOrCurves:
    """A Hessian with no Cholesky factor, zero or indefinite, is shifted, and the steps return.

    A susceptibility with no rank-2 part predicts no shift at any nucleus. With
    no regularisation and no contrast term the Kuprov objective is then the
    constant `sum(expt_pcs**2)`, and its gradient and its Hessian are zero.
    `_grumble` accepts that problem, and the optimiser ends on it at once.
    """

    @pytest.mark.parametrize('bounded', [True, False])
    @pytest.mark.parametrize(
        'matrix',
        [pytest.param(np.zeros((3, 3)), id='zero'), pytest.param(1.0 - np.eye(3), id='zero_diagonal')],
    )
    def test_a_constant_objective_hands_the_start_back(self, matrix, bounded):
        start = np.array([0.5, 1.0, 2.0])
        steps = _WatchedSteps()
        answer = steps(_a_constant_objective, start.copy(), lambda point: matrix, bounded)
        assert np.array_equal(answer, start)

    def test_a_slope_with_no_curvature_is_followed_down_to_the_bound(self):
        """`3 + sum(x)` over `x >= 0` is least at the corner, and its Hessian is zero."""

        def objective(point):
            return 3.0 + float(np.sum(point)), np.ones(point.size)

        steps = _WatchedSteps()
        answer = steps(objective, np.array([1.0, 2.0]), lambda point: np.zeros((2, 2)), True)
        assert np.array_equal(answer, np.zeros(2))

    def test_a_saddle_is_left_downhill_inside_the_bound(self):
        """`x1*x2` over `x >= 0` has the Hessian [[0, 1], [1, 0]], and is least, at zero, on either axis."""

        def objective(point):
            return float(point[0] * point[1]), point[::-1].copy()

        steps = _WatchedSteps()
        answer = steps(objective, np.array([1.0, 2.0]), lambda point: np.array([[0.0, 1.0], [1.0, 0.0]]), True)
        values = steps.values_at_the_points_taken()
        assert all(later < earlier for earlier, later in zip(values, values[1:]))
        assert np.all(answer >= 0)
        assert objective(answer)[0] == 0.0

    def test_a_susceptibility_with_no_rank_two_part_and_no_regularisation_ends(self, monkeypatch):
        """ipcs() itself, on the unit-test fixture with an isotropic susceptibility, lam=0 and sharpen=0."""
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        parameters = _ipcs_parameters()
        parameters['chi'] = np.eye(3)
        with _within(20):
            _, _, pred_pcs, err_ls, reg_a, reg_b = ipcs_module.ipcs(parameters, IPCS_NPOINTS, 0.0)

        # No shift is predicted anywhere, so the least-squares error is that of the data alone
        assert not np.any(pred_pcs)
        assert err_ls == pytest.approx(float(np.sum(parameters['expt_pcs'] ** 2)), rel=1e-12)
        assert reg_a == 0.0 and reg_b == 0.0


class TestTheStartOfTheSteps:
    """An empty start comes back as it is, and a start below the bound is moved onto it before anything is asked."""

    @pytest.mark.parametrize('bounded', [True, False])
    def test_an_empty_start_comes_back_and_nothing_is_asked(self, bounded):
        def refuse(*arguments):
            raise AssertionError('an empty problem was evaluated')

        start = np.zeros(0)
        answer = ipcs_module._finish_solve(refuse, start, refuse, bounded, 1e-12, 1e-12)
        assert answer.shape == (0,)

    def test_under_the_bound_the_objective_is_never_asked_below_zero(self):
        objective, hessian = _a_quadratic(KNOWN_HESSIAN, KNOWN_LINEAR)
        steps = _WatchedSteps()
        steps(objective, np.array([-1.0, 5.0, -2.0, 0.5]), hessian, True)
        assert np.array_equal(steps.asked[0][0], np.array([0.0, 5.0, 0.0, 0.5]))
        assert all(np.all(point >= 0) for point, _ in steps.asked)
        assert all(np.all(point >= 0) for point in steps.stepped_from)

    def test_a_model_step_that_leaves_the_bound_is_clipped_onto_it(self, monkeypatch):
        """The model's own step ends inside the bound. One that did not would still be tried, and taken, inside it."""

        def a_step_to_the_unbounded_minimiser(matrix, gradient, point, bounded):
            return np.linalg.solve(matrix, -gradient), True

        monkeypatch.setattr(ipcs_module, '_model_step', a_step_to_the_unbounded_minimiser)
        objective, hessian = _a_quadratic(KNOWN_HESSIAN, KNOWN_LINEAR)
        steps = _WatchedSteps()
        answer = steps(objective, np.ones(4), hessian, True)

        # Guard the premise: the step handed over left the bound, and a trial was made
        assert np.min(np.ones(4) + np.linalg.solve(KNOWN_HESSIAN, -(KNOWN_HESSIAN @ np.ones(4) + KNOWN_LINEAR))) < 0
        assert len(steps.asked) > 2

        # Every point asked, and the answer, are inside the bound
        assert all(np.all(point >= 0) for point, _ in steps.asked)
        assert np.all(answer >= 0)

    @pytest.mark.parametrize('bounded, expected', [(True, [0.0, 5.0, 0.0, 0.5]), (False, [-1.0, 5.0, -2.0, 0.5])])
    def test_a_start_that_cannot_be_improved_comes_back_on_the_bound_or_as_it_was(self, bounded, expected):
        """A constant objective moves nothing, so the answer is the start: on the bound under it, as it was without."""
        start = np.array([-1.0, 5.0, -2.0, 0.5])
        answer = _WatchedSteps()(_a_constant_objective, start.copy(), lambda point: np.eye(4), bounded)
        assert np.array_equal(answer, np.array(expected))
        assert np.array_equal(start, np.array([-1.0, 5.0, -2.0, 0.5]))


class _OneScriptedStep:
    """A Hessian in one unknown that reports `first_curvature` at its first call and `curvature` after it.

    The first model step is then `-gradient/first_curvature`, as long or as
    short as the test wants it, and every later one is the Newton step.
    """

    def __init__(self, first_curvature, curvature):
        self.first_curvature = first_curvature
        self.curvature = curvature
        self.calls = 0

    def __call__(self, point):
        self.calls += 1
        return np.array([[self.first_curvature if self.calls == 1 else self.curvature]])


class TestTheStoppingTestsOfTheSteps:
    """The two documented tests at 1e-12, each relative to the point the step starts from.

    `|f(x_i) - f(x_i+1)| < FunctionTolerance*(1 + |f(x_i)|)` on a step taken,
    and `|x_i - x_i+1| < StepTolerance*(1 + |x_i|)` on the model's step. Each
    test here scripts one first step that is half or twice its bound, on an
    objective or at a point of size 1e6, where the bound is 1e-6 and an
    absolute test of 1e-12 would answer differently. A step that meets its
    test ends the solve within that step of the start. One that does not is
    followed by Newton steps, which reach the minimiser far away.
    """

    @pytest.mark.parametrize('factor, stops', [(0.5, True), (2.0, False)])
    def test_the_function_tolerance_is_relative_to_the_objective(self, factor, stops):
        """`1e6 + x^2/2` from 1: a first step of `factor*1e-6` lowers the objective by that much.

        The step is five orders above its own bound, so only the function test can decide.
        """

        def objective(point):
            return 1.0e6 + 0.5 * float(point @ point), point.copy()

        first_step = factor * FUNCTION_TOLERANCE * (1 + 1.0e6)
        steps = _WatchedSteps()
        answer = steps(objective, np.array([1.0]), _OneScriptedStep(1.0 / first_step, 1.0), True)

        # Guard the premise: the first step taken changed the objective by about `factor` times the bound
        values = steps.values_at_the_points_taken()
        bound = FUNCTION_TOLERANCE * (1 + abs(values[0]))
        assert (values[0] - values[1]) / bound == pytest.approx(factor, rel=1e-3)

        # It ended the solve there, or the Newton steps after it reached the minimiser at zero
        if stops:
            assert answer[0] == pytest.approx(1.0 - first_step, abs=1e-12)
        else:
            assert abs(answer[0]) <= 1e-12

    @pytest.mark.parametrize('factor, stops', [(0.5, True), (2.0, False)])
    def test_the_step_tolerance_is_relative_to_the_point(self, factor, stops):
        """`(x - 1e6)^2/2` from 1e6 + 1: a first model step of `factor*1e-6`, which would lower the objective as much.

        That is six orders above the function test's bound, so only the step test can decide.
        """

        def objective(point):
            return 0.5 * float((point - 1.0e6) @ (point - 1.0e6)), point - 1.0e6

        start = 1.0e6 + 1.0
        first_step = factor * STEP_TOLERANCE * (1 + start)
        steps = _WatchedSteps()
        answer = steps(objective, np.array([start]), _OneScriptedStep(1.0 / first_step, 1.0), False)

        # It ended the solve within that step of the start, or the Newton steps reached the minimiser at 1e6
        if stops:
            assert abs(answer[0] - start) <= 1.01 * first_step
        else:
            assert abs(answer[0] - 1.0e6) <= 1e-9


class TestTheLineTheStepsPrint:
    """One line, starting "Newton steps from the optimiser's answer:" and ending with the natural residual."""

    @pytest.mark.parametrize('bounded', [True, False])
    def test_one_line_that_ends_with_the_natural_residual_of_the_answer(self, capsys, bounded):
        start = np.array([0.1, 0.2])
        capsys.readouterr()
        answer = ipcs_module._finish_solve(_a_double_well, start, _the_double_wells_hessian, bounded, 1e-12, 1e-12)
        printed = capsys.readouterr().out.splitlines()
        assert len(printed) == 1
        assert printed[0].startswith("Newton steps from the optimiser's answer:")
        assert printed[0].endswith('.')

        # The last number printed is the natural residual, to the digits printed
        residual = _natural_residual(answer, _a_double_well(answer)[1], bounded)
        assert 'natural residual' in printed[0]
        assert float(printed[0].rstrip('.').split()[-1]) == pytest.approx(residual, rel=2e-3, abs=1e-300)
        assert residual > 0


def _the_optimisers_answer(guess):
    """A point that is not the guess: positive, and different at every active point."""
    return np.arange(1.0, guess.size + 1.0)


def _the_steps_answer(start):
    """A point that is not the start: positive, and different at every active point."""
    return 0.5 * np.arange(start.size, 0.0, -1.0)


def _the_root_steps_answer(start):
    """A point that is neither the start nor the quadratic steps' answer: positive, and repeating every seven points."""
    return 0.25 + np.arange(start.size) % 7


def _the_active_points(source_cube, parameters):
    """The cube at the points of the variational volume, in the column-major order the active space is indexed in."""
    mask = _expected_active_space(parameters, IPCS_NPOINTS)
    assert not np.any(source_cube[~mask])
    return source_cube.ravel(order='F')[mask.ravel(order='F')]


class TestTheStepsAreWiredIn:
    """Where the objective is a quadratic and its Hessian a matrix, ipcs() runs the steps and embeds their answer.

    It hands them the optimiser's answer, objective, Hessian and bound. With
    the Hessian as a product and no contrast term it runs neither kind of
    steps, and the optimiser's answer is the density it returns. With the
    contrast term it runs the root steps instead (``DIV: 36290bb12fd84fe9fb7877``),
    with the matrix or with the products, and never the quadratic steps.
    """

    @pytest.mark.parametrize('equation, bounded', [('kuprov', True), ('poisson', False)])
    def test_they_start_from_the_optimisers_answer_and_theirs_is_the_cube(self, monkeypatch, equation, bounded):
        recorder = _stub_the_optimiser(monkeypatch, _the_optimisers_answer, _the_steps_answer)
        parameters = _ipcs_parameters()
        parameters['equation'] = equation
        source_cube = ipcs_module.ipcs(parameters, IPCS_NPOINTS, 0.34)[0]

        # One call, with the optimiser's answer, objective and Hessian, and the tolerances of the stopping tests
        assert len(recorder.steps.calls) == 1
        assert recorder.root_steps.calls == []
        call = recorder.steps.calls[0]
        assert np.array_equal(call.start, _the_optimisers_answer(recorder.x0))
        assert call.objective is recorder.fun
        assert callable(recorder.hess) and call.hessian is recorder.hess
        assert call.function_tolerance == FUNCTION_TOLERANCE
        assert call.step_tolerance == STEP_TOLERANCE

        # Bounded below exactly where the optimiser was
        assert (recorder.bounds is not None) is bounded
        assert call.bounded is bounded

        # The cube is the steps' answer at the active points, in their order, up to the one scaling of the density
        embedded = _the_active_points(source_cube, parameters)
        ratio = embedded / _the_steps_answer(call.start)
        assert ratio[0] > 0
        assert np.max(np.abs(ratio - ratio[0])) <= 1e-14 * ratio[0]

    @staticmethod
    def _the_cube_of_the_optimisers_answer(monkeypatch, parameters):
        """The cube of a quadratic run with the matrix on, whose steps hand back the optimiser's answer."""
        quadratic = dict(parameters, sharpen=0.0)
        recorder = _stub_the_optimiser(monkeypatch, _the_optimisers_answer)
        cube = ipcs_module.ipcs(quadratic, IPCS_NPOINTS, 0.34)[0]
        assert len(recorder.steps.calls) == 1
        return cube

    @pytest.mark.parametrize('equation', ['kuprov', 'poisson'])
    def test_with_the_hessian_as_a_product_the_optimisers_answer_stands(self, monkeypatch, equation):
        """Above the size limit no matrix is formed, the steps are not run, and the cube is the optimiser's answer."""
        parameters = _ipcs_parameters()
        parameters['equation'] = equation
        expected_cube = self._the_cube_of_the_optimisers_answer(monkeypatch, parameters)

        # The same run with the size limit at zero, and steps that would hand back something else
        monkeypatch.setattr(ipcs_module, '_MAX_EXPLICIT_HESSIAN_POINTS', 0)
        recorder = _stub_the_optimiser(monkeypatch, _the_optimisers_answer, _the_steps_answer)
        source_cube = ipcs_module.ipcs(parameters, IPCS_NPOINTS, 0.34)[0]
        assert recorder.n_active > 0
        assert recorder.hess is None and callable(recorder.hessp)
        assert recorder.steps.calls == []
        assert recorder.root_steps.calls == []
        assert np.array_equal(source_cube, expected_cube)
        assert np.any(source_cube != 0)

    @pytest.mark.parametrize('curvature', ['matrix', 'product'])
    @pytest.mark.parametrize('equation, bounded', [('kuprov', True), ('poisson', False)])
    @pytest.mark.parametrize('sharpen', [1.0, 1e-9])
    def test_with_the_contrast_term_the_root_steps_start_from_the_optimisers_answer_and_theirs_is_the_cube(
        self, monkeypatch, sharpen, equation, bounded, curvature
    ):
        """Any positive `sharpen` sends the solve to the root steps, whichever form the Hessian takes.

        They are handed the optimiser's answer, the objective, the Hessian
        matrix or its product, whichever ipcs() handed the optimiser, the
        column the held pivot leaves out, and the bound. The quadratic steps
        are not run, and the cube is the root steps' answer.
        """
        _choose_curvature(monkeypatch, curvature)
        recorder = _stub_the_optimiser(monkeypatch, _the_optimisers_answer, _the_steps_answer, _the_root_steps_answer)
        parameters = _ipcs_parameters()
        parameters['equation'] = equation
        parameters['sharpen'] = sharpen
        source_cube = ipcs_module.ipcs(parameters, IPCS_NPOINTS, 0.34)[0]

        # One call of the root steps and none of the quadratic ones, from the optimiser's answer, with its objective
        assert recorder.n_active > 0
        assert recorder.steps.calls == []
        assert len(recorder.root_steps.calls) == 1
        call = recorder.root_steps.calls[0]
        assert np.array_equal(call.start, _the_optimisers_answer(recorder.x0))
        assert call.objective is recorder.fun

        # The curvature the optimiser was handed, in the form it was handed, and the column of the held pivot
        if curvature == 'matrix':
            assert callable(recorder.hess) and recorder.hessp is None
            assert call.hessian is recorder.hess and call.hessian_product is None
        else:
            assert recorder.hess is None and callable(recorder.hessp)
            assert call.hessian is None and call.hessian_product is recorder.hessp
        assert callable(call.pivot_column)

        # Bounded below exactly where the optimiser was
        assert (recorder.bounds is not None) is bounded
        assert call.bounded is bounded

        # The cube is the root steps' answer at the active points, in their order, up to the one scaling of the density
        embedded = _the_active_points(source_cube, parameters)
        ratio = embedded / _the_root_steps_answer(call.start)
        assert ratio[0] > 0
        assert np.max(np.abs(ratio - ratio[0])) <= 1e-14 * ratio[0]

    def test_an_empty_variational_volume_passes_through_the_real_steps(self, monkeypatch):
        recorder = _RecordingMinimize()
        monkeypatch.setattr(ipcs_module, 'minimize', recorder)
        source_cube = ipcs_module.ipcs(_ipcs_parameters(confine=(4.0, 1.5)), IPCS_NPOINTS, 0.34)[0]
        assert recorder.n_active == 0
        assert not np.any(source_cube)


def _the_terms_are_the_answers(solve, parameters, source_cube, pred_pcs, err_ls, reg_a, reg_b):
    """Check that `err_ls`, `reg_a` and `reg_b` are those of the density ipcs() returned.

    `solve` holds the steps' `answer` and the `objective`. Two identities that
    hold outside the objective: the least-squares error is the squared
    distance of the returned shifts from the data, and the three terms add up
    to the objective at the steps' answer.
    """
    # The cube is the steps' answer at the active points, up to the one scaling of the density
    answer = solve.answer
    assert answer is not None and answer.size > 0
    embedded = _the_active_points(source_cube, parameters)
    scaling = np.max(np.abs(answer)) / np.max(np.abs(embedded))
    assert np.max(np.abs(embedded * scaling - answer)) <= 1e-13 * np.max(np.abs(answer))

    # The least-squares error is that of the shifts ipcs() returns, to the rounding of a shift
    data = parameters['expt_pcs']
    distance = float(np.sum((pred_pcs - data) ** 2))
    assert err_ls > 0.0
    assert abs(err_ls - distance) <= 1e-12 * np.sqrt(distance * np.sum(data**2))

    # The three terms add up to the objective at the answer
    assert err_ls + reg_a + reg_b == pytest.approx(solve.objective(answer)[0], rel=1e-12)


# ---------------------------------------------------------------------------
# The root steps after the optimiser: with the contrast term ipcs() continues from trust-constr's answer to a root of
# the natural residual of the gradient its objective returns, with the Hessian it hands the optimiser and the column
# of that gradient's Jacobian which the held pivot leaves out of the Hessian
# DIV: 36290bb12fd84fe9fb7877
# ---------------------------------------------------------------------------

# The physical susceptibility of _ipcs_parameters(), at which the least-squares curvature is 1e-61
PHYSICAL_CHI = np.diag([1.0e-32, 1.0e-32, -2.0e-32])

# The words the root steps' line starts with
ROOT_STEPS_LINE = "Newton steps to the root from the optimiser's answer:"

# The line they print when they take no step because the optimiser's answer has no residual
NO_ROOT_STEPS_LINE = f'{ROOT_STEPS_LINE} none, the density is zero or not finite there.'

# What the line adds to what ended the steps when they end short of a root, and hand back the optimiser's answer
SHORT_OF_A_ROOT = ", short of a root, so the optimiser's answer is returned"

# What it adds when they end at a root whose objective is above the optimiser's answer's, and hand back that answer
ABOVE_THE_OPTIMISERS_OBJECTIVE = ", at an objective above the optimiser's, so its answer is returned"

# What ipcs() handed the root steps, one capture per set-up; the captures are closures, which reading does not change
_CAPTURED_PROBLEMS: dict[tuple, types.SimpleNamespace] = {}


def _contrast_problem(
    equation='kuprov', lam=0.0, chi='physical', curvature='matrix', volume='fixture', optimiser='stub', sharpen=1.0
):
    """What ipcs() hands the root steps on a unit-test fixture under the contrast term, captured once for each set-up.

    `chi` is 'physical', at which the Kuprov equation's least-squares term
    vanishes and the contrast and Tikhonov terms are the whole curvature, or
    'unit'. The Poisson equation does not read it. `volume` is 'fixture', the variational volume
    of `_ipcs_parameters()`, or 'wide', the whole cube of
    `_wide_open_parameters()`. The optimiser hands back the uniform guess, or
    is scipy's, run for real, when `optimiser` is 'real'; the random Poisson
    guess is seeded. Returns the root steps' recorded call, its `start` the
    optimiser's answer, with the indices of the active points in the
    column-major flattened cube as `active_flat` and the cube's size as
    `cube_size`.
    """
    key = (equation, lam, chi, curvature, volume, optimiser, sharpen)
    if key not in _CAPTURED_PROBLEMS:
        # The fixture under the contrast term
        parameters = _wide_open_parameters() if volume == 'wide' else _ipcs_parameters()
        parameters['equation'] = equation
        parameters['sharpen'] = sharpen
        parameters['chi'] = PHYSICAL_CHI if chi == 'physical' else UNIT_CHI

        # Run ipcs() to the root steps, which record what they are handed
        with pytest.MonkeyPatch.context() as patch:
            _choose_curvature(patch, curvature)
            recorder = _stub_the_optimiser(patch)
            if optimiser == 'real':
                patch.setattr(ipcs_module, 'minimize', scipy_minimize)
            patch.setattr(np.random, 'rand', lambda n: np.random.default_rng(20261029).random(n))
            ipcs_module.ipcs(parameters, IPCS_NPOINTS, lam)

        # Guard the gate: the contrast term sent the solve to the root steps, with the form of Hessian asked for
        assert recorder.steps.calls == []
        assert len(recorder.root_steps.calls) == 1
        call = recorder.root_steps.calls[0]
        assert (call.hessian is not None) is (curvature == 'matrix')

        # The active points' place in the cube, from the variational volume rebuilt without ipcs()
        mask = _expected_active_space(parameters, IPCS_NPOINTS).ravel(order='F')
        assert call.start.size == np.count_nonzero(mask)
        call.active_flat = np.flatnonzero(mask)
        call.cube_size = mask.size
        _CAPTURED_PROBLEMS[key] = call
    return _CAPTURED_PROBLEMS[key]


def _hessian_times(call, point, direction):
    """The Hessian ipcs() handed the root steps, at a point, times a direction: as a matrix or as its product."""
    if call.hessian is not None:
        return call.hessian(point) @ direction
    return np.asarray(call.hessian_product(point, direction), dtype=float)


def _central_difference_of_the_gradient(objective, point, direction, step=1e-5):
    """The derivative along a direction of the gradient the objective returns, by central differences."""
    return (objective(point + step * direction)[1] - objective(point - step * direction)[1]) / (2.0 * step)


def _a_position(call, placement):
    """The position of an active point, chosen by its neighbours in the flattened cube, which the maximum's row reads.

    'interior': both of its neighbours in the cube are active. 'beside the
    volume': inside the cube, with one neighbour active and the other outside
    the variational volume, whose density is zero. 'last of the cube' and
    'first of the cube': the ends, which have one neighbour each.
    """
    # Where the active points sit, and which of them have active neighbours
    flat, size = call.active_flat, call.cube_size
    active = np.zeros(size, dtype=bool)
    active[flat] = True
    inside = (flat > 0) & (flat < size - 1)
    lower = active[np.maximum(flat - 1, 0)]
    upper = active[np.minimum(flat + 1, size - 1)]

    # The ends of the cube, which the volume must reach
    if placement == 'first of the cube':
        assert flat[0] == 0
        return 0
    if placement == 'last of the cube':
        assert flat[-1] == size - 1
        return flat.size - 1

    # The middle one of the points inside the cube with both neighbours active, or with one
    candidates = (
        np.flatnonzero(inside & lower & upper) if placement == 'interior' else np.flatnonzero(inside & (lower != upper))
    )
    assert candidates.size > 0, placement
    return int(candidates[candidates.size // 2])


def _a_state_peaked_at(size, position, peak=10.0, seed=20261121):
    """Densities spread over (0.2, 9.0] with `peak` at one position, its size a whole unit clear of the rest."""
    state = np.random.default_rng(seed).uniform(0.2, 9.0, size=size)
    state[position] = peak
    return state


def _directions_through(position, size, seed=20261122):
    """A random unit direction that moves the density at `position`, and the unit vector at `position`."""
    direction = np.random.default_rng(seed).standard_normal(size)
    direction[position] = 1.0
    unit_vector = np.zeros(size)
    unit_vector[position] = 1.0
    return [direction / np.linalg.norm(direction), unit_vector]


class TestTheColumnOfTheHeldPivot:
    """The Hessian ipcs() hands over, plus the column the held pivot leaves out, is the Jacobian of the gradient.

    The objective's gradient, and its Hessian, hold the contrast term's pivot,
    half the largest |density|, fixed, so the Hessian misses how the gradient
    moves with the density at its maximum. The root steps add that column, from
    the `pivot_column` ipcs() hands them. Both are checked here against central
    differences of the gradient the objective returns, which read neither,
    along a random direction that moves the maximum and along the maximum's own
    coordinate: with the maximum inside the variational volume, beside its
    edge, at the last and at the first point of the flattened cube, inside the
    whole cube, and negative. The difference step of 1e-5 moves no maximum,
    which stands a whole unit clear of the rest.

    At the physical susceptibility the Kuprov curvature is the contrast term's
    and the Tikhonov term's alone, so the column is a large part of it. The
    Poisson equation keeps its least-squares term, against which `sharpen` is
    1e3 there. Measured in every case below: without the column
    the Hessian misses the differences by 9.8e-3 to all of them, and with it
    the two agree to 8.7e-9. The tolerance is 1e-7, and the Hessian alone must
    miss by 1e-4 or more, so that the column is needed.
    """

    CASES = [
        pytest.param('kuprov', 'fixture', 'interior', 10.0, 1.0, id='interior'),
        pytest.param('kuprov', 'fixture', 'beside the volume', 10.0, 1.0, id='beside_the_volume'),
        pytest.param('kuprov', 'fixture', 'last of the cube', 10.0, 1.0, id='last_of_the_cube'),
        pytest.param('kuprov', 'wide', 'first of the cube', 10.0, 1.0, id='first_of_the_cube'),
        pytest.param('kuprov', 'wide', 'interior', 10.0, 1.0, id='interior_of_the_whole_cube'),
        pytest.param('poisson', 'fixture', 'interior', -10.0, 1e3, id='negative'),
    ]

    @pytest.mark.parametrize('lam', [0.0, 1e-3])
    @pytest.mark.parametrize('curvature', ['matrix', 'product'])
    @pytest.mark.parametrize('equation, volume, placement, peak, sharpen', CASES)
    def test_it_completes_the_hessian_to_the_jacobian_of_the_returned_gradient(
        self, equation, volume, placement, peak, sharpen, curvature, lam
    ):
        call = _contrast_problem(equation, lam, 'physical', curvature, volume, sharpen=sharpen)
        position = _a_position(call, placement)
        point = _a_state_peaked_at(call.start.size, position, peak)

        # The column is the one at the maximum, as the objective finds it
        row, column = call.pivot_column(point)
        assert row == position
        assert column.shape == point.shape

        # Along each direction the Hessian and the column are the difference of two gradients; the Hessian alone is not
        for direction in _directions_through(position, point.size):
            expected = _central_difference_of_the_gradient(call.objective, point, direction)
            hessian_alone = _hessian_times(call, point, direction)
            scale = float(np.max(np.abs(expected)))
            assert scale > 0
            assert np.max(np.abs(hessian_alone + column * direction[row] - expected)) <= 1e-7 * scale
            assert np.max(np.abs(hessian_alone - expected)) >= 1e-4 * scale


class _TheFirstSolveIsTaken(Exception):
    """Raised by `_WatchedLinearSolves` once the first linear solve has run, which ends the root steps there."""


class _WatchedLinearSolves:
    """The root steps' two linear solves, run for real, with what the first call is handed kept, and the steps ended.

    The direct solve keeps its arguments and the step it returns. The Krylov
    solve keeps its point, its held points, its tolerance and its step, and
    asks the Jacobian's product it is handed for `directions(point)` while the
    solve runs: the product reads the point of the step it was built for, which
    later steps move. Either then raises `_TheFirstSolveIsTaken`, so that the
    rest of the steps, which these tests do not read, are not paid for.
    """

    def __init__(self, monkeypatch, directions):
        self.directions = directions
        self.direct = None
        self.krylov = None
        real_direct = ipcs_module._root_step_direct
        real_krylov = ipcs_module._root_step_krylov

        def watched_direct(hessian_matrix, row, column, point, gradient, held):
            # What the first solve is handed, kept before it runs
            handed = None
            if self.direct is None:
                handed = types.SimpleNamespace(
                    hessian_matrix=np.array(hessian_matrix),
                    row=row,
                    column=np.array(column),
                    point=np.array(point),
                    gradient=np.array(gradient),
                    held=np.array(held),
                )
            step = real_direct(hessian_matrix, row, column, point, gradient, held)
            if handed is not None:
                handed.step = None if step is None else np.array(step)
                self.direct = handed
                raise _TheFirstSolveIsTaken()
            return step

        def watched_krylov(jacobian_product, point, gradient, held, forcing, *absolute_tolerance):
            step, products, limited = real_krylov(jacobian_product, point, gradient, held, forcing, *absolute_tolerance)
            if self.krylov is None:
                directions = self.directions(point)
                self.krylov = types.SimpleNamespace(
                    point=np.array(point),
                    gradient=np.array(gradient),
                    held=np.array(held),
                    forcing=forcing,
                    absolute_tolerance=absolute_tolerance[0] if absolute_tolerance else 0.0,
                    step=None if step is None else np.array(step),
                    limited=limited,
                    directions=directions,
                    products=[np.array(jacobian_product(direction)) for direction in directions],
                    product_of_the_step=None if step is None else np.array(jacobian_product(step)),
                )
                raise _TheFirstSolveIsTaken()
            return step, products, limited

        monkeypatch.setattr(ipcs_module, '_root_step_direct', watched_direct)
        monkeypatch.setattr(ipcs_module, '_root_step_krylov', watched_krylov)


def _a_start_with_held_points(size, position, seed=20261123):
    """A peaked density with a third of its other points at 1e-3, where a positive gradient holds them on the bound."""
    gen = np.random.default_rng(seed)
    state = _a_state_peaked_at(size, position)
    small = gen.choice(np.delete(np.arange(size), position), size // 3, replace=False)
    state[small] = 1e-3
    return state


class TestTheJacobianTheRootStepsUse:
    """Inside the root steps, at the point a step starts from, the Jacobian is central differences of the gradient.

    The steps run for real on the bounded fixture from a peaked density with a
    third of its points small enough to be held, and their first linear solve
    is watched (`_WatchedLinearSolves`). The Jacobian it uses is checked
    against central differences of the gradient the objective returns, as in
    `TestTheColumnOfTheHeldPivot`, and its step against the semismooth Newton
    system of the natural residual `x - max(x - g, 0)`: the held points, where
    `x <= g`, step onto the bound exactly, and at the free points the gradient's
    change along the step cancels the gradient. The direct solve does that to
    rounding; GMRES to the tolerance it was handed, relative to its right side,
    which is the module's `_KRYLOV_TOLERANCE` at every step, so that it takes
    the steps the direct solve takes.
    """

    @staticmethod
    def _first_solve(monkeypatch, curvature, chi='physical'):
        call = _contrast_problem('kuprov', 1e-3, chi, curvature)
        position = _a_position(call, 'interior')
        start = _a_start_with_held_points(call.start.size, position)

        # The directions asked of the Krylov solve's product, through the maximum of the point it is at
        def directions(point):
            return _directions_through(int(np.argmax(np.abs(point))), point.size)

        solves = _WatchedLinearSolves(monkeypatch, directions)
        with _within(60), pytest.raises(_TheFirstSolveIsTaken):
            ipcs_module._finish_contrast_solve(
                call.objective, start, call.hessian, call.hessian_product, call.pivot_column, call.bounded
            )
        first = solves.direct if curvature == 'matrix' else solves.krylov
        assert first is not None and first.step is not None
        assert np.array_equal(first.point, start)

        # Guard the premise: some points are held, not all, and not the maximum
        assert 0 < np.count_nonzero(first.held) < first.held.size
        assert not first.held[position]
        return call, first

    @pytest.mark.parametrize('curvature', ['matrix', 'product'])
    def test_the_points_held_are_those_whose_gradient_is_at_least_the_density_and_step_onto_the_bound(
        self, monkeypatch, curvature
    ):
        call, first = self._first_solve(monkeypatch, curvature)
        assert np.array_equal(first.gradient, call.objective(first.point)[1])
        assert np.array_equal(first.held, first.point - first.gradient <= 0)
        assert np.array_equal(first.step[first.held], -first.point[first.held])

    @pytest.mark.parametrize('curvature', ['matrix', 'product'])
    def test_the_jacobian_is_central_differences_of_the_gradient(self, monkeypatch, curvature):
        call, first = self._first_solve(monkeypatch, curvature)
        point = first.point
        row = int(np.argmax(np.abs(point)))
        for index, direction in enumerate(_directions_through(row, point.size)):
            # The product the solve used, or the matrix and the column at their position
            if curvature == 'matrix':
                assert first.row == row
                used = first.hessian_matrix @ direction + first.column * direction[first.row]
            else:
                assert np.array_equal(first.directions[index], direction)
                used = first.products[index]
            expected = _central_difference_of_the_gradient(call.objective, point, direction)
            assert np.max(np.abs(used - expected)) <= 1e-7 * np.max(np.abs(expected))

    def test_the_direct_step_solves_the_newton_system_of_the_natural_residual(self, monkeypatch):
        call, first = self._first_solve(monkeypatch, 'matrix')
        point, gradient, step, free = first.point, first.gradient, first.step, ~first.held

        # With the Jacobian it was handed, to rounding
        jacobian = first.hessian_matrix.copy()
        jacobian[:, first.row] += first.column
        assert np.max(np.abs((jacobian @ step)[free] + gradient[free])) <= 1e-10 * np.max(np.abs(gradient[free]))

        # With the gradient's own change along the step, to the accuracy of the differences
        size = 1e-6 * np.max(np.abs(point)) / np.max(np.abs(step))
        change = _central_difference_of_the_gradient(call.objective, point, step, size)
        assert np.max(np.abs(change[free] + gradient[free])) <= 1e-5 * np.max(np.abs(gradient[free]))

    def test_the_krylov_step_solves_it_to_its_tolerance(self, monkeypatch):
        """At the unit susceptibility, where GMRES reaches the tolerance within the product limit.

        At the physical one, from the same start, restarted GMRES stalls at a
        tenth of the right side and stops at the limit.
        """
        call, first = self._first_solve(monkeypatch, 'product', 'unit')
        gradient, step, held, free = first.gradient, first.step, first.held, ~first.held

        # The right side of the reduced system, from the held points' steps through the gradient's differences
        held_step = np.where(held, step, 0.0)
        size = 1e-6 * np.max(np.abs(first.point)) / np.max(np.abs(held_step))
        right_side = (
            -gradient[free] - _central_difference_of_the_gradient(call.objective, first.point, held_step, size)[free]
        )

        # GMRES was handed the module's tolerance, and an absolute one below the start's residual
        assert first.forcing == ipcs_module._KRYLOV_TOLERANCE
        residual = first.point - np.maximum(first.point - gradient, 0.0)
        assert 0 < first.absolute_tolerance < 1e-6 * np.linalg.norm(residual)

        # The linear residual is within the tolerance GMRES was handed, before the product limit
        linear_residual = np.linalg.norm(first.product_of_the_step[free] + gradient[free])
        assert not first.limited
        assert linear_residual <= (first.forcing + 1e-5) * np.linalg.norm(right_side)


def _no_column(point):
    """A pivot column of zeros at the largest |density|: the Jacobian is the Hessian alone."""
    return int(np.argmax(np.abs(point))), np.zeros(point.size)


# A field whose Jacobian is a symmetric matrix with one column added, as the held pivot adds one: nonsymmetric
FIELD_ROW = 1
FIELD_COLUMN = np.array([0.7, -0.4, 0.3, 1.1])
FIELD_JACOBIAN = KNOWN_HESSIAN + np.outer(FIELD_COLUMN, np.eye(4)[FIELD_ROW])

# Its root under the bound: two points on it, where the field is positive, and the field zero at the other two
FIELD_ROOT = np.array([0.0, 2.0, 0.0, 1.0])
FIELD_LINEAR = np.array([3.0, 0.0, 0.5, 0.0]) - FIELD_JACOBIAN @ FIELD_ROOT

# A start beside the root, whose held points are the root's
FIELD_START_BESIDE_THE_ROOT = np.array([0.1, 2.5, 0.2, 1.5])


def _the_field(point):
    """The field `F x + c` as a gradient, beside a value of zero everywhere.

    F is not symmetric, so the field is the gradient of no objective, and the
    value is the same at every point, which is never above the optimiser's.
    """
    return 0.0, FIELD_JACOBIAN @ point + FIELD_LINEAR


def _the_fields_column(point):
    """The column the field's Hessian, KNOWN_HESSIAN, leaves out, at its position."""
    return FIELD_ROW, FIELD_COLUMN.copy()


# The point and the gradient of the Newton steps below, and the three ways the column's point and the held points sit
STEP_POINT = np.array([0.3, 2.0, 0.7, 1.5])
STEP_GRADIENT = np.array([1.0, -0.5, 0.2, 0.8])
STEP_CASES = [
    pytest.param(1, [True, False, True, False], id='the_columns_point_free_after_a_held_one'),
    pytest.param(2, [True, False, True, False], id='the_columns_point_held'),
    pytest.param(3, [False, True, False, False], id='the_columns_point_last_after_a_held_one'),
]


def _the_dense_newton_step(row, held):
    """The semismooth Newton step of the natural residual, solved densely here, with the column at `row`.

    The held points step onto the bound, and the free ones solve
    `J_ff d_f = -g_f - J_fh d_h`, J being KNOWN_HESSIAN with FIELD_COLUMN added
    as column `row`.
    """
    jacobian = KNOWN_HESSIAN + np.outer(FIELD_COLUMN, np.eye(4)[row])
    held = np.array(held)
    free = ~held
    step = np.zeros(4)
    step[held] = -STEP_POINT[held]
    right_side = -STEP_GRADIENT[free] - jacobian[np.ix_(free, held)] @ step[held]
    step[free] = np.linalg.solve(jacobian[np.ix_(free, free)], right_side)
    return step


class TestTheNewtonStepOfTheNaturalResidual:
    """Both linear solves of the root steps against the dense solve of `_the_dense_newton_step`.

    Four unknowns, with the column's own point free after a held point, held,
    and last after a held point, so that its place among the free points is
    not its place among all of them. GMRES is asked for 1e-14, which a system
    of three unknowns reaches.
    """

    @pytest.mark.parametrize('row, held', STEP_CASES)
    def test_the_direct_step_is_the_dense_solve_and_leaves_the_matrix_as_it_was(self, row, held):
        matrix = KNOWN_HESSIAN.copy()
        step = ipcs_module._root_step_direct(
            matrix, row, FIELD_COLUMN.copy(), STEP_POINT, STEP_GRADIENT, np.array(held)
        )
        expected = _the_dense_newton_step(row, held)
        assert step is not None
        assert np.max(np.abs(step - expected)) <= 1e-13 * np.max(np.abs(expected))
        assert np.array_equal(matrix, KNOWN_HESSIAN)

    @pytest.mark.parametrize('row, held', STEP_CASES)
    def test_the_krylov_step_at_a_tight_tolerance_is_the_dense_solve(self, row, held):
        jacobian = KNOWN_HESSIAN + np.outer(FIELD_COLUMN, np.eye(4)[row])
        step, products, limited = ipcs_module._root_step_krylov(
            lambda vector: jacobian @ vector, STEP_POINT, STEP_GRADIENT, np.array(held), 1e-14
        )
        expected = _the_dense_newton_step(row, held)
        assert step is not None and products > 0 and not limited
        assert np.max(np.abs(step - expected)) <= 1e-12 * np.max(np.abs(expected))


# A diagonal Jacobian of 40 eigenvalues over three decades, which GMRES takes many products to solve, and a gradient
SPREAD_EIGENVALUES = np.logspace(0.0, 3.0, 40)
SPREAD_GRADIENT = np.random.default_rng(20261124).standard_normal(40)


class TestTheKrylovStepStopsAtTheAbsoluteTolerance:
    """GMRES stops once the 2-norm of the linear residual is within the absolute tolerance, short of the relative one.

    The root steps hand `_root_step_krylov` half the residual test's rounding
    as its absolute tolerance, which is all the next step can use; near a root
    the relative tolerance alone asks for less. On `SPREAD_EIGENVALUES`, no
    point held, with a relative tolerance of 1e-14, as measured:
    alone, GMRES takes 53 products to a linear residual of 4.7e-15 of the right
    side; with an absolute tolerance of 1e-2 of the right side as well, 30
    products to 8.9e-3 of it; with one above the right side, none.
    """

    @staticmethod
    def _solve(absolute_tolerance):
        """The Krylov step on the spread diagonal, every point free, at a relative tolerance of 1e-14."""
        return ipcs_module._root_step_krylov(
            lambda vector: SPREAD_EIGENVALUES * vector,
            np.ones(SPREAD_EIGENVALUES.size),
            SPREAD_GRADIENT,
            np.zeros(SPREAD_EIGENVALUES.size, dtype=bool),
            1e-14,
            absolute_tolerance,
        )

    def test_it_stops_within_the_absolute_tolerance_and_short_of_the_relative_one(self):
        right_side = float(np.linalg.norm(SPREAD_GRADIENT))
        _, products_without, _ = self._solve(0.0)
        step, products, limited = self._solve(1e-2 * right_side)
        assert step is not None and not limited

        # Within the absolute tolerance, far above the relative one, and in fewer products than without it
        linear_residual = float(np.linalg.norm(SPREAD_EIGENVALUES * step + SPREAD_GRADIENT))
        assert 1e-10 * right_side < linear_residual <= 1e-2 * right_side
        assert products < products_without

    def test_a_right_side_within_the_absolute_tolerance_takes_no_product(self):
        step, products, limited = self._solve(2.0 * float(np.linalg.norm(SPREAD_GRADIENT)))
        assert step is not None and not limited
        assert products == 0
        assert np.array_equal(step, np.zeros(SPREAD_EIGENVALUES.size))


class _WatchedRootSteps:
    """The root steps, run for real, with every call of the objective kept."""

    def __init__(self):
        self.real_steps = ipcs_module._finish_contrast_solve
        self.objective = None
        self.answer = None
        self.asked: list[tuple[np.ndarray, float]] = []

    def __call__(self, objective, start, hessian, hessian_product, pivot_column, bounded):
        # Keep each point the objective is asked at, and what it answered
        def watched_objective(point):
            value, gradient = objective(point)
            self.asked.append((np.array(point, dtype=float), float(value)))
            return value, gradient

        self.objective = objective
        with _within(60):
            self.answer = self.real_steps(watched_objective, start, hessian, hessian_product, pivot_column, bounded)
        return self.answer


def _the_root_steps_report(printed):
    """The one line the root steps printed, read: the steps taken, what ended them, and the residuals at both ends."""
    lines = [line for line in printed.splitlines() if line.startswith(ROOT_STEPS_LINE)]
    assert len(lines) == 1, printed
    pattern = re.escape(ROOT_STEPS_LINE) + (
        r' (\d+), ended by (.+), objective \S+ to \S+, natural residual (\S+) to (\S+), (.+)\.'
    )
    match = re.fullmatch(pattern, lines[0])
    assert match is not None, lines[0]
    return types.SimpleNamespace(
        line=lines[0],
        steps=int(match[1]),
        ended_by=match[2],
        start_residual=float(match[3]),
        residual=float(match[4]),
        cost=match[5],
    )


def _a_product_of(matrix):
    """A Hessian product, at any point, of a fixed matrix."""
    return lambda point, vector: matrix @ vector


# Starts inside the bound, on the wrong face of it, beside the root, at the root, and outside the bound
FIELD_STARTS = [
    pytest.param([1.0, 1.0, 1.0, 1.0], id='inside'),
    pytest.param([2.0, 0.0, 3.0, 0.0], id='the_wrong_face'),
    pytest.param(list(FIELD_START_BESIDE_THE_ROOT), id='beside_the_root'),
    pytest.param(list(FIELD_ROOT), id='the_root'),
    pytest.param([-1.0, 5.0, -2.0, 0.5], id='outside'),
]


class TestTheRootStepsOnAKnownRoot:
    """On small problems whose root is known, the steps end on it, and with the column in one step from beside it.

    The field `F x + c`, where F is KNOWN_HESSIAN with a column added, as the
    held pivot adds one, has all its principal minors positive, so its natural
    residual under the bound has the one root FIELD_ROOT. The steps are handed
    KNOWN_HESSIAN as the matrix or as its product, and the column. The convex
    quadratics of KNOWN_HESSIAN and CYCLING_HESSIAN, with no column, have their
    Karush-Kuhn-Tucker minimisers as roots, the second where holding and
    releasing every point at once goes in a circle.
    """

    def test_the_field_has_one_root_under_the_bound(self):
        # Every principal minor is positive, so the complementarity problem has one solution
        for size in range(1, 5):
            for subset in itertools.combinations(range(4), size):
                assert np.linalg.det(FIELD_JACOBIAN[np.ix_(subset, subset)]) > 0, subset

        # And it is the root: the field is zero off the bound and positive on it
        field = FIELD_JACOBIAN @ FIELD_ROOT + FIELD_LINEAR
        assert np.all(field[FIELD_ROOT > 0] == 0.0) and np.all(field[FIELD_ROOT == 0] > 0)
        assert not np.allclose(FIELD_JACOBIAN, FIELD_JACOBIAN.T)

    @pytest.mark.parametrize('curvature', ['matrix', 'product'])
    @pytest.mark.parametrize('start', FIELD_STARTS)
    def test_they_end_on_the_root_of_the_field(self, capsys, start, curvature):
        hessian = (lambda point: KNOWN_HESSIAN) if curvature == 'matrix' else None
        product = None if curvature == 'matrix' else _a_product_of(KNOWN_HESSIAN)
        capsys.readouterr()
        answer = _WatchedRootSteps()(_the_field, np.array(start), hessian, product, _the_fields_column, True)
        report = _the_root_steps_report(capsys.readouterr().out)
        assert np.max(np.abs(answer - FIELD_ROOT)) <= 1e-13
        assert np.all(answer[FIELD_ROOT == 0] == 0.0)
        assert report.ended_by in ('the residual test', 'the step test')

    @pytest.mark.parametrize('curvature', ['matrix', 'product'])
    def test_from_beside_the_root_one_newton_step_lands_on_it(self, curvature):
        """The held points at the start are the root's, so on an affine field the first step is exact, with the column.

        Without the column the same step misses the root by more than 1e-3,
        which is what makes this a test of the column.
        """
        hessian = (lambda point: KNOWN_HESSIAN) if curvature == 'matrix' else None
        product = None if curvature == 'matrix' else _a_product_of(KNOWN_HESSIAN)

        # Guard the premise: the start holds the root's points, and the Hessian alone misses
        gradient = _the_field(FIELD_START_BESIDE_THE_ROOT)[1]
        assert np.array_equal(FIELD_START_BESIDE_THE_ROOT - gradient <= 0, FIELD_ROOT == 0)
        without = _WatchedRootSteps()
        without(_the_field, FIELD_START_BESIDE_THE_ROOT.copy(), hessian, product, _no_column, True)
        assert np.max(np.abs(without.asked[1][0] - FIELD_ROOT)) > 1e-3

        # With the column, the first point tried after the start is the root
        steps = _WatchedRootSteps()
        steps(_the_field, FIELD_START_BESIDE_THE_ROOT.copy(), hessian, product, _the_fields_column, True)
        assert np.max(np.abs(steps.asked[1][0] - FIELD_ROOT)) <= 1e-13

    @pytest.mark.parametrize('curvature', ['matrix', 'product'])
    @pytest.mark.parametrize(
        'matrix, linear, minimiser, start',
        [
            pytest.param(KNOWN_HESSIAN, KNOWN_LINEAR, KNOWN_MINIMISER, [1.0, 1.0, 1.0, 1.0], id='known'),
            pytest.param(KNOWN_HESSIAN, KNOWN_LINEAR, KNOWN_MINIMISER, [-1.0, 5.0, -2.0, 0.5], id='known_outside'),
            pytest.param(CYCLING_HESSIAN, CYCLING_LINEAR, CYCLING_MINIMISER, [1.0, 1.0, 1.0, 1.0], id='cycling'),
            pytest.param(CYCLING_HESSIAN, CYCLING_LINEAR, CYCLING_MINIMISER, [5.0, 0.0, 2.0, 0.0], id='cycling_face'),
        ],
    )
    def test_they_end_on_the_minimiser_of_a_convex_quadratic(self, matrix, linear, minimiser, start, curvature):
        objective, hessian = _a_quadratic(matrix, linear)
        if curvature == 'product':
            hessian, product = None, _a_product_of(matrix)
        else:
            product = None
        answer = _WatchedRootSteps()(objective, np.array(start), hessian, product, _no_column, True)
        assert np.max(np.abs(answer - minimiser)) <= 1e-12
        assert np.all(answer[minimiser == 0] == 0.0)

    def test_without_the_bound_they_end_on_the_zero_of_the_field(self):
        zero = np.linalg.solve(FIELD_JACOBIAN, -FIELD_LINEAR)
        assert np.min(zero) < 0
        answer = _WatchedRootSteps()(
            _the_field, np.ones(4), lambda point: KNOWN_HESSIAN, None, _the_fields_column, False
        )
        assert np.max(np.abs(answer - zero)) <= 1e-13


def _rounding_scale(call, point):
    """The size of the terms of the gradient that cancel at a point, measured without the root steps.

    The larger of the largest |density| and the largest entry of ipcs()'s
    Hessian times the density at the points the bound does not hold.
    """
    gradient = call.objective(point)[1]
    held = (point - gradient <= 0) if call.bounded else np.zeros(point.size, dtype=bool)
    terms = _hessian_times(call, point, point)[~held]
    return max(float(np.max(np.abs(point))), float(np.max(np.abs(terms))) if terms.size else 0.0)


def _the_root_from(call, start, capsys):
    """The root steps' answer from a start, on a captured problem, and their report; the residual at it at rounding."""
    capsys.readouterr()
    answer = _WatchedRootSteps()(
        call.objective, np.array(start), call.hessian, call.hessian_product, call.pivot_column, call.bounded
    )
    report = _the_root_steps_report(capsys.readouterr().out)

    # The natural residual at the answer, measured here, is at rounding against the terms that cancel in it
    residual = _natural_residual(answer, call.objective(answer)[1], call.bounded)
    assert residual <= 256 * EPS * _rounding_scale(call, answer), (residual, report.line)
    assert report.ended_by in ('the residual test', 'the step test'), report.line
    return answer


def _beside(point, amount, seed=7):
    """A point moved off another by up to `amount` of its largest |entry|, upwards, at every position."""
    return point + amount * np.max(np.abs(point)) * np.random.default_rng(seed).uniform(0.0, 1.0, point.size)


class TestTheRootStepsOnTheFixture:
    """On the unit-test fixture under the contrast term the steps end at a root, the same one from several starts.

    A root is measured here, not read from the steps: the natural residual
    no larger than 256 machine epsilons of the terms of the gradient that
    cancel in it (`_rounding_scale`).

    Without the bound (Poisson, lam 1e-3), from trust-constr's own answer, which
    differs with the form of the Hessian, and from points 1% and 10% of the
    density's largest value above it, with the matrix and with the products.
    Under the bound (Kuprov at the unit susceptibility, lam 0.34), whose
    contrast term has more than one root, from the uniform guess and from 1%
    and 0.1% above the root it reaches with the matrix, and from the guess and
    from 1% and 10% above that root with the matrix and with the products.
    Measured at BLAS widths of 1, 2, 3, 4, 8, 16 and 24 threads:
    every one of these ends on the steps' residual test, at 0.8 to 55
    epsilons, from starts whose residuals are 2.8e-4 to 1.4e4, the ends of a
    problem agree to 3.6e-12 of the density's largest value, against a
    tolerance of 1e-10, and under the bound the products take as many steps
    as the matrix from each start.

    Starts farther from a root are not used: from the guess at lam 1e-3, or
    from the guess scaled point by point by a half to two, the matrix's steps
    end at a root at some BLAS widths and, after a step no fraction of which
    lowers the residual, short of one at others.
    """

    @pytest.mark.parametrize('curvature', ['matrix', 'product'])
    def test_without_the_bound_from_the_optimisers_answer_and_beside_it(self, capsys, curvature):
        call = _contrast_problem('poisson', 1e-3, 'unit', curvature, optimiser='real')
        other = _contrast_problem(
            'poisson', 1e-3, 'unit', 'product' if curvature == 'matrix' else 'matrix', optimiser='real'
        )

        # Guard the premise: the optimiser's answers with the two forms of the Hessian are two different starts
        assert np.max(np.abs(call.start - other.start)) > 1e-6 * np.max(np.abs(call.start))

        # The root from each start is the root from the optimiser's answer, and so is the other form's
        root = _the_root_from(call, call.start, capsys)
        for start in (_beside(call.start, 0.01), _beside(call.start, 0.1), other.start):
            answer = _the_root_from(call, start, capsys)
            assert np.max(np.abs(answer - root)) <= 1e-10 * np.max(np.abs(root))

    def test_under_the_bound_with_the_matrix_from_the_guess_and_beside_its_root(self, capsys):
        call = _contrast_problem('kuprov', 0.34, 'unit', 'matrix')
        root = _the_root_from(call, call.start, capsys)

        # Guard the premise: the root has points on the bound and off it
        assert np.any(root == 0.0) and np.any(root > 0.0)

        # The same root, with the same points on the bound, from 1% and from 0.1% above it
        for start in (_beside(root, 0.01), _beside(root, 0.001, seed=9)):
            answer = _the_root_from(call, start, capsys)
            assert np.max(np.abs(answer - root)) <= 1e-10 * np.max(root)
            assert np.array_equal(answer == 0.0, root == 0.0)

    @pytest.mark.parametrize('start', ['the guess', '1% above the root', '10% above the root'])
    def test_under_the_bound_with_the_products_from_where_the_matrix_reaches_the_root(self, capsys, start):
        """The products, from the guess and from 1% and 10% above the root the matrix reaches from it, reach it too.

        From each of these the matrix's steps reach the root. A GMRES tolerance
        of up to a tenth of its right side, tightened only as the residual
        falls, ends the products' steps short of it from all three.
        """
        matrix_call = _contrast_problem('kuprov', 0.34, 'unit', 'matrix')
        root = _the_root_from(matrix_call, matrix_call.start, capsys)
        call = _contrast_problem('kuprov', 0.34, 'unit', 'product')
        starts = {
            'the guess': call.start,
            '1% above the root': _beside(root, 0.01),
            '10% above the root': _beside(root, 0.1),
        }

        # Guard the premise: the matrix reaches the same root from this start
        assert np.max(np.abs(_the_root_from(matrix_call, starts[start], capsys) - root)) <= 1e-10 * np.max(root)

        answer = _the_root_from(call, starts[start], capsys)
        assert np.max(np.abs(answer - root)) <= 1e-10 * np.max(root)
        assert np.array_equal(answer == 0.0, root == 0.0)

    def test_a_product_kept_from_a_step_is_the_jacobian_at_that_steps_point(self, capsys, monkeypatch):
        """The Jacobian product a GMRES solve is handed, asked after the steps have moved on, is its own step's.

        From 1% above the root, whose maximum stands clear of the rest, unlike
        the uniform guess's. Checked against central differences of the
        gradient at the first step's point, which differ from those at the
        last step's.
        """
        matrix_call = _contrast_problem('kuprov', 0.34, 'unit', 'matrix')
        root = _the_root_from(matrix_call, matrix_call.start, capsys)
        call = _contrast_problem('kuprov', 0.34, 'unit', 'product')
        kept = []
        real_krylov = ipcs_module._root_step_krylov

        def watched_krylov(jacobian_product, point, gradient, held, *tolerances):
            kept.append((jacobian_product, np.array(point)))
            return real_krylov(jacobian_product, point, gradient, held, *tolerances)

        monkeypatch.setattr(ipcs_module, '_root_step_krylov', watched_krylov)
        _the_root_from(call, _beside(root, 0.01), capsys)

        # Guard the premise: the steps moved, and the Jacobian along the direction moved with them
        (first_product, first_point), last_point = kept[0], kept[-1][1]
        direction = _directions_through(int(np.argmax(np.abs(first_point))), first_point.size)[0]
        expected = _central_difference_of_the_gradient(call.objective, first_point, direction)
        later = _central_difference_of_the_gradient(call.objective, last_point, direction)
        assert np.max(np.abs(later - expected)) > 1e-3 * np.max(np.abs(expected))

        # The product kept from the first step is the Jacobian at its point
        assert np.max(np.abs(first_product(direction) - expected)) <= 1e-7 * np.max(np.abs(expected))


def _a_field_of_the_identity(point):
    """The gradient `x`, beside a value of zero: a zero at the origin, with the identity as its Jacobian."""
    return 0.0, point.copy()


class _HessianThatBreaks:
    """A Hessian matrix that is the true one at its first call and `broken` at every call after it."""

    def __init__(self, hessian, broken):
        self.hessian = hessian
        self.broken = broken
        self.points: list[np.ndarray] = []

    def __call__(self, point):
        self.points.append(np.array(point))
        return self.hessian(point) if len(self.points) == 1 else self.broken


def _a_bowl_off_the_bound(point):
    """`((x1 - 1)^2 + (x2 - 1e-6)^2)/2`, least at (1, 1e-6), which is inside the bound."""
    offset = point - np.array([1.0, 1e-6])
    return float(0.5 * offset @ offset), offset


def _the_field_rising_to_its_root(start, start_value, rise):
    """The field, with a value that is `start_value` at `start` and `rise |start_value|` above it at FIELD_ROOT.

    The value is `start_value + rise |start_value| w(x)`, where
    `w(x) = 1 - |x - root|^2/|start - root|^2` is zero at the start and one at
    the root. The field is the gradient of no objective, so its value is free.
    """
    span = float(np.sum((start - FIELD_ROOT) ** 2))

    def objective(point):
        weight = 1.0 - float(np.sum((point - FIELD_ROOT) ** 2)) / span
        return start_value + rise * abs(start_value) * weight, _the_field(point)[1]

    return objective


def _a_start_that_runs_off(guess):
    """A peaked density: (0.2, 9.0] ninths of the guess's largest entry, the middle point 1.5 times their largest."""
    start = np.random.default_rng(3).uniform(0.2, 9.0, size=guess.size) * np.max(guess) / 9.0
    start[guess.size // 2] = 1.5 * np.max(start)
    return start


class TestTheRootStepsWhereTheyCannotGoOn:
    """Each way the root steps can end, short of a root and at one, and what they return then.

    Short of a root, on a reduced system that does not solve, a step that no
    fraction lets lower the residual, or the iteration limit, they return the
    optimiser's answer they started from, however far the steps went, and
    the line says so. At a root, by the residual test or by the step test,
    they return the last point taken, unless its natural residual, in its
    largest entry, is larger than the optimiser's answer's, or its objective
    is above the optimiser's answer's by more than `_ROOT_OBJECTIVE_RISE` of
    that, when they return the optimiser's answer and the line says why. So
    what they return never has the larger residual. The objective is asked
    last at their answer, whose terms ipcs() then returns.
    """

    @staticmethod
    def _ends(capsys, objective, start, hessian, product, column=_no_column, bounded=False):
        """Run the root steps, check the residual never rises and the answer is asked last; the watcher and report."""
        start = np.array(start, dtype=float)
        capsys.readouterr()
        steps = _WatchedRootSteps()
        answer = steps(objective, start.copy(), hessian, product, column, bounded)
        report = _the_root_steps_report(capsys.readouterr().out)
        assert _natural_residual(answer, objective(answer)[1], bounded) <= _natural_residual(
            start, objective(start)[1], bounded
        )
        assert np.array_equal(steps.asked[-1][0], answer)
        return steps, report

    @pytest.mark.parametrize('bounded', [True, False])
    def test_an_empty_start_comes_back_and_nothing_is_asked(self, capsys, bounded):
        def refuse(*arguments):
            raise AssertionError('an empty problem was evaluated')

        capsys.readouterr()
        answer = ipcs_module._finish_contrast_solve(refuse, np.zeros(0), refuse, refuse, refuse, bounded)
        assert answer.shape == (0,)
        assert capsys.readouterr().out == ''

    @pytest.mark.parametrize('bounded', [True, False])
    def test_a_zero_start_comes_back_and_the_objective_is_not_asked(self, capsys, bounded):
        """The contrast term is undefined at a zero density, where ipcs()'s objective raises."""

        def refuse(*arguments):
            raise AssertionError('a zero density was evaluated')

        capsys.readouterr()
        answer = ipcs_module._finish_contrast_solve(refuse, np.zeros(4), refuse, refuse, refuse, bounded)
        assert np.array_equal(answer, np.zeros(4))
        assert capsys.readouterr().out.strip() == NO_ROOT_STEPS_LINE

    @pytest.mark.parametrize('what', ['value', 'gradient'])
    def test_a_start_where_a_value_is_not_finite_comes_back_with_no_steps(self, capsys, what):
        def objective(point):
            if what == 'value':
                return np.inf, point.copy()
            return 1.0, np.where(point > 0, np.nan, point)

        steps = _WatchedRootSteps()
        start = np.array([1.0, 2.0, 3.0])
        capsys.readouterr()
        answer = steps(objective, start.copy(), lambda point: np.eye(3), None, _no_column, True)
        assert np.array_equal(answer, start)
        assert len(steps.asked) == 1
        assert capsys.readouterr().out.strip() == NO_ROOT_STEPS_LINE

    def test_a_start_below_the_bound_is_moved_onto_it_before_any_step(self, capsys):
        """The start is asked as it is, for the residual the answer may not exceed, and then moved onto the bound."""
        objective, hessian = _a_quadratic(KNOWN_HESSIAN, KNOWN_LINEAR)
        start = [-1.0, 5.0, -2.0, 0.5]
        steps, report = self._ends(capsys, objective, start, hessian, None, bounded=True)
        assert np.array_equal(steps.asked[0][0], np.array(start))
        assert np.array_equal(steps.asked[1][0], np.array([0.0, 5.0, 0.0, 0.5]))
        assert all(np.all(point >= 0) for point, _ in steps.asked[1:])
        assert np.max(np.abs(steps.answer - KNOWN_MINIMISER)) <= 1e-12

    def test_a_start_whose_density_on_the_bound_is_zero_is_stepped_from_as_it_is(self, capsys):
        """No point is above the bound, so the start moved onto it is zero; the steps go on from the start itself."""
        objective, hessian = _a_quadratic(KNOWN_HESSIAN, KNOWN_LINEAR)
        start = [-1.0, -2.0, -3.0, -0.5]
        steps, report = self._ends(capsys, objective, start, hessian, None, bounded=True)
        assert np.array_equal(steps.asked[0][0], np.array(start))
        assert all(np.any(point) for point, _ in steps.asked)
        assert all(np.all(point >= 0) for point, _ in steps.asked[1:])
        assert np.max(np.abs(steps.answer - KNOWN_MINIMISER)) <= 1e-12

    def test_a_trial_of_zero_density_is_never_asked(self, capsys):
        """`sum(x)` under the bound: every point is held and the full step is to zero, which is not tried.

        Each step then halves the density, so they end at the iteration limit,
        nearer zero than they began and never on it, and hand back the start.
        """

        def objective(point):
            return float(np.sum(point)), np.ones(point.size)

        steps, report = self._ends(capsys, objective, [0.5, 0.25], lambda point: np.eye(2), None, bounded=True)
        assert all(np.any(point) for point, _ in steps.asked)
        assert report.ended_by == 'the iteration limit' + SHORT_OF_A_ROOT
        assert report.steps == ipcs_module._ROOT_STEP_LIMIT
        assert min(float(np.max(point)) for point, _ in steps.asked) < 1e-20
        assert np.array_equal(steps.answer, np.array([0.5, 0.25]))

    @pytest.mark.parametrize('curved', ['logarithmic', 'root'])
    def test_a_trial_whose_value_is_not_finite_is_not_taken(self, capsys, curved):
        """The full first step of `x - log(x)` from (3, 1.5) lands on (0, 0.75), and of `x - 2 sqrt(x)` from 5 below 0.

        The first is under the bound, where a trial with a point on it is
        asked, and is infinite; the second has no bound, and is NaN.
        """
        if curved == 'logarithmic':
            objective, hessian, start, bounded = (
                _a_logarithmic_well,
                lambda point: np.diag(1.0 / point**2),
                [3.0, 1.5],
                True,
            )
        else:
            objective, hessian, start, bounded = _a_root_well, lambda point: np.diag(0.5 * point**-1.5), [5.0], False
        steps, report = self._ends(capsys, objective, start, hessian, None, bounded=bounded)

        # A trial was asked where the value is not finite, none such was taken, and they went on to the root at one
        assert any(not np.isfinite(value) for _, value in steps.asked)
        assert np.isfinite(steps.asked[-1][1])
        assert np.max(np.abs(steps.answer - 1.0)) <= 1e-12

    @pytest.mark.parametrize(
        'broken',
        [pytest.param(np.zeros((2, 2)), id='singular'), pytest.param(np.full((2, 2), np.nan), id='not_finite')],
    )
    def test_a_matrix_that_does_not_factorise_after_a_step_hands_the_start_back(self, capsys, broken):
        """The double well's own Hessian at the first step, and one that does not factorise at the second."""
        hessian = _HessianThatBreaks(_the_double_wells_hessian, broken)
        steps, report = self._ends(capsys, _a_double_well, [0.1, 0.2], hessian, None)
        assert report.ended_by == 'a reduced system that does not solve' + SHORT_OF_A_ROOT
        assert report.steps == 1

        # Guard the premise: the step was taken, so the point the second Hessian was asked at is not the start
        assert len(hessian.points) == 2
        assert not np.array_equal(hessian.points[1], np.array([0.1, 0.2]))
        assert np.array_equal(steps.answer, np.array([0.1, 0.2]))

    def test_a_matrix_that_does_not_factorise_at_the_start_hands_the_start_back(self, capsys):
        steps, report = self._ends(capsys, _a_double_well, [0.1, 0.2], lambda point: np.zeros((2, 2)), None)
        assert report.ended_by == 'a reduced system that does not solve' + SHORT_OF_A_ROOT
        assert report.steps == 0
        assert np.array_equal(steps.answer, np.array([0.1, 0.2]))

    def test_a_product_that_is_not_finite_hands_the_start_back_at_the_first_such_product(self, capsys):
        """The residual test asks one product, and GMRES stops at its first; it is not run to its limit."""
        objective, _ = _a_quadratic(KNOWN_HESSIAN, KNOWN_LINEAR)
        steps, report = self._ends(capsys, objective, np.ones(4), None, lambda point, vector: np.full(4, np.nan))
        assert report.ended_by == 'a reduced system that does not solve' + SHORT_OF_A_ROOT
        assert report.steps == 0
        assert report.cost.startswith('2 Hessian products, ')
        assert np.array_equal(steps.answer, np.ones(4))

    def test_a_solve_stopped_at_the_product_limit_is_counted_and_its_step_judged(self, capsys, monkeypatch):
        """Two products a solve, of four unknowns: every GMRES solve stops at the limit, and its step is still taken.

        The steps go on to the residual test at the quadratic's stationary
        point, which they were measured to reach after 25 steps.
        """
        monkeypatch.setattr(ipcs_module, '_KRYLOV_PRODUCT_LIMIT', 2)
        monkeypatch.setattr(ipcs_module, '_KRYLOV_RESTART', 2)
        objective, _ = _a_quadratic(KNOWN_HESSIAN, KNOWN_LINEAR)
        steps, report = self._ends(capsys, objective, np.ones(4), None, _a_product_of(KNOWN_HESSIAN))
        assert report.ended_by == 'the residual test'
        assert report.steps > 1
        assert report.cost.endswith(f'{report.steps} solves stopped at the product limit')
        stationary = np.linalg.solve(KNOWN_HESSIAN, -KNOWN_LINEAR)
        assert np.max(np.abs(steps.answer - stationary)) <= 1e-12 * np.max(np.abs(stationary))

    @pytest.mark.parametrize('bounded', [True, False])
    def test_a_step_that_no_fraction_lets_lower_the_residual_is_not_taken(self, capsys, bounded):
        """The misreported bowl's Newton step doubles its residual, and so does every fraction of it."""
        start = np.array([1.0, 2.0])
        steps, report = self._ends(capsys, _a_misreported_bowl, start, lambda point: np.eye(2), None, bounded=bounded)
        assert report.ended_by == 'a step that does not lower the natural residual' + SHORT_OF_A_ROOT
        assert report.steps == 0
        assert np.array_equal(steps.answer, start)

        # The start, twenty fractions of the step, and the answer were asked
        assert len(steps.asked) == 22
        assert all(not np.array_equal(point, start) for point, _ in steps.asked[1:-1])

    def test_the_iteration_limit_hands_back_the_start_however_far_the_steps_went(self, capsys):
        """A Hessian reported a thousand times too large shortens every step a thousandfold."""
        objective, _ = _a_quadratic(KNOWN_HESSIAN, KNOWN_LINEAR)
        start = np.ones(4)
        steps, report = self._ends(capsys, objective, start, lambda point: 1e3 * KNOWN_HESSIAN, None)
        assert report.ended_by == 'the iteration limit' + SHORT_OF_A_ROOT
        assert report.steps == ipcs_module._ROOT_STEP_LIMIT

        # Guard the premise: the last point the steps took has a smaller residual than the start
        last_taken = steps.asked[-2][0]
        start_residual = _natural_residual(start, objective(start)[1], False)
        assert _natural_residual(last_taken, objective(last_taken)[1], False) < start_residual
        assert np.array_equal(steps.answer, start)

    def test_a_point_smaller_in_the_2_norm_but_larger_in_its_largest_entry_is_not_handed_back(self, capsys):
        """From (1, 1) on the gradient `x`, the reported Hessian diag(-5, 1) steps to (1.2, 0), lower in the 2-norm.

        No fraction of the next step lowers it again, so the steps end short
        of a root, and the start comes back.
        """
        start = np.array([1.0, 1.0])

        def hessian(point):
            return np.diag([-5.0, 1.0])

        steps, report = self._ends(capsys, _a_field_of_the_identity, start, hessian, None)

        # Guard the premise: the point taken was (1.2, 0)
        assert any(np.allclose(point, [1.2, 0.0], rtol=0, atol=1e-15) for point, _ in steps.asked)

        # The start comes back, and the line says why
        assert np.array_equal(steps.answer, start)
        assert report.ended_by == 'a step that does not lower the natural residual' + SHORT_OF_A_ROOT
        assert report.residual == pytest.approx(1.0, rel=1e-3)

    def test_an_end_at_a_root_above_the_optimisers_natural_residual_hands_back_its_answer(self, capsys):
        """A start below the bound whose move onto it raises the residual's largest entry, and a Hessian 1e20 too large.

        The gradient is (1, 0.5 + 2.5 x_1). At the start (-0.2, 1) the
        residual min(x, g) is (-0.2, 0); on the bound, at (0, 1), it is
        (0, 0.5), where the first point is held and the residual test, scaled
        by the reported Hessian times the point at the second, passes at once.
        """
        start = np.array([-0.2, 1.0])

        def objective(point):
            return 0.0, np.array([1.0, 0.5 + 2.5 * point[0]])

        steps, report = self._ends(capsys, objective, start, lambda point: 1e20 * np.eye(2), None, bounded=True)

        # Guard the premise: the point on the bound was asked, and its residual is the larger
        assert any(np.array_equal(point, [0.0, 1.0]) for point, _ in steps.asked)
        assert _natural_residual(np.array([0.0, 1.0]), objective(np.array([0.0, 1.0]))[1], True) == 0.5

        # The start comes back, and the line says why
        assert report.ended_by == "the residual test, above the optimiser's natural residual, so its answer is returned"
        assert report.steps == 0
        assert np.array_equal(steps.answer, start)
        assert report.residual == pytest.approx(0.2, rel=1e-3)

    @pytest.mark.parametrize('curvature', ['matrix', 'product'])
    @pytest.mark.parametrize('bounded', [True, False])
    def test_an_end_by_the_step_test_hands_back_the_last_point_taken(self, capsys, bounded, curvature):
        """`_a_bowl_off_the_bound` from (3, 2e-6), its Hessian's second entry reported 1e12 times too large.

        The first step lands on x1 = 1 and moves x2 by 1e-18. There the
        residual, 1e-6 at x2, is above the residual test's rounding, which the
        reported Hessian times the point, 2e6 at x2, scales; the next Newton
        step, 1e-18, is at the rounding of the point's largest entry, 1, so the
        step test ends the steps. That is an end at a root by their own tests,
        at a lower residual and objective than the start's, so the point taken
        comes back, not the start. Measured with the bound and without it,
        with the matrix and with the products.
        """
        matrix = np.diag([1.0, 1e12])
        hessian = (lambda point: matrix) if curvature == 'matrix' else None
        product = None if curvature == 'matrix' else _a_product_of(matrix)
        start = np.array([3.0, 2e-6])
        steps, report = self._ends(capsys, _a_bowl_off_the_bound, start, hessian, product, bounded=bounded)
        assert report.ended_by == 'the step test'
        assert report.steps == 1

        # The point the one step took comes back, on x1's minimiser to rounding and with x2 moved
        taken = steps.asked[-2][0]
        assert np.array_equal(steps.answer, taken)
        assert abs(taken[0] - 1.0) <= 1e-14 and taken[1] != start[1]
        assert report.residual == pytest.approx(1e-6, rel=1e-3)

    @pytest.mark.parametrize('start_value', [5.0, -5.0], ids=['positive', 'negative'])
    @pytest.mark.parametrize(
        'fraction, kept', [pytest.param(0.9, True, id='just_under'), pytest.param(1.1, False, id='just_over')]
    )
    def test_a_root_above_the_optimisers_objective_comes_back_up_to_the_threshold(
        self, capsys, start_value, fraction, kept
    ):
        """The field from beside its root, its value rising to the root by 0.9 and by 1.1 of the threshold.

        The threshold is `_ROOT_OBJECTIVE_RISE` of |the value at the
        optimiser's answer|, for a value of either sign. One step lands on the
        root either way (`_the_field_rising_to_its_root`); just under the
        threshold the root comes back, just over it the start, and the line
        says why.
        """
        start = FIELD_START_BESIDE_THE_ROOT.copy()
        rise = fraction * ipcs_module._ROOT_OBJECTIVE_RISE
        objective = _the_field_rising_to_its_root(start, start_value, rise)
        hessian = lambda point: KNOWN_HESSIAN
        steps, report = self._ends(capsys, objective, start, hessian, None, _the_fields_column, bounded=True)

        # Guard the premise: the step landed on the root, where the value has risen by the fraction asked
        root, root_value = steps.asked[-2]
        assert np.max(np.abs(root - FIELD_ROOT)) <= 1e-13
        assert root_value - start_value == pytest.approx(rise * abs(start_value), rel=1e-9)

        # Just under the threshold the root comes back, and just over it the start
        if kept:
            assert report.ended_by == 'the residual test'
            assert np.array_equal(steps.answer, root)
        else:
            assert report.ended_by == 'the residual test' + ABOVE_THE_OPTIMISERS_OBJECTIVE
            assert np.array_equal(steps.answer, start)
        assert report.steps == 1

    def test_a_root_of_the_contrast_term_alone_that_runs_the_density_off_hands_back_the_optimisers_answer(self, capsys):
        """At the physical susceptibility and lam 0 the contrast term is the whole curvature, and its roots run off.

        With the matrix, from `_a_start_that_runs_off`, four steps take the
        density's largest entry to 3.5e43 and end on the residual test, at an
        objective of 1.7e26 against the start's 167, at BLAS widths of 1, 4
        and 8 threads; on another node the same four steps ended at 5.0e17.
        The start comes back, and the line says why.
        """
        call = _contrast_problem('kuprov', 0.0, 'physical', 'matrix')
        start = _a_start_that_runs_off(call.start)
        steps, report = self._ends(
            capsys, call.objective, start, call.hessian, None, call.pivot_column, bounded=call.bounded
        )

        # Guard the premise: the last point taken ran far off the start, in its density and in its objective
        root, root_value = steps.asked[-2]
        assert np.max(root) > 1e10 * np.max(start)
        assert root_value > 1e6 * steps.asked[0][1]

        # The start comes back, and the line says why
        assert report.ended_by == 'the residual test' + ABOVE_THE_OPTIMISERS_OBJECTIVE
        assert report.steps > 0
        assert np.array_equal(steps.answer, start)


class TestTheLineTheRootStepsPrint:
    """One line, starting "Newton steps to the root from the optimiser's answer:", with the residual at both ends."""

    @pytest.mark.parametrize('bounded', [True, False])
    def test_it_reports_the_natural_residual_of_the_start_and_of_the_answer(self, capsys, bounded):
        start = np.array([1.0, 1.0, 1.0, 1.0])
        capsys.readouterr()
        answer = ipcs_module._finish_contrast_solve(
            _the_field, start.copy(), lambda point: KNOWN_HESSIAN, None, _the_fields_column, bounded
        )
        printed = capsys.readouterr().out.splitlines()
        assert len(printed) == 1 and printed[0].endswith('.')
        report = _the_root_steps_report(printed[0])
        assert report.start_residual == pytest.approx(_natural_residual(start, _the_field(start)[1], bounded), rel=2e-3)
        assert report.residual == pytest.approx(
            _natural_residual(answer, _the_field(answer)[1], bounded), rel=2e-3, abs=1e-300
        )
        assert report.cost == f'{report.steps} factorisations'


class TestARealContrastSolve:
    """The Poisson fixture under the contrast term, solved for real: trust-constr, then the root steps from its answer.

    The steps end at a root, measured as in `TestTheRootStepsOnTheFixture`,
    their answer is the cube, and the terms ipcs() returns are its terms, the
    contrast term among them.
    """

    @pytest.mark.parametrize('curvature', ['matrix', 'product'])
    def test_the_answer_is_a_root_and_the_terms_are_its(self, monkeypatch, curvature):
        _choose_curvature(monkeypatch, curvature)
        monkeypatch.setattr(np.random, 'rand', lambda n: np.random.default_rng(20261029).random(n))
        spy = _SpyingMinimize()
        steps = _WatchedRootSteps()
        monkeypatch.setattr(ipcs_module, 'minimize', spy)
        monkeypatch.setattr(ipcs_module, '_finish_contrast_solve', steps)
        parameters = _ipcs_parameters()
        parameters['equation'] = 'poisson'
        parameters['chi'] = UNIT_CHI
        parameters['sharpen'] = 1.0
        source_cube, _, pred_pcs, err_ls, reg_a, reg_b = ipcs_module.ipcs(parameters, IPCS_NPOINTS, 1e-3)

        # The steps started from the optimiser's answer and moved it
        assert np.array_equal(steps.asked[0][0], spy.result.x)
        assert not np.array_equal(steps.answer, spy.result.x)

        # Their answer is a root
        objective = steps.objective
        assert callable(objective)
        call = types.SimpleNamespace(
            objective=objective, bounded=False, hessian=spy.kwargs['hess'], hessian_product=spy.kwargs['hessp']
        )
        residual = _natural_residual(steps.answer, objective(steps.answer)[1], False)
        assert residual <= 256 * EPS * _rounding_scale(call, steps.answer)

        # It is the cube, and the terms returned are its terms
        _the_terms_are_the_answers(steps, parameters, source_cube, pred_pcs, err_ls, reg_a, reg_b)
        assert reg_a > 0.0 and reg_b > 0.0


# ---------------------------------------------------------------------------
# parameters['gpu']: ipcs.m sets parameters.gpu=logical(gpuDeviceCount), so no device means the
# CPU with no message, then takes gpuDevice(). Here the device is the process's backend, which
# ipcs() starts itself when the option is set
# ---------------------------------------------------------------------------

# The line ipcs() reports when the option is set and no device can be used
FALL_BACK_LINE = "parameters['gpu'] is set but the GPU backend is not active - running on CPU..."

# The line it reports when it has started the GPU backend, for the stand-in device below
STARTED_LINE = 'GPU initialized: stand-in device, 8.0 GB'


class _StandInCupy:
    """Stands in for the cupy module as ipcs()'s GPU start-up reads it, recording what the start-up asks of it."""

    def __init__(self, device_count=1, answers=True, current_device=0):
        self.calls: list[tuple] = []
        record = self.calls.append

        class Device:
            def __init__(self, device=None):
                record(('Device', device))
                self.id = current_device if device is None else device

            @property
            def mem_info(self):
                record(('mem_info', self.id))
                if not answers:
                    raise RuntimeError('the stand-in device does not answer')
                return (6 << 30, 8 << 30)

            def use(self):
                record(('use', self.id))

        def count_devices():
            record(('getDeviceCount',))
            return device_count

        self.cuda = types.SimpleNamespace(
            Device=Device,
            runtime=types.SimpleNamespace(
                getDeviceCount=count_devices, getDeviceProperties=lambda device: {'name': b'stand-in device'}
            ),
        )


class _DeviceArrayModule:
    """The array module of the stand-in GPU backend: its zeros are device arrays, and its array class is theirs."""

    ndarray = DeviceArray

    @staticmethod
    def zeros(shape, dtype=float):
        return DeviceArray(np.zeros(shape, dtype=dtype))


class _GpuStandIn(DeviceBackend):
    """The stand-in device backend under the GPU backend's name, allocating its buffers on the stand-in device."""

    name = 'gpu'
    xp = _DeviceArrayModule


def _a_node_with_no_device(monkeypatch):
    """A process on the NumPy backend whose CuPy does not import."""
    monkeypatch.setattr('spintropy.kernel.backend._active_backend', NumpyBackend())
    monkeypatch.setitem(sys.modules, 'cupy', None)


def _a_node_with_a_device(monkeypatch, selecting=None, **cupy_options):
    """A process on the NumPy backend beside a stand-in cupy; selecting the GPU backend installs the stand-in one.

    Returns the stand-in cupy module and the list of backends ipcs() selected.
    """
    stand_in_cupy = _StandInCupy(**cupy_options)
    selected: list[str] = []

    def select(name):
        selected.append(name)
        if selecting is not None:
            raise selecting
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', _GpuStandIn())

    # CuPy's arrays take a power; the shared stand-in array has none of its own
    monkeypatch.setattr(DeviceArray, '__pow__', lambda self, exponent: np.power(self, exponent), raising=False)
    monkeypatch.setattr('spintropy.kernel.backend._active_backend', NumpyBackend())
    monkeypatch.setitem(sys.modules, 'cupy', stand_in_cupy)
    monkeypatch.setattr(ipcs_module, 'set_backend', select, raising=False)
    return stand_in_cupy, selected


def _run_to_the_optimiser(monkeypatch, gpu, sharpen=1.0, lam=1e-3, curvature='product', steps='stubbed'):
    """Run ipcs() with the optimiser stubbed; return its six outputs and what it handed the optimiser.

    The steps after the optimiser are stubbed with it, or run for real from
    the guess it hands back when `steps` is 'real'.
    """
    _choose_curvature(monkeypatch, curvature)
    if steps == 'real':
        recorder = _RecordingMinimize()
        monkeypatch.setattr(ipcs_module, 'minimize', recorder)
    else:
        recorder = _stub_the_optimiser(monkeypatch)
    parameters = _ipcs_parameters()
    parameters['gpu'] = gpu
    parameters['sharpen'] = sharpen
    parameters['chi'] = UNIT_CHI
    return ipcs_module.ipcs(parameters, IPCS_NPOINTS, lam), recorder


class _NumpysTransformOfAHostCube:
    """Stands in for one of scipy.fft's transforms with numpy's, and refuses anything but a numpy array.

    A device array that reached scipy.fft would be transformed here as numpy
    transforms it, and pass unseen; refusing it makes such a call fail the test.
    """

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, array, workers=None):
        if not isinstance(array, np.ndarray):
            raise TypeError(f'a {type(array).__name__} reached scipy.fft')
        return self.transform(array)


def _solve(monkeypatch, gpu):
    """A real solve of the bounded Kuprov fixture under the contrast term; its six outputs."""
    monkeypatch.setattr(ipcs_module, 'minimize', scipy_minimize)
    parameters = _ipcs_parameters()
    parameters['gpu'] = gpu
    parameters['chi'] = UNIT_CHI
    parameters['sharpen'] = 1.0
    return ipcs_module.ipcs(parameters, IPCS_NPOINTS, 0.0)


class TestTheGpuOptionWithNoDevice:
    """With no device ipcs.m downgrades to the CPU and says nothing; ipcs downgrades and reports one line.

    Every test here asks through `ipcs()` alone, so none depends on how the
    module arranges its start-up.
    """

    def test_the_fall_back_is_reported_once_in_the_line_it_always_had(self, monkeypatch, capsys):
        _a_node_with_no_device(monkeypatch)
        capsys.readouterr()
        _run_to_the_optimiser(monkeypatch, gpu=True)
        printed = capsys.readouterr().out
        assert printed.count(FALL_BACK_LINE) == 1
        assert 'GPU initialized' not in printed

    def test_a_run_that_does_not_ask_reports_nothing_about_the_gpu(self, monkeypatch, capsys):
        _a_node_with_no_device(monkeypatch)
        capsys.readouterr()
        _run_to_the_optimiser(monkeypatch, gpu=False)
        assert 'GPU' not in capsys.readouterr().out

    def test_the_backend_is_the_one_it_was(self, monkeypatch):
        _a_node_with_no_device(monkeypatch)
        before = get_backend()
        _run_to_the_optimiser(monkeypatch, gpu=True)
        assert get_backend() is before
        assert not backend_is_gpu()

    def test_the_pool_is_handed_the_same_loop_under_the_same_backend(self, monkeypatch):
        """The confinement loop reaches parfor() with the CPU backend active, whether or not the option is set.

        Its items are arrays of atom indices, recorded as lists so that the two
        calls compare element by element.
        """
        _a_node_with_no_device(monkeypatch)
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        handed: list[tuple] = []

        def recording_parfor(body, items, broadcast, **options):
            items = list(items)
            batches = [np.asarray(batch).tolist() for batch in items]
            handed.append((get_backend().name, body, batches, len(broadcast), sorted(options)))
            return parfor(body, items, broadcast, **options)

        monkeypatch.setattr(ipcs_module, 'parfor', recording_parfor)
        _run_to_the_optimiser(monkeypatch, gpu=True)
        _run_to_the_optimiser(monkeypatch, gpu=False)
        assert len(handed) == 2
        assert handed[0] == handed[1]
        assert handed[0][0] == 'cpu'
        assert handed[0][1] is getattr(ipcs_module, '_ipcs_shells', None)

    def test_every_number_of_a_real_solve_is_that_of_a_run_that_did_not_ask(self, monkeypatch):
        """The option, refused, selects nothing downstream: the six outputs are identical, bit for bit."""
        _a_node_with_no_device(monkeypatch)
        asked = _solve(monkeypatch, gpu=True)
        unasked = _solve(monkeypatch, gpu=False)
        assert len(asked) == len(unasked) == 6
        for with_option, without_option in zip(asked, unasked):
            assert type(with_option) is type(without_option)
            assert np.array_equal(with_option, without_option)
        assert np.any(asked[0] != 0.0)


class TestTheGpuStartUp:
    """`parameters.gpu=logical(gpuDeviceCount)` and `gpuDevice()`: the start-up, on a stand-in cupy module."""

    def test_a_device_that_answers_starts_the_gpu_backend(self, monkeypatch, capsys):
        """One count, the current device asked for its memory and never changed, the backend selected once."""
        stand_in_cupy, selected = _a_node_with_a_device(monkeypatch)
        capsys.readouterr()
        assert ipcs_module._start_gpu() is True
        assert selected == ['gpu']
        assert backend_is_gpu()
        assert stand_in_cupy.calls == [('getDeviceCount',), ('Device', None), ('mem_info', 0)]
        printed = capsys.readouterr().out
        assert printed.count(STARTED_LINE) == 1
        assert FALL_BACK_LINE not in printed

    @pytest.mark.parametrize(
        'why, cupy_options, selecting, selections',
        [
            ('CUDA counts no device', {'device_count': 0}, None, []),
            ('the device does not answer', {'answers': False}, None, []),
            ('the GPU backend cannot be built', {}, ImportError('CuPy is required for GPU support.'), ['gpu']),
            ('the GPU backend raises on selection', {}, RuntimeError('no context'), ['gpu']),
        ],
    )
    def test_each_failure_falls_back_with_the_one_line(
        self, monkeypatch, capsys, why, cupy_options, selecting, selections
    ):
        _, selected = _a_node_with_a_device(monkeypatch, selecting=selecting, **cupy_options)
        before = get_backend()
        capsys.readouterr()
        assert ipcs_module._start_gpu() is False
        assert selected == selections
        assert get_backend() is before
        printed = capsys.readouterr().out
        assert printed.count(FALL_BACK_LINE) == 1
        assert 'GPU initialized' not in printed

    def test_a_cupy_that_does_not_import_falls_back_with_the_one_line(self, monkeypatch, capsys):
        _a_node_with_no_device(monkeypatch)
        capsys.readouterr()
        assert ipcs_module._start_gpu() is False
        assert capsys.readouterr().out.count(FALL_BACK_LINE) == 1

    def test_an_error_that_is_not_a_missing_device_is_not_swallowed(self, monkeypatch):
        """Only ImportError and RuntimeError mean no usable device, as in create()."""
        _a_node_with_a_device(monkeypatch, selecting=ValueError('unknown backend'))
        with pytest.raises(ValueError, match='unknown backend'):
            ipcs_module._start_gpu()

    def test_a_gpu_backend_that_is_already_active_is_used_as_it_is(self, monkeypatch, capsys):
        """No count, no device, no selection: the session's backend already says a GPU is available."""
        stand_in_cupy, selected = _a_node_with_a_device(monkeypatch)
        running = _GpuStandIn()
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', running)
        capsys.readouterr()
        assert ipcs_module._start_gpu() is True
        assert selected == []
        assert stand_in_cupy.calls == []
        assert get_backend() is running
        assert 'GPU' not in capsys.readouterr().out

    def test_a_pool_worker_starts_it_on_its_own_current_device(self, monkeypatch):
        """ipcs.m runs the same lines on a parfor worker; the worker's current device is asked and left current."""
        stand_in_cupy, selected = _a_node_with_a_device(monkeypatch, current_device=1)
        monkeypatch.setenv('SPINTROPY_WORKER', '1')
        assert ipcs_module._start_gpu() is True
        assert selected == ['gpu']
        assert stand_in_cupy.calls == [('getDeviceCount',), ('Device', None), ('mem_info', 1)]

    def test_a_run_that_does_not_ask_never_looks_for_a_device(self, monkeypatch):
        stand_in_cupy, selected = _a_node_with_a_device(monkeypatch)
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        _run_to_the_optimiser(monkeypatch, gpu=False)
        assert stand_in_cupy.calls == []
        assert selected == []
        assert not backend_is_gpu()

    def test_the_backend_stays_active_and_a_second_call_starts_nothing(self, monkeypatch):
        """ipcs() does not put the CPU backend back, and a later call finds the GPU one running."""
        stand_in_cupy, selected = _a_node_with_a_device(monkeypatch)
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        _run_to_the_optimiser(monkeypatch, gpu=True)
        assert backend_is_gpu()
        _run_to_the_optimiser(monkeypatch, gpu=True)
        assert selected == ['gpu']
        assert stand_in_cupy.calls.count(('getDeviceCount',)) == 1


class TestTheDevicePathAfterTheStartUp:
    """With the backend started, ipcs() computes on device arrays and hands the optimiser host values.

    The stand-in arrays refuse a host array beside them, as CuPy's do, and
    compute in NumPy, numpy's fft included. A host cube is transformed by
    scipy.fft, which agrees with numpy's to round-off and not bit for bit
    (``TestTheTransformsAreNumpysToRoundOff``). So here every host cube, in
    either run, takes numpy's transform behind scipy.fft's name, while a device
    array still goes the way ``_fftn`` and ``_ifftn`` send it, and the device
    path must then give the host path's numbers exactly.
    """

    REGIMES = [('all three terms', 1.0, 1e-3), ('least squares alone', 0.0, 0.0)]

    @staticmethod
    def _both(monkeypatch, sharpen, lam, curvature, in_a_worker, steps='stubbed'):
        """The same problem run with the option off, then with it on beside a device: outputs and recorders."""
        _a_node_with_a_device(monkeypatch)
        if in_a_worker:
            monkeypatch.setenv('SPINTROPY_WORKER', '1')
        else:
            monkeypatch.setenv('SPINTROPY_SERIAL', '1')

        # Host cubes transformed by numpy, as the stand-in device's are
        monkeypatch.setattr(scipy.fft, 'fftn', _NumpysTransformOfAHostCube(np.fft.fftn))
        monkeypatch.setattr(scipy.fft, 'ifftn', _NumpysTransformOfAHostCube(np.fft.ifftn))

        host = _run_to_the_optimiser(monkeypatch, gpu=False, sharpen=sharpen, lam=lam, curvature=curvature, steps=steps)
        assert not backend_is_gpu()
        device = _run_to_the_optimiser(
            monkeypatch, gpu=True, sharpen=sharpen, lam=lam, curvature=curvature, steps=steps
        )
        assert backend_is_gpu()
        return host, device

    @pytest.mark.parametrize('in_a_worker', [False, True])
    @pytest.mark.parametrize('label, sharpen, lam', REGIMES)
    def test_the_objective_and_its_gradient_are_the_host_ones(self, monkeypatch, label, sharpen, lam, in_a_worker):
        (_, host), (_, device) = self._both(monkeypatch, sharpen, lam, 'product', in_a_worker)
        state, _ = _peaked_state(host.n_active)
        host_error, host_gradient = host.fun(state)
        device_error, device_gradient = device.fun(state)
        assert isinstance(device_error, float) and isinstance(device_gradient, np.ndarray)
        assert device_error == host_error
        assert np.array_equal(device_gradient, host_gradient)
        assert np.any(host_gradient != 0.0)

    @pytest.mark.parametrize('label, sharpen, lam', REGIMES)
    def test_the_hessian_product_is_the_host_one(self, monkeypatch, label, sharpen, lam):
        (_, host), (_, device) = self._both(monkeypatch, sharpen, lam, 'product', False)
        state, direction = _peaked_state(host.n_active)
        host_product = host.hessp(state, direction)
        device_product = device.hessp(state, direction)
        assert isinstance(device_product, np.ndarray)
        assert np.array_equal(device_product, host_product)
        assert np.any(host_product != 0.0)

    @pytest.mark.parametrize('curvature', ['product', 'matrix'])
    def test_the_six_outputs_are_the_host_ones(self, monkeypatch, curvature):
        """The back-calculation of the predicted shifts runs on the device and is gathered."""
        (host_outputs, host), (device_outputs, device) = self._both(monkeypatch, 1.0, 1e-3, curvature, False)
        assert (device.hess is None) == (curvature == 'product')
        for device_output, host_output in zip(device_outputs, host_outputs):
            assert type(device_output) is type(host_output)
            assert np.array_equal(device_output, host_output)
        assert np.any(host_outputs[2] != 0.0)

    def test_the_steps_after_the_optimiser_give_the_host_numbers(self, monkeypatch):
        """The steps ask the objective, which computes on the device, and solve with the matrix, which is on the host.

        Run for real from the uniform guess on the convex problem, they must
        end at the same density, bit for bit, as on the host path.
        """
        (host_outputs, host), (device_outputs, device) = self._both(monkeypatch, 0.0, 1e-3, 'matrix', False, 'real')
        assert callable(device.hess)
        for device_output, host_output in zip(device_outputs, host_outputs):
            assert type(device_output) is type(host_output)
            assert np.array_equal(device_output, host_output)

        # Guard the comparison: the steps moved the guess, put points on the bound, and left the objective's terms
        embedded = _the_active_points(host_outputs[0], _ipcs_parameters())
        assert np.any(embedded == 0) and np.any(embedded > 0)
        assert host_outputs[3] > 0.0 and host_outputs[5] > 0.0

    @pytest.mark.parametrize('curvature', ['matrix', 'product'])
    def test_the_root_steps_after_the_optimiser_give_the_host_numbers(self, monkeypatch, capsys, curvature):
        """Under the contrast term the root steps ask the objective, which computes on the device, and the Hessian.

        Run for real from the uniform guess, with the matrix or with the
        products, they must take the same steps and end at the same density,
        bit for bit, as on the host path.
        """
        capsys.readouterr()
        (host_outputs, _), (device_outputs, _) = self._both(monkeypatch, 1.0, 1e-3, curvature, False, 'real')
        for device_output, host_output in zip(device_outputs, host_outputs):
            assert type(device_output) is type(host_output)
            assert np.array_equal(device_output, host_output)

        # Guard the comparison: the root steps ran on both paths, took steps, and printed the same line
        lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith(ROOT_STEPS_LINE)]
        assert len(lines) == 2 and lines[0] == lines[1]
        assert _the_root_steps_report(lines[0]).steps > 0

    def test_the_operators_are_uploaded_once_before_the_optimiser(self, monkeypatch):
        """`S=gpuArray(S); P=gpuArray(P); L=gpuArray(L); expt_pcs=gpuArray(...)`, and the index that addresses them."""
        _a_node_with_a_device(monkeypatch)
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        uploaded: list = []
        real_to_gpu = ipcs_module.to_gpu

        def recording_to_gpu(operand):
            uploaded.append(operand)
            return real_to_gpu(operand)

        monkeypatch.setattr(ipcs_module, 'to_gpu', recording_to_gpu)
        _, recorder = _run_to_the_optimiser(monkeypatch, gpu=True)
        dimension = IPCS_NPOINTS**3
        assert sum(sps.issparse(operand) for operand in uploaded) == 1
        cubes = [operand for operand in uploaded if isinstance(operand, np.ndarray) and operand.ndim == 3]
        assert len(cubes) == 3
        masks = [operand for operand in uploaded if isinstance(operand, np.ndarray) and operand.dtype == bool]
        assert len(masks) == 1 and masks[0].shape == (dimension,) and masks[0].sum() == recorder.n_active

    def test_on_a_node_with_a_device_cupy_gives_the_host_numbers(self, monkeypatch):
        """The start-up and the device path on CuPy itself; skipped unless CuPy imports and counts a device."""
        cupy = pytest.importorskip('cupy')
        try:
            device_count = cupy.cuda.runtime.getDeviceCount()
        except Exception as error:
            pytest.skip(f'no CUDA device: {error}')
        if device_count < 1:
            pytest.skip('no CUDA device')
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', NumpyBackend())
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')

        host_outputs, host = _run_to_the_optimiser(monkeypatch, gpu=False)
        assert not backend_is_gpu()
        device_outputs, device = _run_to_the_optimiser(monkeypatch, gpu=True)
        assert backend_is_gpu()

        state, direction = _peaked_state(host.n_active)
        host_error, host_gradient = host.fun(state)
        device_error, device_gradient = device.fun(state)
        assert isinstance(device_error, float) and isinstance(device_gradient, np.ndarray)
        assert device_error == pytest.approx(host_error, rel=1e-10)
        np.testing.assert_allclose(
            device_gradient, host_gradient, rtol=1e-8, atol=1e-10 * np.max(np.abs(host_gradient))
        )
        host_product = host.hessp(state, direction)
        np.testing.assert_allclose(
            device.hessp(state, direction), host_product, rtol=1e-8, atol=1e-10 * np.max(np.abs(host_product))
        )
        np.testing.assert_allclose(
            device_outputs[2], host_outputs[2], rtol=1e-8, atol=1e-10 * np.max(np.abs(host_outputs[2]))
        )


# ---------------------------------------------------------------------------
# The transforms: a host cube goes to scipy.fft in one thread for each CPU the process may
# run on, or in one where parfor() would run serially, and anything else, a device array,
# to numpy's fft
# ---------------------------------------------------------------------------

# The machine epsilon of a double
EPS = np.finfo(float).eps

# Cube sides: odd, even, and a power of two
TRANSFORM_SIDES = [11, 12, 32]

# The same, and a cube large enough that more than one thread transforms at once
THREADED_SIDES = [*TRANSFORM_SIDES, 128]


def _cube(side, kind, seed):
    """A random real or complex cube of doubles."""
    rng = np.random.default_rng(seed)
    cube = rng.standard_normal((side,) * 3)
    if kind == 'complex':
        cube = cube + 1j * rng.standard_normal((side,) * 3)
    return cube


class _TransformRecorder:
    """Stands in for one library's transform: records the type and the worker count of each call, then runs it."""

    def __init__(self, transform):
        self.transform = transform
        self.calls: list[tuple[type, object]] = []

    def __call__(self, array, *args, **kwargs):
        self.calls.append((type(array), kwargs.get('workers')))
        return self.transform(array, *args, **kwargs)


def _record_transforms(monkeypatch):
    """Put recorders on numpy's and scipy.fft's fftn and ifftn; return them by their dotted names."""
    recorders = {}
    for library, name in ((np.fft, 'fftn'), (np.fft, 'ifftn'), (scipy.fft, 'fftn'), (scipy.fft, 'ifftn')):
        recorder = _TransformRecorder(getattr(library, name))
        monkeypatch.setattr(library, name, recorder)
        recorders[f'{library.__name__}.{name}'] = recorder
    return recorders


class TestTheTransformsAreNumpysToRoundOff:
    """`_fftn` and `_ifftn` give numpy's transforms to round-off, and the same bits in any number of threads.

    numpy and scipy.fft compute the same discrete Fourier transform by
    different plans, so they agree to round-off and not bit for bit. The
    norm-wise relative error of an FFT grows as eps times log2 of the number of
    points. Measured on these cubes, the two libraries differ by at most 1.44
    eps, or 0.134 eps*log2(N), so a tolerance of 4 eps*log2(N), 9e-15 to 1.3e-14
    here, leaves a margin of thirty. A transform in the wrong direction, or an
    inverse without its 1/N, differs by order one.
    """

    @pytest.mark.parametrize('name', ['fftn', 'ifftn'])
    @pytest.mark.parametrize('kind', ['real', 'complex'])
    @pytest.mark.parametrize('side', TRANSFORM_SIDES)
    def test_numpys_transform_to_round_off(self, side, kind, name):
        cube = _cube(side, kind, side)
        untouched = cube.copy()
        expected = getattr(np.fft, name)(cube)
        answer = getattr(ipcs_module, f'_{name}')(cube)

        # A host array of numpy's shape and type, from an input left as it was
        assert isinstance(answer, np.ndarray)
        assert answer.shape == expected.shape and answer.dtype == expected.dtype
        assert np.array_equal(cube, untouched)

        # Numpy's transform, norm-wise to round-off
        tolerance = 4 * EPS * np.log2(cube.size)
        assert np.linalg.norm(answer - expected) <= tolerance * np.linalg.norm(expected)

    @pytest.mark.parametrize('name', ['fftn', 'ifftn'])
    @pytest.mark.parametrize('kind', ['real', 'complex'])
    @pytest.mark.parametrize('side', THREADED_SIDES)
    def test_the_same_bits_in_one_two_or_three_threads(self, monkeypatch, side, kind, name):
        cube = _cube(side, kind, side)
        transform = getattr(ipcs_module, f'_{name}')
        recorders = _record_transforms(monkeypatch)

        # The transform in one, two and three threads, each count reaching scipy.fft
        answers = []
        for workers in (1, 2, 3):
            monkeypatch.setattr(ipcs_module, '_fft_workers', lambda workers=workers: workers)
            answers.append(transform(cube).tobytes())
            assert recorders[f'scipy.fft.{name}'].calls[-1] == (np.ndarray, workers)

        # Bit for bit the same
        assert answers[0] == answers[1] == answers[2]


class TestADeviceArrayKeepsNumpysTransform:
    """A cube that is not a numpy array, as a CuPy one is not, goes to numpy's fft and never to scipy's."""

    @pytest.mark.parametrize('name', ['fftn', 'ifftn'])
    def test_a_device_array_reaches_numpy_and_not_scipy(self, monkeypatch, name):
        host_cube = _cube(12, 'complex', 20261116)
        expected = getattr(np.fft, name)(host_cube)
        recorders = _record_transforms(monkeypatch)
        answer = getattr(ipcs_module, f'_{name}')(DeviceArray(host_cube))

        # Numpy's transform was asked once, with the device array, and scipy's never
        assert recorders[f'numpy.fft.{name}'].calls == [(DeviceArray, None)]
        for dotted_name, recorder in recorders.items():
            if dotted_name != f'numpy.fft.{name}':
                assert recorder.calls == [], dotted_name

        # The answer stayed on the device, and is numpy's transform bit for bit
        assert isinstance(answer, DeviceArray)
        assert answer.array.tobytes() == expected.tobytes()


def _cpus(monkeypatch, n_cpus):
    """Make this process one that may run on `n_cpus` CPUs, as the operating system reports them."""
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(n_cpus)), raising=False)


def _neither_serial_nor_a_worker(monkeypatch):
    """Clear the two marks that make parfor() run serially."""
    monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
    monkeypatch.delenv('SPINTROPY_WORKER', raising=False)


class TestTheTransformThreadsAreTheCpus:
    """`_fft_workers()` is the number of CPUs this process may run on, or one where parfor() would run serially.

    parfor() runs serially under SPINTROPY_SERIAL=1, in a pool worker, and on
    one CPU. The worker count given to create() sizes the pool and not the
    threads the process runs for itself, so each test hands ipcs() a pool
    width that differs from the answer, which the answer must not follow.
    """

    @pytest.mark.parametrize('width, n_cpus', [(0, 5), (1, 5), (7, 5), (7, 2)])
    def test_it_is_the_cpus_whatever_the_pools_width(self, monkeypatch, width, n_cpus):
        _neither_serial_nor_a_worker(monkeypatch)
        _cpus(monkeypatch, n_cpus)
        _a_pool_of(monkeypatch, width)
        assert ipcs_module._fft_workers() == n_cpus

    def test_it_is_one_under_spintropy_serial(self, monkeypatch):
        _neither_serial_nor_a_worker(monkeypatch)
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        _cpus(monkeypatch, 5)
        _a_pool_of(monkeypatch, 4)
        assert ipcs_module._fft_workers() == 1

    def test_it_is_one_in_a_pool_worker(self, monkeypatch):
        """A pool worker is marked SPINTROPY_WORKER=1, and the mark alone decides, whatever the pool's width."""
        _neither_serial_nor_a_worker(monkeypatch)
        monkeypatch.setenv('SPINTROPY_WORKER', '1')
        _cpus(monkeypatch, 5)
        _a_pool_of(monkeypatch, 4)
        assert ipcs_module._fft_workers() == 1

    def test_it_is_one_on_one_cpu(self, monkeypatch):
        _neither_serial_nor_a_worker(monkeypatch)
        _cpus(monkeypatch, 1)
        _a_pool_of(monkeypatch, 4)
        assert ipcs_module._fft_workers() == 1

    def test_it_is_at_least_one_when_no_cpu_is_counted(self, monkeypatch):
        """A CPU count of zero, which is what the count reads when it cannot be determined, still takes one thread."""
        monkeypatch.setattr(ipcs_module, 'is_serial', lambda: False, raising=False)
        monkeypatch.setattr(ipcs_module, '_cpu_count', lambda: 0, raising=False)
        _a_pool_of(monkeypatch, 4)
        assert ipcs_module._fft_workers() == 1


class TestTheSolveTransformsInThreads:
    """Every transform of a host cube that ipcs() runs is scipy.fft's, in as many threads as the process has CPUs.

    ipcs() runs with the optimiser stubbed, once handing it the Hessian matrix
    and once its products. The objective, its gradient and the product are then
    called directly, so the set-up, the objective, the curvature and the
    back-calculation all transform. The CPU count ipcs() reads is set here, and
    so is the pool's width, which the threads must not follow.
    """

    @pytest.mark.parametrize(
        'width, n_cpus, serial, workers',
        [
            pytest.param(3, 5, False, 5, id='five_cpus_a_pool_of_three'),
            pytest.param(0, 5, False, 5, id='five_cpus_a_pool_of_none'),
            pytest.param(3, 5, True, 1, id='spintropy_serial'),
        ],
    )
    def test_every_host_transform_is_scipys_in_the_processs_threads(self, monkeypatch, width, n_cpus, serial, workers):
        _neither_serial_nor_a_worker(monkeypatch)
        if serial:
            monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        else:
            monkeypatch.setattr(ipcs_module, 'is_serial', lambda: False, raising=False)
        monkeypatch.setattr(ipcs_module, '_cpu_count', lambda: n_cpus, raising=False)
        _a_pool_of(monkeypatch, width)
        recorders = _record_transforms(monkeypatch)

        # The matrix's set-up, the objective and its gradient, and the back-calculation
        matrix_run = _captured(monkeypatch, sharpen=1.0, lam=0.34, curvature='matrix')
        matrix_run.fun(matrix_run.x0)

        # The Hessian's products
        product_run = _captured(monkeypatch, sharpen=1.0, lam=0.34, curvature='product')
        product_run.hessp(product_run.x0, product_run.x0)

        # Both directions reached scipy.fft, every call in the process's threads
        for name in ('fftn', 'ifftn'):
            calls = recorders[f'scipy.fft.{name}'].calls
            assert calls, name
            assert all(call == (np.ndarray, workers) for call in calls), (name, calls)

        # And no host cube went to numpy's transform
        for name in ('fftn', 'ifftn'):
            assert not any(issubclass(kind, np.ndarray) for kind, _ in recorders[f'numpy.fft.{name}'].calls), name
