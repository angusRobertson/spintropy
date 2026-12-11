"""Contract tests for examples/nmr_diffusion/diffusion_test_2b.py.

The example builds the Fokker-Planck generator of diffusion on a periodic 108
by 90 grid, with a diffusion coefficient that grows as the square of the
position along the second grid dimension, propagates the phantom `R1` through
200 steps of 0.5 ms, and animates the trajectory. The propagation takes
minutes and gigabytes, so nothing here runs it: `create`, `basis`,
`v2fplanck`, `inflate` and `evolution` are replaced by stand-ins that record
what they are given, `kfigure` and pyplot by recorders of what is drawn, and
`spinach_capture` by a recorder of what is captured. The phantom is read for
real.

The hazards, and why each check fails if the example is wrong:

- **The loop index is not an output.** After the animation MATLAB's
  `for n=1:nsteps` leaves `n` at 200 and Python's `for n in range(nsteps)`
  leaves it at 199, so a captured index would compare the two languages' loop
  conventions and not the simulation. Only `traj` is captured.
- **The initial state is the phantom in column-major order.** `R1(:)` stacks
  the columns of `R1`, and the generator's grid is vectorised the same way;
  numpy's default ravel stacks the rows.
- **The generator is the .m's**: a ghost spin with no interactions in the
  full spherical-tensor Liouville space, a 0.02 by 0.02 box of 108 by 90
  points with 7-point periodic finite differences, no flow, and the diagonal
  diffusion tensor `5e-5*kron(ones(npts(1),1),linspace(0,1,npts(2)).^2)`:
  the same in every row, 0 in the first column and 5e-5 in the last.
- **The trajectory is 200 steps of 5e-4 s**, returned whole, and it is the
  inflated generator that is propagated.
- **The animation shows the first 200 states in order**, the initial state
  first, each the column-major 108 by 90 reshape of its column, on a cleared
  axes of a figure opened by `kfigure`, as the .m opens it, with a pause of
  0.025 s after each. Each is drawn as MATLAB's `imagesc` draws it, the 108
  rows down the vertical axis with the first at the top and the 90 columns
  across, with the ticks counting pixel centres from 1. The transpose with the
  origin at the bottom is a quarter turn from that.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
import types

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io

import spintropy.examples.nmr_diffusion.diffusion_test_2b as module
from spintropy.demodata import demodata_path

# The grid of the .m, parameters.npts=[108 90], and its number of points
NPTS = (108, 90)
NPOINTS = NPTS[0] * NPTS[1]

# The timing parameters of the .m, timestep=5e-4; nsteps=200
TIMESTEP = 5e-4
NSTEPS = 200

# The pause after each frame, pause(0.025)
PAUSE = 0.025


def stand_in_trajectory():
    """A real trajectory of NSTEPS + 1 states whose every value is distinct, each column in ascending order."""
    return np.arange(NPOINTS, dtype=float)[:, None] + 1e5 * np.arange(NSTEPS + 1, dtype=float)[None, :]


def phantom():
    """The phantom the example loads, read independently of it."""
    return scipy.io.loadmat(demodata_path('mat', 'phantom_a.mat'))['R1']


def run_example(patcher):
    """Run the example with the stand-ins, and return what each of them saw."""
    record: dict = {'events': [], 'frames': [], 'imshow_options': [], 'captures': []}
    trajectory = stand_in_trajectory()
    record['trajectory'] = trajectory

    # Stand-ins for the kernel calls and the capture, each recording what it is given
    def fake_create(sys, inter):
        record['create'] = {'sys': sys, 'inter': inter}
        return {'stand_in': 'spin_system'}

    def fake_basis(spin_system, bas):
        record['basis'] = {'spin_system': spin_system, 'bas': bas}
        return spin_system

    def fake_v2fplanck(spin_system, parameters):
        record['v2fplanck'] = {'spin_system': spin_system, 'parameters': parameters}
        generator = {'stand_in': 'generator'}
        record['generator'] = generator
        return generator

    def fake_inflate(generator):
        record['inflate'] = generator
        inflated = {'stand_in': 'inflated generator'}
        record['inflated'] = inflated
        return inflated

    def fake_evolution(*args):
        record['evolution'] = args
        return trajectory

    def fake_capture(**outputs):
        record['captures'].append(dict(outputs))

    # Stand-ins for kfigure, pyplot and the axes, recording each event of the animation in order
    def fake_clear():
        record['events'].append('clear')

    def fake_imshow(image, **options):
        record['events'].append('imshow')
        record['frames'].append(np.array(image, copy=True))
        record['imshow_options'].append(options)

    def fake_kfigure(*args, **kwargs):
        record['events'].append('kfigure')
        return object()

    def fake_gca():
        record['events'].append('gca')
        return types.SimpleNamespace(clear=fake_clear, imshow=fake_imshow)

    def fake_draw():
        record['events'].append('draw')

    def fake_pause(interval):
        record['events'].append(('pause', interval))

    def fake_show(*args, **kwargs):
        record['events'].append('show')

    fake_pyplot = types.SimpleNamespace(gca=fake_gca, draw=fake_draw, pause=fake_pause, show=fake_show)

    # Every stand-in in the example module's namespace, then one run
    patcher.setattr(module, 'create', fake_create)
    patcher.setattr(module, 'basis', fake_basis)
    patcher.setattr(module, 'v2fplanck', fake_v2fplanck)
    patcher.setattr(module, 'inflate', fake_inflate)
    patcher.setattr(module, 'evolution', fake_evolution)
    patcher.setattr(module, 'spinach_capture', fake_capture)
    patcher.setattr(module, 'kfigure', fake_kfigure)
    patcher.setattr(module, 'plt', fake_pyplot)
    module.diffusion_test_2b()
    return record


@pytest.fixture(scope='module')
def run():
    """One run of the example with every stand-in in place."""
    with pytest.MonkeyPatch.context() as patcher:
        return run_example(patcher)


class TestWhatIsCaptured:
    """The example declares its trajectory, and not its loop index."""

    def test_the_capture_is_made_once(self, run):
        assert len(run['captures']) == 1

    def test_only_the_trajectory_is_captured(self, run):
        assert set(run['captures'][-1]) == {'traj'}

    def test_the_captured_trajectory_is_the_one_evolution_returned(self, run):
        assert run['captures'][-1]['traj'] is run['trajectory']


class TestNoLoopIndexIsCaptured:
    """Read from the example's own source: no value it captures is named by a loop's target.

    Whatever the key is called, a value bound by a `for` target is a loop index,
    and the two languages leave it at different values: MATLAB's `for n=1:N`
    leaves N and Python's `for n in range(N)` leaves N-1. The recorder above
    checks the key set; this checks the binding, so a renamed key cannot hide
    an index.
    """

    def test_no_captured_value_is_a_for_loop_target(self):
        example_function = getattr(module, module.__name__.rsplit('.', 1)[-1])
        function_tree = ast.parse(textwrap.dedent(inspect.getsource(example_function)))

        # The names every for loop of the example binds
        loop_targets = set()
        for loop in ast.walk(function_tree):
            if isinstance(loop, ast.For):
                loop_targets |= {node.id for node in ast.walk(loop.target) if isinstance(node, ast.Name)}

        # The names read by the arguments of the one capture call
        capture_calls = [
            call
            for call in ast.walk(function_tree)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'spinach_capture'
        ]
        assert len(capture_calls) == 1
        captured_names = set()
        for argument in [*capture_calls[0].args, *(keyword.value for keyword in capture_calls[0].keywords)]:
            captured_names |= {node.id for node in ast.walk(argument) if isinstance(node, ast.Name)}

        # The premise (the animation loop exists and the trajectory is captured), then the claim
        assert 'n' in loop_targets
        assert captured_names == {'traj'}
        assert not captured_names & loop_targets


class TestTheSpinSystem:
    """A ghost spin with no interactions, in the full spherical-tensor Liouville space, zero-track elimination on."""

    def test_a_ghost_spin_at_zero_field(self, run):
        assert run['create']['sys'] == {'magnet': 0, 'isotopes': ['G'], 'enable': ['zte']}

    def test_no_interaction_is_set(self, run):
        inter = run['create']['inter']
        assert set(inter) == {'zeeman', 'coupling'}
        assert inter['zeeman'] == {'matrix': [None]}
        assert inter['coupling'] == {'matrix': [[None]]}

    def test_the_basis_is_the_full_spherical_tensor_liouville_space(self, run):
        assert run['basis']['bas'] == {'formalism': 'sphten-liouv', 'approximation': 'none'}
        assert run['basis']['spin_system'] == {'stand_in': 'spin_system'}


class TestTheGenerator:
    """`v2fplanck` gets the .m's geometry and fields, and its generator is inflated."""

    def test_the_geometry(self, run):
        parameters = run['v2fplanck']['parameters']
        assert parameters['dims'] == [0.02, 0.02]
        assert list(parameters['npts']) == list(NPTS)
        assert parameters['deriv'] == ['period', 7]

    def test_there_is_no_flow(self, run):
        parameters = run['v2fplanck']['parameters']
        for component in ('u', 'v'):
            assert np.array_equal(parameters[component], np.zeros(NPTS))

    def test_the_diffusion_tensor_is_the_kron_of_the_m(self, run):
        parameters = run['v2fplanck']['parameters']
        profile = 5e-5 * np.kron(np.ones((NPTS[0], 1)), np.linspace(0, 1, NPTS[1]) ** 2)
        assert np.array_equal(parameters['dxx'], profile)
        assert np.array_equal(parameters['dyy'], profile)
        assert np.array_equal(parameters['dxy'], np.zeros(NPTS))
        assert np.array_equal(parameters['dyx'], np.zeros(NPTS))

    def test_the_coefficient_grows_as_the_square_along_the_second_dimension(self, run):
        dxx = run['v2fplanck']['parameters']['dxx']
        assert dxx.shape == NPTS
        assert np.array_equal(dxx, np.tile(dxx[0], (NPTS[0], 1)))
        assert dxx[0, 0] == 0.0
        assert dxx[0, -1] == 5e-5
        squares = (np.arange(NPTS[1]) / (NPTS[1] - 1)) ** 2
        assert np.allclose(dxx[0] / 5e-5, squares, rtol=1e-14, atol=0.0)

    def test_the_generator_is_built_for_the_spin_system(self, run):
        assert run['v2fplanck']['spin_system'] == {'stand_in': 'spin_system'}

    def test_the_inflated_generator_is_the_one_propagated(self, run):
        assert run['inflate'] is run['generator']
        assert run['evolution'][1] is run['inflated']


class TestTheEvolution:
    """`evolution(spin_system,F,[],R1(:),timestep,nsteps,'trajectory')`."""

    def test_seven_arguments_are_passed(self, run):
        assert len(run['evolution']) == 7

    def test_the_spin_system_and_no_coil(self, run):
        assert run['evolution'][0] == {'stand_in': 'spin_system'}
        assert run['evolution'][2] == []

    def test_the_initial_state_is_the_phantom_in_column_major_order(self, run):
        initial_state = run['evolution'][3]
        image = phantom()
        assert image.shape == NPTS
        columns_stacked = np.concatenate([image[:, column] for column in range(NPTS[1])])
        assert np.shape(initial_state) == (NPOINTS, 1)
        assert np.array_equal(np.asarray(initial_state)[:, 0], columns_stacked)

    def test_the_phantom_is_not_symmetric_enough_to_hide_the_order(self):
        """Guard on the premise: stacking rows instead of columns gives a different vector."""
        image = phantom()
        assert not np.array_equal(image.ravel(order='C'), image.ravel(order='F'))

    def test_two_hundred_steps_of_half_a_millisecond_as_a_trajectory(self, run):
        assert run['evolution'][4] == TIMESTEP
        assert run['evolution'][5] == NSTEPS
        assert run['evolution'][6] == 'trajectory'


class TestTheAnimation:
    """`kfigure(); for n=1:nsteps, imagesc(reshape(traj(:,n),108,90)); drawnow; pause(0.025); end`."""

    def test_the_frames_are_the_first_two_hundred_states_in_order(self, run):
        frames = run['frames']
        trajectory = run['trajectory']
        assert len(frames) == NSTEPS
        for column, frame in enumerate(frames):
            assert frame.shape == NPTS
            assert np.array_equal(frame, trajectory[:, column].reshape(NPTS, order='F'))

    def test_each_frame_is_laid_out_as_imagesc_lays_it_out(self, run):
        """Row 1 at the top, the ticks counting pixel centres from 1, in a free aspect ratio."""
        assert run['imshow_options']
        for options in run['imshow_options']:
            assert options == {'aspect': 'auto', 'origin': 'upper', 'extent': (0.5, 90.5, 108.5, 0.5)}

    def test_kfigure_opens_the_figure_and_each_frame_is_drawn_on_a_cleared_axes_then_a_pause(self, run):
        one_frame = ['clear', 'imshow', 'draw', ('pause', PAUSE)]
        assert run['events'] == ['kfigure', 'gca'] + one_frame * NSTEPS + ['show']

    def test_matplotlib_reads_each_element_back_where_imagesc_puts_it(self, run):
        """imagesc puts M(r,c) at x=c, y=r, with row 1 highest on the screen: read from a real image, corners too."""
        matrix = run['trajectory'][:, 3].reshape(NPTS, order='F')
        fig, ax = plt.subplots()
        try:
            image = ax.imshow(run['frames'][3], **run['imshow_options'][3])
            fig.canvas.draw()
            for row, column in ((1, 1), (1, 90), (108, 1), (108, 90), (50, 40)):
                x_pixel, y_pixel = ax.transData.transform((column, row))
                read_back = image.get_cursor_data(types.SimpleNamespace(x=x_pixel, y=y_pixel))
                assert read_back == matrix[row - 1, column - 1]
            assert ax.transData.transform((1, 1))[1] > ax.transData.transform((1, 108))[1]
        finally:
            plt.close(fig)
