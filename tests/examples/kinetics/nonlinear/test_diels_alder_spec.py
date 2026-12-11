"""Tests for examples/kinetics/nonlinear/diels_alder_spec.py (SCOPE31-PARTIAL).

`diels_alder_spec.m` builds the concentration-weighted initial condition
from three `state()` calls and preallocates the spin trajectory from it:

    eta= A(0)*state(spin_system,'Lz',spin_system.chem.parts{1}) ...
    chem_traj=zeros([numel(eta) chem_nsteps+1]); chem_traj(:,1)=eta;

In the `sphten-liouv` formalism `state()` returns a sparse N x 1 column, and a
scalar times it stays sparse on both sides. MATLAB's `numel` of a sparse column
is N and its sparse-into-full column assignment densifies. `len(eta)` on the
scipy csc_matrix raises `TypeError: sparse array length is ambiguous`, and a
plain `chem_traj[:, 0] = eta` raises too. Past that line the acquisition body
`diels_alder_fid` reads the sparse N x 1 detection state against the state
with `hdot`, which refuses a 1-D state vector; that half is pinned in
test_diels_alder_fid.py, and this file shows the example reaches past it.

The example is `hours` tier, so it cannot run here as written. The test runs
the example's OWN code with only three things swapped: `create` and `basis`
build a 9-spin, four-part `sphten-liouv` system with the example's `'none'`
approximation and the example's own relaxation settings, `react_gen` is given a
reaction whose matching fits it, and `parfor` runs the real acquisition body
serially with the acquisition shortened from 4096 steps to eight. Everything
else -- the Gaussian imports, the Lie-group concentration stage, the Akima
interpolants, the `state()` calls, `levelpop`, the chemistry loop, the
Hamiltonian, relaxation, the apodisation, the Fourier transform and the plots --
is the example's text running on real objects. `step` is the real one, with
the state each chemistry step returns kept for the tests to read.

The acquisition `parfor` is handed one item for each acquisition, its second
and the one N x 1 column of the spin trajectory it starts from, and a broadcast
that holds neither the trajectory nor its time grid: the broadcast goes to
every worker, and an acquisition reads one column of the 101.

`diels_alder_spec.m` uploads its acquisition stage to the GPU with `gpuArray`,
under no condition, and its `sys.enable` holds `'greedy'` alone. The example
has one way to ask for a device, `'gpu'` in `sys['enable']`, from which
`create()` chooses the backend of the process, so it asks there. On a machine
with no device `create()` reports that and takes `'gpu'` out, where the `.m`
stops at its first `gpuArray`.

Coverage: SCOPE31-PARTIAL -- the trajectory preallocation, its first column,
the interpolants' options, the items and the broadcast of the acquisition
loop, the reach of the acquisition stage, the request for the GPU and what
`create()` makes of it with no device. The spectrum is not
checked against MATLAB here.
"""

from __future__ import annotations

import copy
import pickle
import inspect
import sys

import numpy as np
import pytest
import scipy.sparse as sps
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.interpolate import Akima1DInterpolator

from spintropy import basis, create, cst_display, levelpop, react_gen, state, step
from spintropy.examples.kinetics.nonlinear import diels_alder_spec as module
from spintropy.examples.kinetics.nonlinear.diels_alder_fid import diels_alder_fid
from spintropy.kernel.backend import backend_is_gpu

# A 9-spin stand-in for the example's 22-spin system: acetylene-like A (two spins), a two-spin B,
# a four-spin adduct C that takes all four reactant spins, and a one-spin solvent D -- four parts,
# so the example's four-element tau_c list applies to it unchanged
SMALL_SYS = {'isotopes': ['1H'] * 9, 'output': 'hush'}
SMALL_INTER = {
    'zeeman': {'scalar': [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]},
    'coupling': {'scalar': np.zeros((9, 9)).tolist()},
    'chem': {'parts': [[0, 1], [2, 3], [4, 5, 6, 7], [8]], 'concs': [1, 1, 1, 1]},
    'r1_rates': [0.0] * 8 + [0.5],
    'r2_rates': [0.0] * 8 + [0.5],
}
SMALL_REACTION = {
    'reactants': [0, 1],
    'products': 2,
    'matching': np.array([[0, 4], [1, 5], [2, 6], [3, 7]]),
}

# The .m's initial concentrations of A, B and C, mol/L
A0, B0, C0 = 1e-2, 2e-2, 0.0
CHEM_NSTEPS = 100
SHORT_ACQUISITION = 8

# griddedInterpolant(GRID,VALUES,'makima','none') at QUERY, MATLAB R2025b
GRID = np.array([0.0, 1.0, 2.0, 3.5, 4.0, 6.0, 7.0, 8.5, 10.0])
VALUES = np.array([0.0, 0.0, 0.0, 1.0, 3.0, 3.0, 2.0, 2.5, 2.5])
QUERY = np.array([0.5, 1.5, 2.75, 3.75, 5.0, 6.5, 7.75, 9.25])
MATLAB_MAKIMA = np.array(
    [
        0.0,
        0.0,
        0.2857142857142857,
        2.0191029900332227,
        3.4049544994944387,
        2.4021739130434785,
        2.2355769230769234,
        2.5378605769230766,
    ]
)

# diels_alder_spec.m's three figures of two panels: substance by atom count, element, scaling, title
CST_PANELS = [
    (4, 'C', 0.005, '$^{13}$C CST'),
    (4, 'H', 0.05, '$^{1}$H CST'),
    (10, 'C', 0.01, '$^{13}$C CST'),
    (10, 'H', 0.1, '$^{1}$H CST'),
    (14, 'C', 0.01, '$^{13}$C CST'),
    (14, 'H', 0.1, '$^{1}$H CST'),
]

# Camera position less camera target after cst_display and camorbit(+45,-45), by atom count, MATLAB R2025b
MATLAB_CAMERA = {4: (8.54669, -8.54669, 12.0868), 10: (15.8966, -15.89665, 22.4812), 14: (16.2519, -16.2519, 22.9836)}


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
    """Run the example with the spin system shrunk, parfor serial and short."""
    return _run_shrunk(draw_panels=True)


def _run_shrunk(draw_panels):
    """Run the example on the small system, with its CST panels drawn or left blank."""
    import matplotlib.pyplot as plt

    seen: dict = {'interpolant_options': [], 'cst_panels': [], 'chemistry_steps': []}

    def recording_interpolant(*args, **options):
        seen['interpolant_options'].append(options)
        return Akima1DInterpolator(*args, **options)

    def small_create(sys, inter):
        seen['sys'] = copy.deepcopy(sys)
        seen['inter'] = copy.deepcopy(inter)
        small_sys = copy.deepcopy(SMALL_SYS)
        small_sys['magnet'] = sys['magnet']
        small_inter = copy.deepcopy(SMALL_INTER)
        for key in ('relaxation', 'equilibrium', 'rlx_keep', 'tau_c'):
            small_inter[key] = copy.deepcopy(inter[key])
        return create(small_sys, small_inter)

    def small_basis(spin_system, bas):
        seen['bas'] = copy.deepcopy(bas)
        spin_system = basis(spin_system, copy.deepcopy(bas))
        seen['spin_system'] = spin_system
        return spin_system

    def small_react_gen(spin_system, reaction):
        return react_gen(spin_system, SMALL_REACTION)

    def recording_step(spin_system, generator, rho, time_step):
        rho_next = step(spin_system, generator, rho, time_step)
        if isinstance(generator, list) and len(generator) == 2:
            seen['chemistry_steps'].append(np.array(rho_next))
        return rho_next

    def serial_short_parfor(body, items, broadcast, **options):
        seen['parfor'] = {'body': body, 'items': list(items), 'broadcast': broadcast, 'options': options}
        arguments = list(broadcast)
        slot = list(inspect.signature(body).parameters)[1:].index('parameters')
        arguments[slot] = {**arguments[slot], 'nsteps': SHORT_ACQUISITION}
        return [body(item, *arguments) for item in items]

    def recording_cst_display(props, atoms, scaling, conmatrix, options, ax):
        before = pickle.dumps((props, options))
        figure = ax.figure
        if draw_panels:
            figure = cst_display(props, atoms, scaling, conmatrix, options, ax)
        seen['cst_panels'].append(
            {
                'symbols': list(props['symbols']),
                'atoms': atoms,
                'scaling': scaling,
                'conmatrix': conmatrix,
                'style': options['style'],
                'axes': ax,
                'inputs_kept': pickle.dumps((props, options)) == before,
            }
        )
        return figure

    def recording_capture(**outputs):
        seen['capture'] = outputs

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'Akima1DInterpolator', recording_interpolant)
        patch.setattr(module, 'create', small_create)
        patch.setattr(module, 'basis', small_basis)
        patch.setattr(module, 'react_gen', small_react_gen)
        patch.setattr(module, 'step', recording_step)
        patch.setattr(module, 'parfor', serial_short_parfor)
        patch.setattr(module, 'spinach_capture', recording_capture)
        patch.setattr(module, 'cst_display', recording_cst_display, raising=False)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        try:
            module.diels_alder_spec()
            seen['figures_open'] = len(plt.get_fignums())
            for panel in seen['cst_panels']:
                axes = panel['axes']
                panel['figure_number'] = axes.figure.number
                panel['panels_in_figure'] = len(axes.figure.axes)
                panel['title'] = axes.get_title()
                panel['view'] = (axes.elev, axes.azim)
                panel['surfaces'] = sum(isinstance(item, Poly3DCollection) for item in axes.collections)
        finally:
            plt.close('all')

    return seen


def _broadcast(recorded, name):
    """One named element of the tuple the example handed parfor."""
    names = list(inspect.signature(diels_alder_fid).parameters)[1:]
    return recorded['parfor']['broadcast'][names.index(name)]


def test_each_interpolant_is_griddedinterpolants_makima_with_no_extrapolation(recorded):
    """`griddedInterpolant(chem_time_grid,conc_traj(k,:),'makima','none')` of A, B and C.

    The options the example passes go onto a grid where original Akima differs
    from MATLAB's values, which are the reference. Outside the grid `'none'` is
    NaN, measured on the same grid.
    """
    assert np.max(np.abs(Akima1DInterpolator(GRID, VALUES)(QUERY) - MATLAB_MAKIMA)) > 1e-3
    assert len(recorded['interpolant_options']) == 3
    for options in recorded['interpolant_options']:
        interpolant = Akima1DInterpolator(GRID, VALUES, **options)
        np.testing.assert_allclose(interpolant(QUERY), MATLAB_MAKIMA, rtol=1e-13, atol=1e-14)
        assert np.all(np.isnan(interpolant([GRID[0] - 0.5, GRID[-1] + 0.5])))


def test_each_interpolant_gives_the_modified_akima_value_worked_by_hand(recorded):
    """Exact fractions from the modified Akima weights, with no interpolator and no MATLAB.

    The secants of GRID and VALUES are 0, 0, 2/3, 4, 0, -1, 1/3, 0. A breakpoint's
    slope is (w1*s[k-1] + w2*s[k])/(w1 + w2), with w1 = |s[k+1] - s[k]| + |s[k+1] + s[k]|/2
    and w2 = |s[k-1] - s[k-2]| + |s[k-1] + s[k-2]|/2. That gives 8/7 at 3.5, 36/43 at 4
    and -18/23 at 6. A cubic's midpoint is the mean of its ends plus h*(left - right)/8,
    so 2 + 23/1204 at 3.75 and 3 + 801/1978 at 5. Original Akima drops the |sum|/2
    terms, which makes the slope at 4 equal 12/13 and the value at 3.75 equal 2 + 5/364.
    """
    assert Akima1DInterpolator(GRID, VALUES)(3.75) == pytest.approx(2 + 5 / 364, rel=1e-14)
    assert len(recorded['interpolant_options']) == 3
    for options in recorded['interpolant_options']:
        interpolant = Akima1DInterpolator(GRID, VALUES, **options)
        assert interpolant(3.75) == pytest.approx(2 + 23 / 1204, rel=1e-14)
        assert interpolant(5.0) == pytest.approx(3 + 801 / 1978, rel=1e-14)


def test_the_stand_in_keeps_the_example_formalism(recorded):
    """The small system is built with the example's own basis request, so the
    `state()` calls return what they return in the real run."""
    assert recorded['bas'] == {'formalism': 'sphten-liouv', 'approximation': 'none'}
    assert sps.issparse(state(recorded['spin_system'], 'Lz', recorded['spin_system']['chem']['parts'][0]))


def _spin_trajectory(recorded):
    """The spin trajectory as the example fills it: the first acquisition's column, then every chemistry step."""
    initial = recorded['parfor']['items'][0][1]
    return np.hstack([initial] + [column.reshape(-1, 1) for column in recorded['chemistry_steps']])


def test_the_spin_trajectory_has_one_row_per_state_and_one_column_per_time(recorded):
    """`chem_traj=zeros([numel(eta) chem_nsteps+1])` -- numel of an N x 1 column is N."""
    dimension = recorded['spin_system']['bas']['basis'].shape[0]
    assert len(recorded['chemistry_steps']) == CHEM_NSTEPS
    assert all(column.shape == (dimension,) for column in recorded['chemistry_steps'])
    for _, eta in recorded['parfor']['items']:
        assert isinstance(eta, np.ndarray)
        assert eta.shape == (dimension, 1)
        assert eta.dtype == complex


def test_the_first_column_is_the_concentration_weighted_initial_condition(recorded):
    """The .m's initial condition, recomputed from its own constants.

    A(0), B(0) and C(0) interpolate the first column of the concentration
    trajectory, the .m's `[1e-2; 2e-2; 0.0; 17.1]`, and the polarisation factor
    is `0.5*P(1)-0.5*P(2)` of levelpop at the example's field and 300 K.
    """
    spin_system = recorded['spin_system']
    parts = spin_system['chem']['parts']
    _, P, _ = levelpop('1H', recorded['sys']['magnet'], 300)
    expected = (0.5 * P[0] - 0.5 * P[1]) * (
        A0 * state(spin_system, 'Lz', parts[0]).toarray()
        + B0 * state(spin_system, 'Lz', parts[1]).toarray()
        + C0 * state(spin_system, 'Lz', parts[2]).toarray()
    )
    n, eta = recorded['parfor']['items'][0]
    assert n == 0
    np.testing.assert_allclose(eta, expected, rtol=1e-12, atol=0.0)
    assert np.count_nonzero(expected) > 0


def test_the_chemistry_loop_fills_every_column(recorded):
    """The .m's 100 two-point Lie steps ran; no column was left at zero."""
    chem_traj = _spin_trajectory(recorded)
    assert chem_traj.shape[1] == CHEM_NSTEPS + 1
    assert np.all(np.any(chem_traj != 0.0, axis=0))
    assert np.all(np.isfinite(chem_traj))


def test_the_detection_state_is_what_state_returns(recorded):
    """The .m's `Hp=state(spin_system,'L+','1H')` goes to the body as the sparse
    N x 1 column the chemistry trajectory's columns are compared against."""
    Hp = _broadcast(recorded, 'Hp')
    assert sps.issparse(Hp)
    assert all(Hp.shape == eta.shape for _, eta in recorded['parfor']['items'])


def test_every_acquisition_ran_and_reached_the_capture(recorded):
    """The .m's `parfor n=0:8`, nine FIDs, zero-filled to 16384 by its `fft(fids,16384,2)`."""
    assert [n for n, _ in recorded['parfor']['items']] == list(range(9))
    specs = recorded['capture']['specs']
    assert specs.shape == (9, 16384)
    assert np.all(np.isfinite(specs))


def test_each_acquisition_is_sent_its_second_and_the_one_column_it_starts_from(recorded):
    """`eta=chem_traj(:,chem_time_grid==n)` for `n=0:8`: every acquisition second is a point of the
    chemistry grid, and the item of acquisition n holds n and the trajectory's column at that point,
    which is the state the chemistry step ending there returned."""
    chem_time_grid = recorded['capture']['chem_time_grid']
    chem_traj = _spin_trajectory(recorded)
    items = recorded['parfor']['items']
    assert len(items) == 9
    assert all(isinstance(item, tuple) and len(item) == 2 for item in items)
    for number, (n, eta) in enumerate(items):
        column = int(np.flatnonzero(chem_time_grid == number)[0])
        assert n == number
        assert column == 10 * number
        assert eta.tobytes() == chem_traj[:, [column]].tobytes()
    assert len({eta.tobytes() for _, eta in items}) == 9


def test_the_broadcast_holds_neither_the_trajectory_nor_its_time_grid(recorded):
    """Every worker is sent the broadcast, and no acquisition reads more of the trajectory than its
    own column: one element for each parameter the body takes after its item, none of them an array
    as long as the trajectory or its grid."""
    broadcast = recorded['parfor']['broadcast']
    dimension = recorded['spin_system']['bas']['basis'].shape[0]
    names = list(inspect.signature(diels_alder_fid).parameters)
    assert names[0] == 'acquisition'
    assert 'chem_traj' not in names and 'chem_time_grid' not in names
    assert len(broadcast) == len(names) - 1
    assert _broadcast(recorded, 'spin_system')['bas']['formalism'] == 'sphten-liouv'
    for element in broadcast:
        if isinstance(element, np.ndarray):
            assert CHEM_NSTEPS + 1 not in element.shape
            assert element.shape != (dimension, 1)
        assert element is not recorded['capture']['chem_time_grid']


def test_an_item_is_one_column_and_not_the_trajectory(recorded):
    """Pickled, an item is one complex column and a little framing: under a fiftieth of the 101 columns."""
    chem_traj = _spin_trajectory(recorded)
    dimension = chem_traj.shape[0]
    sizes = [len(pickle.dumps(item)) for item in recorded['parfor']['items']]
    assert max(sizes) < 16 * dimension + 512
    assert max(sizes) < len(pickle.dumps(chem_traj)) // 50


def test_the_capture_keys_are_the_matlab_ones(recorded):
    """The instrumented .m captures `specs`, `chem_time_grid` and `conc_traj`."""
    assert sorted(recorded['capture']) == ['chem_time_grid', 'conc_traj', 'specs']
    assert recorded['capture']['conc_traj'].shape == (4, CHEM_NSTEPS + 1)


def test_the_cst_panels_are_the_ones_the_m_draws(recorded):
    """Each of the three substances gets a 13C panel and a 1H panel, at the .m's scalings and titles."""
    panels = recorded['cst_panels']
    assert [(len(panel['symbols']), panel['atoms'], panel['scaling'], panel['title']) for panel in panels] == [
        (atom_count, [element], scaling, title) for atom_count, element, scaling, title in CST_PANELS
    ]
    assert all(panel['conmatrix'] is None and panel['style'] == 'harmonics' for panel in panels)


def test_the_cst_panels_sit_two_to_a_figure(recorded):
    """`kfigure(); subplot(1,2,1); ...; subplot(1,2,2); ...` for each substance: three figures of two panels."""
    panels = recorded['cst_panels']
    assert len(panels) == len(CST_PANELS)
    assert [panel['panels_in_figure'] for panel in panels] == [2] * len(CST_PANELS)
    figures = [panel['figure_number'] for panel in panels]
    assert figures[0::2] == figures[1::2]
    assert len(set(figures)) == len(CST_PANELS) // 2


def test_the_example_leaves_the_five_figures_the_m_draws(recorded):
    """Three figures of CST panels and two of results: what the runner saves, and what the .m leaves open."""
    assert recorded['figures_open'] == 5


def test_each_cst_panel_draws_one_surface_for_each_atom_of_its_element(recorded):
    """The panels hold tensors from the Gaussian file: acetylene has 2 C and 2 H, and so on."""
    panels = recorded['cst_panels']
    assert len(panels) == len(CST_PANELS)
    for panel in panels:
        assert panel['surfaces'] == panel['symbols'].count(panel['atoms'][0])
        assert panel['surfaces'] > 0


def test_each_cst_panel_looks_from_where_camorbit_leaves_the_camera(recorded):
    """MATLAB R2025b, measured: after cst_display, camorbit(+45,-45) puts the camera at azimuth -45, elevation 45."""
    panels = recorded['cst_panels']
    assert len(panels) == len(CST_PANELS)
    assert all(panel['view'] == (45, -45) for panel in panels)


def test_each_cst_panel_looks_along_matlabs_measured_camera_direction(recorded):
    """The unit vector from elevation and azimuth is the direction of MATLAB's own camera position from its target."""
    panels = recorded['cst_panels']
    assert len(panels) == len(CST_PANELS)
    for panel in panels:
        elevation, azimuth = np.radians(panel['view'])
        looking_from = [np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)]
        direction = np.array(MATLAB_CAMERA[len(panel['symbols'])])
        np.testing.assert_allclose(looking_from, direction / np.linalg.norm(direction), rtol=0.0, atol=1e-4)


def test_the_captured_numbers_are_the_ones_with_no_panel_drawn(recorded):
    """The same run with cst_display left out gives every captured number, and the same spin system, bit for bit."""
    undrawn = _run_shrunk(draw_panels=False)
    assert pickle.dumps(undrawn['inter']) == pickle.dumps(recorded['inter'])
    assert pickle.dumps(undrawn['sys']) == pickle.dumps(recorded['sys'])
    assert sorted(undrawn['capture']) == sorted(recorded['capture'])
    for key, value in recorded['capture'].items():
        np.testing.assert_array_equal(undrawn['capture'][key], value)


def test_the_display_changes_nothing_the_simulation_reads(recorded):
    """cst_display leaves the Gaussian data and the options as it found them, so no captured number can move."""
    panels = recorded['cst_panels']
    assert len(panels) == len(CST_PANELS)
    assert all(panel['inputs_kept'] for panel in panels)


def _create_with_no_device(system_input, interactions, monkeypatch):
    """The real create() on copies of the inputs, quietly, on a machine whose CuPy does not import."""
    monkeypatch.setitem(sys.modules, 'cupy', None)
    monkeypatch.delenv('SPINTROPY_FORCE_GPU', raising=False)
    monkeypatch.delenv('SPINTROPY_DISABLE_GPU', raising=False)
    return create({**copy.deepcopy(system_input), 'output': 'hush'}, copy.deepcopy(interactions))


def _clock_fields(spin_system, rebuilt):
    """The fields of `sys` that a second build of the same inputs gives differently, which come from the clock."""
    return {
        key
        for key, value in spin_system['sys'].items()
        if key not in rebuilt['sys'] or not _same(value, rebuilt['sys'][key])
    }


def _less_fields(spin_system, fields):
    """The spin system without the named fields of `sys`."""
    return {**spin_system, 'sys': {key: value for key, value in spin_system['sys'].items() if key not in fields}}


def _same(left, right):
    """Whether two spin system objects hold the same types and the same values throughout."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if isinstance(left, np.ndarray):
        if left.dtype != right.dtype or left.shape != right.shape:
            return False
        if left.dtype == object:
            return _same(left.tolist(), right.tolist())
        return bool(np.array_equal(left, right, equal_nan=True))
    if sps.issparse(left):
        return left.shape == right.shape and (left != right).nnz == 0
    if isinstance(left, float) and left != left:
        return right != right
    return bool(np.all(left == right))


def test_the_example_asks_for_greedy_parallelisation_and_the_gpu(recorded):
    """The .m's `sys.enable={'greedy'}`, and the GPU its acquisition stage takes with no condition.

    The request has to be in the `sys` that `create()` reads: the device is the
    backend of the process, and `create()` is where it is chosen.
    """
    assert recorded['sys']['enable'] == ['greedy', 'gpu']


def test_with_no_device_the_spin_system_is_the_one_built_without_the_request(recorded, monkeypatch):
    """create() reports that no device was found and takes `'gpu'` out, where the .m stops at its first gpuArray.

    This is the example's own 22-spin `sys` and `inter`, as it hands them to
    `create()`. What is left is, value for value and apart from the job
    identifier, the spin system the same inputs give with `enable` holding
    `'greedy'` alone. Every later call reads that object, so no number of a CPU
    run can move.
    """
    assert recorded['sys']['enable'] == ['greedy', 'gpu']
    unasked = {**recorded['sys'], 'enable': ['greedy']}

    with_request = _create_with_no_device(recorded['sys'], recorded['inter'], monkeypatch)
    without_request = _create_with_no_device(unasked, recorded['inter'], monkeypatch)
    rebuilt = _create_with_no_device(unasked, recorded['inter'], monkeypatch)
    clock_fields = _clock_fields(without_request, rebuilt)

    assert with_request['sys']['enable'] == ['greedy']
    assert 'gpu_info' not in with_request['sys']
    assert not backend_is_gpu()
    assert with_request['comp']['nspins'] == 22
    assert len(clock_fields) <= 1
    assert _same(_less_fields(with_request, clock_fields), _less_fields(without_request, clock_fields))


def test_the_comparison_sees_a_request_that_was_kept(recorded, monkeypatch):
    """The comparison above is not vacuous: a spin system that still asked would differ."""
    built = _create_with_no_device(recorded['sys'], recorded['inter'], monkeypatch)
    still_asking = {**built, 'sys': {**built['sys'], 'enable': ['greedy', 'gpu']}}
    assert not _same(built, still_asking)
    assert _same(built, copy.deepcopy(built))
