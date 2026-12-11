"""Tests for examples/microfluidics/reacting_nmr.py (SCOPE31-PARTIAL).

`reacting_nmr.m` builds the concentration-weighted initial condition from
four `state()` calls and preallocates the spin trajectory from it:

    eta= A(0)*state(spin_system,'Lz',spin_system.chem.parts{1}) ...
    chem_traj=zeros([numel(eta) chem_nsteps+1]); chem_traj(:,1)=eta;

In the `sphten-liouv` formalism `state()` returns a sparse N x 1 column, and a
scalar times it stays sparse on both sides. MATLAB's `numel` of a sparse column
is N and its sparse-into-full column assignment densifies. `len(eta)` on the
scipy csc_matrix raises `TypeError: sparse array length is ambiguous`, and a
plain `spin_traj[:, 0] = eta` raises too. Past that line the acquisition body
`reacting_fid` reads the sparse N x 1 detection state against the state with
`hdot`, which refuses a 1-D state vector; that half is pinned in
test_reacting_fid.py, and this file shows the example reaches past it.

The preallocation REUSES the name `chem_traj` for the spin trajectory, so the
`chem_traj` the instrumented .m captures at the end is the N x 201 spin
trajectory, not the 5 x 201 concentration trajectory the .m first gave that
name. The example keeps the two under separate names, and the capture hands
over the spin one.

The example is `hours` tier, so it cannot run here as written. The test runs
the example's OWN code with only three things swapped: `create` and `basis`
build a 7-spin, five-part system with `dac_reaction`'s own relaxation settings
and basis request, `react_gen` is given the two reactions with a matching that
fits it, and `parfor` runs the real acquisition body serially with the
acquisition shortened from 4096 steps to eight. Everything else --
`dac_reaction`, the Lie-group concentration stage, the Akima interpolants, the
`state()` calls, `levelpop`, the chemistry loop, the Hamiltonian, relaxation,
the apodisation, the Fourier transform and the plots -- is the example's text
running on real objects.

The acquisition `parfor` is handed one item for each acquisition, its second
and the one N x 1 column of the spin trajectory it starts from, and a broadcast
that holds neither the trajectory nor its time grid: the broadcast goes to
every worker, and an acquisition reads one column of the 201.

Coverage: SCOPE31-PARTIAL -- the trajectory preallocation, its first column,
the interpolants' options, the items and the broadcast of the acquisition
loop, the reach of the acquisition stage and the capture.
The spectrum is not checked against MATLAB here.
"""

from __future__ import annotations

import copy
import inspect
import pickle

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.interpolate import Akima1DInterpolator

from spintropy import basis, create, levelpop, react_gen, state
from spintropy.examples.microfluidics import reacting_nmr as module
from spintropy.examples.microfluidics.reacting_fid import reacting_fid

# A 7-spin stand-in for dac_reaction's 30-spin system: two one-spin reactants, two two-spin adducts
# (exo and endo) that each take both reactant spins, and a one-spin solvent -- five parts, so
# dac_reaction's five-element tau_c list applies to it unchanged
SMALL_SYS = {'isotopes': ['1H'] * 7, 'output': 'hush'}
SMALL_INTER = {
    'zeeman': {'scalar': [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]},
    'coupling': {'scalar': [[7.0 if {i, j} in ({2, 3}, {4, 5}) else 0.0 for j in range(7)] for i in range(7)]},
    'chem': {'parts': [[0], [1], [2, 3], [4, 5], [6]], 'concs': [1, 1, 1, 1, 1]},
    'r1_rates': [0.0] * 6 + [0.5],
    'r2_rates': [0.0] * 6 + [0.5],
}

# The small matching of each reaction, keyed by the product part it names
SMALL_MATCHING = {2: np.array([[0, 2], [1, 3]]), 3: np.array([[0, 4], [1, 5]])}

# The .m's initial concentrations of A, B, C and D, mol/L
A0, B0, C0, D0 = 0.6, 0.5, 0.0, 0.0
CHEM_NSTEPS = 200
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
    import matplotlib.pyplot as plt

    seen: dict = {'reactions': [], 'interpolant_options': []}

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
        seen['reactions'].append(reaction)
        small = {
            'reactants': reaction['reactants'],
            'products': reaction['products'],
            'matching': SMALL_MATCHING[reaction['products']],
        }
        return react_gen(spin_system, small)

    def serial_short_parfor(body, items, broadcast, **options):
        seen['parfor'] = {'body': body, 'items': list(items), 'broadcast': broadcast, 'options': options}
        arguments = list(broadcast)
        slot = list(inspect.signature(body).parameters)[1:].index('parameters')
        arguments[slot] = {**arguments[slot], 'nsteps': SHORT_ACQUISITION}
        return [body(item, *arguments) for item in items]

    def recording_capture(**outputs):
        seen['capture'] = outputs

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'Akima1DInterpolator', recording_interpolant)
        patch.setattr(module, 'create', small_create)
        patch.setattr(module, 'basis', small_basis)
        patch.setattr(module, 'react_gen', small_react_gen)
        patch.setattr(module, 'parfor', serial_short_parfor)
        patch.setattr(module, 'spinach_capture', recording_capture)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        try:
            module.reacting_nmr()
        finally:
            plt.close('all')

    return seen


def _broadcast(recorded, name):
    """One named element of the tuple the example handed parfor."""
    names = list(inspect.signature(reacting_fid).parameters)[1:]
    return recorded['parfor']['broadcast'][names.index(name)]


def test_each_interpolant_is_griddedinterpolants_makima_with_no_extrapolation(recorded):
    """`griddedInterpolant(chem_time_grid,chem_traj(k,:),'makima','none')` of A, B, C and D.

    The options the example passes go onto a grid where original Akima differs
    from MATLAB's values, which are the reference. Outside the grid `'none'` is
    NaN, measured on the same grid.
    """
    assert np.max(np.abs(Akima1DInterpolator(GRID, VALUES)(QUERY) - MATLAB_MAKIMA)) > 1e-3
    assert len(recorded['interpolant_options']) == 4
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
    assert len(recorded['interpolant_options']) == 4
    for options in recorded['interpolant_options']:
        interpolant = Akima1DInterpolator(GRID, VALUES, **options)
        assert interpolant(3.75) == pytest.approx(2 + 23 / 1204, rel=1e-14)
        assert interpolant(5.0) == pytest.approx(3 + 801 / 1978, rel=1e-14)


def test_the_stand_in_keeps_the_example_formalism(recorded):
    """The small system is built with dac_reaction's own basis request, so the
    `state()` calls return what they return in the real run."""
    assert recorded['bas']['formalism'] == 'sphten-liouv'
    assert sps.issparse(state(recorded['spin_system'], 'Lz', recorded['spin_system']['chem']['parts'][0]))
    assert [reaction['products'] for reaction in recorded['reactions']] == [2, 3]


def test_the_spin_trajectory_has_one_row_per_state_and_one_column_per_time(recorded):
    """`chem_traj=zeros([numel(eta) chem_nsteps+1])` -- numel of an N x 1 column is N."""
    dimension = recorded['spin_system']['bas']['basis'].shape[0]
    spin_traj = recorded['capture']['chem_traj']
    assert isinstance(spin_traj, np.ndarray)
    assert spin_traj.shape == (dimension, CHEM_NSTEPS + 1)
    assert spin_traj.dtype == complex


def test_the_first_column_is_the_concentration_weighted_initial_condition(recorded):
    """The .m's initial condition, recomputed from its own constants.

    A(0) to D(0) interpolate the first column of the concentration trajectory,
    the .m's `[0.6; 0.5; 0.0; 0.0; 18.1]`, and the polarisation factor is
    `0.5*P(1)-0.5*P(2)` of levelpop at the example's field and 300 K.
    """
    spin_system = recorded['spin_system']
    parts = spin_system['chem']['parts']
    _, P, _ = levelpop('1H', recorded['sys']['magnet'], 300)
    expected = (0.5 * P[0] - 0.5 * P[1]) * (
        A0 * state(spin_system, 'Lz', parts[0]).toarray()
        + B0 * state(spin_system, 'Lz', parts[1]).toarray()
        + C0 * state(spin_system, 'Lz', parts[2]).toarray()
        + D0 * state(spin_system, 'Lz', parts[3]).toarray()
    )
    spin_traj = recorded['capture']['chem_traj']
    np.testing.assert_allclose(spin_traj[:, [0]], expected, rtol=1e-12, atol=0.0)
    assert np.count_nonzero(expected) > 0


def test_the_chemistry_loop_fills_every_column(recorded):
    """The .m's 200 two-point Lie steps ran; no column was left at zero."""
    spin_traj = recorded['capture']['chem_traj']
    assert np.all(np.any(spin_traj != 0.0, axis=0))
    assert np.all(np.isfinite(spin_traj))


def test_the_detection_state_is_what_state_returns(recorded):
    """The .m's `Hp=state(spin_system,'L+','1H')` goes to the body as the sparse
    N x 1 column the spin trajectory's columns are compared against."""
    Hp = _broadcast(recorded, 'Hp')
    assert sps.issparse(Hp)
    assert all(Hp.shape == eta.shape for _, eta in recorded['parfor']['items'])


def test_every_acquisition_ran_and_reached_the_capture(recorded):
    """The .m's `parfor n=0:18`, nineteen FIDs, zero-filled to 16384 by its `fft(fids,16384,2)`."""
    assert [n for n, _ in recorded['parfor']['items']] == list(range(19))
    specs = recorded['capture']['specs']
    assert specs.shape == (19, 16384)
    assert np.all(np.isfinite(specs))


def test_each_acquisition_is_sent_its_second_and_the_one_column_it_starts_from(recorded):
    """`eta=chem_traj(:,chem_time_grid==n)` for `n=0:18`: every acquisition second is a point of the
    chemistry grid, and the item of acquisition n holds n and the N x 1 column of the spin trajectory
    at that point."""
    chem_time_grid = recorded['capture']['chem_time_grid']
    spin_traj = recorded['capture']['chem_traj']
    items = recorded['parfor']['items']
    assert len(items) == 19
    assert all(isinstance(item, tuple) and len(item) == 2 for item in items)
    for number, (n, eta) in enumerate(items):
        column = int(np.flatnonzero(chem_time_grid == number)[0])
        assert n == number
        assert column == 10 * number
        assert isinstance(eta, np.ndarray)
        assert eta.shape == (spin_traj.shape[0], 1)
        assert eta.tobytes() == spin_traj[:, [column]].tobytes()
    assert len({eta.tobytes() for _, eta in items}) == 19


def test_the_broadcast_holds_neither_the_trajectory_nor_its_time_grid(recorded):
    """Every worker is sent the broadcast, and no acquisition reads more of the trajectory than its
    own column: one element for each parameter the body takes after its item, none of them the
    trajectory, its grid, or an array as long as either."""
    broadcast = recorded['parfor']['broadcast']
    spin_traj = recorded['capture']['chem_traj']
    names = list(inspect.signature(reacting_fid).parameters)
    assert names[0] == 'acquisition'
    assert 'spin_traj' not in names and 'chem_time_grid' not in names
    assert len(broadcast) == len(names) - 1
    assert _broadcast(recorded, 'spin_system')['bas']['formalism'] == 'sphten-liouv'
    for element in broadcast:
        if isinstance(element, np.ndarray):
            assert CHEM_NSTEPS + 1 not in element.shape
            assert element.shape != (spin_traj.shape[0], 1)
        assert element is not spin_traj
        assert element is not recorded['capture']['chem_time_grid']


def test_an_item_is_one_column_and_not_the_trajectory(recorded):
    """Pickled, an item is one complex column and a little framing: under a hundredth of the 201 columns."""
    spin_traj = recorded['capture']['chem_traj']
    sizes = [len(pickle.dumps(item)) for item in recorded['parfor']['items']]
    assert max(sizes) < 16 * spin_traj.shape[0] + 512
    assert max(sizes) < len(pickle.dumps(spin_traj)) // 100


def test_the_captured_chem_traj_is_the_spin_trajectory(recorded):
    """The instrumented .m captures `specs`, `chem_time_grid` and `chem_traj`,
    and by then `chem_traj` names the spin trajectory, not the concentration
    trajectory the .m first gave that name."""
    capture = recorded['capture']
    assert sorted(capture) == ['chem_time_grid', 'chem_traj', 'specs']
    assert capture['chem_traj'].dtype == complex
    assert all(eta.tobytes() == capture['chem_traj'][:, [10 * n]].tobytes() for n, eta in recorded['parfor']['items'])
    assert capture['chem_traj'].shape[1] == CHEM_NSTEPS + 1
    assert capture['chem_traj'].shape[0] == recorded['spin_system']['bas']['basis'].shape[0]
