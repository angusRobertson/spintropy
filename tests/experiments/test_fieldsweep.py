"""
The grid load of fieldsweep, and what its triangle loop hands the pool.

fieldsweep.m builds each convex hull triangle in the client, as
`triangle=eigensets([a b c])`, and submits it with the spin system, the
parameters and the five operators. The triangle tests below run a rhombic
electron over two icosahedral grids, of 12 and of 42 vertices, and check that
each loop item is one triangle's three vertex eigensets, that nothing of the
eigenset list or of the hull rides in the broadcast, that what every worker is
sent is the same size on both grids, and that the spectrum is the sum of
voitlander() over the triangles, taken in a plain loop.

Target: src/spintropy/experiments/fieldsweep.py
"""

from __future__ import annotations

import operator as python_operator
import os
import pickle

import numpy as np
import pytest
import scipy.io

from spintropy import basis, create, matload, voitlander
from spintropy.experiments import fieldsweep as fieldsweep_module


class _GridLoaded(Exception):
    """Stops the experiment at its grid load."""


def test_the_grid_is_loaded_through_matload_as_float64_columns(monkeypatch, tmp_path):
    """The grid columns are doubles, as MATLAB's load returns them, and keep the stored values."""
    loaded = []

    def recording_matload(path):
        loaded.append((path, matload(path)))
        raise _GridLoaded

    monkeypatch.setattr(fieldsweep_module, 'matload', recording_matload)
    monkeypatch.setattr(fieldsweep_module, '_grumble', lambda spin_system, parameters: None)
    sys_spec = {
        'magnet': 0.33,
        'isotopes': ['E'],
        'output': 'hush',
        'disable': ['hygiene'],
        'parallel': ['processes', 1],
        'parprops': [],
        'scratch': str(tmp_path),
        'enable': [],
    }
    inter = {'zeeman': {'matrix': [np.diag([2.0, 2.0, 2.2])]}}
    spin_system = basis(create(sys_spec, inter), {'formalism': 'zeeman-hilb', 'approximation': 'none'})

    with pytest.raises(_GridLoaded):
        fieldsweep_module.fieldsweep(
            spin_system,
            {'grid': 'leb_2ang_rank_11', 'window': [0.3, 0.4], 'npoints': 64, 'spins': ['E'], 'mw_freq': 9.5e9},
        )

    path, grid = loaded[0]
    assert os.path.basename(path).startswith('leb_2ang_rank_11')
    for column in ('alphas', 'betas', 'gammas', 'weights'):
        assert grid[column].dtype == np.float64
    assert np.array_equal(grid['alphas'], scipy.io.loadmat(path)['alphas'])


# --------------------------------------------------------------------------
# fieldsweep.m hands each task its own triangle: three vertex eigensets, never the whole list
# --------------------------------------------------------------------------

# Two icosahedral grids whose names are equally long, so that the parameters pickle to the same size
SMALL_GRID = 'icos_2ang_12pts'
LARGE_GRID = 'icos_2ang_42pts'

# The seven keys of an eigenset once fieldsweep has filled in its coordinates
EIGENSET_KEYS = {'xyz', 'tf', 'tm', 'tw', 'pd', 'ti', 'tj'}


def _recorded_sweep(grid):
    """Run fieldsweep on a rhombic electron, keeping the hull and what each of its two loops is called with."""

    # An electron whose g-tensor has three different principal values, at the one Tesla fieldsweep asks for
    sys_spec = {'magnet': 1, 'isotopes': ['E'], 'output': 'hush'}
    inter = {'zeeman': {'matrix': [np.diag([2.00, 2.02, 2.04])]}}
    spin_system = basis(create(sys_spec, inter), {'formalism': 'zeeman-hilb', 'approximation': 'none'})

    # A sweep across the whole powder pattern, with a tolerance no triangle recurses at
    parameters = {
        'spins': ['E'],
        'grid': grid,
        'mw_freq': 9.5e9,
        'fwhm': 1e-3,
        'int_tol': 1e9,
        'tm_tol': 0,
        'window': [0.3300, 0.3385],
        'npoints': 18,
        'rspt_order': np.inf,
    }

    # Forward each loop to the real one and keep its arguments and what it returned
    real_parfor = fieldsweep_module.parfor
    calls = []

    def recording_parfor(body, items, broadcast=(), **options):
        items = list(items)
        result = real_parfor(body, items, broadcast, **options)
        calls.append({'body': body, 'items': items, 'broadcast': broadcast, 'options': options, 'result': result})
        return result

    # Keep the convex hull the experiment computes
    real_get_hull = fieldsweep_module.get_hull
    hulls = []

    def recording_get_hull(betas, gammas):
        answer = real_get_hull(betas, gammas)
        hulls.append(answer[0])
        return answer

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(fieldsweep_module, 'parfor', recording_parfor)
        patcher.setattr(fieldsweep_module, 'get_hull', recording_get_hull)
        spec = fieldsweep_module.fieldsweep(spin_system, parameters)

    # One hull, one vertex loop and one triangle loop
    assert len(hulls) == 1 and len(calls) == 2
    return {
        'spin_system': spin_system,
        'spec': spec,
        'hull': hulls[0],
        'eigensets': calls[0]['result'],
        'triangle_call': calls[1],
    }


@pytest.fixture(scope='module')
def small_sweep():
    """The sweep over the 12-vertex grid: 20 triangles."""
    return _recorded_sweep(SMALL_GRID)


@pytest.fixture(scope='module')
def large_sweep():
    """The sweep over the 42-vertex grid: 80 triangles."""
    return _recorded_sweep(LARGE_GRID)


def _apart_from_the_spin_system(sweep):
    """The broadcast of the triangle loop without the spin system, which is pickled apart."""
    return [element for element in sweep['triangle_call']['broadcast'] if element is not sweep['spin_system']]


@pytest.mark.parametrize('sweep_name, nvertices', [('small_sweep', 12), ('large_sweep', 42)])
def test_each_triangle_is_an_item_holding_its_three_vertex_eigensets(request, sweep_name, nvertices):
    """One item per hull row: the eigensets of that row's three vertices, the very objects, in the row's order."""
    sweep = request.getfixturevalue(sweep_name)
    hull, eigensets, call = sweep['hull'], sweep['eigensets'], sweep['triangle_call']

    # A closed triangulation of V vertices has 2V-4 triangles
    assert len(eigensets) == nvertices
    assert hull.shape == (2 * nvertices - 4, 3)
    assert call['body'] is fieldsweep_module._fieldsweep_triangle
    assert len(call['items']) == hull.shape[0]

    # Each item is its own row's three eigensets and nothing else
    for row, item in zip(hull, call['items'], strict=True):
        assert isinstance(item, list) and len(item) == 3
        for vertex, eigenset in zip(row, item, strict=True):
            assert eigenset is eigensets[vertex]
            assert set(eigenset) == EIGENSET_KEYS

    # The fold is the sum of the .m, with no accumulator to start from
    assert call['options'] == {'reduction': python_operator.add}


@pytest.mark.parametrize('sweep_name', ['small_sweep', 'large_sweep'])
def test_the_triangle_broadcast_holds_no_eigenset_and_no_hull(request, sweep_name):
    """Every worker is sent the broadcast: the spin system, the parameters and the five operators, as the .m's task."""
    sweep = request.getfixturevalue(sweep_name)
    broadcast = sweep['triangle_call']['broadcast']

    # Seven elements, led by the spin system and the localised parameters with the two fields fieldsweep adds
    assert len(broadcast) == 7
    assert broadcast[0] is sweep['spin_system']
    assert isinstance(broadcast[1], dict) and {'b_axis', 'pp_tol', 'int_tol'} <= set(broadcast[1])

    # Neither the hull nor the eigenset list is an element
    assert all(element is not sweep['hull'] for element in broadcast)
    assert all(element is not sweep['eigensets'] for element in broadcast)

    # No eigenset is an element or sits inside a list or a dictionary that is one
    eigenset_ids = {id(eigenset) for eigenset in sweep['eigensets']}
    for element in broadcast:
        assert id(element) not in eigenset_ids
        if isinstance(element, (list, tuple)):
            assert all(id(member) not in eigenset_ids for member in element)
        if isinstance(element, dict):
            assert all(id(member) not in eigenset_ids for member in element.values())


def test_what_every_worker_is_sent_does_not_grow_with_the_grid(small_sweep, large_sweep):
    """Pickled apart from the spin system, the broadcast is byte for byte as long on 80 triangles as on 20."""
    small_bytes = len(pickle.dumps(_apart_from_the_spin_system(small_sweep)))
    large_bytes = len(pickle.dumps(_apart_from_the_spin_system(large_sweep)))
    assert small_bytes == large_bytes

    # What grows with the grid travels in the items: four times the triangles
    assert len(large_sweep['triangle_call']['items']) == 4 * len(small_sweep['triangle_call']['items'])
    small_items = sum(len(pickle.dumps(item)) for item in small_sweep['triangle_call']['items'])
    large_items = sum(len(pickle.dumps(item)) for item in large_sweep['triangle_call']['items'])
    assert large_items > 3 * small_items


def test_one_triangle_is_the_integrator_on_its_three_eigensets(small_sweep):
    """The body, called on one item, is voitlander() on that triangle, and the broadcast parameters stay as given."""
    call = small_sweep['triangle_call']
    spin_system, parameters, Ic, Iz, Qc, Qz, Hmw = call['broadcast']
    held_before = dict(parameters)
    triangle = call['items'][7]

    # The integrator, called directly on the broadcast parameters
    reference = voitlander(spin_system, parameters, triangle, Ic, Iz, Qc, Qz, Hmw)
    answer = fieldsweep_module._fieldsweep_triangle(triangle, *call['broadcast'])
    assert np.array_equal(answer, reference)
    assert np.any(reference != 0)

    # Neither call added a key to the dictionary or put another object under one
    assert list(parameters) == list(held_before)
    assert all(parameters[key] is held_before[key] for key in held_before)


def test_the_spectrum_is_the_sum_of_the_integrator_over_the_hull_rows(small_sweep):
    """fieldsweep.m: spec=sum(fetchOutputs(spec),1) over voitlander() of eigensets([a b c]), one hull row at a time."""
    hull, eigensets = small_sweep['hull'], small_sweep['eigensets']
    spin_system, parameters, Ic, Iz, Qc, Qz, Hmw = small_sweep['triangle_call']['broadcast']

    # A plain loop over the rows, adding in row order
    total = None
    for a, b, c in hull:
        triangle = [eigensets[a], eigensets[b], eigensets[c]]
        cell = voitlander(spin_system, parameters, triangle, Ic, Iz, Qc, Qz, Hmw)
        total = cell if total is None else total + cell

    # The same operands in the same order: the same bits
    assert total.shape == (18,)
    assert np.array_equal(small_sweep['spec'], total)
    assert np.array_equal(small_sweep['triangle_call']['result'], total)
