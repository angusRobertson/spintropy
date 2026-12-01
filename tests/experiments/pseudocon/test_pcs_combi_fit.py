"""Serial-versus-parallel equivalence for the pcs_combi_fit permutation loop.

Target: src/spintropy/experiments/pseudocon/pcs_combi_fit.py

The loop body ``_pcs_combi_fit_algorithm`` is the body of the `.m`'s
permutation-scoring ``parfor``; one item is one (diamagnetic, paramagnetic)
assignment pair. Its only expensive call is ``pcs2chi``, a five-parameter
BFGS fit that costs seconds per item on real data, so every test here
monkeypatches the module attribute ``pcs2chi`` with a cheap deterministic
stand-in. ``fork`` inherits the patched module object, so the stand-in is
what the workers call too.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import needs_a_pool, worker_cannot_see_a_patch

from spintropy import parfor

import spintropy.experiments.pseudocon.pcs_combi_fit as pcf

# Recording slot for the stand-ins. A forked worker gets its own copy, so
# after a parallel run this list is still empty in the parent process --
# which is how test_parallel_path_is_actually_taken proves the fork happened
_CALLS: list = []


def _fake_pcs2chi(hfcs, shifts, isotopes):
    """Cheap stand-in for pcs2chi: deterministic, and sensitive to argument order."""
    _CALLS.append((tuple(id(h) for h in hfcs), np.asarray(shifts, dtype=float).copy(), list(isotopes)))
    shifts = np.asarray(shifts, dtype=float)
    weights = np.arange(1, shifts.size + 1, dtype=float)
    err = float(np.sum(weights * shifts**2) + len(isotopes) + len(hfcs))
    return err * np.eye(3), err


def _probe_pcs2chi(hfcs, shifts, isotopes):
    """Stand-in whose score is the first shift, so the item indices can be read back out."""
    shifts = np.asarray(shifts, dtype=float)
    return np.eye(3), float(shifts[0])


def _fake_hfc2pcs(A, chi, isotope):
    """Cheap stand-in for hfc2pcs: linear in the tensors, deterministic."""
    pcs = float(np.trace(np.asarray(A, dtype=float)) + np.trace(np.asarray(chi, dtype=float)))
    return pcs, pcs * np.eye(3)


def _hfcs(n_spins: int) -> list:
    """Deterministic real symmetric 3x3 hyperfine tensors."""
    tensors = []
    for n in range(n_spins):
        base = np.arange(9, dtype=float).reshape(3, 3) + n
        tensors.append(base + base.T)
    return tensors


def _fixture() -> dict:
    """A small four-group problem with the shape of combi_fit_1, at 6 x 6 permutations."""
    spin_groups = [[0, 1], [2, 3], [4, 5], [6, 7]]
    parameters = {
        'hfcs': _hfcs(8),
        'isotopes': ['1H'] * 8,
        'spin_groups': spin_groups,
        'd_shifts': np.array([1.0, 2.0, 3.0, 4.0]),
        'p_shifts': np.array([10.0, 20.0, 30.0, 40.0]),
        'd_ambig': [[0, 1, 2]],
        'p_ambig': [[1, 2, 3]],
    }

    # Permutation tables with distinguishable first columns, so that a score
    # of the form pcs[0] identifies both subscripts uniquely
    diamag = np.array([[float(n), 2.0, 3.0, 4.0] for n in range(6)])
    paramag = np.array([[10.0 * n, 20.0, 30.0, 40.0] for n in range(6)])
    return {'parameters': parameters, 'diamag': diamag, 'paramag': paramag, 'N': 6, 'M': 6}


def _freeze(fix: dict) -> dict:
    """Snapshot every broadcast object so a write-through can be detected."""
    return {
        'diamag': fix['diamag'].copy(),
        'paramag': fix['paramag'].copy(),
        'hfcs': [h.copy() for h in fix['parameters']['hfcs']],
        'd_shifts': fix['parameters']['d_shifts'].copy(),
        'p_shifts': fix['parameters']['p_shifts'].copy(),
        'spin_groups': [list(g) for g in fix['parameters']['spin_groups']],
        'isotopes': list(fix['parameters']['isotopes']),
        'keys': sorted(fix['parameters']),
    }


def _assert_unfrozen(fix: dict, frozen: dict, path: str) -> None:
    """Assert that nothing in the broadcast tuple was written through."""
    assert np.array_equal(fix['diamag'], frozen['diamag']), f'{path}: diamag_shift_perms was mutated'
    assert np.array_equal(fix['paramag'], frozen['paramag']), f'{path}: paramag_shift_perms was mutated'
    parameters = fix['parameters']
    assert sorted(parameters) == frozen['keys'], f'{path}: a key was added to parameters'
    for n, (now, before) in enumerate(zip(parameters['hfcs'], frozen['hfcs'])):
        assert np.array_equal(now, before), f'{path}: hfcs[{n}] was mutated'
    assert np.array_equal(parameters['d_shifts'], frozen['d_shifts']), f'{path}: d_shifts was mutated'
    assert np.array_equal(parameters['p_shifts'], frozen['p_shifts']), f'{path}: p_shifts was mutated'
    assert [list(g) for g in parameters['spin_groups']] == frozen['spin_groups'], f'{path}: spin_groups mutated'
    assert list(parameters['isotopes']) == frozen['isotopes'], f'{path}: isotopes was mutated'


def _broadcast(fix: dict) -> tuple:
    """The broadcast tuple exactly as pcs_combi_fit passes it."""
    return (fix['N'], fix['diamag'], fix['paramag'], fix['parameters'])


@worker_cannot_see_a_patch
@needs_a_pool
def test_serial_and_parallel_scores_are_identical(monkeypatch):
    """serial=True and serial=False over the same items must give element-wise identical results."""
    monkeypatch.setattr(pcf, 'pcs2chi', _fake_pcs2chi)
    fix = _fixture()
    items = range(fix['N'] * fix['M'])

    _CALLS.clear()
    serial = parfor(pcf._pcs_combi_fit_algorithm, items, _broadcast(fix), serial=True)
    _CALLS.clear()
    parallel = parfor(pcf._pcs_combi_fit_algorithm, items, _broadcast(fix), serial=False)

    assert len(serial) == fix['N'] * fix['M']
    assert len(parallel) == len(serial)
    for n, (a, b) in enumerate(zip(serial, parallel)):
        assert a == b, f'item {n}: serial {a!r} != parallel {b!r}'

    # The scores must actually vary, or the comparison above proves nothing
    assert len(set(serial)) > 1


@needs_a_pool
def test_broadcast_objects_are_unchanged_on_both_paths(monkeypatch):
    """The body must not write through to a broadcast entry, on either path."""
    monkeypatch.setattr(pcf, 'pcs2chi', _fake_pcs2chi)
    fix = _fixture()
    frozen = _freeze(fix)
    items = range(fix['N'] * fix['M'])

    _CALLS.clear()
    parfor(pcf._pcs_combi_fit_algorithm, items, _broadcast(fix), serial=True)
    _assert_unfrozen(fix, frozen, 'serial')

    _CALLS.clear()
    parfor(pcf._pcs_combi_fit_algorithm, items, _broadcast(fix), serial=False)
    _assert_unfrozen(fix, frozen, 'parallel')


def test_index_disentangling_matches_matlab_ind2sub(monkeypatch):
    """n -> (d_index, p_index) must be MATLAB's ind2sub([N M],n), i.e. column-major."""
    monkeypatch.setattr(pcf, 'pcs2chi', _probe_pcs2chi)
    fix = _fixture()
    N, M = fix['N'], fix['M']

    scores = parfor(pcf._pcs_combi_fit_algorithm, range(N * M), _broadcast(fix), serial=True)

    for n in range(N * M):
        # np.unravel_index(..., order='F') is exactly MATLAB's ind2sub, 0-based
        d_index, p_index = np.unravel_index(n, (N, M), order='F')
        expected = fix['paramag'][p_index][0] - fix['diamag'][d_index][0]
        assert scores[n] == expected, f'item {n}: got {scores[n]!r}, ind2sub says {expected!r}'


def test_inner_call_receives_matlab_ordered_arguments(monkeypatch):
    """hfcs and pcs_expt must be assembled group-by-group, one shift per spin."""
    monkeypatch.setattr(pcf, 'pcs2chi', _fake_pcs2chi)
    fix = _fixture()
    parameters = fix['parameters']

    _CALLS.clear()
    parfor(pcf._pcs_combi_fit_algorithm, range(3), _broadcast(fix), serial=True)
    assert len(_CALLS) == 3

    for n, (hfc_ids, shifts, isotopes) in enumerate(_CALLS):
        d_index, p_index = np.unravel_index(n, (fix['N'], fix['M']), order='F')
        pcs = fix['paramag'][p_index] - fix['diamag'][d_index]

        # The .m walks the spin groups in order, member by member
        assert hfc_ids == tuple(id(parameters['hfcs'][s]) for g in parameters['spin_groups'] for s in g)
        assert np.array_equal(shifts, np.array([pcs[k] for k, g in enumerate(parameters['spin_groups']) for _ in g]))
        assert isotopes == parameters['isotopes']


@needs_a_pool
def test_parallel_path_is_actually_taken(monkeypatch):
    """serial=False must run the body in worker processes, not in this one."""
    monkeypatch.setattr(pcf, 'pcs2chi', _fake_pcs2chi)
    fix = _fixture()
    items = range(fix['N'] * fix['M'])

    _CALLS.clear()
    parfor(pcf._pcs_combi_fit_algorithm, items, _broadcast(fix), serial=True)
    assert len(_CALLS) == fix['N'] * fix['M'], 'the serial path must run the body in this process'

    _CALLS.clear()
    parfor(pcf._pcs_combi_fit_algorithm, items, _broadcast(fix), serial=False)
    assert _CALLS == [], 'the parallel path must run the body in forked workers, not in this process'


@worker_cannot_see_a_patch
@needs_a_pool
def test_pcs_combi_fit_end_to_end_serial_equals_parallel(monkeypatch):
    """The whole function must return the same six outputs on both paths."""
    monkeypatch.setattr(pcf, 'pcs2chi', _fake_pcs2chi)
    monkeypatch.setattr(pcf, 'hfc2pcs', _fake_hfc2pcs)

    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    fix = _fixture()
    frozen = _freeze(fix)
    _CALLS.clear()
    serial = pcf.pcs_combi_fit(fix['parameters'])
    _assert_unfrozen(fix, frozen, 'serial end-to-end')

    monkeypatch.setenv('SPINTROPY_SERIAL', '0')
    fix = _fixture()
    frozen = _freeze(fix)
    _CALLS.clear()
    parallel = pcf.pcs_combi_fit(fix['parameters'])
    _assert_unfrozen(fix, frozen, 'parallel end-to-end')

    names = ['d_shifts', 'p_shifts', 'pcs_theo', 'pcs_expt', 'chi', 'total_theo']
    for name, a, b in zip(names, serial, parallel):
        assert np.array_equal(a, b), f'{name}: serial {a!r} != parallel {b!r}'


def test_pcs_combi_fit_propagates_inner_failures(monkeypatch):
    """pcs_combi_fit.m has no try/catch: a failing pcs2chi must reach the caller."""

    def _exploding_pcs2chi(hfcs, shifts, isotopes):
        raise ValueError('inner failure')

    monkeypatch.setattr(pcf, 'pcs2chi', _exploding_pcs2chi)
    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    fix = _fixture()
    with pytest.raises(ValueError, match='inner failure'):
        pcf.pcs_combi_fit(fix['parameters'])
