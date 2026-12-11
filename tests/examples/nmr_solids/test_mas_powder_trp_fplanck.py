"""Tests for examples/nmr_solids/mas_powder_trp_fplanck.py (SCOPE31-PARTIAL).

`mas_powder_trp_fplanck.m` builds the tryptophan spin system twice, once for
each molecule of the unit cell. Both ask for zero-track elimination, and the
second alone for GPU arithmetic:

    sys.enable={'zte'};             first molecule, live
    % sys.enable={'zte','gpu'};     first molecule, a comment
    sys.enable={'zte','gpu'};       second molecule, live

The example asks where the `.m` asks. `create()` then either finds a device and
makes the GPU backend the process's, or reports that it found none and takes
`'gpu'` out of the list, so that the example runs on the CPU.

The example is `hours` tier, so it cannot run here as written. The tests run the
example's OWN text, with `create` recording what it is handed and with the
simulation after it (`basis`, `state`, `singlerot`, the apodisation and the
plot) replaced by stand-ins. The Gaussian import and the chemical shift edits
are the example's, on the real file.

Coverage: SCOPE31-PARTIAL -- which of the two spin systems asks for the GPU,
which simulation each one reaches, and what `create()` makes of the request on
a machine with no device. The spectrum is not checked.
"""

from __future__ import annotations

import copy
import sys

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import create
from spintropy.examples.nmr_solids import mas_powder_trp_fplanck as module
from spintropy.kernel.backend import backend_is_gpu

# The live `sys.enable` of each molecule in mas_powder_trp_fplanck.m
MATLAB_ENABLE = [['zte'], ['zte', 'gpu']]


@pytest.fixture(scope='module')
def recorded():
    """Run the example with create() recording its inputs and the simulation replaced."""
    import matplotlib.pyplot as plt

    seen: dict = {'creates': [], 'simulations': []}

    def recording_create(system_input, interactions):
        seen['creates'].append({'sys': copy.deepcopy(system_input), 'inter': copy.deepcopy(interactions)})
        return {'created_by_call': len(seen['creates']) - 1}

    def recording_singlerot(spin_system, pulse_sequence, parameters, assumptions):
        seen['simulations'].append(spin_system['created_by_call'])
        return np.zeros(parameters['npoints'], dtype=complex)

    def recording_capture(**outputs):
        seen['capture'] = outputs

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'create', recording_create)
        patch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
        patch.setattr(module, 'state', lambda spin_system, *spec: ('state', spin_system['created_by_call'], spec))
        patch.setattr(module, 'singlerot', recording_singlerot)
        patch.setattr(module, 'apodisation', lambda spin_system, fid, window: fid)
        patch.setattr(module, 'kfigure', lambda: None)
        patch.setattr(module, 'plot_1d', lambda spin_system, spectrum, parameters: None)
        patch.setattr(module, 'spinach_capture', recording_capture)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.mas_powder_trp_fplanck()

    return seen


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


def test_the_example_builds_one_spin_system_for_each_molecule(recorded):
    """`spin_system=create(sys,inter)` once for each molecule."""
    assert len(recorded['creates']) == len(MATLAB_ENABLE)


def test_the_first_molecule_does_not_ask_for_the_gpu(recorded):
    """The first molecule's `% sys.enable={'zte','gpu'};` is a comment, so its system asks for `'zte'` alone."""
    assert MATLAB_ENABLE[0] == ['zte']
    assert recorded['creates'][0]['sys']['enable'] == MATLAB_ENABLE[0]
    assert 'gpu' not in recorded['creates'][0]['sys']['enable']


def test_the_second_molecule_asks_for_the_gpu(recorded):
    """The second molecule's `sys.enable={'zte','gpu'};` is live, so its system asks for GPU arithmetic as well."""
    assert MATLAB_ENABLE[1] == ['zte', 'gpu']
    assert recorded['creates'][1]['sys']['enable'] == MATLAB_ENABLE[1]


def test_each_simulation_runs_on_the_spin_system_of_its_own_molecule(recorded):
    """The .m simulates each system in turn, so the request reaches the second simulation only."""
    assert recorded['simulations'] == [0, 1]


def test_the_two_molecules_differ_in_nothing_else_create_is_told(recorded):
    """Both blocks set the same magnet and the same tolerances; only `'gpu'` in `enable` separates the two `sys`."""
    first, second = (dict(call['sys']) for call in recorded['creates'])
    assert [switch for switch in second.pop('enable') if switch != 'gpu'] == first.pop('enable')
    assert _same(first, second)
    assert first['magnet'] == 9.4
    assert first['tols'] == {'inter_cutoff': 5.0, 'prox_cutoff': 4.0}


def test_with_no_device_the_second_spin_system_is_the_one_built_without_the_request(recorded, monkeypatch):
    """create() reports that no device was found and takes `'gpu'` out, as create.m does.

    What is left is, value for value and apart from the job identifier, the
    spin system the same inputs give with `'zte'` alone in `enable`. Every later
    call reads that object, so no number of a CPU run can move.
    """
    asked = recorded['creates'][1]
    assert asked['sys']['enable'] == ['zte', 'gpu']
    unasked = {**asked['sys'], 'enable': ['zte']}

    with_request = _create_with_no_device(asked['sys'], asked['inter'], monkeypatch)
    without_request = _create_with_no_device(unasked, asked['inter'], monkeypatch)
    rebuilt = _create_with_no_device(unasked, asked['inter'], monkeypatch)
    clock_fields = _clock_fields(without_request, rebuilt)

    assert with_request['sys']['enable'] == ['zte']
    assert 'gpu_info' not in with_request['sys']
    assert not backend_is_gpu()
    assert len(clock_fields) <= 1
    assert _same(_less_fields(with_request, clock_fields), _less_fields(without_request, clock_fields))


def test_the_comparison_sees_a_request_that_was_kept(recorded, monkeypatch):
    """The comparison above is not vacuous: a spin system that still asked would differ."""
    asked = recorded['creates'][1]
    built = _create_with_no_device(asked['sys'], asked['inter'], monkeypatch)
    still_asking = {**built, 'sys': {**built['sys'], 'enable': ['zte', 'gpu']}}
    assert not _same(built, still_asking)
    assert _same(built, copy.deepcopy(built))
