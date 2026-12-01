"""Tests for examples/dnp_sol/solid_effect_freq_scan_2.py.

solid_effect_freq_scan_2.m builds its two-channel detection state as

    parameters.coil=[state(spin_system,'Lz','1H')...
                     state(spin_system,'Lz','15N')];

which is MATLAB horizontal concatenation of two N x 1 sparse columns: an N x 2
sparse matrix. powder.m hands it unchanged to dnp_freq_scan.m, which sizes the
answer from size(parameters.coil,2) and fills one row per microwave frequency
with dnp(n,:)=parameters.coil'*(-1i*L_curr\\b).

``np.column_stack`` of the two ``scipy.sparse`` states is not that: numpy
wraps each sparse matrix as a 0-d object, so the result is a (1, 2) object
array, and dnp_freq_scan's contraction raises a matmul core-dimension
ValueError at the first powder orientation. The example is in the hours tier
and has never been run in Python.

The simulation is not run here. The example is run with two stand-ins, and the
real ``state()`` and ``operator()``:

- ``powder()`` records what it is handed and returns a synthetic 200 x 2
  answer, so the plotting and the capture still run;
- ``basis()`` is the real function called with ``inter_level`` 2 in place of
  4. The basis drops from 3571 states to 211; concatenating two columns does
  not depend on how long they are.

Coverage: SCOPE31-PARTIAL -- the coil, the microwave operators and the grid
the example hands to powder(). The simulation itself is covered only by the
corpus run.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, dnp_freq_scan, operator, state
from spintropy.examples.dnp_sol import solid_effect_freq_scan_2 as module

# A synthetic answer: 200 microwave frequencies by 2 coils
_ANSWER = np.arange(400, dtype=float).reshape(200, 2) * (1 - 0.25j)


def _cheap_basis(spin_system, bas):
    """The real basis(), at inter_level 2 instead of the example's 4."""
    return basis(spin_system, {**bas, 'inter_level': 2})


@pytest.fixture(scope='module')
def example_run():
    """Run solid_effect_freq_scan_2() once with powder() replaced; return what it handed over."""
    record: dict = {'states': [], 'powder': [], 'capture': {}}

    def spy_state(*args):
        rho = state(*args)
        record['states'].append((args[1:], rho))
        return rho

    def fake_powder(spin_system, pulse_sequence, parameters, assumptions):
        record['powder'].append((spin_system, pulse_sequence, parameters, assumptions))
        return _ANSWER.copy()

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'basis', _cheap_basis)
    patch.setattr(module, 'state', spy_state)
    patch.setattr(module, 'powder', fake_powder)
    patch.setattr(module, 'spinach_capture', lambda **outputs: record['capture'].update(outputs))
    plt.close('all')
    try:
        module.solid_effect_freq_scan_2()
    finally:
        plt.close('all')
        patch.undo()
    return record


def test_powder_is_called_once_with_dnp_freq_scan_on_the_grid(example_run):
    """Grid 'rep_2ang_100pts_sph' and powder(...,@dnp_freq_scan,...,'esr'), as the .m calls it."""
    assert len(example_run['powder']) == 1
    _, pulse_sequence, parameters, assumptions = example_run['powder'][0]

    assert pulse_sequence is dnp_freq_scan
    assert assumptions == 'esr'
    assert parameters['grid'] == 'rep_2ang_100pts_sph'


def test_the_coil_is_the_n_by_2_sparse_concatenation_of_the_two_states(example_run):
    """[state(...,'Lz','1H') state(...,'Lz','15N')] is an N x 2 sparse matrix, one state per column."""
    spin_system, _, parameters, _ = example_run['powder'][0]
    coil = parameters['coil']
    dim = spin_system['bas']['basis'].shape[0]

    assert [args for args, _ in example_run['states']] == [('Lz', '1H'), ('Lz', '15N')]
    assert sps.issparse(coil), type(coil)
    assert coil.shape == (dim, 2)
    for k, (_, column) in enumerate(example_run['states']):
        assert column.shape == (dim, 1)
        assert (sps.csc_matrix(coil[:, [k]]) != column).nnz == 0


def test_the_coil_contracts_to_one_expectation_value_per_channel(example_run):
    """In dnp_freq_scan.m, dnp(n,:)=parameters.coil'*(-1i*L_curr\\b) is a 2-vector.

    The Python solve returns a 1-D array (spla.spsolve), so the contraction is
    taken against a 1-D vector, and each entry must equal the overlap of that
    column's state with it.
    """
    spin_system, _, parameters, _ = example_run['powder'][0]
    coil = parameters['coil']
    dim = spin_system['bas']['basis'].shape[0]
    rng = np.random.default_rng(59)
    rho_ss = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)

    observables = np.asarray(coil.conj().T @ rho_ss)

    expected = [(column.conj().T @ rho_ss).item() for _, column in example_run['states']]
    assert observables.shape == (2,)
    np.testing.assert_allclose(observables, expected, rtol=1e-12, atol=0)


def test_the_microwave_operators_are_lx_and_lz_on_the_electron(example_run):
    """mw_oper=operator(...,'Lx','E'); ez_oper=operator(...,'Lz','E'), as the .m builds them."""
    spin_system, _, parameters, _ = example_run['powder'][0]

    assert (parameters['mw_oper'] != operator(spin_system, 'Lx', 'E')).nnz == 0
    assert (parameters['ez_oper'] != operator(spin_system, 'Lz', 'E')).nnz == 0


def test_the_answer_reaches_the_capture_unchanged(example_run):
    """The four panels plot columns of answer; the capture must receive the 200 x 2 answer."""
    np.testing.assert_array_equal(example_run['capture']['answer'], _ANSWER)
