"""Tests for examples/dnp_sol/cross_effect_freq_scan_2.py.

cross_effect_freq_scan_2.m irradiates the two electrons with

    parameters.mw_oper=operator(spin_system,'Lx','E');

and a microwave power of parameters.mw_pwr=2*pi*100e3 rad/s. An older revision
of the .m spelled the operator

    (operator(spin_system, 'L-', 'E') + operator(spin_system, 'L+', 'E')) / 4

which is Lx/2: with the same mw_pwr it irradiates with half the microwave field
the .m uses.

The simulation is not run here. ``crystal()`` is replaced by a recorder that
returns a synthetic answer, so the plotting and the capture still run; the
spin system, its basis and every operator and state are the real functions'.
The three-spin Liouville space has 4**3 = 64 states, so the run is cheap.

Coverage: SCOPE31-PARTIAL -- the parameters the example hands to crystal(),
the microwave operator above all. The simulation itself is covered only by the
corpus run.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import dnp_freq_scan, operator, state
from spintropy.examples.dnp_sol import cross_effect_freq_scan_2 as module

# A synthetic answer: one expectation value for each of the 5e4 microwave frequencies
_ANSWER = np.linspace(-1.0, 1.0, 50000).reshape(-1, 1) * (1 - 0.5j)


@pytest.fixture(scope='module')
def example_run():
    """Run cross_effect_freq_scan_2() once with crystal() replaced; return what it handed over."""
    record: dict = {'crystal': [], 'capture': {}}

    def fake_crystal(spin_system, pulse_sequence, parameters, assumptions):
        record['crystal'].append((spin_system, pulse_sequence, dict(parameters), assumptions))
        return _ANSWER.copy()

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'crystal', fake_crystal)
    patch.setattr(module, 'spinach_capture', lambda **outputs: record['capture'].update(outputs))
    patch.setattr(module.plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    try:
        module.cross_effect_freq_scan_2()
    finally:
        plt.close('all')
        patch.undo()
    return record


def _same_sparse(first, second) -> bool:
    """Two sparse matrices of one shape with no differing element."""
    return first.shape == second.shape and (sps.csc_matrix(first) != sps.csc_matrix(second)).nnz == 0


def test_crystal_is_called_once_with_dnp_freq_scan_under_esr_assumptions(example_run):
    """answer=crystal(spin_system,@dnp_freq_scan,parameters,'esr') -- one call."""
    assert len(example_run['crystal']) == 1
    _, pulse_sequence, _, assumptions = example_run['crystal'][0]

    assert pulse_sequence is dnp_freq_scan
    assert assumptions == 'esr'


def test_the_microwave_operator_is_lx_on_the_electrons(example_run):
    """parameters.mw_oper=operator(spin_system,'Lx','E'), not Lx/2.

    Lx = (L+ + L-)/2 is an identity of the ladder operators, so the second
    comparison does not rest on how operator() spells 'Lx'. The operator
    built the old way, (L- + L+)/4, is half of it and fails both.
    """
    spin_system, _, parameters, _ = example_run['crystal'][0]
    lx_electrons = operator(spin_system, 'Lx', 'E')
    ladder_sum = operator(spin_system, 'L+', 'E') + operator(spin_system, 'L-', 'E')

    assert lx_electrons.nnz > 0
    assert _same_sparse(parameters['mw_oper'], lx_electrons)
    np.testing.assert_allclose(parameters['mw_oper'].toarray(), ladder_sum.toarray() / 2, rtol=0, atol=1e-14)


def test_the_microwave_operator_obeys_the_spin_commutation_relation(example_run):
    """[Lz, Lx] = i*Ly fixes both the axis and the scale of the microwave operator.

    The basis is complete (approximation 'none'), so the commutation
    superoperators of the electrons' total Lx, Ly and Lz obey the same Lie
    algebra as the spin operators themselves. The relation holds only for the
    operator at full scale: Lx/2 gives i*Ly/2, and Ly gives -i*Lx.
    """
    spin_system, _, parameters, _ = example_run['crystal'][0]
    microwave_operator = parameters['mw_oper'].toarray()
    zeeman_operator = parameters['ez_oper'].toarray()
    ly_electrons = operator(spin_system, 'Ly', 'E').toarray()

    commutator = zeeman_operator @ microwave_operator - microwave_operator @ zeeman_operator
    assert np.abs(ly_electrons).max() > 0
    np.testing.assert_allclose(commutator, 1j * ly_electrons, rtol=0, atol=1e-12)


def test_the_other_sequence_parameters_are_the_m_files(example_run):
    """The rest of the parameters structure, field by field, as the .m sets it."""
    spin_system, _, parameters, _ = example_run['crystal'][0]

    assert parameters['spins'] == ['E']
    assert parameters['mw_pwr'] == 2 * np.pi * 100e3
    np.testing.assert_array_equal(parameters['mw_frq'], 2 * np.pi * np.linspace(-350, 350, 50000) * 1e6)
    assert _same_sparse(parameters['coil'], state(spin_system, 'Lz', '1H'))
    assert _same_sparse(parameters['ez_oper'], operator(spin_system, 'Lz', 'E'))
    np.testing.assert_array_equal(parameters['orientation'], [0, 0, 0])
    assert parameters['method'] == 'lvn-backs'
    assert parameters['needs'] == ['aniso_eq']
    assert parameters['g_ref'] == 2.0023193


def test_the_answer_reaches_the_capture_unchanged(example_run):
    """The capture records crystal()'s answer as it was returned."""
    assert set(example_run['capture']) == {'answer'}
    np.testing.assert_array_equal(example_run['capture']['answer'], _ANSWER)
