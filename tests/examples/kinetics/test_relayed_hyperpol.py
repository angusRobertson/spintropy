"""Tests for examples/kinetics/relayed_hyperpol.py.

relayed_hyperpol.m detects on two channels at once:

    result=evolution(spin_system,L,[HZ_aliph HZ_alpha],...
                     rho,dt,nsteps,'multichannel');

``[HZ_aliph HZ_alpha]`` is MATLAB horizontal concatenation of two N x 1 sparse
columns, an N x 2 sparse coil, and evolution.m's 'multichannel' branch returns
size(coil,2) x (nsteps+1), here 2 x 129. The .m then draws it with
plot(time_axis,real(result)): the length of time_axis matches the second
dimension of the 2 x 129 matrix, so MATLAB draws its two ROWS, one curve per
channel, in the legend's order.

Two hazards stand between the Python and that behaviour:

- ``np.column_stack([HZ_aliph, HZ_alpha])`` does not build that coil. numpy
  wraps each ``scipy.sparse`` state as a 0-d object, so the result is a (1, 2)
  object array, which evolution() accepts and then fails on;
- ``plt.plot(time_axis, np.real(result))`` hands matplotlib a (129,)
  axis and a (2, 129) array. matplotlib draws COLUMNS and wants the first
  dimensions to agree, so it raises ValueError.

The example is not in the seconds tier (it takes more than 150 s), and
hamiltonian() and evolution() both run parfor, so the simulation is not run
here. The example runs with the real ``create()``, ``assume()`` and ``state()``
and these stand-ins:

- ``basis()`` is the real function called with ``prox_level`` 1 in place of 3,
  which takes the basis from 3736 states to 91; the coil and the plot do not
  depend on the basis size;
- ``hamiltonian()``, ``relaxation()`` and ``kinetics()`` return zero matrices
  of the right dimension, and ``equilibrium()`` returns a real Lz state;
- ``evolution()`` records its arguments and returns a synthetic 2 x 129
  complex result, the shape evolution.m's 'multichannel' branch returns for
  one initial state.

Coverage: SCOPE31-PARTIAL -- the coil handed to evolution(), the plot and the
capture. The simulation itself is covered only by the corpus run.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, state
from spintropy.examples.kinetics import relayed_hyperpol as module

# The example's timing: dt=0.125; nsteps=128
_DT = 0.125
_NSTEPS = 128

# A synthetic two-channel result, channels by time points
_TIME = np.linspace(0, _NSTEPS * _DT, _NSTEPS + 1)
_RESULT = np.vstack([1.0 - np.exp(-_TIME / 4.0), 0.5 * np.exp(-_TIME / 8.0)]) * (1 + 0.1j)


def _cheap_basis(spin_system, bas):
    """The real basis(), at prox_level 1 instead of the example's 3."""
    return basis(spin_system, {**bas, 'prox_level': 1})


def _zero_superoperator(spin_system):
    """A zero matrix of the basis dimension, standing in for an expensive superoperator."""
    dim = spin_system['bas']['basis'].shape[0]
    return sps.csc_matrix((dim, dim), dtype=complex)


@pytest.fixture(scope='module')
def example_run():
    """Run relayed_hyperpol() once with the simulation replaced; return what it handed over and drew."""
    record: dict = {'states': [], 'evolution': [], 'capture': {}, 'error': None, 'axes': []}

    def spy_state(*args):
        rho = state(*args)
        record['states'].append((args[1:], rho))
        return rho

    def fake_evolution(spin_system, L, coil, rho, timestep, nsteps, output):
        record['evolution'].append({'coil': coil, 'rho': rho, 'timestep': timestep, 'nsteps': nsteps, 'output': output})
        return _RESULT.copy()

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'basis', _cheap_basis)
    patch.setattr(module, 'state', spy_state)
    patch.setattr(module, 'hamiltonian', lambda spin_system: (_zero_superoperator(spin_system), None))
    patch.setattr(module, 'relaxation', _zero_superoperator)
    patch.setattr(module, 'kinetics', _zero_superoperator)
    patch.setattr(module, 'equilibrium', lambda spin_system: 1e-5 * state(spin_system, 'Lz', 'all'))
    patch.setattr(module, 'evolution', fake_evolution)
    patch.setattr(module, 'spinach_capture', lambda **outputs: record['capture'].update(outputs))
    plt.close('all')
    try:
        module.relayed_hyperpol()
    except Exception as error:
        record['error'] = error
    finally:
        for number in plt.get_fignums():
            for ax in plt.figure(number).get_axes():
                legend = ax.get_legend()
                record['axes'].append(
                    {
                        'lines': [(line.get_xdata(), line.get_ydata()) for line in ax.get_lines()],
                        'legend': [] if legend is None else [text.get_text() for text in legend.get_texts()],
                    }
                )
        plt.close('all')
        patch.undo()
    return record


def test_evolution_is_asked_for_a_multichannel_trajectory(example_run):
    """The .m's evolution(spin_system,L,coil,rho,dt,nsteps,'multichannel'), dt=0.125, nsteps=128."""
    assert len(example_run['evolution']) == 1
    call = example_run['evolution'][0]

    assert call['output'] == 'multichannel'
    assert call['timestep'] == _DT
    assert call['nsteps'] == _NSTEPS


def test_the_coil_is_the_n_by_2_sparse_concatenation_of_the_two_states(example_run):
    """[HZ_aliph HZ_alpha] is an N x 2 sparse matrix: CH3 protons in column 1, H-alpha in column 2."""
    coil = example_run['evolution'][0]['coil']
    states = dict((repr(args), column) for args, column in example_run['states'])
    hz_aliph = states[repr(('Lz', [5, 6, 7]))]
    hz_alpha = states[repr(('Lz', 4))]
    dim = hz_aliph.shape[0]

    assert sps.issparse(coil), type(coil)
    assert coil.shape == (dim, 2)
    assert (sps.csc_matrix(coil[:, [0]]) != hz_aliph).nnz == 0
    assert (sps.csc_matrix(coil[:, [1]]) != hz_alpha).nnz == 0


def test_the_coil_contracts_to_one_expectation_value_per_channel(example_run):
    """evolution.m's multichannel step, answer_loc(:,n,:)=coil_loc'*rho_loc, gives one value per channel."""
    call = example_run['evolution'][0]
    coil = call['coil']
    rho = call['rho']

    observables = coil.conj().T @ rho

    columns = [column for args, column in example_run['states'] if args[1] != list(range(10, 20))]
    expected = [(column.conj().T @ rho).toarray().item() for column in columns]
    assert observables.shape == (2, 1)
    np.testing.assert_allclose(observables.toarray().ravel(), expected, rtol=1e-12, atol=0)


def test_the_plot_draws_one_curve_per_channel_against_time(example_run):
    """The .m's plot(time_axis,real(result)) draws the two ROWS of the 2 x 129 result."""
    assert example_run['error'] is None, repr(example_run['error'])
    assert len(example_run['axes']) == 1
    axes = example_run['axes'][0]

    assert len(axes['lines']) == 2
    for k, (xdata, ydata) in enumerate(axes['lines']):
        np.testing.assert_array_equal(xdata, _TIME)
        np.testing.assert_array_equal(ydata, np.real(_RESULT[k]))
    assert axes['legend'] == [r'CH$_{3}$', r'H$_{\alpha}$']


def test_the_capture_receives_the_time_axis_and_the_channels_by_time_result(example_run):
    """The capture follows the plot; it must see time_axis (129,) and result (2, 129)."""
    assert example_run['error'] is None, repr(example_run['error'])

    np.testing.assert_array_equal(example_run['capture']['time_axis'], _TIME)
    np.testing.assert_array_equal(example_run['capture']['result'], _RESULT)
