"""Tests for examples/fundamentals/fp_powder_signal.py.

The module is the pulse sequence that mas_fplanck_powder hands to singlerot for its
Fokker-Planck route, kept in a file of its own so that parfor() can pickle it by name.
It adds the RF operator on every rotor collocation point, propagates the initial state
for one rotor period with the exponential of the generator, and returns the projection
on the coil divided by the reference norm.

What each check fails on:

- **A diagonal generator gives the exponential of its diagonal.** With the RF amplitude
  zero, exp(-i*diag(g)*T) is diag(exp(-i*g*T)), so the signal is a sum of phases that
  does not come from the port. A dropped minus sign, a missing duration, a coil that is
  not conjugated or a missing normalisation each give another number.
- **The RF term is added on every rotor point, and it turns the state about x.** On a
  one-spin Zeeman-Liouville system with a zero generator and the Lx superoperator as the
  RF operator, Lz turned through rf_amp*T about x keeps cos(rf_amp*T) of itself, whichever
  of the three rotor points it starts on.
- **A generator in any form singlerot can hand over gives one answer**: sparse, a dense
  array, and the np.matrix that a dense array plus a sparse matrix makes.
- **The answer is a scalar**, which singlerot weights and sums, and the caller's
  parameters are not written.
- **The function pickles by name**, which is why the file exists.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, operator, state
from spintropy.examples.fundamentals.fp_powder_signal import fp_powder_signal

# Rotor period and RF amplitude of the example: 10 kHz spinning, 3.5 kHz nutation
DURATION = 1e-4
RF_AMP = 2 * np.pi * 3500


def parameters_for(spc_dim, rf_amp, rf_op, rho0, coil, ref_norm):
    """The fields the function reads, as singlerot hands them over."""
    return {
        'spc_dim': spc_dim,
        'rf_amp': rf_amp,
        'rf_op': rf_op,
        'rho0': rho0,
        'coil': coil,
        'ref_norm': ref_norm,
        'duration': DURATION,
    }


@pytest.fixture(scope='module')
def spin_half():
    """One 13C spin in Zeeman-Liouville space."""
    sys = {'magnet': 9.4, 'isotopes': ['13C'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [0.0]}}
    bas = {'formalism': 'zeeman-liouv', 'approximation': 'none'}
    return basis(create(sys, inter), bas)


def test_a_diagonal_generator_gives_the_exponential_of_its_diagonal():
    """With no RF the signal is sum(conj(coil)*exp(-i*g*T)*rho0)/ref_norm."""
    g = np.array([1.5e4, -2.0e4, 7.0e3, 0.0])
    rho0 = sps.csc_matrix(np.array([[1.0], [0.5 - 0.25j], [0.0], [2.0]]))
    coil = sps.csc_matrix(np.array([[0.3 + 0.2j], [1.0], [4.0], [-1.0 + 0.5j]]))
    parameters = parameters_for(1, 0.0, sps.csc_matrix((4, 4)), rho0, coil, 2.5)

    signal = fp_powder_signal(None, parameters, sps.diags(g, format='csc'), None, None)

    expected = np.sum(np.conj(coil.toarray().ravel()) * np.exp(-1j * g * DURATION) * rho0.toarray().ravel()) / 2.5
    assert signal == pytest.approx(expected, rel=1e-13, abs=1e-15)


@pytest.mark.parametrize('start_point', [0, 1, 2])
def test_the_rf_term_turns_lz_about_x_on_every_rotor_point(spin_half, start_point):
    """Lz keeps cos(rf_amp*T) of itself; the coil sums the three rotor points."""
    spc_dim = 3
    lz = state(spin_half, 'Lz', '13C')
    space_part = np.zeros((spc_dim, 1))
    space_part[start_point] = 1
    rho0 = sps.kron(sps.csc_matrix(space_part), lz, format='csc')
    coil = sps.kron(sps.csc_matrix(np.ones((spc_dim, 1))), lz, format='csc')
    ref_norm = (lz.conj().T @ lz)[0, 0]
    rf_op = operator(spin_half, 'Lx', '13C')
    generator = sps.csc_matrix((spc_dim * lz.shape[0], spc_dim * lz.shape[0]), dtype=complex)
    parameters = parameters_for(spc_dim, RF_AMP, rf_op, rho0, coil, ref_norm)

    signal = fp_powder_signal(spin_half, parameters, generator, None, None)

    assert signal == pytest.approx(np.cos(RF_AMP * DURATION), rel=1e-12, abs=1e-14)


@pytest.mark.filterwarnings('ignore:the matrix subclass is not the recommended way:PendingDeprecationWarning')
def test_every_form_of_the_generator_gives_one_answer(spin_half):
    """Sparse, dense and np.matrix generators: the same signal."""
    spc_dim = 2
    lp = state(spin_half, 'L+', '13C')
    rho0 = sps.kron(sps.csc_matrix(np.ones((spc_dim, 1)) / spc_dim), lp, format='csc')
    coil = sps.kron(sps.csc_matrix(np.ones((spc_dim, 1))), lp, format='csc')
    rf_op = operator(spin_half, 'Lx', '13C')
    rng = np.random.default_rng(3)
    dense = rng.standard_normal((8, 8)) * 1e4
    dense = dense + dense.T
    parameters = parameters_for(spc_dim, RF_AMP, rf_op, rho0, coil, 1.0)

    answers = [
        fp_powder_signal(spin_half, parameters, generator, None, None)
        for generator in (sps.csc_matrix(dense), dense, np.asmatrix(dense))
    ]

    assert answers[1] == pytest.approx(answers[0], rel=1e-14, abs=1e-15)
    assert answers[2] == pytest.approx(answers[0], rel=1e-14, abs=1e-15)


def test_the_answer_is_a_scalar_and_the_parameters_are_not_written(spin_half):
    """singlerot sums weighted answers, so a 1 by 1 array would change its shape."""
    lp = state(spin_half, 'L+', '13C')
    parameters = parameters_for(1, RF_AMP, operator(spin_half, 'Lx', '13C'), lp, lp, 1.0)
    before = dict(parameters)

    signal = fp_powder_signal(spin_half, parameters, sps.csc_matrix((4, 4)), None, None)

    assert np.ndim(signal) == 0
    assert parameters.keys() == before.keys()
    assert all(parameters[key] is before[key] for key in before)


def test_the_function_pickles_by_name():
    """parfor() pickles the pulse sequence that singlerot hands it."""
    assert pickle.loads(pickle.dumps(fp_powder_signal)) is fp_powder_signal
