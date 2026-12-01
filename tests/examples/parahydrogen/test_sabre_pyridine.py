"""Tests for examples/parahydrogen/sabre_pyridine.py (SCOPE31-PARTIAL).

The detection state and the read pulse, as `sabre_pyridine.m` has them:

- it detects on `state(spin_system,'L+',parameters.spins{1})` exactly as
  `state()` returns it, with no normalisation;
- it pulses with `Ly=operator(spin_system,'Ly',parameters.spins{1})` and
  `rho=step(spin_system,Ly,rho,pi/2)`.

`evolution(...,'observable')` is linear in the coil, so a normalised coil
would scale the FID, the captured `spectrum` and the plot by 1/norm(coil) and
move no line.

That norm is known without running MATLAB. Each proton's 'L+' state is
-sqrt(2)*T(1,+1) acting on the unit state, one basis coefficient of magnitude
1/sqrt(2) (`human2opspec.m`, `irr_sph_ten.m`, `ist_product_table.m`), and the
seven protons sit on distinct basis states. So norm(coil) = sqrt(7/2), and a
normalised coil would give MATLAB's spectrum times sqrt(2/7), about 0.5345.

The example is `minutes` tier and on the high-memory list: seven spins, full
sphten-liouv basis of 4^7 = 16384 states, and a 1024-step field lift. Nothing
here propagates. `evolution` and `step` are replaced by recorders that return
the state they are given, and the `'observable'` evolution raises once it has
the coil. `decouple` is replaced by a recorder that returns its inputs: the
three real calls take nearly all of the run, in the LIL row and column
zeroing, and neither the coil nor the pulse depends on them. `create`,
`basis`, `hamiltonian`, `singlet`, `state` and `operator` run for real.

Coverage: the detection state and the pi/2 pulse generator. The spectrum is not
checked here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import operator, state
from spintropy.examples.parahydrogen import sabre_pyridine as module

PROTONS = 7


class _Captured(Exception):
    """Raised by the stand-in evolution() once the detection call is recorded."""


@pytest.fixture(scope='module')
def detection():
    """The spin system, coil and read pulse of the example's detection step, with nothing propagated."""

    box = {}

    def recording_step(spin_system, L, rho, time_step):
        box['last_step'] = (L, time_step)
        return rho

    def recording_decouple(spin_system, L, rho, spins):
        box.setdefault('decoupled', []).append(list(spins))
        return L, rho

    def recording_evolution(spin_system, L, coil, rho, timestep, nsteps, output):
        if output != 'observable':
            return rho
        box['spin_system'] = spin_system
        box['coil'] = coil
        box['pulse'] = box['last_step']
        raise _Captured()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, 'step', recording_step)
        mp.setattr(module, 'evolution', recording_evolution)
        mp.setattr(module, 'decouple', recording_decouple)
        with pytest.raises(_Captured):
            module.sabre_pyridine()

    return box


def _dense(array):
    """A dense copy of a sparse or dense array."""

    return array.toarray() if sps.issparse(array) else np.asarray(array)


def test_the_coil_is_the_unnormalised_l_plus_state(detection):
    """`coil=state(spin_system,'L+',parameters.spins{1});` and nothing after it, as in sabre_pyridine.m.

    A coil divided by its 2-norm fails this comparison by the factor sqrt(2/7).
    """

    expected = _dense(state(detection['spin_system'], 'L+', '1H'))
    np.testing.assert_array_equal(_dense(detection['coil']), expected)


def test_the_coil_norm_is_sqrt_seven_halves(detection):
    """One coefficient of magnitude 1/sqrt(2) per proton, on seven distinct basis states.

    Derived from the .m chain, not from state(): a normalised coil has norm 1,
    the unnormalised one sqrt(7/2) = 1.8708...
    """

    coil = _dense(detection['coil']).ravel()

    assert np.count_nonzero(coil) == PROTONS
    np.testing.assert_allclose(np.abs(coil[coil != 0]), np.full(PROTONS, 1 / np.sqrt(2)), rtol=1e-14, atol=0)
    np.testing.assert_allclose(np.linalg.norm(coil), np.sqrt(PROTONS / 2), rtol=1e-14, atol=0)


def test_the_read_pulse_is_ly_through_a_right_angle(detection):
    """`rho=step(spin_system,Ly,rho,pi/2)` with `Ly=operator(...,'Ly','1H')`, as in sabre_pyridine.m.

    `(Lp-Lp')/2i`, built from 'L+', is the same superoperator in an orthonormal
    basis, so this pins the `.m`'s notation rather than a value.
    """

    generator, time_step = detection['pulse']
    expected = operator(detection['spin_system'], 'Ly', '1H')

    assert time_step == np.pi / 2
    assert generator.shape == expected.shape == (4**PROTONS, 4**PROTONS)
    difference = sps.csr_matrix(generator) - sps.csr_matrix(expected)
    assert abs(difference).max() <= 1e-14


def test_the_parahydrogen_pair_is_decoupled_three_times(detection):
    """`decouple(...,[6 7])` three times, as sabre_pyridine.m calls it: spins [5, 6] here.

    Pins the calls the stand-in replaced, so that stubbing them cannot hide a
    wrong spin pair.
    """

    assert detection['decoupled'] == [[5, 6], [5, 6], [5, 6]]
