"""Tests for experiments/imaging/press_2d.py.

**Every entry Spinach accepts runs to the end of the function.** Spinach's grumbler
asks only ``isnumeric``/``isreal`` and ``isvector`` or ``isscalar`` of each
``rf_frq_list``, ``rf_amp_list``, ``rf_dur_list``, ``rf_phi`` and ``max_rank`` entry,
which a double scalar satisfies, and Spinach's example passes scalar cells
(``rf_phi={pi/2 pi/2}``, ``max_rank={3 3}``). The Python example passes the same
values as lists of plain floats and ints, and ``shaped_pulse_af`` downstream needs
``rf_phi`` and ``max_rank`` to be scalars.

The ground truth is an identity. With no background (no offset, relaxation,
diffusion or flow), ``ss_grad_amp = [0, 0]`` and ``sp_grad_amp = 0``, the
rephasing and crusher gradients are the identity, and every slice of both pulses
is an on-resonance rotation about the same axis. The 90-degree pulse turns Lz by
``theta1 = sum(a1*d1)`` and the 180-degree pulse by ``theta2 = sum(2*a2*d2)``,
because press_2d doubles the second pulse's amplitudes. Rotations about one axis add,
so the acquired signal is flat in time and equal to ``sin(theta1+theta2)`` times
the signal of a lone 90-degree pulse, whatever the rotation sense.

Also under test: the formalism clause (``sphten-liouv`` or ``zeeman-liouv``) and
the spin-list clause (any nonempty list of names, the first one pulsed).

Coverage: SCOPE31-PARTIAL -- the grumbler and the two on-resonance pulses. The
crushers and the slice selection under a gradient are not covered here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import imaging, state
from spintropy.experiments.imaging import press_2d as module
from spintropy.tests.lib.test_spin_system import test_spin_system

NPTS = [12, 10]
NPOINTS = 8
A1 = 2 * np.pi * 5000.0
A2 = 2 * np.pi * 4000.0
D1 = 0.5e-4
D2 = 1.0e-4
THETA1 = A1 * D1
THETA2 = 2 * A2 * D2


def _probe(spin_system, parameters, H, R, K, G, F):
    """Pulse sequence stand-in that hands back what imaging() built."""
    return {'parameters': parameters, 'H': H, 'R': R, 'K': K, 'G': G, 'F': F}


def _spin_system(formalism):
    """One proton with zero offset, in the given formalism.

    The field is 9.4 T because there a proton with no shift has a rotating-frame Zeeman frequency of exactly zero. At
    14.1 T that frequency rounds to one unit in the last place of the Larmor frequency, 4.8e-7 rad/s, in MATLAB as here,
    and the silent problem would precess.
    """
    sys = {'magnet': 9.4, 'isotopes': ['1H']}
    inter = {'zeeman': {'scalar': [0.0]}}
    bas = {'formalism': formalism, 'approximation': 'none'}
    return test_spin_system(sys, inter, bas)


def _problem(spin_system):
    """Build a silent 2D problem through the real imaging() context."""
    spn_dim = state(spin_system, 'Lz', '1H').shape[0]
    parameters: dict[str, Any] = {}
    parameters['spins'] = ['1H']
    parameters['offset'] = 0.0
    parameters['dims'] = [0.02, 0.02]
    parameters['npts'] = NPTS
    parameters['deriv'] = ['period', 3]
    parameters['u'] = np.zeros(NPTS)
    parameters['v'] = np.zeros(NPTS)
    parameters['diff'] = 0.0
    parameters['rlx_ph'] = [np.zeros(NPTS)]
    parameters['rlx_op'] = [sps.csc_matrix((spn_dim, spn_dim), dtype=complex)]
    parameters['rho0_ph'] = [np.ones(NPTS)]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones(NPTS)]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]
    return imaging(spin_system, _probe, parameters)


@pytest.fixture(scope='module')
def sphten():
    """The sphten-liouv spin system and its silent problem."""
    spin_system = _spin_system('sphten-liouv')
    return spin_system, _problem(spin_system)


@pytest.fixture(scope='module')
def zeeman():
    """The zeeman-liouv spin system and its silent problem."""
    spin_system = _spin_system('zeeman-liouv')
    return spin_system, _problem(spin_system)


def _run(spin_system, problem, **pulse):
    """Run press_2d on a fresh copy of the problem's parameters."""
    parameters = dict(problem['parameters'])
    parameters['ss_grad_amp'] = [0.0, 0.0]
    parameters['sp_grad_amp'] = 0.0
    parameters['sp_grad_dur'] = 5e-4
    parameters['sweep'] = 1000.0
    parameters['npoints'] = NPOINTS
    parameters['decouple'] = []
    parameters.update(pulse)
    p = problem
    return np.asarray(module.press_2d(spin_system, parameters, p['H'], p['R'], p['K'], p['G'], p['F'])).ravel()


def _lone_90(spin_system, problem):
    """The signal of the 90-degree pulse alone: the 180-degree amplitude is zero."""
    pulse = dict(ENTRY_FORMS['python scalars, as the example passes them'])
    pulse['rf_amp_list'] = [A1, 0.0]
    return _run(spin_system, problem, **pulse)


# The press_2d_example.py forms, and every other spelling of a MATLAB double scalar
ENTRY_FORMS = {
    'python scalars, as the example passes them': dict(
        rf_frq_list=[0.0, 0.0],
        rf_amp_list=[A1, A2],
        rf_dur_list=[D1, D2],
        rf_phi=[np.pi / 2, np.pi / 2],
        max_rank=[3, 3],
    ),
    'numpy scalars': dict(
        rf_frq_list=[np.float64(0.0), np.float64(0.0)],
        rf_amp_list=[np.float64(A1), np.float64(A2)],
        rf_dur_list=[np.float64(D1), np.float64(D2)],
        rf_phi=[np.float64(np.pi / 2), np.float64(np.pi / 2)],
        max_rank=[np.int64(3), np.int64(3)],
    ),
    'zero-dimensional arrays': dict(
        rf_frq_list=[np.array(0.0), np.array(0.0)],
        rf_amp_list=[np.array(A1), np.array(A2)],
        rf_dur_list=[np.array(D1), np.array(D2)],
        rf_phi=[np.array(np.pi / 2), np.array(np.pi / 2)],
        max_rank=[np.array(3), np.array(3)],
    ),
    'one-element arrays, max_rank a whole double': dict(
        rf_frq_list=[np.array([0.0]), np.array([0.0])],
        rf_amp_list=[np.array([A1]), np.array([A2])],
        rf_dur_list=[np.array([D1]), np.array([D2])],
        rf_phi=[np.array([np.pi / 2]), np.array([np.pi / 2])],
        max_rank=[np.array([3.0]), np.array([3.0])],
    ),
    'two-slice python lists': dict(
        rf_frq_list=[[0.0, 0.0], [0.0, 0.0]],
        rf_amp_list=[[A1, A1], [A2, A2]],
        rf_dur_list=[[D1 / 2, D1 / 2], [D2 / 2, D2 / 2]],
        rf_phi=[np.pi / 2, np.pi / 2],
        max_rank=[3, 3],
    ),
    'two-slice arrays': dict(
        rf_frq_list=[np.zeros(2), np.zeros(2)],
        rf_amp_list=[np.array([A1, A1]), np.array([A2, A2])],
        rf_dur_list=[np.array([D1 / 4, 3 * D1 / 4]), np.array([D2 / 4, 3 * D2 / 4])],
        rf_phi=[np.pi / 2, np.pi / 2],
        max_rank=[2, 2],
    ),
}


@pytest.mark.parametrize('form', list(ENTRY_FORMS), ids=list(ENTRY_FORMS))
def test_press_2d_runs_and_rotates_as_matlab(sphten, form):
    """Every numeric scalar or vector form reaches the pulses: fid = sin(t1+t2) * fid(90 alone)."""
    spin_system, problem = sphten
    fid = _run(spin_system, problem, **ENTRY_FORMS[form])
    reference = _lone_90(spin_system, problem)
    assert fid.shape == (NPOINTS,)
    assert np.abs(reference).min() > 1e-3 * np.abs(reference).max() > 0
    np.testing.assert_allclose(fid, np.sin(THETA1 + THETA2) * reference, rtol=1e-8, atol=0)


def test_press_2d_lone_90_is_flat_in_time(sphten):
    """With no background the acquired signal does not evolve."""
    spin_system, problem = sphten

    # The premise: the silent problem has no background at all
    background = problem['H'] + problem['F'] + 1j * problem['R'] + 1j * problem['K']
    assert abs(sps.csc_matrix(background)).max() == 0

    reference = _lone_90(spin_system, problem)
    np.testing.assert_allclose(reference, np.full(NPOINTS, reference[0]), rtol=1e-12, atol=0)


def test_press_2d_accepts_zeeman_liouv(zeeman):
    """zeeman-liouv is accepted, and obeys the same identity."""
    spin_system, problem = zeeman
    fid = _run(spin_system, problem, **ENTRY_FORMS['python scalars, as the example passes them'])
    reference = _lone_90(spin_system, problem)
    assert np.abs(reference).min() > 0
    np.testing.assert_allclose(fid, np.sin(THETA1 + THETA2) * reference, rtol=1e-8, atol=0)


def test_press_2d_accepts_a_multichannel_spin_list(sphten):
    """Any nonempty list of names is accepted; the first one is pulsed."""
    spin_system, problem = sphten
    pulse = ENTRY_FORMS['python scalars, as the example passes them']
    fid = _run(spin_system, problem, **pulse, spins=['1H', '13C'])
    np.testing.assert_allclose(fid, _run(spin_system, problem, **pulse), rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    ('field', 'value', 'message'),
    [
        ('spins', [], "parameters['spins'] must be a nonempty list of character strings."),
        ('spins', ['1H', 1], "parameters['spins'] must be a nonempty list of character strings."),
        ('rf_frq_list', [0.0], "parameters['rf_frq_list'] must be a list of two real vectors."),
        ('rf_frq_list', [np.zeros((2, 2)), 0.0], "parameters['rf_frq_list'] must be a list of two real vectors."),
        ('rf_frq_list', ['0', 0.0], "parameters['rf_frq_list'] must be a list of two real vectors."),
        ('rf_amp_list', [1j, A2], "parameters['rf_amp_list'] must be a list of two real vectors."),
        ('rf_amp_list', [True, A2], "parameters['rf_amp_list'] must be a list of two real vectors."),
        ('rf_dur_list', [D1, -D2], "parameters['rf_dur_list'] must be a list of two positive real vectors."),
        ('rf_dur_list', [D1, [D2, 0.0]], "parameters['rf_dur_list'] must be a list of two positive real vectors."),
        ('rf_phi', [np.pi / 2, 1j], "parameters['rf_phi'] must be a list of two real scalars."),
        ('rf_phi', [np.pi / 2, [0.0, 0.0]], "parameters['rf_phi'] must be a list of two real scalars."),
        ('max_rank', [3, 2.5], "parameters['max_rank'] must be a list of two positive integers."),
        ('max_rank', [3, 0], "parameters['max_rank'] must be a list of two positive integers."),
        ('max_rank', [3, [3, 3]], "parameters['max_rank'] must be a list of two positive integers."),
        (
            'rf_frq_list',
            [[0.0, 0.0], 0.0],
            'RF frequency, amplitude, and duration lists must match within each slice-selection pulse.',
        ),
    ],
)
def test_press_2d_grumbler_rejects_what_matlab_rejects(sphten, field, value, message):
    """Non-numeric, complex, misshapen, non-positive or fractional entries are refused."""
    spin_system, problem = sphten
    pulse = dict(ENTRY_FORMS['python scalars, as the example passes them'])
    pulse[field] = value
    with pytest.raises(ValueError) as caught:
        _run(spin_system, problem, **pulse)
    assert str(caught.value) == message


def test_press_2d_grumbler_rejects_zeeman_hilb(sphten):
    """Only sphten-liouv and zeeman-liouv are accepted, with Spinach's message."""
    spin_system, problem = sphten
    hilbert = dict(spin_system)
    hilbert['bas'] = dict(spin_system['bas'], formalism='zeeman-hilb')
    pulse = ENTRY_FORMS['python scalars, as the example passes them']
    with pytest.raises(ValueError) as caught:
        _run(hilbert, problem, **pulse)
    assert str(caught.value) == 'this function is only available in sphten-liouv and zeeman-liouv formalisms.'


def test_press_2d_leaves_the_callers_state_alone(sphten):
    """press_2d.m carries its state through parameters.rho0 of its own copy of the structure."""
    spin_system, problem = sphten
    parameters = dict(problem['parameters'])
    parameters.update(ss_grad_amp=[0.0, 0.0], sp_grad_amp=0.0, sp_grad_dur=5e-4, sweep=1000.0)
    parameters.update(npoints=NPOINTS, decouple=[])
    parameters.update(ENTRY_FORMS['python scalars, as the example passes them'])
    before = dict(parameters)
    p = problem
    module.press_2d(spin_system, parameters, p['H'], p['R'], p['K'], p['G'], p['F'])
    assert parameters.keys() == before.keys()
    assert parameters['rho0'] is before['rho0']
