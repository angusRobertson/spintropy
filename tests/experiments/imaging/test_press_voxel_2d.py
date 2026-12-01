"""Tests for experiments/imaging/press_voxel_2d.py.

**Every entry Spinach accepts runs to the end of the function.** Spinach's grumbler
asks only ``isnumeric``/``isreal`` and ``isvector`` or ``isscalar`` of each
``rf_frq_list``, ``rf_amp_list``, ``rf_dur_list``, ``rf_phi`` and ``max_rank`` entry,
which a double scalar satisfies, and Spinach's example passes scalar cells
(``rf_phi={pi/2 pi/2}``, ``max_rank={3 3}``). The Python example passes the same
values as lists of plain floats and ints, and ``shaped_pulse_af`` downstream needs
``rf_phi`` and ``max_rank`` to be scalars.

The ground truth is an identity. With no background (no offset, relaxation,
diffusion or flow) and ``ss_grad_amp = [0, 0]``, both rephasing gradients are
the identity and every slice of each pulse is an on-resonance rotation about the
same axis, so the sequence is: Lz, a rotation by ``theta1 = sum(a1*d1)``, the
coherence filter, a rotation by ``theta2 = sum(a2*d2/2)`` (the Y pulse runs for
half of ``rf_dur_list{2}``), and the zero-quantum filter. The first filter
keeps coherence order +1 only (``{{spins{1},1}}``), which is half of the
transverse magnetisation: its Hermitian part is half the transverse vector, and
its anti-Hermitian part lands in the imaginary part that ``real()`` drops. That
leaves ``-sin(theta1)*sin(theta2)/2`` of the Lz projection in every voxel,
whatever the rotation sense, because both sines change sign together.

Also under test: the formalism clause (``sphten-liouv`` or ``zeeman-liouv``), the
spin-list clause (any nonempty list of names, the first one pulsed), and the
gradient-axis wiring (``G{1}`` under the X pulse, ``G{2}`` under the Y pulse).

Coverage: SCOPE31-PARTIAL -- the grumbler and the two on-resonance pulses. The
slice profile under a gradient is checked only for which axis it varies along.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import fpl2phan, imaging, state
from spintropy.experiments.imaging import press_voxel_2d as module
from spintropy.tests.lib.test_spin_system import test_spin_system

NPTS = [12, 10]
A1 = 2 * np.pi * 5000.0
A2 = 2 * np.pi * 4000.0
D1 = 0.5e-4
D2 = 1.0e-4
THETA1 = A1 * D1
THETA2 = A2 * D2 / 2


def _probe(spin_system, parameters, H, R, K, G, F):
    """Pulse sequence stand-in that hands back what imaging() built."""
    return {'parameters': parameters, 'H': H, 'R': R, 'K': K, 'G': G, 'F': F}


def _spin_system(formalism):
    """One proton with zero offset, in the given formalism."""
    sys = {'magnet': 14.1, 'isotopes': ['1H']}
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
    """Run press_voxel_2d on a fresh copy of the problem's parameters."""
    parameters = dict(problem['parameters'])
    parameters['ss_grad_amp'] = [0.0, 0.0]
    parameters.update(pulse)
    p = problem
    return module.press_voxel_2d(spin_system, parameters, p['H'], p['R'], p['K'], p['G'], p['F'])


def _lz_projection(spin_system):
    """The phantom of a uniform Lz state, read through the Lz observable."""
    Lz = state(spin_system, 'Lz', '1H')
    rho = sps.kron(np.ones((int(np.prod(NPTS)), 1)), Lz)
    return np.real(fpl2phan(rho, Lz, NPTS))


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
def test_press_voxel_2d_runs_and_rotates_as_matlab(sphten, form):
    """Every numeric scalar or vector form reaches the pulses: phan = -sin(t1)*sin(t2)*Lz/2."""
    spin_system, problem = sphten
    phan = _run(spin_system, problem, **ENTRY_FORMS[form])
    expected = -0.5 * np.sin(THETA1) * np.sin(THETA2) * _lz_projection(spin_system)
    assert phan.shape == tuple(NPTS)
    assert np.abs(expected).min() > 0
    np.testing.assert_allclose(phan, expected, rtol=1e-8, atol=0)


def test_press_voxel_2d_gradients_act_along_their_own_axes(sphten):
    """G{1} under the X pulse makes the profile vary along x only; G{2} along y only."""
    spin_system, problem = sphten
    pulse = ENTRY_FORMS['python scalars, as the example passes them']
    phan_x = _run(spin_system, problem, **pulse, ss_grad_amp=[25e-3, 0.0])
    phan_y = _run(spin_system, problem, **pulse, ss_grad_amp=[0.0, 25e-3])
    scale = np.abs(_lz_projection(spin_system)).max()
    assert np.ptp(phan_x, axis=1).max() < 1e-10 * scale
    assert np.ptp(phan_x, axis=0).max() > 1e-2 * scale
    assert np.ptp(phan_y, axis=0).max() < 1e-10 * scale
    assert np.ptp(phan_y, axis=1).max() > 1e-2 * scale


def test_press_voxel_2d_accepts_zeeman_liouv(sphten, zeeman):
    """zeeman-liouv is accepted, and obeys the same identity.

    The two bases normalise the Lz state differently (Lz'*Lz is 1/4 in
    sphten-liouv and 1/2 in zeeman-liouv), so the phantoms agree only once each
    is divided by its own Lz projection.
    """
    pulse = ENTRY_FORMS['python scalars, as the example passes them']
    phan_sphten = _run(sphten[0], sphten[1], **pulse) / _lz_projection(sphten[0])
    phan_zeeman = _run(zeeman[0], zeeman[1], **pulse) / _lz_projection(zeeman[0])
    expected = -0.5 * np.sin(THETA1) * np.sin(THETA2) * np.ones(NPTS)
    np.testing.assert_allclose(phan_zeeman, expected, rtol=1e-8, atol=0)
    np.testing.assert_allclose(phan_zeeman, phan_sphten, rtol=1e-8, atol=0)


def test_press_voxel_2d_accepts_a_multichannel_spin_list(sphten):
    """Any nonempty list of names is accepted; the first one is pulsed."""
    spin_system, problem = sphten
    pulse = ENTRY_FORMS['python scalars, as the example passes them']
    phan = _run(spin_system, problem, **pulse, spins=['1H', '13C'])
    np.testing.assert_allclose(phan, _run(spin_system, problem, **pulse), rtol=1e-12, atol=0)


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
def test_press_voxel_2d_grumbler_rejects_what_matlab_rejects(sphten, field, value, message):
    """Non-numeric, complex, misshapen, non-positive or fractional entries are refused."""
    spin_system, problem = sphten
    pulse = dict(ENTRY_FORMS['python scalars, as the example passes them'])
    pulse[field] = value
    with pytest.raises(ValueError) as caught:
        _run(spin_system, problem, **pulse)
    assert str(caught.value) == message


def test_press_voxel_2d_grumbler_rejects_zeeman_hilb(sphten):
    """Only sphten-liouv and zeeman-liouv are accepted, with Spinach's message."""
    spin_system, problem = sphten
    hilbert = dict(spin_system)
    hilbert['bas'] = dict(spin_system['bas'], formalism='zeeman-hilb')
    pulse = ENTRY_FORMS['python scalars, as the example passes them']
    with pytest.raises(ValueError) as caught:
        _run(hilbert, problem, **pulse)
    assert str(caught.value) == 'this function is only available in sphten-liouv and zeeman-liouv formalisms.'
