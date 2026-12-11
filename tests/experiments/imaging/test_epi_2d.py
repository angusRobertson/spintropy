"""Tests for experiments/imaging/epi_2d.py: the prephaser preroll and the spin-echo block.

Two behaviours are under test.

- **The prephaser preroll.** Both gradients run together for half the SHORTER
  prephaser duration, and the longer one then finishes on its own, rather than
  both running for ``pe_grad_dur / 2``.
- **The spin-echo block.** The two diffusion-gradient steps and the ideal
  180-degree pulse act on ``rho``. Applied to ``parameters['rho0']``, which
  nothing reads afterwards, they would never reach the signal.

Every problem is built by the real ``imaging()`` context and handed to a probe
pulse sequence. That probe returns the generators, and ``epi_2d`` is then called
directly on them. ``imaging()`` works on a shallow copy of its parameters, so
the dict the probe returns is private to this module. Each run still takes a
fresh ``dict(...)`` of it, so that a sequence that rebinds
``parameters['rho0']`` in the dict it receives cannot reach the next run.

Coverage: SCOPE31-PARTIAL -- the preroll block and the spin-echo block. The
grumbler, the readout loop and the reconstruction are not covered here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import imaging, operator, rlx_t1_t2, state
from spintropy.experiments.imaging import epi_2d as module
from spintropy.tests.lib.test_spin_system import test_spin_system

NPTS = [10, 12]
IMAGE_SIZE = [5, 7]
PE_AMP = 0.01
RO_AMP = 0.02


def _probe(spin_system, parameters, H, R, K, G, F):
    """Pulse sequence stand-in that hands back what imaging() built."""
    return {'parameters': parameters, 'H': H, 'R': R, 'K': K, 'G': G, 'F': F}


@pytest.fixture(scope='module')
def spin_system():
    """One proton in spherical-tensor Liouville space, with T1/T2 rates.

    The field is 9.4 T because there a proton with no shift has a rotating-frame Zeeman frequency of exactly zero. At
    14.1 T that frequency rounds to one unit in the last place of the Larmor frequency, 4.8e-7 rad/s, in MATLAB as here,
    and the silent problem below would not be silent.
    """
    sys = {'magnet': 9.4, 'isotopes': ['1H']}
    inter = {
        'zeeman': {'scalar': [0.0]},
        'relaxation': ['t1_t2'],
        'rlx_keep': 'diagonal',
        'equilibrium': 'zero',
        'r1_rates': [1.0],
        'r2_rates': [1.0],
    }
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return test_spin_system(sys, inter, bas)


def _problem(spin_system, r2, offset, diff):
    """Build a 2D imaging problem through the real imaging() context."""
    _, R2op = rlx_t1_t2(spin_system)
    rng = np.random.default_rng(7)
    parameters: dict[str, Any] = {}
    parameters['spins'] = ['1H']
    parameters['offset'] = offset
    parameters['dims'] = [0.02, 0.02]
    parameters['npts'] = NPTS
    parameters['deriv'] = ['period', 3]
    parameters['u'] = np.zeros(NPTS)
    parameters['v'] = np.zeros(NPTS)
    parameters['diff'] = diff
    parameters['rlx_ph'] = [r2 * np.ones(NPTS)]
    parameters['rlx_op'] = [R2op]
    parameters['rho0_ph'] = [rng.uniform(0.5, 1.5, size=NPTS)]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones(NPTS)]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]
    problem = imaging(spin_system, _probe, parameters)
    problem['B'] = problem['H'] + problem['F'] + 1j * problem['R'] + 1j * problem['K']
    return problem


@pytest.fixture(scope='module')
def silent_problem(spin_system):
    """No offset, relaxation, diffusion or flow, so the background B is zero."""
    return _problem(spin_system, r2=0.0, offset=0.0, diff=0.0)


@pytest.fixture(scope='module')
def busy_problem(spin_system):
    """Offset, transverse relaxation and diffusion all on, so B is not zero."""
    return _problem(spin_system, r2=5.0, offset=100.0, diff=1e-9)


@pytest.fixture(scope='module')
def relaxing_problem(spin_system):
    """Uniform transverse relaxation only, so B = iR commutes with G and Lx."""
    return _problem(spin_system, r2=40.0, offset=0.0, diff=0.0)


def _run(spin_system, problem, **overrides):
    """Run epi_2d on a fresh copy of the problem's parameters."""
    parameters = dict(problem['parameters'])
    parameters['image_size'] = IMAGE_SIZE
    parameters['pe_grad_amp'] = PE_AMP
    parameters['ro_grad_amp'] = RO_AMP
    parameters['pe_grad_dur'] = 2e-3
    parameters['ro_grad_dur'] = 2e-3
    parameters.update(overrides)
    p = problem
    mri = module.epi_2d(spin_system, parameters, p['H'], p['R'], p['K'], p['G'], p['F'])
    return mri, parameters


def _max_abs(matrix):
    """Largest absolute element of a sparse or dense matrix."""
    if sps.issparse(matrix):
        return abs(matrix).max()
    return np.abs(matrix).max()


def test_epi_2d_fixture_premises(silent_problem, busy_problem, relaxing_problem):
    """The three problems really have the backgrounds the tests below rely on."""
    assert _max_abs(silent_problem['B']) == 0
    assert _max_abs(busy_problem['B']) > 0
    assert _max_abs(relaxing_problem['H']) == 0
    assert _max_abs(relaxing_problem['F']) == 0
    assert _max_abs(relaxing_problem['K']) == 0
    assert _max_abs(relaxing_problem['R']) > 0
    assert _max_abs(silent_problem['G'][0]) > 0
    assert _max_abs(silent_problem['G'][1]) > 0


# pe_grad_dur, ro_grad_dur, then the expected preroll calls as (generator, duration)
PREROLL_CASES = {
    'equal': (2e-3, 2e-3, [('joint', 1.0e-3)]),
    'pe_longer': (3e-3, 2e-3, [('joint', 1.0e-3), ('pe', 0.5e-3)]),
    'ro_longer': (2e-3, 5e-3, [('joint', 1.0e-3), ('ro', 1.5e-3)]),
}


@pytest.mark.parametrize('case', sorted(PREROLL_CASES))
def test_epi_2d_preroll_call_structure(case, spin_system, busy_problem, monkeypatch):
    """The preroll is one joint evolution, then the longer prephaser alone.

    Every evolution() call in epi_2d is part of the preroll: the spin-echo block
    uses step(). The durations are chosen so that no two candidate formulas agree:
    min/2, max/2, pe/2, ro/2 and the difference over two all differ in at least
    one case. The background is not zero, so a generator that loses B is caught.
    """
    pe_dur, ro_dur, expected = PREROLL_CASES[case]
    B = busy_problem['B']
    G = busy_problem['G']
    generators = {
        'joint': B - PE_AMP * G[0] - RO_AMP * G[1],
        'pe': B - PE_AMP * G[0],
        'ro': B - RO_AMP * G[1],
    }

    # Record every evolution() call and pass it through
    calls = []
    real_evolution = module.evolution

    def recorder(spin_system, L, coil, rho, timestep, nsteps, output, *args, **kwargs):
        calls.append({'L': L, 'coil': coil, 'timestep': timestep, 'nsteps': nsteps, 'output': output})
        return real_evolution(spin_system, L, coil, rho, timestep, nsteps, output, *args, **kwargs)

    monkeypatch.setattr(module, 'evolution', recorder)
    _run(spin_system, busy_problem, pe_grad_dur=pe_dur, ro_grad_dur=ro_dur)

    assert len(calls) == len(expected)
    for call, (name, duration) in zip(calls, expected):
        reference = generators[name]
        assert _max_abs(call['L'] - reference) <= 1e-13 * _max_abs(reference)
        assert call['timestep'] == pytest.approx(duration, rel=1e-12, abs=0)
        assert call['coil'] is None
        assert call['nsteps'] == 1
        assert call['output'] == 'final'


def test_epi_2d_equal_area_identity(spin_system, silent_problem):
    """With B = 0 only the prephaser AREAS matter, so equal areas give equal images.

    Run A splits nothing. Run B stretches the phase-encode prephaser to 3 ms at
    2/3 of the amplitude, and run C stretches the readout one to 5 ms at 2/5 of
    it. The two gradient operators commute, so the image cannot depend on how
    each area is divided between the joint and the solo evolution. The old code
    ran both gradients for pe_grad_dur / 2, which gives run B 1.5 times the
    readout prephaser area and run C 2/5 of it.

    The tolerance is set by the propagators, not by the preroll: the readout and
    phase-encode propagators of runs B and C are built from rescaled generators
    over rescaled steps, and they agree with run A's to about 3e-9 of the image
    maximum on the development machine.
    """
    mri_a, _ = _run(spin_system, silent_problem)
    mri_b, _ = _run(spin_system, silent_problem, pe_grad_dur=3e-3, pe_grad_amp=PE_AMP * 2 / 3)
    mri_c, _ = _run(spin_system, silent_problem, ro_grad_dur=5e-3, ro_grad_amp=RO_AMP * 2 / 5)

    scale = np.abs(mri_a).max()
    assert scale > 0
    np.testing.assert_allclose(mri_b, mri_a, rtol=0, atol=1e-7 * scale)
    np.testing.assert_allclose(mri_c, mri_a, rtol=0, atol=1e-7 * scale)


@pytest.mark.parametrize('diffusion', [False, True], ids=['no_diffusion', 'diffusion'])
def test_epi_2d_spin_echo_call_structure(diffusion, spin_system, busy_problem, monkeypatch):
    """The echo block is 90y, [diffusion], 180x, [diffusion], each on the last output.

    Every step() call in epi_2d is part of the echo block: the preroll uses
    evolution(). The first step() takes parameters['rho0'], every later one takes
    the state the call before it returned, and the first preroll evolution()
    takes the state the last step() returned. The two diffusion amplitudes
    differ and the background is not zero, so a pulse about the wrong axis, a
    swapped pair of diffusion components and a generator that loses B are all
    caught. The spin-echo identity below cannot see the pulse axis: both of its
    runs contain the pulse, so a wrong axis cancels out of the ratio.
    """
    diff_g_amp = np.array([0.02, 0.01])
    diff_g_dur = 5e-3
    B = busy_problem['B']
    G = busy_problem['G']
    npts_prod = int(np.prod(NPTS))
    Lx = sps.kron(sps.eye(npts_prod, format='csc'), operator(spin_system, 'Lx', '1H'))
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), operator(spin_system, 'Ly', '1H'))
    diffusion_generator = B + diff_g_amp[0] * G[0] + diff_g_amp[1] * G[1]

    # Record every step() and evolution() call and pass it through
    step_calls = []
    evolution_calls = []
    real_step = module.step
    real_evolution = module.evolution

    def step_recorder(spin_system, L, rho, time_step):
        output = real_step(spin_system, L, rho, time_step)
        step_calls.append({'L': L, 'rho': rho, 'time_step': time_step, 'output': output})
        return output

    def evolution_recorder(spin_system, L, coil, rho, *args, **kwargs):
        evolution_calls.append({'rho': rho})
        return real_evolution(spin_system, L, coil, rho, *args, **kwargs)

    monkeypatch.setattr(module, 'step', step_recorder)
    monkeypatch.setattr(module, 'evolution', evolution_recorder)
    overrides = {'diff_g_amp': diff_g_amp, 'diff_g_dur': diff_g_dur} if diffusion else {}
    _, parameters = _run(spin_system, busy_problem, **overrides)

    # The expected calls as (generator, duration)
    if diffusion:
        expected = [(Ly, np.pi / 2), (diffusion_generator, diff_g_dur), (Lx, np.pi), (diffusion_generator, diff_g_dur)]
    else:
        expected = [(Ly, np.pi / 2), (Lx, np.pi)]

    assert len(step_calls) == len(expected)
    for call, (reference, duration) in zip(step_calls, expected):
        assert _max_abs(call['L'] - reference) <= 1e-13 * _max_abs(reference)
        assert call['time_step'] == duration

    # The chain: rho0 in, each call on the last output, the preroll on the final one
    assert step_calls[0]['rho'] is parameters['rho0']
    for previous, current in zip(step_calls, step_calls[1:]):
        assert current['rho'] is previous['output']
    assert evolution_calls[0]['rho'] is step_calls[-1]['output']


def test_epi_2d_spin_echo_reaches_the_signal(spin_system, relaxing_problem):
    """The diffusion pair and the 180-degree pulse now act on the signal path.

    The only background is uniform transverse relaxation, B = iR, which commutes
    with both gradient operators and with the 180-degree pulse about X. The
    90-degree pulse leaves pure transverse magnetisation. So the echo refocuses
    the diffusion gradients exactly, and the only trace the diffusion block can
    leave is transverse decay over its two periods: a factor exp(-2*r2*diff_g_dur)
    on the whole image, and nothing else. The old code discarded the echo, so
    both runs gave the same image and the ratio was 1.

    Dropping the 180-degree pulse alone would leave the gradients unrefocused,
    and applying it to parameters['rho0'] again would put the ratio back to 1.
    Either way the identity fails.
    """
    r2 = 40.0
    diff_g_dur = 5e-3
    rho0 = relaxing_problem['parameters']['rho0']
    mri_plain, parameters_plain = _run(spin_system, relaxing_problem)
    mri_echo, parameters_echo = _run(
        spin_system, relaxing_problem, diff_g_amp=np.array([0.02, 0.01]), diff_g_dur=diff_g_dur
    )

    scale = np.abs(mri_plain).max()
    assert scale > 0
    np.testing.assert_allclose(mri_echo, np.exp(-2 * r2 * diff_g_dur) * mri_plain, rtol=0, atol=1e-12 * scale)

    # The echo does not overwrite the initial state in the dict it receives
    assert parameters_plain['rho0'] is rho0
    assert parameters_echo['rho0'] is rho0
