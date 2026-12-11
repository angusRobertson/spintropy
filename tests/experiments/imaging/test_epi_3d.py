"""Tests for experiments/imaging/epi_3d.py: the prephaser preroll and the readout.

In the prephaser preroll both gradients run together for half the SHORTER
prephaser duration, and the longer one then finishes on its own, rather than
both running for ``pe_grad_dur / 2``. The phase-encode gradient here is
``G[1]`` and the readout one is ``G[2]``, because ``G[0]`` is the
slice-selection gradient. That is one index higher than in ``epi_2d``, and
the tests below would catch the 2D block pasted in unchanged.

Every problem is built by the real ``imaging()`` context and handed to a probe
pulse sequence. That probe returns the generators, and ``epi_3d`` is then called
directly on them.

The preroll tests stop ``epi_3d`` at the first statement after the preroll,
the propagator precomputation, by making ``propagator`` raise. That bounds each
run to the code under test.

The readout test runs the whole sequence. ``evolution(..., 'final')`` returns a
column, while ``imaging()`` builds the coil one-dimensional, and ``hdot``
refuses that pair, so the sequence takes the coil as the column that MATLAB's
``imaging()`` builds. With a zero background the snake readout must sample
k-space on a Cartesian grid, which is checked against ``expm_multiply`` on the
gradient generators.

The slice figure is titled as ``epi_3d.m`` titles it, with ``ktitle``; the
title test reads that title after the preroll run.

Coverage: SCOPE31-PARTIAL -- the preroll block, the readout loop, the title of
the slice figure and the matrix clauses of the grumbler. The slice selection
and the echo are run but not checked here.
"""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps
from scipy.sparse.linalg import expm_multiply

from spintropy import Opium, Polyadic, imaging, ktitle, rlx_t1_t2, state
from spintropy.experiments.imaging import epi_3d as module
from spintropy.tests.lib.test_spin_system import test_spin_system

NPTS = [10, 10, 10]
PE_AMP = 0.01
RO_AMP = 0.02

# The real evolution(), captured before any test patches the module
REAL_EVOLUTION = module.evolution


class _PrerollDone(Exception):
    """Raised by the propagator stand-in: the preroll has finished."""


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
    """Build a 3D imaging problem through the real imaging() context."""
    _, R2op = rlx_t1_t2(spin_system)
    rng = np.random.default_rng(11)
    parameters: dict[str, Any] = {}
    parameters['spins'] = ['1H']
    parameters['offset'] = offset
    parameters['dims'] = [0.01, 0.01, 0.01]
    parameters['npts'] = NPTS
    parameters['deriv'] = ['period', 3]
    parameters['u'] = np.zeros(NPTS)
    parameters['v'] = np.zeros(NPTS)
    parameters['w'] = np.zeros(NPTS)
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


@pytest.fixture(autouse=True)
def _close_figures():
    """epi_3d draws the excited slice; close every figure after each test."""
    yield
    plt.close('all')


def _sequence_parameters(problem, **overrides):
    """The sequence parameters every test below hands to epi_3d."""
    parameters = dict(problem['parameters'])
    parameters['image_size'] = [5, 7]
    parameters['ss_grad_amp'] = 0.02
    parameters['pe_grad_amp'] = PE_AMP
    parameters['ro_grad_amp'] = RO_AMP
    parameters['pe_grad_dur'] = 2e-3
    parameters['ro_grad_dur'] = 2e-3
    parameters['t_echo'] = 1e-3
    parameters['rf_frq_list'] = np.array([-1e3, 0.0, 1e3])
    parameters['rf_amp_list'] = 2 * np.pi * np.array([2e3, 3e3, 2e3])
    parameters['rf_dur_list'] = np.array([2e-5, 2e-5, 2e-5])
    parameters['rf_phi'] = np.pi / 2
    parameters.update(overrides)
    return parameters


def _record_evolution(monkeypatch):
    """Record every evolution() call and pass it through."""
    calls = []

    def recorder(spin_system, L, coil, rho, timestep, nsteps, output, *args, **kwargs):
        answer = REAL_EVOLUTION(spin_system, L, coil, rho, timestep, nsteps, output, *args, **kwargs)
        calls.append({'L': L, 'coil': coil, 'timestep': timestep, 'nsteps': nsteps, 'output': output, 'answer': answer})
        return answer

    monkeypatch.setattr(module, 'evolution', recorder)
    return calls


def _run_to_preroll(spin_system, problem, monkeypatch, **overrides):
    """Run epi_3d until the propagators, recording every evolution() call."""
    parameters = _sequence_parameters(problem, **overrides)
    calls = _record_evolution(monkeypatch)

    # Stop at the first statement after the preroll
    def stop(*args, **kwargs):
        raise _PrerollDone

    monkeypatch.setattr(module, 'propagator', stop)
    p = problem
    with pytest.raises(_PrerollDone):
        module.epi_3d(spin_system, parameters, p['H'], p['R'], p['K'], p['G'], p['F'])
    return calls


def _max_abs(matrix):
    """Largest absolute element of a sparse or dense matrix."""
    if sps.issparse(matrix):
        return abs(matrix).max()
    return np.abs(matrix).max()


def test_epi_3d_fixture_premises(silent_problem, busy_problem):
    """The two problems really have the backgrounds the tests below rely on."""
    assert _max_abs(silent_problem['B']) == 0
    assert _max_abs(busy_problem['B']) > 0
    for n in range(3):
        assert _max_abs(silent_problem['G'][n]) > 0


# pe_grad_dur, ro_grad_dur, then the expected preroll calls as (generator, duration)
PREROLL_CASES = {
    'equal': (2e-3, 2e-3, [('joint', 1.0e-3)]),
    'pe_longer': (3e-3, 2e-3, [('joint', 1.0e-3), ('pe', 0.5e-3)]),
    'ro_longer': (2e-3, 5e-3, [('joint', 1.0e-3), ('ro', 1.5e-3)]),
}


@pytest.mark.parametrize('case', sorted(PREROLL_CASES))
def test_epi_3d_preroll_call_structure(case, spin_system, busy_problem, monkeypatch):
    """The preroll is one joint evolution, then the longer prephaser alone.

    Without diff_g_amp, epi_3d calls evolution() for the rollback gradient and
    for the two echo delays before the preroll, so the preroll calls are the
    fourth and, when the durations differ, the fifth. The durations are chosen
    so that min/2, max/2, pe/2, ro/2 and the difference over two all differ in
    at least one case. The background is not zero, so a generator that loses B
    is caught.
    """
    pe_dur, ro_dur, expected = PREROLL_CASES[case]
    B = busy_problem['B']
    G = busy_problem['G']
    generators = {
        'joint': B - PE_AMP * G[1] - RO_AMP * G[2],
        'pe': B - PE_AMP * G[1],
        'ro': B - RO_AMP * G[2],
    }

    calls = _run_to_preroll(spin_system, busy_problem, monkeypatch, pe_grad_dur=pe_dur, ro_grad_dur=ro_dur)

    preroll = calls[3:]
    assert len(calls) == 3 + len(expected)
    for call, (name, duration) in zip(preroll, expected):
        reference = generators[name]
        assert _max_abs(call['L'] - reference) <= 1e-13 * _max_abs(reference)
        assert call['timestep'] == pytest.approx(duration, rel=1e-12, abs=0)
        assert call['coil'] is None
        assert call['nsteps'] == 1
        assert call['output'] == 'final'


def test_epi_3d_equal_area_identity(spin_system, silent_problem, monkeypatch):
    """With B = 0 only the prephaser AREAS matter, so equal areas give equal states.

    The state compared is the one the preroll hands to the readout. Run A splits
    nothing. Run B stretches the phase-encode prephaser to 3 ms at 2/3 of the
    amplitude, and run C stretches the readout one to 5 ms at 2/5 of it. G[1]
    and G[2] commute, so the state cannot depend on how each area is divided
    between the joint and the solo evolution. The old code ran both gradients
    for pe_grad_dur / 2, which gives run B 1.5 times the readout prephaser area
    and run C 2/5 of it.

    The tolerance is set by evolution() on a 4000-dimensional generator, which
    reproduces run A's state to about 1e-8 of its maximum on the development
    machine.
    """
    rho_a = _run_to_preroll(spin_system, silent_problem, monkeypatch)[-1]['answer']
    rho_b = _run_to_preroll(spin_system, silent_problem, monkeypatch, pe_grad_dur=3e-3, pe_grad_amp=PE_AMP * 2 / 3)[-1][
        'answer'
    ]
    rho_c = _run_to_preroll(spin_system, silent_problem, monkeypatch, ro_grad_dur=5e-3, ro_grad_amp=RO_AMP * 2 / 5)[-1][
        'answer'
    ]

    scale = np.abs(rho_a).max()
    assert scale > 0
    np.testing.assert_allclose(rho_b, rho_a, rtol=0, atol=1e-6 * scale)
    np.testing.assert_allclose(rho_c, rho_a, rtol=0, atol=1e-6 * scale)


def test_epi_3d_readout_is_a_cartesian_raster(spin_system, silent_problem, monkeypatch):
    """With B = 0 the snake readout samples k-space on a Cartesian grid.

    Odd rungs detect and then step forward under the readout gradient, even
    rungs step back and fill their row from the end, and every rung ends with
    one phase-encode step. With a zero background the three propagators are
    exponentials of commuting gradient generators and the backward step is the
    inverse of the forward one, so element (n, k) must be the coil's overlap
    with exp(-i (n a G[1] + k b G[2])) applied to the state the preroll hands
    to the loop, where a and b are the phase-encode and readout gradient areas
    per step. That holds for any loop that visits the grid, and it is computed
    here by expm_multiply rather than by the sequence's propagators.

    The run raised in hdot at the first detection before the sequence took the
    coil as a column.
    """
    parameters = _sequence_parameters(silent_problem)
    calls = _record_evolution(monkeypatch)
    p = silent_problem
    fid = module.epi_3d(spin_system, parameters, p['H'], p['R'], p['K'], p['G'], p['F'])

    # The equal prephasers make the joint preroll the last evolution() call
    assert len(calls) == 4
    rho_start = calls[-1]['answer']
    rho_start = rho_start.toarray() if sps.issparse(rho_start) else np.asarray(rho_start)
    rho_start = rho_start.ravel()
    coil = np.asarray(parameters['coil']).ravel()

    # Gradient areas per step, in the generator's units
    image_size = parameters['image_size']
    pe_area = PE_AMP * parameters['pe_grad_dur'] / (image_size[0] - 1)
    ro_area = RO_AMP * parameters['ro_grad_dur'] / (image_size[1] - 1)
    G = p['G']

    # The k-space raster from the commuting gradient generators
    expected = np.zeros(image_size, dtype=complex)
    for n in range(image_size[0]):
        for k in range(image_size[1]):
            generator = sps.csc_matrix(n * pe_area * G[1] + k * ro_area * G[2])
            expected[n, k] = np.vdot(coil, expm_multiply(-1j * generator, rho_start))

    assert fid.shape == tuple(image_size)
    scale = np.abs(expected).max()
    assert scale > 0
    np.testing.assert_allclose(fid, expected, rtol=0, atol=1e-6 * scale)


def _polyadic_operator(spc_dim, spn_dim):
    """A small Polyadic, opium(spc_dim) times a spin space operator."""
    return Polyadic([[Opium(spc_dim, 1), sps.csc_matrix(np.diag(np.arange(1.0, spn_dim + 1)))]])


@pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv'])
def test_epi_3d_grumble_accepts_polyadic_operators(formalism):
    """Polyadic H, R, K, F and G pass the matrix clauses, as polyadic.m's isnumeric and ismatrix make them.

    Both Liouville formalisms that epi_3d.m accepts reach the rho0 clause,
    which is the first one after the operators.
    """
    spin_system = {'bas': {'formalism': formalism}}
    operator_list = [_polyadic_operator(5, 4) for _ in range(7)]
    H, R, K, F, *G = operator_list
    with pytest.raises(ValueError, match=r'parameters\["rho0"\] field must be present\.'):
        module._grumble(spin_system, {}, H, R, K, G, F)


def test_epi_3d_grumble_refuses_other_formalisms():
    """A Hilbert space formalism is refused with epi_3d.m's message."""
    spin_system = {'bas': {'formalism': 'zeeman-hilb'}}
    H = sps.eye(4, format='csc')
    with pytest.raises(ValueError, match='only available in sphten-liouv and zeeman-liouv formalisms'):
        module._grumble(spin_system, {}, H, H, H, [H, H, H], H)


def _separable_sample(formalism):
    """A silent one-proton sample whose initial magnetisation factorises as f(x) g(y) h(z), at 9.4 T for the reason
    the spin_system fixture gives."""
    sys = {'magnet': 9.4, 'isotopes': ['1H']}
    inter = {'zeeman': {'scalar': [0.0]}}
    bas = {'formalism': formalism, 'approximation': 'none'}
    spin_system = test_spin_system(sys, inter, bas)

    # Random positive profiles along the three axes, none of them symmetric
    rng = np.random.default_rng(23)
    profile_x, profile_y, profile_z = (rng.uniform(0.5, 1.5, size=npts) for npts in NPTS)

    # No offset, relaxation, diffusion or flow, so the background is zero
    sample: dict[str, Any] = {}
    sample['spins'] = ['1H']
    sample['offset'] = 0.0
    sample['dims'] = [0.01, 0.01, 0.01]
    sample['npts'] = NPTS
    sample['deriv'] = ['period', 3]
    sample['u'] = np.zeros(NPTS)
    sample['v'] = np.zeros(NPTS)
    sample['w'] = np.zeros(NPTS)
    sample['diff'] = 0.0
    sample['rlx_ph'] = [np.zeros(NPTS)]
    sample['rlx_op'] = [sps.csc_matrix((4, 4), dtype=complex)]
    sample['rho0_ph'] = [profile_x[:, None, None] * profile_y[None, :, None] * profile_z[None, None, :]]
    sample['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    sample['coil_ph'] = [np.ones(NPTS)]
    sample['coil_st'] = [state(spin_system, 'L+', '1H')]
    return spin_system, sample


@pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv'])
def test_epi_3d_k_space_is_a_centred_product(formalism):
    """imaging() running epi_3d, as the echo planar examples call it, samples a centred product k-space.

    With a zero background, every voxel evolves on its own and, before the
    prephasers, only the slice gradient G[0] makes one voxel's evolution
    differ from another's, so after the echo each voxel's single-quantum
    signal is m(x) times its initial magnetisation. The gradients that follow
    only multiply that signal by a phase. With that magnetisation f(x) g(y) h(z)
    and a uniform coil, the sample at phase-encode area a and readout area b
    is one constant times the Fourier sums of the real g and h at a and at b.
    Two things follow from the sequence's physics alone, whatever that
    constant, the gyromagnetic ratio and the voxel positions are:

    - every rung must sample the same readout areas in the same order, so the
      k-space is a rank-one matrix, which pins the snake readout's ordering
      and the gradient sign on each rung;
    - the prephasers must centre the areas, and imaging() requires odd image
      sizes, so the centre sample has zero area and, weighted by its
      conjugate, the k-space is Hermitian: the point reflection through the
      centre conjugates it.

    The phase-encode prephaser is the longer one here, so the preroll's second
    evolution runs. The run raised in hdot at the first detection while the
    sequence took the coil one-dimensional.
    """
    spin_system, sample = _separable_sample(formalism)
    parameters = _sequence_parameters({'parameters': sample}, pe_grad_dur=3e-3)
    fid = imaging(spin_system, module.epi_3d, parameters)
    image_size = parameters['image_size']
    assert fid.shape == tuple(image_size)
    centre_row = (image_size[0] - 1) // 2
    centre_column = (image_size[1] - 1) // 2
    centre = fid[centre_row, centre_column]
    scale = np.abs(fid).max()
    assert abs(centre) > 0

    # The k-space is the outer product of its centre column and its centre row
    product = np.outer(fid[:, centre_column], fid[centre_row, :]) / centre
    np.testing.assert_allclose(fid, product, rtol=0, atol=1e-6 * scale)

    # Weighted by the centre's conjugate, the point reflection conjugates it
    weighted = fid * np.conj(centre)
    np.testing.assert_allclose(weighted[::-1, ::-1], np.conj(weighted), rtol=0, atol=1e-6 * scale * abs(centre))

    # The sample is not symmetric, so real samples do not meet the identity trivially
    assert np.abs(weighted.imag).max() > 1e-3 * scale * abs(centre)


def _titled_axes(text):
    """Every axes of every open figure whose title is the given text."""
    return [axes for number in plt.get_fignums() for axes in plt.figure(number).axes if axes.get_title() == text]


def test_epi_3d_titles_the_slice_as_ktitle_titles_it(spin_system, silent_problem, monkeypatch):
    """epi_3d.m draws the slice with volplot and titles it ktitle('after slice sel. and echo'): one axes carries the
    title, in bold, and ktitle called again on those axes changes neither its weight nor its size."""
    _run_to_preroll(spin_system, silent_problem, monkeypatch)
    titled = _titled_axes('after slice sel. and echo')
    assert len(titled) == 1
    drawn = (titled[0].title.get_fontweight(), titled[0].title.get_fontsize())

    ktitle('after slice sel. and echo', ax=titled[0])

    assert drawn == (titled[0].title.get_fontweight(), titled[0].title.get_fontsize())
    assert drawn[0] == 'bold'
