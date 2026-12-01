"""Tests for experiments/imaging/phase_enc_3d.py.

``imaging()`` leaves H, R and K polyadic whenever ``'polyadic'`` is enabled, as
extremes/ph_enc_3d_highres does, and phase_enc_3d.m's grumbler accepts them
because polyadic.m overloads ``isnumeric`` and ``ismatrix`` to true. The
sequence builds its pulse operators as polyadics too, and inflates them only
when ``'polyadic'`` is not enabled.

The end-to-end tests run the sequence through the real ``imaging()`` context on
a small sample with a zero background. Every row of k-space is then the coil's
overlap with exp(-i (a_n G[1] + b_k G[2])) applied to the state after the echo,
where a_n is the n-th phase-encode area and b_k the readout area at the k-th
point, the pre-roll included. That is computed here by ``expm_multiply`` on the
gradient generators, for the inflated run, and the polyadic run must agree with
the inflated one.

The slice figure is titled as ``phase_enc_3d.m`` titles it, with ``ktitle``;
the title test reads that title from a run stopped at the acquisition loop.

Coverage: SCOPE31-PARTIAL -- the matrix and formalism clauses of the grumbler,
the polyadic pulse operators, the phase-encoded acquisition, the memory one
loop step leaves for the cyclic garbage collector, and the title of the slice
figure. The slice selection and the echo are run but not checked here.
"""

from __future__ import annotations

import gc
import tracemalloc
from typing import Any

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps
from scipy.sparse.linalg import expm_multiply

from _device_standin import device_step, install_device_backend
from spintropy import Opium, Polyadic, basis, create, imaging, ktitle, state
from spintropy.experiments.imaging import phase_enc_3d as module
from spintropy.tests.lib.test_spin_system import test_spin_system

# A small sample with three different extents, so that an axis slip shows
NPTS = [12, 11, 10]
PE_AMP = 0.01
RO_AMP = 0.02

# The real evolution() and shaped_pulse_af(), captured before any test patches the module
REAL_EVOLUTION = module.evolution
REAL_SHAPED_PULSE_AF = module.shaped_pulse_af


def _polyadic_operator():
    """A small Polyadic, opium(5) times a four-dimensional spin space operator."""
    return Polyadic([[Opium(5, 1), sps.csc_matrix(np.diag([1.0, 2.0, 3.0, 4.0]))]])


@pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv'])
def test_phase_enc_3d_grumble_accepts_polyadic_operators(formalism):
    """Polyadic H, R and K beside a sparse F pass the matrix clauses, as imaging() passes them.

    Both Liouville formalisms that phase_enc_3d.m accepts reach the rho0
    clause, which is the first one after the operators.
    """
    H, R, K, *G = [_polyadic_operator() for _ in range(6)]
    F = sps.csc_matrix((20, 20), dtype=complex)
    with pytest.raises(ValueError, match=r'parameters\["rho0"\] field must be present\.'):
        module._grumble({'bas': {'formalism': formalism}}, {}, H, R, K, G, F)


def test_phase_enc_3d_grumble_refuses_other_formalisms():
    """A Hilbert space formalism is refused with phase_enc_3d.m's message."""
    H = sps.eye(4, format='csc')
    with pytest.raises(ValueError, match='only available in sphten-liouv and zeeman-liouv formalisms'):
        module._grumble({'bas': {'formalism': 'zeeman-hilb'}}, {}, H, H, H, [H, H, H], H)


def _parameters(spin_system):
    """A silent sample: no offset, relaxation, diffusion or flow, so the background is zero."""
    parameters: dict[str, Any] = {}
    parameters['spins'] = ['1H']
    parameters['offset'] = 0.0
    parameters['dims'] = [0.01, 0.01, 0.01]
    parameters['npts'] = NPTS
    parameters['deriv'] = ['period', 3]
    parameters['u'] = np.zeros(NPTS)
    parameters['v'] = np.zeros(NPTS)
    parameters['w'] = np.zeros(NPTS)
    parameters['diff'] = 0.0
    parameters['rlx_ph'] = [np.zeros(NPTS)]
    parameters['rlx_op'] = [sps.csc_matrix((4, 4), dtype=complex)]
    parameters['rho0_ph'] = [np.random.default_rng(7).uniform(0.5, 1.5, size=NPTS)]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones(NPTS)]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]
    parameters['image_size'] = [3, 5]
    parameters['ss_grad_amp'] = 0.02
    parameters['pe_grad_amp'] = PE_AMP
    parameters['ro_grad_amp'] = RO_AMP
    parameters['pe_grad_dur'] = 2e-3
    parameters['ro_grad_dur'] = 3e-3
    parameters['t_echo'] = 1e-3
    parameters['rf_frq_list'] = [-1e3, 0.0, 1e3]
    parameters['rf_amp_list'] = [2 * np.pi * 2e3, 2 * np.pi * 3e3, 2 * np.pi * 2e3]
    parameters['rf_dur_list'] = [2e-5, 2e-5, 2e-5]
    parameters['rf_phi'] = np.pi / 2
    return parameters


def _probe(spin_system, parameters, H, R, K, G, F):
    """Pulse sequence that runs phase_enc_3d and hands back what imaging() built as well."""
    fid = module.phase_enc_3d(spin_system, parameters, H, R, K, G, F)
    return {'fid': fid, 'parameters': parameters, 'H': H, 'G': G}


@pytest.fixture(scope='module')
def acquisitions():
    """phase_enc_3d through imaging(): polyadic and inflated operators, and the zeeman-liouv formalism."""
    runs = {}
    for label, enable, formalism in (
        ('polyadic', ['polyadic'], 'sphten-liouv'),
        ('inflated', [], 'sphten-liouv'),
        ('zeeman-liouv', [], 'zeeman-liouv'),
    ):
        sys = {'magnet': 14.1, 'isotopes': ['1H'], 'enable': enable}
        inter = {'zeeman': {'scalar': [0.0]}}
        bas = {'formalism': formalism, 'approximation': 'none'}
        spin_system = test_spin_system(sys, inter, bas)

        # Record the evolution() calls made before the acquisition loop
        calls = []

        def recorder(spin_system, L, coil, rho, timestep, nsteps, output, *args, **kwargs):
            answer = REAL_EVOLUTION(spin_system, L, coil, rho, timestep, nsteps, output, *args, **kwargs)
            calls.append({'L': L, 'output': output, 'answer': answer})
            return answer

        # Record the pulse operators the slice selection receives
        pulse_operators = []

        def pulse_recorder(spin_system, L, Lx, Ly, *args, **kwargs):
            pulse_operators.append((Lx, Ly))
            return REAL_SHAPED_PULSE_AF(spin_system, L, Lx, Ly, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(module, 'evolution', recorder)
            patch.setattr(module, 'shaped_pulse_af', pulse_recorder)
            run = imaging(spin_system, _probe, _parameters(spin_system))
        plt.close('all')
        run['calls'] = calls
        run['pulse_operators'] = pulse_operators
        runs[label] = run
    return runs


def test_phase_enc_3d_polyadic_run_keeps_polyadic_operators(acquisitions):
    """With 'polyadic' enabled the background and the pulse operators stay polyadic, and are inflated without it."""
    run = acquisitions['polyadic']
    assert isinstance(run['H'], Polyadic)
    assert isinstance(run['calls'][0]['L'], Polyadic)
    assert len(run['pulse_operators']) == 1
    assert all(isinstance(pulse_operator, Polyadic) for pulse_operator in run['pulse_operators'][0])

    # Without 'polyadic' everything arrives inflated
    run = acquisitions['inflated']
    assert not isinstance(run['H'], Polyadic)
    assert len(run['pulse_operators']) == 1
    assert all(sps.issparse(pulse_operator) for pulse_operator in run['pulse_operators'][0])


@pytest.mark.parametrize('label', ['inflated', 'zeeman-liouv'])
def test_phase_enc_3d_acquisition_is_a_cartesian_raster(acquisitions, label):
    """With a zero background each k-space point is one exponential of the two gradient areas.

    The identity holds in either Liouville formalism, which phase_enc_3d.m
    accepts.
    """
    run = acquisitions[label]
    parameters = run['parameters']
    G = run['G']

    # The state after the echo is what the third evolution() call returned
    rho_echo = run['calls'][2]['answer']
    rho_echo = rho_echo.toarray() if sps.issparse(rho_echo) else np.asarray(rho_echo)
    rho_echo = rho_echo.ravel()
    coil = np.asarray(parameters['coil']).ravel()

    # Phase-encode areas, and readout areas with the pre-roll's negative half
    image_size = parameters['image_size']
    pe_areas = np.linspace(-PE_AMP, PE_AMP, image_size[0]) * parameters['pe_grad_dur']
    step_length = parameters['ro_grad_dur'] / (image_size[1] - 1)
    ro_areas = RO_AMP * (np.arange(image_size[1]) * step_length - parameters['ro_grad_dur'] / 2)

    # The k-space raster from the commuting gradient generators
    expected = np.zeros(image_size, dtype=complex)
    for n in range(image_size[0]):
        for k in range(image_size[1]):
            generator = sps.csc_matrix(pe_areas[n] * G[1] + ro_areas[k] * G[2])
            expected[n, k] = np.vdot(coil, expm_multiply(-1j * generator, rho_echo))

    fid = run['fid']
    assert fid.shape == tuple(image_size)
    scale = np.abs(expected).max()
    assert scale > 0
    np.testing.assert_allclose(fid, expected, rtol=0, atol=1e-6 * scale)


def test_phase_enc_3d_polyadic_and_inflated_operators_agree(acquisitions):
    """The polyadic pulse operators and generators give the inflated run's k-space."""
    reference = acquisitions['inflated']['fid']
    scale = np.abs(reference).max()
    assert scale > 0
    np.testing.assert_allclose(acquisitions['polyadic']['fid'], reference, rtol=0, atol=1e-6 * scale)


# The operator representation and the formalism of each run below
PRODUCT_CASES = {
    'polyadic': (['polyadic'], 'sphten-liouv'),
    'inflated': ([], 'sphten-liouv'),
    'zeeman-liouv': ([], 'zeeman-liouv'),
}


@pytest.mark.parametrize('case', sorted(PRODUCT_CASES))
def test_phase_enc_3d_k_space_is_a_centred_product(case):
    """imaging() running phase_enc_3d, as ph_enc_3d_highres calls it, samples a centred product k-space.

    With a zero background, every voxel evolves on its own and, before the
    phase encoding, only the slice gradient G[0] makes one voxel's evolution
    differ from another's, so after the echo each voxel's single-quantum
    signal is m(x) times its initial magnetisation. The gradients that follow
    only multiply that signal by a phase. With that magnetisation f(x) g(y) h(z)
    and a uniform coil, the sample at phase-encode area a and readout area b
    is one constant times the Fourier sums of the real g and h at a and at b.
    Two things follow from the sequence's physics alone, whatever that
    constant, the gyromagnetic ratio and the voxel positions are:

    - every phase-encode row must sample the same readout areas, so the
      k-space is a rank-one matrix;
    - the symmetric phase-encode amplitudes and the half-length pre-roll must
      centre the areas, and imaging() requires odd image sizes, so the centre
      sample has zero area and, weighted by its conjugate, the k-space is
      Hermitian: the point reflection through the centre conjugates it.

    The 'polyadic' case is the configuration the high-resolution example runs;
    the zeeman-liouv case is the second formalism the grumbler admits.
    """
    enable, formalism = PRODUCT_CASES[case]
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'enable': enable}
    inter = {'zeeman': {'scalar': [0.0]}}
    bas = {'formalism': formalism, 'approximation': 'none'}
    spin_system = test_spin_system(sys, inter, bas)

    # Random positive profiles along the three axes, none of them symmetric
    rng = np.random.default_rng(29)
    profile_x, profile_y, profile_z = (rng.uniform(0.5, 1.5, size=npts) for npts in NPTS)
    parameters = _parameters(spin_system)
    parameters['rho0_ph'] = [profile_x[:, None, None] * profile_y[None, :, None] * profile_z[None, None, :]]

    # Run the sequence the way the example does
    fid = imaging(spin_system, module.phase_enc_3d, parameters)
    plt.close('all')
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


@pytest.fixture(scope='module')
def unhushed_loop():
    """phase_enc_3d through imaging() with its reports unhushed and its loop run in this process.

    Hands back the loop body and its broadcast, as the sequence passed them to
    parfor, and the k-space the sequence returned.
    """
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'enable': []}
    inter = {'zeeman': {'scalar': [0.0]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    spin_system = test_spin_system(sys, inter, bas)

    # Record the loop body and its broadcast as the sequence hands them to parfor,
    # and run the loop in this process
    captured = {}

    def parfor_recorder(body, items, broadcast, *args, **kwargs):
        captured['body'] = body
        captured['broadcast'] = broadcast
        return [body(item, *broadcast) for item in items]

    # Unhushed, so that every report() call walks the call stack
    spin_system['sys']['output'] = 1
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'parfor', parfor_recorder)
        fid = imaging(spin_system, module.phase_enc_3d, _parameters(spin_system))
    plt.close('all')
    return {'body': captured['body'], 'broadcast': captured['broadcast'], 'fid': fid}


def test_phase_enc_3d_loop_body_gives_the_acquired_row(unhushed_loop):
    """The loop body, run again on its broadcast, gives the first row of the k-space the sequence returned.

    This is the step whose memory the next test measures.
    """
    body = unhushed_loop['body']
    fid = unhushed_loop['fid']
    row = body(0, *unhushed_loop['broadcast'])
    np.testing.assert_allclose(np.asarray(row).ravel(), fid[0, :], rtol=0, atol=1e-12 * np.abs(fid).max())


def test_phase_enc_3d_loop_body_frees_what_it_made_when_it_returns(unhushed_loop):
    """One phase-encoding step leaves nothing for the cyclic garbage collector to free.

    The loop body runs evolution() three times, and each call reports. As a
    MATLAB function frees its workspace on return, the body's generators,
    states and the trajectories its evolution() calls sample must be freed by
    reference counting when it returns. A pool worker runs one item after
    another and cannot rely on the collector having run between them, so
    memory that only the collector frees piles up from item to item. The step
    is run with the collector off and its reports unhushed, so that report()
    walks the call stack. The memory a collection then frees must be less than
    one state vector's.
    """
    body = unhushed_loop['body']
    broadcast = unhushed_loop['broadcast']

    # One complex state vector of the sample, the third broadcast item being the parameters
    state_bytes = 16 * int(np.prod(broadcast[2]['rho0'].shape))

    # A first call fills whatever caches the kernel keeps
    body(0, *broadcast)
    gc.collect()

    # The second call, run with the cyclic collector off, then a collection
    collector_was_on = gc.isenabled()
    gc.disable()
    tracemalloc.start()
    try:
        body(0, *broadcast)
        held_after_return = tracemalloc.get_traced_memory()[0]
        unreachable = gc.collect(0)
        held_after_collection = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
        if collector_was_on:
            gc.enable()

    # Nothing the step made waits for the collector
    freed_bytes = held_after_return - held_after_collection
    assert freed_bytes < state_bytes, (
        f'the collector freed {freed_bytes} bytes, {unreachable} objects; a state vector is {state_bytes}'
    )


def _image_size_spin_system():
    """One 1H with no offset in sphten-liouv, the system every k-space below is acquired from."""
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'enable': [], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [0.0]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return basis(create(sys, inter), bas)


@pytest.mark.parametrize(
    'image_size',
    [
        pytest.param([3.0, 5.0], id='float-list'),
        pytest.param(np.array([3.0, 5.0]), id='float-array'),
        pytest.param([np.float64(3), np.float64(5)], id='numpy-float-list'),
        pytest.param(np.array([3, 5], dtype=np.int64), id='int-array'),
        pytest.param([3.0, 5], id='mixed-list'),
    ],
)
def test_phase_enc_3d_whole_number_float_image_size_gives_the_integer_k_space(image_size):
    """image_size written as 3.0 and 5.0 passes the grumbler, as in MATLAB, and gives the integer run's k-space.

    The image size is first used after the slice selection, so the whole
    sequence runs. The caller's list keeps its floats.
    """
    spin_system = _image_size_spin_system()
    reference_parameters = _parameters(spin_system)
    reference = imaging(spin_system, module.phase_enc_3d, reference_parameters)
    plt.close('all')

    parameters = dict(_parameters(spin_system), image_size=image_size)
    fid = imaging(spin_system, module.phase_enc_3d, parameters)
    plt.close('all')

    assert fid.shape == (3, 5)
    np.testing.assert_array_equal(fid, reference)
    assert [type(size) for size in parameters['image_size']] == [type(size) for size in image_size]


def test_phase_enc_3d_hands_volplot_a_host_image_when_step_returns_device_states(monkeypatch):
    """Under 'gpu', the slice-selective inversion's `step()` returns a device state; the `evolution()` after it gathers
    at entry, so `fpl2phan` paints a host image and `volplot` receives a host array, with no gather of its own."""
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'enable': []}
    spin_system = test_spin_system(
        sys, {'zeeman': {'scalar': [0.0]}}, {'formalism': 'sphten-liouv', 'approximation': 'none'}
    )
    install_device_backend(monkeypatch)
    monkeypatch.setattr(module, 'step', device_step(module.step))
    images = []
    monkeypatch.setattr(module, 'volplot', lambda image, dims, *args: images.append(image))
    imaging(spin_system, _probe, _parameters(spin_system))
    plt.close('all')
    assert len(images) == 1
    assert type(images[0]) is np.ndarray


class _SliceDrawn(Exception):
    """Raised by the parfor stand-in: the slice figure is drawn, and the acquisition is not needed."""


def test_phase_enc_3d_titles_the_slice_as_ktitle_titles_it(monkeypatch):
    """phase_enc_3d.m draws the slice with volplot and titles it ktitle('after slice sel. and echo'): one axes carries
    the title, in bold, and ktitle called again on those axes changes neither its weight nor its size. The run stops
    at the acquisition loop, which comes after the figure."""
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'enable': []}
    spin_system = test_spin_system(
        sys, {'zeeman': {'scalar': [0.0]}}, {'formalism': 'sphten-liouv', 'approximation': 'none'}
    )

    def stop(*args, **kwargs):
        raise _SliceDrawn

    monkeypatch.setattr(module, 'parfor', stop)
    plt.close('all')
    try:
        with pytest.raises(_SliceDrawn):
            imaging(spin_system, _probe, _parameters(spin_system))
        titled = [
            axes
            for number in plt.get_fignums()
            for axes in plt.figure(number).axes
            if axes.get_title() == 'after slice sel. and echo'
        ]
        assert len(titled) == 1
        drawn = (titled[0].title.get_fontweight(), titled[0].title.get_fontsize())

        ktitle('after slice sel. and echo', ax=titled[0])

        assert drawn == (titled[0].title.get_fontweight(), titled[0].title.get_fontsize())
        assert drawn[0] == 'bold'
    finally:
        plt.close('all')
