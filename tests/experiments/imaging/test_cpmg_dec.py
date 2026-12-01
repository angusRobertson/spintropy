"""Tests for experiments/imaging/cpmg_dec.py. SCOPE31-PARTIAL

MATLAB numbers are doubles by default, so cpmg_dec.m's grumbler admits ``npulses``
written as ``48.0``, and ``1:parameters.npulses-1`` then runs. cpmg_dec()'s grumbler
admits the same whole-number float, which numpy's ``range`` refuses.

The claims pinned here, run through the real ``imaging()`` context on a small sample:

- **A whole-number float pulse count gives exactly the integer count's image.** Float,
  numpy float and 0-d array spellings return the same array as the int spelling, element
  for element.
- **The image has the sample's size.** One pixel for each point of ``npts``.
- **The caller's pulse count is left alone.** A float is still a float afterwards.

Coverage: the pulse count. The pulses, delays and the readout of the state are not pinned here.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps

from _device_standin import device_step, install_device_backend
from spintropy import basis, create, cpmg_dec, imaging, state

# A small sample, with different extents on its two axes so that an axis slip shows
NPTS = [12, 11]
NPULSES = 4


@pytest.fixture(scope='module')
def spin_system():
    """One 1H in sphten-liouv, as bright_fat_effect_cpmg uses its protons."""
    sys = {'magnet': 3.0, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [1.0]}}
    return basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})


def _image(spin_system, npulses):
    """Run cpmg_dec through imaging() and hand back the image and the caller's parameters."""
    parameters = {
        'spins': ['1H'],
        'decouple': [],
        'offset': 0.0,
        'npulses': npulses,
        'dec_time': 80e-3,
        'dims': [0.30, 0.25],
        'npts': list(NPTS),
        'deriv': ['period', 3],
        'rlx_ph': [],
        'rlx_op': [],
        'rho0_ph': [np.random.default_rng(5).uniform(0.5, 1.5, size=NPTS)],
        'rho0_st': [state(spin_system, 'Lz', '1H')],
        'coil_ph': [np.ones(NPTS)],
        'coil_st': [state(spin_system, 'Lx', '1H')],
        'u': np.zeros(NPTS),
        'v': np.zeros(NPTS),
        'diff': 0,
    }
    mri = imaging(spin_system, cpmg_dec, parameters)
    plt.close('all')
    return mri, parameters


def test_an_integer_pulse_count_gives_an_image_of_the_samples_size(spin_system):
    mri, _ = _image(spin_system, NPULSES)
    assert mri.shape == tuple(NPTS)
    assert np.abs(mri).max() > 0


@pytest.mark.parametrize(
    'npulses',
    [
        pytest.param(float(NPULSES), id='float'),
        pytest.param(np.float64(NPULSES), id='numpy-float'),
        pytest.param(np.array(float(NPULSES)), id='zero-d-float-array'),
        pytest.param(np.int64(NPULSES), id='numpy-int'),
    ],
)
def test_a_whole_number_float_pulse_count_gives_the_integer_image(spin_system, npulses):
    reference, _ = _image(spin_system, NPULSES)
    mri, parameters = _image(spin_system, npulses)
    np.testing.assert_array_equal(mri, reference)
    assert type(parameters['npulses']) is type(npulses)


# ---------------------------------------------------------------------------
# The grumbler's forms: zeeman-liouv, a longer spin list, a sparse initial state
# ---------------------------------------------------------------------------


def _phantom() -> np.ndarray:
    """A deterministic, asymmetric phantom, so that MATLAB's run can be made on the same one."""
    x, y = np.meshgrid(np.arange(NPTS[0]), np.arange(NPTS[1]), indexing='ij')
    return 0.5 + np.mod(3 * x + 7 * y, 10) / 10


def _spin_system(formalism: str) -> dict:
    """One 1H at 3 T with a 1 Hz offset, in the given formalism."""
    sys = {'magnet': 3.0, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [1.0]}}
    return basis(create(sys, inter), {'formalism': formalism, 'approximation': 'none'})


def _problem(spin_system: dict) -> dict:
    """What imaging() hands the sequence for the fixed phantom, with the sequence parameters."""
    received: dict = {}

    # A stand-in sequence that keeps the context's operands
    def keep(spin_system, parameters, H, R, K, G, F):
        received.update(parameters=parameters, operands=(H, R, K, G, F))
        return None

    parameters = {
        'spins': ['1H'],
        'decouple': [],
        'offset': 0.0,
        'npulses': NPULSES,
        'dec_time': 80e-3,
        'dims': [0.30, 0.25],
        'npts': list(NPTS),
        'deriv': ['period', 3],
        'rlx_ph': [],
        'rlx_op': [],
        'rho0_ph': [_phantom()],
        'rho0_st': [state(spin_system, 'Lz', '1H')],
        'coil_ph': [np.ones(NPTS)],
        'coil_st': [state(spin_system, 'Lx', '1H')],
        'u': np.zeros(NPTS),
        'v': np.zeros(NPTS),
        'diff': 0,
    }
    imaging(spin_system, keep, parameters)
    return received


def _run(spin_system: dict, problem: dict, **overrides) -> np.ndarray:
    """Run cpmg_dec on the problem's operands, with some parameters replaced."""
    parameters = dict(problem['parameters'])
    parameters.update(overrides)
    H, R, K, G, F = problem['operands']
    mri = cpmg_dec(spin_system, parameters, H, R, K, G, F)
    plt.close('all')
    return mri


@pytest.fixture(scope='module')
def sphten():
    """The sphten-liouv system, its operands and its image."""
    spin_system = _spin_system('sphten-liouv')
    problem = _problem(spin_system)
    return spin_system, problem, _run(spin_system, problem)


@pytest.fixture(scope='module')
def zeeman():
    """The zeeman-liouv system, its operands and its image."""
    spin_system = _spin_system('zeeman-liouv')
    problem = _problem(spin_system)
    return spin_system, problem, _run(spin_system, problem)


def test_a_zeeman_liouv_system_is_accepted_and_the_image_is_twice_the_sphten_liouv_one(sphten, zeeman):
    """The formalisms normalise states differently: MATLAB's zeeman-liouv image is 2 times its sphten-liouv one."""
    _, _, reference = sphten
    _, _, mri = zeeman
    scale = np.abs(reference).max()
    assert scale > 0
    np.testing.assert_allclose(mri, 2 * reference, rtol=0, atol=1e-10 * scale)


def test_the_sphten_liouv_image_is_the_one_matlab_computes(sphten):
    """MATLAB R2025b, cpmg_dec.m on this problem: sum of moduli 31.2, m(1,1) 0.125, m(5,7) 0.225, m(12,11) 0.2."""
    _, _, mri = sphten
    np.testing.assert_allclose(np.abs(mri).sum(), 31.2, rtol=1e-10)
    np.testing.assert_allclose([mri[0, 0], mri[4, 6], mri[11, 10]], [0.125, 0.225, 0.2], rtol=1e-10)


def test_the_zeeman_liouv_image_is_the_one_matlab_computes(zeeman):
    """MATLAB R2025b, cpmg_dec.m in zeeman-liouv: sum of moduli 62.4, m(1,1) 0.25, m(5,7) 0.45, m(12,11) 0.4."""
    _, _, mri = zeeman
    np.testing.assert_allclose(np.abs(mri).sum(), 62.4, rtol=1e-10)
    np.testing.assert_allclose([mri[0, 0], mri[4, 6], mri[11, 10]], [0.25, 0.45, 0.4], rtol=1e-10)


def test_the_formalism_gate_names_both_formalisms(sphten):
    spin_system, problem, _ = sphten
    wrong = {'bas': {'formalism': 'zeeman-hilb'}}
    H, R, K, G, F = problem['operands']
    with pytest.raises(ValueError, match='only available in sphten-liouv and zeeman-liouv formalisms'):
        cpmg_dec(wrong, problem['parameters'], H, R, K, G, F)


def test_a_longer_spin_list_works_on_its_first_name(sphten):
    """spins{1} is all that cpmg_dec.m reads, so a second name changes nothing."""
    spin_system, problem, reference = sphten
    mri = _run(spin_system, problem, spins=['1H', '13C'])
    np.testing.assert_array_equal(mri, reference)


@pytest.mark.parametrize(
    'spins',
    [
        pytest.param([], id='empty'),
        pytest.param('1H', id='string'),
        pytest.param(('1H',), id='tuple'),
        pytest.param(['1H', 3], id='second-not-a-string'),
        pytest.param([3, '1H'], id='first-not-a-string'),
    ],
)
def test_a_spin_list_that_is_not_a_nonempty_list_of_strings_is_refused(sphten, spins):
    spin_system, problem, _ = sphten
    with pytest.raises(ValueError, match='must be a nonempty list of character strings'):
        _run(spin_system, problem, spins=spins)


def test_a_sparse_initial_state_is_accepted_and_gives_the_dense_image(sphten):
    """MATLAB's isnumeric is true for a sparse double, and imaging.m builds rho0 that way."""
    spin_system, problem, reference = sphten
    rho0 = sps.csc_matrix(np.asarray(problem['parameters']['rho0']).reshape(-1, 1))
    mri = _run(spin_system, problem, rho0=rho0)
    np.testing.assert_allclose(mri, reference, rtol=0, atol=1e-12 * np.abs(reference).max())


@pytest.mark.parametrize(
    'rho0',
    [
        pytest.param(sps.csc_matrix(np.ones((3, 1), dtype=bool)), id='sparse-logical'),
        pytest.param(np.ones(3, dtype=bool), id='dense-logical'),
        pytest.param('abc', id='character'),
    ],
)
def test_an_initial_state_that_is_not_numeric_is_refused(sphten, rho0):
    spin_system, problem, _ = sphten
    with pytest.raises(ValueError, match="parameters\\['rho0'\\] must be numeric"):
        _run(spin_system, problem, rho0=rho0)


def test_a_device_state_gives_the_host_image_on_the_host(spin_system, monkeypatch):
    """Under 'gpu', `step()` leaves the echo train's state on the device, and `fpl2phan` paints a device image from it,
    as `fpl2phan.m` does; the image is gathered as it leaves the pulse sequence, whose callers are host code."""
    import spintropy.experiments.imaging.cpmg_dec as cpmg_module

    host, _ = _image(spin_system, 4)
    install_device_backend(monkeypatch)
    monkeypatch.setattr(cpmg_module, 'step', device_step(cpmg_module.step))
    device, _ = _image(spin_system, 4)
    assert type(device) is np.ndarray
    np.testing.assert_array_equal(device, host)
