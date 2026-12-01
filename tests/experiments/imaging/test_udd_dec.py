"""Tests for experiments/imaging/udd_dec.py.

udd_dec.m accepts a ``zeeman-liouv`` spin system as well as ``sphten-liouv``, since the
sequence uses only ``operator``, ``step``, ``uhrig_times`` and ``fpl2phan``, all of which
work in both Liouville spaces, and so must the grumbler here.

The claims pinned here, run through the real ``imaging()`` context on a small sample:

- **A zeeman-liouv system is accepted**, with the message of the ``.m`` for any other
  formalism.
- **The image is twice the sphten-liouv image.** The two Liouville spaces normalise their state
  vectors differently, and MATLAB's zeeman-liouv phantom is 2 times its sphten-liouv one.
- **Both images are the ones MATLAB computes** on the same sample (its values are in the tests).

Coverage: the formalism gate and one run of the sequence in each formalism.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from _device_standin import device_step, install_device_backend
from spintropy import basis, create, imaging, state, udd_dec
from spintropy.experiments.imaging.udd_dec import _grumble

NPTS = [12, 11]
NPULSES = 4


def _spin_system(formalism: str) -> dict:
    """One 1H at 3 T with a 1 Hz offset, in the given formalism."""
    sys = {'magnet': 3.0, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [1.0]}}
    return basis(create(sys, inter), {'formalism': formalism, 'approximation': 'none'})


def _image(spin_system: dict) -> np.ndarray:
    """Run udd_dec through imaging() on a deterministic, asymmetric phantom."""
    x, y = np.meshgrid(np.arange(NPTS[0]), np.arange(NPTS[1]), indexing='ij')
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
        'rho0_ph': [0.5 + np.mod(3 * x + 7 * y, 10) / 10],
        'rho0_st': [state(spin_system, 'Lz', '1H')],
        'coil_ph': [np.ones(NPTS)],
        'coil_st': [state(spin_system, 'Lx', '1H')],
        'u': np.zeros(NPTS),
        'v': np.zeros(NPTS),
        'diff': 0,
    }
    mri = imaging(spin_system, udd_dec, parameters)
    plt.close('all')
    return mri


@pytest.fixture(scope='module')
def sphten_image() -> np.ndarray:
    return _image(_spin_system('sphten-liouv'))


@pytest.fixture(scope='module')
def zeeman_image() -> np.ndarray:
    return _image(_spin_system('zeeman-liouv'))


def test_a_zeeman_liouv_system_is_accepted_and_the_image_is_twice_the_sphten_liouv_one(sphten_image, zeeman_image):
    """The formalisms normalise states differently: MATLAB's zeeman-liouv image is 2 times its sphten-liouv one."""
    assert zeeman_image.shape == tuple(NPTS)
    scale = np.abs(sphten_image).max()
    assert scale > 0
    np.testing.assert_allclose(zeeman_image, 2 * sphten_image, rtol=0, atol=1e-10 * scale)


def test_the_sphten_liouv_image_is_the_one_matlab_computes(sphten_image):
    """MATLAB R2025b, udd_dec.m on this problem: sum of moduli 31.2, m(1,1) 0.125, m(5,7) 0.225, m(12,11) 0.2."""
    np.testing.assert_allclose(np.abs(sphten_image).sum(), 31.2, rtol=1e-10)
    np.testing.assert_allclose(
        [sphten_image[0, 0], sphten_image[4, 6], sphten_image[11, 10]], [0.125, 0.225, 0.2], rtol=1e-10
    )


def test_the_zeeman_liouv_image_is_the_one_matlab_computes(zeeman_image):
    """MATLAB R2025b, udd_dec.m in zeeman-liouv: sum of moduli 62.4, m(1,1) 0.25, m(5,7) 0.45, m(12,11) 0.4."""
    np.testing.assert_allclose(np.abs(zeeman_image).sum(), 62.4, rtol=1e-10)
    np.testing.assert_allclose(
        [zeeman_image[0, 0], zeeman_image[4, 6], zeeman_image[11, 10]], [0.25, 0.45, 0.4], rtol=1e-10
    )


def test_a_formalism_that_is_neither_is_refused_with_the_message_of_the_m():
    wrong = {'bas': {'formalism': 'zeeman-hilb'}}
    with pytest.raises(ValueError, match='only available in sphten-liouv and zeeman-liouv formalisms'):
        _grumble(wrong, {}, None, None, None, [], None)


def test_a_device_state_gives_the_host_image_on_the_host(monkeypatch):
    """Under 'gpu', `step()` leaves the decoupling train's state on the device, and `fpl2phan` paints a device image
    from it, as `fpl2phan.m` does; the image is gathered as it leaves the pulse sequence, whose callers are host
    code."""
    import spintropy.experiments.imaging.udd_dec as udd_module

    spin_system = _spin_system('sphten-liouv')
    host = _image(spin_system)
    install_device_backend(monkeypatch)
    monkeypatch.setattr(udd_module, 'step', device_step(udd_module.step))
    device = _image(spin_system)
    assert type(device) is np.ndarray
    np.testing.assert_array_equal(device, host)
