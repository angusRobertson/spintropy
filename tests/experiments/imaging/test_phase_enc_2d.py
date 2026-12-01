"""Tests for experiments/imaging/phase_enc_2d.py. SCOPE31-PARTIAL

MATLAB numbers are doubles by default, so phase_enc_2d.m's grumbler admits ``image_size``
written as ``[101.0 105.0]``, and ``linspace``, ``zeros`` and ``1:image_size(1)`` then
run. phase_enc_2d()'s grumbler admits the same whole-number floats, which numpy's
``linspace`` count, ``zeros`` shape and ``range`` refuse.

The claims pinned here, run through the real ``imaging()`` context on a small sample:

- **A whole-number float image size gives exactly the integer size's image.** A list or an
  array of floats, numpy floats, or a mixture returns the same array as the integer list,
  element for element.
- **The image has the size the caller asked for.** One row for each phase encoding step and
  one column for each readout point.
- **The caller's image size is left alone.** Its floats are still floats afterwards.

Coverage: the image size. The sequence's pulses, gradients and apodisation are not pinned here.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, imaging, phase_enc_2d, state
from spintropy.experiments.imaging.phase_enc_2d import _grumble

# A small sample, with different extents on its two axes so that an axis slip shows
NPTS = [12, 11]
IMAGE_SIZE = [3, 5]


@pytest.fixture(scope='module')
def spin_system():
    """One 1H with no offset, in sphten-liouv, as phase_encoding_2d uses it."""
    sys = {'magnet': 5.9, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [0.0]}}
    return basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})


def _parameters(spin_system, image_size):
    """A silent sample: no relaxation, diffusion or flow, with the given image size."""
    parameters = {
        'spins': ['1H'],
        'decouple': [],
        'offset': 0.0,
        'image_size': image_size,
        'ro_grad_amp': 4.3e-3,
        'ro_grad_dur': 2e-3,
        'pe_grad_amp': 3.8e-3,
        'pe_grad_dur': 1e-3,
        't_echo': 0.01,
        'dims': [0.30, 0.25],
        'npts': list(NPTS),
        'deriv': ['period', 3],
        'rlx_ph': [np.zeros(NPTS)],
        'rlx_op': [sps.csc_matrix((4, 4), dtype=complex)],
        'rho0_ph': [np.random.default_rng(11).uniform(0.5, 1.5, size=NPTS)],
        'rho0_st': [state(spin_system, 'Lz', '1H')],
        'coil_ph': [np.ones(NPTS)],
        'coil_st': [state(spin_system, 'L+', '1H')],
    }
    return parameters


def _image(spin_system, image_size):
    """Run phase_enc_2d through imaging() and hand back the image and the caller's parameters."""
    parameters = _parameters(spin_system, image_size)
    mri = imaging(spin_system, phase_enc_2d, parameters)
    plt.close('all')
    return mri, parameters


def test_an_integer_image_size_gives_an_image_of_that_size(spin_system):
    mri, _ = _image(spin_system, list(IMAGE_SIZE))
    assert mri.shape == tuple(IMAGE_SIZE)
    assert np.abs(mri).max() > 0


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
def test_a_whole_number_float_image_size_gives_the_integer_image(spin_system, image_size):
    reference, _ = _image(spin_system, list(IMAGE_SIZE))
    mri, parameters = _image(spin_system, image_size)
    np.testing.assert_array_equal(mri, reference)
    assert [type(size) for size in parameters['image_size']] == [type(size) for size in image_size]


SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}}
MATRIX = sps.eye(2, format='csc')

# What the grumbler asks for after the spin list, which a list it accepts therefore reaches
NEXT_CLAUSE = "parameters['rho0'] field must be present."


def _check(spins) -> None:
    """Call the grumbler with consistent operands and a parameter dictionary that holds the spin list."""
    parameters = {'npts': [12, 11]}
    parameters['spins'] = spins
    _grumble(SPIN_SYSTEM, parameters, MATRIX, MATRIX, MATRIX, [MATRIX, MATRIX], MATRIX)


@pytest.mark.parametrize(
    'spins',
    [
        pytest.param(['1H'], id='one-name'),
        pytest.param(['1H', '13C'], id='two-names'),
        pytest.param(['1H', '13C', '31P'], id='three-names'),
    ],
)
def test_a_nonempty_list_of_strings_passes_the_spin_clause(spins):
    """phase_enc_2d.m accepts any nonempty cell array of character strings, and reads spins{1} alone."""
    with pytest.raises(ValueError) as excinfo:
        _check(spins)
    assert str(excinfo.value) == NEXT_CLAUSE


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
def test_anything_but_a_nonempty_list_of_strings_is_refused(spins):
    with pytest.raises(ValueError, match='must be a nonempty list of character strings'):
        _check(spins)


def _two_spin_image(spins: list, offset: list | float) -> np.ndarray:
    """Run the real sequence through imaging() on a 1H and 13C pair that holds magnetisation on both spins."""
    sys = {'magnet': 5.9, 'isotopes': ['1H', '13C'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [0.0, 0.0]}, 'coupling': {'scalar': [[0.0, 0.0], [0.0, 0.0]]}}
    spin_system = basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    parameters = _parameters(spin_system, list(IMAGE_SIZE))
    parameters['spins'] = spins
    parameters['offset'] = offset
    parameters['rlx_ph'] = []
    parameters['rlx_op'] = []
    parameters['rho0_ph'] = [parameters['rho0_ph'][0], np.ones(NPTS)]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H'), 3 * state(spin_system, 'Lz', '13C')]
    parameters['coil_ph'] = [np.ones(NPTS), np.ones(NPTS)]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H'), state(spin_system, 'L+', '13C')]
    mri = imaging(spin_system, phase_enc_2d, parameters)
    plt.close('all')
    return mri


def test_the_real_sequence_works_on_the_first_name_of_a_longer_list():
    """spins{1} alone reaches the pulse, so a second name changes nothing and the order of the names matters."""
    one_name = _two_spin_image(['1H'], 0.0)
    two_names = _two_spin_image(['1H', '13C'], [0.0, 0.0])
    other_first = _two_spin_image(['13C', '1H'], [0.0, 0.0])
    scale = np.abs(one_name).max()
    assert np.isfinite(scale) and scale > 0
    np.testing.assert_allclose(two_names, one_name, rtol=0, atol=1e-12 * scale)
    assert np.abs(other_first - one_name).max() > 1e-3 * scale
