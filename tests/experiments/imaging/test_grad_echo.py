"""Tests for experiments/imaging/grad_echo.py.

grad_echo.m accepts any nonempty cell array of character strings as parameters.spins and reads
spins{1} alone.

The claims pinned here:

- **A nonempty list of strings passes the spin clause**, one name or several, and the
  grumbler goes on to the next clause.
- **Anything else is refused** with the message of the .m: an empty list, a string, a tuple,
  and a list holding a non-string at any position.
- **A list of two names gives grad_echo.m's fid on its first name**, through imaging(), in
  either order, and a second name changes nothing.

Coverage: the spin clause and the sequence on a two-spin list. The sequence's physics on a
sample of its usual size is checked by the corpus examples that call it.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, grad_echo, imaging, state
from spintropy.experiments.imaging.grad_echo import _grumble


SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}}
MATRIX = sps.eye(2, format='csc')

# What the grumbler asks for after the spin list, which a list it accepts therefore reaches
NEXT_CLAUSE = "parameters['npts'] field must be present."


def _check(spins) -> None:
    """Call the grumbler with consistent operands and a parameter dictionary that holds the spin list."""
    parameters = {}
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
    """grad_echo.m accepts any nonempty cell array of character strings, and reads spins{1} alone."""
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


def _fid(spins: list, offset: list | float) -> np.ndarray:
    """Run the sequence through imaging() on a 1H and 13C pair whose two spins carry different initial populations."""
    sys = {'magnet': 3.0, 'isotopes': ['1H', '13C'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': [[0.0, 0.0], [0.0, 0.0]]}}
    spin_system = basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    npts = 12
    parameters = {
        'spins': spins,
        'offset': offset,
        'g_amp': 5e-6,
        'g_step_dur': 2e-4,
        'g_n_steps': 4,
        'dims': 0.30,
        'npts': npts,
        'deriv': ['period', 3],
        'rlx_ph': [],
        'rlx_op': [],
        'u': np.ones((npts, 1)),
        'diff': 1e-6,
        'rho0_ph': [np.ones((npts, 1)), np.ones((npts, 1))],
        'rho0_st': [state(spin_system, 'Lz', '1H'), 3 * state(spin_system, 'Lz', '13C')],
        'coil_ph': [np.ones((npts, 1)), np.ones((npts, 1))],
        'coil_st': [state(spin_system, 'L+', '1H'), state(spin_system, 'L+', '13C')],
    }
    return np.ravel(imaging(spin_system, grad_echo, parameters))


@pytest.mark.parametrize(
    'spins, sum_of_moduli, third_point',
    [
        pytest.param(['1H', '13C'], 26.942890268249883, 1.7108138973573384 + 2.459734239442283j, id='proton-first'),
        pytest.param(['13C', '1H'], 80.98915258803837, 7.963920664098086 + 4.190818995799502j, id='carbon-first'),
    ],
)
def test_a_list_of_two_names_gives_matlabs_fid_on_its_first_name(spins, sum_of_moduli, third_point):
    """MATLAB R2025b, grad_echo.m through imaging.m: the pulse is on spins{1}, so the order of names decides the fid."""
    fid = _fid(spins, [0.0, 0.0])
    assert fid.shape == (9,)
    np.testing.assert_allclose(np.abs(fid).sum(), sum_of_moduli, rtol=1e-10)
    np.testing.assert_allclose(fid[2], third_point, rtol=1e-9)


def test_a_second_name_changes_nothing():
    np.testing.assert_allclose(_fid(['1H', '13C'], [0.0, 0.0]), _fid(['1H'], 0.0), rtol=0, atol=1e-12)
