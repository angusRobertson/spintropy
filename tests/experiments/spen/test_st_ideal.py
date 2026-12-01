"""The timing contract of `experiments/spen/st_ideal.py`'s `_grumble`.

`st_ideal.m` checks its two Stejskal-Tanner timings as the
`spendosy`/`spendosycosy` family checks theirs:

```matlab
elseif (numel(parameters.delta_sml)~=1)||(~isnumeric(parameters.delta_sml))||...
       (~isfloat(parameters.delta_sml))||(~isreal(parameters.delta_sml))||...
       (~isfinite(parameters.delta_sml))||(parameters.delta_sml<=0)
    error('parameters.delta_sml must be a positive finite real floating-point scalar.');
...
elseif parameters.delta_big<parameters.delta_sml-4*eps(parameters.delta_sml)
    error('parameters.delta_big must not be smaller than parameters.delta_sml.');
```

The relational guard is the one with consequences. `st_ideal.py` uses the
difference TWICE, symmetrically around the refocusing pulse --
`step(spin_system, L, rho, (delta_big - delta_sml) / 2)` at both sites -- so
`delta_big < delta_sml` would take two NEGATIVE-duration steps and return an
`abs()` intensity that looks entirely ordinary.

Coverage: SCOPE31-PARTIAL -- `_grumble` only. The sequence itself is exercised
by the corpus example `nmr_spen/conv_test.py`, which is also the only caller
and supplies `delta_sml=0.002`, `delta_big=0.050`.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic, basis, create, imaging, st_ideal, state
from spintropy.experiments.spen.st_ideal import _grumble

SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}}
MATRIX = sps.eye(2, format='csc')


def _parameters(**overrides):
    """The corpus caller's timings, from nmr_spen/conv_test.py."""
    parameters = {
        'rho0': np.zeros((2, 1)),
        'coil': np.zeros((2, 1)),
        'npts': 4,
        'g_amp': 1.0,
        'delta_sml': 0.002,
        'delta_big': 0.050,
        'spins': ['1H'],
    }
    parameters.update(overrides)
    return parameters


def _check(parameters):
    _grumble(SPIN_SYSTEM, parameters, MATRIX, MATRIX, MATRIX, MATRIX, [MATRIX, MATRIX, MATRIX])


class TestTheCorpusCallerIsStillAccepted:
    """Guard on everything below: a contract that refuses the only caller is
    not a hardening, it is a regression."""

    def test_the_conv_test_timings_pass(self):
        _check(_parameters())

    def test_equal_timings_are_the_boundary_and_are_accepted(self):
        """`delta_big<delta_sml-4*eps(delta_sml)` is a strict lower bound with
        a tolerance, so `delta_big==delta_sml` is legal."""
        _check(_parameters(delta_big=0.002))


class TestTheRelationalGuard:
    """`parameters.delta_big must not be smaller than parameters.delta_sml.`"""

    def test_a_shorter_diffusion_delay_is_refused(self):
        with pytest.raises(ValueError, match='must not be smaller than'):
            _check(_parameters(delta_big=0.001))

    def test_the_tolerance_is_the_spacing_at_delta_sml(self):
        """MATLAB's `eps(x)` is the spacing AT x, not `eps` -- `np.spacing`,
        not `np.finfo(float).eps`. For delta_sml of 0.002 the two differ by a
        factor of 512, so the wrong one would accept inputs MATLAB refuses."""
        delta_sml = 0.002
        _check(_parameters(delta_big=delta_sml - 2 * np.spacing(delta_sml)))
        with pytest.raises(ValueError, match='must not be smaller than'):
            _check(_parameters(delta_big=delta_sml - 8 * np.spacing(delta_sml)))


class TestTheScalarContracts:
    """`isnumeric && isfloat && isreal && isfinite && >0`, on both timings."""

    @pytest.mark.parametrize('field', ['delta_sml', 'delta_big'])
    @pytest.mark.parametrize(
        'value, why',
        [
            (0.0, 'zero is not positive'),
            (-0.05, 'negative'),
            (np.inf, 'not finite'),
            (np.nan, 'not finite'),
            (2, 'isfloat is false for an integer type'),
            (np.array([0.002, 0.05]), 'numel is not one'),
            (0.002 + 1j, 'isreal is false for a complex type'),
        ],
    )
    def test_a_malformed_timing_is_refused(self, field, value, why):
        with pytest.raises(ValueError, match='positive finite real floating-point scalar'):
            _check(_parameters(**{field: value}))

    @pytest.mark.parametrize('field, value', [('delta_sml', 0.002), ('delta_big', 0.050)])
    def test_a_single_precision_timing_is_accepted(self, field, value):
        """MATLAB `isfloat` covers `single` as well as `double`."""
        _check(_parameters(**{field: np.float32(value)}))


# ---------------------------------------------------------------------------
# H, R, K and F: MATLAB's isnumeric() and ismatrix() are overloaded true for a Polyadic
# ---------------------------------------------------------------------------

NPTS = 10


def _spin_system(enable: list) -> dict:
    """One proton in the spherical-tensor Liouville space formalism, with the given sys.enable."""
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush', 'enable': enable}
    inter = {'zeeman': {'scalar': [4.0]}}
    return basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})


def _imaging_parameters(spin_system: dict) -> dict:
    """The sequence's parameters and a ten-voxel sample, for imaging()."""
    return {
        'spins': ['1H'],
        'offset': 0,
        'dims': 0.015,
        'npts': NPTS,
        'deriv': ['period', 3],
        'u': np.zeros((NPTS, 1)),
        'diff': 0,
        'rlx_ph': [],
        'rlx_op': [],
        'rho0_ph': [np.ones((NPTS, 1))],
        'rho0_st': [state(spin_system, 'Lz', '1H')],
        'coil_ph': [np.ones((NPTS, 1))],
        'coil_st': [state(spin_system, 'L+', '1H')],
        'g_amp': 0.1,
        'delta_sml': 0.002,
        'delta_big': 0.050,
    }


def test_imaging_hands_polyadic_operators_when_polyadic_is_enabled():
    """The premise: the failing call of every polyadic run."""
    spin_system = _spin_system(['polyadic'])
    received = {}

    # A sequence that records its operands instead of running
    def recording_sequence(spin_system, parameters, H, R, K, G, F):
        received['operands'] = (H, R, K)

    imaging(spin_system, recording_sequence, _imaging_parameters(spin_system))
    assert all(isinstance(operand, Polyadic) for operand in received['operands'])


@pytest.mark.parametrize('slot', range(4))
def test_a_polyadic_operand_is_accepted_in_each_of_h_r_k_and_f(slot):
    operands = [MATRIX, MATRIX, MATRIX, MATRIX]
    operands[slot] = Polyadic([[Opium(1, 1), sps.csc_matrix(np.eye(2))]])
    _grumble(SPIN_SYSTEM, _parameters(), operands[0], operands[1], operands[2], operands[3], [MATRIX, MATRIX, MATRIX])


@pytest.mark.parametrize(
    'operand',
    [
        pytest.param('abc', id='character'),
        pytest.param(np.ones((2, 2), dtype=bool), id='dense-logical'),
        pytest.param(sps.csc_matrix(np.ones((2, 2), dtype=bool)), id='sparse-logical'),
        pytest.param(np.ones((2, 2, 1)), id='three-dimensional'),
        pytest.param([[1.0, 0.0], [0.0, 1.0]], id='list'),
    ],
)
@pytest.mark.parametrize('slot', range(4))
def test_an_operand_that_is_not_a_numeric_matrix_is_refused(slot, operand):
    operands = [MATRIX, MATRIX, MATRIX, MATRIX]
    operands[slot] = operand
    with pytest.raises(ValueError, match='H, R, K and F must be matrices.'):
        _grumble(
            SPIN_SYSTEM, _parameters(), operands[0], operands[1], operands[2], operands[3], [MATRIX, MATRIX, MATRIX]
        )


def test_a_polyadic_run_gives_the_intensity_of_the_default_run_and_of_matlab():
    """MATLAB R2025b, st_ideal.m, polyadic and not: the intensity is 2.50000000000001 and 2.50000000000004."""
    default_system = _spin_system([])
    polyadic_system = _spin_system(['polyadic'])
    default_intensity = imaging(default_system, st_ideal, _imaging_parameters(default_system))
    polyadic_intensity = imaging(polyadic_system, st_ideal, _imaging_parameters(polyadic_system))
    np.testing.assert_allclose(polyadic_intensity, default_intensity, rtol=1e-12)
    np.testing.assert_allclose(polyadic_intensity, 2.5, rtol=1e-12)
