"""The `delta_v` and `J` contracts of `experiments/singlets/s2m.py`, and its pulse train.

Spinach refuses a degenerate frequency difference with one clause:

```matlab
if (~isnumeric(delta_v))||(~isreal(delta_v))||(~isscalar(delta_v))||...
   (~isfinite(delta_v))||(delta_v==0)
    error('delta_v must be a non-zero finite real scalar.');
end
```

`delta_v` is the Zeeman frequency difference of the singlet-to-magnetisation
pulse train, and the body both divides by it and puts it under a square root,
so a zero would divide by zero and an infinity would give a pulse train with
zero-length delays and no loops.

The `J` clause immediately above it refuses a degenerate coupling, worded
identically in `m2s.m` and `s2m.m`:

```matlab
if (~isnumeric(J))||(~isreal(J))||(~isscalar(J))||...
   (~isfinite(J))||(J==0)
    error('J must be a non-zero finite real scalar.');
end
```

The lone 90-degree pulse takes the sign of J,
`rho=step(spin_system,Hx,rho,sign(J)*pi/2);`, so that a negative coupling
returns the same magnetisation as a positive one. The pulse schedule is pinned
below with a recording stand-in for `step`, and the physics with an identity:
flipping the sign of J in the Hamiltonian AND in the call must not change the
answer.

Coverage: SCOPE31-PARTIAL -- `_grumble`, the pulse schedule, and the
sign-of-J identity on the `s2m_example` system.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, hamiltonian, operator, singlet, state
from spintropy.experiments.singlets.s2m import _grumble

MATRIX = sps.eye(2, format='csc')
RHO = np.zeros((2, 1))

J_MESSAGE = r'^J must be a non-zero finite real scalar\.$'

# Three distinct operator objects, so a recording step() can tell them apart
L_OP = sps.eye(2, format='csc')
HX = 2 * L_OP
HY = 3 * L_OP


def _check(J, delta_v):
    _grumble(MATRIX, MATRIX, MATRIX, RHO, J, delta_v)


class TestAUsableFrequencyDifferenceIsAccepted:
    """Guard on everything below."""

    @pytest.mark.parametrize('delta_v', [10.0, -10.0, 1e-12, np.float64(250.0)])
    def test_a_non_zero_finite_real_scalar_passes(self, delta_v):
        _check(5.0, delta_v)


class TestTheHardenedRefusals:
    """'delta_v must be a non-zero finite real scalar.'"""

    @pytest.mark.parametrize(
        'delta_v, why',
        [
            (0.0, 'the divisor of the repetition count'),
            (-0.0, 'negative zero is still zero'),
            (np.float64(0.0), 'and so is a numpy zero'),
            (np.inf, 'gives t=0 and m1=0 silently'),
            (-np.inf, 'the same, with the other sign'),
            (np.nan, 'isfinite is false for NaN'),
        ],
    )
    def test_a_degenerate_frequency_difference_is_refused(self, delta_v, why):
        with pytest.raises(ValueError, match='delta_v must be a non-zero finite real scalar.'):
            _check(5.0, delta_v)

    def test_a_complex_value_is_still_refused_by_the_same_clause(self):
        """`isreal` is a condition of the same clause, so a complex value is
        refused under the clause's message."""
        with pytest.raises(ValueError, match='delta_v must be a non-zero finite real scalar.'):
            _check(5.0, 10.0j)

    def test_the_J_clause_keeps_its_own_message(self):
        """The two clauses are worded alike but are separate, so a
        bad J must be named as J. Without this, a copy-paste of the delta_v
        message over both clauses would pass."""
        with pytest.raises(ValueError, match=J_MESSAGE):
            _check(1.0j, 10.0)


class TestTheJClauseIsAlsoHardened:
    """'J must be a non-zero finite real scalar.'"""

    @pytest.mark.parametrize('J', [55, -55, 5.0, -5.0, np.float64(7.5), 1e-12])
    def test_a_non_zero_finite_real_scalar_coupling_passes(self, J):
        _check(J, 10.0)

    @pytest.mark.parametrize(
        'J, why',
        [
            (0.0, 'sign(J) sets the phase of the lone pulse'),
            (-0.0, 'negative zero is still zero'),
            (np.float64(0.0), 'and so is a numpy zero'),
            (0, 'and an integer zero'),
            (np.inf, 'isfinite is false for either infinity'),
            (-np.inf, 'the same, with the other sign'),
            (np.nan, 'and for NaN'),
        ],
    )
    def test_a_degenerate_coupling_is_refused(self, J, why):
        with pytest.raises(ValueError, match=J_MESSAGE):
            _check(J, 10.0)


def _recorder(record: list):
    """A stand-in for step() that logs (operator name, time step) and leaves rho alone."""
    name_of = {id(L_OP): 'L', id(HX): 'Hx', id(HY): 'Hy'}

    def fake(spin_system, L, rho, time_step):
        record.append((name_of[id(L)], time_step))
        return rho

    return fake


class TestThePulseTrain:
    @pytest.mark.parametrize(
        'J, delta_v, m1',
        [
            (55.0, 6.0, 14),
            (-55.0, 6.0, 14),
            (55.0, -6.0, 14),
            (-55.0, -6.0, 14),
            (55.0, 5.0, 18),
            (-55.0, -5.0, 18),
        ],
    )
    def test_the_pulse_schedule(self, monkeypatch, J, delta_v, m1):
        """|J| and |delta_v| set the loop counts, sign(J) only the lone Hx pulse.

        floor(pi*55/12) = 14 is even; floor(pi*55/10) = 17 is odd and is
        rounded up to 18 by the parity fix-up.
        """
        mod = importlib.import_module('spintropy.experiments.singlets.s2m')
        record: list = []
        monkeypatch.setattr(mod, 'step', _recorder(record))
        mod.s2m({}, L_OP, HX, HY, RHO, J, delta_v)
        t = 1.0 / (4.0 * np.sqrt(55.0**2 + delta_v**2))
        lone = np.pi / 2 if J > 0 else -np.pi / 2
        echo = [('L', t), ('Hx', np.pi), ('L', t)]
        expected = (m1 // 2) * echo + [('L', t), ('Hx', lone)] + m1 * echo + [('Hy', np.pi / 2)]
        assert [name for name, _ in record] == [name for name, _ in expected]
        assert [time for _, time in record] == pytest.approx([time for _, time in expected], rel=1e-15, abs=0)

    def test_a_zero_coupling_is_refused_before_any_pulse(self, monkeypatch):
        """The J == 0 refusal is reached from the public entry point."""
        mod = importlib.import_module('spintropy.experiments.singlets.s2m')

        def fake(spin_system, L, rho, time_step):
            raise AssertionError('step() reached with J == 0')

        monkeypatch.setattr(mod, 'step', fake)
        with pytest.raises(ValueError, match=J_MESSAGE):
            mod.s2m({}, L_OP, HX, HY, RHO, 0.0, 6.0)


def _longitudinal_magnetisation(J: float) -> float:
    """s2m_example.m with the coupling J in the Hamiltonian AND in the call."""
    mod = importlib.import_module('spintropy.experiments.singlets.s2m')
    sys = {'magnet': 9.4, 'isotopes': ['13C', '13C'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [0.03, -0.03]}, 'coupling': {'scalar': [[None, J], [None, None]]}}
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    Cx = operator(spin_system, 'Lx', '13C')
    Cy = operator(spin_system, 'Ly', '13C')
    rho0 = singlet(spin_system, 0, 1)
    coil = state(spin_system, 'Lz', 'all')
    rho = mod.s2m(spin_system, H, Cx, Cy, rho0, J, 6.0)
    result = coil.conj().T @ rho
    if sps.issparse(result):
        result = result.toarray()
    return float(np.real(np.asarray(result).item()))


class TestTheSignOfJ:
    def test_the_sign_of_J_does_not_change_the_answer(self):
        """Flipping J in the Hamiltonian and in the call is a symmetry of the sequence.

        Without sign(J) on the lone pulse the answer changes sign, which is
        what the patched probe in the message of Spinach's `306aa9a1` printed:
        -0.24075 at J = -55.
        """
        assert _longitudinal_magnetisation(-55.0) == pytest.approx(_longitudinal_magnetisation(55.0), rel=1e-10)

    def test_upstreams_printed_value_is_reproduced(self):
        """Spinach's own probe of this system printed 'Control (J=+55, delta_v=+6): 0.24075+8.0008e-17i' (5 s.f.).

        The probe and its output are in the message of Spinach's `306aa9a1`.
        """
        assert _longitudinal_magnetisation(55.0) == pytest.approx(0.24075, rel=1e-4)


class TestABooleanIsNotNumeric:
    """`isnumeric(true)` is false in MATLAB, so `J` and `delta_v` refuse a boolean."""

    @pytest.mark.parametrize('flag', [True, np.bool_(True)])
    def test_a_boolean_coupling_is_refused(self, flag):
        with pytest.raises(ValueError, match=J_MESSAGE):
            _check(flag, 5.0)

    @pytest.mark.parametrize('flag', [True, np.bool_(True)])
    def test_a_boolean_frequency_difference_is_refused(self, flag):
        with pytest.raises(ValueError, match=r'^delta_v must be a non-zero finite real scalar\.$'):
            _check(5.0, flag)

    @pytest.mark.parametrize('value', [1, 1.0, np.int64(1), np.float64(1.0)])
    def test_a_number_that_passed_still_passes(self, value):
        _check(value, value)


class TestTheRepetitionCountFloorsRatherThanRounds:
    def test_a_fraction_above_one_half_with_an_even_floor(self, monkeypatch):
        """pi*55/16 = 10.80: floor 10 is even and stays; round would give 11 and then 12."""
        mod = importlib.import_module('spintropy.experiments.singlets.s2m')
        record: list = []
        monkeypatch.setattr(mod, 'step', _recorder(record))
        mod.s2m({}, L_OP, HX, HY, RHO, 55.0, 8.0)
        assert [name for name, _ in record].count('Hx') == 10 // 2 + 1 + 10
