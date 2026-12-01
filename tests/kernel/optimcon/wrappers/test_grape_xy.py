"""`grape_xy`'s `_grumble`, the basis arm, and the freeze/basis guard.

Target: src/spintropy/kernel/optimcon/wrappers/grape_xy.py

**This file pins the refusal contract only.** `grape_xy`'s numerical behaviour
needs a built `spin_system['control']`, an `ensemble` and a `penalty` chain, and
is covered end to end through
`src/spintropy/tests/kernel/test_dynamic_optimcon_remaining.py` and the
optimal-control examples. What is pinned here is the part those do NOT reach:
the validation clauses, and the two refusals that sit above the physics.

`TestTheFreezeBasisGuard` calls `grape_xy` itself rather than `_grumble`,
because the guard lives in the function body. It stubs
the lazily resolved `ensemble` so that "control got past the guard" is an
observable outcome rather than an inference from a downstream crash.

The grumble's basis arm is the pair of clauses that fires when
`spin_system.control.basis` is present:

```matlab
if size(spin_system.control.basis,2)~=spin_system.control.pulse_ntpts
    error(['the number of columns in control.basis must be ' ...]);
end
if size(waveform,2)~=size(spin_system.control.basis,1)
    error(['waveform must have one column per basis function, i.e. ' ...]);
end
```

**A clause that nothing reaches passes every test it has**, which is why these
tests reach both.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.kernel.optimcon.wrappers.grape_xy import _grumble, grape_xy

NCONTROLS = 2
NTPTS = 8
NWAVES = 3


def _control(basis=None, pulse_ntpts=NTPTS, ncontrols=NCONTROLS, operators=NCONTROLS):
    """The `control` fields `_grumble` reads, and nothing else.

    `operators` is still populated because `optimcon()` still populates it; it
    is carried separately from `ncontrols` so that a test can set the two to
    different values and pin which one `_grumble` counts.
    """

    control = {
        'operators': [np.eye(2) for _ in range(operators)],
        'ncontrols': ncontrols,
        'pulse_ntpts': pulse_ntpts,
    }
    if basis is not None:
        control['basis'] = basis
    return {'control': control}


def _basis(nwaves=NWAVES, ntpts=NTPTS):
    """A (nwaves, ntpts) basis, the orientation the `.m`'s `nwaves=size(spin_system.control.basis,1)` reads."""

    rng = np.random.default_rng(44)
    return rng.standard_normal((nwaves, ntpts))


class TestTheBasisArm:
    """Present `basis`: the waveform is counted in basis functions, not steps."""

    def test_a_waveform_with_one_column_per_basis_function_is_accepted(self):
        _grumble(_control(_basis()), np.zeros((NCONTROLS, NWAVES)))

    def test_a_waveform_counted_in_TIME_POINTS_is_refused(self):
        """The mistake the clause exists to catch.

        Without `basis` a waveform is `(ncontrols, pulse_ntpts)`. With one it is
        `(ncontrols, nwaves)`. Passing the first shape while a basis is set is
        the natural error, and without the clause it reaches the body and
        produces a wrongly shaped `waveform @ basis`.
        """

        with pytest.raises(ValueError, match='waveform must have one column per basis function, i.e. 3 columns.'):
            _grumble(_control(_basis()), np.zeros((NCONTROLS, NTPTS)))

    @pytest.mark.parametrize('ncols', [1, 2, 4, 9])
    def test_any_other_column_count_is_refused(self, ncols):
        with pytest.raises(ValueError, match='waveform must have one column per basis function'):
            _grumble(_control(_basis()), np.zeros((NCONTROLS, ncols)))

    def test_a_basis_of_the_wrong_width_is_refused_first(self):
        """The basis-width clause fires before the column-count one, so a bad basis is named as such."""

        with pytest.raises(ValueError, match='the number of columns in control.basis must be 8'):
            _grumble(_control(_basis(ntpts=NTPTS + 1)), np.zeros((NCONTROLS, NWAVES)))

    def test_the_basis_clause_wins_even_when_the_waveform_is_also_wrong(self):
        """Both are wrong; the message must be about the basis."""

        with pytest.raises(ValueError, match='the number of columns in control.basis must be 8'):
            _grumble(_control(_basis(nwaves=5, ntpts=3)), np.zeros((NCONTROLS, 99)))


class TestTheNoBasisArm:
    """Absent `basis`: the pre-existing arm, so the two cannot be confused."""

    def test_a_waveform_of_pulse_ntpts_columns_is_accepted(self):
        _grumble(_control(), np.zeros((NCONTROLS, NTPTS)))

    def test_any_other_column_count_is_refused(self):
        with pytest.raises(ValueError, match='waveform must have 8 columns.'):
            _grumble(_control(), np.zeros((NCONTROLS, NWAVES)))

    def test_the_two_arms_give_DIFFERENT_messages_for_the_same_waveform(self):
        """The discriminating test: one waveform, two `control` dictionaries.

        `(NCONTROLS, NTPTS)` is correct without a basis and wrong with one; the
        reverse holds for `(NCONTROLS, NWAVES)`. If the basis arm were dead, one
        of these two would raise the other's message.
        """

        wave_steps = np.zeros((NCONTROLS, NTPTS))
        wave_basis = np.zeros((NCONTROLS, NWAVES))

        _grumble(_control(), wave_steps)
        _grumble(_control(_basis()), wave_basis)

        with pytest.raises(ValueError, match='one column per basis function'):
            _grumble(_control(_basis()), wave_steps)
        with pytest.raises(ValueError, match='waveform must have 8 columns.'):
            _grumble(_control(), wave_basis)


class TestTheClausesAbove:
    """The three clauses before the basis arm, so the ordering is pinned too."""

    def test_a_missing_control_field_is_refused(self):
        with pytest.raises(ValueError, match='control data missing from spin_system, run optimcon\\(\\) first.'):
            _grumble({}, np.zeros((NCONTROLS, NTPTS)))

    def test_a_complex_waveform_is_refused(self):
        with pytest.raises(ValueError, match='waveform must be an array of real numbers.'):
            _grumble(_control(), np.zeros((NCONTROLS, NTPTS), dtype=complex))

    def test_a_wrong_row_count_is_refused(self):
        with pytest.raises(ValueError, match='the number of rows in waveform must be equal to the number of controls.'):
            _grumble(_control(), np.zeros((NCONTROLS + 1, NTPTS)))


class TestTheControlCountComesFromNcontrols:
    """The `.m`'s grumble reads `spin_system.control.ncontrols`, not `numel(control.operators)`.

    `control.operators` is a worker-resident frozen field
    that `optimcon()` deletes from the structure it returns, so a client-side
    wrapper that counted `operators` would raise `KeyError` rather than validate.
    The discriminating test sets the two counts to DIFFERENT values: if
    `_grumble` counted `operators`, the first of these would raise and the
    second would not.
    """

    def test_the_row_count_is_checked_against_ncontrols(self):
        with pytest.raises(ValueError, match='the number of rows in waveform must be equal to the number of controls.'):
            _grumble(_control(ncontrols=NCONTROLS + 1, operators=NCONTROLS), np.zeros((NCONTROLS, NTPTS)))

    def test_a_stale_operators_list_of_the_wrong_length_is_ignored(self):
        _grumble(_control(ncontrols=NCONTROLS, operators=NCONTROLS + 3), np.zeros((NCONTROLS, NTPTS)))

    def test_operators_may_be_absent_altogether(self):
        """The state `optimcon()` leaves behind once the field is frozen out."""

        spin_system = _control()
        del spin_system['control']['operators']
        _grumble(spin_system, np.zeros((NCONTROLS, NTPTS)))


class TestTheFreezeBasisGuard:
    """The `.m`'s freeze/basis guard: a freeze mask and a waveform basis cannot be combined.

    A freeze mask indexes TIME POINTS; a waveform basis mixes them, so a mask
    applied to basis coefficients is silently meaningless. The guard sits in
    `grape_xy` rather than in `_grumble` because that is where the `.m` puts it,
    and `grape_xy` is the choke point every basis evaluation passes through --
    `grape_phase` reaches it with the mask it doubled. `grape_curv` does not:
    it clears the mask on its own copy before calling `grape_xy`, and refuses
    the combination in its own grumble (pinned in `test_grape_curv.py`).

    The two representations of "absent" are NOT the same, which is the whole
    difficulty: `optimcon()` stores an absent `basis` as `None` and an absent
    `freeze` as `np.array([], dtype=bool)`. A guard written `freeze is not None`
    would fire on every basis run; one written `if freeze:` raises
    `ValueError: The truth value of an empty array is ambiguous`. Both of those
    pass every test that does not call `grape_xy` with a basis.
    """

    GUARD = 'control.freeze cannot be combined with control.basis.'

    @staticmethod
    def _orthonormal_basis():
        """`optimcon()` refuses a basis that is not orthonormal, so build one."""

        q, _ = np.linalg.qr(np.random.default_rng(45).standard_normal((NTPTS, NWAVES)))
        return q.T

    def _spin_system(self, basis, freeze):
        """`_control` plus the two fields `grape_xy` reads before `ensemble()`."""

        spin_system = _control(basis=basis)
        spin_system['control']['pulse_nsteps'] = NTPTS
        spin_system['control']['penalties'] = []
        spin_system['control']['basis'] = basis
        spin_system['control']['freeze'] = freeze
        return spin_system

    @staticmethod
    def _stub_ensemble(monkeypatch):
        """Announce that control reached `ensemble()`, i.e. got past the guard."""

        import spintropy

        def _reached(*args, **kwargs):
            raise RuntimeError('reached ensemble')

        monkeypatch.setattr(spintropy, 'ensemble', _reached, raising=False)

    def test_a_basis_and_a_freeze_mask_together_are_refused(self, monkeypatch):
        self._stub_ensemble(monkeypatch)
        freeze = np.zeros((NCONTROLS, NTPTS), dtype=bool)
        freeze[0, 0] = True
        spin_system = self._spin_system(self._orthonormal_basis(), freeze)
        with pytest.raises(ValueError, match='control.freeze cannot be combined with control.basis.'):
            grape_xy(np.zeros((NCONTROLS, NWAVES)), spin_system)

    def test_a_basis_ALONE_passes_the_guard(self, monkeypatch):
        """The always-firing failure mode: `optimcon()` stores absent freeze as `[]`."""

        self._stub_ensemble(monkeypatch)
        spin_system = self._spin_system(self._orthonormal_basis(), np.array([], dtype=bool))
        with pytest.raises(RuntimeError, match='reached ensemble'):
            grape_xy(np.zeros((NCONTROLS, NWAVES)), spin_system)

    def test_a_basis_alone_with_no_freeze_KEY_at_all_passes_the_guard(self, monkeypatch):
        self._stub_ensemble(monkeypatch)
        spin_system = self._spin_system(self._orthonormal_basis(), np.array([], dtype=bool))
        del spin_system['control']['freeze']
        with pytest.raises(RuntimeError, match='reached ensemble'):
            grape_xy(np.zeros((NCONTROLS, NWAVES)), spin_system)

    def test_a_freeze_mask_ALONE_passes_the_guard(self, monkeypatch):
        """The unreachable failure mode: absent basis is `None`, so `~isempty` is False."""

        self._stub_ensemble(monkeypatch)
        freeze = np.zeros((NCONTROLS, NTPTS), dtype=bool)
        freeze[0, 0] = True
        spin_system = self._spin_system(None, freeze)
        with pytest.raises(RuntimeError, match='reached ensemble'):
            grape_xy(np.zeros((NCONTROLS, NTPTS)), spin_system)

    def test_neither_passes_the_guard(self, monkeypatch):
        self._stub_ensemble(monkeypatch)
        spin_system = self._spin_system(None, np.array([], dtype=bool))
        with pytest.raises(RuntimeError, match='reached ensemble'):
            grape_xy(np.zeros((NCONTROLS, NTPTS)), spin_system)
