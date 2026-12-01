"""The freeze mask in `grape_curv`.

Target: src/spintropy/kernel/optimcon/wrappers/grape_curv.py

`grape_curv.m` reserves `spin_system.control.freeze` for itself, calls
`grape_xy` with an empty mask, and zeroes each channel of the curvilinear
gradient AFTER the `dx_du` pullback. Its grumble refuses a mask whose size is
not `size(waveform_u)`, and a mask combined with a waveform basis.

Every test here replaces `grape_xy` on its defining module, which is where the
lazy `from spintropy import grape_xy` inside `grape_curv` resolves it, with a
stand-in that records the mask it was handed and returns a fixed two-channel
Cartesian gradient, so the pullback and the masking are checked against
arithmetic written out in the test. Patching `spintropy.grape_xy` itself would
leave the real function cached on the package after the undo, and a later
test that patches the defining module would then be bypassed. The physics of
the whole chain is checked by the physics oracle
`src/spintropy/tests/kernel/test_freeze_map.py`.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from spintropy.kernel.optimcon.output_levels import GrapeOutputs
from spintropy.kernel.optimcon.wrappers import grape_xy as grape_xy_module
from spintropy.kernel.optimcon.wrappers.grape_curv import grape_curv

NTIME = 3

MESSAGE_SHAPE = 'control.freeze must have the same dimensions as waveform_u.'
MESSAGE_BASIS = 'control.freeze cannot be combined with control.basis.'
MESSAGE_HESSIAN = 'grape_curv does not provide a Hessian: n_outputs must be FIDELITY or GRADIENT.'

# A fixed Cartesian gradient, two controls by three steps by two objective channels
DF_DX = np.array([[[1.0, -0.5], [2.0, 0.25], [-3.0, 1.5]], [[0.5, 2.0], [-1.5, -1.0], [4.0, 0.75]]])


def _refused(message):
    """pytest.raises on a verbatim message."""

    return pytest.raises(ValueError, match='^' + re.escape(message) + '$')


def _spin_system(freeze, basis=None, ncontrols=2):
    """The fields `grape_curv` reads before it hands over to `grape_xy`."""

    control = {'ncontrols': ncontrols, 'freeze': freeze, 'basis': basis}
    return {'control': control}


def _stub_grape_xy(monkeypatch, seen):
    """Record the mask `grape_xy` is handed, and answer with `DF_DX` at the gradient level."""

    def fake(waveform, spin_system, n_outputs=GrapeOutputs.FIDELITY):
        freeze = spin_system['control'].get('freeze')
        seen.append(None if freeze is None else np.array(freeze, dtype=bool))
        gradient = DF_DX.copy() if n_outputs > 2 else None
        return {'forward': None}, np.array([0.5, -0.1]), gradient, None

    monkeypatch.setattr(grape_xy_module, 'grape_xy', fake)


def _identity_map(size):
    """`u2x=@(u)u` and `dx_du=@(u)eye(numel(u))`."""

    return (lambda u: u), (lambda u: np.eye(size))


class TestTheCartesianCall:
    """`freeze=spin_system.control.freeze; spin_system.control.freeze=[];` on grape_curv's own copy."""

    @pytest.mark.parametrize('level', [GrapeOutputs.FIDELITY, GrapeOutputs.GRADIENT])
    def test_the_cartesian_call_sees_no_freeze(self, monkeypatch, level):
        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        freeze = np.array([[True, False, False], [False, False, True]])
        spin_system = _spin_system(freeze)
        control = spin_system['control']
        u2x, dx_du = _identity_map(2)
        grape_curv(np.ones((2, NTIME)), u2x, dx_du, spin_system, n_outputs=level)
        assert len(seen) == 1 and np.size(seen[0]) == 0

        # The caller's structures are neither rebound nor edited
        assert spin_system['control'] is control
        assert control['freeze'] is freeze
        assert np.array_equal(freeze, np.array([[True, False, False], [False, False, True]]))

    def test_the_fidelity_level_is_unmasked_and_unrefused(self, monkeypatch):
        """Level 2 keeps its fixed-arity answer with a valid mask in place."""

        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        freeze = np.array([[True, False, False], [False, False, True]])
        u2x, dx_du = _identity_map(2)
        traj, fidelity, gradient, hessian = grape_curv(
            np.ones((2, NTIME)), u2x, dx_du, _spin_system(freeze), n_outputs=GrapeOutputs.FIDELITY
        )
        assert traj == {'forward': None} and np.array_equal(fidelity, [0.5, -0.1])
        assert gradient is None and hessian is None


class TestTheMaskAfterThePullback:
    """`grad_u=df_du(:,:,n); grad_u(freeze)=0; df_du(:,:,n)=grad_u;` for every objective channel."""

    def test_the_mask_is_applied_after_the_pullback_in_every_channel(self, monkeypatch):
        """A coupled map: masking `df_dx` before the pullback would leak into the free partner."""

        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        jacobian = np.array([[1.0, 0.3], [0.4, 1.0]])
        freeze = np.array([[True, False, False], [False, False, True]])
        _, _, gradient, _ = grape_curv(
            np.ones((2, NTIME)),
            lambda u: jacobian.T @ u,
            lambda u: jacobian,
            _spin_system(freeze),
            n_outputs=GrapeOutputs.GRADIENT,
        )
        expected = np.stack([jacobian @ DF_DX[:, :, n] for n in range(2)], axis=2)
        assert np.all(expected[freeze] != 0.0)
        expected[freeze] = 0.0
        assert gradient.shape == (2, NTIME, 2)
        assert np.array_equal(gradient, expected)

    @pytest.mark.parametrize(
        'jacobian, freeze',
        [
            (
                np.array([[1.0, 0.0], [0.0, 1.0], [0.4, 0.3]]),
                np.array([[True, False, False], [False, False, False], [False, False, True]]),
            ),
            (np.array([[1.0, 0.6]]), np.array([[True, False, True]])),
        ],
        ids=['three-to-two', 'one-to-two'],
    )
    def test_a_dimension_changing_map_takes_a_u_shaped_mask(self, monkeypatch, jacobian, freeze):
        """The mask has the shape of `waveform_u`, not of the Cartesian waveform."""

        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        size_u = jacobian.shape[0]
        _, _, gradient, _ = grape_curv(
            np.ones((size_u, NTIME)),
            lambda u: jacobian.T @ u,
            lambda u: jacobian,
            _spin_system(freeze),
            n_outputs=GrapeOutputs.GRADIENT,
        )
        expected = np.stack([jacobian @ DF_DX[:, :, n] for n in range(2)], axis=2)
        expected[freeze] = 0.0
        assert gradient.shape == (size_u, NTIME, 2)
        assert np.array_equal(gradient, expected)
        assert np.all(gradient[~freeze] != 0.0)

    @pytest.mark.parametrize('spelling', ['none', 'empty', 'absent'])
    def test_every_empty_spelling_passes_and_masks_nothing(self, monkeypatch, spelling):
        """`None`, `np.array([], bool)` and a missing key all mean `[]`."""

        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        spin_system = _spin_system({'none': None, 'empty': np.array([], dtype=bool), 'absent': None}[spelling])
        if spelling == 'absent':
            del spin_system['control']['freeze']
        u2x, dx_du = _identity_map(2)
        _, _, gradient, _ = grape_curv(np.ones((2, NTIME)), u2x, dx_du, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        assert np.array_equal(gradient, DF_DX)
        assert np.size(seen[0]) == 0

    @pytest.mark.parametrize('dtype', [int, float], ids=['int', 'float'])
    def test_a_numeric_mask_reads_as_the_bool_mask(self, monkeypatch, dtype):
        """A 0/1 mask of numbers is cast to `bool` on reading, so it zeroes what the `bool` mask zeroes.

        Uncast, an integer mask is an integer index along axis 0, which zeroes whole
        rows, and a float mask raises `IndexError`.
        """

        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        freeze = np.array([[True, False, False], [False, False, True]])
        u2x, dx_du = _identity_map(2)
        _, _, gradient, _ = grape_curv(
            np.ones((2, NTIME)), u2x, dx_du, _spin_system(freeze.astype(dtype)), n_outputs=GrapeOutputs.GRADIENT
        )
        expected = DF_DX.copy()
        assert np.all(expected[freeze] != 0.0)
        expected[freeze] = 0.0
        assert np.array_equal(gradient, expected)
        assert np.size(seen[0]) == 0


class TestTheGrumble:
    """The two freeze clauses of grape_curv.m's grumble, in the `.m`'s order."""

    def test_a_mask_of_another_shape_is_refused(self, monkeypatch):
        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        jacobian = np.array([[1.0, 0.0], [0.0, 1.0], [0.4, 0.3]])
        with _refused(MESSAGE_SHAPE):
            grape_curv(
                np.ones((3, NTIME)),
                lambda u: jacobian.T @ u,
                lambda u: jacobian,
                _spin_system(np.zeros((2, NTIME), dtype=bool)),
                n_outputs=GrapeOutputs.GRADIENT,
            )
        assert seen == []

    @pytest.mark.parametrize('level', [GrapeOutputs.FIDELITY, GrapeOutputs.GRADIENT])
    def test_a_mask_for_another_step_count_is_refused(self, monkeypatch, level):
        """`isequal(size(...),size(waveform_u))` compares the time dimension too: the right rows are not enough."""

        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        u2x, dx_du = _identity_map(2)
        with _refused(MESSAGE_SHAPE):
            grape_curv(
                np.ones((2, NTIME)), u2x, dx_du, _spin_system(np.zeros((2, NTIME + 1), dtype=bool)), n_outputs=level
            )
        assert seen == []

    def test_a_flat_mask_is_refused_for_a_one_row_waveform(self, monkeypatch):
        """`size` of a 1-D array is `(n,)`, which is not `(1, n)`; MATLAB has no 1-D arrays to refuse."""

        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        jacobian = np.array([[1.0, 0.6]])
        with _refused(MESSAGE_SHAPE):
            grape_curv(
                np.ones((1, NTIME)),
                lambda u: jacobian.T @ u,
                lambda u: jacobian,
                _spin_system(np.array([True, False, False])),
                n_outputs=GrapeOutputs.GRADIENT,
            )

    def test_a_mask_and_a_basis_are_refused(self, monkeypatch):
        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        u2x, dx_du = _identity_map(2)
        freeze = np.array([[True, False, False], [False, False, False]])
        with _refused(MESSAGE_BASIS):
            grape_curv(np.ones((2, NTIME)), u2x, dx_du, _spin_system(freeze, basis=np.eye(NTIME)))

    @pytest.mark.parametrize('freeze', [None, np.array([], dtype=bool)], ids=['none', 'empty'])
    def test_a_basis_alone_passes(self, monkeypatch, freeze):
        """The basis clause is gated on a non-empty mask."""

        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        u2x, dx_du = _identity_map(2)
        grape_curv(np.ones((2, NTIME)), u2x, dx_du, _spin_system(freeze, basis=np.eye(NTIME)))
        assert len(seen) == 1

    @pytest.mark.parametrize('basis', [np.array([]), np.zeros((0, NTIME))], ids=['flat', 'zero-rows'])
    def test_a_mask_with_an_empty_basis_passes(self, monkeypatch, basis):
        """`~isempty(control.basis)` is false for an empty array, so the basis clause does not fire.

        The mask is still honoured: the gradient comes back masked after the pullback.
        """

        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        u2x, dx_du = _identity_map(2)
        freeze = np.array([[True, False, False], [False, False, True]])
        _, _, gradient, _ = grape_curv(
            np.ones((2, NTIME)), u2x, dx_du, _spin_system(freeze, basis=basis), n_outputs=GrapeOutputs.GRADIENT
        )
        assert len(seen) == 1
        expected = DF_DX.copy()
        assert np.all(expected[freeze] != 0.0)
        expected[freeze] = 0.0
        assert np.array_equal(gradient, expected)

    def test_the_shape_clause_fires_before_the_basis_clause(self, monkeypatch):
        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        u2x, dx_du = _identity_map(2)
        with _refused(MESSAGE_SHAPE):
            grape_curv(
                np.ones((2, NTIME)), u2x, dx_du, _spin_system(np.ones((3, NTIME), dtype=bool), basis=np.eye(NTIME))
            )

    def test_the_freeze_clauses_fire_before_the_hessian_refusal(self, monkeypatch):
        """A Python-side order: the HESSIAN refusal has no MATLAB counterpart, so it stays last."""

        seen: list = []
        _stub_grape_xy(monkeypatch, seen)
        u2x, dx_du = _identity_map(2)
        with _refused(MESSAGE_SHAPE):
            grape_curv(
                np.ones((2, NTIME)),
                u2x,
                dx_du,
                _spin_system(np.ones((3, NTIME), dtype=bool)),
                n_outputs=GrapeOutputs.HESSIAN,
            )
        with _refused(MESSAGE_HESSIAN):
            grape_curv(
                np.ones((2, NTIME)),
                u2x,
                dx_du,
                _spin_system(np.ones((2, NTIME), dtype=bool)),
                n_outputs=GrapeOutputs.HESSIAN,
            )
