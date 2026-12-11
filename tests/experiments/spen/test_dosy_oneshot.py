"""The diffusion-data contract of `experiments/spen/dosy_oneshot.py`'s `_grumble`.

Spinach's grumbler requires diffusion data, under either the scalar or the
voxel-wise key, and checks it:

```matlab
if isfield(parameters,'diff')
    diff_data=parameters.diff;
elseif isfield(parameters,'dxx')
    diff_data=parameters.dxx;
else
    error('diffusion should be specified in parameters.diff or parameters.dxx.');
end
if (~isnumeric(diff_data))||(~isreal(diff_data))||...
   any(~isfinite(diff_data(:)))||(~any(diff_data(:)>0))
    error('diffusion data should be finite, real, and have a positive element.');
end
```

The presence half is the one with consequences. `dosy_oneshot` never reads
either key: the diffusion term is built by `v2fplanck`, which `imaging()` calls
before it enters this sequence, and whose assembly is `if 'diff' in parameters:`
and `if 'dxx' in parameters:` with **no else**. Without the clause, a caller who
supplies neither would get a Fokker-Planck generator carrying no diffusion term
at all, run the whole DOSY sequence against it, and be returned a perfectly
ordinary-looking fid with zero diffusion attenuation, with nothing raised.

The `elseif` ordering is also load-bearing rather than cosmetic: `diff` is read
in preference to `dxx`, so the tensor that gets validated is not always the one
a reader would guess. `TestDiffIsReadInPreferenceToDxx` pins that.

Mutual exclusion of the two keys is documented in the `.m` header ("supply this
or parameters.diff, but not both") but is **not** enforced here -- this grumble
accepts both and silently validates `diff`. It is enforced by that same earlier
`v2fplanck` call instead, whose message is "specify either parameters['diff'],
or parameters['d**'], but not both." Asserting it here would be asserting a
contract the `.m` does not have.

Coverage: SCOPE31-PARTIAL -- `_grumble`'s diffusion clause only. The sequence
itself is exercised by the corpus example `nmr_spen/dosy_oneshot_1.py`, which
is also the only caller and supplies `diff = 18.55e-10`.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic, basis, create, dosy_oneshot, imaging, state
from spintropy.experiments.spen.dosy_oneshot import _grumble

SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}}
MATRIX = sps.eye(2, format='csc')


class _Absent:
    """Sentinel: `_parameters(diff=_ABSENT)` deletes the key rather than setting it."""


_ABSENT = _Absent()


def _parameters(**overrides):
    """The corpus caller's settings, from `nmr_spen/dosy_oneshot_1.py`'s `parameters` dict."""
    parameters = {
        'rho0': np.zeros((2, 1)),
        'coil': np.zeros((2, 1)),
        'spins': ['1H'],
        'sweep': 5000,
        'npoints': 1024,
        'dims': 0.015,
        'npts': 5000,
        'diff': 18.55e-10,
        'g_amp': 0.255,
        'kappa': 0.2,
        'g_dur': 0.001,
        'del': 0.05,
        'g_stab_del': 0.0005,
    }
    parameters.update(overrides)
    for key in [k for k, v in overrides.items() if v is _ABSENT]:
        del parameters[key]
    return parameters


def _check(parameters):
    _grumble(SPIN_SYSTEM, parameters, MATRIX, MATRIX, MATRIX, MATRIX, [MATRIX, MATRIX, MATRIX])


class TestTheCorpusCallerIsStillAccepted:
    """Guard on everything below: a contract that refuses the only caller is
    not a hardening, it is a regression."""

    def test_the_dosy_oneshot_1_settings_pass(self):
        _check(_parameters())

    def test_a_voxel_wise_tensor_is_accepted_in_place_of_the_scalar(self):
        _check(_parameters(diff=_ABSENT, dxx=5e-5 * np.ones((16, 1))))


class TestNeitherKeyIsRefused:
    """`diffusion should be specified in parameters['diff'] or parameters['dxx'].`

    This is the silent-wrong-answer case: without the clause the call would be
    accepted and the fid would come back with no diffusion attenuation."""

    def test_omitting_both_diffusion_keys_is_refused(self):
        with pytest.raises(ValueError, match='diffusion should be specified'):
            _check(_parameters(diff=_ABSENT))

    def test_the_message_names_both_keys(self):
        with pytest.raises(ValueError) as excinfo:
            _check(_parameters(diff=_ABSENT))
        assert str(excinfo.value) == "diffusion should be specified in parameters['diff'] or parameters['dxx']."


class TestTheDataMustBeFinite:
    """`any(~isfinite(diff_data(:)))`."""

    def test_an_infinite_coefficient_is_refused(self):
        with pytest.raises(ValueError, match='finite, real, and have a positive element'):
            _check(_parameters(diff=np.inf))

    def test_a_nan_coefficient_is_refused(self):
        with pytest.raises(ValueError, match='finite, real, and have a positive element'):
            _check(_parameters(diff=np.nan))

    def test_one_non_finite_voxel_condemns_the_whole_tensor(self):
        """`any(~isfinite(...))` is over every element, not over the first."""
        dxx = 5e-5 * np.ones((16, 1))
        dxx[7] = np.nan
        with pytest.raises(ValueError, match='finite, real, and have a positive element'):
            _check(_parameters(diff=_ABSENT, dxx=dxx))


class TestTheDataMustHaveAPositiveElement:
    """`~any(diff_data(:)>0)` -- ONE positive element is enough, and zero is
    not positive."""

    def test_a_zero_coefficient_is_refused(self):
        with pytest.raises(ValueError, match='finite, real, and have a positive element'):
            _check(_parameters(diff=0.0))

    def test_a_negative_coefficient_is_refused(self):
        with pytest.raises(ValueError, match='finite, real, and have a positive element'):
            _check(_parameters(diff=-18.55e-10))

    def test_an_all_zero_voxel_tensor_is_refused(self):
        with pytest.raises(ValueError, match='finite, real, and have a positive element'):
            _check(_parameters(diff=_ABSENT, dxx=np.zeros((16, 1))))

    def test_a_single_positive_voxel_is_enough(self):
        """The predicate is `any`, not `all`: a phantom that is stationary
        everywhere but one voxel is legal."""
        dxx = np.zeros((16, 1))
        dxx[3] = 5e-5
        _check(_parameters(diff=_ABSENT, dxx=dxx))


class TestTheDataMustBeRealAndNumeric:
    """`isreal` in MATLAB is a property of the STORED array, not of its values,
    so a complex array whose imaginary parts are all zero is still not real."""

    def test_a_complex_coefficient_is_refused(self):
        with pytest.raises(ValueError, match='finite, real, and have a positive element'):
            _check(_parameters(diff=18.55e-10 + 1j))

    def test_a_complex_array_with_zero_imaginary_parts_is_refused(self):
        with pytest.raises(ValueError, match='finite, real, and have a positive element'):
            _check(_parameters(diff=_ABSENT, dxx=np.full((16, 1), 5e-5 + 0j)))

    def test_a_non_numeric_coefficient_is_refused(self):
        with pytest.raises(ValueError, match='finite, real, and have a positive element'):
            _check(_parameters(diff='fast'))


class TestDiffIsReadInPreferenceToDxx:
    """The `.m` is `if isfield(diff) ... elseif isfield(dxx)`, so when both are
    present only `diff` is ever looked at."""

    def test_a_valid_diff_masks_an_invalid_dxx(self):
        _check(_parameters(dxx=np.full((16, 1), np.nan)))

    def test_an_invalid_diff_is_not_rescued_by_a_valid_dxx(self):
        with pytest.raises(ValueError, match='finite, real, and have a positive element'):
            _check(_parameters(diff=-1.0, dxx=5e-5 * np.ones((16, 1))))


class TestHRKAndFAreNumericMatrices:
    """`(~isnumeric(H))||...||(~ismatrix(F))`: MATLAB's @polyadic overloads both predicates to true, and
    `imaging()` hands a sequence Polyadic H, R and K whenever sys.enable holds 'polyadic'."""

    @staticmethod
    def _operands(slot, operand):
        operands = [MATRIX, MATRIX, MATRIX, MATRIX]
        operands[slot] = operand
        return operands

    @pytest.mark.parametrize('slot', range(4))
    def test_a_polyadic_operand_is_accepted_in_each_slot(self, slot):
        polyadic = Polyadic([[Opium(1, 1), sps.csc_matrix(np.eye(2))]])
        operands = self._operands(slot, polyadic)
        _grumble(
            SPIN_SYSTEM, _parameters(), operands[0], operands[1], operands[2], operands[3], [MATRIX, MATRIX, MATRIX]
        )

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
    def test_an_operand_that_is_not_a_numeric_matrix_is_refused(self, slot, operand):
        with pytest.raises(ValueError, match='H, R, K and F must be matrices.'):
            operands = self._operands(slot, operand)
            _grumble(
                SPIN_SYSTEM, _parameters(), operands[0], operands[1], operands[2], operands[3], [MATRIX, MATRIX, MATRIX]
            )


def _sequence_fid(enable: list) -> np.ndarray:
    """Run the sequence through imaging() on ten voxels, with polyadic enabled or not."""
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush', 'enable': enable}
    inter = {'zeeman': {'scalar': [1.0]}}
    spin_system = basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    npts = 10
    parameters = _parameters(npts=npts, npoints=16, offset=0, deriv=['period', 3], u=np.zeros((npts, 1)))

    # The phantoms stand in for the placeholder states of the grumble's own problem
    del parameters['rho0'], parameters['coil']
    parameters.update(
        rlx_ph=[],
        rlx_op=[],
        rho0_ph=[np.ones((npts, 1))],
        rho0_st=[state(spin_system, 'Lz', '1H')],
        coil_ph=[np.ones((npts, 1))],
        coil_st=[state(spin_system, 'L+', '1H')],
    )
    return np.ravel(imaging(spin_system, dosy_oneshot, parameters))


@pytest.mark.parametrize('enable', [pytest.param([], id='default'), pytest.param(['polyadic'], id='polyadic')])
def test_the_whole_sequence_gives_matlabs_fid(enable):
    """MATLAB R2025b, dosy_oneshot.m on this problem: sum of moduli 1.0000541653358, f(2) 0.0455445905+0.0428061147i."""
    fid = _sequence_fid(enable)
    assert fid.shape == (16,)
    np.testing.assert_allclose(np.abs(fid).sum(), 1.0000541653358301, rtol=1e-10)
    np.testing.assert_allclose(fid[1], 0.045544590453955043 + 0.042806114732922895j, rtol=1e-9)
