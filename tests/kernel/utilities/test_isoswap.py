"""By-value parity tests for kernel/utilities/isoswap.py.

`isoswap.m` is declared `function [sys,inter]=isoswap(sys,inter,spins,new_iso)`.
MATLAB passes both structs by value, so the wipes, the gamma-ratio rescales and
the isotope replacement land in the function's own copies, and the caller's
originals are unchanged unless the outputs are assigned back to them.
`isoswap()` must not write them into the caller's dicts and nested lists and
return the same objects: a script that kept the original to build a second
isotopologue would silently build the swapped one twice.

The fixture is upstream's own, `local_isoswap_inputs()` in MATLAB Spinach's
`tests/kernel/test_dynamic_remaining_core_suite.m`. The expected
values are a MATLAB measurement of
`[sys_out,inter_out]=isoswap(sys,inter,1,'2H')` on it (its inputs
are `_inputs()` below), R2026a for the lines without a gamma ratio and
R2025b at upstream `27dcefef`, whose isotope table moved the ratios, for
the lines that carry one:

    WARNING: quadratic coupling for spin 1 wiped (not transferable).
    ISO caller_isotopes 1H 13C
    ISO caller_m11_empty 0
    ISO caller_m12 1 0 0 0 1 0 0 0 1
    ISO caller_m21 2 0 0 0 2 0 0 0 2
    ISO out_isotopes 2H 13C
    ISO out_m11_empty 1
    ISO out_m12_11 0.15350610464909997
    ISO out_m21_11 0.30701220929819995
    ISO gamma_ratio 0.15350610464909997

The tritiated isotopologue, `[sys_t,inter_t]=isoswap(sys,inter,1,'3H')` on the
same fixture, all of it R2025b at `27dcefef`:

    WARNING: quadratic coupling for spin 1 wiped (not transferable).
    ISOT out_isotopes 3H 13C
    ISOT out_m12 1.0666399209945365 0 0 0 1.0666399209945365 0 0 0 1.0666399209945365
    ISOT out_m21 2.1332798419890731 0 0 0 2.1332798419890731 0 0 0 2.1332798419890731
    ISOT gamma_ratio_3H_1H 1.0666399209945365

Coverage: SCOPE31-PARTIAL -- this pins the by-value contract and the matrix
representation on upstream's fixture. It does not cover the eigensystem
representation or the high-rank (`giant`) wipe.
"""

from __future__ import annotations

import copy

import numpy as np

from spintropy import isoswap

# MATLAB R2025b, spin('2H')/spin('1H')
MATLAB_GAMMA_RATIO = 0.15350610464909997

# MATLAB R2025b, inter_out.coupling.matrix{1,2}(1,1) and {2,1}(1,1)
MATLAB_OUT_M12_11 = 0.15350610464909997
MATLAB_OUT_M21_11 = 0.30701220929819995

# MATLAB R2025b, spin('3H')/spin('1H'), and inter_t.coupling.matrix{2,1}(1,1) for the 3H swap
MATLAB_GAMMA_RATIO_3H = 1.0666399209945365
MATLAB_OUT_T_M21_11 = 2.1332798419890731


def _inputs() -> tuple[dict, dict]:
    """Upstream's `local_isoswap_inputs()`, 0-based."""

    sys = {'isotopes': ['1H', '13C']}
    inter = {'coupling': {'matrix': [[np.eye(3), np.eye(3)], [2 * np.eye(3), None]]}}
    return sys, inter


class TestTheOutputsMatchMatlab:
    """What `isoswap.m` returns for upstream's fixture."""

    def test_the_isotope_is_replaced(self):
        sys_out, _ = isoswap(*_inputs(), 0, '2H')
        assert sys_out['isotopes'] == ['2H', '13C']

    def test_the_quadratic_coupling_is_wiped(self, capsys):
        _, inter_out = isoswap(*_inputs(), 0, '2H')
        assert inter_out['coupling']['matrix'][0][0] is None
        assert capsys.readouterr().out == 'WARNING: quadratic coupling for spin 1 wiped (not transferable).\n'

    def test_both_bilinear_couplings_scale_by_the_gamma_ratio(self):
        _, inter_out = isoswap(*_inputs(), 0, '2H')
        np.testing.assert_allclose(
            inter_out['coupling']['matrix'][0][1], MATLAB_OUT_M12_11 * np.eye(3), rtol=1e-15, atol=0
        )
        np.testing.assert_allclose(
            inter_out['coupling']['matrix'][1][0], MATLAB_OUT_M21_11 * np.eye(3), rtol=1e-15, atol=0
        )
        assert inter_out['coupling']['matrix'][1][1] is None


class TestTheCallersStructuresAreLeftAlone:
    """`isoswap.m` writes into its own by-value copies only."""

    def test_the_callers_isotopes_are_untouched(self):
        """MATLAB: `caller_isotopes 1H 13C`."""

        sys, inter = _inputs()
        isoswap(sys, inter, 0, '2H')
        assert sys['isotopes'] == ['1H', '13C']

    def test_the_callers_quadratic_coupling_is_not_wiped(self):
        """MATLAB: `caller_m11_empty 0`."""

        sys, inter = _inputs()
        isoswap(sys, inter, 0, '2H')
        np.testing.assert_array_equal(inter['coupling']['matrix'][0][0], np.eye(3))

    def test_the_callers_bilinear_couplings_are_not_rescaled(self):
        """MATLAB: `caller_m12` is `eye(3)` and `caller_m21` is `2*eye(3)`."""

        sys, inter = _inputs()
        before = copy.deepcopy(inter)
        isoswap(sys, inter, 0, '2H')
        np.testing.assert_array_equal(inter['coupling']['matrix'][0][1], before['coupling']['matrix'][0][1])
        np.testing.assert_array_equal(inter['coupling']['matrix'][1][0], before['coupling']['matrix'][1][0])

    def test_the_outputs_are_new_objects(self):
        sys, inter = _inputs()
        sys_out, inter_out = isoswap(sys, inter, 0, '2H')
        assert sys_out is not sys
        assert inter_out is not inter
        assert sys_out['isotopes'] is not sys['isotopes']
        assert inter_out['coupling']['matrix'] is not inter['coupling']['matrix']

    def test_two_isotopologues_from_one_original(self):
        """The use the by-value contract exists for: 2H and 3H built from the same protonated input."""

        sys, inter = _inputs()
        sys_d, inter_d = isoswap(sys, inter, 0, '2H')
        sys_t, inter_t = isoswap(sys, inter, 0, '3H')
        assert sys_d['isotopes'] == ['2H', '13C']
        assert sys_t['isotopes'] == ['3H', '13C']
        np.testing.assert_allclose(
            inter_d['coupling']['matrix'][0][1], MATLAB_GAMMA_RATIO * np.eye(3), rtol=1e-15, atol=0
        )
        np.testing.assert_allclose(
            inter_t['coupling']['matrix'][0][1], MATLAB_GAMMA_RATIO_3H * np.eye(3), rtol=1e-15, atol=0
        )
        np.testing.assert_allclose(
            inter_t['coupling']['matrix'][1][0], MATLAB_OUT_T_M21_11 * np.eye(3), rtol=1e-15, atol=0
        )
