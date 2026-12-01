"""Tests for kernel/utilities/merge_inp.py.

Target: src/spintropy/kernel/utilities/merge_inp.py

The `inter_common` list carries the two Nakajima-Zwanzig names `nz_shift` and
`nz_onshell`, at Spinach's position:

```
               'temperature','damp_rate','srfk_tau_c',...
               'nz_shift','nz_onshell',...
               'weiz_r1e','weiz_r2e','weiz_r1n','weiz_r2n',...
```

**This is not a vacuous assertion, and the discriminating fact is the
catch-all.** `merge_inp` deletes each field it recognises from its working copy
of `inter_parts` and then raises `unhandled subfield in inter.` for anything
left over. So an `inter` carrying `nz_shift` merges cleanly with the two names
in the list and raises without them, as a subsystem carrying the field would at
runtime.

Nothing below depends on `create`, `relaxation` or the examples. The end-to-end
claim, `nz_shift` reached from a real spin system, belongs to
`src/spintropy/examples/spin_chemistry/cidnp_nz_1.py` and its siblings, and
this module does not attempt it.

Nothing here has been compared against MATLAB.
"""

from __future__ import annotations

import pytest

from spintropy.kernel.utilities.merge_inp import merge_inp

SYS_PARTS = [{'isotopes': ['1H']}, {'isotopes': ['13C']}]


def _sys():
    return [dict(s) for s in SYS_PARTS]


def test_nz_fields_survive_the_merge():
    """Both names are recognised, so they reach the merged `inter` and nothing is left over."""

    inter_parts = [
        {'nz_shift': 0.0, 'nz_onshell': False},
        {'nz_shift': 0.0, 'nz_onshell': False},
    ]
    sys, inter = merge_inp(_sys(), inter_parts)

    assert inter['nz_shift'] == 0.0
    assert inter['nz_onshell'] is False
    assert sys['isotopes'] == ['1H', '13C']


def test_nz_fields_are_treated_as_common_not_extensive():
    """`inter_common`, the list that carries them, means "must be identical everywhere"."""

    inter_parts = [{'nz_shift': 1.0}, {'nz_shift': 2.0}]
    with pytest.raises(ValueError, match='values of nz_shift are not present or not the same'):
        merge_inp(_sys(), inter_parts)


def test_a_field_absent_from_one_subsystem_is_rejected():
    """The same clause, taken from its other side."""

    inter_parts = [{'nz_onshell': True}, {}]
    with pytest.raises(ValueError, match='values of nz_onshell are not present or not the same'):
        merge_inp(_sys(), inter_parts)


def test_an_unrecognised_inter_field_still_reaches_the_catch_all():
    """The control for the tests above: a field outside the list still reaches the catch-all.

    `nz_shift` would reach it too without its entry.
    """

    inter_parts = [{'no_such_field': 1}, {'no_such_field': 1}]
    with pytest.raises(ValueError, match='unhandled subfield in inter.'):
        merge_inp(_sys(), inter_parts)
