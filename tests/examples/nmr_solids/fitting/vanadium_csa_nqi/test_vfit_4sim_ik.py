"""Tests for vfit_4sim_ik: its smoothing is the .m's. The example itself takes over 12 hours."""

from __future__ import annotations

import ast

from _paths import EXAMPLES

SOURCE = EXAMPLES / 'nmr_solids' / 'fitting' / 'vanadium_csa_nqi' / 'vfit_4sim_ik.py'


def test_each_spectrum_is_smoothed_whole_along_its_columns() -> None:
    """`s29=sgolayfilt(s29,3,51)` filters every column of the matrix, the ppm axis included."""

    # Every savgol_filter call in the file, read and never run
    calls = [
        node
        for node in ast.walk(ast.parse(SOURCE.read_text(encoding='utf-8')))
        if isinstance(node, ast.Call) and getattr(node.func, 'id', '') == 'savgol_filter'
    ]
    assert len(calls) == 4

    # Each takes the whole matrix by name and filters along axis 0
    for call in calls:
        assert isinstance(call.args[0], ast.Name), ast.unparse(call)
        axis = {keyword.arg: keyword.value for keyword in call.keywords}['axis']
        assert ast.literal_eval(axis) == 0, ast.unparse(call)
