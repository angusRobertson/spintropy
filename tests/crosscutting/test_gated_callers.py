"""A caller that takes fewer outputs of a function than its .m's gate needs closes the gate by keyword.

Python has no nargout, so a function whose .m gates on it takes a keyword flag, and a flag no caller passes is a gate
that never closes. These are the call sites whose .m asks for too few outputs to open the gate, or none at all to draw.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import spintropy

PACKAGE = Path(spintropy.__file__).parent

# fmt: off
CALLERS = [
    ('kernel/utilities/rotor_stack.py',                        'fourdif',       'compute_dm',        False),
    ('kernel/contexts/singlerot.py',                           'fourdif',       'compute_dm',        False),
    ('kernel/grids/grid_plot.py',                              'voronoisphere', 'compute_sangles',   False),
    ('tests/kernel/test_dynamic_grid_plot.py',                 'voronoisphere', 'compute_sangles',   False),
    ('examples/shaped_pulses/shaped_pulse_gaussian.py',        'read_wave',     'compute_cartesian', False),
    ('examples/shaped_pulses/shaped_pulse_q5.py',              'read_wave',     'compute_cartesian', False),
    ('examples/optimal_control/distortions/rlc_response_2.py', 'restrans',      'diagnostic_plot',   True),
    ('examples/optimal_control/distortions/rlc_response_3.py', 'restrans',      'diagnostic_plot',   True),
    ('examples/optimal_control/distortions/restrans_test.py',  'restrans',      'diagnostic_plot',   True),
]
# fmt: on


def _keyword_values(path: str, function: str, keyword: str) -> list:
    """The constant values the file's calls of the function pass for the keyword."""
    tree = ast.parse((PACKAGE / path).read_text(encoding='utf-8'))
    return [
        argument.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == function
        for argument in node.keywords
        if argument.arg == keyword and isinstance(argument.value, ast.Constant)
    ]


@pytest.mark.parametrize('path, function, keyword, value', CALLERS, ids=[row[0] for row in CALLERS])
def test_the_caller_passes_the_gate_by_keyword(path, function, keyword, value):
    assert set(_keyword_values(path, function, keyword)) == {value}
