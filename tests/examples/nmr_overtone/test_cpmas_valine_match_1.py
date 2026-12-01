"""Tests for examples/nmr_overtone/cpmas_valine_match_1.py: the direction of the frequency axis.

`plot_1d` reverses the frequency axis, and the `axis([70 105 ...])` after it
leaves that direction alone in MATLAB. In matplotlib the direction lives only in
the order of the limits, so the ascending `plt.axis` call undoes it unless the
direction is set again. The simulation is too costly to run, so one test reads
the plotting statements of the loop through `ast`, and the other runs the
example with a stand-in for `singlerot`, the real `plot_1d` and the figure it draws.

Coverage: SCOPE31-PARTIAL -- what the plotting loop leaves on the axes only.
"""

from __future__ import annotations

import ast
import inspect

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

import spintropy.examples.nmr_overtone.cpmas_valine_match_1 as module


def _statements_after_the_zoom() -> list[str]:
    """Source text of the statement that follows each `plt.axis(...)` call, in any block."""
    tree = ast.parse(inspect.getsource(module))
    following = []
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if not isinstance(body, list):
            continue
        for statement, next_statement in zip(body, body[1:]):
            if isinstance(statement, ast.Expr) and ast.unparse(statement.value).startswith('plt.axis('):
                following.append(ast.unparse(next_statement))
    return following


def test_the_zoom_is_followed_by_the_axis_direction_being_set_again():
    assert _statements_after_the_zoom() == ['plt.gca().xaxis.set_inverted(True)']


def test_every_panel_shows_the_zoom_with_the_largest_frequency_on_the_left(monkeypatch):
    """Fifteen panels, as the .m's loop draws, each with the limits of its axis() call and the reversal of plot_1d."""
    monkeypatch.setattr(module, 'singlerot', lambda _s, _p, parameters, _a: np.ones(parameters['zerofill'], complex))
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None)
    monkeypatch.setattr(plt, 'show', lambda: None)
    plt.close('all')
    module.cpmas_valine_match_1()
    panels = plt.gcf().axes
    assert len(panels) == 15
    for panel in panels:
        assert panel.get_xlim() == (105.0, 70.0)
        assert panel.get_ylim() == (-8.7843e-4, 8.7843e-4)
    plt.close('all')
