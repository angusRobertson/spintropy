"""Contract tests for examples/esr_sol_pulsed/spa_gd_dota_powder.py.

The example loops a labframe soft-pulse powder simulation over every node of a
zero-field-splitting quadrature, and its header declares
`Calculation time: hours`, so nothing here simulates. This file pins two
things:

- the header's runtime line, `hours` and not `minutes`;
- the `zfs_sampling` tolerance, `1e-4`. At `1e-2` the quadrature would keep
  34 of 186 nodes and 59.18% of the probability mass, preferentially dropping
  the tails of the D distribution; at `1e-4` it keeps 172 nodes and 99.95%.
  Those numbers are properties of `zfs_sampling`, so they are not asserted
  here: this file pins only what the example asks `zfs_sampling` for.

`zfs_sampling` is replaced by a recorder that puts each call through the real
function's argument checks and returns a one-node quadrature, and `create` by a
stub that raises, so the example stops at the first spin system it would build.
`kfigure` is replaced so that no figure opens. The test runs no quadrature, no
`create` and no powder average; `zfs2mat` runs for real on the one stub node.
"""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pytest

import spintropy.examples.esr_sol_pulsed.spa_gd_dota_powder as module
from spintropy.etc.molecules.zfs_sampling import _grumble as zfs_sampling_grumble


class _Stop(Exception):
    """Raised by the `create` stub to end the example before the first simulation."""


@pytest.fixture
def requested(monkeypatch):
    """Every call the example makes to `zfs_sampling`, bound to its names.

    Binding through the real signature means `zfs_sampling(30, 5, tol=1e-4)`
    and `zfs_sampling(30, 5, 1e-4)` read the same, and a swapped pair does not.
    Each bound call then goes through the real function's argument checks, so
    a call the real `zfs_sampling` refuses, such as `zfs_sampling(30.0, 5.0,
    1e-4)`, raises here too rather than comparing equal to the right one. The
    recorder returns instead of raising, so a second call below the first is
    recorded too.
    """
    signature = inspect.signature(module.zfs_sampling)
    calls: list = []

    def fake_zfs_sampling(*args, **kwargs):
        arguments = dict(signature.bind(*args, **kwargs).arguments)
        # Refuse whatever the real zfs_sampling would refuse
        zfs_sampling_grumble(**arguments)
        calls.append(arguments)
        return np.array([1.0]), np.array([0.1]), np.array([1.0])

    def fake_create(*args, **kwargs):
        raise _Stop

    monkeypatch.setattr(module, 'zfs_sampling', fake_zfs_sampling)
    monkeypatch.setattr(module, 'create', fake_create)
    monkeypatch.setattr(module, 'kfigure', lambda *args, **kwargs: None)
    with pytest.raises(_Stop):
        module.spa_gd_dota_powder()
    return calls


def test_the_zfs_quadrature_is_requested_once_at_1e_4(requested):
    """`[D,E,W]=zfs_sampling(30,5,1e-4);` -- the tolerance of the live .m,
    requested once. A stale call at `1e-2` left below it would still run,
    still produce a spectrum and report nothing; the loop would just integrate
    59% of the distribution."""
    assert requested == [{'npoints_d': 30, 'npoints_e': 5, 'tol': 1e-4}]


def test_the_loop_clears_the_axes_before_each_redraw():
    """`plot_1d(...); drawnow();` in the .m's loop replaces the line on every pass, since `hold` is never on.
    matplotlib adds a line instead, so the call before `plot_1d` in the example's loop is `plt.cla()`."""
    loop = next(node for node in ast.walk(ast.parse(inspect.getsource(module))) if isinstance(node, ast.For))
    calls = [
        ast.unparse(statement.value.func)
        for statement in loop.body
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
    ]
    assert 'plot_1d' in calls
    assert calls[calls.index('plot_1d') - 1] == 'plt.cla'


def test_the_header_says_hours():
    """The runtime line is `Calculation time: hours`, with no full stop, as
    in the `.m`."""
    lines = [line.strip() for line in module.__doc__.splitlines()]
    assert 'Calculation time: hours' in lines
    assert 'Calculation time: minutes' not in lines
