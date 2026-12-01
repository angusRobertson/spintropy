"""Arity-dispatch parity test for kernel/states/equilibrium.py.

MATLAB's equilibrium.m dispatches on nargin == 4 / 2 / 1 and sends everything
else — including nargin == 3 — to

    error('incorrect number of input arguments.');

``equilibrium`` refuses the three-argument call as the .m does, so
``equilibrium(spin_system, H, Q)`` cannot silently discard Q.

The dispatch lives in the function body, not in ``_grumble``, so it runs
before *spin_system* is ever dereferenced — which is why these tests can pass
a placeholder.

Coverage: SCOPE31-PARTIAL — this pins the arity dispatch described
above. It is not full coverage of src/spintropy/kernel/states/equilibrium.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import equilibrium


def test_three_argument_call_is_rejected():
    """MATLAB nargin == 3 -> 'incorrect number of input arguments.'"""
    with pytest.raises(ValueError, match='incorrect number of input arguments.'):
        equilibrium({}, np.zeros((2, 2)), [np.zeros((2, 2))])


def test_rejection_happens_before_spin_system_is_used():
    """An empty dict must not produce a KeyError instead of the arity error."""
    with pytest.raises(ValueError) as excinfo:
        equilibrium({}, np.zeros((2, 2)), [])
    assert 'incorrect number of input arguments.' in str(excinfo.value)


def test_no_examples_still_pass_three_arguments():
    """No example calls equilibrium with three arguments.

    The three-argument call is refused, so an example that made one would
    break at run time.
    """
    import re

    from _paths import EXAMPLES as examples

    offenders = []
    scanned = 0
    matched = 0
    call = re.compile(r'equilibrium\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)')
    for path in examples.rglob('*.py'):
        scanned += 1
        for args in call.findall(path.read_text()):
            matched += 1
            # Count top-level commas only, so nested calls do not inflate it
            depth, ntop = 0, 1 if args.strip() else 0
            for ch in args:
                if ch in '([{':
                    depth += 1
                elif ch in ')]}':
                    depth -= 1
                elif ch == ',' and depth == 0:
                    ntop += 1
            if ntop == 3:
                offenders.append(f'{path.name}: equilibrium({args})')

    # A corpus scan that reaches nothing must not read as a clean bill of health: an empty offender list looks
    # exactly like success
    assert scanned > 500, (
        f'only {scanned} example files reached — the corpus root is wrong, so this scan proves nothing'
    )
    assert matched > 20, (
        f'only {matched} equilibrium() calls matched across {scanned} files — '
        f'the regex has drifted, so this scan proves nothing'
    )

    assert not offenders, f'these examples call equilibrium() with three arguments, which MATLAB rejects: {offenders}'
