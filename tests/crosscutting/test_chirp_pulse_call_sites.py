"""Package-wide invariants of every `chirp_pulse(...)` call site.

`chirp_pulse` returns a fixed 7-tuple whose seventh slot is `None` on the
saltire path, because `chirp_pulse.m` refuses to define a frequency sequence
for a pulse that carries two frequencies at every instant. That contract is only
safe while two things hold across the whole package, and neither is a property
of any one source file, so they are checked here rather than in the mirrored
unit test:

  1. every call site unpacks exactly seven names -- fixed arity, at the caller;
  2. no call site that could receive a saltire binds the seventh output under a
     usable name, because there it is `None`.

The second is deliberately stated over sites that *could* receive a saltire
rather than over sites that pass the literal `'saltire'`. Five call sites choose
the pulse type at runtime -- `experiments/spen/{psyche,spendosy,spendosycosy,
ufmq}.py` pass `parameters['chirptype']`, and `chirp_pulse` itself passes the
computed `smooth_type` -- and `psyche.py`'s own grumble admits `'saltire'` and
`'saltire-adaptive'` by name, so a check keyed on the literal would exempt
exactly the sites whose type is not knowable by reading them. A site is treated
as exempt only when its pulse-type argument is a string constant that does not
contain `'saltire'`, which is the one case where the source proves the saltire
path is unreachable.

These three tests walk and parse every `.py` under `src/spintropy/`, so they
belong in `tests/crosscutting/` rather than in
`tests/kernel/pulses/test_chirp_pulse.py`, which holds the unit tests for the
function itself.

See `DIV: 294262dda3d235c862fe04` and `DIV: e94e1f31247a2b1af0e141`.

Coverage: SCOPE31-PARTIAL -- these are call-site invariants, not coverage of
`kernel/pulses/chirp_pulse.py` itself.
"""

from __future__ import annotations

import ast
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / 'src' / 'spintropy'

# chirp_pulse(npts, dur, bwidth, smp, pulse_type, cartesian_only=True)
PULSE_TYPE_POSITION = 4
PULSE_TYPE_KEYWORD = 'pulse_type'


def _chirp_pulse_call_sites():
    """Every `chirp_pulse(...)` assignment under src/spintropy/, found with ast.

    `encoding='utf-8'` is explicit: five files under `src/spintropy/` are
    non-ASCII and the box locale is not guaranteed.
    """

    sites = []
    for path in sorted(PACKAGE_ROOT.rglob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
                continue
            func = node.value.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', None)
            if name == 'chirp_pulse':
                sites.append((path, node))
    return sites


def _pulse_type_argument(call):
    """The expression this call passes for `pulse_type`, or None if it passes none."""

    if len(call.args) > PULSE_TYPE_POSITION:
        return call.args[PULSE_TYPE_POSITION]
    for keyword in call.keywords:
        if keyword.arg == PULSE_TYPE_KEYWORD:
            return keyword.value
    return None


def _saltire_is_unreachable(call):
    """True only when the source proves this call cannot ask for a saltire.

    That is the case for a string constant without 'saltire' in it, and for
    nothing else: a `parameters['chirptype']` lookup or any other computed
    expression is decided at runtime and has to be treated as reachable.
    """

    argument = _pulse_type_argument(call)
    return isinstance(argument, ast.Constant) and isinstance(argument.value, str) and 'saltire' not in argument.value


def test_every_call_site_unpacks_seven_names():
    """Fixed arity at the call sites: nobody may bind a different width."""

    sites = _chirp_pulse_call_sites()
    assert sites, 'the ast scan found no chirp_pulse call sites, so it is broken'
    for path, node in sites:
        target = node.targets[0]
        assert isinstance(target, ast.Tuple), f'{path}:{node.lineno}'
        assert len(target.elts) == 7, f'{path}:{node.lineno}'


def test_psycosy_discards_the_seventh_output():
    """The live saltire caller, and the reason `frqs = None` breaks nothing.

    `experiments/spen/psycosy.py` passes 'saltire' as a hardcoded literal,
    as `psycosy.m` does, and three shipped examples reach it. If it ever
    starts binding `frqs`, this test fails and the guard has to be revisited
    rather than worked around.
    """

    path = PACKAGE_ROOT / 'experiments' / 'spen' / 'psycosy.py'
    sites = [(p, n) for p, n in _chirp_pulse_call_sites() if p == path]
    assert len(sites) == 1
    _, node = sites[0]

    literals = [a.value for a in node.value.args if isinstance(a, ast.Constant)]
    assert 'saltire' in literals

    seventh = node.targets[0].elts[6]
    assert isinstance(seventh, ast.Name) and seventh.id == '_'


def test_no_call_site_that_could_ask_for_a_saltire_binds_frqs():
    """The general form of the check above, over every site a saltire can reach.

    A site is exempted only when its pulse-type argument is a string constant
    without 'saltire' in it. Every other site -- the `'saltire'` literal, the
    four `parameters['chirptype']` lookups and `chirp_pulse`'s own recursion --
    is checked, because none of them can be shown from the source to avoid the
    path on which the seventh output is `None`.
    """

    checked = []
    for path, node in _chirp_pulse_call_sites():
        if _saltire_is_unreachable(node.value):
            continue
        checked.append(f'{path}:{node.lineno}')
        seventh = node.targets[0].elts[6]
        assert isinstance(seventh, ast.Name) and seventh.id == '_', f'{path}:{node.lineno}'

    assert checked, 'no call site was checked, so the exemption rule swallowed all of them'
