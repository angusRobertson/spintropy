"""Structural guard: the functions that localise `spin_system`/`parameters` still do.

MATLAB passes structures by value, so `parameters.rho0=...` inside a function
dies with the call. Python passes the dict by reference, so the same assignment
mutates the caller's object. Each function listed here rebinds the name to a
copy before the first write; this asserts the rebinding is still there, and
still *before* every write, so a later edit cannot quietly reinstate the leak by
moving a line.

This is deliberately a source-level check rather than a behavioural one. The
behavioural tests exist where they are cheap (see tests/experiments/
test_acquire.py), but `fieldsweep`, `phase_enc_2d` and `phase_enc_3d` need a
full EPR grid or a Fokker-Planck MRI phantom to run at all, and a test built
almost entirely out of stubs would pin the stubs rather than the contract.

Add a row here for each further function that localises its structure.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

# (source file, function, structure) triples whose function localises the structure
LOCALISED = [
    ('src/spintropy/kernel/propagator.py', 'propagator', 'spin_system'),
    ('src/spintropy/experiments/acquire.py', 'acquire', 'parameters'),
    ('src/spintropy/experiments/fieldsweep.py', 'fieldsweep', 'parameters'),
    ('src/spintropy/experiments/imaging/phase_enc_2d.py', 'phase_enc_2d', 'parameters'),
    ('src/spintropy/experiments/imaging/phase_enc_3d.py', 'phase_enc_3d', 'parameters'),
]


def flatten(target):
    """Assignment targets nest: `L, p['x'] = f()` is one Tuple holding two."""
    if isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from flatten(element)
    else:
        yield target


def base_name(node):
    """Peel a Subscript/Attribute chain down to its root Name, if any."""
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def assignment_lines(fn, name):
    """Where `name` is rebound outright, and where it is written through a subscript."""
    rebinds, writes = [], []
    for node in ast.walk(fn):
        if not isinstance(node, (ast.Assign, ast.AugAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in [t for tt in targets for t in flatten(tt)]:
            if isinstance(target, ast.Name) and target.id == name:
                rebinds.append(node.lineno)
            elif isinstance(target, ast.Subscript) and base_name(target) == name:
                writes.append(node.lineno)
    return sorted(rebinds), sorted(writes)


def find_function(tree, fn_name):
    """The named top-level-or-nested FunctionDef."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            return node
    return None


@pytest.mark.parametrize(('relpath', 'fn_name', 'structure'), LOCALISED)
def test_the_structure_is_localised_before_the_first_write(relpath, fn_name, structure):
    """A copy must exist, and every subscript write must come after it."""
    path = REPO_ROOT / relpath
    fn = find_function(ast.parse(path.read_text()), fn_name)
    assert fn is not None, f'{relpath} no longer defines {fn_name}()'

    rebinds, writes = assignment_lines(fn, structure)

    assert writes, (
        f'{relpath}:{fn_name}() no longer writes into {structure!r}. If the writes were '
        f'removed the localisation is moot -- drop this row rather than leaving it passing '
        f'for the wrong reason.'
    )
    assert rebinds, (
        f'{relpath}:{fn_name}() writes into {structure!r} at line(s) {writes} but never '
        f'rebinds it. MATLAB passes it by value; add `{structure} = dict({structure})` '
        f'before the first write.'
    )
    assert min(rebinds) < min(writes), (
        f'{relpath}:{fn_name}() rebinds {structure!r} at line {min(rebinds)} but writes '
        f'into it at line {min(writes)} -- the write reaches the caller.'
    )


def test_the_checker_rejects_an_unlocalised_function():
    """Negative control: the guard above must be able to fail.

    Without this, deleting the body of `assignment_lines` would leave every
    parametrised case passing vacuously.
    """
    source = 'def leaky(spin_system, parameters):\n    parameters["rho0"] = 1\n    return 2\n'
    fn = find_function(ast.parse(source), 'leaky')

    rebinds, writes = assignment_lines(fn, 'parameters')

    assert writes == [2]
    assert rebinds == []


def test_the_checker_sees_a_write_hidden_in_a_tuple_target():
    """`L, p['x'] = f()` is a write, and a plain grep does not see it.

    This blind spot has hidden real writes in shipped functions, so it is
    pinned rather than trusted.
    """
    source = 'def leaky(parameters):\n    L, parameters["rho0"] = f()\n    return L\n'
    fn = find_function(ast.parse(source), 'leaky')

    _, writes = assignment_lines(fn, 'parameters')

    assert writes == [2]
