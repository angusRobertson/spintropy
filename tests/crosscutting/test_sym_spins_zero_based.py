"""Corpus-wide 0-based check on bas['sym_spins'].

A spin group copied verbatim from MATLAB keeps its 1-based indices, as in

    bas.sym_spins={[14 15 16],[21 22 23]};

Where a group names the last spin, the index is out of range and symmetry()
raises IndexError. Where none does, the indices are in range but name the
wrong spins, silently asserting a symmetry the molecule does not have. That is
the more dangerous form of the bug, and the reason this check is corpus-wide
rather than a regression test on one example.

The check here is structural, not a MATLAB diff: every group of spins declared
permutation-equivalent must actually be equivalent in the spin system, which
means same isotope and same chemical shift. Off-by-one groups break that.
"""

from __future__ import annotations

import ast

import pytest

from _paths import EXAMPLES


def _literals(tree, *names):
    """Every literal assigned to a subscript ending in one of *names*."""
    found = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            key = None
            if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant):
                key = target.slice.value
            if key in names:
                try:
                    found[key] = ast.literal_eval(node.value)
                except ValueError:
                    pass
        # dict-literal form: bas = {..., 'sym_spins': [...]}
        if isinstance(node.value, ast.Dict):
            for k, v in zip(node.value.keys, node.value.values):
                if isinstance(k, ast.Constant) and k.value in names:
                    try:
                        found[k.value] = ast.literal_eval(v)
                    except ValueError:
                        pass
    return found


def _collect():
    """Examples declaring sym_spins, with their isotopes and shifts."""
    cases = []
    for path in sorted(EXAMPLES.rglob('*.py')):
        text = path.read_text(errors='replace')
        if 'sym_spins' not in text:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:  # pragma: no cover
            continue
        found = _literals(tree, 'sym_spins', 'isotopes', 'scalar')
        if 'sym_spins' not in found or 'isotopes' not in found:
            continue
        cases.append(pytest.param(path.relative_to(EXAMPLES).as_posix(), found, id=path.stem))
    return cases


CASES = _collect()


def test_the_corpus_scan_found_examples():
    """Guard against the scan silently matching nothing."""
    assert len(CASES) >= 20, f'expected the sym_spins corpus to be substantial, got {len(CASES)}'


@pytest.mark.parametrize('name, spec', CASES)
def test_sym_spins_are_in_range(name, spec):
    """A 1-based list overruns the spin count whenever the last spin is used."""
    nspins = len(spec['isotopes'])
    for group in spec['sym_spins']:
        for index in group:
            assert 0 <= index < nspins, (
                f'{name}: sym_spins index {index} outside 0..{nspins - 1} — MATLAB is 1-based, Python is 0-based'
            )


@pytest.mark.parametrize('name, spec', CASES)
def test_symmetry_related_spins_share_an_isotope(name, spec):
    """Permutation symmetry can only relate spins of the same isotope."""
    isotopes = spec['isotopes']
    for group in spec['sym_spins']:
        kinds = {isotopes[i] for i in group}
        assert len(kinds) == 1, (
            f'{name}: sym_spins group {group} mixes isotopes {sorted(kinds)} — '
            f'the group indices are almost certainly off by one'
        )


@pytest.mark.parametrize('name, spec', CASES)
def test_no_group_looks_like_it_was_left_one_based(name, spec):
    """Catch the in-range off-by-one, which no range check can see.

    A group is flagged only when it spans several chemical shifts AND the
    same group shifted down by one is shift-uniform. That pair of facts is
    the signature of a 1-based list left unconverted; either fact alone is
    not evidence of anything.

    The conjunction matters: symmetry_3 deliberately declares the complete
    S6 group over valine's two methyls, whose shifts genuinely differ (1.027
    and 0.976), as its .m does. A bare "equivalent spins share a shift" rule
    would condemn that upstream example; requiring the shifted group to be
    uniform does not.
    """
    shifts = spec.get('scalar')
    if not isinstance(shifts, list) or len(shifts) != len(spec['isotopes']):
        pytest.skip('no flat scalar shift list to check against')
    if not all(isinstance(s, (int, float)) for s in shifts):
        pytest.skip('shifts are not all plain numbers')

    def spread(group):
        return {round(float(shifts[i]), 9) for i in group}

    for group in spec['sym_spins']:
        if len(spread(group)) == 1:
            continue
        # A group holding index 0 cannot be a 1-based list
        if min(group) < 1:
            continue
        if len(spread([i - 1 for i in group])) == 1:
            pytest.fail(
                f'{name}: sym_spins group {group} spans shifts '
                f'{sorted(spread(group))}, but {[i - 1 for i in group]} is '
                f'uniform — the group was left 1-based'
            )
