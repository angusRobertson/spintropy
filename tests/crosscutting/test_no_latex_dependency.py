"""Spintropy renders its plot text with matplotlib's BUILT-IN mathtext.

MATLAB's `'Interpreter','latex'` interprets LaTeX markup, and MATLAB's Text
Properties documentation says that it supports "most standard LaTeX math mode
commands". matplotlib's `usetex=True` is a different thing entirely: it shells
out to a real TeX installation, which puts ~5 GB of TeX Live between a user and
their first plot, for a feature Spinach never needed.

matplotlib's mathtext is the faithful analogue -- a LaTeX subset too, built in,
with no installation. These tests are what stops `usetex=True` coming back:
the failure mode it produces is not an exception on a machine where TeX
happens to be installed, but a crash on every machine where it is not.
"""

from __future__ import annotations

import ast
import pathlib

import matplotlib
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from spintropy import kcolourbar, klegend, ksgtitle, ktitle, kxlabel, kylabel  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
KFUNCS = {'ktitle', 'ksgtitle', 'kxlabel', 'kylabel', 'kzlabel', 'klegend', 'kcolourbar'}


def corpus_label_strings() -> set[str]:
    """Every literal string the tree hands to a k* text helper."""

    found: set[str] = set()
    for path in (ROOT / 'src' / 'spintropy').rglob('*.py'):
        if '__pycache__' in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, 'attr', None)
            if name not in KFUNCS:
                continue
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    found.add(arg.value)
                elif isinstance(arg, (ast.List, ast.Tuple)):
                    for element in arg.elts:
                        if isinstance(element, ast.Constant) and isinstance(element.value, str):
                            found.add(element.value)
    return found


def test_no_module_asks_for_a_tex_installation():
    offenders = []
    for path in (ROOT / 'src' / 'spintropy').rglob('*.py'):
        if '__pycache__' in path.parts:
            continue
        text = path.read_text(encoding='utf-8', errors='replace')
        if 'usetex' in text:
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f'usetex=True requires a TeX installation; found in: {offenders}'


def test_rcparam_default_is_not_usetex():
    # A module setting this globally on import would reintroduce the dependency
    # without any module containing the string `usetex` at a call site.
    assert matplotlib.rcParams['text.usetex'] is False


def test_every_corpus_label_renders_under_mathtext():
    strings = corpus_label_strings()
    assert len(strings) > 100, f'only {len(strings)} label strings found -- has the AST walk broken?'

    fig, ax = plt.subplots()
    failures = []
    for text in sorted(strings):
        for helper in (ktitle, ksgtitle, kxlabel, kylabel):
            try:
                helper(text)
                fig.canvas.draw()
            except Exception as exc:  # noqa: BLE001
                failures.append((helper.__name__, text, f'{type(exc).__name__}: {exc}'))
    plt.close(fig)
    assert not failures, f'{len(failures)} label(s) will not render: {failures[:5]}'


@pytest.mark.parametrize('helper', [ktitle, ksgtitle])
def test_bold_titles_carry_no_literal_backslash(helper):
    # Without a TeX installation matplotlib does not raise on a title built as
    # r'\textbf{' + x + '}' -- it DRAWS it, backslash and braces and all
    fig, ax = plt.subplots()
    helper('spin coherence')
    fig.canvas.draw()
    drawn = ax.get_title() if helper is ktitle else fig._suptitle.get_text()
    weight = ax.title.get_fontweight() if helper is ktitle else fig._suptitle.get_fontweight()
    plt.close(fig)
    assert drawn == 'spin coherence'
    assert weight == 'bold'


def test_legend_and_colourbar_render_maths():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label=r'$\Gamma_P/2\pi$, kHz')
    klegend(ax=ax)
    image = ax.imshow([[0, 1], [1, 0]])
    plt.sca(ax)
    plt.sci(image)
    kcolourbar(r'$\Delta S/S_0$', ax=ax)
    fig.canvas.draw()
    plt.close(fig)
