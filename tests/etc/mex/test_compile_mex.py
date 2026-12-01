"""Tests for etc/mex/compile_mex.py: the five compiler calls, and that nothing is built.

The reference hands five C++ sources to its MEX compiler, in a fixed order, the first three with two pass-through
flags that the last two do not carry. The module keeps those calls and reports them, because the package has no
compiled layer.

Coverage: WRITTEN -- both functions of the module.
"""

from __future__ import annotations

import importlib
import os

import spintropy

compile_mex_module = importlib.import_module('spintropy.etc.mex.compile_mex')

ROOT = os.path.dirname(os.path.abspath(spintropy.__file__))
COMMON_FLAGS = ['-R2018a', '-O', '-DNDEBUG']
PASS_THROUGH_FLAGS = ['COMPFLAGS=$COMPFLAGS', 'LINKFLAGS=$LINKFLAGS']

# The five calls of the reference's text, with its installation root taken as this package's
EXPECTED_CALLS = [
    COMMON_FLAGS
    + PASS_THROUGH_FLAGS
    + [ROOT + '/kernel/line_shapes/lorentzcon.cpp', '-outdir', ROOT + '/kernel/line_shapes'],
    COMMON_FLAGS
    + PASS_THROUGH_FLAGS
    + [ROOT + '/kernel/line_shapes/gausscon.cpp', '-outdir', ROOT + '/kernel/line_shapes'],
    COMMON_FLAGS
    + PASS_THROUGH_FLAGS
    + [ROOT + '/kernel/eigenfields/cubic_roots.cpp', '-outdir', ROOT + '/kernel/eigenfields'],
    COMMON_FLAGS + [ROOT + '/kernel/indexing/spsortrows.cpp', '-outdir', ROOT + '/kernel/indexing'],
    COMMON_FLAGS + [ROOT + '/kernel/indexing/spunicols.cpp', '-outdir', ROOT + '/kernel/indexing'],
]


def test_the_five_calls_keep_their_order_and_their_arguments(monkeypatch):
    received_calls = []
    monkeypatch.setattr(compile_mex_module, 'mex', lambda *arguments: received_calls.append(list(arguments)))
    assert compile_mex_module.compile_mex() is None
    assert received_calls == EXPECTED_CALLS


def test_each_call_reports_the_build_it_was_asked_for(capsys):
    compile_mex_module.compile_mex()
    reported_lines = capsys.readouterr().out.splitlines()
    assert reported_lines == [
        'mex: Spintropy has no MEX layer, nothing compiled: ' + ' '.join(call) for call in EXPECTED_CALLS
    ]


def test_nothing_is_written_into_the_directories_it_names(capsys):
    named_directories = sorted({call[-1] for call in EXPECTED_CALLS})
    listings_before = {directory: sorted(os.listdir(directory)) for directory in named_directories}
    compile_mex_module.compile_mex()
    capsys.readouterr()
    assert {directory: sorted(os.listdir(directory)) for directory in named_directories} == listings_before


def test_the_stand_in_opens_nothing_it_is_handed(capsys):
    absent_source = os.path.join(ROOT, 'no_such_directory', 'no_such_source.cpp')
    assert compile_mex_module.mex('-O', absent_source) is None
    assert absent_source in capsys.readouterr().out
