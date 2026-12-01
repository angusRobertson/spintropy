"""Tests for kernel/utilities/report.py.

report() puts the names of the functions on the call stack, outermost first, in
front of each message, as report.m does with the names dbstack gives. It reads
each caller's name from the caller's code object and keeps no frame object, so
a function that reports frees its local variables when it returns, as MATLAB
frees a function's workspace. A kept list of frames would hold report()'s own
frame in a reference cycle, and through it every caller's frame and locals,
until the cyclic garbage collector happened to run. inspect.stack() would also
read every frame's source to give names alone.

The prefix is compared with one built from the names inspect.stack() gives at
the same call, at several depths, from module code and from code compiled and
executed as the example runner executes an example.

Coverage: SCOPE31-PARTIAL -- the call stack prefix, the lifetime of a caller's
locals, what report() reads to name its callers, the .m's not_useful and mdcs names,
and one write for each line on stdout and stderr. The input checks are not tested here.
"""

from __future__ import annotations

import _thread
import gc
import inspect
import io
import linecache
import sys
import threading
import types
import weakref
from typing import Any

import numpy as np
import pytest

from spintropy import report

# Code laid out as an example is, which reports from depth frames below its own
EXAMPLE_SOURCE = """\
import inspect

from spintropy import report


def descend_and_report(spin_system, depth, stack_names):
    if depth > 0:
        descend_and_report(spin_system, depth - 1, stack_names)
        return
    stack_names.extend([frame_info.function for frame_info in inspect.stack()])
    report(spin_system, 'the message')


descend_and_report(spin_system, depth, stack_names)
"""


def _reporting_caller(spin_system):
    """Report once while a local array is alive, and return a weak reference to the array."""
    local_array = np.ones(8)
    local_reference = weakref.ref(local_array)
    report(spin_system, 'a message')
    return local_reference


def _silent_caller(spin_system):
    """Hold a local array without reporting, and return a weak reference to the array."""
    local_array = np.ones(8)
    return weakref.ref(local_array)


def _holder_of_a_reporting_caller(spin_system):
    """Hold a local array while a function this one calls reports, and return weak references to both arrays."""
    held_array = np.ones(8)
    held_reference = weakref.ref(held_array)
    callee_reference = _reporting_caller(spin_system)
    return held_reference, callee_reference


def test_report_frees_the_callers_locals_when_it_returns():
    """With the cyclic collector off, the locals of report()'s callers are freed as soon as each caller returns."""
    spin_system = {'sys': {'output': io.StringIO()}}
    collector_was_on = gc.isenabled()
    gc.disable()
    try:
        # Without a report() call, reference counting frees a local at the return
        silent_reference = _silent_caller(spin_system)
        assert silent_reference() is None

        # The function that reports, and the one above it, free theirs as well
        held_reference, callee_reference = _holder_of_a_reporting_caller(spin_system)
        assert callee_reference() is None
        assert held_reference() is None
    finally:
        if collector_was_on:
            gc.enable()


def test_report_reads_no_source_to_name_its_callers():
    """report() takes each caller's name from its code object and opens no source file for it."""
    output = io.StringIO()
    source_reads = []
    this_thread = threading.get_ident()

    def recording(function):
        """Wrap a linecache function so that each call this thread makes is recorded."""

        def recorder(*arguments, **keywords):
            if threading.get_ident() == this_thread:
                source_reads.append(function.__name__)
            return function(*arguments, **keywords)

        return recorder

    # Every line inspect.stack() reads for a frame's context goes through linecache
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(linecache, 'checkcache', recording(linecache.checkcache))
        patch.setattr(linecache, 'getlines', recording(linecache.getlines))
        _reporting_caller({'sys': {'output': output}})
    assert output.getvalue().endswith(' ]  a message\n')
    assert source_reads == []


def _parfor_call(function, *arguments):
    """Named as the pool's task function is, above which report() names nothing."""
    function(*arguments)


def _descend_and_report(spin_system, depth, stack_names):
    """Descend depth more frames, then record the names inspect.stack() gives there, and report."""
    if depth > 0:
        _descend_and_report(spin_system, depth - 1, stack_names)
        return
    stack_names.extend([frame_info.function for frame_info in inspect.stack()])
    report(spin_system, 'the message')


def _run_as_an_example(example_path, spin_system, depth, stack_names):
    """Compile the file under its own name and execute it as __main__, as the example runner does."""
    namespace = {
        '__name__': '__main__',
        '__file__': str(example_path),
        'spin_system': spin_system,
        'depth': depth,
        'stack_names': stack_names,
    }
    exec(compile(example_path.read_text(), str(example_path), 'exec'), namespace)


def _prefix_from_names(stack_names):
    """The bracketed prefix composed from the names on the stack, innermost first.

    The chains in these tests hold no name that report()'s list of
    parallelisation rigging or its loop-body rule removes, so of its rules only
    three apply here: nothing above a pool task's frame is named, module-level
    code has no name, and the text is padded or rolled to 50 columns.
    """
    kept = []
    for name in stack_names:
        if name == '_parfor_call':
            break
        if name != '<module>':
            kept.append(name)
    prefix = ' > '.join(reversed(kept))
    if not prefix:
        prefix = ' '
    if len(prefix) < 50:
        return '[' + prefix.ljust(50) + ' ]'
    return '[...' + prefix[-47:] + ' ]'


@pytest.mark.parametrize('depth', [0, 1, 2, 5, 12])
def test_report_prefix_from_module_code_is_the_one_inspect_stack_gives(depth):
    """From functions of an imported module, the prefix is the one composed from inspect.stack()'s names."""
    output = io.StringIO()
    stack_names: list[str] = []
    _parfor_call(_descend_and_report, {'sys': {'output': output}}, depth, stack_names)
    assert stack_names[0] == '_descend_and_report'
    assert output.getvalue() == _prefix_from_names(stack_names) + '  the message\n'


@pytest.mark.parametrize('depth', [0, 1, 2, 5, 12])
def test_report_prefix_from_an_executed_example_is_the_one_inspect_stack_gives(tmp_path, depth):
    """From code compiled under an example's file name and executed, the prefix is the one inspect.stack() gives."""
    example_path = tmp_path / 'reporting_example.py'
    example_path.write_text(EXAMPLE_SOURCE)
    output = io.StringIO()
    stack_names: list[str] = []
    _parfor_call(_run_as_an_example, example_path, {'sys': {'output': output}}, depth, stack_names)
    assert stack_names[: depth + 3] == ['descend_and_report'] * (depth + 1) + ['<module>', '_run_as_an_example']
    assert output.getvalue() == _prefix_from_names(stack_names) + '  the message\n'


def _outermost_caller(spin_system):
    """The outer function of a three-deep chain."""
    _middle_algorithm(spin_system)


def _middle_algorithm(spin_system):
    """Named as a parfor loop body is, so the prefix leaves it out."""
    _innermost_caller(spin_system)


def _innermost_caller(spin_system):
    """The function that reports."""
    report(spin_system, 'the message')


def test_report_prefix_names_the_callers_outermost_first():
    """The prefix ends with the callers, outermost first, and leaves out a loop body's frame."""
    output = io.StringIO()
    _outermost_caller({'sys': {'output': output}})
    prefix, message = output.getvalue().rstrip('\n').split(' ]  ', 1)
    assert message == 'the message'
    assert prefix.endswith('_outermost_caller > _innermost_caller')


def _worker_side_caller(spin_system):
    """The function that reports inside a worker."""
    report(spin_system, 'from a worker')


def test_report_prefix_stops_at_the_pool_task():
    """Nothing above a frame named _parfor_call reaches the prefix, which is then padded to 50 columns."""
    output = io.StringIO()
    _parfor_call(_worker_side_caller, {'sys': {'output': output}})
    assert output.getvalue() == '[' + '_worker_side_caller'.ljust(50) + ' ]  from a worker\n'


class _SignallingOutput:
    """An output target that keeps what is written to it and signals the first write."""

    def __init__(self):
        self.text = ''
        self.written = threading.Event()

    def write(self, text):
        self.text += text
        self.written.set()


def test_report_with_no_python_caller_prints_the_blank_prefix():
    """report() run as a bare thread's own function, with no Python frame above it, prints the blank prefix."""
    output = _SignallingOutput()
    _thread.start_new_thread(report, ({'sys': {'output': output}}, 'from a bare thread'))
    assert output.written.wait(timeout=30)
    assert output.text == '[' + ' '.ljust(50) + ' ]  from a bare thread\n'


def _prefix_from_a_bare_thread(outermost, *arguments):
    """Run a function as a bare thread's own, so that the stack holds its frames alone, and return what it reports."""
    output = _SignallingOutput()
    _thread.start_new_thread(outermost, ({'sys': {'output': output}}, *arguments))
    assert output.written.wait(timeout=30)
    return output.text


def distributed_execution(spin_system):
    """Named as the .m's mdcs entry, and reports from directly under it."""
    report(spin_system, 'from a worker')


def _body_under_rigging(spin_system):
    """Reports from a function called by a frame of the .m's mdcs entry."""
    report(spin_system, 'from a worker')


def _outer_of_rigging(spin_system):
    """A caller above a frame of the .m's mdcs entry."""
    namespace = {'body': _body_under_rigging}
    rigging = compile('def distributed_execution(spin_system):\n    body(spin_system)\n', 'rigging', 'exec')
    exec(rigging, namespace)
    namespace['distributed_execution'](spin_system)


def test_a_distributed_execution_frame_prints_as_parfor_spmd():
    """mdcs={'distributed_execution'} names such a frame 'parfor/spmd > '."""
    text = _prefix_from_a_bare_thread(distributed_execution)
    assert text == '[' + 'parfor/spmd'.ljust(50) + ' ]  from a worker\n'


def test_a_distributed_execution_frame_keeps_its_place_in_the_prefix():
    """The frames either side of it print in their usual order, and the separators are the usual ones."""
    text = _prefix_from_a_bare_thread(_outer_of_rigging)
    expected = '_outer_of_rigging > parfor/spmd > _body_under_rigging'
    assert text == '[...' + expected[-47:] + ' ]  from a worker\n'


@pytest.mark.parametrize('name', ['make_general_channel/channel_general', 'ThreadsParforEngine.getCompleteIntervals'])
def test_the_two_names_of_upstream_are_left_out(name):
    """The last two names of report.m's not_useful list name nothing in the prefix."""

    def named_frame(spin_system):
        report(spin_system, 'through a named frame')

    renamed = types.FunctionType(named_frame.__code__.replace(co_name=name), globals(), name, None, None)
    text = _prefix_from_a_bare_thread(renamed)
    assert text == '[' + ' '.ljust(50) + ' ]  through a named frame\n'


class _WriteRecorder:
    """A stream that keeps each write as it was made."""

    def __init__(self):
        self.writes = []

    def write(self, text):
        self.writes.append(text)

    def flush(self):
        pass


@pytest.mark.parametrize(('output_target', 'stream_name'), [(1, 'stdout'), (2, 'stderr'), (3, 'stdout')])
def test_a_line_and_its_newline_are_one_write(monkeypatch, output_target, stream_name):
    """fprintf(fid,'%s\\n',report_string) is one write; print() makes two, which pool workers on one log can split."""
    recorder = _WriteRecorder()
    monkeypatch.setattr(sys, stream_name, recorder)
    report({'sys': {'output': output_target}}, 'one line')
    assert len(recorder.writes) == 1
    assert recorder.writes[0].endswith(' ]  one line\n')
    assert recorder.writes[0].count('\n') == 1


def test_the_line_on_stdout_reads_as_it_did(capsys):
    """The equal working input: the text that reaches the console is the prefix, the message and one newline."""

    def caller_of_report(spin_system):
        report(spin_system, 'the same line')

    caller_of_report({'sys': {'output': 1}})
    captured = capsys.readouterr()
    assert captured.err == ''
    assert captured.out.startswith('[')
    assert captured.out.endswith(' ]  the same line\n')
    assert captured.out.count('\n') == 1


class _RawRecorder(io.RawIOBase):
    """The file descriptor's side of a stream: each write that would reach it, as bytes."""

    def __init__(self):
        super().__init__()
        self.writes = []

    def writable(self):
        return True

    def write(self, data):
        self.writes.append(bytes(data))
        return len(data)


@pytest.mark.parametrize(('output_target', 'stream_name'), [(1, 'stdout'), (2, 'stderr')])
def test_one_line_reaches_an_unbuffered_stream_as_one_system_write(monkeypatch, output_target, stream_name):
    """python -u's own stream layout, a text layer with write_through over the raw file: lines cannot merge in a log."""
    raw: Any = _RawRecorder()
    monkeypatch.setattr(sys, stream_name, io.TextIOWrapper(raw, encoding='utf-8', write_through=True))
    report({'sys': {'output': output_target}}, 'one line')
    assert len(raw.writes) == 1
    assert raw.writes[0].endswith(b' ]  one line\n')
    assert raw.writes[0].count(b'\n') == 1
