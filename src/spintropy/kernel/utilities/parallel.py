"""
Shared parallelization infrastructure for Spintropy. The centrepiece
is parfor(), the Python form of a MATLAB parfor loop: the loop
body is written once, as a module-level function, and that same
function object runs on the serial and on the parallel path.

Environment variables:

    SPINTROPY_SERIAL=1   Disables all parallelization (debugging)
    SPINTROPY_WORKER=1   Set automatically inside worker processes
                         to prevent nested pool creation

Usage pattern:

    from spintropy import parfor

    def _powder_algorithm(n, alphas, betas, gammas, spin_system, parameters):
        # ...the loop body, for orientation n...
        return answer

    ans_array = parfor(_powder_algorithm, range(n_orients),
                       (alphas, betas, gammas, spin_system, parameters),
                       serial=parameters['serial'],
                       progress=parfor_progr)

The body takes the loop item first and the broadcast variables after
it, and indexes them by the loop item. An input sliced by the loop
index is the exception: its slices are the items, so that each worker
receives only its own.

The worker pool is created once per session and reused. Broadcast variables are pickled to the workers once
per call, so everything in a broadcast tuple must be picklable; the
serial and parallel paths therefore accept exactly the same inputs.

parfor() is the only way to run a loop across processes here. There is
deliberately no second entry point that builds its own pool.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import ast
import atexit
import inspect
import io
import multiprocessing
import multiprocessing.util
import os
import pickle
import signal
import sys
import textwrap
import threading
import tokenize
import warnings

import threadpoolctl

from spintropy import isworkernode, poolsize
from spintropy.kernel.backend import get_backend, set_backend
from spintropy.kernel.utilities.poolsize import _cpu_count

# Worker processes are started by a fork server, or spawned where there is none (Windows);
# the broadcast travels by pickle, so the safe start method costs nothing that matters,
# and the per-session pool pays its higher creation cost once
_START_METHOD = 'forkserver' if 'forkserver' in multiprocessing.get_all_start_methods() else 'spawn'
_MP_CONTEXT: multiprocessing.context.BaseContext = multiprocessing.get_context(_START_METHOD)

# Sentinel distinguishing "no initial value supplied" from a legitimate None
_NO_INITIAL = object()

# Seconds a worker will wait at the broadcast barrier for its peers. Finite
# by necessity: an infinite wait turns one dead worker into a hung run.
_BARRIER_TIMEOUT = 600.0

# How often a waiting client looks up from the queue to ask whether the pool
# is still alive. Only a call that has heard nothing for this long pays it.
_POLL_SECONDS = 5.0

# The session pool, its width, and the barrier its workers synchronise on.
# Empty in a worker process, which never creates a pool of its own.
_POOL = None
_POOL_WIDTH = 0
_POOL_BARRIER = None

# The workers the session pool was built with. A pool that has lost one of them is never
# asked to terminate, and never used again. KEEP: 7264caf7c915d63e226d79
_POOL_WORKERS: list = []

# What the pool's workers already hold: the bytes of the (body, broadcast) blob last
# installed, and the pids the install ran in; keyed on the bytes, never on identity, since
# a client may change a broadcast element in place between calls. KEEP: e75195d49c4e98e1b5aefa
_INSTALLED: tuple[bytes, tuple[int, ...]] | None = None

# The client's warning filters as the last install sent them. Read only while
# _INSTALLED says that install stands, so it needs no clearing of its own.
_WARN_STATE_SENT: list | None = None

# The client's backend name as the last install sent it, read on the same terms
_BACKEND_SENT: str | None = None

# Whether the call of the last install used the GPU, as it sent it, read on the same terms
_USES_GPU_SENT: bool | None = None

# One client thread at a time may hold the pool. The workers carry one
# broadcast between them, so two threads installing concurrently would swap
# each other's payloads -- silently, with wrong numbers rather than an error.
# KEEP: 2b9567d56eeaccb5b9747a
_POOL_MUTEX = threading.RLock()

# Set while this thread is inside the parallel path, so that a parfor reached
# from a progress or reduction callback runs serially instead of reinstalling
# the broadcast the outer call is still using.
_CLIENT_BUSY = threading.local()

# Worker-side slot for the loop body and its broadcast variables: empty in
# the client process, filled by _parfor_install once per parfor() call
_parfor_state: dict = {}


def is_serial() -> bool:
    """Check whether parallelization should be bypassed.

    Returns True if any of the following hold:

    - ``SPINTROPY_SERIAL=1`` is set in the environment
    - ``SPINTROPY_WORKER=1`` is set (already inside a worker process)
    - this process may run on one CPU, or the count cannot be read
      (single-core machine), whatever worker count ``create()`` was
      given: that count sizes the pool, which ``parfor()`` tests
      separately, and not the threads of this process

    Returns
    -------
    bool
        True if all loops should run serially.
    """
    if os.environ.get('SPINTROPY_SERIAL', '0') == '1':
        return True
    if isworkernode():
        return True
    if _cpu_count() <= 1:
        return True
    return False


def mark_as_worker() -> None:
    """Mark the current process as a parallel worker.

    Call this inside worker initializer functions to prevent
    nested pool creation. Any inner call to ``is_serial()``
    will return True.
    """
    os.environ['SPINTROPY_WORKER'] = '1'


class ParforLambdaError(ValueError):
    """A broadcast carried something that cannot be pickled.

    A subclass of ValueError so that existing ``except ValueError`` and
    ``pytest.raises(ValueError)`` around parfor() keep working; the type
    exists so a caller that wants to handle this case specifically can.
    """


class ParforGuardError(RuntimeError):
    """The script would be re-run by the workers it is asking for.

    A RuntimeError subclass, which is what multiprocessing itself raises for
    this condition; the type exists so the refusal can be caught specifically
    and so the message can compose the fix.
    """


# What __main__ was when this module was imported, read now because CPython deletes
# __main__.__file__ at shutdown, where a parfor reached from an atexit handler would
# otherwise look exactly like one typed into a notebook
_MAIN_AT_IMPORT = sys.modules.get('__main__')
_MAIN_FILE_AT_IMPORT = getattr(_MAIN_AT_IMPORT, '__file__', None)
_MAIN_SPEC_AT_IMPORT = getattr(getattr(_MAIN_AT_IMPORT, '__spec__', None), 'name', None)

# One verdict per module code object, since what the check asks is a property of the whole
# file; the code object is the key rather than the path, because it is what f_lineno belongs
# to, and holding it keeps id() from being recycled underneath the cache
_GUARD_VERDICT: dict = {}

# How the workers come to exist, in the words of the start method in force.
# The two are genuinely different: spawn re-runs the file once per worker,
# forkserver once in total, in the server every worker is then forked from.
_REIMPORT_STORY = {
    'forkserver': (
        "With start method 'forkserver' the pool's server process runs this\n"
        'file again -- once, before any worker exists -- and every worker is\n'
        'forked from the result.'
    ),
    'spawn': (
        "With start method 'spawn' every worker process runs this file again\n"
        '-- one re-run per worker, and the pool replaces workers as fast as\n'
        'they die, so the count is not bounded by the width of the pool.'
    ),
}

# The messages of the three refusals, each of which shows the fix
_GUARD_MESSAGE = (
    'parfor: this script calls parfor() from module level, and nothing in it\n'
    'tests __name__ at all.\n\n'
    'Workers are built by re-running this file, not by copying this process.\n'
    '{story}\n'
    "The re-run has __name__ set to '__mp_main__', so every module-level\n"
    'statement executes a second time -- including this parfor() call, which\n'
    'then tries to build a pool of its own.\n\n'
    'Put the statements that DO the work under a guard, and leave the def\n'
    'statements at module level so the workers can import them:\n\n'
    '    def {body_name}(item, ...):\n'
    '        ...                       # the loop body stays at module level\n\n'
    "    if __name__ == '__main__':\n"
    '        ...                       # everything that RUNS goes under here\n'
    '        result = parfor({body_name}, ...)\n'
)

_INTERACTIVE_MESSAGE = (
    'parfor: the loop body {name}() is defined in this interactive session,\n'
    'and a worker process cannot import an interactive session: with start\n'
    'method {method!r} the workers are separate interpreters and they obtain\n'
    'your function by importing it by name, not by copying it.\n'
    'Put {name}() in a .py file on the path -- next to your notebook is\n'
    "enough, the workers inherit this session's sys.path -- and import it:\n\n"
    '    from mybodies import {name}\n'
)

_HIDDEN_MESSAGE = (
    'parfor: the loop body {name}() is defined INSIDE the\n'
    "if __name__ == '__main__' block ({file}:{lineno}).\n"
    "Worker processes re-run this file with __name__ set to '__mp_main__',\n"
    'so nothing inside that block exists for them and {name} cannot be found\n'
    'by import. Move the def out to module level, above the guard, and leave\n'
    'only the statements that run under it:\n\n'
    '    def {name}(item, ...):\n'
    '        ...                       # out here, so a worker can import it\n\n'
    "    if __name__ == '__main__':\n"
    '        result = parfor({name}, ...)\n'
)


def _read_source(path: str) -> str | None:
    """The text of a source file, or None if it cannot be read as source.

    ``tokenize.open`` rather than ``open``: it honours the PEP 263 coding
    cookie and strips a byte-order mark. Plain ``open`` decodes with the
    locale encoding, so under a non-UTF-8 locale every accented comment in
    the file would silently disable the check.
    """
    try:
        with tokenize.open(path) as handle:
            return handle.read()
    except (OSError, SyntaxError, ValueError, UnicodeDecodeError):
        return None


def _tests_dunder_name(tree) -> bool:
    """Does this file test ``__name__`` anywhere at all?

    Deliberately a much weaker question than "is this line inside a
    ``__main__`` guard". Recognising guards positively cannot be made
    reliable -- ``and``-combined tests, ``match`` statements, an inverted
    test with an ``else``, and a guard assigned to a flag first are all in
    use, and the flag form is not reachable by shape-matching at all.
    Asking only whether the author is guard-*aware* fails in the safe
    direction: the worst it can do is stay quiet.
    """
    # Any test, match subject or assigned value that reads __name__
    for node in ast.walk(tree):
        test = None
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            test = node.test
        elif isinstance(node, ast.Match):
            test = node.subject
        elif isinstance(node, ast.Assign):
            test = node.value
        if test is None:
            continue
        for inner in ast.walk(test):
            if isinstance(inner, ast.Name) and inner.id == '__name__':
                return True
    return False


def _guard_protects(tree, lineno: int) -> bool:
    """Is this line inside a recognisable ``__main__`` guard block?

    Used only where failing to recognise a guard means saying nothing, so
    the narrowness that makes it wrong for the check above is harmless here.
    """

    def is_main_test(test) -> bool:
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            return False
        operands = [test.left, test.comparators[0]]
        names = [node for node in operands if isinstance(node, ast.Name) and node.id == '__name__']
        if not names:
            return False
        other = operands[1 - operands.index(names[0])]
        if isinstance(test.ops[0], ast.Eq):
            return isinstance(other, ast.Constant) and other.value == '__main__'
        if isinstance(test.ops[0], ast.In):
            return isinstance(other, (ast.Tuple, ast.List, ast.Set)) and any(
                isinstance(element, ast.Constant) and element.value == '__main__' for element in other.elts
            )
        return False

    # The line lies in the body of an if statement whose test is a __main__ test
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and is_main_test(node.test):
            first, last = node.body[0], node.body[-1]
            if first.lineno <= lineno <= (last.end_lineno or last.lineno):
                return True
    return False


def _source_is_what_is_running(text: str, frame) -> bool:
    """Does the file on disk compile to the code object that is executing?

    ``f_lineno`` comes from the code compiled when the process started; the
    text comes from the disk now. An editor save mid-run, or a stale bytecode
    cache, makes the two disagree, and a line number read against the wrong
    file is a guess, which the check declines to make.
    """
    try:
        fresh = compile(text, frame.f_code.co_filename, 'exec')
    except (SyntaxError, ValueError):
        return False
    return fresh.co_code == frame.f_code.co_code


def _main_module_frame(main_globals, abspath: str):
    """The frame running ``__main__``'s module body, from the file named.

    Anchored on the filename, not merely on the globals. ``pdb`` clears and
    reuses ``__main__``'s dict, so its own module frame satisfies the
    globals test, and, being outermost, would otherwise be taken for the
    script's.
    """
    # Walk out to the outermost frame running the script's module body
    frame = sys._getframe()
    found = None
    while frame is not None:
        code = frame.f_code
        if (
            frame.f_globals is main_globals
            and code.co_name == '<module>'
            and os.path.abspath(code.co_filename) == abspath
        ):
            found = frame
        frame = frame.f_back
    return found


def _main_script_path() -> str | None:
    """The file ``__main__`` was loaded from, if it is a readable file."""
    path = _MAIN_FILE_AT_IMPORT
    if path is None and _MAIN_SPEC_AT_IMPORT is not None:
        main = sys.modules.get('__main__')
        path = getattr(getattr(main, '__spec__', None), 'origin', None)
    if path is None or path.startswith('<') or not os.path.isfile(path):
        return None
    return os.path.abspath(path)


def _refuse_unguarded_main(body) -> None:
    """Refuse a module-level call the workers would run again.

    Every early return here is a decision to say nothing, and each one is
    deliberate: an unguarded script that gets through is no worse off than
    it is today, while a guarded script wrongly refused is a working
    program broken by a library that thought it knew better.
    """
    # Only a script read from a file can be re-run by the workers
    main = sys.modules.get('__main__')
    if main is None or _MAIN_AT_IMPORT is None:
        return
    abspath = _main_script_path()
    if abspath is None:
        return

    # A call not reached from the module body is not re-run
    frame = _main_module_frame(vars(main), abspath)
    if frame is None:
        return

    # Ask once per module code object whether the running file tests __name__ anywhere
    verdict = _GUARD_VERDICT.get(frame.f_code)
    if verdict is None:
        text = _read_source(abspath)
        if text is None or not _source_is_what_is_running(text, frame):
            return
        try:
            tree = ast.parse(text, abspath)
        except (SyntaxError, ValueError):
            return
        verdict = _tests_dunder_name(tree)
        _GUARD_VERDICT[frame.f_code] = verdict
    if verdict:
        return

    raise ParforGuardError(
        _GUARD_MESSAGE.format(
            story=_REIMPORT_STORY.get(_START_METHOD, _REIMPORT_STORY['spawn']),
            body_name=getattr(body, '__name__', 'body'),
        )
        + f'\nThe unprotected statement is at {os.path.basename(abspath)}:{frame.f_lineno}.'
    )


def _refuse_hidden_body(body) -> None:
    """Refuse a body no worker will be able to import.

    Two shapes, both of which would otherwise surface as ``AttributeError:
    module '__mp_main__' has no attribute ...`` raised inside a worker, a
    long way from the line that caused them.
    """
    # Only a body that __main__ defines and binds under its own name is in question
    if getattr(body, '__module__', None) != '__main__':
        return
    main = sys.modules.get('__main__')
    name = getattr(body, '__name__', None)
    if main is None or name is None or getattr(main, name, None) is not body:
        return

    # A body defined in an interactive session cannot be imported at all
    if _MAIN_FILE_AT_IMPORT is None and _MAIN_SPEC_AT_IMPORT is None:
        raise ParforGuardError(_INTERACTIVE_MESSAGE.format(name=name, method=_START_METHOD))

    # A body defined inside a recognisable __main__ guard of the script is refused too
    abspath = _main_script_path()
    lineno = getattr(getattr(body, '__code__', None), 'co_firstlineno', None)
    if abspath is None or lineno is None:
        return
    text = _read_source(abspath)
    if text is None:
        return
    try:
        tree = ast.parse(text, abspath)
    except (SyntaxError, ValueError):
        return
    if not _guard_protects(tree, lineno):
        return
    raise ParforGuardError(_HIDDEN_MESSAGE.format(name=name, file=os.path.basename(abspath), lineno=lineno))


def _refuse_if_worker_reimport(body) -> None:
    """The backstop: this process is a worker re-running the script.

    Only reachable when the client-side check stayed quiet, which is the
    fail-open direction it is built to prefer. It cannot save the client --
    that is what the check above is for -- but it replaces a bare
    ``AttributeError`` on the worker's stderr with something readable.
    """
    if getattr(multiprocessing.current_process(), '_inheriting', False):
        raise ParforGuardError(
            _GUARD_MESSAGE.format(
                story=_REIMPORT_STORY.get(_START_METHOD, _REIMPORT_STORY['spawn']),
                body_name=getattr(body, '__name__', 'body'),
            )
            + '\n(This message comes from a worker process that was re-running the script.)'
        )


def _callee_parameters(lam, node: ast.expr) -> list[str] | None:
    """Parameter names of whatever a lambda's body calls, if resolvable.

    The lambda carries its own globals, which for an example that a runner
    execs is the namespace the file was exec'd into -- so a name imported
    at the top of the example resolves here.
    """
    try:
        target = eval(compile(ast.Expression(node), '<callee>', 'eval'), lam.__globals__, {})  # noqa: S307
        return [
            name
            for name, parameter in inspect.signature(target).parameters.items()
            if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        ]
    except Exception:
        return None


def _lambda_source(lam):
    """The Lambda AST node for a lambda object, or None if unavailable.

    The whole defining file is parsed rather than the block that
    ``inspect.getsource`` returns. That block is found by a heuristic that
    starts at the lambda's own line, so a lambda written inside a call
    argument comes back as an unbalanced fragment that does not parse --
    which is exactly the shape every offender in the examples has. A whole
    file always parses, and the node is then found by line number.
    """
    filename = getattr(lam.__code__, 'co_filename', '')
    try:
        with open(filename) as handle:
            tree = ast.parse(handle.read(), filename)
    except (OSError, SyntaxError, ValueError):
        return None

    # The lambdas that start on the line of this one, with its parameters
    wanted = list(lam.__code__.co_varnames[: lam.__code__.co_argcount])
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Lambda)
        and node.lineno == lam.__code__.co_firstlineno
        and [a.arg for a in node.args.args] == wanted
    ]
    # Two identical lambdas on one line cannot be told apart, so say nothing
    return matches[0] if len(matches) == 1 else None


def _literal(text: str):
    """The value of a source fragment, or the fragment itself if not a literal."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _bound_defaults(node) -> tuple[list[str], dict[str, str]]:
    """Split a lambda's parameters into free ones and captured constants.

    ``lambda w, s=sf, n_outputs=1: ...`` is the default-argument trick that
    defeats late binding inside a loop. The defaulted parameters are not
    parameters at all in intent -- they are captured values -- so they are
    substituted back into the body and only ``w`` counts as free.
    """
    names = [a.arg for a in node.args.args]
    defaults = [ast.unparse(d) for d in node.args.defaults]
    split = len(names) - len(defaults)
    return names[:split], dict(zip(names[split:], defaults))


def _partial_advice(lam, node) -> str | None:
    """Compose the functools.partial that replaces a lambda in a broadcast.

    Three outcomes, and which one applies is worth telling the caller:

    - the free parameters are a trailing run of the call's arguments, so
      binding the leading ones is exact;
    - one free parameter somewhere in the call, so everything before it
      binds positionally and everything after it binds by keyword;
    - neither, as when three angles arrive and the callee takes one,
      which needs a small module-level adapter.
    """
    # Only a lambda whose body is one call, with free parameters and arguments, is rewritten
    if node is None or not isinstance(node.body, ast.Call):
        return None
    call = node.body
    params, captured = _bound_defaults(node)
    callee = ast.unparse(call.func)
    if not params or not call.args:
        return None

    # A defaulted parameter is a captured value, so put it back where it came
    # from; `lambda w, s=sf: f(w, s)` is `f(w, sf)` with one free parameter
    def resolve(text: str) -> str:
        return captured.get(text, text)

    args = [resolve(ast.unparse(a)) for a in call.args]
    keywords = {k.arg: resolve(ast.unparse(k.value)) for k in call.keywords if k.arg is not None}
    # A free parameter passed by keyword is too rare to guess at
    if any(value in params for value in keywords.values()):
        return None

    names = _callee_parameters(lam, call.func)

    # A keyword that merely restates the callee's own default carries nothing
    if keywords and names is not None:
        try:
            signature = inspect.signature(
                eval(compile(ast.Expression(call.func), '<callee>', 'eval'), lam.__globals__, {})  # noqa: S307
            )
            keywords = {
                key: value
                for key, value in keywords.items()
                if key not in signature.parameters or _literal(value) != signature.parameters[key].default
            }
        except Exception:
            return None
    elif keywords:
        return None

    tail = ', ' + ', '.join(f'{k}={v}' for k, v in keywords.items()) if keywords else ''

    # The free parameters arrive last: bind everything before them
    if len(params) <= len(args) and args[len(args) - len(params) :] == params:
        fixed = args[: len(args) - len(params)]
        if fixed or keywords:
            return f'partial({callee}{", " + ", ".join(fixed) if fixed else ""}{tail})'
        return None

    # One free parameter, anywhere: positional before it, keyword after it
    if len(params) == 1 and params[0] in args and args.count(params[0]) == 1:
        cut = args.index(params[0])
        if names is None or len(names) < len(args):
            return None
        binds = [f'{names[n]}={args[n]}' for n in range(cut + 1, len(args))]
        pieces = args[:cut] + binds + [f'{k}={v}' for k, v in keywords.items()]
        if pieces:
            return f'partial({callee}, {", ".join(pieces)})'
        return None

    # Neither shape fits, so an adapter has to reorder the arguments
    if names is None or len(names) < len(args) or keywords:
        return None
    slots = [names[n] if args[n] not in params else args[n] for n in range(len(args))]
    fixed_names = [names[n] for n in range(len(args)) if args[n] not in params]
    fixed_args = [args[n] for n in range(len(args)) if args[n] not in params]
    # A fixed slot whose callee name is also a lambda parameter would collide in the
    # adapter's signature; a parameter passed straight through (`bet` -> `bet`) is no clash
    if set(fixed_names) & set(params) or len(set(fixed_names + params)) != len(fixed_names + params):
        return None
    return (
        f"# in an importable module (NOT in the example -- it is exec'd, so its\n"
        f'# globals are not a module and pickle cannot find the name again):\n'
        f'def {callee}_adapter({", ".join(fixed_names + params)}):\n'
        f'    return {callee}({", ".join(slots)})\n'
        f'\n'
        f'# at the call site:\n'
        f'partial({callee}_adapter, {", ".join(fixed_args)})'
    )


def _closure_advice(func) -> str:
    """What a nested def needs before it can be broadcast."""
    captured = list(func.__code__.co_freevars)
    where = (
        'It captures ' + ', '.join(repr(name) for name in captured)
        if captured
        else 'It is defined inside another function'
    )
    return (
        f'{where}, so it cannot be pickled by name.\n'
        f'Move {func.__name__}() to an importable module, give it those values as\n'
        f'leading parameters, and bind them at the call site with functools.partial.'
    )


def _teach(path: str, obj) -> str:
    """One offender, named, with the rewrite that fixes it where derivable."""
    name = getattr(obj, '__qualname__', None) or f'{type(obj).__module__}.{type(obj).__name__}'
    head = f'{path} -> {name}'
    if not callable(obj) or not hasattr(obj, '__code__'):
        return head

    if obj.__name__ == '<lambda>':
        node = _lambda_source(obj)
        advice = _partial_advice(obj, node)
        if advice is None:
            body = (
                'A lambda cannot be pickled. Rewrite it as functools.partial over a\n'
                'module-level function, or as a small class with __call__.'
            )
        else:
            body = 'Rewrite it with functools.partial, which does pickle:\n\n' + textwrap.indent(advice, '    ')
        if node is not None:
            body = f'It is written as:\n\n    {ast.unparse(node)}\n\n{body}'
        return f'{head}\n\n{textwrap.indent(body, "  ")}'

    if '<locals>' in getattr(obj, '__qualname__', ''):
        advice = _closure_advice(obj)
        return f'{head}\n\n{textwrap.indent(advice, "  ")}' if advice else head
    return head


def _unpicklable_paths(obj, path: str = 'broadcast', depth: int = 0, seen=None, out=None) -> list[str]:
    """Name the smallest parts of a structure that refuse to pickle.

    Reporting that a broadcast tuple failed is useless on its own: the
    tuple is typically a spin_system and half a dozen arrays. This walks
    down to the offending leaves so the error names, for instance,
    ``broadcast[4]['rlx']['r1_rates'][1] -> lambda ...``.
    """
    # Stop below twelve levels, and at an object already visited
    out = [] if out is None else out
    seen = set() if seen is None else seen
    if depth > 12 or id(obj) in seen:
        return out
    seen.add(id(obj))

    # A part that pickles cleanly contains nothing that does not
    try:
        pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        return out
    except Exception:
        pass

    # This part fails, so look inside it for something smaller that does
    children: list[tuple[str, object]] = []
    if isinstance(obj, dict):
        children = [(f'{path}[{key!r}]', value) for key, value in obj.items()]
    elif isinstance(obj, (list, tuple, set)):
        children = [(f'{path}[{n}]', value) for n, value in enumerate(obj)]
    elif hasattr(obj, '__dict__') and vars(obj):
        children = [(f'{path}.{key}', value) for key, value in vars(obj).items()]

    before = len(out)
    for child_path, child in children:
        _unpicklable_paths(child, child_path, depth + 1, seen, out)

    # Nothing smaller failed, so this object is itself the offender
    if len(out) == before:
        out.append(_teach(path, obj))
    return out


def _refuse_unpicklable(body, broadcast: tuple) -> bytes:
    """Serialise a call's payload, or refuse it with the offender named.

    Serialising is not a check bolted onto the transport, it *is* the
    transport: the bytes returned here are the ones the workers receive.
    A broadcast that cannot be pickled cannot be parallelised at all.

    The offender paths are reported against the broadcast tuple rather
    than against the ``(body, broadcast)`` pair actually pickled, so that
    what the message names is what the caller wrote.
    """
    try:
        return pickle.dumps((body, broadcast), protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as error:
        offenders = _unpicklable_paths(broadcast) or [_teach('body', body)]
        raise ParforLambdaError(
            'parfor: the broadcast tuple must be picklable, and this one is not.\n\n' + '\n\n'.join(offenders)
        ) from error


# The reduction that stands in for a device array in a picklability check:
# an empty tuple, rebuilt by calling tuple()
_DEVICE_ARRAY_STAND_IN = (tuple, ())


class _DeviceArraysStayPickler(pickle.Pickler):
    """Pickles everything but the device arrays, each of which is stood in
    for by an empty tuple and counted: a device array pickles by copying
    itself to host memory, which neither a picklability check nor a search
    for device arrays needs."""

    # How many device arrays this pickler has stood in for
    stood_in = 0

    def reducer_override(self, obj):
        # Stand in for a device array and count it, and pickle anything else as usual
        if isinstance(obj, get_backend().xp.ndarray):
            self.stood_in += 1
            return _DEVICE_ARRAY_STAND_IN
        return NotImplemented


def _refuse_unpicklable_on_device(body, broadcast: tuple) -> None:
    """Refuse a payload that cannot be pickled, as _refuse_unpicklable does,
    without copying its device arrays to host memory. Only a refusal pickles
    them, to name the offenders exactly as the transport would."""
    # Pickle everything but the device arrays, and keep none of the bytes
    try:
        _DeviceArraysStayPickler(io.BytesIO(), protocol=pickle.HIGHEST_PROTOCOL).dump((body, broadcast))
    except Exception:
        # Name the offenders as the transport would, or re-raise if it pickles after all
        _refuse_unpicklable(body, broadcast)
        raise


def _call_uses_gpu(broadcast: tuple, items: list) -> bool:
    """Whether a call computes on the GPU, decided from where its data lives:
    a spin system among the broadcast's elements whose sys['enable'] holds
    'gpu', or a device array anywhere in the broadcast or among the items.
    Always False under the CPU backend, which has no device. The device
    arrays are found without copying any of them to host memory."""

    # Only the GPU backend has a device to compute on
    if get_backend().name != 'gpu':
        return False

    # A spin system that asks for the GPU
    for element in broadcast:
        sys_block = element.get('sys') if isinstance(element, dict) else None
        if isinstance(sys_block, dict) and ('gpu' in sys_block.get('enable', ())):
            return True

    # A device array anywhere in the broadcast or among the items
    finder = _DeviceArraysStayPickler(io.BytesIO(), protocol=pickle.HIGHEST_PROTOCOL)
    finder.dump((broadcast, items))
    return finder.stood_in > 0


def _clear_pool_after_fork() -> None:
    """Drop the inherited pool handle in a forked child.

    A child that inherits a live pool inherits its queues and its worker
    pids without owning either, and using it deadlocks. Nothing in
    Spintropy forks the client, but an example or a host application may.

    The mutex is replaced rather than released: only the forking thread
    survives into the child, so a lock another thread held at fork time
    would stay held for the life of the child.
    """
    global _POOL, _POOL_WIDTH, _POOL_BARRIER, _POOL_MUTEX, _POOL_WORKERS, _INSTALLED
    _POOL, _POOL_WIDTH, _POOL_BARRIER, _INSTALLED = None, 0, None, None
    _POOL_WORKERS = []
    _POOL_MUTEX = threading.RLock()


def _pool_is_intact() -> bool:
    """Whether every worker the session pool was built with is still alive."""

    # A worker that has an exit code died, and the pool has replaced it or will
    return all(worker.exitcode is None for worker in _POOL_WORKERS)


def _shutdown_pool(orderly: bool = True) -> None:
    """Terminate the session pool, if there is one.

    Unconditional: the session state is cleared first, before anything is
    read or called, so a pool too sick to terminate cleanly can never be
    handed out again. Its workers are then killed directly, because a pool
    whose result-handler thread has died refuses to terminate at all. In
    a process that ignores SIGPIPE, an abandoned pool then drops its record
    of the call it was serving and fails the write its task-handler thread
    may be blocked in, so that the thread lets go of that call's items. The
    results that had arrived can stay held, where a killed worker left that
    thread waiting on the result queue's lock.

    Parameters
    ----------
    orderly : bool
        Whether to ask the pool to terminate before killing its workers.
        False abandons it at once, and never waits on it. A pool that has
        lost a worker is abandoned whatever this says.
    """
    global _POOL, _POOL_WIDTH, _POOL_BARRIER, _POOL_WORKERS, _INSTALLED
    pool, built_with = _POOL, _POOL_WORKERS
    _POOL, _POOL_WIDTH, _POOL_BARRIER, _POOL_WORKERS, _INSTALLED = None, 0, None, [], None
    if pool is None:
        return

    # Ask the pool to terminate only where that cannot wait on a lock a dead worker held
    if orderly and all(worker.exitcode is None for worker in built_with):
        try:
            pool.terminate()
            pool.join()
            return
        except Exception:
            # Explicitly silenced: the pool is discarded either way, and its workers must still die
            pass

    # First its finalizer, which would retry the terminate, and its maintenance thread, which
    # replaces any worker that exits while the pool reads as running, are disarmed
    # KEEP: 5644f9b8a4032a3373bc6e
    from multiprocessing.pool import TERMINATE

    pool._terminate.cancel()
    pool._state = TERMINATE
    pool._worker_handler._state = TERMINATE

    # The other two handler threads are told to stop as well, so that they end where they can
    # KEEP: be713c39951019373ea6ee
    pool._task_handler._state = TERMINATE
    pool._result_handler._state = TERMINATE

    # Every worker is killed before any is waited for
    workers = [worker for worker in list(pool._pool) if worker.exitcode is None]
    for worker in workers:
        worker.kill()
    for worker in workers:
        worker.join(timeout=1.0)

    # The maintenance thread may have been replacing a worker as it was disarmed, so the pool
    # is swept again once that thread has ended. KEEP: 5f1b141af86d9ccd9b408b
    pool._worker_handler.join(timeout=1.0)
    late = [worker for worker in list(pool._pool) if worker.exitcode is None]
    for worker in late:
        worker.kill()
    for worker in late:
        worker.join(timeout=1.0)

    # A write to a pipe that nobody reads raises SIGPIPE, which is harmless only where this
    # process is recorded as ignoring it, or where the platform has no such signal
    sigpipe_is_ignored = not hasattr(signal, 'SIGPIPE') or signal.getsignal(signal.SIGPIPE) == signal.SIG_IGN

    # The pool lets go of the call it was serving. Its task-handler thread can be blocked writing
    # an item to workers that are gone, holding every item of the call, so this process's read
    # end of that pipe is closed and the write fails: after the pool's record of the call is
    # dropped, so that the thread finds no call to record the failure against, and only once the
    # maintenance thread, the last user of that end here, has ended. KEEP: 25e0c0c29d0bf93f88bbe7
    if sigpipe_is_ignored and not pool._worker_handler.is_alive():
        pool._cache.clear()
        pool._inqueue._reader.close()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_clear_pool_after_fork)

# Exit hooks run last registered first, and multiprocessing registers its own when its util
# module is imported, which this file does above. So this hook runs before that one, which
# would ask the pool to terminate. At exit the pool is abandoned, never asked.
# KEEP: 9926b79950e182005315b5
atexit.register(_shutdown_pool, orderly=False)


def _worker_init(barrier, warn_state) -> None:
    """Runs once in each worker, at pool construction."""

    # Refuse nested pools
    mark_as_worker()

    # Leave an interrupt to the client, which then abandons the pool
    # KEEP: 0a2fe154a9b1164231a327
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    # Propagate manual warning switches to the workers
    _replay_warning_filters(warn_state)
    _parfor_state['warn_state'] = warn_state

    # Keep the barrier the per-call broadcast install synchronises on
    _parfor_state['barrier'] = barrier


def _replay_warning_filters(warn_state) -> None:
    """Install the client's warning filters in this process.

    Filters are re-added through the public entry point rather than by
    assigning to the list, so that the version counter warn() checks
    against each module's registry is bumped for us. filterwarnings
    compiles its two patterns, so they are handed back as source text;
    the interpreter's own default filters carry plain strings there
    rather than compiled patterns, and both spellings arrive here.
    """

    warnings.resetwarnings()
    for action, message, category, module, lineno in warn_state:
        warnings.filterwarnings(
            action,
            message='' if message is None else getattr(message, 'pattern', message),
            category=category,
            module='' if module is None else getattr(module, 'pattern', module),
            lineno=lineno,
            append=True,
        )


def _gpu_device_count() -> int:
    """The number of GPUs this process can see."""
    import cupy

    return cupy.cuda.runtime.getDeviceCount()


def _pool_width() -> int:
    """The width of the session pool: poolsize() under either backend, the
    cores whatever the number of GPUs, so that under the GPU backend the
    workers share the visible devices. poolsize() is the worker count
    create() was asked for, capped by the CPUs, or the CPUs with no
    worker count. It is read when the pool is built, at
    the first parallel parfor(). A width of one makes parfor() run
    serially in the client."""

    # The width poolsize() reports, read when the pool is built
    # DIV: 915def9dbbf7f55a72fe68
    return poolsize()


def _running_pool_width() -> int | None:
    """The width of the running session pool, or None when no parallel
    parfor() has built one yet, or the last one was discarded."""

    # A discarded pool leaves no handle behind
    if _POOL is None:
        return None
    return _POOL_WIDTH


def _take_device(slot: int) -> None:
    """Make this worker's GPU current, in a call that uses the GPU. The
    device is chosen once, the first time the worker is sent such a call,
    as its install slot modulo the visible devices, so that the workers
    share the devices round robin, and is made current again before every
    such call's payload is unpickled. Making a device current creates its
    CUDA context, which is why a call that does not use the GPU never
    comes here."""
    import cupy

    # Choose once, so that a worker keeps its device for the life of the pool
    if 'device' not in _parfor_state:
        _parfor_state['device'] = slot % _gpu_device_count()

    # Make it current again, in case a body moved this process to another one
    cupy.cuda.Device(_parfor_state['device']).use()


def _get_pool():
    """Return the session pool, creating or resizing it if need be.

    One pool is built per session and kept. It is rebuilt if its width
    changed under us: the width
    is ``poolsize()``, which tracks the cores we are allowed, within the
    worker count ``create()`` was asked for.
    """
    global _POOL, _POOL_WIDTH, _POOL_BARRIER, _POOL_WORKERS, _INSTALLED

    # A pool that has lost a worker is discarded, since the dead worker may hold a queue lock for good
    # KEEP: 6df82c4d682b4d0594fd1d
    if _POOL is not None and not _pool_is_intact():
        _shutdown_pool()

    # Reuse the session pool while its width stands
    width = _pool_width()
    if _POOL is not None and _POOL_WIDTH == width:
        return _POOL, _POOL_WIDTH

    # Width changed, so the old pool and its barrier are the wrong size
    if _POOL is not None:
        _shutdown_pool()

    # A pool that has just been built is holding nothing yet
    _INSTALLED = None
    _POOL_BARRIER = _MP_CONTEXT.Barrier(width)
    # Starting a worker reads __main__.__spec__, which pdb on CPython 3.11 leaves out
    # DIV: 9578d0bf9d9c526b2f5cf5
    main_module = sys.modules['__main__']
    if not hasattr(main_module, '__spec__'):
        main_module.__spec__ = None

    # The client's warning state travels with the pool, to be replayed onto each worker
    _POOL = _MP_CONTEXT.Pool(width, initializer=_worker_init, initargs=(_POOL_BARRIER, warnings.filters[:]))
    _POOL_WIDTH = width
    _POOL_WORKERS = list(_POOL._pool)
    return _POOL, _POOL_WIDTH


def _parfor_install(payload: tuple[bytes, list, str, int, bool]) -> int:
    """Install one call's body, broadcast, warning filters and backend into this worker.

    Called with exactly as many tasks as there are workers, and blocks on
    the barrier once installed, so a worker that has finished cannot pick
    up a second task and leave a peer holding a stale payload. The barrier
    must wrap the task that *carries* the payload; staging it in one map
    and installing in another lets a fast worker take two staging tasks
    and gives a peer none. The same barrier gives each worker a slot of
    its own, which is how a worker chooses its device in a call that uses
    the GPU. The payload of the call before is dropped before this one is
    unpickled.
    """
    blob, warn_state, backend_name, slot, uses_gpu = payload

    # Propagate the client's warning switches to a reused worker. Only a change
    # is replayed, because a replay also forgets which warnings were already shown.
    if warn_state != _parfor_state['warn_state']:
        _replay_warning_filters(warn_state)
        _parfor_state['warn_state'] = warn_state

    # Compute with the client's backend and, in a call that uses the GPU, on a device of
    # this worker's own, made current before the payload's device arrays are unpickled onto
    # it; any other call takes no device, so its install opens no CUDA context here
    # KEEP: f147bf7ab6e178ba131ee8
    if backend_name != get_backend().name:
        set_backend(backend_name)
    # DIV: 2144f6130ca5b05a9f3c27
    if uses_gpu:
        _take_device(slot)

    # The payload of the call before is dropped, the body first, before this one is unpickled,
    # which would otherwise be built beside it. KEEP: d26d49eadb811049489387
    _parfor_state.pop('body', None)
    _parfor_state.pop('broadcast', None)

    # Unpickling the payload imports the module the body lives in, so every
    # numerical library this call can reach is loaded by the line below
    body, broadcast = pickle.loads(blob)

    # Pin the BLAS to one thread, since an unpinned worker opens its own thread pool across
    # the whole affinity mask; a library is set only when it does not already read one
    # thread, and FlexiBLAS last, after the libraries it dispatches to
    # KEEP: 8f70bd6a3a1a2c05d64d3f
    libraries = threadpoolctl.ThreadpoolController().lib_controllers
    for library in sorted(libraries, key=lambda controller: controller.internal_api == 'flexiblas'):
        if library.num_threads != 1:
            library.set_num_threads(1)

    # The body is stored last, after the pin, so that holding a body means having finished
    # this function; as the install is skipped while the workers hold this payload, that is
    # what keeps a worker running a body pinned many calls later. KEEP: 3a4b4e6da3e08c8b720ef1
    _parfor_state['broadcast'] = broadcast
    _parfor_state['body'] = body

    _parfor_state['barrier'].wait(timeout=_BARRIER_TIMEOUT)
    return os.getpid()


def _parfor_call(item):
    """Run one iteration of the loop inside a worker process.

    This is the only callable that crosses the task queue; being a
    module-level function, it is pickled by qualified name and is
    therefore safe under every start method.
    """
    # A worker with no payload is one the pool started to replace a peer that died after
    # this call's roster was read, which a bare KeyError would not say; both halves are
    # looked up together, so that one message covers the whole shape. KEEP: c9810c43757728c019df0a
    try:
        body, broadcast = _parfor_state['body'], _parfor_state['broadcast']
    except KeyError:
        raise RuntimeError(
            'parfor: this worker holds no loop body, so the pool started it to replace one that '
            'died after the payload for this call had been installed. The results of this call '
            'are lost and the session pool will be rebuilt on the next call.'
        ) from None

    # A worker is killed without notice when its pool is discarded, so what the body
    # printed is written out as each iteration ends. KEEP: 7bf8aaa039a894a65d3e1f
    try:
        return body(item, *broadcast)
    finally:
        _flush_worker_streams()


def _flush_worker_streams() -> None:
    """Write out whatever this process has printed and not yet written."""
    for stream in (sys.stdout, sys.stderr):
        # Explicitly silenced: a stream that is gone or will not flush must not fail an iteration that ran
        try:
            stream.flush()
        except Exception:
            pass


def _parfor_chunk(batch):
    """Run a batch of iterations inside one task, so one dispatch serves many.

    Batched here rather than by ``Pool.imap``'s own ``chunksize``, for the
    reason recorded against this tag. KEEP: f55e3fe4432d64d3f20479
    """
    return [_parfor_call(item) for item in batch]


def _pool_fault(pool, procs) -> str | None:
    """Why nothing is arriving from the pool, if the reason is fatal.

    ``procs`` is the roster taken when the call began. A worker that dies
    is silently replaced, so the live pool no longer mentions it -- the
    snapshot is what still carries the exit code.
    """
    dead = [(worker.pid, worker.exitcode) for worker in procs if worker.exitcode is not None]
    if dead:
        # Under forkserver an exit code comes from a consuming read of a pipe the pool's
        # reaper thread also reads, and the loser of that race stores 255, which the
        # message must not pass off as the OOM signature -9. KEEP: 9774680b9eb5c2ad3ef2b8
        raced = ', and an exit code of 255 may be a raced read of the status pipe rather than a real status'
        return (
            f'worker process(es) {dead} died mid-call (kill -9 and the OOM killer both leave exit code -9'
            f'{raced if any(code == 255 for _, code in dead) else ""})'
        )
    # KEEP: 1ba314c6c0075f6fa2497b
    if not pool._result_handler.is_alive():
        return (
            'the result-handler thread died; the usual cause is an exception '
            'type whose constructor cannot be re-run from its pickled arguments'
        )
    return None


def _install_guarded(pool, procs, blob: bytes, width: int, uses_gpu: bool) -> tuple[int, ...]:
    """Install the payload in every worker, or say why it could not be.

    The barrier inside ``_parfor_install`` means a dead worker leaves its
    peers waiting, and a synchronous ``map`` would wait for them forever.
    Polling an async result costs nothing while results are arriving.

    Returns the pids the install really ran in, sorted. That is the barrier's
    own guarantee -- a worker blocked in ``wait()`` cannot take a second task,
    so these are ``width`` distinct processes -- and it is a different thing
    from the ``procs`` snapshot, which is read *before* the map and can name a
    worker the pool replaced in between.
    """
    global _WARN_STATE_SENT, _BACKEND_SENT, _USES_GPU_SENT

    # The client's warning state and backend, and whether the call uses the GPU,
    # travel with every install, and each worker's task carries a slot of its own
    _WARN_STATE_SENT = warnings.filters[:]
    _BACKEND_SENT = get_backend().name
    _USES_GPU_SENT = uses_gpu
    payloads = [(blob, _WARN_STATE_SENT, _BACKEND_SENT, slot, uses_gpu) for slot in range(width)]
    result = pool.map_async(_parfor_install, payloads, chunksize=1)
    while not result.ready():
        result.wait(_POLL_SECONDS)
        fault = None if result.ready() else _pool_fault(pool, procs)
        if fault is not None:
            raise RuntimeError(
                f'parfor: {fault} during the broadcast install; the session pool will be rebuilt on the next call.'
            )
    return tuple(sorted(result.get()))


def _workers_already_hold(procs, blob: bytes) -> bool:
    """Do exactly these worker processes already hold exactly these bytes?

    Both halves are load-bearing. The bytes, because equal bytes unpickle to
    an equal payload while identity survives an in-place change the workers
    never saw. The roster, because ``Pool`` replaces a worker that dies by
    running the pool initializer and nothing else, so a replacement holds the
    barrier and neither the payload nor the BLAS pin.

    The aliveness test narrows the window in which a dead worker is still
    listed; it does not close it, because under ``forkserver`` this process is
    not the workers' parent and an exit code cannot arrive before a third
    process has reported it. What survives is the window ``_parfor_call``
    raises in. KEEP: 8bb1c086b2d901294ad55e
    """
    if _INSTALLED is None or _INSTALLED[0] != blob:
        return False
    if any(worker.exitcode is not None for worker in procs):
        return False
    return _INSTALLED[1] == tuple(sorted(worker.pid for worker in procs))


def _install_unless_held(pool, procs, blob: bytes, width: int, uses_gpu: bool) -> None:
    """Install the payload, unless these workers are already holding it.

    Pure optimisation: on a miss this is ``_install_guarded`` and nothing
    else, so a call that reinstalls behaves exactly as an uncached call
    would. A client warning filter or backend that has changed
    since the last install is a miss too, because the install is what carries
    them, and so is a change in whether the call uses the GPU, which the
    items can change while the bytes stay the same.
    """
    global _INSTALLED

    unchanged = (
        warnings.filters == _WARN_STATE_SENT and get_backend().name == _BACKEND_SENT and uses_gpu == _USES_GPU_SENT
    )
    if unchanged and _workers_already_hold(procs, blob):
        return

    # An install that raises part-way must never afterwards read as done
    _INSTALLED = None
    installed_in = _install_guarded(pool, procs, blob, width, uses_gpu)
    _INSTALLED = (blob, installed_in)


def _drain_guarded(pool, procs, stream):
    """Yield results, raising rather than waiting forever on a dead pool.

    A worker killed mid-item takes its item's result with it: the pool
    replaces the process but nothing replaces the task, so an unguarded
    ``imap`` blocks for the rest of the session.
    """
    while True:
        try:
            yield stream.next(timeout=_POLL_SECONDS)
        except StopIteration:
            return
        except multiprocessing.TimeoutError:
            fault = _pool_fault(pool, procs)
            if fault is not None:
                raise RuntimeError(
                    f'parfor: {fault}; the results of this call are lost and '
                    f'the session pool will be rebuilt on the next call.'
                ) from None


def parfor(
    body: Callable[..., Any],
    items,
    broadcast: tuple = (),
    *,
    serial: bool = False,
    reduction: Callable[..., Any] | None = None,
    initial=_NO_INITIAL,
    progress: Callable[..., Any] | None = None,
    chunksize: int = 1,
):
    """Run a loop body over every item, in parallel when that pays.

    The Python form of the MATLAB construct::

        parfor (n=1:N, nworkers)
            body
        end

    Parameters
    ----------
    body : callable
        Module-level function called as ``body(item, *broadcast)``: the
        loop body, with the broadcast variables as explicit parameters.
        The same function object runs on both paths, so the two paths
        execute identical code. Lambdas and closures are refused: they
        cannot be pickled to a worker, and they read enclosing locals,
        which would let the two paths drift apart. The body must not mutate
        ``broadcast`` or the item -- the parallel path sees a copy while
        the serial path sees the live objects, and that copy is kept and
        reused by any later call carrying the same broadcast.
    items : iterable
        Loop items, typically ``range(N)``; materialised with ``list()``.
        Each item is pickled to a worker, so keep them light. Where an
        input is sliced by the loop index, pass the slices as the
        items: each worker then receives only its own, where a broadcast
        would send every worker all of them.
    broadcast : tuple
        Read-only variables the body needs at every item, passed
        positionally after the item. Every element must be picklable, on
        both paths, so that a loop cannot work serially and fail in
        parallel. A lambda in a parameter dictionary is the usual
        offender; replace it with a module-level function, a
        ``functools.partial`` of one, or a small class with ``__call__``.
    serial : bool
        The site-specific run-this-serially condition. True forces the
        serial path, so a call site reads
        ``serial=parameters['serial']`` rather than negating on the way
        in. The machine conditions -- ``SPINTROPY_SERIAL``, being inside
        a worker, a single core, fewer than two items -- are owned by
        this function and are never restated at a call site.
    reduction : callable or None
        Binary operator folded over the results in item order, in the
        client process, as a parfor reduction variable is.
        Without it the full list of results is returned. It is applied in
        the client, so it alone may be a lambda.
    initial : object
        Value the fold starts from: the accumulator a loop preallocates
        (``spectrum=zeros(...)``). Supply it whenever there is one: the
        fold then does exactly the arithmetic of the preallocated loop,
        and it defines the empty-range result.
        Without it the fold starts from the first result, and an empty
        item list is an error.
    progress : callable or None
        Zero-argument callable fired in the client process once per
        collected result, on both paths.
    chunksize : int
        Items per pickled batch on the parallel path. One item per batch
        by default: batches already in the queue cannot be cancelled, so
        a larger batch delays the traceback after a worker raises,
        inflates the work discarded, and serialises a heavy item behind
        light ones. Raise it at sites whose per-item work is too small to
        cover a task dispatch.

    Returns
    -------
    list or object
        Body outputs in item order, or the folded value when
        ``reduction`` is supplied.

    Notes
    -----
    Results return to the client by pickling, so body output must be
    picklable as well as body input.

    JAX and TensorFlow are not supported, and no support is intended. A
    script that computes with either above its ``__main__`` guard can hang
    this function forever with no error, because the forkserver re-imports
    the script, so that computation runs in the forkserver before any worker
    is forked. Multi-threaded torch hangs the same way. This function has no watchdog
    for it, so keep such computation inside the guard. Keep GPU computation there
    too: above the guard it runs again in the forkserver, which then holds a CUDA
    context of its own for the rest of the session.

    The worker pool is created on first use and reused for the rest of
    the session. Its width is
    ``poolsize()``, under either backend: the worker count
    ``sys['parallel']`` gave the last ``create()`` before the pool was
    built, capped by the CPUs this process may run on, or those CPUs with
    no worker count. It is rebuilt if the affinity mask changes that width.
    ``create()`` sets the worker count only while no pool is running: once
    a parallel loop has built the pool, every later ``create()`` re-uses
    it, whatever it asks for. A width of one runs every loop serially in
    this process. The worker count sizes the pool only: the threads this
    process runs for itself are sized by its CPUs.

    The workers compute with the client's backend, which every install
    carries. Under the GPU backend they share the visible devices: each
    worker takes the device its install slot names, modulo the device
    count, once, and makes it current -- which creates its CUDA context --
    only in a call that uses the GPU: one whose broadcast holds a spin
    system with ``'gpu'`` in ``sys['enable']``, or that carries a device
    array in the broadcast or among the items. For a call with neither,
    no worker makes a device current, which is the step that opens a
    context. A body that computes on the GPU in such a call all the same,
    because it builds a spin system of its own or reads one nested inside
    another broadcast element, opens a context on the
    worker's current device and runs there: the first device, unless an
    earlier call made the worker's own device current. A device array in
    the broadcast or among the items reaches a worker as a copy on that
    worker's device, made through host memory, and a device array a body
    returns arrives here as a device array on this process's current
    device.

    A parallel loop under the GPU backend runs as asked, and it can be
    slower than a serial one. In a call that uses the GPU every worker of
    the pool takes its device, a worker that gets no item included, and
    holds a CUDA context and a CuPy memory pool of its own on the shared
    device:
    267 MiB for the context alone and 317 MiB once cuBLAS, cuSPARSE and
    cuSOLVER are loaded, measured on an NVIDIA A40 with CuPy 13.6, and the
    memory pool keeps the blocks its worker frees for that worker's reuse.
    Without the CUDA Multi-Process Service the device time-slices between
    the processes' contexts, and their kernels do not run concurrently.
    Only products of two sparse matrices have a fallback to the CPU for
    want of device memory; any other allocation that does not fit raises
    an out-of-memory error. One example, measured:
    ``esr_sol_pulsed/hard_3_pulse_deer_cu``, a powder average over 1600
    orientations, run on one NVIDIA A40 with CuPy 13.6, took 113.0 s of
    wall time at a width of one, the loop in this process, 77.7 s with two
    workers and 66.1 s with four sharing the device, and 5.6 s on four CPU
    cores under the CPU backend. The pool is narrowed by a worker count in
    ``sys['parallel']``, given to ``create()`` before the first parallel
    loop, or by narrowing this process's CPU set (``taskset``, or the CPU
    count of a batch job), both of which ``poolsize()`` reads.

    The per-call install into those workers is skipped when they already
    hold exactly these bytes. The payload is compared byte for byte and the
    worker roster must be the one the install really ran in and still
    intact, so a broadcast the caller has changed -- in place or not -- and
    a worker the pool has silently replaced both force a fresh install. One
    serialized payload is therefore retained in this process until the pool
    is discarded.

    A ``parfor`` met inside a worker runs serially; nested pools are
    never created. A ``parfor`` reached
    from a ``progress`` or ``reduction`` callback runs serially for the
    same reason: the workers are already holding the outer call's
    broadcast.

    Concurrent calls from two client threads are serialised, as one pool
    per session implies. They would otherwise contend for
    the same cores anyway, and the workers hold one broadcast between
    them, so an overlapping install returns wrong numbers rather than an
    error.

    Any failure of the parallel path -- a body exception, a dead worker,
    an interrupt -- discards the session pool, and the next call builds a
    fresh one. The abandoned call's items are still running otherwise,
    and the next call's broadcast install would queue behind them.

    Each worker's BLAS is pinned to one thread for the duration of the
    call, because worker processes and BLAS threads are alternatives
    rather than companions: ``n_workers`` unpinned workers would each
    open a thread pool across the whole affinity mask. Measured at 16
    cores, that costs 2.0x at four items and 7.0x at thirty-two. The
    serial path and this process are left alone, where a wide BLAS is
    the faster arrangement and the caller's business.

    ``progress`` fires as results are *collected*, in item order, not as
    they complete: one slow early item delays every tick behind it.

    Client memory is ``O(N x result)`` in the worst case even with a
    ``reduction``: results are collected in order, so those that complete
    out of order are retained until the fold reaches them.
    """

    # Check consistency
    _grumble(body, serial, reduction, initial, progress, chunksize, broadcast)

    # Materialise the items and freeze the broadcast tuple
    items = list(items)
    broadcast = tuple(broadcast)

    # Never more workers than the pool has, and never more than there are items
    n_workers = min(_pool_width(), len(items))

    # The site condition, then the machine conditions, then this thread's own:
    # a parfor reached from a progress or reduction callback is already holding
    # the workers' broadcast and must not install a second one over it
    parallel = (not serial) and (n_workers > 1) and (not is_serial()) and (not getattr(_CLIENT_BUSY, 'held', False))

    # Fold or collect the stream in item order, in this process
    def _collect(stream):
        # Plain collection when there is no reduction variable
        if reduction is None:
            results = []
            for value in stream:
                results.append(value)
                if progress is not None:
                    progress()
            return results

        # Reduction variable: fold as the results arrive, starting from
        # the preallocated accumulator when the caller supplies one
        total = initial
        empty = initial is _NO_INITIAL
        for value in stream:
            total = value if empty else reduction(total, value)
            empty = False
            if progress is not None:
                progress()
        if empty:
            raise ValueError('parfor: a reduction over an empty item list needs an initial value.')
        return total

    # Serial path: the same body, called in this process
    if not parallel:
        return _collect(body(item, *broadcast) for item in items)

    # Parallel path: refuse, before any process exists, a script the workers would re-run or a
    # body they could not import, which would fail far from the cause; a serial run of an
    # unguarded script is safe and must keep working
    _refuse_if_worker_reimport(body)
    _refuse_unguarded_main(body)
    _refuse_hidden_body(body)

    blob = _refuse_unpicklable(body, broadcast)

    # Whether this call computes on the GPU, decided here from where its data
    # lives: only then does a worker make its device current
    uses_gpu = _call_uses_gpu(broadcast, items)

    # Install the payload and stream the items, one thread at a time because the workers
    # hold one broadcast between them; any failure discards the pool, since the abandoned items run on
    with _POOL_MUTEX:
        _CLIENT_BUSY.held = True
        try:
            pool, width = _get_pool()
            procs = list(pool._pool)
            try:
                _install_unless_held(pool, procs, blob, width, uses_gpu)

                # One task per item, or one task per batch of them. The batching is
                # ours rather than imap's, and the drain is why. KEEP: 57d95c4487aef807578e32
                if chunksize == 1:
                    stream = pool.imap(_parfor_call, items, chunksize=1)
                    return _collect(_drain_guarded(pool, procs, stream))
                batches = [items[at : at + chunksize] for at in range(0, len(items), chunksize)]
                stream = pool.imap(_parfor_chunk, batches, chunksize=1)
                drained = _drain_guarded(pool, procs, stream)
                return _collect(value for batch in drained for value in batch)
            except BaseException:
                # Any failure abandons the pool, whose terminate can wait for good on results in flight
                # KEEP: f3fcf95ab282b93c0e72db
                _shutdown_pool(orderly=False)
                raise
        finally:
            _CLIENT_BUSY.held = False


def _grumble(body, serial, reduction, initial, progress, chunksize, broadcast) -> None:
    """Consistency enforcement for parfor inputs."""
    # The body contract is enforced unconditionally: a lambda or a closure
    # cannot be pickled to a worker, so a check that defaulted off would
    # let the contract rot on machines that never build a pool
    if not callable(body):
        raise ValueError('body argument must be a function.')
    if (getattr(body, '__name__', '') == '<lambda>') or ('<locals>' in getattr(body, '__qualname__', '')):
        raise ValueError('body argument must be a module-level function, not a lambda or a closure.')

    # The broadcast must pickle on both paths, so that a site that runs serially (a one-item
    # range, or SPINTROPY_SERIAL=1) cannot fail only once it runs in parallel; under the GPU
    # backend the check leaves the device arrays where they are
    # KEEP: 79b8e7a5a15c19a633a3f2
    if get_backend().name == 'gpu':
        _refuse_unpicklable_on_device(body, tuple(broadcast))
    else:
        _refuse_unpicklable(body, tuple(broadcast))

    # Check the remaining arguments
    try:
        bool(serial)
    except Exception as error:
        raise ValueError('serial argument must have a truth value.') from error
    if (reduction is not None) and (not callable(reduction)):
        raise ValueError('reduction argument must be a function of two arguments.')
    if (reduction is None) and (initial is not _NO_INITIAL):
        raise ValueError('initial argument is meaningless without a reduction.')
    if (progress is not None) and (not callable(progress)):
        raise ValueError('progress argument must be a function of no arguments.')
    if (not isinstance(chunksize, int)) or isinstance(chunksize, bool) or (chunksize < 1):
        raise ValueError('chunksize argument must be a positive integer.')
