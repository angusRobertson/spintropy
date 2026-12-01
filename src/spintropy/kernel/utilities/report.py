"""
Writes a log message to the console or an ASCII file. The message
includes the call stack of the function that produced it. Syntax:

    report(spin_system, report_string)

Parameters:

    report_string  - a character string

Outputs:

    this function prints the message to the console or to the
    destination specified in spin_system['sys']['output']

Note: a newline symbol at the end of the string is not neces-
      sary - it is added by the function.

Note: all output produced by this function may be silenced
      by setting sys['output'] = 'hush' in the Spinach input
      stream or by setting spin_system['sys']['output'] = 'hush'
      at any point during the calculation.

Translated from report.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=report.m

"""

from __future__ import annotations

import sys


def report(spin_system: dict | None, report_string: str | None = None) -> None:
    """
    Writes a log message to the console or file with call stack prefix.

    Parameters
    ----------
    spin_system : dict or None
        The spin system dictionary. Must contain spin_system['sys']['output'].
        Output can be 'hush' (suppress), a file handle, or 1/2 for
        stdout/stderr.

    report_string : str
        The message string to report.
    """

    # Catch single-argument calls
    if report_string is None:
        raise ValueError('console reporting function requires two arguments.')

    # Catch outside calls with empty spin_system object
    if spin_system is None or spin_system == {}:
        spin_system = {'sys': {'output': 1}}

    # Ignore the call if the system is hushed
    if spin_system['sys']['output'] == 'hush':
        return

    # Validate the input
    _grumble(spin_system, report_string)

    # List call stack exceptions
    not_useful = [
        'hamiltonian/parfor_progr',
        '@(~)parfor_progr',
        'iDispatchDataReceived',
        '@(src,event)iDispatchDataReceived(func,src,event)',
        'DataQueue.dispatchContinuation',
        'DataQueue.maybeDrainAndDispatchAllDataOnQueue',
        'AbstractDataQueue.notifyQueue',
        'ParforEngine.getCompleteIntervals',
        'parallel_function',
        'powder/parfor_progr',
        'make_general_channel/channel_general',
        'ThreadsParforEngine.getCompleteIntervals',
        # Python spellings: frame names here carry no parent prefix, and the
        # rigging around a parfor is parfor() and the executor
        'parfor_progr',
        '_collect',
        'parfor',
        '_parfor_call',
        '_process_worker',
        '_process_chunk',
    ]
    mdcs = ['distributed_execution']

    # Scopes with no name of their own: comprehensions, generator expressions and lambdas
    anonymous = ('<genexpr>', '<listcomp>', '<setcomp>', '<dictcomp>', '<lambda>')

    # Get the names on the call stack, starting at the caller, and keep
    # no frame object once its name is read
    # KEEP: 527a8566f6225cf41cf32d
    call_stack = []
    frame = sys._getframe(0).f_back
    while frame is not None:
        call_stack.append(frame.f_code.co_name)
        frame = frame.f_back

    # Compose the prefix from caller names
    name_parts = []
    for func_name in call_stack:
        # Inside a worker there is nothing informative above the loop body:
        # the frames are the executor's and, under fork, the parent's at the
        # moment the pool was built
        if func_name == '_parfor_call':
            break

        # Uninformative entries
        if func_name in not_useful:
            continue

        # The parfor loop body, which is reported under its caller's name
        if func_name.endswith('_algorithm'):
            continue

        # Anonymous scopes and module-level code
        if func_name in anonymous or func_name == '<module>':
            continue

        # Parallelisation rigging entries: tell the user it's a parallel call
        if func_name in mdcs:
            name_parts.append('parfor/spmd')
            continue

        # Just add the entry
        name_parts.append(func_name)

    # Reverse order so outermost caller is first
    name_parts.reverse()

    # Concatenate the names with ' > ' separator
    prefix_string = ' > '.join(name_parts)

    # Fix occasional empty prefixes
    if not prefix_string:
        prefix_string = ' '

    # Roll the prefix
    if len(prefix_string) < 50:
        prefix_string = prefix_string.ljust(50)
    else:
        prefix_string = '...' + prefix_string[-47:]

    # Add prefix to the report string
    report_string = '[' + prefix_string + ' ]  ' + report_string

    # Send the report string to the output, ignoring impossible writes
    try:
        output_target = spin_system['sys']['output']
        if output_target == 1:
            sys.stdout.write(report_string + '\n')
        elif output_target == 2:
            sys.stderr.write(report_string + '\n')
        elif hasattr(output_target, 'write'):
            output_target.write(report_string + '\n')
        else:
            sys.stdout.write(report_string + '\n')
    except Exception:
        pass


def _grumble(spin_system: dict, report_string: str) -> None:
    """Consistency enforcement for report function inputs."""
    if 'sys' not in spin_system or 'output' not in spin_system['sys']:
        raise ValueError("spin_system['sys']['output'] field must exist.")
    output_val = spin_system['sys']['output']
    if not isinstance(output_val, (int, float, str)):
        if not hasattr(output_val, 'write'):
            raise ValueError("spin_system['sys']['output'] must be either 'hush' or a file ID.")
    if isinstance(output_val, str) and output_val != 'hush':
        raise ValueError("spin_system['sys']['output'] must be either 'hush' or a file ID.")
    if not isinstance(report_string, str):
        raise ValueError('report_string must be a string.')
