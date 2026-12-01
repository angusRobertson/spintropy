"""
Where Spintropy writes when it needs somewhere to write.

Scratch files and computed tables go to the platform's user cache directory,
never into the installed package: `site-packages` is read-only on a managed
install and shared between users on a multi-user machine, and uninstalling the
package must not delete a cache that may represent hours of computation. Two
overrides take precedence over the default, and `sys['scratch']` remains the
documented way to put scratch somewhere specific:

    sys['scratch'] = '/fast/local/disk'    highest precedence, per call
    SPINTROPY_CACHE=/fast/local/disk       per user or per job
    ~/.cache/spintropy                     the default

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import os
import sys as _sys

ENV_VAR = 'SPINTROPY_CACHE'


def user_cache_dir() -> str:
    """The per-user directory Spintropy may write to, following platform convention.

    Returns
    -------
    str
        An absolute path. The directory is NOT created -- callers that need it
        to exist say so, because a read of a cache that was never written
        should not leave an empty directory behind.
    """

    override = os.environ.get(ENV_VAR)
    if override:
        return os.path.abspath(os.path.expanduser(override))

    if _sys.platform == 'win32':
        base = os.environ.get('LOCALAPPDATA') or os.path.expanduser(r'~\AppData\Local')
        return os.path.join(base, 'spintropy', 'Cache')

    if _sys.platform == 'darwin':
        return os.path.expanduser('~/Library/Caches/spintropy')

    # Everything else follows the XDG Base Directory specification, which names
    # $XDG_CACHE_HOME and falls back to ~/.cache.
    base = os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache')
    return os.path.join(base, 'spintropy')


def scratch_dir(create: bool = False) -> str:
    """The default scratch directory: cached operators, Hamiltonians and propagators, and optimiser checkpoints.

    Parameters
    ----------
    create : bool
        Create the directory if it does not exist.
    """

    path = os.path.join(user_cache_dir(), 'scratch')
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def table_cache_dir(create: bool = False) -> str:
    """Where `kernel/cache` writes tables it computed rather than found shipped.

    Separate from `scratch_dir()` because the two have different lifetimes and
    `cacheman()` deletes by age. A product table for a given multiplicity is
    the same forever and is expensive; a cached propagator is specific to one
    job. Sweeping the second must not take the first with it.
    """

    path = os.path.join(user_cache_dir(), 'tables')
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def cache_record(filename: str, shipped_beside: str) -> tuple[str, str]:
    """Resolve a cache record to (path to read, path to write).

    Some tables are SHIPPED precomputed inside the wheel. Those must still be
    found where they are, in the package, which is why reading and writing are
    two different answers.

    Parameters
    ----------
    filename : str
        Bare file name of the record, e.g. `sle_operators_rank_9.npz`.
    shipped_beside : str
        `__file__` of the module that owns the record; its directory is where
        a shipped copy would sit.

    Returns
    -------
    tuple[str, str]
        The path to read from -- the shipped copy if there is one, otherwise
        the user cache -- and the path to write to, which is always the user
        cache.
    """

    shipped = os.path.join(os.path.dirname(os.path.abspath(shipped_beside)), filename)
    writable = os.path.join(table_cache_dir(), filename)

    # Create the directory now so that a later save can succeed, but do not insist:
    # reading or computing a table needs no write access, and a failed save warns
    try:
        table_cache_dir(create=True)
    except OSError:
        pass

    return (shipped if os.path.isfile(shipped) else writable), writable
