"""Repo-root resolution for tests that scan the source or example corpus.

Several tests walk the corpus rather than exercising one function -- the
sym_spins 0-based check, the tau_c cell-structure check, the equilibrium
call-site arity scan, the shaped_pulse_af caller census. Each of those needs
the repository root.

A root computed by counting directory levels above ``__file__`` silently
points somewhere else when a test module moves up or down the mirrored tree,
and ``rglob`` on a non-existent directory yields nothing, so a scan rooted
there passes having checked nothing at all.

A corpus scan that finds zero files must never look like a clean bill of
health. So the root is resolved by SEARCHING for the markers rather than by
counting directory levels, and it raises if it cannot find them; and every
corpus scan built on it should additionally assert that it matched a
plausible number of files.

``MATLAB`` points at the live MATLAB Spinach source, the tree the whole
inventory resolves against, so that a scan sees every example upstream has
added.
"""

from __future__ import annotations

from pathlib import Path

_MARKERS = ('pyproject.toml', 'src/spintropy')


def project_root(start: str | Path | None = None) -> Path:
    """Walk upwards from *start* until every marker in _MARKERS is present.

    Depth-independent, so moving a test module up or down the mirrored tree
    cannot silently repoint it.
    """
    here = Path(start if start is not None else __file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).exists() for marker in _MARKERS):
            return candidate
    raise RuntimeError(
        f'could not locate the Spintropy root above {here}: no ancestor '
        f'contains all of {_MARKERS}. A corpus-scanning test cannot be '
        f'allowed to fall back on an empty scan, which reads as a pass.'
    )


ROOT = project_root()
EXAMPLES = ROOT / 'src' / 'spintropy' / 'examples'
PACKAGE = ROOT / 'src' / 'spintropy'
MATLAB = ROOT / 'Spinach-main-live'
MATLAB_EXAMPLES = MATLAB / 'examples'
