"""
Records the scientific outputs of an example for MATLAB
parity comparison.

Syntax:

    spinach_capture(fid=fid, spectrum=spectrum)

Parameters:

    **outputs  - name-to-value pairs. Names should match the
                 corresponding variables in the Spinach .m source
                 so the two captures align key for key. The name
                 `spintropy_provenance` is reserved and is refused.

Outputs:

    this function returns nothing; the values are buffered, and written
    to the file that SPINTROPY_CAPTURE names when the interpreter exits

Note: the call is a NO-OP unless the environment variable SPINTROPY_CAPTURE
      names a destination file, so an instrumented example costs nothing in
      ordinary use and behaves exactly as it did before instrumentation.

Note: each example declares what it produces, by name, rather than having a
      harness guess. The names are chosen to match the variables in the
      corresponding Spinach .m file, so the two captures line up key for key
      and the comparison never has to align `traj` against `trajectory`.

Note: values may be real or complex, dense or sparse, scalar or array.
      Sparse input is densified on write: these are outputs being archived
      for comparison, not operands, and a dense array is what both sides
      can be read back as.

Note: repeated calls accumulate. A later call re-using a key overwrites it,
      so an example that captures inside a loop records the final iteration.

Note: a single call is all-or-nothing. Every value is coerced before any of
      them is buffered, so a call that cannot coerce one output buffers none
      of them, and a call that declares nothing leaves no trace at all. A
      capture that contributed nothing therefore leaves no file, rather than
      a file a consumer would read as a real capture whose outputs had all
      gone missing.

Note: one further key is written that no example declares:
      `spintropy_provenance`, a short key=value text block naming the source
      file that produced the capture and the SHA-256 of that file's bytes as
      they were when it ran. It is recorded on the first call only, so a
      later call cannot overwrite it, and a consumer comparing two captures
      key for key must strip it first.

MATLAB counterpart: scripts/matlab_benchmarks/spinach_capture.m, which
writes the same key set to a .mat file.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import datetime
import hashlib
import os
import sys

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.backend import to_cpu

# Accumulated across every spinach_capture() call in one interpreter and written out
# at exit, since .npz is a zip archive and rewriting it per call would be quadratic
_BUFFER: dict[str, np.ndarray] = {}
_REGISTERED = False

# The reserved key, and the version of the text block stored under it; both
# capture writers use these exact spellings, so a reader parses one format
_PROVENANCE_KEY = 'spintropy_provenance'
_PROVENANCE_SCHEMA = 1

# Recorded in the path field and the hash field alike when the calling frame
# cannot be reached, so no consumer can read the result as a recorded hash
_NO_CALLER = 'unavailable:no-caller-frame'


def _destination() -> str | None:
    """The capture file, or None when capture is switched off."""
    path = os.environ.get('SPINTROPY_CAPTURE')
    return path if path else None


def _repo_root(path: str) -> str | None:
    """The nearest ancestor directory of a file that holds a pyproject.toml."""
    directory = os.path.dirname(path)
    while True:
        if os.path.isfile(os.path.join(directory, 'pyproject.toml')):
            return directory
        parent = os.path.dirname(directory)
        if parent == directory:
            return None
        directory = parent


def _sha256(path: str) -> str:
    """Hex digest of a file's bytes, or 'unavailable:<reason>' if it cannot be read."""
    if not os.path.isfile(path):
        return 'unavailable:no-source-file'

    # Hash in chunks, since a capture hook must assume nothing about the size of the file
    digest = hashlib.sha256()
    try:
        with open(path, 'rb') as handle:
            for block in iter(lambda: handle.read(1 << 20), b''):
                digest.update(block)
    except OSError as error:
        return f'unavailable:unreadable-{type(error).__name__}'
    return digest.hexdigest()


def _describe_source(caller: str) -> tuple[str, str]:
    """Report the calling source as (path, digest); either may be unavailable."""
    if not caller:
        return _NO_CALLER, _NO_CALLER

    # Repo-relative where that is meaningful, absolute where it is not; the path is
    # a diagnostic and the hash is the check, since MATLAB runs its examples from a
    # staging copy, so the recorded path need not be where the file is checked
    source = os.path.abspath(caller)
    root = _repo_root(source)
    reported = os.path.relpath(source, root) if root is not None else source
    return reported.replace(os.sep, '/'), _sha256(source)


def _provenance(caller: str) -> str:
    """The reserved key's value: which source produced this capture, and when."""
    # Written whatever happens, with the reason in place of the hash when the source
    # cannot be read: a capture hook must never be what stops the example it records
    try:
        source_path, source_sha256 = _describe_source(caller)
    except Exception as error:
        source_path = source_sha256 = f'unavailable:{type(error).__name__}'

    captured_utc = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    return (
        f'schema={_PROVENANCE_SCHEMA}\n'
        f'source_path={source_path}\n'
        f'source_sha256={source_sha256}\n'
        f'captured_utc={captured_utc}\n'
    )


def _coerce(name: str, value: object) -> np.ndarray:
    """Reduce a captured value to a plain dense array."""

    # A device array is gathered first, since numpy refuses to convert one implicitly
    # KEEP: 170c6a8c511d99ae474edf
    value = to_cpu(value)
    if sps.issparse(value):
        return np.asarray(value.todense())

    # A copy, so that the buffer holds the value at this call: the array is not
    # written out until exit, and the caller is free to change its own in place
    array = np.array(value)
    if array.dtype == object:
        raise TypeError(
            f'spinach_capture: {name!r} has dtype object, so it cannot be compared '
            f'numerically against MATLAB. Capture its numeric parts by name '
            f'instead of the container.'
        )
    return array


def _flush() -> None:
    """Write the buffer out. Registered with atexit on first capture."""
    path = _destination()
    if not path or not _BUFFER:
        return
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    np.savez_compressed(path, **_BUFFER)


def spinach_capture(**outputs: object) -> None:
    """Declare this example's outputs for parity comparison; a no-op unless SPINTROPY_CAPTURE is set."""
    if not _destination():
        return

    # Refuse the reserved name before anything is coerced, so a caller error cannot
    # leave half a capture behind, nor overwrite the record of the source
    if _PROVENANCE_KEY in outputs:
        raise ValueError(
            f'spinach_capture: {_PROVENANCE_KEY!r} is reserved for the record of which '
            f'source file produced this capture. Declare the output under another name.'
        )

    # Coerce into a local dict first, so that a call that raises part-way
    # leaves nothing behind for an exit flush to write
    coerced = {name: _coerce(name, value) for name, value in outputs.items()}

    # A call declaring nothing has nothing to archive, and the provenance-only
    # file it would otherwise leave reads downstream as a real capture
    if not coerced:
        return

    # Record the source on the first contributing call only: the caller's frame is
    # gone by the time the atexit handler runs, and a second call must not overwrite it
    if _PROVENANCE_KEY not in _BUFFER:
        try:
            caller = sys._getframe(1).f_code.co_filename
        except ValueError:
            caller = ''
        _BUFFER[_PROVENANCE_KEY] = np.array(_provenance(caller))

    _BUFFER.update(coerced)

    # Arm the flush last, once the buffer is known to hold something worth writing
    global _REGISTERED
    if not _REGISTERED:
        import atexit

        atexit.register(_flush)
        _REGISTERED = True
