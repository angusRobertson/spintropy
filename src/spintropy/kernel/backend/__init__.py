"""
Backend abstraction layer for CPU/GPU array dispatch.

Provides a thin interface for transparent CPU/GPU switching in
Spintropy.

The backend is selected once during create() via set_backend('gpu')
when the user enables GPU arithmetic with sys['enable'] = ['gpu'].
All subsequent calls to to_gpu(), to_cpu(), is_gpu() dispatch to
the active backend.

Usage in kernel code:

    from spintropy.kernel.backend import (
        get_backend, to_gpu, to_cpu, is_gpu,
        issparse_any, gpu_worthwhile
    )

    want_gpu = 'gpu' in spin_system['sys']['enable']
    if want_gpu:
        P = to_gpu(P)
        rho = to_gpu(rho)
    for n in range(nsteps):
        rho = P @ rho          # dispatches to GPU if CuPy arrays
    if want_gpu:
        rho = to_cpu(rho)

ilya.kuprov@weizmann.ac.il
a.j.sherren@soton.ac.uk
"""

from spintropy.kernel.backend._numpy_backend import NumpyBackend

# Module-level singleton backend
_active_backend = NumpyBackend()


def get_backend():
    """Return the active backend (NumpyBackend or CupyBackend)."""
    return _active_backend


def set_backend(name):
    """Switch backend. Called once during create().

    Parameters
    ----------
    name : str
        'gpu' to activate CuPy backend, 'cpu' to activate NumPy backend.
    """
    global _active_backend
    if name == 'gpu':
        from spintropy.kernel.backend._cupy_backend import CupyBackend

        _active_backend = CupyBackend()
    elif name == 'cpu':
        _active_backend = NumpyBackend()
    else:
        raise ValueError(f'unknown backend: {name!r}')


def reset_backend():
    """Reset to CPU backend. Useful for testing and cleanup."""
    global _active_backend
    _active_backend = NumpyBackend()


def to_gpu(x):
    """Transfer array to GPU if GPU backend active, otherwise no-op.

    Handles dense numpy arrays, SciPy sparse matrices, and lists thereof.
    SciPy CSC matrices are converted to CSR during upload because CuPy
    has full CSR support but only partial CSC support.
    """
    return _active_backend.to_gpu(x)


def to_cpu(x):
    """Transfer array from GPU to CPU, otherwise no-op.

    Handles CuPy dense arrays, CuPy sparse matrices, and lists thereof.
    """
    return _active_backend.to_cpu(x)


def is_gpu(x):
    """Check if x is a GPU array (CuPy dense or sparse)."""
    return _active_backend.is_gpu(x)


def issparse_any(x):
    """Check if x is a sparse matrix (SciPy or CuPy)."""
    return _active_backend.issparse_any(x)


def backend_is_gpu():
    """Check whether the active backend is the GPU one.

    This asks about the PROCESS, not about a value: use ``is_gpu(x)`` to
    ask where an array lives. It exists for the handful of callers that
    must decide before any array exists and have no ``spin_system`` in
    scope, and so cannot use the usual
    ``'gpu' in spin_system['sys']['enable']`` guard.
    """
    return _active_backend.name == 'gpu'


def gpu_worthwhile(spin_system, dim, operation='propagator'):
    """Check whether GPU acceleration is worthwhile for a given dimension.

    The dimension must exceed the threshold strictly. The 'propagator'
    threshold, 500, is Spinach's size gate on the Taylor series stage of
    the propagator calculation.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    dim : int
        Matrix dimension.
    operation : str
        Operation type. Only 'propagator' carries Spinach's threshold;
        'matmul', 'solve' and 'expm' are estimates of Spintropy's own,
        and are currently unused.

    Returns
    -------
    bool
        True if GPU is enabled and dimension exceeds the threshold.
    """
    if 'gpu' not in spin_system['sys']['enable']:
        return False

    # Dimension thresholds by operation, only the propagator one being Spinach's
    thresholds = {
        'propagator': 500,
        'matmul': 256,
        'solve': 200,
        'expm': 500,
    }
    if operation not in thresholds:
        raise ValueError(f'unknown operation: {operation!r}')
    return dim > thresholds[operation]
