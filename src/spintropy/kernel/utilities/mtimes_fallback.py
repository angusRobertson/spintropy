"""
Matrix product A*B, in which a product of two sparse
matrices on the GPU that the device refuses, for want of memory or
for want of cuSPARSE resources, is computed on the CPU instead and
returned to the GPU.

Syntax:

    C = mtimes_fallback(spin_system, A, B)

Parameters:

    spin_system  - Spinach data object, used only to report a
                   product that is computed on the CPU; None
                   reports it to the console, as report() does
                   for an empty object

    A, B         - matrices whose inner dimensions agree: dense
                   or sparse, on the CPU or on the GPU, or a
                   polyadic or an opium, which multiplies by its
                   own rules

Outputs:

    C            - the product A*B, where the product of A and B
                   would have been

Note: there is no mtimes_fallback.m in Spinach. Sparse products on the
      GPU go through cuSPARSE's sparse-sparse product, which can refuse an
      input in two ways: cuSPARSE's status
      CUSPARSE_STATUS_INSUFFICIENT_RESOURCES, or CuPy's out-of-memory
      error when the product's workspace does not fit on the device. This
      function catches those two refusals of that product and nothing else.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import Opium, Polyadic, report
from spintropy.kernel.backend import get_backend, is_gpu, issparse_any, to_cpu, to_gpu

# cuSPARSE's status code for a refusal for want of resources, in NVIDIA's cusparseStatus_t
_CUSPARSE_STATUS_INSUFFICIENT_RESOURCES = 11


def mtimes_fallback(spin_system: dict | None, A: object, B: object) -> object:
    """The product A @ B, a refused product of two sparse GPU matrices computed on the CPU."""

    # Check consistency
    _grumble(spin_system, A, B)

    # Only two sparse matrices on the device go through cuSPARSE's sparse-sparse product,
    # and only the GPU backend names the classes of its refusals
    backend = get_backend()
    if not (is_gpu(A) and is_gpu(B) and issparse_any(A) and issparse_any(B)) or backend.cusparse_error is None:
        return A @ B

    # The device's want of memory and cuSPARSE's want of resources are the two failures caught
    # DIV: 487fa6a486303a1aed9749
    try:
        return A @ B
    except backend.out_of_memory_error:
        warning = 'WARNING - the GPU has insufficient memory for a sparse product, computing it on CPU.'
    except backend.cusparse_error as error:
        if error.status != _CUSPARSE_STATUS_INSUFFICIENT_RESOURCES:
            raise
        warning = 'WARNING - cuSPARSE has insufficient resources for a sparse product, computing it on CPU.'

    # Compute the refused product on the CPU, and return it to the device
    report(spin_system, warning)
    return to_gpu(to_cpu(A) @ to_cpu(B))


def _grumble(spin_system: dict | None, A: object, B: object) -> None:
    """Consistency enforcement for mtimes_fallback."""

    if (spin_system is not None) and (not isinstance(spin_system, dict)):
        raise ValueError('spin_system must be a Spinach data object or None.')

    if not (isinstance(A, (np.ndarray, Polyadic, Opium)) or issparse_any(A) or is_gpu(A)):
        raise ValueError('A must be a numeric matrix, a polyadic or an opium.')

    if not (isinstance(B, (np.ndarray, Polyadic, Opium)) or issparse_any(B) or is_gpu(B)):
        raise ValueError('B must be a numeric matrix, a polyadic or an opium.')

    if len(A.shape) < 1 or len(B.shape) < 1 or A.shape[-1] != B.shape[0]:
        raise ValueError('the inner dimensions of A and B must agree.')


# It is a capital mistake to theorize before one has data.
#
# Arthur Conan Doyle, in A Scandal in Bohemia
