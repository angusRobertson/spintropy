"""
CPU and GPU matrix arithmetic benchmark. Set the argument to either
'single' or 'double'. IK's workstation output:

  GPU, precision: single
   Titan V    PCIe (2017): 12 TFLOPS
   Tesla A100 PCIe (2021): 10 TFLOPS
   Tesla A800 PCIe (2024): 18 TFLOPS
   Tesla H200 SXM  (2025): 51 TFLOPS

  GPU, precision: double
   Titan V    PCIe (2017): 6.5 TFLOPS
   Tesla A100 PCIe (2021): 10  TFLOPS
   Tesla A800 PCIe (2024): 15  TFLOPS
   Tesla H200 SXM  (2025): 60  TFLOPS

Note: this benchmark uses CuPy as the GPU backend. Install CuPy for
your CUDA version before running this benchmark.

Translated from mult_gpu.m

MATLAB implementation author(s):

    jos.martin@mathworks.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import sys
import time

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None


def mult_gpu(precision='double'):
    """CPU and GPU matrix multiplication benchmark."""

    # Set data type
    if precision == 'single':
        np_dtype = np.float32
    else:
        np_dtype = np.float64

    # Look for GPUs
    has_gpu = cp is not None
    if not has_gpu:
        print('CuPy not installed - GPU benchmark will be skipped')

    # An importable CuPy is not a usable device: the driver may be present
    # with no device this process may open. Same probe as create.py, where
    # CUDARuntimeError subclasses RuntimeError.
    if has_gpu:
        try:
            if cp.cuda.runtime.getDeviceCount() == 0:
                raise RuntimeError('no CUDA-capable device is detected')
        except RuntimeError as e:
            print(f'No usable CUDA device ({e}) - GPU benchmark will be skipped')
            has_gpu = False

    # Set matrix sizes
    sizes = 2 ** np.arange(20, 27, 2)
    N = np.sqrt(sizes).astype(int)

    # Preallocate timing arrays
    mm_times_cpu = np.full(sizes.shape, np.nan)
    mm_times_gpu = np.full(sizes.shape, np.nan)

    # Loop over sizes
    for n in range(len(sizes)):
        # Run CPU benchmark
        A = np.random.rand(N[n], N[n]).astype(np_dtype)
        B = np.random.rand(N[n], N[n]).astype(np_dtype)
        t0 = time.perf_counter()
        _ = A @ B
        mm_times_cpu[n] = time.perf_counter() - t0

        # Run GPU benchmark
        if has_gpu:
            A_gpu = cp.asarray(A)
            B_gpu = cp.asarray(B)
            cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()
            _ = A_gpu @ B_gpu
            cp.cuda.Stream.null.synchronize()
            mm_times_gpu[n] = time.perf_counter() - t0

    # Convert to TFlops
    N_float = N.astype(np.float64)
    mm_tflops_cpu = (2 * N_float**3 - N_float**2) / mm_times_cpu / 1e12
    mm_tflops_gpu = (2 * N_float**3 - N_float**2) / mm_times_gpu / 1e12

    # Get the maxima
    max_tflops_cpu = np.nanmax(mm_tflops_cpu)
    max_tflops_gpu = np.nanmax(mm_tflops_gpu)

    # Report to the user
    print(f'Precision: {precision}')
    print(f'Matrix multiplication: {max_tflops_cpu:.1f} TFLOPS (CPU), {max_tflops_gpu:.1f} TFLOPS (GPU)')

    # The CPU half ran, but the CPU-versus-GPU comparison this benchmark
    # exists to make did not.
    return has_gpu


if __name__ == '__main__':
    # A machine with no usable GPU has not run this benchmark, and a
    # pass/fail exit status has no SKIP -- exit non-zero rather than
    # report a PASS for a measurement that never happened.
    sys.exit(0 if mult_gpu() else 1)
