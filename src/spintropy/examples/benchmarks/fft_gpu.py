"""
GPU arithmetic benchmark - 3D Fourier transforms.

Note: this benchmark uses CuPy as the GPU backend. Install CuPy for
your CUDA version before running this benchmark.

Translated from fft_gpu.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import sys
import time

import numpy as np
import matplotlib.pyplot as plt

from spintropy import kfigure, kgrid, num2str

try:
    import cupy as cp
except ImportError:
    cp = None


def fft_gpu():
    """GPU vs CPU 3D FFT benchmark using CuPy."""

    # Look for GPUs
    if cp is None:
        print('CuPy not installed - cannot run GPU benchmark')
        return False

    # An importable CuPy is not a usable device: the driver may be present
    # with no device this process may open. Same probe as create.py, where
    # CUDARuntimeError subclasses RuntimeError.
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError('no CUDA-capable device is detected')
    except RuntimeError as e:
        print(f'No usable CUDA device ({e}) - cannot run GPU benchmark')
        return False

    # FFT dimensions (reduce if card runs out of memory)
    sizes = [128, 192, 256, 384, 512]

    # Timing array: [size_index, cpu/gpu, statistics_index]
    timings = np.zeros((len(sizes), 2, 10))

    # FFT size loop
    for n in range(len(sizes)):
        # Statistics loop
        for k in range(10):
            # CPU benchmark
            a = np.random.randn(sizes[n], sizes[n], sizes[n])
            t0 = time.perf_counter()
            np.fft.fftn(a)
            timings[n, 0, k] = time.perf_counter() - t0
            print(f'n={num2str(sizes[n])}, CPU time {num2str(timings[n, 0, k])} seconds')

            # GPU benchmark
            b = cp.random.randn(sizes[n], sizes[n], sizes[n])
            cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()
            cp.fft.fftn(b)
            cp.cuda.Stream.null.synchronize()
            timings[n, 1, k] = time.perf_counter() - t0
            print(f'n={num2str(sizes[n])}, GPU time {num2str(timings[n, 1, k])} seconds')

    # Analysis - skip the first trial (warm-up)
    means = np.mean(timings[:, :, 1:], axis=2)

    # Plotting
    kfigure()
    ax = plt.gca()
    ax.plot(sizes, means[:, 0], 'ro', label='CPU')
    ax.plot(sizes, means[:, 1], 'bo', label='GPU')
    ax.set_xlim([100, 600])
    kgrid(ax=ax)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('number of points in each dimension')
    ax.set_ylabel('3D FFT calculation time, seconds')
    ax.legend(loc='upper left')
    plt.draw()

    return True


if __name__ == '__main__':
    # A machine with no usable GPU has not run this benchmark, and a
    # pass/fail exit status has no SKIP -- exit non-zero rather than
    # report a PASS for a measurement that never happened.
    sys.exit(0 if fft_gpu() else 1)
