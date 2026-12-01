"""
GPU communications benchmark. Adapted from example code in MATLAB
documentation. Data for IK's favourite NVIDIA cards on Dell Power
Edge T630 workstation:

Tesla K40  (2013):           send 9.7,  gather 2.6, bw GPU 190,  bw CPU 64
Titan V    (2017, TCC mode): send 10.3, gather 2.6, bw GPU 568,  bw CPU 64
Tesla A100 (2021, PCI-E):    send 10.4, gather 2.6, bw GPU 1291, bw CPU 64

Note: this benchmark uses CuPy as the GPU backend. Install CuPy for
your CUDA version before running this benchmark.

Translated from comm_gpu.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import sys
import time

import numpy as np
import matplotlib.pyplot as plt

from spintropy import kfigure, kgrid, klegend, kxlabel, kylabel, num2str, scale_figure

try:
    import cupy as cp
except ImportError:
    cp = None


def comm_gpu(device_id=0):
    """GPU communications benchmark using CuPy."""

    # Check for GPU availability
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

    # Pick the GPU
    device = cp.cuda.Device(device_id)
    device.use()
    print(f'GPU {num2str(device_id)}')

    # 8 bytes per double
    size_of_double = 8

    # Array sizes to test
    sizes = 2 ** np.arange(14, 29)

    # Preallocate answer arrays
    send_times = np.full(sizes.shape, np.inf)
    gather_times = np.full(sizes.shape, np.inf)
    memory_times_gpu = np.full(sizes.shape, np.inf)
    memory_times_host = np.full(sizes.shape, np.inf)

    # Measure performance
    for n in range(len(sizes)):
        # Generate arrays
        num_elements = sizes[n] // size_of_double
        host_data = np.random.randint(0, 10, size=num_elements).astype(np.float64)
        gpu_data = cp.random.randint(0, 10, size=int(num_elements)).astype(cp.float64)

        # Time sending to GPU
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        _ = cp.asarray(host_data)
        cp.cuda.Stream.null.synchronize()
        send_times[n] = time.perf_counter() - t0

        # Time gathering from GPU
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        _ = cp.asnumpy(gpu_data)
        cp.cuda.Stream.null.synchronize()
        gather_times[n] = time.perf_counter() - t0

        # Time read+write inside GPU
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        _ = gpu_data + 1.0
        cp.cuda.Stream.null.synchronize()
        memory_times_gpu[n] = time.perf_counter() - t0

        # Time read+write on host
        t0 = time.perf_counter()
        _ = host_data + 1.0
        memory_times_host[n] = time.perf_counter() - t0

    # Get performance figures
    send_bandwidth = (sizes / send_times) / 1e9
    max_send_bandwidth = np.max(send_bandwidth)
    gather_bandwidth = (sizes / gather_times) / 1e9
    max_gather_bandwidth = np.max(gather_bandwidth)
    memory_bandwidth_gpu = 2 * (sizes / memory_times_gpu) / 1e9
    max_bw_gpu = np.max(memory_bandwidth_gpu)
    memory_bandwidth_host = 2 * (sizes / memory_times_host) / 1e9
    max_bw_host = np.max(memory_bandwidth_host)

    # Report to console
    print(f'Peak send bandwidth:       {num2str(max_send_bandwidth)} GB/s')
    print(f'Peak gather bandwidth:     {num2str(max_gather_bandwidth)} GB/s')
    print(f'Peak RW bandwidth on GPU:  {num2str(max_bw_gpu)} GB/s')
    print(f'Peak RW bandwidth on host: {num2str(max_bw_host)} GB/s')

    # Do the plotting
    # DIV: 6c2b5378c06185968376eb
    kfigure()

    # Transfer bandwidths
    ax1 = plt.subplot(1, 2, 1)
    kgrid(ax=ax1)
    ax1.plot(sizes, send_bandwidth, 'bo', label='To GPU')
    ax1.plot(sizes, gather_bandwidth, 'ro', label='From GPU')
    klegend(ax=ax1, loc='best')
    kxlabel('Array size (bytes)', ax=ax1)
    kylabel('Transfer bandwidth (GB/s)', ax=ax1)
    ax1.set_xscale('log')

    # Memory bandwidths
    ax2 = plt.subplot(1, 2, 2)
    kgrid(ax=ax2)
    ax2.loglog(sizes, memory_bandwidth_gpu, 'bo', label='On GPU')
    ax2.loglog(sizes, memory_bandwidth_host, 'ro', label='On Host')
    klegend(ax=ax2, loc='best')
    kxlabel('Array size (bytes)', ax=ax2)
    kylabel('Bandwidth (GB/s)', ax=ax2)
    scale_figure(np.array([1.5, 0.75]))
    plt.draw()

    return True


if __name__ == '__main__':
    # A machine with no usable GPU has not run this benchmark, and a
    # pass/fail exit status has no SKIP -- exit non-zero rather than
    # report a PASS for a measurement that never happened.
    sys.exit(0 if comm_gpu() else 1)
