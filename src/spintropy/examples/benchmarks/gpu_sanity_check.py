"""
Quick sanity check for CuPy + NVIDIA GPU availability.

Run this script to verify that:

  1. CuPy can be imported
  2. A CUDA device is visible
  3. Host-to-device and device-to-host transfers work
  4. Basic arithmetic on the GPU works
  5. The required CUDA libraries (cuRAND, cuBLAS, cuSOLVER,
     cuSPARSE) load

Syntax:

    ok = gpu_sanity_check()

Parameters:

    none

Outputs:

    ok  - True when every check passes, False at
          the first check that fails; run as a
          script, it exits with status 0 or 1

Usage:

    python gpu_sanity_check.py

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import sys


def gpu_sanity_check():
    """Run a quick GPU sanity check."""

    # Step 1: import CuPy
    print('1. Importing CuPy...', end=' ')
    try:
        import cupy as cp
    except ImportError as e:
        print(f'FAIL\n   CuPy not installed: {e}')
        return False
    print(f'OK (CuPy {cp.__version__})')

    # Step 2: detect GPU
    print('2. Detecting CUDA device...', end=' ')
    try:
        n_devices = cp.cuda.runtime.getDeviceCount()
        if n_devices == 0:
            print('FAIL\n   No CUDA devices found.')
            return False
        device = cp.cuda.Device(0)
        device.use()
        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props['name'].decode() if isinstance(props['name'], bytes) else props['name']
        mem_gb = props['totalGlobalMem'] / 1e9
        print(f'OK ({n_devices} device(s): {name}, {mem_gb:.1f} GB)')
    except Exception as e:
        print(f'FAIL\n   {e}')
        return False

    # Step 3: host-to-device transfer
    print('3. Host -> GPU transfer...', end=' ')
    try:
        import numpy as np

        host = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        gpu = cp.asarray(host)
        cp.cuda.Stream.null.synchronize()
        print('OK')
    except Exception as e:
        print(f'FAIL\n   {e}')
        return False

    # Step 4: GPU arithmetic
    print('4. GPU arithmetic (a + b)...', end=' ')
    try:
        result = gpu + gpu
        cp.cuda.Stream.null.synchronize()
        expected = np.array([2.0, 4.0, 6.0])
        assert cp.allclose(result, cp.asarray(expected)), 'Wrong result'
        print('OK')
    except Exception as e:
        print(f'FAIL\n   {e}')
        return False

    # Step 5: device-to-host transfer
    print('5. GPU -> Host transfer...', end=' ')
    try:
        back = cp.asnumpy(result)
        assert np.allclose(back, expected), 'Wrong result after gather'
        print('OK')
    except Exception as e:
        print(f'FAIL\n   {e}')
        return False

    # Step 6: cuBLAS (matrix multiply)
    print('6. cuBLAS (matrix multiply)...', end=' ')
    try:
        a = cp.eye(3, dtype=cp.float64)
        b = cp.ones((3, 3), dtype=cp.float64)
        c = a @ b
        cp.cuda.Stream.null.synchronize()
        assert cp.allclose(c, b), 'Wrong result'
        print('OK')
    except Exception as e:
        print(f'FAIL\n   {e}')
        return False

    # Step 7: cuRAND (random number generation)
    print('7. cuRAND (random numbers)...', end=' ')
    try:
        r = cp.random.randn(10)
        cp.cuda.Stream.null.synchronize()
        assert r.shape == (10,), 'Wrong shape'
        print('OK')
    except Exception as e:
        print(f'FAIL\n   {e}')
        return False

    # Step 8: cuSOLVER (eigenvalue decomposition)
    print('8. cuSOLVER (eigenvalues)...', end=' ')
    try:
        m = cp.array([[2.0, 1.0], [1.0, 2.0]], dtype=cp.float64)
        w, v = cp.linalg.eigh(m)
        cp.cuda.Stream.null.synchronize()
        assert cp.allclose(w, cp.array([1.0, 3.0])), 'Wrong eigenvalues'
        print('OK')
    except Exception as e:
        print(f'FAIL\n   {e}')
        return False

    # Step 9: sparse matrix support (cupyx)
    print('9. cuSPARSE (sparse matrix)...', end=' ')
    try:
        import cupyx.scipy.sparse as cpsp
        import scipy.sparse as sps

        s = sps.eye(4, format='csr', dtype=np.float64)
        sg = cpsp.csr_matrix(s)
        d = sg.toarray()
        cp.cuda.Stream.null.synchronize()
        assert cp.allclose(d, cp.eye(4)), 'Wrong result'
        print('OK')
    except Exception as e:
        print(f'FAIL\n   {e}')
        return False

    # Done
    print('\nAll checks passed. GPU is ready.')
    return True


if __name__ == '__main__':
    ok = gpu_sanity_check()
    sys.exit(0 if ok else 1)
