"""
Tests tensor, vector, distribution, and relaxation utilities. Syntax:

    test_tensor_vector_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks Hermite splines, skew-normal density in the normal
limit, Fokker-Planck vector reshaping helpers, correlation-function
coefficients, tensor isotope-shift helpers, and small spin-system
tensor extractors.

Translated from test_tensor_vector_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import (
    corrfun,
    fpl2phan,
    fpl2rho,
    get_coupling,
    gtensorof,
    herm_spline,
    marange,
    offsetof,
    phan2fpl,
    shift_iso,
    snormpdf,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_tensor_vector_suite():
    """Tensor and vector utility helpers must match exact small analytical cases."""

    # Check cubic Hermite interpolation on an exactly representable parabola
    spline_grid = np.linspace(0, 1, 6)
    spline_obs = herm_spline(0, 0, 1, 2, spline_grid)
    spline_ref = spline_grid**2
    test_close(
        'herm_spline quadratic reproduction',
        spline_obs,
        spline_ref,
        1e-15,
        1e-15,
        'endpoint values and derivatives for x^2 reproduce the quadratic exactly',
    )

    # Check skew normal density in the zero-skew normal-distribution limit
    pdf_grid = marange(-2, 1, 2)
    pdf_obs = snormpdf(pdf_grid, 1, 2, 0)
    pdf_ref = np.exp(-0.5 * ((pdf_grid - 1) / 2) ** 2) / (2 * np.sqrt(2 * np.pi))
    test_close(
        'snormpdf zero-skew normal limit',
        pdf_obs,
        pdf_ref,
        1e-14,
        1e-14,
        'Azzalini skew normal with alpha=0 is the ordinary normal density',
    )

    # Check phantom-to-Fokker-Planck state embedding
    spin_state = np.array([[1], [2]])
    phantom = np.array([[1, 3], [2, 4]])
    fpl_obs = phan2fpl(phantom, spin_state)
    fpl_ref = np.kron(phantom.ravel(order='F').reshape(-1, 1), spin_state)
    test_close(
        'phan2fpl Kronecker embedding',
        fpl_obs,
        fpl_ref,
        1e-15,
        1e-15,
        'a spatial phantom is embedded by a Kronecker product with the spin state',
    )

    # Check painted-image extraction from a Fokker-Planck vector
    paint_obs = fpl2phan(fpl_obs, np.array([[1], [0]]), [2, 2])
    test_close(
        'fpl2phan observable projection',
        paint_obs,
        phantom,
        1e-15,
        1e-15,
        'a coil selecting the first spin component recovers the original phantom',
    )

    # Check spatial averaging of a Fokker-Planck vector back to spin space
    rho_obs = fpl2rho(fpl_obs, [2, 2])
    rho_ref = np.mean(phantom.ravel(order='F')) * spin_state.ravel()
    test_close(
        'fpl2rho spatial average',
        rho_obs,
        rho_ref,
        1e-15,
        1e-15,
        'averaging over the spatial cells returns the mean phantom intensity times the spin state',
    )

    # Check isotropic rotational correlation coefficients and rates
    corr_system = local_corr_system()
    weights, rates, states = corrfun(corr_system, 2, 3, 3, 3, 3, extract_states=True)
    test_close(
        'corrfun isotropic weight',
        weights[0],
        np.array([1 / 5]),
        1e-15,
        1e-15,
        'for rank two isotropic diffusion the matching Wigner element has weight 1/(2n+1)',
    )
    test_close(
        'corrfun isotropic rate',
        rates[0],
        np.array([-1 / corr_system['rlx']['tau_c'][0]]),
        1e-12,
        1e-12,
        'with rank two and second-rank tau_c, the isotropic decay rate is -1/tau_c',
    )
    test_true(
        'corrfun species state mask',
        np.array_equal(states[0], np.array([True, True, True, False])),
        'state membership follows non-zero basis rows in the requested chemical species',
    )

    # Check tensor isotropic-shift replacement without changing anisotropy
    orig_tensor = np.diag([1, 2, 6])
    shifted = shift_iso([orig_tensor], 0, 5)
    orig_aniso = orig_tensor - np.eye(3) * np.trace(orig_tensor) / 3
    shift_aniso = shifted[0] - np.eye(3) * np.trace(shifted[0]) / 3
    test_close(
        'shift_iso isotropic part',
        np.trace(shifted[0]) / 3,
        5,
        1e-13,
        1e-13,
        'the requested isotropic tensor component is inserted exactly',
    )
    test_close(
        'shift_iso anisotropy preservation',
        shift_aniso,
        orig_aniso,
        1e-13,
        1e-13,
        'replacing the isotropic part preserves the rank-two anisotropy',
    )

    # Check direct coupling tensor extraction from both storage directions
    spin_system = local_tensor_system()
    spin_system['inter']['coupling'] = {}
    spin_system['inter']['coupling']['matrix'] = [[None, None], [None, None]]
    spin_system['inter']['coupling']['matrix'][0][1] = np.diag([1, 2, 3])
    spin_system['inter']['coupling']['matrix'][1][0] = np.diag([4, 5, 6])
    test_close(
        'get_coupling bidirectional sum',
        get_coupling(spin_system, 0, 1),
        np.diag([5, 7, 9]),
        1e-15,
        1e-15,
        'coupling tensors stored in both spin orders are summed on extraction',
    )

    # Check g-tensor conversion from Zeeman interaction scaling
    spin_system['inter']['zeeman'] = {}
    spin_system['inter']['zeeman']['ddscal'] = [4 * np.eye(3)]
    spin_system['inter']['gammas'] = [2]
    spin_system['tols']['hbar'] = 3
    spin_system['tols']['muB'] = 6
    test_close(
        'gtensorof scaling conversion',
        gtensorof(spin_system, 0),
        -4 * np.eye(3),
        1e-15,
        1e-15,
        'the g-tensor follows -ddscal*gamma*hbar/muB',
    )

    # Check isotropic Zeeman offset extraction in Hz
    spin_system['inter']['zeeman']['matrix'] = [2 * np.pi * 20 * np.eye(3)]
    spin_system['inter']['basefrqs'] = [2 * np.pi * 15]
    test_close(
        'offsetof isotropic shift',
        offsetof(spin_system, 0),
        -5,
        1e-14,
        1e-14,
        'the isotropic offset is the negative residual angular frequency divided by 2*pi',
    )


# Minimal spin_system for corrfun
def local_corr_system():
    """Minimal spin_system for corrfun."""

    spin_system: dict = {'bas': {}, 'chem': {}, 'rlx': {}}
    spin_system['bas']['formalism'] = 'sphten-liouv'
    spin_system['bas']['basis'] = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    spin_system['chem']['parts'] = [list(range(2))]
    spin_system['rlx']['tau_c'] = [2e-9]

    return spin_system


# Minimal spin_system for tensor extractors
def local_tensor_system():
    """Minimal spin_system for tensor extractors."""

    spin_system: dict = {'comp': {}}
    spin_system['comp']['nspins'] = 2
    spin_system['comp']['isotopes'] = ['1H', '13C']
    spin_system['inter'] = {}
    spin_system['tols'] = {}

    return spin_system
