"""
Wigner matrix element correlation function under isotropic, axial,
and rhombic rotational diffusion. Syntax:

    weights, rates, states = corrfun(spin_system, n, k, m, p, q,
                                     extract_states)

Parameters:

    spin_system - the output of create() to which rotational
                  correlation time should have been supplied.
                  For a single correlation time, the isotropic
                  rotational diffusion model is used; a vector
                  with two correlation times is assumed to be
                  correlation times for rotation around and
                  perpendicularly to the main axis respective-
                  ly); a vector with three correlation times is
                  assumed to be the correlation times for the
                  rotation around the XX, YY and ZZ direction
                  respectively of the rotational diffusion tensor.

    n,k,m,p,q  - the five indices found in the ensemble-averaged
                  Wigner function product:

                        <D{n}{k,m}(0)*D{n}{p,q}(t)'>

    extract_states - when True, the basis state membership masks
                  are extracted from the basis table by _extract_states
                  and returned; when False (the default) the third out-
                  put is None and nothing is extracted.

Outputs:

    weights     - a list (one element for each chemical species)
                  of arrays listing the weights of the exponential
                  components of the decays

    rates       - a list (one element for each chemical species)
                  of arrays listing the decay rates (negative
                  numbers) of the exponential components of the
                  decays

    states      - a list (one element for each chemical species)
                  of boolean arrays indicating which states in the
                  basis set belong to which chemical species, or
                  None when extract_states is False

Note: Wigner function indices are sorted in descending order, that is,
      k=[1 2 3 4 5] in the input represents [2 1 0 -1 -2] for n=2.

Note: second rank rotational correlation times (as per Spinach input)
      will be updated automatically if other ranks are specified.

Translated from corrfun.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=corrfun.m

"""

from __future__ import annotations

import numpy as np

from spintropy import krondelta


def corrfun(
    spin_system: dict,
    n: int,
    k: int,
    m: int,
    p: int,
    q: int,
    extract_states: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray] | None]:
    """Wigner matrix element correlation function under isotropic,
    axial, and rhombic rotational diffusion.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure.
    n : int
        Wigner function rank.
    k : int
        Wigner function index (1-based, descending order).
    m : int
        Wigner function index (1-based, descending order).
    p : int
        Wigner function index (1-based, descending order).
    q : int
        Wigner function index (1-based, descending order).
    extract_states : bool, optional
        Index the per-species basis state membership masks. Default False.

    Returns
    -------
    weights : list
        List of arrays with exponential component weights.
    rates : list
        List of arrays with decay rates (negative numbers).
    states : list or None
        List of boolean arrays for basis state membership, or None
        when extract_states is False.
    """

    # Check consistency
    _grumble(spin_system, n, k, m, p, q)

    # Number of chemical species
    n_species = len(spin_system['chem']['parts'])

    # Preallocate outputs
    weights = [None] * n_species
    rates = [None] * n_species

    # Index basis states for different chemical species
    # DIV: b6b08f67e970afe0a12f91
    states: list[np.ndarray] | None = _extract_states(spin_system) if extract_states else None

    # Loop over chemical species
    for s in range(n_species):
        # Get the correlation times for this species
        tau_c = spin_system['rlx']['tau_c'][s]

        # Select rotational diffusion model
        n_tau = len(np.atleast_1d(tau_c))

        if n_tau == 1:
            # Assume second rank correlation time is supplied
            tau_c_val = np.atleast_1d(tau_c)[0]
            D = 1.0 / (6.0 * tau_c_val)

            # Use isotropic rotational diffusion model
            weights[s] = np.array([(1.0 / (2.0 * n + 1.0)) * krondelta(k, p) * krondelta(m, q)])
            rates[s] = np.array([-n * (n + 1) * D])

        elif n_tau == 2:
            # Assume second rank correlation time is supplied
            tau_c_arr = np.atleast_1d(tau_c)
            D_ax = 1.0 / (6.0 * tau_c_arr[0])
            D_eq = 1.0 / (6.0 * tau_c_arr[1])

            # Use axial rotational diffusion model
            weights[s] = np.array([(1.0 / (2.0 * n + 1.0)) * krondelta(k, p) * krondelta(m, q)])
            rates[s] = np.array([-(n * (n + 1) * D_eq + ((n - m + 1) ** 2) * (D_ax - D_eq))])

        elif n_tau == 3:
            # Use anisotropic rotational diffusion model, only L=2 permitted
            tau_c_arr = np.atleast_1d(tau_c)
            Dxx = 1.0 / (6.0 * tau_c_arr[0])
            Dyy = 1.0 / (6.0 * tau_c_arr[1])
            Dzz = 1.0 / (6.0 * tau_c_arr[2])

            # Refuse to process degenerate cases and ranks other than 2
            D_mean = np.mean([Dxx, Dyy, Dzz])
            if abs(Dxx - Dyy) < 1e-6 * D_mean or abs(Dyy - Dzz) < 1e-6 * D_mean or abs(Dzz - Dxx) < 1e-6 * D_mean:
                raise ValueError('the three rotational correlation times must be different.')
            if n != 2:
                raise ValueError('rhombic rotational diffusion only implemented for n=2.')

            # Compute decay rates
            delta = np.sqrt(Dxx**2 + Dyy**2 + Dzz**2 - Dxx * Dyy - Dxx * Dzz - Dyy * Dzz)
            rates_s = np.zeros(5)
            rates_s[0] = -(4.0 * Dxx + Dyy + Dzz)
            rates_s[1] = -(Dxx + 4.0 * Dyy + Dzz)
            rates_s[2] = -(Dxx + Dyy + 4.0 * Dzz)
            rates_s[3] = -(2.0 * Dxx + 2.0 * Dyy + 2.0 * Dzz - 2.0 * delta)
            rates_s[4] = -(2.0 * Dxx + 2.0 * Dyy + 2.0 * Dzz + 2.0 * delta)
            rates[s] = rates_s

            # Compute coefficients
            lambda_p = np.sqrt(2.0 / 3.0) * (Dxx + Dyy - 2.0 * Dzz + 2.0 * delta) / (Dxx - Dyy)
            lambda_m = np.sqrt(2.0 / 3.0) * (Dxx + Dyy - 2.0 * Dzz - 2.0 * delta) / (Dxx - Dyy)

            # Build the 5x5 h matrix
            h = np.zeros((5, 5))
            h[0, 1] = 1.0 / np.sqrt(2.0)
            h[0, 3] = 1.0 / np.sqrt(2.0)
            h[1, 1] = -1.0 / np.sqrt(2.0)
            h[1, 3] = 1.0 / np.sqrt(2.0)
            h[2, 4] = 1.0 / np.sqrt(2.0)
            h[2, 0] = -1.0 / np.sqrt(2.0)
            h[3, 0] = 1.0 / np.sqrt(2.0 + lambda_m**2)
            h[3, 2] = lambda_m / np.sqrt(2.0 + lambda_m**2)
            h[3, 4] = 1.0 / np.sqrt(2.0 + lambda_m**2)
            h[4, 0] = 1.0 / np.sqrt(2.0 + lambda_p**2)
            h[4, 2] = lambda_p / np.sqrt(2.0 + lambda_p**2)
            h[4, 4] = 1.0 / np.sqrt(2.0 + lambda_p**2)

            # Compute weights, the indices m and q being numbered from one
            weights_s = np.zeros(5)
            for j in range(5):
                weights_s[j] = (1.0 / 5.0) * krondelta(k, p) * h[j, m - 1] * h[j, q - 1]
            weights[s] = weights_s

    return weights, rates, states


def _grumble(spin_system: dict, n: int, k: int, m: int, p: int, q: int) -> None:
    """Consistency enforcement for corrfun inputs."""
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('Redfield relaxation theory is only available for sphten-liouv formalism.')
    for idx_name, idx_val in [('n', n), ('k', k), ('m', m), ('p', p), ('q', q)]:
        if not isinstance(idx_val, (int, float, np.integer, np.floating)):
            raise ValueError('all indices must be numeric.')
        if np.iscomplex(idx_val):
            raise ValueError('all indices must be real.')
        if idx_val != int(idx_val):
            raise ValueError('all indices must be integers.')
    if not np.isreal(n) or not np.isreal(k) or not np.isreal(m) or not np.isreal(p) or not np.isreal(q):
        raise ValueError('all indices must be real.')
    if n < 0:
        raise ValueError('Wigner function rank must be greater than zero.')
    for idx_val in [k, m, p, q]:
        if idx_val > (2 * n + 1) or idx_val < 1:
            raise ValueError('k,m,p,q must be from [1,2*n+1] interval.')


def _extract_states(spin_system: dict) -> list[np.ndarray]:
    """Basis state membership masks, one boolean array per chemical species.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure.

    Returns
    -------
    list of numpy.ndarray
        One boolean array per chemical species, True at every basis state
        that involves at least one spin belonging to that species.
    """

    # A state belongs to a species if any of that species' spins is excited
    return [
        np.asarray(np.sum(spin_system['bas']['basis'][:, part], axis=1) > 0).ravel()
        for part in spin_system['chem']['parts']
    ]
