# Spintropy

A Python translation of the MATLAB [Spinach](https://spindynamics.org) spin
dynamics library — NMR, ESR/EPR, MRI, DNP, quantum optimal control.

## Install

```bash
pip install spintropy-lite     # the library: ~10 MiB
pip install spintropy          # the library and every data group
pip install 'spintropy[gpu]'   # ... plus cupy and the CUDA 12 runtime wheels
```

`spintropy-lite` is everything you need to simulate something new. The extra in
`spintropy` is the demonstration data — recorded spectra, Gaussian output, MD
trajectories — read by 182 of the examples, by tests and by two
`spintropy.etc` helpers that build ready-made molecules and phantoms. It is
split across four distributions because no file on PyPI may exceed 100 MiB; see
[`packaging/README.md`](packaging/README.md).

Ask for a data file from a distribution that is not installed and you are told
which distribution ships it, not given a `FileNotFoundError` from somewhere
inside scipy.

**There are no system packages to install.** Not a TeX distribution, not
ghostscript, nothing. Every dependency is a Python wheel and comes with the
install.

## Requirements

Python **3.11 or later**. Runtime dependencies install automatically: `numpy`,
`scipy`, `matplotlib`, `scikit-image`, `py-ubjson`, `h5py`, `pandas`,
`openpyxl`, `threadpoolctl`, `jaxtyping`.

GPU support is an opt-in extra so that a CPU-only environment resolves without
a CUDA toolkit. Every `cupy` import in the tree is GPU-guarded.

## Usage

Every public function, class and `UPPER_CASE` constant is reachable from the
top-level package:

```python
from spintropy import assume, basis, create, liquid
```

The deep form (`from spintropy.kernel.create import create`) still works; it is
simply longer. Names resolve lazily on first access, so `import spintropy`
stays cheap.

A minimal spin system, with its basis:

```python
from spintropy import basis, create

sys = {'magnet': 14.1, 'isotopes': ['1H', '1H']}
inter = {
    'zeeman': {'scalar': [1.0, 3.0]},
    'coupling': {'scalar': [[None, 7.0], [None, None]]},
}
spin_system = create(sys, inter)
spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
```

The `src/spintropy/examples/` tree holds 770 worked examples, one per MATLAB
original, covering liquid- and solid-state NMR, EPR, DNP, MRI, optimal control,
singlet states and more. Upstream Spinach has since withdrawn one of those
originals.

### Coming from MATLAB: return values are fixed, not counted

MATLAB functions branch on `nargout`, computing more or less depending on how
many outputs the caller asked for. Python has no equivalent, and faking one
would mean a function whose cost you cannot read at the call site.

So every Spintropy function returns a **fixed number of values**, and anything
expensive that is only sometimes wanted sits behind an explicit boolean:

```python
# The rotational decomposition is NOT built -- the common case, and the default
H, _ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'))

# ... and this is how you ask for it
H, Hg = hamiltonian(assume(spin_system, 'labframe', 'zeeman'), compute_aniso=True)
```

The default is whichever answer most callers want; where that is "do less", the
flag is off. The development tooling checks the fixed-arity property across
every function in the package, so it is a guarantee rather than a convention.

### Demonstration data

Data is reached through one accessor, never by a path relative to the calling
module:

```python
from spintropy.demodata import demodata_path

props = gparse(demodata_path('gaussian', 'standard_systems', 'sucrose.log'))
```

### Where Spintropy writes

Cached propagators, Hamiltonians and product tables go to the per-user cache
directory — `~/.cache/spintropy` on Linux, `~/Library/Caches/spintropy` on
macOS, `%LOCALAPPDATA%\spintropy\Cache` on Windows — never into the installed
package.

```bash
SPINTROPY_CACHE=/fast/local/disk        # override for a user or a job
spintropy-wipe-cache                    # clear it
```

`sys['scratch']` still overrides per call, exactly as in MATLAB, and takes
precedence over both.

## Plot text

Spintropy renders plot text with matplotlib's built-in **mathtext**, which
needs no TeX installation. MATLAB's Text Properties documentation says that
`'Interpreter','latex'` supports most standard LaTeX math mode commands, a
subset of LaTeX, so this is the faithful equivalent rather than a compromise.

For Computer Modern maths, set `matplotlib.rcParams['mathtext.fontset'] = 'cm'`
— matplotlib bundles those fonts, so it still costs no installation.

## Relationship to MATLAB Spinach

The port is 1:1 by design: `kernel/create.m` becomes `kernel/create.py`, one
function per file, same basename. Each module's docstring names the authors of
the MATLAB function it was translated from.

**Coverage is complete: 1681 MATLAB sources, 0 unported.** That is a statement
about coverage and nothing more — every `.m` in scope has a Python counterpart
at its mirrored path, and an inventory check fails if one does not.

**It is not a statement that the two agree.** Agreement is a separate, harder
question, measured by running both implementations across the example corpus
and comparing declared outputs in graded bands. That measurement is in
progress and is not finished. Bit-identical agreement is not achievable in any
case — different BLAS, different `expm`, different summation order — so no
column will ever claim it.

Where it stands is published beside this file, generated from the validation
tables rather than written by hand:

- [`EXPERIMENTS_PARITY.md`](EXPERIMENTS_PARITY.md) — every example: whether it
  has run in each language, and how closely the outputs agree where both have
  been compared
- [`PHYSICS_PARITY.md`](PHYSICS_PARITY.md) — MATLAB Spinach's own test suite,
  translated and run side by side with the originals
- [`TEST_SUITE.md`](TEST_SUITE.md) — the Python unit tests, by subpackage

Treat this release as what it is: a complete translation whose numerical
agreement with MATLAB Spinach is still being established, example by example.

## Licence

MIT — see [`LICENSE`](LICENSE).

Spintropy is a derivative work of MATLAB Spinach, which is MIT-licensed,
Copyright (c) 2005-2025 Ilya Kuprov. That licence permits relicensing and
requires its notice to travel with the code; it is retained in full in
[`LICENSE.spinach`](LICENSE.spinach), together with attribution, the citation
for the Spinach paper, and the third-party notices covering demonstration data
that carries its own terms.

If you use Spintropy in published work, cite Spinach:

> H.J. Hogben, M. Krzystyniak, G.T.P. Charnock, P.J. Hore, I. Kuprov,
> "Spinach — a software library for simulation of spin dynamics in large spin
> systems", *Journal of Magnetic Resonance* **208** (2011) 179–194.
> [doi:10.1016/j.jmr.2010.11.008](https://doi.org/10.1016/j.jmr.2010.11.008)
