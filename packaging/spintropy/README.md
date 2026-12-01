# spintropy

[Spintropy](https://github.com/angusRobertson/spintropy) is a Python
translation of the MATLAB [Spinach](https://spindynamics.org) spin dynamics
library — NMR, ESR/EPR, MRI, DNP, quantum optimal control.

This distribution is a **metapackage**: it carries no code or data of its own.
It installs two distributions, each pinned to the same version as this one:

- `spintropy-lite`, the library, which is everything you need to simulate
  something new;
- `spintropy-demodata`, the demonstration data the examples read: spin systems
  and structures, Gaussian output, recorded spectra and MD trajectories.

```bash
pip install spintropy          # the library and every data group
pip install 'spintropy[gpu]'   # ... plus cupy and the CUDA 12 runtime wheels
pip install spintropy-lite     # the library only, about 10 MiB
```

Either way the import name is `spintropy`. The extras are those of
`spintropy-lite`, passed through: `gpu` adds CuPy and the CUDA 12 runtime
wheels, and `dev` the development tools (pytest, pytest-cov, ruff, mypy and
beartype).

The library is documented in the README of its repository,
<https://github.com/angusRobertson/spintropy>, and `packaging/README.md` there
explains why Spintropy ships as these distributions.

Some data carries its own upstream licence and copyright notice; those notices
travel with the files. Everything else is MIT, matching Spintropy.
