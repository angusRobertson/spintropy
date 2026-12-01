# spintropy-demodata

Demonstration data for [Spintropy](https://pypi.org/project/spintropy/): the
four data distributions, under one name.

This distribution is a **metapackage**: it carries no code or data of its own.
It installs the four data distributions, each pinned to the same version as
this one:

- `spintropy-demodata-systems` — spin systems, molecular structures, MRI
  phantoms and reference tables
- `spintropy-demodata-gaussian` — Gaussian 09/16 output files
- `spintropy-demodata-spectra` — recorded experimental spectra
- `spintropy-demodata-trajectories` — molecular-dynamics trajectories and
  spatial spin densities

Their data installs into `spintropy/demodata/`, where
`spintropy.demodata.demodata_path()` finds it. That accessor is part of the
library, so the data is useless on its own — install `spintropy` to get the
library and every data group together:

```bash
pip install spintropy             # the library and every data group
pip install spintropy-demodata    # every data group, no library
pip install spintropy-lite        # the library only, about 10 MiB
```

The data exists so that the examples which read recorded or computed data can
run, and it is packaged apart from the library so that a user who wants to
simulate something new does not download it. It is split across four
distributions because no file on PyPI may exceed 100 MiB. See
`packaging/README.md` in the repository,
<https://github.com/angusRobertson/spintropy>, for the full rationale; the
library is documented in that repository's README.

Some data carries its own upstream licence and copyright notice; those notices
travel with the files. Everything else is MIT, matching Spintropy.
