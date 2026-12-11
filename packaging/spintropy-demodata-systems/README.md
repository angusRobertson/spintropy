# spintropy-demodata-systems

Demonstration data for [Spintropy](https://pypi.org/project/spintropy/):
spin systems, molecular structures, MRI phantoms and reference tables — the `mat`, `txt`, `pdb`, `magres`, `bmrb`, `csa`, `xml` and `phantoms` groups.

This distribution carries **data only**. It installs into
`spintropy/demodata/`, where `spintropy.demodata.demodata_path()` finds it,
and it is useless on its own — install `spintropy` to get the library and
every data group together:

```bash
pip install spintropy          # library + all demonstration data
pip install spintropy-lite     # library only, 10 MiB
```

Nothing here is integral to the library. It exists so that the examples
which read recorded or computed data can run, and it is packaged separately so
that a user who wants to simulate something new does not download it.

The data is split across four distributions because no file on PyPI may exceed
100 MiB. See `packaging/README.md` in the repository for the full rationale.

Some data carries its own upstream licence and copyright notice; those notices
travel with the files. Everything else is MIT, matching Spintropy.
