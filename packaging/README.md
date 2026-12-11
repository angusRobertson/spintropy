# The Spintropy distribution family

Seven distributions, one import name. `import spintropy` works identically
whichever of them you installed; only the *distribution* names differ, which is
ordinary on PyPI (`scikit-learn` installs `sklearn`).

```
spintropy                    metapackage -> spintropy-lite + spintropy-demodata
├── spintropy-lite           THE CODE                                    10 MiB
└── spintropy-demodata       metapackage -> the four data distributions
    ├── ...-systems          spin systems, structures, tables            22 MiB
    ├── ...-gaussian         Gaussian 09/16 output                       20 MiB
    ├── ...-spectra          recorded experimental spectra               47 MiB
    └── ...-trajectories     MD trajectories and spatial densities       57 MiB
```

Wheel sizes as built on 2026-10-01; `scripts/build_dists.py` prints the
current ones.

```bash
pip install spintropy-lite     # simulate something new, from scratch: 10 MiB
pip install spintropy          # everything, including the example data
pip install 'spintropy[gpu]'   # ... plus cupy and the CUDA runtime wheels
```

## Why it is split this way

**The line between code and data is `demodata/`.** If a file lives there it is
read by an example, by a test, or by one of the `spintropy.etc` helpers that
build ready-made molecules and phantoms, and never by the kernel, the
experiments or the interfaces. Nothing under `demodata/` is integral to the
library, so a user who wants to simulate something new should not have to
download it — and at 146 MiB against 10 MiB, that is most of the download.

**The data is split four ways because of PyPI's 100 MiB per-file limit.**
Grouping by file *format* does not work: every `.mat` in one wheel measures
99.6 MiB, and `.mat` v7 is internally gzipped so it does not compress further.
Grouping by what the data *is* gives four wheels whose largest is 43% under the
limit, with room for the corpus to grow.

**The two metapackages exist so that no two distributions ever own the same
file.** Shipping `spintropy-lite` and `spintropy` as rival wheels that both
carry `spintropy/__init__.py` would let a user install both and get a silently
corrupted mix, and pip cannot prevent that. A metapackage carries no files at
all, so the question cannot arise.

## Layout

`spintropy-lite` is the project at the **repo root**, not here: it is the one a
developer wants from `uv pip install -e .`, and putting it here would mean the
editable install of the code came from a subdirectory.

Everything else lives in this directory, one subdirectory per distribution,
each holding its `pyproject.toml`, its README and its two licence files. The
data distributions reach back into the single `src/` tree with `force-include`
and a relative path, so the data exists **once** on disk, with no staging
copies to drift.

Each data distribution owns whole **directories**, never individual files.
That is forced: hatchling's `exclude` does not apply to force-included paths,
so "this directory minus these nine files" cannot be expressed. It is also
better — a directory boundary is a distribution boundary, which
`scripts/check_packaging.py` can verify exhaustively.

## Building and checking

```bash
.venv/bin/python scripts/check_packaging.py    # every data file claimed once
.venv/bin/python scripts/build_dists.py        # build all seven, report sizes
```

`check_packaging.py` reads the `force-include` tables here as the source of
truth and fails if any file under `src/spintropy/demodata/` is claimed by no
distribution or by more than one. It also resolves every literal
`demodata_path(...)` call in the tree and fails if one names a file that is not
there — which is what makes moving data between these groups a safe operation
rather than a hopeful one.

## Releasing

Nothing is uploaded from a workstation. The `release` workflow
(`.github/workflows/release.yml`) does it:

- **pushing a tag `v<version>`** builds all seven distributions, publishes
  them to TestPyPI, and then, only if every step so far has passed, publishes
  the same files to PyPI
- **running it by hand** (Actions → release → Run workflow) does the same and
  stops after TestPyPI, as a rehearsal

Both use **trusted publishing**: GitHub vouches for the workflow run and the
index issues a short-lived token, so no API token exists anywhere to leak.

Before it builds, the workflow checks that the tag names the family version
(`v2.13.1` for `version = "2.13.1"`) and runs `check_packaging.py --release`,
which adds one check to the routine run: no release placeholder (`OWNER-TBD`)
is left in any `pyproject.toml` value, or in the README a `pyproject.toml`
names. `build_dists.py` then refuses any wheel over PyPI's 100 MiB per-file
limit. Last, the build job installs the seven wheels it has just built into a
fresh environment, with their other requirements from PyPI, and imports the
package from there. Nothing is uploaded to either index unless all of that
passes.

**TestPyPI comes first, and PyPI needs it.** The seven uploads to TestPyPI are
one job each, and the PyPI uploads start only when all seven have succeeded,
so a build that TestPyPI refuses never reaches PyPI.

TestPyPI, like PyPI, never accepts the same filename twice. A file it already
holds byte for byte is skipped, so a tag can follow a rehearsal of the same
build. If TestPyPI holds this version from a different build, it refuses the
new one and the run stops before PyPI: the release then takes the next version
number.

Each index gets its uploads in dependency order: `spintropy-lite`, the four
data wheels, `spintropy-demodata`, then `spintropy`. Nobody installing
mid-upload meets a metapackage whose pinned parts are not there yet. Files the
index already has are skipped, so a run that failed halfway can simply be
re-run.

### Once, before the first release

1. On pypi.org, and again on test.pypi.org, register a trusted publisher for
   each of the seven projects, naming the repository that every
   `pyproject.toml` links to (owner `angusRobertson`, repository `spintropy`),
   the workflow `release.yml`, and an environment of that project's own:
   `pypi-<project>`, as in `pypi-spintropy-lite` (`testpypi-<project>` on
   TestPyPI). For a project that does not exist yet this is a *pending*
   publisher, and the index accepts only one of those per repository, workflow
   and environment, which is why the seven do not share one.

   ```
   spintropy-lite               spintropy-demodata
   spintropy-demodata-systems   spintropy-demodata-gaussian
   spintropy-demodata-spectra   spintropy-demodata-trajectories
   spintropy
   ```

   **A pending publisher does not reserve the name.** If someone else
   registers it first, the pending publisher is invalidated. Only the first
   upload claims a name.

2. GitHub creates each environment the first time the workflow names it. To put
   a manual approval between the TestPyPI uploads and the PyPI ones, create
   `pypi-spintropy-lite`, the first PyPI upload to run, in the repository's
   settings beforehand and make yourself its required reviewer.

### Each release

1. Set the same `version` in all seven `pyproject.toml` files, including the
   `==` pins in the two metapackages. `check_packaging.py` fails while any of
   them disagrees.
2. Tag and push: `git tag v2.13.1 && git push origin v2.13.1`. The run goes to
   TestPyPI first and to PyPI only after it, so a separate rehearsal is no
   longer a step. To see a build on TestPyPI without releasing it, run the
   workflow by hand, from the commit the tag will name, and install from there:

   ```bash
   pip install --index-url https://test.pypi.org/simple/ \
       --extra-index-url https://pypi.org/simple/ spintropy
   ```

**A version cannot be taken back.** PyPI never accepts the same filename
twice, even after a file or the whole project is deleted. A broken `2.13.1` is
followed by a new version, never by a corrected `2.13.1`.
