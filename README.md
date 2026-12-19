# gabbro-passive

Updated 2026-12-18 16:52 MST

The device-capable tools of gabbro's passive-seismic suite: the
sibling package that holds what needs a card, with a cpu backend as
each card's reference. The CPU passive programs of the chain (the
QC chain, dispersion, picking, beam steering, tomography) are core
registry tools in [gabbro](https://github.com/gabbro-ca/gabbro);
this repository holds four tools, each with a generated manual
under [`docs/tools/`](docs/tools/index.md) and a spec under
`docs/specs/`:

- `xcorr`, the ambient-noise correlator, stacked over windows, with
  rotation, per-window normalization and a lag axis (cpu and
  multi-gpu cuda backends; `docs/specs/xcorr-v1.md`);
- `hvsr`, the multitaper H/V spectral ratio per receiver (cpu and
  cuda; `docs/specs/hvsr-v1.md`);
- `ellipticity`, Rayleigh-wave H/V from the correlator's rotated
  blocks (cpu; `docs/specs/xcorr-v1.md` sect. 8);
- `arraybeam`, plane-wave and point-source beams from the
  cross-spectral matrix, Bartlett and Capon, whole-array and local
  over subarrays, with a pair-distance limit (cpu and cuda;
  `docs/specs/array-beams-v1.md`; the core's ADR 0068 on why
  it is a sibling of `gbbeamsteer` rather than a change to it).

Five reproducible flows under [`examples/`](examples/README.md)
run them end to end on synthetic data of known answer, the WA DNR
nine-component chain among them. The layout is ADR 0014 (the
three-sibling layout), ADR 0015 (the passive-first phase split), and
ADR 0016 (the package family), all in the core repository's
`docs/adr/`.

## Building

The build needs a C compiler, make, git, python 3 (the registry
check and the tests; numpy for the tests' references), and a
checkout of the core at the pin `meta/CORE_PIN` names. The pin file
is one line, the tag and the full sha it resolves to, so read both:

```sh
read -r tag sha < meta/CORE_PIN                 # the pin's tag and its sha
git clone https://github.com/gabbro-ca/gabbro.git ../gabbro
git -C ../gabbro checkout "$tag"                # the core at the pin
make core-pin CORE=../gabbro                    # the checkout is at the pin's sha
make CORE=../gabbro WERROR=1                    # gbxcorr, gbhvsr, gbellipticity, gbarraybeam in build/
make test CORE=../gabbro                        # the anchors and the ci contract
```

`make` with no `CORE=`, or one that is not a core checkout, stops
with "set CORE=<core checkout>". `make examples CORE=...` runs
every manual's examples (building the core's own tools first),
`make exampleflows CORE=...` the flows under `examples/`, and
`make agreement CORE=...` the cuda build and the cpu/gpu agreement
gate. The cuda build (`make GB_WITH_CUDA=1 CORE=...`, into
`build-cuda/`) needs g++ (or another C++ compiler) beside nvcc,
for nvcc's host side. It holds a cubin for each architecture in
`CUDA_ARCH` (default `70 75 80`: the V100, the development card,
the A100) and the PTX of the highest (`CUDA_PTX`), which the driver
compiles at load for a newer card such as the H100. `NVCCFLAGS=`
adds to nvcc's flags, and `CUDA_LIBDIR=` names the runtime's library
directory when it is not `$CUDA_HOME/lib64` (a conda or pixi
toolkit has `lib`). The Makefile's header lists every target.
Once the repository is public, `scripts/gpu_nightly.sh` runs the
agreement gate each night on the maintainer's machine with a card
and posts the result on main as the commit status "gpu agreement";
its header has the one-time setup.

The python package (`pip install -e .`, python 3.11 or newer) is a
stub: it carries the version and nothing else, and its binaries
come from `make`. Its one dependency is the core at the pinned sha,
over git, until the core publishes a wheel.

## How this repo relates to the core

- **The core is pinned**, at the tag named in `meta/CORE_PIN`, both
  as the python dependency in `pyproject.toml` (at the pinned sha)
  and as the checkout this repo's ci runs gates from. The file is
  one line, the tag and the full sha it resolves to
  (`pin-YYYY-MM-DD <sha>`, or a release's tag, `v0.1.0 <sha>`): ci
  checks out the sha, every job that does prints it, and `make
  core-pin` fails the job, naming both shas, when the tag resolves
  elsewhere. The pin is bumped deliberately, never floated. It
  becomes a released-wheel dependency the day the core first
  publishes.
- **The core is the tooling's single home.** No script in this tree
  is a copy of a core script; ci checks out the core at the pin into
  `build-core/` and runs the core's gates against this tree with
  their `--root` argument.
- **The device story binds here** (core
  `docs/design/gpu-device-story.md`): every device-capable tool has
  a cpu backend as its reference, `device=auto` falls back with one
  stderr notice, a silent fallback is a bug, and the cpu/gpu
  agreement gate runs wherever a card exists. A card the build holds
  no kernel image for counts as no card: `device=auto` falls back
  naming it and the `CUDA_ARCH` to rebuild with, and `device=cuda`
  refuses before any output.

## Clean room

The core's `CLEANROOM.md` binds this repository identically: no
Madagascar source is read or fetched, algorithms come from the
published literature, every source file carries SPDX and Provenance
headers, and every commit is DCO-signed. The provenance record for
the passive suite's algorithms is the core's
`docs/design/cwp-cteam-audit.md`; the `Algorithm:` lines pinned
there are used verbatim.

## License

Apache-2.0 for code (`LICENSE`), CC-BY-4.0 for documentation
(`LICENSE-docs`), the same split as the core. The copyright holders
are named in `AUTHORS`.
