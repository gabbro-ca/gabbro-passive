# gabbro-passive

Updated 2026-09-26 10:51 MDT

GPU kernels for the passive-seismic suite: the sibling package that
holds what needs a card. The CPU passive programs (the QC chain,
cross-correlation, dispersion, HVSR, beam steering, tomography) are
core registry tools in [gabbro](https://github.com/gabbro-ca/gabbro);
this repository holds their CUDA backends and the kernels with no
cpu-sized shape, starting with the multi-gpu ambient-noise
correlator.

Scaffolded 2026-09-14 at the opening of phase 7, per ADR 0014 (the
three-sibling layout), ADR 0015 (the passive-first phase split), and
ADR 0016 (the package family), all in the core repository's
`docs/adr/`.

## How this repo relates to the core

- **The core is pinned**, at the tag named in `meta/CORE_PIN`, both
  as the python dependency in `pyproject.toml` and as the checkout
  this repo's ci runs gates from. The file is one line, the tag and
  the full sha it resolves to (`pin-YYYY-MM-DD <sha>`): ci checks out
  the sha, every job that does prints it, and `make core-pin` fails
  the job, naming both shas, when the tag resolves elsewhere. The pin
  is bumped deliberately, never floated. It becomes a released-wheel
  dependency the day the core first publishes.
- **The core is the tooling's single home.** No script in this tree
  is a copy of a core script; ci checks out the core at the pin into
  `build-core/` and runs the core's gates against this tree with
  their `--root` argument.
- **The device story binds here** (core
  `docs/design/gpu-device-story.md`): every device-capable tool has
  a cpu backend as its reference, `device=auto` falls back with one
  stderr notice, a silent fallback is a bug, and the cpu/gpu
  agreement gate runs wherever a card exists.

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
(`LICENSE-docs`), the same split as the core.
