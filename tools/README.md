# Tools

Updated 2026-11-16 20:38 MST

One directory per tool, each with a `tool.toml`, the same registry
pattern as the core (core PLAN.md sect. 5.1): the toml is the single
source of truth and the core's `scripts/codegen.py` generates the
rest (`make gen CORE=<core>` writes it, `make check CORE=<core>`
holds the committed files to it). A device-capable tool declares its
`[device]` table per the core's `docs/design/gpu-device-story.md`,
keeps one shared numerical core with a cpu backend as the reference,
and gates cpu/gpu agreement in ci.

Five tools live here, each with a generated manual under
[`docs/tools/`](../docs/tools/index.md) (`gbxcorr --help` prints the
usage, `gbpassive doc xcorr` the whole manual, references included):

| tool | what it does | backends | spec | what the tests hold it to |
|---|---|---|---|---|
| `xcorr` | the ambient-noise correlator: windowed spectra cross-correlated between stations and stacked, with rotation to R and T, per-window normalization, and a lag axis | cpu, cuda | `docs/specs/xcorr-v1.md` | the anchors A1 to A7 of the spec against numpy references, A7 the cpu/gpu agreement gate |
| `ellipticity` | Rayleigh-wave H/V from xcorr's rotated ZR, RZ and ZZ blocks | cpu | `docs/specs/xcorr-v1.md` sect. 8 | the anchors E1 and E2 |
| `hvsr` | the multitaper H/V spectral ratio per receiver, with STA/LTA window rejection and Konno-Ohmachi smoothing | cpu, cuda | `docs/specs/hvsr-v1.md` | the anchors H1 to H5, H5 the cpu/gpu agreement gate |
| `arraybeam` | plane-wave and point-source beams from the cross-spectral matrix: Bartlett and Capon, local beams over subarrays, a pair-distance limit, peaks per reference point | cpu, cuda | `docs/specs/array-beams-v1.md` | the anchors B1 to B8, B1 the identity with the core's beamsteer, B8 the cpu/gpu agreement gate |
| `fjdisp` | frequency-Bessel dispersion panels per master on a scattered cloud, the adjoint, damped least squares or the group-sparse Cauchy solve, with steering products and the alias and aperture limits; a translation of Shragge's fjdisp (MIT) | cpu, cuda | `docs/specs/fjdisp-v1.md` | the anchors F1 to F8: numpy's construction, two modes and a Rayleigh-Love tensor of known dispersion, a lattice's limits, F8 the cpu/gpu agreement gate |

Building them needs a core checkout at the pin (`README.md`,
Building). A tool with two backends takes `device=`: `auto` (the
default) runs the card when one is usable and otherwise the cpu
with one stderr notice, `cuda` refuses without a card, `cpu` forces
the cpu path; a build without `GB_WITH_CUDA=1` is the cpu build
exactly. The cpu backend is the reference, and where a card is
present the agreement gate (`make agreement`) holds the two
backends to one part in ten thousand on the four tools that have two. Every
`tool.toml` example runs in ci and prints what it says it prints
(`make examples`), and the core's review fixtures hold each tool to
an analytic answer (`make fixtures`).
