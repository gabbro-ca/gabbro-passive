# Prompt: array beams for irregular arrays (local beams, cross-spectral input, point sources)

Updated 2026-10-14 23:58 MDT

Written by a Claude Code session working on the Kilauea 2023 nodal array (Aaron Girard's project), for a NEW session to carry out in this repository. Nothing here is a ruling; the maintainer approves the spec before any code.

## 0. Clean-room disclosure (read first)

The session that wrote this prompt opened the first 80 lines of `~/CWP_CTEAM/agirard/Mbeamsteer_cpu.c` (its licence header and variable declarations) on 2026-10-14 before seeing that the core's `docs/design/cwp-cteam-audit.md` lists it as a flagged file that is never opened. Nothing from that file is in this prompt: every requirement below comes from the Kilauea use case, the core's own `docs/tools/beamsteer.md` and ADR 0056, and the published literature. The session that writes the spec and the code must not be that session, must not open any file under `~/CWP_CTEAM/` (the `Mbeamsteer_*`, `beamsteer_gpu.c` and `kernelbeamsteer.cu` files included), and must follow `CLEANROOM.md` and the core's `CLEANROOM.md` in full. The maintainer should record this disclosure where the core records provenance events.

## 1. What exists

The core's `gbbeamsteer` (`docs/tools/beamsteer.md`, ADR 0056, Cole 1995): the plane-wave dip spectrum of each time window over a Cartesian slowness grid, semblance normalised, frequency band summed, one reference point (the centroid or a receiver), all receivers of the input used together, output px by py by window. The slowness convention (p along propagation, backazimuth p reversed, drawn by the plot layer) is pinned by ADR 0056 and is not to be changed.

## 2. What the Kilauea work needs that it does not do

The 1812-node array at Kīlauea (irregular geometry, about 12 by 12 km, station spacing 50 to 500 m, station-hours dropped by a quality mask) needs a picture of where the ambient noise comes from in each 4-hour window, in two bands (0.3 to 0.8 Hz, ocean microseism; 1.2 to 2.4 Hz, a persistent source in the caldera plus energy from the south). The analysis prototype (outside gabbro, `~/Kilauea_ant/Kilauea_ambient/REV2/c25_srcmovie/srcmovie_compute.py`, written from the literature) showed the missing pieces:

1. **Cross-spectral input.** Form the beam from the cross-spectral density matrix (CSDM) stacked over segments and hours, with phase-only (spectrally whitened) or amplitude-preserving options, so that dead station-hours drop out of the average exactly (pairwise live counts) instead of entering as zero traces. Time-domain or per-window input (as `gbbeamsteer` takes now) remains supported.
2. **Local beams (subarrays).** Beams at many reference points, each using only the receivers within a radius (or the k nearest), so that the output is a field of local slowness vectors over the array: drawn as arrows on a map, they show converging energy (a local source) against parallel arrivals (a distant one).
3. **Pair-distance limit.** Only receiver pairs closer than a given separation enter the CSDM beam (the coherent pairs at the band's wavelengths); this suppresses spatial aliasing and incoherent long baselines.
4. **Point-source (near-field) beams.** Bartlett matched-field power on a grid of source positions with a phase-velocity law c(f) (cylindrical wavefronts), autos excluded, normalised to the number of pairs; and as an option the Capon (minimum variance) estimator for both plane-wave and point-source beams.
5. **Outputs for plotting.** For each window: the slowness-plane panel (as now); per reference point the peak slowness vector, apparent velocity, backazimuth (by ADR 0056's conversion) and peak power; the point-source power map. The polar picture and the arrows remain the plot layer's.

## 3. Task for the new session

1. Read `CLEANROOM.md`, the core's `CLEANROOM.md` at the pin in `meta/CORE_PIN`, `CONTRIBUTING.md`, the core's `docs/tools/beamsteer.md`, ADR 0056, `docs/specs/surface-wave-v1.md` sect. 4 and 9 (in the core), and this repository's `docs/specs/xcorr-v1.md` for the house style of a spec.
2. Write a spec, `docs/specs/array-beams-v1.md`, for the five items above, as an extension of `gbbeamsteer` or as a sibling tool in this repository (the spec argues which, with the ADR it would need). Every equation from a cited source; the sources verified (author, year, title, journal, DOI) before they are cited. Candidates to check, not to cite unverified: Capon (1969, Proc. IEEE), Lacoss, Kelly and Toksöz (1969, Geophysics), Rost and Thomas (2002, Rev. Geophys.), Bucker (1976, JASA) for matched-field processing, Baggeroer, Kuperman and Mikhalevsky (1993, IEEE J. Oceanic Eng.), Corciulo, Roux, Campillo and Dubucq (2012, Geophysics) for matched-field location of noise sources, Gal and others (2014, GJI) on array processing of ambient noise.
3. Define the conventions in equations (time shift sign, Fourier sign, CSDM orientation, slowness along propagation as ADR 0056 pins it), the normalisations (semblance, Bartlett to the number of pairs, Capon), the treatment of missing traces, and the parameters with defaults (band, segment length, whitening, pair-distance limit, reference-point grid and radius, slowness grid, source grid and c(f)).
4. Specify the tests on synthetic data only (fixtures synthetic, never the maintainer's data): a plane wave recovered at its slowness and backazimuth on an irregular array with 20 per cent of traces missing; two plane waves from different backazimuths resolved by Capon and smeared by Bartlett as theory says; a point source recovered within one grid step by the matched-field beam; local beams that converge on a point source placed inside the array and stay parallel for a distant plane wave; the 180-degree hazard closed by a test, as ADR 0056 requires.
5. Stop after the spec and its list of open decisions; no code until the maintainer approves it.

## 4. Rules

Clean-room as in section 0. No em-dashes; no emojis; snake_case; no hardcoded paths; DCO sign-off on any commit, and no commit without the maintainer's go. Stay within this task; list anything outside it in one line at the end.

## 5. Ruling, 2026-10-14 23:58 MDT

The maintainer: a new tool in gabbro-passive (cpu reference and cuda backend), not an extension of `gbbeamsteer`, which is not changed. The grounds are recorded in the core's ADR 0068 (`docs/adr/0068-array-beams-sibling-tool.md`); the spec cites it rather than re-arguing the placement, and proposes the tool's name. The new tool's plane-wave Bartlett beam, all receivers, no pair limit, amplitude preserved, is to match `gbbeamsteer` up to the auto-exclusion normalisation, held by a synthetic agreement test. The disclosure in sect. 0 is not recorded: the sessions are separate, and the method is Cole's and cited.
