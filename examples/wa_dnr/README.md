# The WA DNR chain as a flow

Updated 2026-10-09 13:34 MDT

The nine-component ambient-noise chain of the WA DNR Phase I
deliverable (core `docs/design/wa-dnr-reproduction.md`), written as
one flow under the engine: `flow.py` declares it, `steps.py` holds
the three python actions (the earthquake window list from a
catalog, the complement of a survivor list, the fold-aware stack),
`wa_dnr.json` carries every parameter with the deliverable's
values, and `make_synthetic.py` writes a laptop-sized input set in
the same layout so the whole graph runs anywhere.

The raw directory holds `N.rsf`, `E.rsf`, `Z.rsf` as
`[time][window][station]` cubes, `coords.rsf` (n1 = 2, x and y in
metres, n2 = stations), and `teleseisms.csv` (columns mw, epoch,
delta_deg). The layout is the core spec `chain-tools-v1.md`
sect. 7: decimate, detrend each station's whole record, transpose
to the QC layout, select windows on Z and apply that selection to
all three, balance, spectra, the correlator, offset gathers,
symmetrized stacks, band panels, dispersion panels, SEG-Y.

```sh
python3 make_synthetic.py /tmp/wa_raw                     # or the real inputs
export WA_DNR_ROOT=/tmp/wa_raw                            # where the cubes are
export WA_DNR_CONFIG=my.json                              # optional: a copy of wa_dnr.json
gb plan --tree
WA_DNR_GPUS=0 gb run                                      # no card: the correlator falls back
gb run                                                    # a gpu node: the node's cores less two
gb run --jobs 4                                           # a laptop: one pipeline at a time
gb run --executor slurm                                   # the full run, one job per task
```

`PATH` must hold both the core build (`gbwindow`, `gbdetrend`, ...)
and this repo's (`gbxcorr`). `stations.count` and `windows.count`
of 0 mean all; the first run on real data is a subset (a few
stations, a day of windows) to find the convention differences
between the deliverable's programs and gabbro's tools.
`xcorr.norm` names the correlator's estimator: `decon` (the
deliverable's deconvolution, the default), `whiten` (the per-window
whitening of the xcorr spec sect. 3, named `coherency` until
2026-09-26, a name `xcorr` now refuses), or `none`; `xcorr.eps` is
the water level of either.

The local budget is a count of cpus, by default the node's usable
cores (bounded by a SLURM allocation and the cgroup cpuset) less
two that the driver keeps for planning and for hashing outputs as
they are written (core ADR 0019 and 0020); `gb run` prints it, and
`--jobs N` bounds it. Each task declares what its tool uses (core
ADR 0018): the per-component pipelines (decimate, detrend,
transpose, selection, balance, spectra, psd) take `resources.cpus`
of the config each and run their tools on that many threads, since
the engine exports `OMP_NUM_THREADS` from a task's cpus; the
correlator takes the same cpus and `resources.xcorr_gpus`;
`pickdisp` and `raytomo` take the cpus; and the small and
single-threaded tasks (the receiver list, the earthquake list, the
stack and its band panels, the 63 dispersion panels, the exports,
the picks' reference) take one core each. On a 24-core node the
default budget of 22 with `cpus` 8 runs two pipelines at once, each
on eight threads, and the small tasks fill what is left (`--jobs
24` runs three); `--jobs 4` on a laptop runs one pipeline at a
time. Under slurm each job asks for its task's cpus and the tools
inherit the count.

No task declares all of the budget (`Resources(cpus=0)`, which
runs a task alone on the whole of it): the correlator's host side
(`xcorr_cpu.c`) runs on one thread, and `pickdisp` and `raytomo`
are python loops that never reach a threaded BLAS call, so the
whole budget would idle the node while they run. A tool that
scales across the node is the case for it, and the correlator's
host side would be the first candidate once it is threaded.

Conventions that differ from the deliverable, on purpose or by
constraint, each a decision for the maintainer:

- the window selection is decided on Z and applied to N and E, so
  the three cubes stay congruent for the correlator;
- the balance is `scale axis=1` (each trace to unit peak), a stand-in
  for the temporal balance until its definition is confirmed;
- the SEG-Y export starts its time axis at zero (zero lag at sample
  round(maxlag / dt)) because the lag origin does not fit the
  two-byte delay field, and the 40 ms interval goes to the rev 2
  extended field, where the deliverable wrote it as an unsigned
  two-byte value in rev 1;
- the dispersion panels come out frequency by velocity; the
  deliverable's are velocity by frequency (a transpose);
- the velocity map is the flow's own addition (the deliverable
  stops at the panels): `pickpanel` on the broadband ZZ panel,
  windowed to `pick.fmax`, for the reference curve, `pickdisp` on
  the ZZ block (`pick.dmin` in metres and `pick.tier` are the knobs
  the real array needs, see two-station D7; `pick.repick` `y`
  re-picks a pick that has left the reference's branch, which a
  reference picked from these data allows, and `pick.minlam` 0.383
  leaves a pair unpicked at a frequency where it is nearer than 0.383
  of a wavelength, where tier 1 reads low; both are two-station D8,
  ruled for this flow and not as the tool's defaults), `raytomo`
  under an L-curve whose sweep `tomo.epsmin` to `tomo.epsmax` is set
  for metre-scaled rays (tomography D7).

The first real run (twelve stations, one day) and its comparison
with the deliverable's gathers are recorded in the core's
`docs/design/wa-dnr-reproduction.md` sect. 6.

## Running it under the gate

With neither `WA_DNR_ROOT` nor `WA_DNR_CONFIG` set, the flow reads
`ci.json`, and a plain run in this directory needs nothing outside
it, like every example the core's gate runs:

```sh
gb plan --tree      # what would run, and why
gb run              # make the synthetic, then every output
python3 check.py    # hold the outputs to the claims below
gb repro            # rerun apart and compare every output bit for bit
```

`PATH` must hold `gb` and the core's tools and this repository's
(the [index](../README.md) says how from a source checkout), and
`make exampleflows` at the top of this repository runs all of it
through the core's gate. `ci.json` is `wa_dnr.json` with four
changes:

- `root` is `raw`, a directory inside this one, and a `synthetic` block
  holds every number of `make_synthetic.py`'s input set: 192 windows
  of 3000 samples at 20 ms by 8 stations, seed 2026, the curve
  $c(f) = 800 + 1200\, e^{-f/2}$ m/s. With the block present the flow
  writes the set itself, one python task per file (`syn_N`, `syn_E`,
  `syn_Z`, `syn_coords`, `syn_catalog`), and reads the cube's axes
  from the block rather than a file, so `gb repro` reruns the
  synthetic with the rest. `make_synthetic.py` reads the same block
  for its defaults, and at the triage's size (`--nwin 64` with the
  block's 3000 samples and 8 stations) writes the same five files as
  before the block existed, byte for byte.
- `resources` is a laptop's: `cpus` 2, `mem` 4G, `time` 00:30:00, and
  no card for the correlator.
- `tomo.neps` is 15, not 30: half the L-curve's trial weights over the
  same range, which halves `raytomo`, the longest task, from 37 s to
  17 to 19 s. On the three seeds below, the map's two claimed
  quantities over 0.5 to 5 Hz moved by at most 0.6 percentage points
  (0.4 when the claims stopped at 2 Hz).

The first lines of `gb plan` on a fresh copy, and its last:

```
run   syn_N        this task has not run before
run   syn_E        this task has not run before
run   syn_Z        this task has not run before
run   syn_coords   this task has not run before
run   syn_catalog  this task has not run before
run   recs         upstream syn_coords will rebuild
```

```
124 of 124 task(s) would run
```

The flow writes seven side outputs through tool parameters:
`keep.rsf` and `rms_Z.rsf` (`winselect`), `fold9.rsf` (`offgather`),
`pairs.rsf` (`pickdisp`), `eps.rsf`, `hits.rsf` and `res.rsf`
(`raytomo`). `gb repro` names them after its verdicts and does not
compare them, since they have no sidecars; what the tasks downstream
make of them is compared.

### The size, by measurement

We ran the unchanged flow (`tomo.neps` 30, the synthetic written by
`make_synthetic.py` beforehand, seed 2026) at eight sizes on a
four-core Linux machine, whose local pool is 2 cpus, and took the
map's median over the cells rays cross against $c(f)$:

| windows by stations | pairs | `gb run` | of it `raytomo` | map median error at 0.5, 1, 1.5, 2 Hz | at 3, 4, 5 Hz |
|---|---:|---:|---:|---|---|
| 32 by 8  | 27 |  47 s | 25 s | -8, +6, +11, +16 % | +24, +34 %, no map |
| 48 by 8  | 28 |  54 s | 33 s | -4, +7, +10, +18 % | +25, +43, +80 % |
| 64 by 8  | 27 |  47 s | 34 s | -3, +4, +11, +16 % | +34, +43, +45 % |
| 96 by 8  | 28 |  50 s | 36 s | -2, +1, +1, +4 %   | +13, +20, +23 % |
| 128 by 8 | 28 |  45 s | 33 s | -4, +2, +1, +5 %   | +13, +36, +34 % |
| 192 by 8 | 28 |  48 s | 36 s | 0, +2, +2, +1 %    | +12, +16, +13 % |
| 64 by 6  | 15 |  31 s | 20 s | -9, +1, +7, +10 %  | +27, +45 %, no map |
| 64 by 10 | 44 | 106 s | 46 s | -6, +4, +7, +16 %  | +34, +43, +56 % |

The table was measured on 2026-09-26, before `pick.repick` and
`pick.minlam`; its columns above 2 Hz are what they changed (the
claims below). "No map" is a frequency with fewer than `tomo.minrays`
picked pairs, which `raytomo` writes as zeros. The run's time does not
follow the windows: `raytomo`, 30 inversions at each frequency with
picks, takes most of it, and grows with the station pairs, as the rest
of the run does (60 s of it at 10 stations, 13 s at 8). More windows
do converge the stack: at 64 windows, the triage's size (the core's
[critic-review-2026-09-26.md](https://github.com/gabbro-ca/gabbro/blob/main/docs/design/critic-review-2026-09-26.md)
sect. 6), the map is 16% high at 2 Hz, and from 96 windows its median
is within 5.3% of $c(f)$ at every frequency from 0.5 to 2 Hz. We use
192 windows by 8 stations, the most windows we measured at no cost in
time. With `tomo.neps` 15 and the synthetic made inside the flow,
`gb run` took 44 s and `gb repro` 46 s; the run's directory holds 364 MB,
53 MB of it the synthetic, and `gb repro` reruns into a scratch tree
under `.gabbro/` that it removes when every output reproduced.
`examples/README.md` has the gate's timings.

### What check.py asserts, and why

```
ok   the catalog's windows are dropped: [1, 2, 3, 4] claimed, [] of them kept
ok   the rms gate keeps its percentile: 178 of the 188 windows left survive, 95% is 178.6, within one
ok   the lag axis is symmetric: 1499 lags from -29.96 s by 0.04 s, zero at sample 749
ok   the fold: sym9 against (s(t) + s(-t)) / 2 of stk9: 2.7e-09 of its peak, at most 1e-06
ok   the reference curve, 1 to 5 Hz: 121 points, median error +0.6% (at most 2%), 99% within 5% (at least 90%)
ok   every pair is picked: 28 of 28 pairs, 1065 picks of 1288 pair-frequencies
ok   the picks, 0.5 to 5 Hz: 1065 picks, median error +1.4%, at most 3%
ok   the map, 0.5 to 5 Hz, each frequency: median over the crossed cells within 12% of c(f) at all 46; worst +2.8% at 3.4 Hz, 218 to 279 of 576 cells crossed
ok   the map, 0.5 to 5 Hz, the band: mean of those medians +1.4%, at most 4%
```

`check.py` reads the configuration as the flow does and the curve
from `make_synthetic.py`, and refuses, exit 2, a configuration with no
`synthetic` block: on real data there is no known answer. Every
tolerance was set over three seeds at this size (2026, 7 and 11), on
all of which every claim held.

- **The selection.** The catalog's one event above the metric,
  $m = M_w - 1.66 \log_{10} \Delta - 3.3 > 0$, lies in window 1 and
  claims it and its three coda windows, the burst's window 2 among
  them; none may survive. The rms gate then keeps the windows at or
  below the 95th percentile of the rest, about 95% of 188, and the
  claim allows one window either way for the percentile's
  interpolation. Both are exact on every seed.
- **The fold.** `sym9` is $\frac{1}{2}(s(t) + s(-t))$ of the stack
  $s$ on its own grid, a lag axis with an odd count and its zero on
  the middle sample; `reverse opt=n` and `add` write it as float32,
  so the identity holds to rounding, $1.1 \times 10^{-8}$ of the peak at
  worst, and the tolerance is $10^{-6}$.
- **The reference curve.** `pickpanel` on the broadband ZZ panel
  follows $c(f)$ from 1 to 5 Hz: the median error at most 2% (0.5% to
  0.6% measured) and at least 90% of the points within 5% (96% to
  99%). From 0.5 to 1 Hz its median error is 1.8% to 5.6%. The panel
  is windowed to `pick.fmax` first, since above about 6 Hz the curve
  would leave $c(f)$ (below).
- **The picks.** Every one of the 28 pairs is picked at some
  frequency, and the two-station picks from 0.5 to 5 Hz have a median
  error of at most 3% (1.4% to 1.7% measured). The number of picks is
  printed, not claimed: 1041 to 1162 of the 1288 pair-frequencies on
  the three seeds.
- **The map.** At each of the 46 frequencies from 0.5 to 5 Hz the
  map's median over the cells rays cross is within 12% of $c(f)$, and
  the mean of those 46 medians is within 4%. The worst frequency on
  the three seeds was $+2.8\%$ (3.4 Hz), $+3.9\%$ (1.9 Hz) and $+9.8\%$
  (5 Hz), and the means $+1.4\%$, $+1.7\%$ and $+2.3\%$. At 0.5 Hz the
  wavelength, about 3.5 km, is longer than the 3 km box the stations
  lie in, and the median there was $+2.1\%$, $-3.1\%$ and $-4.1\%$.
  The band reaches 5 Hz since 2026-09-27, when the flow took
  `pick.repick` and `pick.minlam` (two-station D8; rulings 33 and 34
  of the core's triage). Before, the ridge's chain slipped a cycle
  fast above 2 Hz, and the map there was $+12\%$, $+16\%$ and $+13\%$
  at 3, 4 and 5 Hz on seed 2026 and up to $+36\%$ on the other two;
  `check.py` claimed 0.5 to 2 Hz only. The re-pick takes it to
  $+2\%$, $+2\%$ and $0\%$, and the floor takes 0.5 Hz from $-6.8\%$,
  where two pairs a tenth and a fifth of a wavelength long read about
  40% low, to $+2.1\%$. The same `check.py` on 64 windows by 8
  stations fails the per-frequency claim, $-12.6\%$ at 0.5 Hz, and
  holds the other two.

## What it does not yet get right

- **The panel above about 6 Hz** is under its noise floor, and a
  reference picked there follows noise, not another branch: its
  median error from 7 to 10 Hz is $-57\%$. The panel is
  right (a numpy phase-shift sum over the same gather agrees with it
  to $3 \times 10^{-8}$) and `pickpanel` does what its description
  says; the panel is weak there. Its value at $c(f)$ falls from a
  median 0.93 at 1 to 2 Hz to 0.48 at 6 to 7 Hz and 0.41 at 7 to 8
  Hz, and above 8 Hz, where the synthetic has no field
  (`synthetic.fmax`), to 0.26 to 0.30, while the largest noise lobe of
  a frequency stays near 0.45: a panel of 23 unit phasors of random
  phase at the gather's own offsets peaks at a median 0.45 (0.38 to
  0.55 in 90% of draws). At 6.17 Hz a lobe at 692 m/s (0.41) beats
  $c(f)$'s 0.38 inside the corridor of 20% about the last pick, 860
  m/s; the next corridor, 554 to 830 m/s, no longer holds $c(f)$, and
  since it moves with the pick the curve does not come back.
  `pick.qmin` times the panel's maximum, 0.196, sits under the noise
  floor $1/\sqrt{23} = 0.209$, so it never ends the curve, the case
  `pickpanel`'s description warns of. The flow therefore windows the
  panel to `pick.fmax` (5 Hz) before `pickpanel` (the core's
  2026-09-26 review, ruling 37). The curve from 0.5 to 5 Hz is the
  same to the bit. `pickdisp` had read the reference above 5 Hz in
  places, so 2 of the 28 pairs change: one gains 4 picks, the shared
  picks move by at most 0.5%, and the map's medians by at most 0.6
  m/s. `check.py` holds the curve from 1 to 5 Hz.
- **The synthetic is laterally uniform.** Its phase velocity is one
  curve everywhere, so the map can be held to a constant per
  frequency and says nothing about resolving structure; the lateral
  spread it shows is error.
- **The real data.** The run on the WA DNR data is the cluster's, not
  the gate's. The dataset is not yet open: redistribution beyond the
  contracted parties is to be confirmed with the principal
  investigator (the core's `docs/design/wa-dnr-reproduction.md` sect.
  3), and its DOI is not yet issued; we add it here when it is.
