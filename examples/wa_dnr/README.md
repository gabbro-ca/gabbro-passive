# The WA DNR chain as a flow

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
deliverable's deconvolution, the default), `coherency` (the
cross-coherency of the xcorr spec sect. 3, for a like-for-like
comparison against a product built with it), or `none`;
`xcorr.eps` is the water level of either.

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
  stops at the panels): `pickpanel` on the broadband ZZ panel for
  the reference curve, `pickdisp` on the ZZ block (`pick.dmin` in
  metres and `pick.tier` are the knobs the real array needs, see
  two-station D7), `raytomo` under an L-curve whose sweep
  `tomo.epsmin` to `tomo.epsmax` is set for metre-scaled rays
  (tomography D7).

The first real run (twelve stations, one day) and its comparison
with the deliverable's gathers are recorded in the core's
`docs/design/wa-dnr-reproduction.md` sect. 6.
