# Reproducible examples

Updated 2026-12-03 20:46 MST

Each directory here is a flow that makes its own synthetic data and
carries a `check.py` that holds its outputs to a known answer: a
resonance frequency, the sign of a lag, a phase-velocity curve. The
core's gate runs every one of them and requires each to pass its own
check and to reproduce bit for bit under `gb repro`, as it does the
core's examples.

## The examples

| example | what it shows | tools | engine features |
|---|---|---|---|
| [first_dispersion](first_dispersion/README.md) | the shortest way in: continuous records of one component taken to a dispersion curve, through the windows, the spectra, the correlations, the gather against distance and the panel, with the picked curve held to the known phase velocity | segment, transp, fft1, xcorr, offgather, stack, window, dispersion, pickpanel | python actions writing the records and the coordinates, a file read through a parameter (`recs=`), three python actions drawing pngs |
| [hvsr_peak](hvsr_peak/README.md) | the H/V ratio of a synthetic site with a known resonance, read back to the bin, and the STA/LTA gate dropping the one window a transient spoils | math, noise, spike, convolve, add, hvsr | a passive tool as a `('hvsr', {...})` stage, inputs a parameter names, a side output (`keptout=`), a python action drawing a png |
| [xcorr_lag](xcorr_lag/README.md) | two stations one delay apart: where their correlation peaks, which sign the lag takes, and how much of the two records is common | math, noise, spike, convolve, cat, fft1, xcorr | a two-stage pipeline (`cat`, `fft1`), a python action drawing a png |
| [wa_dnr](wa_dnr/README.md) | the nine-component ambient-noise chain of the WA DNR Phase I deliverable on a synthetic of known dispersion, raw cubes to a velocity map | window, bandpass, put, detrend, transp, winselect, scale, fft1, psd, xcorr, offgather, reverse, add, dispersion, convert, pickpanel, pickdisp, raytomo | a json configuration, python actions making the synthetic, per-task resources, side outputs through seven parameters |
| [kilauea_beams](kilauea_beams/README.md) | array beams per four-hour frame of a hourly cube with a quality mask, two bands: the whole-array slowness peak, the point-source map and the local arrows, on a synthetic with a planted plane wave and point source | window, transp, winselect, put, cat, taper, arraybeam | a json configuration with a par file outside the tree for the real run, python actions for the tables, the drop list, the reference grid and the gathering, a gpu per beam task under slurm |

Each example's README states what it shows, the command to run it,
its graph as `gb plan` prints it, what `check.py` asserts and why
that is the right claim, and its figure where it makes one. The
figures are written by the flows and are not kept in the repository.
`first_dispersion`, `hvsr_peak` and `xcorr_lag` keep every number in
the `CFG` dictionary at the top of `flow.py`; `wa_dnr` keeps them in
`ci.json`, and its README says what it does not yet get right.

## Running one

From a source checkout of this repository, after `make CORE=<core>`
and the core's own `make`:

```sh
python3 -m venv .venv                             # a python of its own,
. .venv/bin/activate                              # used from here on
python3 -m pip install -e "<core>[plot]"          # the core's package, numpy and matplotlib
export PATH=<core>/build-make:$PWD/build:$PATH   # gb, the core's tools, and gbxcorr, gbhvsr
                                                  # (build-cuda in place of build after make GB_WITH_CUDA=1)
export PYTHONPATH=<core>/python                   # the package, for check.py
cd examples/hvsr_peak
gb plan --tree                                    # what would run, and why
gb run                                            # make every output
python3 check.py                                  # hold the outputs to the claim
gb repro                                          # rerun apart, compare bit for bit
gb clean --all                                    # remove the outputs and the cache
```

The flows name this repository's tools as `('xcorr', {...})` stages,
since the core's `tools` module wraps only the core's, and the engine
finds them on `PATH`. Clean up with `gb clean --all` before running
the policy scripts, for the reason the core's `examples/README.md`
gives: `check_no_m8r.py` reads every file in the tree, outputs
included. `gb clean --all` leaves the side outputs that tools write
through a parameter, since no task declares them: after the commands
above, `kept.rsf` was left in `hvsr_peak`, and after a run in
`wa_dnr` its seven (its README names them) and the empty `raw/` its
synthetic was written to. Remove those by hand.

## The gate

```sh
make exampleflows CORE=<core checkout>
```

runs the core's `scripts/test_examples.py` from the `CORE=` checkout,
never a copy: its `--self-test`, then `--flows examples` with
`--build <core>/build-make`, this repository's build put on `PATH`
before the gate runs. For each directory here the gate copies it,
runs `gb plan`, `gb run`, `python3 check.py`, `gb plan --json
--verify hash` (nothing may be left to run), and `gb repro` (every
output reproduced), and the first step to fail fails the example.
The examples need numpy and matplotlib, and the gate skips out loud
without them.

`make exampleflows CORE=<core>` on a four-core Linux machine, after
`make -j4 WERROR=1` here and the core's `make`, printed (the core's
tools were already built):

```
ok: self-test: 6 wrong commands refused, one right one accepted.
ok: flow self-test: 5 broken examples failed at the step that catches each, one sound one passed.
ok   hvsr_peak    3.1 s  (plan 0.1, run 1.1, check 0.3, idle 0.3, repro 1.3)
ok   wa_dnr      95.5 s  (plan 0.3, run 44.3, check 0.4, idle 4.2, repro 46.3)
ok   xcorr_lag    2.3 s  (plan 0.2, run 0.8, check 0.1, idle 0.2, repro 0.9)
flow examples: 3 run, 0 failed, 100.9 s
```

and took 104 s from start to end.

The build-and-anchors job of `ci.yml` runs `make exampleflows` on
every push, after the anchors and the `tool.toml` examples, since the
gate took under two minutes here; `.github/workflows/nightly.yml`
runs it every night and on demand as well, with the core checked out
at `meta/CORE_PIN` as `ci.yml` does.

## Adding an example

The core's `examples/README.md` says what an example is: a directory
with `flow.py`, `check.py` and `README.md`, its own small synthetic
data, every parameter in one place, a `check.py` that asserts the
example's claim with stated tolerances and exits nonzero when it
fails, and a README that states only what was run. Run the gate on it
with `--only NAME` before anything else. An example that needs a
cluster is a case study and belongs elsewhere.
