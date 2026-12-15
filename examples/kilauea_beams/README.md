# Array beams per frame of the Kilauea cube

Updated 2026-12-14 21:52 MST

Where the ambient noise comes from, frame by frame: the Kilauea 2023
nodal array's hourly vertical cube (`[time][hour][receiver]`, the
delivery's layout, with a mask of one float per hour) is cut into
frames of four hours, the hours the mask drops are left out, each
kept hour is cut into half-overlapping tapered segments, and
`gbarraybeam` forms, per frame and band, the whole-array slowness
panel with its peak row, the point-source map under the phase
velocity law, and the local peak vectors at reference points over
the array. The method is the sibling's `docs/specs/array-beams-v1.md`
and the inputs are recorded in `docs/design/kilauea-arraybeam-inputs.md`,
whose stage 2 record is this flow's one-frame ancestor.

The array's records are deposited as FDSN networks 6F
(doi:10.7914/gqdb-hs97) and 8M (doi:10.7914/fnv9-9r38, which DataCite
lists as available from 2028-01-21).

`flow.py` declares it, `steps.py` holds the python actions (the
receiver and velocity tables of the real data read into rsf, the
drop list a frame hands `winselect`, the reference grid, and the
gathering of each band's per-frame files onto a frame axis),
`make_synthetic.py` writes a laptop-sized stand-in in the same
layout, and `ci.json` carries every parameter for that stand-in.

## Running it

With `KILAUEA_CONFIG` unset the flow reads `ci.json`, and a plain
run in this directory needs nothing outside it:

```sh
gb plan --tree      # what would run, and why
gb run              # make the synthetic, then every output
python3 check.py    # hold the outputs to the claims below
gb repro            # rerun apart and compare every output bit for bit
```

`PATH` must hold `gb` and the core's tools and this repository's
(`gbarraybeam`; the [index](../README.md) says how from a source
checkout), and `make exampleflows` at the top of this repository runs
it through the core's gate.

The real run reads a par file kept outside the tree, with the
delivery's absolute paths, and runs one job per task under SLURM
with a card per beam task:

```sh
export KILAUEA_CONFIG=/path/to/kilauea.json
gb plan
gb run --executor slurm
```

The par file's `resources` block may name the site: `partition` and
`account` for every task and `beam_partition` for the beam tasks
(the gpu partition), so the cutting tasks stay on the cpu nodes;
left out, `sbatch` reads its own `SBATCH_*` variables.

The par file has the keys of `ci.json` less its `synthetic` block,
with `root` the directory of the cube and `cube`, `mask` its rsf
headers (the cube is fetched by stat, never hashed), and, in place
of `recs` and `vels`, `station_table` (a whitespace table with the
receiver coordinates in metres in the cube's order; `station_xcol`,
`station_ycol`, `station_comments` say which columns and which line
prefixes to skip) and `disp_table` (a table whose header line,
starting with `disp_header`, names the velocity column `disp_col`,
in m/s against frequency in Hz in the first column). The Kilauea
values: frames of 4 hours, segments of 400 samples at a 200-sample
hop (40 s every 20 s at 10 sps), `np` 51, the ocean band 0.3 to 0.8
Hz with `pmax` 1e-3 s/m and `dmax` 12000 m, the caldera band 1.2 to
2.4 Hz with `pmax` 2.5e-3 and `dmax` 3000, local beams of radius
3500 m on a 2000 m grid in the ocean band and 1500 m on a 1500 m
grid in the caldera band, `nmin` 10 (the sibling's
`docs/design/kilauea-arraybeam-inputs.md` sect. 12 on the radius), the source grid 68 by 68 at
200 m from (-6500, -7000) m, `device` cuda and `beam_gpus` 1.
`KILAUEA_GPUS=0` runs the beams on the cpu where no card is there.

## What comes out

Per band `b`: `panels_b.rsf` (px, py, frame, reference point: the
whole-array panel per frame), `peaks_b.rsf` (the six-value peak row
per frame: px, py, apparent velocity, backazimuth, power, live
receivers), `src_b.rsf` (x, y, frame: the source map), `lpanels_b.rsf`
and `lpeaks_b.rsf` (the local panels and peak rows, reference points
on their own axis), `refs_b.rsf` (the reference points) and
`frames_b.rsf` (the frame indices on the frame axis, since a frame
with no kept hour is left out). The per-frame files `win_k.rsf`,
`whole_b_k.rsf`, `local_b_k.rsf` and their side outputs stay for
inspection; `gb clean --all` leaves the side outputs, as the index
says, so remove `peak_*`, `src_*` and `lpeak_*` by hand.

## The check

`ci.json`'s synthetic is 24 receivers in a 3 km box, 8 hours of 60 s
at 10 sps, a plane wave from 150 degrees at 1 km/s in 0.8 to 1.8 Hz, a
point source at (500, 300) m at 800 m/s in 2.2 to 4 Hz, white noise
under both, hour 5 dropped by the mask (and made loud, so ignoring
the mask would show), and receiver 7 dead in hour 2. `check.py`
holds: the low band's whole-array peak points at 150 degrees within
1.5 grid steps at its radius and at 1 km/s within 25 per cent, with
all 24 receivers live, in both frames; the high band's source map
peaks within 1.5 cells of the source in both frames; the high
band's local arrows at reference points farther than two radii
from the source (1.5 radii) point toward it (median angle at most
25 degrees);
and the frame holding hour 5 was beamed over three hours (its
segment count).
