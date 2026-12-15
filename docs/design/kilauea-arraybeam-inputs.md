# Kilauea 2023 array beams with gbarraybeam: the inputs, the runs and the comparison

Updated 2026-12-14 21:52 MST

Stage 1 of the maintainer's prompt of 2026-10-15 12:45 MDT (pasted
into the session, not yet in the tree): what the data, the
coordinates, the mask, the velocities and the prototype's outputs are
and where they live, written before any conversion. Everything below
was read from the files named, on the machine named, on 2026-10-15;
nothing under `~/CWP_CTEAM/` was opened. The prototype is the
maintainer's own (`Kilauea_ant/Kilauea_ambient/REV2/c25_srcmovie/`,
on the Mac at `~/Kilauea_ant`, mirrored to Wendian at
`/projects/cwp/scratch/agirard/c25_srcmovie/`); its two compute
scripts, their par files, the sbatch files, the renderers and `LOG.md`
were read in full.

## 1. Two prototypes, not one

The prompt names `srcmovie_compute.py`. There are two scripts, and
stage 3's three panels map onto both:

| script | per 4 h window and band | output |
|---|---|---|
| `srcmovie_compute.py` (par `srcmovie_par.json`) | caldera band: Bartlett matched-field power on a 91 by 91 source grid at $c(f)$; ocean band: plane-wave Bartlett power against backazimuth every 2 degrees at $c(f)$ | `out/srcmovie_4h.npz` |
| `srcmovie_beams.py` (par `srcmovie_beams.json`) | both bands: the whole-array Bartlett panel on a 61 by 61 Cartesian slowness grid, and the peak slowness vector and power of local subarrays at fixed reference points | `out/srcmovie_beams_4h.npz` |

Both build the same cross-spectral matrix (sect. 5) and differ only
in what they steer it at. The slowness panel and the arrows of stage 3
compare against `srcmovie_beams.py`; the source map compares against
`srcmovie_compute.py`.

## 2. The data

The nodal array's records are deposited as FDSN networks 6F
(doi:10.7914/gqdb-hs97) and 8M (doi:10.7914/fnv9-9r38, which DataCite
lists as available from 2028-01-21).

**File.** `/projects/cwp/scratch/owills/cwp/Kilauea/owills/Zdetrend.rsf@`
on Wendian, 146 432 793 600 bytes, with its header at
`/projects/cwp/Kilauea/owills/Zdetrend.rsf`. The header's history:
the delivered vertical cube `/projects/cwp/Kilauea/vertical_raw_datavol.rsf`
(self-contained, `in="stdin"`, 137 GB; never `cat` it) was transposed
(`plane=23`) and spline-detrended by Olivia Wills in July 2026
(`DELIVERABLES/SConstruct` steps 0 and 1 in the maintainer's
Kilauea tree; 0.05 Hz corner, 120 s knots, 3 passes per
`report/DATA_STATUS_2026-09-23.md`). Raw counts, no instrument
response removed, gaps zero-padded in the delivery.

**Layout.** Native little-endian float32, `data_format="native_float"`:

| axis | n | d | o | label |
|---|---|---|---|---|
| 1 | 36600 | 0.1 s | 0 | time |
| 2 | 552 | 1 | 1 | window (one wall-clock hour) |
| 3 | 1812 | 1 | 1 | receiver |

So the cube is `[time, window, receiver]`, receiver slowest. The
prototype reads receiver $r$, hour $h$ at byte offset
$(r \cdot 552 + h) \cdot 36600 \cdot 4$, which is this layout; sampled
traces at (0, 0), (5, 100), (1727, 200) and (1811, 551) are finite and
non-zero, and the file size is exactly $1812 \times 552 \times 36600 \times 4$.

**Sample rate and hours.** 10 samples per second; each window is 61
minutes (3660 s, 36600 samples) starting on the wall-clock hour, the
552 hours running from 2023-05-08 00:00 to 2023-05-30 23:00 UTC
(`t0_utc` in both par files; `DATA_STATUS` sect. 2). Consecutive
hours therefore overlap by one minute.

**Amplitudes.** The nodes sit near $3 \times 10^{-5}$ counts rms per
hour; the permanent HVO network stations (the last indices, type
`HVONET`) sit near $3 \times 10^{3}$. The prototype removes this by
whitening every spectrum to phase only; `whiten=y` does the same
in the tool.

**4-hour windows and the segments inside them.** Frame $k$ is hours
$4k$ to $4k+3$ ($k = 0$ to 137, 138 frames; hours 548 to 551 are the
last frame). Inside each kept hour the prototype cuts segments of
40 s (400 samples) at a 20 s hop (50 per cent overlap), 182 per
hour, up to 728 per frame; each segment is demeaned, Hann-tapered and
transformed, giving bins at 0.025 Hz. Bins kept: 21 in the ocean
band (0.300 to 0.800 Hz, every bin) and 48 in the caldera band
(1.200 to 2.375 Hz; `srcmovie_beams.py` keeps every second one, 24).
A window of one frame for the tool is therefore 400 samples by 1812
receivers by up to 728 segments, 2.1 GB as float.

## 3. The node coordinates

**Table.** `REV2/c25_srcmovie/c14_station_meta.txt` (1812 rows after
three comment lines and a header line; written by
`REV2/c14_hvsr/c14_meta.py`). Columns 3 and 4 (`x_m`, `y_m`) are the
array frame in metres, $x$ east and $y$ north: UTM zone 5 easting
and northing (columns 5 and 6, `utm_e`, `utm_n`) less the centroid
(261385, 2146170). Row `idx` runs 1 to 1812 in order and is the
cube's receiver index (one-based), so row $i$ is axis 3 index $i$ of
the cube; the table says so in its first line and `c14_meta.py`
builds it from the delivered geometry in cube order.

**Extent.** $x$ from $-5911$ to $6423$ m, $y$ from $-6590$ to $5880$ m.

**The same geometry on Wendian.** `/projects/cwp/Kilauea/owills/coords.rsf`
(`[2, 1812]`, float, UTM metres, from `coordsxy.asc`) holds the
easting and northing in the same receiver order (row 1 of the table
is 261331.9, 2149658.0 in both). The two frames differ by up to
3.9 m per station (the `dpos` column), because the table takes the
`DELIVERABLES` geometry and `coords.rsf` Olivia's; the prototype
uses the table, so `recs.rsf` for the tool comes from the table,
`x_m` and `y_m` as given, in metres, x then y on axis 1, receivers
on axis 2. This is already the `recs=` layout, so stage 2 is a
column extraction and one write through the python package's rsf
writer.

**Subset.** The prototype does not use all 1812 nodes: `pick_subset`
keeps one node per 250 m cell (the one nearest the cell centre), 854
nodes, and its `sx`, `sy` arrays in both npz files are that subset
in kilometres. The tool run will use all 1812 (the prompt's target);
the subset is a difference to record in stage 4.

## 4. The quality mask

**File.** `/projects/cwp/scratch/owills/cwp/Kilauea/owills/Zmask.rsf@`
(header `/projects/cwp/Kilauea/owills/Zmask.rsf`): 552 floats, one
per hour, exactly 0 or 1; 1 keeps the hour, 0 drops it. Built by
`sfpercmask thr=10` on `Zrms.rsf` (the per-hour rms over all
stations of `Zdetrend`), so the 55 hours of highest vertical rms are
dropped and 497 kept. Dropped hour indices (zero-based):
1 to 9, 64, 65, 68, 92, 95, 96, 99, 100, 108, 112, 118, 119, 124,
125, 153, 172, 174, 177, 179, 181, 208, 209, 237, 267, 268, 290,
311, 313, 314, 360, 400, 410, 411, 412, 413, 416, 417, 422, 423,
427, 428, 501, 502, 507, 528, 547.

**How a dead station-hour is marked.** The mask is per hour, for
every station at once; there is no per-station mask. Within a kept
hour the prototype calls a station live when its hour is all finite
and has non-zero standard deviation; the cube holds no NaN (the
delivery zero-padded gaps), so a dead station-hour is an all-zero
hour. The tool's rule (any NaN or Inf, or all zero, per segment)
covers this and is stricter: a station whose hour is partly
zero-padded is live for the whole hour in the prototype and dead
only in its all-zero segments in the tool.

**Frame bookkeeping.** A frame keeps the hours the mask keeps;
frame 0 has 1 kept hour, frame 1 none (the one empty frame), frame 2
two, and 135 frames keep all four. The prototype stacks the matrix
over the kept hours' segments with pairwise live counts, which is
`stack=y` over the segments of the kept hours with the dropped hours
left out of the input.

## 5. The cross-spectral matrix the prototype forms

For the comparison's sake, the prototype's estimator in the tool's
terms: per segment, demean, Hann taper, rfft, keep the band's bins,
divide each bin by its magnitude (phase only, `whiten=y`), zero dead
stations; accumulate $S_j S_l^*$ over segments and hours with the
pairwise live count $N_{jl}$; divide; zero the diagonal. The beam is
Bartlett over pairs closer than `rpair` with the pair count as the
denominator, averaged over bins. That is sect. 2.2 and 2.3 of
`docs/specs/array-beams-v1.md` under `whiten=y stack=y
est=bartlett dmax=rpair`, with one difference: the tool transforms
each segment without a taper (the spec says taper first when wrap
matters), so stage 2 applies `gbtaper` to the segments before the
tool.

Prototype settings per band:

| | ocean | caldera |
|---|---|---|
| band | 0.3 to 0.8 Hz | 1.2 to 2.4 Hz |
| pair limit `rpair` | 12 km | 3 km |
| slowness grid (`srcmovie_beams.py`) | $\pm 1.0$ s/km, 61 points | $\pm 2.5$ s/km, 61 points |
| local beams: reference grid step, subarray radius, minimum stations | 2.0 km, 3.5 km, 60 | 1.5 km, 2.0 km, 40 |
| reference points kept | 36 | 44 |
| source map (`srcmovie_compute.py`) | none (backazimuth beam every 2 degrees) | $x$ $-6.5$ to 7.0 km, $y$ $-7.0$ to 6.5 km, 150 m, 91 by 91 |

In the tool's units: `pmax=1e-3` and `pmax=2.5e-3` s/m, `dmax=12000`
and `dmax=3000` m, the source grid `snx=91 sny=91 sox=-6500
soy=-7000 sdx=150 sdy=150`. Stage 3 asks for `radius=` about 1.5 km
and `nmin=10` on all 1812 nodes, which is a different subarray
design from the prototype's; both will be recorded.

## 6. The phase velocities

**File.** `REV2/c25_srcmovie/c9e_pred_deep.txt`: 60 rows, $f$ from
0.2 to 4.0 Hz, predicted curves of the two best models of the deep
1-D inversion (`c9e`). The prototype uses the column `column_rc0`,
the fundamental Rayleigh phase velocity of the "column" model, in
m/s, and interpolates it in $\log f$. Over the two bands:

| band | $c$ at the band's bins | slowness |
|---|---|---|
| ocean, 0.300 to 0.800 Hz | 2365 to 1489 m/s | 0.42 to 0.67 s/km |
| caldera, 1.200 to 2.375 Hz | 1112 to 548 m/s | 0.90 to 1.83 s/km |

The velocity enters only the source map and the ocean-band
backazimuth beam of `srcmovie_compute.py`; the slowness panels and
the local beams of `srcmovie_beams.py` use none. For the tool,
`vels.rsf` is the rows of `c9e_pred_deep.txt` inside and just beyond
each band, $f$ in Hz then `column_rc0` in m/s, `n1 = 2`; the tool
interpolates linearly in $f$ where the prototype interpolates in
$\log f$, a difference below one per cent over a 0.05 Hz row
spacing and recorded for stage 4.

## 7. The prototype's output frames

**`out/srcmovie_4h.npz`** (on the Mac and on Wendian, written
2026-10-14 23:24 MDT): `mfp` (138, 91, 91) caldera-band source map
per frame on `gx`, `gy` (km); `beam` (138, 180) ocean-band power
against `baz` (0 to 358 degrees); `nhours` kept hours per frame;
`sx`, `sy` the 854-node subset (km); `fc`, `fo`, `cc`, `co` the bins
and velocities; `par` the json.

**`out/srcmovie_beams_4h.npz`** (written 2026-10-15 03:10 MDT, Wendian
job 2710335): `oce_panel`, `cal_panel` (138, 61, 61) the whole-array
slowness panels, indexed `[py, px]` (the first grid index is $p_y$:
the script's peak line reads `baz = atan2(-p[j[1]], -p[j[0]])` with
`j` the row then column index); `oce_local` (138, 36, 3) and
`cal_local` (138, 44, 3) per reference point $(p_x, p_y, P)$ in
s/km; `oce_ref`, `cal_ref` the reference points (km).

**Rendered frames.** `talk/cvo_2026-10-22/figs/frames/f0000.png` to
`f0137.png` (source map inside a backazimuth ring) and
`frames_beams/f0000.png` to `f0137.png` (slowness panel beside the
arrow map, one row per band), both drawn in viridis. The poster frame
of both movies is frame 30.

**Conventions to hold the comparison to.** The prototype's slowness
points along propagation, backazimuth is $\mathrm{atan2}(-p_x, -p_y)$
clockwise from north, and the arrows point toward the source
($-\vec p$): the same reading as ADR 0056 and the tool's peak row, so a
sign difference in stage 4 is a coordinate fault, not a convention
one. The panel is drawn as $-\vec p$ (flipped on both axes) so that
a bright spot toward N means energy from the north; the tool's
panel is $+\vec p$ and the stage 3 plot flips it the same way.

**What the log already says** (`LOG.md`, 2026-10-15 12:30 MDT): in
the caldera band the whole-array peak sits within two grid steps of
$\vec p = 0$ in all 137 filled frames, the renderer masks the disc
$|p| < 0.5$ s/km (faster than 2 km/s) as unresolved, and 96 per cent
of the local peaks fall inside that disc; the ocean band peaks at
0.30 to 0.41 s/km (2.4 to 3.3 km/s) with no mask. Stage 4 must say
whether the tool reproduces the near-zero caldera peak before any
reading of the arrows.

## 8. The window proposed for stage 2

Frame 30: hours 120 to 123, 2023-05-13 00:00 to 04:00 UTC, all four
hours kept, the poster frame of both renderers, so its two frames
already exist as PNGs. One band first, the ocean band (fewer bins,
the slower grid, no mask question); the caldera band follows under
the same conversion with only the band-pass changed.

The conversion, to be recorded as commands in stage 2: extract the
four hours (`gbwindow` on axis 2, `f2=120 n2=4`) of all receivers
from the cube, `gbtransp` to `[time, receiver, hour]`, band-pass,
cut the 40 s segments at a 20 s hop into axis 3, `gbtaper`, write
with the dropped hours omitted (none in this frame) and the all-zero
station-hours left as they are (the tool's dead rule catches them;
the prompt asks for NaN, which `gbmath` on the all-zero test gives
if wanted). `recs.rsf` and `vels.rsf` from the two tables through
the python writer.

## 9. Open before stage 2

- The core's segment cutter: no core manual mentions overlapping
  segments (`psd` says one input window is one spectrum, and
  `window`, `winselect` and `taper` say nothing of a hop), so the
  40 s segments at a 20 s hop are planned as two non-overlapping
  cuts, one starting at 0 s and one at 20 s (`gbwindow` on axis 1,
  then `gbput` to split the axis into 400-sample segments), joined
  with `gbcat` on the segment axis; the segment order then differs
  from the prototype's, which does not change a stacked matrix. To
  be confirmed against `gb doc put` and `gb doc cat` in stage 2.
- The one-minute overlap between hours is kept by the prototype (182
  segments per 61-minute hour); the tool's input will keep it too,
  so the counts match.

## 10. Stage 2 record (2026-10-15 13:55 MDT)

Approved 2026-10-15 13:15 MDT with two rulings: dead station-hours
stay as zeros (no NaN conversion), and the missing overlap cutter is
flagged, not written here (sect. 9). The conversion ran on Wendian's
login node from
`/projects/cwp/scratch/agirard/kilauea_arraybeam/stage2_convert.sh`,
reproduced below, with the core at commit a4ef5ca (the Sep 23 build
in `~/gabbro/build-make`) and the python package from the same tree.
Outputs, in that directory: `win30.rsf` (400 by 1812 by 728, 2.1 GB,
float), `recs.rsf` (2 by 1812, metres) and `vels.rsf` (2 by 60, Hz
then m/s, every row of the c9e table). No band-pass was applied: the
prototype selects bins rather than filtering, and the tool's `fmin=`
`fmax=` does the same, so one input serves both bands.

Timing: the four-hour extraction streamed the 146 GB cube in 2 min
35 s; every other step took seconds. Checks: segments 0, 363 and 364
of receivers 0, 900 and 1811 match the cube read directly, times the
taper weights, to 5e-8 relative; 2184 of 1 319 136 station-segments
are all zero (the tool's dead rule drops them), 3 stations (indices
1801, 1803, 1809, zero-based) are dead in every segment, no NaN. The
taper: `gbtaper len1=200 type=hann` on a 400-sample segment is
$\sin^2(\pi (i+1)/402)$ from each end, against the prototype's
`np.hanning(400)`, $\sin^2(\pi i/399)$: the same window to one
sample's shift, recorded for stage 4. The output carries an `n4=1`
axis left by the merging `gbput`; the tool reads axes 1 to 3.

```sh
#!/bin/bash
## stage 2 of the Kilauea arraybeam comparison: frame 30 (hours 120 to 123,
## 2023-05-13 00:00 to 04:00 UTC) of the detrended vertical cube to the
## gbarraybeam input, with recs.rsf and vels.rsf. written 2026-10-15 13:40 MDT.
set -e
export PATH=$HOME/gabbro/build-make:$PATH
export PYTHONPATH=$HOME/gabbro/python
export GB_DATAPATH=/projects/cwp/scratch/agirard/kilauea_arraybeam/bin
cd /projects/cwp/scratch/agirard/kilauea_arraybeam
HDR=/projects/cwp/Kilauea/owills/Zdetrend.rsf          # [36600 t, 552 hour, 1812 receiver]
date "+start %Y-%m-%d %H:%M %Z"
## 1. the four hours of frame 30, every receiver: [36600, 4, 1812]
time gbwindow f2=120 n2=4 < $HDR > hours.rsf
## 2. receivers to axis 2: [36600, 1812, 4]
time gbtransp plane=23 < hours.rsf > hours_t.rsf
## 3. 40 s segments (400 samples) at a 20 s hop as two disjoint cuts, 91 segments per hour each,
##    put splits axis 1, transp brings receivers to axis 2, put merges segment and hour: [400, 1812, 364]
for cut in A B; do
    f1=0; [ $cut = B ] && f1=200
    time gbwindow f1=$f1 n1=36400 < hours_t.rsf | gbput n1=400 n2=91 n3=1812 n4=4 | gbtransp plane=23 | gbput n3=364 n4=1 > seg$cut.rsf
done
## 4. the two cuts joined on the segment axis, Hann taper over the whole segment, labels: [400, 1812, 728]
time gbcat axis=3 segA.rsf segB.rsf | gbtaper len1=200 type=hann | gbput o1=0 label1=time unit1=s label2=receiver unit2="" o2=0 d2=1 label3=segment unit3="" o3=0 d3=1 > win30.rsf
gbin win30.rsf
## 5. recs.rsf (x, y in metres, array frame, cube order) and vels.rsf (f Hz, column_rc0 m/s) through the python writer
python3 - <<'EOP'
import numpy as np
from gabbro.io import rsf
tab = np.loadtxt('/projects/cwp/scratch/agirard/c25_srcmovie/c14_station_meta.txt', usecols=(2, 3), comments=('#', '  idx'))
assert tab.shape == (1812, 2), tab.shape
with rsf.create('recs.rsf', [rsf.Axis(2, 1, 0, 'coordinate', 'm'), rsf.Axis(1812, 1, 0, 'receiver', '')], pack=True) as w:
    w.array[:] = tab.astype('f4')
path = '/projects/cwp/scratch/agirard/c25_srcmovie/c9e_pred_deep.txt'
hdr  = [l.split() for l in open(path) if l.strip().startswith('f[Hz]')][0]
rows = [l.split() for l in open(path) if l.strip() and not l.startswith('#') and not l.strip().startswith('f[Hz]')]
a    = np.array([[float(v) for v in r] for r in rows])
vel  = np.c_[a[:, 0], a[:, hdr.index('column_rc0')]]
with rsf.create('vels.rsf', [rsf.Axis(2, 1, 0, 'f then c', ''), rsf.Axis(len(vel), 1, 0, 'point', '')], pack=True) as w:
    w.array[:] = vel.astype('f4')
print('recs', tab.shape, 'x', tab[:, 0].min(), tab[:, 0].max(), 'y', tab[:, 1].min(), tab[:, 1].max())
print('vels', vel.shape, 'f', vel[0, 0], vel[-1, 0], 'c', vel[:, 1].min(), vel[:, 1].max())
EOP
gbin recs.rsf; gbin vels.rsf
## 6. check: segment 0 and segment 364 (cut B) of receiver 0 against the cube read directly; all-zero traces counted
python3 - <<'EOP'
import numpy as np, os
from gabbro.io import rsf
w  = rsf.open('win30.rsf'); d = np.asarray(w.array)           # numpy order [seg, rec, t]
print('win30 shape', d.shape, 'dtype', d.dtype)
fd = os.open('/projects/cwp/scratch/owills/cwp/Kilauea/owills/Zdetrend.rsf@', os.O_RDONLY)
i  = np.arange(400); wt = np.sin(np.pi * (np.minimum(i, 399 - i) + 1) / 402.0) ** 2
for rec in (0, 1811):
    raw = np.frombuffer(os.pread(fd, 36600 * 4, (rec * 552 + 120) * 36600 * 4), '<f4')
    e0  = np.abs(d[0, rec] - raw[:400] * wt).max() / max(np.abs(raw[:400]).max(), 1e-30)
    e1  = np.abs(d[364, rec] - raw[200:600] * wt).max() / max(np.abs(raw[200:600]).max(), 1e-30)
    print('receiver %d: segment 0 rel err %.2e, segment 364 (cut B, 20 s in) rel err %.2e' % (rec, e0, e1))
dead = (d == 0).all(axis=2)
print('all-zero station-segments', int(dead.sum()), 'of', dead.size, '; stations dead in every segment', int(dead.all(axis=0).sum()), '; nan', int(np.isnan(d).sum()))
EOP
ls -la *.rsf; du -sh bin
date "+end %Y-%m-%d %H:%M %Z"
```

## 11. Stage 3 record (2026-10-16 00:50 MDT)

Approved 2026-10-15 19:40 MDT ("run it all"). Build: the sibling at
d38d172 beside the core at a4ef5ca on Wendian, `make core-tools` and
`make GB_WITH_CUDA=1 WERROR=1 -j24` on the login node, clean. The
anchors with `--require-cuda` on g004 (one V100 32 GB): 151 checks, 0
failed, B8 on the card. Then `gbarraybeam` on `win30.rsf` from
`/projects/cwp/scratch/agirard/kilauea_arraybeam/stage3_beams.sbatch`,
`whiten=y stack=y est=bartlett np=51 device=cuda`, the whole array
with the source map in one call (`snx=68 sny=68 sox=-6500 soy=-7000
sdx=200 sdy=200 vels=vels.rsf`) and the local beams in a second
(`refs=` the prototype's reference grid of the band, in metres;
`radius=1500 nmin=10`):

| band | fmin, fmax [Hz] | pmax [s/m] | dmax [m] | whole array and map | local beams |
|---|---|---|---|---|---|
| ocean | 0.3, 0.8 | 1e-3 | 12000 | 14.6 s | 7.9 s (4 of 36 points under 10 live) |
| caldera | 1.2, 2.4 | 2.5e-3 | 3000 | 24.4 s | about 10 s |

Outputs beside the input, `{band}_whole.rsf`, `{band}_whole_peak.rsf`,
`{band}_src.rsf`, `{band}_local.rsf`, `{band}_local_peak.rsf`,
collected by `stage3_collect.py` into `stage3_tool.npz`. A cpu copy
of the same job (`stage3_beams_cpu.sbatch`, compute partition,
outputs under `cpu/`) was queued as the fallback while the cards were
taken; its anchors ran 140 checks with 1 failed, the `device=cuda`
refusal on a node without a CUDA driver saying "driver version is
insufficient" where the test expects "no cuda device found" (sect.
13). The figures, in the maintainer's Kilauea tree under
`REV2/c25_srcmovie/out/stage3_figs/`: `stage3_oce.png` and
`stage3_cal.png`, each the tool's three panels above the prototype's
for frame 30, drawn by `stage3_compare.py`, numbers in
`stage3_numbers.txt`. The slowness panels are drawn as $-\vec p$ so
energy from the north sits at the top; the arrows are $-\vec p$ at
each reference point; viridis throughout.

## 12. Stage 4: the comparison (2026-10-16 00:55 MDT)

Frame 30, 2023-05-13 00:00 to 04:00 UTC, the tool on all 1812 nodes
against the prototype on its 854-node subset.

**Where they agree.**

- The whole-array slowness panels are the same picture in both
  bands. Ocean: the tool peaks at 13 degrees and 2.71 km/s with
  $B$ = 0.0324, the prototype at 11 degrees and 2.76 km/s with 0.0297;
  the arc from north-northeast round through east to south-southeast
  and its radius are the same, and so is the dark centre. Caldera:
  both peak inside the mute disc, the tool at 180 degrees and 5.0 km/s
  ($B$ 0.0064), the prototype at 198 degrees and 5.7 km/s (0.0062),
  the central lobe one to two grid steps south of the origin in both,
  and the same Rayleigh ring at 0.9 to 1.3 km/s brightest to the
  south-southeast.
- The local arrows agree where both are resolved. Caldera: all 44
  reference points live in both, median backazimuth difference 13
  degrees, 34 of 44 within 20 degrees, and the same reading: almost
  every arrow points south (the energy comes from the south), the
  four inside and just north of the caldera point north-northeast
  toward the caldera source, both sets flag the same points as
  faster than 1.5 km/s (38 of 44 against 39), and the one resolved
  arrow at the southern edge points south in both. Ocean: 31 of 36
  points live in both, median difference 16 degrees, 17 within 20
  degrees.
- The caldera source maps show the same two features: a bright
  streak along the caldera's dense node cluster, and a broad lobe at
  the array's southern edge with its ridge running north-northwest
  into the array.
- Backazimuth, slowness sign and the arrow direction are consistent
  between the two with no 180-degree ambiguity: the tool's peak row
  and the prototype's $\mathrm{atan2}(-p_x, -p_y)$ agree to within
  the grid step.

**Where they differ, and the most likely reason for each.**

- *The caldera source map's maximum.* The tool's largest value is
  inside the caldera at $(-0.7, 1.2)$ km, 0.5 km from the known
  source at $(-0.41, 1.66)$; the prototype's is at the southern edge
  at $(2.5, -6.25)$ km. Both maps hold both features; what differs is
  their relative height. The tool runs 1812 nodes with `dmax=` 3 km,
  the prototype 854 nodes one per 250 m cell: the caldera's dense
  cluster is thinned most by the subset, so the prototype's caldera
  streak loses pairs relative to the southern lobe. The node set,
  not the estimator. The tool's map is at 200 m, the prototype's at
  150 m, and the tool's bins are all 48 in the band where the
  prototype's beams used every second one (its matched field used
  all 48).
- *The ocean-band local apparent velocities.* The tool's median
  local peak is at 6.1 km/s, the prototype's at 3.1 km/s, and the
  tool's arrows are shorter and less consistent at the array's
  western edge. The prompt's subarray is 1.5 km across with at least
  10 nodes; the prototype's is 3.5 km with at least 60. At 0.3 to
  0.8 Hz the wavelength is 2 to 8 km, so a 1.5 km subarray cannot
  resolve the slowness radius, and its peak drifts toward the origin
  while the azimuth stays roughly right (the 16 degree median). The
  subarray design, not the tool; a radius of 3 to 4 km is the right
  choice for this band, as the prototype found.
- *The* $B$ *levels.* The tool's whole-array peaks are 9 per cent
  higher in the ocean band and 3 per cent in the caldera band. The
  pair set differs (1812 nodes against 854, and every bin against
  every second in the caldera beams), the taper differs by one
  sample ($\sin^2(\pi(i+1)/402)$ against `np.hanning(400)`), and the
  tool's `vels=` is interpolated linearly in $f$ where the prototype
  interpolates in $\log f$. None of these moves a peak position.
- *Four ocean reference points written as zeros.* The tool's
  `nmin=10` on a 1.5 km radius leaves the four western and southern
  edge points with fewer than 10 live nodes; the prototype's grid
  was built on its own subset with its own minimum, so those points
  exist there. A larger radius removes this too.
- *The dead rule.* The tool dropped 3 nodes dead in every segment
  and 2184 all-zero station-segments by the pairwise live count; the
  prototype's per-hour test gives the same set here, since the dead
  nodes are zero for the whole frame.

**Verdict.** The tool is not wrong anywhere the evidence reaches:
on the same nodes it would form the same matrix (sect. 5), and on
the full array it reproduces the prototype's panels, peaks, arrows
and source features. The two differences of substance (the caldera
map's maximum, the ocean local velocities) follow from the node set
and the subarray radius, both inputs of the run, not from the
estimator; the stage 5 flow therefore takes the subarray radius per
band from its par file, and 3.5 km is the ocean band's value. 

**The cpu copy, appended 2026-10-16 01:20 MDT.** The same four
runs on one compute node (4 threads): ocean whole array and map
21 min 52 s, ocean local 2 min 56 s, caldera whole array and map
74 min 16 s, caldera local 15 min 51 s, 1 h 55 min in all against
under a minute on the V100. Every output against the card's,
largest difference over the largest value: zero to float32
resolution on nine of the ten files, 2.7e-9 on the caldera local
panels. The agreement gate's 1e-4 holds on the real frame by five
orders of magnitude.

## 13. Stage 5 record, and what is left to the tool and the core (2026-10-16 01:05 MDT)

The flow is `examples/kilauea_beams/` (its README says what it
does and what `check.py` holds): frames of four hours from the
`[time][hour][receiver]` cube, the mask's hours left out through
`winselect drop=`, the two-cut segmenting of sect. 10 as pipeline
stages, `gbarraybeam` twice per frame and band (the whole array
with the source map; the local beams on a reference grid built from
the receivers), and each band's per-frame files gathered onto a
frame axis by a python action. `ci.json` runs a seeded synthetic
inside the flow (a plane wave from 150 degrees at 1 km/s, a point
source at (500, 300) m at 800 m/s, one hour dropped, one receiver
dead in one hour); the core's gate runs it in 2.4 s (plan, run,
check, idle plan, repro, every output bit for bit), and on the
first synthetic the source map peaked 854 m from the source, which
the tool and an independent numpy matched field agreed on to 4e-9:
the source sat between 200 m cells at a 160 to 270 m wavelength, so
the synthetic moved the source onto the grid, lengthened both bands'
wavelengths and refined the map to 100 m, and the check holds. The
real run's par file is
`/projects/cwp/scratch/agirard/kilauea_arraybeam/kilauea.json` on
Wendian, outside the tree, with the ocean subarray radius at 3.5 km
after sect. 12; `gb plan` against it builds 1180 tasks over 137
frames in 1.5 s, and `gb run --executor slurm` submits them with one
card per beam task. Accepted and run 2026-10-16 (the maintainer's
"accept. Push, and launch", 01:30 MDT): `gb run --executor slurm`
submitted the 1180 jobs at once, the cutting tasks on the compute
partition and the 548 beam tasks on geop with a card each, and the
queue drained 41 minutes later with every task completed (`gb plan`
afterwards: nothing to run). Per task: the four-hour extraction 266 s
mean and 449 s at most (each one streams the 146 GB cube; sect. 13's
`window` line), the whole-array beam with its map 21 s mean and 40 s
at most, the local beams 15 s mean. The flow's frame 30 equals the
stage 3 run of sect. 11 bit for bit in both bands (panels, source
maps, peak rows), though its segments arrive in a different order.
The results are the gathered files in the flow directory, bundled as
`kilauea_beams_full.npz` beside it and in the maintainer's Kilauea
tree, where `REV2/c25_srcmovie/out/stage3_figs/full_to_movie.py`
rewrites them in the prototype's layout and the prototype's own
renderer draws the tool's movie, `talk/cvo_2026-10-22/figs/gabbro/noise_beams_4h_gabbro.mp4`,
beside the prototype's.

Outside the scope of this work, one line each, for the maintainer
(the state of each as of 2026-10-16 03:45 MDT in brackets):

- A core tool that cuts overlapping segments of axis 1 into a new
  axis (`gbsegment len= hop=`): the qc-chain spec's D6 trigger has
  fired, and the two-cut tiling here is its stand-in (agreed as a
  separate task, 2026-10-15). [Done: the core's `segment`, tagged
  pin-2026-10-16, this sibling pinned to it; the flow still tiles,
  and switches to `segment` in a later change.]
- `arraybeam`: a peak exactly north prints its backazimuth as `-0`;
  `atan2(-0, -p_y)` wants a fold to `0`. [Done, afcf8a3.]
- `arraybeam`: the `device=cuda` refusal on a node whose driver is
  older than the runtime says "driver version is insufficient", and
  the B8 test expects "no cuda device found"; either the message or
  the test should take both.
- `gbdisfil` runs two values together when a `-0.001` meets a
  denormal (`-0.0010.00000000000000000005421011`), a width fault in
  its formatting. [Done in the core, pin-2026-10-16.]
- `window` streams every row of a file input even where it could
  seek past the rows it drops: the full run read the 146 GB cube 137
  times (20 TB) for 140 GB of kept data. [Done in the core after the
  pin: a file input seeks, a pipe reads; the next pin brings it here.]
- The local beams in the ocean band want a radius of 3 to 4 km and
  the caldera band 1.5 to 2 km; `radius=` per band is already the
  flow's, nothing in the tool.
- The point-source beam per reference point (local matched field)
  stays open, as the spec's sect. 6 left it.
