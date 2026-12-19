# Array beams from the cross-spectral matrix: spec, v1

Updated 2026-12-18 16:51 MST

**Status: spec, written 2026-10-15 00:40 MDT, before any code
here**, per the spec-before-code rule, with real data holding the
veto; approved by the maintainer the same night ("Build it"), and
the cpu tool, its anchors and manual landed in the same session.
*Amended 2026-10-15 11:05 MDT: the cuda backend landed
(`arraybeam_cuda.cu`, sect. 5), built under `WERROR=1` for sm_70,
sm_75 and sm_80 and gated by B8 on a Wendian GPU node (g001) the
same morning: 151 checks, 0 failed, the card against the cpu to
1e-4.* Sources:
the core's `docs/tools/beamsteer.md` and ADR 0056 (the slowness
convention), ADR 0068 (the placement), `docs/design/prompt-2026-10-14-array-beams.md`
(the Kilauea use case), and the papers of sect. 7, each verified
against its DOI before it was cited. Clean room: nothing under
`~/CWP_CTEAM/` was opened for this spec or the code it governs; the
equations are the published ones.

## 1. One tool, what it adds, and where it sits

`arraybeam` reads the windowed volume of the QC chain (time on axis
1, receivers on axis 2, windows on axis 3) and the receiver
coordinates, as `beamsteer` does, and writes beams formed from the
cross-spectral density matrix (CSDM) rather than from the traces.
Five things follow from that, and they are what the Kilauea 2023
array needs (the prompt, sect. 2):

1. **CSDM input**: the matrix is stacked over windows with a live
   count per receiver pair, so a dead station-hour drops out of the
   average exactly instead of entering as a zero trace; the spectra
   can be whitened to phase only before the stack, or kept.
2. **Local beams**: the beam is formed at many reference points,
   each over the receivers within a radius (or the $k$ nearest), so
   the output is a field of local slowness vectors over the array.
3. **Pair-distance limit**: only receiver pairs closer than a given
   separation enter the Bartlett beam.
4. **Point-source beams**: Bartlett matched-field power over a grid
   of source positions with a phase-velocity law $c(f)$, and the
   Capon estimator as an option for both the plane-wave and the
   point-source beam.
5. **Peaks**: per reference point and window, the peak slowness
   vector, apparent velocity, backazimuth and peak power, beside the
   panels.

ADR 0068 puts it here as a sibling of `xcorr` and `hvsr`, with a
cpu backend as the reference and a cuda backend beside it (sect. 5);
`beamsteer` is not changed. The relationship to `beamsteer` is an
equation (sect. 2.4) and an anchor (B1), not a mode flag.

## 2. The method, in equations

### 2.1 Spectra, live traces, whitening

Receiver $j$ at $\vec x_j$ (metres; $x$ east, $y$ north, the
plot layer's reading, the tool only subtracts them) records window
$w$ as $s_{jw}(t)$, $n_1$ samples at $\Delta t$. Its spectrum is the
window's own circular transform,

$$S_{jw}(f) = \sum_t s_{jw}(t)\thinspace e^{-2\pi i f t},$$

the forward sign of pocketfft and of `beamsteer`; taper first when
wrap matters. Bins $k$ with $f_k = k/(n_1 \Delta t)$ between
`fmin=` and `fmax=` are kept, $n_k$ of them.

A trace is **dead** in a window when any sample is NaN or Inf or
every sample is zero; its live flag $m_{jw}$ is 0, else 1. A dead
trace's spectrum is set to zero and never enters a sum.

With `whiten=y` the spectrum is reduced to its phase bin by bin,
$S_{jw}(f) \leftarrow S_{jw}(f)/|S_{jw}(f)|$, a bin of zero
magnitude staying zero; with `whiten=n` (the default) it is kept.

### 2.2 The CSDM and its live counts

Over a group of windows $G$ (every window under `stack=y`; one
window under `stack=n`), the CSDM and the pair count are

$$C_{jl}(f) = \frac{1}{N_{jl}} \sum_{w \in G} m_{jw} m_{lw}\thinspace S_{jw}(f)\thinspace S_{lw}^*(f), \qquad N_{jl} = \sum_{w \in G} m_{jw} m_{lw},$$

with $C_{jl} = 0$ where $N_{jl} = 0$. A pair **enters** a beam when
$N_{jl} > 0$, both receivers are in the subarray (sect. 2.5), and,
under `dmax=`, $|\vec x_j - \vec x_l| \le$ `dmax=`. The set of
entering pairs with $j \ne l$ is $\mathcal P$.

### 2.3 Steering and the two estimators

A plane wave of slowness $\vec p$ reaches receiver $j$ at
$t_0 + \vec p \cdot (\vec x_j - \vec x_0)$ (ADR 0056: $\vec p$
points along propagation; $\vec x_0$ is the reference point), so
its spectrum carries $e^{-2\pi i f\thinspace \vec p \cdot (\vec x_j - \vec x_0)}$
and the steering vector is

$$e_j(\vec p, f) = e^{-2\pi i f\thinspace \tau_j}, \qquad \tau_j = \vec p \cdot (\vec x_j - \vec x_0).$$

A point source at $\vec x_s$ under a phase-velocity law $c(f)$
(cylindrical wavefronts, the phase-only matched field of Bucker
1976 and Corciulo and others 2012) reaches $j$ after
$r_j/c(f)$ with $r_j = |\vec x_j - \vec x_s|$, so
$\tau_j = r_j/c(f)$ in the same form. The cylindrical spreading
$r_j^{-1/2}$ is not modelled: the pair normalisation below removes
amplitude from the match.

**Bartlett** (the conventional beam, Lacoss and others 1969; Rost
and Thomas 2002), autos excluded and normalised over the entering
pairs:

$$B(\vec p, f) = \frac{\operatorname{Re} \sum_{(j,l) \in \mathcal P} e_j^*\thinspace C_{jl}\thinspace e_l}{\sum_{(j,l) \in \mathcal P} \sqrt{C_{jj}\thinspace C_{ll}}}.$$

Under `whiten=y` every $|C_{jl}| \le 1$ and the denominator is the
pair count $|\mathcal P|$; under `whiten=n` it weights each pair by
the geometric mean of its two powers. In both, a noise-free plane
wave (or point source) that is stable over the group gives
$B = 1$ at its own $\vec p$ (or $\vec x_s$) and less elsewhere, and
$B \in [-1, 1]$ throughout. The panel is the mean over the $n_k$
bins.

**Capon** (Capon 1969; Gal and others 2014 for its use on noise),
on the subarray's full matrix with diagonal loading
$\varepsilon$ = `load=`:

$$C_L = C + \varepsilon\thinspace \frac{\operatorname{tr} C}{n}\thinspace I, \qquad
P(\vec p, f) = \frac{n}{\operatorname{tr} C_L}\mkern5mu\frac{1}{e^H C_L^{-1} e},$$

$n$ the subarray's receivers with $N_{jj} > 0$ (a receiver dead over
the whole group is removed from the matrix). The scaling makes $P$
dimensionless and 1 everywhere for white noise ($C = I$); a plane
wave peaks above 1, and the peak's height depends on $\varepsilon$
and the noise, so $P$ is a contrast, not a semblance. Autos are not
excluded (the inverse needs the diagonal) and `dmax=` does not
apply (a masked matrix is not positive definite); `est=capon` with
`dmax=` is refused by name. The panel is the mean over bins.

**Added 2026-10-20 11:09 MDT** (the 2026-10-15 review, M4): at a
bin where no receiver of the subarray has energy,
$\operatorname{tr} C = 0$, the loading adds nothing, and $C_L$ is
singular, so its factor fails. That beam (a panel, or a group's
source map) is written as zeros, its peak row kept as sect. 2.5
says, and stderr counts these beams apart, naming the failed
factor, never as the `nmin=` zeros of sect. 2.5.

### 2.4 The relationship to `beamsteer`

`beamsteer`'s panel over one window is
$\sum_k |\sum_j e_j^* S_j(f_k)|^2 / (n \sum_k \sum_j |S_j(f_k)|^2)$,
the per-bin semblance weighted by each bin's trace energy (its
`main.c`; the manual's "summed over the bins" is this ratio). When
every $|S_j(f_k)|$ is equal (a flat-spectrum synthetic), the autos
are $n |S|^2$ and the cross terms are the Bartlett numerator, so

$$\text{beamsteer} = \frac{1}{n} + \frac{n - 1}{n}\thinspace \bar B,$$

$\bar B$ the mean over bins, which is `arraybeam`'s panel. B1 holds
the two tools to this identity on a delayed-delta synthetic (all
$|S_j(f)| = 1$), `whiten=n`, every receiver, no `dmax=`, one
reference point at the centroid.

### 2.5 Reference points and subarrays

With no `refs=` there is one reference point, the receivers'
centroid, and the subarray is every receiver. With `refs=` (float,
$n_1 = 2$, $n_2$ = reference points, metres, the layout of
`recs=`) each reference point $r$ has a subarray: the receivers
within `radius=` of it, or the `knear=` nearest (one of the two,
not both; neither means every receiver). A subarray with fewer than
`nmin=` receivers live somewhere in the group, or with no entering
pair, writes a zero panel and a peak row of zeros but for its
$n_\text{live}$ (sect. 2.6), which keeps the subarray's live count
as a diagnostic, and stderr counts them once (**corrected
2026-10-20 11:09 MDT**, the 2026-10-15 review, N12: the tool has
always kept the count, and B5 holds it to numpy).

The point-source beam uses the whole array (every receiver, `dmax=`
honoured under Bartlett) and one map per group. A group with fewer
than `nmin=` receivers live in it, or with no entering pair, writes
a map of zeros, and stderr counts these maps on a line of their own
(**added 2026-10-20 19:31 MDT**, the 2026-10-15 review's response, sect. 6: the
zero map was written with no word).

### 2.6 Peaks and the 180-degree hazard

The peak is the panel's largest grid value (no sub-grid
refinement; `np=` sets the resolution). Its row is
$(p_x, p_y, v, \beta, P, n_\text{live})$: the slowness in s/m, the
apparent velocity $v = 1/|\vec p|$ in m/s (0 when the peak sits at
the origin), the backazimuth

$$\beta = \operatorname{atan2}(-p_x, -p_y) \text{ in degrees, } [0, 360),$$

clockwise from north of the direction the wave comes from ($\vec p$
reversed, ADR 0056's conversion, with $x$ east and $y$ north), the
peak value, and the subarray's live receivers. B6 closes the hazard
by construction: a wave travelling south (${\vec p = (0, -|p|)}$)
must give $\beta = 0$.

## 3. Interface

```
gbarraybeam recs=recs.rsf pmax=... [np=51] [fmin=0] [fmax=nyquist]
            [whiten=n] [stack=n] [est=bartlett] [load=0.01] [dmax=0]
            [refs=] [radius=0] [knear=0] [nmin=3] [peakout=]
            [snx= sny= sox= soy= sdx= sdy= vel=|vels= srcout=]
            [device=auto] [mem=] in.rsf out.rsf
```

Outputs: `out.rsf`, $p_x$ on axis 1, $p_y$ on axis 2 (s/m, each
$-$`pmax=` to `pmax=` over `np=` points, odd so the grid has a
centre), windows on axis 3 (one under `stack=y`), reference points
on axis 4; axes 1 to 3 are `beamsteer`'s. `peakout=`, six values on
axis 1, reference points on axis 2, windows on axis 3. `srcout=`,
source $x$ on axis 1 and $y$ on axis 2 (metres, the grid `snx= sox=
sdx=` and `sny= soy= sdy=`), windows on axis 3; written only when
the source grid is given, and then `vel=` (m/s, constant) or
`vels=` (float, $n_1 = 2$: $f$ in Hz then $c$ in m/s, $n_2$ points,
interpolated linearly in $f$ and held flat outside) must be given.
The window axis of all three is the input's axis 3, its `o3` and
`d3` and, when it has them, its label and unit (the label is
`Window` when it has none); under `stack=y` the one sample starts at
the input's `o3` and its `d3` is the input's `d3` times its `n3`,
the span the stack covers (amended 2026-12-01 14:25 MST, core issue
gabbro-ca/gabbro#176: until then every output carried `o3=0`,
`d3=1` and the label `Window`, whatever the input held).
The header carries `arraybeam_est`, `arraybeam_whiten`,
`arraybeam_dmax` and `arraybeam_peak` (the row's order).
The conventions go with the files, by D6 of the core's
`docs/specs/surface-wave-v1.md` (amended 2026-12-18 16:51 MST,
gabbro-passive#21): the panel and the peaks carry
`arraybeam_slowness=propagation` ($\vec p$ points the way the wave
travels, as the core's `beamsteer_slowness=propagation` says), and
the peaks carry `arraybeam_baz=clockwise` ($\beta$ counted clockwise
from north, $+y$, to the direction the wave comes from, sect. 2.6).
A file written before the keys has both conventions all the same,
the only ones `arraybeam` has had.

Memory: the input is held whole, and the CSDM of one group is
$n_k\thinspace n_2^2$ complex doubles; the need is stated against `mem=`
before any allocation. Float data only.

**Amended 2026-12-03 17:58 MST** (gabbro-ca/gabbro#180, its second
box, the outside review of 2026-12-01): the check counted the CSDM
once under Bartlett, while both backends hold it and, beside it, the
matrix the beam is a quadratic form of (sect. 2.3), each
$16\thinspace n_k n_2^2$ bytes under either estimator. The need is now
the count of every array as the tool and the backend that runs
allocate it, in bytes, with $n_g$ the groups, $n_r$ the reference
points, $n_p$ = `np=`, $n_s$ = `snx=` times `sny=`, and $n_v$ the
points of `vels=`:

- the tool itself: the input, $4\thinspace n_1 n_2 n_3$; the panels,
  $4\thinspace n_p^2 n_g n_r$; the peaks, $24\thinspace n_g n_r$; with
  a source grid the maps, $4\thinspace n_s n_g$, and $c(f)$,
  $8\thinspace n_k$; the tables of `recs=`, `refs=` and `vels=` in
  double, $16\thinspace (n_2 + n_r + n_v)$;
- either backend: the CSDM and the beam's matrix,
  $32\thinspace n_k n_2^2$; the pair counts and the pair mask,
  $5\thinspace n_2^2$; the bins' weights, $8\thinspace n_k$; the live
  flags and the subarray, $5\thinspace n_2$; under `est=capon` the
  factor and its inverse, $32\thinspace n_2^2$ (at the whole array's
  size, the most a subarray reaches); under `knear=` its flags, $n_2$;
- the cpu backend: one transform, $8\thinspace n_1$; a window's band
  spectra and the steering phasors, $32\thinspace n_k n_2$;
- the cuda backend, on the host: one window in double,
  $8\thinspace n_1 n_2$; the source distances, $8\thinspace n_m n_2$,
  and the beam values, $8\thinspace n_m$, with
  $n_m = \max(n_p^2, n_s)$; the subarray's offsets, $16\thinspace n_2$.

The transforms' own plans and the card's memory are not counted. A
run is refused when the count is past `mem=` and runs when it is not,
to the byte. Under Bartlett the count is $16\thinspace n_k n_2^2$
bytes more than it was (and the smaller arrays), so a `mem=`, or a
job's memory limit, that the old count fitted by less than that is
now refused before any allocation, where the tool used to start and
take the memory anyway.

## 4. Verification, the plan this spec is

Synthetic fixtures only, never the maintainer's data. Every anchor
runs the cpu backend against a numpy construction of sect. 2
(`tests/test_arraybeam.py`); the plane waves and point sources are
delayed in the frequency domain, so the delays are exact.

- **B1, `beamsteer` identity.** A delayed delta on an irregular array
  of 12 receivers; `beamsteer`'s panel equals
  $1/n + (n-1) B / n$ to 1e-5, when the core's `gbbeamsteer` is
  built beside the tests (skipped out loud when it is not), and a
  numpy semblance holds the same identity regardless.
- **B2, a plane wave with 20 per cent of the traces missing.** Six
  windows, an irregular array, a fifth of the station-windows dead
  (NaN, Inf, or all zero, mixed): the stacked `whiten=y` and
  `whiten=n` panels peak at the plane wave's grid point with
  $B = 1$ to 1e-6, the peak row carries its slowness and
  backazimuth, $n_\text{live}$ counts right, and the whole panel
  matches numpy to 1e-6; `stack=n` panels match window by window.
- **B3, two plane waves.** Two waves of equal amplitude from
  backazimuths 20 degrees apart on a 16-receiver, 1 km array at 2 to
  6 Hz with noise: Capon's panel has two local maxima within one
  grid step of each wave, and its value midway between them,
  relative to the panel's range, is below Bartlett's; both panels
  match numpy.
- **B4, a point source.** A source inside and one outside a
  20-receiver array at constant $c$ and at a $c(f)$ table: the
  source map peaks within one grid step of the source under
  Bartlett and under Capon, and matches numpy.
- **B5, local beams.** A point source inside a 150-receiver, 4 km
  array with `refs=` on a grid and `radius=` 500 m: at every
  reference point at least 800 m from the source the local peak
  vector points away from it (the angle between $\vec p$ and
  $\vec x_r - \vec x_s$ under 15 degrees; a subarray spanning a
  wide azimuth from the source fits a plane wave off the radial, so
  the radius is kept to a third of the distance); a distant plane
  wave gives every local peak at the same grid point.
- **B6, the 180-degree hazard.** A wave travelling south peaks at
  $(0, -|p|)$ and its peak row says $\beta = 0$; travelling east,
  $\beta = 270$.
- **B7, the pair-distance limit.** On the B2 synthetic, `dmax=` at
  half the aperture leaves $B = 1$ at the peak, the panel matches
  numpy with the same pair set, and `dmax=` below the smallest
  separation leaves no entering pair, so the panel is zeros and
  stderr says so.
- **B8, cpu/gpu agreement.** The cuda backend against the cpu on
  a 24-receiver, 8-window synthetic (a plane wave, a point source,
  noise, a NaN trace and a zero trace) under six settings: whitened
  and not, stacked and per window, Capon, `dmax=`, local beams, a
  source map; panels, peaks and maps to 1e-4 of their largest value,
  the house gate. Skipped out loud without a card; `make agreement`
  makes the skip a failure.
  Added 2026-12-02 10:17 MST (gabbro-ca/gabbro#177): a card the build
  holds no kernel image for counts as no card, asked of the tool's own
  kernels before any output (`cudaFuncGetAttributes`), so
  `device=auto` takes the cpu with the notice and `device=cuda`
  refuses, both naming the card and the `CUDA_ARCH` to rebuild with
  (the xcorr spec, A7); B8's skip gives the tool's own reason, and the
  refusal and the fallback are checked on such a card too.
- **Refusals**: `recs=` and `pmax=` missing, `np=` even, `radius=`
  with `knear=`, `est=capon` with `dmax=`, a source grid without a
  velocity, `refs=` of the wrong shape.
- **The memory count** (added 2026-12-03 17:58 MST,
  gabbro-ca/gabbro#180): under five settings (Bartlett with a beam
  per window; Capon, stacked; three reference points with `knear=`;
  a source map under `vel=`; a source map under `vels=`, stacked) the
  tool is refused at a `mem=` one byte under the count of sect. 3,
  naming `mem=` before any output, and runs at the count; the count
  made before, the CSDM once, is refused. The cpu backend's count is
  held here; the cuda backend's is held the same way when a card is
  present, and not otherwise.

## 5. Deferred

- The cuda backend is written, not deferred: `arraybeam_cuda.cu`
  does the per-window transforms (cuFFT D2Z batched over
  receivers), the band extraction and whitening, the CSDM
  accumulation and normalisation, and the steering sums (one grid
  point per thread, the phasors by `sincos` per receiver and bin)
  on the card, all in double; the subarrays, the pair masks, Capon's
  inverse and the peaks are the host core of `arraybeam_cpu.c` that
  both backends call (`arraybeam_subarray`, `arraybeam_matrix`,
  `arraybeam_peak`). The beam kernel takes the receivers eight at a
  time on each side of the quadratic form, holds the tile's phasors
  in registers, and steps them by one complex multiply per bin when
  the phase is linear in the bin (a plane wave, or a point source
  under one $c$), so the `sincos` count per grid point is
  $2 n_s^2 / 8$ rather than $n_s^2 n_k$; a $c(f)$ table keeps the
  per-bin `sincos` (amended 2026-10-15 11:30 MDT). One thread per
  (grid point, left tile), the partial forms reduced by a second
  kernel, so a 51 by 51 grid over 1812 receivers runs some 590,000
  threads rather than 2601 (amended 11:45 MDT, after the first
  timing on a V100: 53 s per whole-array window with one thread per
  grid point, against about 35 min on one cpu core; the same 57 s
  with the tiles, so the bound was memory: every grid point streamed
  the 2.6 GB matrix). Each 8 by 8 by 16-bin piece of the matrix is
  therefore staged in shared memory once per block of 256 grid
  points (amended 12:00 MDT), one read per block rather than one per
  grid point: 8.6 s per whole-array window on the V100 against
  38 min 20 s on one cpu core (measured 12:30 MDT, g001), B8 passing;
  about 6 s of the 8.6 are the host's matrix build and the two
  2.6 GB copies, the next lever if one is ever needed. Capon's
  inverse stays on the host, $n_s^3$ per bin: a device solve is the
  next step if whole-array Capon at Kilauea size is wanted. One
  device (`cudaSetDevice(0)`).
- Sub-grid refinement of the peak; a polar slowness grid (ADR 0056
  keeps Cartesian); amplitude-weighted (spreading-corrected)
  matched field; Capon under a pair-distance limit; MUSIC.

## 6. Decisions taken here, and what is flagged

- `whiten=n` is the default so the plain tool reduces to
  `beamsteer`'s identity (B1); the Kilauea flow sets `whiten=y`.
- The panel is the plain mean over bins; `beamsteer`'s is weighted
  by each bin's trace energy. The two agree on flat spectra (B1).
- The backazimuth is computed in the tool because the prompt asks
  for it per reference point; ADR 0056's consequence that the polar
  picture is the plot's stands for `beamsteer`.
- Open: whether the point-source beam should also run per
  reference point (local matched field); whether `peakout=` should
  carry the second-highest peak for two-source windows.

## 7. Papers

- Capon, J., 1969, High-resolution frequency-wavenumber spectrum analysis: Proceedings of the IEEE, 57, 1408-1418, doi:10.1109/PROC.1969.7278.
- Lacoss, R. T., Kelly, E. J., and Toksöz, M. N., 1969, Estimation of seismic noise structure using arrays: Geophysics, 34, 21-38, doi:10.1190/1.1439995.
- Rost, S., and Thomas, C., 2002, Array seismology: Methods and applications: Reviews of Geophysics, 40, 1008, doi:10.1029/2000RG000100.
- Bucker, H. P., 1976, Use of calculated sound fields and matched-field detection to locate sound sources in shallow water: The Journal of the Acoustical Society of America, 59, 368-373, doi:10.1121/1.380872.
- Baggeroer, A. B., Kuperman, W. A., and Mikhalevsky, P. N., 1993, An overview of matched field methods in ocean acoustics: IEEE Journal of Oceanic Engineering, 18, 401-424, doi:10.1109/48.262292.
- Corciulo, M., Roux, P., Campillo, M., Dubucq, D., and Kuperman, W. A., 2012, Multiscale matched-field processing for noise-source localization in exploration geophysics: Geophysics, 77, KS33-KS41, doi:10.1190/geo2011-0438.1.
- Gal, M., Reading, A. M., Ellingsen, S. P., Koper, K. D., Gibbons, S. J., and Näsholm, S. P., 2014, Improved implementation of the fk and Capon methods for array analysis of seismic noise: Geophysical Journal International, 198, 1045-1054, doi:10.1093/gji/ggu183.
- Cole, S. P., 1995, Passive seismic and drill-bit experiments using 2-D arrays: PhD thesis, Stanford University (SEP-86).
- Neidell, N. S., and Taner, M. T., 1971, Semblance and other coherency measures for multichannel data: Geophysics, 36, 482-497.
