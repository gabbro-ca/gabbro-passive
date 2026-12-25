# The ambient-noise correlator: spec, v1

Updated 2026-12-24 20:20 MST

**Status: spec, written 2026-09-14, before any code**, per the
spec-before-code rule: this document is the verification plan the
implementation is held to, and real data holds the veto.
**2026-09-15: the cuda backend landed, A7 is in ci on the card
runner, and the roofline baselines are recorded (sect. 6, on the
V100 and the RTX 4000; an A100 baseline waits on a card).**
**2026-09-17: the masters run in batches sized to the backend's
memory and the host holds the product alone (sect. 7, the memory
addendum; anchor A9), after the WA DNR full run was cancelled for
memory.**
**2026-09-24, 21:41 MDT: sect. 11 item 6 flags the normalization
denominator's variance.** Both `norm=decon` and `norm=coherency`
divide by a raw single-window periodogram, whose relative error is
about 100 percent at every frequency however long the window; the
question of smoothing it is raised, not decided, and nothing in
this spec changes until it is.
**2026-09-23, 17:00 MDT: the cross-coherency estimator joins
deconvolution as `norm=coherency` (sect. 3, the estimator and its
water level; sect. 4, the shortcut stays exact under it; anchor
A10; sect. 11, item 5), so the correlator can be compared like for
like against a reference product built with coherency.**
**2026-09-26, 07:59 MDT: the review fixes of the 2026-09-25 external
and 2026-09-26 internal reviews**, each dated where it lands: the
zero-power rule (sect. 3; anchor A11); `ellipticity` refuses a
coherency volume and, under `side=`, a volume whose `o1` is not zero
(sect. 8); `rotate=y` refuses two receivers at one point (sect. 3); the header
records the window count, `xcorr_nwin=`, and a capped `maxlag=` is
said on stderr (sect. 2); the correlation is stated circular, with
its remedy and the lags written (sect. 3); the transverse
handedness is pinned, $\hat T = \hat Z \times \hat R$ (sect. 3).
**2026-09-26, 10:59 MDT: `norm=coherency` is renamed `norm=whiten`**,
by the maintainer's ruling on the 2026-09-25 external review, 3.7:
what is built is per-window spectral whitening, not Prieto and
others' coherency (sect. 3, the amendment; sect. 8; sect. 11,
item 5). The old name is refused by name, and `norm=prieto` is
reserved for the ensemble estimator, not built.
**2026-11-17 16:30 MST: the transverse turns clockwise from the radial**, by the
maintainer's ruling of that day: $\hat T = \hat R \times \hat Z$
with $\hat Z$ up, the convention of SAC, ObsPy and Aki and Richards
(right-handed with $z$ down), and of gabbro's SPECFEM3D bridge. The
counterclockwise transverse pinned on 2026-09-26 was gabbro's alone:
the WA DNR reference and the Kilauea prototype both take T clockwise,
and the comparison against them found every block with one T index
of the other sign. The header records it as
`xcorr_transverse=clockwise` under `rotate=y`; a rotated volume
without the key predates this and has the counterclockwise T (negate
RT, TR, TZ, ZT, and TP, PT, to convert it). Sect. 3 and anchor A3
are amended in place.

**Corrections of 2026-09-14, from building the cpu backend the
same day.** Recorded inline at their sections, dated, in the
tradition the segy spec set:

1. *The grammar* (sect. 2): inputs are positionals and the output
   is `out=`, `-o`, or stdout, matching the core's variable-input
   tools (`cat`, `add`); the drafted `in2=`-style keys and the
   positional output are gone, and `opt=` is dropped from v1 (the
   upstream windowing controls the length).
2. *The symmetry conditions* (sect. 4): with components as the
   inputs, both correlation roles always draw from the same data
   set, so the same-file condition is structural and the shortcut
   turns on `sym=y` with the full master set and `decon=n`.
3. *The sign rule's fixed points* (sect. 4): the $(-1)^h$ factor
   turns with the pair azimuth, so it applies only across two
   distinct stations. A station paired with itself has no
   direction to flip; every self-pair block obeys the plain
   conjugate relation with $+$, whatever its components. Anchor
   A4 tests exactly this, and found it.
4. *The RMS curve on uncorrelated noise* (sect. 5): with the
   self-pairs inside the norm the curve does not decay to zero;
   it falls toward the flat autocorrelation floor and sits there.
   Anchor A6 fits the tail to flatness and the head to descent. Sources:
the maintainer's target-design directive of 2026-09-14 and the
corrections that followed it, recorded in the core's
`docs/design/cwp-cteam-audit.md` ("The xcorr line" and its
continuation); the device story
(core `docs/design/gpu-device-story.md`); ADR 0015's phase 7 exit.

**Corrections of 2026-09-15, to sect. 8 before the ellipticity
code**, from working the surveyed formula through a retrograde
synthetic:

5. *The factor of one half*: the surveyed numerator sums the
   receiver-side (ZR) and master-side (RZ) estimates, which agree
   in sign, so the ratio as first written returned twice $H/V$.
6. *The water level*: $C_{ZZ} + \varepsilon\thinspace\mathrm{mean}|C_{ZZ}|$
   shifts a complex denominator along the real axis and can place
   a zero rather than prevent one. The regularized form is the
   correlator's own, $\overline{C_{ZZ}}$ over
   $|C_{ZZ}|^2 + \varepsilon$ times its mean.
7. *The sign*, pinned against sect. 3's lag sentence, and the
   field geometry under which the ratio is $H/V$ at all.
8. *Deconvolved volumes are refused*: `decon=y` turns the
   master-side estimate into $V/H$.

## 1. One tool, and where it lands

**`xcorr`**: frequency-domain cross-correlation of windowed
ambient spectra between master and receiver stations, stacked over
windows, on any component count. One tool replaces the whole
ladder the audit surveyed (`auto`, `allcomp`, `all4obncomp`,
`multicomp`, the v2 through v8 development history: the seven
largest files alone are about 8400 lines, nearly all duplicated).

The six requirements, from the directive and the 2026-09-14
ellipticity ruling:

1. one component, single data input plus locations;
2. three inputs with per-pair rotation, nine output blocks;
3. four inputs (N, E, Z, P), sixteen output blocks;
4. multi-GPU throughout, unconditional;
5. Hermitian symmetry exploited wherever it is exact, and only
   there;
6. Rayleigh-wave ellipticity as a consumer of the nine-component
   output (sect. 8), which is also what fixes the rotation
   convention.

**The whole tool lives in this repository, cpu backend included.**
One `tool.toml` with a `[device]` table, one shared numerical
core, cpu and cuda backends that are dispatch and memory movement
only. The cpu backend is the agreement gate's reference and the
no-card fallback, never a separate program: `Mhvsr.c` and
`Mhvsr_gpu.c` were 683-line copy-paste twins and that defect is
not reproduced. This refines ADR 0015's "CPU programs land as
core registry tools" for this one tool; splitting its backends
across two repositories would recreate the twins with a version
skew added. Flagged for the maintainer with this spec.

## 2. Interface

Inputs are windowed spectra, not continuous data: the QC chain
and a windowed forward FFT (core tools) run upstream, and this
tool never windows, tapers, or whitens a trace. The input contract:

- positional inputs (correction 1): complex float32 cubes,
  `n1` = frequency (Hz axis, as `fft1` writes it), `n2` =
  receivers, `n3` = windows. All inputs congruent in shape and
  axes. Component count $n \in \lbrace 1, 3, 4\rbrace$ is inferred from the
  input count; the component order is pinned as N, E, Z (three)
  and N, E, Z, P (four). The output is `out=`, `-o`, or stdout,
  never a positional, the core's grammar for variable-input
  tools.
- `recs=`: float, `n1=2` (x, y in meters, easting then northing),
  `n2` = receivers. Required for `rotate=y`, optional otherwise.
- `masters=`: int, station indices to use as masters
  (0-based, axis-2 index). Default: every receiver.

Parameters, beyond the generated `device=`:

| param | type | default | meaning |
|---|---|---|---|
| `rotate` | bool | `n` | per-pair rotation of horizontals to R, T ($n \ge 3$ only) |
| `dtheta` | float | `0` | added to every pair azimuth, degrees |
| `decon` | bool | `n` | deconvolve by the master's power spectrum |
| `norm` | enum | `none` | added 2026-09-23: the per-window normalization, `none`, `decon`, or `whiten` (sect. 3; `coherency` until 2026-09-26, now refused by name); `decon=y` is a synonym for `norm=decon` |
| `eps` | float | `1e-4` | decon water level, dimensionless (sect. 3); from 2026-09-23 the whitening water level too, same meaning |
| `sym` | bool | `y` | exploit Hermitian symmetry where exact (sect. 4) |
| `domain` | string | `freq` | `freq`: native $C(\omega)$; `time`: inverse FFT to lags |
| `maxlag` | float | full | `domain=time`: keep lags in $[-\tau, +\tau]$ seconds; past the lags the window holds it is capped, and from 2026-09-26 stderr says so with the value used; the lag count is decided in double, so a `maxlag=` past what an int holds (`1e300`, `inf`) saturates to the full axis on every architecture; from 2026-10-20 11:13 MDT a given negative or `nan` value is refused by name rather than read as the full axis an omitted one gives (the 2026-10-15 review, N12) |
| `rms` | bool | `n` | also write the RMS convergence curve to `rmsout=` |
| `ngpu` | int | `0` | cuda backend: devices to use, 0 = all visible; at most 64, the most the backend drives, and from 2026-10-20 11:13 MDT stderr says once when more are visible or asked for (the 2026-10-15 review, N12) |

(`opt=` was drafted here and dropped by correction 1.)

Output: one file, `n1` = frequency (or lag time), `n2` =
receivers, `n3` = masters, `n4` = component blocks. Block order is
row-major over (master component, receiver component) in input
order, so three components give NN, NE, NZ, EN, EE, EZ, ZN, ZE,
ZZ, and `rotate=y` renames N, E to R, T in that same order. The
block names are recorded in the header (`xcorr_blocks=`), with
`rotate`, `dtheta`, `decon`, `eps`, and `sym` alongside, so the
volume is self-describing. `rmsout=` is an auxiliary output,
`n1` = window count $1..N_W$, one curve (sect. 5). Under
`norm=whiten` the header adds `xcorr_norm=whiten` beside
`xcorr_decon=0` (`xcorr_norm=coherency` from 2026-09-23 until the
rename of 2026-09-26); the two older modes' headers are unchanged,
so a volume written before 2026-09-23 reads as it did.
**Added 2026-09-26, 08:04 MDT** (the 2026-09-26 internal review, 4.7):
every volume records `xcorr_nwin=`, the window count $N_W$ the
stack summed over. Under `norm=none` and `norm=whiten` the stack
is a sum over windows (sect. 3), so its amplitude is read against
$N_W$ from the file alone; the key is added beside the others and
changes no sample.

A single-component run is the degenerate case: one block, no
rotation, and the naming carries no component letter.

## 3. Definitions, pinned

**Correlation.** For master $m$, receiver $r$, master component
$i$, receiver component $j$, window $w$, spectra $X$:

$$
C_{ij}(m, r;\ \omega) \mkern5mu=\mkern5mu \sum_{w} X_{i,m,w}(\omega)\thinspace
\overline{X_{j,r,w}(\omega)}
$$

The first index is always the master's component, the second the
receiver's. The stack over windows is inside the tool; there is
no separate stacking pass.

**Fourier convention.** The input spectra are what `fft1`
produces: forward transform with the negative exponent,
$X[f] = \sum_t x[t]\thinspace e^{-2\pi i f t/n}$, numpy's convention.
`domain=time` applies the matching inverse transform per block.
With that convention, if the master's record is the receiver's
delayed by $\Delta$ (${x_m(t) = x_r(t-\Delta)}$), the correlation
peaks at lag $\tau = +\Delta$: **positive lag is energy arriving
at the master later**. Anchor A2 (sect. 6) holds the
implementation to this sentence, so the convention can never
drift silently.

**The correlation is circular, and which lags exist** (added
2026-09-26, 08:06 MDT; the 2026-09-25 external review, 3.11). Each input
spectrum is the transform of its window's own $n$ = `fft1_n`
samples, so under `norm=none` the lag-domain stack is the circular
correlation

$$
c_{ij}(m, r;\ l) \mkern5mu=\mkern5mu \sum_{w} \sum_{t=0}^{n-1}
x_{i,m,w}\big((t + l) \bmod n\big)\thinspace x_{j,r,w}(t),
$$

and energy at a lag beyond $n/2$ in magnitude wraps onto the other
side. The remedy is upstream and costs nothing here: `fft1 n1=`
zero-pads each window to $N$ before the transform, and then every
lag with $|l| \le N - n$ is the linear correlation, unwrapped; $N$
at least the window plus `maxlag=` in samples keeps the lags
`xcorr` writes clean, and $N \ge 2n$ keeps every lag clean. The
lags written are $l = -L, \dots, L$ of $\Delta t = 1/(n\thinspace d_1)$ with
$L = \lfloor (n - 1)/2 \rfloor$, or `maxlag=` rounded to samples when
that is fewer (sect. 2). For even $n$ the lag $n/2$ is not written:
on the circle it is $+n/2$ and $-n/2$ at once, the one sample that
belongs to neither side, so the axis stays symmetric with an exact
zero and each written lag is one sample of the circle. Whether to
write it at both ends is left to a ruling; the tool.toml states the
axis as built. Anchor A2 holds the axis and its values to the
direct circular correlation at even and odd $n$.

**Rotation.** The pair azimuth is
$\theta(m, r) = \operatorname{atan2}(y_r - y_m,\ x_r - x_m) + d\theta$, measured counterclockwise from east. Radial points
from master to receiver; transverse is radial rotated $90°$
clockwise seen from above, so (R, T, Z-down) is right-handed
(amended 2026-11-17 16:30 MST; counterclockwise before):

$$
R = E\cos\theta + N\sin\theta, \qquad
T = E\sin\theta - N\cos\theta
$$

**Both stations rotate with the same pair azimuth**, which is
what the ellipticity consumer requires and what makes the
station-swap sign rule below hold. Swapping the stations turns
$\theta$ by $180°$, so $R \to -R$ and $T \to -T$ while $Z$ and
$P$ are unchanged.

**The handedness, pinned** (added 2026-09-26, 08:07 MDT; the 2026-09-25
external review, 3.12; amended 2026-11-17 16:30 MST). With $\hat Z$ up,

$$
\hat T \mkern5mu=\mkern5mu \hat R \times \hat Z, \qquad
\hat R \times \hat T \mkern5mu=\mkern5mu -\hat Z,
$$

which is the transverse of the two equations above: $\hat T$ points
$90°$ clockwise from $\hat R$ seen from above, and (R, T, Z) is
right-handed with Z down. It is the seismological convention (SAC's
rotation, ObsPy's `rotate_ne_rt`, Aki and Richards's frame with $z$
down), the one the WA DNR reference and the Kilauea prototype use,
and the one of gabbro's SPECFEM3D bridge. The map from (E, N) to
(R, T) is then a rotation composed with a reflection (determinant
$-1$): $\theta = 0$ gives $R = E$, $T = -N$. The other choice,
$\hat T = \hat Z \times \hat R$, which this spec took from
2026-09-26 to 2026-11-17 16:30 MST, differs by the sign of every block with one $T$
index (RT, TR, TZ, ZT, and TP, PT with four components), RR, TT, ZZ
unchanged. Anchor A3 holds the convention with $\hat T$ from a cross
product, independently of the formula, and the header records it
(`xcorr_transverse=clockwise`).

**Receivers at one point** (added 2026-09-26, 08:03 MDT; the 2026-09-26
internal review, 4.1). Two distinct receivers at one coordinate
have no pair azimuth: $\operatorname{atan2}(0, 0) = 0$ gives them
east in both orders, so the rotation of the pair is an undefined
angle applied as a definite one, and the swap turns nothing, so the
$(-1)^h$ of sect. 4 fills the mixed vertical-horizontal blocks with
the wrong sign. Under `rotate=y` the tool refuses a `recs=` in which
two distinct receivers share a coordinate, before any output, naming
the two receivers and the point. A station paired with itself keeps
the self-pair rule (radial east turned by `dtheta`, sect. 8).

**Deconvolution.** `decon=y` makes the master a virtual source:

$$
C^{dec}_{ij}(m, r;\ \omega) \mkern5mu=\mkern5mu \sum_{w}
\frac{X_{i,m,w}(\omega)\thinspace \overline{X_{j,r,w}(\omega)}}
{\mkern5mu|X_{i,m,w}(\omega)|^2 \mkern5mu+\mkern5mu \varepsilon\thinspace
P_i(\omega)\mkern5mu}
$$

with the water-level reference
$P_i(\omega) = \operatorname{mean}\nolimits_{m,w} |X_{i,m,w}(\omega)|^2$,
the per-frequency mean master power, so `eps=` is dimensionless
and independent of the input's amplitude normalization. The
denominator depends on which station plays the master, which is
why no symmetry shortcut exists under `decon=y` (sect. 4).

**Per-window whitening** (added 2026-09-23, 17:00 MDT, as
cross-coherency; renamed 2026-09-26, the amendment below).
`norm=whiten` normalizes each window's cross-spectrum by both
amplitude spectra: the spectral whitening of Bensen and others
(2007) applied per pair and window, inside the stack, rather than
per trace upstream:

$$
C^{wh}_{ij}(m, r;\ \omega) \mkern5mu=\mkern5mu \sum_{w}
\frac{X_{i,m,w}(\omega)\thinspace \overline{X_{j,r,w}(\omega)}}
{\mkern5mu|X_{i,m,w}(\omega)|\thinspace|X_{j,r,w}(\omega)| \mkern5mu+\mkern5mu \varepsilon\thinspace
A_{ij}(\omega)\mkern5mu}, \qquad
A_{ij}(\omega) \mkern5mu=\mkern5mu \sqrt{P_i(\omega)\thinspace P_j(\omega)}
$$

with $P_i(\omega)$ the per-frequency mean master power of the
deconvolution paragraph (the horizontals sharing $(P_N + P_E)/2$
under `rotate=y` as there), so $A_{ij}$ is the rms amplitude
product over the masters and windows, both modes take their
reference from the same first pass, and `eps=` keeps one meaning
across modes: a fraction of the per-frequency mean level, never an
absolute. Every window contributes a phasor of unit magnitude per
frequency (to within the water level), so the stack is phase
alone: the amplitude the raw stack carries and the virtual-source
scaling of deconvolution are both removed, and $|C^{wh}| \le N_W$
counts how consistently the pair's phase repeats across windows.
An average over windows would put $1/N_W$ in front; here the stack
stays a sum like the other two modes, and the count enters through
the RMS curve's $1/N_W$ (sect. 5). The denominator
is symmetric in the pair: $|X_m|\thinspace|X_r|$ and $\sqrt{P_i P_j}$ do
not depend on which station is the master, and the station swap's
rotation by $180°$ changes signs and not magnitudes, so the
involution of sect. 4 holds under whitening and the shortcut stays
available there (sect. 4, the addendum).

**Amendment, 2026-09-26, 10:59 MDT: the name, `norm=whiten`.** The
2026-09-25 external review (3.7) found that the paragraph above
defines per-window spectral whitening, not the coherency of Prieto,
Lawrence and Beroza (2009): each window's cross-spectrum is divided
by that window's own amplitude product before the stack, where
Prieto and others normalize the ensemble cross-spectrum by ensemble
powers, so the two agree in phase and not in amplitude, and the
like-for-like comparison of sect. 11 item 5 compared two
estimators. The maintainer ruled on 2026-09-26 (the core's
`docs/design/critic-review-2026-09-26.md` sect. 9a, item 11):
"rename, and add the ensemble estimator as `norm=prieto` when
wanted". The estimator is therefore `norm=whiten`: the name says
what is built, the whitening of both spectra of each window, per
pair and inside the stack (a verb, as `decon` is), and it claims no
published estimator whose amplitude it does not reproduce. Nothing
numerical changes: the formula, the water level, the shortcut and
every sample of a volume are as before, and its header differs only
in `xcorr_norm=whiten`. `norm=coherency` is not kept as an alias, so
no command line goes on reading as the estimator it is not: it is
refused by name, before any output, with a sentence giving the new
name. A volume written before the rename says
`xcorr_norm=coherency`, and `ellipticity` refuses it as it refuses
`xcorr_norm=whiten` (sect. 8). `norm=prieto` is the name reserved
for Prieto and others' ensemble estimator; it is not built, and
until it is, it is refused as any unknown `norm=` is.

**Zero power** (added 2026-09-26, 07:59 MDT; the 2026-09-25 external
review, 3.5). A window's denominator can vanish at a bin: under
`norm=decon` it is zero exactly when $|X_{i,m,w}(\omega)| = 0$ and
$P_i(\omega) = 0$, under `norm=whiten` exactly when
$|X_{i,m,w}(\omega)|\thinspace|X_{j,r,w}(\omega)| = 0$ and
$A_{ij}(\omega) = 0$, and in both cases the numerator
$X_{i,m,w}\overline{X_{j,r,w}}$ is zero with it. Such a window adds
nothing to the stack at that bin, which is the rule `ellipticity`
applies where its own denominator vanishes (sect. 8, $\alpha = 0$):

$$
C^{dec}_{ij}, \mkern5mu C^{wh}_{ij} \mkern5mu=\mkern5mu \sum_{w:\ D_w(\omega) > 0}
\frac{X_{i,m,w}(\omega)\thinspace \overline{X_{j,r,w}(\omega)}}{D_w(\omega)}
$$

with $D_w$ the mode's denominator. A master set dead in every window,
a band the input never filled, and the empty DC and Nyquist bins of
a synthetic are the cases; the tool wrote $0/0$ there, NaN with exit
0, and `domain=time` spread it over every lag. The cpu backend
decides in double, the cuda backend in float32, both on
$D_w > 0$. Anchor A11.

**Input that is not finite** (added 2026-12-24 20:20 MST;
gabbro-ca/gabbro-passive#25). A station whose spectra hold a sample
that is not finite in window $w$, in any component, is left out of
that window: its spectra there are read as zeros, every component,
so every pair with that station adds nothing for $w$, and the window
is left out of the reference power, which is then the mean over the
master windows that remain,

$$
P_i(\omega) \mkern5mu=\mkern5mu \frac{1}{|L|} \sum_{(m, w) \in L}
|X_{i,m,w}(\omega)|^2
$$

with $L$ the (master, window) pairs left in, and zero when none is.
stderr counts the station windows left out, in the words of the core's
`ftan` for a trace (gabbro-ca/gabbro `docs/specs/ftan-eikonal-v1.md`
sect. 3 item 6), and `xcorr_nwin=` still records every window. Until
then one nan, from a gap filled with `fill=nan` or from another
program, made every pair of its station nan under `norm=none`, and
under `norm=decon` and `norm=whiten` made the reference power nan at
every frequency, so the zero-power test wrote zero for every window
of every pair: a volume of zeros at exit 0, with nothing on stderr.
The check is on the host, where both backends read their windows.
Anchor A12.

**The water levels on the device** (added 2026-12-02 10:27 MST;
gabbro-ca/gabbro#178, the outside review of 2026-12-01). Both
backends form the water levels in double from the double reference,
$\varepsilon P_i(\omega)$ under deconvolution and
$\varepsilon \sqrt{P_i(\omega)\thinspace P_j(\omega)}$ under whitening,
and the cuda backend receives them as a table rounded once to
float32. Until then the device formed them from the reference
rounded to float32, and the product $P_i P_j$ left float32's range
for powers below about $10^{-19}$: for spectra of amplitude
$10^{-12}$, the scale of displacement in metres, it is about
$10^{-48}$, below the least float32 subnormal, so the whitening water
level vanished on the card and each window whitened to a unit phasor
where the host held weak bins down. The window's own quantities stay
float32 on the device: the master's power
$\lvert X_{i,m,w}\rvert^2$ under deconvolution, the amplitudes under
whitening, and the product $X_{i,m,w}\thinspace\overline{X_{j,r,w}}$
leave float32's normal range together, for spectra below an amplitude
of about $10^{-19}$, so no other way of forming the power alone makes
the card agree there; that range would take a per-frequency rescaling
of the whole quotient, or double arithmetic on the device, which this
spec does not take. Measured on a V100 the same day, three components
of noise at `eps=0.1`: before the change the whitened stack parted
from the host's by about 43 percent at every amplitude from
$10^{-12}$ to $10^{-21}$; after it both estimators agree to about
$10^{-7}$ down to an amplitude of $10^{-19}$ and to
$2 \times 10^{-5}$ at $10^{-20}$, and part past the gate below that
($1.5 \times 10^{-3}$ at $10^{-21}$); deconvolution, whose water level
stayed in range, parts at the same amplitudes as before the change.
Anchor A7's weak cell holds the device at amplitude $10^{-12}$.

## 4. Symmetry, exactly as far as it is exact

The audit's correction section is the authority; restated here as
the implementation contract.

The raw correlation obeys the involution

$$
C_{ij}(A, B) \mkern5mu=\mkern5mu (-1)^{h}\ \overline{C_{ji}(B, A)}, \qquad
h = \text{#}\lbrace\text{horizontal components in } (i, j)\rbrace
$$

where the $(-1)^h$ factor appears only under `rotate=y` (the
station swap turns the pair azimuth by $180°$), **and only across
two distinct stations** (correction 3 above: a self-pair has no
azimuth to turn, so $A = B$ carries $+$ for every block). **The
station roles swap.** The relation never says $C_{RT} = C_{TR}$ at the
same (master, receiver) index: RT and TR at a fixed pair are
different physical quantities, their difference is signal
(Rayleigh-Love coupling, anisotropy, noise-field anisotropy),
and an implementation that symmetrizes them destroys the
measurement. The involution's only fixed points are $i = j$
together with $A = B$, so the available saving is a **factor of
two overall**, no more, multicomponent or not.

`sym=y` therefore takes effect only when all of the following
hold, and silently does nothing otherwise:

1. every input names the same file for both roles (one data set
   correlated against itself),
2. `masters=` is the full receiver set (both roles present for
   every pair),
3. `decon=n` (the denominator breaks the involution outright).

When active, the tool computes the pairs $(m, r)$ with
$r \ge m$ and fills $(r, m)$ by the involution during assembly,
across all blocks, including the off-diagonal ones via the
cross-block relation above. The existing code's narrower
diagonal-only `want_sym` is subsumed: the sign rule makes the
cross-block fill exact, and anchor A4 proves it numerically
before it is trusted.

**Addendum, 2026-09-23, 17:00 MDT.** Condition 3 reads
`norm=decon` off, not "no normalization": `norm=whiten` (then
`norm=coherency`) divides by a product the station swap leaves
alone (sect. 3), so the involution is exact there and `sym=y` takes
effect under it.
Anchor A10 holds the shortcut to the brute force under whitening
as A4 does under the raw stack.

## 5. The RMS convergence diagnostic

`rms=y` writes the convergence curve of Girard and Shragge
(2020, eqs 8-9; thesis eq 3.9), the normalized RMS of the
stacked correlation as a function of how many windows entered
the stack:

$$
C(N_W) \mkern5mu=\mkern5mu \frac{1}{N_W}\ \sqrt{\ \sum_{m,r,\omega}
\Big|\ \sum_{w \le N_W} X_{m,w}(\omega)\thinspace
\overline{X_{r,w}(\omega)}\ \Big|^2\ }
$$

evaluated on the single-component (or ZZ) correlation,
uncorrelated noise decaying as $1/\sqrt{N_W}$ and coherent
signal flattening the curve. Computed incrementally during the
stack (it is a running norm, not a second pass), summed on the
host across devices.

## 6. Verification, the plan this spec is

Reference tolerances follow the standing rules: cpu backend
against an independent numpy construction at `rtol=1e-6`
(float32 data, float64 accumulation in both the reference and
the cpu backend); cuda against cpu at **`rtol=1e-4`** over
elements with $|C| > 10^{-6} \max|C|$ (float32 accumulation on
the device, block order free to differ). The decon-on case is
gated explicitly, since it exercises the path with no symmetry
shortcut. `ngpu=1` and `ngpu=2` must agree to `rtol=1e-6`
(same arithmetic, different partition).

Anchors, each a fixture-scale test in ci:

- **A1, numpy exactness**: random complex cubes, every parameter
  combination that changes the math (`rotate`, `decon`, `sym`,
  `domain`, component counts 1, 3, 4, `masters=` subsets),
  against a straightforward numpy evaluation of sect. 3.
  Added 2026-09-26: `xcorr_nwin=` equals the input's window count under
  every `norm=` and in both domains; a `maxlag=` past the lags the
  window holds (at `fft1_n=10`, 100 s and the wrap's 5 s) is capped
  to them and stderr gives the value used, one at or inside them is
  silent; `maxlag=1e300` and `maxlag=inf` give the full axis, bit for
  bit the run without `maxlag=` (the 2026-09-25 external review, 4.6:
  it crashed here, and gave $n_1 = 5$ against $n_1 = 1$ across
  architectures).
- **A2, the lag convention**: a band-limited plane wave with
  known slowness across a synthetic line; the time-domain peak
  sits at $\tau = +\vec p \cdot \Delta\vec x$ with the sect. 3
  sign, master downstream. This is the only place the sign
  sentence is enforced; get it into ci before any real data.
  Added 2026-09-26: at `fft1_n` 7, 8, 9 and 10 the lag axis is
  $-L..L$ of $\Delta t$ with $L = \lfloor (n-1)/2 \rfloor$ and an
  exact zero, and every written lag equals the direct circular
  correlation $\sum_t x_m((t + l) \bmod n)\thinspace x_r(t)$ at `rtol=1e-6`;
  the tool's description says the correlation is circular, gives the
  padding remedy, and states the lag set.
- **A3, rotation**: purely radial synthetic motion gives energy
  in RR and none in TT (below $10^{-10}$ relative); an isotropic
  field's ZZ is invariant under `dtheta=`.
  Added 2026-09-26: motion along one fixed horizontal direction $u$ in
  phase with the vertical gives block $ij$ at pair $(m, r)$ equal to
  $(u \cdot \hat\imath)(u \cdot \hat\jmath) \sum_w |s|^2$ with
  $\hat T = \hat R \times \hat Z$ (amended 2026-11-17 16:30 MST; $\hat Z \times \hat R$ before) from numpy's cross product, at
  `rtol=1e-6` under `sym=y` and `sym=n`; a flipped transverse fails
  it where A1, A3's radial motion, and A4 pass.
  Added 2026-09-26: under `rotate=y` a `recs=` with two (or three)
  distinct receivers at one point is refused with both names and
  the point and no output, `sym=y` and `sym=n` alike; the same
  receivers a metre apart equal A1's reference.
- **A4, the involution**: brute-force both triangles with
  `sym=n`, rotation on, and verify
  $C_{ij}(A,B) = (-1)^h \overline{C_{ji}(B,A)}$ elementwise at
  `rtol=1e-6`; then `sym=y` equals `sym=n` at the same
  tolerance.
- **A5, decon**: numpy exactness (A1 covers it) plus the
  spectral fact: with one deterministic source and `decon=y`,
  the virtual-source gather's master-side spectrum is flattened
  within the water level.
- **A6, RMS curve**: equals the direct numpy evaluation exactly
  (`rtol=1e-6`); on uncorrelated Gaussian windows its tail fits
  $N_W^{-1/2}$ within 10 percent.
- **A7, cpu/gpu agreement**: the gate, per the device story,
  running on any machine with a card (`make` target, ci on the
  gpu runner) over A1's fixture grid.
  Added 2026-09-26, 11:03 MDT (the maintainer's ruling on the device's
  float32 subnormal denominator: "check on a card with the
  zero-power cell of the xcorr anchors (A7)"): A11's zero-power cell
  with its water level subnormal in float32, station 0 empty at one
  bin in every window and the other stations at amplitude $10^{-11}$
  there, at `eps=1e-20`, so $\varepsilon P$ and
  $\varepsilon \sqrt{P_i P_j}$ are about $7.5 \times 10^{-43}$,
  positive in double and subnormal in float32, where the reciprocal
  overflows. Under both estimators and in both domains the device
  writes no NaN, adds nothing for the empty station, exactly as the
  host does, and agrees with the host.
  Added 2026-12-02 10:17 MST (gabbro-ca/gabbro#177, the outside review
  of 2026-12-01): a card counts as usable only when the build holds a
  kernel image it runs. The cuda build carries a cubin for each
  architecture of `CUDA_ARCH` (70, 75 and 80 by default) and the PTX
  of the highest, which the driver compiles at load for a newer card
  (the H100, sm_90). Before the tool selects its device it asks the
  runtime for the attributes of its own kernels on device 0
  (`cudaFuncGetAttributes`), which fails where no image runs; such a
  card counts as no card, so `device=auto` takes the cpu with the
  device story's notice and `device=cuda` refuses before any output
  exists, both naming the card, its architecture, and the
  `CUDA_ARCH` to rebuild with. Until then the first launch failed,
  after the output was open and under `device=auto` too. A7's skip
  gives the tool's own reason (it said "no cuda device visible"
  whatever the cause), and the device story's checks hold the
  refusal and the fallback on such a card. Device 0 is the card
  asked; on a node whose cards differ in architecture, a further
  device `ngpu=` takes still answers at its first launch, and the
  output is then discarded (gabbro-ca/gabbro#175).
  Added 2026-12-02 10:27 MST (gabbro-ca/gabbro#178): a weak input,
  three components of amplitude $10^{-12}$ at `eps=0.1`, under both
  estimators, rotated and not, in both domains. Its premises are
  checked first: the product of two of its reference powers is zero
  in float32, and the water level moves the whitened stack by far more
  than the gate's tolerance, so a device that loses it fails. The
  deconvolution cells, whose water level stays in float32's range at
  this amplitude, are the control (sect. 3, the water levels on the
  device).
- **A9, the batches** (added 2026-09-17): a `mem=` too small for
  one master's rows cuts the masters into batches of one, each a
  pass over the input, and too small for the product places every
  trace in the output file by seek; the result equals the
  one-batch run bit for bit on every placing path (the shortcut's
  fill, lags, a `masters=` subset, the RMS curve), and a pipe on
  either side is refused, not garbled.
- **A10, whitening** (added 2026-09-23, as coherency): numpy
  exactness over A1's grid with `norm=whiten` (component counts,
  rotation, `domain=time`); the phase synthetic: windows of known amplitude
  and phase, the amplitudes spanning three decades, at a water
  level small against their products, whose stack equals the sum
  over windows of the unit-magnitude cross-phases
  $e^{i(\phi_m - \phi_r)}$ at `rtol=1e-6`; a station made $2^{10}$
  times louder leaves that stack unchanged, and one window stacks
  to unit magnitude at every frequency; `sym=y` equals `sym=n`
  under whitening and the header says the shortcut ran; the RMS
  curve equals numpy; the batches equal one batch bit for bit;
  `decon=y` and `norm=decon` write equal volumes; `decon=y` beside
  another `norm=`, an unknown `norm=`, and a zero `eps=` are each
  refused. A7 carries the whitening cells, plain and rotated, and
  the `ngpu=1` against `ngpu=2` comparison.
  Added 2026-09-26 (the amendment of sect. 3): `norm=coherency` is
  refused by name, the message giving `norm=whiten`, before any
  output, and `norm=prieto` is refused, not built.
- **A11, zero power** (added 2026-09-26): the masters dead in the
  only window, the masters dead in one window of four and empty at
  one bin in all of them (the RMS curve too), and E1's synthetic
  (sect. 8) with its empty DC and Nyquist bins through `rotate=y`,
  each under `norm=decon` and `norm=whiten` and in both domains:
  exit 0, no NaN anywhere, equal at `rtol=1e-6` to A1's reference,
  which states the zero-power rule of sect. 3 rather than dividing,
  and the empty bins exactly zero.
  Added 2026-09-26: A7's subnormal cell on the host, its premise checked
  first (the water level subnormal in float32, its reciprocal
  infinite there): exit 0, no NaN, equal to the reference, and the
  empty station exactly zero, as a master and as a receiver.
- **A12, input that is not finite** (added 2026-12-24 20:20 MST): one nan and one
  inf, in two windows of two stations, single-component and through
  three components with `rotate=y`, under `norm=none`, `norm=decon`
  and `norm=whiten`, in both domains and with the RMS curve, and with
  the bad station not a master: exit 0, no NaN anywhere, equal at
  `rtol=1e-6` to A1's reference with those station windows zeroed and
  left out of the reference power, stderr counting them; under
  `norm=none` the pairs without those stations equal a run without
  them, bit for bit.
- **A8, the figure**: the CC+S panel and convergence curve of
  Girard and Shragge (2020), reproduced on the maintainer's
  data, black-box in scratch, committed nowhere (the standing
  test-data ruling). Real data holds the veto over this spec.

**Roofline** (ADR 0015: the target is stated against a measured
roofline for the correlator as built, never inherited from the
FD kernels). Procedure: measure achieved throughput with Nsight
Compute on the RTX 4000 (development) and on an A100 (Wendian,
when available) at three shapes: pair-poor (many frequencies,
few stations), pair-rich (a few hundred stations), and
window-streaming (input much larger than device memory). The
kernel's arithmetic intensity depends on how many pairs a
resident spectrum tile serves, so the measured roofline fraction
is recorded per shape, and the target number is written into
this spec after the first baseline run, with the measurement
kept in the repo beside it.

**Baseline, 2026-09-15, Tesla V100-SXM2-32GB (Wendian g002, one
device).** Wendian carries no A100, so the first baseline is the
V100's; `docs/roofline/xcorr-v100-2026-09-15.md` holds the table
and the raw Nsight Compute record, and `benchmarks/xcorr_roofline.py`
reproduces it. The stack kernel is memory-bound at every shape
(arithmetic intensity 0.56, 0.95, and 2.21 flop per dram byte
against a ridge near 15), and achieves this fraction of its own
memory roofline:

| shape | ncomp | nfreq | stations | windows | of the memory roofline |
|---|---:|---:|---:|---:|---:|
| pair-poor | 1 | 65537 | 8 | 64 | 85 percent |
| pair-rich | 1 | 513 | 400 | 64 | 71 percent |
| window-streaming (39 GB) | 3 | 2049 | 200 | 4000 | 71 percent |

**The development card, the same day: Quadro RTX 4000, 8 GB**
(`docs/roofline/xcorr-rtx4000-2026-09-15.md`). The streaming shape
is the script's `streaming-small`, 10 GB of input against 8 GB of
device memory, since the 39 GB shape's host accumulator does not
fit a desktop under the profiler.

| shape | ncomp | nfreq | stations | windows | of the memory roofline |
|---|---:|---:|---:|---:|---:|
| pair-poor | 1 | 65537 | 8 | 64 | 87 percent |
| pair-rich | 1 | 513 | 400 | 64 | 84 percent |
| window-streaming (10 GB) | 3 | 2049 | 100 | 2000 | 80 percent |

The smaller card sits higher against its own roofline at every
shape: its L2 is a larger fraction of the working set, so fewer of
the window-row re-reads reach dram. Both cards clear the target
below.

**The target: 70 percent of the measured memory roofline at each
of the three shapes, on each card measured**, the floor the kernel
as built already clears; a change that drops a shape below it is a
regression the baseline run catches. ADR 0015 holds: this is the correlator's
own number, not phase 11's.

Two findings the baseline records for the work after it. First,
the roofline the kernel is held to sits low because its dram
traffic is a multiple of the compulsory traffic: per launch the
kernel moves about 3.6 times (streaming), 8 times (pair-rich),
and 5 times (pair-poor) the bytes of one accumulator
read-modify-write plus one read of the window batch. The excess
is the window rows re-read per pair through an L2 the batch does
not fit; tiling pairs through shared memory, and a longer batch
where device memory allows, would raise the intensity by that
multiple and move the roofline with it, so a kernel change of
that kind re-baselines rather than scores against this table.
Second, the streaming shape is disk-bound, not kernel-bound: the
kernel accounts for about 8.5 s of a 45 to 63 s wall reading
39 GB from BeeGFS, so the deferred `pread` plus
`POSIX_FADV_DONTNEED` path buys page-cache hygiene there, not
speed.

## 7. Multi-GPU: the architecture and the partitioning decision

Carried requirements, from the surviving variant
(`MxcorrRT_gpu_v7`) via the audit: each window is **read once**
and broadcast to every device asynchronously (double-buffered
host-to-device); per-device inverse FFT when `domain=time`;
streaming reads use `pread` with `POSIX_FADV_DONTNEED` so a
150 GB input does not evict the page cache; the RMS diagnostic
sums on the host.

**The decision the audit left open: how requirements 4 and 5
coexist.** The existing code's `want_sym` demanded `ngpu=1`
because masters partition across devices while symmetry pairs
$(m, r)$ with $(r, m)$, which can land on different devices. Two
candidates were recorded: partition by pair-block, or compute
the upper triangle per device and fill the lower on the host.

**Decision: upper triangle on the devices, involution fill on
the host, with masters assigned by balanced pair count.** When
`sym` is active each device computes only the pairs $r \ge m$
for its masters; the host applies the sect. 4 involution while
assembling the output, which costs one conjugate (and a sign)
per filled element during a pass the assembly makes anyway.
Master assignment balances the summed row lengths
$n_r - m$ (greedy, longest-remaining-row first), not the master
count, so the triangle does not starve the device holding the
tail. With `sym` inactive every row has equal length and this
reduces to the plain master partitioning v5+ already had.

Why not pair-block partitioning: it breaks the read-once
broadcast's simplicity for no gain (the broadcast sends every
window everywhere regardless, so colocating symmetric partners
buys nothing the host fill does not), and it complicates the
`masters=` subset case. The host fill adds no device memory and
touches each output element once.

**Memory, the addendum of 2026-09-17.** The WA DNR full run (144
stations, 1200 windows, 45001 frequencies, three components) was
cancelled on its first day: the cpu backend's host accumulator,
$9\thinspace n_m n_r n_\omega$ double complex, is 134 GB at that shape,
and the cuda backend widened every device's accumulator into the
same buffer, against a 120 GB task. The maintainer ruled that
unacceptable, and the design that replaces it follows the
multi-GPU notes of the surviving variant (`PROVENANCE.md`, the
2026-09-17 entry: strategy only, no source consulted):

1. **The masters are the batch axis.** They are cut into
   contiguous batches sized to what the backend holds: on the cpu,
   `mem=` less the driver's own buffers over $9\thinspace n_r n_\omega$
   double complex per master; on cuda, each device's free memory
   less a fifth of headroom and the window buffers, over
   $9\thinspace n_r n_\omega$ float2 per master plus its pair and
   rotation rows, summed over the devices. Within a batch the
   sect. 7 partition stands, capped by each device's share.
   **Each batch is one pass over every window**; the reader
   rewinds at window 0, so a second batch needs inputs that are
   files, and the tool refuses a pipe before reading it. `mem=`
   defaults to 70 percent of the tightest limit the process runs
   under (the cgroup's, which is the SLURM task's; the node's).
2. **No host buffer holds the stack.** A backend hands each
   finished row, one (block, master) over $n_r n_\omega$, to the
   driver as it completes; the cuda backend copies one row off
   the card at a time. The driver keeps the product alone: in
   memory when a quarter of `mem=` holds it (the lag-domain
   product of the full run is 4.5 GB), else each trace goes to
   its place in the output file by seek as it arrives, which
   needs `out=` to be a file. The involution fill of sect. 4 is
   done on arrival: the row of block $B$ at master $M$ gives, at
   each receiver $R > M$, the trace of the transposed block at
   master $R$, receiver $M$, conjugated (reversed in lag) and
   signed, so no second pass over the product is needed.
3. **The RMS partials add.** Each batch's masters contribute the
   squared norm of their rows after every window; the partials
   sum across batches and devices and the driver takes the root.

The window batch stays shape-dependent (sect. 6's `ngpu=1` against
`ngpu=2`), and the master batches change no element's arithmetic,
so a batched run equals the one-batch run bit for bit (anchor
A9). The full run at this shape on one V100 takes about four
batches (four passes over 186 GB); on four devices, one.

## 8. The ellipticity consumer

A second, small tool in this repository, **`ellipticity`**,
consuming the nine-block `rotate=y` output of `xcorr`
(`claude/Mxcorr_ellipticity.cu` is the capability surveyed, 543
lines; it is a consumer, not a correlator variant). **Sharpened
2026-09-15, before its code** (corrections 5 to 8 above, and the
one-side ruling of sect. 11, item 4):

$$
\alpha(\omega; m, r) \mkern5mu=\mkern5mu \frac{1}{2}\thinspace
\frac{\big(-i\thinspace C_{ZR} \mkern5mu+\mkern5mu i\thinspace C_{RZ}\big)\thinspace
\overline{C_{ZZ}}}
{\mkern5mu|C_{ZZ}|^2 \mkern5mu+\mkern5mu \varepsilon\thinspace Q(\omega)\mkern5mu},
\qquad
Q(\omega) \mkern5mu=\mkern5mu \operatorname{mean}_{m,r}\thinspace
|C_{ZZ}(m, r;\ \omega)|^2
$$

every block taken at the same $(\omega, m, r)$. At `side=both`,
the default, it is entirely in the frequency domain, no inverse
FFT; `side=causal` and `side=acausal` window the blocks in lag
first (below). The water level is the
correlator's (sect. 3): a power plus `eps` times its per-frequency
mean, here over every (master, receiver) slot of the volume, so
`eps=` is dimensionless and independent of the input's amplitude.
As $\varepsilon \to 0$ it is the plain ratio
$(-i\thinspace C_{ZR} + i\thinspace C_{RZ}) / (2\thinspace C_{ZZ})$. `eps=` must be above
zero; where $Q(\omega) = 0$ ($C_{ZZ}$ vanishes at every pair, as at
a bin the input never filled) $\alpha$ is written as zero.

**What it measures.** A Rayleigh wave with $H/V = \eta$ crossing
the pair with propagation azimuth $\psi$ has, at positive
frequency and for retrograde motion, radial spectrum
$X_R = i\thinspace\eta \cos(\psi - \theta)\thinspace X_Z$ at each station, with
$\theta$ the pair azimuth of sect. 3. $C_{ZR}$ carries the
receiver's $\eta$, $C_{RZ}$ the master's, and

$$
\alpha \mkern5mu=\mkern5mu -\tfrac{1}{2}\thinspace(\eta_m + \eta_r)\thinspace
\cos(\psi - \theta)
$$

the pair's mean $H/V$, projected on the pair axis. The $\frac12$
averages the two estimates; the form first written summed them
and returned twice $H/V$. **The sign, pinned: retrograde motion
traveling from the receiver to the master, the energy sect. 3
puts at positive lag, gives positive real $\alpha$**; traveling
master to receiver it gives negative $\alpha$, and prograde motion
flips both. A self-pair's radial is east turned by `dtheta`
($\operatorname{atan2}(0, 0) = 0$), so $\alpha(m, m)$ is the
station's own $H/V$ projected on that axis.

**Where it is exact, and where it is not.** The identity above
holds when the stack's energy at the pair travels one way along
the pair axis: a directional source, or one side of the lag axis.
With energy from both ends the two directions enter the numerator
with opposite signs and do not separate at one frequency: a
balanced two-sided field gives $\alpha = -i\thinspace\eta \tan(kD)$ ($D$
the pair distance, $k$ the wavenumber), and an isotropic field
the mixed-component ratio $\alpha = -i\thinspace\eta\thinspace J_1(kD)/J_0(kD)$
(Haney and others 2012), neither of them $H/V$. Separating the
causal side from the acausal is a lag-domain step, which `side=`
provides; Lin, Tsai and Schmandt (2014) is the published use of
ellipticity from noise cross-correlations.

**One lag side, `side=`** (ruled 2026-09-15, sect. 11, item 4).
`side=causal` keeps the positive lags, the energy traveling
receiver to master (sect. 3); `side=acausal` keeps the negative
lags, master to receiver. Each of ZR, RZ, and ZZ at each
$(m, r)$ goes to lags by the inverse transform `xcorr domain=time`
applies (sect. 3, over the $n$ = `fft1_n` lags of the circular
axis), is multiplied by the window, and comes back by the forward
transform; $Q$ and the ratio then run on the windowed blocks. The
causal window is

$$
w_+(l) \mkern5mu=\mkern5mu \begin{cases}
1 & 0 < l < n/2 \cr
\tfrac12 & l = 0, \text{ and } l = n/2 \text{ for even } n \cr
0 & \text{otherwise}
\end{cases}
$$

and the acausal window is its mirror, $w_-(l) = w_+(-l)$, so the
two sum to one and the causal and acausal blocks add back to the
unwindowed ones exactly. For a pair whose arrivals sit clear of
zero lag and of the wrap at $\pm n/2$, ZR and RZ are the
quadrature of ZZ and share its envelope, so the window keeps the
same energy in all three blocks and leaves a one-way field:
in-line arrivals give $\alpha = +\frac12(\eta_m + \eta_r)$ on the
causal side and its negative on the acausal side, by the pinned
sign, whether or not the field was balanced. An isotropic field's
one side is the one-sided Green's function, whose ratio is $H/V$
in the far field and departs from it by a near-field term of
relative size $1/(2kD)$. A self-pair's arrivals sit at zero lag, where the
window halves both directions alike, so a one-sided self-pair is
still two-sided. The window is sharp; tapering belongs upstream
(sect. 9).

**Input.** The `xcorr` output volume, complex (`domain=freq`):
`n1` = frequency, `n2` = receivers, `n3` = masters, `n4` = blocks.
The tool finds ZR, RZ, and ZZ by name in `xcorr_blocks=` rather
than assuming block order, so a four-component (sixteen-block)
`rotate=y` volume reads the same way. Refused before any output
exists:

- a float (lag-domain) volume;
- a volume without `xcorr_rotate=1`: unrotated N and E blocks have
  no radial;
- a volume with `xcorr_decon=1`: deconvolution divides the
  master-side RZ block by the master's horizontal power, which
  turns its estimate into $V/H$, while the receiver-side ZR block
  is divided by the master's vertical power and survives, so the
  two halves no longer average;
- a volume with `xcorr_norm=whiten`, or `xcorr_norm=coherency` as a
  volume written before the rename of 2026-09-26 says it (added
  2026-09-26, 08:00 MDT; the 2026-09-25 external review, 3.6, and
  sect. 11 item 5): whitening divides every window's cross-spectrum
  by both amplitude spectra, so ZR, RZ, and ZZ carry phase alone and
  the ratio reads one wherever a wave crosses, whatever its $H/V$;
- an `xcorr_blocks=` that lacks any of ZR, RZ, ZZ or disagrees
  with `n4`;
- a `side=` other than `both`, `causal`, or `acausal`, and a
  one-sided run on a volume whose `n1` is not the half spectrum of
  its `fft1_n` (the lag axis needs the time length), or, added
  2026-09-26, 08:02 MDT (the 2026-09-26 internal review, S2), whose `o1` is
  not zero: a volume windowed in frequency starts past the zero bin,
  and the lag transform, which takes bin $k$ as frequency
  $k/(n\thinspace\Delta t)$, would move the wrong frequencies to lag.
  `side=both` works bin by bin and takes any `o1`.

**Output.** Complex $\alpha$, `n1` = frequency, `n2` = receivers,
`n3` = masters, the input's first three axes unchanged, with
`ellipticity_eps=` and `ellipticity_side=` recorded beside the
inherited `xcorr_*` keys.

**Anchors**, fixture-scale, in ci with the tool:

- **E1, the synthetic.** Time-domain particle motion in which every
  frequency bin is an ellipse with a prescribed
  $\eta(\omega)$, varying across the band and from station to
  station, carried by a plane wave along a line of stations at an
  oblique azimuth (so N and E both carry it), transformed by
  numpy's forward FFT (the `fft1` convention), correlated by
  `xcorr rotate=y`, and consumed. $\alpha$ recovers
  $-\frac12(\eta_m + \eta_r)\cos(\psi - \theta)$ at `rtol=1e-3`
  per element, sign included; the prograde twin flips the sign;
  bins without energy come out zero. The synthetic's retrograde
  sense is asserted in the time domain, from the sign of the
  particle's angular momentum about the transverse axis, so the
  sign rests on the geometry and not on the frequency-domain
  algebra it tests. The two-sided twin adds a second wave
  traveling the opposite way, its cross terms with the first
  cancelled by construction (windows in pairs, the second wave's
  sign flipped in one of each pair), under a smooth band-limited
  amplitude so the arrivals are compact in lag and clear of zero
  lag and the wrap: over the pairs of distinct stations,
  `side=causal` recovers $+\frac12(\eta_m + \eta_r)$ and
  `side=acausal` its negative at `rtol=1e-3` on the bins holding
  the band (power above one percent of its peak), at `eps=1e-8`:
  the window halves each self-pair's zero-lag arrival, whose
  spectrum then spreads, so the self-pairs set $Q$ at the band's
  weak edges and the default water level there biases the pairs by
  about 2 percent, which is the water level working as defined and
  not what this anchor measures.
- **E2, numpy exactness.** Random complex blocks against a numpy
  evaluation of the formula above at `rtol=1e-6`, with the block
  order permuted in `xcorr_blocks=` (a tool that assumed the order
  fails), nine- and sixteen-block volumes, `eps` across decades,
  and every `side=` at an even and an odd `fft1_n`; the refusals
  above, each before output exists.

It is the consumer that fixes `xcorr`'s rotation convention, which
is why its spec lives here rather than in a second document; it
takes the cpu path only until profiling says otherwise, so its
`tool.toml` carries no `[device]` table and it refuses `device=`.

## 9. Out of scope, on purpose

- Windowing, tapering, whitening, one-bit or running-mean
  normalization, and every other preprocessing step: the QC
  chain and the windowed FFT are upstream core tools.
- Dispersion extraction, picking, HVSR, tomography: their own
  tools.
- Correlation post-processing (`exclude`, `offset_gather`,
  `spatial_interp` in the tree): later tools, specced when they
  are next.
- Modal separation and I-FDG: deferred by the 2026-09-14 ruling.

## 10. Provenance

The `Algorithm:` lines are the audit's, with two entries corrected
on 2026-10-10 (the outside review's C2 and C14: the audit's
"Girard (2020)" is Girard and Shragge (2020), Direct migration of
ambient seismic data, and Issa and others (2017) takes its issue,
pages and DOI):

    Provenance: original work.
    Algorithm:  Girard (2019), UWA PhD thesis,
                doi:10.26182/5d1ad35f77f01;
                Girard and Shragge (2020), Geophysical Prospecting
                68(1):293-312, doi:10.1111/1365-2478.12794;
                Girard and Shragge (2020), Geophysical Prospecting
                68(1):270-292, doi:10.1111/1365-2478.12792;
                Girard, Shragge and Olofsson (2023), Geophysics
                88(1):B21-B32, doi:10.1190/geo2021-0732.1;
                after Issa, Lumley and Pevzner (2017), GJI
                209(3):1622-1628, doi:10.1093/gji/ggx109.

The ellipticity tool carries the same thesis-and-papers set; if
its published anchor turns out to be a different paper of the
maintainer's, the line is corrected before the header is written.
Sect. 8 cites two further papers, for the mixed-component result
and for the published application, not for the formula; they sit
in the tool's `references`, verified 2026-09-15:

    Haney, Mikesell, van Wijk and Nakahara (2012), Geophysical
        Journal International 191(1):189-206,
        doi:10.1111/j.1365-246X.2012.05597.x;
    Lin, Tsai and Schmandt (2014), Geophysical Journal
        International 198(2):656-670, doi:10.1093/gji/ggu160.

The coherency estimator of sect. 3 (2026-09-23) is written from its
published formula; the two papers sit in the tool's `references`
and in `PROVENANCE.md`, verified against the publishers' pages the
same day (renamed `norm=whiten` on 2026-09-26, sect. 3, the
amendment: what is built is Bensen and others' whitening, per
window, and Prieto and others stay cited as the estimator
`norm=prieto` is reserved for):

    Prieto, Lawrence and Beroza (2009), Journal of Geophysical
        Research 114, B07303, doi:10.1029/2008JB006067;
    Bensen, Ritzwoller, Barmin, Levshin, Lin, Moschetti, Shapiro
        and Yang (2007), Geophysical Journal International
        169(3):1239-1260, doi:10.1111/j.1365-246X.2007.03374.x.

## 11. Decisions taken here, and what is flagged

Taken (consistent with the standing rulings, restated for the
record): one tool, block-axis output in one file, master-side
deconvolution with a mean-power water level, the sect. 3 sign
and rotation conventions, the sect. 7 partitioning, and the
sect. 6 tolerances.

Flagged for the maintainer before code:

1. ~~**The cpu backend of this tool lives here, not in the
   core**~~ **RULED 2026-09-14, the maintainer approved**: the
   whole tool, cpu backend included, lives in this repository.
   ADR 0015's "CPU programs land as core registry tools" is
   refined for this one tool; the other passive CPU tools land
   in the core as written.
2. The `eps` water-level reference (mean master power per
   frequency) differs from the tree's plain water level; anchor
   A5 measures it, and the parameter's meaning is what the
   header records.
3. ~~The roofline target number is deliberately blank until the
   first measured baseline (sect. 6).~~ **Recorded 2026-09-15**:
   70 percent of the measured memory roofline per shape, against
   the V100 and RTX 4000 baselines in sect. 6.
4. ~~**The ellipticity ratio is $H/V$ only for a one-way
   field**~~ **RULED 2026-09-15, the maintainer approved the
   one-side option**. Entirely in the frequency domain, energy
   crossing the pair from both ends cancels in the numerator: an
   isotropic field returns $-i\thinspace\eta\thinspace J_1(kD)/J_0(kD)$, not
   $\eta$, and real ambient noise is rarely one-way. The tool
   therefore takes `side=causal` or `side=acausal`, which keeps one
   side of the lag axis before the ratio (sect. 8) and is one-way
   by construction for pairs whose arrivals sit clear of zero lag;
   `side=both`, the default, stays the frequency-domain ratio of
   the ruling that admitted the tool, with its one-way reading.
5. **The coherency estimator, decided 2026-09-23, 17:00 MDT.** A
   comparison against an external reference product built with
   cross-coherency showed a frequency-dependent difference in the
   array-median dispersion (about +12 percent at 0.5 Hz to -10
   percent at 5 Hz) for which the estimator is the leading
   candidate; `norm=coherency` is added so the two products can be
   compared like for like, the flow's estimator a config key. The
   parameter is `norm=` with `none`, `decon`, `coherency`, and
   `decon=y` stays a synonym for `norm=decon`, so every existing
   command line, header, and anchor means what it did and writes
   the same bytes. The water level's reference is
   $\sqrt{P_i P_j}$, the geometric mean of the mean master powers,
   rather than the mean of the amplitude product itself: the two
   modes share one first pass and `eps=` one meaning, and under
   rotation the power reference is invariant where a mean
   amplitude is not. The shortcut stays on under coherency (sect.
   4, the addendum). Flagged, not done here: the ellipticity
   consumer's refusal of `xcorr_decon=1` should extend to a
   coherency volume, whose blocks carry no amplitude and so no
   $H/V$; it reads `xcorr_norm=` off the header when it does.
   **Done 2026-09-26, 08:00 MDT**: `ellipticity` reads `xcorr_norm=` and
   refuses a coherency volume by name (sect. 8, the refusals).
   **Renamed 2026-09-26, 10:59 MDT**: the estimator is `norm=whiten`, and
   `norm=coherency` is refused by name (sect. 3, the amendment,
   which quotes the ruling); `norm=prieto` is reserved for the
   ensemble estimator of Prieto and others, not built.

6. **The normalization denominator is a raw periodogram, and its
   variance does not fall with window length. Raised 2026-09-24,
   not decided.** Both estimators of sect. 3 divide by a
   single-window quantity: `norm=decon` by
   $|X_{m}|^2 + \varepsilon\thinspace\overline{|X_{m}|^2}$, `norm=whiten`
   by the amplitude product on the same water level. For noise,
   $|X(f)|^2$ at each frequency is exponentially distributed, so
   its standard deviation equals its mean and **a longer window
   buys more frequency bins, not a better estimate of any one of
   them**. Dividing by a quantity with about 100 percent relative
   error is not normalization; where the periodogram dips at
   random the quotient spikes. `eps=` bounds that but reduces no
   variance: a water level is a floor, not an average.

   What it costs, concretely: a whitened spectrum that is flat
   plus random ripple, and ripple in frequency is energy spread
   away from zero lag in time. The zero-lag artifact therefore
   arrives with skirts, and with skirts that differ pair to pair.
   It does **not** widen the artifact's main lobe, which is set
   downstream by whatever bandwidth the measurement filters to,
   and no change here can narrow that.

   Two ways to smooth, and they are not equivalent:

   - **Across frequency**, a running mean of $|X|^2$ over a width
     in Hz, the running-absolute-mean practice of Bensen and
     others (2007, *GJI*). Costs nothing in lag range. This is
     the recommendation.
   - **Across sub-windows**, the Welch estimate: split the
     window, taper each piece, average the periodograms, with
     the pieces overlapped about 50 percent to win back the
     efficiency the taper spends. Cuts variance by roughly the
     number of pieces, but each piece is shorter, and a shorter
     segment is a shorter lag range, which this tool cannot
     afford to give up.

   **If Welch is wanted it needs no new tool and no change to the
   input contract**: the correlator already holds the whole window
   and already does its own transforms, so a Welch denominator is
   a loop over sub-segments of data the tool has in hand, computed
   for the denominator alone while the numerator keeps the full
   window. Whichever is chosen, it is a parameter on an existing
   estimator, not a program.

   The test is the same either way: the tail energy of the
   zero-lag artifact beyond its main lobe, and the survival of
   short-offset pairs, measured with the smoothing off and on.
