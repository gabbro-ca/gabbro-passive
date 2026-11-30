# The H/V ratio of a site with a known resonance

Updated 2026-11-30 12:17 MST

We give three components of synthetic ambient noise a site response we
know exactly, take them through `hvsr` to each receiver's
horizontal-to-vertical spectral ratio, and read the resonance back off
the ratio. One window of one receiver carries a transient, and we watch
the STA/LTA gate drop that window and no other.

## Run it

From this directory, with `gb`, the core's tools, and this
repository's tools on `PATH` (the [index](../README.md) says how from
a source checkout):

```sh
gb plan --tree      # what would run, and why
gb run              # make every output
python3 check.py    # hold the outputs to the claims below
gb repro            # rerun apart and compare every output bit for bit
```

Every number the example depends on is in the `CFG` dictionary at the
top of `flow.py`; `check.py` reads its known answers from there too.

## The flow

Each component is a cube of 2048 samples 10 ms apart (windows of
20.48 s), by 4 receivers, by 20 windows, the layout `hvsr` reads. The
vertical is seeded white noise of unit variance from `math` and
`noise`, plus a tone burst: `spike` puts one sample at 10 s into
window 5 of receiver 2 (counted from 0), and `convolve` turns it into
a 1 s burst of a 5 Hz tone under a $\sin^2$ envelope, peaking at 20
times the noise's standard deviation, which `add` puts on the noise.

Each horizontal is its own seeded white noise of unit variance,
convolved with the impulse response of a damped oscillator of natural
frequency $f_0 = 2$ Hz and damping ratio $\zeta = 0.1$,
$h(t) = (\omega_0^2 / \omega_d)\thinspace e^{-\zeta \omega_0 t} \sin(\omega_d t)$
with $\omega_0 = 2 \pi f_0$ and $\omega_d = \omega_0 \sqrt{1 - \zeta^2}$,
made by `math` over 4 s and scaled by the sample interval. Its
amplitude response is

$$|G(f)| = \Big( \big(1 - (f/f_0)^2\big)^2 + (2 \zeta f / f_0)^2 \Big)^{-1/2},$$

one at zero frequency and $1 / (2 \zeta \sqrt{1 - \zeta^2}) = 5.03$ at
its peak, $f_0 \sqrt{1 - 2 \zeta^2} = 1.98$ Hz. The horizontals and
the vertical have the same noise level, so each horizontal's H/V
should be $|G(f)|$ and the combined ratio, `combine=nakamura`, the
vector sum $\sqrt{2}\thinspace|G(f)|$.

`hvsr` runs from 0.5 to 10 Hz with its defaults (five Slepian tapers
at time-bandwidth 3, `sta=1`, `lta=10`, Konno-Ohmachi `kob=40`) except
`sthr=4`. `hvsr` is this repository's tool, so the core's `tools`
module has no wrapper for it: the stage is written `('hvsr', {...})`,
and the engine finds `gbhvsr` on `PATH`. The horizontals are named by
`h1=` and `h2=` and listed among the task's inputs as well, which
makes them dependencies without handing them to the tool a second
time. `keptout=kept.rsf` writes the kept-window count per receiver. A
python action draws each receiver's combined ratio over the known
curve.

`gb plan --tree` on a fresh copy:

```
z-quiet           run  this task has not run before
`-- z             run  upstream z-quiet will rebuild
    `-- hv        run  upstream z will rebuild
        `-- draw  run  upstream hv will rebuild
spike             run  this task has not run before
`-- burst         run  upstream spike will rebuild
    `-- z         ...  shown above
burst-wave        run  this task has not run before
`-- burst         ...  shown above
oscillator        run  this task has not run before
|-- n             run  upstream n-rock will rebuild
|   `-- hv        ...  shown above
`-- e             run  upstream e-rock will rebuild
    `-- hv        ...  shown above
n-rock            run  this task has not run before
`-- n             ...  shown above
e-rock            run  this task has not run before
`-- e             ...  shown above
12 of 12 task(s) would run
```

## What check.py asserts, and why

```
ok   windows kept: [20, 20, 19, 20] per receiver, want [20, 20, 19, 20]
ok   receiver 0 vector sum: combined against sqrt(H1^2 + H2^2): 7.6e-08, at most 1e-05
ok   receiver 0 peak: 2.0020 Hz, 6.74; known 1.9531 Hz, 6.54; +1 bins, at most 1
ok   receiver 1 vector sum: combined against sqrt(H1^2 + H2^2): 7.8e-08, at most 1e-05
ok   receiver 1 peak: 1.9531 Hz, 7.21; known 1.9531 Hz, 6.54; +0 bins, at most 1
ok   receiver 2 vector sum: combined against sqrt(H1^2 + H2^2): 8.4e-08, at most 1e-05
ok   receiver 2 peak: 1.9531 Hz, 6.12; known 1.9531 Hz, 6.54; +0 bins, at most 1
ok   receiver 3 vector sum: combined against sqrt(H1^2 + H2^2): 8.1e-08, at most 1e-05
ok   receiver 3 peak: 1.9531 Hz, 6.81; known 1.9531 Hz, 6.54; +0 bins, at most 1
ok   the mean ratio on the known curve: worst +6.6% at 9.912 Hz, median +3.0% over 194 bins from 0.537 to 9.961 Hz, within 10%
```

The known curve is $\sqrt{2}\thinspace|G(f)|$ on every bin of the window's
spectrum, smoothed with the Konno-Ohmachi window as `hvsr` smooths
(`docs/specs/hvsr-v1.md` sect. 1 item 5: over every bin above zero
frequency, cut to the band after), computed in `flow.py` with numpy.
On the bins, smoothing at `kob=40` moves the peak from 7.06 at 2.002
Hz to 6.54 at 1.953 Hz, either side of the analog 1.98 Hz.

- **The gate drops the burst's window and no other.** The largest
  STA/LTA of $|x|$ over a window, swept as the spec's sect. 1 item 4
  states (computed with the `stalta_max` of `tests/test_hvsr.py`),
  reached 2.65 to 3.29 on the quiet windows of the seven seed sets we
  ran, and 4.68 to 4.84 on the burst's window. The default `sthr=2.5`
  sits under the quiet windows' own maxima (the horizontals are
  narrow-band near 2 Hz, and their envelope swells for seconds at a
  time) and dropped two to seven quiet windows per seed set;
  `sthr=3` dropped a quiet window in one of the seven; `sthr=4`
  dropped the burst's window alone in all seven, and `sthr=5` kept
  it. We use 4, near the middle of the gap. The claim is exact:
  every receiver keeps all 20 windows but receiver 2, which keeps
  19.
- **The combined ratio is the vector sum of the two horizontal
  ratios.** `combine=nakamura` is $\sqrt{(H_1/V)^2 + (H_2/V)^2}$ of
  the smoothed rows (`tools/hvsr/tool.toml`); the rows are float32, so
  the identity holds to rounding, and the tolerance is $10^{-5}$.
- **Each receiver's peak is the site's.** The combined ratio of every
  receiver peaks within one bin, $1/(n\thinspace\Delta t) = 0.049$ Hz, of the
  known curve's peak. A receiver's ratio is a log-mean over 20
  windows and five tapers, and its noise moves the peak by a bin
  either way: over the six other seed sets below, 24 receivers peaked
  on the known bin or one bin off, none further.
- **The receivers' mean follows the known curve.** The mean of the
  four receivers' combined ratios is within 10% of the known curve at
  every one of the 194 bins from 0.5 to 10 Hz. Over the seven seed
  sets we ran, the worst bin was 7.9% off and the median bin 2.0% to
  3.0% high. That offset is not the estimator's on a flat ratio:
  `hvsr kob=0` on the vertical before the burst and the horizontals
  before the oscillator gives an $H_1/V$ whose mean over receivers
  sits a median 0.6% above one. The sampled, 4 s oscillator differs
  from the analog $|G(f)|$ by a median 0.7% and by 4.2% at most over
  the band; the curve we hold the flow to is the analog one. The rest
  is the multitaper estimator's on a spectrum that is not flat, and
  it can be computed exactly. Each taper sees $|G|^2$ through its own
  spectral window, of half-width $W = NW/(n\thinspace\Delta t) = 0.146$ Hz and
  wider with the taper's order, and the fifth taper at $NW = 3$ keeps
  only 94.6% of its energy inside $\pm W$ (Thomson 1982; Percival and
  Walden 1993, ch. 7). The log of a ratio of two complex Gaussian bins
  has mean $\frac{1}{2}\ln(E|H_k|^2 / E|V_k|^2)$, so the expected
  ratio follows from second moments alone: $E|H_k(f)|^2$ of the
  sampled oscillator driven by white noise under `convolve`'s
  transient convention, through scipy's Slepian tapers, half its log
  averaged over the five tapers, then smoothed as `hvsr` smooths. That
  expectation sits a median 1.9% above the analog curve, and 5.0%
  above it at 9.9 Hz. The tapers' windows lower the peak (5.9% under
  the sampled oscillator at 1.95 Hz, averaged over the tapers) and
  raise its flanks (3.8% at 2.49 Hz), and above 5 Hz the fifth taper
  leaks the resonance, 41 dB up, into the band (8.0% on that taper at
  9.9 Hz, 1.9% on the average). Smoothing the exponential of a
  log-mean over 100 taper-windows adds $e^{\sigma^2/2} - 1 = 0.41\%$,
  $\sigma^2 = 2\thinspace(\pi^2/24)/100$ the variance of that log-mean: the
  gap the flat test shows. Over the 28 receivers of the seven seed
  sets the mean ratio sits a median 2.7% above the analog curve and
  0.2% below this expectation, its worst bin 2.2% off against a
  standard error of 0.7% at a bin.

We ran the flow and `check.py` with six other seed sets (11 to 13, 21
to 23, and so on to 61 to 63); every claim held. Moving $f_0$ in `CFG`
from 2.0 to 2.1 Hz after a run fails three of the four peak claims
and the curve's, and moving $\zeta$ from 0.1 to 0.15 fails the curve's
by 47% at the peak.

## The figure

The flow writes [hvsr.png](hvsr.png): each receiver's combined ratio
on log axes, over the known curve smoothed (dashed) and unsmoothed
(dotted).

![the combined H/V of four receivers over the known curve](hvsr.png)

## References

- Percival, D. B., and Walden, A. T., 1993, Spectral analysis for
  physical applications: multitaper and conventional univariate
  techniques: Cambridge University Press.
- Thomson, D. J., 1982, Spectrum estimation and harmonic analysis:
  Proceedings of the IEEE, 70, 1055-1096.
