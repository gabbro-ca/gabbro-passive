# Multitaper H/V spectral ratio: spec, v1

Updated 2027-01-01 06:33 MST

**Status: spec, written 2026-09-16, before any code here**, per the
spec-before-code rule, with real data holding the veto. Sources:
the core's `docs/design/cwp-cteam-audit.md` ("`hvsr/`", rows and
findings; ADR 0017 for CC-BY-4.0), the maintainer's `hvsr_DRHO`
repository (his own, opened in full: `README.md`, `doc/sfhvsr.md`,
`Mhvsr.c`, `Mhvsr_gpu.c`, `Mhvsr_env.c`), and the papers of
sect. 8. The landing is this repository, wholly, cpu backend
included, on the correlator's precedent (the core's
`surface-wave-v1.md` D5, proposed 2026-09-16 and acted on the same
day; the maintainer can still move it).

## 1. One tool, two backends, and what it derives from

`hvsr` reads three windowed components (Z, H1, H2), the QC chain's
layout, and writes the receiver-level horizontal-to-vertical
spectral ratio with its two horizontal parts and its uncertainty.
It is the audit's one `derived from`: a port of Stage 1 of
O'Connell's IDL workflow (Zenodo, CC-BY-4.0), by way of the
maintainer's C port, with the audit's finding 4 honoured: **one
numerical core, two backends** (`hvsr_cpu.c` now, `hvsr_cuda.cu`
later), never the 683-line twins of the tree. **The cuda backend landed
2026-09-16** (`hvsr_cuda.cu`, built and gated on a Wendian V100): the `[device]` table lists both, so
`device=auto|cpu|cuda` is generated; the card does the taper
products and the transforms (cuFFT, batched over components,
tapers, and windows, receivers in batches sized to the card) and
the per-window ratios; STA/LTA, the stacking, the smoothing, and
the combine are `hvsr_finish`, one function both backends call.
*Amended 2026-09-26 11:04 MDT: the card's taper products, transforms
(cuFFT `D2Z`) and per-window ratios are double precision. The log
std row is the spread of the per-window ratios, unsmoothed (first
review 4.6, kept by the maintainer's ruling of 2026-09-26), so it
carries each window's own rounding; with float32 transforms the
card missed H5 on that row alone (1.3e-4 on small, 3.7e-4 on wide,
5.4e-4 on wide unsmoothed, against 1e-4), while every smoothed row
agreed to about 2e-6.*
One device (`cudaSetDevice(0)`); the correlator's multi-GPU
partitioning is not needed here, the work is per receiver and
small. cuFFT is the first device FFT in the project and has its
line in the core's dependency policy.

What the method is, as the port's README states it and the source
does it:

1. **DPSS tapers**: `ntaper=` Slepian sequences of length $n_1$ at
   time-bandwidth `nw=` (Thomson 1982), from the tridiagonal
   eigenproblem (Sturm bisection for the largest eigenvalues,
   inverse iteration for the vectors), unit energy, sign fixed
   (even tapers positive sum, odd tapers positive start).
   **Amended 2026-09-26, 08:14 MDT** (the 2026-09-26 internal review,
   4.6): only the first $2NW - 1$ tapers concentrate their energy in
   the band $|f| \le NW/n_1$ (Thomson 1982; Percival and Walden 1993,
   sect. 7.1), and the band must stay inside Nyquist, so with
   $NW$ = `nw=` and $K$ = `ntaper=`, $K > 2NW - 1$ and $2NW \ge n_1$
   are refused by name before any output; they ran silently, `nw=1
   ntaper=5` averaging three tapers of concentration 0.31 and below
   into the ratio. The default `nw=3 ntaper=5` sits on the bound.
2. **Per-window multitaper amplitude spectra** of each component:
   for every taper, the trace times the taper, transformed, its
   magnitude kept.
3. **The per-window ratio**: the geometric mean of the per-taper
   ratios,

   $$\frac{H}{V}(f) = \exp\negthinspace\Big(\frac{1}{K}\sum_{k=1}^{K} \ln\frac{|H_k(f)|}{|V_k(f)|}\Big),$$

   one for each horizontal, with $|V_k|$ floored at $10^{-30}$.
4. **STA/LTA window rejection**: per window and component, the
   maximum over the window of the short-term over long-term
   average of $|x|$ (`sta=` and `lta=` in seconds, default 1 and
   10); a window whose maximum on any component exceeds `sthr=`
   (2.5), or whose LTA is ever zero, is dropped. A receiver with
   fewer than `nmin=` (5) kept windows is written as zeros.
   **Amended 2026-09-26, 08:10 MDT** (the 2026-09-26 internal review,
   4.4): the sweep ran from the first full LTA with both averages
   ending at the same sample, so the first `lta - sta` seconds of
   every window were never inside an STA and could not trigger. It
   now runs from the first full STA (Allen 1978; Withers and others
   1998): at every end sample $i$ from $n_{sta}$ to $n_1$ the STA is
   the mean of $|x|$ over the $n_{sta}$ samples before $i$ and the
   LTA over the $n_{lta}$ before $i$, or, while fewer than $n_{lta}$
   precede $i$, over the window's first $n_{lta}$: the long window
   held at its length inside the samples present. Truncating the LTA
   to the samples before $i$ instead would hold the STA inside it, the
   ratio at most $i/n_{sta}$, so a spike in the first
   $(s_{thr} - 1)\thinspace n_{sta}$ samples could still never trip the gate.
   **Amended 2026-09-26, 08:12 MDT** (the 2026-09-25 external review,
   4.7): a window holding a NaN or an Inf sample on any component is
   not a quiet window, and the gate rejects it; the NaN compared false
   against `sthr=` and was kept, so one NaN sample made the receiver
   NaN and one Inf made its ratio vanish, with exit 0. Such windows
   leave `keptout=` like any rejected window, and stderr gives their
   count and the receivers they sat on.
   **Added 2027-01-01 06:33 MST**: stderr warns when receivers kept fewer
   than 20 percent of their windows, with how many did and the least
   count. On twelve three-component stations of 18513 windows each the
   defaults kept under 25 percent at eight and under 2 percent at two,
   and `nmin=` passes five windows of any number. The curves are the
   same with and without the warning.
5. **The receiver-level ratio**: the log-mean over kept windows
   of each horizontal ratio; each is then **Konno-Ohmachi
   smoothed** in log frequency with bandwidth `kob=` (40; 0
   disables),
   $W(f, f_c) = \big(\sin(b\log_{10}(f/f_c)) / (b\log_{10}(f/f_c))\big)^4$, ~~normalised over the output band.~~
   **Amended 2026-09-26, 08:19 MDT** (the 2026-09-26 internal review, 4.5,
   and the 2026-09-25 external review, 4.10): the window runs over
   every bin of the spectrum above zero frequency and is normalised
   over all of them, and the band is cut afterwards (Konno and
   Ohmachi 1998 apply the window over the full spectrum):

   $$\tilde y(f_c) = \frac{\sum_{f_j > 0} W(f_j, f_c)\thinspace y(f_j)} {\sum_{f_j > 0} W(f_j, f_c)}, \qquad f_c \in [\thinspace\texttt{fmin}, \texttt{fmax}\thinspace].$$

   Summed over the band alone, a bin near `fmin=` or `fmax=` was
   smoothed with a one-sided window (0.33 and 2.34 percent at the
   ends of a linear $G(f)$ against 0.16 inside); now the bins two
   bands share carry the same value. Under `kob=` the backends
   compute the per-window ratios on every bin, not only the band's.
   The cost stays a sum over every bin for each output bin, which an
   exact result needs; the O($n_f^2$) transcendentals are what is
   removed: each bin's $u_j = \log_{10} f_j$ and $\sin(b u_j)$,
   $\cos(b u_j)$ are **precomputed** once per call, the two ratios
   share each weight, and for $|x| > 1$, $x = b(u_j - u_c)$, the
   pair's sine is the identity
   $\sin(bu_j)\cos(bu_c) - \cos(bu_j)\sin(bu_c)$, its rounding a few
   ulp of $b\thinspace|u|$ and small against $W \le x^{-4}$, while closer
   pairs call $\sin x$ directly. No weight is dropped, so the error
   bound is rounding alone: against a direct double evaluation the
   smoothed values differ by at most $5 \times 10^{-15}$ relative at
   4097 and 16385 bins for $b$ = 0.5, 40 and $10^6$. At 16385 bins,
   one receiver, the full band: 22 s before, 0.9 s after.
   **Amended 2026-12-03 17:53 MST** (gabbro-ca/gabbro#179, the outside
   review of 2026-12-01): the weights depend on the bins alone, never
   on the receiver, and forming them was the cost: every receiver
   formed all $n_{out}\thinspace n_f$ of them again. They are now formed
   once for a batch of receivers. `hvsr_finish` holds each receiver's
   two rows of log-means, and the batch is smoothed in one pass: 64
   output bins at a time, the weights of 128 input bins against them
   go into a table that stays in cache and is applied to every
   receiver the batch holds. A weight's arithmetic is the one above,
   and each receiver's sums still run over the input bins in rising
   order, so **the output is the same to the bit** whatever the
   batch; only the order across receivers and across output bins
   differs, which no sum sees. The whole table of weights is not
   held, because of its size, $8\thinspace n_{out}\thinspace n_f$ bytes: at 100 Hz
   and the default band, 7.2 GB for windows of 65536 samples and
   217 GB for windows of one hour (GB of $2^{30}$ bytes, as the tool
   counts them), so it would not fit at the lengths where the
   smoothing costs most, and applied receiver by receiver it would
   be read from memory once for each. A batch of $m$ receivers holds
   $16\thinspace n_f + 1028$ bytes for each (its two rows, its sums
   over a block, its index) and $24\thinspace n_f + 65536$ bytes once
   (each bin's $u_j$ with its sine and cosine, and one chunk of
   weights), $n_f$ the bins of the spectrum: 0.5 MB a receiver at
   65536 samples, 2.7 MB at one hour. It takes its room from
   what `mem=` leaves past the bytes the tool counts against it (the
   three components held whole, and the output): as many receivers as
   fit, at most all of them. When fewer than two fit, when one
   receiver is given, or when the batch cannot be allocated, the
   smoothing runs receiver by receiver as before; no run that fitted
   is refused, and with more than one receiver `verbose=y` says on
   stderr which of the two ran.
   Measured on one core of an Apple M4 Pro, the cpu backend at the
   tool's defaults on white noise sampled at 100 Hz: 200 receivers by
   64 windows of 4096 samples (the review's shape), 5.14 s before and
   4.43 s after, the smoothing 0.84 s of it before (16 percent) and
   0.14 s after (3 percent); 16 receivers by 6 windows of 65536
   samples, 18.25 s before and 4.41 s after, the smoothing 17.47 s
   and 3.68 s: 1.1 s a receiver before, and after (from this run and
   one of 8 receivers) 0.15 s a receiver with 1.3 s once for the
   weights. One receiver costs what it did.
   The sum is still over every bin for each output bin, so at long
   windows the smoothing is still most of a run (83 percent of that
   one), at about a seventh of its cost per receiver. The batch is
   where threads or the card would go if more is wanted: each
   receiver's sums are its own, so no count of threads could change a
   bit.
6. **The combined ratio** from the two smoothed horizontals,
   `combine=`: `nakamura` $\sqrt{H_1^2 + H_2^2}/V$ (default),
   `geomean` $\sqrt{H_1 H_2}/V$, `rms` $\sqrt{(H_1^2+H_2^2)/2}/V$,
   `max`. ~~The peak frequency is the same under all four.~~
   **Corrected 2026-09-26, 08:08 MDT** (the 2026-09-25 external review,
   3.12): the sentence was false. `nakamura` is the vector sum of the
   two ratios, $\sqrt{(H_1/V)^2 + (H_2/V)^2}$, which is $\sqrt 2$
   times `rms` and so peaks where `rms` does; the modes weigh the
   horizontals differently, and where the two peak at different
   frequencies the combined peak moves with the mode (horizontals
   peaking at 10 and 25 Hz: `nakamura`, `rms` and `max` at 10 Hz,
   `geomean` at 25 Hz, anchor H2). The default is unchanged.
   **Added 2027-01-01 06:33 MST**: a diffuse-field code predicts the H/V of
   a layered ground with the total horizontal motion,
   $\sqrt{(G_{11} + G_{22})/G_{33}}$, which is `nakamura`. Flat layers
   make the two horizontals equal, $H_1 = H_2$, where `geomean`, `rms`
   and `max` all give $H_1/V$ and `nakamura` $\sqrt 2$ times it, so the
   prediction is divided by $\sqrt 2$ before it is compared with any of
   the three.
7. **The uncertainty**: ~~the standard deviation over kept windows
   of the log of the per-window combined ratio about the log of
   the receiver-level combined ratio, itself Konno-Ohmachi
   smoothed.~~ **Amended 2026-09-26, 08:16 MDT** (the 2026-09-26
   internal review, 4.6, N10): the standard deviation over the $N$
   kept windows of $\ell_w = \ln c_w(f)$, $c_w$ the window's
   combined ratio, about their own mean, bin by bin and unsmoothed:

   $$\sigma(f) = \Big(\frac{1}{N}\sum_w \big(\ell_w(f) - \bar\ell(f)\big)^2\Big)^{1/2}, \qquad \bar\ell(f) = \frac{1}{N}\sum_w \ell_w(f).$$

   The old centre, the log of the smoothed combination of the two
   log-means, differs from $\bar\ell$ by the smoothing residual and
   the combine's Jensen gap, which inflated the spread by 6 percent
   on average and up to 88 percent at bins with fine structure; and a
   smoothed spread mixes neighbouring bins into what is meant to be a
   spread of windows. Whether a smoothed display of it belongs in the
   tool is left to a ruling.

The CC-AR weighting of the paper's preferred scheme is not here:
the maintainer replaced it in the port on 2026-05-20 (the audit
records why), and this spec follows the port.

## 2. Interface

Inputs: the vertical component positional or on stdin, `h1=` and
`h2=` the horizontals, all float with the same `n1` (samples per
window), `n2` (receivers), `n3` (windows), and `d1`. Parameters:
`ntaper=` (int, 5), `nw=` (int, 3), `fmin=`, `fmax=` (Hz, 0.1 and
45), `sta=`, `lta=` (s, 1 and 10), `sthr=` (2.5), `nmin=` (5),
`kob=` (40), `combine=` (enum, nakamura), plus the generated
`device=`.
**Added 2026-09-26, 08:26 MDT** (the 2026-09-25 external review, 4.6):
the sample counts of `sta=` and `lta=` and the band's bins from
`fmin=` and `fmax=` are decided in double and saturated at the
window's length and the spectrum's last bin before any conversion to
an int, so a value past what an int holds (`1e300`, `inf`) gives the
same output on every architecture: `sta=1e300 lta=inf` is the
window's own length, `fmax=1e300` is Nyquist.
**Added 2026-10-20 11:11 MDT** (the 2026-10-15 review, N11): past that
saturation the two counts are adjusted so the gate can run: the STA
is at least one sample and shorter than the LTA, and the LTA at most
the window, so `sta=1e300 lta=inf` gives an STA of $n_1 - 1$ samples
and an LTA of $n_1$. Any adjustment past the saturation is announced
on stderr, with the counts asked for and the counts used.

Output: float, `n1` = frequency bins between `fmin=` and `fmax=`
(`o1` the first bin, `d1 = 1/(n_1 \Delta t)`, `Frequency`, `Hz`),
`n2` = receivers, `n3 = 4` (`Component`): combined, $H_1/V$,
$H_2/V$, the log standard deviation. The header records `ntaper`,
`nw`, `sthr`, `kob`, `combine`, and per receiver the kept-window
count goes to `keptout=` (int, `n1` = receivers) when asked.

## 3. Verification, the plan this spec is

Numpy constructions from sect. 1 at `rtol=1e-6` (float32 data,
float64 accumulation), the tapers held tighter:

- **H1, the tapers**: for $n_1 \in \lbrace 256, 1000\rbrace$, `nw=3`,
  `ntaper=5`: orthonormal to $10^{-10}$; each an eigenvector of
  the Thomson tridiagonal matrix to $10^{-8}$ (residual norm);
  eigenvalues descending; concentration in the band
  $|f| \le NW/n_1$ above 0.99 for the first three; equal to
  scipy's `windows.dpss` to $10^{-8}$ up to sign when scipy is
  importable, skipped out loud otherwise. Written by a `--tapers`
  debug switch of the test harness, not a tool parameter.
- **H2, a known ratio**: Z, H1, H2 as the same coloured noise
  scaled by 1, 2, 3 in every window: the per-window ratios are
  exactly 2 and 3 at every frequency; combined `nakamura`
  $\sqrt{13}$, `geomean` $\sqrt 6$, `rms` $\sqrt{6.5}$, `max` 3;
  the log-std is zero; against the numpy construction of the
  whole chain at `rtol=1e-6`.
  Added 2026-09-26: two horizontals peaking apart (10 and 25 Hz) put
  the `nakamura` peak at 10 Hz and the `geomean` peak at 25 Hz;
  `nakamura` equals the vector sum of the $H_1/V$ and $H_2/V$ rows and
  $\sqrt 2$ times `rms`.
- **H3, rejection**: a window with a spike on one horizontal is
  dropped (its STA/LTA maximum above `sthr=`) and the result equals
  the run without it; a receiver with fewer than `nmin=` kept
  windows is zero; `keptout=` counts match.
  Added 2026-09-26: a 60-sigma spike at sample 5, 50, 89, 95, 200 or
  395 of a 400-sample window (`sta` 10 samples, `lta` 100) drops
  that window, and the kept counts equal a numpy gate written from
  the sentence of sect. 1 item 4.
  Added 2026-09-26: a NaN on the vertical of one window and an Inf and
  a -Inf on the horizontals of two others are rejected and counted
  out of `keptout=`, stderr says "3 windows", the output is finite,
  and each receiver equals the run without its bad windows.
- **H3, few windows** (added 2027-01-01): of three receivers with ten
  windows, one that keeps one and one that keeps two: stderr warns of
  the first alone (two of ten is 20 percent), the output is written,
  and a run that keeps every window says nothing.
- **The taper counts** (added 2026-09-26): `nw=1 ntaper=5`,
  `nw=3 ntaper=6`, `nw=200` and `nw=128` on 256 samples are each
  refused, naming the value, with no output; `nw=3 ntaper=5`,
  `nw=1 ntaper=1` and `nw=127` on 256 samples run.
- **H4, the spread** (added 2026-09-26): on independent noise in all
  three components (the review's n10) the fourth row equals numpy's
  standard deviation of the log of the per-window combined ratio,
  from the tool's tapers, at `kob=0` and `kob=40`, to $10^{-5}$.
- **H4, smoothing**: `kob=0` returns the unsmoothed log-mean; a
  single-bin peak under `kob=40` spreads with the Konno-Ohmachi
  weights exactly as numpy computes them.
  Amended 2026-09-26: `kob=40` on a band equals numpy's direct
  Konno-Ohmachi of the `kob=0` log-means of the whole spectrum (a
  run from 0 Hz to Nyquist), cut to the band, at `rtol=1e-6`; the
  review's n06, $H = G(f)\thinspace V$ with $G$ linear, gives the band
  5..45 Hz equal to the band 1..49 Hz cut, ends included.
  Added 2026-12-03 17:53 MST (gabbro-ca/gabbro#179): on seven
  receivers, one losing a window to the gate and one under `nmin=`,
  the output with every receiver in one batch (the default) equals,
  bit for bit, the output with `mem=` leaving room for none, for two,
  and for three at a time; `verbose=y` names the batch, which changes
  at the byte the count of sect. 1 item 5 gives; the batched output
  equals the numpy chain; and one receiver, or `kob=0`, says nothing
  of a batch.
- **H5, cpu/gpu agreement**: the device story's gate, `rtol=1e-4`
  over elements above $10^{-6}$ of the maximum, on three fixtures
  (small; odd $n_1$ with a rejected window and `kob=0`; wide, 40
  windows by 11 receivers by 2048 samples, which spans more than
  one batch on a small card), the kept counts equal; skipped out
  loud without a cuda build or a card, and `--require-cuda` (the
  `agreement` target, ci's gpu job) turns the skip into a failure.
  Without a card the device story's refusals are checked instead.
  Added 2026-12-02 10:17 MST (gabbro-ca/gabbro#177): a card the build
  holds no kernel image for counts as no card, asked of the tool's own
  kernels before any output (`cudaFuncGetAttributes`), so
  `device=auto` takes the cpu with the notice and `device=cuda`
  refuses, both naming the card and the `CUDA_ARCH` to rebuild with
  (the xcorr spec, A7); H5's skip gives the tool's own reason, and the
  refusal and the fallback are checked on such a card too.
  Added 2026-12-03 18:21 MST (gabbro-ca/gabbro#179): H5 also holds the
  batch of receivers on the card, on the fixture of H4's batch: with
  one receiver of seven under `nmin=` the batch never fills, so the
  rows of the others are written by the flush after the backend
  returns, and with `mem=` leaving room for three receivers at a time
  a batch fills and a last one is flushed. Both backends name the same
  path, cuda agrees with cpu to the same `rtol`, every value is finite,
  the receiver under `nmin=` is zero on both and the kept counts agree.
- **H6, the figure**: a panel of O'Connell and Girard (2026)
  reproduced on the Kilauea data the maintainer supplies (FDSN
  networks 6F, doi:10.7914/gqdb-hs97, and 8M, doi:10.7914/fnv9-9r38,
  which DataCite lists as available from 2028-01-21), black-box in
  scratch, committed nowhere; real data holds the veto.

## 4. `hvsr_env`, deferred

The tree's percentile-envelope helper across receivers is the
core's `quantile` along one axis plus a frequency remap; it gets
its own short spec if the figure work (H6) needs it (D3).

## 5. Provenance, attribution, and the manifest

    Provenance: derived from O'Connell (2026), CC-BY-4.0, see
                third_party/hvsr/MANIFEST.toml.
    Algorithm:  Thomson (1982), Proc. IEEE 70(9):1055-1096
                (multitaper); Nakamura (1989), QR RTRI 30(1):25-33
                (the ratio); Konno and Ohmachi (1998), BSSA 88(1):
                228-241 (the smoothing); O'Connell and Girard (2026),
                Seismica 5(2), doi:10.26443/seismica.v5i2.3013; the
                port after Girard (2026), hvsr_DRHO,
                github.com/aaronjgirard/hvsr_DRHO.

**Corrected 2026-09-26, 08:28 MDT** (the 2026-09-25 external review, 1.1).
The block above named the upstream, which was never fetched
(`third_party/hvsr/MANIFEST.toml`, `fetched`), and not the programs
that were read; the core audit's rule 4 (ruled 2026-09-25: an `M*.c`
program the maintainer wrote himself is clean and may be read)
settles that the reading listed in the opening paragraph was
permitted. Every `tools/hvsr/*` header now carries:

    Provenance: derived from O'Connell (2026) through the
                maintainer's hvsr_DRHO, CC-BY-4.0, see
                third_party/hvsr/MANIFEST.toml
    Algorithm:  Thomson (1982), Proc. IEEE 70(9):1055-1096; Percival
                and Walden (1993), sect. 7.1; Nakamura (1989), QR RTRI
                30(1):25-33; Allen (1978), BSSA 68(5):1521-1532;
                Withers and others (1998), BSSA 88(1):95-106; Konno and
                Ohmachi (1998), BSSA 88(1):228-241; O'Connell and Girard
                (2026), Seismica 5(2), doi:10.26443/seismica.v5i2.3013.
                Read in full, the maintainer's own programs (core audit
                rule 4, 2026-09-25; docs/specs/hvsr-v1.md): Mhvsr.c,
                Mhvsr_gpu.c and Mhvsr_env.c of hvsr_DRHO,
                github.com/aaronjgirard/hvsr_DRHO, with its README and
                the tool page beside it.
    Attribution: the method is O'Connell, D. (2026), HVSR code for 2023
                Kilauea horizontal-component signal/noise assessment of a
                large three-component nodal array, Zenodo,
                doi:10.5281/zenodo.19929263, CC-BY-4.0; not fetched: it
                reached this port through hvsr_DRHO.

(the Provenance line is one line in the source, as the core's gate
reads it; "the tool page" is the `doc/` page the opening paragraph
names, whose file name the core's `check_no_m8r.py` flags in a
source file). Allen (1978), Withers and others (1998) and Percival and
Walden (1993) join the line for the STA/LTA sweep and the taper
bound of sect. 1 items 4 and 1.

Per ADR 0017: the attribution to O'Connell lives in every source
file's header, not only the README; no patent grant travels with
CC-BY, so the Apache-2.0 grant comes from the gabbro contributor
alone; `third_party/hvsr/MANIFEST.toml` records the upstream
(Zenodo doi:10.5281/zenodo.19929263, CC-BY-4.0, "cite, don't
redistribute") with **no files listed**, since nothing of the IDL
crosses, and NOTICE names it. The core's `check_third_party.py`
accepts a manifest with zero `[[file]]` entries only if its
`license` is on the permitted list; CC-BY-4.0 was admitted by ADR
0017 and the script's list is updated with this port (D2). The
authorship offer to O'Connell is the maintainer's and blocks
nothing.

**Amended 2026-09-26, 08:29 MDT** (the 2026-09-25 external review, sect. 5:
`check_third_party.py --root .` failed with "license_file none
carried" and "NOTICE does not name hvsr_code (O'Connell 2026)"). The
manifest now lists one file, `third_party/hvsr/LICENSE.txt`, the
CC-BY-4.0 legal code copied from this repository's `LICENSE-docs`,
with its sha256, and names it as `license_file`; still nothing of the
IDL crosses. `NOTICE` names the upstream as the manifest does,
`hvsr_code (O'Connell 2026)`, with the attribution CC-BY-4.0 asks for:
creator, title, source, copyright, the licence and where its text
is, the disclaimer, and how the work was modified.

## 6. Out of scope

CC-AR weighting; the Garvey and others (2026, TLE) figures until
that paper is out; `hvsr_env` (sect. 4); polarisation and
rotation of the horizontals; any picking of the peak.

## 7. Decisions taken here, and what is flagged

- **D1, the landing**: this repository, wholly. Confirmed by
  action, reversible by moving four files.
- **D2, `check_third_party.py` learns CC-BY-4.0**: the script's
  permitted list predates ADR 0017; the manifest here is valid
  only once the core's list carries `CC-BY-4.0`. A one-line core
  change, flagged rather than silently done here.
- **D3, `hvsr_env` deferred** until the figure work asks for it.
- **The DPSS eigenvalues** are reported from the tridiagonal
  problem, not from the tree's asymptotic retention factors,
  which the port computed and never used.
- **The frequency band** keeps whole bins: `o1` is the first bin
  at or above `fmin=`, the last is the last at or below `fmax=`,
  as `psd` and `dispersion` do; the tree truncated toward zero.

## 8. Papers

- Thomson, D. J. (1982). Spectrum estimation and harmonic
  analysis. Proc. IEEE 70(9), 1055-1096.
- Nakamura, Y. (1989). A method for dynamic characteristics
  estimation of subsurface using microtremor on the ground
  surface. QR of RTRI 30(1), 25-33.
- Allen, R. V. (1978). Automatic earthquake recognition and timing
  from single traces. BSSA 68(5), 1521-1532.
- Withers, M., Aster, R., Young, C., Beiriger, J., Harris, M.,
  Moore, S. and Trujillo, J. (1998). A comparison of select trigger
  algorithms for automated global seismic phase and event detection.
  BSSA 88(1), 95-106.
- Percival, D. B. and Walden, A. T. (1993). Spectral Analysis for
  Physical Applications: Multitaper and Conventional Univariate
  Techniques. Cambridge University Press.
- Konno, K. and Ohmachi, T. (1998). Ground-motion characteristics
  estimated from spectral ratio between horizontal and vertical
  components of microtremor. BSSA 88(1), 228-241.
- O'Connell, D. R. H. (2026). HVSR code for 2023 Kilauea
  horizontal-component signal/noise assessment of a large
  three-component nodal array. Zenodo, doi:10.5281/zenodo.19929263.
- O'Connell, D. R. H. and Girard, A. J. (2026). 2023 Kilauea
  horizontal-component signal/noise assessment of a large
  three-component nodal array. Seismica 5(2),
  doi:10.26443/seismica.v5i2.3013, published 2026-09-10 (cited here
  as submitted until 2026-09-26, 11:09 MDT).
