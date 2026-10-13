# The sign of the lag between two stations

Updated 2026-10-13 08:41 MDT

We record one noise field at two stations, the second half a second
after the first, correlate the two with `xcorr`, and read where the
correlation peaks and which sign that lag takes. The sign is the
convention every later step leans on: positive lag is energy reaching
the master later.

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

The field $s(t)$ is seeded white noise of unit variance, 16 windows
of 1024 samples 10 ms apart (10.24 s each), from `math` and `noise`.
Station A records $a(t) = s(t) + n_A(t)$ and station B records
$b(t) = s(t - \Delta) + n_B(t)$ with $\Delta = 0.5$ s, each station
adding its own seeded noise of variance $\sigma^2 = 1$. The delay is
a `spike` at lag $\Delta$ convolved with the field, so B's window
holds zeros for its first $\Delta$ and the field after that. `cat
axis=2` puts A and B side by side as receivers 0 and 1, and `fft1
n1=2048` pads each window to twice its length before the transform,
which keeps the lags `xcorr` returns linear rather than circular
(`tools/xcorr/tool.toml`). `xcorr domain=time maxlag=2` stacks, over
the windows, the correlation of every master with every receiver and
returns it to lags within 2 s of zero: $n_1$ lags, $n_2$ receivers,
$n_3$ masters. `xcorr` is this repository's tool, so the core's
`tools` module has no wrapper for it: the stage is written
`('xcorr', {...})`, and the engine finds `gbxcorr` on `PATH`. A
python action draws the two cross-correlations.

`gb plan --tree` on a fresh copy:

```
field                     run  this task has not run before
|-- field-late            run  upstream field will rebuild
|   `-- b                 run  upstream field-late will rebuild
|       `-- spec          run  upstream a will rebuild
|           `-- xc        run  upstream spec will rebuild
|               `-- draw  run  upstream xc will rebuild
`-- a                     run  upstream field will rebuild
    `-- spec              ...  shown above
shift                     run  this task has not run before
`-- field-late            ...  shown above
8 of 8 task(s) would run
```

## What check.py asserts, and why

```
ok   lag axis: 401 lags of 0.01 s from -2 s, 0 s at sample 200; want 401 of 0.01 s, zero at 200
ok   master A, receiver A: peak at +0.00 s, want +0.00 s
ok   master A, receiver B: peak at -0.50 s, want -0.50 s
ok   master B, receiver A: peak at +0.50 s, want +0.50 s
ok   master B, receiver B: peak at +0.00 s, want +0.00 s
ok   correlation coefficient at the delay: 0.4857, predicted 0.4815, within 0.03
ok   windows stacked: xcorr_nwin=16, want 16
```

- **The lag axis.** `maxlag=2` at 10 ms keeps $L = 200$ lags either
  side of an exact zero, $2L + 1 = 401$ in all, from $-2$ s.
- **Which sign the delay takes.** With B as master and A as receiver
  the correlation peaks at $+\Delta$, and with A as master at
  $-\Delta$. The xcorr spec pins it (`docs/specs/xcorr-v1.md`
  sect. 3): if the master's record is the receiver's delayed by
  $\Delta$, the correlation peaks at $+\Delta$, so positive lag is
  energy arriving at the master later. B hears the field later, so
  B as master gives the positive lag. The delay is a whole number of
  samples, so the claim is exact to the sample: the peak must sit
  within half a sample of $\pm\Delta$. Each station's
  autocorrelation peaks at zero lag.
- **How much of the two records is common.** The peak's correlation
  coefficient, the cross-correlation's peak over the root of the two
  autocorrelations' zero-lag values, is what the construction
  predicts. Per window A carries $n$ samples of field and $n$ of its
  own noise, B carries $n - k$ samples of field (its first $k$, the
  delay in samples, are zeros) and $n$ of noise, and the two share
  those $n - k$ samples of field at the delay, so

  $$\rho = \frac{n - k}{\sqrt{n (1 + \sigma^2)\thinspace\big((n - k) + n \sigma^2\big)}} = 0.4815$$

  for $n = 1024$, $k = 50$, $\sigma^2 = 1$. The claim is within 0.03:
  over the seven seed sets we ran, the measured coefficient was 0.4797
  to 0.4913, at most 0.0098 from the prediction.
- **The windows stacked.** The header's `xcorr_nwin=` is the 16
  windows the stack summed, which is what the stack's amplitude reads
  against under the default `norm=none`.

We ran the flow and `check.py` with six other seed sets (11 to 13, 21
to 23, and so on to 61 to 63); every claim held. Moving the delay in
`CFG` from 0.5 to 0.51 s after a run fails both cross-correlation
peaks, and raising the stations' noise variance from 1 to 1.5 fails
the coefficient, which the construction then predicts at 0.3842.

## The figure

The flow writes [xcorr.png](xcorr.png): the correlation with B as
master and with A as master, their peaks on the dotted lines at
$+\Delta$ and $-\Delta$.

![the two cross-correlations of stations A and B](xcorr.png)
