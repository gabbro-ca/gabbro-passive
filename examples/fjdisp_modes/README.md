# Two modes from one master's correlations

Updated 2026-11-16 20:42 MST

The worked example of `gbfjdisp`
([manual](../../docs/tools/fjdisp.md), spec
[`docs/specs/fjdisp-v1.md`](../../docs/specs/fjdisp-v1.md)): one
master's correlations with every receiver of a 150-receiver cloud
scattered over a 3 km disk, carrying a fundamental Rayleigh mode
$c_0(f) = 500 + 1500 / (1 + (f/0.5)^2)$ m/s and a first higher mode
$1.45\,c_0(f)$, and the three panels `gbfjdisp` writes of them.

A python action makes the gather as a sum over the band of
$a(\omega)\,J_0(\omega r / c(\omega))\cos\omega t$ per receiver,
$r$ the distance from the master, so the answer is known exactly;
another writes the receiver table. `gbfjdisp` then writes the adjoint
(`method=adj`, the frequency-Bessel panel of the raw cloud), the
damped least-squares panel (`niter=0`, with the array's limits
`fal.rsf` and the solve's diagnostics `diag.rsf` beside it) and the
Cauchy-sparse panel (`niter=8 sig_frac=2`). A last action draws the
three with the true curves (white) and the aperture curve
$c = 2\pi f / (4 k_\text{ap})$ (orange).

## Running it

```sh
gb plan --tree      # what would run, and why
gb run              # the gather, the three panels, the figure
python3 check.py    # hold the outputs to the claims below
gb repro            # rerun apart and compare every output bit for bit
```

`PATH` must hold `gb`, the core's tools and this repository's
`gbfjdisp` (the [index](../README.md) says how from a source
checkout); about ten seconds on one core. Every number is in the
`CFG` dictionary at the top of `flow.py`.

## The graph

```text
recs          run  this task has not run before
|-- adjoint   run  upstream gather and recs will rebuild
|   `-- draw  run  upstream adjoint, damped and sparse will rebuild
|-- damped    run  upstream gather and recs will rebuild
|   `-- draw  ...  shown above
`-- sparse    run  upstream gather and recs will rebuild
    `-- draw  ...  shown above
gather        run  this task has not run before
|-- adjoint   ...  shown above
|-- damped    ...  shown above
`-- sparse    ...  shown above
```

## What check.py holds

Above the orange curve a ridge is placed by the array's aperture, not
by the data, so the claims are made where both modes lie below it
(from about 0.9 Hz on this cloud):

- the two strongest ridges of the damped panel are the fundamental to
  2 per cent and the higher mode to 4 per cent (worst 1.6 and 3.8 per
  cent over 66 frequencies when written);
- the Cauchy-sparse panel the same from 1.3 Hz, where its sparsity
  first admits the weaker mode (worst 0.8 per cent for both over 46);
- the damped solve took no iteration (`diag.rsf`, row 0);
- the panel's axes are named, with units.

The same construction is the tool's anchor F2 (`tests/test_fjdisp.py`).
Below 0.9 Hz the panels still carry the fundamental, but lean fast of
it as the wavelength approaches the aperture: that lean is the array's
resolution, and the orange curve is where to stop reading.

`fal.rsf` and `diag.rsf` are side outputs a parameter names: `gb clean
--all` leaves them, so remove them by hand before the policy scripts.
