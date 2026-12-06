# A first dispersion curve from continuous records

Updated 2026-12-03 20:46 MST

We take half an hour of continuous records of one vertical component
at twelve stations to a phase-velocity dispersion curve, in six
pipelines of the tools a field data set goes through: the records cut
into windows, the windows' spectra, the correlation of every pair of
stations, the correlations gathered by the distance between the
stations, the dispersion panel, and the curve picked from it. The
records are synthetic and made with a phase velocity we know, so the
picked curve can be held to it. Three figures show the gather, the
panel and the curve. The [wa_dnr](../wa_dnr/README.md) example is the
nine-component chain; this is the shortest way through it.

## Run it

From this directory, with `gb`, the core's tools, and this
repository's tools on `PATH` (the [index](../README.md) says how from
a source checkout):

```sh
gb plan --tree      # what would run, and why
gb run              # make every output
python3 check.py    # hold the outputs to the claims below
gb repro            # rerun apart and compare every output bit for bit
gb clean --all      # remove the outputs and the cache
```

Every number the example depends on is in the `CFG` dictionary at the
top of `flow.py`; `check.py` reads its known answers from there too.
The flow writes nothing through a parameter, so `gb clean --all`
leaves the directory as it came.

## The flow

**The records.** Two python actions make what a field campaign brings
home. `records.rsf` holds the continuous records, time on axis 1 and
stations on axis 2, and `coords.rsf` the station coordinates, x and y
in metres on axis 1 and the stations on axis 2, in the records' order.
`gbin records.rsf` prints

```
records.rsf:
    in="stdin"
    esize=4 type=float form=native 
    n1=45000       d1=0.04        o1=0          label1="Time" unit1="s" 
    n2=12          d2=1           o2=0          label2="Station" unit2="index" 
	540000 elements 2160000 bytes
```

The twelve stations lie at random in a square 2 km on a side; the
longest pair is 2107 m apart and the shortest 230 m. The field is 24
plane waves at a time from random azimuths, each with its own white
spectrum between 0.2 and 6 Hz, travelling at the phase velocity
$c(f) = 800 + 1200\thinspace e^{-f/2}$ m/s, so a station records each
wave delayed by its distance along the wave's direction over $c(f)$.
A set of waves lasts 40 s under a sine fade and the next set starts
20 s later, so the sets cross-fade at constant power and the azimuths
keep changing through the half hour, 91 sets in all. The field is
scaled to unit rms, and each station adds white noise of its own at
0.3 of that.

**1. The windows.** `segment len=750 hop=750` cuts axis 1 of every
record into windows of 750 samples (30 s) and puts them on a new axis
2; with `hop=` equal to `len=` the windows are disjoint. `transp
plane=23` then swaps the windows and the stations. The result is
time, station, window, the layout the correlator reads:

```
windows.rsf:
    in="stdin"
    esize=4 type=float form=native 
    n1=750         d1=0.04        o1=0          label1="Time" unit1="s" 
    n2=12          d2=1           o2=0          label2="Station" unit2="index" 
    n3=60          d3=30          o3=0          label3="Window" unit3="s" 
	540000 elements 2160000 bytes
```

**2. The spectra.** `xcorr` reads spectra, not traces (`gbpassive doc
xcorr`). `fft1 n1=1000` pads each window with zeros to 1000 samples
and takes it to the 501 complex values of its non-negative
frequencies. The padding keeps the lags linear: the correlation of
two spectra is circular over the transform's length, and the manual
asks for at least the window plus `maxlag=`, 900 samples here. We
take 1000, which makes the frequency step a round 0.025 Hz; the last
section says why that matters.

```
spec.rsf:
    in="stdin"
    esize=8 type=complex form=native 
    n1=501         d1=0.025       o1=0          label1="Frequency" unit1="Hz" 
    n2=12          d2=1           o2=0          label2="Station" unit2="index" 
    n3=60          d3=30          o3=0          label3="Window" unit3="s" 
	360720 elements 2885760 bytes
```

**3. The correlations.** `xcorr domain=time maxlag=6` takes every
station as a master and every station as a receiver, multiplies the
master's spectrum by the conjugate of the receiver's, sums the
product over the 60 windows, and returns the sum to lags within 6 s
of zero. Lag is on axis 1, the receivers on axis 2, the masters on
axis 3, and axis 4 holds one block, since there is one component.
Positive lag is energy that reaches the master later. `xcorr` is this
repository's tool, so the core's `tools` module has no wrapper for
it: the stage is written `('xcorr', {...})`, and the engine finds
`gbxcorr` on `PATH`.

```
xc.rsf:
    in="stdin"
    esize=4 type=float form=native 
    n1=301         d1=0.04        o1=-6         label1="Lag" unit1="s" 
    n2=12          d2=1           o2=0          label2="Station" unit2="index" 
    n3=12          d3=1           o3=0          label3="Master" 
    n4=1           d4=1           o4=0          label4="Block" 
	43344 elements 173376 bytes
```

**4. The gather.** `offgather recs=coords.rsf doff=25` takes every
pair's distance from the coordinates and puts its correlation in the
bin that distance over 25 m rounds to: for each receiver and bin, the
mean over the masters at that distance. `stack axis=2 count=live`
then takes, in each bin, the mean over the receivers that hold a
trace there, which leaves one trace per offset bin:

```
gather.rsf:
    in="stdin"
    esize=4 type=float form=native 
    n1=301         d1=0.04        o1=-6         label1="Lag" unit1="s" 
    n2=1           d2=1           o2=0          label2="Station" unit2="index" 
    n3=85          d3=25          o3=0          label3="Offset" unit3="m" 
    n4=1           d4=1           o4=0          label4="Block" 
	25585 elements 102340 bytes
```

Of the 85 bins, 48 hold a trace: the 47 that the 66 pairs round to,
and bin 0, the stations' autocorrelations. The coordinates are listed
among the task's inputs and named by `recs=`, which makes them a
dependency without handing them to `offgather` a second time.
`offgather` can write this stack itself through `stackout=`, and the
two agree to $8 \times 10^{-8}$ of the peak; we take it down the pipe
so that it is the task's output, which `gb repro` compares and `gb
clean` removes, as they do not a file a parameter names.

Each pair is in the gather twice, once with either station as the
master, and the two are mirror images in lag. The gather is
therefore even about zero lag, exactly in 46 of its 48 traces and
within 3.5% of the trace's peak in the two whose bin holds one
station with two partners, so the lags from zero on hold all of it.

**5. The panel.** `dispersion` reads time from a source and refuses
an axis 1 that starts before zero, so `window min1=0` keeps the lags
from zero on (and moves the one-sample station axis behind the
others). `dispersion vmin=500 vmax=2000 nv=301 fmin=0.8 fmax=6
pad=500` is the phase-shift transform: each trace's spectrum is
divided by its magnitude, turned by $e^{+i \omega x / c}$ for its
offset $x$ and each trial phase velocity $c$, and summed over the
traces. The panel is the magnitude of that sum over the count of
traces, between 0 and 1, and near 1 where a wave crosses the array at
$c$. `pad=500` pads the 151 lags to 500 samples, which puts the
frequencies 0.05 Hz apart:

```
panel.rsf:
    in="stdin"
    esize=4 type=float form=native 
    n1=105         d1=0.05        o1=0.8        label1="Frequency" unit1="Hz" 
    n2=301         d2=5           o2=500        label2="Velocity" unit2="m/s" 
    n3=1           d3=1           o3=0          label3="Station" unit3="index" 
    n4=1           d4=1           o4=0          label4="Block" 
	31605 elements 126420 bytes
```

The header also carries `dispersion_live=48`, the traces summed,
which puts the panel's noise floor at $1/\sqrt{48} = 0.14$.

**6. The curve.** `pickpanel qmin=0.3` starts at the panel's largest
value, at 0.9 Hz here, and walks to lower and to higher frequencies,
at each one taking the maximum within 20% of the previous pick
(`corr=`, at its default). A pick below `qmin=` times the panel's
largest value would end the curve on that side. `curve.rsf` is the
panel's frequency axis with one phase velocity per frequency, zero
where nothing is picked.

Three python actions, `draw_gather`, `draw_panel` and `draw_curve`,
draw the figures below.

`gb plan --tree` on a fresh copy:

```
records                                 run  this task has not run before
`-- windows                             run  upstream records will rebuild
    `-- spec                            run  upstream windows will rebuild
        `-- xc                          run  upstream spec will rebuild
            `-- gather                  run  upstream xc and coords will rebuild
                |-- panel               run  upstream gather will rebuild
                |   |-- curve           run  upstream panel will rebuild
                |   |   `-- draw_curve  run  upstream curve will rebuild
                |   `-- draw_panel      run  upstream panel will rebuild
                `-- draw_gather         run  upstream gather will rebuild
coords                                  run  this task has not run before
`-- gather                              ...  shown above
11 of 11 task(s) would run
```

## What check.py asserts, and why

```
ok   the windows: 750 samples by 12 stations by 60 windows, want 750 by 12 by 60
ok   windows stacked: xcorr_nwin=60, want 60
ok   the lag axis: 301 lags of 0.04 s from -6 s, 0 s at sample 150; want 301 of 0.04 s, zero at 150
ok   the offset bins: 48 of 85 bins of 25 m hold a trace, want the 48 that 66 pairs and the stations themselves round to; the longest pair is 2107 m, bin 84
ok   the traces the panel summed: dispersion_live=48, the gather holds 48
ok   the panel on c(f), 1.5 to 6 Hz: median 0.90 (at least 0.8), least 0.67, over 91 frequencies on velocities 500 to 2000 m/s
ok   the picker's guard: qmin=0.3 of the panel's maximum 0.98 is 0.29, the noise floor 1/sqrt(48) is 0.14
ok   the array at 1.5 Hz: the longest pair, 2107 m, is 2.3 wavelengths of 911 m, at least 2
ok   every frequency is picked, 1.5 to 6 Hz: 91 of 91
ok   each pick: worst -2.0% at 1.85 Hz, at most 4%
ok   the picks: median error -0.01%, at most 1.5%
     below the band, 0.8 to 1.45 Hz, not held: -1.5% to +7.2%
```

- **The windows.** The records hold 60 whole windows of 750 samples,
  the cube is time by station by window, and the header's
  `xcorr_nwin=` says the stack summed all 60.
- **The lag axis.** `maxlag=6` at 40 ms keeps $L = 150$ lags either
  side of an exact zero, $2L + 1 = 301$ in all, from $-6$ s.
- **The offset bins.** `check.py` takes the 66 distances from
  `coords.rsf` itself. The bins that hold a trace must be the bins
  those distances round to and bin 0, the last bin must be the
  longest pair's, and `dispersion` must have summed the same 48
  traces.
- **The panel on the known curve.** The panel is a coherence, so on
  $c(f)$ it should be near 1. Its median there from 1.5 to 6 Hz must
  be at least 0.8. The seven seed sets below gave 0.87 to 0.90, a
  record half as long 0.82, and a quarter as long 0.72.
- **The picker's guard.** `qmin=` only guards the curve when `qmin=`
  times the panel's largest value is above the noise floor of the
  traces summed (`gb doc pickpanel`): 0.29 against 0.14.
- **The array at 1.5 Hz.** The picks are held where the longest pair
  of stations is at least two wavelengths apart: from 1.35 Hz here,
  and from 1.2 to 1.5 Hz on the seven arrays we ran. Below that the
  panel's ridge is as wide as the panel (at 1 Hz it is above half
  its maximum from 995 m/s to the top of the axis) and the picks
  read high, by up to 10.1% on the seven. `check.py` prints that end
  without a verdict.
- **The picks.** Every frequency from 1.5 to 6 Hz is picked, each
  pick is within 4% of $c(f)$, and their median error is within 1.5%.
  On the seven seed sets the worst pick was 1.6% to 2.7% off and the
  median error $-0.12$% to $+0.75$%. The velocity step, 5 m/s, is
  0.6% of the slowest velocity. Two hours of record brought the worst
  pick from 2.0% to 1.2% and left the end below the band up to 6.3%
  high: more record quiets the picks, and does not widen the array.

We ran the flow and `check.py` with six other seed sets (11 and 12,
21 and 22, and so on to 61 and 62), each another array and another
field; every claim held. Moving `c0` in `CFG` from 800 to 850 m/s
after a run fails the panel's claim and both claims on the picks
(the worst $-6.7$%, the median $-4.95$%). A record a quarter as long
(`trec` 450) fails the panel's claim at 0.72 and the worst pick at
$-5.0$%; half as long (`trec` 900) holds every claim.

## The figures

The flow writes [gather.png](gather.png): the 48 traces of the
gather, each drawn at its distance and scaled to its own peak. The
arrivals make a V, the same on both sides of zero lag, whose largest
sample moves out at 730 to 1100 m/s; the low frequencies lead and the
high ones trail, which is the dispersion. The two lines are the
distance over 2000 and over 500 m/s, the velocities the panel is
asked for: the arrivals lie between them. The trace at zero distance
is the autocorrelations' spike.

![the stacked correlations against the distance between the stations](gather.png)

The flow writes [panel.png](panel.png): the dispersion panel, dark
where the traces add up. One ridge runs from about 1560 m/s at 1 Hz
to 865 m/s at 6 Hz. It is as wide as the axis at the low end and
narrows as more wavelengths fit across the array: above half its
maximum from 1020 to 1615 m/s at 2 Hz, and from 825 to 910 m/s at
6 Hz.

![the dispersion panel, frequency by phase velocity](panel.png)

The flow writes [curve.png](curve.png): the picks on $c(f)$. They
follow the line from about 1.2 Hz up and rise above it toward 0.8 Hz,
where the array is one wavelength across.

![the picked curve over the curve the records were made with](curve.png)

## With records of our own

From `windows` on, the flow is what field records go through. What
changes is where the windows come from, the coordinates, and a
handful of numbers.

**The windows.** Records that are one long trace per station, time
on axis 1 and stations on axis 2, go to `segment` as here. A `hop=`
smaller than `len=` overlaps the windows: half-overlapping ones gave
119 windows here and a worst pick of $-2.2$%. Records sampled faster
than the band needs are decimated first (`bandpass fhi=`, then
`window j1=`), a slow trend is taken out with `detrend`, and the
windows that hold a transient are dropped with `winselect` once the
cube is time, station, window. [wa_dnr](../wa_dnr/README.md) does
each of these, on records that arrive already cut into windows.

**The coordinates.** `recs=` reads a float file with x and y on axis
1, in metres (easting and northing, not degrees: the offset is the
straight distance between two rows), and the stations on axis 2 in
the order of the records' axis 2. `write_coords` in `flow.py` writes
one from an array, and is the piece to copy.

**The numbers to revisit**, in the order the flow uses them:

- `twin`, `npad`: our window holds the longest travel time seven
  times over (30 s against 2107 m at 500 m/s, 4.2 s), and `fft1 n1=`
  is at least the window plus `maxlag=`. Choose a length whose
  frequency step is a short decimal. With the windows unpadded
  (750 samples, 0.0333 Hz) the lag axis came back starting at
  $-6.00000000000001$ s, `window min1=0` kept a first sample at
  $-9.6 \times 10^{-15}$ s, and `dispersion` refused the gather as
  starting before zero. `put o1=0` after the window sets the origin
  to the zero it stands for, and every claim then held.
- `maxlag`: at least the longest distance over the slowest velocity,
  those 4.2 s; we keep 6.
- `norm=` of `xcorr`: field noise is not white and its windows differ
  in loudness, which the default plain sum does nothing about.
  `norm=whiten` held every claim here (worst pick $-3.5$%).
  `norm=decon` at its default `eps=1e-4` did not (worst pick
  $-6.1$%); it held them from `eps=0.1` up, and at the default once
  the record was two hours long.
- `doff`: a small part of the shortest wavelength, 25 m against 143 m
  at 6 Hz. At 100 m the median error of the picks grew from
  $-0.01$% to $+1.1$%. Always give it: the default, the 10th
  percentile of the distances, is 463 m here.
- `vmin`, `vmax`: the velocities that bracket the arrivals in the
  gather, as the two lines of the first figure do.
- `fmin`, `fmax`: from where the longest pair is two wavelengths
  apart, to where the panel's ridge fades into its noise floor,
  $1/\sqrt{m}$ for the `dispersion_live=` traces. On a square 1 km on
  a side (longest pair 1053 m) the picks from 0.8 to 2.25 Hz read up
  to 29% high; on one 4 km on a side (4214 m, with `maxlag=9`) every
  pick from 0.8 Hz was within 1.7%, and the panel's median on $c(f)$
  fell to 0.75, which two hours of record brought back to 0.90:
  pairs further apart take longer to converge.
- `qmin`: above that floor, as `check.py` holds it.

[wa_dnr](../wa_dnr/README.md) is the chain with all of this in it:
three components rotated to radial and transverse, the selection,
band panels, and from this curve on to a curve per pair of stations
(`pickdisp`) and a velocity map (`raytomo`). Two things to know on
the way there from one component: `xcorr` names its one block `self`
in `xcorr_blocks=`, so `pickdisp` wants `block=self` where its
default is `ZZ`, and `pickdisp` reads its reference curve as
(frequency, velocity) pairs, which `curve_to_ref` in wa_dnr's
`steps.py` makes from `pickpanel`'s curve.
