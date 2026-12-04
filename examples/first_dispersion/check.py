#!/usr/bin/env python3
# the first_dispersion example's claim, checked on the flow's outputs.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, December 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
'''
the first_dispersion example's claim, checked on the flow's outputs.

The records were made with a known phase velocity, c(f) = c0 + c1
exp(-f / fc), so the picked curve is held to it over PICK_BAND, where
the longest pair of stations is at least MIN_WAVES wavelengths apart:
every frequency picked, every pick within PICK_TOL of c(f), their
median error within PICK_MED. On the way there: the windows are the
ones the records hold and xcorr stacked them all; the lag axis is
symmetric about an exact zero; every pair of stations is in the offset
bin its distance rounds to; the panel is near one on c(f); and the
picker's guard, qmin times the panel's maximum, is above the panel's
noise floor. Run after gb run, in the flow's directory; exits 1 when
any claim fails.
'''
import sys

import numpy as np

import gabbro

## the flow's parameters and the records' curve, read from its source:
## no byte code is written, so an edit to flow.py can never be shadowed
## by a stale one
sys.dont_write_bytecode = True
from flow import CFG, velocity                              # noqa: E402

AXIS_TOL  = 1e-6          # [s] rounding allowed on the lag axis
PICK_BAND = (1.5, 6.0)    # [Hz] where the picks are held to c(f)
MIN_WAVES = 2.0           # wavelengths the longest pair must span there
PICK_TOL  = 0.04          # relative error any pick may have there
PICK_MED  = 0.015         # median relative error of the picks there
ON_CURVE  = 0.8           # least median of the panel on c(f) there
BAND_TOL  = 1e-3          # [Hz] slack at the band's ends


def report(name, ok, detail):
    '''print one claim's verdict.

    Args:
        name   : what is claimed
        ok     : whether it holds
        detail : the numbers behind the verdict

    Returns:
        ok
    '''
    print(f'{"ok  " if ok else "FAIL"} {name}: {detail}')
    return ok


def values(path):
    '''(array, axes, header) of an rsf file, the array in float64.'''
    f = gabbro.open(path)
    return np.asarray(f.array, dtype=np.float64), f.axes, f.header


def coords(ax):
    '''the sample positions of an axis.'''
    return ax.o + ax.d * np.arange(ax.n)


def check_windows(c):
    '''the windows are the whole ones the records hold, time by
    station by window, and xcorr stacked every one.'''
    _, ax, _ = values('windows.rsf')
    _, _, hd = values('xc.rsf')
    nw       = round(c['twin'] / c['dt'])
    want     = (nw, c['nsta'], round(c['trec'] / c['dt']) // nw)
    have     = tuple(a.n for a in ax[:3])
    nwin     = int(hd.get('xcorr_nwin', -1))
    ok       = report('the windows', have == want,
                      f'{have[0]} samples by {have[1]} stations by {have[2]} windows, '
                      f'want {want[0]} by {want[1]} by {want[2]}')
    ok      &= report('windows stacked', nwin == want[2],
                      f'xcorr_nwin={nwin}, want {want[2]}')
    return ok


def check_lags(c):
    '''2 L + 1 lags of dt, zero in the middle.'''
    _, ax, _ = values('xc.rsf')
    a        = ax[0]
    nl       = round(c['maxlag'] / c['dt'])
    lag      = coords(a)
    return report('the lag axis', a.n == 2 * nl + 1 and abs(lag[nl]) <= AXIS_TOL
                  and abs(a.d - c['dt']) <= AXIS_TOL,
                  f'{a.n} lags of {a.d:g} s from {a.o:g} s, {lag[nl]:g} s at sample {nl}; '
                  f'want {2 * nl + 1} of {c["dt"]:g} s, zero at {nl}')


def check_gather(c):
    '''every pair is in the bin its distance rounds to: the bins that
    hold a trace are those bins and bin 0, the stations themselves.

    Returns:
        (ok, the count of bins that hold a trace, [m] the longest pair)
    '''
    xy, _, _ = values('coords.rsf')
    g, ax, _ = values('gather.rsf')
    xy       = xy.reshape(-1, 2)
    dist     = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    pairs    = dist[np.triu_indices(len(xy), 1)]
    want     = {0} | {int(k) for k in np.rint(pairs / c['doff'])}
    g        = g.reshape(ax[2].n, ax[0].n)
    have     = {int(k) for k in np.nonzero(np.abs(g).max(axis=1) > 0)[0]}
    last     = int(np.rint(pairs.max() / c['doff']))
    ok       = report('the offset bins', have == want and ax[2].n == last + 1
                      and abs(ax[2].d - c['doff']) <= AXIS_TOL,
                      f'{len(have)} of {ax[2].n} bins of {ax[2].d:g} m hold a trace, want the '
                      f'{len(want)} that {len(pairs)} pairs and the stations themselves round '
                      f'to; the longest pair is {pairs.max():.0f} m, bin {last}')
    return ok, len(have), float(pairs.max())


def check_panel(c, nlive):
    '''the panel is near one on c(f), and the picker's guard is above
    the noise floor of the traces the panel summed.'''
    pan, ax, hd = values('panel.rsf')
    freq, vel   = coords(ax[0]), coords(ax[1])
    pan         = pan.reshape(ax[1].n, ax[0].n)
    live        = int(hd.get('dispersion_live', -1))
    floor       = 1 / np.sqrt(live) if live > 0 else np.inf
    guard       = c['qmin'] * pan.max()
    m           = (freq >= PICK_BAND[0] - BAND_TOL) & (freq <= PICK_BAND[1] + BAND_TOL)
    near        = np.rint((velocity(freq, c) - ax[1].o) / ax[1].d).astype(int)
    near        = np.clip(near, 0, ax[1].n - 1)
    on          = pan[near[m], np.nonzero(m)[0]]
    ok          = report('the traces the panel summed', live == nlive,
                         f'dispersion_live={live}, the gather holds {nlive}')
    ok         &= report(f'the panel on c(f), {PICK_BAND[0]:g} to {PICK_BAND[1]:g} Hz',
                         float(np.median(on)) >= ON_CURVE,
                         f'median {np.median(on):.2f} (at least {ON_CURVE}), '
                         f'least {on.min():.2f}, over {int(m.sum())} frequencies '
                         f'on velocities {vel[0]:g} to {vel[-1]:g} m/s')
    ok         &= report("the picker's guard", guard > floor,
                         f'qmin={c["qmin"]:g} of the panel\'s maximum {pan.max():.2f} is '
                         f'{guard:.2f}, the noise floor 1/sqrt({live}) is {floor:.2f}')
    return ok


def check_picks(c, longest):
    '''the picked curve follows c(f) where the array is wide enough.'''
    cur, ax, _ = values('curve.rsf')
    freq       = coords(ax[0])
    cur        = cur.reshape(-1)[:ax[0].n]
    m          = (freq >= PICK_BAND[0] - BAND_TOL) & (freq <= PICK_BAND[1] + BAND_TOL)
    live       = m & (cur > 0)
    low        = ~m & (cur > 0) & (freq < PICK_BAND[0])
    lam        = float(velocity(PICK_BAND[0], c)) / PICK_BAND[0]
    ok         = report(f'the array at {PICK_BAND[0]:g} Hz', longest >= MIN_WAVES * lam,
                        f'the longest pair, {longest:.0f} m, is {longest / lam:.1f} wavelengths '
                        f'of {lam:.0f} m, at least {MIN_WAVES:g}')
    ok        &= report(f'every frequency is picked, {PICK_BAND[0]:g} to {PICK_BAND[1]:g} Hz',
                        int(live.sum()) == int(m.sum()),
                        f'{int(live.sum())} of {int(m.sum())}')
    if not live.any():
        return False
    rel        = cur[live] / velocity(freq[live], c) - 1
    worst      = int(np.argmax(np.abs(rel)))
    ok        &= report('each pick', bool(np.all(np.abs(rel) <= PICK_TOL)),
                        f'worst {rel[worst]:+.1%} at {freq[live][worst]:.2f} Hz, '
                        f'at most {PICK_TOL:.0%}')
    ok        &= report('the picks', abs(float(np.median(rel))) <= PICK_MED,
                        f'median error {np.median(rel):+.2%}, at most {PICK_MED:.1%}')
    if low.any():
        rlow = cur[low] / velocity(freq[low], c) - 1
        print(f'     below the band, {freq[low].min():g} to {freq[low].max():g} Hz, not held: '
              f'{rlow.min():+.1%} to {rlow.max():+.1%}')
    return ok


def main():
    c    = CFG
    ok   = check_windows(c)
    ok  &= check_lags(c)
    okg, live, longest = check_gather(c)
    ok  &= okg
    ok  &= check_panel(c, live)
    ok  &= check_picks(c, longest)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
