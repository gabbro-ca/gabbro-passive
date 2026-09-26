#!/usr/bin/env python3
# the wa_dnr example's claim, checked on the synthetic run's outputs.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, September 2026.
#
# Copyright 2026 The gabbro authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
# Algorithm:  the teleseism metric of the WA DNR Phase I report, as
#             steps.py states it; the fold of docs/specs/chain-tools-v1.md.
'''
the wa_dnr example's claim, checked on the synthetic run's outputs.

The synthetic's phase velocity is known, c(f) = c0 + c1 exp(-f / fc),
so the chain's products are held to it where they are right at this
size: the selection drops every window the catalog claims and keeps
about keep percent of the rest; the fold is (s(t) + s(-t)) / 2 of the
stack on a lag axis symmetric about zero; the reference curve and the
picks follow c(f); and the velocity map's median over the cells rays
cross follows c(f) from MAP_BAND's low end to its high end. Above
2 Hz the map is biased high, which is printed and not claimed.
Run after gb run with the synthetic configuration, in the flow's
directory; exits 1 when any claim fails, 2 for a configuration with
no synthetic block.
'''
import math
import sys

import numpy as np

import gabbro

## the flow's configuration and the synthetic's curve, read from their
## sources: no byte code is written, so an edit can never be shadowed
sys.dont_write_bytecode = True
from flow import load_config                                # noqa: E402
from make_synthetic import params_of, velocity              # noqa: E402

FOLD_TOL  = 1e-6          # fold identity, a fraction of the stack's peak
REF_BAND  = (1.0, 5.0)    # [Hz] where the reference curve is held
REF_MED   = 0.02          # median relative error of the reference there
REF_PT    = 0.05          # relative error a reference point may have
REF_FRAC  = 0.90          # least share of reference points within REF_PT
PICK_BAND = (0.5, 2.0)    # [Hz] where the two-station picks are held
PICK_MED  = 0.03          # median relative error of the picks there
MAP_BAND  = (0.5, 2.0)    # [Hz] where the map is held
MAP_TOL   = 0.12          # the map's median error at any frequency there
MAP_MEAN  = 0.04          # the band's mean of those median errors
SHOW      = (3.0, 4.0, 5.0)   # [Hz] where the map's bias is printed, not claimed
BAND_TOL  = 1e-3          # [Hz] slack at a band's ends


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


def note(detail):
    '''print a measurement that is shown and not claimed.'''
    print(f'     {detail}')


def values(path):
    '''(array, axes) of an rsf file, the array in float64.'''
    f = gabbro.open(path)
    return np.asarray(f.array, dtype=np.float64), f.axes


def coords(ax):
    '''the sample positions of an axis.'''
    return ax.o + ax.d * np.arange(ax.n)


def in_band(freq, band):
    '''the frequencies inside a closed band, within BAND_TOL of its
    ends: the picks' grid starts a fraction of a millihertz off 0.5.'''
    return (freq >= band[0] - BAND_TOL) & (freq <= band[1] + BAND_TOL)


def claimed(cfg, p):
    '''the windows the catalog's events take out: the window holding
    each event whose metric mw - 1.66 log10(delta) - 3.3 exceeds the
    threshold, and the coda windows after it.

    Args:
        cfg : the configuration
        p   : the synthetic's parameters

    Returns:
        set of window indices inside the record
    '''
    sel = cfg['select']
    out = set()
    for e in p['events']:
        if e['mw'] - 1.66 * math.log10(e['delta_deg']) - 3.3 <= sel['eq_thr']:
            continue
        w0 = math.floor((p['nwin'] if e.get('after_end') else 0) + e['win'])
        out |= {w for w in range(w0, w0 + sel['eq_coda'] + 1) if 0 <= w < p['nwin']}
    return out


def check_selection(cfg, p):
    '''the catalog's windows are gone, and about keep percent of the
    rest survive the rms gate (the level is a percentile).'''
    keep = set(np.asarray(gabbro.open('keep.rsf').array).reshape(-1).tolist())
    gone = claimed(cfg, p)
    rest = p['nwin'] - len(gone)
    want = cfg['select']['keep'] / 100 * rest
    ok   = report('the catalog\'s windows are dropped', not (gone & keep),
                  f'{sorted(gone)} claimed, {sorted(gone & keep)} of them kept')
    ok  &= report('the rms gate keeps its percentile', abs(len(keep) - want) <= 1,
                  f'{len(keep)} of the {rest} windows left survive, '
                  f'{cfg["select"]["keep"]:g}% is {want:.1f}, within one')
    return ok


def check_fold():
    '''sym9 is (s(t) + s(-t)) / 2 of stk9, on a lag axis whose zero is
    its middle sample.'''
    stk, ax = values('stk9.rsf')
    sym, _  = values('sym9.rsf')
    a       = ax[0]
    mid     = (a.n - 1) // 2
    err     = float(np.max(np.abs(sym - 0.5 * (stk + stk[..., ::-1]))) / np.max(np.abs(stk)))
    ok      = report('the lag axis is symmetric', a.n % 2 == 1 and abs(a.o + mid * a.d) <= 1e-6 * a.d,
                     f'{a.n} lags from {a.o:.2f} s by {a.d:.2f} s, zero at sample {mid}')
    ok     &= report('the fold', err <= FOLD_TOL,
                     f'sym9 against (s(t) + s(-t)) / 2 of stk9: {err:.1e} of its peak, '
                     f'at most {FOLD_TOL:.0e}')
    return ok


def check_reference(p):
    '''the reference curve from the broadband ZZ panel follows c(f).'''
    ref, ax = values('ref_curve.rsf')
    freq    = coords(ax[0])
    ref     = ref.reshape(-1)[:ax[0].n]
    m       = in_band(freq, REF_BAND) & (ref > 0)
    rel     = ref[m] / velocity(freq[m], p) - 1
    med     = float(np.median(rel))
    frac    = float(np.mean(np.abs(rel) <= REF_PT))
    return report(f'the reference curve, {REF_BAND[0]:g} to {REF_BAND[1]:g} Hz',
                  abs(med) <= REF_MED and frac >= REF_FRAC,
                  f'{int(m.sum())} points, median error {med:+.1%} (at most '
                  f'{REF_MED:.0%}), {frac:.0%} within {REF_PT:.0%} (at least {REF_FRAC:.0%})')


def check_picks(p):
    '''every pair is picked, and the picks follow c(f) at the low
    frequencies.'''
    cur, ax = values('curves.rsf')
    freq    = coords(ax[0])
    cur     = cur.reshape(ax[1].n, ax[0].n)
    live    = cur > 0
    m       = live & in_band(freq, PICK_BAND)[None, :]
    rel     = cur[m] / np.broadcast_to(velocity(freq, p), cur.shape)[m] - 1
    med     = float(np.median(rel))
    ok      = report('every pair is picked', bool(live.any(axis=1).all()),
                     f'{int(live.any(axis=1).sum())} of {ax[1].n} pairs, '
                     f'{int(live.sum())} picks of {live.size} pair-frequencies')
    ok     &= report(f'the picks, {PICK_BAND[0]:g} to {PICK_BAND[1]:g} Hz',
                     abs(med) <= PICK_MED,
                     f'{int(m.sum())} picks, median error {med:+.1%}, at most {PICK_MED:.0%}')
    return ok


def check_map(p):
    '''the map's median over the cells rays cross follows c(f) in the
    band; above it the bias is printed.'''
    vmap, ax = values('map.rsf')
    hits, _  = values('hits.rsf')
    freq     = coords(ax[2])
    nf       = ax[2].n
    vmap     = vmap.reshape(nf, -1)
    hits     = hits.reshape(nf, -1)
    med, cov = np.full(nf, np.nan), np.zeros(nf, dtype=int)
    for k in range(nf):
        crossed = hits[k] > 0
        cov[k]  = int(crossed.sum())
        if cov[k]:
            med[k] = np.median(vmap[k][crossed]) / velocity(freq[k], p) - 1
    m     = in_band(freq, MAP_BAND)
    worst = int(np.nanargmax(np.where(m, np.abs(med), np.nan)))
    ok    = report(f'the map, {MAP_BAND[0]:g} to {MAP_BAND[1]:g} Hz, each frequency',
                   bool(np.all(np.abs(med[m]) <= MAP_TOL)),
                   f'median over the crossed cells within {MAP_TOL:.0%} of c(f) at all '
                   f'{int(m.sum())}; worst {med[worst]:+.1%} at {freq[worst]:.1f} Hz, '
                   f'{cov[m].min()} to {cov[m].max()} of {vmap.shape[1]} cells crossed')
    mean  = float(np.mean(med[m]))
    ok   &= report(f'the map, {MAP_BAND[0]:g} to {MAP_BAND[1]:g} Hz, the band',
                   abs(mean) <= MAP_MEAN,
                   f'mean of those medians {mean:+.1%}, at most {MAP_MEAN:.0%}')
    shown = ', '.join(f'{med[k]:+.0%} at {freq[k]:.1f} Hz'
                      for k in (int(np.argmin(np.abs(freq - s))) for s in SHOW))
    note(f'not claimed, the map above 2 Hz: {shown}')
    return ok


def main():
    cfg = load_config()
    if 'synthetic' not in cfg:
        print('check.py holds the synthetic run to its known curve, and this '
              'configuration has no synthetic block', file=sys.stderr)
        return 2
    p   = params_of(cfg)
    ok  = check_selection(cfg, p)
    ok &= check_fold()
    ok &= check_reference(p)
    ok &= check_picks(p)
    ok &= check_map(p)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
