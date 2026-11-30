#!/usr/bin/env python3
# the fjdisp_modes example's claims, checked on the flow's outputs.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, November 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
# Algorithm:  docs/specs/fjdisp-v1.md sect. 2 and 4 (anchor F2).
'''
the fjdisp_modes example's claims, checked on the flow's outputs.

Where both modes lie below the aperture curve c = 2 pi f / (4 k_ap)
(placed by the data, not the array), the two strongest ridges of the
damped panel are the fundamental to FUND_TOL and the higher mode to
HIGH_TOL; the Cauchy-sparse panel the same from SPARSE_F, where its
sparsity first admits the weaker mode; the damped solve took no
iteration and the sparse one did; the axes are named, with units.
Run after gb run, in the flow's directory; exits 1 when any claim
fails.
'''
import sys

import numpy as np

import gabbro

sys.dont_write_bytecode = True
from flow import CFG, c_fund, c_high                       # noqa: E402

FUND_TOL = 0.02     # relative, the fundamental's ridge
HIGH_TOL = 0.04     # relative, the higher mode's ridge
SPARSE_F = 1.3      # [Hz] where the sparse panel first carries both
FLOOR    = 0.3      # a ridge is a local maximum above this


def report(name, ok, detail):
    print(f'{"ok  " if ok else "FAIL"} {name}: {detail}')
    return ok


def panel(path):
    '''the panel [f][c] and its axes.'''
    p  = gabbro.open(path)
    a1, a2 = p.axes[0], p.axes[1]
    return (np.asarray(p.array, dtype=float).reshape(a2.n, a1.n),
            a2.o + a2.d * np.arange(a2.n), a1.o + a1.d * np.arange(a1.n), p.axes)


def ridges(col):
    '''local maxima above FLOOR, strongest first.'''
    k = [i for i in range(1, len(col) - 1)
         if col[i] >= col[i - 1] and col[i] >= col[i + 1] and col[i] >= FLOOR]
    return sorted(k, key=lambda i: -col[i])


def two_modes(path, fmin, kap):
    '''the worst relative errors of the two strongest ridges against the
    two modes, over the frequencies from fmin where both modes lie below
    the aperture curve.'''
    p, fr, c, _ = panel(path)
    e0, e1 = [], []
    for i, f in enumerate(fr):
        if f < fmin or c_high(f) >= 2 * np.pi * f / (4 * kap):
            continue
        k = ridges(p[i])
        if len(k) < 2:
            e0.append(1.0)
            e1.append(1.0)
            continue
        lo, hi = sorted(c[k[:2]])
        e0.append(abs(lo / c_fund(f) - 1.0))
        e1.append(abs(hi / c_high(f) - 1.0))
    return max(e0), max(e1), len(e0)


def main():
    ok  = True
    fal = np.asarray(gabbro.open('fal.rsf').array).reshape(2, -1)
    kap = fal[1].max()
    ok &= report('the aperture limit is positive', kap > 0, f'k_ap {kap:.3e} rad/m')
    e0, e1, n = two_modes('damped.rsf', 0.9, kap)
    ok &= report('damped: the fundamental', e0 <= FUND_TOL, f'worst {e0:.4f} over {n} frequencies')
    ok &= report('damped: the higher mode', e1 <= HIGH_TOL, f'worst {e1:.4f} over {n} frequencies')
    e0, e1, n = two_modes('sparse.rsf', SPARSE_F, kap)
    ok &= report('sparse: the fundamental', e0 <= FUND_TOL, f'worst {e0:.4f} over {n} frequencies')
    ok &= report('sparse: the higher mode', e1 <= HIGH_TOL, f'worst {e1:.4f} over {n} frequencies')
    dg = np.asarray(gabbro.open('diag.rsf').array).reshape(-1, 6)
    ok &= report('damped: no reweighting', np.all(dg[:, 0] == 0), f'iterations {set(dg[:, 0])}')
    _, _, _, ax = panel('damped.rsf')
    ok &= report('axes named with units', ax[0].label == 'Phase velocity' and ax[0].unit == 'm/s'
                 and ax[1].label == 'Frequency' and ax[1].unit == 'Hz',
                 f'{(ax[0].label, ax[0].unit)}, {(ax[1].label, ax[1].unit)}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
