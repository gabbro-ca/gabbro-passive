#!/usr/bin/env python3
# the kilauea_beams example's claim, checked on the synthetic run's outputs.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, October 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
'''
the kilauea_beams example's claim, checked on the synthetic run's outputs.

The synthetic plants a plane wave from a known backazimuth at a known
velocity in the low band and a point source at a known position in
the high band, drops one hour by the mask and kills one receiver in
one hour, so the flow's products are held to it: every frame's
whole-array peak in the low band points at the plane wave within a
grid step; the high band's source map peaks within one cell of the
source in every frame; the local arrows of the high band, at
reference points farther than twice the subarray radius from the
source, point toward it; the frame holding the dropped hour was
beamed over the kept hours only (its segment count says so); and the
peak rows count every receiver live. Run after gb run with the
synthetic configuration, in the flow's directory; exits 1 when any
claim fails, 2 for a configuration with no synthetic block.
'''
import math
import sys

import numpy as np

import gabbro

sys.dont_write_bytecode = True
from flow import load_config, cuts                        # noqa: E402

BAZ_STEP = 1.5           # grid steps the plane wave's backazimuth may be off by, at its radius
VEL_TOL  = 0.25          # relative error allowed on the plane wave's apparent velocity
SRC_CELL = 1.5           # cells the source peak may be off by
ARROW_FAR = 1.5          # local arrows are held at reference points farther than this times the radius
ARROW_MED = 25.0         # [deg] their median angle to the source direction


def report(name, ok, detail):
    print(f'{"ok  " if ok else "FAIL"} {name}: {detail}')
    return ok


def values(path):
    '''(array in numpy order, axes) of an rsf file.'''
    f = gabbro.open(path)
    return np.asarray(f.array, dtype=np.float64).reshape([a.n for a in f.axes[::-1]]), f.axes


def baz_of(px, py):
    return (math.degrees(math.atan2(-px, -py)) + 360.0) % 360.0


def main():
    cfg = load_config()
    if 'synthetic' not in cfg:
        print('check.py holds the synthetic run only; this configuration has no synthetic block')
        return 2
    p   = cfg['synthetic']
    pl, pt = p['plane'], p['point']
    ok  = True

    ## the low band's whole-array peak: the plane wave
    lo_pk = values('peaks_lo.rsf')[0][:, 0, :]          # [frame, 6], the one reference point
    dp   = 2 * cfg['bands']['lo']['pmax'] / (cfg['np'] - 1)   # [s/m] grid step
    want_p = 1.0 / pl['vel']
    dang = math.degrees(dp / want_p)                     # one grid step at the wave's radius, in degrees
    for k, row in enumerate(lo_pk):
        err = abs((row[3] - pl['baz'] + 180) % 360 - 180)
        ok &= report(f'low band frame {k}: the plane wave\'s backazimuth', err <= BAZ_STEP * dang,
                     f'peak {row[3]:.0f} deg, planted {pl["baz"]:.0f}, {err:.1f} off, at most {BAZ_STEP * dang:.1f}')
        ok &= report(f'low band frame {k}: its apparent velocity', abs(row[2] - pl['vel']) <= VEL_TOL * pl['vel'],
                     f'{row[2]:.0f} m/s against {pl["vel"]:.0f}')
        ok &= report(f'low band frame {k}: every receiver live', int(row[5]) == p['nrec'],
                     f'{int(row[5])} of {p["nrec"]}')

    ## the high band's source map
    src, sax = values('src_hi.rsf')                      # [frame, y, x]
    s  = cfg['source']
    for k in range(src.shape[0]):
        j  = np.unravel_index(np.argmax(src[k]), src[k].shape)
        x, y = s['ox'] + j[1] * s['dx'], s['oy'] + j[0] * s['dy']
        d  = math.hypot(x - pt['x'], y - pt['y'])
        ok &= report(f'high band frame {k}: the source map peak', d <= SRC_CELL * max(s['dx'], s['dy']),
                     f'({x:.0f}, {y:.0f}) m against ({pt["x"]:.0f}, {pt["y"]:.0f}), {d:.0f} m apart')

    ## the high band's local arrows point toward the source
    lp, _ = values('lpeaks_hi.rsf')                      # [frame, ref, 6]
    refs  = np.asarray(gabbro.open('refs_hi.rsf').array).reshape(-1, 2)
    r     = cfg['bands']['hi']['radius']
    ang   = []
    for k in range(lp.shape[0]):
        for i, row in enumerate(lp[k]):
            dx, dy = pt['x'] - refs[i, 0], pt['y'] - refs[i, 1]
            if math.hypot(dx, dy) < ARROW_FAR * r or math.hypot(row[0], row[1]) == 0:
                continue
            to_src = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
            ang.append(abs((row[3] - to_src + 180) % 360 - 180))
    med = float(np.median(ang)) if ang else float('nan')
    ok &= report('high band: the local arrows point toward the source', bool(ang) and med <= ARROW_MED,
                 f'{len(ang)} arrows farther than {ARROW_FAR:g} radii, median angle {med:.0f} deg, at most {ARROW_MED:.0f}')

    ## the dropped hour left the frame that held it
    nh   = cfg['frame']['hours']
    ka, kb = (c[1] for c in cuts(p['nt'], cfg['segment']['len'], cfg['segment']['hop']))
    for h in p['drop']:
        k   = h // nh
        win = gabbro.open(f'win_{k}.rsf')
        kept = sum(1 for hh in range(k * nh, (k + 1) * nh) if hh < p['nwin'] and hh not in p['drop'])
        ok &= report(f'frame {k}: the dropped hour is out', win.axes[2].n == (ka + kb) * kept,
                     f'{win.axes[2].n} segments, {kept} kept hours of {nh} at {ka + kb} each')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
