# the wa_dnr example: a tiny synthetic input set in the deliverable's layout, for a dry run.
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
'''
Writes N.rsf, E.rsf, Z.rsf as [time][window][station] cubes, a
coords.rsf, and a teleseisms.csv into a directory, small enough to
run the whole flow on a laptop: a dispersive ambient field with a
known phase-velocity curve under noise, a slow trend, and a burst
in one window, so the detrend, the RMS gate, the earthquake list,
and the picks each have something to do.

    python3 make_synthetic.py <dir> [--nt 3000] [--nwin 8] [--nsta 6]
'''
import argparse
from pathlib import Path

import numpy as np

from gabbro.io import rsf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir')
    ap.add_argument('--nt',   type=int,   default=6000)    # samples per window
    ap.add_argument('--nwin', type=int,   default=8)
    ap.add_argument('--nsta', type=int,   default=6)
    ap.add_argument('--dt',   type=float, default=0.02)    # [s]
    ap.add_argument('--win0', type=int,   default=1755388800)
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rng  = np.random.default_rng(2026)
    wlen = a.nt * a.dt
    t    = np.arange(a.nt) * a.dt
    xy   = np.stack([rng.uniform(0, 3000, a.nsta), rng.uniform(0, 3000, a.nsta)])
    ## an ambient field: dispersive plane waves from random azimuths,
    ## c(f) = 800 + 1200 exp(-f / 2) m/s, the same on every window
    ## with fresh spectra, so the correlations carry a known curve
    fr    = np.fft.rfftfreq(a.nt, a.dt)
    cf    = 800.0 + 1200.0 * np.exp(-fr / 2.0)
    band  = ((fr > 0.1) & (fr < 8.0)).astype('=f8')
    field = {c: np.zeros((a.nsta, a.nwin, a.nt)) for c in 'NEZ'}
    for w in range(a.nwin):
        for _ in range(24):
            th  = rng.uniform(0, 2 * np.pi)
            src = (rng.standard_normal(fr.size) + 1j * rng.standard_normal(fr.size)) * band
            for s in range(a.nsta):
                dly = (xy[0, s] * np.cos(th) + xy[1, s] * np.sin(th)) / cf
                tr  = np.fft.irfft(src * np.exp(-2j * np.pi * fr * dly), n=a.nt)
                field['Z'][s, w] += tr
                field['N'][s, w] += 0.7 * np.cos(th) * tr
                field['E'][s, w] += 0.7 * np.sin(th) * tr
    for c in 'NEZ':
        fld  = field[c] / (np.sqrt(np.mean(field['Z'] ** 2)) + 1e-30)
        cube = (fld + 0.3 * rng.standard_normal((a.nsta, a.nwin, a.nt))).astype('=f4')
        for s in range(a.nsta):
            drift = 3.0 * np.sin(2 * np.pi * (np.arange(a.nwin)[:, None] * wlen + t[None, :]) / 900.0)
            cube[s] += drift.astype('=f4')
        cube[:, 2, : a.nt // 4] *= 20.0                                  # a burst
        with rsf.create(out / f'{c}.rsf', axes=[
                rsf.Axis(a.nt, a.dt, 0.0, 'Time', 's'),
                rsf.Axis(a.nwin, wlen, 0.0, 'Window', 's'),
                rsf.Axis(a.nsta, 1.0, 1001.0, 'Station', 'index')],
                dtype='float32', data_format='native_float', pack=True) as w:
            w.array[:] = cube
    with rsf.create(out / 'coords.rsf', axes=[
            rsf.Axis(2, 1.0, 1.0, 'Coordinate', 'm'),
            rsf.Axis(a.nsta, 1.0, 1.0, 'Station', 'index')],
            dtype='float32', data_format='native_float', pack=True) as w:
        w.array[:] = xy.T.astype('=f4')
    ## one teleseism in window 1, one below the metric, one out of range
    (out / 'teleseisms.csv').write_text(
        'name,mw,epoch,delta_deg,usgs_id\n'
        f'far_big,7.5,{a.win0 + 1.5 * wlen:.0f},113,x1\n'
        f'near_small,4.0,{a.win0 + 3.5 * wlen:.0f},5,x2\n'
        f'later,7.8,{a.win0 + (a.nwin + 4) * wlen:.0f},50,x3\n')
    print(f'wrote {a.nsta} stations by {a.nwin} windows by {a.nt} samples to {out}')


if __name__ == '__main__':
    main()
