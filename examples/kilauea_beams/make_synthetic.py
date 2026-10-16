# the kilauea_beams example: a tiny synthetic stand-in for the Kilauea cube, for a dry run.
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
Writes cube.rsf as a [time][hour][receiver] cube in the Kilauea
delivery's layout, mask.rsf (one float per hour, 1 keeps it),
recs.rsf (n1 = 2, x and y in metres) and vels.rsf (n1 = 2, f in Hz
then c in m/s) into a directory: a plane wave from a known
backazimuth in one band, a point source at a known position in
another, white noise under both, one hour the mask drops (filled
with a loud burst so that ignoring the mask would show), and one
receiver dead (all zero) in one kept hour, so the mask, the dead
rule, the whole-array peak, the local arrows and the source map
each have something to be held to.

Every number is the synthetic block of ci.json beside this file;
the flow makes the same set inside itself when it runs that
configuration (write_part).

    python3 make_synthetic.py <dir> [--seed N]
'''
import argparse
import json
from pathlib import Path

import numpy as np

from gabbro.io import rsf

HERE = Path(__file__).resolve().parent


def params_of(cfg):
    '''the synthetic's parameters from a flow configuration.

    Args:
        cfg (dict): the configuration, with a synthetic block

    Returns:
        dict: every number the synthetic needs
    '''
    return dict(cfg['synthetic'])


def receivers(p):
    '''[m] the receiver positions, seeded uniform in a square box.

    Args:
        p (dict): the synthetic's parameters

    Returns:
        ndarray: [nrec, 2], x east and y north
    '''
    rng = np.random.default_rng(p['seed'])
    return rng.uniform(-p['box'] / 2, p['box'] / 2, size=(p['nrec'], 2))


def band_noise(rng, nt, dt, fmin, fmax):
    '''one seeded unit-rms trace with a flat spectrum inside a band.'''
    f = np.fft.rfftfreq(nt, dt)
    s = np.zeros(len(f), np.complex128)
    m = (f >= fmin) & (f <= fmax)
    s[m] = np.exp(2j * np.pi * rng.uniform(size=m.sum()))
    x = np.fft.irfft(s, nt)
    return x / max(x.std(), 1e-30)


def delayed(src, dt, tau):
    '''the trace src delayed by tau [s] per receiver, exactly, in the frequency domain.

    Args:
        src (ndarray): [nt] the source trace
        dt  (float)  : [s] sample interval
        tau (ndarray): [nrec] delays

    Returns:
        ndarray: [nrec, nt]
    '''
    nt = len(src)
    f  = np.fft.rfftfreq(nt, dt)
    S  = np.fft.rfft(src)
    return np.fft.irfft(S[None, :] * np.exp(-2j * np.pi * f[None, :] * tau[:, None]), nt, axis=1)


def synthesize(p):
    '''
    The cube [nwin, nrec, nt] in numpy order (axis 1 time, axis 2
    hour, axis 3 receiver in the file) and the mask.

    Args:
        p (dict): the synthetic's parameters

    Returns:
        tuple: (cube [nwin, nrec, nt] float32, mask [nwin] float32)
    '''
    rng  = np.random.default_rng(p['seed'] + 1)
    xy   = receivers(p)
    nt, dt, nwin, nrec = p['nt'], p['dt'], p['nwin'], p['nrec']
    cube = np.zeros((nwin, nrec, nt), np.float64)
    pl, pt = p['plane'], p['point']
    ## the plane wave: slowness along propagation, backazimuth baz is -p
    baz  = np.radians(pl['baz'])
    px, py = -np.sin(baz) / pl['vel'], -np.cos(baz) / pl['vel']
    tau_pl = px * xy[:, 0] + py * xy[:, 1]
    tau_pt = np.hypot(xy[:, 0] - pt['x'], xy[:, 1] - pt['y']) / pt['vel']
    for h in range(nwin):
        s_pl = band_noise(rng, nt, dt, pl['fmin'], pl['fmax'])
        s_pt = band_noise(rng, nt, dt, pt['fmin'], pt['fmax'])
        cube[h]  = pl['amp'] * delayed(s_pl, dt, tau_pl)
        cube[h] += pt['amp'] * delayed(s_pt, dt, tau_pt)
        cube[h] += p['noise'] * rng.standard_normal((nrec, nt))
    mask = np.ones(nwin, np.float32)
    for h in p['drop']:
        mask[h]  = 0.0
        cube[h] *= p['burst']                       # loud: ignoring the mask would show
    cube[p['dead_hour'], p['dead_rec']] = 0.0       # one dead receiver-hour
    return cube.astype(np.float32), mask


def write_cube(path, cube, p):
    with rsf.create(path, axes=[rsf.Axis(p['nt'], p['dt'], 0.0, 'time', 's'),
                                rsf.Axis(p['nwin'], 1.0, 1.0, 'window', None),
                                rsf.Axis(p['nrec'], 1.0, 1.0, 'receiver', None)],
                    dtype='float32', data_format='native_float', pack=True) as w:
        w.array[:] = cube.transpose(1, 0, 2)              # file order: receiver slowest


def write_mask(path, mask):
    with rsf.create(path, axes=[rsf.Axis(len(mask), 1.0, 0.0, 'window', None)],
                    dtype='float32', data_format='native_float', pack=True) as w:
        w.array[:] = mask


def write_pairs(path, rows, label):
    '''an n1 = 2 table, packed.'''
    rows = np.asarray(rows, np.float32)
    with rsf.create(path, axes=[rsf.Axis(2, 1.0, 0.0, label, None),
                                rsf.Axis(len(rows), 1.0, 0.0, 'point', None)],
                    dtype='float32', data_format='native_float', pack=True) as w:
        w.array[:] = rows


def write_part(inputs, output, params):
    '''
    One file of the synthetic set, as the flow's action: cube, mask,
    recs or vels. Each call makes the set from the seed and keeps its
    part, so every part is the same as the command line writes.

    Args:
        inputs  (list): unused, the set is made from params
        output  (str) : the file to write
        params  (dict): the synthetic's parameters and part
    '''
    part = params['part']
    if part == 'recs':
        write_pairs(output, receivers(params), 'coordinate')
    elif part == 'vels':
        pt = params['point']
        write_pairs(output, [[pt['fmin'], pt['vel']], [pt['fmax'], pt['vel']]], 'f then c')
    else:
        cube, mask = synthesize(params)
        if part == 'cube':
            write_cube(output, cube, params)
        elif part == 'mask':
            write_mask(output, mask)
        else:
            raise ValueError('part %r is not cube, mask, recs or vels' % part)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir')
    ap.add_argument('--seed', type=int, default=None)
    a   = ap.parse_args()
    cfg = json.loads((HERE / 'ci.json').read_text())
    p   = params_of(cfg)
    if a.seed is not None:
        p['seed'] = a.seed
    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    for part in ('cube', 'mask', 'recs', 'vels'):
        write_part([], str(out / cfg[part]), dict(p, part=part))
    print('wrote cube, mask, recs and vels to', out)


if __name__ == '__main__':
    main()
