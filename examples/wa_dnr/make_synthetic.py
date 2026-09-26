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

Every number of the synthetic is the synthetic block of ci.json
beside this file, with win0 and the file names from the top of the
same file; the flow makes the same set inside itself when it runs
that configuration (write_part), and the flags here override the
block for a set of another size.

    python3 make_synthetic.py <dir> [--nt N] [--nwin N] [--nsta N] [--seed N]
'''
import argparse
import json
from pathlib import Path

import numpy as np

from gabbro.io import rsf

HERE = Path(__file__).resolve().parent


def params_of(cfg):
    '''the synthetic's parameters from a flow configuration: its
    synthetic block, with the epoch of window 0 added.

    Args:
        cfg : the configuration, a dict with a synthetic block

    Returns:
        dict of every number the synthetic needs
    '''
    return dict(cfg['synthetic'], win0=cfg['win0'])


def velocity(freq, p):
    '''[m/s] the field's phase velocity, c(f) = c0 + c1 exp(-f / fc).

    Args:
        freq : [Hz] frequencies, a numpy array
        p    : the synthetic's parameters

    Returns:
        the phase velocity at freq
    '''
    return p['c0'] + p['c1'] * np.exp(-np.asarray(freq) / p['fc'])


def cube_axes(p):
    '''the three axes of a component cube: time, window, station.

    Args:
        p : the synthetic's parameters

    Returns:
        [rsf.Axis, rsf.Axis, rsf.Axis]
    '''
    wlen = p['nt'] * p['dt']
    return [rsf.Axis(p['nt'], p['dt'], 0.0, 'Time', 's'),
            rsf.Axis(p['nwin'], wlen, 0.0, 'Window', 's'),
            rsf.Axis(p['nsta'], 1.0, p['sta0'], 'Station', 'index')]


def stations(p, rng):
    '''[m] station x and y, uniform over the box, the first draws of rng.

    Args:
        p   : the synthetic's parameters
        rng : the generator, fresh from the seed

    Returns:
        array (2, nsta)
    '''
    return np.stack([rng.uniform(0, p['box'], p['nsta']),
                     rng.uniform(0, p['box'], p['nsta'])])


def synthesize(p):
    '''the three component cubes and the station coordinates.

    An ambient field of nwave dispersive plane waves per window from
    random azimuths, c(f) the same on every window with fresh
    spectra, so the correlations carry a known curve; the horizontals
    are the vertical projected on the azimuth times hscale. Each cube
    is scaled by the vertical's rms, then gets uncorrelated noise, a
    slow sinusoidal trend, and a burst over the first bfrac of window
    bwin.

    Args:
        p : the synthetic's parameters

    Returns:
        dict: N, E, Z float32 arrays (nsta, nwin, nt); xy (2, nsta)
    '''
    rng   = np.random.default_rng(p['seed'])
    nt, nwin, nsta = p['nt'], p['nwin'], p['nsta']
    wlen  = nt * p['dt']
    t     = np.arange(nt) * p['dt']
    xy    = stations(p, rng)
    fr    = np.fft.rfftfreq(nt, p['dt'])
    cf    = velocity(fr, p)
    band  = ((fr > p['fmin']) & (fr < p['fmax'])).astype('=f8')
    field = {c: np.zeros((nsta, nwin, nt)) for c in 'NEZ'}
    for w in range(nwin):
        for _ in range(p['nwave']):
            th  = rng.uniform(0, 2 * np.pi)
            src = (rng.standard_normal(fr.size) + 1j * rng.standard_normal(fr.size)) * band
            for s in range(nsta):
                dly = (xy[0, s] * np.cos(th) + xy[1, s] * np.sin(th)) / cf
                tr  = np.fft.irfft(src * np.exp(-2j * np.pi * fr * dly), n=nt)
                field['Z'][s, w] += tr
                field['N'][s, w] += p['hscale'] * np.cos(th) * tr
                field['E'][s, w] += p['hscale'] * np.sin(th) * tr
    out = {'xy': xy}
    for c in 'NEZ':
        fld  = field[c] / (np.sqrt(np.mean(field['Z'] ** 2)) + 1e-30)
        cube = (fld + p['noise'] * rng.standard_normal((nsta, nwin, nt))).astype('=f4')
        for s in range(nsta):
            drift = p['drift'] * np.sin(2 * np.pi * (np.arange(nwin)[:, None] * wlen
                                                     + t[None, :]) / p['tdrift'])
            cube[s] += drift.astype('=f4')
        cube[:, p['bwin'], : int(nt * p['bfrac'])] *= p['bgain']
        out[c] = cube
    return out


def catalog(p):
    '''the teleseism list as csv text, each event placed win windows
    after window 0, or after the last window when after_end is set:
    one inside the record above the metric, one below it, one after
    the record.

    Args:
        p : the synthetic's parameters

    Returns:
        the csv text, columns name, mw, epoch, delta_deg, usgs_id
    '''
    wlen = p['nt'] * p['dt']
    rows = ['name,mw,epoch,delta_deg,usgs_id']
    for e in p['events']:
        base = p['nwin'] if e.get('after_end') else 0
        rows.append(f"{e['name']},{e['mw']},{p['win0'] + (base + e['win']) * wlen:.0f},"
                    f"{e['delta_deg']},{e['usgs_id']}")
    return '\n'.join(rows) + '\n'


def write_cube(path, cube, p):
    '''one component cube, packed.'''
    with rsf.create(path, axes=cube_axes(p), dtype='float32',
                    data_format='native_float', pack=True) as w:
        w.array[:] = cube


def write_coords(path, xy, p):
    '''the station coordinates, n1 = 2 (x, y in metres), packed.'''
    with rsf.create(path, axes=[
            rsf.Axis(2, 1.0, 1.0, 'Coordinate', 'm'),
            rsf.Axis(p['nsta'], 1.0, 1.0, 'Station', 'index')],
            dtype='float32', data_format='native_float', pack=True) as w:
        w.array[:] = xy.T.astype('=f4')


def write_part(inputs, output, params):
    '''
    One file of the synthetic set, as the flow's action: a component
    cube, the coordinates, or the catalog. Each call makes the set
    from the seed and keeps its part, so every part is the same as
    the command line writes.

    Args:
        inputs  (list): unused, the set is made from params
        output  (str) : the file to write
        params  (dict): the synthetic's parameters and part, one of
                        N, E, Z, coords, catalog
    '''
    part = params['part']
    if part == 'catalog':
        Path(output).write_text(catalog(params))
    elif part == 'coords':
        write_coords(output, stations(params, np.random.default_rng(params['seed'])),
                     params)
    else:
        write_cube(output, synthesize(params)[part], params)


def main():
    cfg = json.loads((HERE / 'ci.json').read_text())
    p   = params_of(cfg)
    ap  = argparse.ArgumentParser()
    ap.add_argument('outdir')
    ap.add_argument('--nt',   type=int,   default=p['nt'])      # samples per window
    ap.add_argument('--nwin', type=int,   default=p['nwin'])
    ap.add_argument('--nsta', type=int,   default=p['nsta'])
    ap.add_argument('--dt',   type=float, default=p['dt'])      # [s]
    ap.add_argument('--win0', type=int,   default=p['win0'])
    ap.add_argument('--seed', type=int,   default=p['seed'])
    a = ap.parse_args()
    p.update(nt=a.nt, nwin=a.nwin, nsta=a.nsta, dt=a.dt, win0=a.win0, seed=a.seed)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    syn = synthesize(p)
    for c in 'NEZ':
        write_cube(out / f'{c}.rsf', syn[c], p)
    write_coords(out / cfg['coords'], syn['xy'], p)
    (out / cfg['catalog']).write_text(catalog(p))
    print(f'wrote {a.nsta} stations by {a.nwin} windows by {a.nt} samples to {out}')


if __name__ == '__main__':
    main()
