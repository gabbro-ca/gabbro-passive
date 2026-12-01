#!/usr/bin/env python3
# the ellipticity anchors: docs/specs/xcorr-v1.md sect. 8, E1 and E2.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, September 2026.
# Updated December 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
'''
the ellipticity anchors: docs/specs/xcorr-v1.md sect. 8, E1 and E2.

E1 builds elliptical particle motion in the time domain, proves its
sense there, runs it through xcorr rotate=y and then ellipticity, and
holds alpha to the pinned H/V and sign at rtol 1e-3: a one-way wave,
its prograde twin, and a balanced two-sided field under side=causal
and side=acausal. E2 holds the tool to a numpy evaluation of the
formula on random blocks at rtol 1e-6, block order permuted, nine and
sixteen blocks, eps across decades, every side= at an even and an odd
fft1_n; then every refusal, each before the output exists, and a run
that fails after it exists, which leaves none behind
(gabbro-ca/gabbro#175).

    tests/test_ellipticity.py --build build --core <core checkout>
'''
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

fails  = []
checks = 0
RTOL   = 1e-6                   # numpy exactness, spec sect. 8 E2
HVTOL  = 1e-3                   # the synthetic's H/V, spec sect. 8 E1

NINE    = ['RR', 'RT', 'RZ', 'TR', 'TT', 'TZ', 'ZR', 'ZT', 'ZZ']
SIXTEEN = [i + j for i in 'RTZP' for j in 'RTZP']


def check(name, ok, detail=''):
    global checks
    checks += 1
    if not ok:
        fails.append(name)
        print(f'  FAIL {name}: {detail}')


def close(name, got, want, rtol=RTOL):
    scale = np.max(np.abs(want))
    err   = np.max(np.abs(got - want)) / (scale if scale > 0 else 1.0)
    check(name, err <= rtol, f'rel err {err:g}')


def each(name, got, want, rtol=HVTOL):
    '''elementwise relative error, for the synthetic's H/V.'''
    err = np.max(np.abs(got - want) / np.abs(want))
    check(name, err <= rtol, f'rel err {err:g}')


## ---- the reference: sect. 8 of the spec, straightforwardly -------

def lag_window(ntime, side):
    '''the causal window: one on 0 < l < n/2, a half at zero lag and,
    n even, at n/2; the acausal is its mirror l -> -l.'''
    l  = np.arange(ntime)
    wp = np.where((l > 0) & (2 * l < ntime), 1.0, 0.0)
    wp[0] = 0.5
    if ntime % 2 == 0:
        wp[ntime // 2] = 0.5
    return wp if side == 'causal' else wp[(-l) % ntime]


def reference(V, names, eps=1e-4, side='both', ntime=None):
    '''V: (nblocks, nm, nr, nfreq) complex. returns (nm, nr, nfreq).'''
    at = {b: i for i, b in enumerate(names)}
    zr, rz, zz = (V[at[b]].astype(np.complex128) for b in ('ZR', 'RZ', 'ZZ'))
    if side != 'both':
        w = lag_window(ntime, side)
        zr, rz, zz = (np.fft.rfft(np.fft.irfft(b, n=ntime, axis=-1) * w,
                                  n=ntime, axis=-1) for b in (zr, rz, zz))
    p   = np.abs(zz) ** 2
    q   = p.mean(axis=(0, 1))
    den = p + eps * q
    num = 0.5 * (-1j * zr + 1j * rz) * np.conj(zz)
    return np.where(q > 0, num / np.where(den > 0, den, 1.0), 0.0)


## ---- the synthetic: elliptical motion, in the time domain --------

def synthetic(rng, psi, xs, eta, amp, nwin, ntime, sense=1.0, twin=False,
              vel=1.0):
    '''N, E, Z spectra of a plane wave crossing a line of stations.

    every bin k in 1..nf-2 is an ellipse: z = A cos(phase), and along
    the propagation h = -sense eta A sin(phase), so sense=+1 is
    retrograde (at the crest the particle moves against the wave).
    psi: propagation azimuth [rad] ccw from east; xs: [m] station
    positions along it; eta: (nr, nf) prescribed H/V per station; amp:
    (nwin, nf) amplitudes; vel: [m/sample]. twin adds a second wave
    traveling the other way, in window pairs that share their phases
    and flip its sign, so every cross term between the two cancels
    exactly in the stack. returns the spectra (3, nwin, nr, nf)
    complex64 and the crest velocity of h for window 0, (nr, nbins).'''
    nf    = ntime // 2 + 1
    k     = np.arange(1, nf - 1)
    om    = 2 * np.pi * k / ntime                # [rad/sample]
    t     = np.arange(ntime)
    X     = np.zeros((3, nwin, len(xs), nf), dtype=np.complex128)
    crest = None
    waves = [1.0, -1.0] if twin else [1.0]
    phs   = None
    for w in range(nwin):
        if not twin or w % 2 == 0:
            phs = rng.uniform(0.0, 2 * np.pi, (len(waves), k.size))
        ser = np.zeros((3, len(xs), ntime))
        for iw, d in enumerate(waves):
            sgn = -1.0 if (d < 0 and w % 2 == 1) else 1.0
            tau = d * np.asarray(xs) / vel       # [samples] arrival
            ph  = (om[None, :, None] * (t[None, None, :] - tau[:, None, None])
                   + phs[iw][None, :, None])
            a   = sgn * amp[w, k][None, :, None]
            z   = a * np.cos(ph)
            h   = -sense * eta[:, k][:, :, None] * a * np.sin(ph)
            ser[0] += (h * d * np.sin(psi)).sum(axis=1)
            ser[1] += (h * d * np.cos(psi)).sum(axis=1)
            ser[2] += z.sum(axis=1)
            if w == 0 and iw == 0:
                top   = np.argmax(z, axis=-1)
                nxt   = np.take_along_axis(h, ((top + 1) % ntime)[..., None], -1)
                prv   = np.take_along_axis(h, ((top - 1) % ntime)[..., None], -1)
                crest = (nxt - prv)[..., 0]
        X[:, w] = np.fft.rfft(ser, axis=-1)
    ## the empty bins carry rounding only; zero them, as a bin the
    ## input never filled.
    X[..., 0] = X[..., -1] = 0.0
    return X.astype(np.complex64), crest


def pair_azimuth(recs):
    '''theta(m, r) of spec sect. 3; atan2(0, 0) = 0 on the diagonal.'''
    x, y = recs[:, 0].astype(np.float64), recs[:, 1].astype(np.float64)
    return np.arctan2(y[None, :] - y[:, None], x[None, :] - x[:, None])


def overflowing(path):
    '''a packed file's bytes with n1, n2, n3 declared 2^31 - 1 each: a
    shape of about 2^93 elements, which a pipe cannot be measured
    against (the 2026-09-25 external review, 4.10).'''
    d = open(path, 'rb').read()
    for k in (b'n1', b'n2', b'n3'):
        d = re.sub(rb'(?m)^' + k + rb'=\d+$', k + b'=2147483647', d, count=1)
    return d


## ---- driving the tools -------------------------------------------

class harness:
    def __init__(self, build, core, work):
        self.bin   = str(Path(build).resolve() / 'gbellipticity')
        self.xcorr = str(Path(build).resolve() / 'gbxcorr')
        self.work  = Path(work)
        self.env   = dict(os.environ, GB_DATAPATH=str(self.work / 'datapath'))
        (self.work / 'datapath').mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(Path(core) / 'python'))
        from gabbro.io import rsf
        self.rsf = rsf
        self.n   = 0

    def write(self, name, arr, d1=1.0, o1=0.0, keys=None):
        '''arr in numpy order (..., n1): axes reversed into rsf.'''
        path = self.work / name
        axes = [(arr.shape[-1], d1, o1)] + \
               [(n, 1.0, 0.0) for n in arr.shape[-2::-1]]
        with self.rsf.create(path, axes, dtype=str(arr.dtype),
                             pack=True, keys=keys) as g:
            g[:] = arr
        return str(path)

    def run(self, args, expect_fail=False, tool=None):
        p = subprocess.run([tool or self.bin] + args, capture_output=True,
                           env=self.env, cwd=self.work)
        if expect_fail:
            return p
        if p.returncode != 0:
            raise RuntimeError(f'{Path(tool or self.bin).name} '
                               f'{" ".join(args)}: {p.stderr.decode()}')
        return p

    def out(self):
        self.n += 1
        return f'out{self.n}.rsf'

    def read(self, name):
        return self.rsf.open(self.work / name)

    def through(self, X, recs, ntime, tag, args=()):
        '''N, E, Z spectra through xcorr rotate=y and ellipticity.'''
        paths = [self.write(f'{tag}{c}.rsf', X[i], keys={'fft1_n': ntime})
                 for i, c in enumerate('NEZ')]
        rp = self.write(f'{tag}recs.rsf', recs)
        c  = f'{tag}c.rsf'
        self.run(paths + ['rotate=y', f'recs={rp}', f'out={c}',
                          'device=cpu'], tool=self.xcorr)
        o = self.out()
        self.run([c, f'out={o}'] + list(args))
        return self.read(o).array


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', default='build')
    ap.add_argument('--core', default='build-core')
    args = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix='gb-ellipticity-'))
    try:
        rc = body(harness(args.build, args.core, work))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return rc


def body(h):
    rng = np.random.default_rng(11)
    e1_oneway(h, rng)
    e1_twosided(h, rng)
    e2_exactness(h, rng)
    refusals(h, rng)
    discards(h, rng)
    print(f'ellipticity anchors: {checks} checks, {len(fails)} failed')
    return 1 if fails else 0


def line_of(xs, psi):
    return np.stack([np.asarray(xs) * np.cos(psi),
                     np.asarray(xs) * np.sin(psi)], axis=1).astype(np.float32)


def e1_oneway(h, rng):
    '''E1: a one-way wave at an oblique azimuth, retrograde and then
    prograde, noise-like amplitudes window to window.'''
    ntime, nwin = 64, 12
    nf    = ntime // 2 + 1
    psi   = np.deg2rad(30.0)
    xs    = [0.0, 40.0, 95.0, 150.0]                      # [m]
    fr    = np.arange(nf) / nf
    eta   = (0.4 + 1.2 * fr)[None, :] * (1.0 + 0.1 * np.arange(4))[:, None]
    amp   = rng.uniform(0.5, 1.5, (nwin, nf))
    recs  = line_of(xs, psi)
    th    = pair_azimuth(recs)
    want  = (-0.5 * (eta[:, None, :] + eta[None, :, :])
             * np.cos(psi - th)[:, :, None])              # (nm, nr, nf)
    band  = slice(1, nf - 1)

    for sense, tag in ((1.0, 'retro'), (-1.0, 'pro')):
        X, crest = synthetic(rng, psi, xs, eta, amp, nwin, ntime,
                             sense=sense, vel=7.0)
        ## the sense, from the geometry: at the crest of every bin's
        ## orbit the horizontal velocity along the propagation points
        ## backward for retrograde motion and forward for prograde.
        check(f'E1 the {tag} synthetic has the {tag} sense',
              np.all(np.sign(crest) == -sense), f'{crest}')
        a = h.through(X, recs, ntime, f'e1{tag}')
        each(f'E1 {tag} alpha is -(eta_m + eta_r)/2 cos(psi - theta)',
             a[..., band], sense * want[..., band])
        check(f'E1 {tag} alpha is real',
              np.max(np.abs(a[..., band].imag))
              <= HVTOL * np.max(np.abs(a[..., band])))
        check(f'E1 {tag} empty bins come out zero',
              np.all(a[..., 0] == 0) and np.all(a[..., -1] == 0))

    ## the sign sentence, read straight: retrograde, receiver upstream
    ## of the master (energy traveling receiver to master) is positive.
    X, _ = synthetic(rng, psi, xs, eta, amp, nwin, ntime, vel=7.0)
    a    = h.through(X, recs, ntime, 'e1sign')
    up   = np.array(xs)[None, :] < np.array(xs)[:, None]  # r upstream of m
    check('E1 retrograde receiver-to-master is positive',
          np.all(a[up][:, band].real > 0) and
          np.all(a[up.T & ~np.eye(4, dtype=bool)][:, band].real < 0))


def e1_twosided(h, rng):
    '''E1's two-sided twin: a balanced field under a smooth band, one
    lag side recovering the pinned H/V where side=both cannot.'''
    ntime, nwin = 512, 8
    nf    = ntime // 2 + 1
    psi   = np.deg2rad(30.0)
    xs    = [0.0, 40.0, 95.0, 150.0]                      # [m]
    fb    = np.arange(nf)
    fr    = fb / nf
    eta   = (0.4 + 1.2 * fr)[None, :] * (1.0 + 0.1 * np.arange(4))[:, None]
    ## a gaussian band: arrivals at 40 to 150 samples, about five wide.
    amp   = np.tile(np.exp(-0.5 * ((fb - 128.0) / 16.0) ** 2), (nwin, 1))
    recs  = line_of(xs, psi)
    X, _  = synthetic(rng, psi, xs, eta, amp, nwin, ntime, twin=True,
                      vel=1.0)
    band  = amp[0] ** 2 > 0.01 * np.max(amp[0] ** 2)
    off   = ~np.eye(4, dtype=bool)
    mean  = 0.5 * (eta[:, None, :] + eta[None, :, :])
    ## the window halves each self-pair's zero-lag arrival, whose
    ## spectrum then spreads and sets Q at the band's weak edges; a
    ## small eps keeps that water level out of what this measures.
    for side, sg in (('causal', 1.0), ('acausal', -1.0)):
        a = h.through(X, recs, ntime, f'e1{side}', [f'side={side}',
                                                     'eps=1e-8'])
        each(f'E1 two-sided side={side} recovers {"+-"[sg < 0]}'
             '(eta_m + eta_r)/2', a[off][:, band], sg * mean[off][:, band])
    a = h.through(X, recs, ntime, 'e1both')
    err = np.median(np.abs(a[off][:, band] - mean[off][:, band])
                    / mean[off][:, band])
    check('E1 two-sided side=both is not H/V', err > 0.5, f'median {err:g}')


def blocks_volume(h, rng, name, names, nm=3, nr=4, ntime=10, perm=True,
                  keys=None, zero_bin=None, o1=0.0):
    '''random blocks under a permuted xcorr_blocks=, as xcorr writes
    them (fft1_n, xcorr_rotate, xcorr_decon, and the names).'''
    nf    = ntime // 2 + 1
    order = list(rng.permutation(names)) if perm else list(names)
    V     = (rng.standard_normal((len(order), nm, nr, nf)) +
             1j * rng.standard_normal((len(order), nm, nr, nf))
             ).astype(np.complex64)
    if zero_bin is not None:
        V[order.index('ZZ'), :, :, zero_bin] = 0.0
    k = {'fft1_n': ntime, 'xcorr_blocks': ','.join(order),
         'xcorr_rotate': 1, 'xcorr_decon': 0}
    k.update(keys or {})
    return h.write(name, V, d1=0.1, o1=o1, keys=k), V, order


def e2_exactness(h, rng):
    '''E2: numpy exactness on random blocks.'''
    for names, label in ((NINE, 'nine'), (SIXTEEN, 'sixteen')):
        p, V, order = blocks_volume(h, rng, f'e2{label}.rsf', names,
                                    zero_bin=2)
        for eps in (1e-6, 1e-4, 1e-2, 1.0):
            o = h.out()
            h.run([p, f'out={o}', f'eps={eps}'])
            close(f'E2 {label} blocks eps={eps}', h.read(o).array,
                  reference(V, order, eps=eps))
        o = h.out()
        h.run([p, f'out={o}'])
        a = h.read(o)
        close(f'E2 {label} blocks default eps', a.array,
              reference(V, order))
        check(f'E2 {label} the empty ZZ bin comes out zero',
              np.all(a.array[..., 2] == 0))
        check(f'E2 {label} the output is frequency, receiver, master',
              a.shape == V.shape[1:], f'{a.shape}')

    for ntime in (10, 9):
        p, V, order = blocks_volume(h, rng, f'e2side{ntime}.rsf', NINE,
                                    ntime=ntime)
        for side in ('both', 'causal', 'acausal'):
            o = h.out()
            h.run([p, f'out={o}', f'side={side}', 'eps=1e-3'])
            a = h.read(o)
            close(f'E2 side={side} fft1_n={ntime}', a.array,
                  reference(V, order, eps=1e-3, side=side, ntime=ntime))
            check(f'E2 side={side} is in the header',
                  a.header.get('ellipticity_side') == side and
                  float(a.header.get('ellipticity_eps', 'nan')) == 1e-3,
                  f'{a.header}')


def refusals(h, rng):
    '''each refusal before the output exists.'''
    def refused(name, args, phrase):
        o = h.out()
        r = h.run(args + [f'out={o}'], expect_fail=True)
        check(f'refused: {name}',
              r.returncode != 0 and phrase in r.stderr.decode() and
              not (h.work / o).exists(),
              f'rc {r.returncode}: {r.stderr.decode()}')

    good, _, _ = blocks_volume(h, rng, 'rgood.rsf', NINE)
    lagd = h.write('rlag.rsf', rng.standard_normal((9, 2, 2, 9))
                   .astype(np.float32),
                   keys={'xcorr_blocks': ','.join(NINE), 'xcorr_rotate': 1,
                         'xcorr_decon': 0})
    refused('a float (lag-domain) volume', [lagd], 'complex')

    plain = h.write('rplain.rsf', np.ones((9, 2, 2, 6), dtype=np.complex64))
    refused('a volume that is not xcorr output', [plain], 'xcorr_blocks')

    p, _, _ = blocks_volume(h, rng, 'rnorot.rsf', NINE,
                            keys={'xcorr_rotate': 0,
                                  'xcorr_blocks': ','.join(
                                      ['NN', 'NE', 'NZ', 'EN', 'EE', 'EZ',
                                       'ZN', 'ZE', 'ZZ'])})
    refused('an unrotated volume', [p], 'rotate=y')

    p, _, _ = blocks_volume(h, rng, 'rdecon.rsf', NINE,
                            keys={'xcorr_decon': 1})
    refused('a deconvolved volume', [p], 'decon')

    ## norm=whiten divides every window by both amplitude spectra, so
    ## the blocks carry phase alone and the ratio would read one; a
    ## volume written before the rename of 2026-09-26 says coherency.
    p, _, _ = blocks_volume(h, rng, 'rwh.rsf', NINE,
                            keys={'xcorr_norm': 'whiten'})
    refused('a whitened volume', [p], 'norm=whiten')
    p, _, _ = blocks_volume(h, rng, 'rcoh.rsf', NINE,
                            keys={'xcorr_norm': 'coherency'})
    refused('a volume from before the rename', [p], 'norm=coherency')
    xs    = [0.0, 40.0, 95.0]                             # [m]
    psi   = np.deg2rad(30.0)
    X, _  = synthetic(rng, psi, xs, np.ones((3, 9)), np.ones((4, 9)), 4, 16,
                      vel=7.0)
    paths = [h.write(f'rwh{c}.rsf', X[i], keys={'fft1_n': 16})
             for i, c in enumerate('NEZ')]
    rp    = h.write('rwhrecs.rsf', line_of(xs, psi))
    h.run(paths + ['rotate=y', f'recs={rp}', 'norm=whiten',
                   'out=rwhc.rsf', 'device=cpu'], tool=h.xcorr)
    refused('xcorr norm=whiten through the pair', ['rwhc.rsf'],
            'norm=whiten')

    miss = NINE.copy()
    miss[miss.index('RZ')] = 'RQ'
    p, _, _ = blocks_volume(h, rng, 'rmiss.rsf', miss, perm=False)
    refused('a volume without RZ', [p], 'ZR, RZ, and ZZ')

    p, _, _ = blocks_volume(h, rng, 'rcount.rsf', NINE, perm=False,
                            keys={'xcorr_blocks': ','.join(NINE[:8])})
    refused('names that disagree with n4', [p], 'n4')

    refused('eps=0', [good, 'eps=0'], 'eps=')
    refused('eps below zero', [good, 'eps=-1'], 'eps=')
    refused('an unknown side', [good, 'side=sideways'], 'side=')

    p, _, _ = blocks_volume(h, rng, 'rnolen.rsf', NINE,
                            keys={'fft1_n': 12})
    refused('one side on a mismatched fft1_n', [p, 'side=causal'], 'fft1_n')

    ## a volume windowed in frequency starts past bin zero; the lag
    ## transform of side= needs the spectrum from zero, so it is refused
    ## there, and side=both, bin by bin, still runs.
    p, V, order = blocks_volume(h, rng, 'ro1.rsf', NINE, o1=0.3)
    refused('one side on a spectrum not starting at zero',
            [p, 'side=causal'], 'o1=')
    refused('the acausal side on a spectrum not starting at zero',
            [p, 'side=acausal'], 'o1=')
    o = h.out()
    r = h.run([p, f'out={o}'], expect_fail=True)
    check('side=both on a spectrum not starting at zero runs',
          r.returncode == 0, r.stderr.decode())
    if r.returncode == 0:
        close('side=both on a spectrum not starting at zero',
              h.read(o).array, reference(V, order))
    refused('device=, on a cpu-only tool', [good, 'device=cpu'],
            "no option named 'device'")
    o = h.out()
    r = subprocess.run([h.bin, '-', f'out={o}'], input=overflowing(good),
                       capture_output=True, env=h.env, cwd=h.work)
    check('refused: a pipe declaring more elements than int64 counts',
          r.returncode != 0 and b'int64' in r.stderr and
          not (h.work / o).exists(), r.stderr.decode())


def discards(h, rng):
    '''a run that fails after its output exists leaves none behind
    (gabbro-ca/gabbro#175). the tool has one output and has read its
    input before opening it, so the failure is the output's own:
    binary=beside puts the binary next to the header, and a directory
    already at that name cannot be opened for it. a run that succeeds
    still writes the output.'''
    p, V, order = blocks_volume(h, rng, 'dgood.rsf', NINE)
    o = h.out()
    (h.work / (o + '@')).mkdir()
    r = h.run([p, f'out={o}', 'binary=beside'], expect_fail=True)
    check('a binary that cannot be created leaves no output',
          r.returncode != 0 and b'cannot create binary' in r.stderr and
          not (h.work / o).exists(),
          f'rc {r.returncode}: {r.stderr.decode()}')
    o = h.out()
    h.run([p, f'out={o}'])
    close('a run that succeeds still writes the output', h.read(o).array,
          reference(V, order))


if __name__ == '__main__':
    sys.exit(main())
