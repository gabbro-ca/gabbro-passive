#!/usr/bin/env python3
# the hvsr anchors: docs/specs/hvsr-v1.md sect. 3, H1 to H4.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, September 2026.
# Updated January 2027.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
'''
the hvsr anchors: docs/specs/hvsr-v1.md sect. 3, H1 to H4.

H1 holds the tapers the tool writes to orthonormality, to the Thomson
tridiagonal eigenproblem, to band concentration, and to scipy's dpss
when scipy is importable. H2 runs three proportional components and
holds every output to its closed form and to a numpy construction of
the whole chain, then two horizontals peaking apart under every
combine=. H3 holds the STA/LTA rejection and the nmin= floor.
H4 holds the Konno-Ohmachi smoothing to numpy, and the smoothing of
a batch of receivers to the receiver-by-receiver one, bit for bit,
with the batch held under mem= (gabbro-ca/gabbro#179). H5 is the cpu/gpu
agreement gate, run when the build carries the cuda backend and a
card is visible, skipped out loud otherwise with the tool's own reason,
a card the build holds no kernel image for named as such
(gabbro-ca/gabbro#177; --require-cuda makes the skip a failure, the
agreement target's setting). Then the refusals,
a run that fails after its output exists, which leaves none behind
(gabbro-ca/gabbro#175), and the citation of the companion paper in
the tool's sources and documents. Every anchor but H5 runs the tool
with device=cpu explicitly.

    tests/test_hvsr.py --build build --core <core checkout>
'''
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

fails  = []
skips  = []
checks = 0
RTOL   = 1e-6
AGREE  = 1e-4                   # cuda against cpu, spec sect. 3 H5


def check(name, ok, detail=''):
    global checks
    checks += 1
    if not ok:
        fails.append(name)
        print(f'FAIL {name}\n  {detail}', file=sys.stderr)


def overflowing(path):
    '''a packed file's bytes with n1, n2, n3 declared 2^31 - 1 each: a
    shape of about 2^93 elements, which a pipe cannot be measured
    against (the 2026-09-25 external review, 4.10).'''
    d = open(path, 'rb').read()
    for k in (b'n1', b'n2', b'n3'):
        d = re.sub(rb'(?m)^' + k + rb'=\d+$', k + b'=2147483647', d, count=1)
    return d


class harness:
    def __init__(self, build, core, work):
        self.bin  = str(Path(build).resolve() / 'gbhvsr')
        self.work = Path(work)
        self.env  = dict(os.environ, GB_DATAPATH=str(self.work / 'datapath'))
        (self.work / 'datapath').mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(Path(core) / 'python'))
        from gabbro.io import rsf
        self.rsf = rsf
        self.n = 0
        ## what this build and this machine can do: cuda_built from
        ## --describe, the card from a device=cuda run on a speck, and
        ## when it fails, the tool's own words for why (a card the
        ## build holds no kernel image for is not "no card")
        d = subprocess.run([self.bin, '--describe'], capture_output=True,
                           env=self.env, cwd=self.work)
        self.cuda_built = json.loads(d.stdout)['device']['cuda_built']
        self.card = False
        self.why  = 'not a cuda build'
        if self.cuda_built:
            z = np.random.default_rng(0).standard_normal((2, 1, 64))
            zp = self.write('speck_z.rsf', z, d1=0.01)
            r = self.run([zp, f'h1={zp}', f'h2={zp}', 'out=speck_out.rsf',
                          'fmin=1', 'fmax=40', 'nmin=1', 'device=cuda'],
                         expect_fail=True)
            self.card = r.returncode == 0
            err       = r.stderr.decode().strip().splitlines()
            if not self.card:
                self.why = err[-1] if err else \
                    f'device=cuda exited {r.returncode}'

    def write(self, name, arr, d1=1.0):
        '''arr in numpy order (windows, receivers, samples).'''
        path = self.work / name
        axes = [(arr.shape[-1], d1, 0.0)] + \
               [(n, 1.0, 0.0) for n in arr.shape[-2::-1]]
        with self.rsf.create(path, axes, dtype='float32', pack=True) as g:
            g[:] = arr.astype('=f4')
        return str(path)

    def run(self, args, expect_fail=False):
        '''runs the tool; device=cpu unless the caller says which.'''
        if not any(a.startswith('device=') for a in args):
            args = args + ['device=cpu']
        p = subprocess.run([self.bin] + args, capture_output=True,
                           env=self.env, cwd=self.work)
        if expect_fail:
            return p
        if p.returncode != 0:
            raise RuntimeError(f'hvsr {" ".join(args)}: {p.stderr.decode()}')
        return p

    def out(self):
        self.n += 1
        return f'out{self.n}.rsf'

    def read(self, name):
        return self.rsf.open(self.work / name)


## ---- numpy constructions of sect. 1 -------------------------------------

def ko_smooth(y, df, b, lo, hi):
    '''Konno and Ohmachi (1998) over the whole spectrum, then cut: y
    is every bin of the half spectrum (bin j at j df); the result is
    bins lo..hi, each the window-weighted mean over every bin above
    zero frequency, the weight evaluated directly at b log10(f/fc); a
    bin at zero frequency, or b <= 0, keeps its value.'''
    f   = df * np.arange(len(y))
    out = y[lo:hi + 1].copy()
    if b <= 0:
        return out
    m = f > 0
    for ic, fc in enumerate(f[lo:hi + 1]):
        if fc <= 0:
            continue
        x = b * np.log10(f[m] / fc)
        s = np.where(np.abs(x) < 1e-6, 1.0,
                     np.sin(x) / np.where(np.abs(x) < 1e-6, 1.0, x))
        w = s ** 4
        out[ic] = np.sum(w * y[m]) / np.sum(w)
    return out


def stalta_max(x, sta_n, lta_n):
    '''the largest STA/LTA of |x| over the window, swept from the first
    full STA (Allen 1978; Withers and others 1998): at every end i from
    sta_n to n the STA is the mean of the sta_n samples before i and
    the LTA the mean of the lta_n before i, or of the window's first
    lta_n while fewer than lta_n precede i; -1 when an LTA is zero.'''
    a = np.abs(x.astype('=f8'))
    n = len(a)
    if n < lta_n:
        return -1.0
    best = 0.0
    for i in range(sta_n, n + 1):
        e   = max(i, lta_n)
        sta = a[i - sta_n:i].mean()
        lta = a[e - lta_n:e].mean()
        if lta < 1e-12:
            return -1.0
        best = max(best, sta / lta)
    return best


def chain(z, h1, h2, tapers, d1, fmin, fmax, sta, lta, sthr, nmin, kob, mode):
    '''the whole chain in numpy; z, h1, h2 are (windows, receivers, n1).'''
    n3, n2, n1 = z.shape
    nf = n1 // 2 + 1
    df = 1.0 / (n1 * d1)
    ilo = int(np.ceil(fmin / df - 1e-9))
    ihi = int(np.floor(fmax / df + 1e-9))
    ilo, ihi = max(ilo, 0), min(ihi, nf - 1)
    nfreq = ihi - ilo + 1
    sta_n = max(1, int(sta / d1))
    lta_n = int(lta / d1)
    lta_n = min(max(lta_n, sta_n + 1), n1)
    sta_n = min(sta_n, lta_n - 1)
    comb = {'nakamura': lambda a, b: np.sqrt(a * a + b * b),
            'geomean':  lambda a, b: np.sqrt(a * b),
            'rms':      lambda a, b: np.sqrt(0.5 * (a * a + b * b)),
            'max':      lambda a, b: np.maximum(a, b)}[mode]
    out = np.zeros((4, n2, nfreq))
    kept = np.zeros(n2, dtype=int)
    for ir in range(n2):
        hov = np.zeros((n3, nf, 2))
        valid = np.zeros(n3, dtype=bool)
        for iw in range(n3):
            spec = []
            for comp in (z, h1, h2):
                s = np.abs(np.fft.rfft(comp[iw, ir].astype('=f8')[None, :] * tapers, axis=-1))
                spec.append(s)
            vz = np.maximum(spec[0], 1e-30)
            hov[iw, :, 0] = np.exp(np.mean(np.log(spec[1] / vz + 1e-300), axis=0))
            hov[iw, :, 1] = np.exp(np.mean(np.log(spec[2] / vz + 1e-300), axis=0))
            rs = [stalta_max(comp[iw, ir], sta_n, lta_n) for comp in (z, h1, h2)]
            valid[iw] = all(r >= 0 for r in rs) and max(rs) <= sthr
        nvalid = int(valid.sum())
        kept[ir] = nvalid
        if nvalid < nmin:
            continue
        a = np.exp(np.mean(np.log(hov[valid, :, 0] + 1e-300), axis=0))
        b = np.exp(np.mean(np.log(hov[valid, :, 1] + 1e-300), axis=0))
        a = ko_smooth(a, df, kob, ilo, ihi)
        b = ko_smooth(b, df, kob, ilo, ihi)
        c = comb(a, b)
        lsd = np.zeros(nfreq)
        if nvalid > 1:
            ## the spread of the kept windows' combined ratios about their
            ## own log-mean, bin by bin, unsmoothed
            cw  = comb(hov[valid, ilo:ihi + 1, 0], hov[valid, ilo:ihi + 1, 1])
            lsd = np.std(np.log(cw), axis=0)
        out[0, ir] = c
        out[1, ir] = a
        out[2, ir] = b
        out[3, ir] = lsd
    return out, kept, ilo, df


## ---- the anchors ----------------------------------------------------------

def h1_tapers(h):
    for n1 in (256, 1000):
        z = np.random.default_rng(1).standard_normal((6, 1, n1))
        zp = h.write(f'h1z{n1}.rsf', z, d1=0.01)
        hp = h.write(f'h1h{n1}.rsf', 2 * z, d1=0.01)
        o = h.out()
        h.run([zp, f'h1={hp}', f'h2={hp}', f'out={o}', f'taperout=tap{n1}.rsf',
               'ntaper=5', 'nw=3', 'fmin=1', 'fmax=40'])
        T = np.array(h.read(f'tap{n1}.rsf').array, dtype='=f8')     # (5, n1)
        G = T @ T.T
        check(f'H1 n1={n1} tapers orthonormal',
              np.allclose(G, np.eye(5), atol=1e-6), f'max off {np.abs(G - np.eye(5)).max()}')
        w = 3.0 / n1
        i = np.arange(n1)
        d = np.cos(2 * np.pi * w) * ((n1 - 1) / 2.0 - i) ** 2
        e = 0.5 * np.arange(1, n1) * (n1 - np.arange(1, n1))
        Tm = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
        lam = np.array([t @ Tm @ t for t in T])
        res = [np.linalg.norm(Tm @ t - l * t) / np.linalg.norm(Tm @ t) for t, l in zip(T, lam)]
        check(f'H1 n1={n1} each taper is an eigenvector of the Thomson matrix',
              max(res) < 1e-5, f'max residual {max(res)}')
        check(f'H1 n1={n1} eigenvalues descend', np.all(np.diff(lam) < 0), repr(lam))
        f = np.fft.rfftfreq(4 * n1, 1.0)
        conc = []
        for t in T:
            S = np.abs(np.fft.rfft(t, 4 * n1)) ** 2
            conc.append(S[f <= w].sum() / S.sum())
        check(f'H1 n1={n1} the first three tapers concentrate above 0.99',
              all(c > 0.99 for c in conc[:3]), repr(conc))
        try:
            from scipy.signal.windows import dpss
            D = dpss(n1, 3, 5)
            ok = all(min(np.abs(D[k] - T[k]).max(), np.abs(D[k] + T[k]).max()) < 1e-5
                     for k in range(5))
            check(f'H1 n1={n1} tapers agree with scipy up to sign', ok)
        except ImportError:
            print('H1: scipy not importable, tapers unchecked against it',
                  file=sys.stderr)


def h2_known_ratio(h):
    rng = np.random.default_rng(2)
    n3, n2, n1 = 8, 3, 400
    d1 = 0.01
    base = np.cumsum(rng.standard_normal((n3, n2, n1)), axis=-1)
    base -= base.mean(axis=-1, keepdims=True)
    zp = h.write('h2z.rsf', base, d1=d1)
    p1 = h.write('h2h1.rsf', 2 * base, d1=d1)
    p2 = h.write('h2h2.rsf', 3 * base, d1=d1)
    for mode, want in (('nakamura', np.sqrt(13.0)), ('geomean', np.sqrt(6.0)),
                       ('rms', np.sqrt(6.5)), ('max', 3.0)):
        o = h.out()
        h.run([zp, f'h1={p1}', f'h2={p2}', f'out={o}', f'combine={mode}',
               'fmin=1', 'fmax=40', 'kob=40', 'sthr=1e9'])
        got = np.array(h.read(o).array, dtype='=f8')        # (4, n2, nfreq)
        check(f'H2 {mode}: h1/v and h2/v are 2 and 3 everywhere',
              np.allclose(got[1], 2.0, rtol=RTOL) and np.allclose(got[2], 3.0, rtol=RTOL),
              f'{got[1].min()} {got[1].max()} {got[2].min()} {got[2].max()}')
        check(f'H2 {mode}: combined is {want:.4f}',
              np.allclose(got[0], want, rtol=RTOL), f'{got[0].min()} {got[0].max()}')
        ## zero to the rounding of 3 z in float32, which the unsmoothed
        ## spread shows at the weak top of this red fixture (1.8e-6)
        check(f'H2 {mode}: the log std is zero', np.all(got[3] < 1e-5), f'{got[3].max()}')
    ## a random fixture against the numpy chain, with the tool's tapers
    o = h.out()
    h1r = base + 0.3 * rng.standard_normal(base.shape)
    h2r = 0.5 * base + 0.7 * rng.standard_normal(base.shape)
    q1 = h.write('h2r1.rsf', h1r, d1=d1)
    q2 = h.write('h2r2.rsf', h2r, d1=d1)
    h.run([zp, f'h1={q1}', f'h2={q2}', f'out={o}', 'taperout=h2tap.rsf',
           'fmin=1', 'fmax=40', 'kob=40', 'sthr=1e9', 'keptout=h2kept.rsf'])
    got = np.array(h.read(o).array, dtype='=f8')
    T = np.array(h.read('h2tap.rsf').array, dtype='=f8')
    ref, kept, ilo, df = chain(base, h1r, h2r, T, d1, 1.0, 40.0, 1.0, 10.0,
                               1e9, 5, 40.0, 'nakamura')
    check('H2 random fixture matches the numpy chain',
          got.shape == ref.shape and np.allclose(got, ref, rtol=1e-5, atol=1e-6),
          f'{got.shape} vs {ref.shape}, max rel {np.abs(got - ref).max() / np.abs(ref).max()}')
    ax = h.read(o).axes[0]
    check('H2 frequency axis',
          ax.n == ref.shape[2] and abs(ax.o - ilo * df) < 1e-9 and abs(ax.d - df) < 1e-12
          and ax.label == 'Frequency' and ax.unit == 'Hz', repr(ax))
    k = np.array(h.read('h2kept.rsf').array)
    check('H2 keptout= counts every window', np.array_equal(k, [n3] * n2), repr(k))


def h2_combine_peaks(h):
    '''two horizontals peaking at different frequencies: the combine
    modes weigh them differently, so the combined peak is not the same
    under all four; nakamura is the vector sum of the two ratios,
    sqrt(2) times rms, and the description says so.'''
    rng = np.random.default_rng(12)
    n3, n2, n1 = 8, 1, 512
    d1 = 0.01
    f  = np.fft.rfftfreq(n1, d1)
    g1 = 1.0 + 6.0 * np.exp(-0.5 * ((f - 10.0) / 1.5) ** 2)    # peak at 10 Hz
    g2 = 0.1 + 2.9 * np.exp(-0.5 * ((f - 25.0) / 1.5) ** 2)    # peak at 25 Hz
    z  = rng.standard_normal((n3, n2, n1))
    Z  = np.fft.rfft(z, axis=-1)
    zp = h.write('hcz.rsf', z, d1=d1)
    p1 = h.write('hc1.rsf', np.fft.irfft(Z * g1, n=n1, axis=-1), d1=d1)
    p2 = h.write('hc2.rsf', np.fft.irfft(Z * g2, n=n1, axis=-1), d1=d1)
    got = {}
    for mode in ('nakamura', 'geomean', 'rms', 'max'):
        o = h.out()
        h.run([zp, f'h1={p1}', f'h2={p2}', f'out={o}', f'combine={mode}',
               'fmin=2', 'fmax=40', 'kob=0', 'sthr=1e9'])
        got[mode] = np.array(h.read(o).array, dtype='=f8')[:, 0]
        ax = h.read(o).axes[0]
    fb   = ax.o + ax.d * np.arange(ax.n)
    peak = {m: fb[np.argmax(g[0])] for m, g in got.items()}
    nk   = got['nakamura']
    check('H2 nakamura is the vector sum of the two ratios',
          np.allclose(nk[0], np.sqrt(nk[1] ** 2 + nk[2] ** 2), rtol=1e-6))
    check('H2 nakamura is sqrt(2) times rms',
          np.allclose(nk[0], np.sqrt(2.0) * got['rms'][0], rtol=1e-6))
    check('H2 horizontals peaking apart: the combined peak moves with '
          'combine=', all(abs(peak[m] - 10.0) < 1.0
                          for m in ('nakamura', 'rms', 'max')) and
          abs(peak['geomean'] - 25.0) < 1.0, repr(peak))
    d = json.loads(subprocess.run([h.bin, '--describe'], capture_output=True,
                                  env=h.env, cwd=h.work).stdout)
    desc = ' '.join(d['description'].split())
    check('H2 the description says nakamura is the vector sum and makes '
          'no claim of one peak', 'vector sum' in desc and
          'same under all four' not in desc, desc[:80])


def h3_rejection(h):
    rng = np.random.default_rng(3)
    n3, n2, n1 = 8, 2, 400
    d1 = 0.01
    z = rng.standard_normal((n3, n2, n1))
    h1 = rng.standard_normal((n3, n2, n1))
    h2 = rng.standard_normal((n3, n2, n1))
    h1[5, 0, 200] += 60.0                       # a spike in one window of receiver 0
    zp, p1, p2 = (h.write(f'h3{c}.rsf', a, d1=d1) for c, a in (('z', z), ('1', h1), ('2', h2)))
    o = h.out()
    h.run([zp, f'h1={p1}', f'h2={p2}', f'out={o}', 'fmin=1', 'fmax=40',
           'sta=0.1', 'lta=1', 'sthr=3', 'kob=0', 'keptout=h3kept.rsf'])
    got = np.array(h.read(o).array, dtype='=f8')
    kept = np.array(h.read('h3kept.rsf').array)
    check('H3 the spiked window is dropped from receiver 0 only',
          np.array_equal(kept, [n3 - 1, n3]), repr(kept))
    keep = np.ones(n3, dtype=bool)
    keep[5] = False
    o2 = h.out()
    zq, q1, q2 = (h.write(f'h3b{c}.rsf', a[keep], d1=d1) for c, a in (('z', z), ('1', h1), ('2', h2)))
    h.run([zq, f'h1={q1}', f'h2={q2}', f'out={o2}', 'fmin=1', 'fmax=40',
           'sta=0.1', 'lta=1', 'sthr=1e9', 'kob=0'])
    got2 = np.array(h.read(o2).array, dtype='=f8')
    check('H3 receiver 0 equals the run without that window',
          np.allclose(got[:, 0], got2[:, 0], rtol=1e-5, atol=1e-7),
          f'max diff {np.abs(got[:, 0] - got2[:, 0]).max()}')
    o3 = h.out()
    h.run([zp, f'h1={p1}', f'h2={p2}', f'out={o3}', 'fmin=1', 'fmax=40',
           'sta=0.1', 'lta=1', 'sthr=3', 'nmin=8', 'kob=0'])
    got3 = np.array(h.read(o3).array, dtype='=f8')
    check('H3 a receiver under nmin= is zero, the other untouched',
          np.all(got3[:, 0] == 0.0) and np.allclose(got3[:, 1], got[:, 1]),
          f'{np.abs(got3[:, 0]).max()}')


def h3_few_windows(h):
    '''a receiver that kept fewer than 20 percent of its windows is
    warned of on stderr, with the least count; 20 percent is not, and a
    run that keeps every window is silent.'''
    rng = np.random.default_rng(17)
    n3, n2, n1 = 10, 3, 400
    d1  = 0.01
    z   = rng.standard_normal((n3, n2, n1))
    h1  = rng.standard_normal((n3, n2, n1))
    bad = h1.copy()
    bad[1:, 0, 200] += 60.0                     # receiver 0 keeps one window
    bad[2:, 1, 200] += 60.0                     # receiver 1 keeps two
    zp, p1, pb = (h.write(f'h3f{c}.rsf', a, d1=d1)
                  for c, a in (('z', z), ('1', h1), ('b', bad)))
    args = ['fmin=1', 'fmax=40', 'sta=0.1', 'lta=1', 'sthr=3', 'nmin=1',
            'kob=0', 'keptout=h3fk.rsf']
    o = h.out()
    r = h.run([zp, f'h1={pb}', f'h2={zp}', f'out={o}'] + args, expect_fail=True)
    check('H3 few windows: exit 0', r.returncode == 0, r.stderr.decode()[-200:])
    if r.returncode != 0:
        return
    kept = np.array(h.read('h3fk.rsf').array)
    check('H3 few windows [control]: the receivers keep 1, 2 and 10',
          np.array_equal(kept, [1, 2, 10]), repr(kept))
    check('H3 few windows: the one under 20 percent is warned of',
          b'warning: 1 of 3 receivers kept fewer than 20 percent of 10 '
          b'windows, the least 1;' in r.stderr, r.stderr.decode())
    check('H3 few windows: its curve is still written',
          np.all(np.array(h.read(o).array)[0, 0] > 0.0))
    r = h.run([zp, f'h1={p1}', f'h2={zp}', f'out={h.out()}'] + args,
              expect_fail=True)
    check('H3 few windows [control]: every window kept, nothing said',
          r.returncode == 0 and np.array_equal(h.read('h3fk.rsf').array, [10] * 3)
          and b'warning' not in r.stderr, r.stderr.decode())


def h3_stalta_early(h):
    '''a spike anywhere in the window trips the gate: the sweep starts
    at the first full STA, not at the first full LTA (the 2026-09-26
    review's n03: sta 10 samples, lta 100, a 60-sigma spike on one
    horizontal of window 3); the kept counts equal the numpy gate's.'''
    rng  = np.random.default_rng(3)
    n3, n2, n1 = 8, 1, 400
    d1   = 0.01
    base = rng.standard_normal((n3, n2, n1))
    zp   = h.write('h3ez.rsf', base, d1=d1)
    kept = {}
    want = {}
    for where in (5, 50, 89, 95, 200, 395):
        h1 = base.copy()
        h1[3, 0, where] += 60.0
        p1 = h.write(f'h3e{where}.rsf', h1, d1=d1)
        h.run([zp, f'h1={p1}', f'h2={zp}', f'out={h.out()}', 'fmin=1',
               'fmax=40', 'sta=0.1', 'lta=1', 'sthr=3', 'kob=0',
               f'keptout=h3ek{where}.rsf'])
        kept[where] = int(np.array(h.read(f'h3ek{where}.rsf').array)[0])
        want[where] = sum(max(stalta_max(c[w, 0], 10, 100)
                              for c in (base, h1)) <= 3.0 for w in range(n3))
    check('H3 a spike anywhere in the window is rejected',
          all(k == n3 - 1 for k in kept.values()), repr(kept))
    check('H3 the kept counts are the numpy gate\'s', kept == want,
          f'{kept} vs {want}')


def h3_nonfinite(h):
    '''a window holding a NaN or an Inf sample is not a quiet window:
    the gate rejects it, keptout= counts it out, stderr says how many,
    and the receiver equals the run without it.'''
    rng = np.random.default_rng(13)
    n3, n2, n1 = 8, 2, 400
    d1  = 0.01
    z   = rng.standard_normal((n3, n2, n1))
    h1  = rng.standard_normal((n3, n2, n1))
    h2  = rng.standard_normal((n3, n2, n1))
    z[2, 0, 17]   = np.nan
    h1[5, 1, 300] = np.inf
    h2[6, 1, 3]   = -np.inf
    zp, p1, p2 = (h.write(f'h3n{c}.rsf', a, d1=d1)
                  for c, a in (('z', z), ('1', h1), ('2', h2)))
    o = h.out()
    args = ['fmin=1', 'fmax=40', 'sta=0.1', 'lta=1', 'sthr=1e9', 'kob=0']
    r = h.run([zp, f'h1={p1}', f'h2={p2}', f'out={o}',
               'keptout=h3nkept.rsf'] + args, expect_fail=True)
    check('H3 non-finite samples: exit 0', r.returncode == 0,
          r.stderr.decode()[-200:])
    if r.returncode != 0:
        return
    got  = np.array(h.read(o).array, dtype='=f8')
    kept = np.array(h.read('h3nkept.rsf').array)
    check('H3 a window holding a NaN or Inf is rejected and counted out',
          np.array_equal(kept, [n3 - 1, n3 - 2]), repr(kept))
    check('H3 and the output is finite', np.all(np.isfinite(got)),
          f'{np.count_nonzero(~np.isfinite(got))} non-finite')
    check('H3 and stderr says how many',
          b'3 windows' in r.stderr and b'NaN or Inf' in r.stderr,
          r.stderr.decode())
    for ir, drop in ((0, [2]), (1, [5, 6])):
        keep = np.setdiff1d(np.arange(n3), drop)
        sub  = [h.write(f'h3n{ir}{c}.rsf', a[keep][:, ir:ir + 1], d1=d1)
                for c, a in (('z', z), ('1', h1), ('2', h2))]
        o2 = h.out()
        h.run([sub[0], f'h1={sub[1]}', f'h2={sub[2]}', f'out={o2}'] + args)
        ref = np.array(h.read(o2).array, dtype='=f8')[:, 0]
        check(f'H3 receiver {ir} equals the run without its bad windows',
              np.allclose(got[:, ir], ref, rtol=1e-6, atol=1e-7),
              f'max diff {np.max(np.abs(got[:, ir] - ref))}')


def h4_lnstd(h):
    '''the log standard deviation is the spread of the kept windows'
    combined ratios about their own log-mean, bin by bin: the review's
    n10, independent noise on all three components, against numpy's
    std of the log of the per-window combined ratio from the tool's
    tapers, at kob=0 and kob=40 alike.'''
    rng   = np.random.default_rng(21)
    n3, n2, n1 = 12, 1, 256
    d1    = 0.01
    comps = [rng.standard_normal((n3, n2, n1)) for _ in range(3)]
    paths = [h.write(f'h4s{c}.rsf', a, d1=d1) for c, a in zip('z12', comps)]
    for kob in (0, 40):
        o = h.out()
        h.run([paths[0], f'h1={paths[1]}', f'h2={paths[2]}', f'out={o}',
               'fmin=2', 'fmax=40', f'kob={kob}', 'sthr=1e9',
               'taperout=h4stap.rsf'])
        got = h.read(o)
        T   = np.array(h.read('h4stap.rsf').array, dtype='=f8')
        ax  = got.axes[0]
        ilo = int(round(ax.o / ax.d))
        sp  = [np.abs(np.fft.rfft(c[:, 0, None, :] * T[None], axis=-1))
               [..., ilo:ilo + ax.n] for c in comps]
        r1  = np.exp(np.mean(np.log(sp[1] / sp[0]), axis=1))
        r2  = np.exp(np.mean(np.log(sp[2] / sp[0]), axis=1))
        want = np.std(np.log(np.sqrt(r1 ** 2 + r2 ** 2)), axis=0)
        lsd  = np.array(got.array, dtype='=f8')[3, 0]
        err  = np.max(np.abs(lsd - want) / want)
        check(f'H4 lnstd is the windows\' spread about their own log-mean, '
              f'kob={kob}', err < 1e-5, f'max rel err {err:.3g}')


def h4_smoothing(h):
    '''Konno-Ohmachi over every bin of the spectrum, then cut to the
    band: kob=40 on 2..40 Hz equals numpy's smoothing of the kob=0
    log-means of the whole spectrum (a run from 0 Hz to Nyquist), cut;
    and the review's n06, H = G(f) V with G linear, gives the same
    values at the bins two bands share, the band edges smoothed as the
    interior is.'''
    rng = np.random.default_rng(4)
    n3, n2, n1 = 6, 1, 256
    d1 = 0.01
    z = rng.standard_normal((n3, n2, n1))
    h1 = rng.standard_normal((n3, n2, n1))
    h2 = rng.standard_normal((n3, n2, n1))
    zp, p1, p2 = (h.write(f'h4{c}.rsf', a, d1=d1) for c, a in (('z', z), ('1', h1), ('2', h2)))
    o0, o1, oa = h.out(), h.out(), h.out()
    h.run([zp, f'h1={p1}', f'h2={p2}', f'out={o0}', 'fmin=2', 'fmax=40', 'kob=0',
           'sthr=1e9', 'taperout=h4tap.rsf'])
    h.run([zp, f'h1={p1}', f'h2={p2}', f'out={o1}', 'fmin=2', 'fmax=40', 'kob=40',
           'sthr=1e9'])
    h.run([zp, f'h1={p1}', f'h2={p2}', f'out={oa}', 'fmin=0', 'fmax=50', 'kob=0',
           'sthr=1e9'])
    g0 = np.array(h.read(o0).array, dtype='=f8')
    g1 = np.array(h.read(o1).array, dtype='=f8')
    ga = np.array(h.read(oa).array, dtype='=f8')
    ax = h.read(o0).axes[0]
    lo = int(round(ax.o / ax.d))
    for comp in (1, 2):
        want = ko_smooth(ga[comp, 0], ax.d, 40.0, lo, lo + ax.n - 1)
        check(f'H4 kob=40 on component {comp} is numpy Konno-Ohmachi over '
              'every bin, cut to the band',
              np.allclose(g1[comp, 0], want, rtol=1e-6, atol=1e-8),
              f'max rel {np.max(np.abs(g1[comp, 0] - want) / want):.3g}')
    check('H4 combined is the combination of the smoothed parts',
          np.allclose(g1[0, 0], np.sqrt(g1[1, 0] ** 2 + g1[2, 0] ** 2), rtol=1e-6))
    T = np.array(h.read('h4tap.rsf').array, dtype='=f8')
    ref, _, _, _ = chain(z, h1, h2, T, d1, 2.0, 40.0, 1.0, 10.0, 1e9, 5, 0.0, 'nakamura')
    check('H4 kob=0 equals the unsmoothed numpy chain',
          np.allclose(g0, ref, rtol=1e-5, atol=1e-7),
          f'max rel {np.abs(g0 - ref).max() / np.abs(ref).max()}')
    ref, _, _, _ = chain(z, h1, h2, T, d1, 2.0, 40.0, 1.0, 10.0, 1e9, 5, 40.0, 'nakamura')
    check('H4 kob=40 equals the numpy chain',
          np.allclose(g1, ref, rtol=1e-5, atol=1e-7),
          f'max rel {np.abs(g1 - ref).max() / np.abs(ref).max()}')

    ## n06: H = G(f) V, G linear in f; the band 5..45 Hz against 1..49 Hz
    f  = np.fft.rfftfreq(n1, d1)
    G  = 1.0 + 3.0 * f / 50.0
    zz = z[:, :, :]
    hh = np.fft.irfft(np.fft.rfft(zz, axis=-1) * G, n=n1, axis=-1)
    zq = h.write('h4gz.rsf', zz, d1=d1)
    hq = h.write('h4gh.rsf', hh, d1=d1)
    on, ow = h.out(), h.out()
    for o, lo_, hi_ in ((on, 5, 45), (ow, 1, 49)):
        h.run([zq, f'h1={hq}', f'h2={hq}', f'out={o}', 'kob=40', 'sthr=1e9',
               f'fmin={lo_}', f'fmax={hi_}'])
    nar, wid = h.read(on), h.read(ow)
    fn = nar.axes[0].o + nar.axes[0].d * np.arange(nar.axes[0].n)
    fw = wid.axes[0].o + wid.axes[0].d * np.arange(wid.axes[0].n)
    sel = np.isin(np.round(fw, 6), np.round(fn, 6))
    a, b = np.array(nar.array)[1, 0], np.array(wid.array)[1, 0][sel]
    rel = np.abs(a - b) / b
    check('H4 the band edges are smoothed as the interior: 5..45 Hz equals '
          '1..49 Hz cut', rel.max() < 1e-6,
          f'ends {rel[0]:.3g} {rel[-1]:.3g}, interior max {rel[1:-1].max():.3g}')


def h4_batch(h):
    '''Konno-Ohmachi's weights depend on the bins alone, so the tool
    forms them once for a batch of receivers, as many as mem= leaves
    room for past the three components and the output, and smooths
    receiver by receiver when fewer than two fit (gabbro-ca/gabbro#179).
    the output is the same to the bit whatever the batch: every
    receiver (the default), none, two, and three at a time, on seven
    receivers of which one loses a window and one is under nmin=;
    verbose=y says which batch ran, and the batch is held under mem=
    to the byte: 16 nf + 1028 bytes a receiver and 24 nf + 65536
    once, nf the bins of the spectrum.'''
    rng = np.random.default_rng(31)
    n3, n2, n1 = 8, 7, 300
    d1  = 0.01
    z, h1, h2 = (rng.standard_normal((n3, n2, n1)) for _ in range(3))
    h1[2, 1, 150]  += 60.0              # one window of receiver 1 rejected
    h2[3:, 4, 100] += 60.0              # receiver 4 keeps three, under nmin=
    zp, p1, p2 = (h.write(f'h4b{c}.rsf', a, d1=d1)
                  for c, a in (('z', z), ('1', h1), ('2', h2)))
    args = [zp, f'h1={p1}', f'h2={p2}', 'fmin=0', 'fmax=40', 'sta=0.1',
            'lta=1', 'sthr=3', 'verbose=y']
    o = h.out()
    r = h.run(args + [f'out={o}', 'keptout=h4bk.rsf', 'taperout=h4btap.rsf'])
    got  = np.array(h.read(o).array)
    kept = np.array(h.read('h4bk.rsf').array)
    check('H4 batch: by default the weights are formed once for every '
          'receiver, and verbose=y says so',
          b'smoothing 7 receivers at a time' in r.stderr, r.stderr.decode())
    check('H4 batch [control]: the fixture rejects a window and zeroes a '
          'receiver', np.array_equal(kept, [8, 7, 8, 8, 3, 8, 8]) and
          not got[:, 4].any() and got[:, [0, 1, 6]].all(), repr(kept))
    T = np.array(h.read('h4btap.rsf').array, dtype='=f8')
    ref, _, _, _ = chain(z, h1, h2, T, d1, 0.0, 40.0, 0.1, 1.0, 3.0, 5, 40.0,
                         'nakamura')
    check('H4 batch: the batched smoothing equals the numpy chain',
          got.shape == ref.shape and
          np.allclose(got, ref, rtol=1e-5, atol=1e-7),
          f'max rel {np.abs(got - ref).max() / np.abs(ref).max()}')
    ## the bytes the tool counts against mem= before the batch, then
    ## the batch's own: once, and for each receiver it holds
    nf   = n1 // 2 + 1
    need = 3 * n3 * n2 * n1 * 4 + 4 * n2 * got.shape[-1] * 4
    once = 24 * nf + 128 * 64 * 8
    each = 16 * nf + 16 * 64 + 4
    for room, said in ((0,                      'receiver by receiver'),
                       (once + 2 * each - 1,    'receiver by receiver'),
                       (once + 2 * each,        '2 receivers at a time'),
                       (once + 3 * each + 100,  '3 receivers at a time')):
        o2 = h.out()
        r  = h.run(args + [f'out={o2}', 'keptout=h4bk2.rsf',
                           f'mem={(need + room) / 2 ** 30!r}'])
        check(f'H4 batch: with {room} bytes past the need, smoothing {said}',
              f'smoothing {said}'.encode() in r.stderr, r.stderr.decode())
        check(f'H4 batch: smoothing {said} ({room} bytes) writes the same '
              'bits', np.array_equal(np.array(h.read(o2).array), got) and
              np.array_equal(np.array(h.read('h4bk2.rsf').array), kept))
    ## one receiver, or no smoothing, has no batch to speak of
    one = [h.write(f'h4b1{c}.rsf', a[:, :1], d1=d1)
           for c, a in (('z', z), ('1', h1), ('2', h2))]
    for tag, run in (('one receiver', [one[0], f'h1={one[1]}', f'h2={one[2]}',
                                       'fmin=0', 'fmax=40', 'verbose=y']),
                     ('kob=0', args + ['kob=0'])):
        r = h.run(run + [f'out={h.out()}'])
        check(f'H4 batch [control]: {tag} says nothing of a batch',
              b'smoothing' not in r.stderr, r.stderr.decode())


def h5_agreement(h):
    if not (h.cuda_built and h.card):
        print(f'H5: skipped, {h.why}', file=sys.stderr)
        skips.append('H5')
        ## the device story's refusals still hold on this machine
        z = np.random.default_rng(9).standard_normal((6, 1, 128))
        zp = h.write('h5z.rsf', z, d1=0.01)
        o = h.out()
        r = h.run([zp, f'h1={zp}', f'h2={zp}', f'out={o}', 'fmin=1', 'fmax=40',
                   'device=cuda'], expect_fail=True)
        ## the probe says "no cuda device found" with no card, the
        ## runtime's own words on a node whose driver is too old for it,
        ## and names the kernel image on a card the build cannot run on
        ## (gabbro-ca/gabbro#177); each is a refusal before any output
        want = ([b'not a cuda build'] if not h.cuda_built
                else [b'no cuda device found', b'driver version',
                      b'kernel image'])
        check('device=cuda refuses before any output and says why',
              r.returncode != 0 and b'device=cuda but' in r.stderr and
              any(w in r.stderr for w in want) and not (h.work / o).exists(),
              r.stderr.decode()[-200:])
        oa, oc = h.out(), h.out()
        r = h.run([zp, f'h1={zp}', f'h2={zp}', f'out={oa}', 'fmin=1', 'fmax=40',
                   'device=auto'], expect_fail=True)
        check('device=auto falls back to the cpu and says so once',
              r.returncode == 0 and r.stderr.decode().count('device=cpu') == 1,
              r.stderr.decode()[-200:])
        if r.returncode == 0:
            h.run([zp, f'h1={zp}', f'h2={zp}', f'out={oc}', 'fmin=1', 'fmax=40',
                   'device=cpu'])
            check('device=auto, fallen back, writes what device=cpu writes',
                  np.array_equal(np.array(h.read(oa).array),
                                 np.array(h.read(oc).array)))
        return
    rng = np.random.default_rng(5)
    ## small0 and wide0 are small and wide unsmoothed: with kob= off the
    ## card's ratios reach the output only at their own bins, so a
    ## disagreement in one but not the other points at the smoothing.
    for tag, (n3, n2, n1), sthr, kob in (('small',  (8, 3, 400), 1e9, 40.0),
                                         ('small0', (8, 3, 400), 1e9, 0.0),
                                         ('odd',    (7, 5, 333), 3.0, 0.0),
                                         ('wide',   (40, 11, 2048), 2.5, 40.0),
                                         ('wide0',  (40, 11, 2048), 2.5, 0.0)):
        base = np.cumsum(rng.standard_normal((n3, n2, n1)), axis=-1)
        base -= base.mean(axis=-1, keepdims=True)
        h1 = base + 0.3 * rng.standard_normal(base.shape)
        h2 = 0.5 * base + 0.7 * rng.standard_normal(base.shape)
        if tag == 'odd':
            h1[2, 1, n1 // 2] += 80.0                    # one window rejected
        zp, p1, p2 = (h.write(f'h5{tag}{c}.rsf', a, d1=0.01)
                      for c, a in (('z', base), ('1', h1), ('2', h2)))
        args = [zp, f'h1={p1}', f'h2={p2}', 'fmin=1', 'fmax=40', f'sthr={sthr}',
                f'kob={kob}', 'sta=0.1', 'lta=1']
        oc, og = h.out(), h.out()
        h.run(args + [f'out={oc}', 'keptout=h5kc.rsf', 'device=cpu'])
        h.run(args + [f'out={og}', 'keptout=h5kg.rsf', 'device=cuda'])
        cpu = np.array(h.read(oc).array, dtype='=f8')
        gpu = np.array(h.read(og).array, dtype='=f8')
        scale = np.abs(cpu).max()
        mask = np.abs(cpu) > 1e-6 * scale
        rel  = np.where(mask, np.abs(gpu - cpu) / np.where(mask, np.abs(cpu), 1.0), 0.0)
        err  = rel.max() if mask.any() else 0.0
        ## where the worst disagreement sits: the row (0 combined, 1 h1/v,
        ## 2 h2/v, 3 log std), the receiver, and the frequency
        at   = np.unravel_index(np.argmax(rel), rel.shape)
        fbin = h.read(oc).axes[0]
        rows = ', '.join(f'row {r} {rel[r].max():.3g}' for r in range(rel.shape[0]))
        check(f'H5 {tag}: cuda agrees with cpu to {AGREE:g}', err <= AGREE,
              f'max relative error {err:.3g} at row {at[0]}, receiver {at[1]}, '
              f'{fbin.o + fbin.d * at[-1]:.4g} Hz (cpu {cpu[at]:.6g}, cuda '
              f'{gpu[at]:.6g}); by row: {rows}')
        check(f'H5 {tag}: the kept counts agree',
              np.array_equal(np.array(h.read('h5kc.rsf').array),
                             np.array(h.read('h5kg.rsf').array)))
    ## the batch of receivers on the card (gabbro-ca/gabbro#179). the
    ## fixtures above hold every receiver in one batch, which the finish
    ## smooths itself when the batch fills. here one receiver of seven
    ## is under nmin=, so the batch never fills and the first three rows
    ## of the other six are written by the flush after the backend
    ## returns; then mem= leaves room for three receivers at a time, so
    ## a batch fills and a last one is flushed. the fixture is h4_batch's
    rng = np.random.default_rng(31)
    n3, n2, n1 = 8, 7, 300
    z, h1, h2 = (rng.standard_normal((n3, n2, n1)) for _ in range(3))
    h1[2, 1, 150]  += 60.0                               # one window of receiver 1 rejected
    h2[3:, 4, 100] += 60.0                               # receiver 4 keeps three, under nmin=
    zp, p1, p2 = (h.write(f'h5b{c}.rsf', a, d1=0.01)
                  for c, a in (('z', z), ('1', h1), ('2', h2)))
    args = [zp, f'h1={p1}', f'h2={p2}', 'fmin=0', 'fmax=40', 'sta=0.1',
            'lta=1', 'sthr=3', 'verbose=y']
    nf   = n1 // 2 + 1
    room = 24 * nf + 128 * 64 * 8 + 3 * (16 * nf + 16 * 64 + 4) + 100
    nout = 0
    for tag, past, said in (('never full', None, b'smoothing 7 receivers at a time'),
                            ('three at a time', room, b'smoothing 3 receivers at a time')):
        extra = []
        if past is not None:
            ## past the tool's own need: the three components and the output
            need  = 3 * n3 * n2 * n1 * 4 + 4 * n2 * nout * 4
            extra = [f'mem={(need + past) / 2 ** 30!r}']
        got = {}
        for dev in ('cpu', 'cuda'):
            o, k = h.out(), f'h5bk{dev}.rsf'
            r = h.run(args + extra + [f'out={o}', f'keptout={k}', f'device={dev}'])
            got[dev] = (np.array(h.read(o).array, dtype='=f8'),
                        np.array(h.read(k).array), r.stderr)
            nout = got[dev][0].shape[-1]
        cpu, gpu = got['cpu'][0], got['cuda'][0]
        mask = np.abs(cpu) > 1e-6 * np.abs(cpu).max()
        same = gpu.shape == cpu.shape
        err  = (float(np.max(np.abs(gpu - cpu)[mask] / np.abs(cpu)[mask]))
                if same and mask.any() else np.inf)
        check(f'H5 batch, {tag}: both backends say "{said.decode()}"',
              said in got['cpu'][2] and said in got['cuda'][2],
              f'cpu: {got["cpu"][2].decode().strip()}; cuda: '
              f'{got["cuda"][2].decode().strip()}')
        check(f'H5 batch, {tag}: cuda agrees with cpu to {AGREE:g}, every '
              'value is finite, and the receiver under nmin= is zero on both',
              same and err <= AGREE and bool(np.isfinite(gpu).all())
              and not gpu[:, 4].any() and not cpu[:, 4].any(),
              f'max relative error {err:.3g}')
        check(f'H5 batch, {tag}: the kept counts agree',
              np.array_equal(got['cpu'][1], got['cuda'][1]),
              f'cpu {got["cpu"][1]}, cuda {got["cuda"][1]}')
    print('H5: ran on the card', file=sys.stderr)


def refusals(h):
    z = np.random.default_rng(5).standard_normal((6, 1, 128))
    zp = h.write('rz.rsf', z, d1=0.01)
    hp = h.write('rh.rsf', z, d1=0.01)
    short = h.write('rs.rsf', z[:, :, :64], d1=0.01)
    o = h.out()
    for args, why in (
        ([zp, f'out={o}'], 'missing h1= and h2='),
        ([zp, f'h1={hp}', f'h2={short}', f'out={o}'], 'a horizontal of another shape'),
        ([zp, f'h1={hp}', f'h2={hp}', f'out={o}', 'combine=mean'], 'an unknown combine='),
        ([zp, f'h1={hp}', f'h2={hp}', f'out={o}', 'fmin=60', 'fmax=70'], 'an empty band above nyquist'),
        ([zp, f'h1={hp}', f'h2={hp}', f'out={o}', 'sta=10', 'lta=1'], 'sta above lta'),
    ):
        p = h.run(args, expect_fail=True)
        check(f'refuses {why}', p.returncode != 0 and not (h.work / o).exists(),
              p.stderr.decode()[-120:])
    ## the horizontals hold the vertical's n2, n3 and d1 too, not only
    ## its size and n1 (spec sect. 2; the 2026-10-15 review, M3): the
    ## receivers and windows swapped, or another sample interval, are
    ## refused by name before any output exists
    swap = h.write('rswap.rsf', z.reshape(1, 6, 128), d1=0.01)
    slow = h.write('rslow.rsf', z, d1=0.02)
    for key, path, said, why in (
        ('h1', swap, b'h1= has n2=6', 'the receivers and windows swapped'),
        ('h2', slow, b'h2= has d1=0.02', 'another d1')):
        o    = h.out()
        args = {'h1': hp, 'h2': hp}
        args[key] = path
        p = h.run([zp, f'h1={args["h1"]}', f'h2={args["h2"]}', f'out={o}'],
                  expect_fail=True)
        check(f'refuses a horizontal with {why}, by name',
              p.returncode != 0 and said in p.stderr and
              not (h.work / o).exists(), p.stderr.decode()[-160:])
    o = h.out()
    r = subprocess.run([h.bin, f'h1={hp}', f'h2={hp}', f'out={o}',
                        'device=cpu'], input=overflowing(zp),
                       capture_output=True, env=h.env, cwd=h.work)
    check('refuses a pipe declaring more samples than int64 counts',
          r.returncode != 0 and b'int64' in r.stderr and
          not (h.work / o).exists(), r.stderr.decode()[-160:])
    ## values past what an int holds saturate explicitly, the same bytes
    ## on every architecture (the 2026-09-25 external review, 4.6):
    ## sta=1e300 lta=inf is the window's own length, sta 1.27 s and lta
    ## 1.28 s of 128 samples at 0.01 s, and sthr=1.01 makes the gate's
    ## lengths matter; fmax=1e300 is Nyquist.
    z3 = np.random.default_rng(6).standard_normal((6, 1, 128))
    zs = h.write('rz3.rsf', z3, d1=0.01)
    for tag, sat, fin in (
        ('sta=1e300 lta=inf', ['sta=1e300', 'lta=inf', 'sthr=1.01'],
         ['sta=1.27', 'lta=1.28', 'sthr=1.01']),
        ('fmax=1e300', ['fmax=1e300'], ['fmax=50']),
        ('fmax=inf', ['fmax=inf'], ['fmax=50'])):
        oa, ob = h.out(), h.out()
        base = [zs, f'h1={zs}', f'h2={zs}', 'fmin=1', 'nmin=1']
        ra = h.run(base + [f'out={oa}', f'keptout=ka{h.n}.rsf'] + sat,
                   expect_fail=True)
        rb = h.run(base + [f'out={ob}', f'keptout=kb{h.n}.rsf'] + fin,
                   expect_fail=True)
        same = (ra.returncode == 0 and rb.returncode == 0 and
                np.array_equal(h.read(oa).array, h.read(ob).array) and
                np.array_equal(h.read(f'ka{h.n}.rsf').array,
                               h.read(f'kb{h.n}.rsf').array))
        check(f'{tag} saturates to the window, bit for bit', same,
              (ra.stderr + rb.stderr).decode()[-200:])
        if tag.startswith('sta='):
            check('sta=1e300 lta=inf: stderr says the sta is held one '
                  'below the lta', b'using sta 127 and lta 128' in ra.stderr
                  and b'sta= and lta=' not in rb.stderr,
                  (ra.stderr + rb.stderr).decode()[-200:])
    ## an ordinary pair that truncates to equal counts is adjusted too,
    ## and says so (the 2026-10-15 review, N11): 1.275 s and 1.279 s
    ## are 127 samples each at 0.01 s, used as 127 and 128
    r = h.run([zs, f'h1={zs}', f'h2={zs}', f'out={h.out()}', 'fmin=1',
               'nmin=1', 'sta=1.275', 'lta=1.279'], expect_fail=True)
    check('an adjusted sta and lta are announced on stderr',
          r.returncode == 0 and b'sta= and lta= come to 127 and 127 '
          b'samples; using sta 127 and lta 128' in r.stderr,
          r.stderr.decode()[-200:])
    r = h.run([zs, f'h1={zs}', f'h2={zs}', f'out={h.out()}', 'fmin=1e300',
               'fmax=inf'], expect_fail=True)
    check('fmin=1e300 finds no bin and is refused', r.returncode != 0 and
          b'no frequency bin' in r.stderr, r.stderr.decode()[-160:])

    ## the taper counts of Thomson (1982) and Percival and Walden (1993)
    ## sect. 7.1: K <= 2 NW - 1 tapers concentrate in the band, and a
    ## half-bandwidth NW/n1 must stay below half the sampling rate. the
    ## review's n05: nw=1 ntaper=5, and nw=200 on 256 samples.
    z2 = np.random.default_rng(4).standard_normal((6, 1, 256))
    zq = h.write('rz2.rsf', z2, d1=0.01)
    hq = h.write('rh2.rsf', 2 * z2, d1=0.01)
    for args, why, said in (
        (['nw=1', 'ntaper=5'], 'ntaper above 2 nw - 1', b'ntaper=5'),
        (['nw=3', 'ntaper=6'], 'ntaper one above 2 nw - 1', b'ntaper=6'),
        (['nw=200', 'ntaper=2'], 'nw at or past half the sampling rate',
         b'nw=200'),
        (['nw=128', 'ntaper=1'], '2 nw equal to n1', b'nw=128'),
    ):
        o = h.out()
        p = h.run([zq, f'h1={hq}', f'h2={hq}', f'out={o}', 'fmin=1',
                   'fmax=45', 'sthr=1e9'] + args, expect_fail=True)
        check(f'refuses {why}, by name',
              p.returncode != 0 and said in p.stderr and
              not (h.work / o).exists(), p.stderr.decode()[-160:])
    for args in (['nw=3', 'ntaper=5'], ['nw=1', 'ntaper=1'],
                 ['nw=127', 'ntaper=1']):
        p = h.run([zq, f'h1={hq}', f'h2={hq}', f'out={h.out()}', 'fmin=1',
                   'fmax=45', 'sthr=1e9'] + args, expect_fail=True)
        check(f'runs {" ".join(args)}, inside the bounds', p.returncode == 0,
              p.stderr.decode()[-160:])


def discards(h):
    '''a run that fails after its output exists leaves none behind
    (gabbro-ca/gabbro#175): keptout= cannot be created once the ratios
    are written, then taperout= once keptout= is written too. neither
    a header nor its binary under GB_DATAPATH is left; a run that
    succeeds still writes all three.'''
    def gone(name):
        return not (h.work / name).exists() and \
               not list((h.work / 'datapath').rglob(name + '@'))

    n3, n2 = 6, 2
    z    = np.random.default_rng(6).standard_normal((n3, n2, 128))
    zp   = h.write('dz.rsf', z, d1=0.01)
    p1   = h.write('dh1.rsf', 2 * z, d1=0.01)
    p2   = h.write('dh2.rsf', 3 * z, d1=0.01)
    bad  = str(h.work / 'absent' / 'side.rsf')
    base = [zp, f'h1={p1}', f'h2={p2}', 'fmin=1', 'fmax=40', 'sthr=1e9']
    o = h.out()
    r = h.run(base + [f'out={o}', f'keptout={bad}'], expect_fail=True)
    check('a failed keptout= leaves no output',
          r.returncode != 0 and b'absent' in r.stderr and gone(o),
          f'rc {r.returncode}: {r.stderr.decode()[-160:]}')
    o = h.out()
    r = h.run(base + [f'out={o}', 'keptout=dkept.rsf', f'taperout={bad}'],
              expect_fail=True)
    check('a failed taperout= leaves no output and no keptout=',
          r.returncode != 0 and b'absent' in r.stderr and gone(o) and
          gone('dkept.rsf'), f'rc {r.returncode}: {r.stderr.decode()[-160:]}')
    o = h.out()
    h.run(base + [f'out={o}', 'keptout=dkept.rsf', 'taperout=dtap.rsf'])
    got = np.array(h.read(o).array, dtype='=f8')
    check('a run that succeeds still writes its three outputs',
          np.allclose(got[1], 2.0, rtol=RTOL) and
          np.allclose(got[2], 3.0, rtol=RTOL) and
          np.array_equal(np.array(h.read('dkept.rsf').array), [n3] * n2) and
          h.read('dtap.rsf').shape == (5, 128),
          f'{got[1].min()} {got[1].max()} {got[2].min()} {got[2].max()}')


def citations():
    '''every source and document of the tool that cites O'Connell and
    Girard (2026) cites it as published, as the core's
    docs/design/authorship-offers.md records it (2026-09-10): Seismica
    5(2), doi:10.26443/seismica.v5i2.3013; none says submitted.'''
    root = Path(__file__).resolve().parents[1]
    for p in sorted(root.glob('tools/hvsr/*')) + \
            [root / 'docs/specs/hvsr-v1.md', root / 'PROVENANCE.md']:
        text = ' '.join(re.sub(r'(?m)^\s*(?:\*|#+)\s?', '',
                               p.read_text()).split())
        at   = [m.end() for m in re.finditer(r'Seismica', text)]
        if not at:
            continue
        check(f'{p.relative_to(root)} cites the companion paper as '
              'published', 'Seismica, submitted' not in text and
              all('5(2)' in text[i:i + 60] and
                  'doi:10.26443/seismica.v5i2.3013' in text[i:i + 60]
                  for i in at),
              ' | '.join(text[i - 8:i + 60] for i in at))


def body(h):
    h1_tapers(h)
    h2_known_ratio(h)
    h2_combine_peaks(h)
    h3_rejection(h)
    h3_few_windows(h)
    h3_stalta_early(h)
    h3_nonfinite(h)
    h4_smoothing(h)
    h4_lnstd(h)
    h4_batch(h)
    h5_agreement(h)
    refusals(h)
    discards(h)
    citations()
    print(f'test_hvsr: {checks} checks, {len(fails)} failed', file=sys.stderr)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', default='build')
    ap.add_argument('--core', default='build-core')
    ap.add_argument('--require-cuda', action='store_true',
                    help='a skipped H5 is a failure (the agreement gate)')
    args = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix='gb-hvsr-'))
    try:
        h  = harness(args.build, args.core, work)
        rc = body(h)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if args.require_cuda and 'H5' in skips:
        print(f'hvsr anchors: --require-cuda but H5 skipped: {h.why}',
              file=sys.stderr)
        return 1
    return rc


if __name__ == '__main__':
    sys.exit(main())
