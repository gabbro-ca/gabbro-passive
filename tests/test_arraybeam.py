#!/usr/bin/env python3
# the arraybeam anchors: docs/specs/array-beams-v1.md sect. 4, B1 to B7.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, October 2026.
# Updated December 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
'''
the arraybeam anchors: docs/specs/array-beams-v1.md sect. 4, B1 to B7.

Every anchor runs the cpu tool on a synthetic of known answer and
holds it to a numpy construction of the spec's sect. 2 (the CSDM with
live counts, the Bartlett and Capon beams, the peaks, the source
map). The plane waves and point sources are delayed in the frequency
domain, so the delays are exact. B1 also runs the core's gbbeamsteer
when one is built beside the tests, and skips out loud otherwise.
B8 is the cpu/gpu agreement gate, run when the build carries the
cuda backend and a card is visible, skipped out loud otherwise with
the tool's own reason, a card the build holds no kernel image for
named as such (gabbro-ca/gabbro#177; --require-cuda makes the skip a
failure, the agreement target's setting). Every anchor but B8 runs
the tool with device=cpu. A run
that fails after its output exists leaves none behind
(gabbro-ca/gabbro#175), the window axis of every output is the
input's (gabbro-ca/gabbro#176), and the mem= check counts what the
backend that runs allocates, to the byte (gabbro-ca/gabbro#180).

    tests/test_arraybeam.py --build build --core <core checkout>
'''
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

fails  = []
skips  = []
checks = 0
TOL    = 1e-6
AGREE  = 1e-4                   # cuda against cpu, spec sect. 4 B8


def check(name, ok, detail=''):
    global checks
    checks += 1
    if not ok:
        fails.append(name)
        print(f'FAIL {name}\n  {detail}', file=sys.stderr)


class harness:
    def __init__(self, build, core, work):
        self.build = Path(build).resolve()
        self.bin   = str(self.build / 'gbarraybeam')
        self.work  = Path(work)
        self.env   = dict(os.environ, GB_DATAPATH=str(self.work / 'datapath'))
        (self.work / 'datapath').mkdir(parents=True, exist_ok=True)
        core       = Path(core).resolve()
        sys.path.insert(0, str(core / 'python'))
        from gabbro.io import rsf
        self.rsf = rsf
        self.n = 0
        ## the core's beamsteer, when built: beside this build (make
        ## core-tools links it there) or in the core's own build. the
        ## core path is resolved above: the tool runs with cwd in the
        ## work directory, where a relative CORE= names nothing (the
        ## 2026-10-15 review, M1)
        self.beamsteer = None
        for c in (self.build / 'gbbeamsteer',
                  core / 'build-make' / 'gbbeamsteer'):
            if c.exists():
                self.beamsteer = str(c)
                break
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
            xy = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])
            rp = self.xy('speck_recs.rsf', xy)
            dp = self.write('speck_in.rsf', np.random.default_rng(0).standard_normal((1, 3, 64)), 0.01)
            r = self.run([dp, f'recs={rp}', 'pmax=1e-3', 'np=3', 'out=speck_out.rsf',
                          'device=cuda'], expect_fail=True)
            self.card = r.returncode == 0
            err       = r.stderr.decode().strip().splitlines()
            if not self.card:
                self.why = err[-1] if err else \
                    f'device=cuda exited {r.returncode}'

    def write(self, name, arr, d1=1.0, ax3=None):
        '''arr in numpy order, the last axis the fast one; ax3 is what
        follows n on axis 3: d, o and, when given, label and unit.'''
        path = self.work / name
        arr  = np.asarray(arr)
        axes = [(arr.shape[-1], d1, 0.0)] + \
               [(n, 1.0, 0.0) for n in arr.shape[-2::-1]]
        if ax3 is not None:
            axes[2] = (axes[2][0],) + tuple(ax3)
        with self.rsf.create(path, axes, dtype='float32', pack=True) as g:
            g[:] = arr.astype('=f4')
        return str(path)

    def xy(self, name, pts):
        '''a coordinate table, n1 = 2 by n2 = points.'''
        return self.write(name, np.asarray(pts, dtype='=f8'))

    def run(self, args, expect_fail=False, prog=None):
        '''runs the tool; device=cpu unless the caller says which (the
        core's beamsteer takes no device=).'''
        if prog is None and not any(a.startswith('device=') for a in args):
            args = args + ['device=cpu']
        p = subprocess.run([prog or self.bin] + args, capture_output=True,
                           env=self.env, cwd=self.work)
        if expect_fail:
            return p
        if p.returncode != 0:
            raise RuntimeError(f'arraybeam {" ".join(args)}: {p.stderr.decode()}')
        return p

    def out(self, tag='out'):
        self.n += 1
        return f'{tag}{self.n}.rsf'

    def read(self, name):
        return np.array(self.rsf.open(self.work / name).array, dtype='=f8')

    def keys(self, name):
        return self.rsf.open(self.work / name)


## ---- synthetics ------------------------------------------------------------

def band(n1, d1, fmin, fmax):
    nf = n1 // 2 + 1
    df = 1.0 / (n1 * d1)
    kmin = max(int(np.ceil(fmin / df - 1e-9)), 0)
    kmax = min(int(np.floor(fmax / df + 1e-9)), nf - 1)
    return kmin, kmax - kmin + 1, df


def delayed(src, tau):
    '''src (n1,) real; tau (n2,) seconds; the traces src(t - tau_j)
    by a circular delay in the frequency domain, exact.'''
    n1 = len(src)
    f  = np.fft.rfftfreq(n1, 1.0)           # cycles per sample, d1 folded into tau
    S  = np.fft.rfft(src)
    return np.fft.irfft(S[None, :] * np.exp(-2j * np.pi * f[None, :] * tau[:, None]),
                        n=n1)


def ricker(n1, d1, f0, t0):
    t = np.arange(n1) * d1 - t0
    a = (np.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def plane(xy, x0, p, src, d1):
    '''a plane wave of slowness p (s/m) reaching receiver j at
    t0 + p . (x_j - x0): the delay in samples.'''
    tau = (xy - x0) @ np.asarray(p) / d1
    return delayed(src, tau)


def point(xy, xs, c, src, d1):
    '''a point source at xs under constant phase velocity c (m/s).'''
    r = np.hypot(*(xy - xs).T)
    return delayed(src, r / c / d1)


def point_cf(xy, xs, src, d1, cf_of):
    '''a point source under a law c(f), applied bin by bin.'''
    n1 = len(src)
    f  = np.fft.rfftfreq(n1, d1)
    r  = np.hypot(*(xy - xs).T)
    c  = cf_of(f)
    S  = np.fft.rfft(src)
    return np.fft.irfft(S[None, :] * np.exp(-2j * np.pi * f[None, :] * r[:, None] / c[None, :]),
                        n=n1)


def irregular(rng, n, aperture):
    return rng.uniform(-aperture / 2, aperture / 2, size=(n, 2))


## ---- the spec's sect. 2 in numpy --------------------------------------------

def spectra(win, kmin, nk, whiten):
    '''win (n2, n1) float32 → S (n2, nk) and the live flags.'''
    w    = win.astype('=f8')
    live = np.isfinite(w).all(axis=1) & (w != 0).any(axis=1)
    S    = np.zeros((win.shape[0], nk), dtype=complex)
    for j in np.flatnonzero(live):
        S[j] = np.fft.rfft(w[j])[kmin:kmin + nk]
    if whiten:
        mag = np.abs(S)
        S   = np.where(mag > 0, S / np.where(mag > 0, mag, 1), 0)
    return S, live


def csdm(data, kmin, nk, whiten):
    '''data (nw, n2, n1): C (nk, n2, n2) averaged over the windows both
    receivers are live in, and the pair counts N.'''
    nw, n2, _ = data.shape
    C = np.zeros((nk, n2, n2), dtype=complex)
    N = np.zeros((n2, n2), dtype=int)
    for w in range(nw):
        S, live = spectra(data[w], kmin, nk, whiten)
        m  = live.astype(float)
        N += np.outer(live, live)
        C += np.einsum('jk,lk->kjl', S, np.conj(S)) * np.outer(m, m)[None]
    C = C.transpose(1, 2, 0)          # (n2, n2, nk) for the division
    C = np.where(N[:, :, None] > 0, C / np.where(N[:, :, None] > 0, N[:, :, None], 1), 0)
    return C.transpose(2, 0, 1), N


def subarray(xy, ref, radius=0.0, knear=0):
    d = np.hypot(*(xy - ref).T)
    if radius > 0:
        return np.flatnonzero(d <= radius)
    if knear > 0:
        return np.argsort(d, kind='stable')[:knear]
    return np.arange(len(xy))


def beams(C, N, xy, sub, E, est, dmax, load):
    '''E (ng, ns, nk) steering phasors over the subarray's live
    receivers (sub already compacted to N_jj > 0); the panel values
    (ng,), the mean over bins.'''
    Cs = C[:, sub][:, :, sub]
    Ns = N[sub][:, sub]
    ns = len(sub)
    if est == 'bartlett':
        d    = np.hypot(*(xy[sub][:, None, :] - xy[sub][None, :, :]).transpose(2, 0, 1))
        mask = (Ns > 0) & ~np.eye(ns, dtype=bool)
        if dmax > 0:
            mask &= d <= dmax
        if not mask.any():
            return np.zeros(E.shape[0]), 0
        Cm  = Cs * mask[None]
        dg  = np.real(np.einsum('kaa->ka', Cs))
        den = np.einsum('ka,kb,ab->k', np.sqrt(dg), np.sqrt(dg), mask.astype(float))
        num = np.real(np.einsum('gak,kab,gbk->gk', np.conj(E), Cm, E))
        val = np.where(den[None] > 0, num / np.where(den[None] > 0, den[None], 1), 0)
        return val.mean(axis=1), int(mask.sum() // 2)
    tr   = np.real(np.einsum('kaa->k', Cs))
    eps  = load * tr / ns
    CL   = Cs + eps[:, None, None] * np.eye(ns)[None]
    inv  = np.linalg.inv(CL)
    q    = np.real(np.einsum('gak,kab,gbk->gk', np.conj(E), inv, E))
    scale = ns / (tr + eps * ns)
    val  = np.where(q > 0, scale[None] / np.where(q > 0, q, 1), 0)
    return val.mean(axis=1), 1


def steer_plane(xy, sub, ref, f, pgrid):
    '''pgrid (ng, 2): E (ng, ns, nk).'''
    tau = (xy[sub] - ref) @ pgrid.T                 # (ns, ng)
    return np.exp(-2j * np.pi * f[None, None, :] * tau.T[:, :, None])


def steer_point(xy, sub, f, cf, sgrid):
    r = np.hypot(*(xy[sub][None, :, :] - sgrid[:, None, :]).transpose(2, 0, 1))   # (ng, ns)
    return np.exp(-2j * np.pi * f[None, None, :] * r[:, :, None] / cf[None, None, :])


def reference(data, xy, d1, pmax, np_, fmin, fmax, whiten=False, stack=False,
              est='bartlett', load=0.01, dmax=0.0, refs=None, radius=0.0,
              knear=0, nmin=3, sgrid=None, cf=None):
    '''the whole chain: panel (nref, ng, np, np), peaks (ng, nref, 6),
    and the source map (ng, sny, snx) when sgrid (sny, snx, 2) and cf
    (nk,) are given.'''
    data = np.asarray(data).astype('=f4').astype('=f8')     # what the tool reads
    nw, n2, n1 = data.shape
    kmin, nk, df = band(n1, d1, fmin, fmax)
    f    = (kmin + np.arange(nk)) * df
    refs = np.asarray(refs if refs is not None else [xy.mean(axis=0)], dtype=float)
    nref = len(refs)
    groups = [(0, nw)] if stack else [(w, w + 1) for w in range(nw)]
    ng   = len(groups)
    ps   = np.linspace(-pmax, pmax, np_)
    PX, PY = np.meshgrid(ps, ps)                   # PX varies along axis 1 (fast)
    pgrid = np.stack([PX.ravel(), PY.ravel()], axis=1)
    panel = np.zeros((nref, ng, np_, np_))
    peaks = np.zeros((ng, nref, 6))
    smap  = None if sgrid is None else np.zeros((ng,) + sgrid.shape[:2])
    for g, (lo, hi) in enumerate(groups):
        C, N = csdm(data[lo:hi], kmin, nk, whiten)
        for r, ref in enumerate(refs):
            sub   = subarray(xy, ref, radius, knear)
            sub   = sub[N[sub, sub] > 0]
            nlive = len(sub)
            peaks[g, r, 5] = nlive
            if nlive < nmin:
                continue
            E = steer_plane(xy, sub, ref, f, pgrid)
            v, npair = beams(C, N, xy, sub, E, est, dmax, load)
            if npair < 1:
                continue
            pan = v.reshape(np_, np_)
            panel[r, g] = pan
            bi  = int(np.argmax(pan))
            px, py = pgrid[bi]
            ap  = np.hypot(px, py)
            baz = (np.degrees(np.arctan2(-px, -py)) + 360) % 360 if ap > 0 else 0
            peaks[g, r, :5] = [px, py, 1 / ap if ap > 0 else 0, baz, pan.ravel()[bi]]
        if sgrid is not None:
            sub = np.arange(n2)
            sub = sub[N[sub, sub] > 0]
            if len(sub) >= nmin:
                E = steer_point(xy, sub, f, cf, sgrid.reshape(-1, 2))
                v, npair = beams(C, N, xy, sub, E, est, dmax, load)
                if npair >= 1:
                    smap[g] = v.reshape(sgrid.shape[:2])
    return panel, peaks, smap


def semblance_ref(data, xy, d1, pmax, np_, fmin, fmax):
    '''beamsteer's semblance, one window, the centroid as reference:
    the beam energy over the bins, over n times the trace energy over
    the bins (the core's tools/beamsteer/main.c).'''
    data = np.asarray(data).astype('=f4').astype('=f8')
    n2, n1 = data.shape
    kmin, nk, df = band(n1, d1, fmin, fmax)
    f   = (kmin + np.arange(nk)) * df
    S   = np.fft.rfft(data, axis=1)[:, kmin:kmin + nk]
    ps  = np.linspace(-pmax, pmax, np_)
    PX, PY = np.meshgrid(ps, ps)
    pgrid = np.stack([PX.ravel(), PY.ravel()], axis=1)
    tau = (xy - xy.mean(axis=0)) @ pgrid.T                       # (n2, ng)
    E   = np.exp(2j * np.pi * f[None, None, :] * tau.T[:, :, None])
    beam = np.einsum('gjk,jk->gk', E, S)
    sem  = np.sum(np.abs(beam) ** 2, axis=1) / (n2 * np.sum(np.abs(S) ** 2))
    return sem.reshape(np_, np_)


## ---- the anchors ------------------------------------------------------------

def b1_beamsteer_identity(h):
    '''B1: on a delayed delta (all |S_j(f)| = 1), beamsteer's
    semblance is 1/n + (n-1) B/n.'''
    rng  = np.random.default_rng(1)
    n1, d1, n2 = 256, 0.01, 12
    xy   = irregular(rng, n2, 2000.0)
    src  = np.zeros(n1); src[0] = 1.0
    p    = (6e-4, -8e-4)
    data = plane(xy, xy.mean(axis=0), p, src, d1)[None]
    din  = h.write('b1_in.rsf', data, d1)
    rec  = h.xy('b1_recs.rsf', xy)
    o    = h.out()
    h.run([din, f'recs={rec}', 'pmax=2e-3', 'np=21', 'fmin=2', 'fmax=10', f'out={o}'])
    B    = h.read(o)[0, 0]
    ref, _, _ = reference(data, xy, d1, 2e-3, 21, 2.0, 10.0)
    check('B1 panel vs numpy', np.allclose(B, ref[0, 0], atol=TOL),
          f'max diff {np.abs(B - ref[0, 0]).max()}')
    sem  = semblance_ref(data[0], xy, d1, 2e-3, 21, 2.0, 10.0)
    want = 1.0 / n2 + (n2 - 1) / n2 * B
    check('B1 numpy semblance identity', np.allclose(sem, want, atol=1e-5),
          f'max diff {np.abs(sem - want).max()}')
    if h.beamsteer is None:
        skips.append('B1')
        print('B1: no gbbeamsteer built beside the tests; the identity is '
              'held against numpy only (make core-tools links it)', file=sys.stderr)
        return
    o2 = h.out('bs')
    h.run([din, f'recs={rec}', 'pmax=2e-3', 'np=21', 'fmin=2', 'fmax=10', f'out={o2}'],
          prog=h.beamsteer)
    bs = h.read(o2)
    bs = bs[0] if bs.ndim == 3 else bs
    check('B1 gbbeamsteer identity', np.allclose(bs, want, atol=1e-5),
          f'max diff {np.abs(bs - want).max()}')


def b2_missing_traces(h):
    '''B2: a plane wave over six windows, a fifth of the station-windows
    dead (NaN, Inf, zeros): B = 1 at its slowness, the peak row right,
    whole panels to numpy, stacked and per window.'''
    rng  = np.random.default_rng(2)
    n1, d1, n2, nw = 256, 0.01, 12, 6
    xy   = irregular(rng, n2, 2000.0)
    p    = (6e-4, -8e-4)
    data = np.zeros((nw, n2, n1))
    for w in range(nw):
        data[w] = plane(xy, xy.mean(axis=0), p, ricker(n1, d1, 5.0, 0.6 + 0.1 * w), d1)
    dead = rng.choice(nw * n2, size=int(0.2 * nw * n2), replace=False)
    for i, k in enumerate(dead):
        w, j = divmod(k, n2)
        data[w, j] = [np.nan, np.inf, 0.0][i % 3]
    din = h.write('b2_in.rsf', data, d1)
    rec = h.xy('b2_recs.rsf', xy)
    for whiten in ('y', 'n'):
        for stack in ('y', 'n'):
            o, pk = h.out(), h.out('pk')
            h.run([din, f'recs={rec}', 'pmax=2e-3', 'np=41', 'fmin=2', 'fmax=10',
                   f'whiten={whiten}', f'stack={stack}', f'peakout={pk}', f'out={o}'])
            got = h.read(o)
            pks = h.read(pk)
            ref, rpk, _ = reference(data, xy, d1, 2e-3, 41, 2.0, 10.0,
                                    whiten=whiten == 'y', stack=stack == 'y')
            tag = f'whiten={whiten} stack={stack}'
            check(f'B2 panel {tag}', np.allclose(got, ref, atol=TOL),
                  f'max diff {np.abs(got - ref).max()}')
            check(f'B2 peaks {tag}', np.allclose(pks, rpk, atol=1e-4),
                  f'{pks[0, 0]} vs {rpk[0, 0]}')
            for g in range(pks.shape[0]):
                px, py, vapp, baz, pw, nlive = pks[g, 0]
                check(f'B2 peak at p {tag} g{g}', abs(px - p[0]) < 1e-9 and abs(py - p[1]) < 1e-9,
                      f'{px} {py}')
                check(f'B2 B = 1 {tag} g{g}', abs(pw - 1.0) < TOL, f'{pw}')
                check(f'B2 baz {tag} g{g}', abs(baz - 323.1301) < 1e-3, f'{baz}')
                check(f'B2 vapp {tag} g{g}', abs(vapp - 1000.0) < 1e-2, f'{vapp}')
            if stack == 'y':
                check(f'B2 nlive {tag}', pks[0, 0, 5] == n2, f'{pks[0, 0, 5]}')
            else:
                live = np.isfinite(data).all(axis=2) & (data != 0).any(axis=2)
                check(f'B2 nlive {tag}', np.array_equal(pks[:, 0, 5], live.sum(axis=1)),
                      f'{pks[:, 0, 5]} vs {live.sum(axis=1)}')


def b3_two_waves(h):
    '''B3: two equal plane waves 20 degrees apart on a 1 km array at
    2 to 6 Hz, with noise: Capon resolves both within a grid step,
    Bartlett matches numpy, and the dip between the two, relative to
    the panel's range, is deeper under Capon.'''
    rng  = np.random.default_rng(3)
    n1, d1, n2, nw = 256, 0.01, 16, 24
    xy   = irregular(rng, n2, 1000.0)
    s    = 1e-3
    p1   = np.array([0.0, -s])
    p2   = -s * np.array([np.sin(np.radians(20)), np.cos(np.radians(20))])
    data = np.zeros((nw, n2, n1))
    x0   = xy.mean(axis=0)
    for w in range(nw):
        src1 = np.fft.irfft(np.fft.rfft(rng.standard_normal(n1)), n=n1)
        src2 = np.fft.irfft(np.fft.rfft(rng.standard_normal(n1)), n=n1)
        data[w] = plane(xy, x0, p1, src1, d1) + plane(xy, x0, p2, src2, d1) \
                  + 0.05 * rng.standard_normal((n2, n1))
    din = h.write('b3_in.rsf', data, d1)
    rec = h.xy('b3_recs.rsf', xy)
    pm, npts = 2e-3, 81
    dp  = 2 * pm / (npts - 1)
    got = {}
    for est in ('bartlett', 'capon'):
        o = h.out()
        h.run([din, f'recs={rec}', f'pmax={pm}', f'np={npts}', 'fmin=2', 'fmax=6',
               'whiten=y', 'stack=y', f'est={est}', 'load=0.01', f'out={o}'])
        got[est] = h.read(o)[0, 0]
        ref, _, _ = reference(data, xy, d1, pm, npts, 2.0, 6.0, whiten=True,
                              stack=True, est=est, load=0.01)
        check(f'B3 {est} panel vs numpy', np.allclose(got[est], ref[0, 0], rtol=1e-5, atol=1e-6),
              f'max diff {np.abs(got[est] - ref[0, 0]).max()}')

    def two_peaks(pan):
        ps = np.linspace(-pm, pm, npts)
        i1 = np.unravel_index(np.argmax(pan), pan.shape)
        m  = pan.copy()
        iy, ix = np.ogrid[:npts, :npts]
        m[(abs(iy - i1[0]) <= 2) & (abs(ix - i1[1]) <= 2)] = -np.inf
        i2 = np.unravel_index(np.argmax(m), pan.shape)
        return [np.array([ps[i[1]], ps[i[0]]]) for i in (i1, i2)]

    def near(q, targets):
        return all(min(np.abs(q - t).max() for q in targets) <= 1.5 * dp for t in targets)

    pk = two_peaks(got['capon'])
    check('B3 capon resolves both', near(pk, [p1, p2]), f'{pk} vs {p1} {p2}')

    def dip(pan):
        ps  = np.linspace(-pm, pm, npts)
        mid = 0.5 * (p1 + p2)
        ix  = int(np.argmin(np.abs(ps - mid[0]))); iy = int(np.argmin(np.abs(ps - mid[1])))
        return (pan[iy, ix] - pan.min()) / (pan.max() - pan.min())

    check('B3 capon dips deeper than bartlett', dip(got['capon']) < dip(got['bartlett']),
          f'{dip(got["capon"])} vs {dip(got["bartlett"])}')


def b4_point_source(h):
    '''B4: a source inside and one outside a 20-receiver array, at a
    constant c and at a c(f) table: the map peaks within one grid
    step of the source, Bartlett and Capon, and matches numpy.'''
    rng  = np.random.default_rng(4)
    n1, d1, n2 = 256, 0.01, 20
    xy   = irregular(rng, n2, 2000.0)
    snx = sny = 21
    sox = soy = -1000.0
    sd   = 100.0
    gx, gy = np.meshgrid(sox + sd * np.arange(snx), soy + sd * np.arange(sny))
    sgrid = np.stack([gx, gy], axis=-1)                 # (sny, snx, 2)
    rec  = h.xy('b4_recs.rsf', xy)
    kmin, nk, df = band(n1, d1, 2.0, 10.0)
    f    = (kmin + np.arange(nk)) * df
    vtab = np.array([[2.0, 1000.0], [6.0, 800.0], [10.0, 600.0]])
    cf_of = lambda ff: np.interp(ff, vtab[:, 0], vtab[:, 1])
    vels = h.xy('b4_vels.rsf', vtab)
    for xs in (np.array([200.0, -300.0]), np.array([900.0, 800.0])):
        for law in ('const', 'table'):
            src  = ricker(n1, d1, 5.0, 0.3)
            data = (point(xy, xs, 800.0, src, d1) if law == 'const'
                    else point_cf(xy, xs, src, d1, cf_of))[None]
            din  = h.write(f'b4_{law}_{int(xs[0])}.rsf', data, d1)
            cf   = np.full(nk, 800.0) if law == 'const' else cf_of(f)
            for est in ('bartlett', 'capon'):
                o, so = h.out(), h.out('src')
                args = [din, f'recs={rec}', 'pmax=2e-3', 'np=5', 'fmin=2', 'fmax=10',
                        f'est={est}', f'snx={snx}', f'sny={sny}', f'sox={sox}', f'soy={soy}',
                        f'sdx={sd}', f'sdy={sd}', f'srcout={so}', f'out={o}']
                args += ['vel=800'] if law == 'const' else [f'vels={vels}']
                h.run(args)
                got = h.read(so)[0]
                _, _, ref = reference(data, xy, d1, 2e-3, 5, 2.0, 10.0, est=est,
                                      sgrid=sgrid, cf=cf)
                tag = f'{law} {est} at {xs}'
                check(f'B4 map vs numpy {tag}', np.allclose(got, ref[0], rtol=1e-5, atol=1e-6),
                      f'max diff {np.abs(got - ref[0]).max()}')
                iy, ix = np.unravel_index(np.argmax(got), got.shape)
                at = np.array([sox + sd * ix, soy + sd * iy])
                check(f'B4 peak within a step {tag}', np.abs(at - xs).max() <= sd + 1e-9,
                      f'{at} vs {xs}')
                if est == 'bartlett':
                    check(f'B4 B = 1 {tag}', abs(got.max() - 1.0) < 1e-5, f'{got.max()}')


def b5_local_beams(h):
    '''B5: a point source inside the array with refs= on a grid and
    radius=: every local peak vector points away from the source; a
    distant plane wave gives every local peak at one grid point.'''
    rng  = np.random.default_rng(5)
    n1, d1, n2 = 256, 0.01, 150
    xy   = irregular(rng, n2, 4000.0)
    rec  = h.xy('b5_recs.rsf', xy)
    rg   = np.linspace(-1500, 1500, 5)
    RX, RY = np.meshgrid(rg, rg)
    refs = np.stack([RX.ravel(), RY.ravel()], axis=1)
    rf   = h.xy('b5_refs.rsf', refs)
    xs   = np.array([0.0, 0.0])
    src  = ricker(n1, d1, 5.0, 0.3)
    data = point(xy, xs, 800.0, src, d1)[None]
    din  = h.write('b5_point.rsf', data, d1)
    o, pk = h.out(), h.out('pk')
    h.run([din, f'recs={rec}', 'pmax=2.5e-3', 'np=51', 'fmin=2', 'fmax=10',
           f'refs={rf}', 'radius=500', 'nmin=4', f'peakout={pk}', f'out={o}'])
    got = h.read(o)
    pks = h.read(pk)
    ref, rpk, _ = reference(data, xy, d1, 2.5e-3, 51, 2.0, 10.0, refs=refs,
                            radius=500.0, nmin=4)
    check('B5 local panels vs numpy', np.allclose(got, ref, atol=TOL),
          f'max diff {np.abs(got - ref).max()}')
    check('B5 local peaks vs numpy', np.allclose(pks, rpk, atol=1e-4))
    nonzero = 0
    for r, (rx, ry) in enumerate(refs):
        px, py, vapp, baz, pw, nlive = pks[0, r]
        if pw == 0 or np.hypot(rx, ry) < 800:
            continue
        nonzero += 1
        away = np.array([rx, ry]) - xs
        ang  = np.degrees(np.arccos(np.clip(np.dot([px, py], away) /
                                            (np.hypot(px, py) * np.hypot(*away)), -1, 1)))
        check(f'B5 local vector points away at ref {r}', ang < 15.0, f'{ang} deg')
    check('B5 enough local beams formed', nonzero >= 12, f'{nonzero}')
    p    = (6e-4, -8e-4)
    data = plane(xy, xy.mean(axis=0), p, src, d1)[None]
    din  = h.write('b5_plane.rsf', data, d1)
    o, pk = h.out(), h.out('pk')
    h.run([din, f'recs={rec}', 'pmax=2e-3', 'np=41', 'fmin=2', 'fmax=10',
           f'refs={rf}', 'radius=500', 'nmin=4', f'peakout={pk}', f'out={o}'])
    pks = h.read(pk)
    formed = pks[0, :, 4] > 0
    check('B5 plane wave: every local peak at p',
          np.allclose(pks[0, formed, :2], p, atol=1e-9), f'{pks[0, formed, :2]}')


def b6_hazard(h):
    '''B6: a wave travelling south peaks at (0, -|p|) with baz 0; one
    travelling east, baz 270.'''
    rng  = np.random.default_rng(6)
    n1, d1, n2 = 256, 0.01, 12
    xy   = irregular(rng, n2, 2000.0)
    rec  = h.xy('b6_recs.rsf', xy)
    src  = ricker(n1, d1, 5.0, 0.6)
    for p, baz in (((0.0, -1e-3), 0.0), ((1e-3, 0.0), 270.0)):
        data = plane(xy, xy.mean(axis=0), p, src, d1)[None]
        din  = h.write(f'b6_{int(baz)}.rsf', data, d1)
        o, pk = h.out(), h.out('pk')
        h.run([din, f'recs={rec}', 'pmax=2e-3', 'np=41', 'fmin=2', 'fmax=10',
               f'peakout={pk}', f'out={o}'])
        px, py, vapp, got, pw, nlive = h.read(pk)[0, 0]
        check(f'B6 peak at p for baz {baz}', abs(px - p[0]) < 1e-9 and abs(py - p[1]) < 1e-9,
              f'{px} {py}')
        check(f'B6 baz {baz}', abs(got - baz) < 1e-3, f'{got}')


def b7_pair_limit(h):
    '''B7: dmax= at half the aperture keeps B = 1 at the peak and
    matches numpy with the same pair set; below the smallest
    separation no pair enters, so the panel is zeros and stderr
    says so.'''
    rng  = np.random.default_rng(7)
    n1, d1, n2 = 256, 0.01, 12
    xy   = irregular(rng, n2, 2000.0)
    rec  = h.xy('b7_recs.rsf', xy)
    p    = (6e-4, -8e-4)
    data = plane(xy, xy.mean(axis=0), p, ricker(n1, d1, 5.0, 0.6), d1)[None]
    din  = h.write('b7_in.rsf', data, d1)
    o, pk = h.out(), h.out('pk')
    h.run([din, f'recs={rec}', 'pmax=2e-3', 'np=41', 'fmin=2', 'fmax=10',
           'dmax=1000', f'peakout={pk}', f'out={o}'])
    got = h.read(o)
    ref, _, _ = reference(data, xy, d1, 2e-3, 41, 2.0, 10.0, dmax=1000.0)
    check('B7 panel vs numpy under dmax', np.allclose(got, ref, atol=TOL),
          f'max diff {np.abs(got - ref).max()}')
    full = reference(data, xy, d1, 2e-3, 41, 2.0, 10.0)[0]
    check('B7 dmax changes the panel', not np.allclose(got, full, atol=1e-3))
    check('B7 B = 1 at the peak under dmax', abs(h.read(pk)[0, 0, 4] - 1.0) < TOL)
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    dmin = d[~np.eye(n2, dtype=bool)].min()
    o = h.out()
    r = h.run([din, f'recs={rec}', 'pmax=2e-3', 'np=11', 'fmin=2', 'fmax=10',
               f'dmax={0.5 * dmin}', f'out={o}'])
    check('B7 no pair: zeros', not h.read(o).any())
    check('B7 no pair: stderr', b'written as zeros' in r.stderr, r.stderr.decode())


def capon_factor(h):
    '''a capon factor failure is its own cause, never the nmin one (the
    2026-10-15 review, M4): constant traces are live but have no energy
    in a band above zero frequency, so the loaded matrix is zero there
    and its factor fails, on the panel and on the source map alike.
    both are written as zeros, the peak row keeps the live count, and
    stderr names the factor; on each device the build can run.'''
    rng  = np.random.default_rng(12)
    xy   = irregular(rng, 6, 1000.0)
    rec  = h.xy('cf_recs.rsf', xy)
    din  = h.write('cf_flat.rsf', np.ones((1, 6, 64)), 0.01)
    devs = ['cpu'] + (['cuda'] if h.cuda_built and h.card else [])
    for dev in devs:
        o, pk, so = h.out(), h.out('pk'), h.out('src')
        r = h.run([din, f'recs={rec}', 'pmax=2e-3', 'np=11', 'fmin=2',
                   'fmax=10', 'est=capon', f'peakout={pk}', f'out={o}',
                   'snx=3', 'sny=3', 'sox=-100', 'soy=-100', 'sdx=100',
                   'sdy=100', 'vel=800', f'srcout={so}', f'device={dev}'])
        err = r.stderr.decode()
        check(f'capon factor failure: zeros, live count kept ({dev})',
              not h.read(o).any() and not h.read(so).any() and
              np.array_equal(h.read(pk)[0, 0], [0, 0, 0, 0, 0, 6]),
              f'{h.read(pk)[0, 0]}')
        check(f'capon factor failure: stderr names the factor ({dev})',
              "2 beams written as zeros, capon's factor failed" in err and
              'fewer than nmin' not in err, err)


def zero_map(h):
    '''a group's source map with fewer than nmin= live receivers is
    written as zeros and counted on stderr on a line of its own, apart
    from the reference points (the 2026-10-15 review's response, sect.
    6), and a zeroed beam counts toward the progress total; on each
    device the build can run.'''
    rng  = np.random.default_rng(13)
    xy   = irregular(rng, 6, 1000.0)
    rec  = h.xy('zm_recs.rsf', xy)
    din  = h.write('zm_in.rsf', rng.standard_normal((1, 6, 64)), 0.01)
    devs = ['cpu'] + (['cuda'] if h.cuda_built and h.card else [])
    for dev in devs:
        o, so = h.out(), h.out('src')
        r = h.run([din, f'recs={rec}', 'pmax=2e-3', 'np=11', 'fmin=2',
                   'fmax=10', 'nmin=7', f'out={o}', 'snx=3', 'sny=3',
                   'sox=-100', 'soy=-100', 'sdx=100', 'sdy=100',
                   'vel=800', f'srcout={so}', f'device={dev}', 'verbose=y'])
        err = r.stderr.decode()
        check(f'source map below nmin: zeros ({dev})',
              not h.read(o).any() and not h.read(so).any())
        check(f'source map below nmin: its own stderr line ({dev})',
              '1 source map written as zeros, fewer than nmin=7' in err and
              '1 reference point written as zeros' in err, err)
        check(f'zeroed beams reach the progress total ({dev})',
              'arraybeam: 2 of 2 beams' in err, err)


def host_need(n1, n2, nw, nk, np_, ng, nref=1, est='bartlett', knear=0,
              src=None, nv=0, cuda=False):
    '''the host bytes the tool counts against mem= (spec sect. 3), each
    array as the tool and the backend that runs allocate it; src is
    the source grid's (snx, sny), nv the points of a vels= table.'''
    nn   = n2 * n2
    npts = np_ * np_
    nsrc = src[0] * src[1] if src else 0
    nmax = max(npts, nsrc)
    need  = 4 * n1 * n2 * nw                    # the input, float
    need += 4 * npts * ng * nref                # the panels
    need += 4 * 6 * ng * nref                   # the peaks
    need += 4 * nsrc * ng + 8 * nk if src else 0    # the source maps, c(f)
    need += 16 * (n2 + nref + nv)               # recs=, refs=, vels= in double
    need += 2 * 16 * nk * nn                    # the CSDM and the beam's matrix
    need += 5 * nn                              # pair counts and pair mask
    need += 8 * nk + 5 * n2                     # bin weights, live flags, subarray
    need += 2 * 16 * nn if est == 'capon' else 0    # the factor and its inverse
    need += n2 if knear else 0                  # the nearest-k flags
    if cuda:
        ## a window in double, the source distances, the values, the offsets
        need += 8 * n1 * n2 + 8 * nmax * n2 + 8 * nmax + 16 * n2
    else:
        ## a transform, a window's band spectra, the steering phasors
        need += 8 * n1 + 2 * 16 * nk * n2
    return need


def mem_count(h):
    '''the mem= check counts what the backend that runs allocates
    (gabbro-ca/gabbro#180): the CSDM of a group and the matrix the beam
    is a form of, nk by n2 by n2 complex doubles each under either
    estimator, with the backend's smaller arrays, the input and the
    outputs. a run is refused one byte under the count, naming mem=
    before any output, and runs at the count, on each device the build
    can run. [control] the count the check made before this, the CSDM
    once under bartlett with the input, the pair arrays and the panels,
    is refused.'''
    rng  = np.random.default_rng(16)
    n1, d1, n2, nw, np_ = 64, 0.01, 6, 2, 5
    xy   = irregular(rng, n2, 1000.0)
    rec  = h.xy('mc_recs.rsf', xy)
    rf   = h.xy('mc_refs.rsf', xy[:3] + 10.0)
    vels = h.xy('mc_vels.rsf', [[2.0, 1000.0], [6.0, 800.0], [10.0, 600.0]])
    din  = h.write('mc_in.rsf', rng.standard_normal((nw, n2, n1)), d1)
    _, nk, _ = band(n1, d1, 2.0, 10.0)
    base = [din, f'recs={rec}', 'pmax=2e-3', f'np={np_}', 'fmin=2', 'fmax=10']
    grid = ['snx=3', 'sny=4', 'sox=-100', 'soy=-100', 'sdx=100', 'sdy=100']
    cases = [
        ('bartlett, a beam per window', [], dict(ng=nw)),
        ('capon, stacked', ['est=capon', 'stack=y'], dict(ng=1, est='capon')),
        ('three reference points, the four nearest receivers of each',
         [f'refs={rf}', 'knear=4'], dict(ng=nw, nref=3, knear=4)),
        ('a source map under one velocity', grid + ['vel=800', 'srcout=SRC'],
         dict(ng=nw, src=(3, 4))),
        ('a source map under a velocity table',
         grid + [f'vels={vels}', 'srcout=SRC', 'stack=y'],
         dict(ng=1, src=(3, 4), nv=3)),
    ]
    devs = ['cpu'] + (['cuda'] if h.cuda_built and h.card else [])
    for dev in devs:
        for tag, extra, kw in cases:
            need = host_need(n1, n2, nw, nk, np_, cuda=dev == 'cuda', **kw)
            for nbytes, runs in ((need - 1, False), (need, True)):
                o, so = h.out(), h.out('src')
                r = h.run(base + [a.replace('SRC', so) for a in extra] +
                          [f'out={o}', f'device={dev}',
                           f'mem={nbytes / 2 ** 30!r}'], expect_fail=True)
                if runs:
                    check(f'mem= at the count runs: {tag} ({dev}, {need} bytes)',
                          r.returncode == 0 and (h.work / o).exists(),
                          r.stderr.decode()[-300:])
                else:
                    check(f'mem= one byte under the count is refused before '
                          f'any output: {tag} ({dev})',
                          r.returncode != 0 and b'host memory' in r.stderr and
                          b'mem=' in r.stderr and not (h.work / o).exists() and
                          not (h.work / so).exists(), r.stderr.decode()[-300:])
    ## what the check counted before: the input, the CSDM once, the pair
    ## counts and mask, and the panels
    old = 4 * n1 * n2 * nw + 16 * nk * n2 * n2 + 5 * n2 * n2 + 4 * np_ * np_ * nw
    o   = h.out()
    r   = h.run(base + [f'out={o}', f'mem={old / 2 ** 30!r}'], expect_fail=True)
    check('mem= [control]: the count with the CSDM once, short of the '
          "beam's matrix, is refused", r.returncode != 0 and
          b'the matrix the beam is formed from' in r.stderr and
          not (h.work / o).exists(), r.stderr.decode()[-300:])


def b8_agreement(h):
    '''B8: the cuda backend against the cpu on the B2, B3 and B4
    shapes (whitened and not, stacked and per window, bartlett and
    capon, local beams, a source map): every output to 1e-4.'''
    if not (h.cuda_built and h.card):
        print(f'B8: skipped, {h.why}', file=sys.stderr)
        skips.append('B8')
        ## the device story's refusals still hold on this machine
        rng = np.random.default_rng(10)
        xy  = irregular(rng, 6, 1000.0)
        rec = h.xy('b8_recs.rsf', xy)
        din = h.write('b8_in.rsf', rng.standard_normal((2, 6, 64)), 0.01)
        o   = h.out()
        r = h.run([din, f'recs={rec}', 'pmax=1e-3', 'np=5', f'out={o}', 'device=cuda'],
                  expect_fail=True)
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
        r = h.run([din, f'recs={rec}', 'pmax=1e-3', 'np=5', f'out={oa}', 'device=auto'],
                  expect_fail=True)
        check('device=auto falls back to the cpu and says so once',
              r.returncode == 0 and r.stderr.decode().count('device=cpu') == 1,
              r.stderr.decode()[-200:])
        if r.returncode == 0:
            h.run([din, f'recs={rec}', 'pmax=1e-3', 'np=5', f'out={oc}', 'device=cpu'])
            check('device=auto, fallen back, writes what device=cpu writes',
                  np.array_equal(h.read(oa), h.read(oc)))
        return
    rng  = np.random.default_rng(11)
    n1, d1, n2, nw = 256, 0.01, 24, 8
    xy   = irregular(rng, n2, 2000.0)
    rec  = h.xy('b8_recs.rsf', xy)
    rg   = np.linspace(-600, 600, 3)
    RX, RY = np.meshgrid(rg, rg)
    rf   = h.xy('b8_refs.rsf', np.stack([RX.ravel(), RY.ravel()], axis=1))
    x0   = xy.mean(axis=0)
    data = np.zeros((nw, n2, n1))
    for w in range(nw):
        data[w] = plane(xy, x0, (6e-4, -8e-4), ricker(n1, d1, 5.0, 0.6), d1) \
                + 0.5 * point(xy, np.array([150.0, -200.0]), 800.0, ricker(n1, d1, 4.0, 0.4 + 0.05 * w), d1) \
                + 0.05 * rng.standard_normal((n2, n1))
    data[2, 3] = np.nan
    data[5, 7] = 0.0
    din = h.write('b8_in.rsf', data, d1)
    cases = [
        ['whiten=y', 'stack=y'],
        ['whiten=n', 'stack=n'],
        ['whiten=y', 'stack=y', 'est=capon', 'load=0.05'],
        ['whiten=n', 'stack=y', 'dmax=900'],
        ['whiten=y', 'stack=y', f'refs={rf}', 'radius=700', 'nmin=4'],
        ['whiten=y', 'stack=n', 'snx=9', 'sny=9', 'sox=-800', 'soy=-800', 'sdx=200', 'sdy=200',
         'vel=800', 'srcout=SRC'],
    ]
    for extra in cases:
        got = {}
        for dev in ('cpu', 'cuda'):
            o, pk, so = h.out(), h.out('pk'), h.out('src')
            args = [din, f'recs={rec}', 'pmax=2e-3', 'np=31', 'fmin=2', 'fmax=10',
                    f'peakout={pk}', f'out={o}', f'device={dev}']
            args += [a.replace('SRC', so) for a in extra]
            h.run(args)
            got[dev] = [h.read(o), h.read(pk)] + ([h.read(so)] if 'srcout=SRC' in extra else [])
        for name, c, g in zip(('panel', 'peaks', 'map'), got['cpu'], got['cuda']):
            scale = max(np.abs(c).max(), 1.0)
            check(f'B8 {name} agrees, {" ".join(a for a in extra if "=" in a and "rsf" not in a)}',
                  c.shape == g.shape and np.abs(c - g).max() <= AGREE * scale,
                  f'max diff {np.abs(c - g).max()} of {scale}')
    print('B8: ran on the card', file=sys.stderr)


def refusals(h):
    rng  = np.random.default_rng(8)
    xy   = irregular(rng, 6, 1000.0)
    rec  = h.xy('rf_recs.rsf', xy)
    data = rng.standard_normal((1, 6, 64))
    din  = h.write('rf_in.rsf', data, 0.01)
    rf   = h.xy('rf_refs.rsf', xy[:2])
    cases = [
        (['pmax=1e-3'], b'recs= must be given'),
        ([f'recs={rec}'], b'pmax= must be given'),
        ([f'recs={rec}', 'pmax=1e-3', 'np=4'], b'np=4 must be odd'),
        ([f'recs={rec}', 'pmax=1e-3', f'refs={rf}', 'radius=100', 'knear=3'], b'give one'),
        ([f'recs={rec}', 'pmax=1e-3', 'est=capon', 'dmax=100'], b'dmax= applies to est=bartlett'),
        ([f'recs={rec}', 'pmax=1e-3', 'snx=3', 'sny=3', 'sdx=10', 'sdy=10', 'srcout=x.rsf'],
         b'vel= (a constant'),
        ([f'recs={rec}', 'pmax=1e-3', 'radius=100'], b'need refs='),
        ([f'recs={rec}', 'pmax=1e-3', f'refs={din}'], b'refs= must be n1=2'),
        ([f'recs={rf}', 'pmax=1e-3'], b'recs= must be n1=2 by n2=6'),
    ]
    for args, want in cases:
        r = h.run([din] + args + [f'out={h.out()}'], expect_fail=True)
        check(f'refusal {" ".join(args[1:]) or args[0]}',
              r.returncode != 0 and want in r.stderr, r.stderr.decode())


def discards(h):
    '''a run that fails after its output exists leaves none behind
    (gabbro-ca/gabbro#175): peakout= cannot be created once the panels
    are written, then srcout= once peakout= is written too. neither a
    header nor its binary under GB_DATAPATH is left; a run that
    succeeds still writes all three.'''
    def gone(name):
        return not (h.work / name).exists() and \
               not list((h.work / 'datapath').rglob(name + '@'))

    rng  = np.random.default_rng(14)
    xy   = irregular(rng, 6, 1000.0)
    rec  = h.xy('dc_recs.rsf', xy)
    data = rng.standard_normal((2, 6, 64))
    din  = h.write('dc_in.rsf', data, 0.01)
    bad  = str(h.work / 'absent' / 'side.rsf')
    base = [din, f'recs={rec}', 'pmax=2e-3', 'np=5', 'fmin=2', 'fmax=10']
    grid = ['snx=3', 'sny=3', 'sox=-100', 'soy=-100', 'sdx=100', 'sdy=100',
            'vel=800']
    o = h.out()
    r = h.run(base + [f'out={o}', f'peakout={bad}'], expect_fail=True)
    check('a failed peakout= leaves no output',
          r.returncode != 0 and b'absent' in r.stderr and gone(o),
          f'rc {r.returncode}: {r.stderr.decode()}')
    o, pk = h.out(), h.out('pk')
    r = h.run(base + grid + [f'out={o}', f'peakout={pk}', f'srcout={bad}'],
              expect_fail=True)
    check('a failed srcout= leaves no output and no peakout=',
          r.returncode != 0 and b'absent' in r.stderr and gone(o) and
          gone(pk), f'rc {r.returncode}: {r.stderr.decode()}')
    o, pk, so = h.out(), h.out('pk'), h.out('src')
    h.run(base + grid + [f'out={o}', f'peakout={pk}', f'srcout={so}'])
    ref, rpk, _ = reference(data, xy, 0.01, 2e-3, 5, 2.0, 10.0)
    check('a run that succeeds still writes its three outputs',
          np.allclose(h.read(o), ref, atol=TOL) and
          np.allclose(h.read(pk), rpk, atol=1e-4) and
          h.read(so).shape == (2, 3, 3),
          f'max diff {np.abs(h.read(o) - ref).max()}')


def window_axis(h):
    '''the window axis of every output is the input's
    (gabbro-ca/gabbro#176): its o3 and d3, and its label and unit when
    it has them, on the panels, the peaks and the source map alike.
    the label is Window where the input has none or a blank one, and a
    blank unit is none. under stack=y the one sample starts at the
    input's o3 and its d3 is the input's d3 times its n3, the product
    free of its rounding. an input with no axis 3 keeps d3=1 and
    o3=0.'''
    rng  = np.random.default_rng(15)
    xy   = irregular(rng, 6, 1000.0)
    rec  = h.xy('wa_recs.rsf', xy)
    data = rng.standard_normal((3, 6, 64))
    base = [f'recs={rec}', 'pmax=2e-3', 'np=5', 'fmin=2', 'fmax=10',
            'snx=3', 'sny=3', 'sox=-100', 'soy=-100', 'sdx=100', 'sdy=100',
            'vel=800']
    ## the input's axis 3 after n, then per window and under stack=y
    ## the d, o, label and unit every output must carry
    cases = [
        ('o3 and d3',          (3600.0, 7200.0),
         (3600.0, 7200.0, 'Window', None), (10800.0, 7200.0, 'Window', None)),
        ('a label and a unit', (3600.0, 7200.0, 'Time', 's'),
         (3600.0, 7200.0, 'Time', 's'),    (10800.0, 7200.0, 'Time', 's')),
        ('a fractional d3',    (0.1, -0.25, 'Time', 'h'),
         (0.1, -0.25, 'Time', 'h'),        (0.3, -0.25, 'Time', 'h')),
        ('a blank label and unit', (3600.0, 7200.0, '', ''),
         (3600.0, 7200.0, 'Window', None), (10800.0, 7200.0, 'Window', None)),
        ('no axis 3',          None,
         (1.0, 0.0, 'Window', None),       (1.0, 0.0, 'Window', None)),
    ]
    for i, (tag, ax3, per, stk) in enumerate(cases):
        din = h.write(f'wa_in{i}.rsf', data if ax3 else data[0], 0.01, ax3=ax3)
        for stack, want in (('n', per), ('y', stk)):
            o, pk, so = h.out(), h.out('pk'), h.out('src')
            h.run([din] + base + [f'stack={stack}', f'out={o}',
                                  f'peakout={pk}', f'srcout={so}'])
            n3  = 1 if stack == 'y' or ax3 is None else len(data)
            bad = []
            for what, f in (('panel', o), ('peaks', pk), ('map', so)):
                ax = h.keys(f).axes[2]
                if (ax.n, ax.d, ax.o, ax.label, ax.unit) != (n3,) + want:
                    bad.append(f'{what} {ax}')
            check(f'window axis, {tag}, stack={stack}', not bad,
                  '; '.join(bad))


def header(h):
    rng  = np.random.default_rng(9)
    xy   = irregular(rng, 6, 1000.0)
    rec  = h.xy('hd_recs.rsf', xy)
    din  = h.write('hd_in.rsf', rng.standard_normal((2, 6, 64)), 0.01)
    o, pk = h.out(), h.out('pk')
    h.run([din, f'recs={rec}', 'pmax=1e-3', 'np=5', f'peakout={pk}', f'out={o}'])
    f = h.keys(o)
    check('header axes', [a.n for a in f.axes] == [5, 5, 2, 1], f'{[a.n for a in f.axes]}')
    txt = open(h.work / o).read()
    check('header est', 'arraybeam_est' in txt, txt)
    txt = open(h.work / pk).read()
    check('peak header', 'px,py,vapp,baz,power,nlive' in txt, txt)
    ## the conventions go with the files (surface-wave D6,
    ## gabbro-passive#21): p along propagation on the panel and the
    ## peaks, and baz counted clockwise from north on the peaks
    for what, name, keys in (('panel', o,  ('slowness',)),
                             ('peaks', pk, ('slowness', 'baz'))):
        hd = h.keys(name).header
        for k, want in (('slowness', 'propagation'), ('baz', 'clockwise')):
            if k in keys:
                got = hd.get(f'arraybeam_{k}', '').strip('"')
                check(f'{what} header says arraybeam_{k}={want}', got == want, str(hd))


def body(h):
    b1_beamsteer_identity(h)
    b2_missing_traces(h)
    b3_two_waves(h)
    b4_point_source(h)
    b5_local_beams(h)
    b6_hazard(h)
    b7_pair_limit(h)
    capon_factor(h)
    zero_map(h)
    mem_count(h)
    b8_agreement(h)
    refusals(h)
    discards(h)
    window_axis(h)
    header(h)
    print(f'test_arraybeam: {checks} checks, {len(fails)} failed', file=sys.stderr)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', default='build')
    ap.add_argument('--core', default='build-core')
    ap.add_argument('--require-cuda', action='store_true',
                    help='a skipped B8 is a failure (the agreement gate)')
    args = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix='gb-arraybeam-'))
    try:
        h  = harness(args.build, args.core, work)
        rc = body(h)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if args.require_cuda and 'B8' in skips:
        print(f'arraybeam anchors: --require-cuda but B8 skipped: {h.why}',
              file=sys.stderr)
        return 1
    return rc


if __name__ == '__main__':
    sys.exit(main())
