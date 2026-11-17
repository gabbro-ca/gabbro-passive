#!/usr/bin/env python3
# the fjdisp anchors: docs/specs/fjdisp-v1.md sect. 4, F1 to F8.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, November 2026.
#
# Copyright 2026 The gabbro authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
'''
the fjdisp anchors: docs/specs/fjdisp-v1.md sect. 4, F1 to F8.

F1 holds the cpu tool to a numpy construction of the spec's sect. 2
(the lag placement and transform, the operator, the adjoint, the
damped and the Cauchy-sparse solves, the normalisation, the steering)
on small clouds, the data-space route of numpy against the tool's
model space and the other way round. F2 recovers the phase
velocities of a two-mode synthetic of known dispersion; F3 the
Rayleigh and Love velocities of a three-component tensor through
the steering products; F4 the alias and aperture limits of a
lattice; F5 several masters, weights and the geometry outputs; F6
the refusals; F7 the same bytes at one and three threads. F8 is the
cpu/gpu agreement gate, run when the build carries the cuda backend
and a card is visible, skipped out loud otherwise (--require-cuda
makes the skip a failure). Every anchor but F8 runs device=cpu.

The synthetics are band-limited sums of a J0 kernel over frequency,
J0 by Gauss-Legendre quadrature of its integral form, so numpy alone
makes them.

    tests/test_fjdisp.py --build build --core <core checkout>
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
TOL    = 2e-6                   # float32 output against a double reference
AGREE  = 1e-4                   # cuda against cpu, spec sect. 4 F8

## J0 by its integral form, (1/pi) int_0^pi cos(x sin t) dt, on 160
## Gauss-Legendre nodes: 1e-14 to x = 200
_gx, _gw = np.polynomial.legendre.leggauss(160)
_th      = 0.5 * np.pi * (_gx + 1.0)
_tw      = 0.5 * np.pi * _gw


def j0(z):
    z = np.asarray(z, dtype=float)
    return (np.cos(np.multiply.outer(z, np.sin(_th))) @ _tw) / np.pi


def check(name, ok, detail=''):
    global checks
    checks += 1
    if not ok:
        fails.append(name)
        print(f'FAIL {name}\n  {detail}', file=sys.stderr)


class harness:
    def __init__(self, build, core, work):
        self.build = Path(build).resolve()
        self.bin   = str(self.build / 'gbfjdisp')
        self.work  = Path(work)
        self.env   = dict(os.environ, GB_DATAPATH=str(self.work / 'datapath'))
        (self.work / 'datapath').mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(Path(core).resolve() / 'python'))
        from gabbro.io import rsf
        self.rsf = rsf
        self.n = 0
        d = subprocess.run([self.bin, '--describe'], capture_output=True,
                           env=self.env, cwd=self.work)
        self.cuda_built = json.loads(d.stdout)['device']['cuda_built']
        self.card = False
        if self.cuda_built:
            xy = cloud(np.random.default_rng(0), 8, 500.0)
            rp = self.recs('speck_recs.rsf', xy)
            dp = self.tensor('speck_in.rsf', np.random.default_rng(1).standard_normal((1, 1, 1, 8, 64)), 0.05)
            r = self.run([dp, f'recs={rp}', 'fmin=1', 'fmax=2', 'vmin=300', 'vmax=600', 'dv=100',
                          'out=speck_out.rsf', 'device=cuda'], expect_fail=True)
            self.card = r.returncode == 0

    def write(self, name, arr, axes):
        '''arr in numpy order; axes [(n, d, o)] fastest first.'''
        path = self.work / name
        with self.rsf.create(path, axes, dtype='float32', pack=True) as g:
            g[:] = np.asarray(arr).astype('=f4')
        return str(path)

    def tensor(self, name, arr, d1):
        '''arr [b][a][master][receiver][lag], lag 0 at the centre sample.'''
        nb, na, nm, nr, nt = arr.shape
        return self.write(name, arr, [(nt, d1, -(nt // 2) * d1), (nr, 1.0, 0.0),
                                      (nm, 1.0, 0.0), (na, 1.0, 0.0), (nb, 1.0, 0.0)])

    def recs(self, name, xy):
        return self.write(name, np.asarray(xy, dtype='=f8'), [(2, 1.0, 0.0), (len(xy), 1.0, 0.0)])

    def run(self, args, expect_fail=False, env=None):
        if not any(a.startswith('device=') for a in args):
            args = args + ['device=cpu']
        p = subprocess.run([self.bin] + args, capture_output=True,
                           env=env or self.env, cwd=self.work)
        if expect_fail:
            return p
        if p.returncode != 0:
            raise RuntimeError(f'fjdisp {" ".join(args)}: {p.stderr.decode()}')
        return p

    def out(self, tag='out'):
        self.n += 1
        return f'{tag}{self.n}.rsf'

    def read(self, name):
        return np.array(self.rsf.open(self.work / name).array, dtype='=f8')

    def file(self, name):
        return self.rsf.open(self.work / name)


## ---- synthetics ------------------------------------------------------------

def cloud(rng, n, radius):
    '''n receivers in a disk, the first at the origin.'''
    r  = radius * np.sqrt(rng.uniform(0.0, 1.0, n))
    a  = rng.uniform(0.0, 2.0 * np.pi, n)
    xy = np.stack([r * np.sin(a), r * np.cos(a)], axis=1)
    xy[0] = 0.0
    return xy


def c_fund(f):
    return 500.0 + 1500.0 / (1.0 + (f / 0.5) ** 2)       # [m/s]


def c_high(f):
    return 1.45 * c_fund(f)                               # [m/s]


def c_love(f):
    return 1.16 * c_fund(f)                               # [m/s]


def gather(xy, im, nt, dt, band, laws, amps, nw=500):
    '''the two-sided series sum over modes of the band-limited integral
    of a(w) J0(w r / c(w)) cos(w t), [receiver][lag], lag 0 at nt // 2.'''
    r   = np.hypot(xy[:, 0] - xy[im, 0], xy[:, 1] - xy[im, 1])
    t   = (np.arange(nt) - nt // 2) * dt
    f   = np.linspace(band[0], band[1], nw)
    win = np.sin(np.pi * (f - f[0]) / (f[-1] - f[0])) ** 2
    cw  = np.cos(np.outer(2 * np.pi * f, t))
    out = np.zeros((len(r), nt))
    for law, a in zip(laws, amps):
        out += (a * win[None, :] * j0(np.outer(r, 2 * np.pi * f / law(f)))) @ cw
    return out * (f[1] - f[0])


## ---- the numpy reference of spec sect. 2 -----------------------------------

def ref(data, xy, im, d1, fmin, fmax, vmin, vmax, dv, method='irls', niter=0,
        sig_frac=3.0, lam=0.5, tol=1e-3, taper=10.0, kernel='bessel', comps=None,
        group=True, rmin=1.0):
    '''
    The panel and the steering products of one master, from the
    definitions: data [ncomp][nr][nt] (lag 0 at nt // 2, side=sym,
    azim=none, no merging), the solve in data space.

    Returns:
        dict: panel [ncomp][nfreq][nc], ss, sl, ll, coh [nfreq][nc]
              (when comps names two or more), diag [nfreq][6]
    '''
    ncomp, nr, nt = data.shape
    r    = np.hypot(xy[:, 0] - xy[im, 0], xy[:, 1] - xy[im, 1])
    keep = r >= rmin
    r    = r[keep]
    nfft = 1
    while nfft < nt:
        nfft *= 2
    half = nfft // 2
    df   = 1.0 / (nfft * d1)
    ilo  = max(int(np.ceil(fmin / df)), 1)
    ihi  = min(int(np.floor(fmax / df)), half)
    bins = np.arange(ilo, ihi + 1)
    nc   = int(np.floor((vmax - vmin) / dv + 0.5)) + 1
    c    = vmin + dv * np.arange(nc)
    ## the lags onto a circular buffer, lag 0 first, tapered at the far end
    i0   = nt // 2
    npos = min(nt - i0, half)
    nneg = min(i0 + 1, half)
    tmax = (npos - 1) * d1
    n    = np.arange(half)
    t    = n * d1
    w    = np.where(t > tmax - taper, 0.5 * (1 + np.cos(np.pi * (t - (tmax - taper)) / taper)), 1.0)
    w[t > tmax] = 0.0
    x    = np.zeros((ncomp, keep.sum(), nfft))
    tr   = data[:, keep, :]
    m1   = n < npos
    x[:, :, n[m1]] = (tr[:, :, i0 + n[m1]] * w[m1]).astype('f4')
    m2   = (n < nneg) & (n > 0)
    x[:, :, nfft - n[m2]] = (tr[:, :, i0 - n[m2]] * w[m2]).astype('f4')
    X    = np.fft.rfft(x, axis=-1)[:, :, bins]                   # [comp][N][f]
    out  = {'panel': np.zeros((ncomp, len(bins), nc)), 'diag': np.zeros((len(bins), 6))}
    tens = comps is not None and len(comps) >= 2
    if tens:
        for k in ('ss', 'sl', 'll', 'coh'):
            out[k] = np.zeros((len(bins), nc))
    for i, b in enumerate(bins):
        om = 2 * np.pi * b * df
        kr = np.outer(r, om / c)
        L  = j0(kr) if kernel == 'bessel' else np.cos(kr)
        L  = L.astype(complex)
        d  = X[:, :, i].T                                         # [N][comp]
        cn2 = (np.abs(L) ** 2).sum(axis=0)
        if method == 'adj':
            m = (L.conj().T @ d) / np.sqrt(cn2)[:, None]
        else:
            def solve(p):
                B = (L * p) @ L.conj().T + lam * np.eye(len(r))
                return p[:, None] * (L.conj().T @ np.linalg.solve(B, d))
            m  = solve(1.0 / cn2)
            ge = lambda m: (cn2[:, None] * np.abs(m) ** 2).sum(axis=1) if group else cn2[:, None] * np.abs(m) ** 2
            gE = ge(m)
            sig2 = sig_frac ** 2 * gE.mean()
            it, dm = 0, 1.0
            while it < niter:
                mold = m
                if group:
                    m = solve((sig2 + gE) / (sig2 * cn2))
                else:
                    m = np.stack([solve((sig2 + gE[:, q]) / (sig2 * cn2))[:, q]
                                  for q in range(ncomp)], axis=1)
                dm = np.sqrt((np.abs(m - mold) ** 2).sum() / (np.abs(m) ** 2).sum())
                gE = ge(m)
                it += 1
                if dm < tol:
                    break
            res = np.sqrt((np.abs(L @ m - d) ** 2).sum() / (np.abs(d) ** 2).sum())
            out['diag'][i] = [it, dm, res, 0.0, lam, np.sqrt(sig2)]
            m = m * np.sqrt(cn2)[:, None]
        a  = np.abs(m)                                            # [nc][comp]
        mx = a.max(axis=0)
        out['panel'][:, i, :] = (a / np.where(mx > 0, mx, 1.0)).T
        if tens:
            slot = ['PZRT'.index(q) for q in comps]
            na   = len(comps)
            for k in range(nc):
                M = np.zeros((4, 4), complex)
                for bb in range(na):
                    for aa in range(na):
                        M[slot[aa], slot[bb]] = m[k, aa + na * bb]
                H  = M.conj().T @ M
                l4 = np.linalg.eigvalsh(H).max()
                l3 = np.linalg.eigvalsh(M[:3, :3].conj().T @ M[:3, :3]).max()
                out['ss'][i, k]  = np.sqrt(max(l3, 0.0))
                out['ll'][i, k]  = abs(M[3, 3])
                out['sl'][i, k]  = np.sqrt((np.abs(M[:3, 3]) ** 2).sum() / 2 + (np.abs(M[3, :3]) ** 2).sum() / 2)
                out['coh'][i, k] = l4 / (np.abs(M) ** 2).sum()
            smax = out['ss'][i].max()
            for q in ('ss', 'sl', 'll'):
                out[q][i] /= smax
    return out


## ---- the anchors ---------------------------------------------------------------

def f1_reference(h):
    '''F1: the tool against the numpy construction, on clouds smaller
    and larger than the velocity grid (data space and model space).'''
    rng = np.random.default_rng(1)
    for tag, nr, nc_v, extra, kw in [
        ('model space, damped', 40, (400.0, 2400.0, 100.0), ['niter=0'], {}),
        ('data space, damped', 14, (400.0, 2400.0, 100.0), ['niter=0'], {}),
        ('model space, cauchy', 40, (400.0, 2400.0, 100.0), ['niter=5', 'sig_frac=2'],
         dict(niter=5, sig_frac=2.0)),
        ('data space, cauchy, group=n', 14, (400.0, 2400.0, 100.0),
         ['niter=4', 'sig_frac=1.5', 'group=n'], dict(niter=4, sig_frac=1.5, group=False)),
        ('adjoint', 30, (400.0, 2400.0, 50.0), ['method=adj'], dict(method='adj')),
        ('plane kernel', 30, (400.0, 2400.0, 100.0), ['kernel=plane', 'niter=0'], dict(kernel='plane')),
    ]:
        xy   = cloud(rng, nr, 1500.0)
        data = gather(xy, 0, 301, 0.04, (0.3, 3.0), [c_fund, c_high], [1.0, 0.6])[None] \
               + 0.05 * rng.standard_normal((1, nr, 301))
        din  = h.tensor('f1_in.rsf', data[None, None], 0.04)
        rec  = h.recs('f1_recs.rsf', xy)
        o, dg = h.out(), h.out('dg')
        v = nc_v
        h.run([din, f'recs={rec}', 'fmin=0.5', 'fmax=2.5', f'vmin={v[0]}', f'vmax={v[1]}',
               f'dv={v[2]}', f'diag={dg}', f'out={o}'] + extra)
        want = ref(data, xy, 0, 0.04, 0.5, 2.5, v[0], v[1], v[2], **kw)
        got  = h.read(o).reshape(want['panel'].shape)
        err  = np.abs(got - want['panel']).max()
        check(f'F1 panel, {tag}', err <= TOL, f'max diff {err}')
        if kw.get('method') != 'adj':
            gd = h.read(dg).reshape(-1, 6)
            ok = np.array_equal(gd[:, 0], want['diag'][:, 0]) and \
                 np.allclose(gd[:, 2], want['diag'][:, 2], rtol=1e-5) and \
                 np.allclose(gd[:, 5], want['diag'][:, 5], rtol=1e-5)
            check(f'F1 diag iters, resid, sigma, {tag}', ok,
                  f'{gd[:3]} against {want["diag"][:3]}')
    ## space=model and space=data give one answer (the push-through identity)
    xy   = cloud(rng, 20, 1500.0)
    data = gather(xy, 0, 301, 0.04, (0.3, 3.0), [c_fund], [1.0])[None, None, None]
    din  = h.tensor('f1s_in.rsf', data, 0.04)
    rec  = h.recs('f1s_recs.rsf', xy)
    got  = []
    for sp in ('model', 'data'):
        o = h.out()
        h.run([din, f'recs={rec}', 'fmin=0.5', 'fmax=2.5', 'vmin=400', 'vmax=2400', 'dv=50',
               'niter=3', f'space={sp}', f'out={o}'])
        got.append(h.read(o))
    check('F1 model and data space agree', np.abs(got[0] - got[1]).max() <= 1e-5,
          f'max diff {np.abs(got[0] - got[1]).max()}')


def peaks(col, floor=0.3):
    '''local maxima of a column above floor, strongest first.'''
    i = [k for k in range(1, len(col) - 1) if col[k] >= col[k - 1] and col[k] >= col[k + 1]
         and col[k] >= floor]
    return sorted(i, key=lambda k: -col[k])


def f2_two_modes(h):
    '''F2: a fundamental and a first higher mode of known dispersion on
    a 150-receiver cloud. At 0.9 to 2.2 Hz, where both lie below the
    aperture curve, the strongest ridge of the damped panel is the
    fundamental to 2 per cent; where the higher mode is resolved (from
    0.9 Hz damped, 1.0 Hz on the adjoint, 1.3 Hz Cauchy-sparse) the two
    strongest ridges are the two modes, the fundamental to 2 per cent
    and the higher mode to 4 (5 on the adjoint, whose ridges are as
    wide as the array's response).'''
    rng  = np.random.default_rng(21)
    xy   = cloud(rng, 150, 3000.0)
    data = gather(xy, 0, 801, 0.05, (0.15, 2.6), [c_fund, c_high], [1.0, 0.7], nw=600)
    din  = h.tensor('f2_in.rsf', data[None, None, None], 0.05)
    rec  = h.recs('f2_recs.rsf', xy)
    for tag, extra, f0, both, t1 in [('damped', ['niter=0'], 0.9, 0.9, 0.04),
                                     ('cauchy', ['niter=8', 'sig_frac=2'], 0.9, 1.3, 0.04),
                                     ('adjoint', ['method=adj'], 0.9, 1.0, 0.05)]:
        o, fal = h.out(), h.out('fal')
        h.run([din, f'recs={rec}', 'fmin=0.3', 'fmax=2.2', 'vmin=300', 'vmax=3000', 'dv=10',
               f'fal={fal}', f'out={o}'] + extra)
        f  = h.file(o)
        ax = f.axes
        p  = h.read(o).reshape(ax[1].n, ax[0].n)
        fr = ax[1].o + ax[1].d * np.arange(ax[1].n)
        c  = ax[0].o + ax[0].d * np.arange(ax[0].n)
        kap = h.read(fal).reshape(2, -1)[1].max()
        e0, e1 = [], []
        for i in np.nonzero(fr >= f0)[0]:
            pk = peaks(p[i])
            if fr[i] < both:
                e0.append(abs(c[pk[0]] / c_fund(fr[i]) - 1.0) if pk else 1.0)
                continue
            two = sorted(c[pk[:2]]) if len(pk) >= 2 else [0.0, 0.0]
            e0.append(abs(two[0] / c_fund(fr[i]) - 1.0))
            e1.append(abs(two[1] / c_high(fr[i]) - 1.0))
            check(f'F2 {tag}: the modes lie below the aperture curve at {fr[i]:.2f} Hz',
                  c_high(fr[i]) < 2 * np.pi * fr[i] / (4 * kap), f'k_ap {kap}')
        check(f'F2 {tag}: the fundamental to 2 per cent', max(e0) <= 0.02, f'worst {max(e0):.4f}')
        check(f'F2 {tag}: the higher mode to {100 * t1:.0f} per cent', max(e1) <= t1,
              f'worst {max(e1):.4f}')


def f3_steering(h):
    '''F3: a three-component tensor, Rayleigh on the sagittal block at
    c_fund and Love on T-T at c_love: ss peaks on the Rayleigh law, ll
    on the Love law, both to 2 per cent, and every product matches the
    numpy construction.'''
    rng   = np.random.default_rng(31)
    xy    = cloud(rng, 60, 2500.0)
    comps = 'ZRT'
    ray   = gather(xy, 0, 601, 0.05, (0.2, 2.6), [c_fund], [1.0])
    lov   = gather(xy, 0, 601, 0.05, (0.2, 2.6), [c_love], [1.0])
    wgt   = {'Z': 1.0, 'R': 0.7}
    data  = np.zeros((3, 3, 1, 60, 601))
    for b, cb in enumerate(comps):
        for a, ca in enumerate(comps):
            if ca in wgt and cb in wgt:
                data[b, a, 0] = wgt[ca] * wgt[cb] * ray
    data[2, 2, 0] = lov
    din = h.tensor('f3_in.rsf', data, 0.05)
    rec = h.recs('f3_recs.rsf', xy)
    o   = h.out()
    nm  = {k: h.out(k) for k in ('ss', 'sl', 'll', 'coh')}
    h.run([din, f'recs={rec}', 'fmin=0.8', 'fmax=2.0', 'vmin=300', 'vmax=2000', 'dv=10',
           'niter=0', 'comps=ZRT', f'out={o}'] + [f'{k}={v}' for k, v in nm.items()])
    want = ref(data.reshape(9, 60, 601), xy, 0, 0.05, 0.8, 2.0, 300.0, 2000.0, 10.0, comps=comps)
    ax   = h.file(nm['ss']).axes
    fr   = ax[1].o + ax[1].d * np.arange(ax[1].n)
    c    = ax[0].o + ax[0].d * np.arange(ax[0].n)
    ss   = h.read(nm['ss']).reshape(ax[1].n, ax[0].n)
    ll   = h.read(nm['ll']).reshape(ax[1].n, ax[0].n)
    er   = max(abs(c[np.argmax(ss[i])] / c_fund(fr[i]) - 1) for i in range(len(fr)))
    el   = max(abs(c[np.argmax(ll[i])] / c_love(fr[i]) - 1) for i in range(len(fr)))
    check('F3 ss peaks on the Rayleigh law', er <= 0.02, f'worst {er:.4f}')
    check('F3 ll peaks on the Love law', el <= 0.03, f'worst {el:.4f}')
    ## coh is a ratio, as unsteady as its inputs where the tensor is
    ## nearly zero, so it is compared where ss or ll carries a per cent
    live = np.maximum(want['ss'], want['ll']) > 1e-2
    for k in nm:
        got = h.read(nm[k]).reshape(want[k].shape)
        sel = live if k == 'coh' else np.ones_like(live)
        err = np.abs(got - want[k])[sel].max() / max(np.abs(want[k]).max(), 1e-30)
        tol = 1e-4 if k == 'coh' else 1e-5
        check(f'F3 {k} matches numpy to {tol:g}', err <= tol, f'max rel diff {err}')
    got = h.read(o).reshape(want['panel'].shape)
    check('F3 nine-component panel matches numpy', np.abs(got - want['panel']).max() <= TOL,
          f'max diff {np.abs(got - want["panel"]).max()}')


def f4_limits(h):
    '''F4: a square lattice of spacing a and side M a, master at its
    centre: the alias limit is pi / a along the lattice axes (the
    grating lobe at 2 pi / a) and the aperture limit 3.791 / (M a), the
    half-amplitude half-width of the Dirichlet kernel's main lobe,
    each to 3 per cent; amask= is 1 exactly where 2 pi f / c is inside
    the alias limit.'''
    a, M = 50.0, 21
    g    = (np.arange(M) - M // 2) * a
    X, Y = np.meshgrid(g, g)
    xy   = np.stack([X.ravel(), Y.ravel()], axis=1)
    im   = int(np.argmin(np.hypot(xy[:, 0], xy[:, 1])))
    rng  = np.random.default_rng(41)
    din  = h.tensor('f4_in.rsf', rng.standard_normal((1, 1, 1, len(xy), 201)), 0.02)
    rec  = h.recs('f4_recs.rsf', xy)
    o, fal, am = h.out(), h.out('fal'), h.out('am')
    h.run([din, f'recs={rec}', f'master={im}', 'fmin=2', 'fmax=6', 'vmin=100', 'vmax=800',
           'dv=20', 'niter=0', f'fal={fal}', f'amask={am}', 'naz=8', f'out={o}'])
    lim = h.read(fal).reshape(2, 8)
    for iaz in (0, 2, 4, 6):                       # north, east, south, west
        check(f'F4 alias limit pi / a at {45 * iaz} degrees',
              abs(lim[0, iaz] / (np.pi / a) - 1) <= 0.03, f'{lim[0, iaz]} against {np.pi / a}')
        check(f'F4 aperture limit 3.791 / (M a) at {45 * iaz} degrees',
              abs(lim[1, iaz] / (3.791 / (M * a)) - 1) <= 0.03,
              f'{lim[1, iaz]} against {3.791 / (M * a)}')
    ax  = h.file(am).axes
    fr  = ax[1].o + ax[1].d * np.arange(ax[1].n)
    c   = ax[0].o + ax[0].d * np.arange(ax[0].n)
    msk = h.read(am).reshape(ax[1].n, ax[0].n)
    kk  = lim[0].min()
    want = (2 * np.pi * fr[:, None] / c[None, :] <= kk).astype(float)
    check('F4 amask marks the alias-free velocities', np.array_equal(msk, want),
          f'{int(np.abs(msk - want).sum())} cells differ')
    check('F4 header names the rows', 'alias,aperture' in open(h.work / fal).read())


def f5_masters(h):
    '''F5: two masters through master= and one input file are the two
    single-master runs, row for row; wts= scales the rows; geom= and
    fold= say which receivers were used, with a coincident pair merged
    and a receiver past rmax= dropped.'''
    rng  = np.random.default_rng(51)
    xy   = cloud(rng, 30, 1500.0)
    xy[7] = xy[6] + [0.3, 0.4]                     # merged with 6
    nt   = 301
    two  = np.stack([gather(xy, m, nt, 0.04, (0.3, 3.0), [c_fund], [1.0]) for m in (0, 3)])
    din  = h.write('f5_in.rsf', two[None, None], [(nt, 0.04, -(nt // 2) * 0.04), (30, 1.0, 0.0),
                                                    (2, 1.0, 0.0), (1, 1.0, 0.0), (1, 1.0, 0.0)])
    rec  = h.recs('f5_recs.rsf', xy)
    wts  = h.write('f5_wts.rsf', np.linspace(0.5, 1.5, 30), [(30, 1.0, 0.0)])
    base = [f'recs={rec}', 'fmin=0.5', 'fmax=2.5', 'vmin=400', 'vmax=2400', 'dv=50', 'niter=2',
            f'wts={wts}', 'rmax=1400']
    o, ge, fo = h.out(), h.out('geom'), h.out('fold')
    h.run([din, 'master=0,3', f'geom={ge}', f'fold={fo}', 'azim=sector', 'ntheta=4',
           f'out={o}'] + base)
    both = h.read(o).reshape(2, -1)
    for k, m in enumerate((0, 3)):
        one = h.tensor(f'f5_one{m}.rsf', two[k][None, None, None], 0.04)
        o1  = h.out()
        h.run([one, f'master={m}', 'azim=sector', 'ntheta=4', f'out={o1}'] + base)
        check(f'F5 master {m} of two equals its own run',
              np.array_equal(both[k], h.read(o1).ravel()), 'differ')
    geo = h.read(ge).reshape(2, 30, 3)
    r0  = np.hypot(*(xy - xy[0]).T)
    check('F5 geom: the master and the receivers past rmax= are dropped',
          geo[0, 0, 0] == -1 and all(geo[0, j, 0] == -1 for j in np.nonzero(r0 > 1400)[0]))
    check('F5 geom: the coincident pair shares a row', geo[0, 6, 0] == geo[0, 7, 0] >= 0,
          f'{geo[0, 6]} {geo[0, 7]}')
    used = int((geo[0, :, 0] >= 0).sum())
    check('F5 fold counts the rows', h.read(fo).reshape(2, 4)[0].sum() == used - 1,
          f'{h.read(fo).reshape(2, 4)[0]} against {used - 1} rows')
    ## the weights reach the solve: unit weights give another panel
    o2 = h.out()
    h.run([din, 'master=0,3', 'azim=sector', 'ntheta=4', f'out={o2}'] +
          [b for b in base if not b.startswith('wts=')])
    check('F5 wts= changes the panel', not np.array_equal(h.read(o2).ravel(), both.ravel()))


def f6_refusals(h):
    rng  = np.random.default_rng(61)
    xy   = cloud(rng, 8, 500.0)
    rec  = h.recs('f6_recs.rsf', xy)
    rbad = h.recs('f6_rbad.rsf', xy[:5])
    good = h.tensor('f6_in.rsf', rng.standard_normal((1, 1, 1, 8, 64)), 0.05)
    rect = h.write('f6_rect.rsf', rng.standard_normal((3, 2, 1, 8, 64)),
                   [(64, 0.05, -1.6), (8, 1.0, 0.0), (1, 1.0, 0.0), (2, 1.0, 0.0), (3, 1.0, 0.0)])
    t3   = h.tensor('f6_t3.rsf', rng.standard_normal((3, 3, 1, 8, 64)), 0.05)
    t2m  = h.tensor('f6_t2m.rsf', rng.standard_normal((1, 1, 2, 8, 64)), 0.05)
    cases = [
        ([good], b'recs= must be given'),
        ([rect, f'recs={rec}'], b'square component tensor'),
        ([good, f'recs={rbad}'], b'n2=8, the input'),
        ([t3, f'recs={rec}', 'comps=ZR'], b'names 2 components'),
        ([t3, f'recs={rec}', 'comps=ZRX'], b'not one of P, Z, R, T'),
        ([t3, f'recs={rec}', 'comps=ZRZ'], b'names Z twice'),
        ([good, f'recs={rec}', 'ss=x.rsf'], b'need two components'),
        ([good, f'recs={rec}', 'vmax=100'], b'vmax= above vmin='),
        ([good, f'recs={rec}', 'fmin=3', 'fmax=3.1'], b'no frequency bin'),
        ([good, f'recs={rec}', 'odd=y'], b'odd=y has no meaning'),
        ([good, f'recs={rec}', 'master=99'], b'outside 0 to 7'),
        ([t2m, f'recs={rec}', 'master=1'], b'2 receiver indices'),
        ([good, f'recs={rec}', 'rmax=1'], b'only'),
        ([good, f'recs={rec}', 'mem=0.00001'], b'past'),
    ]
    for args, want in cases:
        o = h.out()
        r = h.run(args + [f'out={o}'], expect_fail=True)
        check(f'F6 refusal {" ".join(a for a in args[1:]) or "no recs"}',
              r.returncode != 0 and want in r.stderr and not (h.work / o).exists(),
              r.stderr.decode()[-200:])
    ## several masters from a pipe are refused: the slabs are read out of order
    p = subprocess.run(f'cat {good} | {h.bin} recs={rec} fmin=1 fmax=2 vmin=300 vmax=600 '
                       f'dv=100 device=cpu > pipe1.rsf', shell=True, capture_output=True,
                       env=h.env, cwd=h.work)
    check('F6 a single master reads from a pipe', p.returncode == 0, p.stderr.decode()[-200:])
    p = subprocess.run(f'cat {t2m} | {h.bin} recs={rec} master=0,1 device=cpu > pipe.rsf',
                       shell=True, capture_output=True, env=h.env, cwd=h.work)
    check('F6 several masters refuse a pipe', p.returncode != 0 and b'not a pipe' in p.stderr,
          p.stderr.decode()[-200:])


def f7_threads(h):
    '''F7: the same bytes at one and three threads (ADR 0018 of the
    core: a threaded tool may not depend on the count).'''
    rng  = np.random.default_rng(71)
    xy   = cloud(rng, 40, 1500.0)
    data = gather(xy, 0, 301, 0.04, (0.3, 3.0), [c_fund, c_high], [1.0, 0.5])
    din  = h.tensor('f7_in.rsf', data[None, None, None], 0.04)
    rec  = h.recs('f7_recs.rsf', xy)
    got  = []
    for nt in ('1', '3'):
        o, dg = h.out(), h.out('dg')
        h.run([din, f'recs={rec}', 'fmin=0.5', 'fmax=2.5', 'vmin=400', 'vmax=2400', 'dv=20',
               'niter=4', f'diag={dg}', f'out={o}'], env=dict(h.env, OMP_NUM_THREADS=nt))
        got.append((h.read(o), h.read(dg)))
    check('F7 the same bytes at one and three threads',
          all(np.array_equal(a, b) for a, b in zip(got[0], got[1])))


def f8_agreement(h):
    '''F8: the cuda backend against the cpu, to 1e-4 of each output's
    scale: model space and data space, damped and Cauchy-sparse,
    group=n, the adjoint, a sector basis, and the steering products of
    a three-component tensor.'''
    if not (h.cuda_built and h.card):
        why = 'not a cuda build' if not h.cuda_built else 'no card visible'
        print(f'F8: skipped, {why}', file=sys.stderr)
        skips.append('F8')
        rng = np.random.default_rng(80)
        xy  = cloud(rng, 8, 500.0)
        rec = h.recs('f8_recs.rsf', xy)
        din = h.tensor('f8_in.rsf', rng.standard_normal((1, 1, 1, 8, 64)), 0.05)
        args = [din, f'recs={rec}', 'fmin=1', 'fmax=2', 'vmin=300', 'vmax=600', 'dv=100']
        r = h.run(args + [f'out={h.out()}', 'device=cuda'], expect_fail=True)
        want = ([b'not a cuda build'] if not h.cuda_built
                else [b'no cuda device found', b'driver version'])
        check('device=cuda refuses and says why',
              r.returncode != 0 and any(w in r.stderr for w in want), r.stderr.decode()[-120:])
        r = h.run(args + [f'out={h.out()}', 'device=auto'], expect_fail=True)
        check('device=auto falls back to the cpu and says so once',
              r.returncode == 0 and r.stderr.decode().count('device=cpu') == 1,
              r.stderr.decode()[-120:])
        return
    rng  = np.random.default_rng(81)
    xy   = cloud(rng, 120, 3000.0)
    ray  = gather(xy, 0, 601, 0.05, (0.2, 2.6), [c_fund, c_high], [1.0, 0.6])
    lov  = gather(xy, 0, 601, 0.05, (0.2, 2.6), [c_love], [1.0])
    z    = h.tensor('f8_z.rsf', ray[None, None, None] + 0.05 * rng.standard_normal((1, 1, 1, 120, 601)), 0.05)
    t3   = np.zeros((3, 3, 1, 120, 601))
    t3[0, 0, 0], t3[1, 1, 0], t3[2, 2, 0] = ray, 0.5 * ray, lov
    t3[0, 1, 0] = t3[1, 0, 0] = 0.3 * np.roll(ray, 2, axis=-1)
    zrt  = h.tensor('f8_zrt.rsf', t3, 0.05)
    rec  = h.recs('f8_recs.rsf', xy)
    xs   = xy[:24]
    small = h.tensor('f8_small.rsf', ray[None, None, None, :24], 0.05)
    recs  = h.recs('f8_srecs.rsf', xs)
    band = ['fmin=0.3', 'fmax=2.2', 'vmin=300', 'vmax=3000', 'dv=20']
    cases = [
        ('damped, model space', z, rec, ['niter=0']),
        ('cauchy, model space', z, rec, ['niter=6', 'sig_frac=2']),
        ('cauchy, group=n', z, rec, ['niter=3', 'group=n']),
        ('adjoint', z, rec, ['method=adj']),
        ('damped, data space', small, recs, ['niter=0']),
        ('cauchy, data space', small, recs, ['niter=4', 'sig_frac=2']),
        ('sector basis, causal', z, rec, ['niter=2', 'azim=sector', 'ntheta=4', 'side=causal']),
        ('three components, steering', zrt, rec, ['niter=3', 'comps=ZRT', 'ss=SS', 'll=LL', 'coh=COH']),
        ('amodel', z, rec, ['niter=2', 'amodel=y', 'amask=AM']),
    ]
    for tag, din, rc, extra in cases:
        got = {}
        for dev in ('cpu', 'cuda'):
            o, dg = h.out(), h.out('dg')
            side = {k: h.out(k.lower()) for k in ('SS', 'LL', 'COH', 'AM')}
            args = [din, f'recs={rc}', f'diag={dg}', f'out={o}', f'device={dev}'] + band
            args += [x.split('=')[0] + '=' + side[x.split('=')[1]] if x.split('=')[1] in side else x
                     for x in extra]
            h.run(args)
            got[dev] = {'panel': h.read(o), 'diag': h.read(dg).reshape(-1, 6)}
            for x in extra:
                if x.split('=')[1] in side:
                    got[dev][x.split('=')[0]] = h.read(side[x.split('=')[1]])
        for name in got['cpu']:
            c, g = got['cpu'][name], got['cuda'][name]
            if name == 'diag':
                c, g = c[:, [0, 2, 4, 5]], g[:, [0, 2, 4, 5]]
                scale = np.maximum(np.abs(c).max(axis=0), 1e-30)
                diff = (np.abs(c - g) / scale).max()
            else:
                diff = np.abs(c - g).max() / max(np.abs(c).max(), 1e-30)
            check(f'F8 {name} agrees, {tag}', c.shape == g.shape and diff <= AGREE,
                  f'max rel diff {diff}')
    print('F8: ran on the card', file=sys.stderr)


def header(h):
    rng = np.random.default_rng(91)
    xy  = cloud(rng, 8, 500.0)
    rec = h.recs('hd_recs.rsf', xy)
    din = h.tensor('hd_in.rsf', rng.standard_normal((3, 3, 1, 8, 64)), 0.05)
    o, ss = h.out(), h.out('ss')
    h.run([din, f'recs={rec}', 'fmin=1', 'fmax=2', 'vmin=300', 'vmax=600', 'dv=100',
           f'ss={ss}', f'out={o}'])
    ax = h.file(o).axes
    check('header axes', [a.n for a in ax][:1] + [a.n for a in ax][2:] == [4, 1, 3, 3, 1],
          f'{[a.n for a in ax]}')
    check('header labels and units', ax[0].label == 'Phase velocity' and ax[0].unit == 'm/s'
          and ax[1].label == 'Frequency' and ax[1].unit == 'Hz' and ax[5].label == 'Master',
          f'{[(a.label, a.unit) for a in ax]}')
    txt = open(h.work / o, errors='ignore').read()
    check('header names the components', 'fjdisp_comps="ZRT"' in txt or 'fjdisp_comps=ZRT' in txt, txt[-300:])
    check('ss axes', [a.n for a in h.file(ss).axes][:4] == [4, ax[1].n, 1, 1])


def body(h):
    f1_reference(h)
    f2_two_modes(h)
    f3_steering(h)
    f4_limits(h)
    f5_masters(h)
    f6_refusals(h)
    f7_threads(h)
    f8_agreement(h)
    header(h)
    print(f'test_fjdisp: {checks} checks, {len(fails)} failed', file=sys.stderr)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', default='build')
    ap.add_argument('--core', default='build-core')
    ap.add_argument('--require-cuda', action='store_true',
                    help='a skipped F8 is a failure (the agreement gate)')
    args = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix='gb-fjdisp-'))
    try:
        rc = body(harness(args.build, args.core, work))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if args.require_cuda and 'F8' in skips:
        print('fjdisp anchors: --require-cuda but F8 skipped', file=sys.stderr)
        return 1
    return rc


if __name__ == '__main__':
    sys.exit(main())
